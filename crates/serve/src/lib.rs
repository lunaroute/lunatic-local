//! The `lunatic-local` inference server: `/v1/chat/completions`, `/v1/messages`,
//! `/v1/decisions` (OpenAI Decisions), and `/v1/systemone` (TypeSafe Jev / OpenJev)
//! over hyper, auto-detecting model architecture and backend (`.gguf` -> Vulkan, HF dir -> CUDA).

#[cfg(not(all(feature = "vulkan", feature = "cuda")))]
use anyhow::bail;
use anyhow::Result;
use model::sample::SampleCfg;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizer::Tokenizer;

pub mod decisions;
pub mod http;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelDialect {
    Qwen,
    Flint,
    Inkling,
}

#[cfg(feature = "vulkan")]
pub enum ModelGraph {
    Qwen(model::Config, model::gpu::GpuDecode),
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
    },
    #[cfg(feature = "cuda")]
    Cuda(cuda::CudaEngine),
}

pub struct Engine {
    pub backend: Backend,
    pub tok: Arc<Tokenizer>,
    pub model_name: String,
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
        Self::open_with_cuda_tp_flags(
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
        _kv_fp8_compat: bool,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        if model.is_dir() {
            #[cfg(feature = "cuda")]
            {
                let _ = draft_path;
                let tok = Arc::new(Tokenizer::from_hf_dir(model)?);
                let ctx_usize = ctx as usize;
                let auto_long = tp_size <= 1 && ctx_usize > cuda::runner::AUTO_FP8_KV_CTX_THRESHOLD;
                let eff_chunk = chunk.unwrap_or(if auto_long { 1024 } else { 3072 });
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
                return Ok(Self {
                    backend: Backend::Cuda(runner),
                    tok,
                    model_name,
                    extra_stops,
                });
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (draft_path, n_draft, ctx, chunk, bf16, kv_bf16, _kv_fp8_compat, tp_size, devices_spec);
                bail!(
                    "{} is a HuggingFace safetensors directory; rebuild with `--features cuda` to run on NVIDIA GPUs",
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
                    let model_name = g.meta.get_str("general.name").unwrap_or("lunatic-local").to_string();
                    let is_qwen4 = arch == "qwen4exp";
                    let is_flint = arch == "flint";
                    let is_qwen35 = arch == "qwen35";
                    drop(g);
                    let ctx_usize = ctx as usize;
                    let runner = if is_qwen4 {
                        let eff_nd = if n_draft == usize::MAX { 1 } else { n_draft };
                        let eff_chunk = chunk.unwrap_or(cuda::qwen4::QWEN4_DEFAULT_CHUNK);
                        cuda::CudaEngine::open_qwen4(
                            model,
                            ctx_usize,
                            eff_chunk,
                            eff_nd,
                            None,
                            cuda::PleModePref::from_env(),
                            tp_size,
                            devices_spec,
                        )?
                    } else if is_flint {
                        let def_ch = if tp_size <= 1 {
                            cuda::flint::FLINT_DEFAULT_CHUNK_TP1
                        } else {
                            cuda::flint::FLINT_DEFAULT_CHUNK_TP2
                        };
                        let eff_chunk = chunk.unwrap_or(def_ch);
                        cuda::CudaEngine::open_flint(model, ctx_usize, eff_chunk, tp_size, devices_spec)?
                    } else if is_qwen35 {
                        let eff_nd = if n_draft == usize::MAX { 1 } else { n_draft };
                        let eff_chunk = chunk.unwrap_or(cuda::qwen35::QWEN35_DEFAULT_CHUNK);
                        cuda::CudaEngine::open_qwen35(model, ctx_usize, eff_chunk, eff_nd, tp_size, devices_spec)?
                    } else {
                        let auto_long = tp_size <= 1 && ctx_usize > cuda::runner::AUTO_FP8_KV_CTX_THRESHOLD;
                        let eff_chunk = chunk.unwrap_or(if auto_long { 1024 } else { 2048 });
                        let slots = std::env::var("LUNATIC_SLOTS")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(1);
                        let mut opts = cuda::CudaOpts::fast(n_draft > 0 && draft_path.is_some());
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
                    return Ok(Self {
                        backend: Backend::Cuda(runner),
                        tok,
                        model_name,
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
                let batch_m = if draft_path.is_some() && eff_nd > 0 { eff_nd + 1 } else { 4 };
                let slots = std::env::var("LUNATIC_SLOTS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1);
                let ig = model::inkling_gpu::InklingGpu::new_with_slots(&g, &cfg, &sc, &gpu, ctx, batch_m, slots)?;
                let dspark = if let Some(dp) = draft_path.filter(|_| eff_nd > 0) {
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
                // Qwen4-35B-A3B sweet spot on UMA Vulkan is n_draft=1 (M=2 verify, ~80% accept, ~38 t/s).
                let eff_nd = if n_draft == usize::MAX { 1 } else { n_draft };
                let cfg = model::qwen4::Qwen4Config::from_gguf(&g)?;
                let load_mtp = eff_nd > 0;
                let batch_m = if load_mtp { eff_nd + 1 } else { 1 };
                let q4 = model::qwen4_gpu::Qwen4Gpu::new(&g, &cfg, &sc, &gpu, ctx, batch_m, None, load_mtp)?;
                let mut stops = Vec::new();
                if let Ok(v) = tok.encode("<|im_end|>") {
                    if v.len() == 1 {
                        stops.push(v[0]);
                    }
                }
                (ModelGraph::Qwen4(q4, eff_nd), stops)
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
            } else {
                let cfg = model::Config::from_gguf(&g)?;
                let qg = model::gpu::GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
                (ModelGraph::Qwen(cfg, qg), Vec::new())
            };
            let model_name = g.meta.get_str("general.name").unwrap_or("lunatic-local").to_string();
            return Ok(Self {
                backend: Backend::Vulkan { g, sc, gpu, graph },
                tok,
                model_name,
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
            Backend::Vulkan { .. } => "vulkan".into(),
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
                ModelGraph::Qwen4(q4, nd) => q4.has_mtp && *nd > 0,
                ModelGraph::Flint(_) => false,
                ModelGraph::Inkling(_, ds) => ds.is_some(),
            },
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.has_mtp(),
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
    /// Currently false across all text-only engines; flips to true once Vulkan/CUDA `mmproj` is wired.
    pub fn supports_vision(&self) -> bool {
        false
    }

    /// Prime the GPU-resident prefix cache (no-op on architectures without prefix snapshots).
    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        let _ = prefix;
        #[allow(unreachable_code)]
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { gpu, graph, .. } => match graph {
                ModelGraph::Qwen4(q4, _) => q4.prime_prefix(gpu, prefix),
                ModelGraph::Flint(fl) => fl.prime_prefix(gpu, prefix),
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
        } else if self.is_flint() {
            Self::render_chat_flint(system, messages)
        } else {
            Self::render_chat(system, messages)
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
        let mut count = 0usize;
        let mut s = |t: u32| -> bool {
            count += 1;
            sink(t)
        };
        let _ = (ids, max_new, sample, &mut s);
        #[allow(unreachable_code)]
        {
            match &mut self.backend {
                #[cfg(feature = "vulkan")]
                Backend::Vulkan { g, sc, gpu, graph } => {
                    match graph {
                        ModelGraph::Qwen(_, qg) => {
                            qg.reset_state(gpu)?;
                            qg.reset_draft_kv(gpu)?;
                            let _ = qg.mtp_generate_stream(gpu, g, ids, max_new, sample, &mut s)?;
                        }
                        ModelGraph::Qwen4(q4, nd) => {
                            let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                            let use_mtp = greedy && q4.has_mtp && *nd > 0;
                            let prefix = q4.restore_prefix_or_reset(gpu, ids, use_mtp)?;
                            let suffix = &ids[prefix..];
                            if use_mtp {
                                let _ = q4.generate_stream_mtp(gpu, suffix, max_new, *nd, &mut s)?;
                            } else {
                                let _ = q4.generate_stream(gpu, suffix, max_new, sample, &mut s)?;
                            }
                        }
                        ModelGraph::Flint(fl) => {
                            let prefix = fl.restore_prefix_or_reset(gpu, ids)?;
                            let suffix = &ids[prefix..];
                            let _ = fl.generate_stream(gpu, suffix, max_new, sample, &mut s)?;
                        }
                        ModelGraph::Inkling(ig, dspark) => {
                            ig.reset_state(gpu)?;
                            let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                            if let (true, Some(ds)) = (greedy, dspark.as_mut()) {
                                ds.reset(gpu)?;
                                let _ = ig.generate_stream_spec(gpu, g, ds, ids, max_new, &mut s)?;
                            } else {
                                let _ = ig.generate_stream(gpu, g, ids, max_new, sample, &mut s)?;
                            }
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
                                min_p: 0.0,
                            },
                            seed,
                        )
                    });
                    let sc_ref = cuda_sc.as_ref().map(|(c, seed)| (c, *seed));
                    let _ = runner.chat_stream(ids, max_new, sc_ref, &mut s)?;
                }
                #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
                _ => unreachable!(),
            }
            Ok(count)
        }
    }

    pub fn render_chat(system: Option<&str>, messages: &[(String, String)]) -> String {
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
        s
    }

    pub fn render_chat_flint(system: Option<&str>, messages: &[(String, String)]) -> String {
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
        let effort_str = match reasoning_effort.map(|s| s.trim()) {
            None | Some("none") | Some("0") | Some("0.0") => "0",
            Some("minimal") => "0.1",
            Some("low") => "0.2",
            Some("medium") => "0.7",
            Some("high") => "0.9",
            Some("xhigh") | Some("max") => "0.99",
            Some(other) => other,
        };
        let mut s = String::new();
        if let Some(sys) = system {
            s.push_str("<|message_system|><|content_text|>");
            s.push_str(sys);
            s.push_str("<|end_message|>");
        }
        s.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        s.push_str(effort_str);
        s.push_str("<|end_message|>");
        for (role, content) in messages {
            match role.as_str() {
                "assistant" => {
                    s.push_str("<|message_model|><|content_text|>");
                    s.push_str(content);
                    s.push_str("<|end_message|><|content_model_end_sampling|>");
                }
                "system" => {
                    s.push_str("<|message_system|><|content_text|>");
                    s.push_str(content);
                    s.push_str("<|end_message|>");
                }
                _ => {
                    s.push_str("<|message_user|><|content_text|>");
                    s.push_str(content);
                    s.push_str("<|end_message|>");
                }
            }
        }
        if effort_str == "0" {
            s.push_str(
                "<|message_model|><|content_thinking|>Respond directly.<|end_message|>\
                 <|message_model|><|content_text|>",
            );
        } else {
            s.push_str("<|message_model|><|content_thinking|>");
        }
        s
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
    let extra = if thinking { Vec::new() } else { eng.extra_stops.clone() };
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
    pub max_new: usize,
    pub sample: Option<(SampleCfg, u64)>,
    pub stops: Vec<u32>,
    pub tx: tokio::sync::mpsc::UnboundedSender<u32>,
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

        // Single-request fast path (preserves full DSpark + Suffix speed on greedy `c = 1`;
        // on CUDA `--slots > 1` with `temp > 0`, use continuous-batching slots so late arrivals join immediately!)
        let (q_len, front_is_sampled_cuda) = {
            let q = queue.lock().unwrap();
            let sampled_cuda = {
                #[cfg(feature = "cuda")]
                {
                    matches!(&eng.backend, Backend::Cuda(_))
                        && max_slots > 1
                        && q.front().is_some_and(|r| r.sample.is_some())
                }
                #[cfg(not(feature = "cuda"))]
                {
                    false
                }
            };
            (q.len(), sampled_cuda)
        };
        if q_len == 0 {
            break;
        }
        if max_slots <= 1 || (q_len == 1 && !front_is_sampled_cuda) {
            let item = queue.lock().unwrap().pop_front().unwrap();
            let sample_ref = item.sample.as_ref().map(|(c, s)| (c, *s));
            let stops = item.stops;
            let tx = item.tx;
            let _ = eng.chat_tokens(&item.ids, item.max_new, sample_ref, &mut |t| {
                if stops.contains(&t) {
                    return false;
                }
                tx.send(t).is_ok()
            });
            continue;
        }

        // Multi-slot continuous batching path for InklingGpu!
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan { gpu, graph: ModelGraph::Inkling(ig, _), .. } = &mut eng.backend {
            struct SlotState {
                slot: usize,
                cur_tok: u32,
                pos: u32,
                emitted: usize,
                max_new: usize,
                stops: Vec<u32>,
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
                        let req = q.pop_front().unwrap();
                        if req.ids.is_empty() || req.max_new == 0 || req.ids.len() as u32 + 2 >= ig.ctx {
                            continue;
                        }
                        let sl = free_slots.pop().unwrap();
                        to_admit.push((sl, req));
                    }
                }

                if !to_admit.is_empty() {
                    let mut ok = true;
                    for &(sl, _) in &to_admit {
                        if let Err(e) = ig.reset_seq_slot(gpu, sl) {
                            eprintln!("reset_seq_slot failed: {e:#}");
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let pairs: Vec<(usize, &[u32])> = to_admit.iter().map(|(sl, r)| (*sl, r.ids.as_slice())).collect();
                        match ig.prefill_ragged_slots(gpu, &pairs) {
                            Ok((first_toks, _)) => {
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
                                            tx: req.tx,
                                        });
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("prefill_ragged_slots failed: {e:#}");
                                break;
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
                        eprintln!("step_decode_slots failed: {e:#}");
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
                tx: tokio::sync::mpsc::UnboundedSender<u32>,
            }
            let slot_ctx_cap = runner.slot_ctx_cap();
            let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
            let mut active: Vec<CudaSlotState> = Vec::with_capacity(max_slots);

            loop {
                let mut to_admit: Vec<(usize, QueuedGenReq)> = Vec::new();
                {
                    let mut q = queue.lock().unwrap();
                    while !free_slots.is_empty() && !q.is_empty() {
                        let req = q.pop_front().unwrap();
                        if req.ids.is_empty() || req.max_new == 0 || req.ids.len() + 2 >= slot_ctx_cap {
                            continue;
                        }
                        let sl = free_slots.pop().unwrap();
                        to_admit.push((sl, req));
                    }
                }

                if !to_admit.is_empty() {
                    let mut ok = true;
                    for &(sl, _) in &to_admit {
                        if let Err(e) = runner.reset_seq_slot(sl) {
                            eprintln!("cuda reset_seq_slot({sl}) failed: {e:#}");
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let admit_samples: Vec<Option<(cuda::CudaSampleCfg, u64)>> = to_admit
                            .iter()
                            .enumerate()
                            .map(|(idx, (sl, r))| {
                                r.sample.as_ref().map(|(c, seed)| {
                                    (
                                        cuda::CudaSampleCfg {
                                            temp: c.temp,
                                            top_k: c.top_k as usize,
                                            top_p: c.top_p,
                                            min_p: 0.0,
                                        },
                                        seed.wrapping_add(((*sl as u64 + 1) ^ (idx as u64 * 0x9E37_79B9)).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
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
                                for (((sl, req), tok0), cs) in
                                    to_admit.into_iter().zip(first_toks).zip(admit_samples)
                                {
                                    if req.stops.contains(&tok0) || req.tx.send(tok0).is_err() || req.max_new <= 1 {
                                        free_slots.push(sl);
                                    } else {
                                        let next_cs = cs.map(|(cfg, s)| (cfg, s.wrapping_add(0x9E37_79B9_7F4A_7C15)));
                                        active.push(CudaSlotState {
                                            slot: sl,
                                            cur_tok: tok0,
                                            pos: req.ids.len(),
                                            emitted: 1,
                                            max_new: req.max_new,
                                            sample: next_cs,
                                            stops: req.stops,
                                            tx: req.tx,
                                        });
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("cuda prefill_ragged_slots failed: {e:#}");
                                break;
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

                let preds = match runner.step_batched_slots(&b_slots, &b_toks, &b_pos, &b_samp) {
                    Ok(p) => p,
                    Err(e) => {
                        eprintln!("cuda step_batched_slots failed: {e:#}");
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
                        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    }
                    next_active.push(st);
                }
                active = next_active;
            }
        }
    }
}
