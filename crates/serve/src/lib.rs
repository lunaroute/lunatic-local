//! The `lunatic-local` inference server: `/v1/chat/completions` +
//! `/v1/messages` over hyper, one request at a time, auto-detecting model
//! architecture and backend (`.gguf` -> Vulkan, HF checkpoint dir -> CUDA).

#[cfg(not(all(feature = "vulkan", feature = "cuda")))]
use anyhow::bail;
use anyhow::Result;
use model::sample::SampleCfg;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizer::Tokenizer;

pub mod http;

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
    Cuda(cuda::InklingCuda),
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
        if model.is_dir() {
            #[cfg(feature = "cuda")]
            {
                let _ = draft_path;
                let tok = Arc::new(Tokenizer::from_hf_dir(model)?);
                let ctx_usize = ctx as usize;
                let auto_long = ctx_usize > cuda::runner::AUTO_FP8_KV_CTX_THRESHOLD;
                let eff_chunk = chunk.unwrap_or(if auto_long { 1024 } else { 4096 });
                let mut opts = cuda::CudaOpts::fast(n_draft > 0);
                if bf16 {
                    opts.fp8_dense_in = false;
                    opts.fp8_unembed = false;
                    opts.fp8_mtp = false;
                    opts.fp8_prefill_attn_auto = false;
                }
                if kv_bf16 {
                    opts.kv_fp8 = false;
                    opts.fp8_prefill_attn_auto = false;
                }
                let runner = cuda::InklingCuda::open_with_cuda_opts(model, ctx_usize, eff_chunk, opts)?;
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
                let _ = (draft_path, n_draft, ctx, chunk, bf16, kv_bf16, _kv_fp8_compat);
                bail!(
                    "{} is a HuggingFace safetensors directory; rebuild with `--features cuda` to run on NVIDIA GPUs",
                    model.display()
                );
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
                let ig = model::inkling_gpu::InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, ctx, batch_m)?;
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
            let _ = (draft_path, n_draft, ctx, chunk, bf16, kv_bf16, _kv_fp8_compat);
            bail!(
                "{} is a GGUF file; rebuild with `--features vulkan` (default) to serve GGUF models",
                model.display()
            );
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
            Backend::Cuda(_) => true,
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn is_flint(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph, .. } => matches!(graph, ModelGraph::Flint(_)),
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => false,
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn is_stop_token(&self, t: u32) -> bool {
        t == self.tok.eos() || self.extra_stops.contains(&t)
    }

    pub fn render_for_model(&self, system: Option<&str>, messages: &[(String, String)]) -> String {
        if self.is_inkling() {
            Self::render_chat_inkling(system, messages)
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
                    runner.reset()?;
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
                    let _ = runner.generate_stream(ids, max_new, sc_ref, &mut s)?;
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
        let mut s = String::new();
        if let Some(sys) = system {
            s.push_str("<|message_system|><|content_text|>");
            s.push_str(sys);
            s.push_str("<|end_message|>");
        }
        s.push_str("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>");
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
        s.push_str("<|message_model|><|content_text|>");
        s
    }
}

pub struct GenReq {
    pub messages: Vec<(String, String)>,
    pub system: Option<String>,
    pub max_new: usize,
    pub sample: Option<(SampleCfg, u64)>,
    pub stream: bool,
}

pub type SharedEngine = Arc<Mutex<Engine>>;

pub fn run_generation(
    engine: &SharedEngine,
    req: &GenReq,
    tx: tokio::sync::mpsc::UnboundedSender<u32>,
) -> Result<usize> {
    let mut eng = engine.lock().unwrap();
    let prompt = eng.render_for_model(req.system.as_deref(), &req.messages);
    let ids = eng.tok.encode(&prompt)?;
    let eos = eng.tok.eos();
    let extra = eng.extra_stops.clone();
    let max = req.max_new;
    let sample = req.sample.as_ref().map(|(c, s)| (c, *s));
    eng.chat_tokens(&ids, max, sample, &mut |t| {
        if t == eos || extra.contains(&t) {
            return false;
        }
        tx.send(t).is_ok()
    })
}
