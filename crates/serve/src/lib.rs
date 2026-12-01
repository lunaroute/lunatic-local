//! The local inference server (**lunatic local**): /v1/chat/completions +
//! /v1/messages over hyper, one request at a time, supporting both Qwen3.5 (MTP)
//! and Inkling 2 Mini (`inkling2_loop`) automatically by `general.architecture`.

use anyhow::Result;
use model::dspark::DsparkConfig;
use model::dspark_gpu::DsparkGpu;
use model::gpu::GpuDecode;
use model::inkling::InklingConfig;
use model::inkling_gpu::InklingGpu;
use model::sample::SampleCfg;
use model::Config;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub mod http;
use tokenizer::Tokenizer;

pub enum ModelGraph {
    Qwen(Config, GpuDecode),
    Inkling(InklingGpu, Option<DsparkGpu>),
}

pub struct Engine {
    pub g: gguf::Gguf,
    sc: sidecar::Sidecar,
    pub gpu: vk::Gpu,
    pub graph: ModelGraph,
    pub tok: Arc<Tokenizer>,
    pub model_name: String,
    extra_stops: Vec<u32>,
}

impl Engine {
    pub fn open(model: &Path, ctx: u32) -> Result<Self> {
        Self::open_with_draft(model, None, 3, ctx)
    }

    pub fn open_with_draft(model: &Path, draft_path: Option<&Path>, n_draft: usize, ctx: u32) -> Result<Self> {
        let g = gguf::Gguf::open(model)?;
        let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
        let gpu = vk::Gpu::new()?;
        let tok = Arc::new(Tokenizer::from_gguf(&g)?);
        let arch = g.meta.get_str("general.architecture").unwrap_or("qwen35");
        let (graph, extra_stops) = if arch == "inkling2_loop" {
            let cfg = InklingConfig::from_gguf(&g)?;
            let batch_m = if draft_path.is_some() { n_draft + 1 } else { 4 };
            let ig = InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, ctx, batch_m)?;
            let dspark = if let Some(dp) = draft_path {
                let gd = gguf::Gguf::open(dp)?;
                let dcfg = DsparkConfig::from_gguf(&gd)?;
                Some(DsparkGpu::new(&gd, &dcfg, &ig, &gpu, ctx, n_draft)?)
            } else {
                None
            };
            let mut stops = Vec::new();
            if let Ok(v) = tok.encode("<|end_message|>") {
                if v.len() == 1 { stops.push(v[0]); }
            }
            (ModelGraph::Inkling(ig, dspark), stops)
        } else {
            let cfg = Config::from_gguf(&g)?;
            let qg = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
            (ModelGraph::Qwen(cfg, qg), Vec::new())
        };
        let model_name = g.meta.get_str("general.name").unwrap_or("lunatic-local").to_string();
        Ok(Self { g, sc, gpu, graph, tok, model_name, extra_stops })
    }

    pub fn is_inkling(&self) -> bool {
        matches!(self.graph, ModelGraph::Inkling(_, _))
    }

    pub fn is_stop_token(&self, t: u32) -> bool {
        t == self.tok.eos() || self.extra_stops.contains(&t)
    }

    pub fn render_for_model(&self, system: Option<&str>, messages: &[(String, String)]) -> String {
        if self.is_inkling() {
            Self::render_chat_inkling(system, messages)
        } else {
            Self::render_chat(system, messages)
        }
    }

    /// one request: reset, prefill ids, generate up to max_new tokens.
    /// the sink receives each token id; returning false stops (eos,
    /// max tokens, or client disconnect). Returns the token count.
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
        match &mut self.graph {
            ModelGraph::Qwen(_, graph) => {
                graph.reset_state(&self.gpu)?;
                graph.reset_draft_kv(&self.gpu)?;
                let _ = graph.mtp_generate_stream(&self.gpu, &self.g, ids, max_new, sample, &mut s)?;
            }
            ModelGraph::Inkling(graph, dspark) => {
                graph.reset_state(&self.gpu)?;
                let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                if let (true, Some(ds)) = (greedy, dspark.as_mut()) {
                    ds.reset(&self.gpu)?;
                    let _ = graph.generate_stream_spec(&self.gpu, &self.g, ds, ids, max_new, &mut s)?;
                } else {
                    let _ = graph.generate_stream(&self.gpu, &self.g, ids, max_new, sample, &mut s)?;
                }
            }
        }
        let _ = &self.sc;
        Ok(count)
    }

    /// render the qwen3 chat shape (system + alternating turns + assistant
    /// generation prompt). v1: text-only messages, no tools.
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

    /// render Inkling 2 chat shape (matches GGUF `tokenizer.chat_template`, effort=0 direct text).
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

/// shared request options both dialects reduce to
pub struct GenReq {
    pub messages: Vec<(String, String)>,
    pub system: Option<String>,
    pub max_new: usize,
    pub sample: Option<(SampleCfg, u64)>,
    pub stream: bool,
}

pub type SharedEngine = Arc<Mutex<Engine>>;

/// generate on the engine (locking it for the whole request — the
/// one-slot design), forwarding token ids to `tx`. the sink stops on
/// eos, max tokens, or a dropped receiver (client disconnect).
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
