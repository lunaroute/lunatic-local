//! The local Qwen server (M3): /v1/chat/completions + /v1/messages over
//! hyper, one request at a time on the MTP engine.
//!
//! Stateful GPU, stateless protocol: every request resets trunk + draft
//! state, prefills the rendered chat, and generates with MTP (greedy) or
//! accept-boundary sampling (temperature > 0).

use anyhow::Result;
use model::gpu::GpuDecode;
use model::sample::SampleCfg;
use model::Config;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub mod http;
use tokenizer::Tokenizer;

pub struct Engine {
    pub g: gguf::Gguf,
    pub cfg: Config,
    sc: sidecar::Sidecar,
    pub gpu: vk::Gpu,
    pub graph: GpuDecode,
    pub tok: Arc<Tokenizer>,
}

impl Engine {
    pub fn open(model: &Path, ctx: u32) -> Result<Self> {
        let g = gguf::Gguf::open(model)?;
        let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
        let cfg = Config::from_gguf(&g)?;
        let gpu = vk::Gpu::new()?;
        let graph = GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
        let tok = Arc::new(Tokenizer::from_gguf(&g)?);
        Ok(Self { g, cfg, sc, gpu, graph, tok })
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
        // per-request reset: trunk SSM/conv/KV + the draft's own KV
        self.graph.reset_state(&self.gpu)?;
        self.graph.reset_draft_kv(&self.gpu)?;
        let n = ids.len();
        let mut count = 0usize;
        let mut s = &mut |t: u32| -> bool {
            count += 1;
            sink(t)
        };
        let (out, ..) = self
            .graph
            .mtp_generate_stream(&self.gpu, &self.g, ids, max_new, sample, &mut s)?;
        let _ = out;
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
    let prompt = Engine::render_chat(req.system.as_deref(), &req.messages);
    let ids = eng.tok.encode(&prompt)?;
    let eos = eng.tok.eos();
    let max = req.max_new;
    let sample = req.sample.as_ref().map(|(c, s)| (c, *s));
    eng.chat_tokens(&ids, max, sample, &mut |t| {
        if t == eos {
            return false;
        }
        tx.send(t).is_ok()
    })
}
