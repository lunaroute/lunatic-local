//! Single-GPU and PCIe `TP=2` runner wrapper for `NemotronHCuda`.
//!
//! Both ranks execute the same decode/prefill kernel sequence; each block's row-parallel
//! partial output is summed with the existing host-mapped F32 AllReduce ring (`tpn_push_sum_f32`).

use anyhow::{bail, Context as _, ensure, Result};
use gguf::Gguf;
use sidecar::Sidecar;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::glimmer_q4k::GlimmerTpComm;
use crate::nemotron_h::{NemotronHCuda, NhTpConfig};
use crate::runner::{CudaSampleCfg, CudaSpecStats};
use crate::runtime::{Context, Device};

struct GateState {
    decisions: Vec<bool>,
    aborted: bool,
}

struct StopGate {
    state: Mutex<GateState>,
    cv: Condvar,
}

impl StopGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(GateState { decisions: Vec::new(), aborted: false }),
            cv: Condvar::new(),
        })
    }
    fn decide(&self, step: usize, cont: bool) {
        let mut g = self.state.lock().unwrap();
        while g.decisions.len() < step {
            g = self.cv.wait(g).unwrap();
        }
        if g.decisions.len() == step {
            g.decisions.push(cont);
        }
        self.cv.notify_all();
    }
    fn wait(&self, step: usize) -> bool {
        let mut g = self.state.lock().unwrap();
        loop {
            if g.aborted {
                return false;
            }
            if let Some(&c) = g.decisions.get(step) {
                return c;
            }
            g = self.cv.wait(g).unwrap();
        }
    }
    fn abort(&self) {
        let mut g = self.state.lock().unwrap();
        g.aborted = true;
        self.cv.notify_all();
    }
}

enum NhCmd {
    Shutdown,
    Reset,
    Prefill { ids: Vec<u32>, with_mtp: bool },
    VerifyBatch { toks: Vec<u32>, pos0: usize },
    StepM1 { tok: u32, pos: usize },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    EvalLogitsBatch { prefix: Vec<u32>, suffixes: Vec<Vec<u32>> },
    EvalMtpAfterPrompt { prompt: Vec<u32>, next_tok: u32 },
    PrimePrefix { prefix: Vec<u32>, allow_exact: bool },
    RestorePrefixOrReset { prompt: Vec<u32>, allow_exact: bool, need_mtp: bool },
    SavePrefixCkpt,
    Generate {
        prompt: Vec<u32>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        use_spec: bool,
        prediction: Option<Vec<u32>>,
        shadow_views: Vec<Vec<u32>>,
        gate: Arc<StopGate>,
    },
}

enum NhAck {
    Ok,
    U32(u32),
    Usize(usize),
    VecU32(Vec<u32>),
    Logits(Vec<f32>),
    LogitsBatch(Vec<Vec<f32>>, usize),
    Err(String),
}

impl NhAck {
    fn ok(self) -> Result<()> {
        match self {
            NhAck::Ok => Ok(()),
            NhAck::Err(e) => bail!("Nemotron TP rank 1 error: {e}"),
            _ => bail!("unexpected Nemotron TP ack"),
        }
    }
    fn u32(self) -> Result<u32> {
        match self {
            NhAck::U32(v) => Ok(v),
            NhAck::Err(e) => bail!("Nemotron TP rank 1 error: {e}"),
            _ => bail!("unexpected Nemotron TP ack (expected u32)"),
        }
    }
    fn usize(self) -> Result<usize> {
        match self {
            NhAck::Usize(v) => Ok(v),
            NhAck::Err(e) => bail!("Nemotron TP rank 1 error: {e}"),
            _ => bail!("unexpected Nemotron TP ack (expected usize)"),
        }
    }
    fn vec_u32(self) -> Result<Vec<u32>> {
        match self {
            NhAck::VecU32(v) => Ok(v),
            NhAck::Err(e) => bail!("Nemotron TP rank 1 error: {e}"),
            _ => bail!("unexpected Nemotron TP ack (expected Vec<u32>)"),
        }
    }
    fn logits(self) -> Result<Vec<f32>> {
        match self {
            NhAck::Logits(v) => Ok(v),
            NhAck::Err(e) => bail!("Nemotron TP rank 1 error: {e}"),
            _ => bail!("unexpected Nemotron TP ack (expected logits)"),
        }
    }
    fn logits_batch(self) -> Result<(Vec<Vec<f32>>, usize)> {
        match self {
            NhAck::LogitsBatch(v, h) => Ok((v, h)),
            NhAck::Err(e) => bail!("Nemotron TP rank 1 error: {e}"),
            _ => bail!("unexpected Nemotron TP ack (expected logits batch)"),
        }
    }
}

enum NhInner {
    Tp1(Box<NemotronHCuda>),
    Tp2 {
        rank0: Box<NemotronHCuda>,
        cmd_tx: mpsc::SyncSender<NhCmd>,
        ack_rx: mpsc::Receiver<NhAck>,
        worker: Option<JoinHandle<()>>,
        worker_done: mpsc::Receiver<()>,
        _comm: GlimmerTpComm,
        dev_names: [String; 2],
    },
}

pub struct NemotronHRunner {
    pub has_mtp: bool,
    pub ctx_cap: usize,
    pub last_prefix_hit: usize,
    inner: NhInner,
}

impl NemotronHRunner {
    pub fn open_default(
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
        load_mtp: bool,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        let nh = NemotronHCuda::open_default(g, sc, ctx_len, chunk, ext_mtp, load_mtp, device_ordinal)?;
        Ok(Self {
            has_mtp: nh.has_mtp,
            ctx_cap: nh.ctx_cap,
            last_prefix_hit: 0,
            inner: NhInner::Tp1(Box::new(nh)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_tp2(
        devices: [Device; 2],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
        load_mtp: bool,
    ) -> Result<Self> {
        let cfg = model::nemotron_h::NemotronHConfig::from_gguf(g)?;
        let e = cfg.n_embd as usize;
        let syncs_per_step = cfg.n_trunk_layers as i32 + 4;
        let ctxs = [Context::primary(&devices[0])?, Context::primary(&devices[1])?];
        let bulk_slot = chunk.max(16).saturating_mul(e).max(128);
        let small_slot = if crate::runner::env_flag("NH_TP_F32") {
            bulk_slot
        } else {
            16usize.saturating_mul(e).max(128)
        };
        let comm = GlimmerTpComm::open(&ctxs, small_slot, bulk_slot, syncs_per_step)?;
        let ep0 = comm.endpoints[0].clone();
        let ep1 = comm.endpoints[1].clone();
        let vocab_gather = crate::nemotron_h::SharedVocabGather::new(2, cfg.vocab_size as usize);
        drop(ctxs);
        let rank0 = NemotronHCuda::open_on_device_tp(
            devices[0], g, sc, ctx_len, chunk, ext_mtp, load_mtp,
            Some(NhTpConfig { rank: 0, n_ranks: 2, ep: ep0, syncs_per_step, vocab_gather: vocab_gather.clone() }),
        )?;
        // Open rank 1 from a fresh sidecar mapping so page-cache warm-up is shared cleanly.
        let sc1 = Sidecar::open(sc.path())?;
        let rank1 = NemotronHCuda::open_on_device_tp(
            devices[1], g, &sc1, ctx_len, chunk, ext_mtp, load_mtp,
            Some(NhTpConfig { rank: 1, n_ranks: 2, ep: ep1, syncs_per_step, vocab_gather }),
        )?;
        let dev_names = [rank0.device_name(), rank1.device_name()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<NhCmd>(4);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<NhAck>(4);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
        let worker = std::thread::Builder::new()
            .name("lunatic-nemotron-tp-rank1".into())
            .spawn(move || {
                let mut rank1 = rank1;
                while let Ok(cmd) = cmd_rx.recv() {
                    let ack: NhAck = match cmd {
                        NhCmd::Shutdown => break,
                        NhCmd::Reset => match rank1.reset() {
                            Ok(()) => NhAck::Ok,
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::Prefill { ids, with_mtp } => match rank1.prefill(&ids, with_mtp) {
                            Ok(t) => NhAck::U32(t),
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::VerifyBatch { toks, pos0 } => match rank1.verify_batch(&toks, pos0) {
                            Ok(v) => NhAck::VecU32(v),
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::StepM1 { tok, pos } => match rank1.step_m1(tok, pos) {
                            Ok(t) => NhAck::U32(t),
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::StepLogits { tok, pos } => match rank1.step_logits(tok, pos) {
                            Ok((t, l)) => NhAck::Logits({ let _ = t; l }),
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::EvalLogits { ids } => match rank1.eval_logits(&ids) {
                            Ok((l, h)) => NhAck::LogitsBatch(vec![l], h),
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::EvalMtpAfterPrompt { prompt, next_tok } => {
                            match rank1.eval_mtp_after_prompt(&prompt, next_tok) {
                                Ok(l) => NhAck::Logits(l),
                                Err(e) => NhAck::Err(format!("{e:#}")),
                            }
                        }
                        NhCmd::EvalLogitsBatch { prefix, suffixes } => {
                            let views: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();
                            match rank1.eval_logits_batch(&prefix, &views) {
                                Ok((v, h)) => NhAck::LogitsBatch(v, h),
                                Err(e) => NhAck::Err(format!("{e:#}")),
                            }
                        }
                        NhCmd::PrimePrefix { prefix, allow_exact } => match rank1.prime_prefix(&prefix, allow_exact) {
                            Ok(h) => NhAck::Usize(h),
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::RestorePrefixOrReset { prompt, allow_exact, need_mtp } => {
                            match rank1.restore_prefix_or_reset(&prompt, allow_exact, need_mtp) {
                                Ok(h) => NhAck::Usize(h),
                                Err(e) => NhAck::Err(format!("{e:#}")),
                            }
                        }
                        NhCmd::SavePrefixCkpt => match rank1.save_prefix_ckpt() {
                            Ok(()) => NhAck::Ok,
                            Err(e) => NhAck::Err(format!("{e:#}")),
                        },
                        NhCmd::Generate { prompt, max_new, sample, use_spec, prediction, shadow_views, gate } => {
                            let gate1 = gate;
                            let mut step1 = 0usize;
                            let mut sink1 = |_tok: u32| -> bool {
                                let c = gate1.wait(step1);
                                step1 += 1;
                                c
                            };
                            let sample_ref = sample.as_ref().map(|(c, s)| (c, *s));
                            let res = rank1.generate_stream_with_burst(
                                &prompt,
                                max_new,
                                sample_ref,
                                use_spec,
                                prediction.as_deref(),
                                &shadow_views,
                                &mut sink1,
                            );
                            match res {
                                Ok(_) => NhAck::Ok,
                                Err(e) => NhAck::Err(format!("{e:#}")),
                            }
                        }
                    };
                    if ack_tx.send(ack).is_err() {
                        break;
                    }
                }
                let _ = done_tx.send(());
            })
            .context("spawn Nemotron TP rank 1 worker")?;
        Ok(Self {
            has_mtp: rank0.has_mtp,
            ctx_cap: rank0.ctx_cap,
            last_prefix_hit: 0,
            inner: NhInner::Tp2 {
                rank0: Box::new(rank0),
                cmd_tx,
                ack_rx,
                worker: Some(worker),
                worker_done: done_rx,
                _comm: comm,
                dev_names,
            },
        })
    }

    pub fn backend_summary(&self) -> String {
        match &self.inner {
            NhInner::Tp1(r) => r.backend_summary(),
            NhInner::Tp2 { rank0, dev_names, .. } => format!(
                "cuda TP=2 ({}), {} {}, kv=f16",
                dev_names.join(" + "),
                rank0.cfg.arch,
                if rank0.has_mtp { "mtp+burst" } else { "burst" }
            ),
        }
    }

    pub fn trained_ctx_len(&self) -> usize {
        match &self.inner {
            NhInner::Tp1(r) => r.cfg.ctx_len as usize,
            NhInner::Tp2 { rank0, .. } => rank0.cfg.ctx_len as usize,
        }
    }

    pub fn device_names(&self) -> Vec<String> {
        match &self.inner {
            NhInner::Tp1(r) => vec![r.device_name()],
            NhInner::Tp2 { dev_names, .. } => dev_names.to_vec(),
        }
    }

    pub fn device_name(&self) -> String {
        self.device_names().join(" + ")
    }

    pub fn vram_used_bytes(&self) -> usize {
        match &self.inner {
            NhInner::Tp1(r) => r.vram_used_bytes(),
            NhInner::Tp2 { rank0, .. } => rank0.vram_used_bytes(),
        }
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.step_logits(tok, pos),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::StepLogits { tok, pos })?;
                let r = rank0.step_logits(tok, pos);
                let a = Self::wait_ack(ack_rx)?;
                let (t, l) = r?;
                let l1 = a.logits()?;
                ensure!(l1.len() == l.len(), "Nemotron TP step logits length mismatch");
                Ok((t, l))
            }
        }
    }

    pub fn eval_mtp_after_prompt(&mut self, prompt: &[u32], next_tok: u32) -> Result<Vec<f32>> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.eval_mtp_after_prompt(prompt, next_tok),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::EvalMtpAfterPrompt { prompt: prompt.to_vec(), next_tok })?;
                let r = rank0.eval_mtp_after_prompt(prompt, next_tok);
                let a = Self::wait_ack(ack_rx)?;
                let l = r?;
                let l1 = a.logits()?;
                ensure!(l1.len() == l.len(), "Nemotron TP MTP logits length mismatch");
                Ok(l)
            }
        }
    }

    fn wait_ack(ack_rx: &mpsc::Receiver<NhAck>) -> Result<NhAck> {
        ack_rx.recv().context("Nemotron TP rank 1 disconnected")
    }

    pub fn reset(&mut self) -> Result<()> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.reset(),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::Reset)?;
                let r = rank0.reset();
                let a = Self::wait_ack(ack_rx)?.ok();
                self.last_prefix_hit = 0;
                r?;
                a
            }
        }
    }

    pub fn prime_prefix(&mut self, prefix: &[u32], allow_exact: bool) -> Result<usize> {
        match &mut self.inner {
            NhInner::Tp1(r) => {
                let h = r.prime_prefix(prefix, allow_exact)?;
                self.last_prefix_hit = r.last_prefix_hit;
                Ok(h)
            }
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::PrimePrefix { prefix: prefix.to_vec(), allow_exact })?;
                let r = rank0.prime_prefix(prefix, allow_exact);
                let a = Self::wait_ack(ack_rx)?;
                let h = r?;
                let h1 = a.usize()?;
                ensure!(h == h1, "Nemotron TP prefix hit mismatch {h} vs {h1}");
                self.last_prefix_hit = rank0.last_prefix_hit;
                Ok(h)
            }
        }
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        match &mut self.inner {
            NhInner::Tp1(r) => {
                let out = r.eval_logits(ids)?;
                self.last_prefix_hit = r.last_prefix_hit;
                Ok(out)
            }
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::EvalLogits { ids: ids.to_vec() })?;
                let r = rank0.eval_logits(ids);
                let a = Self::wait_ack(ack_rx)?;
                let (l, h) = r?;
                let (l1, h1) = a.logits_batch()?;
                ensure!(l1.len() == 1 && !l1.is_empty(), "Nemotron TP rank 1 returned no logits");
                let _ = h1;
                self.last_prefix_hit = rank0.last_prefix_hit;
                Ok((l, h))
            }
        }
    }

    pub fn eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.eval_logits_batch(prefix, suffixes),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::EvalLogitsBatch {
                    prefix: prefix.to_vec(),
                    suffixes: suffixes.iter().map(|s| s.to_vec()).collect(),
                })?;
                let r = rank0.eval_logits_batch(prefix, suffixes);
                let a = Self::wait_ack(ack_rx)?;
                let out = r?;
                let (v1, _h1) = a.logits_batch()?;
                ensure!(v1.len() == out.0.len(), "Nemotron TP batch result count mismatch");
                self.last_prefix_hit = rank0.last_prefix_hit;
                Ok(out)
            }
        }
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32], allow_exact: bool, need_mtp: bool) -> Result<usize> {
        match &mut self.inner {
            NhInner::Tp1(r) => {
                let h = r.restore_prefix_or_reset(prompt, allow_exact, need_mtp)?;
                self.last_prefix_hit = r.last_prefix_hit;
                Ok(h)
            }
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::RestorePrefixOrReset {
                    prompt: prompt.to_vec(),
                    allow_exact,
                    need_mtp,
                })?;
                let r = rank0.restore_prefix_or_reset(prompt, allow_exact, need_mtp);
                let a = Self::wait_ack(ack_rx)?;
                let h = r?;
                let h1 = a.usize()?;
                ensure!(h == h1, "Nemotron TP restore hit mismatch {h} vs {h1}");
                self.last_prefix_hit = rank0.last_prefix_hit;
                Ok(h)
            }
        }
    }

    pub fn prefill(&mut self, ids: &[u32], with_mtp: bool) -> Result<u32> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.prefill(ids, with_mtp),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::Prefill { ids: ids.to_vec(), with_mtp })?;
                let r = rank0.prefill(ids, with_mtp);
                let a = Self::wait_ack(ack_rx)?;
                let t = r?;
                let t1 = a.u32()?;
                ensure!(t == t1, "Nemotron TP prefill token mismatch {t} vs {t1}");
                Ok(t)
            }
        }
    }

    pub fn verify_batch(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.verify_batch(toks, pos0),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::VerifyBatch { toks: toks.to_vec(), pos0 })?;
                let r = rank0.verify_batch(toks, pos0);
                let a = Self::wait_ack(ack_rx)?;
                let v = r?;
                let v1 = a.vec_u32()?;
                ensure!(v == v1, "Nemotron TP verify mismatch");
                Ok(v)
            }
        }
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.step_m1(tok, pos),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::StepM1 { tok, pos })?;
                let r = rank0.step_m1(tok, pos);
                let a = Self::wait_ack(ack_rx)?;
                let t = r?;
                let t1 = a.u32()?;
                ensure!(t == t1, "Nemotron TP step token mismatch {t} vs {t1}");
                Ok(t)
            }
        }
    }

    pub fn read_logits(&self) -> Result<Vec<f32>> {
        match &self.inner {
            NhInner::Tp1(r) => r.read_logits(),
            NhInner::Tp2 { rank0, .. } => rank0.read_logits(),
        }
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        use_spec: bool,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        self.generate_stream_with_burst(prompt, max_new, sample, use_spec, None, &[], sink)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_burst(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        use_spec: bool,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.generate_stream_with_burst(
                prompt,
                max_new,
                sample,
                use_spec,
                prediction_tokens,
                shadow_views,
                sink,
            ),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                let gate = StopGate::new();
                cmd_tx.send(NhCmd::Generate {
                    prompt: prompt.to_vec(),
                    max_new,
                    sample: sample.map(|(c, s)| (*c, s)),
                    use_spec,
                    prediction: prediction_tokens.map(|p| p.to_vec()),
                    shadow_views: shadow_views.to_vec(),
                    gate: gate.clone(),
                })?;
                let gate0 = gate.clone();
                let mut step0 = 0usize;
                let mut wrapped = |tok: u32| -> bool {
                    let cont = sink(tok);
                    gate0.decide(step0, cont);
                    step0 += 1;
                    cont
                };
                let res = rank0.generate_stream_with_burst(
                    prompt,
                    max_new,
                    sample,
                    use_spec,
                    prediction_tokens,
                    shadow_views,
                    &mut wrapped,
                );
                let out = match res {
                    Ok(v) => v,
                    Err(e) => {
                        gate.abort();
                        return Err(e);
                    }
                };
                Self::wait_ack(ack_rx)?.ok()?;
                self.last_prefix_hit = rank0.last_prefix_hit;
                Ok(out)
            }
        }
    }

    pub fn save_prefix_ckpt(&mut self) -> Result<()> {
        match &mut self.inner {
            NhInner::Tp1(r) => r.save_prefix_ckpt(),
            NhInner::Tp2 { rank0, cmd_tx, ack_rx, .. } => {
                cmd_tx.send(NhCmd::SavePrefixCkpt)?;
                let r = rank0.save_prefix_ckpt();
                let a = Self::wait_ack(ack_rx)?.ok();
                r?;
                a
            }
        }
    }
}

impl Drop for NemotronHRunner {
    fn drop(&mut self) {
        if let NhInner::Tp2 { cmd_tx, worker, worker_done, .. } = &mut self.inner {
            let _ = cmd_tx.send(NhCmd::Shutdown);
            if worker_done.recv_timeout(std::time::Duration::from_secs(2)).is_ok() {
                if let Some(h) = worker.take() {
                    let _ = h.join();
                }
            } else {
                worker.take();
            }
        }
    }
}
