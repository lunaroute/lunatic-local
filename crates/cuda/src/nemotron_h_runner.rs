//! Single-GPU and PCIe `TP=2` runner wrapper for `NemotronHCuda`.
//!
//! Both ranks execute the same decode/prefill kernel sequence; each block's row-parallel
//! partial output is summed with the existing host-mapped F32 AllReduce ring (`tpn_push_sum_f32`).

use anyhow::{bail, Context as _, ensure, Result};
use gguf::Gguf;
use serde::{Deserialize, Serialize};
use sidecar::Sidecar;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::cluster::{
    ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind, ClusterHandshake, ClusterMaster,
    ClusterPeerLost, PeerSpec, DEFAULT_SHUTDOWN_TIMEOUT,
};
use crate::engine::{resolve_cluster_path, ClusterPeerWatch, TpTokenGate};
use crate::glimmer_q4k::GlimmerTpComm;
use crate::nemotron_h::{NemotronHCuda, NhTpConfig, SharedVocabGather};
use crate::rdma_proxy::RdmaMailbox;
use crate::runner::{CudaSampleCfg, CudaSpecStats};
use crate::runtime::{Context, Device};

#[derive(Serialize, Deserialize)]
struct NhClusterOpts {
    force_f32_ar: bool,
    load_mtp: bool,
    allow_mtp: bool,
    allow_burst: bool,
    small_slot: usize,
    bulk_slot: usize,
    syncs_per_step: i32,
    dma_min_bytes: usize,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct NhSampleWire {
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    presence_penalty: f32,
}

impl From<CudaSampleCfg> for NhSampleWire {
    fn from(c: CudaSampleCfg) -> Self {
        Self {
            temp: c.temp,
            top_k: c.top_k,
            top_p: c.top_p,
            min_p: c.min_p,
            presence_penalty: c.presence_penalty,
        }
    }
}

impl From<NhSampleWire> for CudaSampleCfg {
    fn from(w: NhSampleWire) -> Self {
        Self {
            temp: w.temp,
            top_k: w.top_k,
            top_p: w.top_p,
            min_p: w.min_p,
            presence_penalty: w.presence_penalty,
        }
    }
}

#[derive(Serialize, Deserialize)]
enum NhRpcReq {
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
    ReadLogits,
    Generate {
        prompt: Vec<u32>,
        max_new: usize,
        sample: Option<(NhSampleWire, u64)>,
        use_spec: bool,
        allow_mtp: bool,
        allow_burst: bool,
        prediction: Option<Vec<u32>>,
        shadow_views: Vec<Vec<u32>>,
        gate_epoch: u64,
    },
}

#[derive(Serialize, Deserialize)]
enum NhRpcResp {
    Ok,
    U32(u32),
    Usize(usize),
    VecU32(Vec<u32>),
    LogitsLen(usize),
    LogitsBatchMeta { count: usize, hit: usize },
}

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
    Tp2Cluster {
        rank0: Box<NemotronHCuda>,
        master: Arc<Mutex<ClusterMaster>>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        peer_watch: Option<ClusterPeerWatch>,
        comm: Arc<GlimmerTpComm>,
        dev_names: [String; 2],
        shut_down: bool,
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
        let force_f32_ar = crate::runner::env_flag("NH_TP_F32");
        let allow_mtp = !crate::runner::env_flag("NH_NO_MTP");
        let allow_burst = !crate::runner::env_flag("LUNATIC_NO_BURST") && model::suffix::suffix_enabled();
        let small_slot = if force_f32_ar {
            bulk_slot
        } else {
            16usize.saturating_mul(e).max(128)
        };
        let comm = GlimmerTpComm::open(&ctxs, small_slot, bulk_slot, syncs_per_step)?;
        let ep0 = comm.endpoints[0].clone();
        let ep1 = comm.endpoints[1].clone();
        let vocab_gather = SharedVocabGather::new(2, cfg.vocab_size as usize);
        drop(ctxs);
        let rank0 = NemotronHCuda::open_on_device_tp(
            devices[0], g, sc, ctx_len, chunk, ext_mtp, load_mtp,
            Some(NhTpConfig { rank: 0, n_ranks: 2, ep: ep0, syncs_per_step, vocab_gather: vocab_gather.clone(), force_f32_ar, allow_mtp, allow_burst }),
        )?;
        // Open rank 1 from a fresh sidecar mapping so page-cache warm-up is shared cleanly.
        let sc1 = Sidecar::open(sc.path())?;
        let rank1 = NemotronHCuda::open_on_device_tp(
            devices[1], g, &sc1, ctx_len, chunk, ext_mtp, load_mtp,
            Some(NhTpConfig { rank: 1, n_ranks: 2, ep: ep1, syncs_per_step, vocab_gather, force_f32_ar, allow_mtp, allow_burst }),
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

    /// Open a 2-node RoCEv2 RDMA `TP=2` `NemotronHRunner` (Nano-4B, Lightning-30B, Super-120B, incl. MTP).
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        device: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
        load_mtp: bool,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let cfg = model::nemotron_h::NemotronHConfig::from_gguf(g)?;
        let e = cfg.n_embd as usize;
        let syncs_per_step = cfg.n_trunk_layers as i32 + 4;
        let bulk_slot = chunk.max(16).saturating_mul(e).max(128);
        let force_f32_ar = crate::runner::env_flag("NH_TP_F32");
        let allow_mtp = !crate::runner::env_flag("NH_NO_MTP");
        let allow_burst = !crate::runner::env_flag("LUNATIC_NO_BURST") && model::suffix::suffix_enabled();
        let small_slot = if force_f32_ar {
            bulk_slot
        } else {
            16usize.saturating_mul(e).max(128)
        };
        let dma_min_bytes: usize = std::env::var("LUNATIC_GLIMMER_DMA_MIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(96 * 1024);

        let model_abs = resolve_cluster_path(&g.path)?.to_string_lossy().into_owned();
        let draft_abs = match ext_mtp {
            Some((mg, _)) => Some(resolve_cluster_path(&mg.path)?.to_string_lossy().into_owned()),
            None => None,
        };
        let opts = NhClusterOpts {
            force_f32_ar,
            load_mtp,
            allow_mtp,
            allow_burst,
            small_slot,
            bulk_slot,
            syncs_per_step,
            dma_min_bytes,
        };
        let hs = ClusterHandshake::new(
            ClusterEngineKind::NemotronH,
            model_abs,
            draft_abs,
            None,
            ctx_len,
            chunk,
            usize::from(load_mtp),
            serde_json::to_string(&opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let peer_ip = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());

        let ctx = Context::primary(&device)?;
        let (mut comm, mailbox) = GlimmerTpComm::open_rdma_with_peer_ip(
            &ctx,
            0,
            small_slot,
            bulk_slot,
            syncs_per_step,
            peer_ip,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        for ep in &mut comm.endpoints {
            ep.dma_min_bytes = dma_min_bytes;
        }
        let comm = Arc::new(comm);
        let ep0 = comm.endpoints[0].clone();
        let master = Arc::new(Mutex::new(master));
        let vocab_gather = SharedVocabGather::new_cluster_master(
            Arc::clone(&master),
            Arc::clone(&comm),
            cfg.vocab_size as usize,
        );

        let rank0 = NemotronHCuda::open_on_device_tp(
            device,
            g,
            sc,
            ctx_len,
            chunk,
            ext_mtp,
            load_mtp,
            Some(NhTpConfig {
                rank: 0,
                n_ranks: 2,
                ep: ep0,
                syncs_per_step,
                vocab_gather,
                force_f32_ar,
                allow_mtp,
                allow_burst,
            }),
        )?;

        let r1_dev_name = {
            let mut m = master.lock().unwrap();
            let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
            match ack {
                ClusterAck::Ok { payload_json } => {
                    let v: serde_json::Value = serde_json::from_str(&payload_json)?;
                    v.get("dev_name")
                        .and_then(|s| s.as_str())
                        .unwrap_or("remote-gpu")
                        .to_string()
                }
                ClusterAck::Err { message } => {
                    bail!("Nemotron-H cluster rank 1 init failed: {message}")
                }
                other => bail!("unexpected Nemotron-H cluster init ack: {other:?}"),
            }
        };

        let watch_stream = master.lock().unwrap().conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start_glimmer(
            watch_stream,
            Arc::clone(&comm),
            Arc::clone(&mailbox),
            "nemotron-h-r0",
        )?;
        let dev_names = [rank0.device_name(), r1_dev_name];
        Ok(Self {
            has_mtp: rank0.has_mtp,
            ctx_cap: rank0.ctx_cap,
            last_prefix_hit: 0,
            inner: NhInner::Tp2Cluster {
                rank0: Box::new(rank0),
                master,
                mailbox,
                next_epoch: AtomicU64::new(1),
                peer_watch: Some(peer_watch),
                comm,
                dev_names,
                shut_down: false,
            },
        })
    }

    pub fn is_cluster(&self) -> bool {
        matches!(self.inner, NhInner::Tp2Cluster { .. })
    }

    pub fn shutdown_cluster(&mut self) {
        if let NhInner::Tp2Cluster {
            master,
            mailbox,
            peer_watch,
            comm,
            shut_down,
            ..
        } = &mut self.inner
        {
            if *shut_down {
                return;
            }
            *shut_down = true;
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            comm.abort_rdma();
        }
    }

    fn cluster_send(
        master: &Arc<Mutex<ClusterMaster>>,
        comm: &Arc<GlimmerTpComm>,
        req: &NhRpcReq,
    ) -> Result<()> {
        if comm.is_rdma_aborted() {
            return Err(Self::cluster_rdma_lost(comm));
        }
        comm.wake_rdma();
        let payload_json = serde_json::to_string(req)?;
        let mut m = master
            .lock()
            .map_err(|_| anyhow::anyhow!("Nemotron-H cluster master mutex poisoned"))?;
        m.conn_mut()
            .send_frame(&ClusterCmd::Rpc { op: "nh".into(), payload_json }, &[])
    }

    fn cluster_recv(
        master: &Arc<Mutex<ClusterMaster>>,
        comm: &Arc<GlimmerTpComm>,
    ) -> Result<NhRpcResp> {
        let mut m = master
            .lock()
            .map_err(|_| anyhow::anyhow!("Nemotron-H cluster master mutex poisoned"))?;
        let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
        if comm.is_rdma_aborted() {
            return Err(Self::cluster_rdma_lost(comm));
        }
        match ack {
            ClusterAck::Ok { payload_json } => Ok(serde_json::from_str(&payload_json)?),
            ClusterAck::Err { message } => bail!("Nemotron-H cluster rank 1 error: {message}"),
            other => bail!("unexpected Nemotron-H cluster ack: {other:?}"),
        }
    }

    fn cluster_rdma_lost(comm: &Arc<GlimmerTpComm>) -> anyhow::Error {
        let msg = comm
            .rdma_last_error()
            .unwrap_or_else(|| "Nemotron-H RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(msg))
    }

    fn cluster_finish<T>(
        master: &Arc<Mutex<ClusterMaster>>,
        comm: &Arc<GlimmerTpComm>,
        r0: Result<T>,
    ) -> Result<(T, NhRpcResp)> {
        let ack = Self::cluster_recv(master, comm);
        if comm.is_rdma_aborted() {
            return Err(Self::cluster_rdma_lost(comm));
        }
        let val = r0?;
        let resp = ack?;
        Ok((val, resp))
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
            NhInner::Tp2Cluster { rank0, dev_names, .. } => format!(
                "cuda TP=2 RDMA ({}), {} {}, kv=f16",
                dev_names.join(" + "),
                rank0.cfg.arch,
                if rank0.has_mtp { "mtp+burst" } else { "burst" }
            ),
        }
    }

    pub fn trained_ctx_len(&self) -> usize {
        match &self.inner {
            NhInner::Tp1(r) => r.cfg.ctx_len as usize,
            NhInner::Tp2 { rank0, .. } | NhInner::Tp2Cluster { rank0, .. } => rank0.cfg.ctx_len as usize,
        }
    }

    pub fn device_names(&self) -> Vec<String> {
        match &self.inner {
            NhInner::Tp1(r) => vec![r.device_name()],
            NhInner::Tp2 { dev_names, .. } | NhInner::Tp2Cluster { dev_names, .. } => dev_names.to_vec(),
        }
    }

    pub fn device_name(&self) -> String {
        self.device_names().join(" + ")
    }

    pub fn vram_used_bytes(&self) -> usize {
        match &self.inner {
            NhInner::Tp1(r) => r.vram_used_bytes(),
            NhInner::Tp2 { rank0, .. } | NhInner::Tp2Cluster { rank0, .. } => rank0.vram_used_bytes(),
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(master, comm, &NhRpcReq::StepLogits { tok, pos })?;
                let r = rank0.step_logits(tok, pos);
                let ((t, l), resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::LogitsLen(n1) => ensure!(n1 == l.len(), "Nemotron TP step logits length mismatch"),
                    _ => bail!("unexpected Nemotron cluster step_logits ack"),
                }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(
                    master,
                    comm,
                    &NhRpcReq::EvalMtpAfterPrompt { prompt: prompt.to_vec(), next_tok },
                )?;
                let r = rank0.eval_mtp_after_prompt(prompt, next_tok);
                let (l, resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::LogitsLen(n1) => ensure!(n1 == l.len(), "Nemotron TP MTP logits length mismatch"),
                    _ => bail!("unexpected Nemotron cluster eval_mtp ack"),
                }
                Ok(l)
            }
        }
    }

    fn wait_ack(ack_rx: &mpsc::Receiver<NhAck>) -> Result<NhAck> {
        ack_rx.recv().context("Nemotron TP rank 1 disconnected")
    }

    pub fn save_kv_snapshot(&mut self) -> Result<bool> {
        match &mut self.inner {
            NhInner::Tp1(nh) => nh.save_kv_snapshot(),
            _ => Ok(false),
        }
    }

    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        match &mut self.inner {
            NhInner::Tp1(nh) => nh.restore_kv_snapshot(),
            _ => Ok(false),
        }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(master, comm, &NhRpcReq::Reset)?;
                let r = rank0.reset();
                let (_, _) = Self::cluster_finish(master, comm, r)?;
                self.last_prefix_hit = 0;
                Ok(())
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(
                    master,
                    comm,
                    &NhRpcReq::PrimePrefix { prefix: prefix.to_vec(), allow_exact },
                )?;
                let r = rank0.prime_prefix(prefix, allow_exact);
                let (h, resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::Usize(h1) => ensure!(h == h1, "Nemotron TP prefix hit mismatch {h} vs {h1}"),
                    _ => bail!("unexpected Nemotron cluster prime_prefix ack"),
                }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(master, comm, &NhRpcReq::EvalLogits { ids: ids.to_vec() })?;
                let r = rank0.eval_logits(ids);
                let ((l, h), resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::LogitsBatchMeta { count, .. } => {
                        ensure!(count == 1, "Nemotron cluster rank 1 returned {count} logits");
                    }
                    _ => bail!("unexpected Nemotron cluster eval_logits ack"),
                }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(
                    master,
                    comm,
                    &NhRpcReq::EvalLogitsBatch {
                        prefix: prefix.to_vec(),
                        suffixes: suffixes.iter().map(|s| s.to_vec()).collect(),
                    },
                )?;
                let r = rank0.eval_logits_batch(prefix, suffixes);
                let (out, resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::LogitsBatchMeta { count, .. } => {
                        ensure!(count == out.0.len(), "Nemotron TP batch result count mismatch");
                    }
                    _ => bail!("unexpected Nemotron cluster eval_logits_batch ack"),
                }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(
                    master,
                    comm,
                    &NhRpcReq::RestorePrefixOrReset {
                        prompt: prompt.to_vec(),
                        allow_exact,
                        need_mtp,
                    },
                )?;
                let r = rank0.restore_prefix_or_reset(prompt, allow_exact, need_mtp);
                let (h, resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::Usize(h1) => ensure!(h == h1, "Nemotron TP restore hit mismatch {h} vs {h1}"),
                    _ => bail!("unexpected Nemotron cluster restore_prefix ack"),
                }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(
                    master,
                    comm,
                    &NhRpcReq::Prefill { ids: ids.to_vec(), with_mtp },
                )?;
                let r = rank0.prefill(ids, with_mtp);
                let (t, resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::U32(t1) => ensure!(t == t1, "Nemotron TP prefill token mismatch {t} vs {t1}"),
                    _ => bail!("unexpected Nemotron cluster prefill ack"),
                }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(
                    master,
                    comm,
                    &NhRpcReq::VerifyBatch { toks: toks.to_vec(), pos0 },
                )?;
                let r = rank0.verify_batch(toks, pos0);
                let (v, resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::VecU32(v1) => ensure!(v == v1, "Nemotron TP verify mismatch"),
                    _ => bail!("unexpected Nemotron cluster verify_batch ack"),
                }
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(master, comm, &NhRpcReq::StepM1 { tok, pos })?;
                let r = rank0.step_m1(tok, pos);
                let (t, resp) = Self::cluster_finish(master, comm, r)?;
                match resp {
                    NhRpcResp::U32(t1) => ensure!(t == t1, "Nemotron TP step token mismatch {t} vs {t1}"),
                    _ => bail!("unexpected Nemotron cluster step_m1 ack"),
                }
                Ok(t)
            }
        }
    }

    pub fn read_logits(&self) -> Result<Vec<f32>> {
        match &self.inner {
            NhInner::Tp1(r) => r.read_logits(),
            NhInner::Tp2 { rank0, .. } => rank0.read_logits(),
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(master, comm, &NhRpcReq::ReadLogits)?;
                let r = rank0.read_logits();
                let (l, _) = Self::cluster_finish(master, comm, r)?;
                Ok(l)
            }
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
            NhInner::Tp2Cluster {
                rank0,
                master,
                mailbox,
                next_epoch,
                comm,
                ..
            } => {
                let epoch = next_epoch.fetch_add(1, Ordering::AcqRel);
                let gate = Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, epoch));
                let allow_mtp = !crate::runner::env_flag("NH_NO_MTP");
                let allow_burst =
                    !crate::runner::env_flag("LUNATIC_NO_BURST") && model::suffix::suffix_enabled();
                Self::cluster_send(
                    master,
                    comm,
                    &NhRpcReq::Generate {
                        prompt: prompt.to_vec(),
                        max_new,
                        sample: sample.map(|(c, s)| ((*c).into(), s)),
                        use_spec,
                        allow_mtp,
                        allow_burst,
                        prediction: prediction_tokens.map(|p| p.to_vec()),
                        shadow_views: shadow_views.to_vec(),
                        gate_epoch: epoch,
                    },
                )?;
                let gate0 = Arc::clone(&gate);
                let mut step0 = 0u64;
                let mut wrapped = |tok: u32| -> bool {
                    let cont = sink(tok);
                    step0 += 1;
                    gate0.publish(step0, cont);
                    cont
                };
                let res = rank0.generate_stream_with_burst_flags(
                    prompt,
                    max_new,
                    sample,
                    use_spec,
                    allow_mtp,
                    allow_burst,
                    prediction_tokens,
                    shadow_views,
                    &mut wrapped,
                );
                if res.is_err() {
                    gate.abort();
                }
                let (out, _) = Self::cluster_finish(master, comm, res)?;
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
            NhInner::Tp2Cluster { rank0, master, comm, .. } => {
                Self::cluster_send(master, comm, &NhRpcReq::SavePrefixCkpt)?;
                let r = rank0.save_prefix_ckpt();
                let (_, _) = Self::cluster_finish(master, comm, r)?;
                Ok(())
            }
        }
    }
}

impl Drop for NemotronHRunner {
    fn drop(&mut self) {
        match &mut self.inner {
            NhInner::Tp1(_) => {}
            NhInner::Tp2 { cmd_tx, worker, worker_done, .. } => {
                let _ = cmd_tx.send(NhCmd::Shutdown);
                if worker_done.recv_timeout(std::time::Duration::from_secs(2)).is_ok() {
                    if let Some(h) = worker.take() {
                        let _ = h.join();
                    }
                } else {
                    worker.take();
                }
            }
            NhInner::Tp2Cluster { .. } => self.shutdown_cluster(),
        }
    }
}

/// Rank 1 worker event loop for [`ClusterEngineKind::NemotronH`] (`NemotronHRunner` over RDMA `TP=2`).
pub(crate) fn run_nemotron_h_worker(
    hs: ClusterHandshake,
    mut conn: ClusterConn,
    device: usize,
) -> Result<()> {
    let opts: NhClusterOpts = serde_json::from_str(&hs.opts_json)
        .context("parse Nemotron-H cluster opts")?;
    let peer_ip = conn
        .peer_addr()
        .ok()
        .and_then(|sa| match sa.ip() {
            std::net::IpAddr::V4(v4) => Some(v4),
            std::net::IpAddr::V6(_) => None,
        });

    let dev = Device::get(device)?;
    let ctx = Context::primary(&dev)?;
    let (mut comm, mailbox) = GlimmerTpComm::open_rdma_with_peer_ip(
        &ctx,
        1,
        opts.small_slot,
        opts.bulk_slot,
        opts.syncs_per_step,
        peer_ip,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])?;
                    Ok(peer_hs)
                }
                other => bail!("Nemotron-H worker expected RdmaExchange, got {other:?}"),
            }
        },
    )?;
    for ep in &mut comm.endpoints {
        ep.dma_min_bytes = opts.dma_min_bytes;
    }
    let comm = Arc::new(comm);
    let ep1 = comm.endpoints[1].clone();

    let watch_stream = conn.try_clone_stream()?;
    let conn = Arc::new(Mutex::new(conn));

    let init_res: Result<NemotronHCuda> = (|| {
        let model_path = std::path::Path::new(&hs.model_path);
        let g = Gguf::open(model_path)?;
        let cfg = model::nemotron_h::NemotronHConfig::from_gguf(&g)?;
        let sc_path = model_path.with_extension("qsc");
        let sc = match Sidecar::open(&sc_path) {
            Ok(s) if !s.needs_rebuild(&g) && s.header().align >= 4096 => s,
            _ => {
                sidecar::build(&g, &sc_path, 4096)?;
                Sidecar::open(&sc_path)?
            }
        };
        let ext_owned = if let Some(ref dp) = hs.draft_path {
            let dp_p = std::path::Path::new(dp);
            let mg = Gguf::open(dp_p)?;
            let msc_path = dp_p.with_extension("qsc");
            let msc = match Sidecar::open(&msc_path) {
                Ok(s) if !s.needs_rebuild(&mg) && s.header().align >= 4096 => s,
                _ => {
                    sidecar::build(&mg, &msc_path, 4096)?;
                    Sidecar::open(&msc_path)?
                }
            };
            Some((mg, msc))
        } else {
            None
        };
        let ext_ref = ext_owned.as_ref().map(|(mg, msc)| (mg, msc));
        let vocab_gather = SharedVocabGather::new_cluster_worker(
            Arc::clone(&conn),
            Arc::clone(&comm),
            cfg.vocab_size as usize,
        );
        NemotronHCuda::open_on_device_tp(
            dev,
            &g,
            &sc,
            hs.ctx_len,
            hs.chunk,
            ext_ref,
            opts.load_mtp,
            Some(NhTpConfig {
                rank: 1,
                n_ranks: 2,
                ep: ep1,
                syncs_per_step: opts.syncs_per_step,
                vocab_gather,
                force_f32_ar: opts.force_f32_ar,
                allow_mtp: opts.allow_mtp,
                allow_burst: opts.allow_burst,
            }),
        )
    })();

    let mut rank1 = match init_res {
        Ok(r) => {
            let payload = serde_json::json!({ "dev_name": r.device_name() }).to_string();
            conn.lock()
                .unwrap()
                .send_frame(&ClusterAck::Ok { payload_json: payload }, &[])?;
            r
        }
        Err(e) => {
            let _ = conn
                .lock()
                .unwrap()
                .send_frame(&ClusterAck::Err { message: format!("{e:#}") }, &[]);
            return Err(e);
        }
    };

    let mut peer_watch = ClusterPeerWatch::start_glimmer(
        watch_stream,
        Arc::clone(&comm),
        Arc::clone(&mailbox),
        "nemotron-h-r1",
    )?;

    loop {
        let (cmd, _): (ClusterCmd, Vec<u8>) = {
            let mut c = conn.lock().unwrap();
            match c.recv_frame() {
                Ok(v) => v,
                Err(e) => {
                    if crate::cluster::is_cluster_peer_lost(&e) {
                        break;
                    }
                    return Err(e);
                }
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                conn.lock().unwrap().send_frame(&ClusterAck::Pong, &[])?;
            }
            ClusterCmd::Shutdown => {
                peer_watch.stop_and_join();
                let _ = conn.lock().unwrap().send_frame(&ClusterAck::ShutdownAck, &[]);
                break;
            }
            ClusterCmd::Rpc { op, payload_json } if op == "nh" => {
                comm.wake_rdma();
                let req: NhRpcReq = serde_json::from_str(&payload_json)?;
                let res: Result<NhRpcResp> = match req {
                    NhRpcReq::Reset => rank1.reset().map(|()| NhRpcResp::Ok),
                    NhRpcReq::Prefill { ids, with_mtp } => {
                        rank1.prefill(&ids, with_mtp).map(NhRpcResp::U32)
                    }
                    NhRpcReq::VerifyBatch { toks, pos0 } => {
                        rank1.verify_batch(&toks, pos0).map(NhRpcResp::VecU32)
                    }
                    NhRpcReq::StepM1 { tok, pos } => {
                        rank1.step_m1(tok, pos).map(NhRpcResp::U32)
                    }
                    NhRpcReq::StepLogits { tok, pos } => {
                        rank1.step_logits(tok, pos).map(|(_, l)| NhRpcResp::LogitsLen(l.len()))
                    }
                    NhRpcReq::EvalLogits { ids } => {
                        rank1.eval_logits(&ids).map(|(_, h)| NhRpcResp::LogitsBatchMeta { count: 1, hit: h })
                    }
                    NhRpcReq::EvalMtpAfterPrompt { prompt, next_tok } => {
                        rank1.eval_mtp_after_prompt(&prompt, next_tok).map(|l| NhRpcResp::LogitsLen(l.len()))
                    }
                    NhRpcReq::EvalLogitsBatch { prefix, suffixes } => {
                        let views: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();
                        rank1.eval_logits_batch(&prefix, &views).map(|(v, h)| {
                            NhRpcResp::LogitsBatchMeta { count: v.len(), hit: h }
                        })
                    }
                    NhRpcReq::PrimePrefix { prefix, allow_exact } => {
                        rank1.prime_prefix(&prefix, allow_exact).map(NhRpcResp::Usize)
                    }
                    NhRpcReq::RestorePrefixOrReset { prompt, allow_exact, need_mtp } => {
                        rank1.restore_prefix_or_reset(&prompt, allow_exact, need_mtp).map(NhRpcResp::Usize)
                    }
                    NhRpcReq::SavePrefixCkpt => rank1.save_prefix_ckpt().map(|()| NhRpcResp::Ok),
                    NhRpcReq::ReadLogits => {
                        rank1.read_logits().map(|l| NhRpcResp::LogitsLen(l.len()))
                    }
                    NhRpcReq::Generate {
                        prompt,
                        max_new,
                        sample,
                        use_spec,
                        allow_mtp,
                        allow_burst,
                        prediction,
                        shadow_views,
                        gate_epoch,
                    } => {
                        let gate1 = Arc::new(TpTokenGate::new_remote(
                            Arc::clone(&mailbox),
                            false,
                            gate_epoch,
                        ));
                        let mut step1 = 0u64;
                        let mut sink1 = |_tok: u32| -> bool {
                            step1 += 1;
                            gate1.wait(step1)
                        };
                        let sample_cfg = sample.map(|(w, s)| (CudaSampleCfg::from(w), s));
                        let sample_ref = sample_cfg.as_ref().map(|(c, s)| (c, *s));
                        rank1
                            .generate_stream_with_burst_flags(
                                &prompt,
                                max_new,
                                sample_ref,
                                use_spec,
                                allow_mtp,
                                allow_burst,
                                prediction.as_deref(),
                                &shadow_views,
                                &mut sink1,
                            )
                            .map(|_| NhRpcResp::Ok)
                    }
                };
                match res {
                    Ok(resp) => {
                        let payload_json = serde_json::to_string(&resp)?;
                        conn.lock()
                            .unwrap()
                            .send_frame(&ClusterAck::Ok { payload_json }, &[])?;
                    }
                    Err(e) => {
                        let _ = conn
                            .lock()
                            .unwrap()
                            .send_frame(&ClusterAck::Err { message: format!("{e:#}") }, &[]);
                    }
                }
            }
            other => {
                let _ = conn.lock().unwrap().send_frame(
                    &ClusterAck::Err {
                        message: format!("unexpected Nemotron-H worker cmd: {other:?}"),
                    },
                    &[],
                );
            }
        }
    }
    peer_watch.stop_and_join();
    mailbox.abort();
    comm.abort_rdma();
    Ok(())
}
