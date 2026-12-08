//! Unified multi-GPU (`TP=1` & PCIe `TP=2`) CUDA engine coordinator supporting both
//! HuggingFace safetensors directories and `.gguf` + `.qsc` sidecar checkpoints.

use crate::runner::{CudaOpts, CudaSampleCfg, CudaSpecStats, InklingCuda};
use crate::runtime::{Context, Device, Sm};
use crate::tp::{resolve_tp_devices, Tp2Comm, TpTransportMode};
use anyhow::{bail, Context as _, Result};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

/// Lock-free L3-cache token-sink gate (~15 ns/token) keeping Rank 1's `sink(t)` return value
/// 100% synchronized with Rank 0's HTTP SSE `sink(t)` (including sudden client disconnects).
struct TpSinkGate {
    word: AtomicU64,
}

impl TpSinkGate {
    fn new() -> Self {
        Self { word: AtomicU64::new(0) }
    }

    #[inline]
    fn publish(&self, seq1: u64, keep_going: bool) {
        self.word.store((seq1 << 1) | u64::from(keep_going), Ordering::Release);
    }

    #[inline]
    fn wait(&self, seq1: u64) -> bool {
        let target = seq1 << 1;
        loop {
            let v = self.word.load(Ordering::Acquire);
            if v >= target {
                return (v & 1) != 0;
            }
            std::hint::spin_loop();
        }
    }
}

enum Rank1Cmd {
    Reset,
    Prefill {
        ids: Vec<u32>,
        capture_taps: bool,
    },
    StepLogits {
        tok: u32,
        pos: usize,
    },
    StepM1 {
        tok: u32,
        pos: usize,
    },
    EvalLogits {
        ids: Vec<u32>,
    },
    Generate {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        gate: Arc<TpSinkGate>,
    },
    ResetSeqSlot {
        slot: usize,
    },
    PrefillRagged {
        reqs: Vec<(usize, Vec<u32>, Option<(CudaSampleCfg, u64)>)>,
    },
    StepBatched {
        slots: Vec<usize>,
        toks: Vec<u32>,
        pos: Vec<usize>,
        samp: Vec<Option<(CudaSampleCfg, u64)>>,
    },
    VramUsed,
    Shutdown,
}

enum Rank1Ack {
    Ok,
    Vram(usize),
    Err(String),
}

pub struct Tp2Inkling {
    rank0: InklingCuda,
    cmd_tx: mpsc::SyncSender<Rank1Cmd>,
    ack_rx: mpsc::Receiver<Rank1Ack>,
    worker: Option<JoinHandle<()>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
}

impl Tp2Inkling {
    fn spawn(rank0: InklingCuda, mut rank1: InklingCuda, comm: Arc<Tp2Comm>) -> Self {
        let dev_names = [rank0.device_name(), rank1.device_name()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Rank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<Rank1Ack>(2);
        let worker = std::thread::Builder::new()
            .name("lunatic-tp-rank1".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    let res: Result<Rank1Ack> = match cmd {
                        Rank1Cmd::Shutdown => break,
                        Rank1Cmd::Reset => rank1.reset().map(|()| Rank1Ack::Ok),
                        Rank1Cmd::Prefill { ids, capture_taps } => {
                            rank1.prefill(&ids, capture_taps).map(|_| Rank1Ack::Ok)
                        }
                        Rank1Cmd::StepLogits { tok, pos } => {
                            rank1.step_logits(tok, pos).map(|_| Rank1Ack::Ok)
                        }
                        Rank1Cmd::StepM1 { tok, pos } => {
                            rank1.step_m1(tok, pos).map(|_| Rank1Ack::Ok)
                        }
                        Rank1Cmd::EvalLogits { ids } => {
                            rank1.eval_logits(&ids).map(|_| Rank1Ack::Ok)
                        }
                        Rank1Cmd::Generate { ids, max_new, sample, gate } => {
                            let mut seq = 0u64;
                            let sc_ref = sample.as_ref().map(|(c, s)| (c, *s));
                            rank1
                                .generate_stream(&ids, max_new, sc_ref, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| Rank1Ack::Ok)
                        }
                        Rank1Cmd::ResetSeqSlot { slot } => {
                            rank1.reset_seq_slot(slot).map(|()| Rank1Ack::Ok)
                        }
                        Rank1Cmd::PrefillRagged { reqs } => {
                            let views: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = reqs
                                .iter()
                                .map(|(sl, ids, cs)| (*sl, ids.as_slice(), *cs))
                                .collect();
                            rank1.prefill_ragged_slots(&views).map(|_| Rank1Ack::Ok)
                        }
                        Rank1Cmd::StepBatched { slots, toks, pos, samp } => {
                            rank1.step_batched_slots(&slots, &toks, &pos, &samp).map(|_| Rank1Ack::Ok)
                        }
                        Rank1Cmd::VramUsed => Ok(Rank1Ack::Vram(rank1.vram_used_bytes())),
                    };
                    let msg = match res {
                        Ok(a) => a,
                        Err(e) => Rank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn TP rank1 thread");

        Self {
            rank0,
            cmd_tx,
            ack_rx,
            worker: Some(worker),
            comm,
            dev_names,
        }
    }

    fn wait_ok(&self) -> Result<()> {
        match self.ack_rx.recv().context("TP rank 1 worker disconnected")? {
            Rank1Ack::Ok | Rank1Ack::Vram(_) => Ok(()),
            Rank1Ack::Err(e) => bail!("TP rank 1 error: {e}"),
        }
    }
}

impl Drop for Tp2Inkling {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(Rank1Cmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

pub enum CudaEngine {
    InklingTp1(InklingCuda),
    InklingTp2(Box<Tp2Inkling>),
}

impl CudaEngine {
    /// Open either an HF safetensors directory or a `.gguf` (+ `.qsc` sidecar) checkpoint on CUDA
    /// at `tp_size ∈ {1, 2}` across `devices_spec` (e.g. `Some("0,1")` or `None` for PCIe auto-pair).
    #[allow(clippy::too_many_arguments)]
    pub fn open_auto(
        model_path: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let devs = resolve_tp_devices(tp_size, devices_spec)?;
        if model_path.is_dir() {
            if tp_size == 1 {
                let d0 = devs[0];
                if d0.ordinal() == 0 {
                    return Ok(Self::InklingTp1(InklingCuda::open_with_slots(
                        model_path, ctx_len, chunk, opts, n_slots,
                    )?));
                }
                // Bind explicit `--devices K` (`TP=1`) by opening directly on `d0`
                let _ = Context::primary(&d0)?;
                return Ok(Self::InklingTp1(InklingCuda::open_on_device_with_slots(
                    model_path, d0, ctx_len, chunk, opts, n_slots,
                )?));
            }
            let (r0, r1, comm) =
                InklingCuda::open_hf_tp2(model_path, [devs[0], devs[1]], ctx_len, chunk, opts, n_slots)?;
            return Ok(Self::InklingTp2(Box::new(Tp2Inkling::spawn(r0, r1, comm))));
        }

        // GGUF + `.qsc` checkpoint path
        let g = gguf::Gguf::open(model_path)?;
        let arch = g.meta.get_str("general.architecture").unwrap_or("");
        if arch != "inkling2_loop" && arch != "inkling2" {
            bail!(
                "GGUF architecture {arch:?} CUDA runner is scheduled for Milestone 2/3 (currently supported on CUDA: inkling2_loop / inkling2)"
            );
        }
        let sc_path = model_path.with_extension("qsc");
        let sc = sidecar::Sidecar::open(&sc_path)
            .with_context(|| format!("open sidecar {}", sc_path.display()))?;
        let dspark_g = match draft_path.filter(|_| opts.load_mtp) {
            Some(dp) => Some(gguf::Gguf::open(dp)?),
            None => None,
        };
        if tp_size == 1 {
            return Ok(Self::InklingTp1(InklingCuda::open_gguf_on_device_with_slots(
                &g,
                &sc,
                dspark_g.as_ref(),
                devs[0],
                ctx_len,
                chunk,
                opts,
                n_slots,
            )?));
        }
        let (r0, r1, comm) = InklingCuda::open_gguf_tp2(
            &g,
            &sc,
            dspark_g.as_ref(),
            [devs[0], devs[1]],
            ctx_len,
            chunk,
            opts,
            n_slots,
        )?;
        Ok(Self::InklingTp2(Box::new(Tp2Inkling::spawn(r0, r1, comm))))
    }

    /// Construct a `TP=2` engine across two contexts on the SAME single GPU (for CI / single-GPU parity testing!).
    pub fn open_hf_tp2_simulated_on_single_gpu(
        ckpt_dir: &Path,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<Self> {
        let (r0, r1, comm) =
            InklingCuda::open_hf_tp2(ckpt_dir, [dev, dev], ctx_len, chunk, opts, n_slots)?;
        Ok(Self::InklingTp2(Box::new(Tp2Inkling::spawn(r0, r1, comm))))
    }

    pub fn open_gguf_tp2_simulated_on_single_gpu(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dspark_g: Option<&gguf::Gguf>,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<Self> {
        let (r0, r1, comm) =
            InklingCuda::open_gguf_tp2(g, sc, dspark_g, [dev, dev], ctx_len, chunk, opts, n_slots)?;
        Ok(Self::InklingTp2(Box::new(Tp2Inkling::spawn(r0, r1, comm))))
    }

    pub fn tp_size(&self) -> usize {
        match self {
            Self::InklingTp1(_) => 1,
            Self::InklingTp2(_) => 2,
        }
    }

    pub fn transport_mode(&self) -> Option<TpTransportMode> {
        match self {
            Self::InklingTp1(_) => None,
            Self::InklingTp2(tp) => Some(tp.comm.mode),
        }
    }

    pub fn device_summary(&self) -> String {
        match self {
            Self::InklingTp1(r) => format!("TP=1 ({})", r.device_name()),
            Self::InklingTp2(tp) => format!(
                "TP=2 ({} + {}, {:?})",
                tp.dev_names[0], tp.dev_names[1], tp.comm.mode
            ),
        }
    }

    pub fn sm(&self) -> Sm {
        match self {
            Self::InklingTp1(r) => r.sm(),
            Self::InklingTp2(tp) => tp.rank0.sm(),
        }
    }

    pub fn opts(&self) -> CudaOpts {
        match self {
            Self::InklingTp1(r) => r.opts(),
            Self::InklingTp2(tp) => tp.rank0.opts(),
        }
    }

    pub fn chunk(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.chunk,
            Self::InklingTp2(tp) => tp.rank0.chunk,
        }
    }

    pub fn pos(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.pos(),
            Self::InklingTp2(tp) => tp.rank0.pos(),
        }
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.vram_used_per_rank()
            .ok()
            .and_then(|v| v.into_iter().max())
            .unwrap_or(0)
    }

    pub fn has_mtp(&self) -> bool {
        match self {
            Self::InklingTp1(r) => r.has_mtp(),
            Self::InklingTp2(tp) => tp.rank0.has_mtp(),
        }
    }

    pub fn kv_fp8(&self) -> bool {
        match self {
            Self::InklingTp1(r) => r.kv_fp8(),
            Self::InklingTp2(tp) => tp.rank0.kv_fp8(),
        }
    }

    pub fn num_slots(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.num_slots(),
            Self::InklingTp2(tp) => tp.rank0.num_slots(),
        }
    }

    pub fn slot_ctx_cap(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.slot_ctx_cap(),
            Self::InklingTp2(tp) => tp.rank0.slot_ctx_cap(),
        }
    }

    pub fn vram_used_per_rank(&self) -> Result<Vec<usize>> {
        match self {
            Self::InklingTp1(r) => Ok(vec![r.vram_used_bytes()]),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::VramUsed)?;
                let v0 = tp.rank0.vram_used_bytes();
                let v1 = match tp.ack_rx.recv()? {
                    Rank1Ack::Vram(v) => v,
                    Rank1Ack::Err(e) => bail!("TP rank 1 error: {e}"),
                    Rank1Ack::Ok => 0,
                };
                Ok(vec![v0, v1])
            }
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::InklingTp1(r) => r.reset(),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                r0.and(r1)
            }
        }
    }

    pub fn prefill(&mut self, ids: &[u32], capture_taps: bool) -> Result<u32> {
        match self {
            Self::InklingTp1(r) => r.prefill(ids, capture_taps),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::Prefill {
                    ids: ids.to_vec(),
                    capture_taps,
                })?;
                let r0 = tp.rank0.prefill(ids, capture_taps);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        match self {
            Self::InklingTp1(r) => r.step_logits(tok, pos),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::StepLogits { tok, pos })?;
                let r0 = tp.rank0.step_logits(tok, pos);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }

    pub fn debug_read_captured_taps(&self, row: usize) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::InklingTp1(r) => r.debug_read_captured_taps(row),
            Self::InklingTp2(tp) => tp.rank0.debug_read_captured_taps(row),
        }
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        match self {
            Self::InklingTp1(r) => r.step_m1(tok, pos),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::StepM1 { tok, pos })?;
                let r0 = tp.rank0.step_m1(tok, pos);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        match self {
            Self::InklingTp1(r) => r.eval_logits(ids),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let r0 = tp.rank0.eval_logits(ids);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }

    pub fn generate_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        match self {
            Self::InklingTp1(r) => r.generate_stream(ids, max_new, sample, sink),
            Self::InklingTp2(tp) => {
                let gate = Arc::new(TpSinkGate::new());
                tp.cmd_tx.send(Rank1Cmd::Generate {
                    ids: ids.to_vec(),
                    max_new,
                    sample: sample.map(|(c, s)| (*c, s)),
                    gate: Arc::clone(&gate),
                })?;
                let mut seq = 0u64;
                let r0 = tp.rank0.generate_stream(ids, max_new, sample, &mut |t| {
                    let ok = sink(t);
                    seq += 1;
                    gate.publish(seq, ok);
                    ok
                });
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        match self {
            Self::InklingTp1(r) => r.reset_seq_slot(slot),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::ResetSeqSlot { slot })?;
                let r0 = tp.rank0.reset_seq_slot(slot);
                let r1 = tp.wait_ok();
                r0.and(r1)
            }
        }
    }

    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)],
    ) -> Result<Vec<u32>> {
        match self {
            Self::InklingTp1(r) => r.prefill_ragged_slots(reqs),
            Self::InklingTp2(tp) => {
                let owned: Vec<(usize, Vec<u32>, Option<(CudaSampleCfg, u64)>)> = reqs
                    .iter()
                    .map(|(sl, ids, cs)| (*sl, ids.to_vec(), *cs))
                    .collect();
                tp.cmd_tx.send(Rank1Cmd::PrefillRagged { reqs: owned })?;
                let r0 = tp.rank0.prefill_ragged_slots(reqs);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }

    pub fn step_batched_slots(
        &mut self,
        slots: &[usize],
        toks: &[u32],
        pos: &[usize],
        samp: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        match self {
            Self::InklingTp1(r) => r.step_batched_slots(slots, toks, pos, samp),
            Self::InklingTp2(tp) => {
                tp.cmd_tx.send(Rank1Cmd::StepBatched {
                    slots: slots.to_vec(),
                    toks: toks.to_vec(),
                    pos: pos.to_vec(),
                    samp: samp.to_vec(),
                })?;
                let r0 = tp.rank0.step_batched_slots(slots, toks, pos, samp);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }
}
