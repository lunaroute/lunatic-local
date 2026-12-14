//! Unified multi-GPU (`TP=1` & PCIe `TP=2`) CUDA engine coordinator supporting both
//! HuggingFace safetensors directories (`Inkling-2-Mini`) and `.gguf` + `.qsc` sidecar checkpoints
//! (`Inkling-2-Mini`, `Qwen4-35B-A3B`).

use crate::flint::FlintCuda;
use crate::qwen35::Qwen35Cuda;
use crate::qwen4::{PleModePref, Qwen4Cuda, TpDraftSync};
use crate::qwen4_runner::Qwen4Cuda as Qwen4HfCuda;
use crate::runner::{sample_host_logits, CudaOpts, CudaSampleCfg, CudaSpecStats, InklingCuda};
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

// ======================= Qwen4 TP=2 Lockstep Coordinator =======================

enum Q4Rank1Cmd {
    Reset,
    Prefill {
        ids: Vec<u32>,
        with_mtp: bool,
    },
    StepM1 {
        tok: u32,
        pos: usize,
    },
    StepLogits {
        tok: u32,
        pos: usize,
    },
    EvalLogits {
        ids: Vec<u32>,
    },
    PrimePrefix {
        prefix: Vec<u32>,
    },
    RestorePrefixOrReset {
        prompt: Vec<u32>,
        need_mtp: bool,
    },
    SavePrefixCkpt {
        with_mtp: bool,
    },
    ReadLocalLogits,
    GenerateGreedy {
        ids: Vec<u32>,
        max_new: usize,
        gate: Arc<TpSinkGate>,
    },
    GenerateSampledGpu {
        ids: Vec<u32>,
        max_new: usize,
        cfg: CudaSampleCfg,
        seed: u64,
        gate: Arc<TpSinkGate>,
    },
    GenerateMtpSampled {
        ids: Vec<u32>,
        max_new: usize,
        n_draft: usize,
        cfg: CudaSampleCfg,
        seed: u64,
        gate: Arc<TpSinkGate>,
        draft_sync: Arc<TpDraftSync>,
    },
    GenerateMtp {
        ids: Vec<u32>,
        max_new: usize,
        n_draft: usize,
        gate: Arc<TpSinkGate>,
        draft_sync: Arc<TpDraftSync>,
    },
    VramUsed,
    Shutdown,
}

enum Q4Rank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    Err(String),
}

pub struct Tp2Qwen4 {
    rank0: Qwen4Cuda,
    cmd_tx: mpsc::SyncSender<Q4Rank1Cmd>,
    ack_rx: mpsc::Receiver<Q4Rank1Ack>,
    worker: Option<JoinHandle<()>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
    n_draft: usize,
}

impl Tp2Qwen4 {
    fn spawn(rank0: Qwen4Cuda, mut rank1: Qwen4Cuda, comm: Arc<Tp2Comm>, n_draft: usize) -> Self {
        let dev_names = [rank0.device_name(), rank1.device_name()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Q4Rank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<Q4Rank1Ack>(2);
        let worker = std::thread::Builder::new()
            .name("lunatic-q4-tp-rank1".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    let res: Result<Q4Rank1Ack> = match cmd {
                        Q4Rank1Cmd::Shutdown => break,
                        Q4Rank1Cmd::Reset => rank1.reset().map(|()| Q4Rank1Ack::Ok),
                        Q4Rank1Cmd::Prefill { ids, with_mtp } => {
                            rank1.prefill(&ids, with_mtp).map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::StepM1 { tok, pos } => {
                            rank1.step_m1(tok, pos).map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::StepLogits { tok, pos } => {
                            rank1.step_logits(tok, pos).map(|(_, l)| Q4Rank1Ack::Logits(l))
                        }
                        Q4Rank1Cmd::EvalLogits { ids } => {
                            rank1.eval_local_logits(&ids).map(|(l, _)| Q4Rank1Ack::Logits(l))
                        }
                        Q4Rank1Cmd::PrimePrefix { prefix } => {
                            rank1.prime_prefix(&prefix).map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::RestorePrefixOrReset { prompt, need_mtp } => {
                            rank1.restore_prefix_or_reset(&prompt, need_mtp).map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::SavePrefixCkpt { with_mtp } => {
                            rank1.save_prefix_ckpt(with_mtp).map(|()| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::ReadLocalLogits => {
                            rank1.read_local_logits().map(Q4Rank1Ack::Logits)
                        }
                        Q4Rank1Cmd::GenerateGreedy { ids, max_new, gate } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream(&ids, max_new, None, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::GenerateSampledGpu { ids, max_new, cfg, seed, gate } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream_sampled_gpu(&ids, max_new, &cfg, seed, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::GenerateMtpSampled { ids, max_new, n_draft, cfg, seed, gate, draft_sync } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream_mtp_sampled_synced(
                                    &ids,
                                    max_new,
                                    n_draft,
                                    &cfg,
                                    seed,
                                    Some((&draft_sync, false)),
                                    &mut |_t| {
                                        seq += 1;
                                        gate.wait(seq)
                                    },
                                )
                                .map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::GenerateMtp { ids, max_new, n_draft, gate, draft_sync } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream_mtp_synced(&ids, max_new, n_draft, Some((&draft_sync, false)), &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| Q4Rank1Ack::Ok)
                        }
                        Q4Rank1Cmd::VramUsed => Ok(Q4Rank1Ack::Vram(rank1.vram_used_bytes())),
                    };
                    let msg = match res {
                        Ok(a) => a,
                        Err(e) => Q4Rank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn Qwen4 TP rank1 thread");

        Self {
            rank0,
            cmd_tx,
            ack_rx,
            worker: Some(worker),
            comm,
            dev_names,
            n_draft,
        }
    }

    fn wait_ok(&self) -> Result<()> {
        match self.ack_rx.recv().context("Qwen4 TP rank 1 disconnected")? {
            Q4Rank1Ack::Ok | Q4Rank1Ack::Vram(_) | Q4Rank1Ack::Logits(_) => Ok(()),
            Q4Rank1Ack::Err(e) => bail!("Qwen4 TP rank 1 error: {e}"),
        }
    }

    fn wait_logits(&self) -> Result<Vec<f32>> {
        match self.ack_rx.recv().context("Qwen4 TP rank 1 disconnected")? {
            Q4Rank1Ack::Logits(v) => Ok(v),
            Q4Rank1Ack::Err(e) => bail!("Qwen4 TP rank 1 error: {e}"),
            _ => bail!("unexpected Qwen4 TP rank 1 ack (expected logits)"),
        }
    }

    fn read_full_logits(&self) -> Result<Vec<f32>> {
        self.cmd_tx.send(Q4Rank1Cmd::ReadLocalLogits)?;
        let mut l0 = self.rank0.read_local_logits()?;
        let l1 = self.wait_logits()?;
        l0.extend_from_slice(&l1);
        Ok(l0)
    }

    fn generate_sampled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &CudaSampleCfg,
        mut rng: u64,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        if Qwen4Cuda::can_gpu_sample(cfg) {
            let gate = Arc::new(TpSinkGate::new());
            if self.rank0.has_mtp && self.n_draft > 0 && Qwen4Cuda::can_stochastic_mtp(cfg) {
                let draft_sync = Arc::new(TpDraftSync::new());
                self.cmd_tx.send(Q4Rank1Cmd::GenerateMtpSampled {
                    ids: prompt.to_vec(),
                    max_new,
                    n_draft: self.n_draft,
                    cfg: *cfg,
                    seed: rng,
                    gate: Arc::clone(&gate),
                    draft_sync: Arc::clone(&draft_sync),
                })?;
                let mut seq = 0u64;
                let r0 = self.rank0.generate_stream_mtp_sampled_synced(
                    prompt,
                    max_new,
                    self.n_draft,
                    cfg,
                    rng,
                    Some((&draft_sync, true)),
                    &mut |t| {
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    },
                );
                let r1 = self.wait_ok();
                r1?;
                return r0;
            }
            self.cmd_tx.send(Q4Rank1Cmd::GenerateSampledGpu {
                ids: prompt.to_vec(),
                max_new,
                cfg: *cfg,
                seed: rng,
                gate: Arc::clone(&gate),
            })?;
            let mut seq = 0u64;
            let r0 = self.rank0.generate_stream_sampled_gpu(prompt, max_new, cfg, rng, &mut |t| {
                let ok = sink(t);
                seq += 1;
                gate.publish(seq, ok);
                ok
            });
            let r1 = self.wait_ok();
            r1?;
            return r0;
        }
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        self.cmd_tx.send(Q4Rank1Cmd::Prefill {
            ids: prompt.to_vec(),
            with_mtp: false,
        })?;
        let r0 = self.rank0.prefill(prompt, false);
        self.wait_ok()?;
        let _ = r0?;
        let logits0 = self.read_full_logits()?;
        let mut next_tok = sample_host_logits(&logits0, cfg, &mut rng);
        self.cmd_tx.send(Q4Rank1Cmd::SavePrefixCkpt { with_mtp: false })?;
        let _ = self.rank0.save_prefix_ckpt(false);
        let _ = self.wait_ok();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.rank0.pos();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.rank0.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            self.cmd_tx.send(Q4Rank1Cmd::StepLogits { tok: next_tok, pos })?;
            let (_, mut l0) = self.rank0.step_logits(next_tok, pos)?;
            let l1 = self.wait_logits()?;
            l0.extend_from_slice(&l1);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            next_tok = sample_host_logits(&l0, cfg, &mut rng);
            pos += 1;
        }
        self.cmd_tx.send(Q4Rank1Cmd::SavePrefixCkpt { with_mtp: false })?;
        let _ = self.rank0.save_prefix_ckpt(false);
        let _ = self.wait_ok();
        Ok(stats)
    }
}

impl Drop for Tp2Qwen4 {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(Q4Rank1Cmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

// ======================= Flint TP=2 Lockstep Coordinator =======================

enum FlRank1Cmd {
    Reset,
    Prefill { ids: Vec<u32> },
    StepM1 { tok: u32, pos: usize },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    PrimePrefix { prefix: Vec<u32> },
    RestorePrefixOrReset { prompt: Vec<u32> },
    SavePrefixCkpt,
    ReadLocalLogits,
    GenerateGreedy { ids: Vec<u32>, max_new: usize, gate: Arc<TpSinkGate> },
    VramUsed,
    Shutdown,
}

enum FlRank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    Err(String),
}

pub struct Tp2Flint {
    rank0: FlintCuda,
    cmd_tx: mpsc::SyncSender<FlRank1Cmd>,
    ack_rx: mpsc::Receiver<FlRank1Ack>,
    worker: Option<JoinHandle<()>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
}

impl Tp2Flint {
    fn spawn(rank0: FlintCuda, mut rank1: FlintCuda, comm: Arc<Tp2Comm>) -> Self {
        let dev_names = [rank0.device_name(), rank1.device_name()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<FlRank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<FlRank1Ack>(2);
        let worker = std::thread::Builder::new()
            .name("lunatic-flint-tp-rank1".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    let res: Result<FlRank1Ack> = match cmd {
                        FlRank1Cmd::Shutdown => break,
                        FlRank1Cmd::Reset => rank1.reset().map(|()| FlRank1Ack::Ok),
                        FlRank1Cmd::Prefill { ids } => rank1.prefill(&ids).map(|_| FlRank1Ack::Ok),
                        FlRank1Cmd::StepM1 { tok, pos } => rank1.step_m1(tok, pos).map(|_| FlRank1Ack::Ok),
                        FlRank1Cmd::StepLogits { tok, pos } => {
                            rank1.step_logits(tok, pos).map(|(_, l)| FlRank1Ack::Logits(l))
                        }
                        FlRank1Cmd::EvalLogits { ids } => {
                            rank1.eval_local_logits(&ids).map(|(l, _)| FlRank1Ack::Logits(l))
                        }
                        FlRank1Cmd::PrimePrefix { prefix } => {
                            rank1.prime_prefix(&prefix).map(|_| FlRank1Ack::Ok)
                        }
                        FlRank1Cmd::RestorePrefixOrReset { prompt } => {
                            rank1.restore_prefix_or_reset(&prompt).map(|_| FlRank1Ack::Ok)
                        }
                        FlRank1Cmd::SavePrefixCkpt => rank1.save_prefix_ckpt().map(|()| FlRank1Ack::Ok),
                        FlRank1Cmd::ReadLocalLogits => rank1.read_local_logits().map(FlRank1Ack::Logits),
                        FlRank1Cmd::GenerateGreedy { ids, max_new, gate } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream(&ids, max_new, None, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| FlRank1Ack::Ok)
                        }
                        FlRank1Cmd::VramUsed => Ok(FlRank1Ack::Vram(rank1.vram_used_bytes())),
                    };
                    let msg = match res {
                        Ok(a) => a,
                        Err(e) => FlRank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn Flint TP rank1 thread");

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
        match self.ack_rx.recv().context("Flint TP rank 1 disconnected")? {
            FlRank1Ack::Ok | FlRank1Ack::Vram(_) | FlRank1Ack::Logits(_) => Ok(()),
            FlRank1Ack::Err(e) => bail!("Flint TP rank 1 error: {e}"),
        }
    }

    fn wait_logits(&self) -> Result<Vec<f32>> {
        match self.ack_rx.recv().context("Flint TP rank 1 disconnected")? {
            FlRank1Ack::Logits(v) => Ok(v),
            FlRank1Ack::Err(e) => bail!("Flint TP rank 1 error: {e}"),
            _ => bail!("unexpected Flint TP rank 1 ack (expected logits)"),
        }
    }

    fn read_full_logits(&self) -> Result<Vec<f32>> {
        self.cmd_tx.send(FlRank1Cmd::ReadLocalLogits)?;
        let mut l0 = self.rank0.read_local_logits()?;
        let l1 = self.wait_logits()?;
        l0.extend_from_slice(&l1);
        Ok(l0)
    }

    fn generate_sampled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &CudaSampleCfg,
        mut rng: u64,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        self.cmd_tx.send(FlRank1Cmd::Prefill { ids: prompt.to_vec() })?;
        let r0 = self.rank0.prefill(prompt);
        self.wait_ok()?;
        let _ = r0?;
        let logits0 = self.read_full_logits()?;
        let mut next_tok = sample_host_logits(&logits0, cfg, &mut rng);
        self.cmd_tx.send(FlRank1Cmd::SavePrefixCkpt)?;
        let _ = self.rank0.save_prefix_ckpt();
        let _ = self.wait_ok();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.rank0.pos();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.rank0.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            self.cmd_tx.send(FlRank1Cmd::StepLogits { tok: next_tok, pos })?;
            let (_, mut l0) = self.rank0.step_logits(next_tok, pos)?;
            let l1 = self.wait_logits()?;
            l0.extend_from_slice(&l1);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            next_tok = sample_host_logits(&l0, cfg, &mut rng);
            pos += 1;
        }
        self.cmd_tx.send(FlRank1Cmd::SavePrefixCkpt)?;
        let _ = self.rank0.save_prefix_ckpt();
        let _ = self.wait_ok();
        Ok(stats)
    }
}

impl Drop for Tp2Flint {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(FlRank1Cmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

// ======================= Qwen3.5 / Qwen3.8 (`qwen35`) TP=2 Coordinator =======================

enum Q35Rank1Cmd {
    Reset,
    Prefill { ids: Vec<u32>, with_mtp: bool },
    StepM1 { tok: u32, pos: usize },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    PrimePrefix { prefix: Vec<u32> },
    RestorePrefixOrReset { prompt: Vec<u32>, need_mtp: bool },
    SavePrefixCkpt,
    ReadLocalLogits,
    GenerateGreedy { ids: Vec<u32>, max_new: usize, gate: Arc<TpSinkGate> },
    GenerateMtp { ids: Vec<u32>, max_new: usize, n_draft: usize, gate: Arc<TpSinkGate> },
    VramUsed,
    Shutdown,
}

enum Q35Rank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    Err(String),
}

pub struct Tp2Qwen35 {
    rank0: Qwen35Cuda,
    cmd_tx: mpsc::SyncSender<Q35Rank1Cmd>,
    ack_rx: mpsc::Receiver<Q35Rank1Ack>,
    worker: Option<JoinHandle<()>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
    n_draft: usize,
}

impl Tp2Qwen35 {
    fn spawn(rank0: Qwen35Cuda, mut rank1: Qwen35Cuda, comm: Arc<Tp2Comm>, n_draft: usize) -> Self {
        let dev_names = [rank0.device_name(), rank1.device_name()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Q35Rank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<Q35Rank1Ack>(2);
        let worker = std::thread::Builder::new()
            .name("lunatic-qwen35-tp-rank1".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    let res: Result<Q35Rank1Ack> = match cmd {
                        Q35Rank1Cmd::Shutdown => break,
                        Q35Rank1Cmd::Reset => rank1.reset().map(|()| Q35Rank1Ack::Ok),
                        Q35Rank1Cmd::Prefill { ids, with_mtp } => rank1.prefill(&ids, with_mtp).map(|_| Q35Rank1Ack::Ok),
                        Q35Rank1Cmd::StepM1 { tok, pos } => rank1.step_m1(tok, pos).map(|_| Q35Rank1Ack::Ok),
                        Q35Rank1Cmd::StepLogits { tok, pos } => {
                            rank1.step_logits(tok, pos).map(|(_, l)| Q35Rank1Ack::Logits(l))
                        }
                        Q35Rank1Cmd::EvalLogits { ids } => {
                            rank1.eval_local_logits(&ids).map(|(l, _)| Q35Rank1Ack::Logits(l))
                        }
                        Q35Rank1Cmd::PrimePrefix { prefix } => {
                            rank1.prime_prefix(&prefix).map(|_| Q35Rank1Ack::Ok)
                        }
                        Q35Rank1Cmd::RestorePrefixOrReset { prompt, need_mtp } => {
                            rank1.restore_prefix_or_reset(&prompt, need_mtp).map(|_| Q35Rank1Ack::Ok)
                        }
                        Q35Rank1Cmd::SavePrefixCkpt => rank1.save_prefix_ckpt().map(|()| Q35Rank1Ack::Ok),
                        Q35Rank1Cmd::ReadLocalLogits => rank1.read_local_logits().map(Q35Rank1Ack::Logits),
                        Q35Rank1Cmd::GenerateGreedy { ids, max_new, gate } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream(&ids, max_new, None, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| Q35Rank1Ack::Ok)
                        }
                        Q35Rank1Cmd::GenerateMtp { ids, max_new, n_draft, gate } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream_mtp(&ids, max_new, n_draft, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| Q35Rank1Ack::Ok)
                        }
                        Q35Rank1Cmd::VramUsed => Ok(Q35Rank1Ack::Vram(rank1.vram_used_bytes())),
                    };
                    let msg = match res {
                        Ok(a) => a,
                        Err(e) => Q35Rank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn Qwen35 TP rank1 thread");

        Self {
            rank0,
            cmd_tx,
            ack_rx,
            worker: Some(worker),
            comm,
            dev_names,
            n_draft,
        }
    }

    fn wait_ok(&self) -> Result<()> {
        match self.ack_rx.recv().context("Qwen35 TP rank 1 disconnected")? {
            Q35Rank1Ack::Ok | Q35Rank1Ack::Vram(_) | Q35Rank1Ack::Logits(_) => Ok(()),
            Q35Rank1Ack::Err(e) => bail!("Qwen35 TP rank 1 error: {e}"),
        }
    }

    fn wait_logits(&self) -> Result<Vec<f32>> {
        match self.ack_rx.recv().context("Qwen35 TP rank 1 disconnected")? {
            Q35Rank1Ack::Logits(v) => Ok(v),
            Q35Rank1Ack::Err(e) => bail!("Qwen35 TP rank 1 error: {e}"),
            _ => bail!("unexpected Qwen35 TP rank 1 ack (expected logits)"),
        }
    }

    fn read_full_logits(&self) -> Result<Vec<f32>> {
        self.cmd_tx.send(Q35Rank1Cmd::ReadLocalLogits)?;
        let mut l0 = self.rank0.read_local_logits()?;
        let l1 = self.wait_logits()?;
        l0.extend_from_slice(&l1);
        Ok(l0)
    }

    fn generate_sampled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &CudaSampleCfg,
        mut rng: u64,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        self.cmd_tx.send(Q35Rank1Cmd::Prefill { ids: prompt.to_vec(), with_mtp: false })?;
        let r0 = self.rank0.prefill(prompt, false);
        self.wait_ok()?;
        let _ = r0?;
        let logits0 = self.read_full_logits()?;
        let mut next_tok = sample_host_logits(&logits0, cfg, &mut rng);
        self.cmd_tx.send(Q35Rank1Cmd::SavePrefixCkpt)?;
        let _ = self.rank0.save_prefix_ckpt();
        let _ = self.wait_ok();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.rank0.pos();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.rank0.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            self.cmd_tx.send(Q35Rank1Cmd::StepLogits { tok: next_tok, pos })?;
            let (_, mut l0) = self.rank0.step_logits(next_tok, pos)?;
            let l1 = self.wait_logits()?;
            l0.extend_from_slice(&l1);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            next_tok = sample_host_logits(&l0, cfg, &mut rng);
            pos += 1;
        }
        self.cmd_tx.send(Q35Rank1Cmd::SavePrefixCkpt)?;
        let _ = self.rank0.save_prefix_ckpt();
        let _ = self.wait_ok();
        Ok(stats)
    }
}

impl Drop for Tp2Qwen35 {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(Q35Rank1Cmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

pub enum CudaEngine {
    InklingTp1(InklingCuda),
    InklingTp2(Box<Tp2Inkling>),
    Qwen4Tp1 { runner: Box<Qwen4Cuda>, n_draft: usize },
    Qwen4Tp2(Box<Tp2Qwen4>),
    FlintTp1(Box<FlintCuda>),
    FlintTp2(Box<Tp2Flint>),
    Qwen35Tp1 { runner: Box<Qwen35Cuda>, n_draft: usize },
    Qwen35Tp2(Box<Tp2Qwen35>),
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
        let sc_path = model_path.with_extension("qsc");
        let sc = sidecar::Sidecar::open(&sc_path)
            .with_context(|| format!("open sidecar {}", sc_path.display()))?;

        let vram0 = devs.iter().filter_map(|d| d.total_mem().ok()).min().unwrap_or(0);
        if arch == "qwen4exp" {
            let n_draft = if opts.load_mtp { 1 } else { 0 };
            let ple_pref = PleModePref::from_env();
            let def_ch = crate::qwen4::default_qwen4_prefill_chunk(tp_size, vram0, ctx_len);
            let eff_chunk = chunk.clamp(16, def_ch);
            return Self::open_qwen4_from_loaded(&g, &sc, ctx_len, eff_chunk, n_draft, None, ple_pref, tp_size, devices_spec);
        }

        if arch == "flint" {
            let def_ch = crate::runtime::default_prefill_chunk(tp_size, vram0);
            let eff_chunk = chunk.min(def_ch).max(16);
            return Self::open_flint_from_loaded(&g, &sc, ctx_len, eff_chunk, tp_size, devices_spec);
        }

        if arch == "qwen35" {
            let n_draft = if opts.load_mtp { 1 } else { 0 };
            let def_ch = crate::runtime::default_prefill_chunk(tp_size, vram0);
            let eff_chunk = chunk.min(def_ch).max(16);
            return Self::open_qwen35_from_loaded(&g, &sc, ctx_len, eff_chunk, n_draft, tp_size, devices_spec);
        }

        if arch != "inkling2_loop" && arch != "inkling2" {
            bail!(
                "GGUF architecture {arch:?} is not supported on CUDA (supported: inkling2_loop, inkling2, qwen4exp, flint, qwen35)"
            );
        }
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

    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4(
        model_path: &Path,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let g = gguf::Gguf::open(model_path)?;
        let sc_path = model_path.with_extension("qsc");
        let sc = sidecar::Sidecar::open(&sc_path)
            .with_context(|| format!("open sidecar {}", sc_path.display()))?;
        Self::open_qwen4_from_loaded(&g, &sc, ctx_len, chunk, n_draft, ple_path, ple_pref, tp_size, devices_spec)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_from_loaded(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let devs = resolve_tp_devices(tp_size, devices_spec)?;
        let load_mtp = n_draft > 0;
        let batch_m = if load_mtp { (n_draft + 1).min(4) } else { 1 };
        if tp_size == 1 {
            let runner = Qwen4Cuda::open_on_device(
                devs[0], g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp,
            )?;
            return Ok(Self::Qwen4Tp1 {
                runner: Box::new(runner),
                n_draft,
            });
        }
        let (r0, r1, comm) = Qwen4Cuda::open_tp2(
            [devs[0], devs[1]], g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp,
        )?;
        Ok(Self::Qwen4Tp2(Box::new(Tp2Qwen4::spawn(r0, r1, comm, n_draft))))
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

    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_tp2_simulated_on_single_gpu(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
    ) -> Result<Self> {
        let load_mtp = n_draft > 0;
        let batch_m = if load_mtp { (n_draft + 1).min(4) } else { 1 };
        let (r0, r1, comm) =
            Qwen4Cuda::open_tp2([dev, dev], g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp)?;
        Ok(Self::Qwen4Tp2(Box::new(Tp2Qwen4::spawn(r0, r1, comm, n_draft))))
    }

    pub fn open_flint(
        model_path: &Path,
        ctx_len: usize,
        chunk: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let g = gguf::Gguf::open(model_path)?;
        let sc_path = model_path.with_extension("qsc");
        let sc = sidecar::Sidecar::open(&sc_path)
            .with_context(|| format!("open sidecar {}", sc_path.display()))?;
        Self::open_flint_from_loaded(&g, &sc, ctx_len, chunk, tp_size, devices_spec)
    }

    pub fn open_flint_from_loaded(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        ctx_len: usize,
        chunk: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let devs = resolve_tp_devices(tp_size, devices_spec)?;
        if tp_size == 1 {
            let runner = FlintCuda::open_on_device(devs[0], g, sc, ctx_len, chunk)?;
            return Ok(Self::FlintTp1(Box::new(runner)));
        }
        let (r0, r1, comm) = FlintCuda::open_tp2([devs[0], devs[1]], g, sc, ctx_len, chunk)?;
        Ok(Self::FlintTp2(Box::new(Tp2Flint::spawn(r0, r1, comm))))
    }

    pub fn open_flint_tp2_simulated_on_single_gpu(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
    ) -> Result<Self> {
        let (r0, r1, comm) = FlintCuda::open_tp2([dev, dev], g, sc, ctx_len, chunk)?;
        Ok(Self::FlintTp2(Box::new(Tp2Flint::spawn(r0, r1, comm))))
    }

    pub fn open_qwen35(
        model_path: &Path,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let g = gguf::Gguf::open(model_path)?;
        let sc_path = model_path.with_extension("qsc");
        let sc = sidecar::Sidecar::open(&sc_path)
            .with_context(|| format!("open sidecar {}", sc_path.display()))?;
        Self::open_qwen35_from_loaded(&g, &sc, ctx_len, chunk, n_draft, tp_size, devices_spec)
    }

    pub fn open_qwen35_from_loaded(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let devs = resolve_tp_devices(tp_size, devices_spec)?;
        let load_mtp = n_draft > 0;
        if tp_size == 1 {
            let runner = Qwen35Cuda::open_on_device(devs[0], g, sc, ctx_len, chunk, load_mtp)?;
            return Ok(Self::Qwen35Tp1 { runner: Box::new(runner), n_draft });
        }
        let (r0, r1, comm) = Qwen35Cuda::open_tp2([devs[0], devs[1]], g, sc, ctx_len, chunk, load_mtp)?;
        Ok(Self::Qwen35Tp2(Box::new(Tp2Qwen35::spawn(r0, r1, comm, n_draft))))
    }

    pub fn open_qwen35_tp2_simulated_on_single_gpu(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
    ) -> Result<Self> {
        let (r0, r1, comm) = Qwen35Cuda::open_tp2([dev, dev], g, sc, ctx_len, chunk, n_draft > 0)?;
        Ok(Self::Qwen35Tp2(Box::new(Tp2Qwen35::spawn(r0, r1, comm, n_draft))))
    }

    pub fn is_inkling(&self) -> bool {
        matches!(self, Self::InklingTp1(_) | Self::InklingTp2(_))
    }

    pub fn is_qwen4(&self) -> bool {
        matches!(self, Self::Qwen4Tp1 { .. } | Self::Qwen4Tp2(_))
    }

    pub fn is_flint(&self) -> bool {
        matches!(self, Self::FlintTp1(_) | Self::FlintTp2(_))
    }

    pub fn is_qwen35(&self) -> bool {
        matches!(self, Self::Qwen35Tp1 { .. } | Self::Qwen35Tp2(_))
    }

    pub fn tp_size(&self) -> usize {
        match self {
            Self::InklingTp1(_) | Self::Qwen4Tp1 { .. } | Self::FlintTp1(_) | Self::Qwen35Tp1 { .. } => 1,
            Self::InklingTp2(_) | Self::Qwen4Tp2(_) | Self::FlintTp2(_) | Self::Qwen35Tp2(_) => 2,
        }
    }

    pub fn transport_mode(&self) -> Option<TpTransportMode> {
        match self {
            Self::InklingTp1(_) | Self::Qwen4Tp1 { .. } | Self::FlintTp1(_) | Self::Qwen35Tp1 { .. } => None,
            Self::InklingTp2(tp) => Some(tp.comm.mode),
            Self::Qwen4Tp2(tp) => Some(tp.comm.mode),
            Self::FlintTp2(tp) => Some(tp.comm.mode),
            Self::Qwen35Tp2(tp) => Some(tp.comm.mode),
        }
    }

    pub fn device_summary(&self) -> String {
        match self {
            Self::InklingTp1(r) => format!("TP=1 ({})", r.device_name()),
            Self::InklingTp2(tp) => format!("TP=2 ({} + {}, {:?})", tp.dev_names[0], tp.dev_names[1], tp.comm.mode),
            Self::Qwen4Tp1 { runner, .. } => format!("TP=1 ({})", runner.device_name()),
            Self::Qwen4Tp2(tp) => format!("TP=2 ({} + {}, {:?})", tp.dev_names[0], tp.dev_names[1], tp.comm.mode),
            Self::FlintTp1(r) => format!("TP=1 ({})", r.device_name()),
            Self::FlintTp2(tp) => format!("TP=2 ({} + {}, {:?})", tp.dev_names[0], tp.dev_names[1], tp.comm.mode),
            Self::Qwen35Tp1 { runner, .. } => format!("TP=1 ({})", runner.device_name()),
            Self::Qwen35Tp2(tp) => format!("TP=2 ({} + {}, {:?})", tp.dev_names[0], tp.dev_names[1], tp.comm.mode),
        }
    }

    pub fn backend_summary(&self) -> String {
        match self {
            Self::InklingTp1(_) | Self::InklingTp2(_) => format!(
                "cuda {}, {}, kv={}",
                self.device_summary(),
                if self.has_mtp() { "dspark bs=8" } else { "plain m=1" },
                if self.kv_fp8() { "fp8" } else { "bf16" }
            ),
            Self::Qwen4Tp1 { runner, n_draft } => format!(
                "cuda {}, qwen4exp {}, ple={}, kv={}",
                self.device_summary(),
                if runner.has_mtp && *n_draft > 0 { format!("mtp n_draft={n_draft}") } else { "plain m=1".into() },
                runner.ple_mode_label(),
                if runner.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::Qwen4Tp2(tp) => format!(
                "cuda {}, qwen4exp {}, ple={}, kv={}",
                self.device_summary(),
                if tp.rank0.has_mtp && tp.n_draft > 0 { format!("mtp n_draft={}", tp.n_draft) } else { "plain m=1".into() },
                tp.rank0.ple_mode_label(),
                if tp.rank0.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::FlintTp1(r) => format!(
                "cuda {}, flint nvfp4, kv={}",
                self.device_summary(),
                if r.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::FlintTp2(tp) => format!(
                "cuda {}, flint nvfp4, kv={}",
                self.device_summary(),
                if tp.rank0.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::Qwen35Tp1 { runner, n_draft } => format!(
                "cuda {}, qwen35 {}, kv={}",
                self.device_summary(),
                if runner.has_mtp && *n_draft > 0 { format!("mtp n_draft={n_draft}") } else { "plain m=1".into() },
                if runner.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::Qwen35Tp2(tp) => format!(
                "cuda {}, qwen35 {}, kv={}",
                self.device_summary(),
                if tp.rank0.has_mtp && tp.n_draft > 0 { format!("mtp n_draft={}", tp.n_draft) } else { "plain m=1".into() },
                if tp.rank0.kv_q8 { "q8_0" } else { "f16" }
            ),
        }
    }

    pub fn ple_mode_label(&self) -> &'static str {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.ple_mode_label(),
            Self::Qwen4Tp2(tp) => tp.rank0.ple_mode_label(),
            _ => "None",
        }
    }

    pub fn sm(&self) -> Sm {
        match self {
            Self::InklingTp1(r) => r.sm(),
            Self::InklingTp2(tp) => tp.rank0.sm(),
            Self::Qwen4Tp1 { runner, .. } => runner.sm,
            Self::Qwen4Tp2(tp) => tp.rank0.sm,
            Self::FlintTp1(r) => r.sm,
            Self::FlintTp2(tp) => tp.rank0.sm,
            Self::Qwen35Tp1 { runner, .. } => runner.sm,
            Self::Qwen35Tp2(tp) => tp.rank0.sm,
        }
    }

    pub fn opts(&self) -> CudaOpts {
        match self {
            Self::InklingTp1(r) => r.opts(),
            Self::InklingTp2(tp) => tp.rank0.opts(),
            Self::Qwen4Tp1 { runner, .. } => CudaOpts::fast(runner.has_mtp),
            Self::Qwen4Tp2(tp) => CudaOpts::fast(tp.rank0.has_mtp),
            Self::FlintTp1(_) | Self::FlintTp2(_) => CudaOpts::fast(false),
            Self::Qwen35Tp1 { runner, .. } => CudaOpts::fast(runner.has_mtp),
            Self::Qwen35Tp2(tp) => CudaOpts::fast(tp.rank0.has_mtp),
        }
    }

    pub fn chunk(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.chunk,
            Self::InklingTp2(tp) => tp.rank0.chunk,
            Self::Qwen4Tp1 { runner, .. } => runner.chunk,
            Self::Qwen4Tp2(tp) => tp.rank0.chunk,
            Self::FlintTp1(r) => r.chunk,
            Self::FlintTp2(tp) => tp.rank0.chunk,
            Self::Qwen35Tp1 { runner, .. } => runner.chunk,
            Self::Qwen35Tp2(tp) => tp.rank0.chunk,
        }
    }

    pub fn pos(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.pos(),
            Self::InklingTp2(tp) => tp.rank0.pos(),
            Self::Qwen4Tp1 { runner, .. } => runner.pos(),
            Self::Qwen4Tp2(tp) => tp.rank0.pos(),
            Self::FlintTp1(r) => r.pos(),
            Self::FlintTp2(tp) => tp.rank0.pos(),
            Self::Qwen35Tp1 { runner, .. } => runner.pos(),
            Self::Qwen35Tp2(tp) => tp.rank0.pos(),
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
            Self::Qwen4Tp1 { runner, n_draft } => runner.has_mtp && *n_draft > 0,
            Self::Qwen4Tp2(tp) => tp.rank0.has_mtp && tp.n_draft > 0,
            Self::FlintTp1(_) | Self::FlintTp2(_) => false,
            Self::Qwen35Tp1 { runner, n_draft } => runner.has_mtp && *n_draft > 0,
            Self::Qwen35Tp2(tp) => tp.rank0.has_mtp && tp.n_draft > 0,
        }
    }

    pub fn kv_fp8(&self) -> bool {
        match self {
            Self::InklingTp1(r) => r.kv_fp8(),
            Self::InklingTp2(tp) => tp.rank0.kv_fp8(),
            Self::Qwen4Tp1 { runner, .. } => runner.kv_q8,
            Self::Qwen4Tp2(tp) => tp.rank0.kv_q8,
            Self::FlintTp1(r) => r.kv_q8,
            Self::FlintTp2(tp) => tp.rank0.kv_q8,
            Self::Qwen35Tp1 { runner, .. } => runner.kv_q8,
            Self::Qwen35Tp2(tp) => tp.rank0.kv_q8,
        }
    }

    pub fn num_slots(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.num_slots(),
            Self::InklingTp2(tp) => tp.rank0.num_slots(),
            _ => 1,
        }
    }

    pub fn slot_ctx_cap(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.slot_ctx_cap(),
            Self::InklingTp2(tp) => tp.rank0.slot_ctx_cap(),
            Self::Qwen4Tp1 { runner, .. } => runner.ctx_cap,
            Self::Qwen4Tp2(tp) => tp.rank0.ctx_cap,
            Self::FlintTp1(r) => r.ctx_cap,
            Self::FlintTp2(tp) => tp.rank0.ctx_cap,
            Self::Qwen35Tp1 { runner, .. } => runner.ctx_cap,
            Self::Qwen35Tp2(tp) => tp.rank0.ctx_cap,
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
            Self::Qwen4Tp1 { runner, .. } => Ok(vec![runner.vram_used_bytes()]),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::VramUsed)?;
                let v0 = tp.rank0.vram_used_bytes();
                let v1 = match tp.ack_rx.recv()? {
                    Q4Rank1Ack::Vram(v) => v,
                    Q4Rank1Ack::Err(e) => bail!("Qwen4 TP rank 1 error: {e}"),
                    _ => 0,
                };
                Ok(vec![v0, v1])
            }
            Self::FlintTp1(r) => Ok(vec![r.vram_used_bytes()]),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::VramUsed)?;
                let v0 = tp.rank0.vram_used_bytes();
                let v1 = match tp.ack_rx.recv()? {
                    FlRank1Ack::Vram(v) => v,
                    FlRank1Ack::Err(e) => bail!("Flint TP rank 1 error: {e}"),
                    _ => 0,
                };
                Ok(vec![v0, v1])
            }
            Self::Qwen35Tp1 { runner, .. } => Ok(vec![runner.vram_used_bytes()]),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::VramUsed)?;
                let v0 = tp.rank0.vram_used_bytes();
                let v1 = match tp.ack_rx.recv()? {
                    Q35Rank1Ack::Vram(v) => v,
                    Q35Rank1Ack::Err(e) => bail!("Qwen35 TP rank 1 error: {e}"),
                    _ => 0,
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
            Self::Qwen4Tp1 { runner, .. } => runner.reset(),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                r0.and(r1)
            }
            Self::FlintTp1(r) => r.reset(),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                r0.and(r1)
            }
            Self::Qwen35Tp1 { runner, .. } => runner.reset(),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                r0.and(r1)
            }
        }
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        match self {
            Self::InklingTp1(_) | Self::InklingTp2(_) => Ok(0),
            Self::Qwen4Tp1 { runner, .. } => runner.prime_prefix(prefix),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::PrimePrefix { prefix: prefix.to_vec() })?;
                let r0 = tp.rank0.prime_prefix(prefix);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.prime_prefix(prefix),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::PrimePrefix { prefix: prefix.to_vec() })?;
                let r0 = tp.rank0.prime_prefix(prefix);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.prime_prefix(prefix),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::PrimePrefix { prefix: prefix.to_vec() })?;
                let r0 = tp.rank0.prime_prefix(prefix);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
        }
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32], need_mtp: bool) -> Result<usize> {
        match self {
            Self::InklingTp1(_) | Self::InklingTp2(_) => {
                self.reset()?;
                Ok(0)
            }
            Self::Qwen4Tp1 { runner, .. } => runner.restore_prefix_or_reset(prompt, need_mtp),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::RestorePrefixOrReset {
                    prompt: prompt.to_vec(),
                    need_mtp,
                })?;
                let r0 = tp.rank0.restore_prefix_or_reset(prompt, need_mtp);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.restore_prefix_or_reset(prompt),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::RestorePrefixOrReset { prompt: prompt.to_vec() })?;
                let r0 = tp.rank0.restore_prefix_or_reset(prompt);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.restore_prefix_or_reset(prompt, need_mtp),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::RestorePrefixOrReset {
                    prompt: prompt.to_vec(),
                    need_mtp,
                })?;
                let r0 = tp.rank0.restore_prefix_or_reset(prompt, need_mtp);
                let r1 = tp.wait_ok();
                r1?;
                r0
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
            Self::Qwen4Tp1 { runner, .. } => runner.prefill(ids, capture_taps),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::Prefill {
                    ids: ids.to_vec(),
                    with_mtp: capture_taps,
                })?;
                let r0 = tp.rank0.prefill(ids, capture_taps);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.prefill(ids),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::Prefill { ids: ids.to_vec() })?;
                let r0 = tp.rank0.prefill(ids);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.prefill(ids, capture_taps),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::Prefill {
                    ids: ids.to_vec(),
                    with_mtp: capture_taps,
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
            Self::Qwen4Tp1 { runner, .. } => runner.step_logits(tok, pos),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::StepLogits { tok, pos })?;
                let (arg, mut l0) = tp.rank0.step_logits(tok, pos)?;
                let l1 = tp.wait_logits()?;
                l0.extend_from_slice(&l1);
                Ok((arg, l0))
            }
            Self::FlintTp1(r) => r.step_logits(tok, pos),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::StepLogits { tok, pos })?;
                let (arg, mut l0) = tp.rank0.step_logits(tok, pos)?;
                let l1 = tp.wait_logits()?;
                l0.extend_from_slice(&l1);
                Ok((arg, l0))
            }
            Self::Qwen35Tp1 { runner, .. } => runner.step_logits(tok, pos),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::StepLogits { tok, pos })?;
                let (arg, mut l0) = tp.rank0.step_logits(tok, pos)?;
                let l1 = tp.wait_logits()?;
                l0.extend_from_slice(&l1);
                Ok((arg, l0))
            }
        }
    }

    pub fn debug_read_captured_taps(&self, row: usize) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::InklingTp1(r) => r.debug_read_captured_taps(row),
            Self::InklingTp2(tp) => tp.rank0.debug_read_captured_taps(row),
            _ => Ok(Vec::new()),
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
            Self::Qwen4Tp1 { runner, .. } => runner.step_m1(tok, pos),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::StepM1 { tok, pos })?;
                let r0 = tp.rank0.step_m1(tok, pos);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.step_m1(tok, pos),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::StepM1 { tok, pos })?;
                let r0 = tp.rank0.step_m1(tok, pos);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.step_m1(tok, pos),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::StepM1 { tok, pos })?;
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
            Self::Qwen4Tp1 { runner, .. } => runner.eval_local_logits(ids),
            Self::Qwen4Tp2(tp) => {
                tp.cmd_tx.send(Q4Rank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let (mut l0, hit) = tp.rank0.eval_local_logits(ids)?;
                let l1 = tp.wait_logits()?;
                l0.extend_from_slice(&l1);
                Ok((l0, hit))
            }
            Self::FlintTp1(r) => r.eval_local_logits(ids),
            Self::FlintTp2(tp) => {
                tp.cmd_tx.send(FlRank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let (mut l0, hit) = tp.rank0.eval_local_logits(ids)?;
                let l1 = tp.wait_logits()?;
                l0.extend_from_slice(&l1);
                Ok((l0, hit))
            }
            Self::Qwen35Tp1 { runner, .. } => runner.eval_local_logits(ids),
            Self::Qwen35Tp2(tp) => {
                tp.cmd_tx.send(Q35Rank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let (mut l0, hit) = tp.rank0.eval_local_logits(ids)?;
                let l1 = tp.wait_logits()?;
                l0.extend_from_slice(&l1);
                Ok((l0, hit))
            }
        }
    }

    /// Tokens restored from the GPU prefix cache by the most recent `chat_stream` call
    /// (0 for Inkling, which resets instead of restoring).
    pub fn last_prefix_hit(&self) -> usize {
        match self {
            Self::InklingTp1(_) | Self::InklingTp2(_) => 0,
            Self::Qwen4Tp1 { runner, .. } => runner.last_prefix_hit,
            Self::Qwen4Tp2(tp) => tp.rank0.last_prefix_hit,
            Self::FlintTp1(r) => r.last_prefix_hit,
            Self::FlintTp2(tp) => tp.rank0.last_prefix_hit,
            Self::Qwen35Tp1 { runner, .. } => runner.last_prefix_hit,
            Self::Qwen35Tp2(tp) => tp.rank0.last_prefix_hit,
        }
    }

    /// High-level chat entry point: resets Inkling (preserving pinned-host PrefixCache) or restores
    /// Qwen4/Flint/Qwen35's GPU PrefixSlot, then streams generation.
    pub fn chat_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        match self {
            Self::InklingTp1(_) | Self::InklingTp2(_) => {
                self.reset()?;
                self.generate_stream(ids, max_new, sample, sink)
            }
            _ => {
                let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                let use_mtp = self.has_mtp()
                    && (greedy || (self.is_qwen4() && sample.is_some_and(|(sc, _)| Qwen4Cuda::can_stochastic_mtp(sc))));
                let hit = self.restore_prefix_or_reset(ids, use_mtp)?;
                let suffix = &ids[hit..];
                self.generate_stream(suffix, max_new, sample, sink)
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
            Self::Qwen4Tp1 { runner, n_draft } => {
                let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut wrapped = |t: u32| -> bool {
                    out.push(t);
                    sink(t)
                };
                let stats = if greedy && runner.has_mtp && *n_draft > 0 {
                    runner.generate_stream_mtp(ids, max_new, *n_draft, &mut wrapped)?
                } else if let Some((sc, seed)) = sample {
                    if !greedy && runner.has_mtp && *n_draft > 0 && Qwen4Cuda::can_stochastic_mtp(sc) {
                        runner.generate_stream_mtp_sampled_synced(ids, max_new, *n_draft, sc, seed, None, &mut wrapped)?
                    } else {
                        runner.generate_stream(ids, max_new, sample, &mut wrapped)?
                    }
                } else {
                    runner.generate_stream(ids, max_new, sample, &mut wrapped)?
                };
                Ok((out, stats))
            }
            Self::Qwen4Tp2(tp) => {
                let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                if !greedy {
                    let (cfg, seed) = sample.unwrap();
                    let stats = tp.generate_sampled(ids, max_new, cfg, seed, &mut |t| {
                        out.push(t);
                        sink(t)
                    })?;
                    return Ok((out, stats));
                }
                let gate = Arc::new(TpSinkGate::new());
                let use_mtp = tp.rank0.has_mtp && tp.n_draft > 0;
                if use_mtp {
                    let draft_sync = Arc::new(TpDraftSync::new());
                    tp.cmd_tx.send(Q4Rank1Cmd::GenerateMtp {
                        ids: ids.to_vec(),
                        max_new,
                        n_draft: tp.n_draft,
                        gate: Arc::clone(&gate),
                        draft_sync: Arc::clone(&draft_sync),
                    })?;
                    let mut seq = 0u64;
                    let r0 = tp.rank0.generate_stream_mtp_synced(ids, max_new, tp.n_draft, Some((&draft_sync, true)), &mut |t| {
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    let r1 = tp.wait_ok();
                    r1?;
                    if std::env::var_os("LUNATIC_LOG_DRAFT_SYNC").is_some() && draft_sync.mismatches() > 0 {
                        eprintln!("[TpDraftSync] resolved {} rank0/rank1 draft mismatch(es)", draft_sync.mismatches());
                    }
                    Ok((out, r0?))
                } else {
                    tp.cmd_tx.send(Q4Rank1Cmd::GenerateGreedy {
                        ids: ids.to_vec(),
                        max_new,
                        gate: Arc::clone(&gate),
                    })?;
                    let mut seq = 0u64;
                    let r0 = tp.rank0.generate_stream(ids, max_new, None, &mut |t| {
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    let r1 = tp.wait_ok();
                    r1?;
                    Ok((out, r0?))
                }
            }
            Self::FlintTp1(r) => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = r.generate_stream(ids, max_new, sample, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
            Self::FlintTp2(tp) => {
                let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                if !greedy {
                    let (cfg, seed) = sample.unwrap();
                    let stats = tp.generate_sampled(ids, max_new, cfg, seed, &mut |t| {
                        out.push(t);
                        sink(t)
                    })?;
                    return Ok((out, stats));
                }
                let gate = Arc::new(TpSinkGate::new());
                tp.cmd_tx.send(FlRank1Cmd::GenerateGreedy {
                    ids: ids.to_vec(),
                    max_new,
                    gate: Arc::clone(&gate),
                })?;
                let mut seq = 0u64;
                let r0 = tp.rank0.generate_stream(ids, max_new, None, &mut |t| {
                    out.push(t);
                    let ok = sink(t);
                    seq += 1;
                    gate.publish(seq, ok);
                    ok
                });
                let r1 = tp.wait_ok();
                r1?;
                Ok((out, r0?))
            }
            Self::Qwen35Tp1 { runner, n_draft } => {
                let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut wrapped = |t: u32| -> bool {
                    out.push(t);
                    sink(t)
                };
                let stats = if greedy && runner.has_mtp && *n_draft > 0 {
                    runner.generate_stream_mtp(ids, max_new, *n_draft, &mut wrapped)?
                } else {
                    runner.generate_stream(ids, max_new, sample, &mut wrapped)?
                };
                Ok((out, stats))
            }
            Self::Qwen35Tp2(tp) => {
                let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                if !greedy {
                    let (cfg, seed) = sample.unwrap();
                    let stats = tp.generate_sampled(ids, max_new, cfg, seed, &mut |t| {
                        out.push(t);
                        sink(t)
                    })?;
                    return Ok((out, stats));
                }
                let gate = Arc::new(TpSinkGate::new());
                let use_mtp = tp.rank0.has_mtp && tp.n_draft > 0;
                if use_mtp {
                    tp.cmd_tx.send(Q35Rank1Cmd::GenerateMtp {
                        ids: ids.to_vec(),
                        max_new,
                        n_draft: tp.n_draft,
                        gate: Arc::clone(&gate),
                    })?;
                    let mut seq = 0u64;
                    let r0 = tp.rank0.generate_stream_mtp(ids, max_new, tp.n_draft, &mut |t| {
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    let r1 = tp.wait_ok();
                    r1?;
                    Ok((out, r0?))
                } else {
                    tp.cmd_tx.send(Q35Rank1Cmd::GenerateGreedy {
                        ids: ids.to_vec(),
                        max_new,
                        gate: Arc::clone(&gate),
                    })?;
                    let mut seq = 0u64;
                    let r0 = tp.rank0.generate_stream(ids, max_new, None, &mut |t| {
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    let r1 = tp.wait_ok();
                    r1?;
                    Ok((out, r0?))
                }
            }
        }
    }

    pub fn generate_stream_plain_qwen4(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        match self {
            Self::Qwen4Tp1 { runner, .. } => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = runner.generate_stream(ids, max_new, None, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
            Self::Qwen4Tp2(tp) => {
                let gate = Arc::new(TpSinkGate::new());
                tp.cmd_tx.send(Q4Rank1Cmd::GenerateGreedy {
                    ids: ids.to_vec(),
                    max_new,
                    gate: Arc::clone(&gate),
                })?;
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut seq = 0u64;
                let r0 = tp.rank0.generate_stream(ids, max_new, None, &mut |t| {
                    out.push(t);
                    let ok = sink(t);
                    seq += 1;
                    gate.publish(seq, ok);
                    ok
                });
                let r1 = tp.wait_ok();
                r1?;
                Ok((out, r0?))
            }
            _ => self.generate_stream(ids, max_new, None, sink),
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
            _ => self.reset(),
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
            _ => bail!("multi-slot ragged prefill is only supported on InklingCuda"),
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
            _ => bail!("multi-slot batched decode is only supported on InklingCuda"),
        }
    }
}

// ======================= HF Qwen4 NVFP4 + DFlash2 TP=2 Lockstep Coordinator =======================

enum Q4HfRank1Cmd {
    Reset,
    ResetSeqSlot {
        slot: usize,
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
    VramUsed,
    Shutdown,
}

enum Q4HfRank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    Err(String),
}

pub struct Tp2Qwen4Hf {
    rank0: Qwen4HfCuda,
    cmd_tx: mpsc::SyncSender<Q4HfRank1Cmd>,
    ack_rx: mpsc::Receiver<Q4HfRank1Ack>,
    worker: Option<JoinHandle<()>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
}

impl Tp2Qwen4Hf {
    fn spawn(rank0: Qwen4HfCuda, mut rank1: Qwen4HfCuda, comm: Arc<Tp2Comm>) -> Self {
        let dev_names = [rank0.device_name().to_string(), rank1.device_name().to_string()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Q4HfRank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<Q4HfRank1Ack>(2);
        let worker = std::thread::Builder::new()
            .name("lunatic-tp-q4hf-rank1".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    let res: Result<Q4HfRank1Ack> = match cmd {
                        Q4HfRank1Cmd::Shutdown => break,
                        Q4HfRank1Cmd::Reset => rank1.reset().map(|()| Q4HfRank1Ack::Ok),
                        Q4HfRank1Cmd::ResetSeqSlot { slot } => {
                            rank1.reset_seq_slot(slot).map(|()| Q4HfRank1Ack::Ok)
                        }
                        Q4HfRank1Cmd::EvalLogits { ids } => {
                            rank1.eval_logits(&ids).map(Q4HfRank1Ack::Logits)
                        }
                        Q4HfRank1Cmd::Generate { ids, max_new, sample, gate } => {
                            let mut seq = 0u64;
                            let sc_ref = sample.as_ref().map(|(c, s)| (c, *s));
                            rank1
                                .generate_stream(&ids, max_new, sc_ref, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| Q4HfRank1Ack::Ok)
                        }
                        Q4HfRank1Cmd::VramUsed => Ok(Q4HfRank1Ack::Vram(rank1.vram_used_bytes())),
                    };
                    let msg = match res {
                        Ok(a) => a,
                        Err(e) => Q4HfRank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn TP q4hf rank1 thread");

        Self {
            rank0,
            cmd_tx,
            ack_rx,
            worker: Some(worker),
            comm,
            dev_names,
        }
    }

    pub fn open(
        dir: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let devs = resolve_tp_devices(2, devices_spec)?;
        let (r0, r1, comm) = Qwen4HfCuda::open_tp2(dir, draft_path, [devs[0], devs[1]], ctx_len, chunk, opts)?;
        Ok(Self::spawn(r0, r1, comm))
    }

    pub fn open_simulated_on_single_gpu(
        dir: &Path,
        draft_path: Option<&Path>,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
    ) -> Result<Self> {
        let (r0, r1, comm) = Qwen4HfCuda::open_tp2_simulated_on_single_gpu(dir, draft_path, dev, ctx_len, chunk, opts)?;
        Ok(Self::spawn(r0, r1, comm))
    }

    fn wait_ok(&self) -> Result<()> {
        match self.ack_rx.recv().context("TP q4hf rank 1 worker disconnected")? {
            Q4HfRank1Ack::Ok | Q4HfRank1Ack::Vram(_) | Q4HfRank1Ack::Logits(_) => Ok(()),
            Q4HfRank1Ack::Err(e) => bail!("TP q4hf rank 1 error: {e}"),
        }
    }

    pub fn has_draft(&self) -> bool {
        self.rank0.has_draft()
    }

    pub fn kv_fp8(&self) -> bool {
        self.rank0.kv_fp8()
    }

    pub fn num_slots(&self) -> usize {
        self.rank0.num_slots()
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.rank0.slot_ctx_cap()
    }

    pub fn device_names(&self) -> &[String; 2] {
        &self.dev_names
    }

    pub fn transport_mode(&self) -> TpTransportMode {
        self.comm.mode
    }

    pub fn vram_used_bytes_per_rank(&self) -> Result<[usize; 2]> {
        let v0 = self.rank0.vram_used_bytes();
        self.cmd_tx.send(Q4HfRank1Cmd::VramUsed)?;
        match self.ack_rx.recv().context("TP q4hf rank 1 disconnected")? {
            Q4HfRank1Ack::Vram(v1) => Ok([v0, v1]),
            Q4HfRank1Ack::Err(e) => bail!("TP q4hf rank 1 error: {e}"),
            _ => bail!("unexpected ack for VramUsed"),
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.cmd_tx.send(Q4HfRank1Cmd::Reset)?;
        let r0 = self.rank0.reset();
        let r1 = self.wait_ok();
        r1?;
        r0
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        self.cmd_tx.send(Q4HfRank1Cmd::ResetSeqSlot { slot })?;
        let r0 = self.rank0.reset_seq_slot(slot);
        let r1 = self.wait_ok();
        r1?;
        r0
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.cmd_tx.send(Q4HfRank1Cmd::EvalLogits { ids: ids.to_vec() })?;
        let r0 = self.rank0.eval_logits(ids);
        let r1: Result<Vec<f32>> = match self.ack_rx.recv().context("TP q4hf rank 1 disconnected")? {
            Q4HfRank1Ack::Logits(v) => Ok(v),
            Q4HfRank1Ack::Err(e) => bail!("TP q4hf rank 1 error: {e}"),
            _ => bail!("unexpected ack for EvalLogits"),
        };
        let mut full = r0?;
        full.extend_from_slice(&r1?);
        Ok(full)
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let gate = Arc::new(TpSinkGate::new());
        self.cmd_tx.send(Q4HfRank1Cmd::Generate {
            ids: prompt.to_vec(),
            max_new,
            sample: sample.map(|(c, s)| (*c, s)),
            gate: Arc::clone(&gate),
        })?;
        let mut seq = 0u64;
        let r0 = self.rank0.generate_stream(prompt, max_new, sample, &mut |t| {
            let keep = sink(t);
            seq += 1;
            gate.publish(seq, keep);
            keep
        });
        if r0.is_err() {
            gate.publish(u64::MAX >> 1, false);
        }
        let r1 = self.wait_ok();
        r1?;
        r0
    }
}

impl Drop for Tp2Qwen4Hf {
    fn drop(&mut self) {
        let _ = self.cmd_tx.send(Q4HfRank1Cmd::Shutdown);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
