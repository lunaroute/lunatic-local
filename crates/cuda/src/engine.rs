//! Unified multi-GPU (`TP=1` & PCIe `TP=2`) CUDA engine coordinator supporting both
//! HuggingFace safetensors directories (`Inkling-2-Mini`) and `.gguf` + `.qsc` sidecar checkpoints
//! (`Inkling-2-Mini`, `Qwen4-35B-A3B`).

use crate::cluster::{
    ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind, ClusterHandshake, ClusterMaster,
    ClusterPeerLost, PeerSpec, DEFAULT_SHUTDOWN_TIMEOUT,
};
use crate::flint::FlintCuda;
use crate::glimmer::GlimmerCuda;
use crate::glimmer_q4k::{GlimmerQ4kCuda, TpNGlimmer};
use crate::qwen35::Qwen35Cuda;
use crate::qwen4::{PleModePref, Qwen4Cuda, Qwen4PpBundle, TpDraftSync};
use crate::qwen4_runner::Qwen4Cuda as Qwen4HfCuda;
use crate::rdma_proxy::RdmaMailbox;
use crate::runner::{
    sample_host_logits_with_presence, CudaOpts, CudaSampleCfg, CudaSpecStats, InklingCuda, TpInklingDraftSync,
};
use crate::runtime::{Context, Device, Sm};
use crate::tp::{resolve_pp_tp_devices, resolve_tp_devices, PpLink, PpPleComm, Tp2Comm, Tp4Comm, TpTransportMode};
use anyhow::{bail, ensure, Context as _, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

const TOKEN_GATE_MAX_SEQ: u64 = 0x03FF_FFFE;
const TOKEN_GATE_STOP_SEQ: u64 = 0x03FF_FFFF;
const TOKEN_GATE_MAGIC1: u64 = 0x7A4D_5B2C_1E8F_3901;
const TOKEN_GATE_MAGIC2: u64 = 0xD1B5_4A32_D192_ED03;

#[inline]
fn token_gate_wire_seq(epoch: u64, seq1: u64) -> u64 {
    let e = epoch.max(1);
    (e << 28) | ((seq1 & 0x03FF_FFFF) << 2) | 2
}

#[inline]
fn token_gate_checks(epoch: u64, pub_seq: u64, stop_seq: u64) -> (u64, u64) {
    let c1 = pub_seq ^ stop_seq ^ epoch ^ TOKEN_GATE_MAGIC1;
    let c2 = pub_seq
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ stop_seq.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ epoch
        ^ TOKEN_GATE_MAGIC2;
    (c1, c2)
}

/// Lock-free L3-cache (`Local`) or RoCEv2 RDMA mailbox (`Remote`) token-sink gate keeping peer
/// ranks' `sink(t)` return values 100% synchronized with Rank 0's HTTP SSE `sink(t)` (including
/// multi-token MTP/DFlash bursts & sudden client disconnects).
///
/// On `Remote`, uses `RdmaMailbox` slot `2` (`wire_seq = (epoch << 28) | (seq1 << 2) | 2`),
/// completely disjoint from [`TpDraftSync`]'s slots `0` and `1`. Each 32-byte inline packet carries
/// cumulative `(pub_seq, stop_seq)` plus integrity hashes so multi-token bursts can safely coalesce
/// without losing an early stop or reading torn state.
pub enum TpTokenGate {
    Local {
        pub_seq: AtomicU64,
        stop_seq: AtomicU64,
    },
    Remote {
        mailbox: Arc<RdmaMailbox>,
        is_rank0: bool,
        epoch: AtomicU64,
        pub_seq: AtomicU64,
        stop_seq: AtomicU64,
    },
}

type TpSinkGate = TpTokenGate;

impl TpTokenGate {
    pub fn new() -> Self {
        Self::Local {
            pub_seq: AtomicU64::new(0),
            stop_seq: AtomicU64::new(u64::MAX),
        }
    }

    pub fn new_remote(mailbox: Arc<RdmaMailbox>, is_rank0: bool, epoch: u64) -> Self {
        Self::Remote {
            mailbox,
            is_rank0,
            epoch: AtomicU64::new(epoch.max(1)),
            pub_seq: AtomicU64::new(0),
            stop_seq: AtomicU64::new(u64::MAX),
        }
    }

    #[inline]
    pub fn is_remote(&self) -> bool {
        matches!(self, Self::Remote { .. })
    }

    pub fn reset(&self) {
        match self {
            Self::Local { pub_seq, stop_seq } => {
                pub_seq.store(0, Ordering::Release);
                stop_seq.store(u64::MAX, Ordering::Release);
            }
            Self::Remote { epoch, pub_seq, stop_seq, .. } => {
                pub_seq.store(0, Ordering::Release);
                stop_seq.store(u64::MAX, Ordering::Release);
                epoch.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    #[inline]
    pub fn publish(&self, seq1: u64, keep_going: bool) {
        match self {
            Self::Local { pub_seq, stop_seq } => {
                if !keep_going {
                    let _ = stop_seq.fetch_min(seq1, Ordering::Release);
                }
                pub_seq.store(seq1, Ordering::Release);
            }
            Self::Remote { mailbox, is_rank0, epoch, pub_seq, stop_seq } => {
                if !*is_rank0 {
                    return;
                }
                if !keep_going {
                    let _ = stop_seq.fetch_min(seq1, Ordering::Release);
                }
                pub_seq.fetch_max(seq1, Ordering::Release);
                let cur_pub = pub_seq.load(Ordering::Acquire);
                let cur_stop = stop_seq.load(Ordering::Acquire);
                let ep = epoch.load(Ordering::Acquire);
                let wire_s = if seq1 >= (u64::MAX >> 2) {
                    TOKEN_GATE_STOP_SEQ
                } else {
                    seq1.min(TOKEN_GATE_MAX_SEQ)
                };
                let (c1, c2) = token_gate_checks(ep, cur_pub, cur_stop);
                let mut buf = [0u8; 32];
                buf[0..8].copy_from_slice(&cur_pub.to_le_bytes());
                buf[8..16].copy_from_slice(&cur_stop.to_le_bytes());
                buf[16..24].copy_from_slice(&c1.to_le_bytes());
                buf[24..32].copy_from_slice(&c2.to_le_bytes());
                let _ = mailbox.send_bytes(token_gate_wire_seq(ep, wire_s), &buf);
            }
        }
    }

    #[inline]
    pub fn wait(&self, seq1: u64) -> bool {
        match self {
            Self::Local { pub_seq, stop_seq } => loop {
                if pub_seq.load(Ordering::Acquire) >= seq1 {
                    return seq1 < stop_seq.load(Ordering::Acquire);
                }
                std::hint::spin_loop();
            },
            Self::Remote { mailbox, epoch, pub_seq, stop_seq, .. } => {
                if pub_seq.load(Ordering::Acquire) >= seq1 {
                    return seq1 < stop_seq.load(Ordering::Acquire);
                }
                let ep = epoch.load(Ordering::Acquire);
                let wire_seq = token_gate_wire_seq(ep, seq1.min(TOKEN_GATE_MAX_SEQ));
                loop {
                    let Some(bytes) = mailbox.recv_bytes(wire_seq) else {
                        return false;
                    };
                    if bytes.len() == 32 {
                        let p = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                        let s = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                        let c1 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
                        let c2 = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
                        let (e1, e2) = token_gate_checks(ep, p, s);
                        if c1 == e1 && c2 == e2 && p >= seq1 {
                            stop_seq.fetch_min(s, Ordering::Release);
                            pub_seq.fetch_max(p, Ordering::Release);
                            return seq1 < stop_seq.load(Ordering::Acquire);
                        }
                    }
                    if mailbox.is_aborted() {
                        return false;
                    }
                    std::hint::spin_loop();
                }
            }
        }
    }

    /// Unblocks any Rank 1 waiting in [`wait`](Self::wait) and forces `false`.
    #[inline]
    pub fn abort(&self) {
        match self {
            Self::Local { .. } => {
                self.publish(u64::MAX >> 1, false);
            }
            Self::Remote { mailbox, is_rank0, epoch, pub_seq, stop_seq } => {
                stop_seq.store(0, Ordering::Release);
                pub_seq.store(u64::MAX >> 1, Ordering::Release);
                if *is_rank0 {
                    let ep = epoch.load(Ordering::Acquire);
                    let cur_pub = u64::MAX >> 1;
                    let cur_stop = 0u64;
                    let (c1, c2) = token_gate_checks(ep, cur_pub, cur_stop);
                    let mut buf = [0u8; 32];
                    buf[0..8].copy_from_slice(&cur_pub.to_le_bytes());
                    buf[8..16].copy_from_slice(&cur_stop.to_le_bytes());
                    buf[16..24].copy_from_slice(&c1.to_le_bytes());
                    buf[24..32].copy_from_slice(&c2.to_le_bytes());
                    let _ = mailbox.send_bytes(token_gate_wire_seq(ep, TOKEN_GATE_STOP_SEQ), &buf);
                } else {
                    mailbox.abort();
                }
            }
        }
    }
}

#[derive(Clone)]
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
    PrimePrefix {
        prefix: Vec<u32>,
        ephemeral: bool,
    },
    SetPromptHints {
        hints: prefix_cache::PromptHints,
    },
    Generate {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        epoch: u64,
        gate: Arc<TpSinkGate>,
        draft_sync: Arc<TpInklingDraftSync>,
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
    EvalLogitsMm {
        segs: Vec<OwnedSegment>,
    },
    EvalLogitsBatch {
        prefix: Vec<u32>,
        suffixes: Vec<Vec<u32>>,
    },
    GenerateMm {
        segs: Vec<OwnedSegment>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        epoch: u64,
        gate: Arc<TpSinkGate>,
    },
    VramUsed,
    Shutdown,
}

#[derive(Clone)]
enum OwnedSegment {
    Text(Vec<u32>),
    Image(Arc<model::vision::EncodedImage>),
}

fn own_segments(segs: &[model::vision::InputSegment<'_>]) -> Vec<OwnedSegment> {
    segs.iter()
        .map(|s| match s {
            model::vision::InputSegment::Text(ids) => OwnedSegment::Text(ids.to_vec()),
            model::vision::InputSegment::Image(img) => OwnedSegment::Image(Arc::new((*img).clone())),
        })
        .collect()
}

fn borrow_segments(owned: &[OwnedSegment]) -> Vec<model::vision::InputSegment<'_>> {
    owned
        .iter()
        .map(|s| match s {
            OwnedSegment::Text(ids) => model::vision::InputSegment::Text(ids.as_slice()),
            OwnedSegment::Image(img) => model::vision::InputSegment::Image(img.as_ref()),
        })
        .collect()
}

enum Rank1Ack {
    Ok,
    Vram(usize),
    Err(String),
}

struct InklingPeer {
    rank: usize,
    cmd_tx: mpsc::SyncSender<Rank1Cmd>,
    ack_rx: mpsc::Receiver<Rank1Ack>,
    worker: Option<JoinHandle<()>>,
    worker_done: mpsc::Receiver<()>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct InkClusterOpts {
    is_hf_dir: bool,
    load_mtp: bool,
    fp8_dense_in: bool,
    mxfp8_wo: bool,
    fp8_unembed: bool,
    fp8_mtp: bool,
    kv_fp8: bool,
    fp8_prefill_attn_auto: bool,
    adaptive_spec: bool,
    max_rows: usize,
    slot_stride_elems: usize,
    syncs_per_step: i32,
    per_rank_host_budget: usize,
    pf_enabled: bool,
    explicit_slots: Option<usize>,
}

impl InkClusterOpts {
    fn to_cuda_opts(&self) -> CudaOpts {
        CudaOpts {
            load_mtp: self.load_mtp,
            qwen4_nvfp4_moe: false,
            fp8_dense_in: self.fp8_dense_in,
            mxfp8_wo: self.mxfp8_wo,
            fp8_unembed: self.fp8_unembed,
            fp8_mtp: self.fp8_mtp,
            kv_fp8: self.kv_fp8,
            fp8_prefill_attn_auto: self.fp8_prefill_attn_auto,
            adaptive_spec: self.adaptive_spec,
            host_kv_mode: crate::runtime::HostKvMode::ForceOff,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct InkWorkerReady {
    dev_name: String,
    has_mtp: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum InkWireCmd {
    Warmup,
    SyncMeasuredRoundMs { ms: Vec<f32> },
    Reset,
    Prefill { ids: Vec<u32>, capture_taps: bool },
    StepLogits { tok: u32, pos: usize },
    StepM1 { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    PrimePrefix { prefix: Vec<u32>, ephemeral: bool },
    SetPromptHints { hints: WirePromptHints },
    Generate {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(WireSampleCfg, u64)>,
        epoch: u64,
    },
    ResetSeqSlot { slot: usize },
    PrefillRagged { reqs: Vec<(usize, Vec<u32>, Option<(WireSampleCfg, u64)>)> },
    StepBatched {
        slots: Vec<usize>,
        toks: Vec<u32>,
        pos: Vec<usize>,
        samp: Vec<Option<(WireSampleCfg, u64)>>,
    },
    EvalLogitsMm { segs: Vec<WireSegment> },
    GenerateMm {
        segs: Vec<WireSegment>,
        max_new: usize,
        sample: Option<(WireSampleCfg, u64)>,
        epoch: u64,
    },
    VramUsed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum InkWireAck {
    Ok,
    Vram(usize),
}

enum InkRank1Link {
    Local(Vec<InklingPeer>),
    Remote {
        master: Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        peer_watch: Option<ClusterPeerWatch>,
    },
}

/// Multi-rank (`TP=2` or `TP=4` local, or 2-node RoCEv2 RDMA `TP=2`) lockstep coordinator for
/// Inkling: rank 0 runs in the caller thread and ranks `1..n` run the same command loop in
/// per-rank local threads or a remote cluster worker.
pub struct TpNInkling {
    rank0: InklingCuda,
    peer: InkRank1Link,
    active_draft_sync: Mutex<Option<Arc<TpInklingDraftSync>>>,
    comm: crate::tp::InklingTpComm,
    dev_names: Vec<String>,
}

impl TpNInkling {
    fn spawn(rank0: InklingCuda, rest: Vec<InklingCuda>, comm: crate::tp::InklingTpComm) -> Self {
        let mut dev_names = Vec::with_capacity(1 + rest.len());
        dev_names.push(rank0.device_name());
        let mut peers = Vec::with_capacity(rest.len());
        for (i, mut rank_runner) in rest.into_iter().enumerate() {
            let rank = i + 1;
            dev_names.push(rank_runner.device_name());
            let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Rank1Cmd>(2);
            let (ack_tx, ack_rx) = mpsc::sync_channel::<Rank1Ack>(2);
            let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
            let worker = std::thread::Builder::new()
                .name(format!("lunatic-tp-rank{rank}"))
                .spawn(move || {
                    while let Ok(cmd) = cmd_rx.recv() {
                        let res: Result<Rank1Ack> = match cmd {
                            Rank1Cmd::Shutdown => break,
                            Rank1Cmd::Reset => rank_runner.reset().map(|()| Rank1Ack::Ok),
                            Rank1Cmd::Prefill { ids, capture_taps } => {
                                rank_runner.prefill(&ids, capture_taps).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::StepLogits { tok, pos } => {
                                rank_runner.step_logits(tok, pos).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::StepM1 { tok, pos } => {
                                rank_runner.step_m1(tok, pos).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::EvalLogits { ids } => {
                                rank_runner.eval_logits(&ids).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::EvalLogitsBatch { prefix, suffixes } => {
                                let refs: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();
                                rank_runner.eval_logits_batch(&prefix, &refs).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::PrimePrefix { prefix, ephemeral } => {
                                let res = if ephemeral {
                                    rank_runner.prime_prefix_ephemeral(&prefix)
                                } else {
                                    rank_runner.prime_prefix(&prefix)
                                };
                                res.map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::SetPromptHints { hints } => {
                                rank_runner.set_prompt_hints(hints);
                                Ok(Rank1Ack::Ok)
                            }
                            Rank1Cmd::Generate { ids, max_new, sample, epoch: _, gate, draft_sync } => {
                                let mut seq = 0u64;
                                let sc_ref = sample.as_ref().map(|(c, s)| (c, *s));
                                rank_runner
                                    .generate_stream_synced(&ids, max_new, sc_ref, Some((&draft_sync, false)), &mut |_t| {
                                        seq += 1;
                                        gate.wait(seq)
                                    })
                                    .map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::ResetSeqSlot { slot } => {
                                rank_runner.reset_seq_slot(slot).map(|()| Rank1Ack::Ok)
                            }
                            Rank1Cmd::PrefillRagged { reqs } => {
                                let views: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = reqs
                                    .iter()
                                    .map(|(sl, ids, cs)| (*sl, ids.as_slice(), *cs))
                                    .collect();
                                rank_runner.prefill_ragged_slots(&views).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::StepBatched { slots, toks, pos, samp } => {
                                rank_runner.step_batched_slots(&slots, &toks, &pos, &samp).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::EvalLogitsMm { segs } => {
                                let views = borrow_segments(&segs);
                                rank_runner.eval_logits_mm(&views).map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::GenerateMm { segs, max_new, sample, epoch: _, gate } => {
                                let views = borrow_segments(&segs);
                                let mut seq = 0u64;
                                let sc_ref = sample.as_ref().map(|(c, s)| (c, *s));
                                rank_runner
                                    .generate_stream_mm(&views, max_new, sc_ref, &mut |_t| {
                                        seq += 1;
                                        gate.wait(seq)
                                    })
                                    .map(|_| Rank1Ack::Ok)
                            }
                            Rank1Cmd::VramUsed => Ok(Rank1Ack::Vram(rank_runner.vram_used_bytes())),
                        };
                        let msg = match res {
                            Ok(a) => a,
                            Err(e) => Rank1Ack::Err(format!("{e:#}")),
                        };
                        if ack_tx.send(msg).is_err() {
                            break;
                        }
                    }
                    let _ = done_tx.send(());
                })
                .expect("spawn TP rank thread");
            peers.push(InklingPeer { rank, cmd_tx, ack_rx, worker: Some(worker), worker_done: done_rx });
        }
        Self {
            rank0,
            peer: InkRank1Link::Local(peers),
            active_draft_sync: Mutex::new(None),
            comm,
            dev_names,
        }
    }

    /// Open a two-node RoCEv2 RDMA `TP=2` Inkling-2-Mini engine (HF safetensors directory or GGUF + `.qsc`
    /// with optional `dspark` drafter), auto-spawning or connecting to Rank 1 on `peer`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let is_hf_dir = model_path.is_dir();
        if is_hf_dir && opts.load_mtp && draft_path.is_some() {
            bail!("Inkling DFlash2 requires a single GPU");
        }
        let devs = resolve_tp_devices(1, None)?;
        let dev0 = devs[0];
        let (plan, gguf_loaded) = if is_hf_dir {
            (InklingCuda::plan_cluster_tp2_params_hf(model_path, ctx_len, chunk)?, None)
        } else {
            let g = gguf::Gguf::open(model_path)
                .with_context(|| format!("open Inkling GGUF {}", model_path.display()))?;
            let sc_path = model_path.with_extension("qsc");
            let sc_stale = match sidecar::Sidecar::open(&sc_path) {
                Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
                Err(_) => true,
            };
            if sc_stale {
                sidecar::build(&g, &sc_path, 4096)
                    .with_context(|| format!("build Inkling sidecar {}", sc_path.display()))?;
            }
            let sc = sidecar::Sidecar::open(&sc_path)
                .with_context(|| format!("open Inkling sidecar {}", sc_path.display()))?;
            let dspark_g = match draft_path.filter(|_| opts.load_mtp) {
                Some(dp) => Some(gguf::Gguf::open(dp).with_context(|| format!("open dspark GGUF {}", dp.display()))?),
                None => None,
            };
            let plan = InklingCuda::plan_cluster_tp2_params_gguf(&g, dspark_g.as_ref(), ctx_len, chunk, opts)?;
            (plan, Some((g, sc, dspark_g)))
        };

        let cluster_opts = InkClusterOpts {
            is_hf_dir,
            load_mtp: opts.load_mtp,
            fp8_dense_in: opts.fp8_dense_in,
            mxfp8_wo: opts.mxfp8_wo,
            fp8_unembed: opts.fp8_unembed,
            fp8_mtp: opts.fp8_mtp,
            kv_fp8: opts.kv_fp8,
            fp8_prefill_attn_auto: opts.fp8_prefill_attn_auto,
            adaptive_spec: opts.adaptive_spec,
            max_rows: plan.max_rows,
            slot_stride_elems: plan.slot_stride_elems,
            syncs_per_step: plan.syncs_per_step,
            per_rank_host_budget: plan.per_rank_host_budget,
            pf_enabled: plan.pf_enabled,
            explicit_slots: plan.explicit_slots,
        };
        let abs_model = resolve_cluster_path(model_path)?;
        let abs_draft = if is_hf_dir {
            None
        } else {
            draft_path.filter(|_| opts.load_mtp).map(resolve_cluster_path).transpose()?
        };
        let hs = ClusterHandshake::new(
            ClusterEngineKind::Inkling,
            abs_model.to_string_lossy(),
            abs_draft.as_ref().map(|p| p.to_string_lossy().into_owned()),
            None,
            ctx_len,
            plan.eff_chunk,
            if opts.load_mtp { 1 } else { 0 },
            serde_json::to_string(&cluster_opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let ctx0 = Context::primary(&dev0)?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm2, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
            &ctx0,
            0,
            plan.slot_stride_elems,
            plan.syncs_per_step,
            peer_ip_hint,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        let comm2 = Arc::new(comm2);

        let prefix_overrides = crate::runner::InkPrefixOverrides {
            pf_enabled: Some(plan.pf_enabled),
            explicit_slots: Some(plan.explicit_slots),
        };
        let r0_res = if let Some((g, sc, dspark_g)) = gguf_loaded {
            InklingCuda::open_single_tp_rank_gguf(
                &g,
                &sc,
                dspark_g.as_ref(),
                dev0,
                ctx_len,
                plan.eff_chunk,
                plan.max_rows,
                opts,
                plan.per_rank_host_budget,
                prefix_overrides,
                comm2.endpoints[0].clone(),
            )
        } else {
            InklingCuda::open_single_tp_rank_hf(
                model_path,
                dev0,
                ctx_len,
                plan.eff_chunk,
                plan.max_rows,
                opts,
                plan.per_rank_host_budget,
                prefix_overrides,
                comm2.endpoints[0].clone(),
            )
        };
        let r0 = match r0_res {
            Ok(r) => r,
            Err(e) => {
                mailbox.abort();
                comm2.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
        };

        let ready: InkWorkerReady = match master.conn_mut().recv_frame::<ClusterAck>() {
            Ok((ClusterAck::Ok { payload_json }, _)) => {
                serde_json::from_str(&payload_json).context("decode Inkling worker ready payload")?
            }
            Ok((ClusterAck::Err { message }, _)) => {
                mailbox.abort();
                comm2.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("cluster Rank 1 Inkling load failed: {message}");
            }
            Ok((other, _)) => {
                mailbox.abort();
                comm2.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("unexpected cluster Rank 1 ready reply: {other:?}");
            }
            Err(e) => {
                mailbox.abort();
                comm2.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e).context("wait for cluster Rank 1 Inkling load");
            }
        };
        if r0.has_mtp() != ready.has_mtp {
            mailbox.abort();
            comm2.abort_rdma();
            master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            bail!(
                "cluster Inkling MTP mismatch between nodes: rank0 has_mtp={} vs rank1 has_mtp={}",
                r0.has_mtp(),
                ready.has_mtp
            );
        }

        let dev_names = vec![r0.device_name(), ready.dev_name];
        let watch_stream = master.conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start(
            watch_stream,
            Arc::clone(&comm2),
            Arc::clone(&mailbox),
            "inkling-rank0",
        )?;
        let mut tp = Self {
            rank0: r0,
            peer: InkRank1Link::Remote {
                master: Mutex::new(master),
                mailbox,
                next_epoch: AtomicU64::new(1),
                peer_watch: Some(peer_watch),
            },
            active_draft_sync: Mutex::new(None),
            comm: crate::tp::InklingTpComm::Tp2(comm2),
            dev_names,
        };
        // Run concurrent warmup + CUDA graph capture on both ranks (matches `warmup_tp_ranks`).
        if tp.rank0.cfg.text.vocab_size > 10_000 && !crate::runner::env_flag("INK_NO_WARMUP") {
            tp.send_remote_wire(&InkWireCmd::Warmup, &[])?;
            let r0_w = tp.rank0.warmup_and_capture_graphs();
            let r1_w = tp.wait_ok();
            if tp.is_rdma_aborted() {
                return Err(tp.rdma_lost_err());
            }
            r1_w?;
            r0_w?;
            let ms = tp.rank0.measured_round_ms().to_vec();
            tp.send_remote_wire(&InkWireCmd::SyncMeasuredRoundMs { ms }, &[])?;
            tp.wait_ok()?;
        }
        Ok(tp)
    }

    fn tp_size(&self) -> usize {
        match &self.peer {
            InkRank1Link::Local(peers) => 1 + peers.len(),
            InkRank1Link::Remote { .. } => 2,
        }
    }

    #[inline]
    fn is_remote_tp(&self) -> bool {
        match &self.comm {
            crate::tp::InklingTpComm::Tp2(c) => c.rdma_proxy().is_some(),
            crate::tp::InklingTpComm::Tp4(_) => false,
        }
    }

    #[inline]
    fn is_rdma_aborted(&self) -> bool {
        match &self.comm {
            crate::tp::InklingTpComm::Tp2(c) => c.rdma_proxy().is_some_and(|p| p.is_aborted()),
            crate::tp::InklingTpComm::Tp4(_) => false,
        }
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let detail = match &self.comm {
            crate::tp::InklingTpComm::Tp2(c) => c.rdma_proxy().and_then(|p| p.last_error()),
            crate::tp::InklingTpComm::Tp4(_) => None,
        }
        .unwrap_or_else(|| "RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(detail))
    }

    fn abort_remote_transport(&self) {
        if let InkRank1Link::Remote { master, mailbox, .. } = &self.peer {
            mailbox.abort();
            if let crate::tp::InklingTpComm::Tp2(c) = &self.comm {
                c.abort_rdma();
            }
            if let Ok(mut m) = master.lock() {
                m.conn_mut().shutdown_both();
            }
        }
    }

    pub fn shutdown_cluster(&mut self) {
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        if let InkRank1Link::Remote { master, mailbox, peer_watch, .. } = &mut self.peer {
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            if let crate::tp::InklingTpComm::Tp2(c) = &self.comm {
                c.abort_rdma();
            }
        }
    }

    fn next_gate(&self) -> (u64, Arc<TpTokenGate>) {
        match &self.peer {
            InkRank1Link::Local(_) => (0, Arc::new(TpTokenGate::new())),
            InkRank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn next_sync_pair(&self) -> (u64, Arc<TpTokenGate>, Arc<TpInklingDraftSync>) {
        match &self.peer {
            InkRank1Link::Local(_) => (0, Arc::new(TpTokenGate::new()), Arc::new(TpInklingDraftSync::new())),
            InkRank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (
                    ep,
                    Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)),
                    Arc::new(TpInklingDraftSync::new_remote(Arc::clone(mailbox), true, ep)),
                )
            }
        }
    }

    fn send_remote_wire(&self, wire: &InkWireCmd, blob: &[u8]) -> Result<()> {
        let InkRank1Link::Remote { master, .. } = &self.peer else {
            bail!("send_remote_wire called on local TpNInkling");
        };
        let payload_json = serde_json::to_string(wire)?;
        let mut m = master
            .lock()
            .map_err(|_| anyhow::anyhow!("Inkling cluster master lock poisoned"))?;
        m.conn_mut().send_frame(
            &ClusterCmd::Rpc {
                op: "inkling".to_string(),
                payload_json,
            },
            blob,
        )
    }

    fn broadcast(&self, cmd: Rank1Cmd) -> Result<()> {
        match &self.peer {
            InkRank1Link::Local(peers) => {
                let mut cmd = Some(cmd);
                for (i, p) in peers.iter().enumerate() {
                    let msg = if i + 1 == peers.len() {
                        cmd.take().unwrap()
                    } else {
                        cmd.as_ref().unwrap().clone()
                    };
                    p.cmd_tx
                        .send(msg)
                        .map_err(|_| anyhow::anyhow!("TP rank {} disconnected", p.rank))?;
                }
                Ok(())
            }
            InkRank1Link::Remote { .. } => {
                let (wire, blob): (InkWireCmd, Vec<u8>) = match cmd {
                    Rank1Cmd::Reset => (InkWireCmd::Reset, Vec::new()),
                    Rank1Cmd::Prefill { ids, capture_taps } => {
                        (InkWireCmd::Prefill { ids, capture_taps }, Vec::new())
                    }
                    Rank1Cmd::StepLogits { tok, pos } => (InkWireCmd::StepLogits { tok, pos }, Vec::new()),
                    Rank1Cmd::StepM1 { tok, pos } => (InkWireCmd::StepM1 { tok, pos }, Vec::new()),
                    Rank1Cmd::EvalLogits { ids } => (InkWireCmd::EvalLogits { ids }, Vec::new()),
                    Rank1Cmd::EvalLogitsBatch { .. } => {
                        unreachable!("Rank1Cmd::EvalLogitsBatch is local-TP only")
                    }
                    Rank1Cmd::PrimePrefix { prefix, ephemeral } => {
                        (InkWireCmd::PrimePrefix { prefix, ephemeral }, Vec::new())
                    }
                    Rank1Cmd::SetPromptHints { hints } => (
                        InkWireCmd::SetPromptHints {
                            hints: WirePromptHints::from(&hints),
                        },
                        Vec::new(),
                    ),
                    Rank1Cmd::Generate { ids, max_new, sample, epoch, gate: _, draft_sync: _ } => (
                        InkWireCmd::Generate {
                            ids,
                            max_new,
                            sample: sample.map(|(c, s)| (WireSampleCfg::from(c), s)),
                            epoch,
                        },
                        Vec::new(),
                    ),
                    Rank1Cmd::ResetSeqSlot { slot } => (InkWireCmd::ResetSeqSlot { slot }, Vec::new()),
                    Rank1Cmd::PrefillRagged { reqs } => (
                        InkWireCmd::PrefillRagged {
                            reqs: reqs
                                .into_iter()
                                .map(|(sl, ids, cs)| (sl, ids, cs.map(|(c, s)| (WireSampleCfg::from(c), s))))
                                .collect(),
                        },
                        Vec::new(),
                    ),
                    Rank1Cmd::StepBatched { slots, toks, pos, samp } => (
                        InkWireCmd::StepBatched {
                            slots,
                            toks,
                            pos,
                            samp: samp
                                .into_iter()
                                .map(|cs| cs.map(|(c, s)| (WireSampleCfg::from(c), s)))
                                .collect(),
                        },
                        Vec::new(),
                    ),
                    Rank1Cmd::EvalLogitsMm { segs } => {
                        let (wsegs, blob) = encode_segments_wire(&segs);
                        (InkWireCmd::EvalLogitsMm { segs: wsegs }, blob)
                    }
                    Rank1Cmd::GenerateMm { segs, max_new, sample, epoch, gate: _ } => {
                        let (wsegs, blob) = encode_segments_wire(&segs);
                        (
                            InkWireCmd::GenerateMm {
                                segs: wsegs,
                                max_new,
                                sample: sample.map(|(c, s)| (WireSampleCfg::from(c), s)),
                                epoch,
                            },
                            blob,
                        )
                    }
                    Rank1Cmd::VramUsed => (InkWireCmd::VramUsed, Vec::new()),
                    Rank1Cmd::Shutdown => return Ok(()),
                };
                self.send_remote_wire(&wire, &blob)
            }
        }
    }

    fn wait_ok(&self) -> Result<()> {
        match &self.peer {
            InkRank1Link::Local(peers) => {
                let mut first_err: Option<anyhow::Error> = None;
                for p in peers {
                    match p.ack_rx.recv() {
                        Ok(Rank1Ack::Ok) => {}
                        Ok(Rank1Ack::Vram(_)) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "unexpected TP rank {} ack (expected ok)",
                                    p.rank
                                ));
                            }
                        }
                        Ok(Rank1Ack::Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!("TP rank {} error: {e}", p.rank));
                            }
                        }
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "TP rank {} worker disconnected",
                                    p.rank
                                ));
                            }
                        }
                    }
                }
                match first_err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            }
            InkRank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Inkling cluster master lock poisoned"))?;
                let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let wa: InkWireAck = serde_json::from_str(&payload_json)
                            .context("decode Inkling worker ack")?;
                        match wa {
                            InkWireAck::Ok => Ok(()),
                            other => bail!("unexpected Inkling cluster rank 1 ack: {other:?}"),
                        }
                    }
                    ClusterAck::Err { message } => bail!("Inkling cluster rank 1 error: {message}"),
                    other => bail!("unexpected Inkling cluster rank 1 ack: {other:?}"),
                }
            }
        }
    }

    fn vram_used_per_rank(&self) -> Result<Vec<usize>> {
        self.broadcast(Rank1Cmd::VramUsed)?;
        let mut out = Vec::with_capacity(self.tp_size());
        out.push(self.rank0.vram_used_bytes());
        match &self.peer {
            InkRank1Link::Local(peers) => {
                for p in peers {
                    match p.ack_rx.recv().with_context(|| format!("TP rank {} worker disconnected", p.rank))? {
                        Rank1Ack::Vram(v) => out.push(v),
                        Rank1Ack::Err(e) => bail!("TP rank {} error: {e}", p.rank),
                        Rank1Ack::Ok => out.push(0),
                    }
                }
            }
            InkRank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Inkling cluster master lock poisoned"))?;
                let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let wa: InkWireAck = serde_json::from_str(&payload_json)
                            .context("decode Inkling worker vram ack")?;
                        match wa {
                            InkWireAck::Vram(v) => out.push(v),
                            other => bail!("unexpected Inkling cluster rank 1 vram ack: {other:?}"),
                        }
                    }
                    ClusterAck::Err { message } => bail!("Inkling cluster rank 1 error: {message}"),
                    other => bail!("unexpected Inkling cluster rank 1 ack: {other:?}"),
                }
            }
        }
        Ok(out)
    }
}

impl Drop for TpNInkling {
    fn drop(&mut self) {
        // See `Tp2Qwen4::drop`: a rank trapped in a coupled `tp_comm.cu` kernel requires a process
        // restart; bound the `join()` wait so `Drop` cannot block forever on a wedged worker.
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        match &mut self.peer {
            InkRank1Link::Local(peers) => {
                for p in peers.iter() {
                    let _ = p.cmd_tx.send(Rank1Cmd::Shutdown);
                }
                let timeout = std::time::Duration::from_secs(2);
                for p in peers.iter_mut() {
                    if p.worker_done.recv_timeout(timeout).is_ok() {
                        if let Some(h) = p.worker.take() {
                            let _ = h.join();
                        }
                    } else {
                        // Worker is wedged; detach it instead of joining unconditionally.
                        p.worker.take();
                    }
                }
            }
            InkRank1Link::Remote { .. } => {
                self.shutdown_cluster();
            }
        }
    }
}

// ======================= Qwen4 TP=2 / TP=4 Lockstep Coordinator =======================

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WirePromptHints {
    base_end: Option<usize>,
    pre_gen_end: Option<usize>,
    breakpoints: Vec<usize>,
    session_key: Option<u64>,
}

impl From<&prefix_cache::PromptHints> for WirePromptHints {
    fn from(h: &prefix_cache::PromptHints) -> Self {
        Self {
            base_end: h.base_end,
            pre_gen_end: h.pre_gen_end,
            breakpoints: h.breakpoints.clone(),
            session_key: h.session_key,
        }
    }
}

impl From<WirePromptHints> for prefix_cache::PromptHints {
    fn from(h: WirePromptHints) -> Self {
        Self {
            base_end: h.base_end,
            pre_gen_end: h.pre_gen_end,
            breakpoints: h.breakpoints,
            session_key: h.session_key,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum WireAnchorKind {
    GenEnd,
    Periodic,
    Structural,
    PromptEnd,
    PinnedBase,
}

impl From<prefix_cache::AnchorKind> for WireAnchorKind {
    fn from(k: prefix_cache::AnchorKind) -> Self {
        match k {
            prefix_cache::AnchorKind::GenEnd => Self::GenEnd,
            prefix_cache::AnchorKind::Periodic => Self::Periodic,
            prefix_cache::AnchorKind::Structural => Self::Structural,
            prefix_cache::AnchorKind::PromptEnd => Self::PromptEnd,
            prefix_cache::AnchorKind::PinnedBase => Self::PinnedBase,
        }
    }
}

impl From<WireAnchorKind> for prefix_cache::AnchorKind {
    fn from(k: WireAnchorKind) -> Self {
        match k {
            WireAnchorKind::GenEnd => Self::GenEnd,
            WireAnchorKind::Periodic => Self::Periodic,
            WireAnchorKind::Structural => Self::Structural,
            WireAnchorKind::PromptEnd => Self::PromptEnd,
            WireAnchorKind::PinnedBase => Self::PinnedBase,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct WireSampleCfg {
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    presence_penalty: f32,
}

impl From<CudaSampleCfg> for WireSampleCfg {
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

impl From<WireSampleCfg> for CudaSampleCfg {
    fn from(c: WireSampleCfg) -> Self {
        Self {
            temp: c.temp,
            top_k: c.top_k,
            top_p: c.top_p,
            min_p: c.min_p,
            presence_penalty: c.presence_penalty,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum WireSegment {
    Text(Vec<u32>),
    Image {
        nx: usize,
        ny: usize,
        n_tokens: usize,
        is_mrope: bool,
        encode_ms: f64,
        blob_byte_off: usize,
        blob_byte_len: usize,
    },
}

fn encode_segments_wire(segs: &[OwnedSegment]) -> (Vec<WireSegment>, Vec<u8>) {
    let mut wire = Vec::with_capacity(segs.len());
    let mut blob = Vec::new();
    for s in segs {
        match s {
            OwnedSegment::Text(ids) => wire.push(WireSegment::Text(ids.clone())),
            OwnedSegment::Image(img) => {
                let off = blob.len();
                let byte_len = img.embds.len() * 4;
                blob.reserve(byte_len);
                for &v in &img.embds {
                    blob.extend_from_slice(&v.to_le_bytes());
                }
                wire.push(WireSegment::Image {
                    nx: img.nx,
                    ny: img.ny,
                    n_tokens: img.n_tokens,
                    is_mrope: img.is_mrope,
                    encode_ms: img.encode_ms,
                    blob_byte_off: off,
                    blob_byte_len: byte_len,
                });
            }
        }
    }
    (wire, blob)
}

fn decode_segments_wire(wire: &[WireSegment], blob: &[u8]) -> Result<Vec<OwnedSegment>> {
    let mut out = Vec::with_capacity(wire.len());
    for w in wire {
        match w {
            WireSegment::Text(ids) => out.push(OwnedSegment::Text(ids.clone())),
            WireSegment::Image {
                nx,
                ny,
                n_tokens,
                is_mrope,
                encode_ms,
                blob_byte_off,
                blob_byte_len,
            } => {
                ensure!(
                    blob_byte_len % 4 == 0
                        && blob_byte_off.saturating_add(*blob_byte_len) <= blob.len(),
                    "corrupt vision segment blob slice ({blob_byte_off}+{blob_byte_len} > {})",
                    blob.len()
                );
                let slice = &blob[*blob_byte_off..*blob_byte_off + *blob_byte_len];
                let mut embds = Vec::with_capacity(slice.len() / 4);
                for ch in slice.chunks_exact(4) {
                    embds.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                out.push(OwnedSegment::Image(Arc::new(model::vision::EncodedImage {
                    embds,
                    nx: *nx,
                    ny: *ny,
                    n_tokens: *n_tokens,
                    is_mrope: *is_mrope,
                    encode_ms: *encode_ms,
                })));
            }
        }
    }
    Ok(out)
}

fn f32_slice_to_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn le_bytes_to_f32_vec(blob: &[u8], expected_count: usize) -> Result<Vec<f32>> {
    ensure!(
        blob.len() == expected_count * 4,
        "cluster logits blob size mismatch ({} bytes != {} * 4)",
        blob.len(),
        expected_count
    );
    let mut out = Vec::with_capacity(expected_count);
    for ch in blob.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Q4ClusterOpts {
    batch_m: usize,
    load_mtp: bool,
    kv_q8: bool,
    ple_pref: u8, // 0=Auto, 1=GpuVram, 2=CpuPread
    cluster_total_vram: usize,
    per_rank_host_budget: usize,
    slot_stride_elems: usize,
    syncs_per_step: i32,
}

impl Q4ClusterOpts {
    fn encode_ple_pref(p: PleModePref) -> u8 {
        match p {
            PleModePref::Auto => 0,
            PleModePref::GpuVram => 1,
            PleModePref::CpuPread => 2,
        }
    }

    fn decode_ple_pref(v: u8) -> PleModePref {
        match v {
            1 => PleModePref::GpuVram,
            2 => PleModePref::CpuPread,
            _ => PleModePref::Auto,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Q4WorkerReady {
    dev_name: String,
    host_kv_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Q4WireCmd {
    Reset,
    Prefill { ids: Vec<u32>, with_mtp: bool },
    StepM1 { tok: u32, pos: usize },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    PrimePrefix { prefix: Vec<u32>, ephemeral: bool },
    SetPromptHints { hints: WirePromptHints },
    RestorePrefixOrReset { prompt: Vec<u32>, need_mtp: bool },
    SavePrefixCkpt { with_mtp: bool, kind: WireAnchorKind },
    ReadLocalLogits,
    GenerateGreedy { ids: Vec<u32>, max_new: usize, epoch: u64 },
    GenerateSampledGpu { ids: Vec<u32>, max_new: usize, cfg: WireSampleCfg, seed: u64, epoch: u64 },
    GenerateMtpSampled {
        ids: Vec<u32>,
        max_new: usize,
        n_draft: usize,
        cfg: WireSampleCfg,
        seed: u64,
        epoch: u64,
    },
    GenerateMtp { ids: Vec<u32>, max_new: usize, n_draft: usize, epoch: u64 },
    AttachDFlashWorker { max_b: usize, model_path: String },
    GenerateDFlash { ids: Vec<u32>, max_new: usize, epoch: u64 },
    VramUsed,
    EvalLogitsMm { segs: Vec<WireSegment> },
    PrefillMm { segs: Vec<WireSegment> },
    GenerateMmGreedy { segs: Vec<WireSegment>, max_new: usize, epoch: u64 },
    ResetSeqSlot { slot: usize },
    PrefillSlot { slot: usize, ids: Vec<u32>, need_logits: bool },
    StepBatched { slots: Vec<usize>, toks: Vec<u32>, pos: Vec<usize>, need_logits: bool },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Q4WireAck {
    Ok,
    Vram(usize),
    Logits { count: usize },
}

#[derive(Clone)]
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
    EvalLogitsBatch {
        prefix: Vec<u32>,
        suffixes: Vec<Vec<u32>>,
    },
    PrimePrefix {
        prefix: Vec<u32>,
        ephemeral: bool,
    },
    SetPromptHints {
        hints: prefix_cache::PromptHints,
    },
    RestorePrefixOrReset {
        prompt: Vec<u32>,
        need_mtp: bool,
    },
    SavePrefixCkpt {
        with_mtp: bool,
        kind: prefix_cache::AnchorKind,
    },
    ReadLocalLogits,
    GenerateGreedy {
        ids: Vec<u32>,
        max_new: usize,
        epoch: u64,
        gate: Arc<TpTokenGate>,
    },
    GenerateSampledGpu {
        ids: Vec<u32>,
        max_new: usize,
        cfg: CudaSampleCfg,
        seed: u64,
        epoch: u64,
        gate: Arc<TpTokenGate>,
    },
    GenerateMtpSampled {
        ids: Vec<u32>,
        max_new: usize,
        n_draft: usize,
        cfg: CudaSampleCfg,
        seed: u64,
        epoch: u64,
        gate: Arc<TpTokenGate>,
        draft_sync: Arc<TpDraftSync>,
    },
    GenerateMtp {
        ids: Vec<u32>,
        max_new: usize,
        n_draft: usize,
        epoch: u64,
        gate: Arc<TpTokenGate>,
        draft_sync: Arc<TpDraftSync>,
    },
    AttachDFlashWorker {
        max_b: usize,
        model_path: std::path::PathBuf,
    },
    GenerateDFlash {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        epoch: u64,
        gate: Arc<TpTokenGate>,
        draft_sync: Arc<TpDraftSync>,
    },
    VramUsed,
    EvalLogitsMm {
        segs: Vec<OwnedSegment>,
    },
    PrefillMm {
        segs: Vec<OwnedSegment>,
    },
    GenerateMmGreedy {
        segs: Vec<OwnedSegment>,
        max_new: usize,
        epoch: u64,
        gate: Arc<TpTokenGate>,
    },
    ResetSeqSlot {
        slot: usize,
    },
    PrefillSlot {
        slot: usize,
        ids: Vec<u32>,
        need_logits: bool,
    },
    StepBatched {
        slots: Vec<usize>,
        toks: Vec<u32>,
        pos: Vec<usize>,
        need_logits: bool,
    },
    Shutdown,
}

impl Q4Rank1Cmd {
    fn to_wire(&self) -> Result<(Q4WireCmd, Vec<u8>)> {
        let mut blob = Vec::new();
        let w = match self {
            Self::Reset => Q4WireCmd::Reset,
            Self::Prefill { ids, with_mtp } => Q4WireCmd::Prefill { ids: ids.clone(), with_mtp: *with_mtp },
            Self::StepM1 { tok, pos } => Q4WireCmd::StepM1 { tok: *tok, pos: *pos },
            Self::StepLogits { tok, pos } => Q4WireCmd::StepLogits { tok: *tok, pos: *pos },
            Self::EvalLogits { ids } => Q4WireCmd::EvalLogits { ids: ids.clone() },
            Self::EvalLogitsBatch { .. } => {
                unreachable!("Q4Rank1Cmd::EvalLogitsBatch is local-TP only")
            }
            Self::PrimePrefix { prefix, ephemeral } => Q4WireCmd::PrimePrefix {
                prefix: prefix.clone(),
                ephemeral: *ephemeral,
            },
            Self::SetPromptHints { hints } => Q4WireCmd::SetPromptHints { hints: hints.into() },
            Self::RestorePrefixOrReset { prompt, need_mtp } => Q4WireCmd::RestorePrefixOrReset {
                prompt: prompt.clone(),
                need_mtp: *need_mtp,
            },
            Self::SavePrefixCkpt { with_mtp, kind } => Q4WireCmd::SavePrefixCkpt {
                with_mtp: *with_mtp,
                kind: (*kind).into(),
            },
            Self::ReadLocalLogits => Q4WireCmd::ReadLocalLogits,
            Self::GenerateGreedy { ids, max_new, epoch, .. } => Q4WireCmd::GenerateGreedy {
                ids: ids.clone(),
                max_new: *max_new,
                epoch: *epoch,
            },
            Self::GenerateSampledGpu { ids, max_new, cfg, seed, epoch, .. } => Q4WireCmd::GenerateSampledGpu {
                ids: ids.clone(),
                max_new: *max_new,
                cfg: (*cfg).into(),
                seed: *seed,
                epoch: *epoch,
            },
            Self::GenerateMtpSampled { ids, max_new, n_draft, cfg, seed, epoch, .. } => Q4WireCmd::GenerateMtpSampled {
                ids: ids.clone(),
                max_new: *max_new,
                n_draft: *n_draft,
                cfg: (*cfg).into(),
                seed: *seed,
                epoch: *epoch,
            },
            Self::GenerateMtp { ids, max_new, n_draft, epoch, .. } => Q4WireCmd::GenerateMtp {
                ids: ids.clone(),
                max_new: *max_new,
                n_draft: *n_draft,
                epoch: *epoch,
            },
            Self::AttachDFlashWorker { max_b, model_path } => Q4WireCmd::AttachDFlashWorker {
                max_b: *max_b,
                model_path: model_path.to_string_lossy().into_owned(),
            },
            Self::GenerateDFlash { ids, max_new, epoch, .. } => Q4WireCmd::GenerateDFlash {
                ids: ids.clone(),
                max_new: *max_new,
                epoch: *epoch,
            },
            Self::VramUsed => Q4WireCmd::VramUsed,
            Self::EvalLogitsMm { segs } => {
                let (wsegs, b) = encode_segments_wire(segs);
                blob = b;
                Q4WireCmd::EvalLogitsMm { segs: wsegs }
            }
            Self::PrefillMm { segs } => {
                let (wsegs, b) = encode_segments_wire(segs);
                blob = b;
                Q4WireCmd::PrefillMm { segs: wsegs }
            }
            Self::GenerateMmGreedy { segs, max_new, epoch, .. } => {
                let (wsegs, b) = encode_segments_wire(segs);
                blob = b;
                Q4WireCmd::GenerateMmGreedy {
                    segs: wsegs,
                    max_new: *max_new,
                    epoch: *epoch,
                }
            }
            Self::ResetSeqSlot { slot } => Q4WireCmd::ResetSeqSlot { slot: *slot },
            Self::PrefillSlot { slot, ids, need_logits } => Q4WireCmd::PrefillSlot {
                slot: *slot,
                ids: ids.clone(),
                need_logits: *need_logits,
            },
            Self::StepBatched { slots, toks, pos, need_logits } => Q4WireCmd::StepBatched {
                slots: slots.clone(),
                toks: toks.clone(),
                pos: pos.clone(),
                need_logits: *need_logits,
            },
            Self::Shutdown => bail!("Shutdown is sent directly via ClusterMaster::shutdown_sync"),
        };
        Ok((w, blob))
    }
}

enum Q4Rank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    LogitsBatch(Vec<Vec<f32>>),
    Err(String),
}

struct Q4TpPeer {
    rank: usize,
    cmd_tx: mpsc::SyncSender<Q4Rank1Cmd>,
    ack_rx: mpsc::Receiver<Q4Rank1Ack>,
    worker: Option<JoinHandle<()>>,
    worker_done: mpsc::Receiver<()>,
}

enum Q4Rank1Link {
    Local(Vec<Q4TpPeer>),
    Remote {
        master: Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        peer_watch: Option<ClusterPeerWatch>,
    },
}

/// Resolves a host path to an absolute path before sending it over the cluster handshake or RPC,
/// without calling `canonicalize` so host-local symlinks matching on both nodes are preserved.
pub(crate) fn resolve_cluster_path(p: &Path) -> Result<std::path::PathBuf> {
    if p.is_relative() {
        Ok(std::env::current_dir()
            .context("resolve current directory for cluster path")?
            .join(p))
    } else {
        Ok(p.to_path_buf())
    }
}

/// Watches a cloned control-plane TCP fd with `poll(POLLRDHUP | POLLERR | POLLHUP)` (never
/// consuming stream bytes) so peer `SIGKILL` / TCP RST immediately poisons RDMA `rx_flags` and
/// `RdmaMailbox` even when the local node has zero pending RDMA TX WRs.
pub(crate) struct ClusterPeerWatch {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl ClusterPeerWatch {
    pub(crate) fn start_with_abort(
        stream: std::net::TcpStream,
        on_abort: impl FnOnce() + Send + 'static,
        label: &'static str,
    ) -> Result<Self> {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name(format!("cluster-peer-watch-{label}"))
            .spawn(move || {
                use std::os::unix::io::AsRawFd;
                let fd = stream.as_raw_fd();
                let mut pfd = libc::pollfd {
                    fd,
                    events: libc::POLLRDHUP | libc::POLLERR | libc::POLLHUP,
                    revents: 0,
                };
                while !stop_bg.load(Ordering::Acquire) {
                    pfd.revents = 0;
                    let rc = unsafe { libc::poll(&mut pfd, 1, 25) };
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    if rc > 0
                        && (pfd.revents & (libc::POLLRDHUP | libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
                    {
                        eprintln!(
                            "[cluster-watch:{label}] peer TCP closed/reset (revents=0x{:x}); poisoning RDMA flags",
                            pfd.revents
                        );
                        on_abort();
                        break;
                    }
                }
                drop(stream);
            })?;
        Ok(Self {
            stop,
            handle: Some(handle),
        })
    }

    pub(crate) fn start(
        stream: std::net::TcpStream,
        comm: Arc<Tp2Comm>,
        mailbox: Arc<RdmaMailbox>,
        label: &'static str,
    ) -> Result<Self> {
        Self::start_with_abort(
            stream,
            move || {
                mailbox.abort();
                comm.abort_rdma();
            },
            label,
        )
    }

    pub(crate) fn start_glimmer(
        stream: std::net::TcpStream,
        comm: Arc<crate::glimmer_q4k::GlimmerTpComm>,
        mailbox: Arc<RdmaMailbox>,
        label: &'static str,
    ) -> Result<Self> {
        Self::start_with_abort(
            stream,
            move || {
                mailbox.abort();
                comm.abort_rdma();
            },
            label,
        )
    }

    pub(crate) fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ClusterPeerWatch {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

enum Q4TpComm {
    Tp2(Arc<Tp2Comm>),
    Tp4(Arc<Tp4Comm>),
}

impl Q4TpComm {
    fn mode(&self) -> TpTransportMode {
        match self {
            Self::Tp2(c) => c.mode,
            Self::Tp4(c) => c.mode,
        }
    }

    fn is_rdma_aborted(&self) -> bool {
        match self {
            Self::Tp2(c) => c.rdma_proxy().is_some_and(|p| p.is_aborted()),
            Self::Tp4(_) => false,
        }
    }

    fn rdma_last_error(&self) -> Option<String> {
        match self {
            Self::Tp2(c) => c.rdma_proxy().and_then(|p| p.last_error()),
            Self::Tp4(_) => None,
        }
    }

    fn abort_rdma(&self) {
        if let Self::Tp2(c) = self {
            c.abort_rdma();
        }
    }
}

pub struct Tp2Qwen4 {
    rank0: Qwen4Cuda,
    peers: Q4Rank1Link,
    /// The current request's draft mailbox (if any), so `Drop` can publish an abort before
    /// shutting the worker(s) down.
    active_draft_sync: Mutex<Option<Arc<TpDraftSync>>>,
    comm: Q4TpComm,
    dev_names: Vec<String>,
    n_draft: usize,
    host_kv_bytes: usize,
}

fn execute_q4_rank1_cmd(runner: &mut Qwen4Cuda, cmd: Q4Rank1Cmd) -> Result<Q4Rank1Ack> {
    match cmd {
        Q4Rank1Cmd::Shutdown => Ok(Q4Rank1Ack::Ok),
        Q4Rank1Cmd::Reset => runner.reset().map(|()| Q4Rank1Ack::Ok),
        Q4Rank1Cmd::ResetSeqSlot { slot } => {
            runner.reset_seq_slot(slot).map(|()| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::PrefillSlot { slot, ids, need_logits } => {
            if need_logits {
                runner.prefill_slot_local_logits(slot, &ids).map(Q4Rank1Ack::Logits)
            } else {
                runner.prefill_slot(slot, &ids).map(|_| Q4Rank1Ack::Ok)
            }
        }
        Q4Rank1Cmd::StepBatched { slots, toks, pos, need_logits } => {
            if need_logits {
                runner
                    .step_batched_slots_local_logits(&slots, &toks, &pos)
                    .map(Q4Rank1Ack::Logits)
            } else {
                let greedy_none = vec![None; slots.len()];
                runner
                    .step_batched_slots(&slots, &toks, &pos, &greedy_none)
                    .map(|_| Q4Rank1Ack::Ok)
            }
        }
        Q4Rank1Cmd::Prefill { ids, with_mtp } => {
            runner.prefill(&ids, with_mtp).map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::StepM1 { tok, pos } => {
            runner.step_m1(tok, pos).map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::StepLogits { tok, pos } => {
            runner.step_logits(tok, pos).map(|(_, l)| Q4Rank1Ack::Logits(l))
        }
        Q4Rank1Cmd::EvalLogits { ids } => {
            runner.eval_local_logits(&ids).map(|(l, _)| Q4Rank1Ack::Logits(l))
        }
        Q4Rank1Cmd::EvalLogitsBatch { prefix, suffixes } => {
            let refs: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();
            runner.eval_logits_batch(&prefix, &refs).map(|(b, _)| Q4Rank1Ack::LogitsBatch(b))
        }
        Q4Rank1Cmd::EvalLogitsMm { segs } => {
            let views = borrow_segments(&segs);
            runner.eval_local_logits_mm(&views).map(|(l, _)| Q4Rank1Ack::Logits(l))
        }
        Q4Rank1Cmd::PrefillMm { segs } => {
            let views = borrow_segments(&segs);
            runner.prefill_mm(&views).map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::GenerateMmGreedy { segs, max_new, gate, .. } => {
            let views = borrow_segments(&segs);
            let mut seq = 0u64;
            runner
                .generate_stream_mm(&views, max_new, None, &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::PrimePrefix { prefix, ephemeral } => {
            let res = if ephemeral {
                runner.prime_prefix_ephemeral(&prefix)
            } else {
                runner.prime_prefix(&prefix)
            };
            res.map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::SetPromptHints { hints } => {
            runner.set_prompt_hints(hints);
            Ok(Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::RestorePrefixOrReset { prompt, need_mtp } => {
            runner.restore_prefix_or_reset(&prompt, need_mtp).map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::SavePrefixCkpt { with_mtp, kind } => {
            runner.save_prefix_ckpt_kind(with_mtp, kind, true).map(|()| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::ReadLocalLogits => {
            runner.read_local_logits().map(Q4Rank1Ack::Logits)
        }
        Q4Rank1Cmd::GenerateGreedy { ids, max_new, gate, .. } => {
            let mut seq = 0u64;
            runner
                .generate_stream(&ids, max_new, None, &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::GenerateSampledGpu { ids, max_new, cfg, seed, gate, .. } => {
            let mut seq = 0u64;
            runner
                .generate_stream_sampled_gpu(&ids, max_new, &cfg, seed, &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::GenerateMtpSampled { ids, max_new, n_draft, cfg, seed, gate, draft_sync, .. } => {
            let mut seq = 0u64;
            runner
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
        Q4Rank1Cmd::GenerateMtp { ids, max_new, n_draft, gate, draft_sync, .. } => {
            let mut seq = 0u64;
            runner
                .generate_stream_mtp_synced(&ids, max_new, n_draft, Some((&draft_sync, false)), &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::AttachDFlashWorker { max_b, model_path } => {
            let g1 = gguf::Gguf::open(&model_path)?;
            let sc1 = sidecar::Sidecar::open(&model_path.with_extension("qsc"))?;
            runner.attach_dflash_tp2_worker(max_b, &g1, &sc1)?;
            Ok(Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::GenerateDFlash { ids, max_new, sample, gate, draft_sync, .. } => {
            let mut seq = 0u64;
            runner
                .generate_stream_dflash_synced_sampled(
                    &ids,
                    max_new,
                    sample.as_ref().map(|(c, s)| (c, *s)),
                    Some((&draft_sync, false)),
                    &mut |_t| {
                        seq += 1;
                        gate.wait(seq)
                    },
                )
                .map(|_| Q4Rank1Ack::Ok)
        }
        Q4Rank1Cmd::VramUsed => Ok(Q4Rank1Ack::Vram(runner.vram_used_bytes())),
    }
}

impl Tp2Qwen4 {
    fn spawn_peer(rank: usize, mut runner: Qwen4Cuda) -> Q4TpPeer {
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Q4Rank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<Q4Rank1Ack>(2);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
        let worker = std::thread::Builder::new()
            .name(format!("lunatic-q4-tp-rank{rank}"))
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    if matches!(cmd, Q4Rank1Cmd::Shutdown) {
                        break;
                    }
                    let msg = match execute_q4_rank1_cmd(&mut runner, cmd) {
                        Ok(a) => a,
                        Err(e) => Q4Rank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
                let _ = done_tx.send(());
            })
            .expect("spawn Qwen4 TP peer thread");
        Q4TpPeer {
            rank,
            cmd_tx,
            ack_rx,
            worker: Some(worker),
            worker_done: done_rx,
        }
    }

    fn spawn(rank0: Qwen4Cuda, rank1: Qwen4Cuda, comm: Arc<Tp2Comm>, n_draft: usize) -> Self {
        let dev_names = vec![rank0.device_name(), rank1.device_name()];
        let host_kv_bytes = rank0.host_kv_bytes().saturating_add(rank1.host_kv_bytes());
        let peers = Q4Rank1Link::Local(vec![Self::spawn_peer(1, rank1)]);
        Self {
            rank0,
            peers,
            active_draft_sync: Mutex::new(None),
            comm: Q4TpComm::Tp2(comm),
            dev_names,
            n_draft,
            host_kv_bytes,
        }
    }

    fn spawn_tp4(runners: [Qwen4Cuda; 4], comm: Arc<Tp4Comm>, n_draft: usize) -> Self {
        let [r0, r1, r2, r3] = runners;
        let dev_names = vec![r0.device_name(), r1.device_name(), r2.device_name(), r3.device_name()];
        let host_kv_bytes = r0
            .host_kv_bytes()
            .saturating_add(r1.host_kv_bytes())
            .saturating_add(r2.host_kv_bytes())
            .saturating_add(r3.host_kv_bytes());
        let peers = Q4Rank1Link::Local(vec![
            Self::spawn_peer(1, r1),
            Self::spawn_peer(2, r2),
            Self::spawn_peer(3, r3),
        ]);
        Self {
            rank0: r0,
            peers,
            active_draft_sync: Mutex::new(None),
            comm: Q4TpComm::Tp4(comm),
            dev_names,
            n_draft,
            host_kv_bytes,
        }
    }

    /// Open a 2-node RDMA `TP=2` Qwen4 GGUF engine (`Rank 0` local, `Rank 1` on `peer`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        kv_q8: Option<bool>,
        ple_pref: PleModePref,
        n_draft: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        Self::open_cluster_with_ple(
            model_path, draft_path, None, ctx_len, chunk, kv_q8, ple_pref, n_draft, peer,
        )
    }

    /// Like [`open_cluster`](Self::open_cluster), with an optional explicit `--ple` path.
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster_with_ple(
        model_path: &Path,
        draft_path: Option<&Path>,
        ple_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        kv_q8: Option<bool>,
        ple_pref: PleModePref,
        n_draft: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let g = gguf::Gguf::open(model_path)
            .with_context(|| format!("open Qwen4 GGUF {}", model_path.display()))?;
        let devs = resolve_tp_devices(1, None)?;
        let dev0 = devs[0];
        let load_mtp = n_draft > 0 && draft_path.is_none();
        let batch_m = if load_mtp { n_draft.saturating_add(1).min(4) } else { 1 };
        let plan = Qwen4Cuda::plan_cluster_tp2_params(
            &g, ple_path, ple_pref, ctx_len, chunk, batch_m, dev0,
        )?;
        let eff_kv_q8 = kv_q8.unwrap_or(plan.kv_q8);
        let opts = Q4ClusterOpts {
            batch_m,
            load_mtp,
            kv_q8: eff_kv_q8,
            ple_pref: Q4ClusterOpts::encode_ple_pref(plan.resolved_ple_pref),
            cluster_total_vram: plan.cluster_total_vram,
            per_rank_host_budget: plan.per_rank_host_budget,
            slot_stride_elems: plan.slot_stride_elems,
            syncs_per_step: plan.syncs_per_step,
        };
        let abs_model = resolve_cluster_path(model_path)?;
        let abs_draft = draft_path.map(resolve_cluster_path).transpose()?;
        let abs_ple = plan
            .ple_file
            .as_deref()
            .map(resolve_cluster_path)
            .transpose()?;
        let opts_json = serde_json::to_string(&opts)?;
        let hs = ClusterHandshake::new(
            ClusterEngineKind::Qwen4Gguf,
            abs_model.to_string_lossy(),
            abs_draft.as_ref().map(|p| p.to_string_lossy().into_owned()),
            abs_ple.as_ref().map(|p| p.to_string_lossy().into_owned()),
            ctx_len,
            plan.eff_chunk,
            if draft_path.is_some() { 0 } else { n_draft },
            opts_json,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let ctx0 = Context::primary(&dev0)?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
            &ctx0,
            0,
            plan.slot_stride_elems,
            plan.syncs_per_step,
            peer_ip_hint,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        let comm = Arc::new(comm);

        let r0_res = Qwen4Cuda::open_single_tp_rank(
            model_path,
            plan.ple_file.as_deref(),
            ctx_len,
            plan.eff_chunk,
            batch_m,
            load_mtp,
            Some(eff_kv_q8),
            plan.resolved_ple_pref,
            Some(plan.cluster_total_vram),
            Some(plan.per_rank_host_budget),
            dev0,
            comm.endpoints[0].clone(),
        );
        let r0 = match r0_res {
            Ok(r) => r,
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
        };

        let ready: Q4WorkerReady = match master.conn_mut().recv_frame::<ClusterAck>() {
            Ok((ClusterAck::Ok { payload_json }, _)) => {
                serde_json::from_str(&payload_json).context("decode Qwen4 worker ready payload")?
            }
            Ok((ClusterAck::Err { message }, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("cluster Rank 1 Qwen4 load failed: {message}");
            }
            Ok((other, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("unexpected cluster Rank 1 ready reply: {other:?}");
            }
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e).context("wait for cluster Rank 1 Qwen4 load");
            }
        };

        let dev_names = vec![r0.device_name(), ready.dev_name];
        let host_kv_bytes = r0.host_kv_bytes().saturating_add(ready.host_kv_bytes);
        let watch_stream = master.conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start(
            watch_stream,
            Arc::clone(&comm),
            Arc::clone(&mailbox),
            "rank0",
        )?;
        let mut tp = Self {
            rank0: r0,
            peers: Q4Rank1Link::Remote {
                master: Mutex::new(master),
                mailbox,
                next_epoch: AtomicU64::new(1),
                peer_watch: Some(peer_watch),
            },
            active_draft_sync: Mutex::new(None),
            comm: Q4TpComm::Tp2(comm),
            dev_names,
            n_draft: if draft_path.is_some() { 0 } else { n_draft },
            host_kv_bytes,
        };
        if let Some(dp) = draft_path {
            let sc = sidecar::Sidecar::open(&model_path.with_extension("qsc"))?;
            tp.attach_dflash(dp, &g, &sc)?;
        }
        Ok(tp)
    }

    pub fn host_kv_enabled(&self) -> bool {
        self.rank0.host_kv_enabled()
    }

    pub fn host_kv_bytes(&self) -> usize {
        self.host_kv_bytes
    }

    #[inline]
    fn tp_size(&self) -> usize {
        match &self.peers {
            Q4Rank1Link::Local(v) => 1 + v.len(),
            Q4Rank1Link::Remote { .. } => 2,
        }
    }

    #[inline]
    fn is_rdma_aborted(&self) -> bool {
        self.comm.is_rdma_aborted()
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let detail = self
            .comm
            .rdma_last_error()
            .unwrap_or_else(|| "RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(detail))
    }

    fn abort_remote_transport(&self) {
        if let Q4Rank1Link::Remote { master, mailbox, .. } = &self.peers {
            mailbox.abort();
            self.comm.abort_rdma();
            if let Ok(mut m) = master.lock() {
                m.conn_mut().shutdown_both();
            }
        }
    }

    fn next_gate(&self) -> (u64, Arc<TpTokenGate>) {
        match &self.peers {
            Q4Rank1Link::Local(_) => (0, Arc::new(TpTokenGate::new())),
            Q4Rank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn next_sync_pair(&self) -> (u64, Arc<TpTokenGate>, Arc<TpDraftSync>) {
        match &self.peers {
            Q4Rank1Link::Local(_) => (0, Arc::new(TpTokenGate::new()), Arc::new(TpDraftSync::new())),
            Q4Rank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (
                    ep,
                    Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)),
                    Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), true, ep)),
                )
            }
        }
    }

    fn send_peers(&self, cmd: Q4Rank1Cmd) -> Result<()> {
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match &self.peers {
            Q4Rank1Link::Local(peers) => {
                for (i, p) in peers.iter().enumerate() {
                    let msg = if i + 1 == peers.len() {
                        return p
                            .cmd_tx
                            .send(cmd)
                            .with_context(|| format!("send to Qwen4 TP rank {}", p.rank));
                    } else {
                        cmd.clone()
                    };
                    p.cmd_tx
                        .send(msg)
                        .with_context(|| format!("send to Qwen4 TP rank {}", p.rank))?;
                }
                Ok(())
            }
            Q4Rank1Link::Remote { master, .. } => {
                let (wire, blob) = cmd.to_wire()?;
                let payload_json = serde_json::to_string(&wire)?;
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Qwen4 cluster master mutex poisoned"))?;
                if let Err(e) = m.conn_mut().send_frame(
                    &ClusterCmd::Rpc {
                        op: "q4".to_string(),
                        payload_json,
                    },
                    &blob,
                ) {
                    drop(m);
                    self.abort_remote_transport();
                    return Err(e);
                }
                Ok(())
            }
        }
    }

    fn wait_ok(&self) -> Result<()> {
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match &self.peers {
            Q4Rank1Link::Local(peers) => {
                let mut first_err: Option<anyhow::Error> = None;
                for p in peers {
                    match p.ack_rx.recv() {
                        Ok(Q4Rank1Ack::Ok) => {}
                        Ok(Q4Rank1Ack::Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!("Qwen4 TP rank {} error: {e}", p.rank));
                            }
                        }
                        Ok(_) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "unexpected Qwen4 TP rank {} ack (expected ok)",
                                    p.rank
                                ));
                            }
                        }
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!("Qwen4 TP rank {} disconnected", p.rank));
                            }
                        }
                    }
                }
                if let Some(e) = first_err {
                    return Err(e);
                }
                Ok(())
            }
            Q4Rank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Qwen4 cluster master mutex poisoned"))?;
                match m.conn_mut().recv_frame::<ClusterAck>() {
                    Ok((ClusterAck::Ok { payload_json }, _)) => {
                        let ack: Q4WireAck = serde_json::from_str(&payload_json)?;
                        match ack {
                            Q4WireAck::Ok => Ok(()),
                            other => bail!("unexpected Qwen4 cluster rank 1 ack: {other:?}"),
                        }
                    }
                    Ok((ClusterAck::Err { message }, _)) => {
                        bail!("Qwen4 TP rank 1 error: {message}")
                    }
                    Ok((other, _)) => bail!("unexpected cluster ack from rank 1: {other:?}"),
                    Err(e) => {
                        drop(m);
                        self.abort_remote_transport();
                        Err(e)
                    }
                }
            }
        }
    }

    fn vram_used_per_rank(&self) -> Result<Vec<usize>> {
        self.send_peers(Q4Rank1Cmd::VramUsed)?;
        let mut out = Vec::with_capacity(self.tp_size());
        out.push(self.rank0.vram_used_bytes());
        match &self.peers {
            Q4Rank1Link::Local(peers) => {
                for p in peers {
                    let v = match p.ack_rx.recv()? {
                        Q4Rank1Ack::Vram(v) => v,
                        Q4Rank1Ack::Err(e) => bail!("Qwen4 TP rank {} error: {e}", p.rank),
                        _ => bail!("unexpected Qwen4 TP rank {} ack (expected vram)", p.rank),
                    };
                    out.push(v);
                }
            }
            Q4Rank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Qwen4 cluster master mutex poisoned"))?;
                match m.conn_mut().recv_frame::<ClusterAck>() {
                    Ok((ClusterAck::Ok { payload_json }, _)) => match serde_json::from_str::<Q4WireAck>(&payload_json)? {
                        Q4WireAck::Vram(v) => out.push(v),
                        other => bail!("unexpected Qwen4 cluster rank 1 vram ack: {other:?}"),
                    },
                    Ok((ClusterAck::Err { message }, _)) => bail!("Qwen4 TP rank 1 error: {message}"),
                    Ok((other, _)) => bail!("unexpected cluster ack from rank 1: {other:?}"),
                    Err(e) => {
                        drop(m);
                        self.abort_remote_transport();
                        return Err(e);
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn attach_dflash(&mut self, draft_path: &Path, g: &gguf::Gguf, sc: &sidecar::Sidecar) -> Result<()> {
        ensure!(matches!(self.tp_size(), 2 | 4), "Qwen4 DFlash2 supports TP=1, TP=2, or TP=4");
        self.rank0.attach_dflash(draft_path, g, sc)?;
        let max_b = self.rank0.dflash_max_b();
        let model_path = resolve_cluster_path(&g.path)?;
        self.send_peers(Q4Rank1Cmd::AttachDFlashWorker {
            max_b,
            model_path,
        })?;
        self.wait_ok()
    }

    fn is_remote_tp(&self) -> bool {
        matches!(&self.peers, Q4Rank1Link::Remote { .. })
    }

    fn recv_peer_logits_batch(&self) -> Result<Vec<Vec<Vec<f32>>>> {
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match &self.peers {
            Q4Rank1Link::Local(peers) => {
                let mut bufs = Vec::with_capacity(peers.len());
                for p in peers {
                    match p.ack_rx.recv().with_context(|| format!("Qwen4 TP rank {} disconnected", p.rank))? {
                        Q4Rank1Ack::LogitsBatch(v) => bufs.push(v),
                        Q4Rank1Ack::Err(e) => bail!("Qwen4 TP rank {} error: {e}", p.rank),
                        _ => bail!("unexpected Qwen4 TP rank {} ack (expected logits batch)", p.rank),
                    }
                }
                Ok(bufs)
            }
            Q4Rank1Link::Remote { .. } => bail!("Qwen4 EvalLogitsBatch is local-TP only"),
        }
    }

    fn recv_peer_logits_vec(&self) -> Result<Vec<Vec<f32>>> {
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match &self.peers {
            Q4Rank1Link::Local(peers) => {
                let mut bufs = Vec::with_capacity(peers.len());
                for p in peers {
                    match p.ack_rx.recv().with_context(|| format!("Qwen4 TP rank {} disconnected", p.rank))? {
                        Q4Rank1Ack::Logits(v) => bufs.push(v),
                        Q4Rank1Ack::Err(e) => bail!("Qwen4 TP rank {} error: {e}", p.rank),
                        _ => bail!("unexpected Qwen4 TP rank {} ack (expected logits)", p.rank),
                    }
                }
                Ok(bufs)
            }
            Q4Rank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Qwen4 cluster master mutex poisoned"))?;
                match m.conn_mut().recv_frame::<ClusterAck>() {
                    Ok((ClusterAck::Ok { payload_json }, blob)) => match serde_json::from_str::<Q4WireAck>(&payload_json)? {
                        Q4WireAck::Logits { count } => Ok(vec![le_bytes_to_f32_vec(&blob, count)?]),
                        other => bail!("unexpected Qwen4 cluster rank 1 logits ack: {other:?}"),
                    },
                    Ok((ClusterAck::Err { message }, _)) => bail!("Qwen4 TP rank 1 error: {message}"),
                    Ok((other, _)) => bail!("unexpected cluster ack from rank 1: {other:?}"),
                    Err(e) => {
                        drop(m);
                        self.abort_remote_transport();
                        Err(e)
                    }
                }
            }
        }
    }

    fn read_full_logits(&self) -> Result<Vec<f32>> {
        self.send_peers(Q4Rank1Cmd::ReadLocalLogits)?;
        let r0 = self.rank0.read_local_logits();
        let r1 = self.recv_peer_logits_vec();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        let bufs = r1?;
        let mut l0 = r0?;
        for v in bufs {
            l0.extend_from_slice(&v);
        }
        Ok(l0)
    }

    /// Synchronously tears down a remote cluster worker (up to 5 s) and aborts RDMA proxy/mailbox.
    pub fn shutdown_cluster(&mut self) {
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        if let Q4Rank1Link::Remote { master, mailbox, peer_watch, .. } = &mut self.peers {
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            self.comm.abort_rdma();
        }
    }

    fn generate_sampled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &CudaSampleCfg,
        mut rng: u64,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        if !cfg.has_presence_penalty()
            && !matches!(self.comm.mode(), TpTransportMode::RdmaProxy)
            && self.rank0.has_dflash()
            && self.rank0.dflash_is_synced()
        {
            let (epoch, gate, draft_sync) = self.next_sync_pair();
            if let Ok(mut g) = self.active_draft_sync.lock() {
                *g = Some(Arc::clone(&draft_sync));
            }
            self.send_peers(Q4Rank1Cmd::GenerateDFlash {
                ids: prompt.to_vec(),
                max_new,
                sample: Some((*cfg, rng)),
                epoch,
                gate: Arc::clone(&gate),
                draft_sync: Arc::clone(&draft_sync),
            })?;
            let mut seq = 0u64;
            let comm_ref = &self.comm;
            let r0 = self.rank0.generate_stream_dflash_synced_sampled(
                prompt,
                max_new,
                Some((cfg, rng)),
                Some((&draft_sync, true)),
                &mut |t| {
                    if comm_ref.is_rdma_aborted() {
                        return false;
                    }
                    let ok = sink(t);
                    seq += 1;
                    gate.publish(seq, ok);
                    ok
                },
            );
            draft_sync.abort();
            if let Ok(mut g) = self.active_draft_sync.lock() {
                *g = None;
            }
            if r0.is_err() {
                gate.abort();
            }
            let r1 = self.wait_ok();
            if self.is_rdma_aborted() {
                return Err(self.rdma_lost_err());
            }
            r1?;
            return r0;
        }
        if Qwen4Cuda::can_gpu_sample(cfg) {
            if self.rank0.has_mtp
                && self.n_draft > 0
                && self.rank0.mtp_is_synced()
                && Qwen4Cuda::can_stochastic_mtp(cfg)
            {
                let (epoch, gate, draft_sync) = self.next_sync_pair();
                if let Ok(mut g) = self.active_draft_sync.lock() {
                    *g = Some(Arc::clone(&draft_sync));
                }
                self.send_peers(Q4Rank1Cmd::GenerateMtpSampled {
                    ids: prompt.to_vec(),
                    max_new,
                    n_draft: self.n_draft,
                    cfg: *cfg,
                    seed: rng,
                    epoch,
                    gate: Arc::clone(&gate),
                    draft_sync: Arc::clone(&draft_sync),
                })?;
                let mut seq = 0u64;
                let comm_ref = &self.comm;
                let r0 = self.rank0.generate_stream_mtp_sampled_synced(
                    prompt,
                    max_new,
                    self.n_draft,
                    cfg,
                    rng,
                    Some((&draft_sync, true)),
                    &mut |t| {
                        if comm_ref.is_rdma_aborted() {
                            return false;
                        }
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    },
                );
                if r0.is_err() || !draft_sync.is_remote() {
                    draft_sync.abort();
                }
                if let Ok(mut g) = self.active_draft_sync.lock() {
                    *g = None;
                }
                if r0.is_err() {
                    gate.abort();
                }
                let r1 = self.wait_ok();
                if self.is_rdma_aborted() {
                    return Err(self.rdma_lost_err());
                }
                r1?;
                return r0;
            }
            let (epoch, gate) = self.next_gate();
            self.send_peers(Q4Rank1Cmd::GenerateSampledGpu {
                ids: prompt.to_vec(),
                max_new,
                cfg: *cfg,
                seed: rng,
                epoch,
                gate: Arc::clone(&gate),
            })?;
            let mut seq = 0u64;
            let comm_ref = &self.comm;
            let r0 = self.rank0.generate_stream_sampled_gpu(prompt, max_new, cfg, rng, &mut |t| {
                if comm_ref.is_rdma_aborted() {
                    return false;
                }
                let ok = sink(t);
                seq += 1;
                gate.publish(seq, ok);
                ok
            });
            if r0.is_err() {
                gate.abort();
            }
            let r1 = self.wait_ok();
            if self.is_rdma_aborted() {
                return Err(self.rdma_lost_err());
            }
            r1?;
            return r0;
        }
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        self.send_peers(Q4Rank1Cmd::Prefill {
            ids: prompt.to_vec(),
            with_mtp: false,
        })?;
        let r0 = self.rank0.prefill(prompt, false);
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        let _ = r0?;
        let mut logits0 = self.read_full_logits()?;
        let mut pp = model::sample::PresencePenalty::new(cfg.presence_penalty, logits0.len());
        let mut next_tok = sample_host_logits_with_presence(&mut logits0, cfg, &mut rng, &pp);
        pp.record(next_tok);
        let prompt_end_len = self.rank0.pos();
        self.send_peers(Q4Rank1Cmd::SavePrefixCkpt {
            with_mtp: false,
            kind: prefix_cache::AnchorKind::PromptEnd,
        })?;
        let _ = self.rank0.save_prefix_ckpt_kind(false, prefix_cache::AnchorKind::PromptEnd, true);
        let _ = self.wait_ok();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.rank0.pos();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.rank0.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            self.send_peers(Q4Rank1Cmd::StepLogits { tok: next_tok, pos })?;
            let r0 = self.rank0.step_logits(next_tok, pos);
            let r1 = self.recv_peer_logits_vec();
            if self.is_rdma_aborted() {
                return Err(self.rdma_lost_err());
            }
            let bufs = r1?;
            let (_, mut l0) = r0?;
            for v in bufs {
                l0.extend_from_slice(&v);
            }
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            next_tok = sample_host_logits_with_presence(&mut l0, cfg, &mut rng, &pp);
            pp.record(next_tok);
            pos += 1;
        }
        if self.rank0.pos() > prompt_end_len {
            self.send_peers(Q4Rank1Cmd::SavePrefixCkpt {
                with_mtp: false,
                kind: prefix_cache::AnchorKind::GenEnd,
            })?;
            let _ = self.rank0.save_prefix_ckpt_kind(false, prefix_cache::AnchorKind::GenEnd, true);
            let _ = self.wait_ok();
        }
        Ok(stats)
    }
}

impl Drop for Tp2Qwen4 {
    fn drop(&mut self) {
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        match &mut self.peers {
            Q4Rank1Link::Local(peers) => {
                for p in peers.iter() {
                    let _ = p.cmd_tx.send(Q4Rank1Cmd::Shutdown);
                }
                for p in peers.iter_mut() {
                    if p.worker_done.recv_timeout(std::time::Duration::from_secs(2)).is_ok() {
                        if let Some(h) = p.worker.take() {
                            let _ = h.join();
                        }
                    } else {
                        p.worker.take();
                    }
                }
            }
            Q4Rank1Link::Remote { master, mailbox, peer_watch, .. } => {
                if let Some(mut w) = peer_watch.take() {
                    w.stop_and_join();
                }
                if let Ok(mut m) = master.lock() {
                    m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                }
                mailbox.abort();
                self.comm.abort_rdma();
            }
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
    EvalLogitsBatch { prefix: Vec<u32>, suffixes: Vec<Vec<u32>> },
    PrimePrefix { prefix: Vec<u32> },
    SetPromptHints { hints: prefix_cache::PromptHints },
    RestorePrefixOrReset { prompt: Vec<u32> },
    SavePrefixCkpt,
    ReadLocalLogits,
    AttachDFlashWorker { model_path: std::path::PathBuf },
    GenerateGreedy { ids: Vec<u32>, max_new: usize, epoch: u64, gate: Arc<TpSinkGate> },
    GenerateDFlash {
        ids: Vec<u32>,
        max_new: usize,
        epoch: u64,
        sample: Option<(CudaSampleCfg, u64)>,
        draft_sync: Arc<crate::qwen4::TpDraftSync>,
    },
    GenerateBurst { ids: Vec<u32>, max_new: usize, epoch: u64, draft_sync: Arc<crate::qwen4::TpDraftSync> },
    VramUsed,
    Shutdown,
}

enum FlRank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    LogitsBatch(Vec<Vec<f32>>),
    Err(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FlClusterOpts {
    kv_q8: bool,
    n_prefix_slots: usize,
    cluster_total_vram: usize,
    slot_stride_elems: usize,
    syncs_per_step: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FlWorkerReady {
    dev_name: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum FlWireCmd {
    Reset,
    Prefill { ids: Vec<u32> },
    StepM1 { tok: u32, pos: usize },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    PrimePrefix { prefix: Vec<u32> },
    SetPromptHints { hints: WirePromptHints },
    RestorePrefixOrReset { prompt: Vec<u32> },
    SavePrefixCkpt,
    ReadLocalLogits,
    AttachDFlashWorker,
    GenerateGreedy { ids: Vec<u32>, max_new: usize, epoch: u64 },
    GenerateDFlash { ids: Vec<u32>, max_new: usize, epoch: u64 },
    GenerateBurst { ids: Vec<u32>, max_new: usize, epoch: u64 },
    VramUsed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum FlWireAck {
    Ok,
    Vram(usize),
    Logits,
}

enum FlRank1Link {
    Local {
        cmd_tx: mpsc::SyncSender<FlRank1Cmd>,
        ack_rx: mpsc::Receiver<FlRank1Ack>,
        worker: Option<JoinHandle<()>>,
        worker_done: mpsc::Receiver<()>,
    },
    Remote {
        master: Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        peer_watch: Option<ClusterPeerWatch>,
    },
}

pub struct Tp2Flint {
    rank0: FlintCuda,
    peer: FlRank1Link,
    active_draft_sync: Mutex<Option<Arc<crate::qwen4::TpDraftSync>>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
}

impl Tp2Flint {
    fn spawn(rank0: FlintCuda, mut rank1: FlintCuda, comm: Arc<Tp2Comm>) -> Self {
        let dev_names = [rank0.device_name(), rank1.device_name()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<FlRank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<FlRank1Ack>(2);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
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
                        FlRank1Cmd::EvalLogitsBatch { prefix, suffixes } => {
                            let refs: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();
                            rank1.eval_logits_batch(&prefix, &refs).map(|(b, _)| FlRank1Ack::LogitsBatch(b))
                        }
                        FlRank1Cmd::PrimePrefix { prefix } => {
                            rank1.prime_prefix(&prefix).map(|_| FlRank1Ack::Ok)
                        }
                        FlRank1Cmd::SetPromptHints { hints } => {
                            rank1.set_prompt_hints(hints);
                            Ok(FlRank1Ack::Ok)
                        }
                        FlRank1Cmd::RestorePrefixOrReset { prompt } => {
                            rank1.restore_prefix_or_reset(&prompt).map(|_| FlRank1Ack::Ok)
                        }
                        FlRank1Cmd::SavePrefixCkpt => rank1.save_prefix_ckpt().map(|()| FlRank1Ack::Ok),
                        FlRank1Cmd::ReadLocalLogits => rank1.read_local_logits().map(FlRank1Ack::Logits),
                        FlRank1Cmd::AttachDFlashWorker { model_path } => (|| {
                            let g1 = gguf::Gguf::open(&model_path)?;
                            let sc1 = sidecar::Sidecar::open(&model_path.with_extension("qsc"))?;
                            rank1.attach_dflash_tp2_worker(&g1, &sc1)?;
                            Ok(FlRank1Ack::Ok)
                        })(),
                        FlRank1Cmd::GenerateGreedy { ids, max_new, epoch: _, gate } => {
                            let mut seq = 0u64;
                            rank1
                                .generate_stream(&ids, max_new, None, &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                })
                                .map(|_| FlRank1Ack::Ok)
                        }
                        FlRank1Cmd::GenerateDFlash { ids, max_new, epoch: _, sample, draft_sync } => rank1
                            .generate_stream_dflash_synced_ex(
                                &ids,
                                max_new,
                                sample.as_ref().map(|(c, s)| (c, *s)),
                                (&draft_sync, false),
                                &mut |_| true,
                            )
                            .map(|_| FlRank1Ack::Ok),
                        FlRank1Cmd::GenerateBurst { ids, max_new, epoch: _, draft_sync } => rank1
                            .generate_stream_burst_synced(&ids, max_new, None, &[], (&draft_sync, false), &mut |_| true)
                            .map(|_| FlRank1Ack::Ok),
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
                let _ = done_tx.send(());
            })
            .expect("spawn Flint TP rank1 thread");

        Self {
            rank0,
            peer: FlRank1Link::Local {
                cmd_tx,
                ack_rx,
                worker: Some(worker),
                worker_done: done_rx,
            },
            active_draft_sync: Mutex::new(None),
            comm,
            dev_names,
        }
    }

    /// Open a two-node RoCEv2 RDMA `TP=2` Flint engine (with optional `Flint-DFlash2` drafter on
    /// Rank 0), auto-spawning or connecting to Rank 1 on `peer`.
    pub fn open_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let g = gguf::Gguf::open(model_path)
            .with_context(|| format!("open Flint GGUF {}", model_path.display()))?;
        let sc_path = model_path.with_extension("qsc");
        let sc_stale = match sidecar::Sidecar::open(&sc_path) {
            Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
            Err(_) => true,
        };
        if sc_stale {
            sidecar::build(&g, &sc_path, 4096)
                .with_context(|| format!("build Flint sidecar {}", sc_path.display()))?;
        }
        let sc = sidecar::Sidecar::open(&sc_path)
            .with_context(|| format!("open Flint sidecar {}", sc_path.display()))?;

        let devs = resolve_tp_devices(1, None)?;
        let dev0 = devs[0];
        let plan = FlintCuda::plan_cluster_tp2_params(&g, ctx_len, chunk, dev0)?;
        let opts = FlClusterOpts {
            kv_q8: plan.kv_q8,
            n_prefix_slots: plan.n_prefix_slots,
            cluster_total_vram: plan.cluster_total_vram,
            slot_stride_elems: plan.slot_stride_elems,
            syncs_per_step: plan.syncs_per_step,
        };
        let abs_model = resolve_cluster_path(model_path)?;
        // Rank 1 runs zero drafter VRAM for Flint DFlash-2, so do not require `draft_path` on peer.
        let hs = ClusterHandshake::new(
            ClusterEngineKind::Flint,
            abs_model.to_string_lossy(),
            None,
            None,
            ctx_len,
            plan.eff_chunk,
            if draft_path.is_some() { 7 } else { 0 },
            serde_json::to_string(&opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let ctx0 = Context::primary(&dev0)?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
            &ctx0,
            0,
            plan.slot_stride_elems,
            plan.syncs_per_step,
            peer_ip_hint,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        let comm = Arc::new(comm);

        let overrides = crate::flint::FlintRankOverrides {
            kv_q8: Some(plan.kv_q8),
            n_prefix_slots: Some(plan.n_prefix_slots),
            cluster_total_vram: Some(plan.cluster_total_vram),
        };
        let r0_res = FlintCuda::open_single_tp_rank(
            dev0,
            &g,
            &sc,
            ctx_len,
            plan.eff_chunk,
            comm.endpoints[0].clone(),
            overrides,
        );
        let r0 = match r0_res {
            Ok(r) => r,
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
        };

        let ready: FlWorkerReady = match master.conn_mut().recv_frame::<ClusterAck>() {
            Ok((ClusterAck::Ok { payload_json }, _)) => {
                serde_json::from_str(&payload_json).context("decode Flint worker ready payload")?
            }
            Ok((ClusterAck::Err { message }, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("cluster Rank 1 Flint load failed: {message}");
            }
            Ok((other, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("unexpected cluster Rank 1 ready reply: {other:?}");
            }
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e).context("wait for cluster Rank 1 Flint load");
            }
        };

        let dev_names = [r0.device_name(), ready.dev_name];
        let watch_stream = master.conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start(
            watch_stream,
            Arc::clone(&comm),
            Arc::clone(&mailbox),
            "flint-rank0",
        )?;
        let mut tp = Self {
            rank0: r0,
            peer: FlRank1Link::Remote {
                master: Mutex::new(master),
                mailbox,
                next_epoch: AtomicU64::new(1),
                peer_watch: Some(peer_watch),
            },
            active_draft_sync: Mutex::new(None),
            comm,
            dev_names,
        };
        if let Some(dp) = draft_path {
            tp.attach_dflash(dp, &g, &sc)?;
        }
        Ok(tp)
    }

    #[inline]
    fn is_rdma_aborted(&self) -> bool {
        self.comm.rdma_proxy().is_some_and(|p| p.is_aborted())
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let detail = self
            .comm
            .rdma_proxy()
            .and_then(|p| p.last_error())
            .unwrap_or_else(|| "RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(detail))
    }

    fn abort_remote_transport(&self) {
        if let FlRank1Link::Remote { master, mailbox, .. } = &self.peer {
            mailbox.abort();
            self.comm.abort_rdma();
            if let Ok(mut m) = master.lock() {
                m.conn_mut().shutdown_both();
            }
        }
    }

    pub fn shutdown_cluster(&mut self) {
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        if let FlRank1Link::Remote { master, mailbox, peer_watch, .. } = &mut self.peer {
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            self.comm.abort_rdma();
        }
    }

    fn next_gate(&self) -> (u64, Arc<TpTokenGate>) {
        match &self.peer {
            FlRank1Link::Local { .. } => (0, Arc::new(TpTokenGate::new())),
            FlRank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn next_draft_sync(&self) -> (u64, Arc<crate::qwen4::TpDraftSync>) {
        match &self.peer {
            FlRank1Link::Local { .. } => (0, Arc::new(crate::qwen4::TpDraftSync::new())),
            FlRank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(crate::qwen4::TpDraftSync::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn send_rank1(&self, cmd: FlRank1Cmd) -> Result<()> {
        match &self.peer {
            FlRank1Link::Local { cmd_tx, .. } => cmd_tx
                .send(cmd)
                .map_err(|_| anyhow::anyhow!("Flint TP rank 1 disconnected")),
            FlRank1Link::Remote { master, .. } => {
                let wire = match cmd {
                    FlRank1Cmd::Reset => FlWireCmd::Reset,
                    FlRank1Cmd::Prefill { ids } => FlWireCmd::Prefill { ids },
                    FlRank1Cmd::StepM1 { tok, pos } => FlWireCmd::StepM1 { tok, pos },
                    FlRank1Cmd::StepLogits { tok, pos } => FlWireCmd::StepLogits { tok, pos },
                    FlRank1Cmd::EvalLogits { ids } => FlWireCmd::EvalLogits { ids },
                    FlRank1Cmd::EvalLogitsBatch { .. } => {
                        unreachable!("FlRank1Cmd::EvalLogitsBatch is local-TP only")
                    }
                    FlRank1Cmd::PrimePrefix { prefix } => FlWireCmd::PrimePrefix { prefix },
                    FlRank1Cmd::SetPromptHints { hints } => FlWireCmd::SetPromptHints {
                        hints: WirePromptHints::from(&hints),
                    },
                    FlRank1Cmd::RestorePrefixOrReset { prompt } => {
                        FlWireCmd::RestorePrefixOrReset { prompt }
                    }
                    FlRank1Cmd::SavePrefixCkpt => FlWireCmd::SavePrefixCkpt,
                    FlRank1Cmd::ReadLocalLogits => FlWireCmd::ReadLocalLogits,
                    FlRank1Cmd::AttachDFlashWorker { .. } => FlWireCmd::AttachDFlashWorker,
                    FlRank1Cmd::GenerateGreedy { ids, max_new, epoch, gate: _ } => {
                        FlWireCmd::GenerateGreedy { ids, max_new, epoch }
                    }
                    FlRank1Cmd::GenerateDFlash { ids, max_new, epoch, sample: _, draft_sync: _ } => {
                        FlWireCmd::GenerateDFlash { ids, max_new, epoch }
                    }
                    FlRank1Cmd::GenerateBurst { ids, max_new, epoch, draft_sync: _ } => {
                        FlWireCmd::GenerateBurst { ids, max_new, epoch }
                    }
                    FlRank1Cmd::VramUsed => FlWireCmd::VramUsed,
                    FlRank1Cmd::Shutdown => return Ok(()),
                };
                let payload_json = serde_json::to_string(&wire)?;
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Flint cluster master lock poisoned"))?;
                m.conn_mut().send_frame(
                    &ClusterCmd::Rpc {
                        op: "flint".to_string(),
                        payload_json,
                    },
                    &[],
                )
            }
        }
    }

    fn wait_ok(&self) -> Result<()> {
        match &self.peer {
            FlRank1Link::Local { ack_rx, .. } => match ack_rx.recv().context("Flint TP rank 1 disconnected")? {
                FlRank1Ack::Ok => Ok(()),
                FlRank1Ack::Logits(_) | FlRank1Ack::LogitsBatch(_) => {
                    bail!("unexpected Flint TP rank 1 ack (expected ok)")
                }
                FlRank1Ack::Vram(_) => bail!("unexpected Flint TP rank 1 ack (expected ok)"),
                FlRank1Ack::Err(e) => bail!("Flint TP rank 1 error: {e}"),
            },
            FlRank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Flint cluster master lock poisoned"))?;
                let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let wa: FlWireAck =
                            serde_json::from_str(&payload_json).context("decode Flint worker ack")?;
                        match wa {
                            FlWireAck::Ok => Ok(()),
                            other => bail!("unexpected Flint cluster rank 1 ack: {other:?}"),
                        }
                    }
                    ClusterAck::Err { message } => bail!("Flint cluster rank 1 error: {message}"),
                    other => bail!("unexpected Flint cluster rank 1 ack: {other:?}"),
                }
            }
        }
    }

    fn wait_vram(&self) -> Result<usize> {
        match &self.peer {
            FlRank1Link::Local { ack_rx, .. } => match ack_rx.recv().context("Flint TP rank 1 disconnected")? {
                FlRank1Ack::Vram(v) => Ok(v),
                FlRank1Ack::Err(e) => bail!("Flint TP rank 1 error: {e}"),
                _ => bail!("unexpected Flint TP rank 1 ack (expected vram)"),
            },
            FlRank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Flint cluster master lock poisoned"))?;
                let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let wa: FlWireAck =
                            serde_json::from_str(&payload_json).context("decode Flint worker vram ack")?;
                        match wa {
                            FlWireAck::Vram(v) => Ok(v),
                            other => bail!("unexpected Flint cluster rank 1 vram ack: {other:?}"),
                        }
                    }
                    ClusterAck::Err { message } => bail!("Flint cluster rank 1 error: {message}"),
                    other => bail!("unexpected Flint cluster rank 1 ack: {other:?}"),
                }
            }
        }
    }

    pub fn attach_dflash(&mut self, draft_path: &Path, g: &gguf::Gguf, sc: &sidecar::Sidecar) -> Result<()> {
        self.rank0.attach_dflash(draft_path, g, sc)?;
        self.send_rank1(FlRank1Cmd::AttachDFlashWorker {
            model_path: g.path.clone(),
        })?;
        self.wait_ok()
    }

    fn is_remote_tp(&self) -> bool {
        matches!(&self.peer, FlRank1Link::Remote { .. })
    }

    fn wait_logits_batch(&self) -> Result<Vec<Vec<f32>>> {
        match &self.peer {
            FlRank1Link::Local { ack_rx, .. } => match ack_rx.recv().context("Flint TP rank 1 disconnected")? {
                FlRank1Ack::LogitsBatch(v) => Ok(v),
                FlRank1Ack::Err(e) => bail!("Flint TP rank 1 error: {e}"),
                _ => bail!("unexpected Flint TP rank 1 ack (expected logits batch)"),
            },
            FlRank1Link::Remote { .. } => bail!("Flint EvalLogitsBatch is local-TP only"),
        }
    }

    fn wait_logits(&self) -> Result<Vec<f32>> {
        match &self.peer {
            FlRank1Link::Local { ack_rx, .. } => match ack_rx.recv().context("Flint TP rank 1 disconnected")? {
                FlRank1Ack::Logits(v) => Ok(v),
                FlRank1Ack::Err(e) => bail!("Flint TP rank 1 error: {e}"),
                _ => bail!("unexpected Flint TP rank 1 ack (expected logits)"),
            },
            FlRank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Flint cluster master lock poisoned"))?;
                let (ack, blob): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let wa: FlWireAck =
                            serde_json::from_str(&payload_json).context("decode Flint worker logits ack")?;
                        match wa {
                            FlWireAck::Logits => {
                                anyhow::ensure!(
                                    blob.len() % 4 == 0,
                                    "Flint worker logits blob length {} not divisible by 4",
                                    blob.len()
                                );
                                Ok(blob
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect())
                            }
                            other => bail!("unexpected Flint cluster rank 1 logits ack: {other:?}"),
                        }
                    }
                    ClusterAck::Err { message } => bail!("Flint cluster rank 1 error: {message}"),
                    other => bail!("unexpected Flint cluster rank 1 ack: {other:?}"),
                }
            }
        }
    }

    fn read_full_logits(&self) -> Result<Vec<f32>> {
        self.send_rank1(FlRank1Cmd::ReadLocalLogits)?;
        let r0 = self.rank0.read_local_logits();
        let r1 = self.wait_logits();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        let l1 = r1?;
        let mut l0 = r0?;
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
        self.send_rank1(FlRank1Cmd::Prefill { ids: prompt.to_vec() })?;
        let r0 = self.rank0.prefill(prompt);
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        let _ = r0?;
        let mut logits0 = self.read_full_logits()?;
        let mut pp = model::sample::PresencePenalty::new(cfg.presence_penalty, logits0.len());
        let mut next_tok = sample_host_logits_with_presence(&mut logits0, cfg, &mut rng, &pp);
        pp.record(next_tok);
        if self.send_rank1(FlRank1Cmd::SavePrefixCkpt).is_ok() {
            let _ = self.rank0.save_prefix_ckpt();
            let _ = self.wait_ok();
        }
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.rank0.pos();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.rank0.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            self.send_rank1(FlRank1Cmd::StepLogits { tok: next_tok, pos })?;
            let r0 = self.rank0.step_logits(next_tok, pos);
            let r1 = self.wait_logits();
            if self.is_rdma_aborted() {
                return Err(self.rdma_lost_err());
            }
            let l1 = r1?;
            let (_, mut l0) = r0?;
            l0.extend_from_slice(&l1);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            next_tok = sample_host_logits_with_presence(&mut l0, cfg, &mut rng, &pp);
            pp.record(next_tok);
            pos += 1;
        }
        if self.send_rank1(FlRank1Cmd::SavePrefixCkpt).is_ok() {
            let _ = self.rank0.save_prefix_ckpt();
            let _ = self.wait_ok();
        }
        Ok(stats)
    }
}

impl Drop for Tp2Flint {
    fn drop(&mut self) {
        // See `Tp2Qwen4::drop`: a rank 1 trapped in a coupled `tp_comm.cu` kernel requires a process
        // restart; bound the `join()` wait so `Drop` cannot block forever on a wedged worker.
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        match &mut self.peer {
            FlRank1Link::Local { cmd_tx, worker, worker_done, .. } => {
                let _ = cmd_tx.send(FlRank1Cmd::Shutdown);
                if worker_done.recv_timeout(std::time::Duration::from_secs(2)).is_ok() {
                    if let Some(h) = worker.take() {
                        let _ = h.join();
                    }
                } else {
                    // Worker is wedged; detach it instead of joining unconditionally.
                    worker.take();
                }
            }
            FlRank1Link::Remote { .. } => {
                self.shutdown_cluster();
            }
        }
    }
}

// ======================= Qwen3.5 / Qwen3.8 (`qwen35`) TP=2 Coordinator =======================

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Q35ClusterOpts {
    load_mtp: bool,
    bf16_mtp: bool,
    kv_q8: bool,
    gdn_fp16: bool,
    n_prefix_slots: usize,
    attn_split_k: usize,
    cluster_total_vram: usize,
    slot_stride_elems: usize,
    syncs_per_step: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Q35WorkerReady {
    dev_name: String,
    has_mtp: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Q35WireCmd {
    Reset,
    Prefill { ids: Vec<u32>, with_mtp: bool },
    StepM1 { tok: u32, pos: usize },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    PrimePrefix { prefix: Vec<u32> },
    SetPromptHints { hints: WirePromptHints },
    RestorePrefixOrReset { prompt: Vec<u32>, need_mtp: bool },
    SavePrefixCkpt,
    ReadLocalLogits,
    AttachDFlashWorker { max_b: usize },
    GenerateGreedy { ids: Vec<u32>, max_new: usize, epoch: u64 },
    GenerateMtp { ids: Vec<u32>, max_new: usize, n_draft: usize, epoch: u64 },
    GenerateDFlash { ids: Vec<u32>, max_new: usize, epoch: u64 },
    EvalLogitsMm { segs: Vec<WireSegment> },
    PrefillMm { segs: Vec<WireSegment> },
    GenerateMmGreedy { segs: Vec<WireSegment>, max_new: usize, epoch: u64 },
    GenerateBurst { ids: Vec<u32>, max_new: usize, epoch: u64 },
    ResetSeqSlot { slot: usize },
    PrefillSlot { slot: usize, ids: Vec<u32>, need_logits: bool },
    StepBatchedSlots { slots: Vec<usize>, toks: Vec<u32>, pos: Vec<usize>, need_logits: bool },
    VramUsed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Q35WireAck {
    Ok,
    Vram(usize),
    Logits { count: usize },
}

enum Q35Rank1Cmd {
    Reset,
    Prefill { ids: Vec<u32>, with_mtp: bool },
    StepM1 { tok: u32, pos: usize },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    EvalLogitsBatch { prefix: Vec<u32>, suffixes: Vec<Vec<u32>> },
    PrimePrefix { prefix: Vec<u32> },
    SetPromptHints { hints: prefix_cache::PromptHints },
    RestorePrefixOrReset { prompt: Vec<u32>, need_mtp: bool },
    SavePrefixCkpt,
    ReadLocalLogits,
    AttachDFlashWorker { max_b: usize },
    GenerateGreedy { ids: Vec<u32>, max_new: usize, epoch: u64, gate: Arc<TpSinkGate> },
    GenerateMtp { ids: Vec<u32>, max_new: usize, n_draft: usize, epoch: u64, gate: Arc<TpSinkGate> },
    GenerateDFlash { ids: Vec<u32>, max_new: usize, epoch: u64, tree_sync: Arc<crate::qwen35::TpQ35TreeSync> },
    GenerateDFlashSampled { ids: Vec<u32>, max_new: usize, sample: (CudaSampleCfg, u64), draft_sync: Arc<crate::qwen4::TpDraftSync> },
    EvalLogitsMm { segs: Vec<OwnedSegment> },
    PrefillMm { segs: Vec<OwnedSegment> },
    GenerateMmGreedy { segs: Vec<OwnedSegment>, max_new: usize, epoch: u64, gate: Arc<TpSinkGate> },
    GenerateBurst { ids: Vec<u32>, max_new: usize, epoch: u64, draft_sync: Arc<crate::qwen4::TpDraftSync> },
    ResetSeqSlot { slot: usize },
    PrefillSlot { slot: usize, ids: Vec<u32>, need_logits: bool },
    StepBatchedSlots { slots: Vec<usize>, toks: Vec<u32>, pos: Vec<usize>, need_logits: bool },
    VramUsed,
    Shutdown,
}

impl Q35Rank1Cmd {
    fn to_wire(&self) -> Result<(Q35WireCmd, Vec<u8>)> {
        Ok(match self {
            Self::Reset => (Q35WireCmd::Reset, Vec::new()),
            Self::Prefill { ids, with_mtp } => (
                Q35WireCmd::Prefill { ids: ids.clone(), with_mtp: *with_mtp },
                Vec::new(),
            ),
            Self::StepM1 { tok, pos } => (Q35WireCmd::StepM1 { tok: *tok, pos: *pos }, Vec::new()),
            Self::StepLogits { tok, pos } => (
                Q35WireCmd::StepLogits { tok: *tok, pos: *pos },
                Vec::new(),
            ),
            Self::EvalLogits { ids } => (Q35WireCmd::EvalLogits { ids: ids.clone() }, Vec::new()),
            Self::EvalLogitsBatch { .. } => {
                unreachable!("Q35Rank1Cmd::EvalLogitsBatch is local-TP only")
            }
            Self::PrimePrefix { prefix } => (
                Q35WireCmd::PrimePrefix { prefix: prefix.clone() },
                Vec::new(),
            ),
            Self::SetPromptHints { hints } => (
                Q35WireCmd::SetPromptHints { hints: hints.into() },
                Vec::new(),
            ),
            Self::RestorePrefixOrReset { prompt, need_mtp } => (
                Q35WireCmd::RestorePrefixOrReset { prompt: prompt.clone(), need_mtp: *need_mtp },
                Vec::new(),
            ),
            Self::SavePrefixCkpt => (Q35WireCmd::SavePrefixCkpt, Vec::new()),
            Self::ReadLocalLogits => (Q35WireCmd::ReadLocalLogits, Vec::new()),
            Self::AttachDFlashWorker { max_b } => (
                Q35WireCmd::AttachDFlashWorker { max_b: *max_b },
                Vec::new(),
            ),
            Self::GenerateGreedy { ids, max_new, epoch, .. } => (
                Q35WireCmd::GenerateGreedy { ids: ids.clone(), max_new: *max_new, epoch: *epoch },
                Vec::new(),
            ),
            Self::GenerateMtp { ids, max_new, n_draft, epoch, .. } => (
                Q35WireCmd::GenerateMtp {
                    ids: ids.clone(),
                    max_new: *max_new,
                    n_draft: *n_draft,
                    epoch: *epoch,
                },
                Vec::new(),
            ),
            Self::GenerateDFlash { ids, max_new, epoch, .. } => (
                Q35WireCmd::GenerateDFlash { ids: ids.clone(), max_new: *max_new, epoch: *epoch },
                Vec::new(),
            ),
            Self::GenerateDFlashSampled { .. } => unreachable!("GenerateDFlashSampled is local-TP=2 only"),
            Self::EvalLogitsMm { segs } => {
                let (w, blob) = encode_segments_wire(segs);
                (Q35WireCmd::EvalLogitsMm { segs: w }, blob)
            }
            Self::PrefillMm { segs } => {
                let (w, blob) = encode_segments_wire(segs);
                (Q35WireCmd::PrefillMm { segs: w }, blob)
            }
            Self::GenerateMmGreedy { segs, max_new, epoch, .. } => {
                let (w, blob) = encode_segments_wire(segs);
                (
                    Q35WireCmd::GenerateMmGreedy { segs: w, max_new: *max_new, epoch: *epoch },
                    blob,
                )
            }
            Self::GenerateBurst { ids, max_new, epoch, .. } => (
                Q35WireCmd::GenerateBurst { ids: ids.clone(), max_new: *max_new, epoch: *epoch },
                Vec::new(),
            ),
            Self::ResetSeqSlot { slot } => (Q35WireCmd::ResetSeqSlot { slot: *slot }, Vec::new()),
            Self::PrefillSlot { slot, ids, need_logits } => (
                Q35WireCmd::PrefillSlot { slot: *slot, ids: ids.clone(), need_logits: *need_logits },
                Vec::new(),
            ),
            Self::StepBatchedSlots { slots, toks, pos, need_logits } => (
                Q35WireCmd::StepBatchedSlots {
                    slots: slots.clone(),
                    toks: toks.clone(),
                    pos: pos.clone(),
                    need_logits: *need_logits,
                },
                Vec::new(),
            ),
            Self::VramUsed => (Q35WireCmd::VramUsed, Vec::new()),
            Self::Shutdown => bail!("Shutdown uses ClusterCmd::Shutdown, not Q35WireCmd"),
        })
    }
}

enum Q35Rank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    LogitsBatch(Vec<Vec<f32>>),
    Err(String),
}

struct Q35TpPeer {
    cmd_tx: mpsc::SyncSender<Q35Rank1Cmd>,
    ack_rx: mpsc::Receiver<Q35Rank1Ack>,
    worker: Option<JoinHandle<()>>,
    /// Signalled by the rank-1 worker on exit so `Drop` can bound its wait instead of blocking
    /// forever on a worker wedged in a coupled `tp_comm.cu` kernel.
    worker_done: mpsc::Receiver<()>,
}

enum Q35Rank1Link {
    Local(Q35TpPeer),
    Remote {
        master: Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        peer_watch: Option<ClusterPeerWatch>,
    },
}

pub struct Tp2Qwen35 {
    rank0: Qwen35Cuda,
    peer: Q35Rank1Link,
    active_tree_sync: Mutex<Option<Arc<crate::qwen35::TpQ35TreeSync>>>,
    active_draft_sync: Mutex<Option<Arc<crate::qwen4::TpDraftSync>>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
    n_draft: usize,
}

fn execute_q35_rank1_cmd(rank1: &mut Qwen35Cuda, cmd: Q35Rank1Cmd) -> Result<Q35Rank1Ack> {
    match cmd {
        Q35Rank1Cmd::Shutdown => Ok(Q35Rank1Ack::Ok),
        Q35Rank1Cmd::Reset => rank1.reset().map(|()| Q35Rank1Ack::Ok),
        Q35Rank1Cmd::Prefill { ids, with_mtp } => rank1.prefill(&ids, with_mtp).map(|_| Q35Rank1Ack::Ok),
        Q35Rank1Cmd::StepM1 { tok, pos } => rank1.step_m1(tok, pos).map(|_| Q35Rank1Ack::Ok),
        Q35Rank1Cmd::StepLogits { tok, pos } => {
            rank1.step_logits(tok, pos).map(|(_, l)| Q35Rank1Ack::Logits(l))
        }
        Q35Rank1Cmd::EvalLogits { ids } => {
            rank1.eval_local_logits(&ids).map(|(l, _)| Q35Rank1Ack::Logits(l))
        }
        Q35Rank1Cmd::EvalLogitsBatch { prefix, suffixes } => {
            let refs: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();
            rank1.eval_logits_batch(&prefix, &refs).map(|(b, _)| Q35Rank1Ack::LogitsBatch(b))
        }
        Q35Rank1Cmd::EvalLogitsMm { segs } => {
            let views = borrow_segments(&segs);
            rank1.eval_local_logits_mm(&views).map(|(l, _)| Q35Rank1Ack::Logits(l))
        }
        Q35Rank1Cmd::PrefillMm { segs } => {
            let views = borrow_segments(&segs);
            rank1.prefill_mm(&views).map(|_| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::GenerateMmGreedy { segs, max_new, gate, .. } => {
            let views = borrow_segments(&segs);
            let mut seq = 0u64;
            rank1
                .generate_stream_mm(&views, max_new, None, &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::PrimePrefix { prefix } => {
            rank1.prime_prefix(&prefix).map(|_| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::SetPromptHints { hints } => {
            rank1.set_prompt_hints(hints);
            Ok(Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::RestorePrefixOrReset { prompt, need_mtp } => {
            rank1.restore_prefix_or_reset(&prompt, need_mtp).map(|_| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::SavePrefixCkpt => rank1.save_generation_prefix().map(|()| Q35Rank1Ack::Ok),
        Q35Rank1Cmd::ReadLocalLogits => rank1.read_local_logits().map(Q35Rank1Ack::Logits),
        Q35Rank1Cmd::AttachDFlashWorker { max_b } => {
            rank1.attach_dflash_tp2_worker(max_b).map(|()| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::GenerateGreedy { ids, max_new, gate, .. } => {
            let mut seq = 0u64;
            rank1
                .generate_stream(&ids, max_new, None, &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::GenerateMtp { ids, max_new, n_draft, gate, .. } => {
            let mut seq = 0u64;
            rank1
                .generate_stream_mtp(&ids, max_new, n_draft, &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::GenerateDFlash { ids, max_new, tree_sync, .. } => rank1
            .generate_stream_dflash_tree_synced(&ids, max_new, (&tree_sync, false), &mut |_| true)
            .map(|_| Q35Rank1Ack::Ok),
        Q35Rank1Cmd::GenerateDFlashSampled { ids, max_new, sample: (cfg, seed), draft_sync } => rank1
            .generate_stream_dflash_synced_ex(&ids, max_new, Some((&cfg, seed)), (&draft_sync, false), &mut |_| true)
            .map(|_| Q35Rank1Ack::Ok),
        Q35Rank1Cmd::GenerateBurst { ids, max_new, draft_sync, .. } => rank1
            .generate_stream_burst_synced(&ids, max_new, None, &[], (&draft_sync, false), &mut |_| true)
            .map(|_| Q35Rank1Ack::Ok),
        Q35Rank1Cmd::ResetSeqSlot { slot } => {
            rank1.reset_seq_slot(slot).map(|()| Q35Rank1Ack::Ok)
        }
        Q35Rank1Cmd::PrefillSlot { slot, ids, need_logits } => {
            if need_logits {
                rank1.prefill_slot_local_logits(slot, &ids).map(Q35Rank1Ack::Logits)
            } else {
                rank1.prefill_batched_slot(slot, &ids).map(|_| Q35Rank1Ack::Ok)
            }
        }
        Q35Rank1Cmd::StepBatchedSlots { slots, toks, pos, need_logits } => {
            if need_logits {
                rank1
                    .step_batched_slots_local_logits(&slots, &toks, &pos)
                    .map(Q35Rank1Ack::Logits)
            } else {
                let greedy_none = vec![None; slots.len()];
                rank1
                    .step_batched_slots(&slots, &toks, &pos, &greedy_none)
                    .map(|_| Q35Rank1Ack::Ok)
            }
        }
        Q35Rank1Cmd::VramUsed => Ok(Q35Rank1Ack::Vram(rank1.vram_used_bytes())),
    }
}

impl Tp2Qwen35 {
    fn spawn(rank0: Qwen35Cuda, mut rank1: Qwen35Cuda, comm: Arc<Tp2Comm>, n_draft: usize) -> Self {
        let dev_names = [rank0.device_name(), rank1.device_name()];
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Q35Rank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<Q35Rank1Ack>(2);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
        let worker = std::thread::Builder::new()
            .name("lunatic-qwen35-tp-rank1".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    if matches!(cmd, Q35Rank1Cmd::Shutdown) {
                        break;
                    }
                    let msg = match execute_q35_rank1_cmd(&mut rank1, cmd) {
                        Ok(a) => a,
                        Err(e) => Q35Rank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
                let _ = done_tx.send(());
            })
            .expect("spawn Qwen35 TP rank1 thread");

        Self {
            rank0,
            peer: Q35Rank1Link::Local(Q35TpPeer {
                cmd_tx,
                ack_rx,
                worker: Some(worker),
                worker_done: done_rx,
            }),
            active_tree_sync: Mutex::new(None),
            active_draft_sync: Mutex::new(None),
            comm,
            dev_names,
            n_draft,
        }
    }

    /// Open a two-node RoCEv2 RDMA `TP=2` Qwen3.5 / 3.6 / 3.8 cluster engine (GGUF or HF `NVFP4`
    /// directory, including `122B-A10B`), auto-spawning or connecting to Rank 1 on `peer`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        model_path: &Path,
        is_hf_dir: bool,
        bf16_mtp: bool,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let (g, sc) = if is_hf_dir {
            crate::qwen35_hf::open_or_build_hf_cache(model_path, bf16_mtp)?
        } else {
            let g = gguf::Gguf::open(model_path)
                .with_context(|| format!("open Qwen35 GGUF {}", model_path.display()))?;
            let sc_path = model_path.with_extension("qsc");
            let sc_stale = match sidecar::Sidecar::open(&sc_path) {
                Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
                Err(_) => true,
            };
            if sc_stale {
                sidecar::build(&g, &sc_path, 4096)
                    .with_context(|| format!("build Qwen35 sidecar {}", sc_path.display()))?;
            }
            let sc = sidecar::Sidecar::open(&sc_path)
                .with_context(|| format!("open Qwen35 sidecar {}", sc_path.display()))?;
            (g, sc)
        };
        let devs = resolve_tp_devices(1, None)?;
        let dev0 = devs[0];
        let load_mtp = n_draft > 0 && draft_path.is_none();
        let plan = Qwen35Cuda::plan_cluster_tp2_params(&g, ctx_len, chunk, dev0)?;
        let opts = Q35ClusterOpts {
            load_mtp,
            bf16_mtp,
            kv_q8: plan.kv_q8,
            gdn_fp16: plan.gdn_fp16,
            n_prefix_slots: plan.n_prefix_slots,
            attn_split_k: plan.attn_split_k,
            cluster_total_vram: plan.cluster_total_vram,
            slot_stride_elems: plan.slot_stride_elems,
            syncs_per_step: plan.syncs_per_step,
        };
        let abs_model = resolve_cluster_path(model_path)?;
        let abs_draft = draft_path.map(resolve_cluster_path).transpose()?;
        let engine_kind = if is_hf_dir {
            ClusterEngineKind::Qwen35Hf
        } else {
            ClusterEngineKind::Qwen35Gguf
        };
        let hs = ClusterHandshake::new(
            engine_kind,
            abs_model.to_string_lossy(),
            abs_draft.as_ref().map(|p| p.to_string_lossy().into_owned()),
            None,
            ctx_len,
            plan.eff_chunk,
            if draft_path.is_some() { 0 } else { n_draft },
            serde_json::to_string(&opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let ctx0 = Context::primary(&dev0)?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
            &ctx0,
            0,
            plan.slot_stride_elems,
            plan.syncs_per_step,
            peer_ip_hint,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        let comm = Arc::new(comm);

        let overrides = crate::qwen35::Q35RankOverrides {
            kv_q8: Some(plan.kv_q8),
            gdn_fp16: Some(plan.gdn_fp16),
            n_prefix_slots: Some(plan.n_prefix_slots),
            attn_split_k: Some(plan.attn_split_k),
            cluster_total_vram: Some(plan.cluster_total_vram),
            cluster_free_after: None,
        };
        let r0_res = Qwen35Cuda::open_single_tp_rank(
            dev0,
            &g,
            &sc,
            ctx_len,
            plan.eff_chunk,
            load_mtp,
            1,
            comm.endpoints[0].clone(),
            None,
            overrides,
        );
        let r0 = match r0_res {
            Ok(r) => r,
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
        };

        let ready: Q35WorkerReady = match master.conn_mut().recv_frame::<ClusterAck>() {
            Ok((ClusterAck::Ok { payload_json }, _)) => {
                serde_json::from_str(&payload_json).context("decode Qwen35 worker ready payload")?
            }
            Ok((ClusterAck::Err { message }, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("cluster Rank 1 Qwen35 load failed: {message}");
            }
            Ok((other, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("unexpected cluster Rank 1 ready reply: {other:?}");
            }
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e).context("wait for cluster Rank 1 Qwen35 load");
            }
        };
        if r0.has_mtp != ready.has_mtp {
            mailbox.abort();
            comm.abort_rdma();
            master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            bail!(
                "cluster Qwen35 MTP mismatch between nodes: rank0 has_mtp={} vs rank1 has_mtp={} (sync sibling mtp-*.gguf or pass --no-draft)",
                r0.has_mtp,
                ready.has_mtp
            );
        }

        let dev_names = [r0.device_name(), ready.dev_name];
        let watch_stream = master.conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start(
            watch_stream,
            Arc::clone(&comm),
            Arc::clone(&mailbox),
            "q35-rank0",
        )?;
        let mut tp = Self {
            rank0: r0,
            peer: Q35Rank1Link::Remote {
                master: Mutex::new(master),
                mailbox,
                next_epoch: AtomicU64::new(1),
                peer_watch: Some(peer_watch),
            },
            active_tree_sync: Mutex::new(None),
            active_draft_sync: Mutex::new(None),
            comm,
            dev_names,
            n_draft: if draft_path.is_some() { 0 } else { n_draft },
        };
        if let Some(dp) = draft_path {
            tp.attach_dflash(dp, &g, &sc)?;
        }
        Ok(tp)
    }

    #[inline]
    fn is_rdma_aborted(&self) -> bool {
        self.comm.rdma_proxy().is_some_and(|p| p.is_aborted())
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let detail = self
            .comm
            .rdma_proxy()
            .and_then(|p| p.last_error())
            .unwrap_or_else(|| "RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(detail))
    }

    fn abort_remote_transport(&self) {
        if let Q35Rank1Link::Remote { master, mailbox, .. } = &self.peer {
            mailbox.abort();
            self.comm.abort_rdma();
            if let Ok(mut m) = master.lock() {
                m.conn_mut().shutdown_both();
            }
        }
    }

    fn next_gate(&self) -> (u64, Arc<TpTokenGate>) {
        match &self.peer {
            Q35Rank1Link::Local(_) => (0, Arc::new(TpTokenGate::new())),
            Q35Rank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn next_tree_sync(&self) -> (u64, Arc<crate::qwen35::TpQ35TreeSync>) {
        match &self.peer {
            Q35Rank1Link::Local(_) => (0, Arc::new(crate::qwen35::TpQ35TreeSync::new())),
            Q35Rank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(crate::qwen35::TpQ35TreeSync::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn next_draft_sync(&self) -> (u64, Arc<crate::qwen4::TpDraftSync>) {
        match &self.peer {
            Q35Rank1Link::Local(_) => (0, Arc::new(crate::qwen4::TpDraftSync::new())),
            Q35Rank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(crate::qwen4::TpDraftSync::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn send_rank1(&self, cmd: Q35Rank1Cmd) -> Result<()> {
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match &self.peer {
            Q35Rank1Link::Local(p) => {
                p.cmd_tx.send(cmd).context("Qwen35 TP rank 1 disconnected")
            }
            Q35Rank1Link::Remote { master, .. } => {
                let (wire, blob) = cmd.to_wire()?;
                let payload_json = serde_json::to_string(&wire)?;
                let mut m = master.lock().map_err(|_| anyhow::anyhow!("cluster master mutex poisoned"))?;
                m.conn_mut()
                    .send_frame(&ClusterCmd::Rpc { op: "q35".to_string(), payload_json }, &blob)
                    .map_err(|e| {
                        self.comm.abort_rdma();
                        e
                    })
            }
        }
    }

    fn recv_ack(&self) -> Result<Q35Rank1Ack> {
        match &self.peer {
            Q35Rank1Link::Local(p) => p.ack_rx.recv().context("Qwen35 TP rank 1 disconnected"),
            Q35Rank1Link::Remote { master, .. } => {
                let mut m = master.lock().map_err(|_| anyhow::anyhow!("cluster master mutex poisoned"))?;
                let (ack, blob): (ClusterAck, Vec<u8>) = match m.conn_mut().recv_frame::<ClusterAck>() {
                    Ok(v) => v,
                    Err(e) => {
                        self.comm.abort_rdma();
                        if self.is_rdma_aborted() {
                            return Err(self.rdma_lost_err());
                        }
                        return Err(e);
                    }
                };
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let w: Q35WireAck = serde_json::from_str(&payload_json)?;
                        Ok(match w {
                            Q35WireAck::Ok => Q35Rank1Ack::Ok,
                            Q35WireAck::Vram(v) => Q35Rank1Ack::Vram(v),
                            Q35WireAck::Logits { count } => {
                                Q35Rank1Ack::Logits(le_bytes_to_f32_vec(&blob, count)?)
                            }
                        })
                    }
                    ClusterAck::Err { message } => Ok(Q35Rank1Ack::Err(message)),
                    other => bail!("unexpected cluster Qwen35 ack: {other:?}"),
                }
            }
        }
    }

    fn wait_ok(&self) -> Result<()> {
        let ack = self.recv_ack()?;
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match ack {
            Q35Rank1Ack::Ok => Ok(()),
            Q35Rank1Ack::Logits(_) | Q35Rank1Ack::LogitsBatch(_) => {
                bail!("unexpected Qwen35 TP rank 1 ack (expected ok)")
            }
            Q35Rank1Ack::Vram(_) => bail!("unexpected Qwen35 TP rank 1 ack (expected ok)"),
            Q35Rank1Ack::Err(e) => bail!("Qwen35 TP rank 1 error: {e}"),
        }
    }

    fn wait_vram(&self) -> Result<usize> {
        let ack = self.recv_ack()?;
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match ack {
            Q35Rank1Ack::Vram(v) => Ok(v),
            Q35Rank1Ack::Err(e) => bail!("Qwen35 TP rank 1 error: {e}"),
            _ => bail!("unexpected Qwen35 TP rank 1 ack (expected vram)"),
        }
    }

    pub fn attach_dflash(&mut self, draft_path: &Path, g: &gguf::Gguf, sc: &sidecar::Sidecar) -> Result<()> {
        self.rank0.attach_dflash(draft_path, g, sc)?;
        let max_b = self.rank0.dflash_max_b();
        self.send_rank1(Q35Rank1Cmd::AttachDFlashWorker { max_b })?;
        self.wait_ok()
    }

    fn is_remote_tp(&self) -> bool {
        self.comm.rdma_proxy().is_some()
    }

    fn wait_logits_batch(&self) -> Result<Vec<Vec<f32>>> {
        let ack = self.recv_ack()?;
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match ack {
            Q35Rank1Ack::LogitsBatch(v) => Ok(v),
            Q35Rank1Ack::Err(e) => bail!("Qwen35 TP rank 1 error: {e}"),
            _ => bail!("unexpected Qwen35 TP rank 1 ack (expected logits batch)"),
        }
    }

    fn wait_logits(&self) -> Result<Vec<f32>> {
        let ack = self.recv_ack()?;
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match ack {
            Q35Rank1Ack::Logits(v) => Ok(v),
            Q35Rank1Ack::Err(e) => bail!("Qwen35 TP rank 1 error: {e}"),
            _ => bail!("unexpected Qwen35 TP rank 1 ack (expected logits)"),
        }
    }

    fn read_full_logits(&self) -> Result<Vec<f32>> {
        self.send_rank1(Q35Rank1Cmd::ReadLocalLogits)?;
        let r0 = self.rank0.read_local_logits();
        let r1 = self.wait_logits();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        let l1 = r1?;
        let mut l0 = r0?;
        l0.extend_from_slice(&l1);
        Ok(l0)
    }

    /// Synchronously tears down a remote cluster worker (up to 5 s) and aborts RDMA proxy/mailbox.
    pub fn shutdown_cluster(&mut self) {
        if let Ok(mut g) = self.active_tree_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        if let Q35Rank1Link::Remote { master, mailbox, peer_watch, .. } = &mut self.peer {
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            self.comm.abort_rdma();
        }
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
        self.send_rank1(Q35Rank1Cmd::Prefill { ids: prompt.to_vec(), with_mtp: false })?;
        let r0 = self.rank0.prefill(prompt, false);
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        let _ = r0?;
        let mut logits0 = self.read_full_logits()?;
        let mut pp = model::sample::PresencePenalty::new(cfg.presence_penalty, logits0.len());
        let mut next_tok = sample_host_logits_with_presence(&mut logits0, cfg, &mut rng, &pp);
        pp.record(next_tok);
        self.send_rank1(Q35Rank1Cmd::SavePrefixCkpt)?;
        let _ = self.rank0.save_generation_prefix();
        let _ = self.wait_ok();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.rank0.pos();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.rank0.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            self.send_rank1(Q35Rank1Cmd::StepLogits { tok: next_tok, pos })?;
            let r0 = self.rank0.step_logits(next_tok, pos);
            let r1 = self.wait_logits();
            if self.is_rdma_aborted() {
                return Err(self.rdma_lost_err());
            }
            let l1 = r1?;
            let (_, mut l0) = r0?;
            l0.extend_from_slice(&l1);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            next_tok = sample_host_logits_with_presence(&mut l0, cfg, &mut rng, &pp);
            pp.record(next_tok);
            pos += 1;
        }
        self.send_rank1(Q35Rank1Cmd::SavePrefixCkpt)?;
        let _ = self.rank0.save_generation_prefix();
        let _ = self.wait_ok();
        Ok(stats)
    }
}

impl Drop for Tp2Qwen35 {
    fn drop(&mut self) {
        if let Ok(mut g) = self.active_tree_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(s) = g.take() {
                s.abort();
            }
        }
        match &mut self.peer {
            Q35Rank1Link::Local(p) => {
                // See `Tp2Qwen4::drop`: a rank 1 trapped in a coupled `tp_comm.cu` kernel requires a process
                // restart; bound the `join()` wait so `Drop` cannot block forever on a wedged worker.
                let _ = p.cmd_tx.send(Q35Rank1Cmd::Shutdown);
                if p.worker_done.recv_timeout(std::time::Duration::from_secs(2)).is_ok() {
                    if let Some(h) = p.worker.take() {
                        let _ = h.join();
                    }
                } else {
                    p.worker.take();
                }
            }
            Q35Rank1Link::Remote { master, mailbox, peer_watch, .. } => {
                if let Some(mut w) = peer_watch.take() {
                    w.stop_and_join();
                }
                if let Ok(mut m) = master.lock() {
                    m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                }
                mailbox.abort();
                self.comm.abort_rdma();
            }
        }
    }
}

enum Q4PpCmd {
    Reset,
    Prefill { ids: Vec<u32>, with_mtp: bool },
    PrefillSampled { ids: Vec<u32>, with_mtp: bool, cfg: CudaSampleCfg, seed: u64 },
    StepM1 { tok: u32, pos: usize },
    StepM1Sampled { tok: u32, pos: usize, cfg: CudaSampleCfg, seed: u64 },
    StepBatch { toks: Vec<u32>, pos: usize },
    StepBatchSampled { toks: Vec<u32>, pos: usize, cfg: CudaSampleCfg, seed: u64 },
    StepLogits { tok: u32, pos: usize },
    EvalLogits { ids: Vec<u32> },
    PrimePrefix { prefix: Vec<u32>, ephemeral: bool },
    SetPromptHints { hints: prefix_cache::PromptHints },
    RestorePrefixOrReset { prompt: Vec<u32>, need_mtp: bool },
    SavePrefixCkpt { with_mtp: bool, kind: prefix_cache::AnchorKind },
    ReadLocalLogits,
    CommitNonLast { toks: Vec<u32>, pos: usize },
    MtpDraftInitial { next_tok: u32, pos: usize, k_draft: usize },
    MtpPostCommitAndDraft { kept_toks: Vec<u32>, bonus: u32, pos_prev: usize, mtp_kv_has_block0: bool, k_run: usize },
    StageMtpPrevH { res_slot: usize },
    MtpTailSync { tok: u32, pos: usize },
    EvalLogitsMm { segs: Vec<OwnedSegment> },
    PrefillMm { segs: Vec<OwnedSegment> },
    VramUsed,
    Shutdown,
}

enum Q4PpAck {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    Err(String),
}

struct PpWorker {
    stage: usize,
    tp_rank: usize,
    tx: mpsc::SyncSender<Q4PpCmd>,
    rx: mpsc::Receiver<Q4PpAck>,
    handle: Option<JoinHandle<()>>,
}

/// Multi-GPU hybrid Pipeline-Parallel × Tensor-Parallel (`PP=2..=8 × TP=1..=2`, e.g. `PP=4 × TP=2` on 8× RTX 3090)
/// coordinator for Qwen4 / Qwen3.8-Flash-Next.
/// Caller thread owns the last stage's TP rank 0 (`lead`, which holds the LM head & MTP);
/// all other `PP * TP - 1` GPUs run on dedicated lock-free worker threads!
pub struct PpTpQwen4 {
    lead: Qwen4Cuda,
    workers: Vec<PpWorker>,
    pp_stages: usize,
    tp_size: usize,
    dev_names: Vec<String>,
    ple_label: &'static str,
    n_draft: usize,
    host_kv_bytes: usize,
    _tp_comms: Vec<Arc<Tp2Comm>>,
    _pp_links: Vec<PpLink>,
    _pp_ple: Option<PpPleComm>,
}

impl PpTpQwen4 {
    fn spawn(mut bundle: Qwen4PpBundle, n_draft: usize) -> Self {
        let pp_stages = bundle.pp_stages;
        let tp_size = bundle.tp_size;
        let mut dev_names = Vec::with_capacity(pp_stages * tp_size);
        let mut ple_label = "None";
        let mut host_kv_bytes = 0usize;
        let expected_chunk = bundle.stages[0][0].chunk;
        for s in 0..pp_stages {
            for r in 0..tp_size {
                assert_eq!(
                    bundle.stages[s][r].chunk, expected_chunk,
                    "PP stage {s} tp {r} chunk {} != stage 0 chunk {expected_chunk}",
                    bundle.stages[s][r].chunk
                );
                dev_names.push(bundle.stages[s][r].device_name());
                host_kv_bytes = host_kv_bytes.saturating_add(bundle.stages[s][r].host_kv_bytes());
                let lbl = bundle.stages[s][r].ple_mode_label();
                if ple_label == "None" && lbl != "None" {
                    ple_label = lbl;
                }
            }
        }
        let mut lead_opt: Option<Qwen4Cuda> = None;
        let mut workers = Vec::with_capacity(pp_stages * tp_size - 1);
        for (s, stage_vec) in bundle.stages.drain(..).enumerate() {
            for (r, mut runner) in stage_vec.into_iter().enumerate() {
                if s + 1 == pp_stages && r == 0 {
                    lead_opt = Some(runner);
                    continue;
                }
                let (tx, cmd_rx) = mpsc::sync_channel::<Q4PpCmd>(2);
                let (ack_tx, rx) = mpsc::sync_channel::<Q4PpAck>(2);
                let handle = std::thread::Builder::new()
                    .name(format!("lunatic-q4-pp{s}-tp{r}"))
                    .spawn(move || {
                        while let Ok(cmd) = cmd_rx.recv() {
                            let res: Result<Q4PpAck> = match cmd {
                                Q4PpCmd::Shutdown => break,
                                Q4PpCmd::Reset => runner.reset().map(|()| Q4PpAck::Ok),
                                Q4PpCmd::Prefill { ids, with_mtp } => {
                                    runner.prefill(&ids, with_mtp).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::PrefillSampled { ids, with_mtp, cfg, seed } => {
                                    runner.prefill_sampled_with_mtp(&ids, with_mtp, &cfg, seed).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::StepM1 { tok, pos } => {
                                    runner.step_m1(tok, pos).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::StepM1Sampled { tok, pos, cfg, seed } => {
                                    runner.step_m1_sampled(tok, pos, &cfg, seed).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::StepBatch { toks, pos } => {
                                    runner.step_batch(&toks, pos).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::StepBatchSampled { toks, pos, cfg, seed } => {
                                    runner.step_batch_sampled(&toks, pos, &cfg, seed).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::StepLogits { tok, pos } => {
                                    runner.step_logits(tok, pos).map(|(_, l)| Q4PpAck::Logits(l))
                                }
                                Q4PpCmd::EvalLogits { ids } => {
                                    runner.eval_local_logits(&ids).map(|(l, _)| Q4PpAck::Logits(l))
                                }
                                Q4PpCmd::EvalLogitsMm { segs } => {
                                    let views = borrow_segments(&segs);
                                    runner.eval_local_logits_mm(&views).map(|(l, _)| Q4PpAck::Logits(l))
                                }
                                Q4PpCmd::PrefillMm { segs } => {
                                    let views = borrow_segments(&segs);
                                    runner.prefill_mm(&views).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::PrimePrefix { prefix, ephemeral } => {
                                    let res = if ephemeral {
                                        runner.prime_prefix_ephemeral(&prefix)
                                    } else {
                                        runner.prime_prefix(&prefix)
                                    };
                                    res.map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::SetPromptHints { hints } => {
                                    runner.set_prompt_hints(hints);
                                    Ok(Q4PpAck::Ok)
                                }
                                Q4PpCmd::RestorePrefixOrReset { prompt, need_mtp } => {
                                    runner.restore_prefix_or_reset(&prompt, need_mtp).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::SavePrefixCkpt { with_mtp, kind } => {
                                    runner.save_prefix_ckpt_kind(with_mtp, kind, true).map(|()| Q4PpAck::Ok)
                                }
                                Q4PpCmd::ReadLocalLogits => {
                                    runner.read_local_logits().map(Q4PpAck::Logits)
                                }
                                Q4PpCmd::CommitNonLast { toks, pos } => {
                                    runner.pp_commit_non_last(&toks, pos).map(|()| Q4PpAck::Ok)
                                }
                                Q4PpCmd::MtpDraftInitial { next_tok, pos, k_draft } => {
                                    runner.pp_draft_initial(next_tok, pos, k_draft).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::MtpPostCommitAndDraft { kept_toks, bonus, pos_prev, mtp_kv_has_block0, k_run } => {
                                    runner.pp_post_commit_and_draft(&kept_toks, bonus, pos_prev, mtp_kv_has_block0, k_run).map(|_| Q4PpAck::Ok)
                                }
                                Q4PpCmd::StageMtpPrevH { res_slot } => {
                                    runner.stage_mtp_prev_h(res_slot).map(|()| Q4PpAck::Ok)
                                }
                                Q4PpCmd::MtpTailSync { tok, pos } => {
                                    runner.sync_mtp_tail_token(tok, pos).map(|()| Q4PpAck::Ok)
                                }
                                Q4PpCmd::VramUsed => Ok(Q4PpAck::Vram(runner.vram_used_bytes())),
                            };
                            let msg = match res {
                                Ok(a) => a,
                                Err(e) => Q4PpAck::Err(format!("{e:#}")),
                            };
                            if ack_tx.send(msg).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("spawn Qwen4 PP worker thread");
                workers.push(PpWorker { stage: s, tp_rank: r, tx, rx, handle: Some(handle) });
            }
        }
        Self {
            lead: lead_opt.expect("last stage rank 0 present"),
            workers,
            pp_stages,
            tp_size,
            dev_names,
            ple_label,
            n_draft,
            host_kv_bytes,
            _tp_comms: bundle.tp_comms,
            _pp_links: bundle.pp_links,
            _pp_ple: bundle.pp_ple_comm,
        }
    }

    fn send_all(&self, mut mk: impl FnMut(usize, usize) -> Q4PpCmd) -> Result<()> {
        for w in &self.workers {
            w.tx.send(mk(w.stage, w.tp_rank)).context("send to Qwen4 PP worker")?;
        }
        Ok(())
    }

    fn wait_all_ok(&self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for w in &self.workers {
            match w.rx.recv() {
                Ok(Q4PpAck::Ok | Q4PpAck::Vram(_) | Q4PpAck::Logits(_)) => {}
                Ok(Q4PpAck::Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("Qwen4 PP stage {} tp {} error: {e}", w.stage, w.tp_rank));
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("Qwen4 PP stage {} tp {} disconnected", w.stage, w.tp_rank));
                    }
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    fn last_stage_peer(&self) -> Option<&PpWorker> {
        self.workers.iter().find(|w| w.stage + 1 == self.pp_stages && w.tp_rank == 1)
    }

    fn wait_all_and_peer_logits(&self) -> Result<Vec<f32>> {
        let mut peer_logits = Vec::new();
        let mut first_err: Option<anyhow::Error> = None;
        for w in &self.workers {
            match w.rx.recv() {
                Ok(Q4PpAck::Logits(v)) => {
                    if w.stage + 1 == self.pp_stages && w.tp_rank == 1 {
                        peer_logits = v;
                    }
                }
                Ok(Q4PpAck::Ok | Q4PpAck::Vram(_)) => {}
                Ok(Q4PpAck::Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("Qwen4 PP stage {} tp {} error: {e}", w.stage, w.tp_rank));
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("Qwen4 PP stage {} tp {} disconnected", w.stage, w.tp_rank));
                    }
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(peer_logits)
    }

    fn read_full_logits(&self) -> Result<Vec<f32>> {
        self.send_all(|_, _| Q4PpCmd::ReadLocalLogits)?;
        let r0 = self.lead.read_local_logits();
        let l1 = self.wait_all_and_peer_logits();
        let mut l0 = r0?;
        l0.extend_from_slice(&l1?);
        Ok(l0)
    }

    fn save_prefix_ckpt_all(&mut self, with_mtp: bool, kind: prefix_cache::AnchorKind) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        if let Err(e) = self.send_all(|s, _| Q4PpCmd::SavePrefixCkpt {
            with_mtp: with_mtp && s + 1 == self.pp_stages,
            kind,
        }) {
            first_err = Some(e);
        }
        if let Err(e) = self.lead.save_prefix_ckpt_kind(with_mtp, kind, true) {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
        // Drain every worker ack even after a send failure, so a stale ack cannot satisfy the next wait.
        if let Err(e) = self.wait_all_ok() {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn generate_plain(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
        let gpu_sample = !greedy && sample.is_some_and(|(sc, _)| Qwen4Cuda::can_gpu_sample(sc));
        let mut pp = model::sample::PresencePenalty::new(
            sample.map_or(0.0, |(sc, _)| sc.presence_penalty),
            self.lead.full_cfg.vocab_size as usize,
        );
        let mut rng = sample.map(|(_, s)| s).unwrap_or(0);
        let next_seed = |r: &mut u64| -> u64 {
            *r = r.wrapping_add(0x9E37_79B9_7F4A_7C15);
            *r
        };

        let t0 = std::time::Instant::now();
        let mut next_tok = if greedy {
            self.send_all(|_, _| Q4PpCmd::Prefill { ids: prompt.to_vec(), with_mtp: false })?;
            let r0 = self.lead.prefill(prompt, false);
            self.wait_all_ok()?;
            r0?
        } else if gpu_sample {
            let cfg = *sample.unwrap().0;
            let s0 = next_seed(&mut rng);
            self.send_all(|_, _| Q4PpCmd::PrefillSampled { ids: prompt.to_vec(), with_mtp: false, cfg, seed: s0 })?;
            let r0 = self.lead.prefill_sampled_with_mtp(prompt, false, &cfg, s0);
            self.wait_all_ok()?;
            r0?
        } else {
            let cfg = sample.unwrap().0;
            self.send_all(|_, _| Q4PpCmd::Prefill { ids: prompt.to_vec(), with_mtp: false })?;
            let r0 = self.lead.prefill(prompt, false);
            self.wait_all_ok()?;
            let _ = r0?;
            let mut logits = self.read_full_logits()?;
            sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
        };
        pp.record(next_tok);
        let prompt_end_len = self.lead.pos();
        self.save_prefix_ckpt_all(false, prefix_cache::AnchorKind::PromptEnd)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.lead.pos();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.lead.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            next_tok = if greedy {
                self.send_all(|_, _| Q4PpCmd::StepM1 { tok: next_tok, pos })?;
                let r0 = self.lead.step_m1(next_tok, pos);
                self.wait_all_ok()?;
                r0?
            } else if gpu_sample {
                let cfg = *sample.unwrap().0;
                let si = next_seed(&mut rng);
                self.send_all(|_, _| Q4PpCmd::StepM1Sampled { tok: next_tok, pos, cfg, seed: si })?;
                let r0 = self.lead.step_m1_sampled(next_tok, pos, &cfg, si);
                self.wait_all_ok()?;
                r0?
            } else {
                let cfg = sample.unwrap().0;
                self.send_all(|_, _| Q4PpCmd::StepLogits { tok: next_tok, pos })?;
                let r0 = self.lead.step_logits(next_tok, pos);
                let l1 = self.wait_all_and_peer_logits();
                let (_, mut l0) = r0?;
                l0.extend_from_slice(&l1?);
                sample_host_logits_with_presence(&mut l0, cfg, &mut rng, &pp)
            };
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
        }
        if self.lead.pos() > prompt_end_len {
            self.save_prefix_ckpt_all(false, prefix_cache::AnchorKind::GenEnd)?;
        }
        Ok(stats)
    }

    fn generate_mtp(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
        let mut rng = sample.map(|(_, s)| s).unwrap_or(0);
        let next_seed = |r: &mut u64| -> u64 {
            *r = r.wrapping_add(0x9E37_79B9_7F4A_7C15);
            *r
        };
        let tp_mtp = self.lead.mtp_is_tp_sharded();
        let k_base = self.n_draft.clamp(1, 3);
        let allow_k3 = self.lead.can_m4()
            && std::env::var("LUNATIC_ADAPTIVE_K3").ok().as_deref() != Some("0");
        let adaptive_k = k_base >= 2
            && std::env::var("LUNATIC_ADAPTIVE_K").ok().as_deref() != Some("0");
        let m_max = if allow_k3 { 4 } else { (k_base + 1).min(4) };
        let mut cur_k = k_base;
        let mut ema_acc: f32 = 0.78;
        let mut last_was_suffix = false;
        let mut suffix_cooldown: usize = 0;

        let t0 = std::time::Instant::now();
        let mut next_tok = if greedy {
            self.send_all(|s, _| Q4PpCmd::Prefill {
                ids: prompt.to_vec(),
                with_mtp: s + 1 == self.pp_stages,
            })?;
            let r0 = self.lead.prefill(prompt, true);
            self.wait_all_ok()?;
            r0?
        } else {
            let cfg = *sample.unwrap().0;
            let s0 = next_seed(&mut rng);
            self.send_all(|s, _| Q4PpCmd::PrefillSampled {
                ids: prompt.to_vec(),
                with_mtp: s + 1 == self.pp_stages,
                cfg,
                seed: s0,
            })?;
            let r0 = self.lead.prefill_sampled_with_mtp(prompt, true, &cfg, s0);
            self.wait_all_ok()?;
            r0?
        };
        let prompt_end_len = self.lead.pos();
        self.save_prefix_ckpt_all(true, prefix_cache::AnchorKind::PromptEnd)?;
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.lead.pos();
        if emitted >= max_new || pos >= self.lead.ctx_cap {
            return Ok(stats);
        }

        // Initial MTP draft on Stage PP-1 when a full spec batch still fits in `ctx_cap`
        let mut pending_drafts = if pos + m_max <= self.lead.ctx_cap {
            let td0 = std::time::Instant::now();
            if tp_mtp {
                if let Some(peer) = self.last_stage_peer() {
                    peer.tx.send(Q4PpCmd::MtpDraftInitial { next_tok, pos, k_draft: k_base })?;
                }
            }
            let r0 = self.lead.pp_draft_initial(next_tok, pos, k_base);
            let r1: Result<()> = if tp_mtp {
                if let Some(peer) = self.last_stage_peer() {
                    match peer.rx.recv() {
                        Ok(Q4PpAck::Err(e)) => Err(anyhow::anyhow!("Qwen4 PP MTP peer error: {e}")),
                        Ok(_) => Ok(()),
                        Err(e) => Err(anyhow::anyhow!("Qwen4 PP MTP peer disconnected: {e}")),
                    }
                } else {
                    Ok(())
                }
            } else {
                Ok(())
            };
            let d = r0?;
            r1?;
            stats.draft_secs += td0.elapsed().as_secs_f64();
            d
        } else {
            Vec::new()
        };
        let mut mtp_kv_has_block0 = true;
        let mut stopped = false;
        let mut last_kept = 0usize;

        while !stopped && emitted < max_new && pos + m_max <= self.lead.ctx_cap {
            let mut block = Vec::with_capacity(1 + pending_drafts.len());
            block.push(next_tok);
            block.extend_from_slice(&pending_drafts);
            let n_drafted = pending_drafts.len();
            stats.drafted += n_drafted;

            let tv = std::time::Instant::now();
            let (n_acc, out_toks) = if greedy {
                self.send_all(|_, _| Q4PpCmd::StepBatch { toks: block.clone(), pos })?;
                let r0 = self.lead.step_batch(&block, pos);
                let r1 = self.wait_all_ok();
                let preds = r0?;
                r1?;
                let mut acc = 0usize;
                let mut toks = Vec::with_capacity(n_drafted + 1);
                for j in 0..n_drafted {
                    if preds[j] == block[j + 1] {
                        toks.push(preds[j]);
                        acc += 1;
                    } else {
                        toks.push(preds[j]);
                        break;
                    }
                }
                if acc == n_drafted {
                    toks.push(preds[n_drafted]);
                }
                (acc, toks)
            } else {
                let cfg = *sample.unwrap().0;
                let sr = next_seed(&mut rng);
                self.send_all(|_, _| Q4PpCmd::StepBatchSampled { toks: block.clone(), pos, cfg, seed: sr })?;
                let r0 = self.lead.step_batch_sampled(&block, pos, &cfg, sr);
                let r1 = self.wait_all_ok();
                let res = r0?;
                r1?;
                res
            };
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.accepted += n_acc;
            let n_kept = n_acc + 1;
            last_kept = n_kept;
            let pos_prev = pos;
            pos += n_kept;

            for &dt in &out_toks[..n_acc] {
                if emitted >= max_new || !sink(dt) {
                    stopped = true;
                    break;
                }
                emitted += 1;
            }
            let bonus = out_toks[n_acc];
            if !stopped && emitted < max_new {
                if !sink(bonus) {
                    stopped = true;
                } else {
                    emitted += 1;
                    next_tok = bonus;
                }
            }

            if last_was_suffix && n_acc == 0 {
                suffix_cooldown = 2;
            } else {
                suffix_cooldown = suffix_cooldown.saturating_sub(1);
            }
            if adaptive_k && !(last_was_suffix && n_acc == 0) {
                let d0 = if n_acc >= 1 { 1.0f32 } else { 0.0f32 };
                ema_acc = 0.875 * ema_acc + 0.125 * d0;
                if n_drafted >= 2 && n_acc >= 1 {
                    let d1 = if n_acc >= 2 { 1.0f32 } else { 0.0f32 };
                    ema_acc = 0.875 * ema_acc + 0.125 * d1;
                }
                if n_drafted >= 3 && n_acc >= 2 {
                    let d2 = if n_acc >= 3 { 1.0f32 } else { 0.0f32 };
                    ema_acc = 0.875 * ema_acc + 0.125 * d2;
                }
                // On 48-layer multi-stage PP models, 1 extra MTP draft costs ~0.4 ms (~2-3% of verify),
                // so upgrading to k=3 (M=4) wins whenever per-token acceptance >= 0.70!
                cur_k = if allow_k3 {
                    match cur_k {
                        1 => if ema_acc >= 0.62 { 2 } else { 1 },
                        2 => if ema_acc >= 0.70 { 3 } else if ema_acc <= 0.48 { 1 } else { 2 },
                        _ => if ema_acc <= 0.60 { 2 } else { 3 },
                    }
                } else if cur_k <= 1 {
                    if ema_acc >= 0.62 { 2 } else { 1 }
                } else if ema_acc <= 0.48 {
                    1
                } else {
                    2
                };
            }

            let will_continue = !stopped && emitted < max_new && pos + m_max <= self.lead.ctx_cap;
            let suffix_max_k = if allow_k3 { 3 } else { k_base };
            let suffix_cont = if will_continue && greedy && suffix_cooldown == 0 {
                self.lead.pp_suffix_match(bonus, suffix_max_k)
            } else {
                Vec::new()
            };
            let suffix_hit = suffix_cont.len() >= 2;
            let next_k = cur_k.min(max_new.saturating_sub(emitted).max(1));
            let k_run = if !will_continue || suffix_hit { 0 } else { next_k };

            // Overlap CommitNonLast on Stages 0..PP-2 with fused post-verify MTP refresh + next draft on Stage PP-1!
            let tdp = std::time::Instant::now();
            let kept = block[..n_kept].to_vec();
            for w in &self.workers {
                if w.stage + 1 < self.pp_stages {
                    w.tx.send(Q4PpCmd::CommitNonLast { toks: kept.clone(), pos: pos_prev })?;
                } else if tp_mtp {
                    w.tx.send(Q4PpCmd::MtpPostCommitAndDraft {
                        kept_toks: kept.clone(),
                        bonus,
                        pos_prev,
                        mtp_kv_has_block0,
                        k_run,
                    })?;
                } else {
                    w.tx.send(Q4PpCmd::CommitNonLast { toks: kept.clone(), pos: pos_prev })?;
                }
            }
            let r0 = self.lead.pp_post_commit_and_draft(&kept, bonus, pos_prev, mtp_kv_has_block0, k_run);
            let r1 = self.wait_all_ok();
            let mtp_drafts = r0?;
            r1?;
            stats.draft_secs += tdp.elapsed().as_secs_f64();

            if suffix_hit {
                pending_drafts = suffix_cont;
                mtp_kv_has_block0 = false;
                last_was_suffix = true;
            } else {
                pending_drafts = mtp_drafts;
                mtp_kv_has_block0 = true;
                last_was_suffix = false;
            }
        }

        // Tail M=1 decode if close to ctx_cap: the spec loop only refreshes MTP KV for the tokens
        // of a verified block, so keep the MTP KV and aux shadow in step here too — otherwise
        // `mtp_kv_len` ends short of `tok_hist.len()` and the GenEnd anchor drops `has_aux`.
        if last_kept > 0 {
            // `run_mtp_step` pairs slot `pos` with `h[pos-1]` from `d_mtp_h_in`; a post-verify
            // draft chain of >= 2 tokens leaves the MTP's own hidden there, so re-stage the
            // trunk residual row of the last kept token on both TP ranks of the last PP stage.
            if tp_mtp {
                if let Some(peer) = self.last_stage_peer() {
                    peer.tx.send(Q4PpCmd::StageMtpPrevH { res_slot: last_kept - 1 })?;
                }
            }
            let r0 = self.lead.stage_mtp_prev_h(last_kept - 1);
            let r1: Result<()> = if tp_mtp {
                if let Some(peer) = self.last_stage_peer() {
                    match peer.rx.recv() {
                        Ok(Q4PpAck::Err(e)) => Err(anyhow::anyhow!("Qwen4 PP MTP peer error: {e}")),
                        Ok(_) => Ok(()),
                        Err(e) => Err(anyhow::anyhow!("Qwen4 PP MTP peer disconnected: {e}")),
                    }
                } else {
                    Ok(())
                }
            } else {
                Ok(())
            };
            r0?;
            r1?;
        }
        while !stopped && emitted < max_new && pos < self.lead.ctx_cap {
            let tv = std::time::Instant::now();
            let pred = if greedy {
                self.send_all(|_, _| Q4PpCmd::StepM1 { tok: next_tok, pos })?;
                let r0 = self.lead.step_m1(next_tok, pos);
                self.wait_all_ok()?;
                r0?
            } else {
                let cfg = *sample.unwrap().0;
                let si = next_seed(&mut rng);
                self.send_all(|_, _| Q4PpCmd::StepM1Sampled { tok: next_tok, pos, cfg, seed: si })?;
                let r0 = self.lead.step_m1_sampled(next_tok, pos, &cfg, si);
                self.wait_all_ok()?;
                r0?
            };
            if tp_mtp {
                if let Some(peer) = self.last_stage_peer() {
                    peer.tx.send(Q4PpCmd::MtpTailSync { tok: next_tok, pos })?;
                }
            }
            let r0 = self.lead.sync_mtp_tail_token(next_tok, pos);
            let r1: Result<()> = if tp_mtp {
                if let Some(peer) = self.last_stage_peer() {
                    match peer.rx.recv() {
                        Ok(Q4PpAck::Err(e)) => Err(anyhow::anyhow!("Qwen4 PP MTP peer error: {e}")),
                        Ok(_) => Ok(()),
                        Err(e) => Err(anyhow::anyhow!("Qwen4 PP MTP peer disconnected: {e}")),
                    }
                } else {
                    Ok(())
                }
            } else {
                Ok(())
            };
            r0?;
            r1?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            if !sink(pred) {
                break;
            }
            emitted += 1;
            next_tok = pred;
        }
        if self.lead.pos() > prompt_end_len {
            self.save_prefix_ckpt_all(true, prefix_cache::AnchorKind::GenEnd)?;
        }
        Ok(stats)
    }
}

impl Drop for PpTpQwen4 {
    fn drop(&mut self) {
        for w in &self.workers {
            let _ = w.tx.send(Q4PpCmd::Shutdown);
        }
        for w in &mut self.workers {
            if let Some(h) = w.handle.take() {
                let _ = h.join();
            }
        }
    }
}

fn pp_size_from_env() -> usize {
    std::env::var("LUNATIC_PP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&p| (1..=8).contains(&p))
        .unwrap_or(1)
}

pub enum CudaEngine {
    InklingTp1(InklingCuda),
    InklingTpN(Box<TpNInkling>),
    Qwen4Tp1 { runner: Box<Qwen4Cuda>, n_draft: usize },
    Qwen4Tp2(Box<Tp2Qwen4>),
    Qwen4Pp(Box<PpTpQwen4>),
    FlintTp1(Box<FlintCuda>),
    FlintTp2(Box<Tp2Flint>),
    Glimmer(Box<GlimmerCuda>),
    GlimmerTp1(Box<GlimmerQ4kCuda>),
    GlimmerTpN(Box<TpNGlimmer>),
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
        let devs: Vec<Device> = if pp_size_from_env() > 1 {
            resolve_pp_tp_devices(pp_size_from_env(), tp_size, devices_spec)?
                .into_iter()
                .flatten()
                .collect()
        } else {
            resolve_tp_devices(tp_size, devices_spec)?
        };
        if model_path.is_dir() {
            if crate::glimmer_hf::is_glimmer_hf_dir(model_path) {
                let bf16 = !opts.fp8_dense_in || std::env::var("LUNATIC_HF_BF16").ok().as_deref() == Some("1");
                let n_draft = if opts.load_mtp { 15 } else { 0 };
                return Self::open_glimmer_hf(
                    model_path,
                    draft_path,
                    ctx_len,
                    chunk,
                    !opts.kv_fp8,
                    bf16,
                    n_draft,
                    tp_size,
                    devices_spec,
                );
            }
            if crate::qwen35_hf::is_qwen35_hf_dir(model_path) {
                let n_draft = if opts.load_mtp { 1 } else { 0 };
                let vram0 = devs.iter().filter_map(|d| d.total_mem().ok()).min().unwrap_or(0);
                let def_ch = crate::runtime::default_prefill_chunk(tp_size, vram0);
                let eff_chunk = chunk.min(def_ch).max(16);
                let bf16_mtp = std::env::var("LUNATIC_HF_BF16").ok().as_deref() == Some("1");
                return Self::open_qwen35_hf(
                    model_path,
                    ctx_len,
                    eff_chunk,
                    n_draft,
                    tp_size,
                    bf16_mtp,
                    devices_spec,
                );
            }
            if pp_size_from_env() > 1 {
                bail!("Inkling does not support pipeline parallelism (unset LUNATIC_PP)");
            }
            if tp_size == 1 {
                let d0 = devs[0];
                return Ok(Self::InklingTp1(InklingCuda::open_on_device_with_slots(
                    model_path, draft_path, d0, ctx_len, chunk, opts, n_slots,
                )?));
            }
            if opts.load_mtp && draft_path.is_some() {
                bail!("Inkling DFlash2 requires a single GPU");
            }
            if !matches!(tp_size, 2 | 4) {
                bail!("Inkling supports --tp 1, --tp 2, or --tp 4 (got --tp {tp_size})");
            }
            let (mut runners, comm) = InklingCuda::open_hf_tpn(model_path, &devs, ctx_len, chunk, opts, n_slots)?;
            let r0 = runners.remove(0);
            return Ok(Self::InklingTpN(Box::new(TpNInkling::spawn(r0, runners, comm))));
        }

        // GGUF + `.qsc` checkpoint path
        let g = gguf::Gguf::open(model_path)?;
        let arch = g.meta.get_str("general.architecture").unwrap_or("");
        let sc_path = model_path.with_extension("qsc");
        if arch == "muse-glimmer" {
            let sc = match sidecar::Sidecar::open(&sc_path) {
                Ok(s) if !s.needs_rebuild(&g) && s.header().align >= 4096 => s,
                _ => {
                    sidecar::build(&g, &sc_path, 4096)?;
                    sidecar::Sidecar::open(&sc_path)?
                }
            };
            drop(sc);
            let draft = if opts.load_mtp {
                crate::glimmer_q4k::discover_glimmer_dflash(model_path, draft_path)
            } else {
                draft_path.map(|p| p.to_path_buf())
            };
            let eff_chunk = chunk.clamp(16, 1024);
            if tp_size == 1 {
                let g_arc = std::sync::Arc::new(g);
                let sc2 = sidecar::Sidecar::open(&sc_path)?;
                let eng = GlimmerQ4kCuda::open(devs[0], g_arc, &sc2, ctx_len, eff_chunk, draft.as_deref())?;
                return Ok(Self::GlimmerTp1(Box::new(eng)));
            }
            let g_arc = std::sync::Arc::new(g);
            let eng = TpNGlimmer::open(devs, g_arc, &sc_path, ctx_len, eff_chunk, draft.as_deref())?;
            return Ok(Self::GlimmerTpN(Box::new(eng)));
        }
        let vram0 = devs.iter().filter_map(|d| d.total_mem().ok()).min().unwrap_or(0);
        let use_moe_stream = matches!(arch, "qwen4exp" | "qwen35moe")
            && tp_size == 1
            && pp_size_from_env() <= 1
            && crate::moe_stream::should_stream_moe_gguf(
                &g,
                vram0 as u64,
                (ctx_len as u64).saturating_mul(16_384),
            );
        if matches!(arch, "qwen4exp" | "qwen35moe")
            && (tp_size > 1 || pp_size_from_env() > 1)
            && crate::moe_stream::MoeStreamMode::from_env() == crate::moe_stream::MoeStreamMode::On
        {
            bail!(
                "CUDA NVMe MoE streaming currently requires --tp 1 (got --tp {tp_size}, pp {})",
                pp_size_from_env()
            );
        }
        let sc = if use_moe_stream {
            crate::moe_stream::open_or_build_moe_sidecar(&g, 4096)?
        } else {
            sidecar::Sidecar::open(&sc_path)
                .with_context(|| format!("open sidecar {}", sc_path.display()))?
        };
        if arch == "qwen4exp" {
            let ple_pref = PleModePref::from_env();
            let pp_size = pp_size_from_env();
            let df_cand = if opts.load_mtp && matches!(tp_size, 1 | 2) && pp_size == 1 {
                crate::dflash::discover_dflash_gguf(model_path, draft_path)
            } else {
                None
            };
            let n_draft = if df_cand.is_some() || !opts.load_mtp { 0 } else { 1 };
            let def_ch = crate::qwen4::default_qwen4_prefill_chunk(tp_size * pp_size, vram0, ctx_len);
            let eff_chunk = chunk.clamp(16, def_ch);
            let mut eng = Self::open_qwen4_pp_tp_from_loaded(
                &g,
                &sc,
                ctx_len,
                eff_chunk,
                n_draft,
                None,
                ple_pref,
                pp_size,
                tp_size,
                devices_spec,
            )?;
            if let Some(df_path) = df_cand {
                if let Err(e) = eng.attach_dflash(&df_path, &g, &sc) {
                    eprintln!("lunatic-local CUDA: DFlash2 {} skipped: {e:#}", df_path.display());
                }
            }
            return Ok(eng);
        }

        if arch == "flint" {
            let def_ch = crate::runtime::default_prefill_chunk(tp_size, vram0);
            let eff_chunk = chunk.min(def_ch).max(16);
            let mut eng = Self::open_flint_from_loaded(&g, &sc, ctx_len, eff_chunk, tp_size, devices_spec)?;
            if opts.load_mtp && matches!(tp_size, 1 | 2) {
                if let Some(df_path) = crate::dflash::discover_dflash_gguf(model_path, draft_path) {
                    if let Err(e) = eng.attach_dflash(&df_path, &g, &sc) {
                        eprintln!("lunatic-local CUDA: Flint DFlash {} skipped: {e:#}", df_path.display());
                    }
                }
            }
            return Ok(eng);
        }

        if matches!(arch, "qwen35" | "qwen35moe") {
            let n_draft = if opts.load_mtp { 1 } else { 0 };
            let def_ch = crate::runtime::default_prefill_chunk(tp_size, vram0);
            let eff_chunk = chunk.min(def_ch).max(16);
            let mut eng = Self::open_qwen35_from_loaded(&g, &sc, ctx_len, eff_chunk, n_draft, tp_size, devices_spec)?;
            if opts.load_mtp && matches!(tp_size, 1 | 2) {
                if let Some(df_path) = crate::dflash::discover_dflash_gguf(model_path, draft_path) {
                    if let Err(e) = eng.attach_dflash(&df_path, &g, &sc) {
                        eprintln!("lunatic-local CUDA: DFlash {} skipped: {e:#}", df_path.display());
                    }
                }
            }
            return Ok(eng);
        }

        if arch != "inkling2_loop" && arch != "inkling2" {
            bail!(
                "GGUF architecture {arch:?} is not supported on CUDA (supported: inkling2_loop, inkling2, qwen4exp, flint, qwen35, qwen35moe)"
            );
        }
        let dspark_g = match draft_path.filter(|_| opts.load_mtp) {
            Some(dp) => Some(gguf::Gguf::open(dp)?),
            None => None,
        };
        if pp_size_from_env() > 1 {
            bail!("Inkling does not support pipeline parallelism (unset LUNATIC_PP)");
        }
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
        if !matches!(tp_size, 2 | 4) {
            bail!("Inkling supports --tp 1, --tp 2, or --tp 4 (got --tp {tp_size})");
        }
        let (mut runners, comm) = InklingCuda::open_gguf_tpn(
            &g,
            &sc,
            dspark_g.as_ref(),
            &devs,
            ctx_len,
            chunk,
            opts,
            n_slots,
        )?;
        let r0 = runners.remove(0);
        Ok(Self::InklingTpN(Box::new(TpNInkling::spawn(r0, runners, comm))))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_glimmer(
        model_path: &Path,
        draft_path: Option<&Path>,
        n_draft: usize,
        ctx_len: usize,
        chunk: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let g = std::sync::Arc::new(gguf::Gguf::open(model_path)?);
        let sc_path = model_path.with_extension("qsc");
        let sc = match sidecar::Sidecar::open(&sc_path) {
            Ok(s) if !s.needs_rebuild(&g) && s.header().align >= 4096 => s,
            _ => {
                sidecar::build(&g, &sc_path, 4096)?;
                sidecar::Sidecar::open(&sc_path)?
            }
        };
        let devs = resolve_tp_devices(tp_size, devices_spec)?;
        let eff_chunk = chunk.clamp(16, 1024);
        if tp_size == 1 {
            let mut eng = GlimmerQ4kCuda::open(devs[0], g, &sc, ctx_len, eff_chunk, draft_path)?;
            crate::glimmer_q4k::limit_proposals(&mut eng.dflash, n_draft);
            Ok(Self::GlimmerTp1(Box::new(eng)))
        } else {
            drop(sc);
            let mut eng = TpNGlimmer::open(devs, g, &sc_path, ctx_len, eff_chunk, draft_path)?;
            crate::glimmer_q4k::limit_proposals(&mut eng.dflash, n_draft);
            Ok(Self::GlimmerTpN(Box::new(eng)))
        }
    }

    /// Open a 2-node RoCEv2 RDMA `TP=2` Muse Glimmer Q4_K / canonical GGUF engine (`TpNGlimmer`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_glimmer_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        n_draft: usize,
        ctx_len: usize,
        chunk: usize,
        devices_spec: Option<&str>,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let g = std::sync::Arc::new(gguf::Gguf::open(model_path)?);
        let sc_path = model_path.with_extension("qsc");
        let sc = match sidecar::Sidecar::open(&sc_path) {
            Ok(s) if !s.needs_rebuild(&g) && s.header().align >= 4096 => s,
            _ => {
                sidecar::build(&g, &sc_path, 4096)?;
                sidecar::Sidecar::open(&sc_path)?
            }
        };
        drop(sc);
        let devs = resolve_tp_devices(1, devices_spec)?;
        let eff_chunk = chunk.clamp(16, 1024);
        let mut eng = TpNGlimmer::open_cluster(
            devs[0],
            g,
            &sc_path,
            ctx_len,
            eff_chunk,
            draft_path,
            peer,
        )?;
        crate::glimmer_q4k::limit_proposals(&mut eng.dflash, n_draft);
        Ok(Self::GlimmerTpN(Box::new(eng)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        ple_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        kv_q8: Option<bool>,
        ple_pref: PleModePref,
        n_draft: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let tp = Tp2Qwen4::open_cluster_with_ple(
            model_path, draft_path, ple_path, ctx_len, chunk, kv_q8, ple_pref, n_draft, peer,
        )?;
        Ok(Self::Qwen4Tp2(Box::new(tp)))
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
        let pp_size = pp_size_from_env();
        Self::open_qwen4_pp_tp_from_loaded(g, sc, ctx_len, chunk, n_draft, ple_path, ple_pref, pp_size, tp_size, devices_spec)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_pp_tp(
        model_path: &Path,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        pp_size: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        Self::open_qwen4_pp_tp_with_slots(model_path, ctx_len, chunk, n_draft, ple_path, ple_pref, pp_size, tp_size, devices_spec, 1)
    }

    /// [`Self::open_qwen4_pp_tp`] with `--slots N` batched decode.
    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_pp_tp_with_slots(
        model_path: &Path,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        pp_size: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
        slots: usize,
    ) -> Result<Self> {
        let g = gguf::Gguf::open(model_path)?;
        if (tp_size > 1 || pp_size > 1)
            && crate::moe_stream::MoeStreamMode::from_env() == crate::moe_stream::MoeStreamMode::On
        {
            bail!("CUDA NVMe MoE streaming currently requires --tp 1 (got --tp {tp_size}, pp {pp_size})");
        }
        let vram0 = crate::runtime::min_device_total_vram_bytes_pp_tp(pp_size, tp_size, devices_spec);
        let sc = if tp_size == 1
            && pp_size <= 1
            && crate::moe_stream::should_stream_moe_gguf(
                &g,
                vram0 as u64,
                (ctx_len as u64).saturating_mul(16_384),
            )
        {
            crate::moe_stream::open_or_build_moe_sidecar(&g, 4096)?
        } else {
            let sc_path = model_path.with_extension("qsc");
            sidecar::Sidecar::open(&sc_path)
                .with_context(|| format!("open sidecar {}", sc_path.display()))?
        };
        Self::open_qwen4_pp_tp_from_loaded_with_slots(
            &g,
            &sc,
            ctx_len,
            chunk,
            n_draft,
            ple_path,
            ple_pref,
            pp_size,
            tp_size,
            devices_spec,
            slots,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_pp_tp_from_loaded(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        pp_size: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        Self::open_qwen4_pp_tp_from_loaded_with_slots(g, sc, ctx_len, chunk, n_draft, ple_path, ple_pref, pp_size, tp_size, devices_spec, 1)
    }

    /// [`Self::open_qwen4_pp_tp_from_loaded`] with `--slots N` batched decode (TP=1 / PP=1 only; the
    /// policy runs before the TP/PP dispatch so `--tp 2 --slots 4` is an error, not a silent ignore).
    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_pp_tp_from_loaded_with_slots(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        pp_size: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
        slots: usize,
    ) -> Result<Self> {
        let moe_stream = !sc.bundles().is_empty();
        let n_slots = crate::qwen4_slots::batch_slots_policy(slots, tp_size, pp_size, moe_stream, false, !matches!(ple_pref, PleModePref::GpuVram | PleModePref::Auto), crate::qwen4::Qwen4CudaConfig::from_gguf(g)?.d_state as usize)?;
        let load_mtp = n_draft > 0;
        let batch_m = if load_mtp { n_draft.saturating_add(1).min(4) } else { 1 };
        if pp_size <= 1 {
            let devs = resolve_tp_devices(tp_size, devices_spec)?;
            if tp_size == 1 {
                let runner = Qwen4Cuda::open_on_device_with_slots(
                    devs[0], g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp, n_slots,
                )?;
                return Ok(Self::Qwen4Tp1 {
                    runner: Box::new(runner),
                    n_draft,
                });
            }
            if tp_size == 2 {
                let (r0, r1, comm) = Qwen4Cuda::open_tp2_with_slots(
                    [devs[0], devs[1]], g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp, n_slots,
                )?;
                return Ok(Self::Qwen4Tp2(Box::new(Tp2Qwen4::spawn(r0, r1, comm, n_draft))));
            }
            if tp_size == 4 {
                let (runners, comm) = Qwen4Cuda::open_tp4_with_slots(
                    [devs[0], devs[1], devs[2], devs[3]],
                    g,
                    sc,
                    ctx_len,
                    chunk,
                    batch_m,
                    ple_path,
                    ple_pref,
                    load_mtp,
                    n_slots,
                )?;
                return Ok(Self::Qwen4Tp2(Box::new(Tp2Qwen4::spawn_tp4(runners, comm, n_draft))));
            }
            bail!("Qwen4 supports --tp 1, --tp 2, or --tp 4 (got --tp {tp_size})");
        }
        let stage_devs = resolve_pp_tp_devices(pp_size, tp_size, devices_spec)?;
        let bundle = Qwen4Cuda::open_pp_tp(
            &stage_devs, g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp,
        )?;
        Ok(Self::Qwen4Pp(Box::new(PpTpQwen4::spawn(bundle, n_draft))))
    }

    /// Construct a simulated `PP × TP` engine across contexts on a single GPU (for CI parity tests!).
    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_pp_tp_simulated_on_single_gpu(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dev: Device,
        pp_size: usize,
        tp_size: usize,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
    ) -> Result<Self> {
        let load_mtp = n_draft > 0;
        let batch_m = if load_mtp { n_draft.saturating_add(1).min(4) } else { 1 };
        let stage_devs = vec![vec![dev; tp_size]; pp_size];
        let bundle = Qwen4Cuda::open_pp_tp(
            &stage_devs, g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp,
        )?;
        Ok(Self::Qwen4Pp(Box::new(PpTpQwen4::spawn(bundle, n_draft))))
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
        let (mut runners, comm) =
            InklingCuda::open_hf_tpn(ckpt_dir, &[dev, dev], ctx_len, chunk, opts, n_slots)?;
        let r0 = runners.remove(0);
        Ok(Self::InklingTpN(Box::new(TpNInkling::spawn(r0, runners, comm))))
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
        let (mut runners, comm) =
            InklingCuda::open_gguf_tpn(g, sc, dspark_g, &[dev, dev], ctx_len, chunk, opts, n_slots)?;
        let r0 = runners.remove(0);
        Ok(Self::InklingTpN(Box::new(TpNInkling::spawn(r0, runners, comm))))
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
        let batch_m = if load_mtp { n_draft.saturating_add(1).min(4) } else { 1 };
        let (r0, r1, comm) =
            Qwen4Cuda::open_tp2([dev, dev], g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp)?;
        Ok(Self::Qwen4Tp2(Box::new(Tp2Qwen4::spawn(r0, r1, comm, n_draft))))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen4_tp4_simulated_on_single_gpu(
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
        let batch_m = if load_mtp { n_draft.saturating_add(1).min(4) } else { 1 };
        let (runners, comm) =
            Qwen4Cuda::open_tp4([dev, dev, dev, dev], g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp)?;
        Ok(Self::Qwen4Tp2(Box::new(Tp2Qwen4::spawn_tp4(runners, comm, n_draft))))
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

    /// Open a 2-node RoCEv2 RDMA `TP=2` Flint engine (with optional `Flint-DFlash2` drafter).
    pub fn open_flint_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let tp = Tp2Flint::open_cluster(model_path, draft_path, ctx_len, chunk, peer)?;
        Ok(Self::FlintTp2(Box::new(tp)))
    }

    /// Open a 2-node RoCEv2 RDMA `TP=2` Inkling-2-Mini engine (HF directory or GGUF + `.qsc`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_inkling_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let tp = TpNInkling::open_cluster(model_path, draft_path, ctx_len, chunk, opts, peer)?;
        Ok(Self::InklingTpN(Box::new(tp)))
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
        if tp_size > 1
            && crate::moe_stream::MoeStreamMode::from_env() == crate::moe_stream::MoeStreamMode::On
        {
            bail!("CUDA NVMe MoE streaming currently requires --tp 1 (got --tp {tp_size})");
        }
        let vram0 = crate::runtime::min_device_total_vram_bytes(tp_size.max(1), devices_spec);
        let sc = if tp_size == 1
            && crate::moe_stream::should_stream_moe_gguf(
                &g,
                vram0 as u64,
                (ctx_len as u64).saturating_mul(16_384),
            )
        {
            crate::moe_stream::open_or_build_moe_sidecar(&g, 4096)?
        } else {
            let sc_path = model_path.with_extension("qsc");
            sidecar::Sidecar::open(&sc_path)
                .with_context(|| format!("open sidecar {}", sc_path.display()))?
        };
        Self::open_qwen35_from_loaded(&g, &sc, ctx_len, chunk, n_draft, tp_size, devices_spec)
    }

    /// Open a Muse Glimmer HF safetensors directory (`MuseGlimmerForConditionalGeneration`)
    /// through its `.lunatic-glimmer-v1[-bf16].{gguf,qsc}` cache (with optional GGUF or HF `DFlash-2` drafter).
    #[allow(clippy::too_many_arguments)]
    pub fn open_glimmer_hf(
        dir: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        kv_bf16: bool,
        bf16: bool,
        n_draft: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let (g, sc) = crate::glimmer_hf::open_or_build_glimmer_hf_cache(dir, bf16)?;
        let df_loaded = if n_draft > 0 {
            if let Some(df_p) = crate::glimmer_hf::discover_glimmer_drafter_any(dir, draft_path) {
                match crate::glimmer_hf::open_glimmer_drafter_any(&df_p, bf16) {
                    Ok(pair) => Some(pair),
                    Err(e) if draft_path.is_some() => return Err(e),
                    Err(e) => {
                        eprintln!("lunatic-local CUDA: skipping Glimmer DFlash-2 {}: {e:#}", df_p.display());
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let mut runner = GlimmerCuda::open_with_tp(
            &g,
            &sc,
            ctx_len,
            chunk,
            kv_bf16,
            df_loaded.as_ref().map(|(dg, dsc)| (dg, dsc)),
            n_draft,
            tp_size,
            devices_spec,
        )?;
        runner.load_hf_input_scales(dir);
        Ok(Self::Glimmer(Box::new(runner)))
    }

    /// Open a 2-node RoCEv2 RDMA `TP=2` Muse Glimmer HF safetensors directory (`GlimmerCuda`, text-only).
    #[allow(clippy::too_many_arguments)]
    pub fn open_glimmer_hf_cluster(
        dir: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        kv_bf16: bool,
        bf16: bool,
        n_draft: usize,
        devices_spec: Option<&str>,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let (g, sc) = crate::glimmer_hf::open_or_build_glimmer_hf_cache(dir, bf16)?;
        let df_loaded = if n_draft > 0 {
            if let Some(df_p) = crate::glimmer_hf::discover_glimmer_drafter_any(dir, draft_path) {
                match crate::glimmer_hf::open_glimmer_drafter_any(&df_p, bf16) {
                    Ok(pair) => Some(pair),
                    Err(e) if draft_path.is_some() => return Err(e),
                    Err(e) => {
                        eprintln!("lunatic-local CUDA: skipping Glimmer DFlash-2 {}: {e:#}", df_p.display());
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        let ord = devices_spec
            .and_then(|s| s.split(',').next())
            .and_then(|s| s.trim().parse::<usize>().ok());
        let runner = GlimmerCuda::open_cluster(
            peer,
            dir,
            bf16,
            &g,
            &sc,
            ctx_len,
            chunk,
            kv_bf16,
            df_loaded.as_ref().map(|(dg, dsc)| (dg, dsc)),
            n_draft,
            ord,
        )?;
        Ok(Self::Glimmer(Box::new(runner)))
    }

    /// Open a two-node RoCEv2 RDMA `TP=2` Qwen 3.5 / 3.6 / 3.8 GGUF engine.
    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen35_cluster(
        model_path: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let tp = Tp2Qwen35::open_cluster(
            model_path, false, false, draft_path, ctx_len, chunk, n_draft, peer,
        )?;
        Ok(Self::Qwen35Tp2(Box::new(tp)))
    }

    /// Open a two-node RoCEv2 RDMA `TP=2` HuggingFace Qwen 3.5 / 3.6 / 3.8 (`NVFP4` / `BF16`)
    /// safetensors directory engine (including `Qwen3.5-122B-A10B-NVFP4`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen35_hf_cluster(
        dir: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        bf16_mtp: bool,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let tp = Tp2Qwen35::open_cluster(
            dir, true, bf16_mtp, draft_path, ctx_len, chunk, n_draft, peer,
        )?;
        Ok(Self::Qwen35Tp2(Box::new(tp)))
    }

    /// Open a HuggingFace Qwen 3.5 / 3.6 / 3.8 (`qwen3_5` / `qwen3_5_moe`) safetensors directory
    /// through its `.lunatic-qwen35-v1[-bf16].{gguf,qsc}` cache.
    #[allow(clippy::too_many_arguments)]
    pub fn open_qwen35_hf(
        dir: &Path,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        tp_size: usize,
        bf16_mtp: bool,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let (g, sc) = crate::qwen35_hf::open_or_build_hf_cache(dir, bf16_mtp)?;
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
            let model_path = (!g.path.as_os_str().is_empty()).then(|| g.path.as_path());
            let runner = Qwen35Cuda::open_on_device_with_path(devs[0], g, sc, ctx_len, chunk, load_mtp, model_path)?;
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
        matches!(self, Self::InklingTp1(_) | Self::InklingTpN(_))
    }

    pub fn is_qwen4(&self) -> bool {
        matches!(self, Self::Qwen4Tp1 { .. } | Self::Qwen4Tp2(_) | Self::Qwen4Pp(_))
    }

    pub fn is_flint(&self) -> bool {
        matches!(self, Self::FlintTp1(_) | Self::FlintTp2(_))
    }

    pub fn is_qwen35(&self) -> bool {
        matches!(self, Self::Qwen35Tp1 { .. } | Self::Qwen35Tp2(_))
    }

    pub fn is_glimmer(&self) -> bool {
        matches!(self, Self::Glimmer(_) | Self::GlimmerTp1(_) | Self::GlimmerTpN(_))
    }

    pub fn tp_size(&self) -> usize {
        match self {
            Self::InklingTp1(_) | Self::Qwen4Tp1 { .. } | Self::FlintTp1(_) | Self::Qwen35Tp1 { .. }
            | Self::GlimmerTp1(_) => 1,
            Self::Glimmer(r) => r.tp_size(),
            Self::InklingTpN(tp) => tp.tp_size(),
            Self::FlintTp2(_) | Self::Qwen35Tp2(_) => 2,
            Self::Qwen4Tp2(tp) => tp.tp_size(),
            Self::GlimmerTpN(g) => g.tp,
            Self::Qwen4Pp(pp) => pp.tp_size,
        }
    }

    pub fn pp_size(&self) -> usize {
        match self {
            Self::Qwen4Pp(pp) => pp.pp_stages,
            _ => 1,
        }
    }

    pub fn transport_mode(&self) -> Option<TpTransportMode> {
        match self {
            Self::InklingTp1(_) | Self::Qwen4Tp1 { .. } | Self::FlintTp1(_) | Self::Qwen35Tp1 { .. }
            | Self::GlimmerTp1(_) => None,
            Self::Glimmer(r) => (r.tp_size() > 1).then_some(if r.is_cluster() {
                TpTransportMode::RdmaProxy
            } else {
                TpTransportMode::HostMappedPush
            }),
            Self::GlimmerTpN(g) => Some(if g.is_cluster() {
                TpTransportMode::RdmaProxy
            } else {
                TpTransportMode::HostMappedPush
            }),
            Self::InklingTpN(tp) => Some(tp.comm.mode()),
            Self::Qwen4Tp2(tp) => Some(tp.comm.mode()),
            Self::Qwen4Pp(pp) => pp._tp_comms.first().map(|c| c.mode),
            Self::FlintTp2(tp) => Some(tp.comm.mode),
            Self::Qwen35Tp2(tp) => Some(tp.comm.mode),
        }
    }

    pub fn device_summary(&self) -> String {
        match self {
            Self::InklingTp1(r) => format!("TP=1 ({})", r.device_name()),
            Self::InklingTpN(tp) => format!(
                "TP={} ({}, {:?})",
                tp.tp_size(),
                tp.dev_names.join(" + "),
                tp.comm.mode()
            ),
            Self::Qwen4Tp1 { runner, .. } => format!("TP=1 ({})", runner.device_name()),
            Self::Qwen4Tp2(tp) => {
                if tp.dev_names.len() == 2 {
                    format!("TP=2 ({} + {}, {:?})", tp.dev_names[0], tp.dev_names[1], tp.comm.mode())
                } else {
                    let first = tp.dev_names.first().map(String::as_str).unwrap_or("GPU");
                    format!("TP={} ({}x {}, {:?})", tp.tp_size(), tp.dev_names.len(), first, tp.comm.mode())
                }
            }
            Self::Qwen4Pp(pp) => {
                let first = pp.dev_names.first().map(String::as_str).unwrap_or("GPU");
                let tp_mode = pp._tp_comms.first().map(|c| format!(", {:?}", c.mode)).unwrap_or_default();
                format!("PP={}xTP={} ({}x {}{})", pp.pp_stages, pp.tp_size, pp.dev_names.len(), first, tp_mode)
            }
            Self::FlintTp1(r) => format!("TP=1 ({})", r.device_name()),
            Self::FlintTp2(tp) => format!("TP=2 ({} + {}, {:?})", tp.dev_names[0], tp.dev_names[1], tp.comm.mode),
            Self::Qwen35Tp1 { runner, .. } => format!("TP=1 ({})", runner.device_name()),
            Self::Qwen35Tp2(tp) => format!("TP=2 ({} + {}, {:?})", tp.dev_names[0], tp.dev_names[1], tp.comm.mode),
            Self::Glimmer(r) => format!("TP={} ({})", r.tp_size(), r.device_name()),
            Self::GlimmerTp1(r) => format!("TP=1 ({})", r.rank.device_name()),
            Self::GlimmerTpN(g) => g.device_summary(),
        }
    }

    pub fn backend_summary(&self) -> String {
        match self {
            Self::InklingTp1(_) | Self::InklingTpN(_) => format!(
                "cuda {}, {}, kv={}",
                self.device_summary(),
                match self {
                    Self::InklingTp1(r) => r.draft_label(),
                    Self::InklingTpN(tp) => tp.rank0.draft_label(),
                    _ => unreachable!(),
                },
                if self.kv_fp8() { "fp8" } else { "bf16" }
            ),
            Self::Qwen4Tp1 { runner, n_draft } => {
                let hkv = if runner.host_kv_enabled() {
                    format!(", host_kv={:.2}GiB", runner.host_kv_bytes() as f64 / (1u64 << 30) as f64)
                } else {
                    String::new()
                };
                let ms = if runner.moe_stream_stats().is_some() { "+moe-stream" } else { "" };
                format!(
                    "cuda {}, qwen4exp{ms} {}, ple={}, kv={}{hkv}",
                    self.device_summary(),
                    if let Some(ds) = runner.dflash_summary() {
                        ds
                    } else if runner.has_mtp && *n_draft > 0 {
                        format!("mtp n_draft={n_draft}")
                    } else {
                        "plain m=1".into()
                    },
                    runner.ple_mode_label(),
                    if runner.kv_q8 { "q8_0" } else { "f16" }
                )
            }
            Self::Qwen4Tp2(tp) => {
                let hkv = if tp.host_kv_enabled() {
                    format!(", host_kv={:.2}GiB", tp.host_kv_bytes() as f64 / (1u64 << 30) as f64)
                } else {
                    String::new()
                };
                format!(
                    "cuda {}, qwen4exp {}, ple={}, kv={}{hkv}",
                    self.device_summary(),
                    if let Some(ds) = tp.rank0.dflash_summary() {
                        ds
                    } else if tp.rank0.has_mtp && tp.n_draft > 0 {
                        format!("mtp n_draft={}", tp.n_draft)
                    } else {
                        "plain m=1".into()
                    },
                    tp.rank0.ple_mode_label(),
                    if tp.rank0.kv_q8 { "q8_0" } else { "f16" }
                )
            }
            Self::Qwen4Pp(pp) => {
                let hkv = if pp.lead.host_kv_enabled() {
                    format!(", host_kv={:.2}GiB", pp.host_kv_bytes as f64 / (1u64 << 30) as f64)
                } else {
                    String::new()
                };
                format!(
                    "cuda {}, qwen4exp {}, ple={}, kv={}{hkv}",
                    self.device_summary(),
                    if pp.lead.has_mtp && pp.n_draft > 0 { format!("mtp n_draft={}", pp.n_draft) } else { "plain m=1".into() },
                    pp.ple_label,
                    if pp.lead.kv_q8 { "q8_0" } else { "f16" }
                )
            }
            Self::FlintTp1(r) => format!(
                "cuda {}, flint nvfp4 {}, kv={}",
                self.device_summary(),
                r.dflash_summary().unwrap_or_else(|| "plain m=1".into()),
                if r.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::FlintTp2(tp) => format!(
                "cuda {}, flint nvfp4 {}, kv={}",
                self.device_summary(),
                tp.rank0.dflash_summary().unwrap_or_else(|| "plain m=1".into()),
                if tp.rank0.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::Qwen35Tp1 { runner, n_draft } => {
                let ms = if runner.moe_stream_stats().is_some() { "+moe-stream" } else { "" };
                format!(
                    "cuda {}, {}{ms} {}, kv={}",
                    self.device_summary(),
                    if runner.full_cfg.routed.is_some() { "qwen35moe" } else { "qwen35" },
                    if let Some(ds) = runner.dflash_summary() {
                        ds
                    } else if runner.has_mtp && *n_draft > 0 {
                        format!("mtp n_draft={n_draft}")
                    } else {
                        "plain m=1".into()
                    },
                    if runner.kv_q8 { "q8_0" } else { "f16" }
                )
            }
            Self::Qwen35Tp2(tp) => format!(
                "cuda {}, {} {}, kv={}",
                self.device_summary(),
                if tp.rank0.full_cfg.routed.is_some() { "qwen35moe" } else { "qwen35" },
                if let Some(ds) = tp.rank0.dflash_summary() {
                    ds
                } else if tp.rank0.has_mtp && tp.n_draft > 0 {
                    format!("mtp n_draft={}", tp.n_draft)
                } else {
                    "plain m=1".into()
                },
                if tp.rank0.kv_q8 { "q8_0" } else { "f16" }
            ),
            Self::Glimmer(r) => r.backend_summary(),
            Self::GlimmerTp1(r) => format!(
                "cuda {}, muse-glimmer {} {}",
                self.device_summary(),
                r.quant_label(),
                if r.has_dflash() { r.dflash_summary().unwrap_or_default() } else { "plain m=1".into() }
            ),
            Self::GlimmerTpN(g) => format!(
                "cuda {}, muse-glimmer {} {}",
                self.device_summary(),
                g.quant_label(),
                if g.has_dflash() { g.dflash_summary().unwrap_or_default() } else { "plain m=1".into() }
            ),
        }
    }

    pub fn ple_mode_label(&self) -> &'static str {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.ple_mode_label(),
            Self::Qwen4Tp2(tp) => tp.rank0.ple_mode_label(),
            Self::Qwen4Pp(pp) => pp.ple_label,
            _ => "None",
        }
    }

    pub fn sm(&self) -> Sm {
        match self {
            Self::InklingTp1(r) => r.sm(),
            Self::InklingTpN(tp) => tp.rank0.sm(),
            Self::Qwen4Tp1 { runner, .. } => runner.sm,
            Self::Qwen4Tp2(tp) => tp.rank0.sm,
            Self::Qwen4Pp(pp) => pp.lead.sm,
            Self::FlintTp1(r) => r.sm,
            Self::FlintTp2(tp) => tp.rank0.sm,
            Self::Qwen35Tp1 { runner, .. } => runner.sm,
            Self::Qwen35Tp2(tp) => tp.rank0.sm,
            Self::Glimmer(r) => r.sm,
            Self::GlimmerTp1(r) => r.rank.sm,
            Self::GlimmerTpN(g) => g.rank0.sm,
        }
    }

    pub fn opts(&self) -> CudaOpts {
        match self {
            Self::InklingTp1(r) => r.opts(),
            Self::InklingTpN(tp) => tp.rank0.opts(),
            Self::Qwen4Tp1 { runner, .. } => CudaOpts::fast(runner.has_mtp),
            Self::Qwen4Tp2(tp) => CudaOpts::fast(tp.rank0.has_mtp),
            Self::Qwen4Pp(pp) => CudaOpts::fast(pp.lead.has_mtp),
            Self::FlintTp1(_) | Self::FlintTp2(_) => CudaOpts::fast(false),
            Self::Qwen35Tp1 { runner, .. } => CudaOpts::fast(runner.has_mtp),
            Self::Qwen35Tp2(tp) => CudaOpts::fast(tp.rank0.has_mtp),
            Self::Glimmer(r) => CudaOpts::fast(r.has_draft()),
            Self::GlimmerTp1(r) => CudaOpts::fast(r.has_dflash()),
            Self::GlimmerTpN(g) => CudaOpts::fast(g.has_dflash()),
        }
    }

    pub fn chunk(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.chunk,
            Self::InklingTpN(tp) => tp.rank0.chunk,
            Self::Qwen4Tp1 { runner, .. } => runner.chunk,
            Self::Qwen4Tp2(tp) => tp.rank0.chunk,
            Self::Qwen4Pp(pp) => pp.lead.chunk,
            Self::FlintTp1(r) => r.chunk,
            Self::FlintTp2(tp) => tp.rank0.chunk,
            Self::Qwen35Tp1 { runner, .. } => runner.chunk,
            Self::Qwen35Tp2(tp) => tp.rank0.chunk,
            Self::Glimmer(r) => r.chunk_size(),
            Self::GlimmerTp1(r) => r.rank.chunk,
            Self::GlimmerTpN(g) => g.rank0.chunk,
        }
    }

    pub fn pos(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.pos(),
            Self::InklingTpN(tp) => tp.rank0.pos(),
            Self::Qwen4Tp1 { runner, .. } => runner.pos(),
            Self::Qwen4Tp2(tp) => tp.rank0.pos(),
            Self::Qwen4Pp(pp) => pp.lead.pos(),
            Self::FlintTp1(r) => r.pos(),
            Self::FlintTp2(tp) => tp.rank0.pos(),
            Self::Qwen35Tp1 { runner, .. } => runner.pos(),
            Self::Qwen35Tp2(tp) => tp.rank0.pos(),
            Self::Glimmer(r) => r.pos(),
            Self::GlimmerTp1(r) => r.pos(),
            Self::GlimmerTpN(g) => g.pos(),
        }
    }

    pub fn attach_dflash(&mut self, draft_path: &Path, g: &gguf::Gguf, sc: &sidecar::Sidecar) -> Result<bool> {
        match self {
            Self::FlintTp1(r) => {
                r.attach_dflash(draft_path, g, sc)?;
                Ok(true)
            }
            Self::FlintTp2(tp) => {
                tp.attach_dflash(draft_path, g, sc)?;
                Ok(true)
            }
            Self::Qwen35Tp1 { runner, .. } => {
                runner.attach_dflash(draft_path, g, sc)?;
                Ok(true)
            }
            Self::Qwen35Tp2(tp) => {
                tp.attach_dflash(draft_path, g, sc)?;
                Ok(true)
            }
            Self::Qwen4Tp1 { runner, .. } => {
                runner.attach_dflash(draft_path, g, sc)?;
                Ok(true)
            }
            Self::Qwen4Tp2(tp) => {
                tp.attach_dflash(draft_path, g, sc)?;
                Ok(true)
            }
            Self::GlimmerTp1(r) => {
                r.attach_dflash(draft_path)?;
                Ok(true)
            }
            Self::GlimmerTpN(g) => {
                g.attach_dflash(draft_path)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub fn has_dflash(&self) -> bool {
        match self {
            Self::FlintTp1(r) => r.has_dflash(),
            Self::FlintTp2(tp) => tp.rank0.has_dflash(),
            Self::Qwen35Tp1 { runner, .. } => runner.has_dflash(),
            Self::Qwen35Tp2(tp) => tp.rank0.has_dflash(),
            Self::Qwen4Tp1 { runner, .. } => runner.has_dflash(),
            Self::Qwen4Tp2(tp) => tp.rank0.has_dflash(),
            Self::Glimmer(r) => r.has_draft(),
            Self::GlimmerTp1(r) => r.has_dflash(),
            Self::GlimmerTpN(g) => g.has_dflash(),
            _ => false,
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
            Self::InklingTpN(tp) => tp.rank0.has_mtp(),
            Self::Qwen4Tp1 { runner, n_draft } => runner.has_mtp && *n_draft > 0,
            Self::Qwen4Tp2(tp) => tp.rank0.has_mtp && tp.n_draft > 0,
            Self::Qwen4Pp(pp) => pp.lead.has_mtp && pp.n_draft > 0,
            Self::FlintTp1(_) | Self::FlintTp2(_) => false,
            Self::Qwen35Tp1 { runner, n_draft } => runner.has_mtp && *n_draft > 0,
            Self::Qwen35Tp2(tp) => tp.rank0.has_mtp && tp.n_draft > 0,
            Self::Glimmer(r) => r.has_draft(),
            Self::GlimmerTp1(r) => r.has_dflash(),
            Self::GlimmerTpN(g) => g.has_dflash(),
        }
    }

    /// Whether batched decode waves can serve sampled rows while a draft head is loaded
    /// (only `Qwen35Tp1` with a batched arena; the draft stays on the c=1 path).
    pub fn batched_sampling_with_draft(&self) -> bool {
        match self {
            Self::Qwen35Tp1 { runner, .. } => runner.batched_sampling_with_draft(),
            Self::Qwen35Tp2(tp) => tp.rank0.batched_sampling_with_draft(),
            Self::Qwen4Tp1 { runner, .. } => runner.num_slots() > 1,
            _ => false,
        }
    }

    /// Free batched slot whose cached prompt is the longest usable prefix of `ids`.
    pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize> {
        match self {
            Self::Qwen35Tp1 { runner, .. } => runner.batched_slot_hint(ids, candidates),
            Self::Qwen35Tp2(tp) => tp.rank0.batched_slot_hint(ids, candidates),
            Self::Qwen4Tp1 { runner, .. } => runner.batched_slot_hint(ids, candidates),
            Self::Qwen4Tp2(tp) => tp.rank0.batched_slot_hint(ids, candidates),
            _ => None,
        }
    }

    /// Per-slot cached prefix lengths reused by the most recent `prefill_ragged_slots` call.
    pub fn last_batch_prefix_hits(&self) -> &[usize] {
        match self {
            Self::Qwen35Tp1 { runner, .. } => runner.last_batch_prefix_hits(),
            Self::Qwen35Tp2(tp) => tp.rank0.last_batch_prefix_hits(),
            Self::Qwen4Tp1 { runner, .. } => runner.last_batch_prefix_hits(),
            Self::Qwen4Tp2(tp) => tp.rank0.last_batch_prefix_hits(),
            _ => &[],
        }
    }

    pub fn kv_fp8(&self) -> bool {
        match self {
            Self::InklingTp1(r) => r.kv_fp8(),
            Self::InklingTpN(tp) => tp.rank0.kv_fp8(),
            Self::Qwen4Tp1 { runner, .. } => runner.kv_q8,
            Self::Qwen4Tp2(tp) => tp.rank0.kv_q8,
            Self::Qwen4Pp(pp) => pp.lead.kv_q8,
            Self::FlintTp1(r) => r.kv_q8,
            Self::FlintTp2(tp) => tp.rank0.kv_q8,
            Self::Qwen35Tp1 { runner, .. } => runner.kv_q8,
            Self::Qwen35Tp2(tp) => tp.rank0.kv_q8,
            Self::Glimmer(r) => r.kv_q8(),
            Self::GlimmerTp1(_) | Self::GlimmerTpN(_) => false,
        }
    }

    pub fn host_kv_enabled(&self) -> bool {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.host_kv_enabled(),
            Self::Qwen4Tp2(tp) => tp.host_kv_enabled(),
            Self::Qwen4Pp(pp) => pp.lead.host_kv_enabled(),
            _ => false,
        }
    }

    pub fn host_kv_bytes(&self) -> usize {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.host_kv_bytes(),
            Self::Qwen4Tp2(tp) => tp.host_kv_bytes(),
            Self::Qwen4Pp(pp) => pp.host_kv_bytes,
            _ => 0,
        }
    }

    pub fn moe_stream_stats(&self) -> Option<crate::moe_stream::CudaMoeStreamStats> {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.moe_stream_stats(),
            Self::Qwen35Tp1 { runner, .. } => runner.moe_stream_stats(),
            _ => None,
        }
    }

    pub fn num_slots(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.num_slots(),
            Self::InklingTpN(tp) => tp.rank0.num_slots(),
            Self::Qwen35Tp1 { runner, .. } => runner.num_slots(),
            Self::Qwen35Tp2(tp) => tp.rank0.num_slots(),
            Self::Qwen4Tp1 { runner, .. } => runner.num_slots(),
            Self::Qwen4Tp2(tp) => tp.rank0.num_slots(),
            _ => 1,
        }
    }

    pub fn slot_ctx_cap(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.slot_ctx_cap(),
            Self::InklingTpN(tp) => tp.rank0.slot_ctx_cap(),
            Self::Qwen4Tp1 { runner, .. } => runner.ctx_cap,
            Self::Qwen4Tp2(tp) => tp.rank0.ctx_cap,
            Self::Qwen4Pp(pp) => pp.lead.ctx_cap,
            Self::FlintTp1(r) => r.ctx_cap,
            Self::FlintTp2(tp) => tp.rank0.ctx_cap,
            Self::Qwen35Tp1 { runner, .. } => runner.ctx_cap,
            Self::Qwen35Tp2(tp) => tp.rank0.ctx_cap,
            Self::Glimmer(r) => r.ctx_cap(),
            Self::GlimmerTp1(r) => r.rank.ctx_cap,
            Self::GlimmerTpN(g) => g.rank0.ctx_cap,
        }
    }

    pub fn vram_used_per_rank(&self) -> Result<Vec<usize>> {
        match self {
            Self::InklingTp1(r) => Ok(vec![r.vram_used_bytes()]),
            Self::InklingTpN(tp) => tp.vram_used_per_rank(),
            Self::Qwen4Tp1 { runner, .. } => Ok(vec![runner.vram_used_bytes()]),
            Self::Qwen4Tp2(tp) => tp.vram_used_per_rank(),
            Self::Qwen4Pp(pp) => {
                pp.send_all(|_, _| Q4PpCmd::VramUsed)?;
                let mut out = vec![0usize; pp.pp_stages * pp.tp_size];
                out[(pp.pp_stages - 1) * pp.tp_size] = pp.lead.vram_used_bytes();
                let mut first_err: Option<anyhow::Error> = None;
                for w in &pp.workers {
                    match w.rx.recv() {
                        Ok(Q4PpAck::Vram(v)) => out[w.stage * pp.tp_size + w.tp_rank] = v,
                        Ok(Q4PpAck::Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "Qwen4 PP stage {} tp {} error: {e}",
                                    w.stage,
                                    w.tp_rank
                                ));
                            }
                        }
                        Ok(_) => {}
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "Qwen4 PP stage {} tp {} disconnected",
                                    w.stage,
                                    w.tp_rank
                                ));
                            }
                        }
                    }
                }
                match first_err {
                    Some(e) => Err(e),
                    None => Ok(out),
                }
            }
            Self::FlintTp1(r) => Ok(vec![r.vram_used_bytes()]),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::VramUsed)?;
                let v0 = tp.rank0.vram_used_bytes();
                let v1 = tp.wait_vram()?;
                Ok(vec![v0, v1])
            }
            Self::Qwen35Tp1 { runner, .. } => Ok(vec![runner.vram_used_bytes()]),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::VramUsed)?;
                let v0 = tp.rank0.vram_used_bytes();
                let v1 = tp.wait_vram()?;
                Ok(vec![v0, v1])
            }
            Self::Glimmer(r) => Ok(vec![r.vram_used_bytes()]),
            Self::GlimmerTp1(r) => Ok(vec![r.rank.vram_used_bytes()]),
            Self::GlimmerTpN(g) => g.vram_used_per_rank(),
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::InklingTp1(r) => r.reset(),
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => runner.reset(),
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                r0.and(r1)
            }
            Self::Qwen4Pp(pp) => {
                pp.send_all(|_, _| Q4PpCmd::Reset)?;
                let r0 = pp.lead.reset();
                let r1 = pp.wait_all_ok();
                r0.and(r1)
            }
            Self::FlintTp1(r) => r.reset(),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.reset(),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::Reset)?;
                let r0 = tp.rank0.reset();
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Glimmer(r) => r.reset(),
            Self::GlimmerTp1(r) => r.reset(),
            Self::GlimmerTpN(g) => g.reset(),
        }
    }

    pub fn engine_name(&self) -> &'static str {
        match self {
            Self::InklingTp1(_) | Self::InklingTpN(_) => "Inkling 2",
            Self::Qwen4Tp1 { .. } => "Qwen4",
            Self::Qwen4Tp2(_) => "Qwen4 TP=2",
            Self::Qwen4Pp(_) => "Qwen4 PP",
            Self::FlintTp1(_) | Self::FlintTp2(_) => "Flint",
            Self::Glimmer(_) | Self::GlimmerTp1(_) | Self::GlimmerTpN(_) => "Glimmer",
            Self::Qwen35Tp1 { .. } | Self::Qwen35Tp2(_) => "Qwen3.5",
        }
    }

    /// `serve --kv-snapshot`: dump the live conversation on supported `TP = 1` engines
    /// (`Qwen4Tp1`, `Qwen35Tp1`, `Glimmer`, `GlimmerTp1`, `FlintTp1`, `InklingTp1`); others return `false`.
    pub fn save_kv_snapshot(&mut self) -> Result<bool> {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.save_kv_snapshot(),
            Self::Qwen35Tp1 { runner, .. } => runner.save_kv_snapshot(),
            Self::Glimmer(r) => r.save_kv_snapshot(),
            Self::GlimmerTp1(r) => r.save_kv_snapshot(),
            Self::FlintTp1(r) => r.save_kv_snapshot(),
            Self::InklingTp1(r) => r.save_kv_snapshot(),
            other => {
                static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if crate::kv_snapshot::env_path(Path::new("")).is_some()
                    && !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed)
                {
                    eprintln!("lunatic-local serve: kv snapshot ignored: {} does not support snapshots", other.engine_name());
                }
                Ok(false)
            }
        }
    }

    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.restore_kv_snapshot(),
            Self::Qwen35Tp1 { runner, .. } => runner.restore_kv_snapshot(),
            Self::Glimmer(r) => r.restore_kv_snapshot(),
            Self::GlimmerTp1(r) => r.restore_kv_snapshot(),
            Self::FlintTp1(r) => r.restore_kv_snapshot(),
            Self::InklingTp1(r) => r.restore_kv_snapshot(),
            _ => Ok(false),
        }
    }

    pub fn tok_hist(&self) -> &[u32] {
        match self {
            Self::Qwen4Tp1 { runner, .. } => runner.tok_hist(),
            Self::Qwen35Tp1 { runner, .. } => runner.tok_hist(),
            Self::Glimmer(r) => r.tok_hist(),
            Self::GlimmerTp1(r) => r.tok_hist(),
            Self::FlintTp1(r) => r.tok_hist(),
            Self::InklingTp1(r) => r.tok_hist(),
            _ => &[],
        }
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        match self {
            Self::InklingTp1(r) => r.set_prompt_hints(hints),
            Self::InklingTpN(tp) => {
                let sent = tp.broadcast(Rank1Cmd::SetPromptHints { hints: hints.clone() }).is_ok();
                tp.rank0.set_prompt_hints(hints);
                if sent {
                    let _ = tp.wait_ok();
                }
            }
            Self::Qwen4Tp1 { runner, .. } => runner.set_prompt_hints(hints),
            Self::Qwen4Tp2(tp) => {
                let _ = tp.send_peers(Q4Rank1Cmd::SetPromptHints { hints: hints.clone() });
                tp.rank0.set_prompt_hints(hints);
                let _ = tp.wait_ok();
            }
            Self::Qwen4Pp(pp) => {
                let _ = pp.send_all(|_, _| Q4PpCmd::SetPromptHints { hints: hints.clone() });
                pp.lead.set_prompt_hints(hints);
                let _ = pp.wait_all_ok();
            }
            Self::FlintTp1(r) => r.set_prompt_hints(hints),
            Self::FlintTp2(tp) => {
                let sent = tp.send_rank1(FlRank1Cmd::SetPromptHints { hints: hints.clone() }).is_ok();
                tp.rank0.set_prompt_hints(hints);
                if sent {
                    let _ = tp.wait_ok();
                }
            }
            Self::Qwen35Tp1 { runner, .. } => runner.set_prompt_hints(hints),
            Self::Qwen35Tp2(tp) => {
                let sent = tp
                    .send_rank1(Q35Rank1Cmd::SetPromptHints { hints: hints.clone() })
                    .is_ok();
                tp.rank0.set_prompt_hints(hints);
                if sent {
                    let _ = tp.wait_ok();
                }
            }
            // Glimmer engines carry no prefix-cache hints.
            Self::Glimmer(_) | Self::GlimmerTp1(_) | Self::GlimmerTpN(_) => {}
        }
    }

    /// Prefix anchor count for Qwen3.x engines (other engines report `0`).
    pub fn prefix_slot_count(&self) -> usize {
        match self {
            Self::Qwen35Tp1 { runner, .. } => runner.prefix_slot_count(),
            Self::Qwen35Tp2(tp) => tp.rank0.prefix_slot_count(),
            _ => 0,
        }
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        match self {
            Self::InklingTp1(r) => r.reusable_prefix_len(prompt, r.has_mtp()),
            Self::InklingTpN(tp) => tp.rank0.reusable_prefix_len(prompt, tp.rank0.has_mtp()),
            Self::Qwen4Tp1 { runner, n_draft } => {
                runner.reusable_prefix_len(prompt, runner.has_mtp && *n_draft > 0)
            }
            Self::Qwen4Tp2(tp) => {
                tp.rank0.reusable_prefix_len(prompt, tp.rank0.has_mtp && tp.n_draft > 0)
            }
            Self::Qwen4Pp(pp) => {
                pp.lead.reusable_prefix_len(prompt, pp.lead.has_mtp && pp.n_draft > 0)
            }
            Self::FlintTp1(r) => r.reusable_prefix_len(prompt),
            Self::FlintTp2(tp) => tp.rank0.reusable_prefix_len(prompt),
            Self::Qwen35Tp1 { runner, n_draft } => {
                runner.reusable_prefix_len(prompt, runner.has_mtp && *n_draft > 0)
            }
            Self::Qwen35Tp2(tp) => {
                tp.rank0.reusable_prefix_len(prompt, tp.rank0.has_mtp && tp.n_draft > 0)
            }
            Self::Glimmer(_) | Self::GlimmerTp1(_) | Self::GlimmerTpN(_) => 0,
        }
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        self.prime_prefix_mode(prefix, false)
    }

    /// One-off shared prefix (`/v1/decisions`, `/v1/systemone`): Qwen4/Inkling runners
    /// snapshot it as an ephemeral live-only anchor so priming never evicts a conversation bank.
    pub fn prime_prefix_ephemeral(&mut self, prefix: &[u32]) -> Result<usize> {
        self.prime_prefix_mode(prefix, true)
    }

    fn prime_prefix_mode(&mut self, prefix: &[u32], ephemeral: bool) -> Result<usize> {
        match self {
            Self::InklingTp1(r) => {
                if ephemeral {
                    r.prime_prefix_ephemeral(prefix)
                } else {
                    r.prime_prefix(prefix)
                }
            }
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::PrimePrefix { prefix: prefix.to_vec(), ephemeral })?;
                let r0 = if ephemeral {
                    tp.rank0.prime_prefix_ephemeral(prefix)
                } else {
                    tp.rank0.prime_prefix(prefix)
                };
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => {
                if ephemeral {
                    runner.prime_prefix_ephemeral(prefix)
                } else {
                    runner.prime_prefix(prefix)
                }
            }
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::PrimePrefix { prefix: prefix.to_vec(), ephemeral })?;
                let r0 = if ephemeral {
                    tp.rank0.prime_prefix_ephemeral(prefix)
                } else {
                    tp.rank0.prime_prefix(prefix)
                };
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen4Pp(pp) => {
                pp.send_all(|_, _| Q4PpCmd::PrimePrefix { prefix: prefix.to_vec(), ephemeral })?;
                let r0 = if ephemeral {
                    pp.lead.prime_prefix_ephemeral(prefix)
                } else {
                    pp.lead.prime_prefix(prefix)
                };
                let r1 = pp.wait_all_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.prime_prefix(prefix),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::PrimePrefix { prefix: prefix.to_vec() })?;
                let r0 = tp.rank0.prime_prefix(prefix);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.prime_prefix(prefix),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::PrimePrefix { prefix: prefix.to_vec() })?;
                let r0 = tp.rank0.prime_prefix(prefix);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Glimmer(r) => r.prime_prefix_with_policy(prefix, ephemeral),
            Self::GlimmerTp1(r) => r.prime_prefix(prefix),
            Self::GlimmerTpN(g) => g.prime_prefix(prefix),
        }
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32], need_mtp: bool) -> Result<usize> {
        match self {
            Self::InklingTp1(_) | Self::InklingTpN(_) => {
                self.reset()?;
                Ok(0)
            }
            Self::Qwen4Tp1 { runner, .. } => runner.restore_prefix_or_reset(prompt, need_mtp),
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::RestorePrefixOrReset {
                    prompt: prompt.to_vec(),
                    need_mtp,
                })?;
                let r0 = tp.rank0.restore_prefix_or_reset(prompt, need_mtp);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen4Pp(pp) => {
                pp.send_all(|s, _| Q4PpCmd::RestorePrefixOrReset {
                    prompt: prompt.to_vec(),
                    need_mtp: need_mtp && s + 1 == pp.pp_stages,
                })?;
                let r0 = pp.lead.restore_prefix_or_reset(prompt, need_mtp);
                let r1 = pp.wait_all_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.restore_prefix_or_reset(prompt),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::RestorePrefixOrReset { prompt: prompt.to_vec() })?;
                let r0 = tp.rank0.restore_prefix_or_reset(prompt);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.restore_prefix_or_reset(prompt, need_mtp),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::RestorePrefixOrReset {
                    prompt: prompt.to_vec(),
                    need_mtp,
                })?;
                let r0 = tp.rank0.restore_prefix_or_reset(prompt, need_mtp);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Glimmer(r) => r.restore_prefix_or_reset(prompt),
            Self::GlimmerTp1(r) => r.restore_prefix_or_reset(prompt),
            Self::GlimmerTpN(g) => g.restore_prefix_or_reset(prompt),
        }
    }

    pub fn prefill(&mut self, ids: &[u32], capture_taps: bool) -> Result<u32> {
        match self {
            Self::InklingTp1(r) => r.prefill(ids, capture_taps),
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::Prefill {
                    ids: ids.to_vec(),
                    capture_taps,
                })?;
                let r0 = tp.rank0.prefill(ids, capture_taps);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => runner.prefill(ids, capture_taps),
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::Prefill {
                    ids: ids.to_vec(),
                    with_mtp: capture_taps,
                })?;
                let r0 = tp.rank0.prefill(ids, capture_taps);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen4Pp(pp) => {
                pp.send_all(|s, _| Q4PpCmd::Prefill {
                    ids: ids.to_vec(),
                    with_mtp: capture_taps && s + 1 == pp.pp_stages,
                })?;
                let r0 = pp.lead.prefill(ids, capture_taps);
                let r1 = pp.wait_all_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.prefill(ids),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::Prefill { ids: ids.to_vec() })?;
                let r0 = tp.rank0.prefill(ids);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.prefill(ids, capture_taps),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::Prefill {
                    ids: ids.to_vec(),
                    with_mtp: capture_taps,
                })?;
                let r0 = tp.rank0.prefill(ids, capture_taps);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Glimmer(r) => r.prefill(ids),
            Self::GlimmerTp1(r) => r.prefill(ids, capture_taps),
            Self::GlimmerTpN(g) => g.prefill(ids, capture_taps),
        }
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        match self {
            Self::InklingTp1(r) => r.step_logits(tok, pos),
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::StepLogits { tok, pos })?;
                let r0 = tp.rank0.step_logits(tok, pos);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => runner.step_logits(tok, pos),
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::StepLogits { tok, pos })?;
                let r0 = tp.rank0.step_logits(tok, pos);
                let r1 = tp.recv_peer_logits_vec();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let bufs = r1?;
                let (arg, mut l0) = r0?;
                for v in bufs {
                    l0.extend_from_slice(&v);
                }
                Ok((arg, l0))
            }
            Self::Qwen4Pp(pp) => {
                pp.send_all(|_, _| Q4PpCmd::StepLogits { tok, pos })?;
                let r0 = pp.lead.step_logits(tok, pos);
                let l1 = pp.wait_all_and_peer_logits();
                let (arg, mut l0) = r0?;
                l0.extend_from_slice(&l1?);
                Ok((arg, l0))
            }
            Self::FlintTp1(r) => r.step_logits(tok, pos),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::StepLogits { tok, pos })?;
                let r0 = tp.rank0.step_logits(tok, pos);
                let r1 = tp.wait_logits();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let l1 = r1?;
                let (arg, mut l0) = r0?;
                l0.extend_from_slice(&l1);
                Ok((arg, l0))
            }
            Self::Qwen35Tp1 { runner, .. } => runner.step_logits(tok, pos),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::StepLogits { tok, pos })?;
                let r0 = tp.rank0.step_logits(tok, pos);
                let r1 = tp.wait_logits();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let l1 = r1?;
                let (arg, mut l0) = r0?;
                l0.extend_from_slice(&l1);
                Ok((arg, l0))
            }
            Self::Glimmer(r) => r.step_logits(tok, pos),
            Self::GlimmerTp1(r) => r.step_logits(tok, pos),
            Self::GlimmerTpN(g) => g.step_logits(tok, pos),
        }
    }

    pub fn debug_read_captured_taps(&self, row: usize) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::InklingTp1(r) => r.debug_read_captured_taps(row),
            Self::InklingTpN(tp) => tp.rank0.debug_read_captured_taps(row),
            _ => Ok(Vec::new()),
        }
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        match self {
            Self::InklingTp1(r) => r.step_m1(tok, pos),
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::StepM1 { tok, pos })?;
                let r0 = tp.rank0.step_m1(tok, pos);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => runner.step_m1(tok, pos),
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::StepM1 { tok, pos })?;
                let r0 = tp.rank0.step_m1(tok, pos);
                let r1 = tp.wait_ok();
                r1?;
                r0
            }
            Self::Qwen4Pp(pp) => {
                pp.send_all(|_, _| Q4PpCmd::StepM1 { tok, pos })?;
                let r0 = pp.lead.step_m1(tok, pos);
                let r1 = pp.wait_all_ok();
                r1?;
                r0
            }
            Self::FlintTp1(r) => r.step_m1(tok, pos),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::StepM1 { tok, pos })?;
                let r0 = tp.rank0.step_m1(tok, pos);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.step_m1(tok, pos),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::StepM1 { tok, pos })?;
                let r0 = tp.rank0.step_m1(tok, pos);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Glimmer(r) => r.step_m1(tok, pos),
            Self::GlimmerTp1(r) => r.step_m1(tok, pos),
            Self::GlimmerTpN(g) => g.step_m1(tok, pos),
        }
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        match self {
            Self::InklingTp1(r) => r.eval_logits(ids),
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let r0 = tp.rank0.eval_logits(ids);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => runner.eval_local_logits(ids),
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let r0 = tp.rank0.eval_local_logits(ids);
                let r1 = tp.recv_peer_logits_vec();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let bufs = r1?;
                let (mut l0, hit) = r0?;
                for v in bufs {
                    l0.extend_from_slice(&v);
                }
                Ok((l0, hit))
            }
            Self::Qwen4Pp(pp) => {
                pp.send_all(|_, _| Q4PpCmd::EvalLogits { ids: ids.to_vec() })?;
                let r0 = pp.lead.eval_local_logits(ids);
                let l1 = pp.wait_all_and_peer_logits();
                let (mut l0, hit) = r0?;
                l0.extend_from_slice(&l1?);
                Ok((l0, hit))
            }
            Self::FlintTp1(r) => r.eval_local_logits(ids),
            Self::FlintTp2(tp) => {
                tp.send_rank1(FlRank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let r0 = tp.rank0.eval_local_logits(ids);
                let r1 = tp.wait_logits();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let l1 = r1?;
                let (mut l0, hit) = r0?;
                l0.extend_from_slice(&l1);
                Ok((l0, hit))
            }
            Self::Qwen35Tp1 { runner, .. } => runner.eval_local_logits(ids),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::EvalLogits { ids: ids.to_vec() })?;
                let r0 = tp.rank0.eval_local_logits(ids);
                let r1 = tp.wait_logits();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let l1 = r1?;
                let (mut l0, hit) = r0?;
                l0.extend_from_slice(&l1);
                Ok((l0, hit))
            }
            Self::Glimmer(r) => r.eval_logits(ids),
            Self::GlimmerTp1(r) => r.eval_logits(ids),
            Self::GlimmerTpN(g) => g.eval_logits(ids),
        }
    }

    pub fn eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        anyhow::ensure!(!suffixes.iter().any(|s| s.is_empty()), "empty suffix in eval_logits_batch");
        if let Self::InklingTp1(r) = self {
            return r.eval_logits_batch(prefix, suffixes);
        }
        if let Self::InklingTpN(tp) = self {
            if !tp.is_remote_tp() {
                tp.broadcast(Rank1Cmd::EvalLogitsBatch {
                    prefix: prefix.to_vec(),
                    suffixes: suffixes.iter().map(|s| s.to_vec()).collect(),
                })?;
                let r0 = tp.rank0.eval_logits_batch(prefix, suffixes);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                return r0;
            }
        }
        if let Self::FlintTp1(r) = self {
            return r.eval_logits_batch(prefix, suffixes);
        }
        if let Self::FlintTp2(tp) = self {
            if !tp.is_remote_tp() {
                tp.send_rank1(FlRank1Cmd::EvalLogitsBatch {
                    prefix: prefix.to_vec(),
                    suffixes: suffixes.iter().map(|s| s.to_vec()).collect(),
                })?;
                let r0 = tp.rank0.eval_logits_batch(prefix, suffixes);
                let r1 = tp.wait_logits_batch();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let l1_batch = r1?;
                let (mut l0_batch, hit) = r0?;
                for (l0, l1) in l0_batch.iter_mut().zip(l1_batch) {
                    l0.extend_from_slice(&l1);
                }
                return Ok((l0_batch, hit));
            }
        }
        if let Self::Qwen35Tp1 { runner, .. } = self {
            return runner.eval_logits_batch(prefix, suffixes);
        }
        if let Self::Qwen35Tp2(tp) = self {
            if !tp.is_remote_tp() {
                tp.send_rank1(Q35Rank1Cmd::EvalLogitsBatch {
                    prefix: prefix.to_vec(),
                    suffixes: suffixes.iter().map(|s| s.to_vec()).collect(),
                })?;
                let r0 = tp.rank0.eval_logits_batch(prefix, suffixes);
                let r1 = tp.wait_logits_batch();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let l1_batch = r1?;
                let (mut l0_batch, hit) = r0?;
                for (l0, l1) in l0_batch.iter_mut().zip(l1_batch) {
                    l0.extend_from_slice(&l1);
                }
                return Ok((l0_batch, hit));
            }
        }
        if let Self::Qwen4Tp1 { runner, .. } = self {
            return runner.eval_logits_batch(prefix, suffixes);
        }
        if let Self::Qwen4Tp2(tp) = self {
            if !tp.is_remote_tp() {
                tp.send_peers(Q4Rank1Cmd::EvalLogitsBatch {
                    prefix: prefix.to_vec(),
                    suffixes: suffixes.iter().map(|s| s.to_vec()).collect(),
                })?;
                let r0 = tp.rank0.eval_logits_batch(prefix, suffixes);
                let r1 = tp.recv_peer_logits_batch();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let peer_batches = r1?;
                let (mut l0_batch, hit) = r0?;
                for peer_batch in peer_batches {
                    for (l0, lp) in l0_batch.iter_mut().zip(peer_batch) {
                        l0.extend_from_slice(&lp);
                    }
                }
                return Ok((l0_batch, hit));
            }
        }
        if let Self::Glimmer(r) = self {
            return r.eval_logits_batch_with_cached(prefix, suffixes);
        }
        if let Self::GlimmerTp1(r) = self {
            return r.eval_logits_batch(prefix, suffixes);
        }
        if let Self::GlimmerTpN(g) = self {
            return g.eval_logits_batch(prefix, suffixes);
        }
        let mut out = Vec::with_capacity(suffixes.len());
        let mut total_cached = 0usize;
        for suf in suffixes {
            let mut full = Vec::with_capacity(prefix.len() + suf.len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suf);
            let (logits, hit) = self.eval_logits(&full)?;
            total_cached += hit;
            out.push(logits);
        }
        Ok((out, total_cached))
    }

    pub fn eval_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        match self {
            Self::InklingTp1(r) => r.eval_logits_mm(segs),
            Self::InklingTpN(tp) => {
                let owned = own_segments(segs);
                tp.broadcast(Rank1Cmd::EvalLogitsMm { segs: owned })?;
                let r0 = tp.rank0.eval_logits_mm(segs);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => runner.eval_local_logits_mm(segs),
            Self::Qwen4Tp2(tp) => {
                let owned = own_segments(segs);
                tp.send_peers(Q4Rank1Cmd::EvalLogitsMm { segs: owned })?;
                let r0 = tp.rank0.eval_local_logits_mm(segs);
                let r1 = tp.recv_peer_logits_vec();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let bufs = r1?;
                let (mut l0, hit) = r0?;
                for v in bufs {
                    l0.extend_from_slice(&v);
                }
                Ok((l0, hit))
            }
            Self::Qwen4Pp(pp) => {
                let owned = own_segments(segs);
                pp.send_all(|_, _| Q4PpCmd::EvalLogitsMm { segs: owned.clone() })?;
                let (mut l0, hit) = pp.lead.eval_local_logits_mm(segs)?;
                let l1 = pp.wait_all_and_peer_logits()?;
                l0.extend_from_slice(&l1);
                Ok((l0, hit))
            }
            Self::Qwen35Tp1 { runner, .. } => runner.eval_local_logits_mm(segs),
            Self::Qwen35Tp2(tp) => {
                let owned = own_segments(segs);
                tp.send_rank1(Q35Rank1Cmd::EvalLogitsMm { segs: owned })?;
                let r0 = tp.rank0.eval_local_logits_mm(segs);
                let r1 = tp.wait_logits();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                let l1 = r1?;
                let (mut l0, hit) = r0?;
                l0.extend_from_slice(&l1);
                Ok((l0, hit))
            }
            Self::FlintTp1(_) | Self::FlintTp2(_) => {
                bail!("multimodal vision input is not supported by Flint")
            }
            Self::Glimmer(r) => r.eval_logits_mm(segs),
            Self::GlimmerTp1(r) => r.eval_logits_mm(segs),
            Self::GlimmerTpN(g) => g.eval_logits_mm(segs),
        }
    }

    pub fn chat_stream_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
        match self {
            Self::InklingTp1(r) => r.generate_stream_mm(segs, max_new, sample, sink),
            Self::InklingTpN(tp) => {
                let owned = own_segments(segs);
                let (epoch, gate) = tp.next_gate();
                tp.broadcast(Rank1Cmd::GenerateMm {
                    segs: owned,
                    max_new,
                    sample: sample.map(|(c, s)| (*c, s)),
                    epoch,
                    gate: Arc::clone(&gate),
                })?;
                let mut seq = 0u64;
                let comm_ref = &tp.comm;
                let r0 = tp.rank0.generate_stream_mm(segs, max_new, sample, &mut |t| {
                    if let crate::tp::InklingTpComm::Tp2(c) = comm_ref {
                        if c.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                            return false;
                        }
                    }
                    let ok = sink(t);
                    seq += 1;
                    gate.publish(seq, ok);
                    ok
                });
                if r0.is_err() {
                    gate.abort();
                    if tp.is_rdma_aborted() {
                        tp.abort_remote_transport();
                    }
                }
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = runner.generate_stream_mm(segs, max_new, sample, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
            Self::Qwen4Tp2(tp) => {
                let owned = own_segments(segs);
                let mut out = Vec::with_capacity(max_new.min(256));
                if greedy {
                    let (epoch, gate) = tp.next_gate();
                    tp.send_peers(Q4Rank1Cmd::GenerateMmGreedy {
                        segs: owned,
                        max_new,
                        epoch,
                        gate: Arc::clone(&gate),
                    })?;
                    let mut seq = 0u64;
                    let comm_ref = &tp.comm;
                    let r0 = tp.rank0.generate_stream_mm(segs, max_new, None, &mut |t| {
                        if comm_ref.is_rdma_aborted() {
                            return false;
                        }
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    if r0.is_err() {
                        gate.abort();
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    Ok((out, r0?))
                } else {
                    let (sc, seed) = sample.unwrap();
                    let mut rng = seed.max(1);
                    let mut stats = CudaSpecStats::default();
                    let t0 = std::time::Instant::now();
                    tp.send_peers(Q4Rank1Cmd::PrefillMm { segs: owned })?;
                    let r0 = tp.rank0.prefill_mm(segs);
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    let _ = r0?;
                    let mut logits = tp.read_full_logits()?;
                    let mut pp = model::sample::PresencePenalty::new(sc.presence_penalty, logits.len());
                    let mut next = sample_host_logits_with_presence(&mut logits, sc, &mut rng, &pp);
                    pp.record(next);
                    stats.prefill_secs = t0.elapsed().as_secs_f64();
                    let mut pos = tp.rank0.pos();
                    for i in 0..max_new {
                        out.push(next);
                        if !sink(next) || i + 1 >= max_new || pos >= tp.rank0.ctx_cap {
                            break;
                        }
                        let tv = std::time::Instant::now();
                        tp.send_peers(Q4Rank1Cmd::StepLogits { tok: next, pos })?;
                        let r0 = tp.rank0.step_logits(next, pos);
                        let r1 = tp.recv_peer_logits_vec();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        let bufs = r1?;
                        let (_, mut l0) = r0?;
                        for v in bufs {
                            l0.extend_from_slice(&v);
                        }
                        next = sample_host_logits_with_presence(&mut l0, sc, &mut rng, &pp);
                        pp.record(next);
                        stats.verify_secs += tv.elapsed().as_secs_f64();
                        stats.rounds += 1;
                        pos += 1;
                    }
                    Ok((out, stats))
                }
            }
            Self::Qwen4Pp(pp) => {
                let owned = own_segments(segs);
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut stats = CudaSpecStats::default();
                let mut rng = sample.map(|(_, s)| s.max(1)).unwrap_or(1);
                let t0 = std::time::Instant::now();
                pp.send_all(|_, _| Q4PpCmd::PrefillMm { segs: owned.clone() })?;
                let (mut next, _) = pp.lead.prefill_mm(segs)?;
                pp.wait_all_ok()?;
                let mut pp_pen = model::sample::PresencePenalty::new(
                    sample.map_or(0.0, |(sc, _)| sc.presence_penalty),
                    pp.lead.full_cfg.vocab_size as usize,
                );
                if !greedy {
                    let sc = sample.unwrap().0;
                    pp.send_all(|_, _| Q4PpCmd::ReadLocalLogits)?;
                    let mut l0 = pp.lead.read_local_logits()?;
                    l0.extend_from_slice(&pp.wait_all_and_peer_logits()?);
                    next = sample_host_logits_with_presence(&mut l0, sc, &mut rng, &pp_pen);
                }
                pp_pen.record(next);
                stats.prefill_secs = t0.elapsed().as_secs_f64();
                let mut pos = pp.lead.pos();
                for i in 0..max_new {
                    out.push(next);
                    if !sink(next) || i + 1 >= max_new || pos >= pp.lead.ctx_cap {
                        break;
                    }
                    let tv = std::time::Instant::now();
                    if greedy {
                        pp.send_all(|_, _| Q4PpCmd::StepM1 { tok: next, pos })?;
                        next = pp.lead.step_m1(next, pos)?;
                        pp.wait_all_ok()?;
                    } else {
                        let sc = sample.unwrap().0;
                        pp.send_all(|_, _| Q4PpCmd::StepLogits { tok: next, pos })?;
                        let (_, mut l0) = pp.lead.step_logits(next, pos)?;
                        l0.extend_from_slice(&pp.wait_all_and_peer_logits()?);
                        next = sample_host_logits_with_presence(&mut l0, sc, &mut rng, &pp_pen);
                    }
                    pp_pen.record(next);
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                }
                Ok((out, stats))
            }
            Self::Qwen35Tp1 { runner, .. } => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = runner.generate_stream_mm(segs, max_new, sample, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
            Self::Qwen35Tp2(tp) => {
                let owned = own_segments(segs);
                let mut out = Vec::with_capacity(max_new.min(256));
                if greedy {
                    let (epoch, gate) = tp.next_gate();
                    tp.send_rank1(Q35Rank1Cmd::GenerateMmGreedy {
                        segs: owned,
                        max_new,
                        epoch,
                        gate: Arc::clone(&gate),
                    })?;
                    let mut seq = 0u64;
                    let r0 = tp.rank0.generate_stream_mm(segs, max_new, None, &mut |t| {
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    if r0.is_err() {
                        gate.abort();
                        if tp.is_rdma_aborted() {
                            tp.abort_remote_transport();
                        }
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    Ok((out, r0?))
                } else {
                    let (sc, seed) = sample.unwrap();
                    let mut rng = seed.max(1);
                    let mut stats = CudaSpecStats::default();
                    let t0 = std::time::Instant::now();
                    tp.send_rank1(Q35Rank1Cmd::PrefillMm { segs: owned })?;
                    let r0 = tp.rank0.prefill_mm(segs);
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    let _ = r0?;
                    let mut logits = tp.read_full_logits()?;
                    let mut pp = model::sample::PresencePenalty::new(sc.presence_penalty, logits.len());
                    let mut next = sample_host_logits_with_presence(&mut logits, sc, &mut rng, &pp);
                    pp.record(next);
                    stats.prefill_secs = t0.elapsed().as_secs_f64();
                    let mut pos = tp.rank0.pos();
                    for i in 0..max_new {
                        out.push(next);
                        if !sink(next) || i + 1 >= max_new || pos >= tp.rank0.ctx_cap {
                            break;
                        }
                        let tv = std::time::Instant::now();
                        tp.send_rank1(Q35Rank1Cmd::StepLogits { tok: next, pos })?;
                        let r0 = tp.rank0.step_logits(next, pos);
                        let r1 = tp.wait_logits();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        let l1 = r1?;
                        let (_, mut l0) = r0?;
                        l0.extend_from_slice(&l1);
                        next = sample_host_logits_with_presence(&mut l0, sc, &mut rng, &pp);
                        pp.record(next);
                        stats.verify_secs += tv.elapsed().as_secs_f64();
                        stats.rounds += 1;
                        pos += 1;
                    }
                    Ok((out, stats))
                }
            }
            Self::FlintTp1(_) | Self::FlintTp2(_) => {
                bail!("multimodal vision input is not supported by Flint")
            }
            Self::Glimmer(r) => r.chat_stream_mm(segs, max_new, sample, sink),
            Self::GlimmerTp1(r) => r.chat_stream_mm(segs, max_new, sample, sink),
            Self::GlimmerTpN(g) => g.chat_stream_mm(segs, max_new, sample, sink),
        }
    }

    /// Attributed prefix lookup report from the most recent `chat_stream` / `eval_logits` / `prime_prefix`.
    pub fn last_prefix_report(&self) -> prefix_cache::PrefixReport {
        match self {
            Self::InklingTp1(r) => r.last_prefix_report().clone(),
            Self::InklingTpN(tp) => tp.rank0.last_prefix_report().clone(),
            Self::Qwen4Tp1 { runner, .. } => runner.last_prefix_report().clone(),
            Self::Qwen4Tp2(tp) => tp.rank0.last_prefix_report().clone(),
            Self::Qwen4Pp(pp) => pp.lead.last_prefix_report().clone(),
            Self::FlintTp1(r) => r.last_prefix_report().clone(),
            Self::FlintTp2(tp) => tp.rank0.last_prefix_report().clone(),
            Self::Qwen35Tp1 { runner, .. } => runner.last_prefix_report().clone(),
            Self::Qwen35Tp2(tp) => tp.rank0.last_prefix_report().clone(),
            Self::Glimmer(_) | Self::GlimmerTp1(_) | Self::GlimmerTpN(_) => prefix_cache::PrefixReport::default(),
        }
    }

    /// Tokens restored from the GPU prefix cache by the most recent `chat_stream` call.
    pub fn last_prefix_hit(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.last_prefix_hit(),
            Self::InklingTpN(tp) => tp.rank0.last_prefix_hit(),
            Self::Qwen4Tp1 { runner, .. } => runner.last_prefix_hit,
            Self::Qwen4Tp2(tp) => tp.rank0.last_prefix_hit,
            Self::Qwen4Pp(pp) => pp.lead.last_prefix_hit,
            Self::FlintTp1(r) => r.last_prefix_hit,
            Self::FlintTp2(tp) => tp.rank0.last_prefix_hit,
            Self::Qwen35Tp1 { runner, .. } => runner.last_prefix_hit,
            Self::Qwen35Tp2(tp) => tp.rank0.last_prefix_hit,
            Self::Glimmer(r) => r.last_prefix_hit(),
            Self::GlimmerTp1(r) => r.last_prefix_hit,
            Self::GlimmerTpN(g) => g.last_prefix_hit,
        }
    }

    pub fn n_embd(&self) -> usize {
        match self {
            Self::InklingTp1(r) => r.cfg.text.hidden_size,
            Self::InklingTpN(tp) => tp.rank0.cfg.text.hidden_size,
            Self::Qwen4Tp1 { runner, .. } => runner.full_cfg.n_embd as usize,
            Self::Qwen4Tp2(tp) => tp.rank0.full_cfg.n_embd as usize,
            Self::Qwen4Pp(pp) => pp.lead.full_cfg.n_embd as usize,
            Self::FlintTp1(r) => r.full_cfg.n_embd as usize,
            Self::FlintTp2(tp) => tp.rank0.full_cfg.n_embd as usize,
            Self::Qwen35Tp1 { runner, .. } => runner.full_cfg.n_embd as usize,
            Self::Qwen35Tp2(tp) => tp.rank0.full_cfg.n_embd as usize,
            Self::Glimmer(r) => r.cfg.n_embd as usize,
            Self::GlimmerTp1(r) => r.cfg.n_embd as usize,
            Self::GlimmerTpN(g) => g.cfg.n_embd as usize,
        }
    }

    /// Model's architectural / pre-training context window ceiling (as distinct from runtime `slot_ctx_cap()`).
    pub fn trained_ctx_len(&self) -> usize {
        match self {
            Self::InklingTp1(r) => {
                if r.cfg.text.model_max_length > 0 {
                    r.cfg.text.model_max_length
                } else {
                    262_144
                }
            }
            Self::InklingTpN(tp) => {
                if tp.rank0.cfg.text.model_max_length > 0 {
                    tp.rank0.cfg.text.model_max_length
                } else {
                    262_144
                }
            }
            Self::Qwen4Tp1 { runner, .. } => runner.full_cfg.ctx_len as usize,
            Self::Qwen4Tp2(tp) => tp.rank0.full_cfg.ctx_len as usize,
            Self::Qwen4Pp(pp) => pp.lead.full_cfg.ctx_len as usize,
            Self::FlintTp1(r) => r.full_cfg.max_ctx as usize,
            Self::FlintTp2(tp) => tp.rank0.full_cfg.max_ctx as usize,
            Self::Qwen35Tp1 { runner, .. } => runner.full_cfg.max_ctx as usize,
            Self::Qwen35Tp2(tp) => tp.rank0.full_cfg.max_ctx as usize,
            Self::Glimmer(r) => r.cfg.max_ctx as usize,
            Self::GlimmerTp1(r) => r.cfg.max_ctx as usize,
            Self::GlimmerTpN(g) => g.cfg.max_ctx as usize,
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
        self.chat_stream_with_prediction(ids, max_new, sample, None, &[], sink)
    }

    pub fn chat_stream_with_prediction(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        match self {
            Self::Glimmer(r) => {
                r.chat_stream_with_prediction(ids, max_new, sample, prediction_tokens, shadow_views, sink)
            }
            Self::InklingTp1(_) | Self::InklingTpN(_) => {
                self.reset()?;
                self.generate_stream(ids, max_new, sample, sink)
            }
            _ => {
                let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
                let is_q4_tp1 = matches!(self, Self::Qwen4Tp1 { .. });
                let use_mtp = self.has_mtp()
                    && (greedy
                        || (self.is_qwen4()
                            && sample.is_some_and(|(sc, _)| {
                                Qwen4Cuda::can_stochastic_mtp(sc)
                                    || crate::qwen4::can_gpu_row_sample(is_q4_tp1, 1, sc)
                            }))
                        || (self.is_qwen35() && sample.is_some()));
                let hit = self.restore_prefix_or_reset(ids, use_mtp)?;
                match self {
                    Self::Qwen4Tp1 { runner, .. } => {
                        runner.seed_prediction_before_prefill(ids, hit, prediction_tokens, shadow_views);
                    }
                    Self::Qwen4Tp2(tp) => {
                        tp.rank0.seed_prediction_before_prefill(ids, hit, prediction_tokens, shadow_views);
                    }
                    _ => {}
                }
                let suffix = &ids[hit..];
                let (out, mut stats) = match self {
                    Self::FlintTp1(r) => {
                        let mut out = Vec::with_capacity(max_new.min(256));
                        let st = r.generate_stream_with_burst(
                            suffix,
                            max_new,
                            sample,
                            prediction_tokens,
                            shadow_views,
                            &mut |t| {
                                out.push(t);
                                sink(t)
                            },
                        )?;
                        (out, st)
                    }
                    Self::Qwen35Tp1 { runner, n_draft }
                        if !greedy && runner.has_mtp && *n_draft > 0 && !runner.has_dflash() =>
                    {
                        let mut out = Vec::with_capacity(max_new.min(256));
                        let st = runner.generate_stream_mtp_sampled(
                            suffix,
                            max_new,
                            *n_draft,
                            sample,
                            &mut |t| {
                                out.push(t);
                                sink(t)
                            },
                        )?;
                        (out, st)
                    }
                    Self::Qwen35Tp1 { runner, n_draft } if !(greedy && runner.has_mtp && *n_draft > 0) => {
                        let mut out = Vec::with_capacity(max_new.min(256));
                        let st = runner.generate_stream_with_burst(
                            suffix,
                            max_new,
                            sample,
                            prediction_tokens,
                            shadow_views,
                            &mut |t| {
                                out.push(t);
                                sink(t)
                            },
                        )?;
                        (out, st)
                    }
                    Self::FlintTp2(tp)
                        if greedy
                            && !tp.rank0.has_dflash()
                            && !crate::runner::env_flag("LUNATIC_NO_BURST")
                            && model::suffix::suffix_enabled() =>
                    {
                        let (epoch, draft_sync) = tp.next_draft_sync();
                        if let Ok(mut g) = tp.active_draft_sync.lock() {
                            *g = Some(Arc::clone(&draft_sync));
                        }
                        tp.send_rank1(FlRank1Cmd::GenerateBurst {
                            ids: suffix.to_vec(),
                            max_new,
                            epoch,
                            draft_sync: Arc::clone(&draft_sync),
                        })?;
                        let mut out = Vec::with_capacity(max_new.min(256));
                        let comm_ref = &tp.comm;
                        let r0 = tp.rank0.generate_stream_burst_synced(
                            suffix,
                            max_new,
                            prediction_tokens,
                            shadow_views,
                            (&draft_sync, true),
                            &mut |t| {
                                if comm_ref.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                                    return false;
                                }
                                out.push(t);
                                sink(t)
                            },
                        );
                        if r0.is_err() || !draft_sync.is_remote() {
                            draft_sync.abort();
                            if r0.is_err() && tp.is_rdma_aborted() {
                                tp.abort_remote_transport();
                            }
                        }
                        if let Ok(mut g) = tp.active_draft_sync.lock() {
                            *g = None;
                        }
                        let r1 = tp.wait_ok();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        r1?;
                        (out, r0?)
                    }
                    Self::Qwen35Tp2(tp)
                        if greedy
                            && !tp.rank0.has_dflash()
                            && !(tp.rank0.has_mtp && tp.n_draft > 0 && prediction_tokens.is_none())
                            && tp.rank0.n_state_slots >= 5
                            && !crate::runner::env_flag("LUNATIC_NO_BURST")
                            && model::suffix::suffix_enabled() =>
                    {
                        let (epoch, draft_sync) = tp.next_draft_sync();
                        if let Ok(mut g) = tp.active_draft_sync.lock() {
                            *g = Some(Arc::clone(&draft_sync));
                        }
                        tp.send_rank1(Q35Rank1Cmd::GenerateBurst {
                            ids: suffix.to_vec(),
                            max_new,
                            epoch,
                            draft_sync: Arc::clone(&draft_sync),
                        })?;
                        let mut out = Vec::with_capacity(max_new.min(256));
                        let r0 = tp.rank0.generate_stream_burst_synced(
                            suffix,
                            max_new,
                            prediction_tokens,
                            shadow_views,
                            (&draft_sync, true),
                            &mut |t| {
                                out.push(t);
                                sink(t)
                            },
                        );
                        if r0.is_err() {
                            draft_sync.abort();
                            if tp.is_rdma_aborted() {
                                tp.abort_remote_transport();
                            }
                        }
                        if let Ok(mut g) = tp.active_draft_sync.lock() {
                            *g = None;
                        }
                        let r1 = tp.wait_ok();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        r1?;
                        (out, r0?)
                    }
                    _ => self.generate_stream(suffix, max_new, sample, sink)?,
                };
                stats.cached_tokens = hit;
                Ok((out, stats))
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
            Self::InklingTpN(tp) => {
                let (epoch, gate, draft_sync) = tp.next_sync_pair();
                if let Ok(mut g) = tp.active_draft_sync.lock() {
                    *g = Some(Arc::clone(&draft_sync));
                }
                tp.broadcast(Rank1Cmd::Generate {
                    ids: ids.to_vec(),
                    max_new,
                    sample: sample.map(|(c, s)| (*c, s)),
                    epoch,
                    gate: Arc::clone(&gate),
                    draft_sync: Arc::clone(&draft_sync),
                })?;
                let mut seq = 0u64;
                let comm_ref = &tp.comm;
                let r0 = tp.rank0.generate_stream_synced(
                    ids,
                    max_new,
                    sample,
                    Some((&draft_sync, true)),
                    &mut |t| {
                        if let crate::tp::InklingTpComm::Tp2(c) = comm_ref {
                            if c.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                                return false;
                            }
                        }
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    },
                );
                if r0.is_err() {
                    draft_sync.abort();
                    gate.abort();
                    if tp.is_rdma_aborted() {
                        tp.abort_remote_transport();
                    }
                }
                if let Ok(mut g) = tp.active_draft_sync.lock() {
                    *g = None;
                }
                let r1 = tp.wait_ok();
                if std::env::var_os("LUNATIC_LOG_DRAFT_SYNC").is_some() && draft_sync.mismatches() > 0 {
                    eprintln!("[TpInklingDraftSync] resolved {} rank0/rank1 draft mismatch(es)", draft_sync.mismatches());
                }
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, n_draft } => {
                let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
                let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut wrapped = |t: u32| -> bool {
                    out.push(t);
                    sink(t)
                };
                let stats = if !has_pp && runner.has_dflash() && runner.dflash_is_synced() {
                    if greedy {
                        runner.generate_stream_dflash(ids, max_new, &mut wrapped)?
                    } else {
                        runner.generate_stream_dflash_sampled(ids, max_new, sample, &mut wrapped)?
                    }
                } else if greedy && runner.has_mtp && *n_draft > 0 {
                    runner.generate_stream_mtp(ids, max_new, *n_draft, &mut wrapped)?
                } else if let Some((sc, seed)) = sample {
                    if !has_pp
                        && !greedy
                        && runner.has_mtp
                        && *n_draft > 0
                        && (crate::qwen4::can_gpu_row_sample(true, 1, sc) || Qwen4Cuda::can_stochastic_mtp(sc))
                    {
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
                let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                if !greedy {
                    let (cfg, seed) = sample.unwrap();
                    let stats = tp.generate_sampled(ids, max_new, cfg, seed, &mut |t| {
                        out.push(t);
                        sink(t)
                    })?;
                    return Ok((out, stats));
                }
                if tp.rank0.has_dflash() && tp.rank0.dflash_is_synced() {
                    let (epoch, gate, draft_sync) = tp.next_sync_pair();
                    if let Ok(mut g) = tp.active_draft_sync.lock() {
                        *g = Some(Arc::clone(&draft_sync));
                    }
                    tp.send_peers(Q4Rank1Cmd::GenerateDFlash {
                        ids: ids.to_vec(),
                        max_new,
                        sample: None,
                        epoch,
                        gate: Arc::clone(&gate),
                        draft_sync: Arc::clone(&draft_sync),
                    })?;
                    let mut seq = 0u64;
                    let comm_ref = &tp.comm;
                    let r0 = tp.rank0.generate_stream_dflash_synced(ids, max_new, Some((&draft_sync, true)), &mut |t| {
                        if comm_ref.is_rdma_aborted() {
                            return false;
                        }
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    if r0.is_err() || !draft_sync.is_remote() {
                        draft_sync.abort();
                    }
                    if let Ok(mut g) = tp.active_draft_sync.lock() {
                        *g = None;
                    }
                    if r0.is_err() {
                        gate.abort();
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    return Ok((out, r0?));
                }
                let use_mtp = tp.rank0.has_mtp && tp.n_draft > 0 && tp.rank0.mtp_is_synced();
                if use_mtp {
                    let (epoch, gate, draft_sync) = tp.next_sync_pair();
                    if let Ok(mut g) = tp.active_draft_sync.lock() {
                        *g = Some(Arc::clone(&draft_sync));
                    }
                    tp.send_peers(Q4Rank1Cmd::GenerateMtp {
                        ids: ids.to_vec(),
                        max_new,
                        n_draft: tp.n_draft,
                        epoch,
                        gate: Arc::clone(&gate),
                        draft_sync: Arc::clone(&draft_sync),
                    })?;
                    let mut seq = 0u64;
                    let comm_ref = &tp.comm;
                    let r0 = tp.rank0.generate_stream_mtp_synced(ids, max_new, tp.n_draft, Some((&draft_sync, true)), &mut |t| {
                        if comm_ref.is_rdma_aborted() {
                            return false;
                        }
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    if r0.is_err() || !draft_sync.is_remote() {
                        draft_sync.abort();
                    }
                    if let Ok(mut g) = tp.active_draft_sync.lock() {
                        *g = None;
                    }
                    if r0.is_err() {
                        gate.abort();
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    if std::env::var_os("LUNATIC_LOG_DRAFT_SYNC").is_some() && draft_sync.mismatches() > 0 {
                        eprintln!("[TpDraftSync] resolved {} rank0/rank1 draft mismatch(es)", draft_sync.mismatches());
                    }
                    Ok((out, r0?))
                } else {
                    let (epoch, gate) = tp.next_gate();
                    tp.send_peers(Q4Rank1Cmd::GenerateGreedy {
                        ids: ids.to_vec(),
                        max_new,
                        epoch,
                        gate: Arc::clone(&gate),
                    })?;
                    let mut seq = 0u64;
                    let comm_ref = &tp.comm;
                    let r0 = tp.rank0.generate_stream(ids, max_new, None, &mut |t| {
                        if comm_ref.is_rdma_aborted() {
                            return false;
                        }
                        out.push(t);
                        let ok = sink(t);
                        seq += 1;
                        gate.publish(seq, ok);
                        ok
                    });
                    if r0.is_err() {
                        gate.abort();
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    Ok((out, r0?))
                }
            }
            Self::Qwen4Pp(pp) => {
                let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
                let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
                let use_mtp = !has_pp
                    && pp.lead.has_mtp
                    && pp.n_draft > 0
                    && pp.lead.mtp_is_synced()
                    && (greedy || sample.is_some_and(|(sc, _)| Qwen4Cuda::can_stochastic_mtp(sc)));
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut wrapped = |t: u32| -> bool {
                    out.push(t);
                    sink(t)
                };
                let stats = if use_mtp {
                    pp.generate_mtp(ids, max_new, sample, &mut wrapped)?
                } else {
                    pp.generate_plain(ids, max_new, sample, &mut wrapped)?
                };
                Ok((out, stats))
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
                let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
                let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                let can_sampled_df = !greedy && !has_pp && matches!(tp.peer, FlRank1Link::Local { .. });
                if (greedy || can_sampled_df) && tp.rank0.has_dflash() && !crate::runner::env_flag("LUNATIC_NO_DFLASH") {
                    let (epoch, draft_sync) = tp.next_draft_sync();
                    if let Ok(mut g) = tp.active_draft_sync.lock() {
                        *g = Some(Arc::clone(&draft_sync));
                    }
                    tp.send_rank1(FlRank1Cmd::GenerateDFlash {
                        ids: ids.to_vec(),
                        max_new,
                        epoch,
                        sample: if greedy { None } else { sample.map(|(c, s)| (*c, s)) },
                        draft_sync: Arc::clone(&draft_sync),
                    })?;
                    let comm_ref = &tp.comm;
                    let r0 = tp.rank0.generate_stream_dflash_synced_ex(
                        ids,
                        max_new,
                        if greedy { None } else { sample },
                        (&draft_sync, true),
                        &mut |t| {
                            if comm_ref.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                                return false;
                            }
                            out.push(t);
                            sink(t)
                        },
                    );
                    if r0.is_err() || !draft_sync.is_remote() {
                        draft_sync.abort();
                        if r0.is_err() && tp.is_rdma_aborted() {
                            tp.abort_remote_transport();
                        }
                    }
                    if let Ok(mut g) = tp.active_draft_sync.lock() {
                        *g = None;
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    return Ok((out, r0?));
                }
                if !greedy {
                    let (cfg, seed) = sample.unwrap();
                    let stats = tp.generate_sampled(ids, max_new, cfg, seed, &mut |t| {
                        out.push(t);
                        sink(t)
                    })?;
                    return Ok((out, stats));
                }
                let (epoch, gate) = tp.next_gate();
                tp.send_rank1(FlRank1Cmd::GenerateGreedy {
                    ids: ids.to_vec(),
                    max_new,
                    epoch,
                    gate: Arc::clone(&gate),
                })?;
                let mut seq = 0u64;
                let comm_ref = &tp.comm;
                let r0 = tp.rank0.generate_stream(ids, max_new, None, &mut |t| {
                    if comm_ref.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                        return false;
                    }
                    out.push(t);
                    let ok = sink(t);
                    seq += 1;
                    gate.publish(seq, ok);
                    ok
                });
                if r0.is_err() {
                    gate.abort();
                    if tp.is_rdma_aborted() {
                        tp.abort_remote_transport();
                    }
                }
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                Ok((out, r0?))
            }
            Self::Qwen35Tp1 { runner, n_draft } => {
                let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
                let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut wrapped = |t: u32| -> bool {
                    out.push(t);
                    sink(t)
                };
                let stats = if greedy && runner.has_mtp && *n_draft > 0 {
                    runner.generate_stream_mtp(ids, max_new, *n_draft, &mut wrapped)?
                } else if !has_pp && !greedy && runner.has_mtp && *n_draft > 0 && !runner.has_dflash() {
                    runner.generate_stream_mtp_sampled(ids, max_new, *n_draft, sample, &mut wrapped)?
                } else {
                    runner.generate_stream(ids, max_new, sample, &mut wrapped)?
                };
                Ok((out, stats))
            }
            Self::Qwen35Tp2(tp) => {
                let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
                let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
                let mut out = Vec::with_capacity(max_new.min(256));
                if !greedy {
                    let (cfg, seed) = sample.unwrap();
                    if !has_pp
                        && matches!(tp.peer, Q35Rank1Link::Local { .. })
                        && tp.rank0.has_dflash()
                        && !crate::runner::env_flag("LUNATIC_NO_DFLASH")
                    {
                        let draft_sync = Arc::new(crate::qwen4::TpDraftSync::new());
                        tp.send_rank1(Q35Rank1Cmd::GenerateDFlashSampled {
                            ids: ids.to_vec(),
                            max_new,
                            sample: (*cfg, seed),
                            draft_sync: Arc::clone(&draft_sync),
                        })?;
                        let r0 = tp.rank0.generate_stream_dflash_synced_ex(
                            ids,
                            max_new,
                            Some((cfg, seed)),
                            (&draft_sync, true),
                            &mut |t| {
                                out.push(t);
                                sink(t)
                            },
                        );
                        draft_sync.abort();
                        let r1 = tp.wait_ok();
                        r1?;
                        return Ok((out, r0?));
                    }
                    let stats = tp.generate_sampled(ids, max_new, cfg, seed, &mut |t| {
                        out.push(t);
                        sink(t)
                    })?;
                    return Ok((out, stats));
                }
                if tp.rank0.has_dflash() && !crate::runner::env_flag("LUNATIC_NO_DFLASH") {
                    let (epoch, tree_sync) = tp.next_tree_sync();
                    if let Ok(mut g) = tp.active_tree_sync.lock() {
                        *g = Some(Arc::clone(&tree_sync));
                    }
                    tp.send_rank1(Q35Rank1Cmd::GenerateDFlash {
                        ids: ids.to_vec(),
                        max_new,
                        epoch,
                        tree_sync: Arc::clone(&tree_sync),
                    })?;
                    let r0 = tp.rank0.generate_stream_dflash_tree_synced(
                        ids,
                        max_new,
                        (&tree_sync, true),
                        &mut |t| {
                            out.push(t);
                            sink(t)
                        },
                    );
                    if r0.is_err() {
                        tree_sync.abort();
                        if tp.is_rdma_aborted() {
                            tp.abort_remote_transport();
                        }
                    }
                    if let Ok(mut g) = tp.active_tree_sync.lock() {
                        *g = None;
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    return Ok((out, r0?));
                }
                let (epoch, gate) = tp.next_gate();
                let use_mtp = tp.rank0.has_mtp && tp.n_draft > 0;
                if use_mtp {
                    tp.send_rank1(Q35Rank1Cmd::GenerateMtp {
                        ids: ids.to_vec(),
                        max_new,
                        n_draft: tp.n_draft,
                        epoch,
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
                    if r0.is_err() {
                        gate.abort();
                        if tp.is_rdma_aborted() {
                            tp.abort_remote_transport();
                        }
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    Ok((out, r0?))
                } else {
                    tp.send_rank1(Q35Rank1Cmd::GenerateGreedy {
                        ids: ids.to_vec(),
                        max_new,
                        epoch,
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
                    if r0.is_err() {
                        gate.abort();
                        if tp.is_rdma_aborted() {
                            tp.abort_remote_transport();
                        }
                    }
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    Ok((out, r0?))
                }
            }
            Self::Glimmer(r) => r.generate_stream(ids, max_new, sample, sink),
            Self::GlimmerTp1(r) => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = r.generate_stream(ids, max_new, sample, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
            Self::GlimmerTpN(g) => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = g.generate_stream(ids, max_new, sample, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
        }
    }

    pub fn generate_stream_plain_qwen4(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        self.generate_stream_plain_qwen4_sampled(ids, max_new, None, sink)
    }

    pub fn generate_stream_plain_qwen4_sampled(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        match self {
            Self::Qwen4Tp1 { runner, .. } => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = runner.generate_stream(ids, max_new, sample, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
            Self::Qwen4Tp2(tp) => {
                let (epoch, gate) = tp.next_gate();
                tp.send_peers(Q4Rank1Cmd::GenerateGreedy {
                    ids: ids.to_vec(),
                    max_new,
                    epoch,
                    gate: Arc::clone(&gate),
                })?;
                let mut out = Vec::with_capacity(max_new.min(256));
                let mut seq = 0u64;
                let comm_ref = &tp.comm;
                let r0 = tp.rank0.generate_stream(ids, max_new, None, &mut |t| {
                    if comm_ref.is_rdma_aborted() {
                        return false;
                    }
                    out.push(t);
                    let ok = sink(t);
                    seq += 1;
                    gate.publish(seq, ok);
                    ok
                });
                if r0.is_err() {
                    gate.abort();
                }
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                Ok((out, r0?))
            }
            Self::Qwen4Pp(pp) => {
                let mut out = Vec::with_capacity(max_new.min(256));
                let stats = pp.generate_plain(ids, max_new, None, &mut |t| {
                    out.push(t);
                    sink(t)
                })?;
                Ok((out, stats))
            }
            _ => self.generate_stream(ids, max_new, None, sink),
        }
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        match self {
            Self::InklingTp1(r) => r.reset_seq_slot(slot),
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::ResetSeqSlot { slot })?;
                let r0 = tp.rank0.reset_seq_slot(slot);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.reset_seq_slot(slot),
            Self::Qwen35Tp2(tp) => {
                tp.send_rank1(Q35Rank1Cmd::ResetSeqSlot { slot })?;
                let r0 = tp.rank0.reset_seq_slot(slot);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen4Tp1 { runner, .. } => runner.reset_seq_slot(slot),
            Self::Qwen4Tp2(tp) => {
                tp.send_peers(Q4Rank1Cmd::ResetSeqSlot { slot })?;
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
            Self::InklingTpN(tp) => {
                let owned: Vec<(usize, Vec<u32>, Option<(CudaSampleCfg, u64)>)> = reqs
                    .iter()
                    .map(|(sl, ids, cs)| (*sl, ids.to_vec(), *cs))
                    .collect();
                tp.broadcast(Rank1Cmd::PrefillRagged { reqs: owned })?;
                let r0 = tp.rank0.prefill_ragged_slots(reqs);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.prefill_ragged_slots(reqs),
            Self::Qwen35Tp2(tp) => {
                let mut out = Vec::with_capacity(reqs.len());
                let mut hits = Vec::with_capacity(reqs.len());
                for &(slot, ids, sample) in reqs {
                    let sampled = sample.filter(|(c, _)| c.temp > 0.0);
                    let need_logits = sampled.is_some();
                    tp.send_rank1(Q35Rank1Cmd::PrefillSlot {
                        slot,
                        ids: ids.to_vec(),
                        need_logits,
                    })?;
                    if let Some((cfg, seed)) = sampled {
                        let r0 = tp.rank0.prefill_slot_local_logits(slot, ids);
                        let l1 = tp.wait_logits();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        let l1 = l1?;
                        let mut full = r0?;
                        full.extend_from_slice(&l1);
                        let full_v = tp.rank0.full_cfg.vocab_size as usize;
                        if full.len() > full_v {
                            full.truncate(full_v);
                        }
                        let mut rng = seed.max(1);
                        out.push(crate::runner::sample_host_logits(&full, &cfg, &mut rng));
                    } else {
                        let r0 = tp.rank0.prefill_batched_slot(slot, ids);
                        let r1 = tp.wait_ok();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        r1?;
                        out.push(r0?);
                    }
                    hits.push(tp.rank0.last_batch_prefix_hit());
                }
                tp.rank0.set_last_batch_prefix_hits(hits);
                Ok(out)
            }
            Self::Qwen4Tp1 { runner, .. } => runner.prefill_ragged_slots(reqs),
            Self::Qwen4Tp2(tp) => {
                let mut out = Vec::with_capacity(reqs.len());
                let mut hits = Vec::with_capacity(reqs.len());
                for &(slot, ids, sample) in reqs {
                    let sampled = sample.filter(|(c, _)| c.temp > 0.0);
                    let need_logits = sampled.is_some();
                    tp.send_peers(Q4Rank1Cmd::PrefillSlot {
                        slot,
                        ids: ids.to_vec(),
                        need_logits,
                    })?;
                    if let Some((cfg, seed)) = sampled {
                        let r0 = tp.rank0.prefill_slot_local_logits(slot, ids);
                        let r1 = tp.recv_peer_logits_vec();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        let bufs = r1?;
                        let mut full = r0?;
                        for v in bufs {
                            full.extend_from_slice(&v);
                        }
                        let mut rng = seed.max(1);
                        out.push(crate::runner::sample_host_logits(&full, &cfg, &mut rng));
                    } else {
                        let r0 = tp.rank0.prefill_slot(slot, ids);
                        let r1 = tp.wait_ok();
                        if tp.is_rdma_aborted() {
                            return Err(tp.rdma_lost_err());
                        }
                        r1?;
                        out.push(r0?);
                    }
                    hits.push(tp.rank0.last_batch_prefix_hit());
                }
                tp.rank0.set_last_batch_prefix_hits(hits);
                Ok(out)
            }
            _ => bail!("multi-slot ragged prefill is only supported on InklingCuda, Qwen35Cuda and Qwen4 GGUF (TP=1/2/4)"),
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
            Self::InklingTpN(tp) => {
                tp.broadcast(Rank1Cmd::StepBatched {
                    slots: slots.to_vec(),
                    toks: toks.to_vec(),
                    pos: pos.to_vec(),
                    samp: samp.to_vec(),
                })?;
                let r0 = tp.rank0.step_batched_slots(slots, toks, pos, samp);
                let r1 = tp.wait_ok();
                if tp.is_rdma_aborted() {
                    return Err(tp.rdma_lost_err());
                }
                r1?;
                r0
            }
            Self::Qwen35Tp1 { runner, .. } => runner.step_batched_slots(slots, toks, pos, samp),
            Self::Qwen35Tp2(tp) => {
                let any_sampled = samp.iter().any(|s| s.is_some_and(|(c, _)| c.temp > 0.0));
                tp.send_rank1(Q35Rank1Cmd::StepBatchedSlots {
                    slots: slots.to_vec(),
                    toks: toks.to_vec(),
                    pos: pos.to_vec(),
                    need_logits: any_sampled,
                })?;
                if !any_sampled {
                    let greedy_none = vec![None; slots.len()];
                    let r0 = tp.rank0.step_batched_slots(slots, toks, pos, &greedy_none);
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    r0
                } else {
                    let b = slots.len();
                    let r0 = tp.rank0.step_batched_slots_local_logits(slots, toks, pos);
                    let r1 = tp.wait_logits();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    let l1 = r1?;
                    let l0 = r0?;
                    let lv0 = l0.len() / b;
                    let lv1 = l1.len() / b;
                    let full_v = tp.rank0.full_cfg.vocab_size as usize;
                    let mut row_buf = Vec::with_capacity(full_v);
                    let mut out = Vec::with_capacity(b);
                    for bi in 0..b {
                        row_buf.clear();
                        row_buf.extend_from_slice(&l0[bi * lv0..(bi + 1) * lv0]);
                        row_buf.extend_from_slice(&l1[bi * lv1..(bi + 1) * lv1]);
                        if row_buf.len() > full_v {
                            row_buf.truncate(full_v);
                        }
                        let tok = match samp[bi].filter(|(c, _)| c.temp > 0.0) {
                            Some((cfg, seed)) => {
                                let mut rng = seed.max(1);
                                crate::runner::sample_host_logits(&row_buf, &cfg, &mut rng)
                            }
                            None => row_buf
                                .iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map(|(i, _)| i as u32)
                                .unwrap_or(0),
                        };
                        out.push(tok);
                    }
                    Ok(out)
                }
            }
            Self::Qwen4Tp1 { runner, .. } => runner.step_batched_slots(slots, toks, pos, samp),
            Self::Qwen4Tp2(tp) => {
                let any_sampled = samp.iter().any(|s| s.is_some_and(|(c, _)| c.temp > 0.0));
                tp.send_peers(Q4Rank1Cmd::StepBatched {
                    slots: slots.to_vec(),
                    toks: toks.to_vec(),
                    pos: pos.to_vec(),
                    need_logits: any_sampled,
                })?;
                if !any_sampled {
                    let greedy_none = vec![None; slots.len()];
                    let r0 = tp.rank0.step_batched_slots(slots, toks, pos, &greedy_none);
                    let r1 = tp.wait_ok();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    r1?;
                    r0
                } else {
                    let b = slots.len();
                    let r0 = tp.rank0.step_batched_slots_local_logits(slots, toks, pos);
                    let r1 = tp.recv_peer_logits_vec();
                    if tp.is_rdma_aborted() {
                        return Err(tp.rdma_lost_err());
                    }
                    let peer_bufs = r1?;
                    let l0 = r0?;
                    let lv0 = l0.len() / b;
                    let full_v = tp.rank0.full_cfg.vocab_size as usize;
                    let mut row_buf = Vec::with_capacity(full_v);
                    let mut out = Vec::with_capacity(b);
                    for bi in 0..b {
                        row_buf.clear();
                        row_buf.extend_from_slice(&l0[bi * lv0..(bi + 1) * lv0]);
                        for pv in &peer_bufs {
                            let plv = pv.len() / b;
                            row_buf.extend_from_slice(&pv[bi * plv..(bi + 1) * plv]);
                        }
                        if row_buf.len() > full_v {
                            row_buf.truncate(full_v);
                        }
                        let tok = match samp[bi].filter(|(c, _)| c.temp > 0.0) {
                            Some((cfg, seed)) => {
                                let mut rng = seed.max(1);
                                crate::runner::sample_host_logits(&row_buf, &cfg, &mut rng)
                            }
                            None => row_buf
                                .iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map(|(i, _)| i as u32)
                                .unwrap_or(0),
                        };
                        out.push(tok);
                    }
                    Ok(out)
                }
            }
            _ => bail!("multi-slot batched decode is only supported on InklingCuda, Qwen35Cuda and Qwen4 GGUF (TP=1/2/4)"),
        }
    }
    /// Synchronously tears down any remote cluster worker (up to 5 s) and aborts RDMA proxy/mailbox.
    pub fn shutdown_cluster(&mut self) {
        match self {
            Self::Qwen4Tp2(tp) => tp.shutdown_cluster(),
            Self::Qwen35Tp2(tp) => tp.shutdown_cluster(),
            Self::FlintTp2(tp) => tp.shutdown_cluster(),
            Self::InklingTpN(tp) => tp.shutdown_cluster(),
            Self::Glimmer(g) => g.shutdown_cluster(),
            Self::GlimmerTpN(g) => g.shutdown_cluster(),
            _ => {}
        }
    }
}

// ======================= HF Qwen4 NVFP4 + DFlash2 TP=2 Lockstep Coordinator =======================

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Q4HfClusterOpts {
    load_mtp: bool,
    qwen4_nvfp4_moe: bool,
    fp8_dense_in: bool,
    mxfp8_wo: bool,
    fp8_unembed: bool,
    fp8_mtp: bool,
    kv_fp8: bool,
    fp8_prefill_attn_auto: bool,
    adaptive_spec: bool,
    host_kv_mode: u8,
    peer_has_df2: bool,
    state_is_bf16: bool,
    per_rank_host_kv_budget: usize,
    slot_stride_elems: usize,
    syncs_per_step: i32,
}

impl Q4HfClusterOpts {
    fn encode_host_kv_mode(m: crate::runtime::HostKvMode) -> u8 {
        match m {
            crate::runtime::HostKvMode::Auto => 0,
            crate::runtime::HostKvMode::ForceOn => 1,
            crate::runtime::HostKvMode::ForceOff => 2,
        }
    }

    fn decode_host_kv_mode(v: u8) -> crate::runtime::HostKvMode {
        match v {
            1 => crate::runtime::HostKvMode::ForceOn,
            2 => crate::runtime::HostKvMode::ForceOff,
            _ => crate::runtime::HostKvMode::Auto,
        }
    }

    fn to_cuda_opts(&self) -> CudaOpts {
        CudaOpts {
            load_mtp: self.load_mtp,
            qwen4_nvfp4_moe: self.qwen4_nvfp4_moe,
            fp8_dense_in: self.fp8_dense_in,
            mxfp8_wo: self.mxfp8_wo,
            fp8_unembed: self.fp8_unembed,
            fp8_mtp: self.fp8_mtp,
            kv_fp8: self.kv_fp8,
            fp8_prefill_attn_auto: self.fp8_prefill_attn_auto,
            adaptive_spec: self.adaptive_spec,
            host_kv_mode: Self::decode_host_kv_mode(self.host_kv_mode),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Q4HfWorkerReady {
    dev_name: String,
    slot_ctx_cap: usize,
    chunk: usize,
    state_is_bf16: bool,
    host_kv_bytes: usize,
    has_draft: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Q4HfWireCmd {
    Reset,
    ResetSeqSlot {
        slot: usize,
    },
    EvalLogits {
        ids: Vec<u32>,
    },
    PrimePrefix {
        ids: Vec<u32>,
    },
    Generate {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(WireSampleCfg, u64)>,
        epoch: u64,
    },
    ChatGenerate {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(WireSampleCfg, u64)>,
        prediction: Option<Vec<u32>>,
        epoch: u64,
    },
    VramUsed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Q4HfWireAck {
    Ok,
    Vram(usize),
    Logits { count: usize },
}

enum Q4HfRank1Cmd {
    Reset,
    ResetSeqSlot {
        slot: usize,
    },
    EvalLogits {
        ids: Vec<u32>,
    },
    PrimePrefix {
        ids: Vec<u32>,
    },
    Generate {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        epoch: u64,
        gate: Arc<TpSinkGate>,
        draft_sync: Arc<TpDraftSync>,
    },
    ChatGenerate {
        ids: Vec<u32>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        prediction: Option<Vec<u32>>,
        epoch: u64,
        gate: Arc<TpSinkGate>,
        draft_sync: Arc<TpDraftSync>,
    },
    VramUsed,
    Shutdown,
}

impl Q4HfRank1Cmd {
    fn to_wire(&self) -> Result<Q4HfWireCmd> {
        Ok(match self {
            Self::Reset => Q4HfWireCmd::Reset,
            Self::ResetSeqSlot { slot } => Q4HfWireCmd::ResetSeqSlot { slot: *slot },
            Self::EvalLogits { ids } => Q4HfWireCmd::EvalLogits { ids: ids.clone() },
            Self::PrimePrefix { ids } => Q4HfWireCmd::PrimePrefix { ids: ids.clone() },
            Self::Generate { ids, max_new, sample, epoch, .. } => Q4HfWireCmd::Generate {
                ids: ids.clone(),
                max_new: *max_new,
                sample: sample.map(|(c, s)| (c.into(), s)),
                epoch: *epoch,
            },
            Self::ChatGenerate { ids, max_new, sample, prediction, epoch, .. } => {
                Q4HfWireCmd::ChatGenerate {
                    ids: ids.clone(),
                    max_new: *max_new,
                    sample: sample.map(|(c, s)| (c.into(), s)),
                    prediction: prediction.clone(),
                    epoch: *epoch,
                }
            }
            Self::VramUsed => Q4HfWireCmd::VramUsed,
            Self::Shutdown => bail!("Shutdown uses ClusterCmd::Shutdown, not Q4HfWireCmd"),
        })
    }
}

enum Q4HfRank1Ack {
    Ok,
    Vram(usize),
    Logits(Vec<f32>),
    Err(String),
}

struct Q4HfTpPeer {
    cmd_tx: mpsc::SyncSender<Q4HfRank1Cmd>,
    ack_rx: mpsc::Receiver<Q4HfRank1Ack>,
    worker: Option<JoinHandle<()>>,
    /// Signalled by the rank-1 worker on exit so `Drop` can bound its wait instead of blocking
    /// forever on a worker wedged in a coupled `tp_comm.cu` kernel.
    worker_done: mpsc::Receiver<()>,
}

enum Q4HfRank1Link {
    Local(Q4HfTpPeer),
    Remote {
        master: Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        peer_watch: Option<ClusterPeerWatch>,
    },
}

pub struct Tp2Qwen4Hf {
    rank0: Qwen4HfCuda,
    peer: Q4HfRank1Link,
    active_draft_sync: Mutex<Option<Arc<TpDraftSync>>>,
    comm: Arc<Tp2Comm>,
    dev_names: [String; 2],
    host_kv_bytes: usize,
}

fn execute_q4hf_rank1_cmd(rank1: &mut Qwen4HfCuda, cmd: Q4HfRank1Cmd) -> Result<Q4HfRank1Ack> {
    match cmd {
        Q4HfRank1Cmd::Shutdown => Ok(Q4HfRank1Ack::Ok),
        Q4HfRank1Cmd::Reset => rank1.reset().map(|()| Q4HfRank1Ack::Ok),
        Q4HfRank1Cmd::ResetSeqSlot { slot } => {
            rank1.reset_seq_slot(slot).map(|()| Q4HfRank1Ack::Ok)
        }
        Q4HfRank1Cmd::EvalLogits { ids } => {
            rank1.eval_logits(&ids).map(Q4HfRank1Ack::Logits)
        }
        Q4HfRank1Cmd::PrimePrefix { ids } => {
            rank1.prime_prefix(&ids).map(|_| Q4HfRank1Ack::Ok)
        }
        Q4HfRank1Cmd::Generate { ids, max_new, sample, gate, draft_sync, .. } => {
            let mut seq = 0u64;
            let sc_ref = sample.as_ref().map(|(c, s)| (c, *s));
            rank1
                .generate_stream_synced(&ids, max_new, sc_ref, Some((&draft_sync, false)), &mut |_t| {
                    seq += 1;
                    gate.wait(seq)
                })
                .map(|_| Q4HfRank1Ack::Ok)
        }
        Q4HfRank1Cmd::ChatGenerate { ids, max_new, sample, prediction, gate, draft_sync, .. } => {
            let mut seq = 0u64;
            let sc_ref = sample.as_ref().map(|(c, s)| (c, *s));
            rank1
                .chat_stream_with_prediction_synced(
                    &ids,
                    max_new,
                    sc_ref,
                    prediction.as_deref(),
                    Some((&draft_sync, false)),
                    &mut |_t| {
                        seq += 1;
                        gate.wait(seq)
                    },
                )
                .map(|_| Q4HfRank1Ack::Ok)
        }
        Q4HfRank1Cmd::VramUsed => Ok(Q4HfRank1Ack::Vram(rank1.vram_used_bytes())),
    }
}

impl Tp2Qwen4Hf {
    fn spawn(rank0: Qwen4HfCuda, mut rank1: Qwen4HfCuda, comm: Arc<Tp2Comm>) -> Self {
        let dev_names = [rank0.device_name().to_string(), rank1.device_name().to_string()];
        let host_kv_bytes = rank0.host_kv_bytes().saturating_add(rank1.host_kv_bytes());
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<Q4HfRank1Cmd>(2);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<Q4HfRank1Ack>(2);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
        let worker = std::thread::Builder::new()
            .name("lunatic-tp-q4hf-rank1".into())
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    if matches!(cmd, Q4HfRank1Cmd::Shutdown) {
                        break;
                    }
                    let msg = match execute_q4hf_rank1_cmd(&mut rank1, cmd) {
                        Ok(a) => a,
                        Err(e) => Q4HfRank1Ack::Err(format!("{e:#}")),
                    };
                    if ack_tx.send(msg).is_err() {
                        break;
                    }
                }
                let _ = done_tx.send(());
            })
            .expect("spawn TP q4hf rank1 thread");

        Self {
            rank0,
            peer: Q4HfRank1Link::Local(Q4HfTpPeer {
                cmd_tx,
                ack_rx,
                worker: Some(worker),
                worker_done: done_rx,
            }),
            active_draft_sync: Mutex::new(None),
            comm,
            dev_names,
            host_kv_bytes,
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

    /// Open a two-node RoCEv2 RDMA `TP=2` native HF `Qwen4` (`NVFP4` / `FP8` / `BF16` + optional
    /// Rank-0 `DFlash2`) cluster engine, auto-spawning or connecting to Rank 1 on `peer`.
    pub fn open_cluster(
        dir: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let devs = resolve_tp_devices(1, None)?;
        let dev0 = devs[0];
        let plan = Qwen4HfCuda::plan_cluster_tp2_params(dir, draft_path, chunk, opts, dev0)?;
        let cluster_opts = Q4HfClusterOpts {
            load_mtp: opts.load_mtp,
            qwen4_nvfp4_moe: opts.qwen4_nvfp4_moe,
            fp8_dense_in: opts.fp8_dense_in,
            mxfp8_wo: opts.mxfp8_wo,
            fp8_unembed: opts.fp8_unembed,
            fp8_mtp: opts.fp8_mtp,
            kv_fp8: opts.kv_fp8,
            fp8_prefill_attn_auto: opts.fp8_prefill_attn_auto,
            adaptive_spec: opts.adaptive_spec,
            host_kv_mode: Q4HfClusterOpts::encode_host_kv_mode(opts.host_kv_mode),
            peer_has_df2: plan.peer_has_df2,
            state_is_bf16: plan.state_is_bf16,
            per_rank_host_kv_budget: plan.per_rank_host_kv_budget,
            slot_stride_elems: plan.slot_stride_elems,
            syncs_per_step: plan.syncs_per_step,
        };
        let abs_dir = resolve_cluster_path(dir)?;
        let abs_draft = draft_path.map(resolve_cluster_path).transpose()?;
        let hs = ClusterHandshake::new(
            ClusterEngineKind::Qwen4Hf,
            abs_dir.to_string_lossy(),
            abs_draft.as_ref().map(|p| p.to_string_lossy().into_owned()),
            None,
            ctx_len,
            plan.eff_chunk,
            usize::from(plan.peer_has_df2),
            serde_json::to_string(&cluster_opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let ctx0 = Context::primary(&dev0)?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
            &ctx0,
            0,
            plan.slot_stride_elems,
            plan.syncs_per_step,
            peer_ip_hint,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        let comm = Arc::new(comm);

        let r0_res = Qwen4HfCuda::open_single_tp_rank(
            dir,
            draft_path,
            dev0,
            ctx_len,
            plan.eff_chunk,
            opts,
            comm.endpoints[0].clone(),
            None,
            None,
            Some(1),
            Some(plan.state_is_bf16),
            None,
            Some(plan.per_rank_host_kv_budget),
        );
        let r0 = match r0_res {
            Ok(r) => r,
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
        };

        let ready: Q4HfWorkerReady = match master.conn_mut().recv_frame::<ClusterAck>() {
            Ok((ClusterAck::Ok { payload_json }, _)) => {
                serde_json::from_str(&payload_json).context("decode Qwen4 HF worker ready payload")?
            }
            Ok((ClusterAck::Err { message }, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("cluster Rank 1 Qwen4 HF load failed: {message}");
            }
            Ok((other, _)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("unexpected cluster Rank 1 ready reply: {other:?}");
            }
            Err(e) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e).context("wait for cluster Rank 1 Qwen4 HF load");
            }
        };
        if r0.slot_ctx_cap() != ready.slot_ctx_cap
            || r0.has_draft() != ready.has_draft
            || r0.chunk != ready.chunk
            || r0.state_is_bf16() != ready.state_is_bf16
        {
            mailbox.abort();
            comm.abort_rdma();
            master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            bail!(
                "cluster Qwen4 HF mismatch between nodes: rank0 (ctx={}, chunk={}, draft={}, bf16_state={}) vs rank1 (ctx={}, chunk={}, draft={}, bf16_state={})",
                r0.slot_ctx_cap(),
                r0.chunk,
                r0.has_draft(),
                r0.state_is_bf16(),
                ready.slot_ctx_cap,
                ready.chunk,
                ready.has_draft,
                ready.state_is_bf16
            );
        }

        let dev_names = [r0.device_name().to_string(), ready.dev_name];
        let host_kv_bytes = r0.host_kv_bytes().saturating_add(ready.host_kv_bytes);
        let watch_stream = master.conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start(
            watch_stream,
            Arc::clone(&comm),
            Arc::clone(&mailbox),
            "q4hf-rank0",
        )?;
        Ok(Self {
            rank0: r0,
            peer: Q4HfRank1Link::Remote {
                master: Mutex::new(master),
                mailbox,
                next_epoch: AtomicU64::new(1),
                peer_watch: Some(peer_watch),
            },
            active_draft_sync: Mutex::new(None),
            comm,
            dev_names,
            host_kv_bytes,
        })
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

    #[inline]
    fn is_rdma_aborted(&self) -> bool {
        self.comm.rdma_proxy().is_some_and(|p| p.is_aborted())
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let detail = self
            .comm
            .rdma_proxy()
            .and_then(|p| p.last_error())
            .unwrap_or_else(|| "RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(detail))
    }

    fn abort_remote_transport(&self) {
        if let Q4HfRank1Link::Remote { master, mailbox, .. } = &self.peer {
            mailbox.abort();
            self.comm.abort_rdma();
            if let Ok(mut m) = master.lock() {
                m.conn_mut().shutdown_both();
            }
        }
    }

    fn next_sync_pair(&self) -> (u64, Arc<TpTokenGate>, Arc<TpDraftSync>) {
        match &self.peer {
            Q4HfRank1Link::Local(_) => (0, Arc::new(TpTokenGate::new()), Arc::new(TpDraftSync::new())),
            Q4HfRank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (
                    ep,
                    Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)),
                    Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), true, ep)),
                )
            }
        }
    }

    fn send_rank1(&self, cmd: Q4HfRank1Cmd) -> Result<()> {
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match &self.peer {
            Q4HfRank1Link::Local(p) => {
                p.cmd_tx.send(cmd).context("TP q4hf rank 1 worker disconnected")
            }
            Q4HfRank1Link::Remote { master, .. } => {
                let wire = cmd.to_wire()?;
                let payload_json = serde_json::to_string(&wire)?;
                let mut m = master.lock().map_err(|_| anyhow::anyhow!("cluster master mutex poisoned"))?;
                m.conn_mut()
                    .send_frame(&ClusterCmd::Rpc { op: "q4hf".to_string(), payload_json }, &[])
                    .map_err(|e| {
                        self.comm.abort_rdma();
                        e
                    })
            }
        }
    }

    fn recv_ack(&self) -> Result<Q4HfRank1Ack> {
        match &self.peer {
            Q4HfRank1Link::Local(p) => {
                p.ack_rx.recv().context("TP q4hf rank 1 worker disconnected")
            }
            Q4HfRank1Link::Remote { master, .. } => {
                let mut m = master.lock().map_err(|_| anyhow::anyhow!("cluster master mutex poisoned"))?;
                let (ack, blob): (ClusterAck, Vec<u8>) = match m.conn_mut().recv_frame::<ClusterAck>() {
                    Ok(v) => v,
                    Err(e) => {
                        self.comm.abort_rdma();
                        if self.is_rdma_aborted() {
                            return Err(self.rdma_lost_err());
                        }
                        return Err(e);
                    }
                };
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let w: Q4HfWireAck = serde_json::from_str(&payload_json)?;
                        Ok(match w {
                            Q4HfWireAck::Ok => Q4HfRank1Ack::Ok,
                            Q4HfWireAck::Vram(v) => Q4HfRank1Ack::Vram(v),
                            Q4HfWireAck::Logits { count } => {
                                Q4HfRank1Ack::Logits(le_bytes_to_f32_vec(&blob, count)?)
                            }
                        })
                    }
                    ClusterAck::Err { message } => Ok(Q4HfRank1Ack::Err(message)),
                    other => bail!("unexpected cluster Qwen4 HF ack: {other:?}"),
                }
            }
        }
    }

    fn wait_ok(&self) -> Result<()> {
        let ack = self.recv_ack()?;
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match ack {
            Q4HfRank1Ack::Ok => Ok(()),
            Q4HfRank1Ack::Logits(_) => bail!("unexpected TP q4hf rank 1 ack (expected ok)"),
            Q4HfRank1Ack::Vram(_) => bail!("unexpected TP q4hf rank 1 ack (expected ok)"),
            Q4HfRank1Ack::Err(e) => bail!("TP q4hf rank 1 error: {e}"),
        }
    }

    fn wait_logits(&self) -> Result<Vec<f32>> {
        let ack = self.recv_ack()?;
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match ack {
            Q4HfRank1Ack::Logits(v) => Ok(v),
            Q4HfRank1Ack::Err(e) => bail!("TP q4hf rank 1 error: {e}"),
            _ => bail!("unexpected TP q4hf rank 1 ack (expected logits)"),
        }
    }

    fn wait_vram(&self) -> Result<usize> {
        let ack = self.recv_ack()?;
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        match ack {
            Q4HfRank1Ack::Vram(v) => Ok(v),
            Q4HfRank1Ack::Err(e) => bail!("TP q4hf rank 1 error: {e}"),
            _ => bail!("unexpected TP q4hf rank 1 ack (expected vram)"),
        }
    }

    /// Synchronously tears down a remote cluster worker (up to 5 s) and aborts RDMA proxy/mailbox.
    pub fn shutdown_cluster(&mut self) {
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(ds) = g.take() {
                ds.abort();
            }
        }
        if let Q4HfRank1Link::Remote { master, mailbox, peer_watch, .. } = &mut self.peer {
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            self.comm.abort_rdma();
        }
    }

    pub fn has_draft(&self) -> bool {
        self.rank0.has_draft()
    }

    pub fn kv_fp8(&self) -> bool {
        self.rank0.kv_fp8()
    }

    pub fn host_kv_enabled(&self) -> bool {
        self.rank0.host_kv_enabled()
    }

    /// Total process pinned host-RAM KV bytes across both TP ranks.
    pub fn host_kv_bytes(&self) -> usize {
        self.host_kv_bytes
    }

    pub fn experts_precision(&self) -> crate::qwen4_weights::Qwen4ExpertsPrecision {
        self.rank0.experts_precision()
    }

    pub fn num_slots(&self) -> usize {
        self.rank0.num_slots()
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.rank0.slot_ctx_cap()
    }

    pub fn trained_ctx_len(&self) -> usize {
        self.rank0.cfg.max_position_embeddings
    }

    pub fn device_names(&self) -> &[String; 2] {
        &self.dev_names
    }

    pub fn transport_mode(&self) -> TpTransportMode {
        self.comm.mode
    }

    pub fn vram_used_bytes_per_rank(&self) -> Result<[usize; 2]> {
        let v0 = self.rank0.vram_used_bytes();
        self.send_rank1(Q4HfRank1Cmd::VramUsed)?;
        let v1 = self.wait_vram()?;
        Ok([v0, v1])
    }

    pub fn reset(&mut self) -> Result<()> {
        self.send_rank1(Q4HfRank1Cmd::Reset)?;
        let r0 = self.rank0.reset();
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        self.send_rank1(Q4HfRank1Cmd::ResetSeqSlot { slot })?;
        let r0 = self.rank0.reset_seq_slot(slot);
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    pub fn last_prefix_hit(&self) -> usize {
        self.rank0.last_prefix_hit()
    }

    pub fn prime_prefix(&mut self, ids: &[u32]) -> Result<usize> {
        self.send_rank1(Q4HfRank1Cmd::PrimePrefix { ids: ids.to_vec() })?;
        let r0 = self.rank0.prime_prefix(ids);
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.send_rank1(Q4HfRank1Cmd::EvalLogits { ids: ids.to_vec() })?;
        let r0 = self.rank0.eval_logits(ids);
        let r1 = self.wait_logits();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        let l1 = r1?;
        let mut full = r0?;
        full.extend_from_slice(&l1);
        Ok(full)
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let (epoch, gate, draft_sync) = self.next_sync_pair();
        if let Ok(mut g) = self.active_draft_sync.lock() {
            *g = Some(Arc::clone(&draft_sync));
        }
        self.send_rank1(Q4HfRank1Cmd::Generate {
            ids: prompt.to_vec(),
            max_new,
            sample: sample.map(|(c, s)| (*c, s)),
            epoch,
            gate: Arc::clone(&gate),
            draft_sync: Arc::clone(&draft_sync),
        })?;
        let mut seq = 0u64;
        let r0 = self.rank0.generate_stream_synced(prompt, max_new, sample, Some((&draft_sync, true)), &mut |t| {
            let keep = sink(t);
            seq += 1;
            gate.publish(seq, keep);
            keep
        });
        if r0.is_err() {
            draft_sync.abort();
            gate.abort();
            if self.is_rdma_aborted() {
                self.abort_remote_transport();
            }
        }
        if let Ok(mut g) = self.active_draft_sync.lock() {
            *g = None;
        }
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    pub fn chat_stream_with_prediction(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let (epoch, gate, draft_sync) = self.next_sync_pair();
        if let Ok(mut g) = self.active_draft_sync.lock() {
            *g = Some(Arc::clone(&draft_sync));
        }
        self.send_rank1(Q4HfRank1Cmd::ChatGenerate {
            ids: prompt.to_vec(),
            max_new,
            sample: sample.map(|(c, s)| (*c, s)),
            prediction: prediction_tokens.map(|p| p.to_vec()),
            epoch,
            gate: Arc::clone(&gate),
            draft_sync: Arc::clone(&draft_sync),
        })?;
        let mut seq = 0u64;
        let r0 = self.rank0.chat_stream_with_prediction_synced(prompt, max_new, sample, prediction_tokens, Some((&draft_sync, true)), &mut |t| {
            let keep = sink(t);
            seq += 1;
            gate.publish(seq, keep);
            keep
        });
        if r0.is_err() {
            draft_sync.abort();
            gate.abort();
            if self.is_rdma_aborted() {
                self.abort_remote_transport();
            }
        }
        if let Ok(mut g) = self.active_draft_sync.lock() {
            *g = None;
        }
        let r1 = self.wait_ok();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }
}

impl Drop for Tp2Qwen4Hf {
    fn drop(&mut self) {
        if let Ok(mut g) = self.active_draft_sync.lock() {
            if let Some(ds) = g.take() {
                ds.abort();
            }
        }
        match &mut self.peer {
            Q4HfRank1Link::Local(p) => {
                // See `Tp2Qwen4::drop`: a rank 1 trapped in a coupled `tp_comm.cu` kernel requires a process
                // restart; bound the `join()` wait so `Drop` cannot block forever on a wedged worker.
                let _ = p.cmd_tx.send(Q4HfRank1Cmd::Shutdown);
                if p.worker_done.recv_timeout(std::time::Duration::from_secs(2)).is_ok() {
                    if let Some(h) = p.worker.take() {
                        let _ = h.join();
                    }
                } else {
                    p.worker.take();
                }
            }
            Q4HfRank1Link::Remote { master, mailbox, peer_watch, .. } => {
                if let Some(mut w) = peer_watch.take() {
                    w.stop_and_join();
                }
                if let Ok(mut m) = master.lock() {
                    m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                }
                mailbox.abort();
                self.comm.abort_rdma();
            }
        }
    }
}

// ======================= Two-Node Cluster Worker Entrypoint =======================

fn decode_q4_wire_cmd(
    wire: Q4WireCmd,
    blob: &[u8],
    mailbox: &Arc<RdmaMailbox>,
) -> Result<Q4Rank1Cmd> {
    Ok(match wire {
        Q4WireCmd::Reset => Q4Rank1Cmd::Reset,
        Q4WireCmd::Prefill { ids, with_mtp } => Q4Rank1Cmd::Prefill { ids, with_mtp },
        Q4WireCmd::StepM1 { tok, pos } => Q4Rank1Cmd::StepM1 { tok, pos },
        Q4WireCmd::StepLogits { tok, pos } => Q4Rank1Cmd::StepLogits { tok, pos },
        Q4WireCmd::EvalLogits { ids } => Q4Rank1Cmd::EvalLogits { ids },
        Q4WireCmd::PrimePrefix { prefix, ephemeral } => Q4Rank1Cmd::PrimePrefix { prefix, ephemeral },
        Q4WireCmd::SetPromptHints { hints } => Q4Rank1Cmd::SetPromptHints { hints: hints.into() },
        Q4WireCmd::RestorePrefixOrReset { prompt, need_mtp } => {
            Q4Rank1Cmd::RestorePrefixOrReset { prompt, need_mtp }
        }
        Q4WireCmd::SavePrefixCkpt { with_mtp, kind } => Q4Rank1Cmd::SavePrefixCkpt {
            with_mtp,
            kind: kind.into(),
        },
        Q4WireCmd::ReadLocalLogits => Q4Rank1Cmd::ReadLocalLogits,
        Q4WireCmd::GenerateGreedy { ids, max_new, epoch } => Q4Rank1Cmd::GenerateGreedy {
            ids,
            max_new,
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q4WireCmd::GenerateSampledGpu { ids, max_new, cfg, seed, epoch } => {
            Q4Rank1Cmd::GenerateSampledGpu {
                ids,
                max_new,
                cfg: cfg.into(),
                seed,
                epoch,
                gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
            }
        }
        Q4WireCmd::GenerateMtpSampled { ids, max_new, n_draft, cfg, seed, epoch } => {
            Q4Rank1Cmd::GenerateMtpSampled {
                ids,
                max_new,
                n_draft,
                cfg: cfg.into(),
                seed,
                epoch,
                gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
                draft_sync: Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), false, epoch)),
            }
        }
        Q4WireCmd::GenerateMtp { ids, max_new, n_draft, epoch } => Q4Rank1Cmd::GenerateMtp {
            ids,
            max_new,
            n_draft,
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
            draft_sync: Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q4WireCmd::AttachDFlashWorker { max_b, model_path } => Q4Rank1Cmd::AttachDFlashWorker {
            max_b,
            model_path: std::path::PathBuf::from(model_path),
        },
        Q4WireCmd::GenerateDFlash { ids, max_new, epoch } => Q4Rank1Cmd::GenerateDFlash {
            ids,
            max_new,
            sample: None,
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
            draft_sync: Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q4WireCmd::VramUsed => Q4Rank1Cmd::VramUsed,
        Q4WireCmd::EvalLogitsMm { segs } => Q4Rank1Cmd::EvalLogitsMm {
            segs: decode_segments_wire(&segs, blob)?,
        },
        Q4WireCmd::PrefillMm { segs } => Q4Rank1Cmd::PrefillMm {
            segs: decode_segments_wire(&segs, blob)?,
        },
        Q4WireCmd::GenerateMmGreedy { segs, max_new, epoch } => Q4Rank1Cmd::GenerateMmGreedy {
            segs: decode_segments_wire(&segs, blob)?,
            max_new,
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q4WireCmd::ResetSeqSlot { slot } => Q4Rank1Cmd::ResetSeqSlot { slot },
        Q4WireCmd::PrefillSlot { slot, ids, need_logits } => {
            Q4Rank1Cmd::PrefillSlot { slot, ids, need_logits }
        }
        Q4WireCmd::StepBatched { slots, toks, pos, need_logits } => {
            Q4Rank1Cmd::StepBatched { slots, toks, pos, need_logits }
        }
    })
}

fn run_qwen4_gguf_worker(
    hs: ClusterHandshake,
    conn: &mut ClusterConn,
    device: usize,
) -> Result<()> {
    let opts: Q4ClusterOpts =
        serde_json::from_str(&hs.opts_json).context("decode Qwen4 cluster options")?;
    let dev = Device::get(device)?;
    let ctx = Context::primary(&dev)?;
    let peer_ip: Option<std::net::Ipv4Addr> = conn.peer_addr().ok().and_then(|sa| match sa.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    });

    let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
        &ctx,
        1,
        opts.slot_stride_elems,
        opts.syncs_per_step,
        peer_ip,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn
                .recv_frame()
                .context("worker wait for RDMA ring handshake")?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])
                        .context("worker send RDMA ring handshake")?;
                    Ok(peer_hs)
                }
                ClusterCmd::Shutdown => {
                    let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                    bail!("cluster peer requested shutdown before RDMA exchange");
                }
                other => {
                    let msg = format!("expected RdmaExchange, got {other:?}");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg.clone() }, &[]);
                    bail!("{msg}");
                }
            }
        },
    )?;
    let comm = Arc::new(comm);

    let ple_path = hs.ple_path.as_deref().map(Path::new);
    let runner_res = Qwen4Cuda::open_single_tp_rank(
        Path::new(&hs.model_path),
        ple_path,
        hs.ctx_len,
        hs.chunk,
        opts.batch_m,
        opts.load_mtp,
        Some(opts.kv_q8),
        Q4ClusterOpts::decode_ple_pref(opts.ple_pref),
        Some(opts.cluster_total_vram),
        Some(opts.per_rank_host_budget),
        dev,
        comm.endpoints[1].clone(),
    );
    let mut runner = match runner_res {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{e:#}");
            let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
            mailbox.abort();
            comm.abort_rdma();
            return Err(e);
        }
    };

    let ready = Q4WorkerReady {
        dev_name: runner.device_name(),
        host_kv_bytes: runner.host_kv_bytes(),
    };
    conn.send_frame(
        &ClusterAck::Ok {
            payload_json: serde_json::to_string(&ready)?,
        },
        &[],
    )?;

    let mut _peer_watch = ClusterPeerWatch::start(
        conn.try_clone_stream()?,
        Arc::clone(&comm),
        Arc::clone(&mailbox),
        "rank1",
    )?;

    eprintln!(
        "lunatic-local worker: Qwen4 GGUF rank 1 ready (ctx={}, chunk={}, ple={}, kv={}, VRAM={:.2} GiB)",
        runner.ctx_cap,
        runner.chunk,
        runner.ple_mode_label(),
        if runner.kv_q8 { "q8_0" } else { "f16" },
        runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );

    let loop_res: Result<()> = loop {
        let (cmd, blob): (ClusterCmd, Vec<u8>) = match conn.recv_frame() {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) {
                    eprintln!("lunatic-local worker: Rank 0 disconnected ({e:#}); exiting session");
                    break Ok(());
                }
                break Err(e);
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                if let Err(e) = conn.send_frame(&ClusterAck::Pong, &[]) {
                    break Err(e);
                }
            }
            ClusterCmd::Shutdown => {
                _peer_watch.stop_and_join();
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                conn.shutdown_both();
                break Ok(());
            }
            ClusterCmd::RdmaExchange(_) => {
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: "unexpected duplicate RdmaExchange".to_string(),
                    },
                    &[],
                );
            }
            ClusterCmd::Rpc { op, payload_json } => {
                if op != "q4" {
                    let msg = format!("unexpected RPC op '{op}' for Qwen4Gguf worker");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
                    continue;
                }
                let exec_res = (|| -> Result<Q4Rank1Ack> {
                    let wire: Q4WireCmd = serde_json::from_str(&payload_json)?;
                    let rcmd = decode_q4_wire_cmd(wire, &blob, &mailbox)?;
                    execute_q4_rank1_cmd(&mut runner, rcmd)
                })();
                let send_res = match exec_res {
                    Ok(Q4Rank1Ack::Ok) => conn.send_frame(
                        &ClusterAck::Ok {
                            payload_json: serde_json::to_string(&Q4WireAck::Ok)?,
                        },
                        &[],
                    ),
                    Ok(Q4Rank1Ack::Vram(v)) => conn.send_frame(
                        &ClusterAck::Ok {
                            payload_json: serde_json::to_string(&Q4WireAck::Vram(v))?,
                        },
                        &[],
                    ),
                    Ok(Q4Rank1Ack::Logits(v)) => {
                        let bytes = f32_slice_to_le_bytes(&v);
                        conn.send_frame(
                            &ClusterAck::Ok {
                                payload_json: serde_json::to_string(&Q4WireAck::Logits {
                                    count: v.len(),
                                })?,
                            },
                            &bytes,
                        )
                    }
                    Ok(Q4Rank1Ack::LogitsBatch(_)) => {
                        conn.send_frame(
                            &ClusterAck::Err {
                                message: "unexpected Q4Rank1Ack::LogitsBatch on remote cluster worker".into(),
                            },
                            &[],
                        )
                    }
                    Ok(Q4Rank1Ack::Err(message)) => {
                        conn.send_frame(&ClusterAck::Err { message }, &[])
                    }
                    Err(e) => conn.send_frame(
                        &ClusterAck::Err {
                            message: format!("{e:#}"),
                        },
                        &[],
                    ),
                };
                if let Err(e) = send_res {
                    break Err(e);
                }
                if comm.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                    eprintln!("lunatic-local worker: RDMA proxy aborted; exiting session");
                    break Ok(());
                }
            }
        }
    };

    mailbox.abort();
    comm.abort_rdma();
    loop_res
}

fn decode_q35_wire_cmd(
    wire: Q35WireCmd,
    blob: &[u8],
    mailbox: &Arc<RdmaMailbox>,
) -> Result<Q35Rank1Cmd> {
    Ok(match wire {
        Q35WireCmd::Reset => Q35Rank1Cmd::Reset,
        Q35WireCmd::Prefill { ids, with_mtp } => Q35Rank1Cmd::Prefill { ids, with_mtp },
        Q35WireCmd::StepM1 { tok, pos } => Q35Rank1Cmd::StepM1 { tok, pos },
        Q35WireCmd::StepLogits { tok, pos } => Q35Rank1Cmd::StepLogits { tok, pos },
        Q35WireCmd::EvalLogits { ids } => Q35Rank1Cmd::EvalLogits { ids },
        Q35WireCmd::PrimePrefix { prefix } => Q35Rank1Cmd::PrimePrefix { prefix },
        Q35WireCmd::SetPromptHints { hints } => Q35Rank1Cmd::SetPromptHints { hints: hints.into() },
        Q35WireCmd::RestorePrefixOrReset { prompt, need_mtp } => {
            Q35Rank1Cmd::RestorePrefixOrReset { prompt, need_mtp }
        }
        Q35WireCmd::SavePrefixCkpt => Q35Rank1Cmd::SavePrefixCkpt,
        Q35WireCmd::ReadLocalLogits => Q35Rank1Cmd::ReadLocalLogits,
        Q35WireCmd::AttachDFlashWorker { max_b } => Q35Rank1Cmd::AttachDFlashWorker { max_b },
        Q35WireCmd::GenerateGreedy { ids, max_new, epoch } => Q35Rank1Cmd::GenerateGreedy {
            ids,
            max_new,
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q35WireCmd::GenerateMtp { ids, max_new, n_draft, epoch } => Q35Rank1Cmd::GenerateMtp {
            ids,
            max_new,
            n_draft,
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q35WireCmd::GenerateDFlash { ids, max_new, epoch } => Q35Rank1Cmd::GenerateDFlash {
            ids,
            max_new,
            epoch,
            tree_sync: Arc::new(crate::qwen35::TpQ35TreeSync::new_remote(
                Arc::clone(mailbox),
                false,
                epoch,
            )),
        },
        Q35WireCmd::EvalLogitsMm { segs } => Q35Rank1Cmd::EvalLogitsMm {
            segs: decode_segments_wire(&segs, blob)?,
        },
        Q35WireCmd::PrefillMm { segs } => Q35Rank1Cmd::PrefillMm {
            segs: decode_segments_wire(&segs, blob)?,
        },
        Q35WireCmd::GenerateMmGreedy { segs, max_new, epoch } => Q35Rank1Cmd::GenerateMmGreedy {
            segs: decode_segments_wire(&segs, blob)?,
            max_new,
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q35WireCmd::GenerateBurst { ids, max_new, epoch } => Q35Rank1Cmd::GenerateBurst {
            ids,
            max_new,
            epoch,
            draft_sync: Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q35WireCmd::ResetSeqSlot { slot } => Q35Rank1Cmd::ResetSeqSlot { slot },
        Q35WireCmd::PrefillSlot { slot, ids, need_logits } => {
            Q35Rank1Cmd::PrefillSlot { slot, ids, need_logits }
        }
        Q35WireCmd::StepBatchedSlots { slots, toks, pos, need_logits } => {
            Q35Rank1Cmd::StepBatchedSlots { slots, toks, pos, need_logits }
        }
        Q35WireCmd::VramUsed => Q35Rank1Cmd::VramUsed,
    })
}

fn run_qwen35_worker(
    hs: ClusterHandshake,
    conn: &mut ClusterConn,
    device: usize,
) -> Result<()> {
    let opts: Q35ClusterOpts =
        serde_json::from_str(&hs.opts_json).context("decode Qwen35 cluster options")?;
    let dev = Device::get(device)?;
    let ctx = Context::primary(&dev)?;
    let peer_ip: Option<std::net::Ipv4Addr> = conn.peer_addr().ok().and_then(|sa| match sa.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    });

    let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
        &ctx,
        1,
        opts.slot_stride_elems,
        opts.syncs_per_step,
        peer_ip,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn
                .recv_frame()
                .context("worker wait for RDMA ring handshake")?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])
                        .context("worker send RDMA ring handshake")?;
                    Ok(peer_hs)
                }
                ClusterCmd::Shutdown => {
                    let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                    bail!("cluster peer requested shutdown before RDMA exchange");
                }
                other => {
                    let msg = format!("expected RdmaExchange, got {other:?}");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg.clone() }, &[]);
                    bail!("{msg}");
                }
            }
        },
    )?;
    let comm = Arc::new(comm);

    let model_path = Path::new(&hs.model_path);
    let open_res: Result<Qwen35Cuda> = (|| {
        let (g, sc) = if hs.engine_kind == ClusterEngineKind::Qwen35Hf {
            crate::qwen35_hf::open_or_build_hf_cache(model_path, opts.bf16_mtp)?
        } else {
            let g = gguf::Gguf::open(model_path)
                .with_context(|| format!("open Qwen35 GGUF {}", model_path.display()))?;
            let sc_path = model_path.with_extension("qsc");
            let sc_stale = match sidecar::Sidecar::open(&sc_path) {
                Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
                Err(_) => true,
            };
            if sc_stale {
                sidecar::build(&g, &sc_path, 4096)
                    .with_context(|| format!("build Qwen35 sidecar {}", sc_path.display()))?;
            }
            let sc = sidecar::Sidecar::open(&sc_path)
                .with_context(|| format!("open Qwen35 sidecar {}", sc_path.display()))?;
            (g, sc)
        };
        let overrides = crate::qwen35::Q35RankOverrides {
            kv_q8: Some(opts.kv_q8),
            gdn_fp16: Some(opts.gdn_fp16),
            n_prefix_slots: Some(opts.n_prefix_slots),
            attn_split_k: Some(opts.attn_split_k),
            cluster_total_vram: Some(opts.cluster_total_vram),
            cluster_free_after: None,
        };
        Qwen35Cuda::open_single_tp_rank(
            dev,
            &g,
            &sc,
            hs.ctx_len,
            hs.chunk,
            opts.load_mtp,
            1,
            comm.endpoints[1].clone(),
            None,
            overrides,
        )
    })();
    let mut runner = match open_res {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{e:#}");
            let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
            mailbox.abort();
            comm.abort_rdma();
            return Err(e);
        }
    };

    let ready = Q35WorkerReady {
        dev_name: runner.device_name(),
        has_mtp: runner.has_mtp,
    };
    conn.send_frame(
        &ClusterAck::Ok {
            payload_json: serde_json::to_string(&ready)?,
        },
        &[],
    )?;

    let mut _peer_watch = ClusterPeerWatch::start(
        conn.try_clone_stream()?,
        Arc::clone(&comm),
        Arc::clone(&mailbox),
        "q35-rank1",
    )?;

    eprintln!(
        "lunatic-local worker: {} rank 1 ready (ctx={}, chunk={}, mtp={}, kv={}, VRAM={:.2} GiB)",
        hs.engine_kind,
        runner.ctx_cap,
        runner.chunk,
        runner.has_mtp,
        if runner.kv_q8 { "q8_0" } else { "f16" },
        runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );

    let loop_res: Result<()> = loop {
        let (cmd, blob): (ClusterCmd, Vec<u8>) = match conn.recv_frame() {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) {
                    eprintln!("lunatic-local worker: Rank 0 disconnected ({e:#}); exiting session");
                    break Ok(());
                }
                break Err(e);
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                if let Err(e) = conn.send_frame(&ClusterAck::Pong, &[]) {
                    break Err(e);
                }
            }
            ClusterCmd::Shutdown => {
                _peer_watch.stop_and_join();
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                conn.shutdown_both();
                break Ok(());
            }
            ClusterCmd::RdmaExchange(_) => {
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: "unexpected duplicate RdmaExchange".to_string(),
                    },
                    &[],
                );
            }
            ClusterCmd::Rpc { op, payload_json } => {
                if op != "q35" {
                    let msg = format!("unexpected RPC op '{op}' for {} worker", hs.engine_kind);
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
                    continue;
                }
                let exec_res = (|| -> Result<Q35Rank1Ack> {
                    let wire: Q35WireCmd = serde_json::from_str(&payload_json)?;
                    let rcmd = decode_q35_wire_cmd(wire, &blob, &mailbox)?;
                    execute_q35_rank1_cmd(&mut runner, rcmd)
                })();
                let send_res = match exec_res {
                    Ok(Q35Rank1Ack::Ok) => conn.send_frame(
                        &ClusterAck::Ok {
                            payload_json: serde_json::to_string(&Q35WireAck::Ok)?,
                        },
                        &[],
                    ),
                    Ok(Q35Rank1Ack::Vram(v)) => conn.send_frame(
                        &ClusterAck::Ok {
                            payload_json: serde_json::to_string(&Q35WireAck::Vram(v))?,
                        },
                        &[],
                    ),
                    Ok(Q35Rank1Ack::Logits(v)) => {
                        let bytes = f32_slice_to_le_bytes(&v);
                        conn.send_frame(
                            &ClusterAck::Ok {
                                payload_json: serde_json::to_string(&Q35WireAck::Logits {
                                    count: v.len(),
                                })?,
                            },
                            &bytes,
                        )
                    }
                    Ok(Q35Rank1Ack::LogitsBatch(_)) => {
                        conn.send_frame(
                            &ClusterAck::Err {
                                message: "unexpected Q35Rank1Ack::LogitsBatch on remote cluster worker".into(),
                            },
                            &[],
                        )
                    }
                    Ok(Q35Rank1Ack::Err(message)) => {
                        conn.send_frame(&ClusterAck::Err { message }, &[])
                    }
                    Err(e) => conn.send_frame(
                        &ClusterAck::Err {
                            message: format!("{e:#}"),
                        },
                        &[],
                    ),
                };
                if let Err(e) = send_res {
                    break Err(e);
                }
                if comm.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                    eprintln!("lunatic-local worker: RDMA proxy aborted; exiting session");
                    break Ok(());
                }
            }
        }
    };

    mailbox.abort();
    comm.abort_rdma();
    loop_res
}

fn decode_q4hf_wire_cmd(
    wire: Q4HfWireCmd,
    mailbox: &Arc<RdmaMailbox>,
) -> Q4HfRank1Cmd {
    match wire {
        Q4HfWireCmd::Reset => Q4HfRank1Cmd::Reset,
        Q4HfWireCmd::ResetSeqSlot { slot } => Q4HfRank1Cmd::ResetSeqSlot { slot },
        Q4HfWireCmd::EvalLogits { ids } => Q4HfRank1Cmd::EvalLogits { ids },
        Q4HfWireCmd::PrimePrefix { ids } => Q4HfRank1Cmd::PrimePrefix { ids },
        Q4HfWireCmd::Generate { ids, max_new, sample, epoch } => Q4HfRank1Cmd::Generate {
            ids,
            max_new,
            sample: sample.map(|(c, s)| (c.into(), s)),
            epoch,
            gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
            draft_sync: Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), false, epoch)),
        },
        Q4HfWireCmd::ChatGenerate { ids, max_new, sample, prediction, epoch } => {
            Q4HfRank1Cmd::ChatGenerate {
                ids,
                max_new,
                sample: sample.map(|(c, s)| (c.into(), s)),
                prediction,
                epoch,
                gate: Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), false, epoch)),
                draft_sync: Arc::new(TpDraftSync::new_remote(Arc::clone(mailbox), false, epoch)),
            }
        }
        Q4HfWireCmd::VramUsed => Q4HfRank1Cmd::VramUsed,
    }
}

fn run_qwen4_hf_worker(
    hs: ClusterHandshake,
    conn: &mut ClusterConn,
    device: usize,
) -> Result<()> {
    let cluster_opts: Q4HfClusterOpts =
        serde_json::from_str(&hs.opts_json).context("decode Qwen4 HF cluster options")?;
    let dev = Device::get(device)?;
    let ctx = Context::primary(&dev)?;
    let peer_ip: Option<std::net::Ipv4Addr> = conn.peer_addr().ok().and_then(|sa| match sa.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    });

    let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
        &ctx,
        1,
        cluster_opts.slot_stride_elems,
        cluster_opts.syncs_per_step,
        peer_ip,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn
                .recv_frame()
                .context("worker wait for RDMA ring handshake")?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])
                        .context("worker send RDMA ring handshake")?;
                    Ok(peer_hs)
                }
                ClusterCmd::Shutdown => {
                    let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                    bail!("cluster peer requested shutdown before RDMA exchange");
                }
                other => {
                    let msg = format!("expected RdmaExchange, got {other:?}");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg.clone() }, &[]);
                    bail!("{msg}");
                }
            }
        },
    )?;
    let comm = Arc::new(comm);

    let draft_path = hs.draft_path.as_deref().map(Path::new);
    let runner_res = Qwen4HfCuda::open_single_tp_rank(
        Path::new(&hs.model_path),
        draft_path,
        dev,
        hs.ctx_len,
        hs.chunk,
        cluster_opts.to_cuda_opts(),
        comm.endpoints[1].clone(),
        None,
        Some(cluster_opts.peer_has_df2),
        Some(1),
        Some(cluster_opts.state_is_bf16),
        None,
        Some(cluster_opts.per_rank_host_kv_budget),
    );
    let mut runner = match runner_res {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{e:#}");
            let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
            mailbox.abort();
            comm.abort_rdma();
            return Err(e);
        }
    };

    let ready = Q4HfWorkerReady {
        dev_name: runner.device_name().to_string(),
        slot_ctx_cap: runner.slot_ctx_cap(),
        chunk: runner.chunk,
        state_is_bf16: runner.state_is_bf16(),
        host_kv_bytes: runner.host_kv_bytes(),
        has_draft: runner.has_draft(),
    };
    conn.send_frame(
        &ClusterAck::Ok {
            payload_json: serde_json::to_string(&ready)?,
        },
        &[],
    )?;

    let mut _peer_watch = ClusterPeerWatch::start(
        conn.try_clone_stream()?,
        Arc::clone(&comm),
        Arc::clone(&mailbox),
        "q4hf-rank1",
    )?;

    eprintln!(
        "lunatic-local worker: Qwen4 HF rank 1 ready (ctx={}, draft={}, kv={}, VRAM={:.2} GiB)",
        runner.slot_ctx_cap(),
        runner.has_draft(),
        if runner.kv_fp8() { "fp8" } else { "bf16" },
        runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );

    let loop_res: Result<()> = loop {
        let (cmd, _blob): (ClusterCmd, Vec<u8>) = match conn.recv_frame() {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) {
                    eprintln!("lunatic-local worker: Rank 0 disconnected ({e:#}); exiting session");
                    break Ok(());
                }
                break Err(e);
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                if let Err(e) = conn.send_frame(&ClusterAck::Pong, &[]) {
                    break Err(e);
                }
            }
            ClusterCmd::Shutdown => {
                _peer_watch.stop_and_join();
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                conn.shutdown_both();
                break Ok(());
            }
            ClusterCmd::RdmaExchange(_) => {
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: "unexpected duplicate RdmaExchange".to_string(),
                    },
                    &[],
                );
            }
            ClusterCmd::Rpc { op, payload_json } => {
                if op != "q4hf" {
                    let msg = format!("unexpected RPC op '{op}' for Qwen4Hf worker");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
                    continue;
                }
                let exec_res = (|| -> Result<Q4HfRank1Ack> {
                    let wire: Q4HfWireCmd = serde_json::from_str(&payload_json)?;
                    let rcmd = decode_q4hf_wire_cmd(wire, &mailbox);
                    execute_q4hf_rank1_cmd(&mut runner, rcmd)
                })();
                let send_res = match exec_res {
                    Ok(Q4HfRank1Ack::Ok) => conn.send_frame(
                        &ClusterAck::Ok {
                            payload_json: serde_json::to_string(&Q4HfWireAck::Ok)?,
                        },
                        &[],
                    ),
                    Ok(Q4HfRank1Ack::Vram(v)) => conn.send_frame(
                        &ClusterAck::Ok {
                            payload_json: serde_json::to_string(&Q4HfWireAck::Vram(v))?,
                        },
                        &[],
                    ),
                    Ok(Q4HfRank1Ack::Logits(v)) => {
                        let bytes = f32_slice_to_le_bytes(&v);
                        conn.send_frame(
                            &ClusterAck::Ok {
                                payload_json: serde_json::to_string(&Q4HfWireAck::Logits {
                                    count: v.len(),
                                })?,
                            },
                            &bytes,
                        )
                    }
                    Ok(Q4HfRank1Ack::Err(message)) => {
                        conn.send_frame(&ClusterAck::Err { message }, &[])
                    }
                    Err(e) => conn.send_frame(
                        &ClusterAck::Err {
                            message: format!("{e:#}"),
                        },
                        &[],
                    ),
                };
                if let Err(e) = send_res {
                    break Err(e);
                }
                if comm.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                    eprintln!("lunatic-local worker: RDMA proxy aborted; exiting session");
                    break Ok(());
                }
            }
        }
    };

    mailbox.abort();
    comm.abort_rdma();
    loop_res
}

fn run_flint_worker(hs: ClusterHandshake, conn: &mut ClusterConn, device: usize) -> Result<()> {
    let opts: FlClusterOpts =
        serde_json::from_str(&hs.opts_json).context("decode Flint cluster handshake opts")?;
    let dev = Device::get(device).with_context(|| format!("open CUDA device {device}"))?;
    let ctx = Context::primary(&dev)?;

    let peer_ip_hint: Option<std::net::Ipv4Addr> = conn.peer_addr().ok().and_then(|sa| match sa.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    });
    let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
        &ctx,
        1,
        opts.slot_stride_elems,
        opts.syncs_per_step,
        peer_ip_hint,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn
                .recv_frame()
                .context("worker await RDMA ring handshake")?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])
                        .context("worker send RDMA ring handshake")?;
                    Ok(peer_hs)
                }
                ClusterCmd::Shutdown => {
                    let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                    bail!("cluster peer requested shutdown before RDMA exchange");
                }
                other => {
                    let msg = format!("expected RdmaExchange, got {other:?}");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg.clone() }, &[]);
                    bail!("{msg}");
                }
            }
        },
    )?;
    let comm = Arc::new(comm);

    let model_path = Path::new(&hs.model_path);
    let open_res: Result<FlintCuda> = (|| {
        let g = gguf::Gguf::open(model_path)
            .with_context(|| format!("open Flint GGUF {}", model_path.display()))?;
        let sc_path = model_path.with_extension("qsc");
        let sc_stale = match sidecar::Sidecar::open(&sc_path) {
            Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
            Err(_) => true,
        };
        if sc_stale {
            sidecar::build(&g, &sc_path, 4096)
                .with_context(|| format!("build Flint sidecar {}", sc_path.display()))?;
        }
        let sc = sidecar::Sidecar::open(&sc_path)
            .with_context(|| format!("open Flint sidecar {}", sc_path.display()))?;
        let overrides = crate::flint::FlintRankOverrides {
            kv_q8: Some(opts.kv_q8),
            n_prefix_slots: Some(opts.n_prefix_slots),
            cluster_total_vram: Some(opts.cluster_total_vram),
        };
        FlintCuda::open_single_tp_rank(
            dev,
            &g,
            &sc,
            hs.ctx_len,
            hs.chunk,
            comm.endpoints[1].clone(),
            overrides,
        )
    })();
    let mut runner = match open_res {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{e:#}");
            let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
            mailbox.abort();
            comm.abort_rdma();
            return Err(e);
        }
    };

    let ready = FlWorkerReady {
        dev_name: runner.device_name(),
    };
    conn.send_frame(
        &ClusterAck::Ok {
            payload_json: serde_json::to_string(&ready)?,
        },
        &[],
    )?;

    let mut _peer_watch = ClusterPeerWatch::start(
        conn.try_clone_stream()?,
        Arc::clone(&comm),
        Arc::clone(&mailbox),
        "flint-rank1",
    )?;

    eprintln!(
        "lunatic-local worker: Flint rank 1 ready (ctx={}, chunk={}, kv={}, VRAM={:.2} GiB)",
        runner.ctx_cap,
        runner.chunk,
        if runner.kv_q8 { "q8_0" } else { "f16" },
        runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );

    let loop_res: Result<()> = loop {
        let (cmd, _blob): (ClusterCmd, Vec<u8>) = match conn.recv_frame() {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) {
                    eprintln!("lunatic-local worker: Rank 0 disconnected ({e:#}); exiting session");
                    break Ok(());
                }
                break Err(e);
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                if let Err(e) = conn.send_frame(&ClusterAck::Pong, &[]) {
                    break Err(e);
                }
            }
            ClusterCmd::Shutdown => {
                _peer_watch.stop_and_join();
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                conn.shutdown_both();
                break Ok(());
            }
            ClusterCmd::RdmaExchange(_) => {
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: "unexpected duplicate RdmaExchange".to_string(),
                    },
                    &[],
                );
            }
            ClusterCmd::Rpc { op, payload_json } => {
                if op != "flint" {
                    let _ = conn.send_frame(
                        &ClusterAck::Err {
                            message: format!("unexpected RPC op '{op}' for Flint worker"),
                        },
                        &[],
                    );
                    continue;
                }
                let wire: FlWireCmd = match serde_json::from_str(&payload_json) {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = conn.send_frame(
                            &ClusterAck::Err {
                                message: format!("decode FlWireCmd failed: {e}"),
                            },
                            &[],
                        );
                        continue;
                    }
                };
                let res: Result<(FlWireAck, Vec<u8>)> = match wire {
                    FlWireCmd::Reset => runner.reset().map(|()| (FlWireAck::Ok, Vec::new())),
                    FlWireCmd::Prefill { ids } => runner.prefill(&ids).map(|_| (FlWireAck::Ok, Vec::new())),
                    FlWireCmd::StepM1 { tok, pos } => {
                        runner.step_m1(tok, pos).map(|_| (FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::StepLogits { tok, pos } => runner.step_logits(tok, pos).map(|(_, l)| {
                        (FlWireAck::Logits, bytemuck::cast_slice::<f32, u8>(&l).to_vec())
                    }),
                    FlWireCmd::EvalLogits { ids } => runner.eval_local_logits(&ids).map(|(l, _)| {
                        (FlWireAck::Logits, bytemuck::cast_slice::<f32, u8>(&l).to_vec())
                    }),
                    FlWireCmd::PrimePrefix { prefix } => {
                        runner.prime_prefix(&prefix).map(|_| (FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::SetPromptHints { hints } => {
                        runner.set_prompt_hints(hints.into());
                        Ok((FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::RestorePrefixOrReset { prompt } => {
                        runner.restore_prefix_or_reset(&prompt).map(|_| (FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::SavePrefixCkpt => {
                        runner.save_prefix_ckpt().map(|()| (FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::ReadLocalLogits => runner.read_local_logits().map(|l| {
                        (FlWireAck::Logits, bytemuck::cast_slice::<f32, u8>(&l).to_vec())
                    }),
                    FlWireCmd::AttachDFlashWorker => (|| {
                        let g1 = gguf::Gguf::open(model_path)?;
                        let sc1 = sidecar::Sidecar::open(&model_path.with_extension("qsc"))?;
                        runner.attach_dflash_tp2_worker(&g1, &sc1)?;
                        Ok((FlWireAck::Ok, Vec::new()))
                    })(),
                    FlWireCmd::GenerateGreedy { ids, max_new, epoch } => {
                        let gate = TpTokenGate::new_remote(Arc::clone(&mailbox), false, epoch);
                        let mut seq = 0u64;
                        runner
                            .generate_stream(&ids, max_new, None, &mut |_t| {
                                seq += 1;
                                gate.wait(seq)
                            })
                            .map(|_| (FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::GenerateDFlash { ids, max_new, epoch } => {
                        let draft_sync =
                            crate::qwen4::TpDraftSync::new_remote(Arc::clone(&mailbox), false, epoch);
                        runner
                            .generate_stream_dflash_synced(&ids, max_new, (&draft_sync, false), &mut |_| true)
                            .map(|_| (FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::GenerateBurst { ids, max_new, epoch } => {
                        let draft_sync =
                            crate::qwen4::TpDraftSync::new_remote(Arc::clone(&mailbox), false, epoch);
                        runner
                            .generate_stream_burst_synced(
                                &ids,
                                max_new,
                                None,
                                &[],
                                (&draft_sync, false),
                                &mut |_| true,
                            )
                            .map(|_| (FlWireAck::Ok, Vec::new()))
                    }
                    FlWireCmd::VramUsed => Ok((FlWireAck::Vram(runner.vram_used_bytes()), Vec::new())),
                };
                let send_res = match res {
                    Ok((ack, out_blob)) => {
                        let payload_json = serde_json::to_string(&ack)?;
                        conn.send_frame(&ClusterAck::Ok { payload_json }, &out_blob)
                    }
                    Err(e) => conn.send_frame(&ClusterAck::Err { message: format!("{e:#}") }, &[]),
                };
                if let Err(e) = send_res {
                    break Err(e);
                }
                if comm.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                    eprintln!("lunatic-local worker: RDMA proxy aborted; exiting session");
                    break Ok(());
                }
            }
        }
    };

    mailbox.abort();
    comm.abort_rdma();
    loop_res
}

fn run_inkling_worker(hs: ClusterHandshake, conn: &mut ClusterConn, device: usize) -> Result<()> {
    let opts: InkClusterOpts =
        serde_json::from_str(&hs.opts_json).context("decode Inkling cluster handshake opts")?;
    let dev = Device::get(device).with_context(|| format!("open CUDA device {device}"))?;
    let ctx = Context::primary(&dev)?;

    let peer_ip_hint: Option<std::net::Ipv4Addr> = conn.peer_addr().ok().and_then(|sa| match sa.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    });
    let (comm, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
        &ctx,
        1,
        opts.slot_stride_elems,
        opts.syncs_per_step,
        peer_ip_hint,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn
                .recv_frame()
                .context("worker await RDMA ring handshake")?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])
                        .context("worker send RDMA ring handshake")?;
                    Ok(peer_hs)
                }
                ClusterCmd::Shutdown => {
                    let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                    bail!("cluster peer requested shutdown before RDMA exchange");
                }
                other => {
                    let msg = format!("expected RdmaExchange, got {other:?}");
                    let _ = conn.send_frame(&ClusterAck::Err { message: msg.clone() }, &[]);
                    bail!("{msg}");
                }
            }
        },
    )?;
    let comm = Arc::new(comm);

    let model_path = Path::new(&hs.model_path);
    let cuda_opts = opts.to_cuda_opts();
    let prefix_overrides = crate::runner::InkPrefixOverrides {
        pf_enabled: Some(opts.pf_enabled),
        explicit_slots: Some(opts.explicit_slots),
    };
    let open_res: Result<InklingCuda> = (|| {
        if opts.is_hf_dir {
            InklingCuda::open_single_tp_rank_hf(
                model_path,
                dev,
                hs.ctx_len,
                hs.chunk,
                opts.max_rows,
                cuda_opts,
                opts.per_rank_host_budget,
                prefix_overrides,
                comm.endpoints[1].clone(),
            )
        } else {
            let g = gguf::Gguf::open(model_path)
                .with_context(|| format!("open Inkling GGUF {}", model_path.display()))?;
            let sc_path = model_path.with_extension("qsc");
            let sc_stale = match sidecar::Sidecar::open(&sc_path) {
                Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
                Err(_) => true,
            };
            if sc_stale {
                sidecar::build(&g, &sc_path, 4096)
                    .with_context(|| format!("build Inkling sidecar {}", sc_path.display()))?;
            }
            let sc = sidecar::Sidecar::open(&sc_path)
                .with_context(|| format!("open Inkling sidecar {}", sc_path.display()))?;
            let dspark_g = match hs.draft_path.as_deref().filter(|_| cuda_opts.load_mtp) {
                Some(dp) => Some(gguf::Gguf::open(Path::new(dp))?),
                None => None,
            };
            InklingCuda::open_single_tp_rank_gguf(
                &g,
                &sc,
                dspark_g.as_ref(),
                dev,
                hs.ctx_len,
                hs.chunk,
                opts.max_rows,
                cuda_opts,
                opts.per_rank_host_budget,
                prefix_overrides,
                comm.endpoints[1].clone(),
            )
        }
    })();
    let mut runner = match open_res {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{e:#}");
            let _ = conn.send_frame(&ClusterAck::Err { message: msg }, &[]);
            mailbox.abort();
            comm.abort_rdma();
            return Err(e);
        }
    };

    let ready = InkWorkerReady {
        dev_name: runner.device_name(),
        has_mtp: runner.has_mtp(),
    };
    conn.send_frame(
        &ClusterAck::Ok {
            payload_json: serde_json::to_string(&ready)?,
        },
        &[],
    )?;

    let mut _peer_watch = ClusterPeerWatch::start(
        conn.try_clone_stream()?,
        Arc::clone(&comm),
        Arc::clone(&mailbox),
        "inkling-rank1",
    )?;

    eprintln!(
        "lunatic-local worker: Inkling rank 1 ready (ctx={}, chunk={}, mtp={}, kv={}, VRAM={:.2} GiB)",
        runner.slot_ctx_cap(),
        runner.chunk,
        runner.has_mtp(),
        if runner.kv_fp8() { "fp8" } else { "bf16" },
        runner.vram_used_bytes() as f64 / (1u64 << 30) as f64
    );

    let loop_res: Result<()> = loop {
        let (cmd, blob): (ClusterCmd, Vec<u8>) = match conn.recv_frame() {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) {
                    eprintln!("lunatic-local worker: Rank 0 disconnected ({e:#}); exiting session");
                    break Ok(());
                }
                break Err(e);
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                if let Err(e) = conn.send_frame(&ClusterAck::Pong, &[]) {
                    break Err(e);
                }
            }
            ClusterCmd::Shutdown => {
                _peer_watch.stop_and_join();
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                conn.shutdown_both();
                break Ok(());
            }
            ClusterCmd::RdmaExchange(_) => {
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: "unexpected duplicate RdmaExchange".to_string(),
                    },
                    &[],
                );
            }
            ClusterCmd::Rpc { op, payload_json } => {
                if op != "inkling" {
                    let _ = conn.send_frame(
                        &ClusterAck::Err {
                            message: format!("unexpected RPC op '{op}' for Inkling worker"),
                        },
                        &[],
                    );
                    continue;
                }
                let wire: InkWireCmd = match serde_json::from_str(&payload_json) {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = conn.send_frame(
                            &ClusterAck::Err {
                                message: format!("decode InkWireCmd failed: {e}"),
                            },
                            &[],
                        );
                        continue;
                    }
                };
                let res: Result<InkWireAck> = match wire {
                    InkWireCmd::Warmup => runner.warmup_and_capture_graphs().map(|()| InkWireAck::Ok),
                    InkWireCmd::SyncMeasuredRoundMs { ms } => {
                        let mut arr = runner.measured_round_ms();
                        for (dst, &src) in arr.iter_mut().zip(ms.iter()) {
                            *dst = src;
                        }
                        runner.set_measured_round_ms(arr);
                        Ok(InkWireAck::Ok)
                    }
                    InkWireCmd::Reset => runner.reset().map(|()| InkWireAck::Ok),
                    InkWireCmd::Prefill { ids, capture_taps } => {
                        runner.prefill(&ids, capture_taps).map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::StepLogits { tok, pos } => {
                        runner.step_logits(tok, pos).map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::StepM1 { tok, pos } => {
                        runner.step_m1(tok, pos).map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::EvalLogits { ids } => {
                        runner.eval_logits(&ids).map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::PrimePrefix { prefix, ephemeral } => {
                        let r = if ephemeral {
                            runner.prime_prefix_ephemeral(&prefix)
                        } else {
                            runner.prime_prefix(&prefix)
                        };
                        r.map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::SetPromptHints { hints } => {
                        runner.set_prompt_hints(hints.into());
                        Ok(InkWireAck::Ok)
                    }
                    InkWireCmd::Generate { ids, max_new, sample, epoch } => {
                        let gate = TpTokenGate::new_remote(Arc::clone(&mailbox), false, epoch);
                        let draft_sync =
                            TpInklingDraftSync::new_remote(Arc::clone(&mailbox), false, epoch);
                        let sample_owned = sample.map(|(c, s)| (CudaSampleCfg::from(c), s));
                        let sc_ref = sample_owned.as_ref().map(|(c, s)| (c, *s));
                        let mut seq = 0u64;
                        runner
                            .generate_stream_synced(
                                &ids,
                                max_new,
                                sc_ref,
                                Some((&draft_sync, false)),
                                &mut |_t| {
                                    seq += 1;
                                    gate.wait(seq)
                                },
                            )
                            .map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::ResetSeqSlot { slot } => {
                        runner.reset_seq_slot(slot).map(|()| InkWireAck::Ok)
                    }
                    InkWireCmd::PrefillRagged { reqs } => {
                        let owned: Vec<(usize, Vec<u32>, Option<(CudaSampleCfg, u64)>)> = reqs
                            .into_iter()
                            .map(|(sl, ids, cs)| (sl, ids, cs.map(|(c, s)| (CudaSampleCfg::from(c), s))))
                            .collect();
                        let views: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = owned
                            .iter()
                            .map(|(sl, ids, cs)| (*sl, ids.as_slice(), *cs))
                            .collect();
                        runner.prefill_ragged_slots(&views).map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::StepBatched { slots, toks, pos, samp } => {
                        let samp_conv: Vec<Option<(CudaSampleCfg, u64)>> = samp
                            .into_iter()
                            .map(|cs| cs.map(|(c, s)| (CudaSampleCfg::from(c), s)))
                            .collect();
                        runner
                            .step_batched_slots(&slots, &toks, &pos, &samp_conv)
                            .map(|_| InkWireAck::Ok)
                    }
                    InkWireCmd::EvalLogitsMm { segs } => (|| {
                        let owned = decode_segments_wire(&segs, &blob)?;
                        let views = borrow_segments(&owned);
                        runner.eval_logits_mm(&views).map(|_| InkWireAck::Ok)
                    })(),
                    InkWireCmd::GenerateMm { segs, max_new, sample, epoch } => (|| {
                        let owned = decode_segments_wire(&segs, &blob)?;
                        let views = borrow_segments(&owned);
                        let gate = TpTokenGate::new_remote(Arc::clone(&mailbox), false, epoch);
                        let sample_owned = sample.map(|(c, s)| (CudaSampleCfg::from(c), s));
                        let sc_ref = sample_owned.as_ref().map(|(c, s)| (c, *s));
                        let mut seq = 0u64;
                        runner
                            .generate_stream_mm(&views, max_new, sc_ref, &mut |_t| {
                                seq += 1;
                                gate.wait(seq)
                            })
                            .map(|_| InkWireAck::Ok)
                    })(),
                    InkWireCmd::VramUsed => Ok(InkWireAck::Vram(runner.vram_used_bytes())),
                };
                let send_res = match res {
                    Ok(ack) => {
                        let payload_json = serde_json::to_string(&ack)?;
                        conn.send_frame(&ClusterAck::Ok { payload_json }, &[])
                    }
                    Err(e) => conn.send_frame(&ClusterAck::Err { message: format!("{e:#}") }, &[]),
                };
                if let Err(e) = send_res {
                    break Err(e);
                }
                if comm.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                    eprintln!("lunatic-local worker: RDMA proxy aborted; exiting session");
                    break Ok(());
                }
            }
        }
    };

    mailbox.abort();
    comm.abort_rdma();
    loop_res
}

/// Runs the `lunatic-local worker` TCP server, dispatching validated sessions to the concrete
/// Rank 1 engine handler across all `TP=2`-capable CUDA model families (`Qwen4Gguf`, `Qwen4Hf`,
/// `Qwen35Gguf`, `Qwen35Hf`, `Flint`, `Inkling`, `NemoChonk`, `GlimmerQ4k`, `GlimmerGeneral`,
/// `NemotronH`, `Neutrino`).
pub fn run_cluster_worker(listen: &str, oneshot: bool, device: usize) -> Result<()> {
    crate::cluster::run_worker(listen, oneshot, device, move |hs, conn| {
        dispatch_cluster_worker(hs, conn, device)
    })
}

/// Like [`run_cluster_worker`], using an already-bound [`std::net::TcpListener`] (handy for
/// zero-port-race loopback tests).
pub fn run_cluster_worker_with_listener(
    listener: std::net::TcpListener,
    oneshot: bool,
    device: usize,
) -> Result<()> {
    crate::cluster::run_worker_with_listener(listener, oneshot, device, move |hs, conn| {
        dispatch_cluster_worker(hs, conn, device)
    })
}

fn dispatch_cluster_worker(
    hs: ClusterHandshake,
    mut conn: ClusterConn,
    device: usize,
) -> Result<()> {
    match hs.engine_kind {
        ClusterEngineKind::Qwen4Gguf => run_qwen4_gguf_worker(hs, &mut conn, device),
        ClusterEngineKind::Qwen4Hf => run_qwen4_hf_worker(hs, &mut conn, device),
        ClusterEngineKind::Qwen35Gguf | ClusterEngineKind::Qwen35Hf => {
            run_qwen35_worker(hs, &mut conn, device)
        }
        ClusterEngineKind::Flint => run_flint_worker(hs, &mut conn, device),
        ClusterEngineKind::Inkling => run_inkling_worker(hs, &mut conn, device),
        ClusterEngineKind::NemoChonk => crate::nemochonk_tp::run_nemochonk_worker(hs, &mut conn, device),
        ClusterEngineKind::Glm5 => crate::glm5_runner::run_glm5_worker(hs, &mut conn, device),
        ClusterEngineKind::GlimmerQ4k => crate::glimmer_q4k::run_glimmer_q4k_worker(hs, conn, device),
        ClusterEngineKind::GlimmerGeneral => crate::glimmer::run_glimmer_general_worker(hs, conn, device),
        ClusterEngineKind::NemotronH => crate::nemotron_h_runner::run_nemotron_h_worker(hs, conn, device),
        ClusterEngineKind::Neutrino => crate::neutrino::run_neutrino_worker(hs, conn, device),
    }
}

#[cfg(test)]
mod cluster_sync_tests {
    use super::*;
    use crate::runtime::{Context, Device};
    use std::sync::Arc;

    #[test]
    fn tp_token_gate_remote_round_trip_burst_and_abort() -> Result<()> {
        if !crate::runtime::has_cuda_gpu()
            || crate::rdma::IbvLib::load().is_err()
            || crate::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
        {
            eprintln!("[skip] tp_token_gate_remote_round_trip_burst_and_abort: no CUDA/RoCEv2");
            return Ok(());
        }
        let dev = Device::get(0)?;
        let ctx = Context::primary(&dev)?;
        let (tx01, rx01) = mpsc::channel::<crate::rdma_proxy::RdmaRingHandshake>();
        let (tx10, rx10) = mpsc::channel::<crate::rdma_proxy::RdmaRingHandshake>();
        let ctx0 = ctx.clone();
        let ctx1 = ctx.clone();
        let (_c0, mb0, _c1, mb1) = std::thread::scope(|s| -> Result<_> {
            let h1 = s.spawn(move || {
                Tp2Comm::open_rdma(&ctx1, 1, 2048, 8, |hs1| {
                    tx10.send(hs1).map_err(|e| anyhow::anyhow!("{e}"))?;
                    rx01.recv().map_err(|e| anyhow::anyhow!("{e}"))
                })
            });
            let (c0, mb0) = Tp2Comm::open_rdma(&ctx0, 0, 2048, 8, |hs0| {
                tx01.send(hs0).map_err(|e| anyhow::anyhow!("{e}"))?;
                rx10.recv().map_err(|e| anyhow::anyhow!("{e}"))
            })?;
            let (c1, mb1) = h1.join().expect("rank1 open_rdma")?;
            Ok((c0, mb0, c1, mb1))
        })?;

        // 1. 8-token burst where token 6 stops (`keep_going = false`) before Rank 1 starts reading
        let gate0 = TpTokenGate::new_remote(Arc::clone(&mb0), true, 1);
        let gate1 = TpTokenGate::new_remote(Arc::clone(&mb1), false, 1);
        for seq in 1u64..=5 {
            gate0.publish(seq, true);
        }
        gate0.publish(6, false);

        for seq in 1u64..=5 {
            assert!(gate1.wait(seq), "expected keep_going=true for seq {seq}");
        }
        assert!(!gate1.wait(6), "expected stop at seq 6");

        // 2. Concurrent multiplexing with TpDraftSync on the same RdmaMailbox (epoch 2)
        let gate0_e2 = TpTokenGate::new_remote(Arc::clone(&mb0), true, 2);
        let gate1_e2 = TpTokenGate::new_remote(Arc::clone(&mb1), false, 2);
        let sync0_e2 = TpDraftSync::new_remote(Arc::clone(&mb0), true, 2);
        let sync1_e2 = TpDraftSync::new_remote(Arc::clone(&mb1), false, 2);

        let blk = [11u32, 22, 33, 44];
        sync0_e2.publish_batch(1, 4, 3, &blk);
        gate0_e2.publish(1, true);
        gate0_e2.publish(2, true);
        sync0_e2.publish_post(1, 1, 2, true);

        let mut recv = [0u32; 16];
        assert_eq!(sync1_e2.wait_batch(1, &mut recv), Some((4, 3)));
        assert_eq!(&recv[..4], &blk);
        assert!(gate1_e2.wait(1));
        assert!(gate1_e2.wait(2));
        assert_eq!(sync1_e2.wait_post(1), Some((1, 2, true)));

        // 3. Remote abort unblocks a waiting Rank 1 cleanly
        let gate0_e3 = TpTokenGate::new_remote(Arc::clone(&mb0), true, 3);
        let gate1_e3 = Arc::new(TpTokenGate::new_remote(Arc::clone(&mb1), false, 3));
        let g1_cl = Arc::clone(&gate1_e3);
        let waiter = std::thread::spawn(move || g1_cl.wait(1));
        std::thread::sleep(std::time::Duration::from_millis(5));
        gate0_e3.abort();
        assert!(!waiter.join().expect("gate waiter"));

        // 4. Local abort on Rank 1 unblocks cleanly
        let gate1_e4 = Arc::new(TpTokenGate::new_remote(Arc::clone(&mb1), false, 4));
        let g1_cl2 = Arc::clone(&gate1_e4);
        let waiter2 = std::thread::spawn(move || g1_cl2.wait(1));
        std::thread::sleep(std::time::Duration::from_millis(5));
        gate1_e4.abort();
        assert!(!waiter2.join().expect("gate waiter2"));
        Ok(())
    }

    #[test]
    fn q4_cluster_wire_mm_segments_and_logits_blob_round_trip() -> Result<()> {
        let img = Arc::new(model::vision::EncodedImage {
            embds: vec![1.25, -0.5, 3.75, 0.0, 42.125, -99.5],
            nx: 3,
            ny: 2,
            n_tokens: 6,
            is_mrope: true,
            encode_ms: 12.5,
        });
        let segs = vec![
            OwnedSegment::Text(vec![10, 20, 30]),
            OwnedSegment::Image(img.clone()),
            OwnedSegment::Text(vec![40, 50]),
        ];
        let (wire, blob) = encode_segments_wire(&segs);
        assert_eq!(blob.len(), 6 * 4);
        let decoded = decode_segments_wire(&wire, &blob)?;
        assert_eq!(decoded.len(), 3);
        match &decoded[0] {
            OwnedSegment::Text(ids) => assert_eq!(ids, &[10, 20, 30]),
            _ => panic!("expected text segment"),
        }
        match &decoded[1] {
            OwnedSegment::Image(d) => {
                assert_eq!(d.embds, img.embds);
                assert_eq!((d.nx, d.ny, d.n_tokens, d.is_mrope), (3, 2, 6, true));
            }
            _ => panic!("expected image segment"),
        }
        match &decoded[2] {
            OwnedSegment::Text(ids) => assert_eq!(ids, &[40, 50]),
            _ => panic!("expected text segment"),
        }

        let logits = vec![-1.5f32, 0.0, 2.25, 17.5];
        let lbytes = f32_slice_to_le_bytes(&logits);
        assert_eq!(le_bytes_to_f32_vec(&lbytes, logits.len())?, logits);
        Ok(())
    }

    #[test]
    fn resolve_cluster_path_makes_relative_paths_absolute_without_canonicalizing() -> Result<()> {
        let cwd = std::env::current_dir()?;
        let rel = Path::new("models/foo/bar.gguf");
        let resolved_rel = resolve_cluster_path(rel)?;
        assert!(resolved_rel.is_absolute());
        assert_eq!(resolved_rel, cwd.join(rel));

        let abs = Path::new("/nonexistent/symlink/model.gguf");
        let resolved_abs = resolve_cluster_path(abs)?;
        assert_eq!(resolved_abs, abs);
        Ok(())
    }
}
