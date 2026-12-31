//! Native zero-`cuBLAS` CUDA inference engine for **Meta Muse Glimmer 1.0 / 1.5 (`muse-glimmer`, 30B dense)**:
//!
//! - 52 dense Transformer layers (`H = 6656`, `FFN = 19968`, `32Q / 2KV × hd 128` GQA-16, gated attention, pre+post RMSNorm)
//! - Exact QAT mixed-activation Blackwell `sm_120a` recipe: `W4A4` `OMMA.SF.16864` NVFP4 on FFN (`73%` of FLOPs) + lossless `W4A8`/`W4A16` on Attention & `lm_head`
//! - Automatic load-time fusion of shared-`.scale` `[attn_q ; attn_k ; attn_v ; attn_gate]` (`[8704, 6656]`) and `[ffn_gate ; ffn_up]` (`[39936, 6656]`)
//! - Tensor-Core `HMMA.16816` `16:1` GQA Split-K decode & block-16 verify + FA2 prefill with inline `sigmoid(gate)` epilogue
//! - Hybrid uncompressed `FP16` SWA-2048 ring (`39` layers) + `Q8_0` (or `FP16`) Global NoPE KV (`13` layers, `1M` ctx in `< 29 GiB` total VRAM)
//! - `gpu_kv_tokens`-guarded SWA `PrefixSlot` multi-turn cache + captured `M = 1` / `M = 8` / `M = 16` CUDA Graphs.

use crate::cluster::{
    ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind, ClusterHandshake, ClusterMaster,
    ClusterPeerLost, PeerSpec, DEFAULT_SHUTDOWN_TIMEOUT,
};
use crate::engine::{resolve_cluster_path, ClusterPeerWatch};
use crate::glimmer_dflash2::{GlimmerDFlash2Config, GlimmerDFlash2Cuda};
use crate::glimmer_q4k::{GlimmerTpComm, GlimmerTpEndpoints};
use crate::params::{
    GlimmerAttnArgs, GlimmerDf2Args, GlimmerElemArgs, GlimmerHeadArgs, GlimmerPagedAttnArgs,
    GlimmerPagedTreeCompactRec, Ink2VocabRedArgs,
};
use crate::qsc_cuda::{pdl_cfg, QscLinear};
use crate::rdma_proxy::{RdmaMailbox, RDMA_MAILBOX_MAX_PAYLOAD};
use crate::runner::{
    env_flag, inkling_sample_seed, sample_host_logits, try_capture_graph, CudaSampleCfg, CudaSpecStats,
};
use crate::runtime::{
    copy_dtod_async, Context, Device, DeviceBuffer, GraphExec, Kernels, LaunchConfig, MemBuffer, Sm, Stream,
};
use crate::weights::upload_f32s;
use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use half::bf16;
use model::flint::read_weight_scale_scalar;
use model::glimmer_vk::GlimmerConfig;
use model::suffix::{suffix_enabled, SuffixDrafter};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Barrier, Mutex};

#[derive(Clone, Copy, Debug)]
struct GlLocal {
    rank: usize,
    n: usize,
}

impl GlLocal {
    fn single() -> Self { Self { rank: 0, n: 1 } }
    fn new(rank: usize, n: usize) -> Self { Self { rank, n } }
    fn nh(&self, cfg: &GlimmerConfig) -> usize { (cfg.n_head as usize / self.n).max(1) }
    fn nkv(&self, cfg: &GlimmerConfig) -> usize { (cfg.n_kv as usize / self.n).max(1) }
    fn n_ff(&self, cfg: &GlimmerConfig) -> usize { (cfg.n_ff as usize / self.n).max(1) }
    fn can_shard_vocab(&self, cfg: &GlimmerConfig) -> bool {
        self.n > 1 && (cfg.vocab_size as usize).is_multiple_of(self.n * 32)
    }
    fn vocab_range(&self, cfg: &GlimmerConfig) -> (usize, usize) {
        let v = cfg.vocab_size as usize;
        if self.can_shard_vocab(cfg) {
            let lv = v / self.n;
            (self.rank * lv, lv)
        } else {
            (0, v)
        }
    }
}

enum GlVocabGather {
    Local {
        buf: Mutex<Vec<f32>>,
        bar: Barrier,
    },
    ClusterMaster {
        master: Arc<Mutex<ClusterMaster>>,
        comm: Arc<GlimmerTpComm>,
    },
    ClusterWorker {
        conn: Arc<Mutex<ClusterConn>>,
        comm: Arc<GlimmerTpComm>,
    },
}

impl GlVocabGather {
    fn new(n_ranks: usize) -> Arc<Self> {
        Arc::new(Self::Local {
            buf: Mutex::new(Vec::new()),
            bar: Barrier::new(n_ranks),
        })
    }

    fn new_cluster_master(
        master: Arc<Mutex<ClusterMaster>>,
        comm: Arc<GlimmerTpComm>,
    ) -> Arc<Self> {
        Arc::new(Self::ClusterMaster { master, comm })
    }

    fn new_cluster_worker(
        conn: Arc<Mutex<ClusterConn>>,
        comm: Arc<GlimmerTpComm>,
    ) -> Arc<Self> {
        Arc::new(Self::ClusterWorker { conn, comm })
    }

    fn gather_rows(
        &self,
        rank: usize,
        v_off: usize,
        v_local: usize,
        full_vocab: usize,
        rows: usize,
        part: &[f32],
    ) -> Result<Vec<f32>> {
        match self {
            Self::Local { buf, bar } => {
                if rank == 0 {
                    let mut g = buf.lock().unwrap();
                    g.resize(rows * full_vocab, 0.0);
                }
                bar.wait();
                {
                    let mut g = buf.lock().unwrap();
                    for r in 0..rows {
                        g[r * full_vocab + v_off..r * full_vocab + v_off + v_local]
                            .copy_from_slice(&part[r * v_local..(r + 1) * v_local]);
                    }
                }
                bar.wait();
                let out = buf.lock().unwrap().clone();
                bar.wait();
                Ok(out)
            }
            Self::ClusterWorker { conn, comm } => {
                if comm.is_rdma_aborted() {
                    return Err(anyhow::Error::new(ClusterPeerLost(
                        comm.rdma_last_error()
                            .unwrap_or_else(|| "Glimmer RDMA aborted during vocab gather".into()),
                    )));
                }
                let mut c = conn
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Glimmer worker conn mutex poisoned"))?;
                c.send_frame(
                    &ClusterAck::Ok {
                        payload_json: String::new(),
                    },
                    bytemuck::cast_slice(part),
                )?;
                Ok(Vec::new())
            }
            Self::ClusterMaster { master, comm } => {
                if comm.is_rdma_aborted() {
                    return Err(anyhow::Error::new(ClusterPeerLost(
                        comm.rdma_last_error()
                            .unwrap_or_else(|| "Glimmer RDMA aborted during vocab gather".into()),
                    )));
                }
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Glimmer master mutex poisoned"))?;
                let (ack, blob): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                if comm.is_rdma_aborted() {
                    return Err(anyhow::Error::new(ClusterPeerLost(
                        comm.rdma_last_error()
                            .unwrap_or_else(|| "Glimmer RDMA aborted during vocab gather".into()),
                    )));
                }
                match ack {
                    ClusterAck::Ok { .. } => {
                        let v_peer = full_vocab.saturating_sub(v_local);
                        ensure!(
                            blob.len() == rows * v_peer * 4,
                            "Glimmer cluster vocab gather size mismatch: got {} B, expected {} B",
                            blob.len(),
                            rows * v_peer * 4
                        );
                        let mut out = vec![0.0f32; rows * full_vocab];
                        let peer_row_bytes = v_peer * 4;
                        for r in 0..rows {
                            out[r * full_vocab + v_off..r * full_vocab + v_off + v_local]
                                .copy_from_slice(&part[r * v_local..(r + 1) * v_local]);
                            bytemuck::cast_slice_mut::<f32, u8>(
                                &mut out[r * full_vocab + v_local..(r + 1) * full_vocab],
                            )
                            .copy_from_slice(&blob[r * peer_row_bytes..(r + 1) * peer_row_bytes]);
                        }
                        Ok(out)
                    }
                    ClusterAck::Err { message } => {
                        bail!("Glimmer cluster rank 1 error during vocab gather: {message}")
                    }
                    other => bail!("unexpected Glimmer cluster vocab gather reply: {other:?}"),
                }
            }
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct GlGeneralClusterOpts {
    kv_bf16: bool,
    hf_bf16: bool,
    eff_chunk: usize,
    small_slot: usize,
    bulk_slot: usize,
    syncs_per_step: i32,
    dma_min_bytes: usize,
}

const GL_MB_MAX_CHUNK: usize = RDMA_MAILBOX_MAX_PAYLOAD - 8;

fn gl_mb_send_framed(
    mb: &RdmaMailbox,
    tx_seq: &AtomicU64,
    ack_seq: &AtomicU64,
    payload: &[u8],
) -> Result<()> {
    let total = payload.len();
    let total_u32 = u32::try_from(total).context("Glimmer mailbox frame exceeds u32")?;
    if total <= GL_MB_MAX_CHUNK {
        let mut frame = Vec::with_capacity(4 + total);
        frame.extend_from_slice(&total_u32.to_le_bytes());
        frame.extend_from_slice(payload);
        let s = tx_seq.fetch_add(1, Ordering::AcqRel) + 1;
        mb.send_bytes(s, &frame)
            .map_err(|e| anyhow::Error::new(ClusterPeerLost(format!("Glimmer mailbox send: {e}"))))?;
        return Ok(());
    }
    let mut off = 0usize;
    let mut first = true;
    while off < total {
        let take = (total - off).min(GL_MB_MAX_CHUNK);
        let mut frame = Vec::with_capacity((if first { 4 } else { 0 }) + take);
        if first {
            frame.extend_from_slice(&total_u32.to_le_bytes());
            first = false;
        }
        frame.extend_from_slice(&payload[off..off + take]);
        let s = tx_seq.fetch_add(1, Ordering::AcqRel) + 1;
        mb.send_bytes(s, &frame)
            .map_err(|e| anyhow::Error::new(ClusterPeerLost(format!("Glimmer mailbox chunk send: {e}"))))?;
        off += take;
        if off < total {
            let a = ack_seq.fetch_add(1, Ordering::AcqRel) + 1;
            let _ = mb
                .recv_bytes(a)
                .ok_or_else(|| anyhow::Error::new(ClusterPeerLost("Glimmer mailbox chunk ack aborted".into())))?;
        }
    }
    Ok(())
}

fn gl_mb_recv_framed(
    mb: &RdmaMailbox,
    rx_seq: &AtomicU64,
    ack_seq: &AtomicU64,
) -> Result<Vec<u8>> {
    let s = rx_seq.fetch_add(1, Ordering::AcqRel) + 1;
    let first = mb
        .recv_bytes(s)
        .ok_or_else(|| anyhow::Error::new(ClusterPeerLost("Glimmer mailbox recv aborted".into())))?;
    ensure!(first.len() >= 4, "truncated Glimmer mailbox header");
    let total = u32::from_le_bytes(first[0..4].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&first[4..]);
    while out.len() < total {
        let a = ack_seq.fetch_add(1, Ordering::AcqRel) + 1;
        mb.send_bytes(a, &[0u8])
            .map_err(|e| anyhow::Error::new(ClusterPeerLost(format!("Glimmer mailbox chunk ack: {e}"))))?;
        let s = rx_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let chunk = mb
            .recv_bytes(s)
            .ok_or_else(|| anyhow::Error::new(ClusterPeerLost("Glimmer mailbox chunk recv aborted".into())))?;
        out.extend_from_slice(&chunk);
    }
    ensure!(
        out.len() == total,
        "Glimmer mailbox payload length mismatch ({} != {total})",
        out.len()
    );
    Ok(out)
}

fn gl_push_u32_slice(buf: &mut Vec<u8>, s: &[u32]) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytemuck::cast_slice(s));
}

fn gl_read_u32_slice(data: &[u8], off: &mut usize) -> Result<Vec<u32>> {
    ensure!(*off + 4 <= data.len(), "truncated u32 slice len");
    let n = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap()) as usize;
    *off += 4;
    let bytes = n.checked_mul(4).context("u32 slice len overflow")?;
    ensure!(*off + bytes <= data.len(), "truncated u32 slice body");
    let mut out = vec![0u32; n];
    bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(&data[*off..*off + bytes]);
    *off += bytes;
    Ok(out)
}

fn gl_read_u64(data: &[u8], off: &mut usize) -> Result<u64> {
    ensure!(*off + 8 <= data.len(), "truncated u64");
    let v = u64::from_le_bytes(data[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

fn gl_read_u32(data: &[u8], off: &mut usize) -> Result<u32> {
    ensure!(*off + 4 <= data.len(), "truncated u32");
    let v = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn gl_read_u8(data: &[u8], off: &mut usize) -> Result<u8> {
    ensure!(*off + 1 <= data.len(), "truncated u8");
    let v = data[*off];
    *off += 1;
    Ok(v)
}

fn encode_gl_cmd(cmd: &GlWorkerCmd, want_ack: bool) -> Result<Vec<u8>> {
    let mut b = Vec::with_capacity(64);
    let ack_bit: u8 = if want_ack { 0x80 } else { 0 };
    match cmd {
        GlWorkerCmd::Reset(_) => b.push(0 | 0x80),
        GlWorkerCmd::SavePrefix { ephemeral, min_len } => {
            b.push(1 | ack_bit);
            b.push(u8::from(*ephemeral));
            b.extend_from_slice(&(*min_len as u64).to_le_bytes());
        }
        GlWorkerCmd::RestorePrefix { prompt, allow_exact } => {
            b.push(2 | ack_bit);
            b.push(u8::from(*allow_exact));
            gl_push_u32_slice(&mut b, prompt);
        }
        GlWorkerCmd::RewindZero => b.push(3 | ack_bit),
        GlWorkerCmd::TruncateKvHist { len } => {
            b.push(4 | ack_bit);
            b.extend_from_slice(&(*len as u64).to_le_bytes());
        }
        GlWorkerCmd::StashChatGlob { pfx, max_dirty } => {
            b.push(5 | ack_bit);
            b.extend_from_slice(&(*max_dirty as u64).to_le_bytes());
            gl_push_u32_slice(&mut b, pfx);
        }
        GlWorkerCmd::PopChatGlob => b.push(6 | ack_bit),
        GlWorkerCmd::Prefill { prompt, want_last_logits, df2_win } => {
            b.push(7 | ack_bit);
            b.push(u8::from(*want_last_logits));
            b.extend_from_slice(&(*df2_win as u64).to_le_bytes());
            gl_push_u32_slice(&mut b, prompt);
        }
        GlWorkerCmd::AdvanceM1 { tok, pos, want_logits } => {
            b.push(8 | ack_bit);
            b.push(u8::from(*want_logits));
            b.extend_from_slice(&tok.to_le_bytes());
            b.extend_from_slice(&(*pos as u64).to_le_bytes());
        }
        GlWorkerCmd::VerifyTree { toks, pos0, parents } => {
            b.push(9 | ack_bit);
            b.extend_from_slice(&(*pos0 as u64).to_le_bytes());
            gl_push_u32_slice(&mut b, toks);
            b.extend_from_slice(bytemuck::cast_slice(parents));
        }
        GlWorkerCmd::VerifyBatchGreedy { toks, pos0 } => {
            b.push(10 | ack_bit);
            b.extend_from_slice(&(*pos0 as u64).to_le_bytes());
            gl_push_u32_slice(&mut b, toks);
        }
        GlWorkerCmd::VerifyBatchLogits { toks, pos0 } => {
            b.push(11 | ack_bit);
            b.extend_from_slice(&(*pos0 as u64).to_le_bytes());
            gl_push_u32_slice(&mut b, toks);
        }
        GlWorkerCmd::CompactTree { pos, path, count } => {
            b.push(12 | ack_bit);
            b.extend_from_slice(&(*pos as u64).to_le_bytes());
            b.push(*count as u8);
            for &p in path {
                b.push(p as u8);
            }
        }
        GlWorkerCmd::CommitHist { cur_pos, slice } => {
            b.push(13 | ack_bit);
            b.extend_from_slice(&(*cur_pos as u64).to_le_bytes());
            gl_push_u32_slice(&mut b, slice);
        }
        GlWorkerCmd::Shutdown => b.push(14),
    }
    Ok(b)
}

enum GlDecodedCmd {
    Reset,
    SavePrefix { ephemeral: bool, min_len: usize },
    RestorePrefix { prompt: Vec<u32>, allow_exact: bool },
    RewindZero,
    TruncateKvHist { len: usize },
    StashChatGlob { pfx: Vec<u32>, max_dirty: usize },
    PopChatGlob,
    Prefill { prompt: Vec<u32>, want_last_logits: bool, df2_win: usize },
    AdvanceM1 { tok: u32, pos: usize, want_logits: bool },
    VerifyTree { toks: Vec<u32>, pos0: usize, parents: [u32; 64] },
    VerifyBatchGreedy { toks: Vec<u32>, pos0: usize },
    VerifyBatchLogits { toks: Vec<u32>, pos0: usize },
    CompactTree { pos: usize, path: [usize; 16], count: usize },
    CommitHist { cur_pos: usize, slice: Vec<u32> },
    Shutdown,
}

fn decode_gl_cmd(data: &[u8]) -> Result<(GlDecodedCmd, bool)> {
    let mut off = 0usize;
    let raw_tag = gl_read_u8(data, &mut off)?;
    let want_ack = (raw_tag & 0x80) != 0;
    let tag = raw_tag & 0x7F;
    let cmd = match tag {
        0 => GlDecodedCmd::Reset,
        1 => {
            let ephemeral = gl_read_u8(data, &mut off)? != 0;
            let min_len = gl_read_u64(data, &mut off)? as usize;
            GlDecodedCmd::SavePrefix { ephemeral, min_len }
        }
        2 => {
            let allow_exact = gl_read_u8(data, &mut off)? != 0;
            let prompt = gl_read_u32_slice(data, &mut off)?;
            GlDecodedCmd::RestorePrefix { prompt, allow_exact }
        }
        3 => GlDecodedCmd::RewindZero,
        4 => {
            let len = gl_read_u64(data, &mut off)? as usize;
            GlDecodedCmd::TruncateKvHist { len }
        }
        5 => {
            let max_dirty = gl_read_u64(data, &mut off)? as usize;
            let pfx = gl_read_u32_slice(data, &mut off)?;
            GlDecodedCmd::StashChatGlob { pfx, max_dirty }
        }
        6 => GlDecodedCmd::PopChatGlob,
        7 => {
            let want_last_logits = gl_read_u8(data, &mut off)? != 0;
            let df2_win = gl_read_u64(data, &mut off)? as usize;
            let prompt = gl_read_u32_slice(data, &mut off)?;
            GlDecodedCmd::Prefill { prompt, want_last_logits, df2_win }
        }
        8 => {
            let want_logits = gl_read_u8(data, &mut off)? != 0;
            let tok = gl_read_u32(data, &mut off)?;
            let pos = gl_read_u64(data, &mut off)? as usize;
            GlDecodedCmd::AdvanceM1 { tok, pos, want_logits }
        }
        9 => {
            let pos0 = gl_read_u64(data, &mut off)? as usize;
            let toks = gl_read_u32_slice(data, &mut off)?;
            ensure!(off + 64 * 4 <= data.len(), "truncated VerifyTree parents");
            let mut parents = [0u32; 64];
            bytemuck::cast_slice_mut::<u32, u8>(&mut parents).copy_from_slice(&data[off..off + 256]);
            GlDecodedCmd::VerifyTree { toks, pos0, parents }
        }
        10 => {
            let pos0 = gl_read_u64(data, &mut off)? as usize;
            let toks = gl_read_u32_slice(data, &mut off)?;
            GlDecodedCmd::VerifyBatchGreedy { toks, pos0 }
        }
        11 => {
            let pos0 = gl_read_u64(data, &mut off)? as usize;
            let toks = gl_read_u32_slice(data, &mut off)?;
            GlDecodedCmd::VerifyBatchLogits { toks, pos0 }
        }
        12 => {
            let pos = gl_read_u64(data, &mut off)? as usize;
            let count = gl_read_u8(data, &mut off)? as usize;
            ensure!(off + 16 <= data.len(), "truncated CompactTree path");
            let mut path = [0usize; 16];
            for i in 0..16 {
                path[i] = data[off + i] as usize;
            }
            GlDecodedCmd::CompactTree { pos, path, count }
        }
        13 => {
            let cur_pos = gl_read_u64(data, &mut off)? as usize;
            let slice = gl_read_u32_slice(data, &mut off)?;
            GlDecodedCmd::CommitHist { cur_pos, slice }
        }
        14 => GlDecodedCmd::Shutdown,
        other => bail!("unknown Glimmer cluster cmd tag {other}"),
    };
    Ok((cmd, want_ack))
}

struct GlTpState {
    local: GlLocal,
    ep: GlimmerTpEndpoints,
    syncs_per_step: i32,
    vocab_gather: Arc<GlVocabGather>,
    _comm_keepalive: Arc<GlimmerTpComm>,
}

enum GlWorkerCmd {
    Reset(mpsc::SyncSender<Result<()>>),
    SavePrefix { ephemeral: bool, min_len: usize },
    RestorePrefix { prompt: Vec<u32>, allow_exact: bool },
    RewindZero,
    TruncateKvHist { len: usize },
    StashChatGlob { pfx: Vec<u32>, max_dirty: usize },
    PopChatGlob,
    Prefill { prompt: Vec<u32>, want_last_logits: bool, df2_win: usize },
    AdvanceM1 { tok: u32, pos: usize, want_logits: bool },
    VerifyTree { toks: Vec<u32>, pos0: usize, parents: [u32; 64] },
    VerifyBatchGreedy { toks: Vec<u32>, pos0: usize },
    VerifyBatchLogits { toks: Vec<u32>, pos0: usize },
    CompactTree { pos: usize, path: [usize; 16], count: usize },
    CommitHist { cur_pos: usize, slice: Vec<u32> },
    Shutdown,
}

enum GlRank1Handle {
    Local {
        tx: Option<mpsc::Sender<GlWorkerCmd>>,
        join: Option<std::thread::JoinHandle<()>>,
        dev_name: String,
        vram_bytes: usize,
    },
    Cluster {
        master: Arc<Mutex<ClusterMaster>>,
        mailbox: Arc<RdmaMailbox>,
        tx_seq: AtomicU64,
        ack_seq: AtomicU64,
        unacked: AtomicU32,
        comm: Arc<GlimmerTpComm>,
        peer_watch: Option<ClusterPeerWatch>,
        dev_name: String,
        vram_bytes: usize,
        shut_down: AtomicBool,
    },
}

impl GlRank1Handle {
    fn dev_name(&self) -> &str {
        match self {
            Self::Local { dev_name, .. } | Self::Cluster { dev_name, .. } => dev_name,
        }
    }

    fn vram_bytes(&self) -> usize {
        match self {
            Self::Local { vram_bytes, .. } | Self::Cluster { vram_bytes, .. } => *vram_bytes,
        }
    }

    fn is_cluster(&self) -> bool {
        matches!(self, Self::Cluster { .. })
    }

    fn note_gpu_barrier(&self) {
        if let Self::Cluster { unacked, .. } = self {
            unacked.store(0, Ordering::Release);
        }
    }

    fn send(&self, cmd: GlWorkerCmd) -> Result<()> {
        match self {
            Self::Local { tx, .. } => {
                if let Some(tx) = tx {
                    tx.send(cmd).map_err(|_| {
                        anyhow::anyhow!("GlimmerCuda TP=2 rank-1 worker exited unexpectedly")
                    })?;
                }
                Ok(())
            }
            Self::Cluster {
                mailbox,
                tx_seq,
                ack_seq,
                unacked,
                comm,
                ..
            } => {
                if comm.is_rdma_aborted() {
                    return Err(anyhow::Error::new(ClusterPeerLost(
                        comm.rdma_last_error()
                            .unwrap_or_else(|| "Glimmer RDMA proxy aborted".into()),
                    )));
                }
                comm.wake_rdma();
                let is_gpu_op = matches!(
                    cmd,
                    GlWorkerCmd::Prefill { .. }
                        | GlWorkerCmd::AdvanceM1 { .. }
                        | GlWorkerCmd::VerifyTree { .. }
                        | GlWorkerCmd::VerifyBatchGreedy { .. }
                        | GlWorkerCmd::VerifyBatchLogits { .. }
                );
                let is_reset = matches!(cmd, GlWorkerCmd::Reset(_));
                // Keep at most 3 unacked slots in flight (RDMA_MAILBOX_SLOTS = 4).
                let want_ack = is_reset
                    || (!is_gpu_op && unacked.load(Ordering::Acquire) >= 2);
                let encoded = encode_gl_cmd(&cmd, want_ack)?;
                let multi_chunk = encoded.len() > GL_MB_MAX_CHUNK;
                gl_mb_send_framed(mailbox, tx_seq, ack_seq, &encoded)?;
                if want_ack {
                    let a = ack_seq.fetch_add(1, Ordering::AcqRel) + 1;
                    let reply = mailbox.recv_bytes(a).ok_or_else(|| {
                        anyhow::Error::new(ClusterPeerLost("Glimmer mailbox ack aborted".into()))
                    })?;
                    unacked.store(0, Ordering::Release);
                    if !reply.is_empty() && reply[0] != 0 {
                        let msg = String::from_utf8_lossy(&reply[1..]);
                        bail!("GlimmerCuda cluster rank 1 error: {msg}");
                    }
                    if let GlWorkerCmd::Reset(ack_tx) = cmd {
                        let _ = ack_tx.send(Ok(()));
                    }
                } else if multi_chunk {
                    // Multi-chunk transfer already synchronized through the penultimate chunk.
                    unacked.store(1, Ordering::Release);
                } else {
                    unacked.fetch_add(1, Ordering::AcqRel);
                }
                Ok(())
            }
        }
    }

    fn shutdown_cluster(&mut self) {
        if let Self::Cluster {
            master,
            mailbox,
            tx_seq,
            ack_seq,
            comm,
            peer_watch,
            shut_down,
            ..
        } = self
        {
            if shut_down.swap(true, Ordering::AcqRel) {
                return;
            }
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if !comm.is_rdma_aborted() {
                if let Ok(enc) = encode_gl_cmd(&GlWorkerCmd::Shutdown, false) {
                    let _ = gl_mb_send_framed(mailbox, tx_seq, ack_seq, &enc);
                }
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            comm.abort_rdma();
        }
    }
}

impl Drop for GlRank1Handle {
    fn drop(&mut self) {
        match self {
            Self::Local { tx, join, .. } => {
                if let Some(tx) = tx.take() {
                    let _ = tx.send(GlWorkerCmd::Shutdown);
                }
                if let Some(j) = join.take() {
                    let _ = j.join();
                }
            }
            Self::Cluster { .. } => self.shutdown_cluster(),
        }
    }
}

pub const GLIMMER_DEFAULT_CHUNK_LARGE_VRAM: usize = 4096;
pub const GLIMMER_DEFAULT_CHUNK_STD: usize = 512;
pub const GLIMMER_IMAGE_PATCH_TOKEN_ID: u32 = 200092;
pub const GLIMMER_KV_PAGE_SIZE: usize = 256;
pub const GLIMMER_MAX_SLOTS: usize = 64;
const GLIMMER_MAX_DFLASH_M: usize = 16;
const GLIMMER_MAX_VERIFY_M: usize = 64;
const GLIMMER_MAX_BURST_M: usize = 64;
const GLIMMER_HEAD_PARTS: usize = 64;
const GLIMMER_MAX_SPLIT_K: usize = 96;
const GLIMMER_PART_ROWS_CAP: usize = 6144; // >= 64 * 96 (6144) and covers m <= 512 tail Split-K!
const GLIMMER_LONG_M1_POS_MIN: usize = 16_384;
const GLIMMER_PF_RING_SLOTS: usize = 8;
const GLIMMER_FRAME_SLOT_BYTES: usize = 1024;
pub const GLIMMER_DEFAULT_TAPS: [usize; 5] = [2, 14, 26, 38, 50];

struct MmImageSpan<'a> {
    start: usize,
    n_tokens: usize,
    embds: &'a [f32],
}

/// Non-zero 64-bit digest of a single `EncodedImage` row (`0` is reserved strictly for text tokens).
#[inline]
fn hash_glimmer_image_row(ny: usize, nx: usize, row_idx: usize, row_f32: &[f32]) -> u64 {
    #[inline]
    fn mix64(mut z: u64) -> u64 {
        z ^= z >> 30;
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 27;
        z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    let mut h = mix64(((ny as u64) << 32) | (nx as u64));
    h ^= mix64((row_idx as u64).wrapping_add(0x9E37_79B9_7F4A_7C15));
    let mut chunks = row_f32.chunks_exact(2);
    for pair in &mut chunks {
        let w = (pair[0].to_bits() as u64) | ((pair[1].to_bits() as u64) << 32);
        h = h.wrapping_mul(0x1000_0000_01B3) ^ mix64(w);
    }
    for &rem in chunks.remainder() {
        h = h.wrapping_mul(0x1000_0000_01B3) ^ mix64(rem.to_bits() as u64);
    }
    let out = mix64(h);
    if out == 0 { 1 } else { out }
}

#[inline]
fn xorshift64_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))) as f32
}

fn filtered_top_probs(logits: &[f32], cfg: &CudaSampleCfg) -> (Vec<(f32, u32)>, Vec<f32>, f32) {
    let k = if cfg.top_k == 0 { 64 } else { cfg.top_k.min(64) };
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((v, i as u32));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
        } else if v > top[k - 1].0 {
            top[k - 1] = (v, i as u32);
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        }
    }
    if top.is_empty() {
        return (top, Vec::new(), 0.0);
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let max = top[0].0;
    let mut probs: Vec<f32> = top.iter().map(|&(v, _)| ((v - max) / cfg.temp).exp()).collect();
    if cfg.min_p > 0.0 {
        let floor = probs[0] * cfg.min_p;
        let keep = probs.iter().take_while(|&&p| p >= floor).count().max(1);
        probs.truncate(keep);
    }
    let mut n = probs.len();
    let mut sum: f32 = probs.iter().sum();
    if cfg.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = n;
        for (j, &p) in probs.iter().enumerate() {
            cum += p / sum;
            if cum >= cfg.top_p {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n);
        probs.truncate(n);
        sum = probs.iter().sum();
    }
    top.truncate(probs.len());
    (top, probs, sum)
}

/// Exact point-mass (`q(x) = 1[x == proposal]`) Leviathan/Chen speculative rejection step for `T > 0`:
/// Accepts `proposal` with probability `p_target(proposal)`; on rejection, samples from `p_target`
/// with `p_target(proposal) = 0` renormalized over `x != proposal` (safe when `p_target(proposal) == 1.0` or `0.0`).
pub fn sample_point_mass_spec_step(
    logits: &[f32],
    proposal: u32,
    cfg: &CudaSampleCfg,
    rng: &mut u64,
) -> (bool, u32) {
    if cfg.temp <= 0.0 {
        let best = logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map_or(0, |(i, _)| i as u32);
        return (best == proposal, best);
    }
    let (top, mut probs, sum) = filtered_top_probs(logits, cfg);
    if top.is_empty() || sum <= 0.0 {
        return (false, 0);
    }
    let prop_pos = top.iter().position(|&(_, id)| id == proposal);
    let p_prop = prop_pos.map_or(0.0, |j| (probs[j] / sum).clamp(0.0, 1.0));
    let u = xorshift64_f32(rng);
    if u < p_prop {
        return (true, proposal);
    }
    if let Some(j) = prop_pos {
        probs[j] = 0.0;
    }
    let rem_sum: f32 = probs.iter().sum();
    if rem_sum <= 0.0 {
        return (true, proposal);
    }
    let r = xorshift64_f32(rng) * rem_sum;
    let mut acc = 0.0f32;
    let mut last_valid = top[0].1;
    for (j, &p) in probs.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        last_valid = top[j].1;
        acc += p;
        if r <= acc {
            return (false, top[j].1);
        }
    }
    (false, last_valid)
}

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn read_opt_scale(g: &Gguf, weight_name: &str) -> Result<Option<f32>> {
    let Some(prefix) = weight_name.strip_suffix(".weight") else {
        return Ok(None);
    };
    let sname = format!("{prefix}.scale");
    if let Some(t) = g.tensors.iter().find(|t| t.name == sname) {
        let bytes = g.tensor_bytes(&t.name)?;
        if bytes.len() >= 4 {
            return Ok(Some(f32::from_le_bytes(bytes[0..4].try_into().unwrap())));
        }
    }
    Ok(None)
}

fn gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    ensure!(
        t.dims.len() >= 2 && t.dims[2..].iter().all(|&d| d == 1),
        "{name}: expected 2D tensor, got {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let src_rb = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let src = g.tensor_bytes(name)?;
    let scale = read_weight_scale_scalar(g, name)?;
    let mut out = vec![0u8; rows * cols * 2];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(64).max(1);
    let rows_per = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(rows_per * cols * 2).enumerate() {
            let r0 = ti * rows_per;
            let n_r = dst_chunk.len() / (cols * 2);
            let src_chunk = &src[r0 * src_rb..(r0 + n_r) * src_rb];
            s.spawn(move || {
                let mut frow = vec![0.0f32; cols];
                for r in 0..n_r {
                    dequant_row(canon, &src_chunk[r * src_rb..(r + 1) * src_rb], &mut frow);
                    let dst_r = &mut dst_chunk[r * cols * 2..(r + 1) * cols * 2];
                    for (c, &v) in frow.iter().enumerate() {
                        let b = bf16::from_f32(v * scale).to_bits().to_le_bytes();
                        dst_r[c * 2] = b[0];
                        dst_r[c * 2 + 1] = b[1];
                    }
                }
            });
        }
    });
    Ok(out)
}

enum DevGlimmerQkvg {
    Fused(QscLinear),
    Split {
        w_q: QscLinear,
        w_k: QscLinear,
        w_v: QscLinear,
        w_gate: QscLinear,
    },
}

enum DevGlimmerFfnGu {
    Fused(QscLinear),
    Split {
        w_gate: QscLinear,
        w_up: QscLinear,
    },
}

struct DevGlimmerLayer {
    is_swa: bool,
    use_rope: bool,
    kv_slot: u32,
    tap_slot: i32,
    attn_norm: DeviceBuffer,
    post_attn_norm: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    post_ffn_norm: DeviceBuffer,
    qk_norms: DeviceBuffer,
    w_qkvg: DevGlimmerQkvg,
    w_o: QscLinear,
    w_ffn_gu: DevGlimmerFfnGu,
    w_ffn_down: QscLinear,
    ffn_down_input_scale: Option<f32>,
}

impl DevGlimmerLayer {
    fn allocated_bytes(&self) -> usize {
        let qkvg_b = match &self.w_qkvg {
            DevGlimmerQkvg::Fused(w) => w.device_bytes(),
            DevGlimmerQkvg::Split { w_q, w_k, w_v, w_gate } => {
                w_q.device_bytes() + w_k.device_bytes() + w_v.device_bytes() + w_gate.device_bytes()
            }
        };
        let gu_b = match &self.w_ffn_gu {
            DevGlimmerFfnGu::Fused(w) => w.device_bytes(),
            DevGlimmerFfnGu::Split { w_gate, w_up } => w_gate.device_bytes() + w_up.device_bytes(),
        };
        self.attn_norm.len()
            + self.post_attn_norm.len()
            + self.ffn_norm.len()
            + self.post_ffn_norm.len()
            + self.qk_norms.len()
            + qkvg_b
            + self.w_o.device_bytes()
            + gu_b
            + self.w_ffn_down.device_bytes()
    }
}

struct GlimmerWeights {
    embed_w: MemBuffer,
    layers: Vec<DevGlimmerLayer>,
    out_norm: DeviceBuffer,
    w_output: QscLinear,
    df2_w_output: Option<QscLinear>,
}

impl GlimmerWeights {
    fn df2_target_w_out(&self) -> &QscLinear {
        self.df2_w_output.as_ref().unwrap_or(&self.w_output)
    }

    fn allocated_bytes(&self) -> usize {
        self.embed_w.len()
            + self.layers.iter().map(DevGlimmerLayer::allocated_bytes).sum::<usize>()
            + self.out_norm.len()
            + self.w_output.device_bytes()
            + self.df2_w_output.as_ref().map_or(0, QscLinear::device_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        ctx: &Context,
        kernels: &Kernels,
        stream: &Stream,
        g: &Gguf,
        sc: &Sidecar,
        cfg: &GlimmerConfig,
        target_layers: &[usize],
        local: GlLocal,
        want_df2_unpacked: bool,
        eff_budget0: Option<usize>,
    ) -> Result<Self> {
        let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
        let embed_w = MemBuffer::upload_host_mapped_or_device(ctx, &emb_bf)?;
        if let Some(ee) = sc.tensor("token_embd.weight") {
            sc.advise_dontneed(ee);
        }

        let h = cfg.n_embd as usize;
        let n_ff = local.n_ff(cfg);
        let nh = local.nh(cfg);
        let nkv = local.nkv(cfg);
        let hd = cfg.head_dim as usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let q_row0 = local.rank * q_dim;
        let kv_row0 = local.rank * kv_dim;
        let ff_row0 = local.rank * n_ff;
        let dontneed = local.n == 1;
        let n_layer = cfg.n_layer as usize;

        let mut layers = Vec::with_capacity(n_layer);
        let mut swa_idx = 0u32;
        let mut glob_idx = 0u32;

        for l in 0..n_layer {
            let pfx = |s: &str| format!("blk.{l}.{s}");
            let is_swa = cfg.is_swa[l];
            let use_rope = cfg.use_rope[l];
            let kv_slot = if is_swa {
                let s = swa_idx;
                swa_idx += 1;
                s
            } else {
                let s = glob_idx;
                glob_idx += 1;
                s
            };
            let tap_slot = target_layers
                .iter()
                .position(|&tl| tl == l + 1)
                .map(|i| i as i32)
                .unwrap_or(-1);

            let attn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let post_attn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
            let ffn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("ffn_norm.weight"))?)?;
            let post_ffn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("post_ffw_norm.weight"))?)?;
            let mut qkn = gguf_f32(g, &pfx("attn_q_norm.weight"))?;
            qkn.extend_from_slice(&gguf_f32(g, &pfx("attn_k_norm.weight"))?);
            let qk_norms = upload_f32s(ctx, &qkn)?;

            let q_name = pfx("attn_q.weight");
            let k_name = pfx("attn_k.weight");
            let v_name = pfx("attn_v.weight");
            let g_name = pfx("attn_gate.weight");
            let o_name = pfx("attn_output.weight");
            let q_sc = read_opt_scale(g, &q_name)?;
            let k_sc = read_opt_scale(g, &k_name)?;
            let v_sc = read_opt_scale(g, &v_name)?;
            let g_sc = read_opt_scale(g, &g_name)?;
            let o_sc = read_opt_scale(g, &o_name)?;

            let can_merge_qkvg = q_sc == k_sc && q_sc == v_sc && q_sc == g_sc && !env_flag("GLIMMER_NO_MERGE");
            let up_rows = |name: &str, row0: usize, nr: usize, scale: Option<f32>| -> Result<QscLinear> {
                if local.n == 1 {
                    QscLinear::upload_full(ctx, sc, name, scale, true)
                } else {
                    QscLinear::upload_submatrix(ctx, sc, name, row0, nr, 0, h, scale, false)
                }
            };
            let w_qkvg = if can_merge_qkvg {
                let parts = [
                    (q_name.as_str(), q_row0, q_dim),
                    (k_name.as_str(), kv_row0, kv_dim),
                    (v_name.as_str(), kv_row0, kv_dim),
                    (g_name.as_str(), q_row0, q_dim),
                ];
                if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, q_sc, dontneed)? {
                    DevGlimmerQkvg::Fused(fused)
                } else {
                    DevGlimmerQkvg::Split {
                        w_q: up_rows(&q_name, q_row0, q_dim, q_sc)?,
                        w_k: up_rows(&k_name, kv_row0, kv_dim, k_sc)?,
                        w_v: up_rows(&v_name, kv_row0, kv_dim, v_sc)?,
                        w_gate: up_rows(&g_name, q_row0, q_dim, g_sc)?,
                    }
                }
            } else {
                DevGlimmerQkvg::Split {
                    w_q: up_rows(&q_name, q_row0, q_dim, q_sc)?,
                    w_k: up_rows(&k_name, kv_row0, kv_dim, k_sc)?,
                    w_v: up_rows(&v_name, kv_row0, kv_dim, v_sc)?,
                    w_gate: up_rows(&g_name, q_row0, q_dim, g_sc)?,
                }
            };
            let w_o = if local.n == 1 {
                QscLinear::upload_full(ctx, sc, &o_name, o_sc, true)?
            } else {
                QscLinear::upload_submatrix(ctx, sc, &o_name, 0, h, q_row0, q_dim, o_sc, false)?
            };

            let fg_name = pfx("ffn_gate.weight");
            let fu_name = pfx("ffn_up.weight");
            let fd_name = pfx("ffn_down.weight");
            let fg_sc = read_opt_scale(g, &fg_name)?;
            let fu_sc = read_opt_scale(g, &fu_name)?;
            let fd_sc = read_opt_scale(g, &fd_name)?;

            let can_merge_gu = fg_sc == fu_sc && !env_flag("GLIMMER_NO_MERGE");
            let w_ffn_gu = if can_merge_gu {
                let parts = [(fg_name.as_str(), ff_row0, n_ff), (fu_name.as_str(), ff_row0, n_ff)];
                if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, fg_sc, dontneed)? {
                    DevGlimmerFfnGu::Fused(fused)
                } else {
                    DevGlimmerFfnGu::Split {
                        w_gate: up_rows(&fg_name, ff_row0, n_ff, fg_sc)?,
                        w_up: up_rows(&fu_name, ff_row0, n_ff, fu_sc)?,
                    }
                }
            } else {
                DevGlimmerFfnGu::Split {
                    w_gate: up_rows(&fg_name, ff_row0, n_ff, fg_sc)?,
                    w_up: up_rows(&fu_name, ff_row0, n_ff, fu_sc)?,
                }
            };
            let w_ffn_down = if local.n == 1 {
                QscLinear::upload_full(ctx, sc, &fd_name, fd_sc, true)?
            } else {
                QscLinear::upload_submatrix(ctx, sc, &fd_name, 0, h, ff_row0, n_ff, fd_sc, false)?
            };

            layers.push(DevGlimmerLayer {
                is_swa,
                use_rope,
                kv_slot,
                tap_slot,
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm,
                qk_norms,
                w_qkvg,
                w_o,
                w_ffn_gu,
                w_ffn_down,
                ffn_down_input_scale: None,
            });
        }

        let out_norm = upload_f32s(ctx, &gguf_f32(g, "output_norm.weight")?)?;
        let out_sc = read_opt_scale(g, "output.weight")?;
        let (v_off, v_local) = local.vocab_range(cfg);
        let mut w_output = if local.can_shard_vocab(cfg) {
            QscLinear::upload_submatrix(ctx, sc, "output.weight", v_off, v_local, 0, h, out_sc, false)?
        } else {
            QscLinear::upload_full(ctx, sc, "output.weight", out_sc, false)?
        };
        let loaded_before_screen = embed_w.len()
            + layers.iter().map(DevGlimmerLayer::allocated_bytes).sum::<usize>()
            + out_norm.len()
            + w_output.device_bytes();
        let mut eff_free = eff_budget0.map_or_else(
            || ctx.mem_info().map(|(f, _)| f).unwrap_or(0),
            |b0| b0.saturating_sub(loaded_before_screen),
        );
        if local.n == 1 {
            if !w_output.enable_q6kp_screen(ctx, kernels, stream)? && eff_free >= (512usize << 20) {
                let _ = w_output.enable_q8p_screen(ctx, kernels, stream)?;
                let hi4_b = w_output.q8p_hi4.as_ref().map_or(0, DeviceBuffer::len);
                eff_free = eff_budget0.map_or_else(
                    || ctx.mem_info().map(|(f, _)| f).unwrap_or(0),
                    |b0| b0.saturating_sub(loaded_before_screen.saturating_add(hi4_b)),
                );
            }
        }
        let df2_w_output = if local.can_shard_vocab(cfg) && want_df2_unpacked {
            Some(QscLinear::upload_full(ctx, sc, "output.weight", out_sc, false)?)
        } else if local.n == 1
            && w_output.is_q6kp()
            && (want_df2_unpacked || eff_free >= (1usize << 30))
        {
            Some(QscLinear::upload_full(ctx, sc, "output.weight", out_sc, false)?)
        } else {
            None
        };

        if dontneed {
            g.advise_dontneed();
            sc.advise_dontneed_all();
        }

        Ok(Self {
            embed_w,
            layers,
            out_norm,
            w_output,
            df2_w_output,
        })
    }

    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        for lw in &mut self.layers {
            match &mut lw.w_qkvg {
                DevGlimmerQkvg::Fused(w) => {
                    w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
                DevGlimmerQkvg::Split { w_q, w_k, w_v, w_gate } => {
                    w_q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_k.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_v.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_gate.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
            }
            lw.w_o.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            match &mut lw.w_ffn_gu {
                DevGlimmerFfnGu::Fused(w) => {
                    w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
                DevGlimmerFfnGu::Split { w_gate, w_up } => {
                    w_gate.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
            }
            lw.w_ffn_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        self.w_output.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        if let Some(ref mut dw) = self.df2_w_output {
            dw.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        Ok(())
    }
}

struct GlimmerScratch {
    max_rows: usize,
    head_rows_cap: usize,
    part_rows_cap: usize,
    d_tokens: DeviceBuffer,
    d_frame: DeviceBuffer,
    d_h: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    d_qkvg: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_gate: DeviceBuffer,
    d_q_out: DeviceBuffer,
    d_part_o: DeviceBuffer,
    d_part_ml: DeviceBuffer,
    d_attn_bf16: DeviceBuffer,
    d_attn_q8: DeviceBuffer,
    d_attn_ds: DeviceBuffer,
    d_sub_out: DeviceBuffer,
    d_sub_bf16: DeviceBuffer,
    d_ffn_gu: DeviceBuffer,
    d_ffn_up: DeviceBuffer,
    d_ffn_bf16: DeviceBuffer,
    d_ffn_q8: DeviceBuffer,
    d_ffn_ds: DeviceBuffer,
    d_taps_bf16: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_arg_vals: DeviceBuffer,
    d_arg_idxs: DeviceBuffer,
    d_next_ids: DeviceBuffer,
    d_sample_temps: DeviceBuffer,
    d_sample_seeds: DeviceBuffer,
    d_tree_depth_seeds: DeviceBuffer,
    d_sample_ids: DeviceBuffer,
    d_q6kp_xabs: DeviceBuffer,
    d_q6kp_meta: DeviceBuffer,
    d_splitk: DeviceBuffer,
}

impl GlimmerScratch {
    fn allocated_bytes(&self) -> usize {
        self.d_tokens.len()
            + self.d_frame.len()
            + self.d_h.len()
            + self.d_xn_bf16.len()
            + self.d_xn_q8.len()
            + self.d_xn_ds.len()
            + self.d_qkvg.len()
            + self.d_k.len()
            + self.d_v.len()
            + self.d_gate.len()
            + self.d_q_out.len()
            + self.d_part_o.len()
            + self.d_part_ml.len()
            + self.d_attn_bf16.len()
            + self.d_attn_q8.len()
            + self.d_attn_ds.len()
            + self.d_sub_out.len()
            + self.d_sub_bf16.len()
            + self.d_ffn_gu.len()
            + self.d_ffn_up.len()
            + self.d_ffn_bf16.len()
            + self.d_ffn_q8.len()
            + self.d_ffn_ds.len()
            + self.d_taps_bf16.len()
            + self.d_logits.len()
            + self.d_arg_vals.len()
            + self.d_arg_idxs.len()
            + self.d_next_ids.len()
            + self.d_sample_temps.len()
            + self.d_sample_seeds.len()
            + self.d_tree_depth_seeds.len()
            + self.d_sample_ids.len()
            + self.d_q6kp_xabs.len()
            + self.d_q6kp_meta.len()
            + self.d_splitk.len()
    }

    fn allocate(
        ctx: &Context,
        cfg: &GlimmerConfig,
        max_rows: usize,
        n_taps: usize,
        local: GlLocal,
        extra_head_rows: usize,
    ) -> Result<Self> {
        let h = cfg.n_embd as usize;
        let n_ff = local.n_ff(cfg);
        let nh = local.nh(cfg);
        let nkv = local.nkv(cfg);
        let hd = cfg.head_dim as usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let qkvg_dim = q_dim + 2 * kv_dim + q_dim;
        let max_in_dim = h.max(q_dim).max(n_ff);
        let max_out_dim = qkvg_dim.max(2 * n_ff).max(h);
        let (_, vocab) = local.vocab_range(cfg);
        let head_parts_cap = (vocab.div_ceil(128) * 2).max(GLIMMER_HEAD_PARTS);
        let verify_cap = GLIMMER_MAX_VERIFY_M.max(1);
        let head_rows_cap = GLIMMER_MAX_BURST_M.max(verify_cap).max(extra_head_rows);
        let max_rows = max_rows.max(head_rows_cap);
        let part_rows_cap = GLIMMER_PART_ROWS_CAP.max(verify_cap * GLIMMER_MAX_SPLIT_K).max(max_rows);
        let ffn_gu_bytes = (max_rows * 2 * n_ff * 4).max(64);
        let rows_pad = max_rows.next_multiple_of(8);
        // Dedicated scratch holding `x_nvfp4` (`fp4` + `sf` + `outer`) plus up to `4` Split-K partial planes (zero aliasing!).
        let x_nvfp4_cap = rows_pad * max_in_dim * 2 + 65_536;
        let sk_part_cap = (max_rows.min(512) * max_out_dim * 4 * 4).max(max_rows * h * 4 * 4);
        let (_, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let min_sk_cap = if total_vram >= 40 * (1usize << 30) {
            160 * 1024 * 1024
        } else {
            32 * 1024 * 1024
        };
        let splitk_bytes = (x_nvfp4_cap + sk_part_cap).max(min_sk_cap);

        Ok(Self {
            max_rows,
            head_rows_cap,
            part_rows_cap,
            d_tokens: DeviceBuffer::alloc(ctx, (max_rows * 4 * GLIMMER_PF_RING_SLOTS).max(256))?,
            d_frame: DeviceBuffer::alloc(ctx, GLIMMER_FRAME_SLOT_BYTES * GLIMMER_PF_RING_SLOTS)?,
            d_h: DeviceBuffer::alloc(ctx, (max_rows * h * 4).max(64))?,
            d_xn_bf16: DeviceBuffer::alloc(ctx, (max_rows * max_in_dim * 2).max(64))?,
            d_xn_q8: DeviceBuffer::alloc(ctx, (max_rows * max_in_dim).max(64))?,
            d_xn_ds: DeviceBuffer::alloc(ctx, (max_rows * (max_in_dim / 16) * 8).max(64))?,
            d_qkvg: DeviceBuffer::alloc(ctx, (max_rows * qkvg_dim * 4).max(64))?,
            d_k: DeviceBuffer::alloc(ctx, (max_rows * kv_dim * 4).max(64))?,
            d_v: DeviceBuffer::alloc(ctx, (max_rows * kv_dim * 4).max(64))?,
            d_gate: DeviceBuffer::alloc(ctx, (max_rows * q_dim * 4).max(64))?,
            d_q_out: DeviceBuffer::alloc(ctx, (max_rows * q_dim * 4).max(64))?,
            d_part_o: DeviceBuffer::alloc(ctx, (part_rows_cap * q_dim * 4).max(64))?,
            d_part_ml: DeviceBuffer::alloc(ctx, (part_rows_cap * nh * 8).max(64))?,
            d_attn_bf16: DeviceBuffer::alloc(ctx, (max_rows * q_dim * 2).max(64))?,
            d_attn_q8: DeviceBuffer::alloc(ctx, (max_rows * q_dim).max(64))?,
            d_attn_ds: DeviceBuffer::alloc(ctx, (max_rows * (q_dim / 16) * 8).max(64))?,
            d_sub_out: DeviceBuffer::alloc(ctx, (max_rows * h * 4).max(64))?,
            d_sub_bf16: DeviceBuffer::alloc(ctx, if local.n > 1 { (max_rows * h * 2).max(64) } else { 64 })?,
            d_ffn_gu: DeviceBuffer::alloc(ctx, ffn_gu_bytes)?,
            d_ffn_up: DeviceBuffer::alloc(ctx, (max_rows * n_ff * 4).max(64))?,
            d_ffn_bf16: DeviceBuffer::alloc(ctx, (max_rows * n_ff * 2).max(64))?,
            d_ffn_q8: DeviceBuffer::alloc(ctx, (max_rows * n_ff).max(64))?,
            d_ffn_ds: DeviceBuffer::alloc(ctx, (max_rows * (n_ff / 16) * 8).max(64))?,
            d_taps_bf16: DeviceBuffer::alloc(ctx, (max_rows * n_taps.max(1) * h * 2).max(64))?,
            d_logits: DeviceBuffer::alloc(ctx, (head_rows_cap * vocab * 4).max(64))?,
            d_arg_vals: DeviceBuffer::alloc(ctx, (head_rows_cap * head_parts_cap * 4).max(64))?,
            d_arg_idxs: DeviceBuffer::alloc(ctx, (head_rows_cap * head_parts_cap * 4).max(64))?,
            d_next_ids: DeviceBuffer::alloc(ctx, (head_rows_cap * 4).max(64))?,
            d_sample_temps: DeviceBuffer::alloc(ctx, (head_rows_cap * 4 * 4).max(64))?,
            d_sample_seeds: DeviceBuffer::alloc(ctx, (head_rows_cap * 8).max(64))?,
            d_tree_depth_seeds: DeviceBuffer::alloc(ctx, GLIMMER_MAX_SLOTS * 16 * 8)?,
            d_sample_ids: DeviceBuffer::alloc(ctx, (head_rows_cap * 4).max(64))?,
            d_q6kp_xabs: DeviceBuffer::alloc(ctx, (16 * (h / 16).max(1) * 4).max(64))?,
            d_q6kp_meta: DeviceBuffer::alloc(ctx, 16 * 32)?,
            d_splitk: DeviceBuffer::alloc(ctx, splitk_bytes)?,
        })
    }
}

struct GlimmerPrefixSlot {
    tokens: Vec<u32>,
    mm_digests: Vec<u64>,
    d_swa_kv_copy: DeviceBuffer,
    d_df2_rings_copy: Option<DeviceBuffer>,
    has_df2_snapshot: bool,
    ephemeral: bool,
    last_used_tick: u64,
}

struct StashedChatGlobKv {
    d_backup: DeviceBuffer,
    copy_end: usize,
    saved_tokens: Vec<u32>,
    saved_mm_digests: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GlimmerHeadMode {
    None,
    LastArgmax,
    LastLogits,
    VerifyArgmaxAll,
    VerifyLogitsAll,
    AllLogitsScaled,
}

const GLIMMER_MXFP8_BLK32_HEAD_BYTES: usize = 8448;

struct GlimmerMxfp8KvShadow {
    d_swa: DeviceBuffer,
    d_glob: DeviceBuffer,
}

struct GlimmerMultiSlotPool {
    n_slots: usize,
    slot_ctx_cap: usize,
    swa_ring_len: usize,
    swa_slot_bytes: usize,
    max_pages_per_slot: usize,
    total_pages: usize,
    page_bytes: usize,
    free_pages: Vec<i32>,
    slot_pages: Vec<Vec<i32>>,
    slot_pos: Vec<usize>,
    last_avg_emit_x10: u32,
    batch_locked_tree_v: u8,
    host_page_table: Vec<i32>,
    d_page_table: DeviceBuffer,
    d_row_slots: DeviceBuffer,
    d_row_positions: DeviceBuffer,
    d_row_tree_masks: DeviceBuffer,
    d_tree_compact_recs: DeviceBuffer,
    d_swa_slots: DeviceBuffer,
    d_glob_pages: DeviceBuffer,
}

impl GlimmerMultiSlotPool {
    #[allow(clippy::too_many_arguments)]
    fn allocate(
        ctx: &Context,
        stream: &Stream,
        cfg: &GlimmerConfig,
        n_slots: usize,
        slot_ctx_cap: usize,
        max_rows: usize,
        glob_kv_q8: bool,
        nkv: usize,
        has_dflash2: bool,
        uma_remaining_budget: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            (2..=GLIMMER_MAX_SLOTS).contains(&n_slots),
            "GlimmerMultiSlotPool requires 2..={GLIMMER_MAX_SLOTS} slots (got {n_slots})"
        );
        let (_, total_mem) = ctx.mem_info().unwrap_or((0, 0));
        let swa_extra = if total_mem >= 60 * (1usize << 30) && cfg.n_swa >= 1024 {
            512usize
        } else {
            64usize
        };
        let swa_ring_len = (cfg.n_swa as usize + swa_extra).next_multiple_of(32);
        let swa_slot_bytes = cfg.n_swa_layers() * swa_ring_len * 2 * nkv * 64 * 4;
        let swa_total_bytes = (n_slots * swa_slot_bytes).max(64);
        let glob_head_u32 = if glob_kv_q8 { 34usize } else { 64usize };
        let page_bytes = cfg.n_global_layers() * GLIMMER_KV_PAGE_SIZE * 2 * nkv * glob_head_u32 * 4;
        let max_pages_per_slot = slot_ctx_cap.div_ceil(GLIMMER_KV_PAGE_SIZE).max(1);
        let max_useful_pages = (n_slots * max_pages_per_slot).max(1);

        let d_swa_slots = DeviceBuffer::alloc(ctx, swa_total_bytes)?;
        d_swa_slots.zero()?;

        const GIB: usize = 1 << 30;
        let total_pages = if let Some(p) = std::env::var("LUNATIC_KV_POOL_PAGES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&p| p > 0)
        {
            p
        } else if let Some(gb) = std::env::var("LUNATIC_KV_POOL_GB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|&g| g > 0.0 && g.is_finite())
        {
            if page_bytes == 0 {
                max_useful_pages
            } else {
                let bytes = (gb * GIB as f64) as usize;
                (bytes / page_bytes).clamp(1, max_useful_pages)
            }
        } else if page_bytes == 0 {
            max_useful_pages
        } else {
            let pool_budget_bytes = if let Some(rem) = uma_remaining_budget {
                let after_swa = rem.saturating_sub(swa_total_bytes);
                let _ = has_dflash2; // `dflash2` (including its paged draft KV pool) is already subtracted from `rem`.
                after_swa.saturating_sub(14 * GIB).min(52 * GIB)
            } else {
                let (free_now, total_vram) = ctx.mem_info().unwrap_or((0, 0));
                let reserve = if total_vram >= 24 * GIB { 3 * GIB } else { free_now / 4 };
                free_now.saturating_sub(reserve).min(52 * GIB)
            };
            (pool_budget_bytes / page_bytes).clamp(1, max_useful_pages)
        };

        let glob_pool_bytes = (total_pages.saturating_mul(page_bytes)).max(64);
        let d_glob_pages = DeviceBuffer::alloc(ctx, glob_pool_bytes)?;
        d_glob_pages.zero()?;

        let pt_len = n_slots * max_pages_per_slot;
        let host_page_table = vec![-1i32; pt_len];
        let d_page_table = DeviceBuffer::alloc(ctx, (pt_len * 4).max(64))?;
        d_page_table.write_async(0, bytemuck::cast_slice(&host_page_table), stream)?;
        let d_row_slots = DeviceBuffer::alloc(ctx, (max_rows * 4).max(64))?;
        let d_row_positions = DeviceBuffer::alloc(ctx, (max_rows * 4).max(64))?;
        let d_row_tree_masks = DeviceBuffer::alloc(ctx, (max_rows * 4).max(64))?;
        let d_tree_compact_recs = DeviceBuffer::alloc(
            ctx,
            (n_slots * std::mem::size_of::<GlimmerPagedTreeCompactRec>()).max(64),
        )?;
        stream.synchronize()?;

        let free_pages: Vec<i32> = (0..total_pages as i32).rev().collect();
        Ok(Self {
            n_slots,
            slot_ctx_cap,
            swa_ring_len,
            swa_slot_bytes,
            max_pages_per_slot,
            total_pages,
            page_bytes,
            free_pages,
            slot_pages: vec![Vec::new(); n_slots],
            slot_pos: vec![0usize; n_slots],
            last_avg_emit_x10: 75,
            batch_locked_tree_v: 0,
            host_page_table,
            d_page_table,
            d_row_slots,
            d_row_positions,
            d_row_tree_masks,
            d_tree_compact_recs,
            d_swa_slots,
            d_glob_pages,
        })
    }

    fn allocated_bytes(&self) -> usize {
        self.d_page_table.len()
            + self.d_row_slots.len()
            + self.d_row_positions.len()
            + self.d_row_tree_masks.len()
            + self.d_tree_compact_recs.len()
            + self.d_swa_slots.len()
            + self.d_glob_pages.len()
    }

    fn free_slot_pages_host(&mut self, slot: usize) -> bool {
        let pages = &mut self.slot_pages[slot];
        if pages.is_empty() {
            self.slot_pos[slot] = 0;
            return false;
        }
        let mp = self.max_pages_per_slot;
        let base = slot * mp;
        for (lp, phys) in pages.drain(..).enumerate() {
            self.host_page_table[base + lp] = -1;
            self.free_pages.push(phys);
        }
        self.slot_pos[slot] = 0;
        debug_assert_eq!(
            self.free_pages.len() + self.slot_pages.iter().map(Vec::len).sum::<usize>(),
            self.total_pages
        );
        true
    }
}

pub struct GlimmerCuda {
    dev: Device,
    pub sm: Sm,
    ctx: Context,
    stream: Stream,
    kernels: Kernels,
    pub cfg: GlimmerConfig,
    ctx_cap: usize,
    chunk: usize,
    glob_kv_q8: bool,
    target_layers: Vec<usize>,
    last_prefix_hit: usize,
    weights: GlimmerWeights,
    scratch: GlimmerScratch,
    dflash2: Option<GlimmerDFlash2Cuda>,
    n_draft: usize,
    swa_ring_len: usize,
    d_kv_swa: DeviceBuffer,
    swa_kv_bytes: usize,
    d_kv_glob: DeviceBuffer,
    mxfp8_kv_shadow: Option<GlimmerMxfp8KvShadow>,
    mxfp8_glob_valid_pos: AtomicUsize,
    mxfp8_swa_valid_pos: AtomicUsize,
    prefix_slots: Vec<GlimmerPrefixSlot>,
    prefix_tick: u64,
    tok_hist: Vec<u32>,
    tok_mm_digests: Vec<u64>,
    gpu_kv_tokens: Vec<u32>,
    gpu_kv_mm_digests: Vec<u64>,
    stashed_chat_glob: Option<StashedChatGlobKv>,
    graph_m1_argmax: Option<GraphExec>,
    graph_m1_argmax_long: Option<GraphExec>,
    graph_m1_logits: Option<GraphExec>,
    graph_m1_logits_long: Option<GraphExec>,
    graph_verify8: Option<GraphExec>,
    graph_verify16: Option<GraphExec>,
    graph_verify16_logits: Option<GraphExec>,
    graph_verify32: Option<GraphExec>,
    graph_verify32_logits: Option<GraphExec>,
    graph_verify64: Option<GraphExec>,
    graph_verify64_logits: Option<GraphExec>,
    m1_argmax_warmed: bool,
    m1_argmax_long_warmed: bool,
    m1_logits_warmed: bool,
    m1_logits_long_warmed: bool,
    verify8_warmed: bool,
    verify16_warmed: bool,
    verify16_logits_warmed: bool,
    verify32_warmed: bool,
    verify32_logits_warmed: bool,
    verify64_warmed: bool,
    verify64_logits_warmed: bool,
    lm_head_argmax_fused: AtomicBool,
    vram_baseline_free: usize,
    uma_allocated_bytes: usize,
    model_path: std::path::PathBuf,
    kv_snapshot: Option<(std::path::PathBuf, [u64; 3])>,
    last_batch_tree: bool,
    last_batch_compacted: usize,
    mslot: Option<GlimmerMultiSlotPool>,
    tp: Option<GlTpState>,
    rank1: Option<GlRank1Handle>,
}

impl GlimmerCuda {
    fn local(&self) -> GlLocal {
        self.tp.as_ref().map(|t| t.local).unwrap_or_else(GlLocal::single)
    }

    fn tp_begin(&self) -> Result<()> {
        if let Some(tp) = &self.tp {
            tp.ep.begin_step(&self.kernels, &self.stream)?;
        }
        Ok(())
    }

    fn tp_allreduce_sub(&self, sync_idx: i32, rows: usize) -> Result<()> {
        if let Some(tp) = &self.tp {
            ensure!(sync_idx >= 0 && sync_idx < tp.syncs_per_step, "GlimmerCuda TP sync_idx {sync_idx} >= {}", tp.syncs_per_step);
            tp.ep.allreduce_bf16(
                &self.kernels,
                &self.stream,
                sync_idx,
                self.scratch.d_sub_bf16.ptr(),
                self.scratch.d_sub_out.ptr(),
                rows,
                self.cfg.n_embd as usize,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_tp(
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        kv_bf16: bool,
        draft_gguf: Option<(&Gguf, &Sidecar)>,
        n_draft: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        Self::open_with_tp_and_slots(
            g,
            sc,
            ctx_len,
            chunk,
            kv_bf16,
            draft_gguf,
            n_draft,
            tp_size,
            devices_spec,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_tp_and_slots(
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        kv_bf16: bool,
        draft_gguf: Option<(&Gguf, &Sidecar)>,
        n_draft: usize,
        tp_size: usize,
        devices_spec: Option<&str>,
        n_slots: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=GLIMMER_MAX_SLOTS).contains(&n_slots),
            "GlimmerCuda n_slots must be in 1..={GLIMMER_MAX_SLOTS} (got {n_slots})"
        );
        if tp_size <= 1 {
            let ord = devices_spec
                .and_then(|s| s.split(',').next())
                .and_then(|s| s.trim().parse::<usize>().ok());
            let dev = Device::get(ord.unwrap_or(0))?;
            return Self::open_on_device_tp(
                dev, g, sc, ctx_len, chunk, kv_bf16, draft_gguf, n_draft, None, None, n_slots,
            );
        }
        ensure!(
            n_slots == 1,
            "GlimmerCuda multi-slot (n_slots={n_slots}) requires TP=1 (got TP={tp_size})"
        );
        ensure!(tp_size == 2, "GlimmerCuda supports TP=1 or TP=2 (got TP={tp_size})");
        let devs = crate::tp::resolve_tp_devices(2, devices_spec)?;
        let dev0 = devs[0].clone();
        let dev1 = devs[1].clone();
        let cfg = GlimmerConfig::from_gguf(g)?;
        ensure!(
            cfg.n_head as usize % 2 == 0 && cfg.n_kv as usize % 2 == 0 && cfg.n_kv >= 2 && cfg.n_ff as usize % 256 == 0,
            "Glimmer TP=2 requires even n_head/n_kv and 256-aligned n_ff (got nh={} nkv={} ff={})",
            cfg.n_head, cfg.n_kv, cfg.n_ff
        );
        let h = cfg.n_embd as usize;
        let syncs_per_step = (2 * cfg.n_layer as i32) + 4;
        let ctxs = [Context::primary(&dev0)?, Context::primary(&dev1)?];
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        // On <=14 GiB cards (e.g. 12 GB RTX 5070), cap prefill chunk at 512 so TP=2 NVFP4 + DFlash-2
        // fits comfortably (~10.5 GiB) without exhausting VRAM on 4096-row scratch.
        let min_vram = dev0.total_mem().unwrap_or(0).min(dev1.total_mem().unwrap_or(0));
        let vram_chunk_cap = if min_vram > 0 && min_vram <= 14 * (1usize << 30) { 512 } else { 4096 };
        let eff_chunk = chunk.clamp(16, vram_chunk_cap).min(ctx_aligned).max(16);
        let small_slot = GLIMMER_MAX_VERIFY_M.saturating_mul(h).max(128);
        let bulk_slot = eff_chunk.max(GLIMMER_MAX_BURST_M).saturating_mul(h).max(small_slot);
        let mut comm = GlimmerTpComm::open(&ctxs, small_slot, bulk_slot, syncs_per_step)?;
        if std::env::var("LUNATIC_GLIMMER_DMA_MIN").is_err() {
            // Keep M <= 16 decode + DFlash-2 tree verify on single-kernel BF16 push-sum (exact M=1 vs M=16 parity),
            // and engage Copy-Engine FP8 DMA on M >= 17 prefills & BurstEdits!
            let min_dma = GLIMMER_MAX_DFLASH_M * h * 2 + 2;
            for ep in &mut comm.endpoints {
                ep.dma_min_bytes = min_dma;
            }
        }
        let comm = Arc::new(comm);
        let ep0 = comm.endpoints[0].clone();
        let ep1 = comm.endpoints[1].clone();
        let vocab_gather = GlVocabGather::new(2);
        drop(ctxs);

        let mut rank0 = Self::open_on_device_tp(
            dev0,
            g,
            sc,
            ctx_len,
            eff_chunk,
            kv_bf16,
            draft_gguf,
            n_draft,
            Some(GlTpState {
                local: GlLocal::new(0, 2),
                ep: ep0,
                syncs_per_step,
                vocab_gather: vocab_gather.clone(),
                _comm_keepalive: comm.clone(),
            }),
            None,
            1,
        )?;
        let force_slots = rank0.prefix_slots.len();
        let force_glob_q8 = rank0.glob_kv_q8;

        let g_path = g.path.clone();
        let sc_path = sc.path().to_path_buf();
        let (cmd_tx, cmd_rx) = mpsc::channel::<GlWorkerCmd>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(String, usize)>>(1);
        let join = std::thread::Builder::new()
            .name("glimmer-tp2-rank1".into())
            .spawn(move || {
                let init: Result<GlimmerCuda> = (|| {
                    let g1 = Gguf::open(&g_path)?;
                    let sc1 = Sidecar::open(&sc_path)?;
                    GlimmerCuda::open_on_device_tp(
                        dev1,
                        &g1,
                        &sc1,
                        ctx_len,
                        eff_chunk,
                        kv_bf16,
                        None,
                        0,
                        Some(GlTpState {
                            local: GlLocal::new(1, 2),
                            ep: ep1,
                            syncs_per_step,
                            vocab_gather,
                            _comm_keepalive: comm,
                        }),
                        Some((force_slots, force_glob_q8)),
                        1,
                    )
                })();
                let mut r1 = match init {
                    Ok(r) => {
                        let _ = init_tx.send(Ok((r.device_name(), r.vram_used_bytes())));
                        r
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(cmd) = cmd_rx.recv() {
                    let res: Result<()> = match cmd {
                        GlWorkerCmd::Reset(ack) => {
                            let r = r1.reset();
                            let _ = ack.send(r);
                            Ok(())
                        }
                        GlWorkerCmd::SavePrefix { ephemeral, min_len } => {
                            r1.save_prefix_ckpt_with_policy(ephemeral, min_len)
                        }
                        GlWorkerCmd::RestorePrefix { prompt, allow_exact } => {
                            r1.restore_prefix_inner(&prompt, allow_exact).map(|_| ())
                        }
                        GlWorkerCmd::RewindZero => r1.rewind_to_zero_local(),
                        GlWorkerCmd::TruncateKvHist { len } => {
                            if r1.gpu_kv_tokens.len() > len {
                                r1.gpu_kv_tokens.truncate(len);
                                r1.gpu_kv_mm_digests.truncate(len);
                            }
                            r1.clamp_mxfp8_shadow(len);
                            Ok(())
                        }
                        GlWorkerCmd::StashChatGlob { pfx, max_dirty } => {
                            r1.stash_warm_chat_glob_local(&pfx, max_dirty)
                        }
                        GlWorkerCmd::PopChatGlob => r1.pop_stashed_chat_glob_local(),
                        GlWorkerCmd::Prefill { prompt, want_last_logits, df2_win } => {
                            r1.prefill_worker_rank1(&prompt, want_last_logits, df2_win)
                        }
                        GlWorkerCmd::AdvanceM1 { tok, pos, want_logits } => (|| {
                            let _ = r1.advance_m1(tok, pos, want_logits)?;
                            if want_logits {
                                let _ = r1.read_logits_rows(1)?;
                            }
                            Ok(())
                        })(),
                        GlWorkerCmd::VerifyTree { toks, pos0, parents } => {
                            r1.verify_tree_greedy(&toks, pos0, &parents).map(|_| ())
                        }
                        GlWorkerCmd::VerifyBatchGreedy { toks, pos0 } => {
                            r1.verify_batch_greedy(&toks, pos0).map(|_| ())
                        }
                        GlWorkerCmd::VerifyBatchLogits { toks, pos0 } => {
                            r1.verify_batch_logits(&toks, pos0).map(|_| ())
                        }
                        GlWorkerCmd::CompactTree { pos, path, count } => {
                            r1.compact_tree_path(pos, &path, count)
                        }
                        GlWorkerCmd::CommitHist { cur_pos, slice } => {
                            r1.commit_hist_local(cur_pos, &slice);
                            Ok(())
                        }
                        GlWorkerCmd::Shutdown => break,
                    };
                    if let Err(e) = res {
                        eprintln!("GlimmerCuda TP=2 rank-1 worker error: {e:#}");
                        break;
                    }
                }
            })?;
        let (r1_name, r1_vram) = init_rx.recv().context("GlimmerCuda TP=2 rank-1 init channel closed")??;
        g.advise_dontneed();
        sc.advise_dontneed_all();
        eprintln!(
            "  GlimmerCuda TP=2 VRAM per rank (GiB): [{:.3}, {:.3}]",
            rank0.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            r1_vram as f64 / (1u64 << 30) as f64,
        );
        rank0.rank1 = Some(GlRank1Handle::Local {
            tx: Some(cmd_tx),
            join: Some(join),
            dev_name: r1_name,
            vram_bytes: r1_vram,
        });
        Ok(rank0)
    }

    /// Opens a 2-node RoCEv2 RDMA `TP=2` `GlimmerCuda` (NVFP4/GGUF or HF dir, text-only, optional DFlash-2 on Rank 0).
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        peer: &PeerSpec,
        model_path: &std::path::Path,
        hf_bf16: bool,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        kv_bf16: bool,
        draft_gguf: Option<(&Gguf, &Sidecar)>,
        n_draft: usize,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        let dev = Device::get(device_ordinal.unwrap_or(0))?;
        let cfg = GlimmerConfig::from_gguf(g)?;
        ensure!(
            cfg.n_head as usize % 2 == 0
                && cfg.n_kv as usize % 2 == 0
                && cfg.n_kv >= 2
                && cfg.n_ff as usize % 256 == 0,
            "Glimmer TP=2 cluster requires even n_head/n_kv and 256-aligned n_ff (got nh={} nkv={} ff={})",
            cfg.n_head,
            cfg.n_kv,
            cfg.n_ff
        );
        let h = cfg.n_embd as usize;
        let syncs_per_step = (2 * cfg.n_layer as i32) + 4;
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let vram = dev.total_mem().unwrap_or(0);
        let vram_chunk_cap = if vram > 0 && vram <= 14 * (1usize << 30) { 512 } else { 4096 };
        let eff_chunk = chunk.clamp(16, vram_chunk_cap).min(ctx_aligned).max(16);
        let small_slot = GLIMMER_MAX_VERIFY_M.saturating_mul(h).max(128);
        let bulk_slot = eff_chunk.max(GLIMMER_MAX_BURST_M).saturating_mul(h).max(small_slot);
        // Keep M <= 64 (decode, Tree-16/32/48/64 verify, BurstEdit <= 64) on exact BF16 push-sum
        // (CUDA-Graph-safe, zero FP8 loss) and engage dual-rail FP8 DMA on M >= 65 prefills.
        let dma_min_bytes: usize = std::env::var("LUNATIC_GLIMMER_DMA_MIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(GLIMMER_MAX_VERIFY_M * h * 2 + 2);

        let model_abs = resolve_cluster_path(model_path)?.to_string_lossy().into_owned();
        let opts = GlGeneralClusterOpts {
            kv_bf16,
            hf_bf16,
            eff_chunk,
            small_slot,
            bulk_slot,
            syncs_per_step,
            dma_min_bytes,
        };
        let hs = ClusterHandshake::new(
            ClusterEngineKind::GlimmerGeneral,
            model_abs,
            None,
            None,
            ctx_len,
            eff_chunk,
            0,
            serde_json::to_string(&opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let peer_ip = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());

        let ctx = Context::primary(&dev)?;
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
        let vocab_gather = GlVocabGather::new_cluster_master(Arc::clone(&master), Arc::clone(&comm));

        let mut rank0 = Self::open_on_device_tp(
            dev,
            g,
            sc,
            ctx_len,
            eff_chunk,
            kv_bf16,
            draft_gguf,
            n_draft,
            Some(GlTpState {
                local: GlLocal::new(0, 2),
                ep: ep0,
                syncs_per_step,
                vocab_gather,
                _comm_keepalive: Arc::clone(&comm),
            }),
            None,
            1,
        )?;
        if model_path.is_dir() {
            rank0.load_hf_input_scales(model_path);
        }

        let init_payload = serde_json::json!({
            "force_slots": rank0.prefix_slots.len(),
            "force_glob_q8": rank0.glob_kv_q8,
        })
        .to_string();
        let (r1_name, r1_vram) = {
            let mut m = master.lock().unwrap();
            m.conn_mut().send_frame(
                &ClusterCmd::Rpc {
                    op: "gl_init".into(),
                    payload_json: init_payload,
                },
                &[],
            )?;
            let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
            match ack {
                ClusterAck::Ok { payload_json } => {
                    let v: serde_json::Value = serde_json::from_str(&payload_json)?;
                    let name = v
                        .get("dev_name")
                        .and_then(|s| s.as_str())
                        .unwrap_or("remote-gpu")
                        .to_string();
                    let vram = v.get("vram_bytes").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
                    (name, vram)
                }
                ClusterAck::Err { message } => {
                    bail!("GlimmerCuda cluster rank 1 init failed: {message}")
                }
                other => bail!("unexpected GlimmerCuda cluster init ack: {other:?}"),
            }
        };

        let watch_stream = master.lock().unwrap().conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start_glimmer(
            watch_stream,
            Arc::clone(&comm),
            Arc::clone(&mailbox),
            "glimmer-r0",
        )?;

        g.advise_dontneed();
        sc.advise_dontneed_all();
        eprintln!(
            "  GlimmerCuda TP=2 RDMA VRAM per rank (GiB): [{:.3}, {:.3}]",
            rank0.vram_used_bytes() as f64 / (1u64 << 30) as f64,
            r1_vram as f64 / (1u64 << 30) as f64,
        );
        rank0.rank1 = Some(GlRank1Handle::Cluster {
            master,
            mailbox,
            tx_seq: AtomicU64::new(0),
            ack_seq: AtomicU64::new(0),
            unacked: AtomicU32::new(0),
            comm,
            peer_watch: Some(peer_watch),
            dev_name: r1_name,
            vram_bytes: r1_vram,
            shut_down: AtomicBool::new(false),
        });
        Ok(rank0)
    }

    pub fn is_cluster(&self) -> bool {
        self.rank1.as_ref().is_some_and(GlRank1Handle::is_cluster)
    }

    pub fn shutdown_cluster(&mut self) {
        if let Some(r1) = &mut self.rank1 {
            r1.shutdown_cluster();
        }
    }

    fn sync_stream_checked(&self) -> Result<()> {
        self.stream.synchronize()?;
        if let Some(tp) = &self.tp {
            if tp._comm_keepalive.is_rdma_aborted() {
                let msg = tp
                    ._comm_keepalive
                    .rdma_last_error()
                    .unwrap_or_else(|| "Glimmer RDMA proxy aborted".to_string());
                return Err(anyhow::Error::new(ClusterPeerLost(msg)));
            }
        }
        if let Some(r1) = &self.rank1 {
            r1.note_gpu_barrier();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_default(
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        kv_bf16: bool,
        draft_gguf: Option<(&Gguf, &Sidecar)>,
        n_draft: usize,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        let ord = device_ordinal.unwrap_or(0);
        let dev = Device::get(ord)?;
        Self::open_on_device_tp(dev, g, sc, ctx_len, chunk, kv_bf16, draft_gguf, n_draft, None, None, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_on_device_tp(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        kv_bf16: bool,
        draft_gguf: Option<(&Gguf, &Sidecar)>,
        n_draft: usize,
        tp: Option<GlTpState>,
        rank1_sync: Option<(usize, bool)>, // (force_prefix_slots, force_glob_kv_q8)
        n_slots: usize,
    ) -> Result<Self> {
        let sm = Sm::from_cc(dev.compute_capability()?);
        let is_uma_sm121a = sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false);
        let ctx = Context::primary(&dev)?;
        let (free_before, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let eff_budget0 = is_uma_sm121a.then(|| ctx.memory_for_slots().unwrap_or(free_before));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let cfg = GlimmerConfig::from_gguf(g)?;
        let local = tp.as_ref().map(|t| t.local).unwrap_or_else(GlLocal::single);
        ensure!(
            cfg.n_embd % 32 == 0 && cfg.n_ff % 32 == 0 && cfg.head_dim == 128 && cfg.n_head % cfg.n_kv == 0,
            "unsupported Glimmer geometry: H={} FF={} nh={} nkv={} hd={}",
            cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_kv, cfg.head_dim
        );

        let eff_n_draft = if draft_gguf.is_some() && local.rank == 0 {
            if n_draft == usize::MAX {
                15
            } else {
                n_draft.min(GLIMMER_MAX_DFLASH_M - 1)
            }
        } else {
            0
        };

        let target_layers: Vec<usize> = if local.n > 1 && local.rank != 0 {
            Vec::new()
        } else if let Some((dg, _)) = draft_gguf.filter(|_| eff_n_draft > 0) {
            let dcfg = GlimmerDFlash2Config::from_gguf_with_target(dg, Some(g), cfg.vocab_size as usize)?;
            dcfg.target_layers
        } else {
            GLIMMER_DEFAULT_TAPS
                .iter()
                .copied()
                .filter(|&tl| tl <= cfg.n_layer as usize)
                .collect()
        };
        let want_df2_unpacked = draft_gguf.is_some() && eff_n_draft > 0 && (local.n == 1 || local.can_shard_vocab(&cfg));
        let mut weights = GlimmerWeights::load(
            &ctx,
            &kernels,
            &stream,
            g,
            sc,
            &cfg,
            &target_layers,
            local,
            want_df2_unpacked,
            eff_budget0,
        )?;

        let max_ch = if total_vram >= 30 * (1usize << 30) || local.n > 1 {
            GLIMMER_DEFAULT_CHUNK_LARGE_VRAM
        } else {
            1024
        };
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let eff_chunk = chunk.clamp(16, max_ch).min(ctx_aligned).max(16);
        let nkv = local.nkv(&cfg);
        let swa_head_u32 = 64usize; // Local SWA-2048 window is ALWAYS uncompressed FP16 (Spec 5.3)
        let swa_ring_len = (cfg.n_swa as usize + eff_chunk.max(GLIMMER_MAX_BURST_M) + 64).next_multiple_of(32);
        let swa_kv_bytes = (cfg.n_swa_layers() * swa_ring_len * 2 * nkv * swa_head_u32 * 4).max(16);
        let fp16_glob_bytes = cfg.n_global_layers() * ctx_aligned * 2 * nkv * 64 * 4;
        let weights_bytes = weights.allocated_bytes();
        let free_after_weights = eff_budget0.map_or_else(
            || ctx.mem_info().map(|(f, _)| f).unwrap_or(0),
            |b0| b0.saturating_sub(weights_bytes),
        );
        // Use uncompressed FP16 Global KV automatically when plenty of VRAM remains (`>= 7 GiB` on TP=1 >=30GB,
        // or `>= 3.5 GiB` on TP=2 where weights+KV are halved, unlocking 16-node DFlash-2 tree verify on 2x16GB!)
        let auto_fp16_fits = (total_vram >= 30 * (1usize << 30)
            && free_after_weights >= fp16_glob_bytes.saturating_add(7 * (1usize << 30)))
            || (local.n > 1 && free_after_weights >= fp16_glob_bytes.saturating_add(3584 * (1usize << 20)));
        let glob_kv_q8 = if let Some((_, forced_q8)) = rank1_sync {
            forced_q8
        } else if env_flag("LUNATIC_GLIMMER_KV_Q8") {
            true
        } else if kv_bf16 || env_flag("LUNATIC_GLIMMER_KV_F16") || auto_fp16_fits {
            false
        } else {
            true
        };
        let glob_head_u32 = if glob_kv_q8 { 34usize } else { 64usize };
        let glob_kv_bytes = (cfg.n_global_layers() * ctx_aligned * 2 * nkv * glob_head_u32 * 4).max(16);

        let d_kv_swa = DeviceBuffer::alloc(&ctx, swa_kv_bytes)?;
        let d_kv_glob = DeviceBuffer::alloc(&ctx, glob_kv_bytes)?;
        d_kv_swa.zero()?;
        d_kv_glob.zero()?;

        let mslot_spec_cap = if n_slots >= 2 { (n_slots * 32).min(512) } else { 0 };
        let scratch_max_rows = eff_chunk.max(mslot_spec_cap);
        let scratch = GlimmerScratch::allocate(
            &ctx,
            &cfg,
            scratch_max_rows,
            target_layers.len().max(1),
            local,
            mslot_spec_cap,
        )?;
        let used_before_df2 = weights_bytes
            .saturating_add(swa_kv_bytes)
            .saturating_add(glob_kv_bytes)
            .saturating_add(scratch.allocated_bytes());
        let df2_eff_budget = eff_budget0.map(|b0| b0.saturating_sub(used_before_df2));

        let dflash2 = if let Some((dg, dsc)) = draft_gguf.filter(|_| eff_n_draft > 0) {
            Some(GlimmerDFlash2Cuda::open_with_slots(
                dg,
                dsc,
                g,
                &ctx,
                &stream,
                weights.df2_target_w_out(),
                scratch_max_rows.max(GLIMMER_MAX_BURST_M),
                scratch.d_taps_bf16.ptr(),
                df2_eff_budget,
                n_slots,
                ctx_aligned,
            )?)
        } else {
            None
        };
        let mut dflash2 = dflash2;
        // Repack `NVFP4` weights into warp-coalesced `sm_120a` MMA tiles AFTER building DFlash-2's shortlist!
        weights.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
        if let Some(ref mut df2) = dflash2 {
            df2.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
        }
        let df2_ring_bytes = dflash2.as_ref().map_or(0, |d| d.kv_rings_bytes());
        let used_after_kv = weights
            .allocated_bytes()
            .saturating_add(swa_kv_bytes)
            .saturating_add(glob_kv_bytes)
            .saturating_add(scratch.allocated_bytes())
            .saturating_add(dflash2.as_ref().map_or(0, GlimmerDFlash2Cuda::allocated_bytes));
        let free_after_kv = eff_budget0.map_or_else(
            || ctx.mem_info().map(|(f, _)| f).unwrap_or(0),
            |b0| b0.saturating_sub(used_after_kv),
        );
        const GIB: usize = 1 << 30;
        let slot_snap_bytes = swa_kv_bytes + df2_ring_bytes;
        let raw_prefix_slots = if let Some((forced_slots, _)) = rank1_sync {
            forced_slots
        } else if total_vram >= 48 * GIB && free_after_kv >= 8 * GIB {
            8usize
        } else if total_vram >= 30 * GIB && free_after_kv >= 4 * GIB {
            4usize
        } else if free_after_kv >= 2 * GIB && slot_snap_bytes <= 24 * (1 << 20) {
            4usize
        } else if free_after_kv >= GIB || slot_snap_bytes <= 24 * (1 << 20) {
            2usize
        } else {
            0usize
        };
        let n_prefix_slots = if n_slots >= 2 { raw_prefix_slots.min(2) } else { raw_prefix_slots };
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        for _ in 0..n_prefix_slots {
            prefix_slots.push(GlimmerPrefixSlot {
                tokens: Vec::new(),
                mm_digests: Vec::new(),
                d_swa_kv_copy: DeviceBuffer::alloc(&ctx, swa_kv_bytes)?,
                d_df2_rings_copy: if df2_ring_bytes > 0 {
                    Some(DeviceBuffer::alloc(&ctx, df2_ring_bytes)?)
                } else {
                    None
                },
                has_df2_snapshot: false,
                ephemeral: false,
                last_used_tick: 0,
            });
        }
        let prefix_snap_total = n_prefix_slots.saturating_mul(slot_snap_bytes);
        let free_after_prefix = free_after_kv.saturating_sub(prefix_snap_total);
        let swa_shadow_bytes = (cfg.n_swa_layers()
            * (swa_ring_len / 32)
            * nkv
            * GLIMMER_MXFP8_BLK32_HEAD_BYTES)
            .max(16);
        let glob_shadow_bytes = (cfg.n_global_layers()
            * (ctx_aligned / 32)
            * nkv
            * GLIMMER_MXFP8_BLK32_HEAD_BYTES)
            .max(16);
        let shadow_total_bytes = swa_shadow_bytes.saturating_add(glob_shadow_bytes);
        let shadow_margin = if is_uma_sm121a { 2 * GIB } else { GIB };
        let (mxfp8_kv_shadow, mxfp8_alloc_bytes) = if kernels.sm.has_nvfp4_hw()
            && !glob_kv_q8
            && cfg.head_dim == 128
            && free_after_prefix >= shadow_total_bytes.saturating_add(shadow_margin)
        {
            let d_swa = DeviceBuffer::alloc(&ctx, swa_shadow_bytes)?;
            let d_glob = DeviceBuffer::alloc(&ctx, glob_shadow_bytes)?;
            (Some(GlimmerMxfp8KvShadow { d_swa, d_glob }), shadow_total_bytes)
        } else {
            (None, 0usize)
        };
        let used_before_mslot = used_after_kv
            .saturating_add(prefix_snap_total)
            .saturating_add(mxfp8_alloc_bytes);
        let mslot = if n_slots >= 2 {
            ensure!(
                (cfg.n_head / cfg.n_kv) <= 32,
                "GlimmerMultiSlotPool requires GQA group <= 32 (got {})",
                cfg.n_head / cfg.n_kv
            );
            let uma_rem = eff_budget0.map(|b0| b0.saturating_sub(used_before_mslot));
            Some(GlimmerMultiSlotPool::allocate(
                &ctx,
                &stream,
                &cfg,
                n_slots,
                ctx_aligned,
                scratch.max_rows,
                glob_kv_q8,
                nkv,
                dflash2.is_some(),
                uma_rem,
            )?)
        } else {
            None
        };
        let mslot_alloc_bytes = mslot.as_ref().map_or(0, GlimmerMultiSlotPool::allocated_bytes);
        let uma_allocated_bytes = if is_uma_sm121a {
            used_before_mslot.saturating_add(mslot_alloc_bytes)
        } else {
            0
        };

        Ok(Self {
            dev,
            sm,
            ctx,
            stream,
            kernels,
            cfg,
            ctx_cap: ctx_aligned,
            chunk: eff_chunk,
            glob_kv_q8,
            target_layers,
            last_prefix_hit: 0,
            weights,
            scratch,
            dflash2,
            n_draft: eff_n_draft,
            swa_ring_len,
            d_kv_swa,
            swa_kv_bytes,
            d_kv_glob,
            mxfp8_kv_shadow,
            mxfp8_glob_valid_pos: AtomicUsize::new(0),
            mxfp8_swa_valid_pos: AtomicUsize::new(0),
            prefix_slots,
            prefix_tick: 0,
            tok_hist: Vec::new(),
            tok_mm_digests: Vec::new(),
            gpu_kv_tokens: Vec::new(),
            gpu_kv_mm_digests: Vec::new(),
            stashed_chat_glob: None,
            graph_m1_argmax: None,
            graph_m1_argmax_long: None,
            graph_m1_logits: None,
            graph_m1_logits_long: None,
            graph_verify8: None,
            graph_verify16: None,
            graph_verify16_logits: None,
            graph_verify32: None,
            graph_verify32_logits: None,
            graph_verify64: None,
            graph_verify64_logits: None,
            m1_argmax_warmed: false,
            m1_argmax_long_warmed: false,
            m1_logits_warmed: false,
            m1_logits_long_warmed: false,
            verify8_warmed: false,
            verify16_warmed: false,
            verify16_logits_warmed: false,
            verify32_warmed: false,
            verify32_logits_warmed: false,
            verify64_warmed: false,
            verify64_logits_warmed: false,
            lm_head_argmax_fused: AtomicBool::new(false),
            vram_baseline_free: free_before,
            uma_allocated_bytes,
            model_path: g.path.clone(),
            kv_snapshot: crate::kv_snapshot::env_path(&g.path),
            last_batch_tree: false,
            last_batch_compacted: 0,
            mslot,
            tp,
            rank1: None,
        })
    }

    pub fn device_name(&self) -> String {
        let d0 = self.dev.name().unwrap_or_else(|_| "CUDA".to_string());
        if let Some(r1) = &self.rank1 {
            format!("{d0} + {}", r1.dev_name())
        } else {
            d0
        }
    }

    pub fn lm_head_argmax_fused(&self) -> bool {
        self.lm_head_argmax_fused.load(Ordering::Relaxed)
    }

    pub fn vram_used_bytes(&self) -> usize {
        let v0 = if self.uma_allocated_bytes > 0 {
            self.uma_allocated_bytes
        } else {
            let (free_now, total) = self.ctx.mem_info().unwrap_or((0, 0));
            if self.vram_baseline_free > free_now {
                self.vram_baseline_free - free_now
            } else {
                total.saturating_sub(free_now)
            }
        };
        if let Some(r1) = &self.rank1 {
            v0.max(r1.vram_bytes())
        } else {
            v0
        }
    }

    pub fn tok_hist(&self) -> &[u32] {
        &self.tok_hist
    }

    pub fn set_kv_snapshot_path(&mut self, path: Option<std::path::PathBuf>) -> Result<()> {
        self.kv_snapshot = path.map(|p| (p, crate::kv_snapshot::ident(&self.model_path)));
        Ok(())
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> crate::kv_snapshot::Header {
        let nkv = self.local().nkv(&self.cfg);
        let glob_head_u32 = if self.glob_kv_q8 { 34usize } else { 64usize };
        let glob_tok_bytes = 2 * nkv * glob_head_u32 * 4;
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::Glimmer,
            ident,
            ctx_cap: self.ctx_cap,
            kv_q8: self.glob_kv_q8,
            n_layers: self.cfg.n_swa_layers() + self.cfg.n_global_layers(),
            kv_tok_bytes: glob_tok_bytes,
            mtp: false,
        }
    }

    /// `serve --kv-snapshot`: dump the live `TP = 1` SWA + Global KV `[0..len)` atomically.
    pub fn save_kv_snapshot(&self) -> Result<bool> {
        if self.tp.is_some() {
            return Ok(false);
        }
        let Some((ref path, ident)) = self.kv_snapshot else {
            return Ok(false);
        };
        let len = self.tok_hist.len();
        if len == 0 {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        self.ctx.bind()?;
        self.stream.synchronize()?;

        let nkv = self.local().nkv(&self.cfg);
        let glob_head_u32 = if self.glob_kv_q8 { 34usize } else { 64usize };
        let glob_tok_bytes = 2 * nkv * glob_head_u32 * 4;
        let glob_row_bytes = len * glob_tok_bytes;
        let glob_layer_stride = self.ctx_cap * glob_tok_bytes;
        let n_glob = self.cfg.n_global_layers();

        let mut w = crate::kv_snapshot::Writer::new(&self.kv_snapshot_header(ident));
        w.usize(self.swa_ring_len);
        w.usize(len);
        w.tokens(&self.tok_hist);
        for &d in &self.tok_mm_digests {
            w.u64(d);
        }
        if self.swa_kv_bytes > 0 {
            let mut buf = vec![0u8; self.swa_kv_bytes];
            unsafe {
                crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), self.d_kv_swa.ptr(), self.swa_kv_bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
            w.bytes(&buf);
        }
        if glob_row_bytes > 0 {
            let mut buf = vec![0u8; glob_row_bytes];
            for gl in 0..n_glob {
                let src = self.d_kv_glob.ptr() + (gl * glob_layer_stride) as u64;
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, glob_row_bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
        }
        let raw = w.finish();
        crate::kv_snapshot::write_atomic(path, &raw)?;
        eprintln!(
            "Glimmer: saved kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            raw.len() as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(true)
    }

    /// `serve --kv-snapshot`: restore a matching snapshot at startup; mismatches start cold cleanly.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        if self.tp.is_some() {
            return Ok(false);
        }
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("Glimmer: kv snapshot {} unreadable: {e}", path.display());
                return Ok(false);
            }
        };
        let t0 = std::time::Instant::now();
        match self.apply_kv_snapshot(&bytes, ident) {
            Ok(len) => {
                eprintln!(
                    "Glimmer: restored kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Glimmer: kv snapshot {} ignored: {e}", path.display());
                let _ = self.reset();
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot(&mut self, bytes: &[u8], ident: [u64; 3]) -> Result<usize> {
        let mut r = crate::kv_snapshot::Reader::new(bytes)?;
        self.kv_snapshot_header(ident).check(r.header())?;

        let swa_ring = r.usize()?;
        ensure!(swa_ring == self.swa_ring_len, "written for a different SWA ring ({swa_ring} != {})", self.swa_ring_len);
        let len = r.usize()?;
        ensure!(len > 0 && len <= self.ctx_cap, "invalid snapshot length {len}");
        let tok_hist = r.tokens(len)?;
        let mut mm_digests = Vec::with_capacity(len);
        for _ in 0..len {
            mm_digests.push(r.u64()?);
        }

        let nkv = self.local().nkv(&self.cfg);
        let glob_head_u32 = if self.glob_kv_q8 { 34usize } else { 64usize };
        let glob_tok_bytes = 2 * nkv * glob_head_u32 * 4;
        let glob_row_bytes = len * glob_tok_bytes;
        let glob_layer_stride = self.ctx_cap * glob_tok_bytes;
        let n_glob = self.cfg.n_global_layers();

        self.ctx.bind()?;
        if self.swa_kv_bytes > 0 {
            let s = r.bytes(self.swa_kv_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(self.d_kv_swa.ptr(), s.as_ptr(), self.swa_kv_bytes, &self.stream)?;
            }
        }
        for gl in 0..n_glob {
            let dst = self.d_kv_glob.ptr() + (gl * glob_layer_stride) as u64;
            let s = r.bytes(glob_row_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(dst, s.as_ptr(), glob_row_bytes, &self.stream)?;
            }
        }
        r.finish()?;
        self.stream.synchronize()?;

        self.invalidate_mxfp8_shadow();
        if let Some(ref mut df2) = self.dflash2 {
            df2.reset(&self.stream)?;
            self.stream.synchronize()?;
        }
        self.stashed_chat_glob = None;
        self.tok_hist = tok_hist.clone();
        self.tok_mm_digests = mm_digests.clone();
        self.gpu_kv_tokens = tok_hist;
        self.gpu_kv_mm_digests = mm_digests;
        self.last_prefix_hit = 0;
        let _ = self.save_prefix_ckpt_with_policy(false, 1);
        Ok(len)
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk
    }

    pub fn tp_size(&self) -> usize {
        if self.rank1.is_some() { 2 } else { 1 }
    }

    pub fn kv_q8(&self) -> bool {
        self.glob_kv_q8
    }

    pub fn is_glob_kv_q8(&self) -> bool {
        self.glob_kv_q8
    }

    pub fn has_captured_long_m1_graph(&self) -> bool {
        self.graph_m1_argmax_long.is_some() || self.graph_m1_logits_long.is_some()
    }

    pub fn prefix_slot_count(&self) -> usize {
        self.prefix_slots.len()
    }

    /// Loads calibrated per-layer `mlp.down_proj.input_scale` values from an official ModelOpt /
    /// compressed-tensors `NVFP4` HF checkpoint directory so `m >= 128` `w_ffn_gu` fuses `SwiGLU + NVFP4`
    /// quantization directly in its epilogue without a separate `row_amax` pass.
    pub fn load_hf_input_scales(&mut self, hf_dir: &std::path::Path) {
        if let Some(scales) = crate::glimmer_hf::read_glimmer_hf_ffn_down_input_scales(hf_dir, self.weights.layers.len()) {
            for (lw, sc) in self.weights.layers.iter_mut().zip(scales) {
                lw.ffn_down_input_scale = Some(sc);
            }
        }
    }

    pub fn shortlist_len(&self) -> Option<usize> {
        self.dflash2.as_ref().and_then(GlimmerDFlash2Cuda::shortlist_len)
    }

    pub fn draft_conv_canonical(&self) -> Option<Canonical> {
        self.dflash2.as_ref().map(GlimmerDFlash2Cuda::conv_proj_canonical)
    }

    pub fn lm_head_is_q6kp(&self) -> bool {
        self.weights.w_output.is_q6kp()
    }

    pub fn lm_head_is_q8p(&self) -> bool {
        self.weights.w_output.is_q8p()
    }

    pub fn has_duplicate_df2_w_output(&self) -> bool {
        self.weights.df2_w_output.is_some()
    }

    pub fn runtime_burst_cap(&self) -> usize {
        if let Some(v) = std::env::var("LUNATIC_GLIMMER_BURST_M")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
        {
            return v.clamp(2, GLIMMER_MAX_BURST_M);
        }
        let trunk_nvfp4_rep = self
            .weights
            .layers
            .first()
            .is_some_and(|l| l.w_o.nvfp4_rep_sm120);
        if self.kernels.sm.has_nvfp4_hw() && trunk_nvfp4_rep && self.tp.is_none() {
            64
        } else {
            32
        }
    }

    pub fn has_draft(&self) -> bool {
        self.dflash2.is_some() && self.n_draft > 0
    }

    pub fn n_draft(&self) -> usize {
        self.n_draft
    }

    pub fn set_n_draft(&mut self, n_draft: usize) {
        self.n_draft = if self.dflash2.is_some() {
            n_draft.min(GLIMMER_MAX_DFLASH_M - 1)
        } else {
            0
        };
    }

    pub fn last_prefix_hit(&self) -> usize {
        self.last_prefix_hit
    }

    pub fn backend_summary(&self) -> String {
        let tp_tag = match &self.rank1 {
            Some(r1) if r1.is_cluster() => " TP=2 (RDMA)",
            Some(_) => " TP=2",
            None => "",
        };
        let slots_tag = match &self.mslot {
            Some(ms) => format!(", slots={} (paged_glob_pages={})", ms.n_slots, ms.total_pages),
            None => String::new(),
        };
        format!(
            "cuda glimmer{tp_tag} ({}) {}, kv=swa_f16+glob_{}{slots_tag}",
            self.device_name(),
            if self.has_draft() {
                format!("dflash2(w={})+burst", self.n_draft + 1)
            } else {
                "plain+burst".to_string()
            },
            if self.glob_kv_q8 { "q8_0" } else { "f16" }
        )
    }

    #[doc(hidden)]
    pub fn mxfp8_shadow_valid_pos(&self) -> (usize, usize) {
        (
            self.mxfp8_glob_valid_pos.load(Ordering::Relaxed),
            self.mxfp8_swa_valid_pos.load(Ordering::Relaxed),
        )
    }

    fn invalidate_mxfp8_shadow(&self) {
        self.mxfp8_glob_valid_pos.store(0, Ordering::Relaxed);
        self.mxfp8_swa_valid_pos.store(0, Ordering::Relaxed);
    }

    fn clamp_mxfp8_shadow(&self, pos: usize) {
        let pg = self.mxfp8_glob_valid_pos.load(Ordering::Relaxed);
        if pg > pos {
            self.mxfp8_glob_valid_pos.store(pos, Ordering::Relaxed);
        }
        let ps = self.mxfp8_swa_valid_pos.load(Ordering::Relaxed);
        if ps > pos {
            self.mxfp8_swa_valid_pos.store(0, Ordering::Relaxed);
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        if let Some(r1) = &self.rank1 {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            r1.send(GlWorkerCmd::Reset(ack_tx))?;
            ack_rx.recv().context("GlimmerCuda TP=2 rank-1 reset ack closed")??;
        }
        self.invalidate_mxfp8_shadow();
        self.tok_hist.clear();
        self.tok_mm_digests.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_kv_mm_digests.clear();
        self.stashed_chat_glob = None;
        self.last_prefix_hit = 0;
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.mm_digests.clear();
            ps.has_df2_snapshot = false;
            ps.ephemeral = false;
            ps.last_used_tick = 0;
        }
        if let Some(ref mut df2) = self.dflash2 {
            self.ctx.bind()?;
            df2.reset(&self.stream)?;
            self.stream.synchronize()?;
        }
        Ok(())
    }

    fn rewind_swa_only(&mut self) {
        self.mxfp8_swa_valid_pos.store(0, Ordering::Relaxed);
        self.tok_hist.clear();
        self.tok_mm_digests.clear();
        self.last_prefix_hit = 0;
    }

    fn rewind_to_zero_local(&mut self) -> Result<()> {
        self.invalidate_mxfp8_shadow();
        self.rewind_swa_only();
        self.gpu_kv_tokens.clear();
        self.gpu_kv_mm_digests.clear();
        if let Some(ref mut df2) = self.dflash2 {
            self.ctx.bind()?;
            df2.reset(&self.stream)?;
        }
        Ok(())
    }

    fn stash_warm_chat_glob_if_needed(&mut self, pfx: &[u32], max_dirty: usize) -> Result<()> {
        if let Some(r1) = &self.rank1 {
            r1.send(GlWorkerCmd::StashChatGlob {
                pfx: pfx.to_vec(),
                max_dirty,
            })?;
        }
        self.stash_warm_chat_glob_local(pfx, max_dirty)
    }

    fn stash_warm_chat_glob_local(&mut self, pfx: &[u32], max_dirty: usize) -> Result<()> {
        let n_glob = self.cfg.n_global_layers();
        let nkv = self.local().nkv(&self.cfg);
        let head_u32 = if self.glob_kv_q8 { 34usize } else { 64usize };
        let slot_stride_bytes = 2 * nkv * head_u32 * 4;
        let layer_stride_bytes = self.ctx_cap * slot_stride_bytes;

        if let Some(existing) = self.stashed_chat_glob.as_mut() {
            let protected_len = existing.saved_tokens.len();
            let need_end = protected_len.min(max_dirty);
            if need_end > existing.copy_end {
                if n_glob == 0 {
                    existing.copy_end = need_end;
                } else {
                    let old_span = existing.copy_end * slot_stride_bytes;
                    let new_span = need_end * slot_stride_bytes;
                    let total_bytes = n_glob * new_span;
                    if total_bytes <= 256 * (1usize << 20) {
                        self.ctx.bind()?;
                        let buf = DeviceBuffer::alloc(&self.ctx, total_bytes.max(16))?;
                        let tail_bytes = new_span - old_span;
                        for gl in 0..n_glob {
                            let dst_base = buf.ptr() + (gl * new_span) as u64;
                            if old_span > 0 {
                                let old_src = existing.d_backup.ptr() + (gl * old_span) as u64;
                                copy_dtod_async(dst_base, old_src, old_span, &self.stream)?;
                            }
                            let tail_src = self.d_kv_glob.ptr() + (gl * layer_stride_bytes + old_span) as u64;
                            copy_dtod_async(dst_base + old_span as u64, tail_src, tail_bytes, &self.stream)?;
                        }
                        existing.d_backup = buf;
                        existing.copy_end = need_end;
                    }
                }
            }
            return Ok(());
        }

        let protected_len = self
            .prefix_slots
            .iter()
            .filter(|ps| {
                !ps.ephemeral
                    && !ps.tokens.is_empty()
                    && self.gpu_kv_tokens.starts_with(&ps.tokens)
                    && self.gpu_kv_mm_digests.starts_with(&ps.mm_digests)
            })
            .map(|ps| ps.tokens.len())
            .max()
            .unwrap_or(0);
        if protected_len == 0 {
            return Ok(());
        }
        let common_k = self.gpu_kv_tokens[..protected_len]
            .iter()
            .zip(&self.gpu_kv_mm_digests[..protected_len])
            .zip(pfx)
            .take_while(|&((&ta, &da), &tb)| ta == tb && da == 0)
            .count();
        if common_k >= protected_len {
            return Ok(());
        }
        let copy_end = protected_len.min(max_dirty);
        if copy_end == 0 {
            return Ok(());
        }
        let saved_tokens = self.gpu_kv_tokens[..protected_len].to_vec();
        let saved_mm_digests = self.gpu_kv_mm_digests[..protected_len].to_vec();
        if n_glob == 0 {
            self.ctx.bind()?;
            let buf = DeviceBuffer::alloc(&self.ctx, 16)?;
            self.stashed_chat_glob = Some(StashedChatGlobKv {
                d_backup: buf,
                copy_end,
                saved_tokens,
                saved_mm_digests,
            });
            return Ok(());
        }
        let span_bytes = copy_end * slot_stride_bytes;
        let total_bytes = n_glob * span_bytes;
        if total_bytes > 256 * (1usize << 20) {
            return Ok(());
        }
        self.ctx.bind()?;
        let buf = DeviceBuffer::alloc(&self.ctx, total_bytes.max(16))?;
        for gl in 0..n_glob {
            let src = self.d_kv_glob.ptr() + (gl * layer_stride_bytes) as u64;
            let dst = buf.ptr() + (gl * span_bytes) as u64;
            copy_dtod_async(dst, src, span_bytes, &self.stream)?;
        }
        self.stashed_chat_glob = Some(StashedChatGlobKv {
            d_backup: buf,
            copy_end,
            saved_tokens,
            saved_mm_digests,
        });
        Ok(())
    }

    fn pop_stashed_chat_glob(&mut self) -> Result<()> {
        if self.stashed_chat_glob.is_none() {
            return Ok(());
        }
        if let Some(r1) = &self.rank1 {
            let _ = r1.send(GlWorkerCmd::PopChatGlob);
        }
        self.pop_stashed_chat_glob_local()
    }

    fn pop_stashed_chat_glob_local(&mut self) -> Result<()> {
        let Some(stashed) = self.stashed_chat_glob.take() else {
            return Ok(());
        };
        let end = stashed.copy_end;
        let n_glob = self.cfg.n_global_layers();
        if n_glob > 0 && end > 0 {
            let nkv = self.local().nkv(&self.cfg);
            let head_u32 = if self.glob_kv_q8 { 34usize } else { 64usize };
            let slot_stride_bytes = 2 * nkv * head_u32 * 4;
            let layer_stride_bytes = self.ctx_cap * slot_stride_bytes;
            let span_bytes = end * slot_stride_bytes;
            self.ctx.bind()?;
            for gl in 0..n_glob {
                let src = stashed.d_backup.ptr() + (gl * span_bytes) as u64;
                let dst = self.d_kv_glob.ptr() + (gl * layer_stride_bytes) as u64;
                copy_dtod_async(dst, src, span_bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
        }
        self.gpu_kv_tokens = stashed.saved_tokens;
        self.gpu_kv_mm_digests = stashed.saved_mm_digests;
        self.invalidate_mxfp8_shadow();
        self.rewind_swa_only();
        for ps in &mut self.prefix_slots {
            if ps.ephemeral
                && !ps.tokens.is_empty()
                && (self.gpu_kv_tokens.len() < ps.tokens.len()
                    || self.gpu_kv_tokens[..ps.tokens.len()] != ps.tokens[..]
                    || self.gpu_kv_mm_digests[..ps.tokens.len()] != ps.mm_digests[..])
            {
                ps.tokens.clear();
                ps.mm_digests.clear();
                ps.has_df2_snapshot = false;
                ps.ephemeral = false;
                ps.last_used_tick = 0;
            }
        }
        Ok(())
    }

    fn note_glob_kv_dirtied(&mut self, pos0: usize, count: usize) {
        if count == 0 {
            return;
        }
        if let Some(ref mut st) = self.stashed_chat_glob {
            let write_end = pos0 + count;
            if write_end > st.copy_end && pos0 < st.saved_tokens.len() {
                let new_len = pos0.max(st.copy_end);
                st.saved_tokens.truncate(new_len);
                st.saved_mm_digests.truncate(new_len);
            }
        }
        if self.gpu_kv_tokens.len() > pos0 {
            self.gpu_kv_tokens.truncate(pos0);
            self.gpu_kv_mm_digests.truncate(pos0);
            self.clamp_mxfp8_shadow(pos0);
        }
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32]) {
        self.record_kv_written_mm(pos0, toks, None);
    }

    fn record_kv_written_mm(&mut self, pos0: usize, toks: &[u32], digests: Option<&[u64]>) {
        self.note_glob_kv_dirtied(pos0, toks.len());
        if self.gpu_kv_tokens.len() == pos0 {
            self.gpu_kv_tokens.extend_from_slice(toks);
            if let Some(ds) = digests {
                debug_assert_eq!(ds.len(), toks.len());
                self.gpu_kv_mm_digests.extend_from_slice(ds);
            } else {
                self.gpu_kv_mm_digests.resize(pos0 + toks.len(), 0);
            }
            debug_assert_eq!(self.gpu_kv_tokens.len(), self.gpu_kv_mm_digests.len());
        }
    }

    fn write_tok_hist_at(&mut self, pos0: usize, toks: &[u32], digests: Option<&[u64]>) {
        if self.tok_hist.len() > pos0 {
            self.tok_hist.truncate(pos0);
            self.tok_mm_digests.truncate(pos0);
        }
        if self.tok_hist.len() == pos0 {
            self.tok_hist.extend_from_slice(toks);
            if let Some(ds) = digests {
                debug_assert_eq!(ds.len(), toks.len());
                self.tok_mm_digests.extend_from_slice(ds);
            } else {
                self.tok_mm_digests.resize(pos0 + toks.len(), 0);
            }
            debug_assert_eq!(self.tok_hist.len(), self.tok_mm_digests.len());
        }
    }

    pub fn save_prefix_ckpt(&mut self) -> Result<()> {
        self.save_prefix_ckpt_with_policy(false, 16)
    }

    fn save_prefix_ckpt_with_policy(&mut self, ephemeral: bool, min_len: usize) -> Result<()> {
        if let Some(r1) = &self.rank1 {
            r1.send(GlWorkerCmd::SavePrefix { ephemeral, min_len })?;
        }
        let len = self.tok_hist.len();
        debug_assert_eq!(self.tok_mm_digests.len(), len);
        if len < min_len || self.prefix_slots.is_empty() {
            return Ok(());
        }
        if self.gpu_kv_tokens.len() < len
            || self.gpu_kv_tokens[..len] != self.tok_hist[..len]
            || self.gpu_kv_mm_digests[..len] != self.tok_mm_digests[..len]
        {
            return Ok(());
        }
        self.prefix_tick = self.prefix_tick.wrapping_add(1);
        let tick = self.prefix_tick;
        let need_df2 = self.dflash2.is_some();
        if let Some(si) = self.prefix_slots.iter().position(|s| {
            s.tokens.len() == len
                && (!need_df2 || s.has_df2_snapshot)
                && s.tokens == self.tok_hist
                && s.mm_digests == self.tok_mm_digests
        }) {
            self.prefix_slots[si].last_used_tick = tick;
            if !ephemeral {
                self.prefix_slots[si].ephemeral = false;
            }
            return Ok(());
        }
        let slot_idx = if ephemeral && self.prefix_slots.len() >= 2 {
            self.prefix_slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| {
                    let prio = if !s.tokens.is_empty() && s.ephemeral {
                        0usize
                    } else if s.tokens.is_empty() {
                        1usize
                    } else {
                        2usize
                    };
                    (prio, s.last_used_tick)
                })
                .map_or(0, |(i, _)| i)
        } else {
            self.prefix_slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| {
                    let prio = if s.tokens.is_empty() {
                        0usize
                    } else if s.ephemeral {
                        1usize
                    } else {
                        2usize
                    };
                    (prio, s.last_used_tick)
                })
                .map_or(0, |(i, _)| i)
        };
        self.ctx.bind()?;
        copy_dtod_async(
            self.prefix_slots[slot_idx].d_swa_kv_copy.ptr(),
            self.d_kv_swa.ptr(),
            self.swa_kv_bytes,
            &self.stream,
        )?;
        let has_df2 = if let (Some(df2), Some(dst_df2)) = (
            self.dflash2.as_ref(),
            self.prefix_slots[slot_idx].d_df2_rings_copy.as_ref(),
        ) {
            copy_dtod_async(dst_df2.ptr(), df2.kv_rings_ptr(), df2.kv_rings_bytes(), &self.stream)?;
            true
        } else {
            false
        };
        let ps = &mut self.prefix_slots[slot_idx];
        ps.tokens.clear();
        ps.tokens.extend_from_slice(&self.tok_hist);
        ps.mm_digests.clear();
        ps.mm_digests.extend_from_slice(&self.tok_mm_digests);
        ps.has_df2_snapshot = has_df2;
        ps.ephemeral = ephemeral;
        ps.last_used_tick = tick;
        if !ephemeral
            && self.stashed_chat_glob.as_ref().is_some_and(|st| {
                !self.gpu_kv_tokens.starts_with(&st.saved_tokens)
                    || !self.gpu_kv_mm_digests.starts_with(&st.saved_mm_digests)
            })
        {
            self.stashed_chat_glob = None;
        }
        Ok(())
    }

    fn restore_prefix_inner(&mut self, prompt: &[u32], allow_exact: bool) -> Result<usize> {
        self.restore_prefix_inner_mm(prompt, None, allow_exact)
    }

    fn restore_prefix_inner_mm(
        &mut self,
        prompt: &[u32],
        prompt_mm_digests: Option<&[u64]>,
        allow_exact: bool,
    ) -> Result<usize> {
        if let Some(ds) = prompt_mm_digests {
            debug_assert_eq!(ds.len(), prompt.len());
        }
        if let Some(r1) = &self.rank1 {
            ensure!(prompt_mm_digests.is_none(), "GlimmerCuda multimodal prefix restore requires TP=1");
            r1.send(GlWorkerCmd::RestorePrefix {
                prompt: prompt.to_vec(),
                allow_exact,
            })?;
        }
        let digests_match = |slot_ds: &[u64], l: usize| -> bool {
            debug_assert_eq!(slot_ds.len(), l);
            match prompt_mm_digests {
                Some(pds) => pds[..l] == slot_ds[..l],
                None => slot_ds.iter().all(|&d| d == 0),
            }
        };
        let need_df2 = self.dflash2.is_some();
        if let Some(ref st) = self.stashed_chat_glob {
            let live_best = self
                .prefix_slots
                .iter()
                .filter(|ps| {
                    let l = ps.tokens.len();
                    l > 0
                        && (if allow_exact { l <= prompt.len() } else { l < prompt.len() })
                        && (!need_df2 || ps.has_df2_snapshot)
                        && prompt[..l] == ps.tokens[..l]
                        && digests_match(&ps.mm_digests, l)
                        && self.gpu_kv_tokens.len() >= l
                        && self.gpu_kv_tokens[..l] == ps.tokens[..l]
                        && self.gpu_kv_mm_digests[..l] == ps.mm_digests[..l]
                })
                .map(|ps| ps.tokens.len())
                .max()
                .unwrap_or(0);
            let stashed_best = self
                .prefix_slots
                .iter()
                .filter(|ps| {
                    let l = ps.tokens.len();
                    !ps.ephemeral
                        && l > 0
                        && (if allow_exact { l <= prompt.len() } else { l < prompt.len() })
                        && (!need_df2 || ps.has_df2_snapshot)
                        && prompt[..l] == ps.tokens[..l]
                        && digests_match(&ps.mm_digests, l)
                        && st.saved_tokens.len() >= l
                        && st.saved_tokens[..l] == ps.tokens[..l]
                        && st.saved_mm_digests[..l] == ps.mm_digests[..l]
                })
                .map(|ps| ps.tokens.len())
                .max()
                .unwrap_or(0);
            if stashed_best > live_best {
                self.pop_stashed_chat_glob_local()?;
            }
        }
        let mut best: Option<(usize, usize)> = None;
        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || (if allow_exact { l > prompt.len() } else { l >= prompt.len() }) {
                continue;
            }
            if need_df2 && !ps.has_df2_snapshot {
                continue;
            }
            if prompt[..l] != ps.tokens[..l] || !digests_match(&ps.mm_digests, l) {
                continue;
            }
            // Global-KV safety invariant: reject any slot whose positions in Global NoPE KV
            // have been overwritten by a divergent conversation or distinct image!
            if self.gpu_kv_tokens.len() < l
                || self.gpu_kv_tokens[..l] != ps.tokens[..l]
                || self.gpu_kv_mm_digests[..l] != ps.mm_digests[..l]
            {
                continue;
            }
            if best.is_none_or(|(_, bl)| l > bl) {
                best = Some((si, l));
            }
        }
        if let Some((si, hit)) = best {
            self.prefix_tick = self.prefix_tick.wrapping_add(1);
            self.prefix_slots[si].last_used_tick = self.prefix_tick;
            let already_live = self.tok_hist.len() == hit
                && self.tok_hist == prompt[..hit]
                && self.tok_mm_digests == self.prefix_slots[si].mm_digests[..hit];
            self.clamp_mxfp8_shadow(hit);
            if !already_live {
                self.mxfp8_swa_valid_pos.store(0, Ordering::Relaxed);
                self.ctx.bind()?;
                copy_dtod_async(
                    self.d_kv_swa.ptr(),
                    self.prefix_slots[si].d_swa_kv_copy.ptr(),
                    self.swa_kv_bytes,
                    &self.stream,
                )?;
                if let (Some(df2), Some(src_df2)) = (
                    self.dflash2.as_ref(),
                    self.prefix_slots[si].d_df2_rings_copy.as_ref(),
                ) {
                    copy_dtod_async(df2.kv_rings_ptr(), src_df2.ptr(), df2.kv_rings_bytes(), &self.stream)?;
                }
            }
            self.tok_hist.clear();
            self.tok_hist.extend_from_slice(&prompt[..hit]);
            self.tok_mm_digests.clear();
            if let Some(pds) = prompt_mm_digests {
                self.tok_mm_digests.extend_from_slice(&pds[..hit]);
            } else {
                self.tok_mm_digests.resize(hit, 0);
            }
            self.last_prefix_hit = hit;
            Ok(hit)
        } else {
            self.invalidate_mxfp8_shadow();
            self.rewind_swa_only();
            if let Some(ref mut df2) = self.dflash2 {
                self.ctx.bind()?;
                df2.reset(&self.stream)?;
            }
            Ok(0)
        }
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32]) -> Result<usize> {
        self.restore_prefix_inner(prompt, false)
    }

    pub fn restore_prefix_mm_or_reset(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<usize> {
        let (flat_ids, mm_digests, _, _) = self.flatten_mm_segments(segs)?;
        self.restore_prefix_inner_mm(&flat_ids, Some(&mm_digests), false)
    }

    fn use_long_m1_graph(&self, pos0: usize) -> bool {
        self.kernels.is_compact_blackwell()
            && pos0 >= GLIMMER_LONG_M1_POS_MIN
            && !env_flag("LUNATIC_NO_LONG_M1_SK48")
    }

    fn select_decode_split_k(&self, m: usize, is_swa: bool, pos0: usize) -> usize {
        let local = self.local();
        let nh = local.nh(&self.cfg);
        let nkv = local.nkv(&self.cfg).max(1);
        let group = nh / nkv;
        let sm_count = self.kernels.sm_count;
        let wide_q256 = self.kernels.sm.has_nvfp4_hw()
            && !env_flag("LUNATIC_NO_WIDE_M16_ATTN")
            && m <= GLIMMER_MAX_VERIFY_M
            && m * group > 128;
        if is_swa {
            if sm_count >= 48 { 8 } else { 4 }
        } else if sm_count >= 128 {
            if m == 1 {
                ((sm_count as usize) / nkv).clamp(32, GLIMMER_MAX_SPLIT_K)
            } else if wide_q256 {
                let wide_toks = (256 / group).max(1);
                let gx = m.div_ceil(wide_toks).max(1);
                ((sm_count as usize) / (gx * nkv)).clamp(16, GLIMMER_MAX_SPLIT_K)
            } else {
                32
            }
        } else if m == 1 && self.use_long_m1_graph(pos0) {
            // `gl_attn_gqa16_tc_part` co-resides at `2 CTAs/SM` on GB10 (`sm_121a`), so `2 * 48 = 96`
            // CTAs fill `2` full waves across all 48 SMs when Global KV depth >= 16K (`>= 11` tiles/CTA).
            48
        } else {
            // Keep `split_k` invariant across `M = 1` (`pos0 < 16K`), `M = 2..8`, and `wide_q256` `M = 9..64`
            // (`48 / 2 = 24` on GB10 -> `1, 2, 3, 4` exact 48-SM waves and bit-exact `--gpu-parity`).
            ((sm_count as usize) / nkv).clamp(16, GLIMMER_MAX_SPLIT_K)
        }
    }

    fn launch_trunk_body(&self, m: usize, head: GlimmerHeadMode) -> Result<()> {
        self.launch_trunk_body_ex(m, head, self.dflash2.is_some(), 0, 0, 0)
    }

    fn launch_m1_body_at(&self, pos: usize, head: GlimmerHeadMode) -> Result<()> {
        self.launch_trunk_body_ex(1, head, self.dflash2.is_some(), 0, 0, pos)
    }

    fn launch_trunk_body_ex(
        &self,
        m: usize,
        head: GlimmerHeadMode,
        record_taps: bool,
        tok_byte_off: u64,
        frame_byte_off: u64,
        known_pos0: usize,
    ) -> Result<()> {
        self.launch_trunk_body_mm(m, head, record_taps, tok_byte_off, frame_byte_off, known_pos0, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_trunk_body_mm(
        &self,
        m: usize,
        head: GlimmerHeadMode,
        record_taps: bool,
        tok_byte_off: u64,
        frame_byte_off: u64,
        known_pos0: usize,
        mm_overrides: &[(usize, &[f32])],
    ) -> Result<()> {
        self.launch_trunk_body_core(
            m,
            head,
            record_taps,
            tok_byte_off,
            frame_byte_off,
            known_pos0,
            mm_overrides,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_trunk_body_core(
        &self,
        m: usize,
        head: GlimmerHeadMode,
        record_taps: bool,
        tok_byte_off: u64,
        frame_byte_off: u64,
        known_pos0: usize,
        mm_overrides: &[(usize, &[f32])],
        paged_batch: Option<(&GlimmerMultiSlotPool, usize, u64, usize)>,
    ) -> Result<()> {
        let local = self.local();
        let h = self.cfg.n_embd as usize;
        let n_ff = local.n_ff(&self.cfg);
        let nh = local.nh(&self.cfg);
        let nkv = local.nkv(&self.cfg);
        let hd = self.cfg.head_dim as usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let qkvg_dim = q_dim + 2 * kv_dim + q_dim;
        let n_layer = self.cfg.n_layer as usize;
        let record_taps = record_taps && !self.target_layers.is_empty();
        let n_taps = self.target_layers.len() as i32;
        self.tp_begin()?;
        let has_tp = self.tp.is_some();
        let sub_proj_ptr = if has_tp { self.scratch.d_sub_bf16.ptr() } else { self.scratch.d_sub_out.ptr() };
        let sub_proj_mode = if has_tp { 0 } else { 1 };
        let use_pdl = false;
        let norm_threads: u32 = if h >= 2048 && (h % 512 == 0) { 512 } else { 256 };
        let splitk_scratch = Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len()));
        // When `sm_120a`/`sm_121a` repacked `W4A4` / `W4A16` / `MXFP8` kernels are active, no trunk projection reads `Q8_1_16`!
        let trunk_nvfp4_rep = self
            .weights
            .layers
            .first()
            .is_some_and(|l| l.w_o.nvfp4_rep_sm120);
        let need_q8 = !trunk_nvfp4_rep
            || QscLinear::nvfp4_rep_needs_q8_for(&self.kernels, m);
        let head_m_est = match head {
            GlimmerHeadMode::None => 0,
            GlimmerHeadMode::LastArgmax | GlimmerHeadMode::LastLogits => 1,
            GlimmerHeadMode::VerifyArgmaxAll
            | GlimmerHeadMode::VerifyLogitsAll
            | GlimmerHeadMode::AllLogitsScaled => m,
        };
        let final_need_q8 = head != GlimmerHeadMode::None
            && (!self.weights.w_output.nvfp4_rep_sm120
                || QscLinear::nvfp4_rep_needs_q8_for(&self.kernels, head_m_est)
                || ((self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p())
                    && matches!(head, GlimmerHeadMode::LastArgmax | GlimmerHeadMode::VerifyArgmaxAll)));
        let xn_q8_ptr = if need_q8 { self.scratch.d_xn_q8.ptr() } else { 0 };
        let xn_ds_ptr = if need_q8 { self.scratch.d_xn_ds.ptr() } else { 0 };
        let attn_q8_ptr = if need_q8 { self.scratch.d_attn_q8.ptr() } else { 0 };
        let attn_ds_ptr = if need_q8 { self.scratch.d_attn_ds.ptr() } else { 0 };
        let ffn_q8_ptr = if need_q8 { self.scratch.d_ffn_q8.ptr() } else { 0 };
        let ffn_ds_ptr = if need_q8 { self.scratch.d_ffn_ds.ptr() } else { 0 };

        const GL_ATTN_FLAG_BF16_IO: i32 = 0x10_0000;
        const GL_TAP_POSTNORM_BF16_IN: i32 = 1 << 16;
        const GL_ELEM_FLAG_BF16_H: i32 = 1 << 17;

        let w4a4_qkvg_prequant = if self.kernels.sm.has_nvfp4_hw()
            && m >= 128
            && !need_q8
            && !env_flag("LUNATIC_NO_W4A4_ATTN_PREFILL")
            && self.weights.layers.iter().all(|l| {
                matches!(&l.w_qkvg, DevGlimmerQkvg::Fused(wq) if wq.nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch).is_some())
                    && l.w_o.nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch).is_some()
                    && matches!(&l.w_ffn_gu, DevGlimmerFfnGu::Fused(wg) if wg.nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch).is_some())
                    && l.w_ffn_down.nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch).is_some()
            })
        {
            match &self.weights.layers[0].w_qkvg {
                DevGlimmerQkvg::Fused(wq) => wq.nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch),
                DevGlimmerQkvg::Split { .. } => None,
            }
        } else {
            None
        };
        let w4a4_attn_prefill = w4a4_qkvg_prequant.is_some();
        let two_term_qkvg_layout = if w4a4_attn_prefill
            && ((224..=256).contains(&m) || ((192..=256).contains(&m) && env_flag("LUNATIC_2TERM_QKVG_M192")))
            && !env_flag("LUNATIC_NO_2TERM_QKVG")
        {
            match &self.weights.layers[0].w_qkvg {
                DevGlimmerQkvg::Fused(wq) => wq.nvfp4_w4a4_2term_prequant_layout(&self.kernels, m, splitk_scratch),
                DevGlimmerQkvg::Split { .. } => None,
            }
        } else {
            None
        };
        let two_term_qkvg = two_term_qkvg_layout.is_some();
        let glob_only_2term = env_flag("LUNATIC_2TERM_QKVG_GLOB_ONLY");
        let layer0_2term_qkvg = two_term_qkvg
            && (!glob_only_2term || !self.weights.layers.first().is_some_and(|l| l.is_swa));
        let fused_post_2term_qkvg = two_term_qkvg
            && h <= 8192
            && (h & 63) == 0
            && !env_flag("LUNATIC_NO_FUSED_POST_2TERM");
        let two_term_wo = w4a4_attn_prefill
            && (128..=256).contains(&m)
            && env_flag("LUNATIC_2TERM_WO");
        let w4a16_qkvg_verify = !two_term_qkvg
            && w4a4_attn_prefill
            && m <= 192
            && env_flag("LUNATIC_W4A16_QKVG_VERIFY");
        let w4a16_wo_verify = !two_term_wo
            && w4a4_attn_prefill
            && m <= 192
            && env_flag("LUNATIC_W4A16_WO_VERIFY");
        let need_bf16_xn = (two_term_qkvg && !fused_post_2term_qkvg) || w4a16_qkvg_verify;
        let bf16_h = w4a4_attn_prefill && !env_flag("LUNATIC_NO_BF16_PREFILL_H");
        let m_pad8 = (m + 7) & !7;
        let q_threads_h = if h >= 4096 || (h / 64) > 128 { 256u32 } else { 128u32 };

        // 1. Token embedding + unweighted RMSNorm + blk.0.attn_norm -> direct repacked NVFP4 (`w4a4_attn_prefill`)
        //    or xn_bf16 (+ optional Q8_1_16)
        if let Some((x_fp4_h_ptr, x_sf_h_ptr)) = w4a4_qkvg_prequant {
            let mut emb_fp4 = GlimmerElemArgs {
                tokens: self.scratch.d_tokens.ptr() + tok_byte_off,
                embed_w: self.weights.embed_w.ptr(),
                h: self.scratch.d_h.ptr(),
                sub_in: 0,
                post_norm_w: 0,
                pre_norm_w: self.weights.layers[0].attn_norm.ptr(),
                taps_bf16: 0,
                out_bf16: if layer0_2term_qkvg || w4a16_qkvg_verify {
                    self.scratch.d_xn_bf16.ptr()
                } else {
                    0
                },
                out_q8: x_fp4_h_ptr,
                out_ds: x_sf_h_ptr,
                m: m as i32,
                dim: h as i32,
                tap_or_flags: if bf16_h { GL_ELEM_FLAG_BF16_H } else { -1 },
                n_taps,
                post_eps: self.cfg.post_norm_eps,
                pre_eps: self.cfg.rms_eps,
            };
            unsafe {
                self.kernels.launch(
                    "gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120",
                    &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads_h, 1, 1], &self.stream, use_pdl),
                    &mut emb_fp4,
                )?;
            }
            for &(row_off, img_f32) in mm_overrides {
                let span_m = img_f32.len() / h;
                if span_m == 0 {
                    continue;
                }
                if bf16_h {
                    let img_bf16: Vec<u16> = img_f32
                        .iter()
                        .map(|&x| half::bf16::from_f32(x).to_bits())
                        .collect();
                    self.scratch
                        .d_h
                        .write_async(row_off * h * 2, bytemuck::cast_slice(&img_bf16), &self.stream)?;
                } else {
                    self.scratch
                        .d_h
                        .write_async(row_off * h * 4, bytemuck::cast_slice(img_f32), &self.stream)?;
                }
                let mut mm_emb_fp4 = GlimmerElemArgs {
                    tokens: 0,
                    embed_w: 0,
                    h: self.scratch.d_h.ptr(),
                    sub_in: 0,
                    post_norm_w: 0,
                    pre_norm_w: self.weights.layers[0].attn_norm.ptr(),
                    taps_bf16: 0,
                    out_bf16: 0,
                    out_q8: x_fp4_h_ptr,
                    out_ds: x_sf_h_ptr,
                    m: m as i32,
                    dim: h as i32,
                    tap_or_flags: (row_off as i32) | if bf16_h { GL_ELEM_FLAG_BF16_H } else { 0 },
                    n_taps: span_m as i32,
                    post_eps: self.cfg.post_norm_eps,
                    pre_eps: self.cfg.rms_eps,
                };
                unsafe {
                    self.kernels.launch(
                        "gl_prenorm_from_h_nvfp4_sm120",
                        &pdl_cfg([span_m as u32, 1, 1], [q_threads_h, 1, 1], &self.stream, use_pdl),
                        &mut mm_emb_fp4,
                    )?;
                }
            }
        } else {
            let mut emb = GlimmerElemArgs {
                tokens: self.scratch.d_tokens.ptr() + tok_byte_off,
                embed_w: self.weights.embed_w.ptr(),
                h: self.scratch.d_h.ptr(),
                sub_in: 0,
                post_norm_w: 0,
                pre_norm_w: self.weights.layers[0].attn_norm.ptr(),
                taps_bf16: 0,
                out_bf16: self.scratch.d_xn_bf16.ptr(),
                out_q8: xn_q8_ptr,
                out_ds: xn_ds_ptr,
                m: m as i32,
                dim: h as i32,
                tap_or_flags: -1,
                n_taps,
                post_eps: self.cfg.post_norm_eps,
                pre_eps: self.cfg.rms_eps,
            };
            unsafe {
                self.kernels.launch(
                    "gl_embed_unweighted_rmsnorm_prenorm_q8",
                    &pdl_cfg([m as u32, 1, 1], [norm_threads, 1, 1], &self.stream, use_pdl),
                    &mut emb,
                )?;
            }
            // 1b. Multimodal image spans: `EncodedImage` rows already hold `perception_emb_norm` features,
            // so write them directly into `d_h` (skipping `embed_norm`) and run `blk.0.attn_norm` -> `d_xn_*`.
            for &(row_off, img_f32) in mm_overrides {
                let span_m = img_f32.len() / h;
                if span_m == 0 {
                    continue;
                }
                self.scratch
                    .d_h
                    .write_async(row_off * h * 4, bytemuck::cast_slice(img_f32), &self.stream)?;
                let mut mm_emb = GlimmerElemArgs {
                    tokens: 0,
                    embed_w: 0,
                    h: self.scratch.d_h.ptr() + (row_off * h * 4) as u64,
                    sub_in: 0,
                    post_norm_w: 0,
                    pre_norm_w: self.weights.layers[0].attn_norm.ptr(),
                    taps_bf16: 0,
                    out_bf16: self.scratch.d_xn_bf16.ptr() + (row_off * h * 2) as u64,
                    out_q8: if xn_q8_ptr != 0 { xn_q8_ptr + (row_off * h) as u64 } else { 0 },
                    out_ds: if xn_ds_ptr != 0 {
                        xn_ds_ptr + (row_off * (h / 16) * 8) as u64
                    } else {
                        0
                    },
                    m: span_m as i32,
                    dim: h as i32,
                    tap_or_flags: -1,
                    n_taps,
                    post_eps: self.cfg.post_norm_eps,
                    pre_eps: self.cfg.rms_eps,
                };
                unsafe {
                    self.kernels.launch(
                        "gl_prenorm_from_h_q8",
                        &pdl_cfg([span_m as u32, 1, 1], [norm_threads, 1, 1], &self.stream, use_pdl),
                        &mut mm_emb,
                    )?;
                }
            }
        }

        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let group = nh / nkv;
        let toks_per_cta = (128 / group).max(1);
        let use_mxfp8_fa3 = paged_batch.is_none()
            && self.kernels.sm.has_nvfp4_hw()
            && !self.glob_kv_q8
            && self.cfg.head_dim == 128
            && m >= 128
            && self.mxfp8_kv_shadow.is_some()
            && !env_flag("LUNATIC_FA2_Q256")
            && !env_flag("LUNATIC_NO_MXFP8_FA3");
        let pack_end = known_pos0 + m;
        let (glob_blk32_start, swa_blk32_start) = if use_mxfp8_fa3 {
            let g_valid = self.mxfp8_glob_valid_pos.load(Ordering::Relaxed).min(known_pos0);
            let s_valid = self.mxfp8_swa_valid_pos.load(Ordering::Relaxed).min(known_pos0);
            let swa_floor = known_pos0.saturating_sub(self.cfg.n_swa as usize) & !31;
            ((g_valid & !31) / 32, ((s_valid & !31).max(swa_floor)) / 32)
        } else {
            if paged_batch.is_none() && m > GLIMMER_MAX_VERIFY_M {
                self.clamp_mxfp8_shadow(known_pos0);
            }
            (0, 0)
        };

        for (il, lw) in self.weights.layers.iter().enumerate() {
            // 2. Q, K, V, Gate projections (`Sm121a` `m >= 128` `W4A4 -> BF16`, else W4A16 / MXFP8 / W4A8)
            let layer_2term_qkvg = two_term_qkvg && (!glob_only_2term || !lw.is_swa);
            let (fused_qkvg, gate_ptr, gate_stride) = match &lw.w_qkvg {
                DevGlimmerQkvg::Fused(w) if layer_2term_qkvg => {
                    let qkvg_x_in = if il > 0 && fused_post_2term_qkvg {
                        u64::MAX
                    } else {
                        self.scratch.d_xn_bf16.ptr()
                    };
                    let ok = w.launch_nvfp4_w4a4_2term_bf16_out(
                        &self.kernels,
                        &self.stream,
                        qkvg_x_in,
                        self.scratch.d_qkvg.ptr(),
                        m,
                        splitk_scratch,
                    )?;
                    ensure!(ok, "launch_nvfp4_w4a4_2term_bf16_out failed on w_qkvg");
                    let g_off = ((q_dim + 2 * kv_dim) * 2) as u64;
                    (true, self.scratch.d_qkvg.ptr() + g_off, qkvg_dim as i32)
                }
                DevGlimmerQkvg::Fused(w) if w4a16_qkvg_verify => {
                    w.launch_prequant_w4a4(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_xn_bf16.ptr(),
                        0,
                        0,
                        self.scratch.d_qkvg.ptr(),
                        m,
                        0,
                        0.0,
                        0,
                        false,
                        splitk_scratch,
                    )?;
                    let g_off = ((q_dim + 2 * kv_dim) * 2) as u64;
                    (true, self.scratch.d_qkvg.ptr() + g_off, qkvg_dim as i32)
                }
                DevGlimmerQkvg::Fused(w) if w4a4_attn_prefill => {
                    w.launch_prequant_nvfp4_bf16_out(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_qkvg.ptr(),
                        m,
                        splitk_scratch,
                    )?;
                    let g_off = ((q_dim + 2 * kv_dim) * 2) as u64;
                    (true, self.scratch.d_qkvg.ptr() + g_off, qkvg_dim as i32)
                }
                DevGlimmerQkvg::Fused(w) => {
                    w.launch_prequant_w4a4(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_xn_bf16.ptr(),
                        xn_q8_ptr,
                        xn_ds_ptr,
                        self.scratch.d_qkvg.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                        false,
                        splitk_scratch,
                    )?;
                    let g_off = ((q_dim + 2 * kv_dim) * 4) as u64;
                    (true, self.scratch.d_qkvg.ptr() + g_off, qkvg_dim as i32)
                }
                DevGlimmerQkvg::Split { w_q, w_k, w_v, w_gate } => {
                    w_q.launch_prequant_w4a4(
                        &self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(),
                        xn_q8_ptr, xn_ds_ptr,
                        self.scratch.d_qkvg.ptr(), m, 1, 0.0, 0, false, splitk_scratch,
                    )?;
                    w_k.launch_prequant_w4a4(
                        &self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(),
                        xn_q8_ptr, xn_ds_ptr,
                        self.scratch.d_k.ptr(), m, 1, 0.0, 0, false, splitk_scratch,
                    )?;
                    w_v.launch_prequant_w4a4(
                        &self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(),
                        xn_q8_ptr, xn_ds_ptr,
                        self.scratch.d_v.ptr(), m, 1, 0.0, 0, false, splitk_scratch,
                    )?;
                    w_gate.launch_prequant_w4a4(
                        &self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(),
                        xn_q8_ptr, xn_ds_ptr,
                        self.scratch.d_gate.ptr(), m, 1, 0.0, 0, false, splitk_scratch,
                    )?;
                    (false, self.scratch.d_gate.ptr(), q_dim as i32)
                }
            };

            if let Some((ms, max_pos, row_tree_masks_ptr, req_rows_per_cta)) = paged_batch {
                const GL_ATTN_FLAG_PAGED_BATCHED: i32 = 0x20_0000;
                let (kv_pool_ptr, n_pool_layers, kv_len, layer_kv_q8, n_swa_arg) = if lw.is_swa {
                    (
                        ms.d_swa_slots.ptr(),
                        self.cfg.n_swa_layers() as i32,
                        ms.swa_ring_len as i32,
                        false,
                        self.cfg.n_swa as i32,
                    )
                } else {
                    (
                        ms.d_glob_pages.ptr(),
                        self.cfg.n_global_layers() as i32,
                        GLIMMER_KV_PAGE_SIZE as i32,
                        self.glob_kv_q8,
                        0,
                    )
                };
                let max_buf_sk = (self.scratch.part_rows_cap / m.max(1)).max(1);
                let split_k = if m <= GLIMMER_MAX_VERIFY_M && !(trunk_nvfp4_rep && self.chunk > 64 && m >= 16) {
                    self.select_decode_split_k(1, lw.is_swa, max_pos).min(max_buf_sk)
                } else {
                    let target_ctas = (self.kernels.sm_count as usize * 4).max(192);
                    let cap_sk = if lw.is_swa { 8 } else { 24 };
                    target_ctas
                        .div_ceil((m * nkv).max(1))
                        .clamp(1, cap_sk)
                        .min(max_buf_sk)
                };
                let eff_rows_per_cta = if split_k == 1
                    && req_rows_per_cta > 1
                    && !env_flag("LUNATIC_NO_PAGED_ATTN_PACK")
                {
                    req_rows_per_cta.min((64 / group.max(1)).clamp(1, 4))
                } else {
                    1usize
                };
                let fused_paged_gate = split_k == 1
                    && w4a4_attn_prefill
                    && fused_qkvg
                    && attn_q8_ptr == 0
                    && !env_flag("LUNATIC_NO_FUSED_PAGED_GATE");
                let paged_flags_base = (split_k as i32)
                    | ((layer_kv_q8 as i32) << 16)
                    | ((lw.use_rope as i32) << 17)
                    | ((fused_qkvg as i32) << 18)
                    | (if w4a4_attn_prefill { GL_ATTN_FLAG_BF16_IO } else { 0 })
                    | GL_ATTN_FLAG_PAGED_BATCHED;
                let paged_flags = paged_flags_base
                    | (if fused_paged_gate { 0x80_0000 } else { 0 })
                    | ((eff_rows_per_cta as i32) << 24);
                let mut pa = GlimmerPagedAttnArgs {
                    q_out: self.scratch.d_q_out.ptr(),
                    qkvg_or_q: self.scratch.d_qkvg.ptr(),
                    k_in: if fused_paged_gate {
                        gate_ptr
                    } else if fused_qkvg {
                        0
                    } else {
                        self.scratch.d_k.ptr()
                    },
                    v_in: if fused_paged_gate {
                        self.scratch.d_attn_bf16.ptr()
                    } else if fused_qkvg {
                        0
                    } else {
                        self.scratch.d_v.ptr()
                    },
                    qk_norms: lw.qk_norms.ptr(),
                    kv_pool: kv_pool_ptr,
                    row_slots: ms.d_row_slots.ptr(),
                    row_positions: ms.d_row_positions.ptr(),
                    page_table: if lw.is_swa { 0 } else { ms.d_page_table.ptr() },
                    part_o: self.scratch.d_part_o.ptr(),
                    part_ml: self.scratch.d_part_ml.ptr(),
                    row_tree_masks: row_tree_masks_ptr,
                    m: m as i32,
                    layer_slot: lw.kv_slot as i32,
                    n_pool_layers,
                    kv_len,
                    max_pages_per_slot: ms.max_pages_per_slot as i32,
                    n_head: nh as i32,
                    n_kv: nkv as i32,
                    n_swa: n_swa_arg,
                    split_k_and_flags: paged_flags,
                    eps: self.cfg.rms_eps,
                    rope_base: self.cfg.rope_base,
                    kq_scale,
                };
                let mut red_aa = GlimmerAttnArgs {
                    q_out: 0,
                    qkvg_or_q: 0,
                    k_in: 0,
                    v_in: 0,
                    gate_in: gate_ptr,
                    qk_norms: 0,
                    kv_cache: 0,
                    part_o: self.scratch.d_part_o.ptr(),
                    part_ml: self.scratch.d_part_ml.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: attn_q8_ptr,
                    out_ds: attn_ds_ptr,
                    frame: ms.d_row_positions.ptr(),
                    m: m as i32,
                    layer_slot: lw.kv_slot as i32,
                    kv_len,
                    n_head: nh as i32,
                    n_kv: nkv as i32,
                    n_swa: n_swa_arg,
                    split_k_and_flags: paged_flags_base,
                    gate_row_stride: gate_stride,
                    eps: self.cfg.rms_eps,
                    rope_base: self.cfg.rope_base,
                    kq_scale,
                    _pad: 0,
                };
                unsafe {
                    let qk_gy = if w4a4_attn_prefill && !layer_kv_q8 && m > 1 {
                        (m as u32).div_ceil(4)
                    } else {
                        m as u32
                    };
                    let part_gx = m.div_ceil(eff_rows_per_cta) as u32;
                    self.kernels.launch(
                        "gl_qk_norm_rope_kv_paged_batched",
                        &pdl_cfg([(nh + nkv) as u32, qk_gy, 1], [128, 1, 1], &self.stream, use_pdl),
                        &mut pa,
                    )?;
                    self.kernels.launch(
                        "gl_attn_paged_batched_gqa16_tc_part",
                        &pdl_cfg([part_gx, nkv as u32, split_k as u32], [256, 1, 1], &self.stream, use_pdl),
                        &mut pa,
                    )?;
                    if !fused_paged_gate {
                        self.kernels.launch(
                            "gl_attn_reduce_gate_q8",
                            &pdl_cfg([nh as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl),
                            &mut red_aa,
                        )?;
                    }
                }
            } else {
                let (kv_ptr, kv_len, layer_kv_q8, n_swa_arg) = if lw.is_swa {
                    (self.d_kv_swa.ptr(), self.swa_ring_len as i32, false, self.cfg.n_swa as i32)
                } else {
                    (self.d_kv_glob.ptr(), self.ctx_cap as i32, self.glob_kv_q8, 0)
                };
                let wide_q256 = self.kernels.sm.has_nvfp4_hw()
                    && !env_flag("LUNATIC_NO_WIDE_M16_ATTN")
                    && m <= GLIMMER_MAX_VERIFY_M
                    && m * group > 128;
                // Use Split-K GQA Tensor-Core attention not only for `m <= 32` decode/verify,
                // but also for long-context (`known_pos0 >= 2048`) Global NoPE tail chunks `32 < m <= 512`
                // (e.g. `m = 158` at 8K or `m = 69` at 128K where non-Split-K FA2 only launches 18..40 CTAs on 188 SMs!).
                let tail_global_split_k = if !use_mxfp8_fa3 && !lw.is_swa && m > GLIMMER_MAX_VERIFY_M && m <= 512 && known_pos0 >= 2048 {
                    let base_ctas = m.div_ceil(toks_per_cta) * nkv;
                    let target_ctas = (self.kernels.sm_count as usize).saturating_mul(2).max(128);
                    let max_buf_sk = (GLIMMER_PART_ROWS_CAP / m).min(32);
                    if base_ctas < target_ctas && max_buf_sk >= 2 {
                        target_ctas.div_ceil(base_ctas.max(1)).clamp(2, max_buf_sk)
                    } else {
                        1
                    }
                } else {
                    1
                };
                let use_split_k_path = m <= GLIMMER_MAX_VERIFY_M || tail_global_split_k > 1;
                let split_k = if m <= GLIMMER_MAX_VERIFY_M {
                    self.select_decode_split_k(m, lw.is_swa, known_pos0)
                } else {
                    tail_global_split_k
                };
                let flags = (split_k as i32)
                    | ((layer_kv_q8 as i32) << 16)
                    | ((lw.use_rope as i32) << 17)
                    | ((fused_qkvg as i32) << 18)
                    | ((wide_q256 as i32) << 19)
                    | if w4a4_attn_prefill { GL_ATTN_FLAG_BF16_IO } else { 0 };

                let mut aa = GlimmerAttnArgs {
                    q_out: self.scratch.d_q_out.ptr(),
                    qkvg_or_q: self.scratch.d_qkvg.ptr(),
                    k_in: if fused_qkvg { 0 } else { self.scratch.d_k.ptr() },
                    v_in: if fused_qkvg { 0 } else { self.scratch.d_v.ptr() },
                    gate_in: gate_ptr,
                    qk_norms: lw.qk_norms.ptr(),
                    kv_cache: kv_ptr,
                    part_o: self.scratch.d_part_o.ptr(),
                    part_ml: self.scratch.d_part_ml.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: attn_q8_ptr,
                    out_ds: attn_ds_ptr,
                    frame: self.scratch.d_frame.ptr() + frame_byte_off,
                    m: m as i32,
                    layer_slot: lw.kv_slot as i32,
                    kv_len,
                    n_head: nh as i32,
                    n_kv: nkv as i32,
                    n_swa: n_swa_arg,
                    split_k_and_flags: flags,
                    gate_row_stride: gate_stride,
                    eps: self.cfg.rms_eps,
                    rope_base: self.cfg.rope_base,
                    kq_scale,
                    _pad: 0,
                };

                unsafe {
                    let qk_gy = if w4a4_attn_prefill && !layer_kv_q8 && m > 1 {
                        (m as u32).div_ceil(4)
                    } else {
                        m as u32
                    };
                    self.kernels.launch(
                        "gl_qk_norm_rope_kv",
                        &pdl_cfg([(nh + nkv) as u32, qk_gy, 1], [128, 1, 1], &self.stream, use_pdl),
                        &mut aa,
                    )?;
                    if use_mxfp8_fa3 {
                        let shadow = self.mxfp8_kv_shadow.as_ref().unwrap();
                        let (shadow_ptr, blk32_start) = if lw.is_swa {
                            (shadow.d_swa.ptr(), swa_blk32_start)
                        } else {
                            (shadow.d_glob.ptr(), glob_blk32_start)
                        };
                        let end_blk32 = pack_end.div_ceil(32);
                        if end_blk32 > blk32_start {
                            let num_blks32 = end_blk32 - blk32_start;
                            let mut pack_args = GlimmerDf2Args {
                                p0: kv_ptr,
                                p1: shadow_ptr,
                                i0: lw.kv_slot as i32,
                                i1: kv_len,
                                i2: nkv as i32,
                                i3: i32::from(lw.is_swa),
                                i4: blk32_start as i32,
                                i5: pack_end as i32,
                                ..Default::default()
                            };
                            self.kernels.launch(
                                "gl_pack_kv_mxfp8_from_fp16_sm120",
                                &LaunchConfig::new([num_blks32 as u32, nkv as u32, 1], [128, 1, 1], &self.stream),
                                &mut pack_args,
                            )?;
                        }
                        // GB10 micro-timing (`M = 4096`): 8-tok `2 CTAs/SM` hides `__syncthreads()` across co-resident CTAs (`12-23%` faster than `1 CTA/SM` q256).
                        let use_mxfp8_fa3_q256 = match std::env::var("LUNATIC_MXFP8_FA3_Q256").ok().as_deref() {
                            Some("1" | "true" | "on") => true,
                            Some("0" | "false" | "off") => false,
                            _ => false,
                        };
                        aa.kv_cache = shadow_ptr;
                        if use_mxfp8_fa3_q256 {
                            let toks_per_cta_256 = (256 / group).max(1);
                            let gx = (m as u32).div_ceil(toks_per_cta_256 as u32);
                            self.kernels.launch(
                                "gl_attn_prefill_mxfp8_q256_sm120",
                                &LaunchConfig::new([gx, nkv as u32, 1], [512, 1, 1], &self.stream),
                                &mut aa,
                            )?;
                        } else if self.kernels.is_compact_blackwell()
                            && !lw.is_swa
                            && known_pos0 + m > 114_688
                            && m <= self.scratch.part_rows_cap
                            && env_flag("LUNATIC_MXFP8_FA3_SLAB")
                            && !env_flag("LUNATIC_NO_MXFP8_FA3_SLAB")
                        {
                            let gx = (m as u32).div_ceil(toks_per_cta as u32);
                            let n_slabs = (known_pos0 + m).div_ceil(65_536);
                            for kh in 0..nkv {
                                for slab_idx in 0..n_slabs {
                                    let mut aa_slab = aa;
                                    aa_slab.part_o = self.scratch.d_part_o.ptr();
                                    aa_slab.part_ml = self.scratch.d_part_ml.ptr();
                                    aa_slab._pad = ((slab_idx as i32) << 8) | (kh as i32);
                                    self.kernels.launch(
                                        "gl_attn_prefill_mxfp8_slab_sm120",
                                        &LaunchConfig::new([gx, 1, 1], [256, 1, 1], &self.stream),
                                        &mut aa_slab,
                                    )?;
                                }
                            }
                        } else if self.kernels.is_compact_blackwell()
                            && !lw.is_swa
                            && m >= 256
                            && !env_flag("LUNATIC_NO_MXFP8_PER_QHEAD")
                        {
                            let mut aa_qh = aa;
                            aa_qh._pad = 1;
                            let gx = (m as u32).div_ceil(128);
                            self.kernels.launch(
                                "gl_attn_prefill_mxfp8_sm120",
                                &LaunchConfig::new([gx, nh as u32, 1], [256, 1, 1], &self.stream),
                                &mut aa_qh,
                            )?;
                        } else {
                            let gx = (m as u32).div_ceil(toks_per_cta as u32);
                            self.kernels.launch(
                                "gl_attn_prefill_mxfp8_sm120",
                                &LaunchConfig::new([gx, nkv as u32, 1], [256, 1, 1], &self.stream),
                                &mut aa,
                            )?;
                        }
                    } else if use_split_k_path {
                        if wide_q256 {
                            let wide_toks = (256 / group).max(1);
                            let gx = (m as u32).div_ceil(wide_toks as u32);
                            self.kernels.launch(
                                "gl_attn_gqa16_tc_part_m16",
                                &pdl_cfg([gx, nkv as u32, split_k as u32], [512, 1, 1], &self.stream, use_pdl),
                                &mut aa,
                            )?;
                        } else {
                            let gx = (m as u32).div_ceil(toks_per_cta as u32);
                            self.kernels.launch(
                                "gl_attn_gqa16_tc_part",
                                &pdl_cfg([gx, nkv as u32, split_k as u32], [256, 1, 1], &self.stream, use_pdl),
                                &mut aa,
                            )?;
                        }
                        self.kernels.launch(
                            "gl_attn_reduce_gate_q8",
                            &pdl_cfg([nh as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl),
                            &mut aa,
                        )?;
                    } else if !lw.is_swa
                        && !layer_kv_q8
                        && self.kernels.sm.cc_num() >= 120
                        && m >= 64
                        && known_pos0 + m >= 2048
                        && env_flag("LUNATIC_FA2_Q256")
                        && !env_flag("LUNATIC_NO_FA2_Q256")
                    {
                        let toks_per_cta_256 = (256 / group).max(1);
                        let gx = (m as u32).div_ceil(toks_per_cta_256 as u32);
                        self.kernels.launch(
                            "gl_attn_prefill_tc_q256",
                            &LaunchConfig::new([gx, nkv as u32, 1], [512, 1, 1], &self.stream),
                            &mut aa,
                        )?;
                    } else {
                        let gx = (m as u32).div_ceil(toks_per_cta as u32);
                        let pf_kname = if layer_kv_q8 || (known_pos0 == 0 && m < 256) {
                            "gl_attn_prefill_q8_tc"
                        } else {
                            "gl_attn_prefill_tc"
                        };
                        self.kernels.launch(
                            pf_kname,
                            &LaunchConfig::new([gx, nkv as u32, 1], [256, 1, 1], &self.stream),
                            &mut aa,
                        )?;
                    }
                }
            }

            // 3. Attention output projection (`Sm121a` `m >= 128` warp-coalesced quant + `W4A4 -> BF16`, else W4A16 / MXFP8 / W4A8)
            if w4a4_attn_prefill {
                if two_term_wo {
                    let ok = lw.w_o.launch_nvfp4_w4a4_2term_bf16_out(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_attn_bf16.ptr(),
                        sub_proj_ptr,
                        m,
                        splitk_scratch,
                    )?;
                    ensure!(ok, "launch_nvfp4_w4a4_2term_bf16_out failed on w_o");
                } else if w4a16_wo_verify {
                    lw.w_o.launch_prequant_w4a4(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_attn_bf16.ptr(),
                        0,
                        0,
                        sub_proj_ptr,
                        m,
                        0,
                        0.0,
                        0,
                        false,
                        splitk_scratch,
                    )?;
                } else {
                    let (wo_fp4_ptr, wo_sf_ptr) = lw
                        .w_o
                        .nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch)
                        .unwrap();
                    let n_b64_q = q_dim / 64;
                    let q_threads_q = if n_b64_q <= 64 {
                        64u32
                    } else if n_b64_q <= 128 {
                        128u32
                    } else {
                        256u32
                    };
                    let mut qa_wo = crate::params::QscQuantXArgs {
                        x_bf16: self.scratch.d_attn_bf16.ptr(),
                        x_q8: wo_fp4_ptr,
                        x_ds: wo_sf_ptr,
                        rows: m as i32,
                        cols: q_dim as i32,
                    };
                    unsafe {
                        self.kernels.launch(
                            "qsc_quant_x_nvfp4_sm120",
                            &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads_q, 1, 1], &self.stream, use_pdl),
                            &mut qa_wo,
                        )?;
                    }
                    lw.w_o.launch_prequant_nvfp4_bf16_out(
                        &self.kernels,
                        &self.stream,
                        sub_proj_ptr,
                        m,
                        splitk_scratch,
                    )?;
                }
            } else {
                lw.w_o.launch_prequant_w4a4(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_attn_bf16.ptr(),
                    attn_q8_ptr,
                    attn_ds_ptr,
                    sub_proj_ptr,
                    m,
                    sub_proj_mode,
                    0.0,
                    0,
                    false,
                    splitk_scratch,
                )?;
            }
            self.tp_allreduce_sub((2 * il) as i32, m)?;

            // 4. Fused post_attention_norm + residual + ffn_norm -> direct NVFP4 (`sm_120a` W4A4) or xn_bf16 + Q8_1_16
            let prequant_gu = match &lw.w_ffn_gu {
                DevGlimmerFfnGu::Fused(w) if !need_q8 => {
                    w.nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch)
                }
                _ => None,
            };
            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_gu {
                // `tp_allreduce_sub` always reduces BF16 partials into F32 `d_sub_out`, so `bf16_in` only holds for TP=1.
                let post_attn_flags = (if w4a4_attn_prefill && !has_tp { 2 } else { 0 })
                    | (if bf16_h { GL_ELEM_FLAG_BF16_H } else { 0 });
                let mut post_attn_fp4 = GlimmerElemArgs {
                    tokens: 0,
                    embed_w: 0,
                    h: self.scratch.d_h.ptr(),
                    sub_in: self.scratch.d_sub_out.ptr(),
                    post_norm_w: lw.post_attn_norm.ptr(),
                    pre_norm_w: lw.ffn_norm.ptr(),
                    taps_bf16: 0,
                    out_bf16: 0,
                    out_q8: x_fp4_ptr,
                    out_ds: x_sf_ptr,
                    m: m as i32,
                    dim: h as i32,
                    tap_or_flags: if post_attn_flags != 0 { post_attn_flags } else { -1 },
                    n_taps,
                    post_eps: self.cfg.post_norm_eps,
                    pre_eps: self.cfg.rms_eps,
                };
                unsafe {
                    self.kernels.launch(
                        "gl_postnorm_res_prenorm_nvfp4_sm120",
                        &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads_h, 1, 1], &self.stream, use_pdl),
                        &mut post_attn_fp4,
                    )?;
                }
            } else {
                let mut post_attn = GlimmerElemArgs {
                    tokens: 0,
                    embed_w: 0,
                    h: self.scratch.d_h.ptr(),
                    sub_in: self.scratch.d_sub_out.ptr(),
                    post_norm_w: lw.post_attn_norm.ptr(),
                    pre_norm_w: lw.ffn_norm.ptr(),
                    taps_bf16: 0,
                    out_bf16: self.scratch.d_xn_bf16.ptr(),
                    out_q8: xn_q8_ptr,
                    out_ds: xn_ds_ptr,
                    m: m as i32,
                    dim: h as i32,
                    tap_or_flags: -1,
                    n_taps,
                    post_eps: self.cfg.post_norm_eps,
                    pre_eps: self.cfg.rms_eps,
                };
                unsafe {
                    self.kernels.launch(
                        "gl_postnorm_res_tap_prenorm_q8",
                        &pdl_cfg([m as u32, 1, 1], [norm_threads, 1, 1], &self.stream, use_pdl),
                        &mut post_attn,
                    )?;
                }
            }

            // 5. FFN Gate + Up projections (QAT-trained for Blackwell `sm_120a` W4A4 NVFP4: allow_w4a4_sm120 = true!)
            let prequant_down = if !need_q8 {
                lw.w_ffn_down.nvfp4_w4a4_prequant_layout(&self.kernels, m, splitk_scratch)
            } else {
                None
            };
            let bf16_ffn_gu = matches!(&lw.w_ffn_gu, DevGlimmerFfnGu::Fused(w) if w.nvfp4_rep_sm120)
                && prequant_down.is_some()
                && self.kernels.sm.has_nvfp4_hw()
                && (m >= 128 || m <= 32)
                && !env_flag("LUNATIC_NO_BF16_FFN_GU");
            let fused_gu_swiglu = bf16_ffn_gu
                && matches!(&lw.w_ffn_gu, DevGlimmerFfnGu::Fused(w)
                    if w.can_fused_gu_swiglu_bf16_sm121a(&self.kernels, m, n_ff, splitk_scratch));
            let gu_nvfp4_scale = lw.ffn_down_input_scale.filter(|&s| {
                s > 0.0
                    && fused_gu_swiglu
                    && m == 256
                    && (n_ff & 63) == 0
                    && !env_flag("LUNATIC_NO_FUSED_SWIGLU_NVFP4")
                    && lw.w_ffn_down.nvfp4_w4a4_prequant_layout(
                        &self.kernels,
                        m,
                        Some((self.scratch.d_ffn_gu.ptr(), self.scratch.d_ffn_gu.len())),
                    ).is_some()
            });
            let fused_gu_nvfp4 = gu_nvfp4_scale.is_some();
            let gu_softcap = gu_nvfp4_scale.unwrap_or(0.0);
            let gu_mode = if fused_gu_nvfp4 {
                7
            } else if fused_gu_swiglu {
                3
            } else if bf16_ffn_gu && m >= 128 {
                0
            } else {
                1
            };
            let gu_x_bf16 = if prequant_gu.is_some() { u64::MAX } else { self.scratch.d_xn_bf16.ptr() };
            let fused_gu = match &lw.w_ffn_gu {
                DevGlimmerFfnGu::Fused(w) => {
                    w.launch_prequant_w4a4(
                        &self.kernels,
                        &self.stream,
                        gu_x_bf16,
                        xn_q8_ptr,
                        xn_ds_ptr,
                        self.scratch.d_ffn_gu.ptr(),
                        m,
                        gu_mode,
                        gu_softcap,
                        0,
                        true,
                        splitk_scratch,
                    )?;
                    true
                }
                DevGlimmerFfnGu::Split { w_gate, w_up } => {
                    w_gate.launch_prequant_w4a4(
                        &self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(),
                        xn_q8_ptr, xn_ds_ptr,
                        self.scratch.d_ffn_gu.ptr(), m, 1, 0.0, 0, true, splitk_scratch,
                    )?;
                    w_up.launch_prequant_w4a4(
                        &self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(),
                        xn_q8_ptr, xn_ds_ptr,
                        self.scratch.d_ffn_up.ptr(), m, 1, 0.0, 0, true, splitk_scratch,
                    )?;
                    false
                }
            };

            if let Some((x_fp4_ptr, x_sf_ptr)) = prequant_down {
                let m_pad8 = (m + 7) & !7;
                let n_b64_ff = n_ff / 64;
                let q_threads = if n_b64_ff <= 128 {
                    128u32
                } else if n_b64_ff <= 256 {
                    256u32
                } else {
                    320u32
                };
                if fused_gu_nvfp4 {
                    // `w_ffn_gu` (`mode = 7`) already quantized `SwiGLU` directly into `d_ffn_gu` (`x_fp4 + x_sf + x_outer`)!
                } else if fused_gu_swiglu {
                    let mut qa = crate::params::QscQuantXArgs {
                        x_bf16: self.scratch.d_ffn_gu.ptr(),
                        x_q8: x_fp4_ptr,
                        x_ds: x_sf_ptr,
                        rows: m as i32,
                        cols: n_ff as i32,
                    };
                    unsafe {
                        self.kernels.launch(
                            "qsc_quant_x_nvfp4_sm120",
                            &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &self.stream, use_pdl),
                            &mut qa,
                        )?;
                    }
                } else {
                    let sw_flags = i32::from(fused_gu)
                        | if bf16_ffn_gu && m >= 128 { 2 } else { 0 };
                    let mut sw_fp4 = GlimmerElemArgs {
                        tokens: 0,
                        embed_w: 0,
                        h: 0,
                        sub_in: self.scratch.d_ffn_gu.ptr(),
                        post_norm_w: if fused_gu { 0 } else { self.scratch.d_ffn_up.ptr() },
                        pre_norm_w: 0,
                        taps_bf16: 0,
                        out_bf16: 0,
                        out_q8: x_fp4_ptr,
                        out_ds: x_sf_ptr,
                        m: m as i32,
                        dim: n_ff as i32,
                        tap_or_flags: sw_flags,
                        n_taps: 0,
                        post_eps: 0.0,
                        pre_eps: 0.0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "gl_swiglu_quant_nvfp4_sm120",
                            &pdl_cfg([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &self.stream, use_pdl),
                            &mut sw_fp4,
                        )?;
                    }
                }
            } else {
                let mut sw = GlimmerElemArgs {
                    tokens: 0,
                    embed_w: 0,
                    h: 0,
                    sub_in: self.scratch.d_ffn_gu.ptr(),
                    post_norm_w: if fused_gu { 0 } else { self.scratch.d_ffn_up.ptr() },
                    pre_norm_w: 0,
                    taps_bf16: 0,
                    out_bf16: self.scratch.d_ffn_bf16.ptr(),
                    out_q8: ffn_q8_ptr,
                    out_ds: ffn_ds_ptr,
                    m: m as i32,
                    dim: n_ff as i32,
                    tap_or_flags: i32::from(fused_gu),
                    n_taps: 0,
                    post_eps: 0.0,
                    pre_eps: 0.0,
                };
                let sw_gx = if !need_q8 && (n_ff & 3) == 0 && n_ff > 256 {
                    (n_ff as u32).div_ceil(1024)
                } else {
                    (n_ff as u32).div_ceil(256)
                };
                unsafe {
                    self.kernels.launch(
                        "gl_swiglu_q8",
                        &pdl_cfg([sw_gx, m as u32, 1], [256, 1, 1], &self.stream, use_pdl),
                        &mut sw,
                    )?;
                }
            }

            // 6. FFN Down projection (QAT-trained for Blackwell `sm_120a` W4A4 NVFP4: allow_w4a4_sm120 = true!)
            let down_scratch = if fused_gu_nvfp4 {
                Some((self.scratch.d_ffn_gu.ptr(), self.scratch.d_ffn_gu.len()))
            } else {
                splitk_scratch
            };
            let is_last_layer = il + 1 == n_layer;
            let bf16_ffn_down = w4a4_attn_prefill && !(is_last_layer && final_need_q8);
            if bf16_ffn_down {
                lw.w_ffn_down.launch_prequant_nvfp4_bf16_out(
                    &self.kernels,
                    &self.stream,
                    sub_proj_ptr,
                    m,
                    down_scratch,
                )?;
            } else {
                let down_x_bf16 = if prequant_down.is_some() { u64::MAX } else { self.scratch.d_ffn_bf16.ptr() };
                lw.w_ffn_down.launch_prequant_w4a4(
                    &self.kernels,
                    &self.stream,
                    down_x_bf16,
                    ffn_q8_ptr,
                    ffn_ds_ptr,
                    sub_proj_ptr,
                    m,
                    sub_proj_mode,
                    0.0,
                    0,
                    true,
                    down_scratch,
                )?;
            }
            self.tp_allreduce_sub((2 * il + 1) as i32, m)?;

            // 7. Fused post_ffw_norm + residual + optional DFlash-2 tap + next pre-norm (blk.{l+1}.attn_norm or output_norm)
            let next_pre = if !is_last_layer {
                self.weights.layers[il + 1].attn_norm.ptr()
            } else {
                self.weights.out_norm.ptr()
            };
            if bf16_ffn_down {
                let sub_in_bf16_flag = if !has_tp { GL_TAP_POSTNORM_BF16_IN } else { 0 };
                let next_2term_qkvg = !is_last_layer
                    && two_term_qkvg
                    && (!glob_only_2term || !self.weights.layers[il + 1].is_swa);
                if next_2term_qkvg && fused_post_2term_qkvg {
                    let (x_fp4_2t, x_sf_2t) = two_term_qkvg_layout.unwrap();
                    let m_pad4 = ((m + 3) & !3) as u32;
                    let mut post_2t = GlimmerElemArgs {
                        tokens: 0,
                        embed_w: 0,
                        h: self.scratch.d_h.ptr(),
                        sub_in: self.scratch.d_sub_out.ptr(),
                        post_norm_w: lw.post_ffn_norm.ptr(),
                        pre_norm_w: next_pre,
                        taps_bf16: if record_taps { self.scratch.d_taps_bf16.ptr() } else { 0 },
                        out_bf16: 0,
                        out_q8: x_fp4_2t,
                        out_ds: x_sf_2t,
                        m: m as i32,
                        dim: h as i32,
                        tap_or_flags: (lw.tap_slot & 0xFFFF)
                            | sub_in_bf16_flag
                            | if bf16_h { GL_ELEM_FLAG_BF16_H } else { 0 },
                        n_taps,
                        post_eps: self.cfg.post_norm_eps,
                        pre_eps: self.cfg.rms_eps,
                    };
                    unsafe {
                        self.kernels.launch(
                            "gl_postnorm_res_tap_prenorm_nvfp4_2term_sm120",
                            &pdl_cfg([m_pad4, 1, 1], [q_threads_h, 1, 1], &self.stream, use_pdl),
                            &mut post_2t,
                        )?;
                    }
                } else {
                    let (x_fp4_h_ptr, x_sf_h_ptr) = w4a4_qkvg_prequant.unwrap();
                    let (next_fp4, next_sf, final_bf16, grid_m) = if !is_last_layer && !need_bf16_xn {
                        (x_fp4_h_ptr, x_sf_h_ptr, 0u64, m_pad8 as u32)
                    } else if !is_last_layer {
                        (0u64, 0u64, self.scratch.d_xn_bf16.ptr(), m as u32)
                    } else {
                        let out_bf = if head != GlimmerHeadMode::None {
                            self.scratch.d_xn_bf16.ptr()
                        } else {
                            0
                        };
                        (0u64, 0u64, out_bf, m as u32)
                    };
                    let mut post_ffn_fp4 = GlimmerElemArgs {
                        tokens: 0,
                        embed_w: 0,
                        h: self.scratch.d_h.ptr(),
                        sub_in: self.scratch.d_sub_out.ptr(),
                        post_norm_w: lw.post_ffn_norm.ptr(),
                        pre_norm_w: next_pre,
                        taps_bf16: if record_taps { self.scratch.d_taps_bf16.ptr() } else { 0 },
                        out_bf16: final_bf16,
                        out_q8: next_fp4,
                        out_ds: next_sf,
                        m: m as i32,
                        dim: h as i32,
                        tap_or_flags: (lw.tap_slot & 0xFFFF)
                            | sub_in_bf16_flag
                            | if bf16_h { GL_ELEM_FLAG_BF16_H } else { 0 },
                        n_taps,
                        post_eps: self.cfg.post_norm_eps,
                        pre_eps: self.cfg.rms_eps,
                    };
                    unsafe {
                        self.kernels.launch(
                            "gl_postnorm_res_tap_prenorm_nvfp4_sm120",
                            &pdl_cfg([grid_m, 1, 1], [q_threads_h, 1, 1], &self.stream, use_pdl),
                            &mut post_ffn_fp4,
                        )?;
                    }
                }
            } else {
                let (post_q8_ptr, post_ds_ptr) = if is_last_layer {
                    if final_need_q8 && head != GlimmerHeadMode::None {
                        (self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr())
                    } else {
                        (0, 0)
                    }
                } else {
                    (xn_q8_ptr, xn_ds_ptr)
                };
                let mut post_ffn = GlimmerElemArgs {
                    tokens: 0,
                    embed_w: 0,
                    h: self.scratch.d_h.ptr(),
                    sub_in: self.scratch.d_sub_out.ptr(),
                    post_norm_w: lw.post_ffn_norm.ptr(),
                    pre_norm_w: next_pre,
                    taps_bf16: if record_taps { self.scratch.d_taps_bf16.ptr() } else { 0 },
                    out_bf16: self.scratch.d_xn_bf16.ptr(),
                    out_q8: post_q8_ptr,
                    out_ds: post_ds_ptr,
                    m: m as i32,
                    dim: h as i32,
                    tap_or_flags: if bf16_h {
                        (lw.tap_slot & 0xFFFF) | GL_ELEM_FLAG_BF16_H
                    } else {
                        lw.tap_slot
                    },
                    n_taps,
                    post_eps: self.cfg.post_norm_eps,
                    pre_eps: self.cfg.rms_eps,
                };
                unsafe {
                    self.kernels.launch(
                        "gl_postnorm_res_tap_prenorm_q8",
                        &pdl_cfg([m as u32, 1, 1], [norm_threads, 1, 1], &self.stream, use_pdl),
                        &mut post_ffn,
                    )?;
                }
            }
        }

        if use_mxfp8_fa3 {
            self.mxfp8_glob_valid_pos.store(pack_end, Ordering::Relaxed);
            self.mxfp8_swa_valid_pos.store(pack_end, Ordering::Relaxed);
        }

        if head == GlimmerHeadMode::None {
            return Ok(());
        }

        let (head_m, row0) = match head {
            GlimmerHeadMode::None => unreachable!(),
            GlimmerHeadMode::LastArgmax | GlimmerHeadMode::LastLogits => (1usize, m - 1),
            GlimmerHeadMode::VerifyArgmaxAll
            | GlimmerHeadMode::VerifyLogitsAll
            | GlimmerHeadMode::AllLogitsScaled => (m, 0usize),
        };
        let bf_off = (row0 * h * 2) as u64;
        let q8_off = (row0 * h) as u64;
        let ds_off = (row0 * (h / 16) * 8) as u64;

        let is_argmax_head = matches!(head, GlimmerHeadMode::LastArgmax | GlimmerHeadMode::VerifyArgmaxAll);
        if is_argmax_head {
            self.lm_head_argmax_fused.store(false, Ordering::Relaxed);
        }

        // Fused two-stage greedy `NVFP4` `w_output` argmax (`0` `[M, vocab]` F32 `d_logits` write/read,
        // single L2-Group-M swizzled launch up to `M = 512`).
        if self.tp.is_none()
            && is_argmax_head
            && (1..=self.scratch.head_rows_cap).contains(&head_m)
            && self.weights.w_output.nvfp4_rep_sm120
            && self.cfg.logit_scale > 0.0
            && self.cfg.final_logit_softcapping >= 0.0
            && !env_flag("LUNATIC_NO_FUSED_NVFP4_ARGMAX")
        {
            let chunk_cap = 512usize;
            let first_take = head_m.min(chunk_cap);
            let used_2term_head = if head_m == first_take {
                self.weights.w_output.launch_nvfp4_w4a4_2term_greedy_argmax(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_xn_bf16.ptr() + bf_off,
                    first_take,
                    self.scratch.d_arg_vals.ptr(),
                    self.scratch.d_next_ids.ptr(),
                    0,
                    splitk_scratch,
                )?
            } else {
                false
            };
            if used_2term_head {
                self.lm_head_argmax_fused.store(true, Ordering::Relaxed);
                return Ok(());
            }
            if self.weights.w_output.launch_nvfp4_w4a16_greedy_argmax(
                &self.kernels,
                &self.stream,
                self.scratch.d_xn_bf16.ptr() + bf_off,
                first_take,
                self.scratch.d_arg_vals.ptr(),
                self.scratch.d_arg_idxs.ptr(),
                self.scratch.d_next_ids.ptr(),
            )? {
                let mut done = first_take;
                while done < head_m {
                    let take = (head_m - done).min(chunk_cap);
                    let ok = self.weights.w_output.launch_nvfp4_w4a16_greedy_argmax(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_xn_bf16.ptr() + bf_off + (done * h * 2) as u64,
                        take,
                        self.scratch.d_arg_vals.ptr(),
                        self.scratch.d_arg_idxs.ptr(),
                        self.scratch.d_next_ids.ptr() + (done * 4) as u64,
                    )?;
                    ensure!(
                        ok,
                        "chunked launch_nvfp4_w4a16_greedy_argmax returned false at offset {done}/{head_m}"
                    );
                    done += take;
                }
                self.lm_head_argmax_fused.store(true, Ordering::Relaxed);
                return Ok(());
            }
        }

        // Fast 4-bit `Q6KP` / `Q8P` screened greedy argmax (`M = 1..head_rows_cap`, chunked `<= 16` rows per call).
        // `softcap * tanh(z * logit_scale / softcap)` is strictly monotonically increasing for `logit_scale > 0`.
        if self.tp.is_none()
            && matches!(head, GlimmerHeadMode::LastArgmax | GlimmerHeadMode::VerifyArgmaxAll)
            && (1..=self.scratch.head_rows_cap).contains(&head_m)
            && (self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p())
            && self.cfg.logit_scale > 0.0
            && self.cfg.final_logit_softcapping >= 0.0
        {
            let is_q6kp = self.weights.w_output.is_q6kp();
            let base_q8 = self.scratch.d_xn_q8.ptr() + q8_off;
            let base_ds = self.scratch.d_xn_ds.ptr() + ds_off;
            let base_ids = self.scratch.d_next_ids.ptr();
            let mut done = 0usize;
            while done < head_m {
                let take = (head_m - done).min(16);
                let chunk_q8 = base_q8 + (done * h) as u64;
                let chunk_ds = base_ds + (done * (h / 16) * 8) as u64;
                let chunk_ids = base_ids + (done * 4) as u64;
                if is_q6kp {
                    self.weights.w_output.launch_q6kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        chunk_q8,
                        chunk_ds,
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        0,
                        chunk_ids,
                        take,
                        0,
                    )?;
                } else {
                    self.weights.w_output.launch_q8p_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        chunk_q8,
                        chunk_ds,
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        0,
                        chunk_ids,
                        take,
                        0,
                    )?;
                }
                done += take;
            }
            return Ok(());
        }

        let (v_off, v_local) = local.vocab_range(&self.cfg);
        let head_w = if self.weights.w_output.is_q6kp() {
            self.weights.df2_target_w_out()
        } else {
            &self.weights.w_output
        };
        // LM head is QAT-trained as W4A16 (`allow_w4a4_sm120 = false`)
        if head_w.is_q6kp() && head_m > 4 {
            let mut done = 0usize;
            while done < head_m {
                let take = (head_m - done).min(4);
                head_w.launch_prequant_w4a4(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_xn_bf16.ptr() + bf_off + (done * h * 2) as u64,
                    if final_need_q8 { self.scratch.d_xn_q8.ptr() + q8_off + (done * h) as u64 } else { 0 },
                    if final_need_q8 { self.scratch.d_xn_ds.ptr() + ds_off + (done * (h / 16) * 8) as u64 } else { 0 },
                    self.scratch.d_logits.ptr() + (done * v_local * 4) as u64,
                    take,
                    1,
                    0.0,
                    0,
                    false,
                    splitk_scratch,
                )?;
                done += take;
            }
        } else {
            head_w.launch_prequant_w4a4(
                &self.kernels,
                &self.stream,
                self.scratch.d_xn_bf16.ptr() + bf_off,
                if final_need_q8 { self.scratch.d_xn_q8.ptr() + q8_off } else { 0 },
                if final_need_q8 { self.scratch.d_xn_ds.ptr() + ds_off } else { 0 },
                self.scratch.d_logits.ptr(),
                head_m,
                1,
                0.0,
                0,
                false,
                splitk_scratch,
            )?;
        }

        if head == GlimmerHeadMode::AllLogitsScaled {
            let total_elems = head_m * v_local;
            let gx = (total_elems as u32).div_ceil(1024).max(1);
            let mut ha = GlimmerHeadArgs {
                logits: self.scratch.d_logits.ptr(),
                part_vals: 0,
                part_idxs: 0,
                out_ids: 0,
                m: head_m as i32,
                vocab: v_local as i32,
                num_parts: 0,
                apply_in_place: 2,
                logit_scale: self.cfg.logit_scale,
                softcap: self.cfg.final_logit_softcapping,
            };
            unsafe {
                self.kernels.launch(
                    "gl_logit_softcap_argmax",
                    &pdl_cfg([gx, 1, 1], [256, 1, 1], &self.stream, false),
                    &mut ha,
                )?;
            }
            return Ok(());
        }

        let full_vocab = self.cfg.vocab_size as usize;
        let apply_in_place = i32::from(matches!(head, GlimmerHeadMode::LastLogits | GlimmerHeadMode::VerifyLogitsAll));
        let mut ha = GlimmerHeadArgs {
            logits: self.scratch.d_logits.ptr(),
            part_vals: self.scratch.d_arg_vals.ptr(),
            part_idxs: self.scratch.d_arg_idxs.ptr(),
            out_ids: self.scratch.d_next_ids.ptr(),
            m: head_m as i32,
            vocab: v_local as i32,
            num_parts: GLIMMER_HEAD_PARTS as i32,
            apply_in_place,
            logit_scale: self.cfg.logit_scale,
            softcap: self.cfg.final_logit_softcapping,
        };
        unsafe {
            self.kernels.launch(
                "gl_logit_softcap_argmax",
                &pdl_cfg([GLIMMER_HEAD_PARTS as u32, head_m as u32, 1], [256, 1, 1], &self.stream, use_pdl),
                &mut ha,
            )?;
        }
        if let Some(tp) = &self.tp && local.can_shard_vocab(&self.cfg) {
            tp.ep.vocab_argmax_parts(
                &self.kernels,
                &self.stream,
                (2 * n_layer) as i32,
                self.scratch.d_arg_vals.ptr(),
                self.scratch.d_arg_idxs.ptr(),
                self.scratch.d_next_ids.ptr(),
                head_m,
                GLIMMER_HEAD_PARTS,
                v_local,
                v_off,
                full_vocab,
            )?;
        } else {
            unsafe {
                self.kernels.launch(
                    "gl_logit_argmax_stage2",
                    &pdl_cfg([1, head_m as u32, 1], [64, 1, 1], &self.stream, use_pdl),
                    &mut ha,
                )?;
            }
        }
        Ok(())
    }

    fn read_logits_rows(&self, rows: usize) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        self.sync_stream_checked()?;
        let local = self.local();
        let (v_off, v_local) = local.vocab_range(&self.cfg);
        let full_vocab = self.cfg.vocab_size as usize;
        let mut part = vec![0.0f32; rows * v_local];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut part))?;
        if let Some(tp) = &self.tp && local.can_shard_vocab(&self.cfg) {
            tp.vocab_gather.gather_rows(local.rank, v_off, v_local, full_vocab, rows, &part)
        } else {
            Ok(part)
        }
    }

    fn launch_m1_trunk(&mut self, pos: usize, want_logits: bool) -> Result<()> {
        let head = if want_logits {
            GlimmerHeadMode::LastLogits
        } else {
            GlimmerHeadMode::LastArgmax
        };
        let long = self.use_long_m1_graph(pos);
        if env_flag("INK_NO_GRAPH") {
            return self.launch_m1_body_at(pos, head);
        }
        match (want_logits, long) {
            (true, false) => {
                if let Some(exec) = &self.graph_m1_logits {
                    exec.launch(&self.stream)?;
                } else if !self.m1_logits_warmed {
                    self.launch_m1_body_at(pos, head)?;
                    self.m1_logits_warmed = true;
                } else {
                    self.graph_m1_logits =
                        try_capture_graph(&self.stream, || self.launch_m1_body_at(pos, head))?;
                    if let Some(exec) = &self.graph_m1_logits {
                        exec.launch(&self.stream)?;
                    } else {
                        self.launch_m1_body_at(pos, head)?;
                    }
                }
            }
            (true, true) => {
                if let Some(exec) = &self.graph_m1_logits_long {
                    exec.launch(&self.stream)?;
                } else if !self.m1_logits_long_warmed {
                    self.launch_m1_body_at(pos, head)?;
                    self.m1_logits_long_warmed = true;
                } else {
                    self.graph_m1_logits_long =
                        try_capture_graph(&self.stream, || self.launch_m1_body_at(pos, head))?;
                    if let Some(exec) = &self.graph_m1_logits_long {
                        exec.launch(&self.stream)?;
                    } else {
                        self.launch_m1_body_at(pos, head)?;
                    }
                }
            }
            (false, false) => {
                if let Some(exec) = &self.graph_m1_argmax {
                    exec.launch(&self.stream)?;
                } else if !self.m1_argmax_warmed {
                    self.launch_m1_body_at(pos, head)?;
                    self.m1_argmax_warmed = true;
                } else {
                    self.graph_m1_argmax =
                        try_capture_graph(&self.stream, || self.launch_m1_body_at(pos, head))?;
                    if let Some(exec) = &self.graph_m1_argmax {
                        exec.launch(&self.stream)?;
                    } else {
                        self.launch_m1_body_at(pos, head)?;
                    }
                }
            }
            (false, true) => {
                if let Some(exec) = &self.graph_m1_argmax_long {
                    exec.launch(&self.stream)?;
                } else if !self.m1_argmax_long_warmed {
                    self.launch_m1_body_at(pos, head)?;
                    self.m1_argmax_long_warmed = true;
                } else {
                    self.graph_m1_argmax_long =
                        try_capture_graph(&self.stream, || self.launch_m1_body_at(pos, head))?;
                    if let Some(exec) = &self.graph_m1_argmax_long {
                        exec.launch(&self.stream)?;
                    } else {
                        self.launch_m1_body_at(pos, head)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn advance_m1(&mut self, tok: u32, pos: usize, want_logits: bool) -> Result<u32> {
        ensure!(pos < self.ctx_cap, "GlimmerCuda context overflow: pos={pos} >= ctx_cap={}", self.ctx_cap);
        if let Some(r1) = &self.rank1 {
            r1.send(GlWorkerCmd::AdvanceM1 { tok, pos, want_logits })?;
        }
        self.ctx.bind()?;
        let t_i32 = tok as i32;
        let frame = [pos as u32, 1u32, 0u32, 0u32];
        self.scratch.d_tokens.write_async(0, &t_i32.to_le_bytes(), &self.stream)?;
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        self.note_glob_kv_dirtied(pos, 1);
        self.launch_m1_trunk(pos, want_logits)?;

        self.write_tok_hist_at(pos, &[tok], None);
        self.record_kv_written(pos, &[tok]);
        if let Some(ref mut df2) = self.dflash2 {
            df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), &[tok])?;
            df2.commit_taps(&self.kernels, &self.stream, self.scratch.d_taps_bf16.ptr(), 1, pos)?;
        }

        let mut id_bytes = [0u8; 4];
        self.sync_stream_checked()?;
        self.scratch.d_next_ids.read(0, &mut id_bytes)?;
        Ok(u32::from_le_bytes(id_bytes))
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        self.advance_m1(tok, pos, false)
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let best = self.advance_m1(tok, pos, true)?;
        let logits = self.read_logits_rows(1)?;
        Ok((best, logits))
    }

    fn enqueue_sample_logits_rows_gpu(
        &self,
        m: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<()> {
        ensure!(
            (1..=GLIMMER_MAX_BURST_M).contains(&m),
            "enqueue_sample_logits_rows_gpu m={m} out of 1..={GLIMMER_MAX_BURST_M}"
        );
        ensure!(self.tp.is_none(), "GlimmerCuda GPU row sampling requires TP=1");
        let row = [
            cfg.temp,
            cfg.top_p,
            cfg.min_p,
            crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k),
        ];
        let mut params = [[0.0f32; 4]; GLIMMER_MAX_BURST_M];
        let mut seeds = [0u64; GLIMMER_MAX_BURST_M];
        for j in 0..m {
            params[j] = row;
            seeds[j] = inkling_sample_seed(base_seed, start_out_idx + j);
        }
        self.scratch
            .d_sample_temps
            .write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream)?;
        self.scratch
            .d_sample_seeds
            .write_async(0, bytemuck::cast_slice(&seeds[..m]), &self.stream)?;
        let vocab = self.cfg.vocab_size as i32;
        let mut sa = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.d_sample_ids.ptr(),
            temp_ptr: self.scratch.d_sample_temps.ptr(),
            rng_ptr: self.scratch.d_sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: vocab,
            unpadded_vocab: vocab,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch(
                "ink2_sample_rows_f32",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut sa,
            )?;
        }
        Ok(())
    }

    /// Zero-sync depth-seeded GPU sampling over a single-slot preloaded tree (`d_frame` holds `mode=1|2` masks):
    /// each tree node `j` receives `inkling_sample_seed(base_seed, start_out_idx + depth(j))`, preserving
    /// exact seeded parity with non-speculative `step_sampled_gpu`.
    fn enqueue_sample_tree_logits_rows_gpu(
        &self,
        m: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<()> {
        ensure!(
            (1..=GLIMMER_MAX_BURST_M).contains(&m),
            "enqueue_sample_tree_logits_rows_gpu m={m} out of 1..={GLIMMER_MAX_BURST_M}"
        );
        ensure!(self.tp.is_none(), "GlimmerCuda GPU row sampling requires TP=1");
        let row = [
            cfg.temp,
            cfg.top_p,
            cfg.min_p,
            crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k),
        ];
        let mut params = [[0.0f32; 4]; GLIMMER_MAX_BURST_M];
        for p in &mut params[..m] {
            *p = row;
        }
        let mut depth_seeds = [0u64; 16];
        for (d, s) in depth_seeds.iter_mut().enumerate() {
            *s = inkling_sample_seed(base_seed, start_out_idx + d);
        }
        self.scratch
            .d_sample_temps
            .write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream)?;
        self.scratch
            .d_tree_depth_seeds
            .write_async(0, bytemuck::cast_slice(&depth_seeds), &self.stream)?;
        let mut fill_args = GlimmerDf2Args {
            p0: self.scratch.d_frame.ptr(),
            p1: self.scratch.d_tree_depth_seeds.ptr(),
            p2: self.scratch.d_sample_seeds.ptr(),
            i0: m as i32,
            i1: 0,
            ..Default::default()
        };
        let vocab = self.cfg.vocab_size as i32;
        let mut sa = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.d_sample_ids.ptr(),
            temp_ptr: self.scratch.d_sample_temps.ptr(),
            rng_ptr: self.scratch.d_sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: vocab,
            unpadded_vocab: vocab,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch(
                "gl_fill_tree_sample_seeds",
                &LaunchConfig::new([1, 1, 1], [64, 1, 1], &self.stream),
                &mut fill_args,
            )?;
            self.kernels.launch(
                "ink2_sample_rows_f32",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut sa,
            )?;
        }
        Ok(())
    }

    fn read_sampled_ids_gpu(&self, m: usize) -> Result<Vec<u32>> {
        self.stream.synchronize()?;
        let mut out_i32 = [0i32; GLIMMER_MAX_BURST_M];
        self.scratch
            .d_sample_ids
            .read(0, bytemuck::cast_slice_mut(&mut out_i32[..m]))?;
        Ok(out_i32[..m].iter().map(|&v| v as u32).collect())
    }

    fn step_sampled_gpu(
        &mut self,
        tok: u32,
        pos: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        out_idx: usize,
    ) -> Result<u32> {
        ensure!(
            pos < self.ctx_cap,
            "GlimmerCuda context overflow: pos={pos} >= ctx_cap={}",
            self.ctx_cap
        );
        ensure!(self.tp.is_none(), "step_sampled_gpu requires TP=1");
        self.ctx.bind()?;
        let t_i32 = tok as i32;
        let frame = [pos as u32, 1u32, 0u32, 0u32];
        self.scratch.d_tokens.write_async(0, &t_i32.to_le_bytes(), &self.stream)?;
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        self.note_glob_kv_dirtied(pos, 1);
        self.launch_m1_trunk(pos, true)?;

        self.enqueue_sample_logits_rows_gpu(1, cfg, base_seed, out_idx)?;

        self.write_tok_hist_at(pos, &[tok], None);
        self.record_kv_written(pos, &[tok]);
        if let Some(ref mut df2) = self.dflash2 {
            df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), &[tok])?;
            df2.commit_taps(&self.kernels, &self.stream, self.scratch.d_taps_bf16.ptr(), 1, pos)?;
        }

        Ok(self.read_sampled_ids_gpu(1)?[0])
    }

    fn launch_or_capture_verify_logits(&mut self, m: usize, pos0: usize) -> Result<()> {
        let use_graph = !env_flag("INK_NO_GRAPH") && matches!(m, 16 | 32 | 64);
        if use_graph && m == 64 {
            if let Some(exec) = &self.graph_verify64_logits {
                exec.launch(&self.stream)?;
            } else if !self.verify64_logits_warmed {
                self.launch_trunk_body(64, GlimmerHeadMode::AllLogitsScaled)?;
                self.verify64_logits_warmed = true;
            } else {
                self.graph_verify64_logits = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body(64, GlimmerHeadMode::AllLogitsScaled)
                })?;
                if let Some(exec) = &self.graph_verify64_logits {
                    exec.launch(&self.stream)?;
                } else {
                    self.launch_trunk_body(64, GlimmerHeadMode::AllLogitsScaled)?;
                }
            }
        } else if use_graph && m == 32 {
            if let Some(exec) = &self.graph_verify32_logits {
                exec.launch(&self.stream)?;
            } else if !self.verify32_logits_warmed {
                self.launch_trunk_body(32, GlimmerHeadMode::AllLogitsScaled)?;
                self.verify32_logits_warmed = true;
            } else {
                self.graph_verify32_logits = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body(32, GlimmerHeadMode::AllLogitsScaled)
                })?;
                if let Some(exec) = &self.graph_verify32_logits {
                    exec.launch(&self.stream)?;
                } else {
                    self.launch_trunk_body(32, GlimmerHeadMode::AllLogitsScaled)?;
                }
            }
        } else if use_graph && m == 16 {
            if let Some(exec) = &self.graph_verify16_logits {
                exec.launch(&self.stream)?;
            } else if !self.verify16_logits_warmed {
                self.launch_trunk_body(16, GlimmerHeadMode::AllLogitsScaled)?;
                self.verify16_logits_warmed = true;
            } else {
                self.graph_verify16_logits = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body(16, GlimmerHeadMode::AllLogitsScaled)
                })?;
                if let Some(exec) = &self.graph_verify16_logits {
                    exec.launch(&self.stream)?;
                } else {
                    self.launch_trunk_body(16, GlimmerHeadMode::AllLogitsScaled)?;
                }
            }
        } else {
            self.launch_trunk_body_ex(m, GlimmerHeadMode::AllLogitsScaled, self.dflash2.is_some(), 0, 0, pos0)?;
        }
        Ok(())
    }

    fn enqueue_verify_logits_scaled_tp1(&mut self, m: usize, pos0: usize) -> Result<()> {
        self.note_glob_kv_dirtied(pos0, m);
        self.write_verify_frame(m, pos0, None)?;
        self.launch_or_capture_verify_logits(m, pos0)
    }

    fn enqueue_verify_tree_logits_scaled_tp1(&mut self, pos0: usize, tree_m: usize) -> Result<()> {
        ensure!(
            matches!(tree_m, 16 | 32 | 48 | 64),
            "enqueue_verify_tree_logits_scaled_tp1 expects 16, 32, 48, or 64, got {tree_m}"
        );
        self.note_glob_kv_dirtied(pos0, tree_m);
        self.launch_or_capture_verify_logits(tree_m, pos0)
    }

    pub fn verify_block_check_n(&mut self, toks: &[u32]) -> Result<Vec<u32>> {
        self.verify_batch_greedy(toks, 0)
    }

    pub fn verify_block_check(&mut self, blk16: &[u32; 16]) -> Result<Vec<u32>> {
        self.verify_block_check_n(blk16)
    }

    fn enqueue_verify_greedy(&mut self, m: usize, pos0: usize) -> Result<()> {
        self.enqueue_verify_graph(m, pos0, None)
    }

    fn enqueue_verify_tree_preloaded(&mut self, pos0: usize, tree_m: usize) -> Result<()> {
        ensure!(
            matches!(tree_m, 16 | 32 | 48 | 64),
            "enqueue_verify_tree_preloaded expects 16, 32, 48, or 64, got {tree_m}"
        );
        self.note_glob_kv_dirtied(pos0, tree_m);
        self.launch_or_capture_verify_argmax(tree_m, pos0)
    }

    fn launch_or_capture_verify_argmax(&mut self, m: usize, pos0: usize) -> Result<()> {
        let use_graph = !env_flag("INK_NO_GRAPH") && matches!(m, 8 | 16 | 32 | 64);
        if use_graph && m == 64 {
            if let Some(exec) = &self.graph_verify64 {
                exec.launch(&self.stream)?;
            } else if !self.verify64_warmed {
                self.launch_trunk_body(64, GlimmerHeadMode::VerifyArgmaxAll)?;
                self.verify64_warmed = true;
            } else {
                self.graph_verify64 = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body(64, GlimmerHeadMode::VerifyArgmaxAll)
                })?;
                if let Some(exec) = &self.graph_verify64 {
                    exec.launch(&self.stream)?;
                } else {
                    self.launch_trunk_body(64, GlimmerHeadMode::VerifyArgmaxAll)?;
                }
            }
        } else if use_graph && m == 32 {
            if let Some(exec) = &self.graph_verify32 {
                exec.launch(&self.stream)?;
            } else if !self.verify32_warmed {
                self.launch_trunk_body(32, GlimmerHeadMode::VerifyArgmaxAll)?;
                self.verify32_warmed = true;
            } else {
                self.graph_verify32 = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body(32, GlimmerHeadMode::VerifyArgmaxAll)
                })?;
                if let Some(exec) = &self.graph_verify32 {
                    exec.launch(&self.stream)?;
                } else {
                    self.launch_trunk_body(32, GlimmerHeadMode::VerifyArgmaxAll)?;
                }
            }
        } else if use_graph && m == 16 {
            if let Some(exec) = &self.graph_verify16 {
                exec.launch(&self.stream)?;
            } else if !self.verify16_warmed {
                self.launch_trunk_body(16, GlimmerHeadMode::VerifyArgmaxAll)?;
                self.verify16_warmed = true;
            } else {
                self.graph_verify16 = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body(16, GlimmerHeadMode::VerifyArgmaxAll)
                })?;
                if let Some(exec) = &self.graph_verify16 {
                    exec.launch(&self.stream)?;
                } else {
                    self.launch_trunk_body(16, GlimmerHeadMode::VerifyArgmaxAll)?;
                }
            }
        } else if use_graph && m == 8 {
            if let Some(exec) = &self.graph_verify8 {
                exec.launch(&self.stream)?;
            } else if !self.verify8_warmed {
                self.launch_trunk_body(8, GlimmerHeadMode::VerifyArgmaxAll)?;
                self.verify8_warmed = true;
            } else {
                self.graph_verify8 = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body(8, GlimmerHeadMode::VerifyArgmaxAll)
                })?;
                if let Some(exec) = &self.graph_verify8 {
                    exec.launch(&self.stream)?;
                } else {
                    self.launch_trunk_body(8, GlimmerHeadMode::VerifyArgmaxAll)?;
                }
            }
        } else {
            self.launch_trunk_body_ex(m, GlimmerHeadMode::VerifyArgmaxAll, self.dflash2.is_some(), 0, 0, pos0)?;
        }
        Ok(())
    }

    fn write_verify_frame(&self, m: usize, pos0: usize, tree_parents: Option<&[u32]>) -> Result<()> {
        if let Some(parents) = tree_parents {
            ensure!(m <= 64 && parents.len() >= m, "invalid tree verify width {m}");
            if m > 32 {
                let mut fr = [0u32; 4 + 2 * 64];
                fr[0] = pos0 as u32;
                fr[1] = m as u32;
                fr[2] = 2;
                fr[3] = 0;
                let mut masks64 = [0u64; 64];
                masks64[0] = 1u64;
                for i in 1..m {
                    let p = parents[i] as usize;
                    ensure!(p < i, "invalid Glimmer tree parent {p} for node {i}");
                    masks64[i] = masks64[p] | (1u64 << i);
                }
                for i in 0..m {
                    fr[4 + 2 * i] = masks64[i] as u32;
                    fr[4 + 2 * i + 1] = (masks64[i] >> 32) as u32;
                }
                self.scratch
                    .d_frame
                    .write_async(0, bytemuck::cast_slice(&fr[..4 + 2 * m]), &self.stream)?;
            } else {
                let mut fr = [0u32; 35];
                fr[0] = pos0 as u32;
                fr[1] = m as u32;
                fr[2] = 1;
                fr[3] = 1;
                for i in 1..m {
                    let p = parents[i] as usize;
                    ensure!(p < i, "invalid Glimmer tree parent {p} for node {i}");
                    fr[3 + i] = fr[3 + p] | (1u32 << i);
                }
                self.scratch
                    .d_frame
                    .write_async(0, bytemuck::cast_slice(&fr[..3 + m]), &self.stream)?;
            }
        } else {
            let frame = [pos0 as u32, m as u32, 0u32, 0u32];
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;
        }
        Ok(())
    }

    fn enqueue_verify_graph(&mut self, m: usize, pos0: usize, tree_parents: Option<&[u32]>) -> Result<()> {
        self.note_glob_kv_dirtied(pos0, m);
        self.write_verify_frame(m, pos0, tree_parents)?;
        self.launch_or_capture_verify_argmax(m, pos0)
    }

    pub fn verify_batch_greedy(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = toks.len();
        ensure!(
            (1..=GLIMMER_MAX_BURST_M).contains(&m),
            "verify_batch_greedy expects 1..={GLIMMER_MAX_BURST_M} tokens, got {m}"
        );
        ensure!(pos0 + m <= self.ctx_cap, "GlimmerCuda verify context overflow: {} > {}", pos0 + m, self.ctx_cap);
        if let Some(r1) = &self.rank1 {
            r1.send(GlWorkerCmd::VerifyBatchGreedy {
                toks: toks.to_vec(),
                pos0,
            })?;
        }
        self.ctx.bind()?;

        let mut t_i32 = [0i32; GLIMMER_MAX_BURST_M];
        for (i, &t) in toks.iter().enumerate() {
            t_i32[i] = t as i32;
        }
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&t_i32[..m]), &self.stream)?;
        self.enqueue_verify_greedy(m, pos0)?;

        self.write_tok_hist_at(pos0, toks, None);
        self.record_kv_written(pos0, toks);

        let mut out_ids = vec![0u32; m];
        self.sync_stream_checked()?;
        self.scratch.d_next_ids.read(0, bytemuck::cast_slice_mut(&mut out_ids))?;
        Ok(out_ids)
    }

    fn tree_decode_nodes(&self) -> usize {
        if self.dflash2.is_none()
            || !self.kernels.sm.has_imma_s8()
            || self.n_draft < 15
        {
            return 0;
        }
        let trunk_nvfp4_or_q8 = self
            .weights
            .layers
            .first()
            .is_some_and(|l| l.w_o.nvfp4_rep_sm120 || l.w_o.canonical == Canonical::Q8);
        let default_tree = if matches!(self.kernels.sm, Sm::Sm121a) && trunk_nvfp4_or_q8 && !self.glob_kv_q8 {
            32
        } else {
            16
        };
        match std::env::var("LUNATIC_GLIMMER_TREE").ok().as_deref().map(str::trim) {
            Some("0" | "false" | "off" | "no") => 0,
            Some("64") => 64,
            Some("48") => 48,
            Some("32") => 32,
            Some("16") => 16,
            Some("1" | "true" | "on" | "yes") | None => default_tree,
            Some(other) => match other.parse::<usize>() {
                Ok(0) => 0,
                Ok(n) if n >= 64 => 64,
                Ok(n) if n >= 48 => 48,
                Ok(n) if n > 16 => 32,
                Ok(_) => 16,
                Err(_) => default_tree,
            },
        }
    }

    fn verify_tree_greedy(&mut self, toks: &[u32], pos0: usize, parents: &[u32; 64]) -> Result<Vec<u32>> {
        let m = toks.len();
        ensure!(
            matches!(m, 16 | 32 | 48 | 64),
            "verify_tree_greedy expects 16, 32, 48, or 64 nodes, got {m}"
        );
        ensure!(pos0 + m <= self.ctx_cap, "GlimmerCuda tree verify context overflow: {} > {}", pos0 + m, self.ctx_cap);
        if let Some(r1) = &self.rank1 {
            r1.send(GlWorkerCmd::VerifyTree {
                toks: toks.to_vec(),
                pos0,
                parents: *parents,
            })?;
        }
        self.ctx.bind()?;
        let mut t_i32 = [0i32; 64];
        for (i, &t) in toks.iter().enumerate() {
            t_i32[i] = t as i32;
        }
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&t_i32[..m]), &self.stream)?;
        self.enqueue_verify_graph(m, pos0, Some(&parents[..m]))?;
        let mut out_ids = vec![0u32; m];
        self.sync_stream_checked()?;
        self.scratch.d_next_ids.read(0, bytemuck::cast_slice_mut(&mut out_ids))?;
        Ok(out_ids)
    }

    fn commit_hist_local(&mut self, cur_pos: usize, slice: &[u32]) {
        if self.tok_hist.len() > cur_pos {
            self.tok_hist.truncate(cur_pos);
            self.tok_mm_digests.truncate(cur_pos);
        }
        self.tok_hist.extend_from_slice(slice);
        self.tok_mm_digests.resize(self.tok_hist.len(), 0);
        self.record_kv_written(cur_pos, slice);
        if self.gpu_kv_tokens.len() > cur_pos + slice.len() {
            self.gpu_kv_tokens.truncate(cur_pos + slice.len());
            self.gpu_kv_mm_digests.truncate(cur_pos + slice.len());
        }
    }

    fn compact_tree_path(&self, pos: usize, path: &[usize], count: usize) -> Result<()> {
        ensure!(count <= 16 && path.len() >= count, "invalid tree path count {count}");
        self.clamp_mxfp8_shadow(pos);
        if let Some(r1) = &self.rank1 {
            let mut p16 = [0usize; 16];
            p16[..count].copy_from_slice(&path[..count]);
            r1.send(GlWorkerCmd::CompactTree { pos, path: p16, count })?;
        }
        if (0..count).all(|r| path[r] == r) {
            return Ok(());
        }
        let mut packed_lo = 0u64;
        let mut packed_hi = 0u64;
        for r in 0..count {
            ensure!(path[r] < 64, "invalid tree path physical slot {} >= 64", path[r]);
            packed_lo |= ((path[r] as u64) & 15u64) << (4 * r);
            packed_hi |= (((path[r] as u64) >> 4) & 15u64) << (4 * r);
        }
        let tap_stride_uint4 = (self.target_layers.len() * self.cfg.n_embd as usize) / 8;
        let nkv = self.local().nkv(&self.cfg) as u32;
        let n_layer = self.cfg.n_layer as u32;
        let mut args = crate::params::AsrOpArgs {
            b0: self.d_kv_swa.ptr(),
            b1: self.d_kv_glob.ptr(),
            b2: self.scratch.d_taps_bf16.ptr(),
            b3: packed_lo,
            b4: nkv as u64,
            b5: tap_stride_uint4 as u64,
            b6: packed_hi,
            a0: pos as u32,
            a1: count as u32,
            a2: self.cfg.n_swa_layers() as u32,
            a3: n_layer,
            a4: self.swa_ring_len as u32,
            a5: self.ctx_cap as u32,
            f0: if self.glob_kv_q8 { 1.0 } else { 0.0 },
            ..Default::default()
        };
        let tap_stripes = (tap_stride_uint4 as u32).div_ceil(32);
        let grid = n_layer * nkv + tap_stripes;
        unsafe {
            self.kernels.launch(
                "gl_commit_path",
                &LaunchConfig::new([grid, 1, 1], [512, 1, 1], &self.stream),
                &mut args,
            )?;
        }
        Ok(())
    }

    fn prefill_worker_rank1(&mut self, prompt: &[u32], want_last_logits: bool, df2_win: usize) -> Result<()> {
        let start_pos = self.tok_hist.len();
        self.ctx.bind()?;
        let tail_start = prompt.len().saturating_sub(df2_win);
        let ring_n = GLIMMER_PF_RING_SLOTS - 1;
        let mut ring_flight = 0usize;
        let mut cur = 0usize;
        let mut chunk_idx = 0usize;
        let mut t_i32: Vec<i32> = Vec::with_capacity(self.chunk);
        while cur < prompt.len() {
            let take = (prompt.len() - cur).min(self.chunk);
            let is_last = cur + take == prompt.len();
            let pos0 = start_pos + cur;
            let slice = &prompt[cur..cur + take];
            let need_taps = df2_win > 0 && (cur + take > tail_start);
            let slot = 1 + (chunk_idx % ring_n);
            let tok_off = slot * self.scratch.max_rows * 4;
            let frame_off = slot * GLIMMER_FRAME_SLOT_BYTES;
            t_i32.clear();
            t_i32.extend(slice.iter().map(|&x| x as i32));
            let frame = [pos0 as u32, take as u32, 0u32, 0u32];
            self.scratch.d_tokens.write_async(tok_off, bytemuck::cast_slice(&t_i32), &self.stream)?;
            self.scratch.d_frame.write_async(frame_off, bytemuck::cast_slice(&frame), &self.stream)?;
            let head = if !is_last {
                GlimmerHeadMode::None
            } else if want_last_logits {
                GlimmerHeadMode::LastLogits
            } else {
                GlimmerHeadMode::LastArgmax
            };
            self.note_glob_kv_dirtied(pos0, take);
            self.launch_trunk_body_ex(take, head, false, tok_off as u64, frame_off as u64, pos0)?;
            self.write_tok_hist_at(pos0, slice, None);
            self.record_kv_written(pos0, slice);
            cur += take;
            chunk_idx += 1;
            ring_flight += 1;
            if is_last {
                self.sync_stream_checked()?;
                if want_last_logits {
                    let _ = self.read_logits_rows(1)?;
                }
            } else if ring_flight >= ring_n || need_taps {
                self.sync_stream_checked()?;
                ring_flight = 0;
            }
        }
        Ok(())
    }

    fn prefill_inner(&mut self, prompt: &[u32], want_last_logits: bool) -> Result<u32> {
        let (pred, deferred) = self.prefill_inner_ex(prompt, want_last_logits, false)?;
        debug_assert!(deferred.is_none());
        Ok(pred)
    }

    fn finish_deferred_tail_df2(&mut self, tail_taps: Option<(u64, usize, usize)>, obs_toks: &[u32]) -> Result<()> {
        if let Some(ref mut df2) = self.dflash2 {
            if !obs_toks.is_empty() {
                df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), obs_toks)?;
            }
            if let Some((ptr, cnt, pos)) = tail_taps {
                df2.commit_taps(&self.kernels, &self.stream, ptr, cnt, pos)?;
            }
        }
        Ok(())
    }

    /// Chunked prefill with 7-slot ring buffering (zero mid-prefill host-GPU sync stalls across non-tap chunks),
    /// dead-tap elimination on `[0 .. prompt.len() - sliding_window)`, and optional deferral of the final chunk's
    /// DFlash-2 tap commit + shortlist observation until AFTER token 1 has streamed over SSE (`TTFT`!).
    fn prefill_inner_ex(
        &mut self,
        prompt: &[u32],
        want_last_logits: bool,
        defer_tail_df2: bool,
    ) -> Result<(u32, Option<(u64, usize, usize)>)> {
        if prompt.is_empty() {
            bail!("GlimmerCuda::prefill called with empty prompt");
        }
        let start_pos = self.tok_hist.len();
        ensure!(
            start_pos + prompt.len() <= self.ctx_cap,
            "prompt len {} + pos {} exceeds ctx_cap {}",
            prompt.len(),
            start_pos,
            self.ctx_cap
        );
        self.ctx.bind()?;

        let df2_win = self.dflash2.as_ref().map_or(0, |d| d.cfg.sliding_window);
        if let Some(r1) = &self.rank1 {
            r1.send(GlWorkerCmd::Prefill {
                prompt: prompt.to_vec(),
                want_last_logits,
                df2_win,
            })?;
        }
        let tail_start = prompt.len().saturating_sub(df2_win);
        let ring_n = GLIMMER_PF_RING_SLOTS - 1; // slots 1..=7 (slot 0 reserved for captured decode/verify graphs)
        let mut ring_flight = 0usize;
        let mut cur = 0usize;
        let mut chunk_idx = 0usize;
        let mut last_pred = 0u32;
        let mut deferred_tail: Option<(u64, usize, usize)> = None;
        let mut t_i32: Vec<i32> = Vec::with_capacity(self.chunk);

        while cur < prompt.len() {
            let take = (prompt.len() - cur).min(self.chunk);
            let is_last = cur + take == prompt.len();
            let pos0 = start_pos + cur;
            let slice = &prompt[cur..cur + take];
            let need_taps = df2_win > 0 && (cur + take > tail_start);

            let slot = 1 + (chunk_idx % ring_n);
            let tok_off = slot * self.scratch.max_rows * 4;
            let frame_off = slot * GLIMMER_FRAME_SLOT_BYTES;
            t_i32.clear();
            t_i32.extend(slice.iter().map(|&x| x as i32));
            let frame = [pos0 as u32, take as u32, 0u32, 0u32];
            self.scratch
                .d_tokens
                .write_async(tok_off, bytemuck::cast_slice(&t_i32), &self.stream)?;
            self.scratch
                .d_frame
                .write_async(frame_off, bytemuck::cast_slice(&frame), &self.stream)?;

            let head = if !is_last {
                GlimmerHeadMode::None
            } else if want_last_logits {
                GlimmerHeadMode::LastLogits
            } else {
                GlimmerHeadMode::LastArgmax
            };
            self.note_glob_kv_dirtied(pos0, take);
            self.launch_trunk_body_ex(take, head, need_taps, tok_off as u64, frame_off as u64, pos0)?;

            if need_taps {
                let skip = tail_start.saturating_sub(cur);
                let tap_row_bytes = (self.target_layers.len() * (self.cfg.n_embd as usize) * 2) as u64;
                let tap_ptr = self.scratch.d_taps_bf16.ptr() + (skip as u64) * tap_row_bytes;
                let tap_cnt = take - skip;
                let tap_pos = pos0 + skip;
                if is_last && defer_tail_df2 {
                    deferred_tail = Some((tap_ptr, tap_cnt, tap_pos));
                } else if let Some(ref mut df2) = self.dflash2 {
                    df2.commit_taps(&self.kernels, &self.stream, tap_ptr, tap_cnt, tap_pos)?;
                }
            }

            self.write_tok_hist_at(pos0, slice, None);
            self.record_kv_written(pos0, slice);
            cur += take;
            chunk_idx += 1;
            ring_flight += 1;

            if is_last {
                self.sync_stream_checked()?;
                if !want_last_logits {
                    let mut id_bytes = [0u8; 4];
                    self.scratch.d_next_ids.read(0, &mut id_bytes)?;
                    last_pred = u32::from_le_bytes(id_bytes);
                }
            } else if ring_flight >= ring_n || need_taps {
                self.sync_stream_checked()?;
                ring_flight = 0;
            }
        }

        if !defer_tail_df2 {
            let obs_tail = &prompt[prompt.len().saturating_sub(8192)..];
            self.finish_deferred_tail_df2(None, obs_tail)?;
            self.sync_stream_checked()?;
        }
        Ok((last_pred, deferred_tail))
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        self.prefill_inner(prompt, false)
    }

    pub fn prime_prefix_with_policy(&mut self, prefix: &[u32], ephemeral: bool) -> Result<usize> {
        let min_len = if ephemeral { 1 } else { 16 };
        if prefix.len() < min_len {
            return Ok(0);
        }
        ensure!(
            prefix.len() <= self.ctx_cap,
            "prefix len {} exceeds ctx_cap {}",
            prefix.len(),
            self.ctx_cap
        );
        if ephemeral {
            self.stash_warm_chat_glob_if_needed(prefix, prefix.len())?;
        }
        let hit = self.restore_prefix_inner(prefix, true)?;
        let suffix = &prefix[hit..];
        if !suffix.is_empty() {
            let _ = self.prefill_inner(suffix, false)?;
        }
        self.save_prefix_ckpt_with_policy(ephemeral, min_len)?;
        Ok(prefix.len())
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        self.prime_prefix_with_policy(prefix, false)
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        let hit = self.restore_prefix_or_reset(ids)?;
        let suffix = &ids[hit..];
        let _ = self.prefill_inner(suffix, true)?;
        let logits = self.read_logits_rows(1)?;
        Ok((logits, hit))
    }

    pub fn eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        self.eval_logits_batch_with_cached(prefix, suffixes).map(|(out, _)| out)
    }

    pub fn eval_logits_batch_with_cached(
        &mut self,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("empty suffix in eval_logits_batch");
        }
        for suf in suffixes {
            ensure!(
                prefix.len() + suf.len() <= self.ctx_cap,
                "prefix len {} + suffix len {} exceeds ctx_cap {}",
                prefix.len(),
                suf.len(),
                self.ctx_cap
            );
        }

        // Preserve any non-ephemeral warm chat slot's Global KV positions if `prefix ++ suf` overlaps & diverges
        // (backing up ONLY `[0 .. min(protected_len, prefix.len() + max_suf_len))` so even `32K..1M` warm chat
        // sessions stay 100% intact across `/v1/decisions` & `/v1/systemone` at O(decision_len) copy cost!).
        let max_dirty = prefix.len() + suffixes.iter().map(|s| s.len()).max().unwrap_or(0);
        self.stash_warm_chat_glob_if_needed(prefix, max_dirty)?;

        let run_res: Result<(Vec<Vec<f32>>, usize)> = (|| {
            if prefix.is_empty() {
                let mut out = Vec::with_capacity(suffixes.len());
                for suf in suffixes {
                    if let Some(r1) = &self.rank1 {
                        r1.send(GlWorkerCmd::RewindZero)?;
                    }
                    self.rewind_to_zero_local()?;
                    let _ = self.prefill_inner(suf, true)?;
                    out.push(self.read_logits_rows(1)?);
                }
                return Ok((out, 0));
            }
            if suffixes.len() == 1 {
                let mut full = Vec::with_capacity(prefix.len() + suffixes[0].len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suffixes[0]);
                let (logits, hit) = self.eval_logits(&full)?;
                return Ok((vec![logits], hit));
            }

            let initial_hit = self.restore_prefix_inner(prefix, true)?;
            if initial_hit < prefix.len() {
                let _ = self.prefill_inner(&prefix[initial_hit..], false)?;
            }
            self.save_prefix_ckpt_with_policy(true, 1)?;

            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_cached = initial_hit;
            for (qi, suf) in suffixes.iter().enumerate() {
                let hit = self.restore_prefix_inner(prefix, true)?;
                if self.gpu_kv_tokens.len() > hit {
                    self.gpu_kv_tokens.truncate(hit);
                    self.gpu_kv_mm_digests.truncate(hit);
                    self.clamp_mxfp8_shadow(hit);
                    if let Some(r1) = &self.rank1 {
                        r1.send(GlWorkerCmd::TruncateKvHist { len: hit })?;
                    }
                }
                if hit < prefix.len() {
                    let _ = self.prefill_inner(&prefix[hit..], false)?;
                }
                if qi > 0 {
                    total_cached += hit;
                }
                let _ = self.prefill_inner(suf, true)?;
                out.push(self.read_logits_rows(1)?);
            }
            self.last_prefix_hit = initial_hit;
            Ok((out, total_cached))
        })();

        let _ = self.pop_stashed_chat_glob();

        run_res
    }

    fn verify_batch_logits(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<f32>> {
        let m = toks.len();
        ensure!(
            (1..=GLIMMER_MAX_BURST_M).contains(&m),
            "verify_batch_logits expects 1..={GLIMMER_MAX_BURST_M} tokens, got {m}"
        );
        ensure!(pos0 + m <= self.ctx_cap, "GlimmerCuda verify context overflow: {} > {}", pos0 + m, self.ctx_cap);
        if let Some(r1) = &self.rank1 {
            r1.send(GlWorkerCmd::VerifyBatchLogits {
                toks: toks.to_vec(),
                pos0,
            })?;
        }
        self.ctx.bind()?;

        let mut t_i32 = [0i32; GLIMMER_MAX_BURST_M];
        for (i, &t) in toks.iter().enumerate() {
            t_i32[i] = t as i32;
        }
        let frame = [pos0 as u32, m as u32, 0u32, 0u32];
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&t_i32[..m]), &self.stream)?;
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        self.note_glob_kv_dirtied(pos0, m);
        self.launch_trunk_body_ex(m, GlimmerHeadMode::VerifyLogitsAll, self.dflash2.is_some(), 0, 0, pos0)?;
        self.read_logits_rows(m)
    }

    fn flatten_mm_segments<'a>(
        &self,
        segs: &'a [model::vision::InputSegment<'a>],
    ) -> Result<(Vec<u32>, Vec<u64>, Vec<MmImageSpan<'a>>, Vec<u32>)> {
        ensure!(
            self.tp.is_none(),
            "GlimmerCuda multimodal vision requires TP=1 (--tp 1, got TP={})",
            self.tp_size()
        );
        let h = self.cfg.n_embd as usize;
        let patch_id = if (self.cfg.vocab_size as usize) > GLIMMER_IMAGE_PATCH_TOKEN_ID as usize {
            GLIMMER_IMAGE_PATCH_TOKEN_ID
        } else {
            self.cfg.vocab_size.saturating_sub(1)
        };
        let total_toks: usize = segs
            .iter()
            .map(|s| match s {
                model::vision::InputSegment::Text(ids) => ids.len(),
                model::vision::InputSegment::Image(img) => img.n_tokens,
            })
            .sum();
        ensure!(total_toks > 0, "empty multimodal prompt");

        let mut flat_ids = Vec::with_capacity(total_toks);
        let mut mm_digests = Vec::with_capacity(total_toks);
        let mut img_spans = Vec::new();
        let mut text_only_ids = Vec::new();

        for seg in segs {
            match seg {
                model::vision::InputSegment::Text(ids) => {
                    if ids.is_empty() {
                        continue;
                    }
                    flat_ids.extend_from_slice(ids);
                    mm_digests.resize(flat_ids.len(), 0);
                    text_only_ids.extend_from_slice(ids);
                }
                model::vision::InputSegment::Image(img) => {
                    if img.n_tokens == 0 {
                        continue;
                    }
                    ensure!(
                        img.embds.len() == img.n_tokens * h,
                        "GlimmerCuda EncodedImage embds len {} != n_tokens({}) * n_embd({h})",
                        img.embds.len(),
                        img.n_tokens
                    );
                    let start = flat_ids.len();
                    flat_ids.resize(start + img.n_tokens, patch_id);
                    for r in 0..img.n_tokens {
                        let row = &img.embds[r * h..(r + 1) * h];
                        mm_digests.push(hash_glimmer_image_row(img.ny, img.nx, r, row));
                    }
                    img_spans.push(MmImageSpan {
                        start,
                        n_tokens: img.n_tokens,
                        embds: &img.embds,
                    });
                }
            }
        }
        ensure!(!flat_ids.is_empty(), "empty multimodal prompt");
        debug_assert_eq!(flat_ids.len(), mm_digests.len());
        Ok((flat_ids, mm_digests, img_spans, text_only_ids))
    }

    /// Multimodal chunked prefill over `flat_ids[hit..]`, injecting `EncodedImage` `FP32` rows directly
    /// into `d_h` + `gl_prenorm_from_h_q8` (never double-normalizing via `embed_norm`), recording all
    /// `DFlash-2` target taps, and tracking per-token `mm_digests` for `PrefixSlot` safety.
    fn prefill_mm_ex(
        &mut self,
        flat_ids: &[u32],
        mm_digests: &[u64],
        img_spans: &[MmImageSpan<'_>],
        hit: usize,
        want_last_logits: bool,
        defer_tail_df2: bool,
    ) -> Result<(u32, Option<(u64, usize, usize)>)> {
        let suffix = &flat_ids[hit..];
        ensure!(!suffix.is_empty(), "GlimmerCuda::prefill_mm_ex called with empty suffix");
        let start_pos = self.tok_hist.len();
        debug_assert_eq!(start_pos, hit);
        ensure!(
            start_pos + suffix.len() <= self.ctx_cap,
            "multimodal prompt len {} + pos {} exceeds ctx_cap {}",
            suffix.len(),
            start_pos,
            self.ctx_cap
        );
        self.ctx.bind()?;

        let h = self.cfg.n_embd as usize;
        let df2_win = self.dflash2.as_ref().map_or(0, |d| d.cfg.sliding_window);
        let tail_start = suffix.len().saturating_sub(df2_win);
        let ring_n = GLIMMER_PF_RING_SLOTS - 1;
        let mut ring_flight = 0usize;
        let mut cur = 0usize;
        let mut chunk_idx = 0usize;
        let mut last_pred = 0u32;
        let mut deferred_tail: Option<(u64, usize, usize)> = None;
        let mut t_i32: Vec<i32> = Vec::with_capacity(self.chunk);
        let mut chunk_mm: Vec<(usize, &[f32])> = Vec::new();

        while cur < suffix.len() {
            let take = (suffix.len() - cur).min(self.chunk);
            let is_last = cur + take == suffix.len();
            let pos0 = start_pos + cur;
            let g0 = hit + cur;
            let g1 = g0 + take;
            let slice = &suffix[cur..cur + take];
            let d_slice = &mm_digests[g0..g1];
            let need_taps = df2_win > 0 && (cur + take > tail_start);

            chunk_mm.clear();
            for sp in img_spans {
                let s0 = sp.start;
                let s1 = sp.start + sp.n_tokens;
                let ov0 = s0.max(g0);
                let ov1 = s1.min(g1);
                if ov0 < ov1 {
                    let local_off = ov0 - g0;
                    let img_row_off = ov0 - s0;
                    let ov_len = ov1 - ov0;
                    chunk_mm.push((
                        local_off,
                        &sp.embds[img_row_off * h..(img_row_off + ov_len) * h],
                    ));
                }
            }

            let slot = 1 + (chunk_idx % ring_n);
            let tok_off = slot * self.scratch.max_rows * 4;
            let frame_off = slot * GLIMMER_FRAME_SLOT_BYTES;
            t_i32.clear();
            t_i32.extend(slice.iter().map(|&x| x as i32));
            let frame = [pos0 as u32, take as u32, 0u32, 0u32];
            self.scratch
                .d_tokens
                .write_async(tok_off, bytemuck::cast_slice(&t_i32), &self.stream)?;
            self.scratch
                .d_frame
                .write_async(frame_off, bytemuck::cast_slice(&frame), &self.stream)?;

            let head = if !is_last {
                GlimmerHeadMode::None
            } else if want_last_logits {
                GlimmerHeadMode::LastLogits
            } else {
                GlimmerHeadMode::LastArgmax
            };
            self.note_glob_kv_dirtied(pos0, take);
            self.launch_trunk_body_mm(
                take,
                head,
                need_taps,
                tok_off as u64,
                frame_off as u64,
                pos0,
                &chunk_mm,
            )?;

            if need_taps {
                let skip = tail_start.saturating_sub(cur);
                let tap_row_bytes = (self.target_layers.len() * h * 2) as u64;
                let tap_ptr = self.scratch.d_taps_bf16.ptr() + (skip as u64) * tap_row_bytes;
                let tap_cnt = take - skip;
                let tap_pos = pos0 + skip;
                if is_last && defer_tail_df2 {
                    deferred_tail = Some((tap_ptr, tap_cnt, tap_pos));
                } else if let Some(ref mut df2) = self.dflash2 {
                    df2.commit_taps(&self.kernels, &self.stream, tap_ptr, tap_cnt, tap_pos)?;
                }
            }

            self.write_tok_hist_at(pos0, slice, Some(d_slice));
            self.record_kv_written_mm(pos0, slice, Some(d_slice));
            cur += take;
            chunk_idx += 1;
            ring_flight += 1;

            if is_last {
                self.stream.synchronize()?;
                if !want_last_logits {
                    let mut id_bytes = [0u8; 4];
                    self.scratch.d_next_ids.read(0, &mut id_bytes)?;
                    last_pred = u32::from_le_bytes(id_bytes);
                }
            } else if ring_flight >= ring_n || need_taps || !chunk_mm.is_empty() {
                self.stream.synchronize()?;
                ring_flight = 0;
            }
        }

        if !defer_tail_df2 {
            let obs_text: Vec<u32> = suffix
                .iter()
                .zip(&mm_digests[hit..])
                .filter_map(|(&t, &d)| (d == 0).then_some(t))
                .collect();
            let obs_tail = &obs_text[obs_text.len().saturating_sub(8192)..];
            self.finish_deferred_tail_df2(None, obs_tail)?;
            self.stream.synchronize()?;
        }
        Ok((last_pred, deferred_tail))
    }

    pub fn eval_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let (flat_ids, mm_digests, img_spans, _) = self.flatten_mm_segments(segs)?;
        let hit = self.restore_prefix_inner_mm(&flat_ids, Some(&mm_digests), false)?;
        let _ = self.prefill_mm_ex(&flat_ids, &mm_digests, &img_spans, hit, true, false)?;
        let logits = self.read_logits_rows(1)?;
        self.save_prefix_ckpt()?;
        Ok((logits, hit))
    }

    pub fn chat_stream_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let (flat_ids, mm_digests, img_spans, text_only_ids) = self.flatten_mm_segments(segs)?;
        let hit = self.restore_prefix_inner_mm(&flat_ids, Some(&mm_digests), false)?;
        let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
        let greedy = sample.is_none_or(|(sc, _)| sc.is_greedy());
        let mut rng_state = sample.map(|(_, seed)| if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed }).unwrap_or(1);
        let (anchor, deferred_tail) = if greedy {
            self.prefill_mm_ex(&flat_ids, &mm_digests, &img_spans, hit, false, true)?
        } else if !has_pp {
            let (_, dt) = self.prefill_mm_ex(&flat_ids, &mm_digests, &img_spans, hit, true, true)?;
            let (scfg, base_seed) = sample.unwrap();
            self.enqueue_sample_logits_rows_gpu(1, scfg, base_seed, 0)?;
            (self.read_sampled_ids_gpu(1)?[0], dt)
        } else {
            let (_, dt) = self.prefill_mm_ex(&flat_ids, &mm_digests, &img_spans, hit, true, true)?;
            let logits = self.read_logits_rows(1)?;
            (sample_host_logits(&logits, sample.unwrap().0, &mut rng_state), dt)
        };
        let obs_text: Vec<u32> = flat_ids[hit..]
            .iter()
            .zip(&mm_digests[hit..])
            .filter_map(|(&t, &d)| (d == 0).then_some(t))
            .collect();
        let obs_tail = &obs_text[obs_text.len().saturating_sub(8192)..];
        self.finish_chat_stream_after_prefill(
            hit,
            anchor,
            deferred_tail,
            obs_tail,
            &text_only_ids,
            max_new,
            sample,
            rng_state,
            None,
            &[],
            sink,
        )
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        self.chat_stream_with_prediction(prompt, max_new, sample, None, &[], sink)
    }

    pub fn chat_stream_with_prediction(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let hit = self.restore_prefix_or_reset(prompt)?;
        let suffix = &prompt[hit..];
        let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
        let greedy = sample.is_none_or(|(sc, _)| sc.is_greedy());
        let mut rng_state = sample.map(|(_, seed)| if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed }).unwrap_or(1);

        let (anchor, deferred_tail) = if greedy {
            self.prefill_inner_ex(suffix, false, true)?
        } else if self.tp.is_none() && !has_pp {
            let (_, dt) = self.prefill_inner_ex(suffix, true, true)?;
            let (scfg, base_seed) = sample.unwrap();
            self.enqueue_sample_logits_rows_gpu(1, scfg, base_seed, 0)?;
            (self.read_sampled_ids_gpu(1)?[0], dt)
        } else {
            let (_, dt) = self.prefill_inner_ex(suffix, true, true)?;
            let logits = self.read_logits_rows(1)?;
            (sample_host_logits(&logits, sample.unwrap().0, &mut rng_state), dt)
        };
        let obs_tail = &suffix[suffix.len().saturating_sub(8192)..];
        self.finish_chat_stream_after_prefill(
            hit,
            anchor,
            deferred_tail,
            obs_tail,
            prompt,
            max_new,
            sample,
            rng_state,
            prediction_tokens,
            shadow_views,
            sink,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_chat_stream_after_prefill(
        &mut self,
        hit: usize,
        mut anchor: u32,
        deferred_tail: Option<(u64, usize, usize)>,
        obs_tail: &[u32],
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        mut rng_state: u64,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let greedy = sample.is_none_or(|(sc, _)| sc.temp <= 0.0);
        let vocab = self.cfg.vocab_size as usize;

        let mut emitted = Vec::with_capacity(max_new);
        let mut stats = CudaSpecStats {
            cached_tokens: hit,
            ..Default::default()
        };
        if max_new == 0 {
            self.finish_deferred_tail_df2(deferred_tail, obs_tail)?;
            let _ = self.save_prefix_ckpt();
            return Ok((emitted, stats));
        }

        // Flush SSE token 1 (`anchor`) IMMEDIATELY for minimum TTFT, then enqueue async GPU DFlash-2 tap
        // commit + PrefixSlot copy while overlapping CPU `SuffixDrafter` construction for free!
        emitted.push(anchor);
        let keep_going = sink(anchor);
        self.finish_deferred_tail_df2(deferred_tail, obs_tail)?;
        if let Some(ref mut df2) = self.dflash2 {
            df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), &[anchor])?;
        }
        let _ = self.save_prefix_ckpt();
        if !keep_going {
            return Ok((emitted, stats));
        }

        let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
        let mut pp = model::sample::PresencePenalty::new(
            sample.map_or(0.0, |(sc, _)| sc.presence_penalty),
            self.cfg.vocab_size as usize,
        );
        pp.record(anchor);
        let use_suffix = !has_pp
            && suffix_enabled()
            && (prediction_tokens.is_some_and(|p| p.len() >= 4)
                || !shadow_views.is_empty()
                || prompt.len() >= 16);
        let sam_prompt = if self.has_draft() && prediction_tokens.is_none() && shadow_views.is_empty() {
            &prompt[prompt.len().saturating_sub(8192)..]
        } else {
            prompt
        };
        let mut sam: Option<SuffixDrafter> = use_suffix.then(|| {
            SuffixDrafter::new(sam_prompt)
                .with_prediction(prediction_tokens)
                .with_shadow_views(shadow_views)
        });
        let mut block: Vec<u32> = Vec::with_capacity(GLIMMER_MAX_BURST_M);
        let prof = env_flag("GLIMMER_PROFILE");
        let (mut t_prop_s, mut t_ver_s, mut t_com_s) = (0.0f64, 0.0f64, 0.0f64);
        let adaptive_c1_tree = matches!(self.kernels.sm, Sm::Sm121a)
            && std::env::var("LUNATIC_GLIMMER_TREE").is_err()
            && !env_flag("LUNATIC_NO_ADAPTIVE_TREE");
        let mut c1_in_thinking = self.weights.w_output.rows >= 200_000
            && self.tok_hist.iter().rev().take(8).any(|&t| t == 200_022)
            && !self.tok_hist.iter().rev().take(8).any(|&t| t == 200_024);
        let mut tree_ema_x10: u32 = if c1_in_thinking { 50 } else { 75 };

        while emitted.len() < max_new && self.pos() < self.ctx_cap {
            let rem_gen = max_new - emitted.len();
            let rem_ctx = self.ctx_cap - self.pos();
            let max_step = rem_gen.min(rem_ctx);
            let cur_pos = self.pos();

            // 1. Try O(1) SuffixDrafter / BurstEdit (`prediction`) continuation first (0 ms draft overhead, up to M = 64!)
            let mut have_block = false;
            let mut from_sam = false;
            if max_step >= 2 && rem_ctx >= 2 {
                if let Some(ref mut d) = sam {
                    let burst_cap = if !self.has_draft() || prediction_tokens.is_some() || d.is_locked() {
                        self.runtime_burst_cap()
                    } else {
                        GLIMMER_MAX_DFLASH_M
                    };
                    let min_m = if !self.has_draft() || prediction_tokens.is_some() { 8 } else { 14 };
                    let cap = rem_ctx.min(rem_gen + 1).min(burst_cap);
                    let (cand, confident) = d.propose_with_min_match(anchor, cap, min_m);
                    if confident && cand.len() >= 2 {
                        block.clear();
                        block.extend_from_slice(&cand);
                        have_block = true;
                        from_sam = true;
                    }
                }
            }

            // 2. Otherwise run CUDA-graphed non-causal block-16 DFlash-2 drafter if loaded
            let mut df2_pipelined_want: Option<usize> = None;
            let mut df2_pipelined_tree: Option<usize> = None;
            let mut tree_round = false;
            let mut tree_parents = [0u32; 64];
            if !has_pp && !have_block && self.has_draft() && max_step >= 2 && rem_ctx >= 2 {
                let want_nd = self.n_draft.min(rem_ctx - 1);
                if want_nd >= 1 {
                    let want_tree = self.tree_decode_nodes();
                    let use_tree = (greedy || self.tp.is_none()) && want_nd == 15 && rem_ctx >= 16 && want_tree > 0;
                    if use_tree {
                        let adapt_want = if greedy && adaptive_c1_tree && want_tree == 32 && tree_ema_x10 >= 75 {
                            16
                        } else {
                            want_tree
                        };
                        let eff_tree_m = if adapt_want >= 64 && rem_ctx >= 64 {
                            64
                        } else if adapt_want >= 48 && rem_ctx >= 48 {
                            48
                        } else if adapt_want >= 32 && rem_ctx >= 32 {
                            32
                        } else {
                            16
                        };
                        self.ctx.bind()?;
                        if !prof && self.rank1.is_none() {
                            let c1_tree_temp = if matches!(self.kernels.sm, Sm::Sm121a)
                                && !env_flag("LUNATIC_NO_ADAPTIVE_TREE_TEMP")
                            {
                                Some(if greedy && (c1_in_thinking || tree_ema_x10 < 66) { 1.15f32 } else { 0.65f32 })
                            } else {
                                None
                            };
                            if let Some(ref mut df2) = self.dflash2 {
                                let want = df2.enqueue_propose_tree_block_with_temp(
                                    &self.kernels,
                                    &self.stream,
                                    &self.weights.embed_w,
                                    self.weights.df2_target_w_out(),
                                    anchor,
                                    cur_pos,
                                    eff_tree_m,
                                    self.scratch.d_tokens.ptr(),
                                    self.scratch.d_frame.ptr(),
                                    c1_tree_temp,
                                )?;
                                df2_pipelined_tree = Some(want);
                                have_block = true;
                                tree_round = true;
                            }
                        } else {
                            let tp0 = std::time::Instant::now();
                            if let Some(ref mut df2) = self.dflash2 {
                                let want = df2.propose_tree_block(
                                    &self.kernels,
                                    &self.stream,
                                    &self.weights.embed_w,
                                    self.weights.df2_target_w_out(),
                                    anchor,
                                    cur_pos,
                                    eff_tree_m,
                                    &mut block,
                                    &mut tree_parents,
                                )?;
                                if want >= 2 {
                                    have_block = true;
                                    tree_round = true;
                                }
                            }
                            if prof {
                                t_prop_s += tp0.elapsed().as_secs_f64();
                            }
                        }
                    } else if !prof && self.rank1.is_none() {
                        self.ctx.bind()?;
                        if let Some(ref mut df2) = self.dflash2 {
                            let (want, d_out_ptr) = df2.enqueue_propose_block(
                                &self.kernels,
                                &self.stream,
                                &self.weights.embed_w,
                                self.weights.df2_target_w_out(),
                                anchor,
                                cur_pos,
                                want_nd,
                            )?;
                            if want >= 2 {
                                copy_dtod_async(self.scratch.d_tokens.ptr(), d_out_ptr, want * 4, &self.stream)?;
                                df2_pipelined_want = Some(want);
                                have_block = true;
                            }
                        }
                    } else if let Some(ref mut df2) = self.dflash2 {
                        let tp0 = std::time::Instant::now();
                        df2.propose_block(
                            &self.kernels,
                            &self.stream,
                            &self.weights.embed_w,
                            self.weights.df2_target_w_out(),
                            anchor,
                            cur_pos,
                            want_nd,
                            &mut block,
                        )?;
                        if prof {
                            t_prop_s += tp0.elapsed().as_secs_f64();
                        }
                        have_block = block.len() >= 2;
                    }
                }
            }

            // 3. Single-token fallback (`max_step == 1` or plain decode with no suffix hit)
            if !have_block {
                if let Some(ref mut d) = sam {
                    d.push(anchor);
                }
                anchor = if greedy {
                    self.step_m1(anchor, cur_pos)?
                } else if self.tp.is_none() && !has_pp {
                    let (scfg, base_seed) = sample.unwrap();
                    self.step_sampled_gpu(anchor, cur_pos, scfg, base_seed, emitted.len())?
                } else {
                    let (_, mut logits) = self.step_logits(anchor, cur_pos)?;
                    crate::runner::sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng_state, &pp)
                };
                pp.record(anchor);
                if let Some(ref mut df2) = self.dflash2 {
                    df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), &[anchor])?;
                }
                stats.rounds += 1;
                emitted.push(anchor);
                if !sink(anchor) {
                    break;
                }
                continue;
            }

            // 4. Verify `block[0..m]` (`block[0] == anchor`, `block[1..m]` = proposals) in one target sweep!
            let m = df2_pipelined_tree
                .or(df2_pipelined_want)
                .unwrap_or_else(|| block.len());
            let prop_n = if tree_round { self.n_draft.min(15) } else { m - 1 };
            stats.rounds += 1;
            stats.drafted += prop_n;
            let mut tree_path: Option<([usize; 16], usize)> = None;

            let tv0 = std::time::Instant::now();
            let (n_acc, bonus) = if greedy {
                if tree_round {
                    let preds = if let Some(tree_m) = df2_pipelined_tree {
                        self.enqueue_verify_tree_preloaded(cur_pos, tree_m)?;
                        let mut preds = vec![0u32; tree_m];
                        self.stream.synchronize()?;
                        if let Some(ref df2) = self.dflash2 {
                            df2.read_proposed_tree(tree_m, &mut block, &mut tree_parents)?;
                        }
                        self.scratch.d_next_ids.read(0, bytemuck::cast_slice_mut(&mut preds))?;
                        preds
                    } else {
                        self.verify_tree_greedy(&block, cur_pos, &tree_parents)?
                    };
                    let mut path = [0usize; 16];
                    let mut n = 0usize;
                    let mut path_tokens = [0u32; 16];
                    path_tokens[0] = block[0];
                    for i in 1..m {
                        let prev = path[n];
                        if tree_parents[i] as usize != prev {
                            continue;
                        }
                        if preds[prev] == block[i] && n + 1 < 16 {
                            n += 1;
                            path[n] = i;
                            path_tokens[n] = block[i];
                        }
                    }
                    let bonus = preds[path[n]];
                    block.clear();
                    block.extend_from_slice(&path_tokens[..=n]);
                    tree_path = Some((path, n));
                    (n, bonus)
                } else {
                    let preds = if let Some(want) = df2_pipelined_want {
                        self.enqueue_verify_greedy(want, cur_pos)?;
                        let mut preds = vec![0u32; want];
                        self.stream.synchronize()?;
                        if let Some(ref df2) = self.dflash2 {
                            df2.read_proposed_block(want, &mut block)?;
                        }
                        self.scratch.d_next_ids.read(0, bytemuck::cast_slice_mut(&mut preds))?;
                        self.write_tok_hist_at(cur_pos, &block, None);
                        self.record_kv_written(cur_pos, &block);
                        preds
                    } else {
                        self.verify_batch_greedy(&block, cur_pos)?
                    };
                    let mut acc = 0usize;
                    while acc < prop_n && preds[acc] == block[acc + 1] {
                        acc += 1;
                    }
                    (acc, preds[acc])
                }
            } else if self.tp.is_none() {
                let (scfg, base_seed) = sample.unwrap();
                if tree_round {
                    let sampled_ids = if let Some(tree_m) = df2_pipelined_tree {
                        self.enqueue_verify_tree_logits_scaled_tp1(cur_pos, tree_m)?;
                        self.enqueue_sample_tree_logits_rows_gpu(tree_m, scfg, base_seed, emitted.len())?;
                        let ids = self.read_sampled_ids_gpu(tree_m)?;
                        if let Some(ref df2) = self.dflash2 {
                            df2.read_proposed_tree(tree_m, &mut block, &mut tree_parents)?;
                        }
                        ids
                    } else {
                        self.ctx.bind()?;
                        let mut t_i32 = [0i32; 64];
                        for (i, &t) in block.iter().enumerate() {
                            t_i32[i] = t as i32;
                        }
                        self.scratch
                            .d_tokens
                            .write_async(0, bytemuck::cast_slice(&t_i32[..m]), &self.stream)?;
                        self.write_verify_frame(m, cur_pos, Some(&tree_parents[..m]))?;
                        self.enqueue_verify_tree_logits_scaled_tp1(cur_pos, m)?;
                        self.enqueue_sample_tree_logits_rows_gpu(m, scfg, base_seed, emitted.len())?;
                        self.read_sampled_ids_gpu(m)?
                    };
                    let mut path = [0usize; 16];
                    let mut n = 0usize;
                    let mut path_tokens = [0u32; 16];
                    path_tokens[0] = block[0];
                    for i in 1..m {
                        let prev = path[n];
                        if tree_parents[i] as usize != prev {
                            continue;
                        }
                        if sampled_ids[prev] == block[i] && n + 1 < 16 {
                            n += 1;
                            path[n] = i;
                            path_tokens[n] = block[i];
                        }
                    }
                    let bonus = sampled_ids[path[n]];
                    block.clear();
                    block.extend_from_slice(&path_tokens[..=n]);
                    tree_path = Some((path, n));
                    (n, bonus)
                } else {
                    let sampled_ids = if let Some(want) = df2_pipelined_want {
                        self.enqueue_verify_logits_scaled_tp1(want, cur_pos)?;
                        self.enqueue_sample_logits_rows_gpu(want, scfg, base_seed, emitted.len())?;
                        let ids = self.read_sampled_ids_gpu(want)?;
                        if let Some(ref df2) = self.dflash2 {
                            df2.read_proposed_block(want, &mut block)?;
                        }
                        ids
                    } else {
                        self.ctx.bind()?;
                        let mut t_i32 = [0i32; GLIMMER_MAX_BURST_M];
                        for (i, &t) in block.iter().enumerate() {
                            t_i32[i] = t as i32;
                        }
                        self.scratch
                            .d_tokens
                            .write_async(0, bytemuck::cast_slice(&t_i32[..m]), &self.stream)?;
                        self.enqueue_verify_logits_scaled_tp1(m, cur_pos)?;
                        self.enqueue_sample_logits_rows_gpu(m, scfg, base_seed, emitted.len())?;
                        self.read_sampled_ids_gpu(m)?
                    };
                    let mut acc = 0usize;
                    while acc < prop_n && sampled_ids[acc] == block[acc + 1] {
                        acc += 1;
                    }
                    (acc, sampled_ids[acc])
                }
            } else {
                let scfg = sample.unwrap().0;
                let all_logits = self.verify_batch_logits(&block, cur_pos)?;
                let mut acc = 0usize;
                let mut b_tok = 0u32;
                let mut rejected = false;
                while acc < prop_n {
                    let row_l = &all_logits[acc * vocab..(acc + 1) * vocab];
                    let (ok, chosen) = sample_point_mass_spec_step(row_l, block[acc + 1], scfg, &mut rng_state);
                    if ok {
                        acc += 1;
                    } else {
                        b_tok = chosen;
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    let row_l = &all_logits[prop_n * vocab..(prop_n + 1) * vocab];
                    b_tok = sample_host_logits(row_l, scfg, &mut rng_state);
                }
                (acc, b_tok)
            };
            if prof {
                t_ver_s += tv0.elapsed().as_secs_f64();
            }

            // Emit accepted proposals + bonus up to `max_new` / stop sink, and commit ONLY actually-consumed KV rows!
            let mut stopped = false;
            let mut kv_consumed = 1usize; // anchor at `cur_pos` is always consumed
            let mut round_acc = 0usize;

            for k in 0..n_acc {
                let tk = block[1 + k];
                round_acc += 1;
                emitted.push(tk);
                if !sink(tk) || emitted.len() >= max_new {
                    stopped = true;
                    break;
                }
                kv_consumed += 1;
            }
            if !stopped && emitted.len() < max_new {
                emitted.push(bonus);
                if !sink(bonus) {
                    stopped = true;
                }
            }

            stats.accepted += round_acc;
            let committed_slice = &block[..kv_consumed];
            if let Some(r1) = &self.rank1 {
                r1.send(GlWorkerCmd::CommitHist {
                    cur_pos,
                    slice: committed_slice.to_vec(),
                })?;
            }
            self.commit_hist_local(cur_pos, committed_slice);
            if c1_in_thinking && committed_slice.contains(&200_024) {
                c1_in_thinking = false;
            }

            if let Some((path, _)) = tree_path {
                self.compact_tree_path(cur_pos, &path, kv_consumed)?;
                tree_ema_x10 = (tree_ema_x10 * 2 + (kv_consumed as u32 * 10)) / 3;
            }
            if let Some(ref mut d) = sam {
                for &t in committed_slice {
                    d.push(t);
                }
                if from_sam {
                    d.on_verified(round_acc, bonus);
                }
            }
            if let Some(ref mut df2) = self.dflash2 {
                let tc0 = std::time::Instant::now();
                df2.commit_taps(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_taps_bf16.ptr(),
                    kv_consumed,
                    cur_pos,
                )?;
                df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), committed_slice)?;
                df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), &[bonus])?;
                if prof {
                    self.stream.synchronize()?;
                    t_com_s += tc0.elapsed().as_secs_f64();
                }
            }

            anchor = bonus;
            if stopped {
                break;
            }
        }

        if prof && stats.rounds > 0 {
            let r = stats.rounds as f64;
            eprintln!(
                "[GLIMMER_PROFILE] rounds={} | propose={:.2}ms/rnd | verify={:.2}ms/rnd | commit={:.2}ms/rnd",
                stats.rounds,
                t_prop_s * 1e3 / r,
                t_ver_s * 1e3 / r,
                t_com_s * 1e3 / r,
            );
        }
        let _ = self.save_prefix_ckpt();
        Ok((emitted, stats))
    }

    pub fn num_slots(&self) -> usize {
        self.mslot.as_ref().map_or(1, |m| m.n_slots)
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.mslot.as_ref().map_or(self.ctx_cap, |m| m.slot_ctx_cap)
    }

    pub fn free_global_kv_pages(&self) -> Option<(usize, usize)> {
        self.mslot.as_ref().map(|m| (m.free_pages.len(), m.total_pages))
    }

    pub fn free_draft_kv_pages(&self) -> Option<(usize, usize)> {
        self.dflash2.as_ref().and_then(|d| d.free_mslot_kv_pages())
    }

    #[allow(dead_code)]
    pub(crate) fn taps_bf16_ptr(&self) -> u64 {
        self.scratch.d_taps_bf16.ptr()
    }

    #[allow(dead_code)]
    pub(crate) fn logits_f32_ptr(&self) -> u64 {
        self.scratch.d_logits.ptr()
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        let Some(ref mut ms) = self.mslot else {
            ensure!(slot == 0, "slot {slot} >= num_slots 1");
            return self.reset();
        };
        ensure!(slot < ms.n_slots, "slot {slot} >= num_slots {}", ms.n_slots);
        let freed_glob = ms.free_slot_pages_host(slot);
        let has_df2_mslot = self.dflash2.as_ref().is_some_and(|d| d.has_mslot_pool());
        if freed_glob || has_df2_mslot {
            self.ctx.bind()?;
        }
        if freed_glob {
            let ms = self.mslot.as_ref().expect("mslot");
            let mp = ms.max_pages_per_slot;
            let slice = &ms.host_page_table[slot * mp..(slot + 1) * mp];
            ms.d_page_table
                .write_async(slot * mp * 4, bytemuck::cast_slice(slice), &self.stream)?;
        }
        if let Some(ref mut df2) = self.dflash2.as_mut().filter(|d| d.has_mslot_pool()) {
            df2.reset_seq_slot(slot, &self.stream)?;
        }
        Ok(())
    }

    pub(crate) fn ensure_mslot_pages_for_rows(
        &mut self,
        row_slots: &[usize],
        row_positions: &[usize],
    ) -> Result<usize> {
        let m = row_slots.len();
        ensure!(
            m == row_positions.len() && (1..=self.scratch.max_rows).contains(&m),
            "ensure_mslot_pages_for_rows invalid row count m={m} (pos_len={}, max_rows={})",
            row_positions.len(),
            self.scratch.max_rows
        );
        ensure!(self.tp.is_none(), "GlimmerCuda multi-slot requires TP=1");
        let Some(ref mut ms) = self.mslot else {
            bail!("GlimmerCuda multi-slot pool not initialized (n_slots == 1)");
        };
        let mut slot_max_end = [0usize; GLIMMER_MAX_SLOTS];
        let mut max_pos = 0usize;
        for (&sl, &pos) in row_slots.iter().zip(row_positions.iter()) {
            ensure!(sl < ms.n_slots, "slot {sl} >= num_slots {}", ms.n_slots);
            ensure!(
                pos < ms.slot_ctx_cap,
                "slot {sl} position {pos} >= slot_ctx_cap {}",
                ms.slot_ctx_cap
            );
            slot_max_end[sl] = slot_max_end[sl].max(pos + 1);
            max_pos = max_pos.max(pos);
        }

        let mut total_add = 0usize;
        for (sl, &end_len) in slot_max_end[..ms.n_slots].iter().enumerate() {
            if end_len > 0 {
                let want_pages = end_len.div_ceil(GLIMMER_KV_PAGE_SIZE);
                total_add += want_pages.saturating_sub(ms.slot_pages[sl].len());
            }
        }
        ensure!(
            total_add <= ms.free_pages.len(),
            "GlimmerCuda Global KV page pool exhausted: need {total_add} page(s) ({} tok/page), free={}/{}",
            GLIMMER_KV_PAGE_SIZE,
            ms.free_pages.len(),
            ms.total_pages
        );

        if total_add > 0 {
            self.ctx.bind()?;
            let mp = ms.max_pages_per_slot;
            for (sl, &end_len) in slot_max_end[..ms.n_slots].iter().enumerate() {
                if end_len == 0 {
                    continue;
                }
                let want_pages = end_len.div_ceil(GLIMMER_KV_PAGE_SIZE);
                let cur_pages = ms.slot_pages[sl].len();
                if want_pages > cur_pages {
                    let base = sl * mp;
                    for lp in cur_pages..want_pages {
                        let phys = ms.free_pages.pop().expect("prechecked free_pages");
                        ms.slot_pages[sl].push(phys);
                        ms.host_page_table[base + lp] = phys;
                    }
                    let slice = &ms.host_page_table[base + cur_pages..base + want_pages];
                    ms.d_page_table.write_async(
                        (base + cur_pages) * 4,
                        bytemuck::cast_slice(slice),
                        &self.stream,
                    )?;
                }
            }
            debug_assert_eq!(
                ms.free_pages.len() + ms.slot_pages.iter().map(Vec::len).sum::<usize>(),
                ms.total_pages
            );
        }
        Ok(max_pos)
    }

    /// Enqueue a general multi-slot paged target forward pass over `m = row_toks.len()` rows
    /// `(row_slots[r], row_positions[r], row_toks[r])` (`M = B` plain decode, `M = B * W` batched
    /// `DFlash-2` verification, or chunked multi-slot prefill).
    pub(crate) fn enqueue_paged_batched_forward(
        &mut self,
        row_slots: &[usize],
        row_positions: &[usize],
        row_toks: &[u32],
        head: GlimmerHeadMode,
        record_taps: bool,
    ) -> Result<()> {
        let m = row_toks.len();
        ensure!(
            m == row_slots.len() && m == row_positions.len() && (1..=self.scratch.max_rows).contains(&m),
            "enqueue_paged_batched_forward invalid lengths: toks={} slots={} pos={} max_rows={}",
            m,
            row_slots.len(),
            row_positions.len(),
            self.scratch.max_rows
        );
        if matches!(
            head,
            GlimmerHeadMode::VerifyArgmaxAll | GlimmerHeadMode::VerifyLogitsAll | GlimmerHeadMode::AllLogitsScaled
        ) {
            ensure!(
                m <= self.scratch.head_rows_cap,
                "enqueue_paged_batched_forward head_m={m} exceeds head_rows_cap={}",
                self.scratch.head_rows_cap
            );
        }
        let vocab = self.cfg.vocab_size as usize;
        for &tok in row_toks {
            ensure!((tok as usize) < vocab, "invalid token id {tok} >= vocab {vocab}");
        }

        let max_pos = self.ensure_mslot_pages_for_rows(row_slots, row_positions)?;
        self.ctx.bind()?;

        let tok_i32: Vec<i32> = row_toks.iter().map(|&t| t as i32).collect();
        let sl_i32: Vec<i32> = row_slots.iter().map(|&s| s as i32).collect();
        let pos_i32: Vec<i32> = row_positions.iter().map(|&p| p as i32).collect();
        self.scratch
            .d_tokens
            .write_async(0, bytemuck::cast_slice(&tok_i32), &self.stream)?;
        {
            let ms = self.mslot.as_ref().expect("mslot");
            ms.d_row_slots
                .write_async(0, bytemuck::cast_slice(&sl_i32), &self.stream)?;
            ms.d_row_positions
                .write_async(0, bytemuck::cast_slice(&pos_i32), &self.stream)?;
        }
        let group = (self.local().nh(&self.cfg) / self.local().nkv(&self.cfg).max(1)).max(1);
        let max_rpc = (64 / group).clamp(1, 4);
        let mut rows_per_cta = 1usize;
        for r in (2..=max_rpc).rev() {
            if m.is_multiple_of(r)
                && row_slots.chunks_exact(r).all(|ch| ch.iter().all(|&s| s == ch[0]))
            {
                rows_per_cta = r;
                break;
            }
        }
        let ms = self.mslot.as_ref().expect("mslot");
        self.launch_trunk_body_core(m, head, record_taps, 0, 0, 0, &[], Some((ms, max_pos, 0, rows_per_cta)))
    }

    pub(crate) fn read_batched_argmax_ids(&self, m: usize) -> Result<Vec<u32>> {
        ensure!(
            (1..=self.scratch.head_rows_cap).contains(&m),
            "read_batched_argmax_ids m={m} out of 1..={}",
            self.scratch.head_rows_cap
        );
        self.stream.synchronize()?;
        let mut out = vec![0u32; m];
        self.scratch
            .d_next_ids
            .read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub(crate) fn sample_batched_rows_gpu(
        &self,
        m: usize,
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        ensure!(
            samples.len() == m && (1..=self.scratch.head_rows_cap).contains(&m),
            "sample_batched_rows_gpu m={m} samples_len={} cap={}",
            samples.len(),
            self.scratch.head_rows_cap
        );
        ensure!(self.tp.is_none(), "GlimmerCuda GPU row sampling requires TP=1");
        let mut params = vec![[0.0f32; 4]; m];
        let mut seeds = vec![0u64; m];
        for (i, samp) in samples.iter().enumerate() {
            if let Some((cfg, seed)) = samp {
                params[i] = [
                    cfg.temp,
                    cfg.top_p,
                    cfg.min_p,
                    crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k),
                ];
                seeds[i] = inkling_sample_seed(*seed, 0);
            }
        }
        self.scratch
            .d_sample_temps
            .write_async(0, bytemuck::cast_slice(&params), &self.stream)?;
        self.scratch
            .d_sample_seeds
            .write_async(0, bytemuck::cast_slice(&seeds), &self.stream)?;
        let vocab = self.cfg.vocab_size as i32;
        let mut sa = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.d_sample_ids.ptr(),
            temp_ptr: self.scratch.d_sample_temps.ptr(),
            rng_ptr: self.scratch.d_sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: vocab,
            unpadded_vocab: vocab,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch(
                "ink2_sample_rows_f32",
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut sa,
            )?;
        }
        self.stream.synchronize()?;
        let mut out_i32 = vec![0i32; m];
        self.scratch
            .d_sample_ids
            .read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        Ok(out_i32.into_iter().map(|v| v as u32).collect())
    }

    /// Zero-sync depth-seeded GPU sampling for multi-slot batched trees (`total_m = b * verify_w`):
    /// maps each node's `d_row_tree_masks` bitmask depth to `depth_seeds[bi * 16 + depth]` on GPU
    /// before launching `ink2_sample_rows_f32` (handling greedy `temp <= 0` and sampled `temp > 0`
    /// slots together in a single wave).
    fn sample_batched_tree_rows_gpu(
        &self,
        b: usize,
        verify_w: usize,
        samples: &[Option<(CudaSampleCfg, u64)>],
        row_tree_masks_ptr: u64,
        spec_seed_step: u64,
    ) -> Result<Vec<u32>> {
        let total_m = b * verify_w;
        ensure!(
            samples.len() == b
                && b <= GLIMMER_MAX_SLOTS
                && (2..=32).contains(&verify_w)
                && (1..=self.scratch.head_rows_cap).contains(&total_m),
            "sample_batched_tree_rows_gpu invalid b={b} verify_w={verify_w} cap={}",
            self.scratch.head_rows_cap
        );
        ensure!(self.tp.is_none(), "GlimmerCuda GPU row sampling requires TP=1");
        let mut params = vec![[0.0f32; 4]; total_m];
        let mut depth_seeds = vec![0u64; b * 16];
        for (bi, samp) in samples.iter().enumerate() {
            if let Some((cfg, base_seed)) = samp {
                let row = [
                    cfg.temp,
                    cfg.top_p,
                    cfg.min_p,
                    crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k),
                ];
                for p in &mut params[bi * verify_w..(bi + 1) * verify_w] {
                    *p = row;
                }
                for d in 0..16usize {
                    depth_seeds[bi * 16 + d] =
                        inkling_sample_seed(base_seed.wrapping_add((d as u64).wrapping_mul(spec_seed_step)), 0);
                }
            }
        }
        self.scratch
            .d_sample_temps
            .write_async(0, bytemuck::cast_slice(&params), &self.stream)?;
        self.scratch
            .d_tree_depth_seeds
            .write_async(0, bytemuck::cast_slice(&depth_seeds), &self.stream)?;
        let mut fill_args = GlimmerDf2Args {
            p0: row_tree_masks_ptr,
            p1: self.scratch.d_tree_depth_seeds.ptr(),
            p2: self.scratch.d_sample_seeds.ptr(),
            i0: b as i32,
            i1: verify_w as i32,
            ..Default::default()
        };
        let vocab = self.cfg.vocab_size as i32;
        let mut sa = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.d_sample_ids.ptr(),
            temp_ptr: self.scratch.d_sample_temps.ptr(),
            rng_ptr: self.scratch.d_sample_seeds.ptr(),
            rows: total_m as i32,
            vocab_size: vocab,
            unpadded_vocab: vocab,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch(
                "gl_fill_tree_sample_seeds",
                &LaunchConfig::new([b as u32, 1, 1], [32, 1, 1], &self.stream),
                &mut fill_args,
            )?;
            self.kernels.launch(
                "ink2_sample_rows_f32",
                &LaunchConfig::new([total_m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut sa,
            )?;
        }
        self.stream.synchronize()?;
        let mut out_i32 = vec![0i32; total_m];
        self.scratch
            .d_sample_ids
            .read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        Ok(out_i32.into_iter().map(|v| v as u32).collect())
    }

    fn sample_single_logit_row_gpu(
        &self,
        row_idx: usize,
        sample: Option<(CudaSampleCfg, u64)>,
    ) -> Result<u32> {
        let mut cfg_row = [0.0f32; 4];
        let mut seed_val = 0u64;
        if let Some((cfg, seed)) = sample {
            cfg_row = [
                cfg.temp,
                cfg.top_p,
                cfg.min_p,
                crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k),
            ];
            seed_val = inkling_sample_seed(seed, 0);
        }
        self.scratch
            .d_sample_temps
            .write_async(0, bytemuck::cast_slice(&cfg_row), &self.stream)?;
        self.scratch
            .d_sample_seeds
            .write_async(0, &seed_val.to_le_bytes(), &self.stream)?;
        let vocab = self.cfg.vocab_size as usize;
        let mut sa = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr() + (row_idx * vocab * 4) as u64,
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.d_sample_ids.ptr(),
            temp_ptr: self.scratch.d_sample_temps.ptr(),
            rng_ptr: self.scratch.d_sample_seeds.ptr(),
            rows: 1,
            vocab_size: vocab as i32,
            unpadded_vocab: vocab as i32,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch(
                "ink2_sample_rows_f32",
                &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream),
                &mut sa,
            )?;
        }
        self.stream.synchronize()?;
        let mut out_i32 = [0i32; 1];
        self.scratch
            .d_sample_ids
            .read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        Ok(out_i32[0] as u32)
    }

    fn clone_mslot_kv(&mut self, dst_slot: usize, src_slot: usize) -> Result<()> {
        if dst_slot == src_slot {
            return Ok(());
        }
        {
            let ms = self.mslot.as_ref().expect("mslot");
            if ms.swa_slot_bytes > 0 {
                copy_dtod_async(
                    ms.d_swa_slots.ptr() + (dst_slot * ms.swa_slot_bytes) as u64,
                    ms.d_swa_slots.ptr() + (src_slot * ms.swa_slot_bytes) as u64,
                    ms.swa_slot_bytes,
                    &self.stream,
                )?;
            }
            if ms.page_bytes > 0 {
                let src_pages = &ms.slot_pages[src_slot];
                let dst_pages = &ms.slot_pages[dst_slot];
                ensure!(
                    src_pages.len() == dst_pages.len(),
                    "clone_mslot_kv page count mismatch: src={} dst={}",
                    src_pages.len(),
                    dst_pages.len()
                );
                for (&sp, &dp) in src_pages.iter().zip(dst_pages.iter()) {
                    copy_dtod_async(
                        ms.d_glob_pages.ptr() + (dp as usize * ms.page_bytes) as u64,
                        ms.d_glob_pages.ptr() + (sp as usize * ms.page_bytes) as u64,
                        ms.page_bytes,
                        &self.stream,
                    )?;
                }
            }
        }
        if let Some(ref mut df2) = self.dflash2.as_mut().filter(|d| d.has_mslot_pool()) {
            df2.clone_seq_slot(dst_slot, src_slot, &self.stream)?;
        }
        Ok(())
    }

    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)],
    ) -> Result<Vec<u32>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(self.tp.is_none(), "GlimmerCuda::prefill_ragged_slots requires TP=1");
        let (n_slots, slot_ctx_cap, swa_ring_len) = {
            let Some(ref ms) = self.mslot else {
                bail!("prefill_ragged_slots requires multi-slot GlimmerCuda (n_slots >= 2)");
            };
            (ms.n_slots, ms.slot_ctx_cap, ms.swa_ring_len)
        };
        let vocab = self.cfg.vocab_size as usize;
        let mut seen_slots = [false; GLIMMER_MAX_SLOTS];
        for &(sl, ids, _) in reqs {
            ensure!(sl < n_slots, "slot {sl} >= n_slots {n_slots}");
            ensure!(!seen_slots[sl], "duplicate slot {sl} in prefill_ragged_slots");
            seen_slots[sl] = true;
            ensure!(
                !ids.is_empty() && ids.len() <= slot_ctx_cap,
                "prompt len {} invalid for slot_ctx_cap {slot_ctx_cap}",
                ids.len()
            );
            for &id in ids {
                ensure!((id as usize) < vocab, "invalid token id {id} >= vocab {vocab}");
            }
        }

        // Atomic pre-check across the entire admission wave BEFORE freeing or allocating any page!
        {
            let ms = self.mslot.as_ref().expect("mslot");
            let reclaimable: usize = reqs.iter().map(|&(sl, _, _)| ms.slot_pages[sl].len()).sum();
            let total_needed: usize = reqs
                .iter()
                .map(|&(_, ids, _)| ids.len().div_ceil(GLIMMER_KV_PAGE_SIZE))
                .sum();
            let available = ms.free_pages.len() + reclaimable;
            ensure!(
                total_needed <= available,
                "GlimmerCuda Global KV page pool exhausted on prefill_ragged_slots: need {total_needed} page(s) ({} tok/page), available={available}/{}",
                GLIMMER_KV_PAGE_SIZE,
                ms.total_pages
            );
        }

        self.ctx.bind()?;
        if let Some(ref mut df2) = self.dflash2.as_mut().filter(|d| d.has_mslot_pool()) {
            for &(sl, _, _) in reqs {
                df2.reset_seq_slot(sl, &self.stream)?;
            }
        }
        {
            let thinking_open_batch = self.weights.w_output.rows >= 200_000
                && !reqs.is_empty()
                && reqs.iter().all(|&(_, ids, _)| {
                    ids.len() >= 2 && ids[ids.len() - 2] >= 200_000 && ids[ids.len() - 1] < 200_000
                });
            let ms = self.mslot.as_mut().expect("mslot");
            ms.last_avg_emit_x10 = if thinking_open_batch { 55 } else { 75 };
            ms.batch_locked_tree_v = if thinking_open_batch { 12 } else { 16 };
            let mp = ms.max_pages_per_slot;
            for &(sl, _, _) in reqs {
                ms.free_slot_pages_host(sl);
            }
            for &(sl, ids, _) in reqs {
                let want_pages = ids.len().div_ceil(GLIMMER_KV_PAGE_SIZE);
                let base = sl * mp;
                for lp in 0..want_pages {
                    let phys = ms.free_pages.pop().expect("prechecked free_pages");
                    ms.slot_pages[sl].push(phys);
                    ms.host_page_table[base + lp] = phys;
                }
                let slice = &ms.host_page_table[base..base + mp];
                ms.d_page_table
                    .write_async(base * 4, bytemuck::cast_slice(slice), &self.stream)?;
            }
            debug_assert_eq!(
                ms.free_pages.len() + ms.slot_pages.iter().map(Vec::len).sum::<usize>(),
                ms.total_pages
            );
        }

        let run_res: Result<Vec<u32>> = (|| {
            let mut first_toks = vec![0u32; reqs.len()];
            let mut groups: Vec<(&[u32], Vec<usize>)> = Vec::new();
            for (idx, &(_, ids, _)) in reqs.iter().enumerate() {
                if let Some(g) = groups.iter_mut().find(|(p, _)| *p == ids) {
                    g.1.push(idx);
                } else {
                    groups.push((ids, vec![idx]));
                }
            }

            let n_swa = self.cfg.n_swa as usize;
            let trunk_nvfp4_rep = self
                .weights
                .layers
                .first()
                .is_some_and(|l| l.w_o.nvfp4_rep_sm120);
            let short_pack_cap = if trunk_nvfp4_rep {
                let pack_base = if self.chunk <= 64 { 32usize } else { self.chunk };
                pack_base
                    .min(self.chunk)
                    .min(swa_ring_len)
                    .min(self.scratch.head_rows_cap)
                    .min(self.scratch.max_rows)
            } else {
                0
            };

            let mut done_group = vec![false; groups.len()];
            let mut row_slots_buf = Vec::new();
            let mut row_pos_buf = Vec::new();
            let mut row_toks_buf = Vec::new();

            // Pack multiple short distinct prompts (`<= 32` tokens total on `smallm` NVFP4) into one
            // ragged `(row_slots, row_positions)` wave with zero cross-row reduction-tree change!
            if short_pack_cap >= 2 {
                let mut gi = 0usize;
                while gi < groups.len() {
                    if done_group[gi] || groups[gi].0.len() > short_pack_cap {
                        gi += 1;
                        continue;
                    }
                    row_slots_buf.clear();
                    row_pos_buf.clear();
                    row_toks_buf.clear();
                    let mut packed: Vec<(usize, usize)> = Vec::new(); // (group_idx, last_row_idx)
                    let mut any_sampled = false;
                    for (gj, item) in groups.iter().enumerate().skip(gi) {
                        if done_group[gj]
                            || item.0.len() > short_pack_cap
                            || row_toks_buf.len() + item.0.len() > short_pack_cap
                        {
                            continue;
                        }
                        let lead_sl = reqs[item.1[0]].0;
                        row_slots_buf.extend(std::iter::repeat_n(lead_sl, item.0.len()));
                        row_pos_buf.extend(0..item.0.len());
                        row_toks_buf.extend_from_slice(item.0);
                        if item.1.iter().any(|&i| reqs[i].2.is_some_and(|(c, _)| c.temp > 0.0)) {
                            any_sampled = true;
                        }
                        packed.push((gj, row_toks_buf.len() - 1));
                    }
                    if packed.len() >= 2 {
                        let head = if any_sampled {
                            GlimmerHeadMode::AllLogitsScaled
                        } else {
                            GlimmerHeadMode::VerifyArgmaxAll
                        };
                        let has_df2_mslot = self.dflash2.as_ref().is_some_and(|d| d.has_mslot_pool());
                        self.enqueue_paged_batched_forward(
                            &row_slots_buf,
                            &row_pos_buf,
                            &row_toks_buf,
                            head,
                            has_df2_mslot,
                        )?;
                        if let Some(ref mut df2) = self.dflash2.as_mut().filter(|d| d.has_mslot_pool()) {
                            df2.commit_taps_paged_rows(
                                &self.kernels,
                                &self.stream,
                                self.scratch.d_taps_bf16.ptr(),
                                &row_slots_buf,
                                &row_pos_buf,
                                None,
                            )?;
                        }
                        let argmaxes = if !any_sampled {
                            Some(self.read_batched_argmax_ids(row_toks_buf.len())?)
                        } else {
                            None
                        };
                        let mut obs_toks = Vec::new();
                        for &(gj, last_row) in &packed {
                            done_group[gj] = true;
                            let (ids, ref idxs) = groups[gj];
                            let lead_sl = reqs[idxs[0]].0;
                            self.mslot.as_mut().expect("mslot").slot_pos[lead_sl] = ids.len();
                            for &dup_i in &idxs[1..] {
                                let dup_sl = reqs[dup_i].0;
                                self.clone_mslot_kv(dup_sl, lead_sl)?;
                                self.mslot.as_mut().expect("mslot").slot_pos[dup_sl] = ids.len();
                            }
                            obs_toks.extend_from_slice(ids);
                            if let Some(ref preds) = argmaxes {
                                let t0 = preds[last_row];
                                obs_toks.push(t0);
                                for &idx in idxs {
                                    first_toks[idx] = t0;
                                }
                            } else {
                                for &idx in idxs {
                                    let t0 = self.sample_single_logit_row_gpu(last_row, reqs[idx].2)?;
                                    obs_toks.push(t0);
                                    first_toks[idx] = t0;
                                }
                            }
                        }
                        if let Some(ref mut df2) = self.dflash2 {
                            df2.observe_tokens(
                                &self.kernels,
                                &self.stream,
                                self.weights.df2_target_w_out(),
                                &obs_toks,
                            )?;
                        }
                    }
                    gi += 1;
                }
            }

            let has_df2_mslot = self.dflash2.as_ref().is_some_and(|d| d.has_mslot_pool());
            let df2_win = self.dflash2.as_ref().map_or(0, |d| d.cfg.sliding_window);
            let tap_row_bytes = (self.target_layers.len() * (self.cfg.n_embd as usize) * 2) as u64;

            for (gi, (ids, idxs)) in groups.into_iter().enumerate() {
                if done_group[gi] {
                    continue;
                }
                let lead_i = idxs[0];
                let lead_sl = reqs[lead_i].0;
                let any_sampled = idxs
                    .iter()
                    .any(|&i| reqs[i].2.is_some_and(|(c, _)| c.temp > 0.0));
                let tail_start = if df2_win > 0 {
                    ids.len().saturating_sub(df2_win)
                } else {
                    0
                };

                let mut cur = 0usize;
                while cur < ids.len() {
                    let live_hist = cur.min(n_swa.saturating_sub(1));
                    let max_swa_span = swa_ring_len.saturating_sub(live_hist).max(1);
                    let take = (ids.len() - cur).min(self.chunk).min(max_swa_span);
                    let is_last = cur + take == ids.len();
                    let need_taps = has_df2_mslot && (cur + take > tail_start);
                    row_slots_buf.clear();
                    row_slots_buf.resize(take, lead_sl);
                    row_pos_buf.clear();
                    row_pos_buf.extend(cur..cur + take);
                    let head = if !is_last {
                        GlimmerHeadMode::None
                    } else if any_sampled {
                        GlimmerHeadMode::LastLogits
                    } else {
                        GlimmerHeadMode::LastArgmax
                    };
                    self.enqueue_paged_batched_forward(
                        &row_slots_buf,
                        &row_pos_buf,
                        &ids[cur..cur + take],
                        head,
                        need_taps,
                    )?;
                    if need_taps {
                        let skip = tail_start.saturating_sub(cur);
                        let tap_ptr = self.scratch.d_taps_bf16.ptr() + (skip as u64) * tap_row_bytes;
                        if let Some(ref mut df2) = self.dflash2 {
                            df2.commit_taps_paged_rows(
                                &self.kernels,
                                &self.stream,
                                tap_ptr,
                                &row_slots_buf[skip..take],
                                &row_pos_buf[skip..take],
                                None,
                            )?;
                        }
                    }
                    cur += take;
                }

                self.mslot.as_mut().expect("mslot").slot_pos[lead_sl] = ids.len();
                for &dup_i in &idxs[1..] {
                    let dup_sl = reqs[dup_i].0;
                    self.clone_mslot_kv(dup_sl, lead_sl)?;
                    self.mslot.as_mut().expect("mslot").slot_pos[dup_sl] = ids.len();
                }

                let mut obs_first = Vec::with_capacity(idxs.len());
                if !any_sampled {
                    let t0 = self.read_batched_argmax_ids(1)?[0];
                    obs_first.push(t0);
                    for &idx in &idxs {
                        first_toks[idx] = t0;
                    }
                } else {
                    for &idx in &idxs {
                        let t0 = self.sample_single_logit_row_gpu(0, reqs[idx].2)?;
                        obs_first.push(t0);
                        first_toks[idx] = t0;
                    }
                }
                if let Some(ref mut df2) = self.dflash2 {
                    let obs_tail = &ids[ids.len().saturating_sub(8192)..];
                    df2.observe_tokens(
                        &self.kernels,
                        &self.stream,
                        self.weights.df2_target_w_out(),
                        obs_tail,
                    )?;
                    df2.observe_tokens(
                        &self.kernels,
                        &self.stream,
                        self.weights.df2_target_w_out(),
                        &obs_first,
                    )?;
                }
            }
            Ok(first_toks)
        })();

        if run_res.is_err() {
            for &(sl, _, _) in reqs {
                let _ = self.reset_seq_slot(sl);
            }
        }
        run_res
    }

    pub fn step_batched_slots(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        let b = slot_ids.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let n_slots = self
            .mslot
            .as_ref()
            .map(|m| m.n_slots)
            .context("step_batched_slots requires multi-slot GlimmerCuda (n_slots >= 2)")?;
        ensure!(
            toks.len() == b && positions.len() == b && samples.len() == b && b <= n_slots,
            "step_batched_slots length mismatch or b={b} > n_slots={n_slots}"
        );
        let mut seen_slots = [false; GLIMMER_MAX_SLOTS];
        for &sl in slot_ids {
            ensure!(sl < n_slots, "slot {sl} >= n_slots {n_slots}");
            ensure!(!seen_slots[sl], "duplicate slot {sl} in step_batched_slots");
            seen_slots[sl] = true;
        }

        let all_greedy = samples.iter().all(|s| s.is_none_or(|(c, _)| c.temp <= 0.0));
        let head = if all_greedy {
            GlimmerHeadMode::VerifyArgmaxAll
        } else {
            GlimmerHeadMode::AllLogitsScaled
        };
        let record_taps = self.dflash2.as_ref().is_some_and(|d| d.has_mslot_pool());
        self.enqueue_paged_batched_forward(slot_ids, positions, toks, head, record_taps)?;
        if record_taps {
            if let Some(ref mut df2) = self.dflash2 {
                df2.commit_taps_paged_rows(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_taps_bf16.ptr(),
                    slot_ids,
                    positions,
                    None,
                )?;
            }
        }

        {
            let ms = self.mslot.as_mut().expect("mslot");
            for (&sl, &pos) in slot_ids.iter().zip(positions.iter()) {
                ms.slot_pos[sl] = pos + 1;
            }
        }

        let out = if all_greedy {
            self.read_batched_argmax_ids(b)?
        } else {
            self.sample_batched_rows_gpu(b, samples)?
        };
        if let Some(ref mut df2) = self.dflash2 {
            df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), toks)?;
            df2.observe_tokens(&self.kernels, &self.stream, self.weights.df2_target_w_out(), &out)?;
        }
        Ok(out)
    }

    fn select_batched_draft_w(&self, b: usize) -> usize {
        if b == 0 || !self.has_draft() {
            return 0;
        }
        let Some(ref df2) = self.dflash2 else {
            return 0;
        };
        if !df2.has_mslot_pool() {
            return 0;
        }
        let max_cfg_w = (self.n_draft + 1).min(df2.cfg.block_size).min(16);
        let max_m = self
            .scratch
            .head_rows_cap
            .min(self.scratch.max_rows)
            .min(df2.max_batch_rows());
        let cap_w = (max_m / b).min(max_cfg_w);
        if cap_w < 2 {
            return 0;
        }
        let env_w = std::env::var("LUNATIC_GLIMMER_BATCH_DRAFT_W")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&w| (2..=16).contains(&w));
        let default_w = if self.kernels.sm == Sm::Sm121a {
            let avg_x10 = self.mslot.as_ref().map_or(40, |ms| ms.last_avg_emit_x10);
            sm121a_batch_draft_w(b, avg_x10)
        } else if b <= 16 {
            16
        } else {
            8
        };
        let raw_w = env_w.unwrap_or(default_w).min(cap_w);
        if matches!(raw_w, 9..=15) && env_w.is_none() {
            8
        } else {
            raw_w
        }
    }

    fn select_batched_tree_v(&self, b: usize, draft_w: usize, all_greedy: bool) -> Option<usize> {
        if b == 0
            || !self.kernels.sm.has_imma_s8()
            || !matches!(draft_w, 8 | 16)
            || self.n_draft < draft_w - 1
            || self.tree_decode_nodes() == 0
            || env_flag("LUNATIC_NO_BATCH_TREE")
        {
            return None;
        }
        let df2_out_cap = self.dflash2.as_ref().map_or(0, |d| d.max_tree_batch_rows());
        let max_m = self
            .scratch
            .head_rows_cap
            .min(self.scratch.max_rows)
            .min(df2_out_cap);
        let max_v = if all_greedy { 32 } else { 16 };
        let cap_v = (max_m / b).min(max_v);
        if cap_v < 2 {
            return None;
        }
        let env_v = std::env::var("LUNATIC_GLIMMER_BATCH_TREE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| (2..=32).contains(&v));
        let want_v = env_v.unwrap_or_else(|| {
            if draft_w == 8 {
                8
            } else if b >= 8 && matches!(self.kernels.sm, Sm::Sm121a) {
                if env_flag("LUNATIC_NO_ADAPTIVE_TREE") {
                    12
                } else if let Some(ref ms) = self.mslot {
                    if ms.batch_locked_tree_v != 0 {
                        ms.batch_locked_tree_v as usize
                    } else {
                        16
                    }
                } else {
                    16
                }
            } else if b >= 3 {
                draft_w
            } else {
                let avg_x10 = self.mslot.as_ref().map_or(55, |ms| ms.last_avg_emit_x10);
                if matches!(self.kernels.sm, Sm::Sm121a)
                    && std::env::var("LUNATIC_GLIMMER_TREE").is_err()
                    && !env_flag("LUNATIC_NO_ADAPTIVE_TREE")
                    && avg_x10 >= 75
                {
                    16
                } else {
                    self.tree_decode_nodes().min(32)
                }
            }
        });
        Some(want_v.clamp(2, cap_v))
    }

    pub fn can_batched_spec(&self, slot_ids: &[usize], positions: &[usize]) -> bool {
        self.can_batched_spec_with_samples(slot_ids, positions, &[])
    }

    pub fn can_batched_spec_with_samples(
        &self,
        slot_ids: &[usize],
        positions: &[usize],
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> bool {
        if self.tp.is_some() || !self.has_draft() {
            return false;
        }
        let Some(ref ms) = self.mslot else {
            return false;
        };
        let Some(ref df2) = self.dflash2 else {
            return false;
        };
        let b = slot_ids.len();
        if b == 0
            || b > ms.n_slots
            || positions.len() != b
            || (!samples.is_empty() && samples.len() != b)
        {
            return false;
        }
        let w = self.select_batched_draft_w(b);
        if w < 2 {
            return false;
        }
        let all_greedy = samples.is_empty() || samples.iter().all(|s| s.is_none_or(|(c, _)| c.temp <= 0.0));
        let verify_w = self.select_batched_tree_v(b, w, all_greedy).unwrap_or(w);
        let n_swa = self.cfg.n_swa as usize;
        let mut seen = [false; GLIMMER_MAX_SLOTS];
        let mut needed_glob_pages = 0usize;
        for (&sl, &pos) in slot_ids.iter().zip(positions.iter()) {
            if sl >= ms.n_slots || seen[sl] || pos + verify_w > ms.slot_ctx_cap {
                return false;
            }
            seen[sl] = true;
            let max_swa_span = ms.swa_ring_len.saturating_sub(pos.min(n_swa.saturating_sub(1)));
            if verify_w > max_swa_span {
                return false;
            }
            let want_pages = (pos + verify_w).div_ceil(GLIMMER_KV_PAGE_SIZE);
            needed_glob_pages += want_pages.saturating_sub(ms.slot_pages[sl].len());
        }
        if needed_glob_pages > ms.free_pages.len() {
            return false;
        }
        if let Some((df2_free, _)) = df2.free_mslot_kv_pages()
            && df2.needed_mslot_pages_for_windows(slot_ids, positions, w) > df2_free
        {
            return false;
        }
        true
    }

    pub fn step_batched_spec_slots(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        let samples = vec![None; slot_ids.len()];
        self.step_batched_spec_slots_with_samples(slot_ids, toks, positions, &samples)
    }

    /// Single-wave multi-slot paged batched `DFlash-2` speculative step (`M = B * W <= 512`):
    /// - Runs 1 `[B * W]` `DFlash-2` forward pass + `B` parallel `16x16` Viterbi DP chains (`W in {8, 16}`),
    /// - Zero-sync pipelines candidate IDs directly into 1 `[B * W]` 52-layer target verification pass
    ///   recording `[B * W, 5, H]` `BF16` taps,
    /// - Verifies `T = 0` greedy slots via fused `NVFP4` argmax (`0` `d_logits` DRAM write when all slots are greedy!)
    ///   and `T > 0` sampled slots via exact on-GPU point-mass Leviathan/Chen speculative verification (`ink2_sample_rows_f32`),
    /// - Commits each slot's `1..=W` accepted taps into `GlimmerDFlash2Cuda` in 1 batched `w_fc` + `w_kv_commit` wave!
    pub fn last_batch_spec_used_tree(&self) -> bool {
        self.last_batch_tree
    }

    pub fn last_batch_spec_compacted_slots(&self) -> usize {
        self.last_batch_compacted
    }

    pub fn step_batched_spec_slots_with_samples(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<Vec<u32>>> {
        const SPEC_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;
        let b = slot_ids.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        ensure!(self.tp.is_none(), "step_batched_spec_slots_with_samples requires TP=1");
        let (n_slots, slot_ctx_cap, swa_ring_len) = {
            let ms = self
                .mslot
                .as_ref()
                .context("step_batched_spec_slots_with_samples requires multi-slot GlimmerCuda (n_slots >= 2)")?;
            (ms.n_slots, ms.slot_ctx_cap, ms.swa_ring_len)
        };
        ensure!(
            toks.len() == b && positions.len() == b && samples.len() == b && b <= n_slots,
            "step_batched_spec_slots_with_samples length mismatch or b={b} > n_slots={n_slots}"
        );
        let w = self.select_batched_draft_w(b);
        ensure!(w >= 2, "batched DFlash-2 speculative decoding unavailable for b={b}");
        let all_greedy = samples.iter().all(|s| s.is_none_or(|(c, _)| c.temp <= 0.0));
        let tree_v = self.select_batched_tree_v(b, w, all_greedy);
        let use_batch_tree = tree_v.is_some();
        let verify_w = tree_v.unwrap_or(w);

        let vocab = self.cfg.vocab_size as usize;
        let n_swa = self.cfg.n_swa as usize;
        let mut seen = [false; GLIMMER_MAX_SLOTS];
        for i in 0..b {
            let sl = slot_ids[i];
            let pos = positions[i];
            ensure!(sl < n_slots && !seen[sl], "invalid or duplicate slot {sl}");
            seen[sl] = true;
            ensure!((toks[i] as usize) < vocab, "invalid token {} >= vocab {vocab}", toks[i]);
            ensure!(
                pos + verify_w <= slot_ctx_cap,
                "slot {sl} pos {pos} + verify_w {verify_w} exceeds slot_ctx_cap {slot_ctx_cap}"
            );
            let max_swa_span = swa_ring_len.saturating_sub(pos.min(n_swa.saturating_sub(1)));
            ensure!(verify_w <= max_swa_span, "verify_w={verify_w} exceeds SWA disjointness margin {max_swa_span}");
        }

        let total_m = b * verify_w;
        let mut row_slots = Vec::with_capacity(total_m);
        let mut row_positions = Vec::with_capacity(total_m);
        for (&sl, &p0) in slot_ids.iter().zip(positions.iter()) {
            for wi in 0..verify_w {
                row_slots.push(sl);
                row_positions.push(p0 + wi);
            }
        }

        {
            let df2 = self.dflash2.as_ref().context("DFlash-2 drafter missing")?;
            if let Some((df2_free, df2_tot)) = df2.free_mslot_kv_pages() {
                let needed_df2 = df2.needed_mslot_pages_for_windows(slot_ids, positions, w);
                ensure!(
                    needed_df2 <= df2_free,
                    "GlimmerDFlash2 draft KV page pool exhausted: need {needed_df2}, free={df2_free}/{df2_tot}"
                );
            }
        }

        let max_pos = self.ensure_mslot_pages_for_rows(&row_slots, &row_positions)?;
        self.ctx.bind()?;

        self.last_batch_tree = use_batch_tree;
        self.last_batch_compacted = 0;
        let row_tree_masks_ptr = if use_batch_tree {
            self.mslot.as_ref().expect("mslot").d_row_tree_masks.ptr()
        } else {
            0
        };

        // 1. Batched DFlash-2 proposal (`[B * W]` draft -> `[B * verify_w]` trees or Viterbi chains, no CPU sync):
        let d_cand_ptr = if use_batch_tree {
            self.dflash2
                .as_mut()
                .context("DFlash-2 drafter missing")?
                .enqueue_propose_tree_batch(
                    &self.kernels,
                    &self.stream,
                    &self.weights.embed_w,
                    self.weights.df2_target_w_out(),
                    slot_ids,
                    toks,
                    positions,
                    w,
                    verify_w,
                    row_tree_masks_ptr,
                )?
        } else {
            self.dflash2
                .as_mut()
                .context("DFlash-2 drafter missing")?
                .enqueue_propose_viterbi_batch(
                    &self.kernels,
                    &self.stream,
                    &self.weights.embed_w,
                    &self.weights.df2_target_w_out(),
                    slot_ids,
                    toks,
                    positions,
                    w,
                )?
        };

        // 2. Zero-sync pipeline `d_cand_ptr -> d_tokens` + 52-layer `[B * verify_w]` target verification:
        copy_dtod_async(self.scratch.d_tokens.ptr(), d_cand_ptr, total_m * 4, &self.stream)?;
        let sl_i32: Vec<i32> = row_slots.iter().map(|&s| s as i32).collect();
        let pos_i32: Vec<i32> = row_positions.iter().map(|&p| p as i32).collect();
        {
            let ms = self.mslot.as_ref().expect("mslot");
            ms.d_row_slots
                .write_async(0, bytemuck::cast_slice(&sl_i32), &self.stream)?;
            ms.d_row_positions
                .write_async(0, bytemuck::cast_slice(&pos_i32), &self.stream)?;
        }
        let head = if all_greedy {
            GlimmerHeadMode::VerifyArgmaxAll
        } else {
            GlimmerHeadMode::AllLogitsScaled
        };
        {
            let group = (self.local().nh(&self.cfg) / self.local().nkv(&self.cfg).max(1)).max(1);
            let max_rpc = (64 / group).clamp(1, 4);
            let mut rows_per_cta = 1usize;
            for r in (2..=max_rpc).rev() {
                if verify_w.is_multiple_of(r) {
                    rows_per_cta = r;
                    break;
                }
            }
            let ms = self.mslot.as_ref().expect("mslot");
            self.launch_trunk_body_core(
                total_m,
                head,
                true,
                0,
                0,
                0,
                &[],
                Some((ms, max_pos, row_tree_masks_ptr, rows_per_cta)),
            )?;
        }

        // 3. Read `[B * verify_w]` verified tokens (single GPU-CPU sync!) + proposed trees/chains:
        let preds = if all_greedy {
            self.read_batched_argmax_ids(total_m)?
        } else if use_batch_tree {
            self.sample_batched_tree_rows_gpu(b, verify_w, samples, row_tree_masks_ptr, SPEC_SEED_STEP)?
        } else {
            let mut row_samples = Vec::with_capacity(total_m);
            for &samp in samples {
                for wi in 0..verify_w {
                    row_samples.push(samp.map(|(cfg, base_seed)| {
                        (cfg, base_seed.wrapping_add((wi as u64).wrapping_mul(SPEC_SEED_STEP)))
                    }));
                }
            }
            self.sample_batched_rows_gpu(total_m, &row_samples)?
        };
        let mut cand_flat = Vec::new();
        let mut parents_flat = Vec::new();
        if use_batch_tree {
            self.dflash2
                .as_ref()
                .expect("dflash2")
                .read_proposed_tree_batch(total_m, &mut cand_flat, &mut parents_flat)?;
        } else {
            self.dflash2
                .as_ref()
                .expect("dflash2")
                .read_proposed_batch_flat(total_m, &mut cand_flat)?;
        }

        // 4. Per-slot acceptance, paged tree KV compaction, & single batched DFlash-2 tap commit:
        let prop_n = w - 1;
        let mut out_vecs = Vec::with_capacity(b);
        let mut commit_slots = Vec::with_capacity(b * w);
        let mut commit_pos = Vec::with_capacity(b * w);
        let mut commit_src_rows = Vec::with_capacity(b * w);
        let mut obs_toks = Vec::with_capacity(b * (w + 1));
        let mut compact_recs: Vec<GlimmerPagedTreeCompactRec> = Vec::new();

        if use_batch_tree {
            let max_depth = prop_n.min(15);
            for bi in 0..b {
                let base = bi * verify_w;
                let sl = slot_ids[bi];
                let p0 = positions[bi];
                let mut path = [0usize; 32];
                let mut n = 0usize;
                for wi in 1..verify_w {
                    let prev = path[n];
                    if parents_flat[base + wi] as usize != prev {
                        continue;
                    }
                    if preds[base + prev] == cand_flat[base + wi] && n < max_depth {
                        n += 1;
                        path[n] = wi;
                    }
                }
                let bonus = preds[base + path[n]];
                let kv_consumed = 1 + n;

                let mut emitted = Vec::with_capacity(kv_consumed);
                for &wi in &path[1..kv_consumed] {
                    emitted.push(cand_flat[base + wi]);
                }
                emitted.push(bonus);
                out_vecs.push(emitted);

                for (k, &wi) in path[..kv_consumed].iter().enumerate() {
                    let tk = cand_flat[base + wi];
                    commit_slots.push(sl);
                    commit_pos.push(p0 + k);
                    commit_src_rows.push((base + wi) as i32);
                    obs_toks.push(tk);
                }
                obs_toks.push(bonus);

                if (0..kv_consumed).any(|r| path[r] != r) {
                    let mut packed_lo = 0u64;
                    let mut packed_hi = 0u64;
                    for (r, &wi) in path[..kv_consumed].iter().enumerate() {
                        packed_lo |= ((wi as u64) & 15u64) << (4 * r);
                        packed_hi |= (((wi as u64) >> 4) & 15u64) << (4 * r);
                    }
                    compact_recs.push(GlimmerPagedTreeCompactRec {
                        slot_id: sl as i32,
                        p0: p0 as i32,
                        count: kv_consumed as i32,
                        _pad: 0,
                        packed_lo,
                        packed_hi,
                    });
                }
            }
            if !compact_recs.is_empty() {
                self.last_batch_compacted = compact_recs.len();
                let ms = self.mslot.as_ref().expect("mslot");
                ms.d_tree_compact_recs
                    .write_async(0, bytemuck::cast_slice(&compact_recs), &self.stream)?;
                let nkv = self.local().nkv(&self.cfg);
                let n_swa_l = self.cfg.n_swa_layers();
                let n_glob_l = self.cfg.n_global_layers();
                let mut ca = GlimmerDf2Args {
                    p0: ms.d_swa_slots.ptr(),
                    p1: ms.d_glob_pages.ptr(),
                    p2: ms.d_page_table.ptr(),
                    p3: ms.d_tree_compact_recs.ptr(),
                    i0: compact_recs.len() as i32,
                    i1: n_swa_l as i32,
                    i2: n_glob_l as i32,
                    i3: nkv as i32,
                    i4: ms.swa_ring_len as i32,
                    i5: ms.max_pages_per_slot as i32,
                    f0: if self.glob_kv_q8 { 1.0 } else { 0.0 },
                    ..Default::default()
                };
                let grid_x = ((n_swa_l + n_glob_l) * nkv) as u32;
                if grid_x > 0 {
                    unsafe {
                        self.kernels.launch(
                            "gl_commit_path_paged_batched",
                            &LaunchConfig::new([grid_x, compact_recs.len() as u32, 1], [512, 1, 1], &self.stream),
                            &mut ca,
                        )?;
                    }
                }
            }
        } else {
            for bi in 0..b {
                let base = bi * w;
                let sl = slot_ids[bi];
                let p0 = positions[bi];
                let mut acc = 0usize;
                while acc < prop_n && preds[base + acc] == cand_flat[base + acc + 1] {
                    acc += 1;
                }
                let bonus = preds[base + acc];
                let kv_consumed = 1 + acc;

                let mut emitted = Vec::with_capacity(kv_consumed);
                emitted.extend_from_slice(&cand_flat[base + 1..base + 1 + acc]);
                emitted.push(bonus);
                out_vecs.push(emitted);

                for k in 0..kv_consumed {
                    commit_slots.push(sl);
                    commit_pos.push(p0 + k);
                    commit_src_rows.push((base + k) as i32);
                }
                obs_toks.extend_from_slice(&cand_flat[base..base + kv_consumed]);
                obs_toks.push(bonus);
            }
        }

        if let Some(ref mut df2) = self.dflash2 {
            df2.commit_taps_paged_rows(
                &self.kernels,
                &self.stream,
                self.scratch.d_taps_bf16.ptr(),
                &commit_slots,
                &commit_pos,
                Some(&commit_src_rows),
            )?;
            df2.observe_tokens(
                &self.kernels,
                &self.stream,
                self.weights.df2_target_w_out(),
                &obs_toks,
            )?;
        }

        {
            let ms = self.mslot.as_mut().expect("mslot");
            let mut tot_emit = 0usize;
            for (bi, emitted) in out_vecs.iter().enumerate() {
                ms.slot_pos[slot_ids[bi]] = positions[bi] + emitted.len();
                tot_emit += emitted.len();
            }
            let cur_x10 = ((tot_emit * 10) / b.max(1)) as u32;
            ms.last_avg_emit_x10 = (ms.last_avg_emit_x10 * 3 + cur_x10) / 4;
        }

        Ok(out_vecs)
    }

    /// Batched multi-slot multi-token (`M = sum_i windows[i].len()`, e.g. `B * W`) target greedy
    /// verification pass: row `(bi, wi)` writes & causally attends to `base_positions[bi] + wi` of
    /// `slot_ids[bi]` with zero cross-slot or future-token (`wj > wi`) leakage.
    pub fn verify_batched_slot_windows_greedy(
        &mut self,
        slot_ids: &[usize],
        base_positions: &[usize],
        windows: &[&[u32]],
    ) -> Result<Vec<Vec<u32>>> {
        let b = slot_ids.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let n_slots = self
            .mslot
            .as_ref()
            .map(|m| m.n_slots)
            .context("verify_batched_slot_windows_greedy requires multi-slot GlimmerCuda (n_slots >= 2)")?;
        ensure!(
            base_positions.len() == b && windows.len() == b && b <= n_slots,
            "verify_batched_slot_windows_greedy length mismatch or b={b} > n_slots={n_slots}"
        );
        let n_swa = self.cfg.n_swa as usize;
        let swa_ring_len = self.mslot.as_ref().expect("mslot").swa_ring_len;
        let mut seen_slots = [false; GLIMMER_MAX_SLOTS];
        let mut total_m = 0usize;
        for i in 0..b {
            let sl = slot_ids[i];
            let w = windows[i].len();
            ensure!(sl < n_slots, "slot {sl} >= n_slots {n_slots}");
            ensure!(!seen_slots[sl], "duplicate slot {sl} in verify_batched_slot_windows_greedy");
            seen_slots[sl] = true;
            ensure!(w > 0, "empty window for slot {sl}");
            let max_swa_span = swa_ring_len.saturating_sub(base_positions[i].min(n_swa.saturating_sub(1)));
            ensure!(
                w <= max_swa_span,
                "window len {w} exceeds SWA disjointness margin {max_swa_span} at pos {}",
                base_positions[i]
            );
            total_m += w;
        }

        let mut row_slots = Vec::with_capacity(total_m);
        let mut row_positions = Vec::with_capacity(total_m);
        let mut row_toks = Vec::with_capacity(total_m);
        for i in 0..b {
            let sl = slot_ids[i];
            let p0 = base_positions[i];
            for (wi, &tok) in windows[i].iter().enumerate() {
                row_slots.push(sl);
                row_positions.push(p0 + wi);
                row_toks.push(tok);
            }
        }

        let record_taps = self.dflash2.is_some();
        self.enqueue_paged_batched_forward(
            &row_slots,
            &row_positions,
            &row_toks,
            GlimmerHeadMode::VerifyArgmaxAll,
            record_taps,
        )?;
        let flat = self.read_batched_argmax_ids(total_m)?;
        let mut out = Vec::with_capacity(b);
        let mut off = 0usize;
        for win in windows {
            let w = win.len();
            out.push(flat[off..off + w].to_vec());
            off += w;
        }
        Ok(out)
    }
}

/// Rank 1 worker event loop for [`ClusterEngineKind::GlimmerGeneral`] (`GlimmerCuda` over RDMA `TP=2`).
pub(crate) fn run_glimmer_general_worker(
    hs: ClusterHandshake,
    mut conn: ClusterConn,
    device: usize,
) -> Result<()> {
    let opts: GlGeneralClusterOpts = serde_json::from_str(&hs.opts_json)
        .context("parse GlimmerGeneral cluster opts")?;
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
                other => bail!("GlimmerGeneral worker expected RdmaExchange, got {other:?}"),
            }
        },
    )?;
    for ep in &mut comm.endpoints {
        ep.dma_min_bytes = opts.dma_min_bytes;
    }
    let comm = Arc::new(comm);
    let ep1 = comm.endpoints[1].clone();

    // Receive `(force_slots, force_glob_q8)` from Rank 0 so KV layout matches Rank 0 exactly.
    let (force_slots, force_glob_q8) = {
        let (cmd, _): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
        match cmd {
            ClusterCmd::Rpc { op, payload_json } if op == "gl_init" => {
                let v: serde_json::Value = serde_json::from_str(&payload_json)?;
                let fs = v.get("force_slots").and_then(|n| n.as_u64()).unwrap_or(1) as usize;
                let fq = v.get("force_glob_q8").and_then(|b| b.as_bool()).unwrap_or(false);
                (fs, fq)
            }
            other => bail!("GlimmerGeneral worker expected gl_init, got {other:?}"),
        }
    };

    let watch_stream = conn.try_clone_stream()?;
    let conn = Arc::new(Mutex::new(conn));
    let vocab_gather = GlVocabGather::new_cluster_worker(Arc::clone(&conn), Arc::clone(&comm));

    let init_res: Result<GlimmerCuda> = (|| {
        let model_path = std::path::Path::new(&hs.model_path);
        let (g, sc) = if model_path.is_dir() {
            crate::glimmer_hf::open_or_build_glimmer_hf_cache(model_path, opts.hf_bf16)?
        } else {
            let g = Gguf::open(model_path)?;
            let sc_path = model_path.with_extension("qsc");
            let sc = match Sidecar::open(&sc_path) {
                Ok(s) if !s.needs_rebuild(&g) && s.header().align >= 4096 => s,
                _ => {
                    sidecar::build(&g, &sc_path, 4096)?;
                    Sidecar::open(&sc_path)?
                }
            };
            (g, sc)
        };
        let mut r1 = GlimmerCuda::open_on_device_tp(
            dev,
            &g,
            &sc,
            hs.ctx_len,
            opts.eff_chunk,
            opts.kv_bf16,
            None,
            0,
            Some(GlTpState {
                local: GlLocal::new(1, 2),
                ep: ep1,
                syncs_per_step: opts.syncs_per_step,
                vocab_gather,
                _comm_keepalive: Arc::clone(&comm),
            }),
            Some((force_slots, force_glob_q8)),
            1,
        )?;
        if model_path.is_dir() {
            r1.load_hf_input_scales(model_path);
        }
        g.advise_dontneed();
        sc.advise_dontneed_all();
        Ok(r1)
    })();

    let mut r1 = match init_res {
        Ok(r) => {
            let payload = serde_json::json!({
                "dev_name": r.device_name(),
                "vram_bytes": r.vram_used_bytes(),
            })
            .to_string();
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
        "glimmer-r1",
    )?;

    let rx_seq = AtomicU64::new(0);
    let ack_seq = AtomicU64::new(0);

    loop {
        let raw = match gl_mb_recv_framed(&mailbox, &rx_seq, &ack_seq) {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) {
                    break;
                }
                return Err(e);
            }
        };
        comm.wake_rdma();
        let (cmd, want_ack) = decode_gl_cmd(&raw)?;
        let res: Result<()> = match cmd {
            GlDecodedCmd::Shutdown => break,
            GlDecodedCmd::Reset => r1.reset(),
            GlDecodedCmd::SavePrefix { ephemeral, min_len } => {
                r1.save_prefix_ckpt_with_policy(ephemeral, min_len)
            }
            GlDecodedCmd::RestorePrefix { prompt, allow_exact } => {
                r1.restore_prefix_inner(&prompt, allow_exact).map(|_| ())
            }
            GlDecodedCmd::RewindZero => r1.rewind_to_zero_local(),
            GlDecodedCmd::TruncateKvHist { len } => {
                if r1.gpu_kv_tokens.len() > len {
                    r1.gpu_kv_tokens.truncate(len);
                    r1.gpu_kv_mm_digests.truncate(len);
                }
                r1.clamp_mxfp8_shadow(len);
                Ok(())
            }
            GlDecodedCmd::StashChatGlob { pfx, max_dirty } => {
                r1.stash_warm_chat_glob_local(&pfx, max_dirty)
            }
            GlDecodedCmd::PopChatGlob => r1.pop_stashed_chat_glob_local(),
            GlDecodedCmd::Prefill {
                prompt,
                want_last_logits,
                df2_win,
            } => r1.prefill_worker_rank1(&prompt, want_last_logits, df2_win),
            GlDecodedCmd::AdvanceM1 {
                tok,
                pos,
                want_logits,
            } => (|| {
                let _ = r1.advance_m1(tok, pos, want_logits)?;
                if want_logits {
                    let _ = r1.read_logits_rows(1)?;
                }
                Ok(())
            })(),
            GlDecodedCmd::VerifyTree {
                toks,
                pos0,
                parents,
            } => r1.verify_tree_greedy(&toks, pos0, &parents).map(|_| ()),
            GlDecodedCmd::VerifyBatchGreedy { toks, pos0 } => {
                r1.verify_batch_greedy(&toks, pos0).map(|_| ())
            }
            GlDecodedCmd::VerifyBatchLogits { toks, pos0 } => {
                r1.verify_batch_logits(&toks, pos0).map(|_| ())
            }
            GlDecodedCmd::CompactTree { pos, path, count } => {
                r1.compact_tree_path(pos, &path, count)
            }
            GlDecodedCmd::CommitHist { cur_pos, slice } => {
                r1.commit_hist_local(cur_pos, &slice);
                Ok(())
            }
        };

        if want_ack {
            let a = ack_seq.fetch_add(1, Ordering::AcqRel) + 1;
            match res {
                Ok(()) => {
                    let _ = mailbox.send_bytes(a, &[0u8]);
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    let mut reply = Vec::with_capacity(1 + msg.len().min(4000));
                    reply.push(1u8);
                    reply.extend_from_slice(&msg.as_bytes()[..msg.len().min(4000)]);
                    let _ = mailbox.send_bytes(a, &reply);
                    eprintln!("GlimmerCuda cluster rank 1 error: {msg}");
                    break;
                }
            }
        } else if let Err(e) = res {
            eprintln!("GlimmerCuda cluster rank 1 error: {e:#}");
            mailbox.abort();
            comm.abort_rdma();
            break;
        }
    }

    // Wait for graceful TCP Shutdown command from Rank 0 so synchronous teardown gets ShutdownAck.
    peer_watch.stop_and_join();
    if let Ok(mut c) = conn.lock() {
        let _ = c.set_read_timeout(Some(std::time::Duration::from_secs(2)));
        if let Ok((ClusterCmd::Shutdown, _)) = c.recv_frame::<ClusterCmd>() {
            let _ = c.send_frame(&ClusterAck::ShutdownAck, &[]);
        }
    }
    mailbox.abort();
    comm.abort_rdma();
    Ok(())
}

/// GB10 (`Sm121a`) batched DFlash-2 draft width for `b` live slots. Keeps `B * W` on the
/// 48-SM Tensor-Core arithmetic ridge (`M = 32..256`): `B <= 16` drafts `W = 16` (`M <= 256`,
/// the top of the ridge, twice the tokens per verify); `17 <= B <= 32` drops to `W = 8` while
/// per-slot emission stays high (`avg_x10 >= 26`); wider batches and low acceptance use `W = 4`.
fn sm121a_batch_draft_w(b: usize, avg_x10: u32) -> usize {
    if b <= 16 {
        16
    } else if b <= 32 && avg_x10 >= 26 {
        8
    } else {
        4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm121a_draft_width_rides_the_tensor_core_ridge() {
        // Every `B <= 16` keeps `[B * W]` in `16..=256`: one `M = 256` verify at `B = 16` instead
        // of two `M = 128` rounds.
        for b in [1usize, 2, 8, 16] {
            assert_eq!(sm121a_batch_draft_w(b, 40), 16);
            assert_eq!(sm121a_batch_draft_w(b, 0), 16, "cold start must not shrink W");
        }
        assert_eq!(sm121a_batch_draft_w(17, 26), 8);
        assert_eq!(sm121a_batch_draft_w(32, 40), 8);
        assert_eq!(sm121a_batch_draft_w(17, 25), 4, "low acceptance narrows the draft");
        assert_eq!(sm121a_batch_draft_w(64, 40), 4, "B > 32 never widens past W = 4");
        assert_eq!(sm121a_batch_draft_w(64, 0), 4);
    }

    #[test]
    fn glimmer_tp2_local_dims_partition_nvfp4() {
        let cfg = GlimmerConfig {
            n_layer: 52,
            n_embd: 6656,
            n_ff: 19968,
            n_head: 32,
            n_kv: 2,
            head_dim: 128,
            rms_eps: 1e-5,
            post_norm_eps: 1e-5,
            rope_base: 10000.0,
            n_swa: 2048,
            max_ctx: 131072,
            vocab_size: 202048,
            logit_scale: 1.0,
            final_logit_softcapping: 30.0,
            is_swa: vec![true; 52],
            use_rope: vec![true; 52],
        };
        let l0 = GlLocal::new(0, 2);
        let l1 = GlLocal::new(1, 2);
        assert_eq!(l0.nh(&cfg), 16);
        assert_eq!(l0.nkv(&cfg), 1);
        assert_eq!(l0.n_ff(&cfg), 9984);
        assert_eq!(l0.n_ff(&cfg) % 128, 0);
        assert_eq!(l0.vocab_range(&cfg), (0, 101024));
        assert_eq!(l1.vocab_range(&cfg), (101024, 101024));
        assert_eq!(l0.vocab_range(&cfg).1 % 32, 0);
    }
}
