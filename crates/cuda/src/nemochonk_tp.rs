//! Tensor-parallel (`TP=2` / `TP=4`) sharding and multi-rank launcher for
//! `NemoChonk-Nano-95B-A7B` (`nemochonk`) CUDA.
//!
//! Sharding strategy (replicated activations, Megatron-style column/row splits + head/expert splits):
//! - GDP linear-attention heads (`gdp_v_heads == gdp_qk_heads`) are split across ranks. Each rank
//!   keeps its local `[q|k|v]` conv/recurrent state and projects `wo` back to full `dim` with an
//!   exact BF16 AllReduce.
//! - DSA attention Q heads (`n_heads`) are split across ranks; the single MQA KV head and the
//!   small replicated indexer compute full scores/top-k identically on every rank and each rank
//!   writes the same KV/indexer cache rows. `wo` is row-parallel with one BF16 AllReduce.
//! - Dense FFN / shared-expert `w1` is column-parallel (hidden split) and `w2` row-parallel,
//!   summed across ranks with one BF16 AllReduce.
//! - Latent Shortcut-MoE weights split the `moe_expert_hidden_dim` dimension across ranks (each
//!   expert's `w1` rows and `w2` packed columns). Router logits + latent `z` are replicated; the
//!   per-rank latent partial sums are combined with a BF16 AllReduce then RMSNormed.
//! - `tok_embeddings`, `lm_head`, `gate_and_down`, `routed_expert_up_proj`, MTP fusion and all
//!   norm/connection weights stay replicated. Every rank therefore produces bit-identical
//!   logits/tokens without host-side token broadcasts.

use crate::nemochonk_config::NemoChonkConfig;
use anyhow::{ensure, Result};

/// Local slice of a `NemoChonkConfig` for one TP rank (`n_ranks == 1` is a plain TP=1 shard).
#[derive(Clone, Debug)]
pub struct NemoTpShard {
    pub rank: usize,
    pub n_ranks: usize,
    /// Local GDP attention head range (same count for Q/K/V heads; the kernels hard-code this).
    pub gdp_head0: usize,
    pub gdp_heads: usize,
    /// Local DSA query head range.
    pub dsa_head0: usize,
    pub dsa_heads: usize,
    /// Local routed-expert hidden slice (`w1` output rows, `w2` packed input columns).
    pub moe_hidden0: usize,
    pub moe_hidden: usize,
    /// Keep shared-expert FFNs replicated on every rank to remove their per-layer AllReduce.
    pub replicate_shared: bool,
    /// Vocabulary-parallel LM head: local row count and global row offset (`output.weight` rows).
    /// `local_vocab == 0` keeps the full LM head replicated on every rank.
    pub vocab_offset: usize,
    pub local_vocab: usize,
}

impl NemoTpShard {
    pub fn single() -> Self {
        Self {
            rank: 0,
            n_ranks: 1,
            gdp_head0: 0,
            gdp_heads: 0,
            dsa_head0: 0,
            dsa_heads: 0,
            moe_hidden0: 0,
            moe_hidden: 0,
            replicate_shared: false,
            vocab_offset: 0,
            local_vocab: 0,
        }
    }

    pub fn new(cfg: &NemoChonkConfig, rank: usize, n_ranks: usize) -> Result<Self> {
        ensure!(matches!(n_ranks, 1 | 2 | 4), "NemoChonk TP supports TP=1, TP=2 or TP=4 (got {n_ranks})");
        ensure!(rank < n_ranks, "invalid TP rank {rank}/{n_ranks}");
        if n_ranks == 1 {
            return Ok(Self {
                rank: 0,
                n_ranks: 1,
                gdp_head0: 0,
                gdp_heads: cfg.gdp_v_heads,
                dsa_head0: 0,
                dsa_heads: cfg.n_heads,
                moe_hidden0: 0,
                moe_hidden: cfg.moe_expert_hidden_dim,
                replicate_shared: false,
                vocab_offset: 0,
                local_vocab: 0,
            });
        }
        ensure!(
            cfg.gdp_qk_heads == cfg.gdp_v_heads,
            "NemoChonk TP requires gdp_qk_heads == gdp_v_heads (got {}/{}); GDP kernels use one shared head count",
            cfg.gdp_qk_heads,
            cfg.gdp_v_heads
        );
        ensure!(
            cfg.gdp_v_heads % n_ranks == 0,
            "NemoChonk TP={n_ranks} requires gdp_v_heads {} divisible by {n_ranks}",
            cfg.gdp_v_heads
        );
        ensure!(
            cfg.n_heads % n_ranks == 0,
            "NemoChonk TP={n_ranks} requires attention head count {} divisible by {n_ranks}",
            cfg.n_heads
        );
        ensure!(
            cfg.n_kv_heads == 1,
            "NemoChonk TP={n_ranks} requires the single MQA KV head (n_kv_heads=1, got {})",
            cfg.n_kv_heads
        );
        ensure!(
            cfg.moe_expert_hidden_dim % (n_ranks * 32) == 0,
            "NemoChonk TP={n_ranks} requires moe_expert_hidden_dim {} divisible by {} (64-bit MXFP4 scale groups)",
            cfg.moe_expert_hidden_dim,
            n_ranks * 32
        );
        ensure!(
            cfg.moe_latent_dim % 32 == 0,
            "NemoChonk TP requires moe_latent_dim {} divisible by 32",
            cfg.moe_latent_dim
        );
        if cfg.hidden_dim > 0 {
            ensure!(
                cfg.hidden_dim % (n_ranks * 32) == 0,
                "NemoChonk TP={n_ranks} requires hidden_dim {} divisible by {}",
                cfg.hidden_dim,
                n_ranks * 32
            );
        }
        let sh_hid = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
        if sh_hid > 0 {
            ensure!(
                sh_hid % (n_ranks * 32) == 0,
                "NemoChonk TP={n_ranks} requires shared expert hidden {} divisible by {}",
                sh_hid,
                n_ranks * 32
            );
        }
        let local_o_dim = (cfg.gdp_v_heads / n_ranks) * cfg.gdp_v_head_dim;
        ensure!(
            local_o_dim % 32 == 0,
            "NemoChonk TP={n_ranks} local GDP o_dim {local_o_dim} must be a multiple of 32"
        );
        let local_q_dim = (cfg.n_heads / n_ranks) * cfg.head_dim;
        ensure!(
            local_q_dim % 32 == 0,
            "NemoChonk TP={n_ranks} local DSA q_dim {local_q_dim} must be a multiple of 32"
        );
        ensure!(
            cfg.dim % 32 == 0,
            "NemoChonk TP requires hidden dim {} divisible by 32",
            cfg.dim
        );
        let gdp_heads = cfg.gdp_v_heads / n_ranks;
        let dsa_heads = cfg.n_heads / n_ranks;
        let moe_hidden = cfg.moe_expert_hidden_dim / n_ranks;
        // Vocabulary-parallel LM head: every rank must own a 16-row-aligned slice so the fused
        // per-tile argmax stage stays exact; otherwise keep the LM head replicated.
        let vocab_parallel = cfg.vocab_size.is_multiple_of(n_ranks * 16);
        let local_vocab = if vocab_parallel { cfg.vocab_size / n_ranks } else { 0 };
        Ok(Self {
            rank,
            n_ranks,
            gdp_head0: rank * gdp_heads,
            gdp_heads,
            dsa_head0: rank * dsa_heads,
            dsa_heads,
            moe_hidden0: rank * moe_hidden,
            moe_hidden,
            replicate_shared: false,
            vocab_offset: if vocab_parallel { rank * local_vocab } else { 0 },
            local_vocab,
        })
    }

    /// Rows of `output.weight` this rank stores: `(offset, len)`.
    pub fn lm_head_rows(&self, cfg: &NemoChonkConfig) -> (usize, usize) {
        if self.local_vocab > 0 {
            (self.vocab_offset, self.local_vocab)
        } else {
            (0, cfg.vocab_size)
        }
    }

    /// Sequence shard of the DSA indexer for decode/verify: `(key_offset, local_len, local_stride)`
    /// splits the `seq_cap` scored keys evenly (128-key aligned) across the ranks.
    pub fn dsa_seq_shard(&self, seq_cap: usize, max_ctx: usize) -> (usize, usize, usize) {
        let n = self.n_ranks.max(1);
        let stride = (max_ctx.div_ceil(n)).div_ceil(128) * 128 + 128;
        let size = (seq_cap.div_ceil(n)).div_ceil(128) * 128;
        (self.rank * size, size, stride)
    }

    /// Global vocab slice to scan for a vocab-capped argmax (MTP draft head uses the first rows).
    pub fn lm_head_cap_rows(&self, cfg: &NemoChonkConfig, vocab_cap: usize) -> (usize, usize) {
        let (off, len) = self.lm_head_rows(cfg);
        let cap = vocab_cap.min(cfg.vocab_size);
        let start = off.min(cap);
        let end = (off + len).min(cap);
        (start, end.saturating_sub(start))
    }

    #[inline]
    pub fn shared_inter(&self, cfg: &NemoChonkConfig) -> usize {
        let full = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
        if !self.is_tp() || self.replicate_shared {
            full
        } else {
            self.local_inter(full)
        }
    }

    pub fn with_replicate_shared(mut self, yes: bool) -> Self {
        self.replicate_shared = yes;
        self
    }

    #[inline]
    pub fn uses_shared_allreduce(&self) -> bool {
        self.is_tp() && !self.replicate_shared
    }

    /// Sharded shared experts reduce together with the routed latent in one fused AllReduce.
    #[inline]
    pub fn uses_fused_shared_ar(&self) -> bool {
        self.is_tp() && !self.replicate_shared
    }

    #[inline]
    pub fn is_tp(&self) -> bool {
        self.n_ranks > 1
    }

    #[inline]
    pub fn local_inter(&self, full: usize) -> usize {
        full / self.n_ranks.max(1)
    }

    pub fn validate(&self, cfg: &NemoChonkConfig) -> Result<()> {
        let expect = Self::new(cfg, self.rank, self.n_ranks)?;
        ensure!(
            expect.gdp_head0 == self.gdp_head0
                && expect.gdp_heads == self.gdp_heads
                && expect.dsa_head0 == self.dsa_head0
                && expect.dsa_heads == self.dsa_heads
                && expect.moe_hidden0 == self.moe_hidden0
                && expect.moe_hidden == self.moe_hidden,
            "NemoTpShard does not match config (rank {}/{})",
            self.rank,
            self.n_ranks
        );
        Ok(())
    }

    /// Local GDP projection row count/stride (matches the kernels' `H * (K + U*K + U*V + V + 1 + U)` layout).
    pub fn gdp_conv_dims(&self, cfg: &NemoChonkConfig) -> (usize, usize) {
        let h = self.gdp_heads;
        let q = h * cfg.gdp_qk_head_dim;
        let k = h * cfg.gdp_num_householder * cfg.gdp_qk_head_dim;
        let v = h * cfg.gdp_num_householder * cfg.gdp_v_head_dim;
        (h * cfg.gdp_v_head_dim, q + k + v)
    }
}

use crate::cluster::{
    ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind, ClusterHandshake, ClusterMaster,
    ClusterPeerLost, PeerSpec, DEFAULT_SHUTDOWN_TIMEOUT,
};
use crate::engine::{resolve_cluster_path, ClusterPeerWatch, TpTokenGate};
use crate::nemochonk_runner::{NemoChonkCuda, NemoRankOverrides};
use crate::rdma_proxy::RdmaMailbox;
use crate::runner::{CudaOpts, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{Context as CudaContext, Device, Kernels, Sm};
use crate::tp::{
    resolve_tp_devices, InklingTpComm, Tp2Comm, Tp4Comm, TpBulkMode, TpRankEndpoints,
    TP2_DEFAULT_SYNCS_PER_STEP,
};
use anyhow::{bail, Context};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct NemoClusterOpts {
    is_gguf: bool,
    load_mtp: bool,
    fp8_dense_in: bool,
    mxfp8_wo: bool,
    fp8_unembed: bool,
    fp8_mtp: bool,
    kv_fp8: bool,
    fp8_prefill_attn_auto: bool,
    adaptive_spec: bool,
    replicate_shared: bool,
    slot_stride_elems: usize,
    syncs_per_step: i32,
    ring_slots: usize,
    fixed_mtp_depth: Option<usize>,
    mtp_draft_vocab: usize,
}

impl NemoClusterOpts {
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
struct NemoWorkerReady {
    dev_name: String,
    has_draft: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct NemoWireSampleCfg {
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    presence_penalty: f32,
}

impl From<CudaSampleCfg> for NemoWireSampleCfg {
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

impl From<NemoWireSampleCfg> for CudaSampleCfg {
    fn from(c: NemoWireSampleCfg) -> Self {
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
enum NemoWireCmd {
    Reset,
    ResetSeqSlot { slot: usize },
    ClearPrefixCache,
    SetMtpDepth { depth: Option<usize> },
    PrimePrefix { prefix: Vec<u32> },
    Generate {
        prompt: Vec<u32>,
        max_new: usize,
        sample: Option<(NemoWireSampleCfg, u64)>,
        prediction: Option<Vec<u32>>,
        epoch: u64,
    },
    EvalLogits { ids: Vec<u32> },
    SeedSynthetic { active_len: usize, seed_tok: u32 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum NemoWireAck {
    Ok,
    Prefix(usize),
    Logits { offset: usize },
    Prompt(Vec<u32>),
}

enum NemoRank1Link {
    Local(Vec<TpWorker>),
    Remote {
        master: Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        next_epoch: AtomicU64,
        peer_watch: Option<ClusterPeerWatch>,
    },
}

/// Multi-rank (`TP=2` / `TP=4` local or 2-node RDMA `TP=2`) lockstep coordinator for `NemoChonkCuda`.
pub struct NemoChonkTp {
    pub rank0: NemoChonkCuda,
    pub cfg: NemoChonkConfig,
    pub tp_size: usize,
    peer: NemoRank1Link,
    dev_names: Vec<String>,
    comm: InklingTpComm,
}

struct TpWorker {
    rank: usize,
    cmd_tx: mpsc::SyncSender<TpCmd>,
    ack_rx: mpsc::Receiver<TpAck>,
    done_rx: mpsc::Receiver<()>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[derive(Clone)]
enum TpCmd {
    Shutdown,
    Reset,
    ResetSeqSlot(usize),
    ClearPrefixCache,
    SetMtpDepth(Option<usize>),
    PrimePrefix(Vec<u32>),
    Generate {
        prompt: Vec<u32>,
        max_new: usize,
        sample: Option<(CudaSampleCfg, u64)>,
        prediction: Option<Vec<u32>>,
        epoch: u64,
        gate: Arc<TpTokenGate>,
    },
    EvalLogits(Vec<u32>),
    SeedSynthetic { active_len: usize, seed_tok: u32 },
}

#[allow(dead_code)]
enum TpAck {
    Ok,
    Prefix(usize),
    Prompt(Vec<u32>),
    Logits(usize, Vec<f32>),
    Err(String),
}

fn open_nemo_tp_comm(
    devices: &[Device],
    max_rows: usize,
    max_hidden: usize,
    syncs_per_step: i32,
) -> Result<InklingTpComm> {
    match devices.len() {
        2 => {
            let d0 = devices[0];
            let d1 = devices[1];
            let ctx0 = CudaContext::primary(&d0)?;
            let sm0 = Sm::from_cc(d0.compute_capability()?);
            let k0 = Kernels::load_auto(&ctx0, sm0)?;
            let ctx1 = CudaContext::primary(&d1)?;
            let sm1 = Sm::from_cc(d1.compute_capability()?);
            let k1 = Kernels::load_auto(&ctx1, sm1)?;
            let mut c = Tp2Comm::open_auto(&ctx0, &ctx1, &k0, &k1, max_rows, max_hidden, syncs_per_step)?;
            // `open_auto` selects tuned big-prefill DMA (FP8 or BF16) while small decode stays
            // exact DirectPush; force exact push when requested.
            if std::env::var("LUNATIC_NEMO_TP_PUSH").ok().as_deref() == Some("1") {
                c.bulk_mode = TpBulkMode::DirectPush;
                for ep in &mut c.endpoints {
                    ep.bulk_mode = TpBulkMode::DirectPush;
                }
            }
            Ok(InklingTpComm::Tp2(Arc::new(c)))
        }
        4 => {
            let mut ctxs = Vec::with_capacity(4);
            for d in devices {
                ctxs.push(CudaContext::primary(d)?);
            }
            let mut c = Tp4Comm::open_auto([&ctxs[0], &ctxs[1], &ctxs[2], &ctxs[3]], max_rows, max_hidden, syncs_per_step)?;
            // Default is Copy-Engine HostDmaFp8 for large prefill payloads; decode/small payloads
            // automatically use exact DirectPush. `LUNATIC_NEMO_TP_PUSH=1` forces exact push.
            if std::env::var("LUNATIC_NEMO_TP_PUSH").ok().as_deref() == Some("1") {
                c.bulk_mode = TpBulkMode::DirectPush;
                for ep in &mut c.endpoints {
                    ep.bulk_mode = TpBulkMode::DirectPush;
                }
            }
            Ok(InklingTpComm::Tp4(Arc::new(c)))
        }
        n => bail!("NemoChonk TP supports 2 or 4 ranks (got {n})"),
    }
}

impl NemoChonkTp {
    pub fn open(
        dir: &Path,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let cfg = NemoChonkConfig::from_dir(dir)?;
        Self::open_cfg(dir, None, None, cfg, max_ctx, chunk_size, opts, tp_size, devices_spec)
    }

    /// Open a `nemochonk` GGUF + resident `.qsc` sidecar across `TP=2` / `TP=4` ranks.
    #[allow(clippy::too_many_arguments)]
    pub fn open_gguf(
        path: &Path,
        mtp: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let g = gguf::Gguf::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
        let cfg = NemoChonkConfig::from_gguf(&g)?;
        Self::open_cfg(path, Some(path), mtp, cfg, max_ctx, chunk_size, opts, tp_size, devices_spec)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_cfg(
        dir: &Path,
        gguf: Option<&Path>,
        mtp: Option<&Path>,
        cfg: NemoChonkConfig,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        ensure!(matches!(tp_size, 2 | 4), "NemoChonk TP supports TP=2 or TP=4 (got TP={tp_size})");
        let devices = resolve_tp_devices(tp_size, devices_spec)?;
        let max_ctx = max_ctx.max(64).min(cfg.max_position_embeddings);
        let chunk = chunk_size.max(16).min(max_ctx).max(4);
        let syncs_per_step = (2 * cfg.blocks.len() as i32 + 16).max(TP2_DEFAULT_SYNCS_PER_STEP);
        // Fused shared-expert + latent AllReduce payload is `[m, dim + latent]` per chunk.
        let max_hidden = cfg.dim + cfg.moe_latent_dim;
        let comm = open_nemo_tp_comm(&devices, chunk, max_hidden, syncs_per_step)?;
        let eps: Vec<TpRankEndpoints> = comm.endpoints();
        let min_total_gib = devices
            .iter()
            .filter_map(|d| d.total_mem().ok())
            .map(|b| b as f64 / (1u64 << 30) as f64)
            .fold(f64::INFINITY, f64::min);
        let _ = min_total_gib;
        // Shared experts are sharded by default and reduced together with the routed latent in one
        // fused AllReduce (1/4 of the per-token shared weight traffic, one collective per MoE layer).
        let replicate_shared = std::env::var("LUNATIC_NEMO_TP_REPLICATE_SHARED").ok().as_deref() == Some("1");
        let mut runners = Vec::with_capacity(tp_size);
        let mut dev_names = Vec::with_capacity(tp_size);
        for (r, dev) in devices.iter().enumerate() {
            let shard = NemoTpShard::new(&cfg, r, tp_size)?.with_replicate_shared(replicate_shared);
            let runner = match gguf {
                Some(path) => NemoChonkCuda::open_rank_gguf(path, mtp, max_ctx, chunk, opts, *dev, shard, Some(eps[r].clone())),
                None => NemoChonkCuda::open_rank(dir, max_ctx, chunk, opts, *dev, shard, Some(eps[r].clone())),
            }
            .with_context(|| format!("open NemoChonk TP rank {r}/{tp_size}"))?;
            dev_names.push(runner.device_name().to_string());
            runners.push(runner);
        }
        let rank0 = runners.remove(0);
        let mut workers = Vec::with_capacity(runners.len());
        for (i, mut runner) in runners.into_iter().enumerate() {
            let rank = i + 1;
            let (cmd_tx, cmd_rx) = mpsc::sync_channel::<TpCmd>(2);
            let (ack_tx, ack_rx) = mpsc::sync_channel::<TpAck>(2);
            let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
            let handle = std::thread::Builder::new()
                .name(format!("lunatic-nemochonk-tp{rank}"))
                .spawn(move || {
                    while let Ok(cmd) = cmd_rx.recv() {
                        let ack = match cmd {
                            TpCmd::Shutdown => break,
                            TpCmd::Reset => runner.reset().map(|()| TpAck::Ok),
                            TpCmd::ResetSeqSlot(s) => runner.reset_seq_slot(s).map(|()| TpAck::Ok),
                            TpCmd::ClearPrefixCache => {
                                runner.clear_prefix_cache();
                                Ok(TpAck::Ok)
                            }
                            TpCmd::SetMtpDepth(d) => {
                                runner.set_mtp_depth(d);
                                Ok(TpAck::Ok)
                            }
                            TpCmd::PrimePrefix(prefix) => runner.prime_prefix(&prefix).map(TpAck::Prefix),
                            TpCmd::Generate { prompt, max_new, sample, prediction, epoch: _, gate } => {
                                let sample_ref = sample.as_ref().map(|(c, s)| (c, *s));
                                let mut local_seq = 0u64;
                                let mut sink = |_tok: u32| -> bool {
                                    local_seq += 1;
                                    gate.wait(local_seq)
                                };
                                let res = if let Some(pred) = prediction.as_deref() {
                                    runner.chat_stream_with_prediction(&prompt, max_new, sample_ref, Some(pred), &mut sink)
                                } else {
                                    runner.generate_stream(&prompt, max_new, sample_ref, &mut sink)
                                };
                                res.map(|_| TpAck::Ok)
                            }
                            TpCmd::EvalLogits(ids) => runner.eval_logits(&ids).map(|v| TpAck::Logits(runner.lm_head_rows().0, v)),
                            TpCmd::SeedSynthetic { active_len, seed_tok } => {
                                runner.seed_synthetic_active_context(active_len, seed_tok).map(TpAck::Prompt)
                            }
                        }
                        .unwrap_or_else(|e| TpAck::Err(format!("{e:#}")));
                        if ack_tx.send(ack).is_err() {
                            break;
                        }
                    }
                    let _ = done_tx.send(());
                })
                .context("spawn NemoChonk TP worker")?;
            workers.push(TpWorker { rank, cmd_tx, ack_rx, done_rx, handle: Some(handle) });
        }
        // Ensure rank0's primary context is current on the caller thread.
        rank0.bind_context()?;
        Ok(Self { rank0, cfg, tp_size, peer: NemoRank1Link::Local(workers), dev_names, comm })
    }

    /// Open a two-node RoCEv2 RDMA `TP=2` NemoChonk engine (consolidated HF directory or GGUF + `.qsc`
    /// with optional external `mtp-*.gguf`), auto-spawning or connecting to Rank 1 on `peer`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        path: &Path,
        mtp: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let is_gguf = !path.is_dir();
        if is_gguf {
            ensure_gguf_qsc(path)?;
            if let Some(mp) = mtp {
                ensure_gguf_qsc(mp)?;
            }
        }
        let cfg = if is_gguf {
            let g = gguf::Gguf::open(path)
                .with_context(|| format!("open NemoChonk GGUF {}", path.display()))?;
            NemoChonkConfig::from_gguf(&g)?
        } else {
            NemoChonkConfig::from_dir(path)?
        };
        let devs = resolve_tp_devices(1, None)?;
        let dev0 = devs[0];
        let max_ctx = max_ctx.max(64).min(cfg.max_position_embeddings);
        let chunk = chunk_size.max(16).min(max_ctx).max(4);
        let syncs_per_step = (2 * cfg.blocks.len() as i32 + 16).max(TP2_DEFAULT_SYNCS_PER_STEP);
        let max_hidden = cfg.dim + cfg.moe_latent_dim;
        let slot_stride_elems = (chunk.max(16) * max_hidden.max(256)).next_multiple_of(128);
        let replicate_shared =
            std::env::var("LUNATIC_NEMO_TP_REPLICATE_SHARED").ok().as_deref() == Some("1");
        let ctx0 = CudaContext::primary(&dev0)?;
        let free0 = ctx0
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx0.mem_info().map(|(f, _)| f).unwrap_or(0));
        let ring_slots = if free0 >= 4 * (1usize << 30) {
            16
        } else if free0 >= 512 * (1usize << 20) {
            8
        } else {
            4
        };
        let fixed_mtp_depth = std::env::var("LUNATIC_MTP_DEPTH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&d| (1..=3).contains(&d));
        let mtp_draft_vocab = if crate::runner::env_flag("LUNATIC_MTP_FULL_VOCAB") {
            cfg.vocab_size
        } else {
            cfg.vocab_size.min(65_536)
        };

        let cluster_opts = NemoClusterOpts {
            is_gguf,
            load_mtp: opts.load_mtp,
            fp8_dense_in: opts.fp8_dense_in,
            mxfp8_wo: opts.mxfp8_wo,
            fp8_unembed: opts.fp8_unembed,
            fp8_mtp: opts.fp8_mtp,
            kv_fp8: opts.kv_fp8,
            fp8_prefill_attn_auto: opts.fp8_prefill_attn_auto,
            adaptive_spec: opts.adaptive_spec,
            replicate_shared,
            slot_stride_elems,
            syncs_per_step,
            ring_slots,
            fixed_mtp_depth,
            mtp_draft_vocab,
        };
        let abs_model = resolve_cluster_path(path)?;
        let abs_mtp = mtp.map(resolve_cluster_path).transpose()?;
        let hs = ClusterHandshake::new(
            ClusterEngineKind::NemoChonk,
            abs_model.to_string_lossy(),
            abs_mtp.as_ref().map(|p| p.to_string_lossy().into_owned()),
            None,
            max_ctx,
            chunk,
            if opts.load_mtp { 3 } else { 0 },
            serde_json::to_string(&cluster_opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm2, mailbox) = Tp2Comm::open_rdma_with_peer_ip(
            &ctx0,
            0,
            slot_stride_elems,
            syncs_per_step,
            peer_ip_hint,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        let comm2 = Arc::new(comm2);
        let ep0 = comm2.endpoints[0].clone();

        let shard0 = NemoTpShard::new(&cfg, 0, 2)?.with_replicate_shared(replicate_shared);
        let overrides = NemoRankOverrides {
            ring_slots: Some(ring_slots),
            fixed_mtp_depth: Some(fixed_mtp_depth),
            mtp_draft_vocab: Some(mtp_draft_vocab),
        };
        let r0_res = if is_gguf {
            NemoChonkCuda::open_rank_gguf_with_overrides(
                path,
                mtp,
                max_ctx,
                chunk,
                opts,
                dev0,
                shard0,
                Some(ep0),
                overrides,
            )
        } else {
            NemoChonkCuda::open_rank_with_overrides(
                path,
                max_ctx,
                chunk,
                opts,
                dev0,
                shard0,
                Some(ep0),
                overrides,
            )
        };
        let rank0 = match r0_res {
            Ok(r) => r,
            Err(e) => {
                mailbox.abort();
                comm2.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e).context("open NemoChonk cluster TP rank 0/2");
            }
        };

        let ready: NemoWorkerReady = match master.conn_mut().recv_frame::<ClusterAck>() {
            Ok((ClusterAck::Ok { payload_json }, _)) => {
                serde_json::from_str(&payload_json).context("decode NemoChonk worker ready payload")?
            }
            Ok((ClusterAck::Err { message }, _)) => {
                mailbox.abort();
                comm2.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("cluster Rank 1 NemoChonk load failed: {message}");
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
                return Err(e).context("wait for cluster Rank 1 NemoChonk load");
            }
        };
        if rank0.has_draft() != ready.has_draft {
            mailbox.abort();
            comm2.abort_rdma();
            master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            bail!(
                "cluster NemoChonk MTP mismatch between nodes: rank0 has_draft={} vs rank1 has_draft={}",
                rank0.has_draft(),
                ready.has_draft
            );
        }

        let dev_names = vec![rank0.device_name().to_string(), ready.dev_name];
        let watch_stream = master.conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start(
            watch_stream,
            Arc::clone(&comm2),
            Arc::clone(&mailbox),
            "nemochonk-rank0",
        )?;
        rank0.bind_context()?;
        Ok(Self {
            rank0,
            cfg,
            tp_size: 2,
            peer: NemoRank1Link::Remote {
                master: Mutex::new(master),
                mailbox,
                next_epoch: AtomicU64::new(1),
                peer_watch: Some(peer_watch),
            },
            dev_names,
            comm: InklingTpComm::Tp2(comm2),
        })
    }

    pub fn device_summary(&self) -> String {
        format!("TP={} ({}, {:?})", self.tp_size, self.dev_names.join(" + "), self.comm.mode())
    }

    #[inline]
    fn is_rdma_aborted(&self) -> bool {
        match &self.comm {
            InklingTpComm::Tp2(c) => c.rdma_proxy().is_some_and(|p| p.is_aborted()),
            InklingTpComm::Tp4(_) => false,
        }
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let detail = match &self.comm {
            InklingTpComm::Tp2(c) => c.rdma_proxy().and_then(|p| p.last_error()),
            InklingTpComm::Tp4(_) => None,
        }
        .unwrap_or_else(|| "RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(detail))
    }

    fn abort_remote_transport(&self) {
        if let NemoRank1Link::Remote { master, mailbox, .. } = &self.peer {
            mailbox.abort();
            if let InklingTpComm::Tp2(c) = &self.comm {
                c.abort_rdma();
            }
            if let Ok(mut m) = master.lock() {
                m.conn_mut().shutdown_both();
            }
        }
    }

    /// Gracefully shut down the remote cluster Rank 1 worker (no-op for local TP).
    pub fn shutdown_cluster(&mut self) {
        if let NemoRank1Link::Remote { master, mailbox, peer_watch, .. } = &mut self.peer {
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            if let InklingTpComm::Tp2(c) = &self.comm {
                c.abort_rdma();
            }
        }
    }

    fn next_gate(&self) -> (u64, Arc<TpTokenGate>) {
        match &self.peer {
            NemoRank1Link::Local(_) => (0, Arc::new(TpTokenGate::new())),
            NemoRank1Link::Remote { mailbox, next_epoch, .. } => {
                let ep = next_epoch.fetch_add(1, Ordering::AcqRel);
                (ep, Arc::new(TpTokenGate::new_remote(Arc::clone(mailbox), true, ep)))
            }
        }
    }

    fn send_peers(&self, cmd: TpCmd) -> Result<()> {
        match &self.peer {
            NemoRank1Link::Local(workers) => {
                let mut cmd = Some(cmd);
                for (i, w) in workers.iter().enumerate() {
                    let msg = if i + 1 == workers.len() {
                        cmd.take().unwrap()
                    } else {
                        cmd.as_ref().unwrap().clone()
                    };
                    w.cmd_tx
                        .send(msg)
                        .map_err(|_| anyhow::anyhow!("NemoChonk TP rank {} disconnected", w.rank))?;
                }
                Ok(())
            }
            NemoRank1Link::Remote { master, .. } => {
                let wire = match cmd {
                    TpCmd::Reset => NemoWireCmd::Reset,
                    TpCmd::ResetSeqSlot(slot) => NemoWireCmd::ResetSeqSlot { slot },
                    TpCmd::ClearPrefixCache => NemoWireCmd::ClearPrefixCache,
                    TpCmd::SetMtpDepth(depth) => NemoWireCmd::SetMtpDepth { depth },
                    TpCmd::PrimePrefix(prefix) => NemoWireCmd::PrimePrefix { prefix },
                    TpCmd::Generate { prompt, max_new, sample, prediction, epoch, gate: _ } => {
                        NemoWireCmd::Generate {
                            prompt,
                            max_new,
                            sample: sample.map(|(c, s)| (NemoWireSampleCfg::from(c), s)),
                            prediction,
                            epoch,
                        }
                    }
                    TpCmd::EvalLogits(ids) => NemoWireCmd::EvalLogits { ids },
                    TpCmd::SeedSynthetic { active_len, seed_tok } => {
                        NemoWireCmd::SeedSynthetic { active_len, seed_tok }
                    }
                    TpCmd::Shutdown => return Ok(()),
                };
                let payload_json = serde_json::to_string(&wire)?;
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("NemoChonk cluster master lock poisoned"))?;
                m.conn_mut().send_frame(
                    &ClusterCmd::Rpc {
                        op: "nemochonk".to_string(),
                        payload_json,
                    },
                    &[],
                )
            }
        }
    }

    fn wait_acks(&self) -> Result<Vec<TpAck>> {
        match &self.peer {
            NemoRank1Link::Local(workers) => {
                let mut out = Vec::with_capacity(workers.len());
                let mut first_err: Option<anyhow::Error> = None;
                for w in workers {
                    match w.ack_rx.recv() {
                        Ok(TpAck::Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!("NemoChonk TP rank {} error: {e}", w.rank));
                            }
                        }
                        Ok(a) => out.push(a),
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!("NemoChonk TP rank {} worker disconnected", w.rank));
                            }
                        }
                    }
                }
                match first_err {
                    Some(e) => Err(e),
                    None => Ok(out),
                }
            }
            NemoRank1Link::Remote { master, .. } => {
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("NemoChonk cluster master lock poisoned"))?;
                let (ack, blob): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let wa: NemoWireAck = serde_json::from_str(&payload_json)
                            .context("decode NemoChonk worker ack")?;
                        let mapped = match wa {
                            NemoWireAck::Ok => TpAck::Ok,
                            NemoWireAck::Prefix(n) => TpAck::Prefix(n),
                            NemoWireAck::Prompt(v) => TpAck::Prompt(v),
                            NemoWireAck::Logits { offset } => {
                                ensure!(
                                    blob.len() % 4 == 0,
                                    "NemoChonk worker logits blob length {} not divisible by 4",
                                    blob.len()
                                );
                                let floats: Vec<f32> = blob
                                    .chunks_exact(4)
                                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                    .collect();
                                TpAck::Logits(offset, floats)
                            }
                        };
                        Ok(vec![mapped])
                    }
                    ClusterAck::Err { message } => bail!("NemoChonk cluster rank 1 error: {message}"),
                    other => bail!("unexpected NemoChonk cluster rank 1 ack: {other:?}"),
                }
            }
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.send_peers(TpCmd::Reset)?;
        let r0 = self.rank0.reset();
        let r1 = self.wait_acks();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        self.send_peers(TpCmd::ResetSeqSlot(slot))?;
        let r0 = self.rank0.reset_seq_slot(slot);
        let r1 = self.wait_acks();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    pub fn clear_prefix_cache(&mut self) {
        self.rank0.clear_prefix_cache();
        if self.send_peers(TpCmd::ClearPrefixCache).is_ok() {
            let _ = self.wait_acks();
        }
    }

    pub fn set_mtp_depth(&mut self, depth: Option<usize>) {
        self.rank0.set_mtp_depth(depth);
        if self.send_peers(TpCmd::SetMtpDepth(depth)).is_ok() {
            let _ = self.wait_acks();
        }
    }

    pub fn has_draft(&self) -> bool {
        self.rank0.has_draft()
    }

    pub fn kv_fp8(&self) -> bool {
        self.rank0.kv_fp8()
    }

    pub fn num_slots(&self) -> usize {
        1
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.rank0.slot_ctx_cap()
    }

    pub fn last_prefix_hit(&self) -> usize {
        self.rank0.last_prefix_hit()
    }

    pub fn last_spec_stats(&self) -> CudaSpecStats {
        self.rank0.last_spec_stats()
    }

    pub fn device_name(&self) -> &str {
        self.rank0.device_name()
    }

    pub fn sm(&self) -> Sm {
        self.rank0.sm()
    }

    pub fn weights_vram_bytes(&self) -> usize {
        self.rank0.weights_vram_bytes()
    }

    pub fn vram_used_and_total_bytes(&self) -> Result<(usize, usize)> {
        self.rank0.vram_used_and_total_bytes()
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        self.send_peers(TpCmd::PrimePrefix(prefix.to_vec()))?;
        let r0 = self.rank0.prime_prefix(prefix);
        let r1 = self.wait_acks();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    /// Full-vocabulary logits: each rank evaluates its vocabulary-parallel LM-head slice and the
    /// coordinator stitches the slices together (decision surfaces only; decode never gathers).
    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.send_peers(TpCmd::EvalLogits(ids.to_vec()))?;
        let off0 = self.rank0.lm_head_rows().0;
        let local0_res = self.rank0.eval_logits(ids);
        let acks_res = self.wait_acks();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        let acks = acks_res?;
        let local0 = local0_res?;
        let mut out = vec![0.0f32; self.cfg.vocab_size];
        for (off, v) in std::iter::once((off0, local0)).chain(acks.into_iter().filter_map(|a| match a {
            TpAck::Logits(off, v) => Some((off, v)),
            _ => None,
        })) {
            ensure!(off + v.len() <= out.len(), "TP logits slice {off}+{} out of range", v.len());
            out[off..off + v.len()].copy_from_slice(&v);
        }
        Ok(out)
    }

    pub fn seed_synthetic_active_context(&mut self, active_len: usize, seed_tok: u32) -> Result<Vec<u32>> {
        self.send_peers(TpCmd::SeedSynthetic { active_len, seed_tok })?;
        let r0 = self.rank0.seed_synthetic_active_context(active_len, seed_tok);
        let r1 = self.wait_acks();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        r1?;
        r0
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.run_generate(prompt, max_new, sample, None, sink)
    }

    pub fn chat_stream_with_prediction(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.run_generate(prompt, max_new, sample, prediction_tokens, sink)
    }

    fn run_generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let (epoch, gate) = self.next_gate();
        let sample_owned = sample.map(|(c, s)| (*c, s));
        let pred_owned = prediction_tokens.map(|p| p.to_vec());
        self.send_peers(TpCmd::Generate {
            prompt: prompt.to_vec(),
            max_new,
            sample: sample_owned,
            prediction: pred_owned,
            epoch,
            gate: Arc::clone(&gate),
        })?;
        let comm_ref = &self.comm;
        let mut seq = 0u64;
        let mut gate_sink = |tok: u32| -> bool {
            if let InklingTpComm::Tp2(c) = comm_ref {
                if c.rdma_proxy().is_some_and(|p| p.is_aborted()) {
                    return false;
                }
            }
            seq += 1;
            let keep = sink(tok);
            gate.publish(seq, keep);
            keep
        };
        let res = if let Some(pred) = prediction_tokens {
            self.rank0.chat_stream_with_prediction(prompt, max_new, sample, Some(pred), &mut gate_sink)
        } else {
            self.rank0.generate_stream(prompt, max_new, sample, &mut gate_sink)
        };
        if res.is_err() {
            gate.abort();
            if self.is_rdma_aborted() {
                self.abort_remote_transport();
            }
        }
        let acks = self.wait_acks();
        if self.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        acks?;
        res
    }
}

impl Drop for NemoChonkTp {
    fn drop(&mut self) {
        match &mut self.peer {
            NemoRank1Link::Local(workers) => {
                for w in workers.iter() {
                    let _ = w.cmd_tx.send(TpCmd::Shutdown);
                }
                let timeout = Duration::from_secs(2);
                for w in workers.iter_mut() {
                    if w.done_rx.recv_timeout(timeout).is_ok() {
                        if let Some(h) = w.handle.take() {
                            let _ = h.join();
                        }
                    } else {
                        w.handle.take();
                    }
                }
            }
            NemoRank1Link::Remote { .. } => {
                self.shutdown_cluster();
            }
        }
    }
}

fn ensure_gguf_qsc(path: &Path) -> Result<()> {
    let g = gguf::Gguf::open(path).with_context(|| format!("open GGUF {}", path.display()))?;
    let sc_path = path.with_extension("qsc");
    let stale = match sidecar::Sidecar::open(&sc_path) {
        Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
        Err(_) => true,
    };
    if stale {
        sidecar::build(&g, &sc_path, 4096)
            .with_context(|| format!("build .qsc sidecar {}", sc_path.display()))?;
    }
    Ok(())
}

/// Rank 1 worker loop for 2-node RoCEv2 RDMA `TP=2` NemoChonk (`ClusterEngineKind::NemoChonk`).
pub(crate) fn run_nemochonk_worker(
    hs: ClusterHandshake,
    conn: &mut ClusterConn,
    device: usize,
) -> Result<()> {
    let opts: NemoClusterOpts =
        serde_json::from_str(&hs.opts_json).context("decode NemoChonk cluster handshake opts")?;
    let dev = Device::get(device).with_context(|| format!("open CUDA device {device}"))?;
    let ctx = CudaContext::primary(&dev)?;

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
    let mtp_path = hs.draft_path.as_deref().map(Path::new);
    let open_res: Result<NemoChonkCuda> = (|| {
        let cfg = if opts.is_gguf {
            ensure_gguf_qsc(model_path)?;
            if let Some(mp) = mtp_path {
                ensure_gguf_qsc(mp)?;
            }
            let g = gguf::Gguf::open(model_path)
                .with_context(|| format!("open NemoChonk GGUF {}", model_path.display()))?;
            NemoChonkConfig::from_gguf(&g)?
        } else {
            NemoChonkConfig::from_dir(model_path)?
        };
        let shard1 = NemoTpShard::new(&cfg, 1, 2)?.with_replicate_shared(opts.replicate_shared);
        let cuda_opts = opts.to_cuda_opts();
        let overrides = NemoRankOverrides {
            ring_slots: Some(opts.ring_slots),
            fixed_mtp_depth: Some(opts.fixed_mtp_depth),
            mtp_draft_vocab: Some(opts.mtp_draft_vocab),
        };
        if opts.is_gguf {
            NemoChonkCuda::open_rank_gguf_with_overrides(
                model_path,
                mtp_path,
                hs.ctx_len,
                hs.chunk,
                cuda_opts,
                dev,
                shard1,
                Some(comm.endpoints[1].clone()),
                overrides,
            )
        } else {
            NemoChonkCuda::open_rank_with_overrides(
                model_path,
                hs.ctx_len,
                hs.chunk,
                cuda_opts,
                dev,
                shard1,
                Some(comm.endpoints[1].clone()),
                overrides,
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

    let ready = NemoWorkerReady {
        dev_name: runner.device_name().to_string(),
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
        "nemochonk-rank1",
    )?;

    eprintln!(
        "lunatic-local worker: NemoChonk rank 1 ready (ctx={}, mtp={}, kv={})",
        runner.slot_ctx_cap(),
        runner.has_draft(),
        if runner.kv_fp8() { "fp8_ds_mla" } else { "bf16" },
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
                if op != "nemochonk" {
                    let _ = conn.send_frame(
                        &ClusterAck::Err {
                            message: format!("unexpected RPC op '{op}' for NemoChonk worker"),
                        },
                        &[],
                    );
                    continue;
                }
                let wire: NemoWireCmd = match serde_json::from_str(&payload_json) {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = conn.send_frame(
                            &ClusterAck::Err {
                                message: format!("decode NemoWireCmd failed: {e}"),
                            },
                            &[],
                        );
                        continue;
                    }
                };
                let res: Result<(NemoWireAck, Vec<u8>)> = match wire {
                    NemoWireCmd::Reset => runner.reset().map(|()| (NemoWireAck::Ok, Vec::new())),
                    NemoWireCmd::ResetSeqSlot { slot } => {
                        runner.reset_seq_slot(slot).map(|()| (NemoWireAck::Ok, Vec::new()))
                    }
                    NemoWireCmd::ClearPrefixCache => {
                        runner.clear_prefix_cache();
                        Ok((NemoWireAck::Ok, Vec::new()))
                    }
                    NemoWireCmd::SetMtpDepth { depth } => {
                        runner.set_mtp_depth(depth);
                        Ok((NemoWireAck::Ok, Vec::new()))
                    }
                    NemoWireCmd::PrimePrefix { prefix } => {
                        runner.prime_prefix(&prefix).map(|n| (NemoWireAck::Prefix(n), Vec::new()))
                    }
                    NemoWireCmd::Generate { prompt, max_new, sample, prediction, epoch } => {
                        let sample_owned = sample.map(|(c, s)| (CudaSampleCfg::from(c), s));
                        let sample_ref = sample_owned.as_ref().map(|(c, s)| (c, *s));
                        let gate = TpTokenGate::new_remote(Arc::clone(&mailbox), false, epoch);
                        let mut local_seq = 0u64;
                        let mut sink = |_tok: u32| -> bool {
                            local_seq += 1;
                            gate.wait(local_seq)
                        };
                        let r = if let Some(pred) = prediction.as_deref() {
                            runner.chat_stream_with_prediction(&prompt, max_new, sample_ref, Some(pred), &mut sink)
                        } else {
                            runner.generate_stream(&prompt, max_new, sample_ref, &mut sink)
                        };
                        r.map(|_| (NemoWireAck::Ok, Vec::new()))
                    }
                    NemoWireCmd::EvalLogits { ids } => {
                        let off = runner.lm_head_rows().0;
                        runner.eval_logits(&ids).map(|v| {
                            let bytes = bytemuck::cast_slice::<f32, u8>(&v).to_vec();
                            (NemoWireAck::Logits { offset: off }, bytes)
                        })
                    }
                    NemoWireCmd::SeedSynthetic { active_len, seed_tok } => runner
                        .seed_synthetic_active_context(active_len, seed_tok)
                        .map(|p| (NemoWireAck::Prompt(p), Vec::new())),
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

/// Unified TP=1 / TP=2 / TP=4 NemoChonk CUDA engine used by `serve` and `perf_nemochonk`.
pub enum NemoChonkEngine {
    Single(NemoChonkCuda),
    Tp(Box<NemoChonkTp>),
}

impl NemoChonkEngine {
    /// Open either the consolidated checkpoint directory or a `nemochonk` GGUF (+ `.qsc`).
    pub fn open(
        path: &Path,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        if path.is_dir() {
            if tp_size <= 1 {
                Ok(Self::Single(NemoChonkCuda::open_with_device(path, max_ctx, chunk_size, opts, devices_spec)?))
            } else {
                ensure!(matches!(tp_size, 2 | 4), "NemoChonk CUDA supports TP=1, TP=2 or TP=4 (got TP={tp_size})");
                Ok(Self::Tp(Box::new(NemoChonkTp::open(path, max_ctx, chunk_size, opts, tp_size, devices_spec)?)))
            }
        } else {
            Self::open_gguf(path, None, max_ctx, chunk_size, opts, tp_size, devices_spec)
        }
    }

    /// Open a `nemochonk` GGUF + resident `.qsc` sidecar (`--tp 1|2|4`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_gguf(
        path: &Path,
        mtp: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        if tp_size <= 1 {
            Ok(Self::Single(NemoChonkCuda::open_gguf_with_device(
                path,
                mtp,
                max_ctx,
                chunk_size,
                opts,
                devices_spec,
            )?))
        } else {
            ensure!(matches!(tp_size, 2 | 4), "NemoChonk CUDA supports TP=1, TP=2 or TP=4 (got TP={tp_size})");
            Ok(Self::Tp(Box::new(NemoChonkTp::open_gguf(
                path,
                mtp,
                max_ctx,
                chunk_size,
                opts,
                tp_size,
                devices_spec,
            )?)))
        }
    }

    /// Open a 2-node RoCEv2 RDMA `TP=2` NemoChonk engine (consolidated HF dir or GGUF + optional MTP).
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        path: &Path,
        mtp: Option<&Path>,
        max_ctx: usize,
        chunk_size: usize,
        opts: CudaOpts,
        peer: &PeerSpec,
    ) -> Result<Self> {
        Ok(Self::Tp(Box::new(NemoChonkTp::open_cluster(
            path,
            mtp,
            max_ctx,
            chunk_size,
            opts,
            peer,
        )?)))
    }

    pub fn shutdown_cluster(&mut self) {
        if let Self::Tp(tp) = self {
            tp.shutdown_cluster();
        }
    }

    pub fn cfg(&self) -> &NemoChonkConfig {
        match self {
            Self::Single(r) => &r.cfg,
            Self::Tp(r) => &r.cfg,
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Single(r) => r.reset(),
            Self::Tp(r) => r.reset(),
        }
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        match self {
            Self::Single(r) => r.reset_seq_slot(slot),
            Self::Tp(r) => r.reset_seq_slot(slot),
        }
    }

    pub fn has_draft(&self) -> bool {
        match self {
            Self::Single(r) => r.has_draft(),
            Self::Tp(r) => r.has_draft(),
        }
    }

    pub fn kv_fp8(&self) -> bool {
        match self {
            Self::Single(r) => r.kv_fp8(),
            Self::Tp(r) => r.kv_fp8(),
        }
    }

    pub fn backend_summary(&self) -> String {
        match self {
            Self::Single(r) => format!(
                "cuda nemochonk ({}) {}, kv={}",
                r.device_name(),
                if r.has_draft() { "mtp-d3" } else { "plain" },
                if r.kv_fp8() { "fp8_ds_mla" } else { "bf16" }
            ),
            Self::Tp(r) => format!(
                "cuda nemochonk ({}), {}, kv={}",
                r.device_summary(),
                if r.has_draft() { "mtp-d3" } else { "plain" },
                if r.kv_fp8() { "fp8_ds_mla" } else { "bf16" }
            ),
        }
    }

    pub fn device_name(&self) -> &str {
        match self {
            Self::Single(r) => r.device_name(),
            Self::Tp(r) => r.device_name(),
        }
    }

    pub fn sm(&self) -> Sm {
        match self {
            Self::Single(r) => r.sm(),
            Self::Tp(r) => r.sm(),
        }
    }

    pub fn weights_vram_bytes(&self) -> usize {
        match self {
            Self::Single(r) => r.weights_vram_bytes(),
            Self::Tp(r) => r.weights_vram_bytes(),
        }
    }

    pub fn vram_used_and_total_bytes(&self) -> Result<(usize, usize)> {
        match self {
            Self::Single(r) => r.vram_used_and_total_bytes(),
            Self::Tp(r) => r.vram_used_and_total_bytes(),
        }
    }

    pub fn num_slots(&self) -> usize {
        match self {
            Self::Single(r) => r.num_slots(),
            Self::Tp(r) => r.num_slots(),
        }
    }

    pub fn slot_ctx_cap(&self) -> usize {
        match self {
            Self::Single(r) => r.slot_ctx_cap(),
            Self::Tp(r) => r.slot_ctx_cap(),
        }
    }

    pub fn last_prefix_hit(&self) -> usize {
        match self {
            Self::Single(r) => r.last_prefix_hit(),
            Self::Tp(r) => r.last_prefix_hit(),
        }
    }

    pub fn set_mtp_depth(&mut self, depth: Option<usize>) {
        match self {
            Self::Single(r) => r.set_mtp_depth(depth),
            Self::Tp(r) => r.set_mtp_depth(depth),
        }
    }

    pub fn last_spec_stats(&self) -> CudaSpecStats {
        match self {
            Self::Single(r) => r.last_spec_stats(),
            Self::Tp(r) => r.last_spec_stats(),
        }
    }

    pub fn clear_prefix_cache(&mut self) {
        match self {
            Self::Single(r) => r.clear_prefix_cache(),
            Self::Tp(r) => r.clear_prefix_cache(),
        }
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        match self {
            Self::Single(r) => r.prime_prefix(prefix),
            Self::Tp(r) => r.prime_prefix(prefix),
        }
    }

    pub fn chat_stream_with_prediction(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        match self {
            Self::Single(r) => r.chat_stream_with_prediction(prompt, max_new, sample, prediction_tokens, sink),
            Self::Tp(r) => r.chat_stream_with_prediction(prompt, max_new, sample, prediction_tokens, sink),
        }
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        match self {
            Self::Single(r) => r.generate_stream(prompt, max_new, sample, sink),
            Self::Tp(r) => r.generate_stream(prompt, max_new, sample, sink),
        }
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match self {
            Self::Single(r) => r.eval_logits(ids),
            Self::Tp(r) => r.eval_logits(ids),
        }
    }

    pub fn seed_synthetic_active_context(&mut self, active_len: usize, seed_tok: u32) -> Result<Vec<u32>> {
        match self {
            Self::Single(r) => r.seed_synthetic_active_context(active_len, seed_tok),
            Self::Tp(r) => r.seed_synthetic_active_context(active_len, seed_tok),
        }
    }
}
