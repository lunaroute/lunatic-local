//! Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a` Blackwell) inference engine for
//! **NVIDIA Nemotron 3 / 3.5 Hybrid** (`nemotron_h` dense & `nemotron_h_moe` MoE / LatentMoE):
//! - **Nemotron-3-Nano-4B** (`nemotron_h`, 42L: 21 Mamba-2 `P=80` + 4 NoPE GQA + 17 Dense ReLU² MLP)
//! - **Nemotron-3.5-Lightning-30B-A3B** (`nemotron_h_moe`, 52L + inline `blk.52` MTP, 128E top-6 + shared expert)
//! - **Nemotron-3-Nano-30B-A3B** & **Nemotron-3.5-Super-120B-A12B** (LatentMoE up to 512E!)
//!
//! Features:
//! - Full 23-format `.qsc` quantized `QscLinear` & `QscMoe3D` (`284 TOPS` `IMMA32` + 2-row ILP `dp4a` GEMV)
//! - 4-bank rollbackable vectorized `float4` Mamba-2 Conv1D + SSM state ring (`nh_mamba2_*_bank`)
//! - Causal NoPE Tensor-Core FlashAttention-2 prefill (`nh_attn_nope_prefill_tc_d128`) + Split-K GQA decode
//! - Inline & external `mtp-*.gguf` (`nextn`) lossless speculative decoding + `ShadowBurstDrafter` (`M=2..4`)
//! - GPU `PrefixSlot` recurrent+KV prefix caching, `eval_logits_batch` segmented suffix scoring, and CUDA Graphs.

use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use model::nemotron_h::{NemotronHConfig, NemotronHLayerKind};
use quant::{dequant_row, Canonical};
use sidecar::{canonical_id, Sidecar};
use std::time::Instant;

use crate::cohere_asr::resolve_asr_device;
use crate::cluster::{ClusterAck, ClusterCmd, ClusterConn, ClusterMaster, ClusterPeerLost};
use crate::glimmer_q4k::{GlimmerTpComm, GlimmerTpEndpoints};
use crate::params::{AsrOpArgs, FlintElemArgs, Q4ArgmaxArgs, QscMoeArgs};
use crate::qsc_cuda::QscLinear;
use crate::runner::{env_flag, sample_host_logits_with_presence, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    copy_dtod_async, Context, Device, DeviceBuffer, Graph, GraphExec, Kernels, LaunchConfig,
    MemBuffer, Sm, Stream,
};

const NH_STATE_BANKS: usize = 4;
const NH_SPLIT_K: usize = 24;

#[derive(Clone, Copy, Debug)]
struct NhLocal {
    rank: usize,
    n: usize,
}

impl NhLocal {
    fn single() -> Self { Self { rank: 0, n: 1 } }
    fn new(rank: usize, n: usize) -> Self { Self { rank, n } }
    fn qd(&self, cfg: &NemotronHConfig) -> usize { (cfg.n_head as usize / self.n).max(1) * cfg.head_dim as usize }
    fn kvd(&self, cfg: &NemotronHConfig) -> usize { (cfg.n_kv as usize / self.n).max(1) * cfg.head_dim as usize }
    fn nh(&self, cfg: &NemotronHConfig) -> usize { (cfg.n_head as usize / self.n).max(1) }
    fn nkv(&self, cfg: &NemotronHConfig) -> usize { (cfg.n_kv as usize / self.n).max(1) }
    fn d_inner(&self, cfg: &NemotronHConfig) -> usize { (cfg.ssm_d_inner as usize / self.n).max(1) }
    fn ssm_h(&self, cfg: &NemotronHConfig) -> usize { (cfg.ssm_n_head as usize / self.n).max(1) }
    fn ssm_g(&self, cfg: &NemotronHConfig) -> usize { (cfg.ssm_n_group as usize / self.n).max(1) }
    fn d_xbc(&self, cfg: &NemotronHConfig) -> usize {
        self.d_inner(cfg) + 2 * self.ssm_g(cfg) * cfg.ssm_d_state as usize
    }
    fn d_in(&self, cfg: &NemotronHConfig) -> usize {
        self.d_inner(cfg) + self.d_xbc(cfg) + self.ssm_h(cfg)
    }
    fn ff_dense(&self, cfg: &NemotronHConfig) -> usize { (cfg.n_ff_dense as usize / self.n).max(1) }
    fn ff_exp(&self, cfg: &NemotronHConfig) -> usize { (cfg.n_ff_exp as usize / self.n).max(1) }
    fn ff_sh(&self, cfg: &NemotronHConfig) -> usize { (cfg.n_ff_sh as usize / self.n).max(1) }
    fn can_shard_vocab(&self, cfg: &NemotronHConfig) -> bool {
        self.n > 1 && (cfg.vocab_size as usize).is_multiple_of(self.n * 64)
    }
    fn vocab_range(&self, cfg: &NemotronHConfig) -> (usize, usize) {
        let v = cfg.vocab_size as usize;
        if self.can_shard_vocab(cfg) {
            let lv = v / self.n;
            (self.rank * lv, lv)
        } else {
            (0, v)
        }
    }
}

pub enum SharedVocabGather {
    Local {
        buf: std::sync::Mutex<Vec<f32>>,
        bar: std::sync::Barrier,
    },
    ClusterMaster {
        master: std::sync::Arc<std::sync::Mutex<ClusterMaster>>,
        comm: std::sync::Arc<GlimmerTpComm>,
        full_vocab: usize,
    },
    ClusterWorker {
        conn: std::sync::Arc<std::sync::Mutex<ClusterConn>>,
        comm: std::sync::Arc<GlimmerTpComm>,
        full_vocab: usize,
    },
}

impl SharedVocabGather {
    pub fn new(n_ranks: usize, full_vocab: usize) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self::Local {
            buf: std::sync::Mutex::new(vec![0.0f32; full_vocab]),
            bar: std::sync::Barrier::new(n_ranks),
        })
    }

    pub fn new_cluster_master(
        master: std::sync::Arc<std::sync::Mutex<ClusterMaster>>,
        comm: std::sync::Arc<GlimmerTpComm>,
        full_vocab: usize,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self::ClusterMaster {
            master,
            comm,
            full_vocab,
        })
    }

    pub fn new_cluster_worker(
        conn: std::sync::Arc<std::sync::Mutex<ClusterConn>>,
        comm: std::sync::Arc<GlimmerTpComm>,
        full_vocab: usize,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self::ClusterWorker {
            conn,
            comm,
            full_vocab,
        })
    }

    pub(crate) fn is_rdma_aborted(&self) -> bool {
        match self {
            Self::Local { .. } => false,
            Self::ClusterMaster { comm, .. } | Self::ClusterWorker { comm, .. } => {
                comm.is_rdma_aborted()
            }
        }
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let msg = match self {
            Self::Local { .. } => "Nemotron-H RDMA aborted".to_string(),
            Self::ClusterMaster { comm, .. } | Self::ClusterWorker { comm, .. } => comm
                .rdma_last_error()
                .unwrap_or_else(|| "Nemotron-H RDMA proxy aborted".to_string()),
        };
        anyhow::Error::new(ClusterPeerLost(msg))
    }

    fn gather(&self, off: usize, local_slice: &[f32]) -> Result<Vec<f32>> {
        match self {
            Self::Local { buf, bar } => {
                {
                    let mut g = buf.lock().unwrap();
                    g[off..off + local_slice.len()].copy_from_slice(local_slice);
                }
                bar.wait();
                let out = buf.lock().unwrap().clone();
                bar.wait();
                Ok(out)
            }
            Self::ClusterMaster {
                master,
                comm,
                full_vocab,
            } => {
                if comm.is_rdma_aborted() {
                    return Err(self.rdma_lost_err());
                }
                let mut m = master
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Nemotron-H master mutex poisoned"))?;
                m.conn_mut().send_frame(
                    &ClusterCmd::Rpc {
                        op: "nh_vocab".into(),
                        payload_json: String::new(),
                    },
                    bytemuck::cast_slice(local_slice),
                )?;
                let (ack, peer_blob): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                if comm.is_rdma_aborted() {
                    return Err(self.rdma_lost_err());
                }
                match ack {
                    ClusterAck::Ok { .. } => {
                        let v_peer = full_vocab.saturating_sub(local_slice.len());
                        ensure!(
                            peer_blob.len() == v_peer * 4,
                            "Nemotron-H vocab gather size mismatch ({} != {})",
                            peer_blob.len(),
                            v_peer * 4
                        );
                        let mut out = vec![0.0f32; *full_vocab];
                        out[off..off + local_slice.len()].copy_from_slice(local_slice);
                        bytemuck::cast_slice_mut::<f32, u8>(&mut out[local_slice.len()..*full_vocab])
                            .copy_from_slice(&peer_blob);
                        Ok(out)
                    }
                    ClusterAck::Err { message } => {
                        bail!("Nemotron-H cluster rank 1 vocab gather error: {message}")
                    }
                    other => bail!("unexpected Nemotron-H vocab gather ack: {other:?}"),
                }
            }
            Self::ClusterWorker {
                conn,
                comm,
                full_vocab,
            } => {
                if comm.is_rdma_aborted() {
                    return Err(self.rdma_lost_err());
                }
                let mut c = conn
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Nemotron-H worker conn mutex poisoned"))?;
                let (cmd, peer_blob): (ClusterCmd, Vec<u8>) = c.recv_frame()?;
                match cmd {
                    ClusterCmd::Rpc { op, .. } if op == "nh_vocab" => {
                        c.send_frame(
                            &ClusterAck::Ok {
                                payload_json: String::new(),
                            },
                            bytemuck::cast_slice(local_slice),
                        )?;
                        ensure!(
                            peer_blob.len() == off * 4,
                            "Nemotron-H worker vocab gather size mismatch ({} != {})",
                            peer_blob.len(),
                            off * 4
                        );
                        let mut out = vec![0.0f32; *full_vocab];
                        bytemuck::cast_slice_mut::<f32, u8>(&mut out[0..off])
                            .copy_from_slice(&peer_blob);
                        out[off..off + local_slice.len()].copy_from_slice(local_slice);
                        Ok(out)
                    }
                    other => bail!("Nemotron-H worker expected nh_vocab, got {other:?}"),
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct NhTpConfig {
    pub rank: usize,
    pub n_ranks: usize,
    pub ep: GlimmerTpEndpoints,
    pub syncs_per_step: i32,
    pub vocab_gather: std::sync::Arc<SharedVocabGather>,
    pub force_f32_ar: bool,
    pub allow_mtp: bool,
    pub allow_burst: bool,
}

struct NhTpState {
    local: NhLocal,
    ep: GlimmerTpEndpoints,
    syncs_per_step: i32,
    vocab_gather: std::sync::Arc<SharedVocabGather>,
    force_f32_ar: bool,
    allow_mtp: bool,
    allow_burst: bool,
}

fn align256(n: usize) -> usize {
    n.max(16).next_multiple_of(256)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    let sc = model::flint::read_weight_scale_scalar(g, name)?;
    if sc != 1.0 {
        for v in &mut out {
            *v *= sc;
        }
    }
    Ok(out)
}

fn dequant_gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let raw = g.tensor_bytes(name)?;
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let scale = model::flint::read_weight_scale_scalar(g, name)?;
    let mut out = vec![0u16; rows * cols];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(chunk * cols).enumerate() {
            let r0 = ti * chunk;
            let r_cnt = dst_chunk.len() / cols;
            s.spawn(move || {
                let mut f32_row = vec![0.0f32; cols];
                for i in 0..r_cnt {
                    let r = r0 + i;
                    dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut f32_row);
                    let dst = &mut dst_chunk[i * cols..(i + 1) * cols];
                    if scale != 1.0 {
                        for j in 0..cols {
                            dst[j] = half::bf16::from_f32(f32_row[j] * scale).to_bits();
                        }
                    } else {
                        for j in 0..cols {
                            dst[j] = half::bf16::from_f32(f32_row[j]).to_bits();
                        }
                    }
                }
            });
        }
    });
    Ok(bytemuck::cast_slice(&out).to_vec())
}

fn upload_f32(ctx: &Context, data: &[f32]) -> Result<DeviceBuffer> {
    let b = DeviceBuffer::alloc(ctx, align256(data.len() * 4))?;
    if !data.is_empty() {
        b.write(0, bytemuck::cast_slice(data))?;
    }
    Ok(b)
}

fn qsc_scale_opt(g: &Gguf, name: &str) -> Result<Option<f32>> {
    let s = model::flint::read_weight_scale_scalar(g, name)?;
    Ok(if (s - 1.0).abs() > 1e-7 { Some(s) } else { None })
}

fn upload_qsc(ctx: &Context, g: &Gguf, sc: &Sidecar, name: &str) -> Result<QscLinear> {
    QscLinear::upload_full(ctx, sc, name, qsc_scale_opt(g, name)?, true)
}

fn upload_qsc_rows(ctx: &Context, g: &Gguf, sc: &Sidecar, name: &str, ranges: &[(usize, usize)]) -> Result<QscLinear> {
    let cols = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?.dims[0] as usize;
    QscLinear::upload_row_ranges(ctx, sc, name, ranges, 0, cols, qsc_scale_opt(g, name)?, true)
}

fn upload_qsc_cols(ctx: &Context, g: &Gguf, sc: &Sidecar, name: &str, rows: usize, col0: usize, n_cols: usize) -> Result<QscLinear> {
    QscLinear::upload_submatrix(ctx, sc, name, 0, rows, col0, n_cols, qsc_scale_opt(g, name)?, true)
}

fn upload_qsc_subrows(ctx: &Context, g: &Gguf, sc: &Sidecar, name: &str, row0: usize, n_rows: usize) -> Result<QscLinear> {
    let cols = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?.dims[0] as usize;
    QscLinear::upload_submatrix(ctx, sc, name, row0, n_rows, 0, cols, qsc_scale_opt(g, name)?, true)
}

fn upload_qsc_rows_exact(ctx: &Context, sc: &Sidecar, name: &str, ranges: &[(usize, usize)], scale: Option<f32>) -> Result<QscLinear> {
    let cols = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?.dims[0] as usize;
    QscLinear::upload_row_ranges(ctx, sc, name, ranges, 0, cols, scale, true)
}

fn upload_qsc_cols_exact(ctx: &Context, sc: &Sidecar, name: &str, rows: usize, col0: usize, n_cols: usize, scale: Option<f32>) -> Result<QscLinear> {
    QscLinear::upload_submatrix(ctx, sc, name, 0, rows, col0, n_cols, scale, true)
}

impl NhLocal {
    fn moe_rows(&self, _cfg: &NemotronHConfig, sc: &Sidecar, name: &str) -> Result<usize> {
        Ok(sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?.rows as usize)
    }
}

fn try_capture_graph<F>(stream: &Stream, f: F) -> Result<Option<GraphExec>>
where
    F: FnOnce() -> Result<()>,
{
    let cap = Graph::begin_capture_relaxed(stream)?;
    f()?;
    let g = cap.end()?;
    let exec = g.instantiate(0)?;
    exec.upload(stream)?;
    exec.launch(stream)?;
    Ok(Some(exec))
}

struct NhMoeWeights {
    w_router: DeviceBuffer,         // [n_expert, n_embd] F32
    exp_bias: Option<DeviceBuffer>, // [n_expert] F32
    w_lat_down: Option<QscLinear>,
    w_lat_up: Option<QscLinear>,
    w_up_exps: QscLinear,
    w_dn_exps: QscLinear,
    up_exp_scales: Option<DeviceBuffer>,
    dn_exp_scales: Option<DeviceBuffer>,
    w_sh_up: Option<QscLinear>,
    w_sh_dn: Option<QscLinear>,
}

enum NhBlockBody {
    Mamba2 {
        m_idx: usize,
        w_in: QscLinear,
        conv_w: DeviceBuffer,     // [d_xbc, 4] F32
        conv_b: DeviceBuffer,     // [d_xbc] F32
        params_cat: DeviceBuffer, // [3 * H] F32 (dt_bias | ssm_a | ssm_d)
        ssm_norm: DeviceBuffer,   // [d_inner] F32
        w_out: QscLinear,
    },
    Attention {
        a_idx: usize,
        w_q: QscLinear,
        w_k: QscLinear,
        w_v: QscLinear,
        w_o: QscLinear,
    },
    DenseMlp {
        w_up: QscLinear,
        w_dn: QscLinear,
    },
    Moe(Box<NhMoeWeights>),
}

struct NhBlock {
    attn_norm: DeviceBuffer,
    body: NhBlockBody,
}

enum NhMtpFfn {
    Dense { w_up: QscLinear, w_dn: QscLinear },
    Moe(Box<NhMoeWeights>),
}

struct NhMtpWeights {
    enorm: DeviceBuffer,
    hnorm: DeviceBuffer,
    w_eh: QscLinear,
    attn_norm: DeviceBuffer,
    w_q: QscLinear,
    w_k: QscLinear,
    w_v: QscLinear,
    w_o: QscLinear,
    post_attn_norm: DeviceBuffer,
    ffn: NhMtpFfn,
    shared_head_norm: DeviceBuffer, // mean-subtracted LayerNorm!
    w_head_own: Option<QscLinear>,  // None -> share trunk w_output
}

struct NhPrefixSlot {
    tokens: Vec<u32>,
    d_conv_copy: DeviceBuffer,
    d_ssm_copy: DeviceBuffer,
    d_h_last_copy: DeviceBuffer,
    mtp_kv_len: usize,
}

struct NhScratch {
    d_tokens: DeviceBuffer,
    d_frame: DeviceBuffer, // [pos0, src_bank, dst_mode, ring_save, bank_mask, n_mamba, 0, 0]
    d_seg_bounds: DeviceBuffer,
    d_h: DeviceBuffer,        // [max_rows, E] F32
    d_h_last: DeviceBuffer,   // [4, E] F32 saved post-trunk hidden states for MTP
    d_sub: DeviceBuffer,      // [max_rows, E] F32
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    // Mamba-2 scratch
    d_m_in: DeviceBuffer,     // [max_rows, d_in] F32
    d_m_xbc: DeviceBuffer,    // [max_rows, d_xbc] F32
    d_m_y: DeviceBuffer,      // [max_rows, d_inner] F32
    d_ssd_states: DeviceBuffer, // [max_chunks, H, P, 128] F32 (Tensor-Core Chunked SSD!)
    d_ssd_da: DeviceBuffer,     // [max_chunks, H] F32
    // Attention scratch
    d_q: DeviceBuffer,        // [max_rows, q_dim] F32
    d_k: DeviceBuffer,        // [max_rows, kv_dim] F32
    d_v: DeviceBuffer,        // [max_rows, kv_dim] F32
    d_attn_out: DeviceBuffer, // [max_rows, q_dim] F32
    d_part_o: DeviceBuffer,   // [4, H, SPLIT_K, 128] F32
    d_part_ml: DeviceBuffer,  // [4, H, SPLIT_K] float2
    // MLP / MoE scratch
    d_ff_f32: DeviceBuffer,   // [max_rows, max(n_ff_dense, n_ff_sh, 2*E)] F32
    d_ff_bf16: DeviceBuffer,
    d_ff_q8: DeviceBuffer,
    d_ff_ds: DeviceBuffer,
    d_router: DeviceBuffer,   // [max_rows, n_expert] F32
    d_top_ids: DeviceBuffer,  // [max_rows, k_exp] i32
    d_top_wts: DeviceBuffer,  // [max_rows, k_exp] f32
    d_eoff: DeviceBuffer,     // [n_expert + 1 + 64] i32
    d_dst2src: DeviceBuffer,  // [max_rows * k_exp] i32
    d_mid_q8: DeviceBuffer,   // [max_rows * k_exp, n_ff_exp] i8
    d_mid_ds: DeviceBuffer,   // [max_rows * k_exp, n_ff_exp / 16] float2
    d_moe_part: DeviceBuffer, // [max_rows * k_exp, moe_inp_dim] F32
    d_moe_lat: DeviceBuffer,  // [max_rows, moe_inp_dim] F32
    d_sh_sub: DeviceBuffer,   // [max_rows, E] F32
    d_sub_bf16: DeviceBuffer, // [max_rows, E] BF16 (TP AllReduce staging)
    // MTP scratch (M=1..4)
    d_mtp_tokens: DeviceBuffer,
    d_mtp_frame: DeviceBuffer,
    d_mtp_h: DeviceBuffer,
    d_mtp_logits: DeviceBuffer,
    d_mtp_argmax: DeviceBuffer,
    // Output head & argmax
    d_logits: DeviceBuffer, // [max_logits_rows, vocab] F32
    d_pvals: DeviceBuffer,
    d_pidxs: DeviceBuffer,
    d_argmax: DeviceBuffer, // [4] i32
    /// Scratch for `sm_120a`/`sm_121a` repacked NVFP4 `x`-quant + deterministic Split-K partial planes.
    d_splitk: DeviceBuffer,
}

impl NhScratch {
    fn alloc(ctx: &Context, cfg: &NemotronHConfig, max_rows: usize, local: NhLocal) -> Result<Self> {
        let a = |bytes: usize| DeviceBuffer::alloc(ctx, align256(bytes));
        let e = cfg.n_embd as usize;
        let qd = local.qd(cfg).max(1);
        let kvd = local.kvd(cfg).max(1);
        let nh = local.nh(cfg).max(1);
        let d_in = local.d_in(cfg).max(1);
        let d_xbc = local.d_xbc(cfg).max(1);
        let d_inner = local.d_inner(cfg).max(1);
        let ff_max = local.ff_dense(cfg)
            .max(local.ff_sh(cfg))
            .max(local.ff_exp(cfg))
            .max(2 * e)
            .max(d_inner)
            .max(qd);
        let n_exp = (cfg.n_expert as usize).max(1);
        let k_exp = (cfg.k_exp as usize).max(1);
        let n_ff_exp = local.ff_exp(cfg).max(16);
        let moe_inp = (cfg.moe_inp_dim() as usize).max(1);
        let (_, vocab_local) = local.vocab_range(cfg);
        let max_q8_dim = e.max(d_inner).max(qd).max(moe_inp).max(2 * e);
        let max_chunks = max_rows.div_ceil(64).max(1);
        let ssm_h = local.ssm_h(cfg).max(1);
        let ssm_p = (cfg.ssm_head_dim as usize).max(1);
        let d_eoff = a((n_exp * 2 + 64) * 4)?;
        d_eoff.zero()?;
        let max_sk_out = d_in.max(ff_max).max(qd).max(e);
        let splitk_bytes = max_rows.next_multiple_of(8) * max_q8_dim.max(ff_max) * 2
            + 65_536
            + max_rows.min(512) * max_sk_out * 4 * 4;

        Ok(Self {
            d_tokens: a(max_rows * 4)?,
            d_frame: a(64)?,
            d_seg_bounds: a(128 * 8)?,
            d_h: a(max_rows * e * 4)?,
            d_h_last: a(4 * e * 4)?,
            d_sub: a(max_rows * e * 4)?,
            d_xn_bf16: a(max_rows * max_q8_dim * 2)?,
            d_xn_q8: a(max_rows * max_q8_dim)?,
            d_xn_ds: a(max_rows * (max_q8_dim / 16).max(1) * 8)?,
            d_m_in: a(max_rows * d_in * 4)?,
            d_m_xbc: a(max_rows * d_xbc * 4)?,
            d_m_y: a(max_rows * d_inner * 4)?,
            d_ssd_states: a(max_chunks * ssm_h * ssm_p * 128 * 4)?,
            d_ssd_da: a(max_chunks * ssm_h * 4)?,
            d_q: a(max_rows * qd * 4)?,
            d_k: a(max_rows * kvd * 4)?,
            d_v: a(max_rows * kvd * 4)?,
            d_attn_out: a(max_rows * qd * 4)?,
            d_part_o: a(4 * nh * NH_SPLIT_K * 128 * 4)?,
            d_part_ml: a(4 * nh * NH_SPLIT_K * 8)?,
            d_ff_f32: a(max_rows * ff_max * 4)?,
            d_ff_bf16: a(max_rows * ff_max * 2)?,
            d_ff_q8: a(max_rows * ff_max)?,
            d_ff_ds: a(max_rows * (ff_max / 16).max(1) * 8)?,
            d_router: a(max_rows * n_exp * 4)?,
            d_top_ids: a(max_rows * k_exp * 4)?,
            d_top_wts: a(max_rows * k_exp * 4)?,
            d_eoff,
            d_dst2src: a(max_rows * k_exp * 4)?,
            d_mid_q8: a(max_rows * k_exp * n_ff_exp)?,
            d_mid_ds: a(max_rows * k_exp * (n_ff_exp / 16).max(1) * 8)?,
            d_moe_part: a(max_rows * k_exp * moe_inp * 4)?,
            d_moe_lat: a(max_rows * moe_inp * 4)?,
            d_sh_sub: a(max_rows * e * 4)?,
            d_sub_bf16: a(max_rows * e * 2)?,
            d_mtp_tokens: a(16)?,
            d_mtp_frame: a(64)?,
            d_mtp_h: a(4 * e * 4)?,
            d_mtp_logits: a(vocab_local * 4)?,
            d_mtp_argmax: a(16)?,
            d_logits: a(4 * vocab_local * 4)?,
            d_pvals: a(4 * 256 * 4)?,
            d_pidxs: a(4 * 256 * 4)?,
            d_argmax: a(16)?,
            d_splitk: a(splitk_bytes)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadMode {
    Skip,
    LastArgmax,
    VerifyAll,
    LastLogits,
}

pub struct NemotronHCuda {
    pub cfg: NemotronHConfig,
    pub ctx_cap: usize,
    pub chunk: usize,
    pub has_mtp: bool,
    pub last_prefix_hit: usize,
    pub last_mtp_drafted: usize,
    pub last_mtp_accepted: usize,

    dev: Device,
    ctx: Context,
    stream: Stream,
    kernels: Kernels,

    embed_w: MemBuffer,
    out_norm: DeviceBuffer,
    w_output: QscLinear,
    blocks: Vec<NhBlock>,
    mtp: Option<NhMtpWeights>,
    scratch: NhScratch,

    // Persistent 4-bank Mamba-2 + KV caches
    d_conv_state: DeviceBuffer, // [4, n_mamba, d_xbc, 3] F32
    d_ssm_state: DeviceBuffer,  // [4, n_mamba, d_inner, 128] F32
    conv_bank_bytes: usize,
    ssm_bank_bytes: usize,
    d_kv_cache: DeviceBuffer,         // [n_attn, ctx_cap, 2, n_kv, 128] F16
    d_mtp_kv_cache: Option<DeviceBuffer>, // [1, ctx_cap, 2, n_kv, 128] F16
    live_bank: usize,
    tok_hist: Vec<u32>,
    gpu_kv_tokens: Vec<u32>,
    mtp_kv_len: usize,

    // Prefix cache (2 slots)
    prefix_slots: Vec<NhPrefixSlot>,
    next_prefix_evict: usize,

    // Captured CUDA Graphs
    graph_m1: [Option<GraphExec>; 2],    // [LastArgmax, LastLogits]
    graph_verify: [Option<GraphExec>; 3], // M = 2, 3, 4
    graph_mtp: Option<GraphExec>,
    m1_warmed: [bool; 2],
    verify_warmed: [bool; 3],
    mtp_warmed: bool,
    last_head_row0: usize,
    vram_baseline_free: usize,
    tp: Option<NhTpState>,
    model_path: std::path::PathBuf,
    kv_snapshot: Option<(std::path::PathBuf, [u64; 3])>,
}

fn load_moe_weights(ctx: &Context, g: &Gguf, sc: &Sidecar, cfg: &NemotronHConfig, il: u32, local: NhLocal) -> Result<NhMoeWeights> {
    let pfx = |s: &str| format!("blk.{il}.{s}");
    let w_router = upload_f32(ctx, &dequant_gguf_f32(g, &pfx("ffn_gate_inp.weight"))?)?;
    let exp_bias = if g.tensors.iter().any(|t| t.name == pfx("exp_probs_b.bias")) {
        Some(upload_f32(ctx, &dequant_gguf_f32(g, &pfx("exp_probs_b.bias"))?)?)
    } else {
        None
    };
    let w_lat_down = if cfg.moe_latent_size > 0 {
        Some(upload_qsc(ctx, g, sc, &pfx("ffn_latent_down.weight"))?)
    } else {
        None
    };
    let w_lat_up = if cfg.moe_latent_size > 0 {
        Some(upload_qsc(ctx, g, sc, &pfx("ffn_latent_up.weight"))?)
    } else {
        None
    };
    let n_exp = cfg.n_expert as usize;
    let up_sc = model::flint::read_expert_scales(g, &pfx("ffn_up_exps.weight"), n_exp)?;
    let dn_sc = model::flint::read_expert_scales(g, &pfx("ffn_down_exps.weight"), n_exp)?;
    let up_exp_scales = if up_sc.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
        Some(upload_f32(ctx, &up_sc)?)
    } else {
        None
    };
    let dn_exp_scales = if dn_sc.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
        Some(upload_f32(ctx, &dn_sc)?)
    } else {
        None
    };
    let up_name = pfx("ffn_up_exps.weight");
    let dn_name = pfx("ffn_down_exps.weight");
    let (w_up_exps, w_dn_exps) = if local.n > 1 {
        let inter = cfg.n_ff_exp as usize;
        let local_inter = inter / local.n;
        ensure!(inter % local.n == 0, "MoE inter {inter} not divisible by TP={}", local.n);
        let up_ranges: Vec<(usize, usize)> = (0..n_exp)
            .map(|e| (e * inter + local.rank * local_inter, local_inter))
            .collect();
        let up = upload_qsc_rows_exact(ctx, sc, &up_name, &up_ranges, None)?;
        let dn_rows = local.moe_rows(cfg, sc, &dn_name)?;
        let dn = upload_qsc_cols_exact(ctx, sc, &dn_name, dn_rows, local.rank * local_inter, local_inter, None)?;
        (up, dn)
    } else {
        (
            QscLinear::upload_full(ctx, sc, &up_name, None, true)?,
            QscLinear::upload_full(ctx, sc, &dn_name, None, true)?,
        )
    };
    let (w_sh_up, w_sh_dn) = if cfg.n_ff_sh > 0 && g.tensors.iter().any(|t| t.name == pfx("ffn_up_shexp.weight")) {
        let up_name = pfx("ffn_up_shexp.weight");
        let dn_name = pfx("ffn_down_shexp.weight");
        if local.n > 1 {
            let full_sh = cfg.n_ff_sh as usize;
            let local_sh = full_sh / local.n;
            ensure!(full_sh % local.n == 0, "shared FFN {full_sh} not divisible by TP={}", local.n);
            let e = cfg.n_embd as usize;
            let up = upload_qsc_subrows(ctx, g, sc, &up_name, local.rank * local_sh, local_sh)?;
            let dn = upload_qsc_cols(ctx, g, sc, &dn_name, e, local.rank * local_sh, local_sh)?;
            (Some(up), Some(dn))
        } else {
            (Some(upload_qsc(ctx, g, sc, &up_name)?), Some(upload_qsc(ctx, g, sc, &dn_name)?))
        }
    } else {
        (None, None)
    };
    Ok(NhMoeWeights {
        w_router,
        exp_bias,
        w_lat_down,
        w_lat_up,
        w_up_exps,
        w_dn_exps,
        up_exp_scales,
        dn_exp_scales,
        w_sh_up,
        w_sh_dn,
    })
}

impl NemotronHCuda {
    fn local(&self) -> NhLocal {
        self.tp.as_ref().map(|t| t.local).unwrap_or_else(NhLocal::single)
    }

    fn tp_begin(&self) -> Result<()> {
        if let Some(tp) = &self.tp {
            tp.ep.begin_step(&self.kernels, &self.stream)?;
        }
        Ok(())
    }

    fn tp_use_bf16_ar(&self) -> bool {
        self.tp.as_ref().is_some_and(|t| !t.force_f32_ar)
    }

    fn tp_allreduce_sub(&self, sync_idx: i32, rows: usize, sub_is_bf16: bool) -> Result<()> {
        if let Some(tp) = &self.tp {
            ensure!(sync_idx >= 0 && sync_idx < tp.syncs_per_step, "Nemotron TP sync_idx {sync_idx} >= {}", tp.syncs_per_step);
            if sub_is_bf16 {
                tp.ep.allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    sync_idx,
                    self.scratch.d_sub_bf16.ptr(),
                    self.scratch.d_sub.ptr(),
                    rows,
                    self.cfg.n_embd as usize,
                )?;
            } else {
                tp.ep.allreduce_f32(
                    &self.kernels,
                    &self.stream,
                    sync_idx,
                    self.scratch.d_sub.ptr(),
                    self.scratch.d_sub.ptr(),
                    rows,
                    self.cfg.n_embd as usize,
                )?;
            }
        }
        Ok(())
    }

    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::open_on_device_tp(dev, g, sc, ctx_len, chunk, ext_mtp, load_mtp, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_on_device_tp(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
        load_mtp: bool,
        tp: Option<NhTpConfig>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let vram_baseline_free = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = NemotronHConfig::from_gguf(g)?;
        let local = tp.as_ref().map(|t| NhLocal::new(t.rank, t.n_ranks)).unwrap_or_else(NhLocal::single);
        ensure!(cfg.n_embd % 32 == 0, "nemotron_h n_embd {} must be divisible by 32", cfg.n_embd);
        if cfg.n_attn_layers > 0 {
            ensure!(cfg.head_dim == 128, "NemotronHCuda expects attention head_dim == 128, got {}", cfg.head_dim);
        }
        if cfg.n_mamba_layers > 0 {
            ensure!(cfg.ssm_d_state == 128 && cfg.ssm_d_conv == 4, "NemotronHCuda expects ssm d_state=128 d_conv=4");
        }
        if local.n > 1 {
            ensure!(local.n == 2, "NemotronHCuda supports TP=1 or TP=2 (got TP={})", local.n);
            if cfg.n_attn_layers > 0 {
                ensure!(cfg.n_head as usize % local.n == 0 && cfg.n_kv as usize % local.n == 0 && cfg.n_kv >= local.n as u32, "attention heads not divisible by TP={}", local.n);
            }
            if cfg.n_mamba_layers > 0 {
                ensure!(cfg.ssm_n_head as usize % local.n == 0 && cfg.ssm_n_group as usize % local.n == 0 && cfg.ssm_d_inner as usize % local.n == 0, "Mamba-2 geometry not divisible by TP={}", local.n);
            }
            if cfg.n_ff_dense > 0 { ensure!(cfg.n_ff_dense as usize % local.n == 0, "dense FFN {} not divisible by TP={}", cfg.n_ff_dense, local.n); }
            if cfg.n_ff_exp > 0 { ensure!(cfg.n_ff_exp as usize % local.n == 0, "MoE inter {} not divisible by TP={}", cfg.n_ff_exp, local.n); }
            if cfg.n_ff_sh > 0 { ensure!(cfg.n_ff_sh as usize % local.n == 0, "shared FFN {} not divisible by TP={}", cfg.n_ff_sh, local.n); }
        }

        let ctx_cap = ctx_len.min(cfg.ctx_len as usize).max(64);
        let chunk = chunk.clamp(64, 2048);

        let emb_bf = dequant_gguf_2d_bf16(g, "token_embd.weight")?;
        let embed_w = MemBuffer::upload_host_mapped_or_device(&ctx, &emb_bf)?;
        let out_norm = upload_f32(&ctx, &dequant_gguf_f32(g, "output_norm.weight")?)?;
        let out_name = if g.tensors.iter().any(|t| t.name == "output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let (vocab_off, vocab_local) = local.vocab_range(&cfg);
        let mut w_output = if local.can_shard_vocab(&cfg) {
            upload_qsc_subrows(&ctx, g, sc, out_name, vocab_off, vocab_local)?
        } else {
            upload_qsc(&ctx, g, sc, out_name)?
        };

        let mut blocks = Vec::with_capacity(cfg.layers.len());
        let mut m_idx = 0usize;
        let mut a_idx = 0usize;
        for (il, &kind) in cfg.layers.iter().enumerate() {
            let il_u = il as u32;
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = upload_f32(&ctx, &dequant_gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let body = match kind {
                NemotronHLayerKind::Mamba2 => {
                    let (w_in, conv_w, conv_b, params_cat, ssm_norm, w_out) = if local.n > 1 {
                        let full_inner = cfg.ssm_d_inner as usize;
                        let full_group = cfg.ssm_n_group as usize;
                        let d_state = cfg.ssm_d_state as usize;
                        let li = local.d_inner(&cfg);
                        let lg = local.ssm_g(&cfg);
                        let lh = local.ssm_h(&cfg);
                        let ld_xbc = local.d_xbc(&cfg);
                        let wi_name = pfx("ssm_in.weight");
                        let wi_rows = local.d_in(&cfg);
                        let ranges = vec![
                            (local.rank * li, li),
                            (full_inner + local.rank * li, li),
                            (2 * full_inner + local.rank * lg * d_state, lg * d_state),
                            (2 * full_inner + full_group * d_state + local.rank * lg * d_state, lg * d_state),
                            (2 * full_inner + 2 * full_group * d_state + local.rank * lh, lh),
                        ];
                        let w_in = upload_qsc_rows(&ctx, g, sc, &wi_name, &ranges)?;
                        ensure!(w_in.rows == wi_rows, "ssm_in local rows {} != {}", w_in.rows, wi_rows);
                        let full_conv_w = dequant_gguf_f32(g, &pfx("ssm_conv1d.weight"))?;
                        let full_conv_b = dequant_gguf_f32(g, &pfx("ssm_conv1d.bias"))?;
                        let conv_k = cfg.ssm_d_conv as usize;
                        let mut cw = Vec::with_capacity(ld_xbc * conv_k);
                        let mut cb = Vec::with_capacity(ld_xbc);
                        let ch_ranges = [
                            (local.rank * li, li),
                            (full_inner + local.rank * lg * d_state, lg * d_state),
                            (full_inner + full_group * d_state + local.rank * lg * d_state, lg * d_state),
                        ];
                        for (c0, nc) in ch_ranges {
                            cb.extend_from_slice(&full_conv_b[c0..c0 + nc]);
                            for c in c0..c0 + nc {
                                cw.extend_from_slice(&full_conv_w[c * conv_k..(c + 1) * conv_k]);
                            }
                        }
                        let conv_w = upload_f32(&ctx, &cw)?;
                        let conv_b = upload_f32(&ctx, &cb)?;
                        let dt_b = dequant_gguf_f32(g, &pfx("ssm_dt.bias"))?;
                        let ssm_a = dequant_gguf_f32(g, &pfx("ssm_a"))?;
                        let ssm_d = dequant_gguf_f32(g, &pfx("ssm_d"))?;
                        let h0 = local.rank * lh;
                        let mut pcat = Vec::with_capacity(3 * lh);
                        pcat.extend_from_slice(&dt_b[h0..h0 + lh]);
                        pcat.extend_from_slice(&ssm_a[h0..h0 + lh]);
                        pcat.extend_from_slice(&ssm_d[h0..h0 + lh]);
                        let params_cat = upload_f32(&ctx, &pcat)?;
                        let full_norm = dequant_gguf_f32(g, &pfx("ssm_norm.weight"))?;
                        let ssm_norm = upload_f32(&ctx, &full_norm[local.rank * li..(local.rank + 1) * li])?;
                        let won_name = pfx("ssm_out.weight");
                        let w_out = upload_qsc_cols(&ctx, g, sc, &won_name, cfg.n_embd as usize, local.rank * li, li)?;
                        (w_in, conv_w, conv_b, params_cat, ssm_norm, w_out)
                    } else {
                        let w_in = upload_qsc(&ctx, g, sc, &pfx("ssm_in.weight"))?;
                        let conv_w = upload_f32(&ctx, &dequant_gguf_f32(g, &pfx("ssm_conv1d.weight"))?)?;
                        let conv_b = upload_f32(&ctx, &dequant_gguf_f32(g, &pfx("ssm_conv1d.bias"))?)?;
                        let dt_b = dequant_gguf_f32(g, &pfx("ssm_dt.bias"))?;
                        let ssm_a = dequant_gguf_f32(g, &pfx("ssm_a"))?;
                        let ssm_d = dequant_gguf_f32(g, &pfx("ssm_d"))?;
                        let mut pcat = Vec::with_capacity(dt_b.len() * 3);
                        pcat.extend_from_slice(&dt_b);
                        pcat.extend_from_slice(&ssm_a);
                        pcat.extend_from_slice(&ssm_d);
                        let params_cat = upload_f32(&ctx, &pcat)?;
                        let ssm_norm = upload_f32(&ctx, &dequant_gguf_f32(g, &pfx("ssm_norm.weight"))?)?;
                        let w_out = upload_qsc(&ctx, g, sc, &pfx("ssm_out.weight"))?;
                        (w_in, conv_w, conv_b, params_cat, ssm_norm, w_out)
                    };
                    let cur = m_idx;
                    m_idx += 1;
                    NhBlockBody::Mamba2 { m_idx: cur, w_in, conv_w, conv_b, params_cat, ssm_norm, w_out }
                }
                NemotronHLayerKind::Attention => {
                    let (w_q, w_k, w_v, w_o) = if local.n > 1 {
                        let lqd = local.qd(&cfg);
                        let lkvd = local.kvd(&cfg);
                        let full_qd = cfg.q_dim() as usize;
                        let full_kvd = cfg.kv_dim() as usize;
                        let q = upload_qsc_subrows(&ctx, g, sc, &pfx("attn_q.weight"), local.rank * lqd, lqd)?;
                        let k = upload_qsc_subrows(&ctx, g, sc, &pfx("attn_k.weight"), local.rank * lkvd, lkvd)?;
                        let v = upload_qsc_subrows(&ctx, g, sc, &pfx("attn_v.weight"), local.rank * lkvd, lkvd)?;
                        let o = upload_qsc_cols(&ctx, g, sc, &pfx("attn_output.weight"), cfg.n_embd as usize, local.rank * lqd, lqd)?;
                        ensure!(q.rows == lqd && k.rows == lkvd && v.rows == lkvd && o.cols == lqd && full_qd == q.rows * local.n && full_kvd == k.rows * local.n, "attention TP dims mismatch");
                        (q, k, v, o)
                    } else {
                        (
                            upload_qsc(&ctx, g, sc, &pfx("attn_q.weight"))?,
                            upload_qsc(&ctx, g, sc, &pfx("attn_k.weight"))?,
                            upload_qsc(&ctx, g, sc, &pfx("attn_v.weight"))?,
                            upload_qsc(&ctx, g, sc, &pfx("attn_output.weight"))?,
                        )
                    };
                    let cur = a_idx;
                    a_idx += 1;
                    NhBlockBody::Attention { a_idx: cur, w_q, w_k, w_v, w_o }
                }
                NemotronHLayerKind::DenseMlp => {
                    let (w_up, w_dn) = if local.n > 1 {
                        let lff = local.ff_dense(&cfg);
                        (
                            upload_qsc_subrows(&ctx, g, sc, &pfx("ffn_up.weight"), local.rank * lff, lff)?,
                            upload_qsc_cols(&ctx, g, sc, &pfx("ffn_down.weight"), cfg.n_embd as usize, local.rank * lff, lff)?,
                        )
                    } else {
                        (
                            upload_qsc(&ctx, g, sc, &pfx("ffn_up.weight"))?,
                            upload_qsc(&ctx, g, sc, &pfx("ffn_down.weight"))?,
                        )
                    };
                    NhBlockBody::DenseMlp { w_up, w_dn }
                }
                NemotronHLayerKind::Moe => NhBlockBody::Moe(Box::new(load_moe_weights(&ctx, g, sc, &cfg, il_u, local)?)),
            };
            blocks.push(NhBlock { attn_norm, body });
        }

        // Optional inline or external MTP (`nextn`) head
        let mut mtp = if load_mtp {
            let mtp_src = if let Some((mg, msc)) = ext_mtp {
                let il = mg
                    .tensors
                    .iter()
                    .find_map(|t| {
                        t.name
                            .strip_prefix("blk.")
                            .and_then(|s| s.strip_suffix(".nextn.eh_proj.weight"))
                            .and_then(|n| n.parse::<u32>().ok())
                    })
                    .or(cfg.mtp_layer_idx);
                il.map(|i| (mg, msc, i))
            } else {
                cfg.mtp_layer_idx.map(|i| (g, sc, i))
            };
            if let Some((mg, msc, il)) = mtp_src {
                let pfx = |s: &str| format!("blk.{il}.{s}");
                let enorm = upload_f32(&ctx, &dequant_gguf_f32(mg, &pfx("nextn.enorm.weight"))?)?;
                let hnorm = upload_f32(&ctx, &dequant_gguf_f32(mg, &pfx("nextn.hnorm.weight"))?)?;
                let w_eh = upload_qsc(&ctx, mg, msc, &pfx("nextn.eh_proj.weight"))?;
                let attn_norm = upload_f32(&ctx, &dequant_gguf_f32(mg, &pfx("attn_norm.weight"))?)?;
                let (w_q, w_k, w_v, w_o) = if local.n > 1 {
                    let lqd = local.qd(&cfg);
                    let lkvd = local.kvd(&cfg);
                    (
                        upload_qsc_subrows(&ctx, mg, msc, &pfx("attn_q.weight"), local.rank * lqd, lqd)?,
                        upload_qsc_subrows(&ctx, mg, msc, &pfx("attn_k.weight"), local.rank * lkvd, lkvd)?,
                        upload_qsc_subrows(&ctx, mg, msc, &pfx("attn_v.weight"), local.rank * lkvd, lkvd)?,
                        upload_qsc_cols(&ctx, mg, msc, &pfx("attn_output.weight"), cfg.n_embd as usize, local.rank * lqd, lqd)?,
                    )
                } else {
                    (
                        upload_qsc(&ctx, mg, msc, &pfx("attn_q.weight"))?,
                        upload_qsc(&ctx, mg, msc, &pfx("attn_k.weight"))?,
                        upload_qsc(&ctx, mg, msc, &pfx("attn_v.weight"))?,
                        upload_qsc(&ctx, mg, msc, &pfx("attn_output.weight"))?,
                    )
                };
                let post_attn_norm = upload_f32(&ctx, &dequant_gguf_f32(mg, &pfx("post_attention_norm.weight"))?)?;
                let ffn = if mg.tensors.iter().any(|t| t.name == pfx("ffn_up_exps.weight")) {
                    NhMtpFfn::Moe(Box::new(load_moe_weights(&ctx, mg, msc, &cfg, il, local)?))
                } else if local.n > 1 {
                    let lff = local.ff_dense(&cfg);
                    NhMtpFfn::Dense {
                        w_up: upload_qsc_subrows(&ctx, mg, msc, &pfx("ffn_up.weight"), local.rank * lff, lff)?,
                        w_dn: upload_qsc_cols(&ctx, mg, msc, &pfx("ffn_down.weight"), cfg.n_embd as usize, local.rank * lff, lff)?,
                    }
                } else {
                    NhMtpFfn::Dense {
                        w_up: upload_qsc(&ctx, mg, msc, &pfx("ffn_up.weight"))?,
                        w_dn: upload_qsc(&ctx, mg, msc, &pfx("ffn_down.weight"))?,
                    }
                };
                let shared_head_norm = upload_f32(&ctx, &dequant_gguf_f32(mg, &pfx("nextn.shared_head_norm.weight"))?)?;
                let sh_head_name = pfx("nextn.shared_head.output.weight");
                let w_head_own = if mg.tensors.iter().any(|t| t.name == sh_head_name) {
                    Some(if local.can_shard_vocab(&cfg) {
                        upload_qsc_subrows(&ctx, mg, msc, &sh_head_name, vocab_off, vocab_local)?
                    } else {
                        upload_qsc(&ctx, mg, msc, &sh_head_name)?
                    })
                } else {
                    None
                };
                Some(NhMtpWeights {
                    enorm,
                    hnorm,
                    w_eh,
                    attn_norm,
                    w_q,
                    w_k,
                    w_v,
                    w_o,
                    post_attn_norm,
                    ffn,
                    shared_head_norm,
                    w_head_own,
                })
            } else {
                None
            }
        } else {
            None
        };
        let has_mtp = mtp.is_some();

        // Repack every dense `NVFP4` linear into the warp-coalesced `sm_120a`/`sm_121a` MMA layout.
        if kernels.sm.has_nvfp4_hw() {
            let mut repack_moe = |m: &mut NhMoeWeights| -> Result<()> {
                if let Some(w) = &mut m.w_lat_down { w.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?; }
                if let Some(w) = &mut m.w_lat_up { w.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?; }
                if let Some(w) = &mut m.w_sh_up { w.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?; }
                if let Some(w) = &mut m.w_sh_dn { w.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?; }
                Ok(())
            };
            for b in &mut blocks {
                match &mut b.body {
                    NhBlockBody::Mamba2 { w_in, w_out, .. } => {
                        w_in.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                        w_out.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                    }
                    NhBlockBody::Attention { w_q, w_k, w_v, w_o, .. } => {
                        w_q.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                        w_k.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                        w_v.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                        w_o.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                    }
                    NhBlockBody::DenseMlp { w_up, w_dn } => {
                        w_up.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                        w_dn.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                    }
                    NhBlockBody::Moe(m) => repack_moe(m)?,
                }
            }
            w_output.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
            if let Some(m) = &mut mtp {
                m.w_eh.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                m.w_q.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                m.w_k.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                m.w_v.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                m.w_o.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                if let Some(w) = &mut m.w_head_own { w.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?; }
                match &mut m.ffn {
                    NhMtpFfn::Dense { w_up, w_dn } => {
                        w_up.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                        w_dn.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
                    }
                    NhMtpFfn::Moe(mm) => repack_moe(mm)?,
                }
            }
        }

        let n_mamba = cfg.n_mamba_layers as usize;
        let d_xbc = local.d_xbc(&cfg);
        let d_inner = local.d_inner(&cfg);
        let n_kv_local = local.nkv(&cfg);
        let conv_bank_bytes = (n_mamba * d_xbc * 3 * 4).max(256);
        let ssm_bank_bytes = (n_mamba * d_inner * 128 * 4).max(256);
        let d_conv_state = DeviceBuffer::alloc(&ctx, align256(NH_STATE_BANKS * conv_bank_bytes))?;
        let d_ssm_state = DeviceBuffer::alloc(&ctx, align256(NH_STATE_BANKS * ssm_bank_bytes))?;
        d_conv_state.zero()?;
        d_ssm_state.zero()?;

        let kv_bytes = (cfg.n_attn_layers as usize * ctx_cap * 2 * n_kv_local * 128 * 2).max(256);
        let d_kv_cache = DeviceBuffer::alloc(&ctx, align256(kv_bytes))?;
        let d_mtp_kv_cache = if has_mtp {
            let b = DeviceBuffer::alloc(&ctx, align256((ctx_cap * 2 * n_kv_local * 128 * 2).max(256)))?;
            Some(b)
        } else {
            None
        };

        let scratch = NhScratch::alloc(&ctx, &cfg, chunk, local)?;
        let free_now = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let n_prefix_slots = if free_now > (conv_bank_bytes + ssm_bank_bytes) * 4 + (2usize << 30) {
            2usize
        } else {
            0usize
        };
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        for _ in 0..n_prefix_slots {
            prefix_slots.push(NhPrefixSlot {
                tokens: Vec::new(),
                d_conv_copy: DeviceBuffer::alloc(&ctx, align256(conv_bank_bytes))?,
                d_ssm_copy: DeviceBuffer::alloc(&ctx, align256(ssm_bank_bytes))?,
                d_h_last_copy: DeviceBuffer::alloc(&ctx, align256(cfg.n_embd as usize * 4))?,
                mtp_kv_len: 0,
            });
        }

        let free_after = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let used_mib = vram_baseline_free.saturating_sub(free_after) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "NemotronHCuda loaded ({} {}): {}L {} (E={}, mamba={}, attn={}, moe={}, mtp={}, ctx={}, chunk={}) {:.1} MiB VRAM in {:.0} ms",
            dev.name().unwrap_or_else(|_| "CUDA".into()),
            sm.arch_name(),
            cfg.n_trunk_layers,
            cfg.arch,
            cfg.n_embd,
            cfg.n_mamba_layers,
            cfg.n_attn_layers,
            cfg.is_moe(),
            has_mtp,
            ctx_cap,
            chunk,
            used_mib,
            t0.elapsed().as_secs_f64() * 1e3
        );

        Ok(Self {
            cfg,
            ctx_cap,
            chunk,
            has_mtp,
            last_prefix_hit: 0,
            last_mtp_drafted: 0,
            last_mtp_accepted: 0,
            dev,
            ctx,
            stream,
            kernels,
            embed_w,
            out_norm,
            w_output,
            blocks,
            mtp,
            scratch,
            d_conv_state,
            d_ssm_state,
            conv_bank_bytes,
            ssm_bank_bytes,
            d_kv_cache,
            d_mtp_kv_cache,
            live_bank: 0,
            tok_hist: Vec::new(),
            gpu_kv_tokens: Vec::new(),
            mtp_kv_len: 0,
            prefix_slots,
            next_prefix_evict: 0,
            graph_m1: [None, None],
            graph_verify: [None, None, None],
            graph_mtp: None,
            m1_warmed: [false; 2],
            verify_warmed: [false; 3],
            mtp_warmed: false,
            last_head_row0: 0,
            vram_baseline_free,
            model_path: g.path.clone(),
            kv_snapshot: crate::kv_snapshot::env_path(&g.path),
            tp: tp.map(|t| NhTpState {
                local,
                ep: t.ep,
                syncs_per_step: t.syncs_per_step,
                vocab_gather: t.vocab_gather,
                force_f32_ar: t.force_f32_ar,
                allow_mtp: t.allow_mtp,
                allow_burst: t.allow_burst,
            }),
        })
    }

    pub fn open_default(
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
        load_mtp: bool,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        let dev = resolve_asr_device(device_ordinal)?;
        Self::open_on_device(dev, g, sc, ctx_len, chunk, ext_mtp, load_mtp)
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".into())
    }

    pub fn backend_summary(&self) -> String {
        format!(
            "cuda TP=1 ({}), {} {}, kv=f16",
            self.device_name(),
            self.cfg.arch,
            if self.has_mtp { "mtp+burst" } else { "burst" }
        )
    }

    pub fn vram_used_bytes(&self) -> usize {
        let (raw_free, total) = self.ctx.mem_info().unwrap_or((0, 0));
        let free_now = self.ctx.memory_for_slots().unwrap_or(raw_free);
        if self.vram_baseline_free > free_now {
            self.vram_baseline_free - free_now
        } else {
            total.saturating_sub(free_now)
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
        let kv_tok_bytes = 2 * self.cfg.n_kv as usize * self.cfg.head_dim as usize * 2;
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::NemotronH,
            ident,
            ctx_cap: self.ctx_cap,
            kv_q8: false,
            n_layers: self.cfg.n_trunk_layers as usize,
            kv_tok_bytes,
            mtp: self.mtp.is_some(),
        }
    }

    /// `serve --kv-snapshot`: dump active-bank Mamba-2 conv+SSM state and attention/MTP KV `[0..len)` atomically.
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

        let kv_tok_bytes = 2 * self.cfg.n_kv as usize * self.cfg.head_dim as usize * 2;
        let row_bytes = len * kv_tok_bytes;
        let layer_stride = self.ctx_cap * kv_tok_bytes;
        let n_attn = self.cfg.n_attn_layers as usize;
        let mtp_rows = if self.d_mtp_kv_cache.is_some() { self.mtp_kv_len.min(len) } else { 0 };
        let mtp_row_bytes = mtp_rows * kv_tok_bytes;

        let valid_anchors: Vec<&NhPrefixSlot> = self
            .prefix_slots
            .iter()
            .filter(|ps| !ps.tokens.is_empty() && ps.tokens.len() <= len && self.gpu_kv_tokens.len() >= ps.tokens.len() && self.gpu_kv_tokens[..ps.tokens.len()] == ps.tokens[..])
            .collect();

        let mut w = crate::kv_snapshot::Writer::new(&self.kv_snapshot_header(ident));
        w.usize(len);
        w.usize(mtp_rows);
        w.tokens(&self.tok_hist);

        if self.conv_bank_bytes > 0 {
            let mut buf = vec![0u8; self.conv_bank_bytes];
            let src = self.d_conv_state.ptr() + (self.live_bank * self.conv_bank_bytes) as u64;
            unsafe {
                crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, self.conv_bank_bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
            w.bytes(&buf);
        }
        if self.ssm_bank_bytes > 0 {
            let mut buf = vec![0u8; self.ssm_bank_bytes];
            let src = self.d_ssm_state.ptr() + (self.live_bank * self.ssm_bank_bytes) as u64;
            unsafe {
                crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, self.ssm_bank_bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
            w.bytes(&buf);
        }
        if row_bytes > 0 {
            let mut buf = vec![0u8; row_bytes];
            for al in 0..n_attn {
                let src = self.d_kv_cache.ptr() + (al * layer_stride) as u64;
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, row_bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
        }
        if mtp_row_bytes > 0 {
            let mut buf = vec![0u8; mtp_row_bytes];
            let src = self.d_mtp_kv_cache.as_ref().unwrap().ptr();
            unsafe {
                crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, mtp_row_bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
            w.bytes(&buf);
        }
        w.usize(valid_anchors.len());
        let h_last_bytes = self.cfg.n_embd as usize * 4;
        for ps in &valid_anchors {
            w.usize(ps.tokens.len());
            w.usize(ps.mtp_kv_len);
            w.tokens(&ps.tokens);
            if self.conv_bank_bytes > 0 {
                let mut buf = vec![0u8; self.conv_bank_bytes];
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), ps.d_conv_copy.ptr(), self.conv_bank_bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
            if self.ssm_bank_bytes > 0 {
                let mut buf = vec![0u8; self.ssm_bank_bytes];
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), ps.d_ssm_copy.ptr(), self.ssm_bank_bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
            if h_last_bytes > 0 {
                let mut buf = vec![0u8; h_last_bytes];
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), ps.d_h_last_copy.ptr(), h_last_bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
        }
        let raw = w.finish();
        crate::kv_snapshot::write_atomic(path, &raw)?;
        eprintln!(
            "NemotronH: saved kv snapshot {} ({len} tokens, mtp_rows={mtp_rows}, anchors={}, {:.1} MiB) in {:.1} ms",
            path.display(),
            valid_anchors.len(),
            raw.len() as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(true)
    }

    /// `serve --kv-snapshot`: restore a matching snapshot at startup into bank 0; mismatches start cold cleanly.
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
                eprintln!("NemotronH: kv snapshot {} unreadable: {e}", path.display());
                return Ok(false);
            }
        };
        let t0 = std::time::Instant::now();
        match self.apply_kv_snapshot(&bytes, ident) {
            Ok((len, mtp_rows, n_anchors)) => {
                eprintln!(
                    "NemotronH: restored kv snapshot {} ({len} tokens, mtp_rows={mtp_rows}, anchors={n_anchors}, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("NemotronH: kv snapshot {} ignored: {e}", path.display());
                let _ = self.reset();
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot(&mut self, bytes: &[u8], ident: [u64; 3]) -> Result<(usize, usize, usize)> {
        let mut r = crate::kv_snapshot::Reader::new(bytes)?;
        self.kv_snapshot_header(ident).check(r.header())?;

        let len = r.usize()?;
        let mtp_rows = r.usize()?;
        ensure!(len > 0 && len <= self.ctx_cap, "invalid snapshot length {len}");
        ensure!(mtp_rows <= len, "invalid mtp_rows {mtp_rows} > {len}");
        ensure!(mtp_rows == 0 || self.d_mtp_kv_cache.is_some(), "snapshot requires MTP KV cache");
        let tok_hist = r.tokens(len)?;

        let kv_tok_bytes = 2 * self.cfg.n_kv as usize * self.cfg.head_dim as usize * 2;
        let row_bytes = len * kv_tok_bytes;
        let mtp_row_bytes = mtp_rows * kv_tok_bytes;
        let layer_stride = self.ctx_cap * kv_tok_bytes;
        let n_attn = self.cfg.n_attn_layers as usize;

        self.ctx.bind()?;
        if self.conv_bank_bytes > 0 {
            let s = r.bytes(self.conv_bank_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(self.d_conv_state.ptr(), s.as_ptr(), self.conv_bank_bytes, &self.stream)?;
            }
        }
        if self.ssm_bank_bytes > 0 {
            let s = r.bytes(self.ssm_bank_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(self.d_ssm_state.ptr(), s.as_ptr(), self.ssm_bank_bytes, &self.stream)?;
            }
        }
        if row_bytes > 0 {
            for al in 0..n_attn {
                let dst = self.d_kv_cache.ptr() + (al * layer_stride) as u64;
                let s = r.bytes(row_bytes)?;
                unsafe {
                    crate::runtime::copy_htod_raw_async(dst, s.as_ptr(), row_bytes, &self.stream)?;
                }
            }
        }
        if mtp_row_bytes > 0 {
            let dst = self.d_mtp_kv_cache.as_ref().unwrap().ptr();
            let s = r.bytes(mtp_row_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(dst, s.as_ptr(), mtp_row_bytes, &self.stream)?;
            }
        }
        let n_anchors = r.usize()?;
        let h_last_bytes = self.cfg.n_embd as usize * 4;
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.mtp_kv_len = 0;
        }
        let mut restored_anchors = 0usize;
        for _ in 0..n_anchors {
            let alen = r.usize()?;
            let amtp_len = r.usize()?;
            let atoks = r.tokens(alen)?;
            let conv_s = r.bytes(self.conv_bank_bytes)?;
            let ssm_s = r.bytes(self.ssm_bank_bytes)?;
            let h_s = r.bytes(h_last_bytes)?;
            if restored_anchors < self.prefix_slots.len() {
                let ps = &mut self.prefix_slots[restored_anchors];
                if self.conv_bank_bytes > 0 {
                    unsafe {
                        crate::runtime::copy_htod_raw_async(ps.d_conv_copy.ptr(), conv_s.as_ptr(), self.conv_bank_bytes, &self.stream)?;
                    }
                }
                if self.ssm_bank_bytes > 0 {
                    unsafe {
                        crate::runtime::copy_htod_raw_async(ps.d_ssm_copy.ptr(), ssm_s.as_ptr(), self.ssm_bank_bytes, &self.stream)?;
                    }
                }
                if h_last_bytes > 0 {
                    unsafe {
                        crate::runtime::copy_htod_raw_async(ps.d_h_last_copy.ptr(), h_s.as_ptr(), h_last_bytes, &self.stream)?;
                    }
                }
                ps.tokens = atoks;
                ps.mtp_kv_len = if self.d_mtp_kv_cache.is_some() { amtp_len.min(alen) } else { 0 };
                restored_anchors += 1;
            }
        }
        r.finish()?;
        self.stream.synchronize()?;

        self.live_bank = 0;
        self.tok_hist = tok_hist.clone();
        self.gpu_kv_tokens = tok_hist;
        self.mtp_kv_len = mtp_rows;
        self.last_prefix_hit = 0;
        if restored_anchors == 0 {
            let _ = self.save_prefix_ckpt();
        }
        Ok((len, mtp_rows, restored_anchors))
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.ctx.bind()?;
        self.d_conv_state.zero()?;
        self.d_ssm_state.zero()?;
        self.live_bank = 0;
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.mtp_kv_len = 0;
        self.last_prefix_hit = 0;
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.mtp_kv_len = 0;
        }
        Ok(())
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32]) {
        if self.gpu_kv_tokens.len() > pos0 {
            self.gpu_kv_tokens.truncate(pos0);
        }
        if self.gpu_kv_tokens.len() == pos0 {
            self.gpu_kv_tokens.extend_from_slice(toks);
        }
    }

    pub fn save_prefix_ckpt(&mut self) -> Result<()> {
        let len = self.tok_hist.len();
        if len < 16 || self.prefix_slots.is_empty() {
            return Ok(());
        }
        if self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            return Ok(());
        }
        let slot_idx = self
            .prefix_slots
            .iter()
            .position(|s| s.tokens.len() == len && s.tokens == self.tok_hist)
            .unwrap_or_else(|| {
                let s = self.next_prefix_evict % self.prefix_slots.len();
                self.next_prefix_evict = (s + 1) % self.prefix_slots.len();
                s
            });
        self.ctx.bind()?;
        let src_conv = self.d_conv_state.ptr() + (self.live_bank * self.conv_bank_bytes) as u64;
        let src_ssm = self.d_ssm_state.ptr() + (self.live_bank * self.ssm_bank_bytes) as u64;
        let h_last_bytes = self.cfg.n_embd as usize * 4;
        copy_dtod_async(self.prefix_slots[slot_idx].d_conv_copy.ptr(), src_conv, self.conv_bank_bytes, &self.stream)?;
        copy_dtod_async(self.prefix_slots[slot_idx].d_ssm_copy.ptr(), src_ssm, self.ssm_bank_bytes, &self.stream)?;
        if self.has_mtp && h_last_bytes > 0 {
            copy_dtod_async(self.prefix_slots[slot_idx].d_h_last_copy.ptr(), self.scratch.d_h_last.ptr(), h_last_bytes, &self.stream)?;
        }
        self.stream.synchronize()?;
        let ps = &mut self.prefix_slots[slot_idx];
        ps.tokens.clear();
        ps.tokens.extend_from_slice(&self.tok_hist);
        ps.mtp_kv_len = if self.has_mtp { self.mtp_kv_len.min(len) } else { 0 };
        Ok(())
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32], allow_exact: bool, need_mtp: bool) -> Result<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || l > prompt.len() || (!allow_exact && l == prompt.len()) {
                continue;
            }
            if need_mtp && ps.mtp_kv_len < l.saturating_sub(1) {
                continue;
            }
            if prompt[..l] != ps.tokens[..l] {
                continue;
            }
            if self.gpu_kv_tokens.len() < l || self.gpu_kv_tokens[..l] != ps.tokens[..l] {
                continue;
            }
            if best.map(|(_, bl)| l > bl).unwrap_or(true) {
                best = Some((si, l));
            }
        }
        let Some((si, l)) = best else {
            self.reset()?;
            return Ok(0);
        };
        let ps_mtp_len = self.prefix_slots[si].mtp_kv_len;
        let ps_h_last_ptr = self.prefix_slots[si].d_h_last_copy.ptr();
        self.ctx.bind()?;
        copy_dtod_async(self.d_conv_state.ptr(), self.prefix_slots[si].d_conv_copy.ptr(), self.conv_bank_bytes, &self.stream)?;
        copy_dtod_async(self.d_ssm_state.ptr(), self.prefix_slots[si].d_ssm_copy.ptr(), self.ssm_bank_bytes, &self.stream)?;
        if need_mtp && self.has_mtp && ps_mtp_len + 1 == l && l < prompt.len() {
            // Prime the exact boundary pair `(prompt[l], h[l - 1])` into `d_mtp_kv_cache[l - 1]`
            // so follow-up `prefill(&prompt[l..], true)` has contiguous MTP KV `[0..l]`.
            let _ = self.run_mtp_step(prompt[l], ps_h_last_ptr, l - 1, false)?;
        }
        self.stream.synchronize()?;
        self.live_bank = 0;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.truncate(l);
        self.mtp_kv_len = if need_mtp && self.has_mtp {
            if ps_mtp_len + 1 == l && l < prompt.len() { l } else { ps_mtp_len }
        } else {
            ps_mtp_len.min(l)
        };
        self.last_prefix_hit = l;
        Ok(l)
    }

    /// Launch MoE FFN (`xn` in `d_xn_{bf16,q8,ds}` -> `d_sub` F32 or `d_sub_bf16` BF16; returns `sub_is_bf16`).
    fn launch_moe_ffn(&self, moe: &NhMoeWeights, m: usize, want_bf16_sub: bool) -> Result<bool> {
        let e = self.cfg.n_embd as usize;
        let n_exp = self.cfg.n_expert as usize;
        let k_exp = self.cfg.k_exp as usize;
        let local = self.local();
        let n_ff_exp = local.ff_exp(&self.cfg);
        let n_ff_sh = local.ff_sh(&self.cfg);
        let moe_inp = self.cfg.moe_inp_dim() as usize;

        // 1. Optional shared expert on un-compressed `xn` -> d_sh_sub [m, e] F32
        let has_sh = moe.w_sh_up.is_some() && moe.w_sh_dn.is_some();
        if let (Some(wsu), Some(wsd)) = (&moe.w_sh_up, &moe.w_sh_dn) {
            wsu.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ff_f32.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
            let mut r2 = AsrOpArgs {
                b0: self.scratch.d_ff_f32.ptr(),
                b1: self.scratch.d_ff_bf16.ptr(),
                b2: self.scratch.d_ff_q8.ptr(),
                b3: self.scratch.d_ff_ds.ptr(),
                a0: n_ff_sh as u32,
                ..Default::default()
            };
            let gx = ((n_ff_sh / 32) as u32).div_ceil(8).min(64);
            unsafe {
                self.kernels.launch("nh_relu2_q8", &LaunchConfig::new([gx, m as u32, 1], [256, 1, 1], &self.stream), &mut r2)?;
            }
            wsd.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_ff_bf16.ptr(), self.scratch.d_ff_q8.ptr(), self.scratch.d_ff_ds.ptr(), self.scratch.d_sh_sub.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
        }

        // 2. Router logits (BF16 xn @ F32 w_router^T -> F32 d_router [m, n_exp]) + Top-K sigmoid+bias
        let mut rmm = AsrOpArgs {
            b0: self.scratch.d_xn_bf16.ptr(),
            b1: moe.w_router.ptr(),
            b2: self.scratch.d_router.ptr(),
            a0: e as u32,
            a1: n_exp as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("nt_router_matmul_f32", &LaunchConfig::new([m as u32, (n_exp as u32).div_ceil(8), 1], [256, 1, 1], &self.stream), &mut rmm)?;
        }
        let mut rk = AsrOpArgs {
            b0: self.scratch.d_router.ptr(),
            b1: moe.exp_bias.as_ref().map_or(0, DeviceBuffer::ptr),
            b2: self.scratch.d_top_ids.ptr(),
            b3: self.scratch.d_top_wts.ptr(),
            b4: if m == 1 { self.scratch.d_eoff.ptr() } else { 0 },
            a0: n_exp as u32,
            a1: k_exp as u32,
            a2: u32::from(self.cfg.expert_weights_norm),
            f0: self.cfg.expert_weights_scale,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("nh_moe_router_topk", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut rk)?;
        }

        // 3. Optional LatentMoE down-projection (`xn [m, e] -> d_ff_{bf16,q8,ds} [m, moe_inp]`)
        let (mx_bf16, mx_q8, mx_ds) = if let Some(wld) = &moe.w_lat_down {
            wld.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_moe_lat.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
            let mut q8 = AsrOpArgs {
                b0: self.scratch.d_moe_lat.ptr(),
                b1: self.scratch.d_ff_bf16.ptr(),
                b2: self.scratch.d_ff_q8.ptr(),
                b3: self.scratch.d_ff_ds.ptr(),
                a0: moe_inp as u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("nd_f32_to_bf16_q8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut q8)?;
            }
            (self.scratch.d_ff_bf16.ptr(), self.scratch.d_ff_q8.ptr(), self.scratch.d_ff_ds.ptr())
        } else {
            (self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr())
        };

        // 4. Routed experts: ungated ReLU^2 up_exps -> qsc_moe_w2_*!
        let up_fmt = canonical_id(moe.w_up_exps.canonical) as i32;
        let dn_fmt = canonical_id(moe.w_dn_exps.canonical) as i32;
        let mut ma = QscMoeArgs {
            w13_codes: moe.w_up_exps.codes.ptr(),
            w13_params: moe.w_up_exps.params.as_ref().map_or(0, DeviceBuffer::ptr),
            w2_codes: moe.w_dn_exps.codes.ptr(),
            w2_params: moe.w_dn_exps.params.as_ref().map_or(0, DeviceBuffer::ptr),
            w13_exp_scale: moe.up_exp_scales.as_ref().map_or(0, DeviceBuffer::ptr),
            w2_exp_scale: moe.dn_exp_scales.as_ref().map_or(0, DeviceBuffer::ptr),
            x_bf16: mx_bf16,
            x_q8: mx_q8,
            x_ds: mx_ds,
            dst2src: self.scratch.d_dst2src.ptr(),
            expert_offsets: self.scratch.d_eoff.ptr(),
            weights: self.scratch.d_top_wts.ptr(),
            mid_q8: self.scratch.d_mid_q8.ptr(),
            mid_ds: self.scratch.d_mid_ds.ptr(),
            partials: self.scratch.d_moe_part.ptr(),
            tokens: m as i32,
            top_k: k_exp as i32,
            n_experts: n_exp as i32,
            hidden: moe_inp as i32,
            inter: n_ff_exp as i32,
            w13_fmt: up_fmt,
            w2_fmt: dn_fmt,
            act_kind: if m == 1 { 0x100 } else { 0 },
            gate_cap: 0.0,
            up_cap: 0.0,
            w3_codes: 0,
            w3_params: 0,
            w3_fmt: -1,
            _pad_w3: 0,
        };
        if m == 1 {
            let k_up = match moe.w_up_exps.canonical {
                Canonical::Iq4Nl => "nh_moe_up_relu2_iq4nl_m1",
                Canonical::Q4_0 => "nh_moe_up_relu2_q4_0_m1",
                Canonical::Q5_0 => "nh_moe_up_relu2_q5_0_m1",
                Canonical::Q5_1 => "nh_moe_up_relu2_q5_1_m1",
                Canonical::Nvfp4 => "nh_moe_up_relu2_nvfp4_m1",
                _ => "nh_moe_up_relu2_generic_m1",
            };
            unsafe {
                self.kernels.launch(k_up, &LaunchConfig::new([k_exp as u32, (n_ff_exp / 32) as u32, 1], [256, 1, 1], &self.stream), &mut ma)?;
            }
            let m1_dn = match moe.w_dn_exps.canonical {
                Canonical::Iq4Nl => Some(("qsc_moe_w2_iq4nl_m1_8l", 32u32)),
                Canonical::Iq4Xs if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq4xs_m1_8l", 32u32)),
                Canonical::Q5K if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_q5k_m1_8l", 32u32)),
                Canonical::Q8 => Some(("qsc_moe_w2_q8_m1_8l", 32u32)),
                Canonical::Q4_0 => Some(("qsc_moe_w2_q4_0_m1", 8u32)),
                Canonical::Q5_0 => Some(("qsc_moe_w2_q5_0_m1", 8u32)),
                Canonical::Q5_1 => Some(("qsc_moe_w2_q5_1_m1", 8u32)),
                Canonical::Iq3S if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq3s_m1_8l", 32u32)),
                Canonical::Iq3Xxs if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq3xxs_m1_8l", 32u32)),
                Canonical::Iq2S if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq2s_m1_8l", 32u32)),
                Canonical::Iq2Xs if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq2xs_m1_8l", 32u32)),
                Canonical::Iq2Xxs if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq2xxs_m1_8l", 32u32)),
                Canonical::Iq1S if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq1s_m1_8l", 32u32)),
                Canonical::Iq1M if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_iq1m_m1_8l", 32u32)),
                Canonical::Nvfp4 if (n_ff_exp & 63) == 0 => Some(("qsc_moe_w2_nvfp4_m1_8l", 32u32)),
                Canonical::Nvfp4 => Some(("qsc_moe_w2_nvfp4_m1", 8u32)),
                Canonical::Q4K if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_q4k_m1", 8u32)),
                Canonical::Q6K if (n_ff_exp & 255) == 0 => Some(("qsc_moe_w2_q6k_m1", 8u32)),
                _ => None,
            };
            if let Some((k_dn, rows_per_cta)) = m1_dn {
                unsafe {
                    self.kernels.launch(k_dn, &LaunchConfig::new([k_exp as u32, (moe_inp as u32).div_ceil(rows_per_cta), 1], [256, 1, 1], &self.stream), &mut ma)?;
                }
            } else {
                // Generic fallback (`Q4_0`, `Q5_0`, `BF16`, non-256-aligned K-quants, etc.): build CSR for M=1!
                let mut csr = AsrOpArgs {
                    b0: self.scratch.d_top_ids.ptr(),
                    b1: self.scratch.d_eoff.ptr(),
                    b2: self.scratch.d_dst2src.ptr(),
                    a0: k_exp as u32,
                    a1: n_exp as u32,
                    a2: 0u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("nt_moe_sort_csr", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut csr)?;
                    self.kernels.launch("qsc_moe_w2_dp4a", &LaunchConfig::new([k_exp as u32, (moe_inp as u32).div_ceil(8), 1], [256, 1, 1], &self.stream), &mut ma)?;
                }
            }
        } else {
            let total_pairs = m * k_exp;
            let mut csr = AsrOpArgs {
                b0: self.scratch.d_top_ids.ptr(),
                b1: self.scratch.d_eoff.ptr(),
                b2: self.scratch.d_dst2src.ptr(),
                a0: total_pairs as u32,
                a1: n_exp as u32,
                a2: 1u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("nt_moe_sort_csr", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut csr)?;
            }
            let grid_b = (total_pairs.clamp(32, 256)) as u32;
            let has_imma32 = self.kernels.sm.has_imma_s8();
            let use_sm120_up = total_pairs > 128
                && self.kernels.sm.has_nvfp4_hw()
                && moe.w_up_exps.canonical == Canonical::Nvfp4
                && (moe_inp & 63) == 0
                && (n_ff_exp & 63) == 0
                && !crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4");
            let imma_up = if total_pairs > 128 && has_imma32 && (moe_inp & 31) == 0 && (n_ff_exp & 31) == 0 {
                match moe.w_up_exps.canonical {
                    Canonical::Q4_0 => Some("nh_moe_up_relu2_q4_0_imma32"),
                    Canonical::Q5_0 => Some("nh_moe_up_relu2_q5_0_imma32"),
                    Canonical::Q5_1 => Some("nh_moe_up_relu2_q5_1_imma32"),
                    Canonical::Iq4Nl => Some("nh_moe_up_relu2_iq4nl_imma32"),
                    Canonical::Q8 => Some("nh_moe_up_relu2_q8_imma32"),
                    _ => None,
                }
            } else {
                None
            };
            if use_sm120_up {
                let m_pad8 = (m + 7) & !7;
                let fp4_bytes = (m_pad8 * (moe_inp / 2) + 255) & !255;
                let n_b64_q = moe_inp / 64;
                let q_threads = if n_b64_q <= 128 { 128u32 } else if n_b64_q <= 256 { 256u32 } else { 512u32 };
                let mut qa = crate::params::QscQuantXArgs {
                    x_bf16: mx_bf16,
                    x_q8: self.scratch.d_moe_part.ptr(),
                    x_ds: self.scratch.d_moe_part.ptr() + fp4_bytes as u64,
                    rows: m as i32,
                    cols: moe_inp as i32,
                };
                unsafe {
                    self.kernels.launch("qsc_quant_x_nvfp4_sm120", &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &self.stream), &mut qa)?;
                    self.kernels.launch("nh_moe_up_relu2_nvfp4_sm120", &LaunchConfig::new([(n_ff_exp as u32).div_ceil(64), grid_b, 1], [256, 1, 1], &self.stream), &mut ma)?;
                }
            } else if let Some(k_up_tc) = imma_up {
                unsafe {
                    self.kernels.launch(k_up_tc, &LaunchConfig::new([(n_ff_exp as u32).div_ceil(64), grid_b, 1], [128, 1, 1], &self.stream), &mut ma)?;
                }
            } else {
                let k_up = match moe.w_up_exps.canonical {
                    Canonical::Iq4Nl => "nt_moe_up_relu2_iq4nl_batch",
                    Canonical::Q4_0 => "nt_moe_up_relu2_q4_0_batch",
                    Canonical::Q5_0 => "nt_moe_up_relu2_q5_0_batch",
                    Canonical::Q5_1 => "nt_moe_up_relu2_q5_1_batch",
                    Canonical::Nvfp4 => "nt_moe_up_relu2_nvfp4_batch",
                    _ => "nt_moe_up_relu2_generic_batch",
                };
                unsafe {
                    self.kernels.launch(k_up, &LaunchConfig::new([(n_ff_exp / 32) as u32, grid_b, 1], [256, 1, 1], &self.stream), &mut ma)?;
                }
            }
            if total_pairs <= 128 || !has_imma32 {
                // Bit-identical 8-lane LPT `w2` matching `qsc_moe_w2_*_m1_8l` for 100% lossless MTP/Burst verify!
                let k_lpt = match moe.w_dn_exps.canonical {
                    Canonical::Iq4Nl => Some("qsc_moe_w2_iq4nl_o1_8l_lpt"),
                    Canonical::Iq4Xs if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq4xs_o1_8l_lpt"),
                    Canonical::Q5K if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_q5k_o1_8l_lpt"),
                    Canonical::Q8 => Some("qsc_moe_w2_q8_o1_8l_lpt"),
                    Canonical::Iq3S if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq3s_o1_8l_lpt"),
                    Canonical::Iq3Xxs if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq3xxs_o1_8l_lpt"),
                    Canonical::Iq2S if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq2s_o1_8l_lpt"),
                    Canonical::Iq2Xs if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq2xs_o1_8l_lpt"),
                    Canonical::Iq2Xxs if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq2xxs_o1_8l_lpt"),
                    Canonical::Iq1S if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq1s_o1_8l_lpt"),
                    Canonical::Iq1M if (n_ff_exp & 255) == 0 => Some("qsc_moe_w2_iq1m_o1_8l_lpt"),
                    Canonical::Nvfp4 if (n_ff_exp & 63) == 0 => Some("qsc_moe_w2_nvfp4_o1_8l_lpt"),
                    _ => None,
                };
                if let Some(k) = k_lpt {
                    unsafe {
                        self.kernels.launch(k, &LaunchConfig::new([(moe_inp as u32).div_ceil(32), total_pairs.min(n_exp) as u32, 1], [256, 1, 1], &self.stream), &mut ma)?;
                    }
                } else {
                    let k_dn = match moe.w_dn_exps.canonical {
                        Canonical::Nvfp4 => "qsc_moe_w2_nvfp4_dp4a",
                        Canonical::Q4K if (n_ff_exp & 255) == 0 => "qsc_moe_w2_q4k_dp4a",
                        Canonical::Q2K if (n_ff_exp & 255) == 0 => "qsc_moe_w2_q2k_dp4a",
                        Canonical::Q3K if (n_ff_exp & 255) == 0 => "qsc_moe_w2_q3k_dp4a",
                        _ => "qsc_moe_w2_dp4a",
                    };
                    unsafe {
                        self.kernels.launch(k_dn, &LaunchConfig::new([total_pairs.min(n_exp) as u32, (moe_inp as u32).div_ceil(8), 1], [256, 1, 1], &self.stream), &mut ma)?;
                    }
                }
            } else {
                let n2_tiles = (moe_inp as u32).div_ceil(64);
                let use_sm120_dn = self.kernels.sm.has_nvfp4_hw()
                    && moe.w_dn_exps.canonical == Canonical::Nvfp4
                    && (n_ff_exp & 63) == 0
                    && n_ff_exp <= 4096
                    && !crate::runner::env_flag("LUNATIC_NO_SM120_NVFP4");
                if use_sm120_dn {
                    let n_sub16 = (n_ff_exp / 16) as u32;
                    let q_threads = n_sub16.next_multiple_of(32).clamp(32, 256);
                    unsafe {
                        self.kernels.launch("qsc_quant_mid_q8_to_nvfp4_sm120", &LaunchConfig::new([total_pairs as u32, 1, 1], [q_threads, 1, 1], &self.stream), &mut ma)?;
                        self.kernels.launch("qsc_moe_w2_nvfp4_sm120", &LaunchConfig::new([n2_tiles, grid_b, 1], [256, 1, 1], &self.stream), &mut ma)?;
                    }
                } else {
                    let (k_dn, g2) = match moe.w_dn_exps.canonical {
                        Canonical::Iq4Nl if (n_ff_exp & 31) == 0 => ("qsc_moe_w2_iq4nl_imma32", [n2_tiles, grid_b, 1]),
                        Canonical::Q8 if (n_ff_exp & 31) == 0 => ("qsc_moe_w2_q8_imma32", [n2_tiles, grid_b, 1]),
                        Canonical::Q4_0 if (n_ff_exp & 31) == 0 => ("qsc_moe_w2_q4_0_imma32", [n2_tiles, grid_b, 1]),
                        Canonical::Q5_0 if (n_ff_exp & 31) == 0 => ("qsc_moe_w2_q5_0_imma32", [n2_tiles, grid_b, 1]),
                        Canonical::Q5_1 if (n_ff_exp & 31) == 0 => ("qsc_moe_w2_q5_1_imma32", [n2_tiles, grid_b, 1]),
                        Canonical::Nvfp4 if (n_ff_exp & 63) == 0 => ("qsc_moe_w2_nvfp4_hmma", [grid_b, n2_tiles, 1]),
                        _ => ("qsc_moe_w2_imma", [grid_b, n2_tiles, 1]),
                    };
                    unsafe {
                        self.kernels.launch(k_dn, &LaunchConfig::new(g2, [128, 1, 1], &self.stream), &mut ma)?;
                    }
                }
            }
        }

        // 5. Reduce weighted partials across top_k (+ optional LatentMoE up-proj + optional shared expert) -> d_sub
        if let Some(wlu) = &moe.w_lat_up {
            let mut red = AsrOpArgs {
                b0: self.scratch.d_moe_lat.ptr(),
                b1: self.scratch.d_moe_part.ptr(),
                b2: 0,
                a0: moe_inp as u32,
                a1: k_exp as u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("nh_moe_reduce_f32", &LaunchConfig::new([(moe_inp as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut red)?;
            }
            let mut q8 = AsrOpArgs {
                b0: self.scratch.d_moe_lat.ptr(),
                b1: self.scratch.d_ff_bf16.ptr(),
                b2: self.scratch.d_ff_q8.ptr(),
                b3: self.scratch.d_ff_ds.ptr(),
                a0: moe_inp as u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("nd_f32_to_bf16_q8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut q8)?;
            }
            wlu.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_ff_bf16.ptr(), self.scratch.d_ff_q8.ptr(), self.scratch.d_ff_ds.ptr(), self.scratch.d_sub.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
            if has_sh {
                let mut add = AsrOpArgs {
                    b0: self.scratch.d_sub.ptr(),
                    b1: self.scratch.d_sh_sub.ptr(),
                    a0: (m * e) as u32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("nh_add_f32_inplace", &LaunchConfig::new([((m * e) as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut add)?;
                }
            }
            Ok(false)
        } else {
            let mut red = AsrOpArgs {
                b0: if want_bf16_sub { self.scratch.d_sub_bf16.ptr() } else { self.scratch.d_sub.ptr() },
                b1: self.scratch.d_moe_part.ptr(),
                b2: if has_sh { self.scratch.d_sh_sub.ptr() } else { 0 },
                a0: e as u32,
                a1: k_exp as u32,
                a2: u32::from(want_bf16_sub),
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("nh_moe_reduce_f32", &LaunchConfig::new([(e as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut red)?;
            }
            Ok(want_bf16_sub)
        }
    }

    fn launch_trunk_body(
        &self,
        m: usize,
        head: HeadMode,
        save_mtp_h: bool,
        seg_info: Option<(usize, u32)>, // (n_segs, max_seg_len)
    ) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let local = self.local();
        let nh = local.nh(&self.cfg);
        let nkv = local.nkv(&self.cfg);
        let qd = local.qd(&self.cfg);
        let d_inner = local.d_inner(&self.cfg);
        let d_xbc = local.d_xbc(&self.cfg);
        let d_in = local.d_in(&self.cfg);
        let ssm_h = local.ssm_h(&self.cfg);
        let ssm_p = self.cfg.ssm_head_dim as usize;
        let ssm_g = local.ssm_g(&self.cfg);
        let ff_dense = local.ff_dense(&self.cfg);
        let eps = self.cfg.rms_eps;
        self.tp_begin()?;
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };
        let seg_ptr = if seg_info.is_some() { self.scratch.d_seg_bounds.ptr() } else { 0 };
        let n_segs = seg_info.map_or(1u32, |(ns, _)| ns as u32);
        let max_q_tiles = seg_info
            .map_or((m as u32).div_ceil(64), |(_, ml)| ml.div_ceil(64))
            .max(1);

        // 0. Embed lookup -> d_h [m, e] F32 + Block 0 attn_norm -> d_xn
        let mut emb = FlintElemArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.embed_w.ptr(),
            h: self.scratch.d_h.ptr(),
            m: m as i32,
            dim: e as i32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("fl_embed_lookup", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut emb)?;
        }
        let mut norm0 = FlintElemArgs {
            h: self.scratch.d_h.ptr(),
            norm_w: self.blocks[0].attn_norm.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: m as i32,
            dim: e as i32,
            flags: 2,
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut norm0)?;
        }

        let n_blk = self.blocks.len();
        let want_bf16_ar = self.tp_use_bf16_ar();
        let sub_out_ptr = if want_bf16_ar { self.scratch.d_sub_bf16.ptr() } else { self.scratch.d_sub.ptr() };
        let sub_out_mode = if want_bf16_ar { 0 } else { 1 };
        for (il, blk) in self.blocks.iter().enumerate() {
            let mut sub_is_bf16 = want_bf16_ar;
            match &blk.body {
                NhBlockBody::Mamba2 { m_idx, w_in, conv_w, conv_b, params_cat, ssm_norm, w_out } => {
                    w_in.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_m_in.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                    let mut cv = AsrOpArgs {
                        b0: self.scratch.d_m_in.ptr(),
                        b1: conv_w.ptr(),
                        b2: conv_b.ptr(),
                        b3: self.d_conv_state.ptr(),
                        b4: self.scratch.d_m_xbc.ptr(),
                        b5: self.scratch.d_frame.ptr(),
                        b6: seg_ptr,
                        a0: m as u32,
                        a1: d_inner as u32,
                        a2: d_xbc as u32,
                        a3: d_in as u32,
                        a4: *m_idx as u32,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("nh_mamba2_conv1d_silu_bank", &LaunchConfig::new([(d_xbc as u32).div_ceil(256), n_segs, 1], [256, 1, 1], &self.stream), &mut cv)?;
                    }
                    let use_ssd = m >= 64
                        && seg_info.is_none()
                        && ssm_p <= 80
                        && self.cfg.ssm_d_state == 128
                        && self.kernels.sm.has_imma_s8()
                        && !env_flag("NH_NO_SSD");
                    if use_ssd {
                        let n_chunks = m.div_ceil(64) as u32;
                        let mut p1 = AsrOpArgs {
                            b0: self.scratch.d_m_in.ptr(),
                            b1: self.scratch.d_m_xbc.ptr(),
                            b2: params_cat.ptr(),
                            b3: self.scratch.d_ssd_states.ptr(),
                            b4: self.scratch.d_ssd_da.ptr(),
                            a0: m as u32,
                            a1: d_inner as u32,
                            a2: (ssm_h as u32) | ((ssm_p as u32) << 16),
                            a3: ssm_g as u32,
                            a4: (d_xbc as u32) | ((d_in as u32) << 16),
                            ..Default::default()
                        };
                        let mut p2 = AsrOpArgs {
                            b0: self.scratch.d_ssd_states.ptr(),
                            b1: self.scratch.d_ssd_da.ptr(),
                            b2: self.d_ssm_state.ptr(),
                            b3: self.scratch.d_frame.ptr(),
                            a0: n_chunks,
                            a1: d_inner as u32,
                            a2: (ssm_h as u32) | ((ssm_p as u32) << 16),
                            a3: *m_idx as u32,
                            ..Default::default()
                        };
                        let mut p3 = AsrOpArgs {
                            b0: self.scratch.d_m_in.ptr(),
                            b1: self.scratch.d_m_xbc.ptr(),
                            b2: params_cat.ptr(),
                            b3: self.scratch.d_ssd_states.ptr(),
                            b4: self.scratch.d_m_y.ptr(),
                            a0: m as u32,
                            a1: d_inner as u32,
                            a2: (ssm_h as u32) | ((ssm_p as u32) << 16),
                            a3: ssm_g as u32,
                            a4: (d_xbc as u32) | ((d_in as u32) << 16),
                            ..Default::default()
                        };
                        let k_out = if ssm_p <= 64 { "nh_ssd_chunk_output_p64_bf16" } else { "nh_ssd_chunk_output_p80_bf16" };
                        unsafe {
                            self.kernels.launch("nh_ssd_chunk_states_bf16", &LaunchConfig::new([ssm_h as u32, n_chunks, 1], [128, 1, 1], &self.stream), &mut p1)?;
                            self.kernels.launch("nh_ssd_state_pass_f32", &LaunchConfig::new([ssm_h as u32, (ssm_p as u32).div_ceil(8), 1], [256, 1, 1], &self.stream), &mut p2)?;
                            self.kernels.launch(k_out, &LaunchConfig::new([ssm_h as u32, n_chunks, 1], [128, 1, 1], &self.stream), &mut p3)?;
                        }
                    } else {
                        let mut sc = AsrOpArgs {
                            b0: self.scratch.d_m_in.ptr(),
                            b1: self.scratch.d_m_xbc.ptr(),
                            b2: params_cat.ptr(),
                            b3: self.d_ssm_state.ptr(),
                            b4: self.scratch.d_m_y.ptr(),
                            b5: self.scratch.d_frame.ptr(),
                            b6: seg_ptr,
                            a0: m as u32,
                            a1: d_inner as u32,
                            a2: (ssm_h as u32) | ((ssm_p as u32) << 16),
                            a3: (ssm_g as u32) | ((*m_idx as u32) << 16),
                            a4: (d_xbc as u32) | ((d_in as u32) << 16),
                            ..Default::default()
                        };
                        unsafe {
                            self.kernels.launch("nh_mamba2_ssm_scan_bank_f32", &LaunchConfig::new([ssm_h as u32, (ssm_p as u32).div_ceil(8), n_segs], [256, 1, 1], &self.stream), &mut sc)?;
                        }
                    }
                    let mut gn = AsrOpArgs {
                        b0: self.scratch.d_m_y.ptr(),
                        b1: ssm_norm.ptr(),
                        b2: self.scratch.d_xn_bf16.ptr(),
                        b3: self.scratch.d_xn_q8.ptr(),
                        b4: self.scratch.d_xn_ds.ptr(),
                        a0: d_inner as u32,
                        a1: (d_inner / ssm_g) as u32,
                        f0: eps,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("nh_mamba2_gnorm_q8", &LaunchConfig::new([ssm_g as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut gn)?;
                    }
                    w_out.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), sub_out_ptr, m, sub_out_mode, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                }
                NhBlockBody::Attention { a_idx, w_q, w_k, w_v, w_o } => {
                    w_q.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                    w_k.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                    w_v.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                    let mut kvs = AsrOpArgs {
                        b0: self.scratch.d_k.ptr(),
                        b1: self.scratch.d_v.ptr(),
                        b2: self.d_kv_cache.ptr(),
                        b3: self.scratch.d_frame.ptr(),
                        a0: *a_idx as u32,
                        a1: self.ctx_cap as u32,
                        a2: nkv as u32,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("nh_kv_store_f16_frame", &LaunchConfig::new([m as u32, nkv as u32, 1], [128, 1, 1], &self.stream), &mut kvs)?;
                    }
                    if m <= 4 && seg_info.is_none() {
                        let mut p1 = AsrOpArgs {
                            b0: self.scratch.d_q.ptr(),
                            b1: self.d_kv_cache.ptr(),
                            b2: self.scratch.d_part_o.ptr(),
                            b3: self.scratch.d_part_ml.ptr(),
                            b4: self.scratch.d_frame.ptr(),
                            a0: (nh as u32) | ((nkv as u32) << 16),
                            a1: *a_idx as u32,
                            a2: self.ctx_cap as u32,
                            a3: NH_SPLIT_K as u32,
                            f0: self.cfg.attn_scale,
                            ..Default::default()
                        };
                        let mut p2 = AsrOpArgs {
                            b0: self.scratch.d_part_o.ptr(),
                            b1: self.scratch.d_part_ml.ptr(),
                            b2: self.scratch.d_xn_bf16.ptr(),
                            b3: self.scratch.d_xn_q8.ptr(),
                            b4: self.scratch.d_xn_ds.ptr(),
                            a0: nh as u32,
                            a1: NH_SPLIT_K as u32,
                            ..Default::default()
                        };
                        unsafe {
                            if nkv > 0 && nh % nkv == 0 && (nh / nkv) <= 16 {
                                self.kernels.launch("nh_attn_nope_decode_gqa_part_d128", &LaunchConfig::new([nkv as u32, NH_SPLIT_K as u32, m as u32], [256, 1, 1], &self.stream), &mut p1)?;
                            } else {
                                self.kernels.launch("nh_attn_nope_decode_part_d128", &LaunchConfig::new([nh as u32, NH_SPLIT_K as u32, m as u32], [128, 1, 1], &self.stream), &mut p1)?;
                            }
                            self.kernels.launch("nh_attn_nope_decode_reduce_q8", &LaunchConfig::new([nh as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut p2)?;
                        }
                    } else {
                        let mut fa = AsrOpArgs {
                            b0: self.scratch.d_q.ptr(),
                            b1: self.d_kv_cache.ptr(),
                            b2: self.scratch.d_attn_out.ptr(),
                            b3: self.scratch.d_frame.ptr(),
                            b4: seg_ptr,
                            a0: m as u32,
                            a1: (nh as u32) | ((nkv as u32) << 16),
                            a2: *a_idx as u32,
                            a3: self.ctx_cap as u32,
                            f0: self.cfg.attn_scale,
                            ..Default::default()
                        };
                        let mut q8 = AsrOpArgs {
                            b0: self.scratch.d_attn_out.ptr(),
                            b1: self.scratch.d_xn_bf16.ptr(),
                            b2: self.scratch.d_xn_q8.ptr(),
                            b3: self.scratch.d_xn_ds.ptr(),
                            a0: qd as u32,
                            ..Default::default()
                        };
                        unsafe {
                            self.kernels.launch("nh_attn_nope_prefill_tc_d128", &LaunchConfig::new([max_q_tiles, nh as u32, n_segs], [128, 1, 1], &self.stream), &mut fa)?;
                            self.kernels.launch("nd_f32_to_bf16_q8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut q8)?;
                        }
                    }
                    w_o.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), sub_out_ptr, m, sub_out_mode, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                }
                NhBlockBody::DenseMlp { w_up, w_dn } => {
                    w_up.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ff_f32.ptr(), m, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                    let mut r2 = AsrOpArgs {
                        b0: self.scratch.d_ff_f32.ptr(),
                        b1: self.scratch.d_ff_bf16.ptr(),
                        b2: self.scratch.d_ff_q8.ptr(),
                        b3: self.scratch.d_ff_ds.ptr(),
                        a0: ff_dense as u32,
                        ..Default::default()
                    };
                    let gx = ((ff_dense / 32) as u32).div_ceil(8).min(64);
                    unsafe {
                        self.kernels.launch("nh_relu2_q8", &LaunchConfig::new([gx, m as u32, 1], [256, 1, 1], &self.stream), &mut r2)?;
                    }
                    w_dn.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_ff_bf16.ptr(), self.scratch.d_ff_q8.ptr(), self.scratch.d_ff_ds.ptr(), sub_out_ptr, m, sub_out_mode, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                }
                NhBlockBody::Moe(moe) => {
                    sub_is_bf16 = self.launch_moe_ffn(moe, m, want_bf16_ar)?;
                }
            }
            self.tp_allreduce_sub(il as i32, m, sub_is_bf16)?;

            // Fused residual add (`d_h += d_sub`) + next layer's `attn_norm` (or final `output_norm`!)
            let next_norm_ptr = if il + 1 < n_blk {
                self.blocks[il + 1].attn_norm.ptr()
            } else {
                self.out_norm.ptr()
            };
            let mut nxt = FlintElemArgs {
                h: self.scratch.d_h.ptr(),
                sub_in: self.scratch.d_sub.ptr(),
                norm_w: next_norm_ptr,
                out_bf16: self.scratch.d_xn_bf16.ptr(),
                out_q8: self.scratch.d_xn_q8.ptr(),
                out_ds: self.scratch.d_xn_ds.ptr(),
                m: m as i32,
                dim: e as i32,
                flags: 0,
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut nxt)?;
            }
        }

        // Optionally save post-trunk `d_h` for MTP (`VerifyAll` saves all `m <= 4` rows; prefill/M=1 saves the last row at slot 0!)
        if save_mtp_h {
            if head == HeadMode::VerifyAll {
                copy_dtod_async(self.scratch.d_h_last.ptr(), self.scratch.d_h.ptr(), m * e * 4, &self.stream)?;
            } else {
                let src_off = (m - 1) * e * 4;
                copy_dtod_async(self.scratch.d_h_last.ptr(), self.scratch.d_h.ptr() + src_off as u64, e * 4, &self.stream)?;
            }
        }

        // Output head + optional argmax
        match head {
            HeadMode::Skip => {}
            HeadMode::LastArgmax | HeadMode::LastLogits => {
                let row0 = m - 1;
                self.w_output.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_xn_bf16.ptr() + (row0 * e * 2) as u64,
                    self.scratch.d_xn_q8.ptr() + (row0 * e) as u64,
                    self.scratch.d_xn_ds.ptr() + (row0 * (e / 16) * 8) as u64,
                    self.scratch.d_logits.ptr(),
                    1,
                    1,
                    0.0,
                    0,
                )?;
                if head == HeadMode::LastArgmax {
                    self.launch_argmax(self.scratch.d_logits.ptr(), self.scratch.d_argmax.ptr(), 1, n_blk as i32)?;
                }
            }
            HeadMode::VerifyAll => {
                self.w_output.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_xn_bf16.ptr(),
                    self.scratch.d_xn_q8.ptr(),
                    self.scratch.d_xn_ds.ptr(),
                    self.scratch.d_logits.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                self.launch_argmax(self.scratch.d_logits.ptr(), self.scratch.d_argmax.ptr(), m, n_blk as i32)?;
            }
        }
        Ok(())
    }

    fn launch_argmax(&self, logits_ptr: u64, out_ptr: u64, rows: usize, sync_idx: i32) -> Result<()> {
        let local = self.local();
        let (vocab_off, vocab_local) = local.vocab_range(&self.cfg);
        let full_vocab = self.cfg.vocab_size as usize;
        let num_parts = 64usize.min(vocab_local.max(1));
        let mut aa = Q4ArgmaxArgs {
            logits: logits_ptr,
            part_vals: self.scratch.d_pvals.ptr(),
            part_idxs: self.scratch.d_pidxs.ptr(),
            out_toks: out_ptr,
            m: rows as i32,
            vocab: vocab_local as i32,
            num_parts: num_parts as i32,
            _pad: 0,
        };
        unsafe {
            self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, rows as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
        }
        if let Some(tp) = &self.tp && local.can_shard_vocab(&self.cfg) {
            tp.ep.vocab_argmax_parts(
                &self.kernels,
                &self.stream,
                sync_idx,
                self.scratch.d_pvals.ptr(),
                self.scratch.d_pidxs.ptr(),
                out_ptr,
                rows,
                num_parts,
                vocab_local,
                vocab_off,
                full_vocab,
            )?;
        } else {
            unsafe {
                self.kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, rows as u32, 1], [64, 1, 1], &self.stream), &mut aa)?;
            }
        }
        Ok(())
    }

    /// Run single-step MTP (`nextn`) given `(next_tok, h_trunk_ptr)` at `mtp_pos`, updating MTP KV cache
    /// and optionally computing the MTP draft token argmax!
    fn launch_mtp_step_body(&self, h_trunk_ptr: u64, want_logits: bool) -> Result<()> {
        let mtp = self.mtp.as_ref().context("MTP weights not loaded")?;
        let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV cache missing")?;
        let e = self.cfg.n_embd as usize;
        let local = self.local();
        let nh = local.nh(&self.cfg);
        let nkv = local.nkv(&self.cfg);
        let ff_dense = local.ff_dense(&self.cfg);
        let eps = self.cfg.rms_eps;
        self.tp_begin()?;
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };

        // 1. Concat [RMSNorm(emb(tok), enorm) | RMSNorm(h_trunk, hnorm)] -> [1, 2*E] -> BF16 + Q8_1_32 -> eh_proj -> d_mtp_h
        let mut cc = AsrOpArgs {
            b0: self.scratch.d_mtp_tokens.ptr(),
            b1: self.embed_w.ptr(),
            b2: h_trunk_ptr,
            b3: mtp.enorm.ptr(),
            b4: mtp.hnorm.ptr(),
            b5: self.scratch.d_ff_f32.ptr(),
            a0: e as u32,
            f0: eps,
            ..Default::default()
        };
        let mut q8_2e = AsrOpArgs {
            b0: self.scratch.d_ff_f32.ptr(),
            b1: self.scratch.d_ff_bf16.ptr(),
            b2: self.scratch.d_ff_q8.ptr(),
            b3: self.scratch.d_ff_ds.ptr(),
            a0: (2 * e) as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("nh_mtp_concat_norm_f32", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut cc)?;
            self.kernels.launch("nd_f32_to_bf16_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut q8_2e)?;
        }
        mtp.w_eh.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_ff_bf16.ptr(), self.scratch.d_ff_q8.ptr(), self.scratch.d_ff_ds.ptr(), self.scratch.d_mtp_h.ptr(), 1, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;

        // 2. MTP Attention (NoPE GQA with dedicated d_mtp_kv_cache)
        let mut anm = FlintElemArgs {
            h: self.scratch.d_mtp_h.ptr(),
            norm_w: mtp.attn_norm.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: 1,
            dim: e as i32,
            flags: 2,
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([1, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut anm)?;
        }
        mtp.w_q.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q.ptr(), 1, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
        mtp.w_k.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), 1, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
        mtp.w_v.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v.ptr(), 1, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
        let mut kvs = AsrOpArgs {
            b0: self.scratch.d_k.ptr(),
            b1: self.scratch.d_v.ptr(),
            b2: mtp_kv.ptr(),
            b3: self.scratch.d_mtp_frame.ptr(),
            a0: 0,
            a1: self.ctx_cap as u32,
            a2: nkv as u32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("nh_kv_store_f16_frame", &LaunchConfig::new([1, nkv as u32, 1], [128, 1, 1], &self.stream), &mut kvs)?;
        }
        if !want_logits {
            return Ok(());
        }
        let mut p1 = AsrOpArgs {
            b0: self.scratch.d_q.ptr(),
            b1: mtp_kv.ptr(),
            b2: self.scratch.d_part_o.ptr(),
            b3: self.scratch.d_part_ml.ptr(),
            b4: self.scratch.d_mtp_frame.ptr(),
            a0: (nh as u32) | ((nkv as u32) << 16),
            a1: 0,
            a2: self.ctx_cap as u32,
            a3: NH_SPLIT_K as u32,
            f0: self.cfg.attn_scale,
            ..Default::default()
        };
        let mut p2 = AsrOpArgs {
            b0: self.scratch.d_part_o.ptr(),
            b1: self.scratch.d_part_ml.ptr(),
            b2: self.scratch.d_xn_bf16.ptr(),
            b3: self.scratch.d_xn_q8.ptr(),
            b4: self.scratch.d_xn_ds.ptr(),
            a0: nh as u32,
            a1: NH_SPLIT_K as u32,
            ..Default::default()
        };
        unsafe {
            if nkv > 0 && nh % nkv == 0 && (nh / nkv) <= 16 {
                self.kernels.launch("nh_attn_nope_decode_gqa_part_d128", &LaunchConfig::new([nkv as u32, NH_SPLIT_K as u32, 1], [256, 1, 1], &self.stream), &mut p1)?;
            } else {
                self.kernels.launch("nh_attn_nope_decode_part_d128", &LaunchConfig::new([nh as u32, NH_SPLIT_K as u32, 1], [128, 1, 1], &self.stream), &mut p1)?;
            }
            self.kernels.launch("nh_attn_nope_decode_reduce_q8", &LaunchConfig::new([nh as u32, 1, 1], [128, 1, 1], &self.stream), &mut p2)?;
        }
        let want_bf16_ar = self.tp_use_bf16_ar();
        let sub_out_ptr = if want_bf16_ar { self.scratch.d_sub_bf16.ptr() } else { self.scratch.d_sub.ptr() };
        let sub_out_mode = if want_bf16_ar { 0 } else { 1 };
        mtp.w_o.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), sub_out_ptr, 1, sub_out_mode, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
        self.tp_allreduce_sub(0, 1, want_bf16_ar)?;

        // 3. Fused residual add + post_attention_norm -> MTP FFN (MoE or Dense ReLU^2)
        let mut pan = FlintElemArgs {
            h: self.scratch.d_mtp_h.ptr(),
            sub_in: self.scratch.d_sub.ptr(),
            norm_w: mtp.post_attn_norm.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: 1,
            dim: e as i32,
            flags: 0,
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([1, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut pan)?;
        }
        match &mtp.ffn {
            NhMtpFfn::Dense { w_up, w_dn } => {
                w_up.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ff_f32.ptr(), 1, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                let mut r2 = AsrOpArgs {
                    b0: self.scratch.d_ff_f32.ptr(),
                    b1: self.scratch.d_ff_bf16.ptr(),
                    b2: self.scratch.d_ff_q8.ptr(),
                    b3: self.scratch.d_ff_ds.ptr(),
                    a0: ff_dense as u32,
                    ..Default::default()
                };
                let gx = ((ff_dense / 32) as u32).div_ceil(8).min(64);
                unsafe {
                    self.kernels.launch("nh_relu2_q8", &LaunchConfig::new([gx, 1, 1], [256, 1, 1], &self.stream), &mut r2)?;
                }
                w_dn.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_ff_bf16.ptr(), self.scratch.d_ff_q8.ptr(), self.scratch.d_ff_ds.ptr(), sub_out_ptr, 1, sub_out_mode, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
                self.tp_allreduce_sub(1, 1, want_bf16_ar)?;
            }
            NhMtpFfn::Moe(moe) => {
                let sub_bf16 = self.launch_moe_ffn(moe, 1, want_bf16_ar)?;
                self.tp_allreduce_sub(1, 1, sub_bf16)?;
            }
        }
        let mut add = AsrOpArgs {
            b0: self.scratch.d_mtp_h.ptr(),
            b1: self.scratch.d_sub.ptr(),
            a0: e as u32,
            ..Default::default()
        };
        // 4. Mean-subtracted LayerNorm `shared_head_norm` -> LM head -> argmax!
        let mut lnm = AsrOpArgs {
            b0: self.scratch.d_mtp_h.ptr(),
            b1: mtp.shared_head_norm.ptr(),
            b2: self.scratch.d_xn_bf16.ptr(),
            b3: self.scratch.d_xn_q8.ptr(),
            b4: self.scratch.d_xn_ds.ptr(),
            a0: e as u32,
            f0: self.cfg.layer_norm_eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("nh_add_f32_inplace", &LaunchConfig::new([(e as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut add)?;
            self.kernels.launch("nh_layernorm_q8", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut lnm)?;
        }
        let head_w = mtp.w_head_own.as_ref().unwrap_or(&self.w_output);
        head_w.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_mtp_logits.ptr(), 1, 1, 0.0, 0, Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len())))?;
        self.launch_argmax(self.scratch.d_mtp_logits.ptr(), self.scratch.d_mtp_argmax.ptr(), 1, 2)
    }

    fn run_mtp_step(&mut self, tok: u32, h_trunk_ptr: u64, mtp_pos: usize, want_logits: bool) -> Result<u32> {
        let t_i32 = tok as i32;
        let fr = [mtp_pos as u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32];
        self.scratch.d_mtp_tokens.write_async(0, bytemuck::bytes_of(&t_i32), &self.stream)?;
        self.scratch.d_mtp_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;
        let use_graph = want_logits && h_trunk_ptr == self.scratch.d_h_last.ptr() && !env_flag("NH_NO_GRAPH");
        if use_graph {
            if let Some(g) = &self.graph_mtp {
                g.launch(&self.stream)?;
            } else if self.mtp_warmed {
                self.graph_mtp = try_capture_graph(&self.stream, || self.launch_mtp_step_body(h_trunk_ptr, true))?;
            } else {
                self.launch_mtp_step_body(h_trunk_ptr, true)?;
                self.mtp_warmed = true;
            }
        } else {
            self.launch_mtp_step_body(h_trunk_ptr, want_logits)?;
        }
        self.mtp_kv_len = mtp_pos + 1;
        if !want_logits {
            return Ok(0);
        }
        self.sync_stream_checked()?;
        let mut out = 0i32;
        self.scratch.d_mtp_argmax.read(0, bytemuck::bytes_of_mut(&mut out))?;
        Ok(out as u32)
    }

    pub fn prefill(&mut self, ids: &[u32], with_mtp: bool) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(self.tok_hist.len() + ids.len() <= self.ctx_cap, "prompt exceeds ctx_cap {}", self.ctx_cap);
        self.ctx.bind()?;
        let use_mtp = with_mtp && self.has_mtp;
        let e = self.cfg.n_embd as usize;
        let n_mamba = self.cfg.n_mamba_layers;

        let mut off = 0usize;
        while off < ids.len() {
            let m = (ids.len() - off).min(self.chunk);
            let is_last = off + m == ids.len();
            let pos0 = self.tok_hist.len();
            let slice = &ids[off..off + m];
            let i32s: Vec<i32> = slice.iter().map(|&t| t as i32).collect();
            let fr = [pos0 as u32, self.live_bank as u32, self.live_bank as u32, 0u32, 3u32, n_mamba, 0u32, 0u32];
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32s), &self.stream)?;
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;
            let head = if is_last { HeadMode::LastArgmax } else { HeadMode::Skip };
            self.launch_trunk_body(m, head, is_last && use_mtp, None)?;
            if is_last {
                self.last_head_row0 = m - 1;
            }
            if use_mtp {
                // Prime MTP KV cache for prompt pairs `(tok[pos+1], h[pos])` (KV-only, skip FFN/head!)
                for j in 0..m.saturating_sub(1) {
                    let hp = self.scratch.d_h.ptr() + (j * e * 4) as u64;
                    let _ = self.run_mtp_step(slice[j + 1], hp, pos0 + j, false)?;
                }
                // If there is another chunk after this one, prime boundary `(ids[off+m], h[m-1])` too!
                if !is_last {
                    let hp = self.scratch.d_h.ptr() + ((m - 1) * e * 4) as u64;
                    let _ = self.run_mtp_step(ids[off + m], hp, pos0 + m - 1, false)?;
                }
            }
            self.sync_stream_checked()?;
            self.record_kv_written(pos0, slice);
            self.tok_hist.extend_from_slice(slice);
            off += m;
        }
        let mut next_tok = 0i32;
        self.scratch.d_argmax.read(0, bytemuck::bytes_of_mut(&mut next_tok))?;
        Ok(next_tok as u32)
    }

    fn advance_m1(&mut self, tok: u32, pos: usize, head: HeadMode, save_mtp: bool) -> Result<()> {
        ensure!(pos < self.ctx_cap, "pos {pos} >= ctx_cap {}", self.ctx_cap);
        self.ctx.bind()?;
        let t_i32 = tok as i32;
        let fr = [pos as u32, self.live_bank as u32, self.live_bank as u32, 0u32, 3u32, self.cfg.n_mamba_layers, 0u32, 0u32];
        self.scratch.d_tokens.write_async(0, bytemuck::bytes_of(&t_i32), &self.stream)?;
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;

        let use_graph = !env_flag("NH_NO_GRAPH") && !env_flag("INK_NO_GRAPH");
        let slot = usize::from(head == HeadMode::LastLogits);
        if let Some(g) = &self.graph_m1[slot] {
            g.launch(&self.stream)?;
        } else if use_graph && self.m1_warmed[slot] {
            self.graph_m1[slot] = try_capture_graph(&self.stream, || self.launch_trunk_body(1, head, self.has_mtp, None))?;
        } else {
            self.launch_trunk_body(1, head, save_mtp || self.has_mtp, None)?;
            self.m1_warmed[slot] = true;
        }
        self.sync_stream_checked()?;
        self.last_head_row0 = 0;
        self.record_kv_written(pos, &[tok]);
        if self.tok_hist.len() == pos {
            self.tok_hist.push(tok);
        }
        Ok(())
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        self.advance_m1(tok, pos, HeadMode::LastArgmax, false)?;
        let mut out = 0i32;
        self.scratch.d_argmax.read(0, bytemuck::bytes_of_mut(&mut out))?;
        Ok(out as u32)
    }

    pub fn verify_batch(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = toks.len();
        ensure!((2..=4).contains(&m), "verify_batch expects m in 2..=4, got {m}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_batch exceeds ctx_cap");
        self.ctx.bind()?;
        let i32s: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        let fr = [pos0 as u32, self.live_bank as u32, 0u32, 1u32, 3u32, self.cfg.n_mamba_layers, 0u32, 0u32];
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32s), &self.stream)?;
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;

        let slot = m - 2;
        let use_graph = !env_flag("NH_NO_GRAPH") && !env_flag("INK_NO_GRAPH");
        let save_mtp = self.has_mtp;
        if let Some(g) = &self.graph_verify[slot] {
            g.launch(&self.stream)?;
        } else if use_graph && self.verify_warmed[slot] {
            self.graph_verify[slot] = try_capture_graph(&self.stream, || self.launch_trunk_body(m, HeadMode::VerifyAll, save_mtp, None))?;
        } else {
            self.launch_trunk_body(m, HeadMode::VerifyAll, save_mtp, None)?;
            self.verify_warmed[slot] = true;
        }
        self.sync_stream_checked()?;
        let mut out = vec![0i32; m];
        self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out.into_iter().map(|x| x as u32).collect())
    }

    fn sync_stream_checked(&self) -> Result<()> {
        self.stream.synchronize()?;
        if let Some(tp) = &self.tp {
            if tp.vocab_gather.is_rdma_aborted() {
                return Err(tp.vocab_gather.rdma_lost_err());
            }
        }
        Ok(())
    }

    fn read_vocab_buf(&self, buf: &DeviceBuffer) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        self.sync_stream_checked()?;
        let local = self.local();
        let (v_off, v_local) = local.vocab_range(&self.cfg);
        let mut part = vec![0.0f32; v_local];
        buf.read(0, bytemuck::cast_slice_mut(&mut part))?;
        if let Some(tp) = &self.tp && local.can_shard_vocab(&self.cfg) {
            tp.vocab_gather.gather(v_off, &part)
        } else {
            Ok(part)
        }
    }

    pub fn read_logits(&self) -> Result<Vec<f32>> {
        self.read_vocab_buf(&self.scratch.d_logits)
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let arg = self.step_m1(tok, pos)?;
        let logits = self.read_logits()?;
        Ok((arg, logits))
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        let hit = self.restore_prefix_or_reset(ids, false, false)?;
        let _ = self.prefill(&ids[hit..], false)?;
        let logits = self.read_logits()?;
        Ok((logits, hit))
    }

    pub fn prime_prefix(&mut self, prefix: &[u32], allow_exact: bool) -> Result<usize> {
        if prefix.len() < 16 {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset(prefix, allow_exact, false)?;
        if hit < prefix.len() {
            let _ = self.prefill(&prefix[hit..], false)?;
            let _ = self.save_prefix_ckpt();
        }
        Ok(prefix.len())
    }

    /// Single-sweep segmented suffix evaluation sharing a common prefix (accelerates `/v1/decisions` & `/v1/systemone`!).
    pub fn eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
        ensure!(!suffixes.is_empty(), "empty suffixes");
        if suffixes.len() == 1 || prefix.is_empty() {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_hit = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (l, h) = self.eval_logits(&full)?;
                total_hit += h;
                out.push(l);
            }
            return Ok((out, total_hit));
        }
        let total_suf: usize = suffixes.iter().map(|s| s.len()).sum();
        if total_suf > self.chunk || prefix.len() + total_suf > self.ctx_cap {
            // Chunked fallback
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_hit = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (l, h) = self.eval_logits(&full)?;
                total_hit += h;
                out.push(l);
            }
            return Ok((out, total_hit));
        }

        // 1. Prime/restore shared prefix once into `self.live_bank`
        let hit = self.restore_prefix_or_reset(prefix, true, false)?;
        if hit < prefix.len() {
            let _ = self.prefill(&prefix[hit..], false)?;
            let _ = self.save_prefix_ckpt();
        }

        // 2. Pack all suffixes into ONE segmented sweep with `dst_mode = 4` (read-only Mamba-2 state!)
        let mut flat_toks = Vec::with_capacity(total_suf);
        let mut seg_bounds = Vec::with_capacity(suffixes.len() * 2);
        let mut last_rows = Vec::with_capacity(suffixes.len());
        let mut max_seg_len = 0u32;
        for suf in suffixes {
            let beg = flat_toks.len() as u32;
            flat_toks.extend(suf.iter().map(|&t| t as i32));
            let end = flat_toks.len() as u32;
            seg_bounds.push(beg);
            seg_bounds.push(end);
            last_rows.push((end - 1) as usize);
            max_seg_len = max_seg_len.max(end - beg);
        }

        let pos0 = self.tok_hist.len();
        let fr = [pos0 as u32, self.live_bank as u32, 4u32, 0u32, 3u32, self.cfg.n_mamba_layers, 0u32, 0u32];
        self.ctx.bind()?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&flat_toks), &self.stream)?;
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;
        self.scratch.d_seg_bounds.write_async(0, bytemuck::cast_slice(&seg_bounds), &self.stream)?;

        self.launch_trunk_body(total_suf, HeadMode::Skip, false, Some((suffixes.len(), max_seg_len)))?;

        // 3. Project ONLY the `suffixes.len()` final rows through `w_output`!
        let e = self.cfg.n_embd as usize;
        let mut results = Vec::with_capacity(suffixes.len());
        for row in last_rows {
            self.w_output.launch_prequant(
                &self.kernels,
                &self.stream,
                self.scratch.d_xn_bf16.ptr() + (row * e * 2) as u64,
                self.scratch.d_xn_q8.ptr() + (row * e) as u64,
                self.scratch.d_xn_ds.ptr() + (row * (e / 16) * 8) as u64,
                self.scratch.d_logits.ptr(),
                1,
                1,
                0.0,
                0,
            )?;
            results.push(self.read_vocab_buf(&self.scratch.d_logits)?);
        }
        // Prefix KV slots `[0..pos0)` were untouched; invalidate `[pos0..)`
        self.gpu_kv_tokens.truncate(pos0);
        let cached_total = hit + (suffixes.len() - 1) * prefix.len();
        Ok((results, cached_total))
    }

    /// Evaluate MTP logits directly after `prompt` + `next_tok` (for CPU parity tests).
    pub fn eval_mtp_after_prompt(&mut self, prompt: &[u32], next_tok: u32) -> Result<Vec<f32>> {
        ensure!(self.has_mtp, "model has no MTP weights");
        self.reset()?;
        let _ = self.prefill(prompt, true)?;
        let _ = self.run_mtp_step(next_tok, self.scratch.d_h_last.ptr(), prompt.len() - 1, true)?;
        self.read_vocab_buf(&self.scratch.d_mtp_logits)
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
        let (allow_mtp, allow_burst) = match &self.tp {
            Some(t) => (t.allow_mtp, t.allow_burst),
            None => (
                !env_flag("NH_NO_MTP"),
                !env_flag("LUNATIC_NO_BURST") && model::suffix::suffix_enabled(),
            ),
        };
        self.generate_stream_with_burst_flags(
            prompt,
            max_new,
            sample,
            use_spec,
            allow_mtp,
            allow_burst,
            prediction_tokens,
            shadow_views,
            sink,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_stream_with_burst_flags(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        use_spec: bool,
        allow_mtp: bool,
        allow_burst: bool,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let mut stats = CudaSpecStats::default();
        let mut out = Vec::with_capacity(max_new.min(256));
        if prompt.is_empty() || max_new == 0 {
            return Ok((out, stats));
        }

        let sampling = sample.filter(|(c, _)| !c.is_greedy());
        let greedy = sampling.is_none();
        let use_mtp = greedy && use_spec && self.has_mtp && allow_mtp;
        let use_burst = greedy && use_spec && allow_burst;
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.vocab_size as usize,
        );

        let t0 = Instant::now();
        let hit = self.restore_prefix_or_reset(prompt, false, use_mtp)?;
        let suffix = &prompt[hit..];
        let mut next_tok = self.prefill(suffix, use_mtp)?;
        let mut rng = sample.map(|(_, s)| s.max(1)).unwrap_or(1);
        let mut logits = Vec::new();
        if let Some((cfg, _)) = sampling {
            logits = self.read_logits()?;
            next_tok = sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
        }
        pp.record(next_tok);
        let _ = self.save_prefix_ckpt();
        stats.cached_tokens = hit;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        self.last_mtp_drafted = 0;
        self.last_mtp_accepted = 0;

        out.push(next_tok);
        if !sink(next_tok) || out.len() >= max_new || self.tok_hist.len() >= self.ctx_cap {
            return Ok((out, stats));
        }

        let mut pos = self.tok_hist.len();
        let e = self.cfg.n_embd as usize;

        if use_mtp {
            let mut drafter = use_burst.then(|| {
                model::burst_draft::ShadowBurstDrafter::new(&self.tok_hist, prediction_tokens, shadow_views)
            });
            let mut gov = model::burst_draft::SpecGovernor::new();
            // `d_h_last[0]` currently holds post-trunk hidden state of `pos - 1`
            while out.len() < max_new && pos < self.ctx_cap {
                let cap = crate::host::max_burst_draft_tokens(out.len(), max_new, pos, self.ctx_cap);
                // Prefer ShadowBurst when it proposes >= 2 confident tokens; otherwise use MTP 1-token draft!
                // Gate wall-clock SpecGovernor pausing to TP=1 so TP=2 ranks never diverge on local jitter.
                let burst_prop = drafter
                    .as_mut()
                    .and_then(|d| (cap >= 2).then(|| d.propose(next_tok, cap)).flatten())
                    .filter(|p| p.tokens.len() >= 2 && (self.tp.is_some() || gov.allow_spec(p)));

                let (batch, is_burst, prop_opt) = if let Some(prop) = burst_prop {
                    let mut b = Vec::with_capacity(1 + prop.tokens.len());
                    b.push(next_tok);
                    b.extend_from_slice(&prop.tokens);
                    // Prime MTP KV for `(next_tok, h[pos-1])` so MTP stays synced!
                    let _ = self.run_mtp_step(next_tok, self.scratch.d_h_last.ptr(), pos - 1, false)?;
                    (b, true, Some(prop))
                } else if cap >= 1 {
                    let draft = self.run_mtp_step(next_tok, self.scratch.d_h_last.ptr(), pos - 1, true)?;
                    (vec![next_tok, draft], false, None)
                } else {
                    let tv = Instant::now();
                    let pred = self.step_m1(next_tok, pos)?;
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                    out.push(pred);
                    if !sink(pred) {
                        break;
                    }
                    next_tok = pred;
                    continue;
                };

                let n_draft = batch.len() - 1;
                let tv = Instant::now();
                let preds = self.verify_batch(&batch, pos)?;
                let elapsed = tv.elapsed().as_secs_f64();
                stats.verify_secs += elapsed;
                stats.rounds += 1;
                stats.drafted += n_draft;
                if !is_burst {
                    self.last_mtp_drafted += n_draft;
                }

                let n_acc = (0..n_draft).take_while(|&j| preds[j] == batch[j + 1]).count();
                stats.accepted += n_acc;
                if !is_burst {
                    self.last_mtp_accepted += n_acc;
                }
                let bonus = preds[n_acc];

                let mut stopped_at: Option<usize> = None;
                for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                    out.push(dt);
                    if !sink(dt) || out.len() >= max_new {
                        stopped_at = Some(j + 1);
                        break;
                    }
                }
                let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                // Commit exact surviving Mamba-2 bank (`(live_bank + eff_keep) & 3`)!
                self.live_bank = (self.live_bank + eff_keep) % NH_STATE_BANKS;
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);

                // Prime MTP KV for accepted intermediate tokens (`j = 0..n_acc`) using saved `d_h_last[j]`,
                // and move `d_h_last[n_acc]` into slot 0 for the next round's `(bonus, h[pos + n_acc])`!
                for j in 0..n_acc {
                    let hp = self.scratch.d_h_last.ptr() + (j * e * 4) as u64;
                    let _ = self.run_mtp_step(batch[j + 1], hp, pos + j, false)?;
                }
                if n_acc > 0 {
                    copy_dtod_async(
                        self.scratch.d_h_last.ptr(),
                        self.scratch.d_h_last.ptr() + (n_acc * e * 4) as u64,
                        e * 4,
                        &self.stream,
                    )?;
                }
                pos += eff_keep;
                if let (Some(d), Some(prop)) = (drafter.as_mut(), prop_opt) {
                    d.record_outcome(&prop, n_acc, bonus);
                    d.push_committed(&batch[..eff_keep]);
                    gov.record_spec_step(elapsed * 1e3, eff_keep);
                } else if let Some(d) = drafter.as_mut() {
                    d.push_committed(&batch[..eff_keep]);
                }

                if stopped_at.is_some() || out.len() >= max_new {
                    break;
                }
                out.push(bonus);
                next_tok = bonus;
                if !sink(bonus) {
                    break;
                }
            }
            let _ = self.save_prefix_ckpt();
            return Ok((out, stats));
        }

        if use_burst {
            let mut drafter = model::burst_draft::ShadowBurstDrafter::new(&self.tok_hist, prediction_tokens, shadow_views);
            let mut gov = model::burst_draft::SpecGovernor::new();
            while out.len() < max_new && pos < self.ctx_cap {
                let cap = crate::host::max_burst_draft_tokens(out.len(), max_new, pos, self.ctx_cap);
                if let Some(prop) = (cap > 0)
                    .then(|| drafter.propose(next_tok, cap))
                    .flatten()
                    .filter(|p| self.tp.is_some() || gov.allow_spec(p))
                {
                    let n_draft = prop.tokens.len();
                    let mut batch = Vec::with_capacity(1 + n_draft);
                    batch.push(next_tok);
                    batch.extend_from_slice(&prop.tokens);
                    let tv = Instant::now();
                    let preds = self.verify_batch(&batch, pos)?;
                    let elapsed = tv.elapsed().as_secs_f64();
                    stats.verify_secs += elapsed;
                    stats.rounds += 1;
                    stats.drafted += n_draft;

                    let n_acc = (0..n_draft).take_while(|&j| preds[j] == batch[j + 1]).count();
                    stats.accepted += n_acc;
                    let bonus = preds[n_acc];

                    let mut stopped_at: Option<usize> = None;
                    for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                        out.push(dt);
                        if !sink(dt) || out.len() >= max_new {
                            stopped_at = Some(j + 1);
                            break;
                        }
                    }
                    let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                    self.live_bank = (self.live_bank + eff_keep) % NH_STATE_BANKS;
                    self.record_kv_written(pos, &batch[..eff_keep]);
                    self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                    pos += eff_keep;
                    drafter.record_outcome(&prop, n_acc, bonus);
                    drafter.push_committed(&batch[..eff_keep]);
                    gov.record_spec_step(elapsed * 1e3, eff_keep);

                    if stopped_at.is_some() || out.len() >= max_new {
                        break;
                    }
                    out.push(bonus);
                    next_tok = bonus;
                    if !sink(bonus) {
                        break;
                    }
                    continue;
                }
                let tv = Instant::now();
                let pred = self.step_m1(next_tok, pos)?;
                let elapsed = tv.elapsed().as_secs_f64();
                stats.verify_secs += elapsed;
                stats.rounds += 1;
                drafter.push_committed(&[next_tok]);
                gov.record_plain_step(elapsed * 1e3);
                pos += 1;
                out.push(pred);
                next_tok = pred;
                if !sink(next_tok) {
                    break;
                }
            }
            let _ = self.save_prefix_ckpt();
            return Ok((out, stats));
        }

        // Plain M=1 greedy or sampled decode
        while out.len() < max_new && pos < self.ctx_cap {
            let tv = Instant::now();
            if let Some((cfg, _)) = sampling {
                self.advance_m1(next_tok, pos, HeadMode::LastLogits, false)?;
                self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                next_tok = sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
            } else {
                next_tok = self.step_m1(next_tok, pos)?;
            }
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            out.push(next_tok);
            if !sink(next_tok) {
                break;
            }
        }
        let _ = self.save_prefix_ckpt();
        Ok((out, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lightning_cfg() -> NemotronHConfig {
        NemotronHConfig {
            arch: "nemotron_h_moe".into(),
            n_trunk_layers: 52,
            layers: Vec::new(),
            has_inline_mtp: true,
            mtp_layer_idx: Some(52),
            n_embd: 2688,
            vocab_size: 131072,
            ctx_len: 1_048_576,
            rms_eps: 1e-5,
            layer_norm_eps: 1e-5,
            n_head: 32,
            n_kv: 2,
            head_dim: 128,
            attn_scale: 1.0 / 128f32.sqrt(),
            n_attn_layers: 6,
            ssm_d_inner: 4096,
            ssm_d_state: 128,
            ssm_n_group: 8,
            ssm_n_head: 64,
            ssm_head_dim: 64,
            ssm_d_conv: 4,
            n_mamba_layers: 23,
            n_ff_dense: 1856,
            n_expert: 128,
            k_exp: 6,
            n_ff_exp: 1856,
            n_ff_sh: 3712,
            moe_latent_size: 0,
            expert_weights_norm: true,
            expert_weights_scale: 2.5,
        }
    }

    #[test]
    fn tp2_local_dims_partition_lightning() {
        let cfg = lightning_cfg();
        for rank in 0..2 {
            let l = NhLocal::new(rank, 2);
            assert_eq!(l.d_inner(&cfg) * 2, cfg.ssm_d_inner as usize);
            assert_eq!(l.d_xbc(&cfg) * 2, cfg.ssm_xbc_dim() as usize);
            assert_eq!(l.d_in(&cfg) * 2, cfg.ssm_in_proj_dim() as usize);
            assert_eq!(l.nh(&cfg) * 2, cfg.n_head as usize);
            assert_eq!(l.nkv(&cfg) * 2, cfg.n_kv as usize);
            assert_eq!(l.ssm_h(&cfg) * 2, cfg.ssm_n_head as usize);
            assert_eq!(l.ssm_g(&cfg) * 2, cfg.ssm_n_group as usize);
            assert_eq!(l.ff_exp(&cfg) * 2, cfg.n_ff_exp as usize);
            assert_eq!(l.ff_sh(&cfg) * 2, cfg.n_ff_sh as usize);
            // 928 is 32-element group aligned for Q5_0/Q5_1 expert slices.
            assert_eq!(l.ff_exp(&cfg) % 32, 0);
        }
        let l0 = NhLocal::new(0, 2);
        let l1 = NhLocal::new(1, 2);
        assert_ne!(l0.qd(&cfg), 0);
        assert_eq!(l0.qd(&cfg), l1.qd(&cfg));
        assert_eq!(l0.vocab_range(&cfg), (0, 65536));
        assert_eq!(l1.vocab_range(&cfg), (65536, 65536));
    }

    #[test]
    fn nemotron_tp2_moe_imma32_and_spec_kernels_embedded() {
        let mut names = std::collections::HashSet::new();
        for &(_, tbl) in crate::CUBIN_TABLES {
            names.clear();
            for &(_, bytes) in tbl {
                names.extend(crate::runtime::cubin_kernel_names(bytes).unwrap());
            }
            for req in [
                "nh_moe_up_relu2_q4_0_m1",
                "nh_moe_up_relu2_q5_0_m1",
                "nt_moe_up_relu2_q4_0_batch",
                "nt_moe_up_relu2_q5_0_batch",
                "nh_moe_up_relu2_q4_0_imma32",
                "nh_moe_up_relu2_q5_0_imma32",
                "nh_moe_up_relu2_iq4nl_imma32",
                "nh_moe_up_relu2_q8_imma32",
                "qsc_moe_w2_q4_0_imma32",
                "qsc_moe_w2_q5_0_imma32",
                "qsc_moe_w2_q5_1_imma32",
            ] {
                assert!(names.contains(req), "missing cubin kernel {req}");
            }
        }
    }
}
