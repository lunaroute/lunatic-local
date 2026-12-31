//! Native zero-`cuBLAS` / zero-`NCCL` CUDA inference engine for **Qwen3.5 / 3.6 / 3.8 (`qwen35` and `qwen35moe`)**
//! supporting both single-card (`TP=1`) and dual-card PCIe (`TP=2`, ~2× memory bandwidth scaling on dense 27B):
//!
//! - 64 dense trunk layers (`48` Gated DeltaNet + `16` Gated Full-Attention `hd = 256`, RoPE-64) + optional `blk.64` `nextn` MTP
//! - Modulo `khead = vhead % n_k_heads` GDN sharding at `TP=2` (`K[0..8)` + `V[0..8)∪[16..24)∪[32..40)` on Rank 0; zero extra syncs)
//! - Reuses `qwen4_ops.cu` (GDN + `hd=256` gated GQA + `q4_mtp_prep_q8` + argmax), `flint_ops.cu` (embed + RMSNorm + SwiGLU),
//!   `qsc_gemv.cu` / `qsc_gemm_imma.cu`, and `tp_comm.cu` (vectorized fused F32-residual `tp2_push_sum_bf16`)
//! - Captured CUDA Graphs (`M=1` & `M=2..4` verify), circular GDN state slots for O(1) MTP rollback, and GPU `Q35PrefixSlot` cache.

use crate::draft_tree::{build_q35_best_first_tree, build_q35_tree_from_selector_parents, q35_tree_max_branches, DraftTree};
use crate::params::{FlintElemArgs, FlintMoeArgs, Ink2VocabRedArgs, Q4ArgmaxArgs, Q4GdnArgs, Q4HcArgs, Q4QsaArgs};
use crate::qsc_cuda::{pdl_cfg, QscLinear, QscMoeExperts, QscMoeScratch};
use crate::runner::{align256, env_flag, try_capture_graph, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    copy_dtod_async, memset_zero_async, Context, Device, DeviceBuffer, Event, GraphExec, Kernels, LaunchConfig,
    MemBuffer, Sm, Stream,
};
use crate::tp::{Tp2Comm, TpBulkMode, TpRankEndpoints, TP2_DEFAULT_SYNCS_PER_STEP};
use crate::weights::upload_f32s;
use anyhow::{bail, ensure, Context as _, Result};
use gguf::{Gguf, GgufType};
use half::bf16;
use model::qwen35::{Qwen35Config, Qwen35Ffn};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const QWEN35_DEFAULT_CHUNK: usize = 512;
const Q35_SPLIT_K: usize = 16;
/// Upper bound for the dense decode attention Split-K (long-context TP=2 needs ~128 CTAs to fill the GPU).
const Q35_MAX_SPLIT_K: usize = 64;
const Q35_STATE_SLOTS: usize = 5;
/// Upper bound on the batched-arena slot count (`LUNATIC_SLOTS` clamp, `row_slot`/`row_pos` buffer cap).
pub const MAX_BATCH_ROWS: usize = 64;
/// Batched decode wave sizes that get a captured CUDA graph (per `(B, greedy)` bucket); any other `B`
/// runs the trunk body directly on every step.
const BATCH_GRAPH_BUCKETS: [usize; 6] = [2, 4, 8, 16, 32, 64];
/// Shortest cached batched-slot prompt that is worth a prefix restore (a snapshot copy of the GDN state
/// costs more than prefilling a handful of tokens).
const Q35_BATCH_PREFIX_MIN: usize = 16;

/// Enable Q8_0 KV cache earlier (`ctx > 2048`) on `< 20 GiB` cards (e.g. RTX 5060 Ti 16GB),
/// keep FP16 KV up to `128K` on `>= 80 GiB` cards (e.g. 96 GiB RTX PRO 6000),
/// and keep `ctx > 8192` on 20–80 GiB cards.
pub fn default_qwen35_kv_q8(total_vram_bytes: usize, ctx_len: usize) -> bool {
    const GIB: usize = 1usize << 30;
    if total_vram_bytes >= 80 * GIB {
        ctx_len > 131_072
    } else {
        (total_vram_bytes > 0 && total_vram_bytes < 20 * GIB && ctx_len > 2_048) || ctx_len > 8_192
    }
}

/// Enable FP16 GDN recurrent state automatically on tight `< 20 GiB` single-card setups (e.g. 27B on 1× 16 GiB)
/// to cut 5-slot GDN state VRAM in half while keeping FP32 default on roomy cards.
pub fn default_qwen35_gdn_fp16(total_vram_bytes: usize, free_after_weights: usize, tp_size: usize) -> bool {
    const GIB: usize = 1usize << 30;
    tp_size <= 1 && total_vram_bytes > 0 && total_vram_bytes < 20 * GIB && free_after_weights < 3 * GIB
}

#[derive(Debug, Clone)]
pub struct Qwen35Routed {
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub scale: f32,
    pub fused_gate_up: bool,
}

#[derive(Debug, Clone)]
pub struct Qwen35CudaConfig {
    pub routed: Option<Qwen35Routed>,
    is_recr: Vec<bool>,
    output_weight: &'static str,
    pub n_embd: u32,
    pub block_count: u32,
    pub nextn_layers: u32,
    pub n_ff: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub rope_dims: u32,
    pub rope_base: f32,
    pub d_inner: u32,
    pub d_state: u32,
    pub conv_kernel: u32,
    pub n_group: u32,
    pub dt_rank: u32,
    pub full_attn_interval: u32,
    pub vocab_size: u32,
    pub max_ctx: u32,
    pub has_mtp: bool,
}

impl Qwen35CudaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let cfg = Qwen35Config::from_gguf(g)?;
        ensure!(cfg.head_dim == 256, "Qwen35Cuda expects attention head_dim=256, got {}", cfg.head_dim);
        ensure!(cfg.d_state == 128, "Qwen35Cuda expects ssm.state_size=128, got {}", cfg.d_state);
        ensure!(cfg.conv_kernel == 4, "Qwen35Cuda expects ssm.conv_kernel=4, got {}", cfg.conv_kernel);
        let (n_ff, routed) = match cfg.ffn {
            Qwen35Ffn::Dense { n_ff } => (n_ff, None),
            Qwen35Ffn::Moe {
                n_expert, n_expert_used, n_ff_exp, n_ff_shexp, expert_weights_scale, fused_gate_up,
            } => {
                ensure!(
                    n_expert <= 256 && (1..=8).contains(&n_expert_used) && n_expert_used <= n_expert,
                    "Qwen35 CUDA router requires 1..=8 selections from at most 256 experts"
                );
                ensure!(
                    cfg.n_embd > 0 && cfg.n_embd % 32 == 0 && n_ff_exp > 0 && n_ff_shexp > 0
                        && n_ff_exp % 32 == 0 && n_ff_shexp % 32 == 0,
                    "Qwen35 CUDA expert dimensions must be positive multiples of 32 for Q8 activations"
                );
                (
                    n_ff_shexp,
                    Some(Qwen35Routed {
                        experts: n_expert as usize,
                        top_k: n_expert_used as usize,
                        inter: n_ff_exp as usize,
                        scale: expert_weights_scale,
                        fused_gate_up,
                    }),
                )
            }
        };
        let mtp_eh = format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer());
        let has_mtp = cfg.has_mtp_block() && g.tensors.iter().any(|t| t.name == mtp_eh);
        let rope_base = if cfg.arch == "qwen35" {
            g.meta.get_f32("qwen35.rope.freq_base").unwrap_or(1_000_000.0)
        } else {
            cfg.rope_base
        };
        Ok(Self {
            output_weight: cfg.output_weight_name(),
            full_attn_interval: g.meta.get_u32(&format!("{}.full_attention_interval", cfg.arch)).unwrap_or(4),
            is_recr: cfg.is_recr,
            routed,
            n_embd: cfg.n_embd,
            block_count: cfg.block_count,
            nextn_layers: cfg.nextn_layers,
            n_ff,
            head_count: cfg.head_count,
            head_count_kv: cfg.head_count_kv,
            head_dim: cfg.head_dim,
            rms_eps: cfg.rms_eps,
            rope_dims: cfg.rope_dims,
            rope_base,
            d_inner: cfg.d_inner,
            d_state: cfg.d_state,
            conv_kernel: cfg.conv_kernel,
            n_group: cfg.n_group,
            dt_rank: cfg.dt_rank,
            vocab_size: cfg.vocab_size,
            max_ctx: cfg.ctx_len,
            has_mtp,
        })
    }

    pub fn n_layer(&self) -> usize {
        (self.block_count - self.nextn_layers) as usize
    }

    pub fn is_attn_layer(&self, il: usize) -> bool {
        !self.is_recr[il]
    }

    pub fn n_attn_layers(&self) -> usize {
        (0..self.n_layer()).filter(|&il| self.is_attn_layer(il)).count()
    }

    pub fn n_gdn_layers(&self) -> usize {
        self.n_layer() - self.n_attn_layers()
    }

    pub fn key_dim(&self) -> usize {
        (self.n_group * self.d_state) as usize
    }

    pub fn value_dim(&self) -> usize {
        self.d_inner as usize
    }

    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    pub fn sharded(&self, tp_size: usize) -> Result<Self> {
        ensure!(tp_size == 1 || tp_size == 2, "unsupported TP size {tp_size}");
        if tp_size == 1 {
            return Ok(self.clone());
        }
        ensure!(self.head_count % 2 == 0 && self.head_count_kv % 2 == 0, "attn heads must be even for TP=2");
        ensure!(self.n_group % 2 == 0 && self.dt_rank % 2 == 0, "GDN heads must be even for TP=2");
        ensure!(self.dt_rank % self.n_group == 0, "dt_rank must be divisible by n_group for modulo TP=2");
        ensure!(self.n_ff % 2 == 0, "n_ff must be even for TP=2");
        let mut s = self.clone();
        s.head_count /= 2;
        s.head_count_kv /= 2;
        s.n_group /= 2;
        s.dt_rank /= 2;
        s.d_inner /= 2;
        s.n_ff /= 2;
        if let Some(routed) = &mut s.routed {
            ensure!(routed.inter % 64 == 0 && s.n_ff % 32 == 0, "TP=2 expert shards need full Q8 blocks");
            routed.inter /= 2;
        }
        Ok(s)
    }

    /// V-head index ranges `(start_head, count)` for rank `tp_rank` preserving `khead = vhead % n_k_heads` locally!
    fn gdn_v_head_ranges(&self, tp_rank: usize, tp_size: usize) -> Vec<(usize, usize)> {
        let nk = self.n_group as usize;
        let nv = self.dt_rank as usize;
        if tp_size <= 1 {
            return vec![(0, nv)];
        }
        let half_k = nk / 2;
        let cycles = nv / nk;
        let mut out = Vec::with_capacity(cycles);
        for c in 0..cycles {
            out.push((c * nk + tp_rank * half_k, half_k));
        }
        out
    }
}

/// Raw F32 values of the companion `<stem>.scale` tensor when the source GGUF tensor is `NVFP4`.
fn read_nvfp4_companion_scales(g: &Gguf, weight_name: &str) -> Result<Option<Vec<f32>>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == weight_name)
        .with_context(|| format!("missing GGUF tensor {weight_name}"))?;
    if t.ty != Some(GgufType::Nvfp4) {
        return Ok(None);
    }
    let mut sname = weight_name.strip_suffix(".weight").map(|s| format!("{s}.scale"));
    if !sname.as_deref().is_some_and(|s| g.tensors.iter().any(|t| t.name == s)) {
        let alt = format!("{weight_name}.scale");
        sname = g.tensors.iter().any(|t| t.name == alt).then_some(alt);
    }
    let Some(sname) = sname else { return Ok(None) };
    let b = g.tensor_bytes(&sname)?;
    let n = b.len() / 4;
    Ok(Some(
        (0..n)
            .map(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect(),
    ))
}

/// Scalar F32 companion `<stem>.scale` for an `NVFP4` GGUF weight (`None` when the tensor is not `NVFP4`).
pub fn read_nvfp4_scalar_scale(g: &Gguf, weight_name: &str) -> Result<Option<f32>> {
    Ok(read_nvfp4_companion_scales(g, weight_name)?.and_then(|v| v.first().copied()))
}

/// Per-expert `[n_expert]` F32 companion `<stem>.scale` for an `NVFP4` GGUF 3D expert weight.
pub fn read_nvfp4_expert_scales(g: &Gguf, weight_name: &str, n_expert: usize) -> Result<Option<Vec<f32>>> {
    Ok(read_nvfp4_companion_scales(g, weight_name)?.map(|mut v| {
        if v.len() == 1 {
            v.resize(n_expert, v[0]);
        } else {
            v.resize(n_expert, 1.0);
        }
        v
    }))
}

/// Two scalar `.scale` values can share one merged row buffer only when both are absent or equal.
pub(crate) fn scales_match(a: Option<f32>, b: Option<f32>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => (x - y).abs() <= 1e-12,
        _ => false,
    }
}

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let raw = g.tensor_bytes(name)?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, raw, &mut out);
    Ok(out)
}

fn gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let src_rb = (cols / be) * bb;
    let raw = g.tensor_bytes(name)?;
    let scale = read_nvfp4_scalar_scale(g, name)?.unwrap_or(1.0);
    let mut out = vec![0u8; rows * cols * 2];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
    let chunk_r = rows.div_ceil(n_thr).max(1);
    std::thread::scope(|scope| {
        let mut rest = out.as_mut_slice();
        for tid in 0..n_thr {
            let r0 = tid * chunk_r;
            if r0 >= rows {
                break;
            }
            let rc = (rows - r0).min(chunk_r);
            let (dst_chunk, next) = rest.split_at_mut(rc * cols * 2);
            rest = next;
            let src_chunk = &raw[r0 * src_rb..(r0 + rc) * src_rb];
            scope.spawn(move || {
                let mut frow = vec![0.0f32; cols];
                for r in 0..rc {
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

fn slice_f32_ranges(src: &[f32], elem_stride: usize, ranges: &[(usize, usize)]) -> Vec<f32> {
    let total: usize = ranges.iter().map(|&(_, n)| n * elem_stride).sum();
    let mut out = Vec::with_capacity(total);
    for &(r0, cnt) in ranges {
        out.extend_from_slice(&src[r0 * elem_stride..(r0 + cnt) * elem_stride]);
    }
    out
}

enum DevQ35Gu {
    Fused(QscLinear),
    Split { w_gate: QscLinear, w_up: QscLinear },
}

enum DevQ35GdnQkvz {
    Fused(QscLinear),
    Split { w_qkv: QscLinear, w_gate: QscLinear },
}

enum DevQ35GdnBa {
    Fused(QscLinear),
    Split { w_beta: QscLinear, w_alpha: QscLinear },
}

enum DevQ35Attn {
    Gdn {
        gdn_idx: u32,
        w_qkvz: DevQ35GdnQkvz,
        w_ba: DevQ35GdnBa,
        conv_w: DeviceBuffer,
        ssm_dt: DeviceBuffer,
        ssm_a: DeviceBuffer,
        ssm_norm: DeviceBuffer,
        w_ssm_out: QscLinear,
    },
    FullAttn {
        attn_idx: u32,
        w_q: QscLinear,
        w_k: QscLinear,
        w_v: QscLinear,
        qk_norms: DeviceBuffer,
        w_o: QscLinear,
    },
}

impl DevQ35Gu {
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        match self {
            DevQ35Gu::Fused(w) => {
                w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
            DevQ35Gu::Split { w_gate, w_up } => {
                w_gate.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        Ok(())
    }
}

impl DevQ35GdnQkvz {
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        match self {
            DevQ35GdnQkvz::Fused(w) => {
                w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
            DevQ35GdnQkvz::Split { w_qkv, w_gate } => {
                w_qkv.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_gate.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        Ok(())
    }
}

impl DevQ35GdnBa {
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        match self {
            DevQ35GdnBa::Fused(w) => {
                w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
            DevQ35GdnBa::Split { w_beta, w_alpha } => {
                w_beta.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_alpha.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        Ok(())
    }
}

enum DevQ35MoeExperts {
    Resident(QscMoeExperts),
    Streamed {
        layer_idx: usize,
        w13_exp_scale: Option<DeviceBuffer>,
        w2_exp_scale: Option<DeviceBuffer>,
    },
}

struct DevQ35Routed {
    router: QscLinear,
    shared_gate: DeviceBuffer,
    experts: DevQ35MoeExperts,
}

impl DevQ35Routed {
    #[allow(clippy::too_many_arguments)]
    fn upload(
        ctx: &Context,
        g: &Gguf,
        sc: &Sidecar,
        layer_idx: Option<usize>,
        pfx: &dyn Fn(&str) -> String,
        cfg: &Qwen35CudaConfig,
        route: &Qwen35Routed,
        rank: usize,
        size: usize,
    ) -> Result<Self> {
        let h = cfg.n_embd as usize;
        let (ne, inter, sh) = (route.experts, route.inter, cfg.n_ff as usize);
        let dontneed = rank + 1 == size;
        let tensor = |suffix: &str, shape: &[usize]| -> Result<String> {
            let name = pfx(suffix);
            let t = sc.tensor(&name).with_context(|| format!("missing .qsc tensor {name}"))?;
            ensure!(
                t.dims.iter().copied().eq(shape.iter().map(|&v| v as u64)),
                "unexpected dimensions for {name}: {:?}, expected {shape:?}",
                t.dims
            );
            Ok(name)
        };
        let router_name = tensor("ffn_gate_inp.weight", &[h, ne])?;
        let router_sc = read_nvfp4_scalar_scale(g, &router_name)?;
        let router = QscLinear::upload_full(ctx, sc, &router_name, router_sc, dontneed)?;
        let gate = gguf_f32(g, &pfx("ffn_gate_inp_shexp.weight"))?;
        ensure!(gate.len() == h, "expected {h} elements in {}", pfx("ffn_gate_inp_shexp.weight"));
        let shared_gate = upload_f32s(ctx, &gate)?;
        tensor("ffn_gate_shexp.weight", &[h, sh])?;
        tensor("ffn_up_shexp.weight", &[h, sh])?;
        tensor("ffn_down_shexp.weight", &[sh, h])?;
        let is_streamed = size == 1
            && layer_idx.is_some_and(|il| sc.bundles().iter().any(|b| b.layer_idx as usize == il));
        let experts = if is_streamed {
            let il = layer_idx.unwrap();
            let down_name = pfx("ffn_down_exps.weight");
            let down_sc = read_nvfp4_expert_scales(g, &down_name, ne)?;
            let w13_exp_scale = if route.fused_gate_up {
                let gu_name = pfx("ffn_gate_up_exps.weight");
                if let Some(s) = read_nvfp4_expert_scales(g, &gu_name, ne)? {
                    let mut both = Vec::with_capacity(2 * ne);
                    both.extend_from_slice(&s);
                    both.extend_from_slice(&s);
                    Some(upload_f32s(ctx, &both)?)
                } else {
                    None
                }
            } else {
                let ge_sc = read_nvfp4_expert_scales(g, &pfx("ffn_gate_exps.weight"), ne)?;
                let ue_sc = read_nvfp4_expert_scales(g, &pfx("ffn_up_exps.weight"), ne)?;
                if ge_sc.is_some() || ue_sc.is_some() {
                    let mut both = Vec::with_capacity(2 * ne);
                    if let Some(gs) = ge_sc.as_deref() {
                        both.extend_from_slice(gs);
                    } else {
                        both.resize(ne, 1.0f32);
                    }
                    if let Some(us) = ue_sc.as_deref() {
                        both.extend_from_slice(us);
                    } else {
                        both.resize(2 * ne, 1.0f32);
                    }
                    Some(upload_f32s(ctx, &both)?)
                } else {
                    None
                }
            };
            let w2_exp_scale = down_sc.as_deref().map(|s| upload_f32s(ctx, s)).transpose()?;
            DevQ35MoeExperts::Streamed {
                layer_idx: il,
                w13_exp_scale,
                w2_exp_scale,
            }
        } else {
            let down = tensor("ffn_down_exps.weight", &[inter, h, ne])?;
            let down_sc = read_nvfp4_expert_scales(g, &down, ne)?;
            if route.fused_gate_up {
                let gu = tensor("ffn_gate_up_exps.weight", &[h, 2 * inter, ne])?;
                let gu_sc = read_nvfp4_expert_scales(g, &gu, ne)?;
                DevQ35MoeExperts::Resident(QscMoeExperts::upload(
                    ctx,
                    sc,
                    &gu,
                    gu_sc.as_deref(),
                    &down,
                    down_sc.as_deref(),
                    ne,
                    inter,
                    h,
                    rank,
                    size,
                    dontneed,
                )?)
            } else {
                let gate = tensor("ffn_gate_exps.weight", &[h, inter, ne])?;
                let up = tensor("ffn_up_exps.weight", &[h, inter, ne])?;
                let gate_sc = read_nvfp4_expert_scales(g, &gate, ne)?;
                let up_sc = read_nvfp4_expert_scales(g, &up, ne)?;
                DevQ35MoeExperts::Resident(QscMoeExperts::upload_split_gate_up(
                    ctx,
                    sc,
                    &gate,
                    &up,
                    gate_sc.as_deref(),
                    up_sc.as_deref(),
                    &down,
                    down_sc.as_deref(),
                    ne,
                    inter,
                    h,
                    rank,
                    size,
                    dontneed,
                )?)
            }
        };
        Ok(Self { router, shared_gate, experts })
    }
}

struct DevQ35Layer {
    routed: Option<DevQ35Routed>,
    attn_norm: DeviceBuffer,
    attn: DevQ35Attn,
    post_norm: DeviceBuffer,
    w_gu: DevQ35Gu,
    w_down: QscLinear,
}

struct DevQ35Mtp {
    enorm_hnorm: DeviceBuffer, // [enorm(e) | hnorm(e)]
    w_eh_proj: QscLinear,      // [e, 2*e]
    attn_norm: DeviceBuffer,
    w_q: QscLinear,
    w_k: QscLinear,
    w_v: QscLinear,
    qk_norms: DeviceBuffer,
    w_o: QscLinear,
    post_norm: DeviceBuffer,
    routed: Option<DevQ35Routed>,
    w_gu: DevQ35Gu,
    w_down: QscLinear,
    shared_head_norm: DeviceBuffer,
}

struct Qwen35Weights {
    embed_w: MemBuffer,
    layers: Vec<DevQ35Layer>,
    out_norm: DeviceBuffer,
    w_output: QscLinear,
    mtp: Option<DevQ35Mtp>,
    vocab_offset: usize,
    local_vocab: usize,
}

#[allow(clippy::too_many_arguments)]
fn upload_gu(
    ctx: &Context,
    sc: &Sidecar,
    g_name: &str,
    u_name: &str,
    g_sc: Option<f32>,
    u_sc: Option<f32>,
    h: usize,
    lff: usize,
    tp_rank: usize,
    tp_size: usize,
    dontneed: bool,
) -> Result<DevQ35Gu> {
    if scales_match(g_sc, u_sc) {
        let parts = [(g_name, tp_rank * lff, lff), (u_name, tp_rank * lff, lff)];
        if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, g_sc, dontneed)? {
            return Ok(DevQ35Gu::Fused(fused));
        }
    }
    if tp_size == 1 {
        Ok(DevQ35Gu::Split {
            w_gate: QscLinear::upload_full(ctx, sc, g_name, g_sc, dontneed)?,
            w_up: QscLinear::upload_full(ctx, sc, u_name, u_sc, dontneed)?,
        })
    } else {
        Ok(DevQ35Gu::Split {
            w_gate: QscLinear::upload_submatrix(ctx, sc, g_name, tp_rank * lff, lff, 0, h, g_sc, dontneed)?,
            w_up: QscLinear::upload_submatrix(ctx, sc, u_name, tp_rank * lff, lff, 0, h, u_sc, dontneed)?,
        })
    }
}

impl DevQ35Routed {
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        self.router.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        Ok(())
    }
}

impl Qwen35Weights {
    /// Repack every eligible `Canonical::Nvfp4` projection in-place into Blackwell `16x64` MMA tiles.
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        if !kernels.sm.has_nvfp4_hw() {
            return Ok(());
        }
        for l in &mut self.layers {
            match &mut l.attn {
                DevQ35Attn::Gdn { w_qkvz, w_ba, w_ssm_out, .. } => {
                    w_qkvz.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_ba.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_ssm_out.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
                DevQ35Attn::FullAttn { w_q, w_k, w_v, w_o, .. } => {
                    w_q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_k.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_v.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_o.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
            }
            l.w_gu.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            l.w_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            if let Some(r) = &mut l.routed {
                r.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        self.w_output.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        if let Some(m) = &mut self.mtp {
            m.w_eh_proj.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            m.w_q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            m.w_k.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            m.w_v.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            m.w_o.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            m.w_gu.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            m.w_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            if let Some(r) = &mut m.routed {
                r.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        ctx: &Context,
        g: &Gguf,
        sc: &Sidecar,
        full_cfg: &Qwen35CudaConfig,
        local_cfg: &Qwen35CudaConfig,
        shared_embed: Option<&MemBuffer>,
        load_mtp: bool,
        tp_rank: usize,
        tp_size: usize,
    ) -> Result<Self> {
        let dontneed = tp_rank + 1 == tp_size;
        let embed_w = if let Some(existing) = shared_embed {
            if existing.is_host_mapped() {
                existing.share_for_context(ctx, &[])?
            } else {
                let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
                existing.share_for_context(ctx, &emb_bf)?
            }
        } else {
            let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
            MemBuffer::upload_host_mapped_or_device(ctx, &emb_bf)?
        };
        if dontneed {
            if let Some(ee) = sc.tensor("token_embd.weight") {
                sc.advise_dontneed(ee);
            }
        }

        let h = full_cfg.n_embd as usize;
        let hd = full_cfg.head_dim as usize;
        let lnh = local_cfg.head_count as usize;
        let lnkv = local_cfg.head_count_kv as usize;
        let lff = local_cfg.n_ff as usize;
        let ds = full_cfg.d_state as usize;
        let kd = full_cfg.key_dim();
        let vd = full_cfg.value_dim();
        let lkd = local_cfg.key_dim();
        let v_head_ranges = full_cfg.gdn_v_head_ranges(tp_rank, tp_size);
        let v_dim_ranges: Vec<(usize, usize)> = v_head_ranges.iter().map(|&(h0, n)| (h0 * ds, n * ds)).collect();
        let mut qkv_dim_ranges = Vec::with_capacity(2 + v_dim_ranges.len());
        qkv_dim_ranges.push((tp_rank * lkd, lkd));
        qkv_dim_ranges.push((kd + tp_rank * lkd, lkd));
        for &(v0, vn) in &v_dim_ranges {
            qkv_dim_ranges.push((2 * kd + v0, vn));
        }

        let n_layer = full_cfg.n_layer();
        let mut layers = Vec::with_capacity(n_layer);
        let mut gdn_idx = 0u32;
        let mut attn_idx = 0u32;

        for il in 0..n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("attn_norm.weight"))?)?;

            let attn = if !full_cfg.is_attn_layer(il) {
                let gi = gdn_idx;
                gdn_idx += 1;
                let qkv_name = pfx("attn_qkv.weight");
                let gate_name = pfx("attn_gate.weight");
                let qkv_gate_fused = pfx("attn_qkv_gate.weight");
                let beta_name = pfx("ssm_beta.weight");
                let alpha_name = pfx("ssm_alpha.weight");
                let beta_alpha_fused = pfx("ssm_beta_alpha.weight");
                let out_name = pfx("ssm_out.weight");

                let w_qkvz = if sc.tensor(&qkv_gate_fused).is_some() {
                    let fused_sc = read_nvfp4_scalar_scale(g, &qkv_gate_fused)?;
                    if tp_size == 1 {
                        DevQ35GdnQkvz::Fused(QscLinear::upload_full(ctx, sc, &qkv_gate_fused, fused_sc, dontneed)?)
                    } else {
                        let mut ranges = qkv_dim_ranges.clone();
                        ranges.extend(v_dim_ranges.iter().map(|&(v0, vn)| (2 * kd + vd + v0, vn)));
                        DevQ35GdnQkvz::Fused(QscLinear::upload_row_ranges(
                            ctx, sc, &qkv_gate_fused, &ranges, 0, h, fused_sc, dontneed,
                        )?)
                    }
                } else {
                    let qkv_sc = read_nvfp4_scalar_scale(g, &qkv_name)?;
                    let gate_sc = read_nvfp4_scalar_scale(g, &gate_name)?;
                    let merged = if scales_match(qkv_sc, gate_sc) {
                        let qkv_parts: [(&str, &[(usize, usize)]); 2] =
                            [(&qkv_name, &qkv_dim_ranges), (&gate_name, &v_dim_ranges)];
                        QscLinear::upload_merged_row_ranges(ctx, sc, &qkv_parts, h, qkv_sc, dontneed)?
                    } else {
                        None
                    };
                    if let Some(fused) = merged {
                        DevQ35GdnQkvz::Fused(fused)
                    } else if tp_size == 1 {
                        DevQ35GdnQkvz::Split {
                            w_qkv: QscLinear::upload_full(ctx, sc, &qkv_name, qkv_sc, dontneed)?,
                            w_gate: QscLinear::upload_full(ctx, sc, &gate_name, gate_sc, dontneed)?,
                        }
                    } else {
                        DevQ35GdnQkvz::Split {
                            w_qkv: QscLinear::upload_row_ranges(ctx, sc, &qkv_name, &qkv_dim_ranges, 0, h, qkv_sc, dontneed)?,
                            w_gate: QscLinear::upload_row_ranges(ctx, sc, &gate_name, &v_dim_ranges, 0, h, gate_sc, dontneed)?,
                        }
                    }
                };

                let w_ba = if sc.tensor(&beta_alpha_fused).is_some() {
                    let fused_sc = read_nvfp4_scalar_scale(g, &beta_alpha_fused)?;
                    if tp_size == 1 {
                        DevQ35GdnBa::Fused(QscLinear::upload_full(ctx, sc, &beta_alpha_fused, fused_sc, dontneed)?)
                    } else {
                        let nv_full = full_cfg.dt_rank as usize;
                        let mut ranges = v_head_ranges.clone();
                        ranges.extend(v_head_ranges.iter().map(|&(h0, n)| (nv_full + h0, n)));
                        DevQ35GdnBa::Fused(QscLinear::upload_row_ranges(
                            ctx, sc, &beta_alpha_fused, &ranges, 0, h, fused_sc, dontneed,
                        )?)
                    }
                } else {
                    let beta_sc = read_nvfp4_scalar_scale(g, &beta_name)?;
                    let alpha_sc = read_nvfp4_scalar_scale(g, &alpha_name)?;
                    let merged = if scales_match(beta_sc, alpha_sc) {
                        let ba_parts: [(&str, &[(usize, usize)]); 2] =
                            [(&beta_name, &v_head_ranges), (&alpha_name, &v_head_ranges)];
                        QscLinear::upload_merged_row_ranges(ctx, sc, &ba_parts, h, beta_sc, dontneed)?
                    } else {
                        None
                    };
                    if let Some(fused) = merged {
                        DevQ35GdnBa::Fused(fused)
                    } else if tp_size == 1 {
                        DevQ35GdnBa::Split {
                            w_beta: QscLinear::upload_full(ctx, sc, &beta_name, beta_sc, dontneed)?,
                            w_alpha: QscLinear::upload_full(ctx, sc, &alpha_name, alpha_sc, dontneed)?,
                        }
                    } else {
                        DevQ35GdnBa::Split {
                            w_beta: QscLinear::upload_row_ranges(ctx, sc, &beta_name, &v_head_ranges, 0, h, beta_sc, dontneed)?,
                            w_alpha: QscLinear::upload_row_ranges(ctx, sc, &alpha_name, &v_head_ranges, 0, h, alpha_sc, dontneed)?,
                        }
                    }
                };

                let out_sc = read_nvfp4_scalar_scale(g, &out_name)?;
                let w_ssm_out = if tp_size == 1 {
                    QscLinear::upload_full(ctx, sc, &out_name, out_sc, dontneed)?
                } else {
                    QscLinear::upload_col_ranges(ctx, sc, &out_name, 0, h, &v_dim_ranges, out_sc, dontneed)?
                };
                let conv_full = gguf_f32(g, &pfx("ssm_conv1d.weight"))?;
                let conv_w = upload_f32s(ctx, &slice_f32_ranges(&conv_full, full_cfg.conv_kernel as usize, &qkv_dim_ranges))?;
                let dt_full = gguf_f32(g, &pfx("ssm_dt.bias"))?;
                let ssm_dt = upload_f32s(ctx, &slice_f32_ranges(&dt_full, 1, &v_head_ranges))?;
                let a_full = gguf_f32(g, &pfx("ssm_a"))?;
                let ssm_a = upload_f32s(ctx, &slice_f32_ranges(&a_full, 1, &v_head_ranges))?;
                let ssm_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("ssm_norm.weight"))?)?;
                DevQ35Attn::Gdn {
                    gdn_idx: gi,
                    w_qkvz,
                    w_ba,
                    conv_w,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    w_ssm_out,
                }
            } else {
                let ai = attn_idx;
                attn_idx += 1;
                let q_name = pfx("attn_q.weight");
                let k_name = pfx("attn_k.weight");
                let v_name = pfx("attn_v.weight");
                let o_name = pfx("attn_output.weight");
                let q_sc = read_nvfp4_scalar_scale(g, &q_name)?;
                let k_sc = read_nvfp4_scalar_scale(g, &k_name)?;
                let v_sc = read_nvfp4_scalar_scale(g, &v_name)?;
                let o_sc = read_nvfp4_scalar_scale(g, &o_name)?;
                let (w_q, w_k, w_v, w_o) = if tp_size == 1 {
                    (
                        QscLinear::upload_full(ctx, sc, &q_name, q_sc, dontneed)?,
                        QscLinear::upload_full(ctx, sc, &k_name, k_sc, dontneed)?,
                        QscLinear::upload_full(ctx, sc, &v_name, v_sc, dontneed)?,
                        QscLinear::upload_full(ctx, sc, &o_name, o_sc, dontneed)?,
                    )
                } else {
                    (
                        QscLinear::upload_submatrix(ctx, sc, &q_name, tp_rank * lnh * 2 * hd, lnh * 2 * hd, 0, h, q_sc, dontneed)?,
                        QscLinear::upload_submatrix(ctx, sc, &k_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, k_sc, dontneed)?,
                        QscLinear::upload_submatrix(ctx, sc, &v_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, v_sc, dontneed)?,
                        QscLinear::upload_submatrix(ctx, sc, &o_name, 0, h, tp_rank * lnh * hd, lnh * hd, o_sc, dontneed)?,
                    )
                };
                let mut qkn = gguf_f32(g, &pfx("attn_q_norm.weight"))?;
                qkn.extend(gguf_f32(g, &pfx("attn_k_norm.weight"))?);
                let qk_norms = upload_f32s(ctx, &qkn)?;
                DevQ35Attn::FullAttn {
                    attn_idx: ai,
                    w_q,
                    w_k,
                    w_v,
                    qk_norms,
                    w_o,
                }
            };

            let post_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
            let routed = full_cfg
                .routed
                .as_ref()
                .map(|r| DevQ35Routed::upload(ctx, g, sc, Some(il), &pfx, full_cfg, r, tp_rank, tp_size))
                .transpose()?;
            let suffix = if routed.is_some() { "_shexp" } else { "" };
            let ffn_name = |part: &str| pfx(&format!("ffn_{part}{suffix}.weight"));
            let gate_name = ffn_name("gate");
            let up_name = ffn_name("up");
            let gate_sc = read_nvfp4_scalar_scale(g, &gate_name)?;
            let up_sc = read_nvfp4_scalar_scale(g, &up_name)?;
            let w_gu = upload_gu(
                ctx,
                sc,
                &gate_name,
                &up_name,
                gate_sc,
                up_sc,
                h,
                lff,
                tp_rank,
                tp_size,
                dontneed,
            )?;
            let down = ffn_name("down");
            let down_sc = read_nvfp4_scalar_scale(g, &down)?;
            let w_down = if tp_size == 1 {
                QscLinear::upload_full(ctx, sc, &down, down_sc, dontneed)?
            } else {
                QscLinear::upload_submatrix(ctx, sc, &down, 0, h, tp_rank * lff, lff, down_sc, dontneed)?
            };

            layers.push(DevQ35Layer {
                routed,
                attn_norm,
                attn,
                post_norm,
                w_gu,
                w_down,
            });
        }

        let out_norm = upload_f32s(ctx, &gguf_f32(g, "output_norm.weight")?)?;
        let vocab = full_cfg.vocab_size as usize;
        let head = full_cfg.output_weight;
        let head_sc = read_nvfp4_scalar_scale(g, head)?;
        let (vocab_offset, local_vocab, w_output) = if tp_size == 2 && vocab >= 32 {
            let half_v = (vocab / 2) & !15;
            let v_off = if tp_rank == 0 { 0 } else { half_v };
            let v_len = if tp_rank == 0 { half_v } else { vocab - half_v };
            let wo = QscLinear::upload_submatrix(ctx, sc, head, v_off, v_len, 0, h, head_sc, dontneed)?;
            (v_off, v_len, wo)
        } else {
            let wo = QscLinear::upload_full(ctx, sc, head, head_sc, dontneed)?;
            (0, vocab, wo)
        };

        let mtp = if load_mtp && full_cfg.has_mtp {
            Some(load_mtp_block(ctx, g, sc, n_layer, full_cfg, local_cfg, tp_rank, tp_size, dontneed)?)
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
            mtp,
            vocab_offset,
            local_vocab,
        })
    }
}

fn load_mtp_block(
    ctx: &Context,
    g: &Gguf,
    sc: &Sidecar,
    mi: usize,
    full_cfg: &Qwen35CudaConfig,
    local_cfg: &Qwen35CudaConfig,
    tp_rank: usize,
    tp_size: usize,
    dontneed: bool,
) -> Result<DevQ35Mtp> {
    let pfx = |s: &str| format!("blk.{mi}.{s}");
    let h = full_cfg.n_embd as usize;
    let hd = full_cfg.head_dim as usize;
    let lnh = local_cfg.head_count as usize;
    let lnkv = local_cfg.head_count_kv as usize;
    let lff = local_cfg.n_ff as usize;
    let routed = if g.tensors.iter().any(|t| t.name == pfx("ffn_gate_inp.weight")) {
        let r = full_cfg.routed.as_ref().context("MTP routed FFN requires a MoE trunk")?;
        Some(DevQ35Routed::upload(ctx, g, sc, None, &pfx, full_cfg, r, tp_rank, tp_size)?)
    } else {
        None
    };
    let mut eh_n = gguf_f32(g, &pfx("nextn.enorm.weight"))?;
    eh_n.extend(gguf_f32(g, &pfx("nextn.hnorm.weight"))?);
    let enorm_hnorm = upload_f32s(ctx, &eh_n)?;
    let eh_name = pfx("nextn.eh_proj.weight");
    let eh_sc = read_nvfp4_scalar_scale(g, &eh_name)?;
    let w_eh_proj = QscLinear::upload_full(ctx, sc, &eh_name, eh_sc, dontneed)?;
    let attn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("attn_norm.weight"))?)?;
    let q_name = pfx("attn_q.weight");
    let k_name = pfx("attn_k.weight");
    let v_name = pfx("attn_v.weight");
    let o_name = pfx("attn_output.weight");
    let q_sc = read_nvfp4_scalar_scale(g, &q_name)?;
    let k_sc = read_nvfp4_scalar_scale(g, &k_name)?;
    let v_sc = read_nvfp4_scalar_scale(g, &v_name)?;
    let o_sc = read_nvfp4_scalar_scale(g, &o_name)?;
    let (w_q, w_k, w_v, w_o) = if tp_size == 1 {
        (
            QscLinear::upload_full(ctx, sc, &q_name, q_sc, dontneed)?,
            QscLinear::upload_full(ctx, sc, &k_name, k_sc, dontneed)?,
            QscLinear::upload_full(ctx, sc, &v_name, v_sc, dontneed)?,
            QscLinear::upload_full(ctx, sc, &o_name, o_sc, dontneed)?,
        )
    } else {
        (
            QscLinear::upload_submatrix(ctx, sc, &q_name, tp_rank * lnh * 2 * hd, lnh * 2 * hd, 0, h, q_sc, dontneed)?,
            QscLinear::upload_submatrix(ctx, sc, &k_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, k_sc, dontneed)?,
            QscLinear::upload_submatrix(ctx, sc, &v_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, v_sc, dontneed)?,
            QscLinear::upload_submatrix(ctx, sc, &o_name, 0, h, tp_rank * lnh * hd, lnh * hd, o_sc, dontneed)?,
        )
    };
    let mut qkn = gguf_f32(g, &pfx("attn_q_norm.weight"))?;
    qkn.extend(gguf_f32(g, &pfx("attn_k_norm.weight"))?);
    let qk_norms = upload_f32s(ctx, &qkn)?;
    let post_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("post_attention_norm.weight"))?)?;
    let suffix = if routed.is_some() { "_shexp" } else { "" };
    let gate_name = pfx(&format!("ffn_gate{suffix}.weight"));
    let up_name = pfx(&format!("ffn_up{suffix}.weight"));
    let gate_sc = read_nvfp4_scalar_scale(g, &gate_name)?;
    let up_sc = read_nvfp4_scalar_scale(g, &up_name)?;
    let w_gu = upload_gu(ctx, sc, &gate_name, &up_name, gate_sc, up_sc, h, lff, tp_rank, tp_size, dontneed)?;
    let down_name = pfx(&format!("ffn_down{suffix}.weight"));
    let down_sc = read_nvfp4_scalar_scale(g, &down_name)?;
    let w_down = if tp_size == 1 {
        QscLinear::upload_full(ctx, sc, &down_name, down_sc, dontneed)?
    } else {
        QscLinear::upload_submatrix(ctx, sc, &down_name, 0, h, tp_rank * lff, lff, down_sc, dontneed)?
    };
    let shared_head_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("nextn.shared_head_norm.weight"))?)?;
    Ok(DevQ35Mtp {
        enorm_hnorm,
        w_eh_proj,
        attn_norm,
        w_q,
        w_k,
        w_v,
        qk_norms,
        w_o,
        post_norm,
        routed,
        w_gu,
        w_down,
        shared_head_norm,
    })
}

/// Find the MTP block index in an external `mtp-*.gguf` whose `blk.{mi}.nextn.eh_proj.weight`
/// matches `[2 * embd, embd]`.
fn find_qwen35_mtp_block(g: &Gguf, embd: u32) -> Option<usize> {
    let want = [2 * embd as u64, embd as u64];
    g.tensors.iter().find_map(|t| {
        let rest = t.name.strip_prefix("blk.")?;
        let (idx, tail) = rest.split_once('.')?;
        if tail != "nextn.eh_proj.weight" {
            return None;
        }
        let dims_match = t.dims.len() == 2 && t.dims[0] == want[0] && t.dims[1] == want[1];
        dims_match.then(|| idx.parse::<usize>().ok()).flatten()
    })
}

/// Auto-discover a sibling or `MTP/` external Qwen3.5 MTP GGUF (`mtp*.gguf` / `*mtp*.gguf`)
/// with matching `blk.*.nextn.eh_proj.weight` hidden dimensions.
pub fn discover_qwen35_external_mtp(model_path: &Path, expected_embd: u32) -> Option<PathBuf> {
    let dir = model_path.parent()?;
    let mut cands: Vec<PathBuf> = Vec::new();
    for sd in [dir.to_path_buf(), dir.join("MTP")] {
        let Ok(rd) = std::fs::read_dir(&sd) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p == model_path {
                continue;
            }
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else { continue };
            if name.starts_with(".lunatic-") {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if lower.contains("mtp") && lower.ends_with(".gguf") {
                cands.push(p);
            }
        }
    }
    cands.sort();
    for p in cands {
        let Ok(g) = Gguf::open(&p) else { continue };
        if find_qwen35_mtp_block(&g, expected_embd).is_some() {
            return Some(p);
        }
    }
    None
}

struct Qwen35Scratch {
    d_tokens: DeviceBuffer,
    d_frame: DeviceBuffer, // [pos0, live_slot, n_slots, commit_ring]
    d_h: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    // GDN scratch
    d_qkv: DeviceBuffer,
    d_z: DeviceBuffer,
    d_ba: DeviceBuffer, // [beta(M*nv) | alpha(M*nv)]
    d_gb: DeviceBuffer,
    d_qkv_silu: DeviceBuffer,
    d_delta_out: DeviceBuffer,
    d_gdn_bf16: DeviceBuffer,
    d_gdn_q8: DeviceBuffer,
    d_gdn_ds: DeviceBuffer,
    // Full-Attn scratch
    d_q_gate: DeviceBuffer,
    d_q: DeviceBuffer,
    d_gate: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_part_o: DeviceBuffer,
    d_part_ml: DeviceBuffer,
    d_attn_bf16: DeviceBuffer,
    d_attn_q8: DeviceBuffer,
    d_attn_ds: DeviceBuffer,
    d_sub_out: DeviceBuffer,
    // FFN scratch
    routed: Option<QscMoeScratch>,
    d_ffn_gate: DeviceBuffer, // [M, 2*lff] (fused or separate gate)
    d_ffn_up: DeviceBuffer,
    d_ffn_bf16: DeviceBuffer,
    d_ffn_q8: DeviceBuffer,
    d_ffn_ds: DeviceBuffer,
    /// Scratch plane for deterministic `m = 2..=16` Split-K verify GEMM (`launch_verify_splitk`).
    d_verify_sk: DeviceBuffer,
    // Output & argmax
    d_logits: DeviceBuffer,
    d_am_vals: DeviceBuffer,
    d_am_idxs: DeviceBuffer,
    d_argmax: DeviceBuffer,
    d_q6kp_xabs: DeviceBuffer,
    d_q6kp_meta: DeviceBuffer,
    d_row_sample_temps: DeviceBuffer,
    d_row_sample_seeds: DeviceBuffer,
    d_row_sample_out: DeviceBuffer,
    // Batched-wave per-row slot / logical position (`MAX_BATCH_ROWS` rows)
    d_row_slot: DeviceBuffer,
    d_row_pos: DeviceBuffer,
    // MTP scratch
    d_mtp_tok: DeviceBuffer,
    d_mtp_frame: DeviceBuffer,
    d_mtp_h: DeviceBuffer,
    d_mtp_cat_bf16: DeviceBuffer,
    d_mtp_cat_q8: DeviceBuffer,
    d_mtp_cat_ds: DeviceBuffer,
    d_mtp_last_h: DeviceBuffer, // holds last trunk `d_h` [4, e] for MTP verify/draft chaining
}

impl Qwen35Scratch {
    fn allocate(
        ctx: &Context,
        full_cfg: &Qwen35CudaConfig,
        local_cfg: &Qwen35CudaConfig,
        max_rows: usize,
        local_vocab: usize,
        batch_rows: usize,
    ) -> Result<Self> {
        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, align256(bytes.max(16)));
        // `batch_rows` (`MAX_BATCH_ROWS` with a batched arena, else the c=1 `M <= 4` verify path) sizes
        // the head/sample buffers; c=1 DFlash verification still samples up to 16 rows.
        let sample_rows = batch_rows.max(16);
        let e = full_cfg.n_embd as usize;
        let nh = local_cfg.head_count as usize;
        let nkv = local_cfg.head_count_kv as usize;
        let hd = local_cfg.head_dim as usize;
        let nv = local_cfg.dt_rank as usize;
        let cd = local_cfg.conv_dim();
        let vd = local_cfg.value_dim();
        let lff = local_cfg.n_ff as usize;

        Ok(Self {
            d_tokens: alloc(max_rows * 4)?,
            d_frame: alloc(((8 + max_rows * 3).max(64)) * 4)?,
            d_h: alloc(max_rows * e * 4)?,
            d_xn_bf16: alloc(max_rows * e * 2)?,
            d_xn_q8: alloc(max_rows * e)?,
            d_xn_ds: alloc(max_rows * (e / 16) * 8)?,
            d_qkv: alloc(max_rows * (cd + vd).max(e) * 4)?,
            d_z: alloc(max_rows * vd * 4)?,
            d_ba: alloc(max_rows * 2 * nv * 4)?,
            d_gb: alloc(max_rows * 2 * nv * 4)?,
            d_qkv_silu: alloc(max_rows * cd * 4)?,
            d_delta_out: alloc(max_rows * vd * 4)?,
            d_gdn_bf16: alloc(max_rows * vd * 2)?,
            d_gdn_q8: alloc(max_rows * vd)?,
            d_gdn_ds: alloc(max_rows * (vd / 16).max(1) * 8)?,
            d_q_gate: alloc(max_rows * nh * 2 * hd * 4)?,
            d_q: alloc(max_rows * nh * hd * 4)?,
            d_gate: alloc(max_rows * nh * hd * 4)?,
            d_k: alloc(max_rows * nkv * hd * 4)?,
            d_v: alloc(max_rows * nkv * hd * 4)?,
            // Split-K attention partials are consumed by the `m <= 4` decode/verify paths (prefill uses
            // `q4_qsa_prefill_tc`, which writes `out_bf16`/`out_q8` directly) and by batched waves up to
            // `batch_rows * Q35_SPLIT_K` (batched attention clamps `split_k` to `Q35_SPLIT_K`).
            d_part_o: alloc((max_rows.min(4) * Q35_MAX_SPLIT_K).max(batch_rows * Q35_SPLIT_K) * nh * hd * 4)?,
            d_part_ml: alloc((max_rows.min(4) * Q35_MAX_SPLIT_K).max(batch_rows * Q35_SPLIT_K) * nh * 8)?,
            d_attn_bf16: alloc(max_rows * nh * hd * 2)?,
            d_attn_q8: alloc(max_rows * nh * hd)?,
            d_attn_ds: alloc(max_rows * (nh * hd / 16) * 8)?,
            d_sub_out: alloc(max_rows * e * 4)?,
            routed: local_cfg
                .routed
                .as_ref()
                .map(|r| QscMoeScratch::allocate(ctx, max_rows, r.experts, r.top_k, r.inter, e))
                .transpose()?,
            d_ffn_gate: alloc(max_rows * 2 * lff * 4)?,
            d_ffn_up: alloc(max_rows * lff * 4)?,
            d_ffn_bf16: alloc(max_rows * lff * 2)?,
            d_ffn_q8: alloc(max_rows * lff)?,
            d_ffn_ds: alloc(max_rows * (lff / 16).max(1) * 8)?,
            d_verify_sk: {
                let verify_sk_bytes = 8 * 16 * e.max(nh * 2 * hd).max(cd).max(2 * lff) * 4;
                let max_k = e.max(nh * hd).max(vd).max(lff);
                // Ensure room for Blackwell `MXFP8` / `W4A4` activation quantization + `W4A16` Split-K partials.
                let nvfp4_pf_bytes = ((max_rows + 7) & !7) * max_k * 17 / 16 + 1024;
                alloc(verify_sk_bytes.max(nvfp4_pf_bytes))?
            },
            // `batch_rows` rows: batched decode waves run up to `MAX_BATCH_ROWS` independent rows through
            // the head, screened argmax (chunked in 16-row screen chunks) and `ink2_sample_rows_f32`.
            d_logits: alloc(batch_rows * local_vocab * 4)?,
            d_am_vals: alloc(batch_rows * 64 * 4)?,
            d_am_idxs: alloc(batch_rows * 64 * 4)?,
            d_argmax: alloc(batch_rows * 4)?,
            d_q6kp_xabs: alloc(16 * (e / 16).max(1) * 4)?,
            d_q6kp_meta: alloc(16 * 32)?,
            d_row_sample_temps: alloc(sample_rows * 16)?,
            d_row_sample_seeds: alloc(sample_rows * 8)?,
            d_row_sample_out: alloc(sample_rows * 4)?,
            d_row_slot: alloc(batch_rows * 4)?,
            d_row_pos: alloc(batch_rows * 4)?,
            d_mtp_tok: alloc(16)?,
            d_mtp_frame: alloc(16)?,
            // Batched MTP KV priming (`prime_mtp_kv_batch`) runs the whole `nextn` block over a prefill chunk,
            // so these carry `max_rows` rows; the per-token decode path only ever touches row 0.
            d_mtp_h: alloc(max_rows * e * 4)?,
            d_mtp_cat_bf16: alloc(max_rows * 2 * e * 2)?,
            d_mtp_cat_q8: alloc(max_rows * 2 * e)?,
            d_mtp_cat_ds: alloc(max_rows * (2 * e / 16) * 8)?,
            d_mtp_last_h: alloc(4 * e * 4)?,
        })
    }
}

struct Q35PrefixSlot {
    tokens: Vec<u32>,
    mtp_primed: bool,
    d_conv_copy: DeviceBuffer,
    d_gdn_copy: DeviceBuffer,
    d_mtp_h_last: Option<DeviceBuffer>,
    df_kv_copy: Option<crate::dflash::DFlashKvSnapshot>,
}

/// Per batched-slot snapshot of the arena GDN conv + recurrent state taken after that slot's last
/// prefill, so a follow-up turn whose prompt extends `tokens` restores it and prefills only the suffix.
/// The slot's KV `[0..tokens.len())` stays in the batched arena KV and is reused without a copy.
struct Q35BatchSlotCache {
    tokens: Vec<u32>,
    conv_copy: DeviceBuffer,
    gdn_copy: DeviceBuffer,
}


/// Lockstep mailbox for `TP=2` DFlash / calibrated tree verification between Rank 0 and Rank 1.
///
/// On `Remote`, `step` uses `RdmaMailbox` slot `0` (`wire_seq = (epoch << 28) | (round << 2) | 0`)
/// and `post` uses slot `1` (`wire_seq = (epoch << 28) | (round << 2) | 1`), keeping slot `2`
/// disjoint for [`crate::engine::TpTokenGate`].
pub struct TpQ35TreeSync {
    inner: TpQ35TreeSyncInner,
}

enum TpQ35TreeSyncInner {
    Local {
        seq: std::sync::atomic::AtomicU64,
        post_seq: std::sync::atomic::AtomicU64,
        aborted: std::sync::atomic::AtomicBool,
        step_slot: std::sync::Mutex<Option<Q35TreeStepMsg>>,
        post_slot: std::sync::Mutex<Option<Q35TreePostMsg>>,
    },
    Remote {
        mailbox: Arc<crate::rdma_proxy::RdmaMailbox>,
        is_rank0: bool,
        epoch: std::sync::atomic::AtomicU64,
    },
}

const Q35_TREE_MAX_ROUND: u64 = 0x03FF_FFFE;
const Q35_TREE_ABORT_ROUND: u64 = 0x03FF_FFFF;
const Q35_TREE_TAG_M1: u32 = 0;
const Q35_TREE_TAG_LINEAR: u32 = 1;
const Q35_TREE_TAG_TREE: u32 = 2;
const Q35_TREE_ABORT_SENTINEL: u32 = u32::MAX;

#[inline]
fn q35_tree_wire_seq(epoch: u64, round: u64, ch: u64) -> u64 {
    debug_assert!(ch < 2);
    let e = epoch.max(1);
    (e << 28) | ((round & 0x03FF_FFFF) << 2) | ch
}

#[derive(Clone, Debug)]
enum Q35TreeStepMsg {
    M1(u32),
    Linear(Vec<u32>),
    Tree(DraftTree),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Q35TreePostMsg {
    path: Vec<usize>,
    acc_toks: Vec<u32>,
    is_linear_full: bool,
    done: bool,
}

impl Default for TpQ35TreeSync {
    fn default() -> Self {
        Self::new()
    }
}

impl TpQ35TreeSync {
    pub fn new() -> Self {
        Self {
            inner: TpQ35TreeSyncInner::Local {
                seq: std::sync::atomic::AtomicU64::new(0),
                post_seq: std::sync::atomic::AtomicU64::new(0),
                aborted: std::sync::atomic::AtomicBool::new(false),
                step_slot: std::sync::Mutex::new(None),
                post_slot: std::sync::Mutex::new(None),
            },
        }
    }

    pub fn new_remote(
        mailbox: Arc<crate::rdma_proxy::RdmaMailbox>,
        is_rank0: bool,
        epoch: u64,
    ) -> Self {
        Self {
            inner: TpQ35TreeSyncInner::Remote {
                mailbox,
                is_rank0,
                epoch: std::sync::atomic::AtomicU64::new(epoch.max(1)),
            },
        }
    }

    pub fn abort(&self) {
        use std::sync::atomic::Ordering;
        match &self.inner {
            TpQ35TreeSyncInner::Local { aborted, .. } => {
                aborted.store(true, Ordering::Release);
            }
            TpQ35TreeSyncInner::Remote { mailbox, is_rank0, epoch } => {
                if *is_rank0 {
                    let ep = epoch.load(Ordering::Acquire);
                    let mut step_buf = [0u8; 24];
                    step_buf[0..8].copy_from_slice(&ep.to_le_bytes());
                    step_buf[8..16].copy_from_slice(&Q35_TREE_ABORT_ROUND.to_le_bytes());
                    step_buf[16..20].copy_from_slice(&Q35_TREE_ABORT_SENTINEL.to_le_bytes());
                    let _ = mailbox.send_bytes(
                        q35_tree_wire_seq(ep, Q35_TREE_ABORT_ROUND, 0),
                        &step_buf,
                    );

                    let mut post_buf = [0u8; 28];
                    post_buf[0..8].copy_from_slice(&ep.to_le_bytes());
                    post_buf[8..16].copy_from_slice(&Q35_TREE_ABORT_ROUND.to_le_bytes());
                    post_buf[16..20].copy_from_slice(&Q35_TREE_ABORT_SENTINEL.to_le_bytes());
                    let _ = mailbox.send_bytes(
                        q35_tree_wire_seq(ep, Q35_TREE_ABORT_ROUND, 1),
                        &post_buf,
                    );
                } else {
                    mailbox.abort();
                }
            }
        }
    }

    fn publish_step(&self, round: u64, msg: Q35TreeStepMsg) {
        use std::sync::atomic::Ordering;
        match &self.inner {
            TpQ35TreeSyncInner::Local { seq, step_slot, .. } => {
                *step_slot.lock().unwrap() = Some(msg);
                seq.store(round, Ordering::Release);
            }
            TpQ35TreeSyncInner::Remote { mailbox, is_rank0, epoch } => {
                if !*is_rank0 {
                    return;
                }
                let ep = epoch.load(Ordering::Acquire);
                let r = round.min(Q35_TREE_MAX_ROUND);
                let mut buf = Vec::with_capacity(288);
                buf.extend_from_slice(&ep.to_le_bytes());
                buf.extend_from_slice(&r.to_le_bytes());
                match msg {
                    Q35TreeStepMsg::M1(tok) => {
                        buf.extend_from_slice(&Q35_TREE_TAG_M1.to_le_bytes());
                        buf.extend_from_slice(&1u32.to_le_bytes());
                        buf.extend_from_slice(&tok.to_le_bytes());
                    }
                    Q35TreeStepMsg::Linear(toks) => {
                        let n = toks.len().min(64);
                        buf.extend_from_slice(&Q35_TREE_TAG_LINEAR.to_le_bytes());
                        buf.extend_from_slice(&(n as u32).to_le_bytes());
                        for &t in &toks[..n] {
                            buf.extend_from_slice(&t.to_le_bytes());
                        }
                    }
                    Q35TreeStepMsg::Tree(tree) => {
                        let n = tree.tokens.len().min(16);
                        buf.extend_from_slice(&Q35_TREE_TAG_TREE.to_le_bytes());
                        buf.extend_from_slice(&(n as u32).to_le_bytes());
                        buf.extend_from_slice(&tree.save_mask.to_le_bytes());
                        for &p in &tree.parent {
                            buf.extend_from_slice(&p.to_le_bytes());
                        }
                        for &d in &tree.depth {
                            buf.extend_from_slice(&d.to_le_bytes());
                        }
                        for &m in &tree.anc_mask {
                            buf.extend_from_slice(&m.to_le_bytes());
                        }
                        for &t in &tree.tokens[..n] {
                            buf.extend_from_slice(&t.to_le_bytes());
                        }
                    }
                }
                let _ = mailbox.send_bytes(q35_tree_wire_seq(ep, r, 0), &buf);
            }
        }
    }

    fn wait_step(&self, round: u64) -> Option<Q35TreeStepMsg> {
        use std::sync::atomic::Ordering;
        match &self.inner {
            TpQ35TreeSyncInner::Local { seq, aborted, step_slot, .. } => loop {
                if seq.load(Ordering::Acquire) >= round {
                    return step_slot.lock().unwrap().take();
                }
                if aborted.load(Ordering::Acquire) {
                    if seq.load(Ordering::Acquire) >= round {
                        return step_slot.lock().unwrap().take();
                    }
                    return None;
                }
                std::hint::spin_loop();
            },
            TpQ35TreeSyncInner::Remote { mailbox, epoch, .. } => {
                let ep = epoch.load(Ordering::Acquire);
                let r = round.min(Q35_TREE_MAX_ROUND);
                let bytes = mailbox.recv_bytes(q35_tree_wire_seq(ep, r, 0))?;
                if bytes.len() < 24 {
                    return None;
                }
                let recv_ep = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
                if recv_ep != ep {
                    return None;
                }
                let recv_r = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
                if recv_r != r {
                    return None;
                }
                let tag = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
                if tag == Q35_TREE_ABORT_SENTINEL {
                    return None;
                }
                let len = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
                match tag {
                    Q35_TREE_TAG_M1 => {
                        if bytes.len() < 28 {
                            return None;
                        }
                        let tok = u32::from_le_bytes(bytes[24..28].try_into().ok()?);
                        Some(Q35TreeStepMsg::M1(tok))
                    }
                    Q35_TREE_TAG_LINEAR => {
                        if len > 64 || bytes.len() < 24 + len * 4 {
                            return None;
                        }
                        let mut toks = Vec::with_capacity(len);
                        for i in 0..len {
                            let off = 24 + i * 4;
                            toks.push(u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?));
                        }
                        Some(Q35TreeStepMsg::Linear(toks))
                    }
                    Q35_TREE_TAG_TREE => {
                        if len > 16 || bytes.len() < 220 + len * 4 {
                            return None;
                        }
                        let save_mask = u32::from_le_bytes(bytes[24..28].try_into().ok()?);
                        let mut parent = [-1i32; 16];
                        let mut depth = [0u32; 16];
                        let mut anc_mask = [0u32; 16];
                        for i in 0..16 {
                            let po = 28 + i * 4;
                            let doff = 92 + i * 4;
                            let mo = 156 + i * 4;
                            parent[i] = i32::from_le_bytes(bytes[po..po + 4].try_into().ok()?);
                            depth[i] = u32::from_le_bytes(bytes[doff..doff + 4].try_into().ok()?);
                            anc_mask[i] = u32::from_le_bytes(bytes[mo..mo + 4].try_into().ok()?);
                        }
                        let mut tokens = Vec::with_capacity(len);
                        for i in 0..len {
                            let off = 220 + i * 4;
                            tokens.push(u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?));
                        }
                        Some(Q35TreeStepMsg::Tree(DraftTree {
                            tokens,
                            parent,
                            depth,
                            anc_mask,
                            save_mask,
                        }))
                    }
                    _ => None,
                }
            }
        }
    }

    fn publish_post(&self, round: u64, msg: Q35TreePostMsg) {
        use std::sync::atomic::Ordering;
        match &self.inner {
            TpQ35TreeSyncInner::Local { post_seq, post_slot, .. } => {
                *post_slot.lock().unwrap() = Some(msg);
                post_seq.store(round, Ordering::Release);
            }
            TpQ35TreeSyncInner::Remote { mailbox, is_rank0, epoch } => {
                if !*is_rank0 {
                    return;
                }
                let ep = epoch.load(Ordering::Acquire);
                let r = round.min(Q35_TREE_MAX_ROUND);
                let path_len = msg.path.len().min(64);
                let acc_len = msg.acc_toks.len().min(64);
                let flags = u32::from(msg.is_linear_full) | (u32::from(msg.done) << 1);
                let mut buf = Vec::with_capacity(28 + 4 * (path_len + acc_len));
                buf.extend_from_slice(&ep.to_le_bytes());
                buf.extend_from_slice(&r.to_le_bytes());
                buf.extend_from_slice(&flags.to_le_bytes());
                buf.extend_from_slice(&(path_len as u32).to_le_bytes());
                buf.extend_from_slice(&(acc_len as u32).to_le_bytes());
                for &p in &msg.path[..path_len] {
                    buf.extend_from_slice(&(p as u32).to_le_bytes());
                }
                for &t in &msg.acc_toks[..acc_len] {
                    buf.extend_from_slice(&t.to_le_bytes());
                }
                let _ = mailbox.send_bytes(q35_tree_wire_seq(ep, r, 1), &buf);
            }
        }
    }

    fn wait_post(&self, round: u64) -> Option<Q35TreePostMsg> {
        use std::sync::atomic::Ordering;
        match &self.inner {
            TpQ35TreeSyncInner::Local { post_seq, aborted, post_slot, .. } => loop {
                if post_seq.load(Ordering::Acquire) >= round {
                    return post_slot.lock().unwrap().take();
                }
                if aborted.load(Ordering::Acquire) {
                    if post_seq.load(Ordering::Acquire) >= round {
                        return post_slot.lock().unwrap().take();
                    }
                    return None;
                }
                std::hint::spin_loop();
            },
            TpQ35TreeSyncInner::Remote { mailbox, epoch, .. } => {
                let ep = epoch.load(Ordering::Acquire);
                let r = round.min(Q35_TREE_MAX_ROUND);
                let bytes = mailbox.recv_bytes(q35_tree_wire_seq(ep, r, 1))?;
                if bytes.len() < 28 {
                    return None;
                }
                let recv_ep = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
                if recv_ep != ep {
                    return None;
                }
                let recv_r = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
                if recv_r != r {
                    return None;
                }
                let flags = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
                if flags == Q35_TREE_ABORT_SENTINEL {
                    return None;
                }
                let path_len = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
                let acc_len = u32::from_le_bytes(bytes[24..28].try_into().ok()?) as usize;
                if path_len > 64 || acc_len > 64 || bytes.len() < 28 + 4 * (path_len + acc_len) {
                    return None;
                }
                let mut path = Vec::with_capacity(path_len);
                let mut off = 28usize;
                for _ in 0..path_len {
                    path.push(u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?) as usize);
                    off += 4;
                }
                let mut acc_toks = Vec::with_capacity(acc_len);
                for _ in 0..acc_len {
                    acc_toks.push(u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?));
                    off += 4;
                }
                Some(Q35TreePostMsg {
                    path,
                    acc_toks,
                    is_linear_full: (flags & 1) != 0,
                    done: (flags & 2) != 0,
                })
            }
        }
    }
}

/// Parse `LUNATIC_Q35_TREE` max-branch count (default `4`; `0` / `off` disables tree mode for linear chain).

struct Q35DFlashState {
    /// `Some(DFlashCuda)` on Rank 0 (owns drafter weights + KV); `None` on Rank 1 TP worker
    /// (which only allocates the verify/replay scratch buffers below).
    dflash: Option<crate::dflash::DFlashCuda>,
    dflash_w_out: Option<QscLinear>,
    max_b: usize,
    d_logits: DeviceBuffer,      // [max_b, local_vocab] F32
    d_am_vals: DeviceBuffer,     // [max_b, 64] F32
    d_am_idxs: DeviceBuffer,     // [max_b, 64] i32
    d_argmax: DeviceBuffer,      // [max_b] u32
    // Compact GDN replay inputs saved during read-only verify (`~16 MiB` vs 2.3 GiB for 16 full GDN state banks!)
    d_replay_qkv: DeviceBuffer,  // [n_gdn, max_b, qkv_row_floats] F32
    d_replay_ba: DeviceBuffer,   // [n_gdn, max_b, 2 * nv] F32
    /// Single-layer temporary GDN state scratch (`[16, nv, 128, 128]`, shared across all GDN layers!)
    /// for calibrated best-first tree verification (`~25–50 MiB` total).
    d_tree_gdn_scratch: Option<DeviceBuffer>,
    /// Device buffer holding winning tree path `path[0..16]` (`i32`) for `q4_qsa_commit_tree_kv`.
    d_tree_path: DeviceBuffer,
    qkv_row_bytes: usize,
    ba_row_bytes: usize,
    verify_graphs: std::collections::HashMap<usize, GraphExec>,
    verify_tree_graphs: std::collections::HashMap<usize, GraphExec>,
    verify_sample_graphs: std::collections::HashMap<usize, GraphExec>,
}

pub struct Qwen35Cuda {
    pub dev: Device,
    pub sm: Sm,
    pub ctx: Context,
    pub stream: Stream,
    stream_comm: Stream,
    ev_comm_go: Event,
    ev_comm_go2: Event,
    ev_comm_done: Event,
    pub kernels: Kernels,
    pub full_cfg: Qwen35CudaConfig,
    pub local_cfg: Qwen35CudaConfig,
    pub ctx_cap: usize,
    pub chunk: usize,
    pub kv_q8: bool,
    pub attn_split_k: usize,
    pub has_mtp: bool,
    pub last_prefix_hit: usize,
    weights: Qwen35Weights,
    moe_stream: Option<std::sync::Mutex<crate::moe_stream::CudaMoeStreamer>>,
    scratch: Qwen35Scratch,
    tp_ep: Option<TpRankEndpoints>,
    // Recurrent + KV state
    gdn_fp16: bool,
    d_conv_state: DeviceBuffer,
    d_gdn_state: DeviceBuffer,
    conv_slot_bytes: usize,
    gdn_slot_bytes: usize,
    d_kv_cache: DeviceBuffer,
    d_mtp_kv_cache: Option<DeviceBuffer>,
    pub(crate) n_state_slots: usize,
    live_slot: usize,
    mrope_delta: i32,
    tok_hist: Vec<u32>,
    gpu_kv_tokens: Vec<u32>,
    gpu_mtp_kv_tokens: Vec<u32>,
    mtp_kv_len: usize,
    // GPU prefix cache (PrefixCacheIndex priority/LRU + mode-decoupled tracking)
    prefix_slots: Vec<Q35PrefixSlot>,
    next_prefix_evict: usize,
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
    // Optional multi-slot batched arena (`LUNATIC_SLOTS >= 2`, TP = 1): own KV, GDN conv and GDN state
    // so a batched wave never touches the c=1 buffers above. `n_batch_slots == 0` allocates nothing.
    n_batch_slots: usize,
    gdn_fp16_batch: bool,
    gdn_slot_bytes_batch: usize,
    kv_slot_stride_batch: i64,
    d_conv_batch: Option<DeviceBuffer>,
    d_gdn_batch: Option<DeviceBuffer>,
    d_kv_batch: Option<DeviceBuffer>,
    // One prefix snapshot per batched slot (empty when `LUNATIC_NO_BATCH_PREFIX=1` or `--slots 1`).
    batch_cache: Vec<Q35BatchSlotCache>,
    last_batch_prefix_hit: usize,
    last_batch_prefix_hits: Vec<usize>,
    // Optional external GGUF DFlash / DFlash 2 block drafter (`0 MiB` when None!)
    dflash: Option<Q35DFlashState>,
    // Captured CUDA Graphs
    graph_m1: [Option<GraphExec>; 2],
    graph_verify: [Option<GraphExec>; 3], // M = 2, 3, 4
    graph_verify_logits: [Option<GraphExec>; 3],
    m1_warmed: [bool; 2],
    verify_warmed: [bool; 3],
    verify_logits_warmed: [bool; 3],
    // Batched decode waves (`(B, greedy)` bucket -> captured trunk). The per-step row writes
    // (`d_row_slot` / `d_row_pos` / `d_tokens` / `d_frame`) stay outside the graph, so a replay reads
    // the fresh rows from the same device pointers.
    graph_batch: std::collections::HashMap<(usize, bool), GraphExec>,
    graph_batch_seen: std::collections::HashSet<(usize, bool)>,
    graph_batch_failed: std::collections::HashSet<(usize, bool)>,
    last_head_row0: usize,
    vram_baseline_free: usize,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Head {
    Skip,
    LastArgmax,
    VerifyAll,
    LastLogits,
    AllLogits,
    /// Per-row greedy argmax over all `m` rows (batched decode wave, full logits then argmax).
    AllArgmax,
}

/// Which KV / GDN-state arena `launch_trunk_body_ex` runs against: the c=1 buffers, the batched arena
/// for one serial sequence in a batched slot (prefill), or the batched arena for `m` independent rows
/// (a decode wave, addressed per row through `d_row_slot` / `d_row_pos`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Q35Arena {
    C1,
    C1Tree,
    Batch,
    BatchRows,
}

/// `LUNATIC_SLOTS` -> batched slot count: `0` on `TP = 2`, `0` for unset / `1` / unparsable, else `2..=MAX_BATCH_ROWS`.
fn parse_batch_slots(raw: Option<&str>) -> usize {
    match raw.and_then(|v| v.parse::<usize>().ok()) {
        Some(v) if v >= 2 => v.min(MAX_BATCH_ROWS),
        _ => 0,
    }
}

/// Load-time fit check for the multi-slot batched arena: its KV, conv and GDN state (`need`) must leave
/// `2 GiB` of headroom for the c=1 arena's remaining allocations, prefix anchors and scratch, so an
/// oversized `LUNATIC_SLOTS` fails here with both numbers instead of a mid-allocation OOM.
fn ensure_batch_fits(n_batch_slots: usize, ctx_aligned: usize, need: usize, avail: usize) -> Result<()> {
    ensure!(
        avail > need + 2 * (1usize << 30),
        "LUNATIC_SLOTS={n_batch_slots} at ctx {ctx_aligned} needs {need} B of batched KV/state, only {avail} B free"
    );
    Ok(())
}

fn q35_effective_free(ctx: &Context, sm: Sm, dev: Device) -> usize {
    let raw = ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
    if sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false) {
        ctx.memory_for_slots().ok().unwrap_or(raw)
    } else {
        raw
    }
}

fn load_external_mtp(
    ctx: &Context,
    model_path: &Path,
    full_cfg: &Qwen35CudaConfig,
    local_cfg: &Qwen35CudaConfig,
    tp_rank: usize,
    tp_size: usize,
) -> Result<Option<DevQ35Mtp>> {
    if model_path.as_os_str().is_empty() {
        return Ok(None);
    }
    let Some(mtp_path) = discover_qwen35_external_mtp(model_path, full_cfg.n_embd) else {
        return Ok(None);
    };
    let g_m = Gguf::open(&mtp_path).with_context(|| format!("open external MTP {}", mtp_path.display()))?;
    let sc_path = mtp_path.with_extension("qsc");
    let sc_m = match Sidecar::open(&sc_path) {
        Ok(s) if !s.needs_rebuild(&g_m) && s.header().align >= 4096 => s,
        _ => {
            sidecar::build(&g_m, &sc_path, 4096)?;
            Sidecar::open(&sc_path)?
        }
    };
    let mi = find_qwen35_mtp_block(&g_m, full_cfg.n_embd)
        .context("external MTP missing matching blk.*.nextn.eh_proj.weight")?;
    let dontneed = tp_rank + 1 == tp_size;
    let mtp = load_mtp_block(ctx, &g_m, &sc_m, mi, full_cfg, local_cfg, tp_rank, tp_size, dontneed)?;
    if dontneed {
        g_m.advise_dontneed();
        sc_m.advise_dontneed_all();
    }
    Ok(Some(mtp))
}

/// Uniform cluster-wide `TP=2` parameters computed on Rank 0 before RDMA ring creation and
/// transmitted to Rank 1 inside [`crate::cluster::ClusterHandshake::opts_json`].
#[derive(Clone, Debug)]
pub struct Q35ClusterPlan {
    pub eff_chunk: usize,
    pub slot_stride_elems: usize,
    pub syncs_per_step: i32,
    pub kv_q8: bool,
    pub gdn_fp16: bool,
    pub n_prefix_slots: usize,
    pub attn_split_k: usize,
    pub cluster_total_vram: usize,
}

/// Optional cluster/peer overrides ensuring both `TP=2` ranks select identical KV/GDN/prefix
/// geometry regardless of local environment variables or slight free-memory differences.
#[derive(Clone, Copy, Debug, Default)]
pub struct Q35RankOverrides {
    pub kv_q8: Option<bool>,
    pub gdn_fp16: Option<bool>,
    pub n_prefix_slots: Option<usize>,
    pub attn_split_k: Option<usize>,
    pub cluster_total_vram: Option<usize>,
    pub cluster_free_after: Option<usize>,
}

impl Qwen35Cuda {
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::open_on_device_with_path(dev, g, sc, ctx_len, chunk, load_mtp, None)
    }

    pub fn open_on_device_with_path(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
        model_path: Option<&Path>,
    ) -> Result<Self> {
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let full_cfg = Qwen35CudaConfig::from_gguf(g)?;
        let mut weights = Qwen35Weights::load(&ctx, g, sc, &full_cfg, &full_cfg, None, load_mtp, 0, 1)?;
        if load_mtp && !full_cfg.has_mtp {
            if let Some(mp) = model_path {
                weights.mtp = load_external_mtp(&ctx, mp, &full_cfg, &full_cfg, 0, 1)?;
            }
        }
        let mut q35 = Self::finish_open(
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg.clone(),
            full_cfg,
            weights,
            ctx_len,
            chunk,
            None,
            free_before,
            total_vram,
            None,
            None,
            Q35RankOverrides::default(),
        )?;
        if !sc.bundles().is_empty() {
            let ms = crate::moe_stream::CudaMoeStreamer::new(&q35.ctx, &q35.dev, &q35.kernels, &q35.stream, g, sc)?;
            q35.moe_stream = Some(std::sync::Mutex::new(ms));
        }
        q35.kv_snapshot = crate::kv_snapshot::env_path(&g.path);
        Ok(q35)
    }

    /// Compute cluster-uniform `TP=2` RDMA ring geometry and KV/GDN/prefix defaults from Rank 0's
    /// GGUF metadata and device memory before spawning Rank 1.
    pub fn plan_cluster_tp2_params(
        g: &Gguf,
        ctx_len: usize,
        chunk: usize,
        dev0: Device,
    ) -> Result<Q35ClusterPlan> {
        let full_cfg = Qwen35CudaConfig::from_gguf(g)?;
        let local_cfg = full_cfg.sharded(2)?;
        let sm0 = Sm::from_cc(dev0.compute_capability()?);
        let ctx0 = Context::primary(&dev0)?;
        let (_, total_vram) = ctx0.mem_info().unwrap_or((0, 0));
        let free0 = q35_effective_free(&ctx0, sm0, dev0);
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let eff_chunk = chunk.min(ctx_aligned).clamp(16, 1024);
        let slot_stride_elems =
            (eff_chunk.max(16) * (full_cfg.n_embd as usize).max(256)).next_multiple_of(128);
        let syncs_per_step =
            ((4 * full_cfg.n_layer() + 16) as i32).max(TP2_DEFAULT_SYNCS_PER_STEP);
        let kv_q8 = match std::env::var("Q35_KV_Q8").ok().as_deref() {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => default_qwen35_kv_q8(total_vram, ctx_aligned),
        };
        let gdn_fp16 = match std::env::var("LUNATIC_GDN_FP16_STATE").ok().as_deref() {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => default_qwen35_gdn_fp16(total_vram, free0, 2),
        };
        let attn_split_k = match std::env::var("LUNATIC_Q35_SPLIT_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(v) => v.clamp(1, Q35_MAX_SPLIT_K),
            None => {
                let nkv = local_cfg.head_count_kv as usize;
                if ctx_aligned >= 16_384 && nkv > 0 {
                    (128 / nkv).clamp(Q35_SPLIT_K, Q35_MAX_SPLIT_K)
                } else {
                    Q35_SPLIT_K
                }
            }
        };
        let slot_bytes_est = {
            let n_gdn = full_cfg.n_gdn_layers();
            let cd = local_cfg.conv_dim();
            let nv = local_cfg.dt_rank as usize;
            let ds = local_cfg.d_state as usize;
            (n_gdn * cd * 3 * 4).max(16) + (n_gdn * nv * ds * ds * 4).max(16)
        };
        let n_prefix_slots: usize = match std::env::var("LUNATIC_Q35_PREFIX_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(v) => v.clamp(1, 8),
            None if total_vram >= 40 * (1usize << 30) => 4,
            None if total_vram > 0 && total_vram < 20 * (1usize << 30) && free0 < 4 * (1usize << 30) => 1,
            None if free0 >= 6 * (1usize << 30) + 2 * slot_bytes_est => 4,
            None if free0 >= 2 * (1usize << 30) + slot_bytes_est => 3,
            None => 2,
        };
        Ok(Q35ClusterPlan {
            eff_chunk,
            slot_stride_elems,
            syncs_per_step,
            kv_q8,
            gdn_fp16,
            n_prefix_slots,
            attn_split_k,
            cluster_total_vram: total_vram,
        })
    }

    /// Open a single rank (`tp_ep.rank ∈ {0, 1}`) of a `TP=2` Qwen3.5/3.6/3.8 engine on `dev`.
    ///
    /// Used by both two-node RDMA cluster sessions (Rank 0 and remote Rank 1) and single-host
    /// `open_tp2_with_slots`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_single_tp_rank(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
        slots: usize,
        tp_ep: TpRankEndpoints,
        shared_embed: Option<&MemBuffer>,
        overrides: Q35RankOverrides,
    ) -> Result<Self> {
        ensure!(
            tp_ep.n_ranks == 2 && tp_ep.rank < 2,
            "Qwen35Cuda::open_single_tp_rank requires TP=2 rank 0 or 1 (got rank {} of {})",
            tp_ep.rank,
            tp_ep.n_ranks
        );
        let full_cfg = Qwen35CudaConfig::from_gguf(g)?;
        let local_cfg = full_cfg.sharded(2)?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, total_local) = ctx.mem_info().unwrap_or((0, 0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let eff_chunk = chunk.clamp(16, 1024);

        let mut weights = Qwen35Weights::load(
            &ctx,
            g,
            sc,
            &full_cfg,
            &local_cfg,
            shared_embed,
            load_mtp,
            tp_ep.rank,
            2,
        )?;
        if load_mtp && !full_cfg.has_mtp {
            weights.mtp = load_external_mtp(&ctx, &g.path, &full_cfg, &local_cfg, tp_ep.rank, 2)?;
        }
        let cluster_total_vram = overrides.cluster_total_vram.unwrap_or(total_local);
        let cluster_free_after = overrides.cluster_free_after;
        Self::finish_open(
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg,
            local_cfg,
            weights,
            ctx_len,
            eff_chunk,
            Some(tp_ep),
            free_before,
            cluster_total_vram,
            cluster_free_after,
            Some(slots),
            overrides,
        )
    }

    pub fn open_tp2(
        devices: [Device; 2],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        let slots = parse_batch_slots(std::env::var("LUNATIC_SLOTS").ok().as_deref());
        Self::open_tp2_with_slots(devices, g, sc, ctx_len, chunk, load_mtp, slots)
    }

    pub fn open_tp2_with_slots(
        devices: [Device; 2],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
        slots: usize,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        let full_cfg = Qwen35CudaConfig::from_gguf(g)?;
        let local_cfg = full_cfg.sharded(2)?;
        let sm0 = Sm::from_cc(devices[0].compute_capability()?);
        let sm1 = Sm::from_cc(devices[1].compute_capability()?);
        let ctx0 = Context::primary(&devices[0])?;
        let ctx1 = Context::primary(&devices[1])?;
        let (free0_before, _) = ctx0.mem_info().unwrap_or((0, 0));
        let (free1_before, _) = ctx1.mem_info().unwrap_or((0, 0));
        let s0 = Stream::new(&ctx0, 0)?;
        let s1 = Stream::new(&ctx1, 0)?;
        let k0 = Kernels::load_auto(&ctx0, sm0)?;
        let k1 = Kernels::load_auto(&ctx1, sm1)?;

        let eff_chunk = chunk.clamp(16, 1024);
        let syncs_per_step = (4 * full_cfg.n_layer() + 16) as i32;
        let comm = Arc::new(Tp2Comm::open_auto(
            &ctx0,
            &ctx1,
            &k0,
            &k1,
            eff_chunk,
            full_cfg.n_embd as usize,
            syncs_per_step.max(TP2_DEFAULT_SYNCS_PER_STEP),
        )?);

        let mut w0 = Qwen35Weights::load(&ctx0, g, sc, &full_cfg, &local_cfg, None, load_mtp, 0, 2)?;
        let mut w1 = Qwen35Weights::load(&ctx1, g, sc, &full_cfg, &local_cfg, Some(&w0.embed_w), load_mtp, 1, 2)?;
        if load_mtp && !full_cfg.has_mtp {
            w0.mtp = load_external_mtp(&ctx0, &g.path, &full_cfg, &local_cfg, 0, 2)?;
            w1.mtp = load_external_mtp(&ctx1, &g.path, &full_cfg, &local_cfg, 1, 2)?;
        }
        // Measure both ranks after weights so the cluster-min free VRAM that drives prefix-slot
        // count (and the cluster-min total that drives KV format) is identical on both ranks.
        let (_, total0) = ctx0.mem_info().unwrap_or((0, 0));
        let (_, total1) = ctx1.mem_info().unwrap_or((0, 0));
        let free0_after = q35_effective_free(&ctx0, sm0, devices[0]);
        let free1_after = q35_effective_free(&ctx1, sm1, devices[1]);
        let cluster_total_vram = total0.min(total1);
        let cluster_free_after = free0_after.min(free1_after);

        let r0 = Self::finish_open(
            devices[0],
            sm0,
            ctx0,
            s0,
            k0,
            full_cfg.clone(),
            local_cfg.clone(),
            w0,
            ctx_len,
            eff_chunk,
            Some(comm.endpoints[0].clone()),
            free0_before,
            cluster_total_vram,
            Some(cluster_free_after),
            Some(slots),
            Q35RankOverrides::default(),
        )?;
        let r1 = Self::finish_open(
            devices[1],
            sm1,
            ctx1,
            s1,
            k1,
            full_cfg,
            local_cfg,
            w1,
            ctx_len,
            eff_chunk,
            Some(comm.endpoints[1].clone()),
            free1_before,
            cluster_total_vram,
            Some(cluster_free_after),
            Some(slots),
            Q35RankOverrides::default(),
        )?;
        Ok((r0, r1, comm))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_open(
        dev: Device,
        sm: Sm,
        ctx: Context,
        stream: Stream,
        kernels: Kernels,
        full_cfg: Qwen35CudaConfig,
        local_cfg: Qwen35CudaConfig,
        mut weights: Qwen35Weights,
        ctx_len: usize,
        chunk: usize,
        tp_ep: Option<TpRankEndpoints>,
        free_before: usize,
        cluster_total_vram: usize,
        cluster_free_after: Option<usize>,
        slots_override: Option<usize>,
        overrides: Q35RankOverrides,
    ) -> Result<Self> {
        weights.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
        if !weights.w_output.enable_q6kp_screen(&ctx, &kernels, &stream)?
            && q35_effective_free(&ctx, sm, dev) >= (512usize << 20)
        {
            let _ = weights.w_output.enable_q8p_screen(&ctx, &kernels, &stream)?;
        }
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let free_after_local = q35_effective_free(&ctx, sm, dev);
        // TP ranks must agree on the KV format and prefix-slot count, so base both on the cluster
        // minimum rather than this rank's own free VRAM.
        let total_vram = cluster_total_vram;
        let free_after_weights = cluster_free_after.unwrap_or(free_after_local);
        let tp_size = if tp_ep.is_some() { 2 } else { 1 };
        let chunk_ceiling = if tp_ep.is_none() && free_after_weights >= 6 * (1usize << 30) { 2048 } else { 1024 };
        let eff_chunk = chunk.min(ctx_aligned).clamp(16, chunk_ceiling);
        let kv_q8 = overrides.kv_q8.unwrap_or_else(|| match std::env::var("Q35_KV_Q8").ok().as_deref() {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => default_qwen35_kv_q8(total_vram, ctx_aligned),
        });
        // Long-context dense decode attention split-K: `grid = [n_kv, split_k, m]` — at `TP=2` (`n_kv = 2`)
        // the historical `16` leaves only `32` CTAs on an 82-SM GPU (latency-bound, ~105 GB/s on KV).
        // Scale to ~128 CTAs (`64` at `n_kv = 2`, `32` at `n_kv = 4`) once the context is long enough to
        // amortize the per-CTA work; short contexts keep the original `16`.
        let attn_split_k = overrides.attn_split_k.map(|v| v.clamp(1, Q35_MAX_SPLIT_K)).unwrap_or_else(|| {
            match std::env::var("LUNATIC_Q35_SPLIT_K").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(v) => v.clamp(1, Q35_MAX_SPLIT_K),
                None => {
                    let nkv = local_cfg.head_count_kv as usize;
                    if ctx_aligned >= 16_384 && nkv > 0 {
                        (128 / nkv).clamp(Q35_SPLIT_K, Q35_MAX_SPLIT_K)
                    } else {
                        Q35_SPLIT_K
                    }
                }
            }
        });
        let has_mtp = weights.mtp.is_some();
        let n_batch_slots = match slots_override {
            Some(v) if v >= 2 => v.min(MAX_BATCH_ROWS),
            Some(_) => 0,
            None => parse_batch_slots(std::env::var("LUNATIC_SLOTS").ok().as_deref()),
        };
        let n_slots = Q35_STATE_SLOTS;
        let n_gdn = full_cfg.n_gdn_layers();
        let n_attn = full_cfg.n_attn_layers();
        let cd = local_cfg.conv_dim();
        let nv = local_cfg.dt_rank as usize;
        let ds = local_cfg.d_state as usize;
        let nkv = local_cfg.head_count_kv as usize;
        let hd = local_cfg.head_dim as usize;

        let gdn_fp16_env = overrides.gdn_fp16.or_else(|| {
            match std::env::var("LUNATIC_GDN_FP16_STATE").ok().as_deref() {
                Some("1") | Some("true") => Some(true),
                Some("0") | Some("false") => Some(false),
                _ => None,
            }
        });
        let gdn_fp16 = gdn_fp16_env.unwrap_or_else(|| default_qwen35_gdn_fp16(total_vram, free_after_weights, tp_size));
        // The batched arena defaults to FP16 GDN state whenever it exists; `LUNATIC_GDN_FP16_STATE`
        // overrides both arenas.
        let gdn_fp16_batch = gdn_fp16_env.unwrap_or(n_batch_slots > 0);
        let conv_slot_bytes = (n_gdn * cd * 3 * 4).max(16);
        let gdn_slot_bytes = (n_gdn * nv * ds * ds * if gdn_fp16 { 2 } else { 4 }).max(16);
        let gdn_slot_bytes_batch = (n_gdn * nv * ds * ds * if gdn_fp16_batch { 2 } else { 4 }).max(16);
        let d_conv_state = DeviceBuffer::alloc(&ctx, conv_slot_bytes * n_slots)?;
        let d_gdn_state = DeviceBuffer::alloc(&ctx, gdn_slot_bytes * n_slots)?;
        d_conv_state.zero()?;
        d_gdn_state.zero()?;

        let kv_head_u32 = if kv_q8 { 68usize } else { hd / 2 };
        let kv_bytes = (n_attn * ctx_aligned * 2 * nkv * kv_head_u32 * 4).max(16);
        let d_kv_cache = DeviceBuffer::alloc(&ctx, kv_bytes)?;
        d_kv_cache.zero()?;

        // Multi-slot batched arena: its own KV, conv and GDN state, sized `n_batch_slots` slots, plus one
        // per-slot prefix snapshot (a second copy of that slot's conv + GDN state).
        let batch_prefix_cache = n_batch_slots > 0 && !env_flag("LUNATIC_NO_BATCH_PREFIX");
        let (d_conv_batch, d_gdn_batch, d_kv_batch, kv_slot_stride_batch) = if n_batch_slots > 0 {
            let per_slot = kv_bytes
                + conv_slot_bytes
                + gdn_slot_bytes_batch
                + if batch_prefix_cache { conv_slot_bytes + gdn_slot_bytes_batch } else { 0 };
            let need = n_batch_slots * per_slot;
            let avail = q35_effective_free(&ctx, sm, dev);
            if avail == 0 {
                eprintln!("Qwen35 CUDA: free memory unknown; skipping LUNATIC_SLOTS={n_batch_slots} fit check");
            } else {
                ensure_batch_fits(n_batch_slots, ctx_aligned, need, avail)?;
            }
            let conv = DeviceBuffer::alloc(&ctx, conv_slot_bytes * n_batch_slots)
                .with_context(|| format!("multi-slot arena conv state {n_batch_slots} x {conv_slot_bytes} B"))?;
            let gdn = DeviceBuffer::alloc(&ctx, gdn_slot_bytes_batch * n_batch_slots)
                .with_context(|| format!("multi-slot arena GDN state {n_batch_slots} x {gdn_slot_bytes_batch} B"))?;
            let kv = DeviceBuffer::alloc(&ctx, kv_bytes * n_batch_slots)
                .with_context(|| format!("multi-slot arena KV {n_batch_slots} x {kv_bytes} B (ctx {ctx_aligned})"))?;
            conv.zero()?;
            gdn.zero()?;
            kv.zero()?;
            let stride = (kv_bytes / 4) as i64;
            eprintln!(
                "Qwen35 CUDA: multi-slot arena {n_batch_slots} slot(s), KV stride {stride} u32, prefix cache {}",
                if batch_prefix_cache { "on" } else { "off" }
            );
            (Some(conv), Some(gdn), Some(kv), stride)
        } else {
            (None, None, None, 0)
        };
        let n_cache_slots = if batch_prefix_cache { n_batch_slots } else { 0 };
        let mut batch_cache = Vec::with_capacity(n_cache_slots);
        for _ in 0..n_cache_slots {
            batch_cache.push(Q35BatchSlotCache {
                tokens: Vec::new(),
                conv_copy: DeviceBuffer::alloc(&ctx, conv_slot_bytes)
                    .context("multi-slot prefix cache conv snapshot")?,
                gdn_copy: DeviceBuffer::alloc(&ctx, gdn_slot_bytes_batch)
                    .context("multi-slot prefix cache GDN snapshot")?,
            });
        }

        let d_mtp_kv_cache = if has_mtp {
            let b = (ctx_aligned * 2 * nkv * kv_head_u32 * 4).max(16);
            let buf = DeviceBuffer::alloc(&ctx, b)?;
            buf.zero()?;
            Some(buf)
        } else {
            None
        };

        // Prefix anchors: an interior-chunk anchor (saved during prefill) and a prompt-end anchor
        // (saved after generation) must coexist for multi-turn chat to reuse a long prompt whose
        // trailing turn differs, which needs `>= 3` slots. Each slot is one conv + GDN state copy
        // (~`n_gdn * (conv + value) * 128` bytes, e.g. ~175 MiB at TP=2 on 27B), so size the count from
        // the VRAM actually left after weights instead of only the card class.
        let slot_bytes_est = {
            let n_gdn = full_cfg.n_gdn_layers();
            let cd = local_cfg.conv_dim();
            let nv = local_cfg.dt_rank as usize;
            let ds = local_cfg.d_state as usize;
            (n_gdn * cd * 3 * 4).max(16) + (n_gdn * nv * ds * ds * 4).max(16)
        };
        let n_prefix_slots: usize = overrides.n_prefix_slots.map(|v| v.clamp(1, 8)).unwrap_or_else(|| {
            match std::env::var("LUNATIC_Q35_PREFIX_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) {
                // explicit override (testing / tight-memory tuning)
                Some(v) => v.clamp(1, 8),
                None if total_vram >= 40 * (1usize << 30) => 4,
                None if total_vram > 0 && total_vram < 20 * (1usize << 30) && free_after_weights < 4 * (1usize << 30) => 1,
                None if free_after_weights >= 6 * (1usize << 30) + 2 * slot_bytes_est => 4,
                None if free_after_weights >= 2 * (1usize << 30) + slot_bytes_est => 3,
                None => 2,
            }
        });
        let mtp_h_bytes = (full_cfg.n_embd as usize * 4).max(16);
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        for _ in 0..n_prefix_slots {
            prefix_slots.push(Q35PrefixSlot {
                tokens: Vec::new(),
                mtp_primed: false,
                d_conv_copy: DeviceBuffer::alloc(&ctx, conv_slot_bytes)?,
                d_gdn_copy: DeviceBuffer::alloc(&ctx, gdn_slot_bytes)?,
                d_mtp_h_last: if has_mtp {
                    Some(DeviceBuffer::alloc(&ctx, mtp_h_bytes)?)
                } else {
                    None
                },
                df_kv_copy: None,
            });
        }

        let batch_rows = if n_batch_slots > 0 { MAX_BATCH_ROWS } else { 4 };
        let scratch = Qwen35Scratch::allocate(
            &ctx,
            &full_cfg,
            &local_cfg,
            eff_chunk,
            weights.local_vocab,
            batch_rows,
        )?;
        let stream_comm = Stream::new(&ctx, 0)?;
        let ev_comm_go = Event::new_disable_timing(&ctx)?;
        let ev_comm_go2 = Event::new_disable_timing(&ctx)?;
        let ev_comm_done = Event::new_disable_timing(&ctx)?;

        Ok(Self {
            dev,
            sm,
            ctx,
            stream,
            stream_comm,
            ev_comm_go,
            ev_comm_go2,
            ev_comm_done,
            kernels,
            full_cfg,
            local_cfg,
            ctx_cap: ctx_aligned,
            chunk: eff_chunk,
            kv_q8,
            attn_split_k,
            has_mtp,
            last_prefix_hit: 0,
            weights,
            moe_stream: None,
            scratch,
            tp_ep,
            gdn_fp16,
            d_conv_state,
            d_gdn_state,
            conv_slot_bytes,
            gdn_slot_bytes,
            d_kv_cache,
            d_mtp_kv_cache,
            n_state_slots: n_slots,
            live_slot: 0,
            mrope_delta: 0,
            tok_hist: Vec::new(),
            gpu_kv_tokens: Vec::new(),
            gpu_mtp_kv_tokens: Vec::new(),
            mtp_kv_len: 0,
            prefix_slots,
            next_prefix_evict: 0,
            prompt_hints: prefix_cache::PromptHints::default(),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            n_batch_slots,
            gdn_fp16_batch,
            gdn_slot_bytes_batch,
            kv_slot_stride_batch,
            d_conv_batch,
            d_gdn_batch,
            d_kv_batch,
            batch_cache,
            last_batch_prefix_hit: 0,
            last_batch_prefix_hits: Vec::new(),
            dflash: None,
            graph_m1: [None, None],
            graph_verify: [None, None, None],
            graph_verify_logits: [None, None, None],
            m1_warmed: [false; 2],
            verify_warmed: [false; 3],
            verify_logits_warmed: [false; 3],
            graph_batch: std::collections::HashMap::new(),
            graph_batch_seen: std::collections::HashSet::new(),
            graph_batch_failed: std::collections::HashSet::new(),
            last_head_row0: 0,
            vram_baseline_free: free_before,
            kv_snapshot: None,
        })
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".to_string())
    }

    pub fn vram_used_bytes(&self) -> usize {
        let (free_now, total) = self.ctx.mem_info().unwrap_or((0, 0));
        if self.vram_baseline_free > free_now {
            self.vram_baseline_free - free_now
        } else {
            total.saturating_sub(free_now)
        }
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.as_ref().is_some_and(|d| d.dflash.is_some())
    }

    pub fn dflash_max_b(&self) -> usize {
        self.dflash.as_ref().map_or(0, |d| d.max_b)
    }

    pub fn dflash_summary(&self) -> Option<String> {
        self.dflash.as_ref().and_then(|d| d.dflash.as_ref()).map(|df| {
            format!(
                "{} bs={}",
                if df.cfg.is_dflash2 { "dflash2" } else { "dflash" },
                df.cfg.block_size
            )
        })
    }

    pub fn lm_head_is_q6kp(&self) -> bool {
        self.weights.w_output.is_q6kp()
    }

    pub fn lm_head_is_q8p(&self) -> bool {
        self.weights.w_output.is_q8p()
    }

    pub fn lm_head_is_nvfp4_rep(&self) -> bool {
        self.weights.w_output.nvfp4_rep_sm120
    }

    pub fn dflash_has_unpacked_lm_head(&self) -> bool {
        self.dflash.as_ref().is_some_and(|d| d.dflash_w_out.is_some())
    }

    /// Attach an external `general.architecture = "dflash"` GGUF drafter (`DFlash v1` or `DFlash 2`)
    /// to this `Qwen35Cuda` instance (TP=1). Keeps a screened/repacked `w_output` for fast greedy
    /// verify when `>= 1 GiB` is free, and retains an unpacked canonical `dflash_w_out` copy for
    /// shortlist row gathering / full-logit sampling (or reloads `w_output` unpacked when tight).
    pub fn attach_dflash(&mut self, draft_path: &std::path::Path, g_tgt: &Gguf, sc_tgt: &Sidecar) -> Result<()> {
        ensure!(self.n_state_slots >= 2, "Qwen35Cuda DFlash requires >= 2 GDN state slots");
        self.ctx.bind()?;
        let is_tp = self.tp_ep.is_some();
        let needs_unpacked = is_tp
            || crate::qwen4::dflash_needs_unpacked_lm_head(
                self.weights.w_output.is_q6kp(),
                self.weights.w_output.nvfp4_rep_sm120,
            );
        let dflash_w_out = if needs_unpacked {
            let lm_name = if sc_tgt.tensor("output.weight").is_some() {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            let sc_f = read_nvfp4_scalar_scale(g_tgt, lm_name)?;
            let eff_free = q35_effective_free(&self.ctx, self.sm, self.dev);
            if is_tp || eff_free >= (1usize << 30) {
                let mut w = QscLinear::upload_full(&self.ctx, sc_tgt, lm_name, sc_f, false)?;
                w.enable_nvfp4_rep_sm120(&self.ctx, &self.kernels, &self.stream)?;
                Some(w)
            } else {
                self.weights.w_output.codes = DeviceBuffer::alloc(&self.ctx, 16)?;
                self.weights.w_output.params = None;
                self.weights.w_output.q6kp_lo2_off = 0;
                self.weights.w_output.q4kp_lo2_off = 0;
                self.weights.w_output.nvfp4_rep_sm120 = false;
                self.weights.w_output.q8p_hi4 = None;
                self.weights.w_output = QscLinear::upload_full(&self.ctx, sc_tgt, lm_name, sc_f, false)?;
                self.graph_m1 = [None, None];
                self.graph_verify = [None, None, None];
                self.graph_verify_logits = [None, None, None];
                self.m1_warmed = [false; 2];
                self.verify_warmed = [false; 3];
                self.verify_logits_warmed = [false; 3];
                self.graph_batch.clear();
                self.graph_batch_seen.clear();
                self.graph_batch_failed.clear();
                None
            }
        } else {
            None
        };
        let dflash = crate::dflash::DFlashCuda::open_from_path(
            &self.ctx,
            draft_path,
            g_tgt,
            sc_tgt,
            self.full_cfg.vocab_size as usize,
            self.ctx_cap,
            self.chunk,
        )?;
        ensure!(
            dflash.cfg.n_embd == self.full_cfg.n_embd as usize,
            "DFlash H={} != Qwen35 H={}",
            dflash.cfg.n_embd,
            self.full_cfg.n_embd
        );
        let max_b = dflash.cfg.block_size.max(16);
        self.init_dflash_state(Some(dflash), dflash_w_out, max_b)
    }

    /// Prepare Rank 1 of `Tp2Qwen35` for lockstep DFlash verification (0 drafter VRAM on Rank 1;
    /// allocates only the compact verify logits/argmax + GDN replay scratch buffers).
    pub fn attach_dflash_tp2_worker(&mut self, max_b: usize) -> Result<()> {
        ensure!(self.n_state_slots >= 2, "Qwen35Cuda DFlash requires >= 2 GDN state slots");
        self.ctx.bind()?;
        self.init_dflash_state(None, None, max_b.max(16))
    }

    fn init_dflash_state(
        &mut self,
        dflash: Option<crate::dflash::DFlashCuda>,
        dflash_w_out: Option<QscLinear>,
        max_b: usize,
    ) -> Result<()> {
        let nv = self.local_cfg.dt_rank as usize;
        let cd = self.local_cfg.conv_dim();
        let has_split_qkvz = self.weights.layers.iter().any(|l| {
            matches!(l.attn, DevQ35Attn::Gdn { w_qkvz: DevQ35GdnQkvz::Split { .. }, .. })
        });
        let qkv_row_floats = if has_split_qkvz { cd } else { cd + nv * 128 };
        let qkv_row_bytes = qkv_row_floats * 4;
        let ba_row_bytes = 2 * nv * 4;
        let n_gdn = self.local_cfg.n_gdn_layers().max(1);
        let lv = self.weights.local_vocab;
        let align = |n: usize| (n.max(1) + 255) & !255;
        let tree_gdn_bytes = 16 * nv * 128 * 128 * if self.gdn_fp16 { 2 } else { 4 };
        let d_tree_gdn_scratch = if q35_tree_max_branches() >= 2 {
            Some(DeviceBuffer::alloc(&self.ctx, align(tree_gdn_bytes))?)
        } else {
            None
        };
        let d_tree_path = DeviceBuffer::alloc(&self.ctx, 256)?;
        self.dflash = Some(Q35DFlashState {
            dflash,
            dflash_w_out,
            max_b,
            d_logits: DeviceBuffer::alloc(&self.ctx, align(max_b * lv * 4))?,
            d_am_vals: DeviceBuffer::alloc(&self.ctx, align(max_b * 64 * 4))?,
            d_am_idxs: DeviceBuffer::alloc(&self.ctx, align(max_b * 64 * 4))?,
            d_argmax: DeviceBuffer::alloc(&self.ctx, align(max_b * 4))?,
            d_replay_qkv: DeviceBuffer::alloc(&self.ctx, align(n_gdn * max_b * qkv_row_bytes))?,
            d_replay_ba: DeviceBuffer::alloc(&self.ctx, align(n_gdn * max_b * ba_row_bytes))?,
            d_tree_gdn_scratch,
            d_tree_path,
            qkv_row_bytes,
            ba_row_bytes,
            verify_graphs: std::collections::HashMap::new(),
            verify_tree_graphs: std::collections::HashMap::new(),
            verify_sample_graphs: std::collections::HashMap::new(),
        });
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.ctx.bind()?;
        self.d_conv_state.zero()?;
        self.d_gdn_state.zero()?;
        self.live_slot = 0;
        self.mrope_delta = 0;
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.mtp_kv_len = 0;
        self.last_prefix_hit = 0;
        if let Some(df) = self.dflash.as_mut().and_then(|d| d.dflash.as_mut()) {
            df.reset();
        }
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.mtp_primed = false;
            ps.df_kv_copy = None;
        }
        Ok(())
    }

    /// Batched-arena slot count (`1` when `LUNATIC_SLOTS` is unset). A wave is also capped at `chunk`
    /// rows (the non-head scratch is `chunk`-rowed), so never advertise more slots than one wave serves.
    pub fn moe_stream_stats(&self) -> Option<crate::moe_stream::CudaMoeStreamStats> {
        self.moe_stream.as_ref().and_then(|m| m.lock().ok().map(|s| s.stats()))
    }

    pub fn tok_hist(&self) -> &[u32] {
        &self.tok_hist
    }

    pub fn set_kv_snapshot_path(&mut self, path: Option<PathBuf>, model_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, crate::kv_snapshot::ident(model_path)));
    }

    fn kv_tok_bytes(&self) -> usize {
        let nkv = self.local_cfg.head_count_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let kv_head_u32 = if self.kv_q8 { 68usize } else { hd / 2 };
        2 * nkv * kv_head_u32 * 4
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> crate::kv_snapshot::Header {
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::Qwen35,
            ident,
            ctx_cap: self.ctx_cap,
            kv_q8: self.kv_q8,
            n_layers: self.full_cfg.n_attn_layers(),
            kv_tok_bytes: self.kv_tok_bytes(),
            mtp: self.has_mtp,
        }
    }

    fn read_dev_bytes(&self, ptr: u64, bytes: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        if bytes > 0 {
            unsafe {
                crate::runtime::copy_dtoh_raw_async(out.as_mut_ptr(), ptr, bytes, &self.stream)?;
            }
            self.stream.synchronize()?;
        }
        Ok(out)
    }

    fn write_dev_bytes(&self, ptr: u64, src: &[u8]) -> Result<()> {
        if !src.is_empty() {
            unsafe {
                crate::runtime::copy_htod_raw_async(ptr, src.as_ptr(), src.len(), &self.stream)?;
            }
            self.stream.synchronize()?;
        }
        Ok(())
    }

    /// `serve --kv-snapshot`: atomically persist live `[0..tok_hist.len())` KV + GDN/conv +
    /// optional MTP state and prefix anchors on `TP=1`.
    pub fn save_kv_snapshot(&mut self) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else { return Ok(false) };
        if self.tp_ep.is_some() {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN || self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            eprintln!("Qwen35: kv snapshot skipped: no live conversation is populated");
            return Ok(false);
        }
        let header = self.kv_snapshot_header(ident);
        let n_attn = self.full_cfg.n_attn_layers();
        let kv_tok_bytes = self.kv_tok_bytes();
        let e_bytes = self.full_cfg.n_embd as usize * 4;
        let mtp_ok = self.has_mtp
            && self.d_mtp_kv_cache.is_some()
            && self.mtp_kv_len > 0
            && self.mtp_kv_len <= len
            && self.gpu_mtp_kv_tokens.len() >= self.mtp_kv_len
            && self.gpu_mtp_kv_tokens[..self.mtp_kv_len] == self.tok_hist[..self.mtp_kv_len];
        let mtp_len = if mtp_ok { self.mtp_kv_len } else { 0 };

        let anchor_idxs: Vec<usize> = self
            .prefix_slots
            .iter()
            .enumerate()
            .filter(|(_, ps)| !ps.tokens.is_empty() && ps.tokens.len() <= len && self.tok_hist[..ps.tokens.len()] == ps.tokens[..])
            .map(|(i, _)| i)
            .collect();

        self.ctx.bind()?;
        let mut w = crate::kv_snapshot::Writer::new(&header);
        w.bool(self.gdn_fp16);
        w.usize(self.conv_slot_bytes);
        w.usize(self.gdn_slot_bytes);
        w.usize(len);
        w.usize(mtp_len);
        w.tokens(&self.tok_hist);

        let kv_layer_bytes = self.ctx_cap * kv_tok_bytes;
        for l in 0..n_attn {
            let src = self.d_kv_cache.ptr() + (l * kv_layer_bytes) as u64;
            w.bytes(&self.read_dev_bytes(src, len * kv_tok_bytes)?);
        }
        if mtp_len > 0 {
            let mtp_kv = self.d_mtp_kv_cache.as_ref().unwrap();
            w.bytes(&self.read_dev_bytes(mtp_kv.ptr(), mtp_len * kv_tok_bytes)?);
            w.bytes(&self.read_dev_bytes(self.scratch.d_mtp_last_h.ptr(), e_bytes)?);
        }
        let live = self.live_slot;
        w.bytes(&self.read_dev_bytes(self.d_conv_state.ptr() + (live * self.conv_slot_bytes) as u64, self.conv_slot_bytes)?);
        w.bytes(&self.read_dev_bytes(self.d_gdn_state.ptr() + (live * self.gdn_slot_bytes) as u64, self.gdn_slot_bytes)?);

        w.usize(anchor_idxs.len());
        for &si in &anchor_idxs {
            let ps = &self.prefix_slots[si];
            let has_h = ps.mtp_primed && ps.d_mtp_h_last.is_some();
            w.usize(ps.tokens.len());
            w.tokens(&ps.tokens);
            w.bool(has_h);
            w.bytes(&self.read_dev_bytes(ps.d_conv_copy.ptr(), self.conv_slot_bytes)?);
            w.bytes(&self.read_dev_bytes(ps.d_gdn_copy.ptr(), self.gdn_slot_bytes)?);
            if has_h {
                w.bytes(&self.read_dev_bytes(ps.d_mtp_h_last.as_ref().unwrap().ptr(), e_bytes)?);
            }
        }
        let bytes = w.finish();
        crate::kv_snapshot::write_atomic(&path, &bytes)?;
        eprintln!(
            "Qwen35: saved kv snapshot {} ({len} tokens, {} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            anchor_idxs.len(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a previously saved Qwen3.5/3.6/3.8 KV snapshot into live state + prefix anchors.
    /// A missing file is a cold start; a mismatched or corrupt file resets cold with one warning.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else { return Ok(false) };
        if self.tp_ep.is_some() {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        let header = self.kv_snapshot_header(ident);
        let bytes = match crate::kv_snapshot::load(&path, &header) {
            Ok(Some(b)) => b,
            Ok(None) => return Ok(false),
            Err(e) => {
                eprintln!("Qwen35: kv snapshot {} ignored: {e:#}", path.display());
                return Ok(false);
            }
        };
        let n_anchors = match self.apply_kv_snapshot(&bytes) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("Qwen35: kv snapshot {} ignored: {e:#}", path.display());
                self.reset()?;
                return Ok(false);
            }
        };
        eprintln!(
            "Qwen35: restored kv snapshot {} ({} tokens, {n_anchors} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            self.tok_hist.len(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    fn apply_kv_snapshot(&mut self, bytes: &[u8]) -> Result<usize> {
        self.reset()?;
        self.ctx.bind()?;
        let mut r = crate::kv_snapshot::Reader::new(bytes)?;
        let gdn_fp16 = r.bool()?;
        ensure!(gdn_fp16 == self.gdn_fp16, "gdn_fp16 mismatch ({gdn_fp16} vs {})", self.gdn_fp16);
        let conv_b = r.usize()?;
        let gdn_b = r.usize()?;
        ensure!(conv_b == self.conv_slot_bytes && gdn_b == self.gdn_slot_bytes, "recurrent state geometry mismatch");
        let len = r.usize()?;
        let mtp_len = r.usize()?;
        ensure!(len >= prefix_cache::MIN_ANCHOR_LEN && len <= self.ctx_cap, "snapshot len {len} out of range");
        ensure!(mtp_len <= len, "snapshot mtp_len {mtp_len} > len {len}");
        let tokens = r.tokens(len)?;

        let n_attn = self.full_cfg.n_attn_layers();
        let kv_tok_bytes = self.kv_tok_bytes();
        let kv_layer_bytes = self.ctx_cap * kv_tok_bytes;
        let e_bytes = self.full_cfg.n_embd as usize * 4;
        for l in 0..n_attn {
            let dst = self.d_kv_cache.ptr() + (l * kv_layer_bytes) as u64;
            let slice = r.bytes(len * kv_tok_bytes)?;
            self.write_dev_bytes(dst, slice)?;
        }
        if mtp_len > 0 {
            let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV cache missing")?.ptr();
            let kv_slice = r.bytes(mtp_len * kv_tok_bytes)?;
            let h_slice = r.bytes(e_bytes)?;
            self.write_dev_bytes(mtp_kv, kv_slice)?;
            self.write_dev_bytes(self.scratch.d_mtp_last_h.ptr(), h_slice)?;
        }
        let conv_live = r.bytes(self.conv_slot_bytes)?;
        let gdn_live = r.bytes(self.gdn_slot_bytes)?;
        self.write_dev_bytes(self.d_conv_state.ptr(), conv_live)?;
        self.write_dev_bytes(self.d_gdn_state.ptr(), gdn_live)?;

        let n_anchors = r.usize()?;
        let mut restored = 0usize;
        for _ in 0..n_anchors {
            let alen = r.usize()?;
            ensure!(alen > 0 && alen <= len, "anchor len {alen} out of range");
            let atoks = r.tokens(alen)?;
            let has_h = r.bool()?;
            let a_conv = r.bytes(self.conv_slot_bytes)?;
            let a_gdn = r.bytes(self.gdn_slot_bytes)?;
            let a_h = if has_h { Some(r.bytes(e_bytes)?) } else { None };
            if restored < self.prefix_slots.len() {
                let ps_conv = self.prefix_slots[restored].d_conv_copy.ptr();
                let ps_gdn = self.prefix_slots[restored].d_gdn_copy.ptr();
                let ps_h = self.prefix_slots[restored].d_mtp_h_last.as_ref().map(|b| b.ptr());
                self.write_dev_bytes(ps_conv, a_conv)?;
                self.write_dev_bytes(ps_gdn, a_gdn)?;
                if let (Some(dst_h), Some(src_h)) = (ps_h, a_h) {
                    self.write_dev_bytes(dst_h, src_h)?;
                }
                let ps = &mut self.prefix_slots[restored];
                ps.tokens = atoks;
                ps.mtp_primed = has_h && ps_h.is_some();
                ps.df_kv_copy = None;
                restored += 1;
            }
        }
        r.finish()?;

        self.live_slot = 0;
        self.mrope_delta = 0;
        self.tok_hist = tokens.clone();
        self.gpu_kv_tokens = tokens;
        self.mtp_kv_len = mtp_len;
        self.gpu_mtp_kv_tokens = if mtp_len > 0 {
            self.tok_hist[..mtp_len].to_vec()
        } else {
            Vec::new()
        };
        if let Some(df_st) = &mut self.dflash {
            if let Some(df) = &mut df_st.dflash {
                df.reset();
            }
        }
        if restored == 0 {
            self.save_generation_prefix()?;
            restored = 1;
        }
        Ok(restored)
    }

    pub fn num_slots(&self) -> usize {
        self.n_batch_slots.min(self.chunk).max(1)
    }

    /// Whether batched decode waves can serve sampled rows while a draft head is loaded (the batched
    /// arena never uses the draft; the draft stays on the c=1 path).
    pub fn batched_sampling_with_draft(&self) -> bool {
        self.n_batch_slots > 0
    }

    /// Length of the longest prefix of the most recent batched prefill that was restored from
    /// `batch_cache` (`0` = the prompt was prefilled in full).
    pub fn last_batch_prefix_hit(&self) -> usize {
        self.last_batch_prefix_hit
    }

    /// Per-slot cached prefix lengths reused by the most recent `prefill_ragged_slots` call.
    pub fn last_batch_prefix_hits(&self) -> &[usize] {
        &self.last_batch_prefix_hits
    }

    /// The free slot in `candidates` whose cached prompt is the longest non-empty proper prefix of `ids`
    /// (`>= Q35_BATCH_PREFIX_MIN` tokens), so its batched prefill can restore the snapshot and process
    /// only the suffix. `None` when no candidate has a usable prefix.
    pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize> {
        candidates
            .iter()
            .filter_map(|&slot| {
                let cached = &self.batch_cache.get(slot)?.tokens;
                (cached.len() >= Q35_BATCH_PREFIX_MIN && ids.len() > cached.len() && ids.starts_with(cached))
                    .then_some((slot, cached.len()))
            })
            .max_by_key(|&(_, len)| len)
            .map(|(slot, _)| slot)
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// Zero batched-arena `slot`'s GDN conv + recurrent state. On a single-slot engine (`--slots 1`) this
    /// is the old `reset()` (`n_batch_slots == 0` allocates no arena).
    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        if self.n_batch_slots == 0 {
            ensure!(slot == 0, "slot {slot} >= num_slots 1");
            return self.reset();
        }
        ensure!(slot < self.n_batch_slots, "slot {slot} >= num_slots {}", self.n_batch_slots);
        self.ctx.bind()?;
        let conv = self.d_conv_batch.as_ref().expect("batched arena conv");
        let gdn = self.d_gdn_batch.as_ref().expect("batched arena GDN");
        memset_zero_async(conv.ptr() + (slot * self.conv_slot_bytes) as u64, self.conv_slot_bytes, &self.stream)?;
        memset_zero_async(
            gdn.ptr() + (slot * self.gdn_slot_bytes_batch) as u64,
            self.gdn_slot_bytes_batch,
            &self.stream,
        )?;
        self.stream.synchronize()
    }

    /// Empty the live working state for a cold start while keeping every `prefix_slots` anchor tag
    /// and the `gpu_kv_tokens` shadow of `d_kv_cache` intact, so a miss can still attribute `KvEvicted`.
    fn clear_live_state(&mut self) -> Result<()> {
        self.ctx.bind()?;
        self.d_conv_state.zero()?;
        self.d_gdn_state.zero()?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.mtp_kv_len = 0;
        self.last_prefix_hit = 0;
        // The DFlash KV is live working state, so a cold start drops its committed length too (`reset`
        // only zeroes the counter; `prefix_slots[*].df_kv_copy` snapshots stay as anchor tags).
        if let Some(df) = self.dflash.as_mut().and_then(|d| d.dflash.as_mut()) {
            df.reset();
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

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    /// Number of GPU prefix anchors this engine keeps (interior-chunk + prompt-end anchors need `>= 3`).
    pub fn prefix_slot_count(&self) -> usize {
        self.prefix_slots.len()
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32], need_mtp: bool) -> usize {
        let need_df = self.has_dflash();
        self.prefix_slots
            .iter()
            .filter(|ps| {
                let l = ps.tokens.len();
                l > 0
                    && l < prompt.len()
                    && (!need_mtp || q35_slot_mtp_kv_valid(&ps.tokens, ps.mtp_primed, &self.gpu_mtp_kv_tokens))
                    && (!need_df || ps.df_kv_copy.as_ref().is_some_and(|s| s.pos >= l))
                    && prompt[..l] == ps.tokens[..l]
                    && self.gpu_kv_tokens.len() >= l
                    && self.gpu_kv_tokens[..l] == ps.tokens[..l]
            })
            .map(|ps| ps.tokens.len())
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn save_generation_prefix(&mut self) -> Result<()> {
        // Routed MoE keeps no host-spillable prefix bank; on 1–2 slot cards (discrete GPUs) a
        // prompt-end anchor must not evict the interior chunk anchor `prefill` already saved.
        // With >= 3 slots (4 on >= 40 GiB UMA) both anchors fit side by side.
        if self.full_cfg.routed.is_some() && self.tok_hist.len() > self.chunk && self.prefix_slots.len() < 3 {
            return Ok(());
        }
        self.save_prefix_ckpt()
    }

    pub fn save_prefix_ckpt(&mut self) -> Result<()> {
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN || self.prefix_slots.is_empty() {
            return Ok(());
        }
        if self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            return Ok(());
        }
        // A slot whose tokens are no longer a valid prefix of `gpu_kv_tokens` is already dead
        // (`restore_prefix_or_reset` refuses it), so evict it before rotating over a live anchor.
        let dead_kv_slot = {
            let kv = self.gpu_kv_tokens.as_slice();
            self.prefix_slots.iter().position(|s| {
                let l = s.tokens.len();
                l == 0 || l > kv.len() || kv[..l] != s.tokens[..l]
            })
        };
        let slot_idx = self
            .prefix_slots
            .iter()
            .position(|s| s.tokens.len() == len && s.tokens == self.tok_hist)
            .or_else(|| self.prefix_slots.iter().position(|s| s.tokens.is_empty()))
            .or(dead_kv_slot)
            .unwrap_or_else(|| {
                let s = self.next_prefix_evict % self.prefix_slots.len();
                self.next_prefix_evict = (s + 1) % self.prefix_slots.len();
                s
            });
        let exact_same = self.prefix_slots[slot_idx].tokens.len() == len
            && self.prefix_slots[slot_idx].tokens == self.tok_hist;
        let prev_mtp = exact_same
            && q35_slot_mtp_kv_valid(
                &self.prefix_slots[slot_idx].tokens,
                self.prefix_slots[slot_idx].mtp_primed,
                &self.gpu_mtp_kv_tokens,
            );
        let live_mtp_ok = self.has_mtp
            && self.mtp_kv_len + 1 >= len
            && self.gpu_mtp_kv_tokens.len() >= len
            && self.gpu_mtp_kv_tokens[..len] == self.tok_hist[..len];
        let new_mtp_primed = prev_mtp || live_mtp_ok;
        let need_mtp_h_copy = self.prefix_slots[slot_idx].d_mtp_h_last.is_some()
            && (!exact_same || (new_mtp_primed && !prev_mtp));
        if !exact_same || need_mtp_h_copy {
            self.ctx.bind()?;
            if !exact_same {
                let src_conv = self.d_conv_state.ptr() + (self.live_slot * self.conv_slot_bytes) as u64;
                let src_gdn = self.d_gdn_state.ptr() + (self.live_slot * self.gdn_slot_bytes) as u64;
                copy_dtod_async(self.prefix_slots[slot_idx].d_conv_copy.ptr(), src_conv, self.conv_slot_bytes, &self.stream)?;
                copy_dtod_async(self.prefix_slots[slot_idx].d_gdn_copy.ptr(), src_gdn, self.gdn_slot_bytes, &self.stream)?;
            }
            if let Some(ref dst_h) = self.prefix_slots[slot_idx].d_mtp_h_last.as_ref().filter(|_| need_mtp_h_copy) {
                let e = self.full_cfg.n_embd as usize;
                copy_dtod_async(dst_h.ptr(), self.scratch.d_mtp_last_h.ptr(), e * 4, &self.stream)?;
            }
            self.stream.synchronize()?;
        }
        let df_snap = match self.dflash.as_ref().and_then(|d| d.dflash.as_ref()) {
            Some(df) if df.committed_len >= len => Some(df.snapshot_kv(&self.stream, len)?),
            _ => None,
        };
        let ps = &mut self.prefix_slots[slot_idx];
        if !exact_same {
            ps.tokens.clear();
            ps.tokens.extend_from_slice(&self.tok_hist);
        }
        // `prefill`'s MTP priming loop runs `for j in 0..m-1`, and `run_mtp_step` sets
        // `mtp_kv_len = pos + 1`, so a fully primed prompt of length `len` leaves `mtp_kv_len == len - 1`
        // and `gpu_mtp_kv_tokens[..len] == tok_hist[..len]`.
        ps.mtp_primed = new_mtp_primed;
        ps.df_kv_copy = df_snap;
        Ok(())
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32], need_mtp: bool) -> Result<usize> {
        self.restore_prefix_or_reset_ex(prompt, need_mtp, false)
    }

    fn restore_prefix_or_reset_ex(&mut self, prompt: &[u32], need_mtp: bool, allow_exact: bool) -> Result<usize> {
        let need_df = self.has_dflash();
        let mut best: Option<(usize, usize)> = None;
        let mut had_mode_mismatch = false;
        let mut had_kv_evicted = false;
        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || (allow_exact && l > prompt.len()) || (!allow_exact && l >= prompt.len()) {
                continue;
            }
            if need_df && ps.df_kv_copy.as_ref().is_none_or(|s| s.pos < l) {
                had_mode_mismatch = true;
                continue;
            }
            if prompt[..l] != ps.tokens[..l] {
                continue;
            }
            if self.gpu_kv_tokens.len() < l || self.gpu_kv_tokens[..l] != ps.tokens[..l] {
                had_kv_evicted = true;
                continue;
            }
            if need_mtp && !q35_slot_mtp_kv_valid(&ps.tokens, ps.mtp_primed, &self.gpu_mtp_kv_tokens) {
                if ps.mtp_primed {
                    had_kv_evicted = true;
                } else {
                    had_mode_mismatch = true;
                }
                continue;
            }
            if best.map(|(_, bl)| l > bl).unwrap_or(true) {
                best = Some((si, l));
            }
        }
        let restored = best.map(|(_, l)| l).unwrap_or(0);
        self.last_prefix_report = prefix_cache::build_simple_report(
            prompt,
            restored,
            self.prefix_slots.iter().map(|s| s.tokens.as_slice()),
            had_mode_mismatch && restored == 0,
            had_kv_evicted && restored == 0,
            false,
        );
        let Some((si, l)) = best else {
            self.clear_live_state()?;
            return Ok(0);
        };
        let mtp_valid = q35_slot_mtp_kv_valid(
            &self.prefix_slots[si].tokens,
            self.prefix_slots[si].mtp_primed,
            &self.gpu_mtp_kv_tokens,
        );
        self.ctx.bind()?;
        copy_dtod_async(self.d_conv_state.ptr(), self.prefix_slots[si].d_conv_copy.ptr(), self.conv_slot_bytes, &self.stream)?;
        copy_dtod_async(self.d_gdn_state.ptr(), self.prefix_slots[si].d_gdn_copy.ptr(), self.gdn_slot_bytes, &self.stream)?;
        if let Some(ref src_h) = self.prefix_slots[si].d_mtp_h_last {
            let e = self.full_cfg.n_embd as usize;
            copy_dtod_async(self.scratch.d_mtp_last_h.ptr(), src_h.ptr(), e * 4, &self.stream)?;
        }
        if let (Some(df), Some(snap)) = (
            self.dflash.as_mut().and_then(|d| d.dflash.as_mut()),
            self.prefix_slots[si].df_kv_copy.as_ref(),
        ) {
            df.restore_kv(&self.stream, snap)?;
        }
        self.stream.synchronize()?;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.truncate(l);
        // Preserve valid MTP KV prefix on restore only when `d_mtp_kv_cache` still matches `ps.tokens`.
        // A primed slot guarantees `l - 1` MTP KV entries (`0..l-1`), plus `d_mtp_last_h` row 0 = `h[l-1]`.
        self.mtp_kv_len = if mtp_valid {
            l.saturating_sub(1)
        } else {
            0
        };
        self.last_prefix_hit = l;
        Ok(l)
    }

    fn write_frame_1d(&self, pos0: usize, commit_ring: u32) -> Result<()> {
        let n_slots = self.n_state_slots as u32;
        if self.mrope_delta == 0 {
            let fr = [pos0 as u32, self.live_slot as u32, n_slots, commit_ring];
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;
        } else {
            let rpos = (pos0 as i32 - self.mrope_delta).max(0) as u32;
            let fr = [
                pos0 as u32,
                self.live_slot as u32,
                n_slots,
                commit_ring | 0x8000_0000u32,
                1u32,
                rpos,
                0u32,
                0u32,
            ];
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;
        }
        Ok(())
    }

    /// Batched-arena frame for a serial prefill into `slot`: `[pos0, slot, n_slots, commit_ring, 0, 0, 0, 0]`.
    /// 1D RoPE only; the zeroed tail keeps stale M-RoPE state from an earlier multimodal request out of
    /// batched rows, and the slot count is the arena's own (not the c=1 ring).
    fn write_frame_slot(&self, pos0: usize, slot: usize, commit_ring: u32) -> Result<()> {
        let fr = [
            pos0 as u32,
            slot as u32,
            self.n_batch_slots.max(1) as u32,
            commit_ring,
            0,
            0,
            0,
            0,
        ];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)
    }

    /// Dispatch a dense projection during trunk execution, using deterministic Split-K (`launch_verify_splitk`)
    /// at `2 <= m <= 16` whenever `rows / 64` under-fills the GPU's SMs (`sm_86` `rows = 512..5120`),
    /// and passing `d_verify_sk` as scratch for Blackwell `W4A16` Split-K, `MXFP8` (`QMMA.SF.16832`),
    /// and opt-in `W4A4` (`OMMA.SF.16864`) on repacked `NVFP4` weights.
    #[allow(clippy::too_many_arguments)]
    fn launch_linear_trunk(
        &self,
        w: &QscLinear,
        x_bf16: u64,
        x_q8: u64,
        x_ds: u64,
        out: u64,
        m: usize,
        out_mode: i32,
    ) -> Result<()> {
        let allow_w4a4 = m >= 128 && self.kernels.sm.has_nvfp4_hw() && env_flag("LUNATIC_Q35_W4A4_ALL");
        self.launch_linear_trunk_ex(w, x_bf16, x_q8, x_ds, out, m, out_mode, allow_w4a4)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_trunk_ex(
        &self,
        w: &QscLinear,
        x_bf16: u64,
        x_q8: u64,
        x_ds: u64,
        out: u64,
        m: usize,
        out_mode: i32,
        allow_w4a4: bool,
    ) -> Result<()> {
        if (5..=16).contains(&m)
            && !w.nvfp4_rep_sm120
            && w.rows >= 1024
            && w.cols >= 1024
            && !env_flag("LUNATIC_NO_Q35_VERIFY_SK")
            && matches!(out_mode, 0 | 1)
        {
            let gn = w.rows.div_ceil(64).max(1);
            let target_ctas = (self.kernels.sm_count as usize).saturating_mul(4);
            if gn < target_ctas {
                let mut sk = target_ctas.div_ceil(gn).clamp(2, 8);
                let max_sk_buf = self.scratch.d_verify_sk.len() / (m * w.rows.max(1) * 4).max(1);
                sk = sk.min(max_sk_buf);
                if sk >= 2
                    && w.launch_verify_splitk(
                        &self.kernels,
                        &self.stream,
                        x_q8,
                        x_ds,
                        out,
                        out_mode,
                        self.scratch.d_verify_sk.ptr(),
                        m,
                        sk,
                    )?
                {
                    return Ok(());
                }
            }
        }
        let sk = if w.nvfp4_rep_sm120 {
            Some((self.scratch.d_verify_sk.ptr(), self.scratch.d_verify_sk.len()))
        } else {
            None
        };
        w.launch_prequant_w4a4(
            &self.kernels,
            &self.stream,
            x_bf16,
            x_q8,
            x_ds,
            out,
            m,
            out_mode,
            0.0,
            0,
            allow_w4a4,
            sk,
        )
    }

    fn launch_trunk_body(&self, m: usize, head: Head, save_last_h: bool) -> Result<()> {
        self.launch_trunk_body_ex(m, head, save_last_h, false, false, false, Q35Arena::C1)
    }

    fn launch_trunk_body_inner(&self, m: usize, head: Head, save_last_h: bool, skip_embed: bool) -> Result<()> {
        self.launch_trunk_body_ex(m, head, save_last_h, skip_embed, false, false, Q35Arena::C1)
    }

    fn launch_trunk_body_ex(
        &self,
        m: usize,
        head: Head,
        save_last_h: bool,
        skip_embed: bool,
        capture_taps: bool,
        save_gdn_replay: bool,
        arena: Q35Arena,
    ) -> Result<()> {
        self.launch_trunk_body_seg(m, head, save_last_h, skip_embed, capture_taps, save_gdn_replay, arena, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_trunk_body_seg(
        &self,
        m: usize,
        head: Head,
        save_last_h: bool,
        skip_embed: bool,
        capture_taps: bool,
        save_gdn_replay: bool,
        arena: Q35Arena,
        seg: Option<(usize, usize)>,
    ) -> Result<()> {
        let (conv_state, gdn_state, kv_cache) = match arena {
            Q35Arena::C1 | Q35Arena::C1Tree => (self.d_conv_state.ptr(), self.d_gdn_state.ptr(), self.d_kv_cache.ptr()),
            Q35Arena::Batch | Q35Arena::BatchRows => (
                self.d_conv_batch.as_ref().expect("LUNATIC_SLOTS batched arena").ptr(),
                self.d_gdn_batch.as_ref().expect("LUNATIC_SLOTS batched arena").ptr(),
                self.d_kv_batch.as_ref().expect("LUNATIC_SLOTS batched arena").ptr(),
            ),
        };
        let tree_mode = arena == Q35Arena::C1Tree;
        let batched = matches!(arena, Q35Arena::Batch | Q35Arena::BatchRows);
        let row_wise = arena == Q35Arena::BatchRows;
        let kv_slot_stride = if batched { self.kv_slot_stride_batch } else { 0 };
        // A row-wise wave addresses each row's slot and logical position per row; every other call passes
        // null pointers so kernels keep their `frame[1]` / `frame[0] + m` path.
        let (row_slot_ptr, row_pos_ptr) = if row_wise {
            (self.scratch.d_row_slot.ptr(), self.scratch.d_row_pos.ptr())
        } else {
            (0u64, 0u64)
        };
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        let e = self.full_cfg.n_embd as usize;
        let nh = self.local_cfg.head_count as usize;
        let nkv = self.local_cfg.head_count_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let nk = self.local_cfg.n_group as usize;
        let nv = self.local_cfg.dt_rank as usize;
        let cd = self.local_cfg.conv_dim();
        let lff = self.local_cfg.n_ff as usize;
        let eps = self.full_cfg.rms_eps;
        let n_layer = self.weights.layers.len();
        let n_gdn = self.full_cfg.n_gdn_layers() as i32;
        let is_tp = self.tp_ep.is_some();
        let partial_mode = if is_tp { 0 } else { 1 };

        // 1. Token embedding -> d_h [M, e] + Layer 0 attn_norm -> d_xn
        let use_pdl = m <= 4;
        if !skip_embed {
            let mut emb = FlintElemArgs {
                tokens: self.scratch.d_tokens.ptr(),
                embed_w: self.weights.embed_w.ptr(),
                h: self.scratch.d_h.ptr(),
                m: m as i32,
                dim: e as i32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_embed_lookup", &pdl_cfg([m as u32, 1, 1], [256, 1, 1], &self.stream, use_pdl), &mut emb)?;
            }
        }
        let mut norm0 = FlintElemArgs {
            h: self.scratch.d_h.ptr(),
            norm_w: self.weights.layers[0].attn_norm.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: m as i32,
            dim: e as i32,
            flags: 2,
            eps,
            ..Default::default()
        };
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream, use_pdl), &mut norm0)?;
        }

        let overlap_dma = self.tp_ep.as_ref().is_some_and(|ep| {
            ep.bulk_mode != TpBulkMode::DirectPush
                && m >= 1024
                && (m & 1) == 0
                && (m / 2) * e >= ep.dma_min_elems
        }) && !env_flag("LUNATIC_TP_NO_OVERLAP");

        // 2. All trunk layers
        for (il, lw) in self.weights.layers.iter().enumerate() {
            if capture_taps {
                if let Some(df) = self.dflash.as_ref().and_then(|d| d.dflash.as_ref()) {
                    if let Some(ti) = df.cfg.target_layers.iter().position(|&tl| tl == il) {
                        df.tap_pack_async(&self.kernels, &self.stream, self.scratch.d_h.ptr(), false, m, ti)?;
                    }
                }
            }
            let mut attn_ar_done = false;
            match &lw.attn {
                DevQ35Attn::Gdn {
                    gdn_idx,
                    w_qkvz,
                    w_ba,
                    conv_w,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    w_ssm_out,
                } => {
                    let split_qkvz = match w_qkvz {
                        DevQ35GdnQkvz::Fused(w) => {
                            self.launch_linear_trunk(w, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_qkv.ptr(), m, 1)?;
                            false
                        }
                        DevQ35GdnQkvz::Split { w_qkv, w_gate } => {
                            self.launch_linear_trunk(w_qkv, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_qkv.ptr(), m, 1)?;
                            self.launch_linear_trunk(w_gate, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_z.ptr(), m, 1)?;
                            true
                        }
                    };
                    let split_ba = match w_ba {
                        DevQ35GdnBa::Fused(w) => {
                            w.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ba.ptr(), m, 1, 0.0, 0)?;
                            false
                        }
                        DevQ35GdnBa::Split { w_beta, w_alpha } => {
                            let alpha_ptr = self.scratch.d_ba.ptr() + (m * nv * 4) as u64;
                            w_beta.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ba.ptr(), m, 1, 0.0, 0)?;
                            w_alpha.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), alpha_ptr, m, 1, 0.0, 0)?;
                            true
                        }
                    };

                    if save_gdn_replay {
                        if let Some(df) = &self.dflash {
                            let gi = *gdn_idx as usize;
                            let qkv_dst = df.d_replay_qkv.ptr() + (gi * df.max_b * df.qkv_row_bytes) as u64;
                            copy_dtod_async(qkv_dst, self.scratch.d_qkv.ptr(), m * df.qkv_row_bytes, &self.stream)?;
                            let ba_base = df.d_replay_ba.ptr() + (gi * df.max_b * df.ba_row_bytes) as u64;
                            if split_ba {
                                let nv_b = nv * 4;
                                copy_dtod_async(ba_base, self.scratch.d_ba.ptr(), m * nv_b, &self.stream)?;
                                copy_dtod_async(
                                    ba_base + (df.max_b * nv_b) as u64,
                                    self.scratch.d_ba.ptr() + (m * nv_b) as u64,
                                    m * nv_b,
                                    &self.stream,
                                )?;
                            } else {
                                copy_dtod_async(ba_base, self.scratch.d_ba.ptr(), m * df.ba_row_bytes, &self.stream)?;
                            }
                        }
                    }

                    let gdn_fp16 = if batched { self.gdn_fp16_batch } else { self.gdn_fp16 };
                    let fp16_flag = if gdn_fp16 { 0x20000 } else { 0 };
                    let mut ga = Q4GdnArgs {
                        qkvz: self.scratch.d_qkv.ptr(),
                        ba: self.scratch.d_ba.ptr(),
                        conv_w: conv_w.ptr(),
                        conv_state,
                        qkv_silu: self.scratch.d_qkv_silu.ptr(),
                        ssm_dt: ssm_dt.ptr(),
                        ssm_a: ssm_a.ptr(),
                        gb: self.scratch.d_gb.ptr(),
                        gdn_state,
                        delta_out: self.scratch.d_delta_out.ptr(),
                        ssm_norm: ssm_norm.ptr(),
                        out_bf16: self.scratch.d_gdn_bf16.ptr(),
                        out_q8: self.scratch.d_gdn_q8.ptr(),
                        out_ds: self.scratch.d_gdn_ds.ptr(),
                        frame: self.scratch.d_frame.ptr(),
                        m: m as i32,
                        gdn_idx: *gdn_idx as i32,
                        n_gdn,
                        n_k_heads: nk as i32,
                        n_v_heads: nv as i32,
                        d_state: 128 | if split_qkvz { 0x10000 } else { 0 },
                        eps,
                        flags: 0,
                        row_slot: row_slot_ptr,
                        row_pos: row_pos_ptr,
                        ..Default::default()
                    };
                    // Row-wise waves always run the fused m1 pair (`grid.y = m` rows); `0x40000` tells it
                    // the prequant `ba` rows are `[m, nv]` beta + `[m, nv]` alpha rather than `[m, 2 * nv]`.
                    if tree_mode {
                        let tree_scratch = self
                            .dflash
                            .as_ref()
                            .and_then(|d| d.d_tree_gdn_scratch.as_ref())
                            .context("tree_mode requires d_tree_gdn_scratch")?
                            .ptr();
                        unsafe {
                            self.kernels.launch("q4_gdn_conv_silu_tree", &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                            ga.d_state = 128 | if split_ba { 0x10000 } else { 0 };
                            self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            ga.d_state = 128 | fp16_flag;
                            ga.row_slot = tree_scratch;
                            self.kernels.launch("q4_gdn_state_step_tree", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            ga.row_slot = 0;
                            ga.qkvz = if split_qkvz { self.scratch.d_z.ptr() } else { self.scratch.d_qkv.ptr() };
                            ga.d_state = 128 | if split_qkvz { 0x10000 } else { 0 };
                            ga.eps = -eps;
                            self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        }
                    } else if let Some((n_segs, max_seg_len)) = seg {
                        unsafe {
                            self.kernels.launch(
                                "q4_gdn_conv_silu_par",
                                &LaunchConfig::new(
                                    [(cd as u32).div_ceil(256), (max_seg_len as u32).div_ceil(16), n_segs as u32],
                                    [256, 1, 1],
                                    &self.stream,
                                ),
                                &mut ga,
                            )?;
                            ga.d_state = 128 | if split_ba { 0x10000 } else { 0 };
                            self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            ga.d_state = 128 | fp16_flag;
                            self.kernels.launch(
                                "q4_gdn_chunk16_tc",
                                &LaunchConfig::new([nv as u32, 4, n_segs as u32], [128, 1, 1], &self.stream),
                                &mut ga,
                            )?;
                        }
                        ga.qkvz = if split_qkvz { self.scratch.d_z.ptr() } else { self.scratch.d_qkv.ptr() };
                        ga.d_state = 128 | if split_qkvz { 0x10000 } else { 0 };
                        ga.eps = -eps;
                        unsafe {
                            self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        }
                    } else if m == 1 || row_wise {
                        unsafe {
                            ga.d_state |= if split_ba { 0x40000 } else { 0 };
                            self.kernels.launch("q4_gdn_prep_m1", &pdl_cfg([(2 * nk + nv + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl), &mut ga)?;
                            ga.qkvz = if split_qkvz { self.scratch.d_z.ptr() } else { self.scratch.d_qkv.ptr() };
                            ga.d_state = 128 | if split_qkvz { 0x10000 } else { 0 } | fp16_flag;
                            ga.eps = -eps;
                            self.kernels.launch("q4_gdn_state_norm_gate_m1", &pdl_cfg([nv as u32, m as u32, 1], [512, 1, 1], &self.stream, use_pdl), &mut ga)?;
                        }
                    } else {
                        let use_chunk_tc = m > 16;
                        unsafe {
                            if use_chunk_tc {
                                self.kernels.launch("q4_gdn_conv_silu_par", &LaunchConfig::new([(cd as u32).div_ceil(256), (m as u32).div_ceil(16), 1], [256, 1, 1], &self.stream), &mut ga)?;
                                self.kernels.launch("q4_gdn_conv_state_tail", &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                            } else {
                                self.kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                            }
                            ga.d_state = 128 | if split_ba { 0x10000 } else { 0 };
                            self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            ga.d_state = 128 | fp16_flag;
                            let n_wy_chunks = m.div_ceil(32);
                            let wy_bytes = nv * n_wy_chunks * 9408 * 2;
                            let use_wy32 = m >= 32
                                && self.scratch.d_ffn_gate.len() >= wy_bytes
                                && std::env::var("LUNATIC_GDN_C16").ok().as_deref() != Some("1");
                            if use_wy32 {
                                let saved_out = ga.out_bf16;
                                ga.out_bf16 = self.scratch.d_ffn_gate.ptr();
                                self.kernels.launch("q4_gdn_wy32_prep", &LaunchConfig::new([nv as u32, n_wy_chunks as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                                if nv >= 32 {
                                    self.kernels.launch("q4_gdn_wy32_scan_ns2", &LaunchConfig::new([nv as u32, 2, 1], [256, 1, 1], &self.stream), &mut ga)?;
                                } else {
                                    self.kernels.launch("q4_gdn_wy32_scan_ns4", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                                }
                                ga.out_bf16 = saved_out;
                            } else if use_chunk_tc {
                                self.kernels.launch("q4_gdn_chunk16_tc", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            } else {
                                self.kernels.launch("q4_gdn_state_step_256", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            }
                        }
                        // GDN norm + SiLU(z) gate (`eps = -eps` selects SiLU gate for qwen35!)
                        ga.qkvz = if split_qkvz { self.scratch.d_z.ptr() } else { self.scratch.d_qkv.ptr() };
                        ga.d_state = 128 | if split_qkvz { 0x10000 } else { 0 };
                        ga.eps = -eps;
                        unsafe {
                            self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        }
                    }
                    if overlap_dma {
                        let ep = self.tp_ep.as_ref().unwrap();
                        let m0 = m / 2;
                        let m1 = m - m0;
                        let k_dim = w_ssm_out.cols;
                        self.launch_linear_trunk(w_ssm_out, self.scratch.d_gdn_bf16.ptr(), self.scratch.d_gdn_q8.ptr(), self.scratch.d_gdn_ds.ptr(), self.scratch.d_sub_out.ptr(), m0, partial_mode)?;
                        self.ev_comm_go.record(&self.stream)?;
                        self.ev_comm_go.wait_on(&self.stream_comm)?;
                        ep.launch_allreduce_bf16(&self.kernels, &self.stream_comm, (4 * il) as i32, self.scratch.d_sub_out.ptr(), 0, 0, self.scratch.d_sub_out.ptr(), 0, 0, 0, m0, e, eps)?;
                        let out1 = self.scratch.d_sub_out.ptr() + (m0 * e * 2) as u64;
                        self.launch_linear_trunk(
                            w_ssm_out,
                            self.scratch.d_gdn_bf16.ptr() + (m0 * k_dim * 2) as u64,
                            self.scratch.d_gdn_q8.ptr() + (m0 * k_dim) as u64,
                            self.scratch.d_gdn_ds.ptr() + (m0 * (k_dim / 16) * 8) as u64,
                            out1,
                            m1,
                            partial_mode,
                        )?;
                        self.ev_comm_go2.record(&self.stream)?;
                        self.ev_comm_go2.wait_on(&self.stream_comm)?;
                        ep.launch_allreduce_bf16(&self.kernels, &self.stream_comm, (4 * il + 1) as i32, out1, 0, 0, out1, 0, 0, 0, m1, e, eps)?;
                        self.ev_comm_done.record(&self.stream_comm)?;
                        self.ev_comm_done.wait_on(&self.stream)?;
                        attn_ar_done = true;
                    } else {
                        self.launch_linear_trunk(w_ssm_out, self.scratch.d_gdn_bf16.ptr(), self.scratch.d_gdn_q8.ptr(), self.scratch.d_gdn_ds.ptr(), self.scratch.d_sub_out.ptr(), m, partial_mode)?;
                    }
                }
                DevQ35Attn::FullAttn { attn_idx, w_q, w_k, w_v, qk_norms, w_o } => {
                    self.launch_linear_trunk(w_q, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q_gate.ptr(), m, 1)?;
                    self.launch_linear_trunk(w_k, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m, 1)?;
                    self.launch_linear_trunk(w_v, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v.ptr(), m, 1)?;

                    let mut qa = Q4QsaArgs {
                        q_gate: self.scratch.d_q_gate.ptr(),
                        k_in: self.scratch.d_k.ptr(),
                        v_in: self.scratch.d_v.ptr(),
                        qk_norms: qk_norms.ptr(),
                        q_out: self.scratch.d_q.ptr(),
                        gate_out: self.scratch.d_gate.ptr(),
                        kv_cache,
                        part_o: self.scratch.d_part_o.ptr(),
                        part_ml: self.scratch.d_part_ml.ptr(),
                        out_bf16: self.scratch.d_attn_bf16.ptr(),
                        out_q8: self.scratch.d_attn_q8.ptr(),
                        out_ds: self.scratch.d_attn_ds.ptr(),
                        frame: self.scratch.d_frame.ptr(),
                        m: m as i32,
                        layer: *attn_idx as i32,
                        ctx: self.ctx_cap as i32,
                        n_head: nh as i32,
                        n_kv: nkv as i32,
                        hd: hd as i32,
                        n_rot: self.full_cfg.rope_dims as i32,
                        top_blk: i32::MAX, // dense full causal attention!
                        split_k_and_flags: (Q35_SPLIT_K as i32) | if self.kv_q8 { 0x10000 } else { 0 },
                        eps,
                        rope_base: self.full_cfg.rope_base,
                        kq_scale: (hd as f32).sqrt().recip(),
                        kv_slot_stride,
                        row_slot: row_slot_ptr,
                        row_pos: row_pos_ptr,
                        ..Default::default()
                    };
                    let gqa_rep = nh / nkv;
                    unsafe {
                        self.kernels.launch("q4_qsa_prep", &pdl_cfg([(nh + nkv) as u32, m as u32, 1], [256, 1, 1], &self.stream, use_pdl), &mut qa)?;
                        // Tree verify uses GQA-shared `q4_qsa_decode_gqa_part_v3` (6x-8x less KV BW) when `gqa_rep <= 8`.
                        if let Some((n_segs, max_seg_len)) = seg {
                            self.kernels.launch(
                                "q4_qsa_prefill_tc",
                                &LaunchConfig::new(
                                    [(max_seg_len as u32).div_ceil(32), nh as u32, n_segs as u32],
                                    [128, 1, 1],
                                    &self.stream,
                                ),
                                &mut qa,
                            )?;
                        } else if tree_mode {
                            let sk = Q35_SPLIT_K;
                            qa.split_k_and_flags = (sk as i32) | if self.kv_q8 { 0x10000 } else { 0 };
                            if gqa_rep <= 8 {
                                self.kernels.launch("q4_qsa_decode_gqa_part_v3", &LaunchConfig::new([nkv as u32, sk as u32, m as u32], [256, 1, 1], &self.stream), &mut qa)?;
                            } else {
                                self.kernels.launch("q4_qsa_attn_splitk_part", &LaunchConfig::new([nh as u32, sk as u32, m as u32], [256, 1, 1], &self.stream), &mut qa)?;
                            }
                            self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa)?;
                        } else if !row_wise && m > 4 {
                            self.kernels.launch("q4_qsa_prefill_tc", &LaunchConfig::new([(m as u32).div_ceil(32), nh as u32, 1], [128, 1, 1], &self.stream), &mut qa)?;
                        } else if gqa_rep <= 8 {
                            // Split-K shrinks with `m` so a row-wise wave keeps the CTA count flat.
                            let sk = if row_wise && m > 4 {
                                (128 / (nkv * m)).clamp(1, Q35_SPLIT_K)
                            } else {
                                self.attn_split_k
                            };
                            qa.split_k_and_flags = (sk as i32) | if self.kv_q8 { 0x10000 } else { 0 };
                            if arena == Q35Arena::C1 && env_flag("LUNATIC_Q35_QSA_OLD") {
                                self.kernels.launch("q4_qsa_decode_gqa_part", &pdl_cfg([nkv as u32, sk as u32, m as u32], [256, 1, 1], &self.stream, true), &mut qa)?;
                            } else {
                                self.kernels.launch("q4_qsa_decode_gqa_part_v3", &LaunchConfig::new([nkv as u32, sk as u32, m as u32], [256, 1, 1], &self.stream), &mut qa)?;
                            }
                            self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &pdl_cfg([nh as u32, m as u32, 1], [256, 1, 1], &self.stream, use_pdl), &mut qa)?;
                        } else {
                            self.kernels.launch("q4_qsa_attn_splitk_part", &pdl_cfg([nh as u32, Q35_SPLIT_K as u32, m as u32], [256, 1, 1], &self.stream, use_pdl), &mut qa)?;
                            self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &pdl_cfg([nh as u32, m as u32, 1], [256, 1, 1], &self.stream, use_pdl), &mut qa)?;
                        }
                    }
                    if overlap_dma {
                        let ep = self.tp_ep.as_ref().unwrap();
                        let m0 = m / 2;
                        let m1 = m - m0;
                        let k_dim = w_o.cols;
                        self.launch_linear_trunk(w_o, self.scratch.d_attn_bf16.ptr(), self.scratch.d_attn_q8.ptr(), self.scratch.d_attn_ds.ptr(), self.scratch.d_sub_out.ptr(), m0, partial_mode)?;
                        self.ev_comm_go.record(&self.stream)?;
                        self.ev_comm_go.wait_on(&self.stream_comm)?;
                        ep.launch_allreduce_bf16(&self.kernels, &self.stream_comm, (4 * il) as i32, self.scratch.d_sub_out.ptr(), 0, 0, self.scratch.d_sub_out.ptr(), 0, 0, 0, m0, e, eps)?;
                        let out1 = self.scratch.d_sub_out.ptr() + (m0 * e * 2) as u64;
                        self.launch_linear_trunk(
                            w_o,
                            self.scratch.d_attn_bf16.ptr() + (m0 * k_dim * 2) as u64,
                            self.scratch.d_attn_q8.ptr() + (m0 * k_dim) as u64,
                            self.scratch.d_attn_ds.ptr() + (m0 * (k_dim / 16) * 8) as u64,
                            out1,
                            m1,
                            partial_mode,
                        )?;
                        self.ev_comm_go2.record(&self.stream)?;
                        self.ev_comm_go2.wait_on(&self.stream_comm)?;
                        ep.launch_allreduce_bf16(&self.kernels, &self.stream_comm, (4 * il + 1) as i32, out1, 0, 0, out1, 0, 0, 0, m1, e, eps)?;
                        self.ev_comm_done.record(&self.stream_comm)?;
                        self.ev_comm_done.wait_on(&self.stream)?;
                        attn_ar_done = true;
                    } else {
                        self.launch_linear_trunk(w_o, self.scratch.d_attn_bf16.ptr(), self.scratch.d_attn_q8.ptr(), self.scratch.d_attn_ds.ptr(), self.scratch.d_sub_out.ptr(), m, partial_mode)?;
                    }
                }
            }

            // Attention AllReduce #1 + residual add + post_attention_norm
            if attn_ar_done {
                self.launch_res_add_norm_only(lw.post_norm.ptr(), m, e, eps)?;
            } else {
                self.launch_allreduce_add_norm((4 * il) as i32, lw.post_norm.ptr(), m, e, eps)?;
            }

            let next_norm_ptr = if il + 1 < n_layer {
                self.weights.layers[il + 1].attn_norm.ptr()
            } else if head != Head::Skip || seg.is_some() {
                self.weights.out_norm.ptr()
            } else {
                0
            };

            let (down_out, down_mode) = if lw.routed.is_some() {
                (self.scratch.d_qkv.ptr(), 1)
            } else {
                (self.scratch.d_sub_out.ptr(), partial_mode)
            };
            let run_ffn_slice = |row0: usize, m_sl: usize| -> Result<()> {
                let x_bf = self.scratch.d_xn_bf16.ptr() + (row0 * e * 2) as u64;
                let x_q8 = self.scratch.d_xn_q8.ptr() + (row0 * e) as u64;
                let x_ds = self.scratch.d_xn_ds.ptr() + (row0 * (e / 16) * 8) as u64;
                let sub_out = down_out + (row0 * e * 2) as u64;
                let use_ffn_w4a4 = seg.is_none()
                    && m_sl >= 128
                    && self.kernels.sm.has_nvfp4_hw()
                    && !env_flag("LUNATIC_NO_Q35_W4A4");
                let fused_gu = match &lw.w_gu {
                    DevQ35Gu::Fused(w) => {
                        self.launch_linear_trunk_ex(w, x_bf, x_q8, x_ds, self.scratch.d_ffn_gate.ptr(), m_sl, 1, use_ffn_w4a4)?;
                        true
                    }
                    DevQ35Gu::Split { w_gate, w_up } => {
                        self.launch_linear_trunk_ex(w_gate, x_bf, x_q8, x_ds, self.scratch.d_ffn_gate.ptr(), m_sl, 1, use_ffn_w4a4)?;
                        self.launch_linear_trunk_ex(w_up, x_bf, x_q8, x_ds, self.scratch.d_ffn_up.ptr(), m_sl, 1, use_ffn_w4a4)?;
                        false
                    }
                };
                let mut sw = FlintMoeArgs {
                    gate_in: self.scratch.d_ffn_gate.ptr(),
                    up_in: self.scratch.d_ffn_up.ptr(),
                    sw_bf16: self.scratch.d_ffn_bf16.ptr(),
                    sw_q8: self.scratch.d_ffn_q8.ptr(),
                    sw_ds: self.scratch.d_ffn_ds.ptr(),
                    m: m_sl as i32,
                    dim: lff as i32,
                    gating_and_flags: if fused_gu { 0x400 } else { 0 },
                    ..Default::default()
                };
                let sw_gx = if m_sl > 1 { (lff as u32).div_ceil(1024).max(1) } else { (lff as u32).div_ceil(256) };
                unsafe {
                    self.kernels.launch("fl_swiglu_q8", &pdl_cfg([sw_gx, m_sl as u32, 1], [256, 1, 1], &self.stream, m_sl <= 4), &mut sw)?;
                }
                self.launch_linear_trunk_ex(&lw.w_down, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), sub_out, m_sl, down_mode, use_ffn_w4a4)
            };

            if let Some(routed) = &lw.routed {
                let cfg = self.local_cfg.routed.as_ref().unwrap();
                let scratch = self.scratch.routed.as_ref().unwrap();
                let x = [self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr()];
                routed.router.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], scratch.router.ptr(), m, 1, 0.0, 0)?;
                run_ffn_slice(0, m)?;
                let mut ma = FlintMoeArgs {
                    sh_down: down_out,
                    sh_gate_w: routed.shared_gate.ptr(),
                    sh_input: x[0],
                    h_or_bf16: if is_tp { self.scratch.d_sub_out.ptr() } else { self.scratch.d_h.ptr() },
                    next_norm_w: if is_tp { 0 } else { next_norm_ptr },
                    next_bf16: x[0],
                    next_q8: x[1],
                    next_ds: x[2],
                    m: m as i32,
                    dim: e as i32,
                    n_experts: cfg.experts as i32,
                    top_k: cfg.top_k as i32,
                    gating_and_flags: 1 | 0x100 | if is_tp { 0x200 } else { 0 },
                    route_scale: cfg.scale,
                    eps,
                    ..Default::default()
                };
                match &routed.experts {
                    DevQ35MoeExperts::Resident(experts) => {
                        scratch.launch_routed(&self.kernels, &self.stream, experts, &mut ma, x)?;
                    }
                    DevQ35MoeExperts::Streamed {
                        layer_idx,
                        w13_exp_scale,
                        w2_exp_scale,
                    } => {
                        let mut ms = self
                            .moe_stream
                            .as_ref()
                            .context("missing CudaMoeStreamer for streamed Qwen35 layer")?
                            .lock()
                            .map_err(|_| anyhow::anyhow!("CudaMoeStreamer lock poisoned"))?;
                        scratch.launch_routed_streamed(
                            &self.kernels,
                            &self.stream,
                            &mut ms,
                            *layer_idx,
                            w13_exp_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                            w2_exp_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                            &mut ma,
                            x,
                        )?;
                    }
                }
                unsafe {
                    self.kernels.launch("fl_moe_shexp_combine", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut ma)?;
                }
                if is_tp {
                    self.launch_allreduce_add_norm((4 * il + 2) as i32, next_norm_ptr, m, e, eps)?;
                }
            } else if overlap_dma {
                let ep = self.tp_ep.as_ref().unwrap();
                let m0 = m / 2;
                let m1 = m - m0;
                run_ffn_slice(0, m0)?;
                self.ev_comm_go.record(&self.stream)?;
                self.ev_comm_go.wait_on(&self.stream_comm)?;
                ep.launch_allreduce_bf16(&self.kernels, &self.stream_comm, (4 * il + 2) as i32, self.scratch.d_sub_out.ptr(), 0, 0, self.scratch.d_sub_out.ptr(), 0, 0, 0, m0, e, eps)?;
                run_ffn_slice(m0, m1)?;
                self.ev_comm_go2.record(&self.stream)?;
                self.ev_comm_go2.wait_on(&self.stream_comm)?;
                let out1 = self.scratch.d_sub_out.ptr() + (m0 * e * 2) as u64;
                ep.launch_allreduce_bf16(&self.kernels, &self.stream_comm, (4 * il + 3) as i32, out1, 0, 0, out1, 0, 0, 0, m1, e, eps)?;
                self.ev_comm_done.record(&self.stream_comm)?;
                self.ev_comm_done.wait_on(&self.stream)?;
                self.launch_res_add_norm_only(next_norm_ptr, m, e, eps)?;
            } else {
                run_ffn_slice(0, m)?;
                self.launch_allreduce_add_norm((4 * il + 2) as i32, next_norm_ptr, m, e, eps)?;
            }
        }

        if save_last_h {
            let n_save = m.min(4);
            let src = self.scratch.d_h.ptr() + ((m - n_save) * e * 4) as u64;
            copy_dtod_async(self.scratch.d_mtp_last_h.ptr(), src, n_save * e * 4, &self.stream)?;
        }

        // 3. Final output head
        if head != Head::Skip {
            let head_m = match head {
                Head::VerifyAll | Head::AllLogits | Head::AllArgmax => m,
                _ => 1,
            };
            let row0 = m - head_m;
            let bf_ptr = self.scratch.d_xn_bf16.ptr() + (row0 * e * 2) as u64;
            let q8_ptr = self.scratch.d_xn_q8.ptr() + (row0 * e) as u64;
            let ds_ptr = self.scratch.d_xn_ds.ptr() + (row0 * (e / 16) * 8) as u64;
            // The DFlash buffers hold only `max_b = block_size.max(16)` rows, so a batched wave always
            // writes through `scratch` (and never through the draft state).
            let use_df_buf = !batched && self.dflash.is_some() && (head_m > 4 || matches!(head, Head::AllLogits));
            let screened = !matches!(head, Head::LastLogits | Head::AllLogits)
                && (self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p())
                && (head_m <= 16 || row_wise);
            if screened {
                let (logits_ptr, am_vals_ptr, am_idxs_ptr, argmax_ptr) = if use_df_buf {
                    let df = self.dflash.as_ref().unwrap();
                    (df.d_logits.ptr(), df.d_am_vals.ptr(), df.d_am_idxs.ptr(), df.d_argmax.ptr())
                } else {
                    (
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        self.scratch.d_argmax.ptr(),
                    )
                };
                if let Some(ep) = &self.tp_ep {
                    let mut done = 0usize;
                    let mut slab = 0usize;
                    while done < head_m {
                        let cm = (head_m - done).min(16);
                        let q8 = q8_ptr + (done * e) as u64;
                        let ds = ds_ptr + (done * (e / 16) * 8) as u64;
                        let upper = logits_ptr + (done * self.weights.local_vocab * 4) as u64;
                        let vals = am_vals_ptr + (done * 64 * 4) as u64;
                        let idxs = am_idxs_ptr + (done * 64 * 4) as u64;
                        let argmax = argmax_ptr + (done * 4) as u64;
                        let xabs = self.scratch.d_q6kp_xabs.ptr();
                        let meta = self.scratch.d_q6kp_meta.ptr();
                        if self.weights.w_output.is_q6kp() {
                            self.weights.w_output.launch_q6kp_screened_argmax(
                                &self.kernels,
                                &self.stream,
                                q8,
                                ds,
                                xabs,
                                upper,
                                meta,
                                vals,
                                idxs,
                                cm,
                                0,
                            )?;
                        } else {
                            self.weights.w_output.launch_q8p_screened_argmax(
                                &self.kernels,
                                &self.stream,
                                q8,
                                ds,
                                xabs,
                                upper,
                                meta,
                                vals,
                                idxs,
                                cm,
                                0,
                            )?;
                        }
                        ep.launch_vocab_argmax_ex(
                            &self.kernels,
                            &self.stream,
                            (4 * n_layer + slab) as i32,
                            vals,
                            idxs,
                            argmax,
                            cm,
                            1,
                            self.weights.vocab_offset,
                            self.full_cfg.vocab_size as usize,
                            0.0,
                            2,
                        )?;
                        done += cm;
                        slab += 1;
                    }
                } else {
                    // The screen kernels take `1 <= m <= 16` rows: chunk wider waves. `d_q6kp_xabs` /
                    // `d_q6kp_meta` are per-chunk scratch (row-indexed from 0 each launch); the logits
                    // upper bounds and the argmax output keep the wave's row offset.
                    let mut done = 0usize;
                    while done < head_m {
                        let cm = (head_m - done).min(16);
                        let q8 = q8_ptr + (done * e) as u64;
                        let ds = ds_ptr + (done * (e / 16) * 8) as u64;
                        let upper = logits_ptr + (done * self.weights.local_vocab * 4) as u64;
                        let argmax = argmax_ptr + (done * 4) as u64;
                        let xabs = self.scratch.d_q6kp_xabs.ptr();
                        let meta = self.scratch.d_q6kp_meta.ptr();
                        if self.weights.w_output.is_q6kp() {
                            self.weights.w_output.launch_q6kp_screened_argmax(
                                &self.kernels,
                                &self.stream,
                                q8,
                                ds,
                                xabs,
                                upper,
                                meta,
                                0,
                                argmax,
                                cm,
                                0,
                            )?;
                        } else {
                            self.weights.w_output.launch_q8p_screened_argmax(
                                &self.kernels,
                                &self.stream,
                                q8,
                                ds,
                                xabs,
                                upper,
                                meta,
                                0,
                                argmax,
                                cm,
                                0,
                            )?;
                        }
                        done += cm;
                    }
                }
            } else {
                let (logits_ptr, am_vals_ptr, am_idxs_ptr, argmax_ptr) = if use_df_buf {
                    let df = self.dflash.as_ref().unwrap();
                    (df.d_logits.ptr(), df.d_am_vals.ptr(), df.d_am_idxs.ptr(), df.d_argmax.ptr())
                } else {
                    (
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        self.scratch.d_argmax.ptr(),
                    )
                };
                let head_w = if self.tp_ep.is_none()
                    && matches!(head, Head::LastLogits | Head::AllLogits)
                    && self.weights.w_output.is_q6kp()
                {
                    self.dflash.as_ref().and_then(|d| d.dflash_w_out.as_ref()).unwrap_or(&self.weights.w_output)
                } else {
                    &self.weights.w_output
                };
                if matches!(head, Head::LastLogits | Head::AllLogits) {
                    // A repacked `Q6KP` head only decodes `m <= 4` rows, so chunk a wider logits wave on the
                    // matrix actually launched (an unpacked `dflash_w_out` has no `m <= 4` limit).
                    if head_w.is_q6kp() && head_m > 4 {
                        let mut done = 0usize;
                        while done < head_m {
                            let cm = (head_m - done).min(4);
                            head_w.launch_prequant(
                                &self.kernels,
                                &self.stream,
                                bf_ptr + (done * e * 2) as u64,
                                q8_ptr + (done * e) as u64,
                                ds_ptr + (done * (e / 16) * 8) as u64,
                                logits_ptr + (done * self.weights.local_vocab * 4) as u64,
                                cm,
                                1,
                                0.0,
                                0,
                            )?;
                            done += cm;
                        }
                    } else {
                        head_w.launch_prequant(
                            &self.kernels,
                            &self.stream,
                            bf_ptr,
                            q8_ptr,
                            ds_ptr,
                            logits_ptr,
                            head_m,
                            1,
                            0.0,
                            0,
                        )?;
                    }
                    return Ok(());
                }
                head_w.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    bf_ptr,
                    q8_ptr,
                    ds_ptr,
                    logits_ptr,
                    head_m,
                    1,
                    0.0,
                    0,
                )?;
                if let Some(ep) = &self.tp_ep {
                    let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                    let mut aa = Q4ArgmaxArgs {
                        logits: logits_ptr,
                        part_vals: am_vals_ptr,
                        part_idxs: am_idxs_ptr,
                        out_toks: argmax_ptr,
                        m: head_m as i32,
                        vocab: self.weights.local_vocab as i32,
                        num_parts,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch("q4_argmax_stage1", &pdl_cfg([num_parts as u32, head_m as u32, 1], [256, 1, 1], &self.stream, head_m <= 4), &mut aa)?;
                    }
                    let mut done = 0usize;
                    let mut slab = 0usize;
                    while done < head_m {
                        let cm = (head_m - done).min(16);
                        ep.launch_vocab_argmax_ex(
                            &self.kernels,
                            &self.stream,
                            (4 * n_layer + slab) as i32,
                            am_vals_ptr + (done * num_parts as usize * 4) as u64,
                            am_idxs_ptr + (done * num_parts as usize * 4) as u64,
                            argmax_ptr + (done * 4) as u64,
                            cm,
                            num_parts as usize,
                            self.weights.vocab_offset,
                            self.full_cfg.vocab_size as usize,
                            0.0,
                            2,
                        )?;
                        done += cm;
                        slab += 1;
                    }
                } else {
                    let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                    let mut aa = Q4ArgmaxArgs {
                        logits: logits_ptr,
                        part_vals: am_vals_ptr,
                        part_idxs: am_idxs_ptr,
                        out_toks: argmax_ptr,
                        m: head_m as i32,
                        vocab: self.weights.local_vocab as i32,
                        num_parts,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, head_m as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
                        self.kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, head_m as u32, 1], [64, 1, 1], &self.stream), &mut aa)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn launch_res_add_norm_only(&self, norm_w: u64, m: usize, e: usize, eps: f32) -> Result<()> {
        let mut add = FlintElemArgs {
            h: self.scratch.d_h.ptr(),
            sub_in: self.scratch.d_sub_out.ptr(),
            norm_w,
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: m as i32,
            dim: e as i32,
            flags: i32::from(self.tp_ep.is_some()),
            eps,
            ..Default::default()
        };
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream, m <= 4), &mut add)
        }
    }

    fn launch_allreduce_add_norm(&self, sync_idx: i32, norm_w: u64, m: usize, e: usize, eps: f32) -> Result<()> {
        if let Some(ep) = &self.tp_ep {
            // Use the exact same fused F32 residual+RMSNorm AllReduce at `m <= 2` so TP=2 MTP (`m = 2`)
            // stays bit-identical to `m = 1` without BF16 round-trip rounding and skips 2N extra launches.
            if m <= 2 {
                return ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    sync_idx,
                    self.scratch.d_sub_out.ptr(),
                    0,
                    norm_w,
                    self.scratch.d_h.ptr(),
                    self.scratch.d_xn_bf16.ptr(),
                    self.scratch.d_xn_q8.ptr(),
                    self.scratch.d_xn_ds.ptr(),
                    m,
                    e,
                    -eps,
                );
            }
            ep.launch_allreduce_bf16(&self.kernels, &self.stream, sync_idx, self.scratch.d_sub_out.ptr(), 0, 0, self.scratch.d_sub_out.ptr(), 0, 0, 0, m, e, eps)?;
        }
        self.launch_res_add_norm_only(norm_w, m, e, eps)
    }

    /// Execute one native `blk.64` (`nextn`) MTP step for `(tok, h_src_ptr, pos)`.
    /// Updates `d_mtp_h` with `shared_head_norm(post_ffn)` and returns drafted token when `compute_head == true`.
    fn run_mtp_step(&mut self, tok: u32, h_src_ptr: u64, pos: usize, compute_head: bool) -> Result<u32> {
        let Some(mtp) = &self.weights.mtp else {
            bail!("MTP weights not loaded");
        };
        let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV cache not allocated")?;
        self.ctx.bind()?;
        self.scratch.d_mtp_tok.write_async(0, bytemuck::bytes_of(&tok), &self.stream)?;
        let fr = [pos as u32, 0u32, 1u32, 0u32];
        self.scratch.d_mtp_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;

        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        let e = self.full_cfg.n_embd as usize;
        let nh = self.local_cfg.head_count as usize;
        let nkv = self.local_cfg.head_count_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let lff = self.local_cfg.n_ff as usize;
        let eps = self.full_cfg.rms_eps;
        let is_tp = self.tp_ep.is_some();
        let partial_mode = if is_tp { 0 } else { 1 };

        // 1. RMSNorm(embed[tok], enorm) || RMSNorm(h_src, hnorm) -> d_mtp_cat_{bf16,q8,ds}
        let tok_emb_ptr = self.weights.embed_w.ptr() + (tok as u64) * (e as u64) * 2;
        let mut prep = Q4HcArgs {
            sub_in: tok_emb_ptr,
            res_hc: h_src_ptr,
            norm_w: mtp.enorm_hnorm.ptr(),
            out_bf16: self.scratch.d_mtp_cat_bf16.ptr(),
            out_q8: self.scratch.d_mtp_cat_q8.ptr(),
            out_ds: self.scratch.d_mtp_cat_ds.ptr(),
            m: 1,
            n_embd: e as i32,
            hc: 1,
            flags: 1, // sub_in is bf16_t*
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_mtp_prep_q8", &pdl_cfg([1, 1, 1], [256, 1, 1], &self.stream, true), &mut prep)?;
        }

        // 2. eh_proj -> d_mtp_h + attn_norm -> d_xn
        mtp.w_eh_proj.launch_prequant(&self.kernels, &self.stream, self.scratch.d_mtp_cat_bf16.ptr(), self.scratch.d_mtp_cat_q8.ptr(), self.scratch.d_mtp_cat_ds.ptr(), self.scratch.d_mtp_h.ptr(), 1, 1, 0.0, 0)?;
        let mut an = FlintElemArgs {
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
            self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([1, 1, 1], [256, 1, 1], &self.stream, true), &mut an)?;
        }

        // 3. MTP Full Gated Attention (`layer = 0` in `d_mtp_kv_cache`)
        mtp.w_q.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q_gate.ptr(), 1, 1, 0.0, 0)?;
        mtp.w_k.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), 1, 1, 0.0, 0)?;
        mtp.w_v.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v.ptr(), 1, 1, 0.0, 0)?;
        let mut qa = Q4QsaArgs {
            q_gate: self.scratch.d_q_gate.ptr(),
            k_in: self.scratch.d_k.ptr(),
            v_in: self.scratch.d_v.ptr(),
            qk_norms: mtp.qk_norms.ptr(),
            q_out: self.scratch.d_q.ptr(),
            gate_out: self.scratch.d_gate.ptr(),
            kv_cache: mtp_kv.ptr(),
            part_o: self.scratch.d_part_o.ptr(),
            part_ml: self.scratch.d_part_ml.ptr(),
            out_bf16: self.scratch.d_attn_bf16.ptr(),
            out_q8: self.scratch.d_attn_q8.ptr(),
            out_ds: self.scratch.d_attn_ds.ptr(),
            frame: self.scratch.d_mtp_frame.ptr(),
            m: 1,
            layer: 0,
            ctx: self.ctx_cap as i32,
            n_head: nh as i32,
            n_kv: nkv as i32,
            hd: hd as i32,
            n_rot: self.full_cfg.rope_dims as i32,
            top_blk: i32::MAX,
            split_k_and_flags: (Q35_SPLIT_K as i32) | if self.kv_q8 { 0x10000 } else { 0 },
            eps,
            rope_base: self.full_cfg.rope_base,
            kq_scale: (hd as f32).sqrt().recip(),
            ..Default::default()
        };
        let gqa_rep = nh / nkv;
        unsafe {
            self.kernels.launch("q4_qsa_prep", &pdl_cfg([(nh + nkv) as u32, 1, 1], [256, 1, 1], &self.stream, true), &mut qa)?;
            if gqa_rep <= 8 {
                let sk = self.attn_split_k;
                qa.split_k_and_flags = (sk as i32) | if self.kv_q8 { 0x10000 } else { 0 };
                if env_flag("LUNATIC_Q35_QSA_OLD") {
                    self.kernels.launch("q4_qsa_decode_gqa_part", &pdl_cfg([nkv as u32, sk as u32, 1], [256, 1, 1], &self.stream, true), &mut qa)?;
                } else {
                    self.kernels.launch("q4_qsa_decode_gqa_part_v3", &LaunchConfig::new([nkv as u32, sk as u32, 1], [256, 1, 1], &self.stream), &mut qa)?;
                }
            } else {
                self.kernels.launch("q4_qsa_attn_splitk_part", &pdl_cfg([nh as u32, Q35_SPLIT_K as u32, 1], [256, 1, 1], &self.stream, true), &mut qa)?;
            }
            self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &pdl_cfg([nh as u32, 1, 1], [256, 1, 1], &self.stream, true), &mut qa)?;
        }
        mtp.w_o.launch_prequant(&self.kernels, &self.stream, self.scratch.d_attn_bf16.ptr(), self.scratch.d_attn_q8.ptr(), self.scratch.d_attn_ds.ptr(), self.scratch.d_sub_out.ptr(), 1, partial_mode, 0.0, 0)?;

        // Residual + post_attention_norm on d_mtp_h
        if let Some(ep) = &self.tp_ep {
            ep.launch_allreduce_bf16(&self.kernels, &self.stream, 0, self.scratch.d_sub_out.ptr(), 0, mtp.post_norm.ptr(), self.scratch.d_mtp_h.ptr(), self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), 1, e, -eps)?;
        } else {
            let mut add = FlintElemArgs {
                h: self.scratch.d_mtp_h.ptr(),
                sub_in: self.scratch.d_sub_out.ptr(),
                norm_w: mtp.post_norm.ptr(),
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
                self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([1, 1, 1], [256, 1, 1], &self.stream, true), &mut add)?;
            }
        }

        // 4. MTP SwiGLU / routed-MoE FFN + shared_head_norm
        if let Some(routed) = &mtp.routed {
            let cfg = self.local_cfg.routed.as_ref().unwrap();
            let scratch = self.scratch.routed.as_ref().unwrap();
            let x = [self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr()];
            routed.router.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], scratch.router.ptr(), 1, 1, 0.0, 0)?;
            let fused_gu = match &mtp.w_gu {
                DevQ35Gu::Fused(w) => {
                    w.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_ffn_gate.ptr(), 1, 1, 0.0, 0)?;
                    true
                }
                DevQ35Gu::Split { w_gate, w_up } => {
                    w_gate.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_ffn_gate.ptr(), 1, 1, 0.0, 0)?;
                    w_up.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_ffn_up.ptr(), 1, 1, 0.0, 0)?;
                    false
                }
            };
            let mut sw = FlintMoeArgs {
                gate_in: self.scratch.d_ffn_gate.ptr(),
                up_in: self.scratch.d_ffn_up.ptr(),
                sw_bf16: self.scratch.d_ffn_bf16.ptr(),
                sw_q8: self.scratch.d_ffn_q8.ptr(),
                sw_ds: self.scratch.d_ffn_ds.ptr(),
                m: 1,
                dim: lff as i32,
                gating_and_flags: if fused_gu { 0x400 } else { 0 },
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_swiglu_q8", &pdl_cfg([(lff as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream, true), &mut sw)?;
            }
            mtp.w_down.launch_prequant(&self.kernels, &self.stream, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_qkv.ptr(), 1, 1, 0.0, 0)?;
            let next_norm_ptr = if is_tp { 0 } else { mtp.shared_head_norm.ptr() };
            let mut ma = FlintMoeArgs {
                sh_down: self.scratch.d_qkv.ptr(),
                sh_gate_w: routed.shared_gate.ptr(),
                sh_input: x[0],
                h_or_bf16: if is_tp { self.scratch.d_sub_out.ptr() } else { self.scratch.d_mtp_h.ptr() },
                next_norm_w: next_norm_ptr,
                next_bf16: x[0],
                next_q8: x[1],
                next_ds: x[2],
                m: 1,
                dim: e as i32,
                n_experts: cfg.experts as i32,
                top_k: cfg.top_k as i32,
                gating_and_flags: 1 | 0x100 | if is_tp { 0x200 } else { 0 },
                route_scale: cfg.scale,
                eps,
                ..Default::default()
            };
            match &routed.experts {
                DevQ35MoeExperts::Resident(experts) => {
                    scratch.launch_routed(&self.kernels, &self.stream, experts, &mut ma, x)?;
                }
                DevQ35MoeExperts::Streamed { .. } => {
                    bail!("MTP routed layer must be resident");
                }
            }
            unsafe {
                self.kernels.launch("fl_moe_shexp_combine", &pdl_cfg([1, 1, 1], [256, 1, 1], &self.stream, true), &mut ma)?;
            }
            if let Some(ep) = &self.tp_ep {
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    1,
                    self.scratch.d_sub_out.ptr(),
                    0,
                    mtp.shared_head_norm.ptr(),
                    self.scratch.d_mtp_h.ptr(),
                    self.scratch.d_xn_bf16.ptr(),
                    self.scratch.d_xn_q8.ptr(),
                    self.scratch.d_xn_ds.ptr(),
                    1,
                    e,
                    -eps,
                )?;
            }
        } else {
            let fused_gu = match &mtp.w_gu {
                DevQ35Gu::Fused(w) => {
                    w.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), 1, 1, 0.0, 0)?;
                    true
                }
                DevQ35Gu::Split { w_gate, w_up } => {
                    w_gate.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), 1, 1, 0.0, 0)?;
                    w_up.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_up.ptr(), 1, 1, 0.0, 0)?;
                    false
                }
            };
            let mut sw = FlintMoeArgs {
                gate_in: self.scratch.d_ffn_gate.ptr(),
                up_in: self.scratch.d_ffn_up.ptr(),
                sw_bf16: self.scratch.d_ffn_bf16.ptr(),
                sw_q8: self.scratch.d_ffn_q8.ptr(),
                sw_ds: self.scratch.d_ffn_ds.ptr(),
                m: 1,
                dim: lff as i32,
                gating_and_flags: if fused_gu { 0x400 } else { 0 },
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_swiglu_q8", &pdl_cfg([(lff as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream, true), &mut sw)?;
            }
            mtp.w_down.launch_prequant(&self.kernels, &self.stream, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_sub_out.ptr(), 1, partial_mode, 0.0, 0)?;

            if let Some(ep) = &self.tp_ep {
                ep.launch_allreduce_bf16(&self.kernels, &self.stream, 1, self.scratch.d_sub_out.ptr(), 0, mtp.shared_head_norm.ptr(), self.scratch.d_mtp_h.ptr(), self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), 1, e, -eps)?;
            } else {
                let mut add = FlintElemArgs {
                    h: self.scratch.d_mtp_h.ptr(),
                    sub_in: self.scratch.d_sub_out.ptr(),
                    norm_w: mtp.shared_head_norm.ptr(),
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
                    self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([1, 1, 1], [256, 1, 1], &self.stream, true), &mut add)?;
                }
            }
        }
        self.mtp_kv_len = pos + 1;
        record_q35_mtp_kv_step(&mut self.gpu_mtp_kv_tokens, &self.tok_hist, pos, tok);
        if !compute_head {
            self.stream.synchronize()?;
            return Ok(0);
        }

        // 5. Shared LM head + argmax
        if self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p() {
            let q8 = self.scratch.d_xn_q8.ptr();
            let ds = self.scratch.d_xn_ds.ptr();
            let q6kp = self.weights.w_output.is_q6kp();
            if let Some(ep) = &self.tp_ep {
                if q6kp {
                    self.weights.w_output.launch_q6kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        q8,
                        ds,
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        1,
                        0,
                    )?;
                } else {
                    self.weights.w_output.launch_q8p_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        q8,
                        ds,
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        1,
                        0,
                    )?;
                }
                ep.launch_vocab_argmax_ex(
                    &self.kernels,
                    &self.stream,
                    2,
                    self.scratch.d_am_vals.ptr(),
                    self.scratch.d_am_idxs.ptr(),
                    self.scratch.d_argmax.ptr(),
                    1,
                    1,
                    self.weights.vocab_offset,
                    self.full_cfg.vocab_size as usize,
                    0.0,
                    2,
                )?;
            } else if q6kp {
                self.weights.w_output.launch_q6kp_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    q8,
                    ds,
                    self.scratch.d_q6kp_xabs.ptr(),
                    self.scratch.d_logits.ptr(),
                    self.scratch.d_q6kp_meta.ptr(),
                    0,
                    self.scratch.d_argmax.ptr(),
                    1,
                    0,
                )?;
            } else {
                self.weights.w_output.launch_q8p_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    q8,
                    ds,
                    self.scratch.d_q6kp_xabs.ptr(),
                    self.scratch.d_logits.ptr(),
                    self.scratch.d_q6kp_meta.ptr(),
                    0,
                    self.scratch.d_argmax.ptr(),
                    1,
                    0,
                )?;
            }
        } else {
            self.weights.w_output.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_logits.ptr(), 1, 1, 0.0, 0)?;
            if let Some(ep) = &self.tp_ep {
                let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                let mut aa = Q4ArgmaxArgs {
                    logits: self.scratch.d_logits.ptr(),
                    part_vals: self.scratch.d_am_vals.ptr(),
                    part_idxs: self.scratch.d_am_idxs.ptr(),
                    out_toks: self.scratch.d_argmax.ptr(),
                    m: 1,
                    vocab: self.weights.local_vocab as i32,
                    num_parts,
                    _pad: 0,
                };
                unsafe {
                    self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, 1, 1], [256, 1, 1], &self.stream), &mut aa)?;
                }
                ep.launch_vocab_argmax_ex(&self.kernels, &self.stream, 2, self.scratch.d_am_vals.ptr(), self.scratch.d_am_idxs.ptr(), self.scratch.d_argmax.ptr(), 1, num_parts as usize, self.weights.vocab_offset, self.full_cfg.vocab_size as usize, 0.0, 2)?;
            } else {
                let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                let mut aa = Q4ArgmaxArgs {
                    logits: self.scratch.d_logits.ptr(),
                    part_vals: self.scratch.d_am_vals.ptr(),
                    part_idxs: self.scratch.d_am_idxs.ptr(),
                    out_toks: self.scratch.d_argmax.ptr(),
                    m: 1,
                    vocab: self.weights.local_vocab as i32,
                    num_parts,
                    _pad: 0,
                };
                unsafe {
                    self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, 1, 1], [256, 1, 1], &self.stream), &mut aa)?;
                    self.kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, 1, 1], [64, 1, 1], &self.stream), &mut aa)?;
                }
            }
        }
        self.stream.synchronize()?;
        let mut out_tok = 0u32;
        self.scratch.d_argmax.read(0, bytemuck::bytes_of_mut(&mut out_tok))?;
        Ok(out_tok)
    }

    /// Batched MTP KV priming: runs the `blk.N.nextn` block over a whole prefill chunk in ONE pass
    /// (one TP coupling per AllReduce instead of one per token), writing MTP KV slots `pos0..pos0+m`.
    /// `toks_next[j]` is the token that follows `h[j]` (the `d_h` rows written by the trunk chunk that
    /// just finished), i.e. the pair the serial `run_mtp_step(tok_next, h[j], pos0 + j)` would have used.
    /// Bit-for-bit the same math as the serial path: every projection is an exact Q8_1_16 GEMM, the
    /// attention is causal within the chunk against the already-primed KV slots, and the fused
    /// TP=2 AllReduce+norm handles `rows = m` with per-row RMS statistics.
    fn prime_mtp_kv_batch(&mut self, toks_next: &[u32], pos0: usize) -> Result<()> {
        let m = toks_next.len();
        if m == 0 {
            return Ok(());
        }
        let Some(mtp) = self.weights.mtp.as_ref() else { bail!("MTP weights not loaded") };
        let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV cache not allocated")?.ptr();
        self.ctx.bind()?;
        let e = self.full_cfg.n_embd as usize;
        let nh = self.local_cfg.head_count as usize;
        let nkv = self.local_cfg.head_count_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let lff = self.local_cfg.n_ff as usize;
        let eps = self.full_cfg.rms_eps;
        let is_tp = self.tp_ep.is_some();
        let partial_mode = if is_tp { 0 } else { 1 };
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(toks_next), &self.stream)?;
        // `frame[0] = pos0`, `frame[1] = 0` (MTP KV has no GDN ring), `frame[2] = 1` slot, `frame[3] = 0` commit.
        let fr = [pos0 as u32, 0u32, 1u32, 0u32];
        self.scratch.d_mtp_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }

        // 1. `RMSNorm(embed[toks_next[j]], enorm) || RMSNorm(h[j], hnorm)` -> `[m, 2e]`.
        //    `flags & 2`: `h` comes from `sub_in` for `mi == 0` and from `res_hc + (mi - 1) * n` for
        //    `mi >= 1` (`hc = 1`), i.e. the Qwen4 convention where `res_hc` is the *previous* token's
        //    residual stream. Here every pair needs `h[j] = d_h[j]`, so `sub_in = d_h[0]` and
        //    `res_hc = d_h[1]` (then `mi >= 1` reads `d_h[1 + (mi - 1)] = d_h[mi]`).
        let mut prep = Q4HcArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            res_hc: self.scratch.d_h.ptr() + (e * 4) as u64,
            sub_in: self.scratch.d_h.ptr(),
            norm_w: mtp.enorm_hnorm.ptr(),
            out_bf16: self.scratch.d_mtp_cat_bf16.ptr(),
            out_q8: self.scratch.d_mtp_cat_q8.ptr(),
            out_ds: self.scratch.d_mtp_cat_ds.ptr(),
            m: m as i32,
            n_embd: e as i32,
            hc: 1,
            flags: 2, // batched MTP prep
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_mtp_prep_q8", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &self.stream), &mut prep)?;
        }

        // 2. eh_proj -> d_mtp_h[m] + attn_norm -> d_xn[m]
        mtp.w_eh_proj.launch_prequant(&self.kernels, &self.stream, self.scratch.d_mtp_cat_bf16.ptr(), self.scratch.d_mtp_cat_q8.ptr(), self.scratch.d_mtp_cat_ds.ptr(), self.scratch.d_mtp_h.ptr(), m, 1, 0.0, 0)?;
        let mut an = FlintElemArgs {
            h: self.scratch.d_mtp_h.ptr(),
            norm_w: mtp.attn_norm.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: m as i32,
            dim: e as i32,
            flags: 2,
            eps,
            ..Default::default()
        };
        let norm_tpb: u32 = if e >= 4096 { 1024 } else if e >= 1024 { 512 } else { 256 };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut an)?;
        }

        // 3. MTP Full Gated Attention over the chunk (`layer = 0` in `d_mtp_kv_cache`)
        let x = [self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr()];
        mtp.w_q.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_q_gate.ptr(), m, 1, 0.0, 0)?;
        mtp.w_k.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_k.ptr(), m, 1, 0.0, 0)?;
        mtp.w_v.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_v.ptr(), m, 1, 0.0, 0)?;
        let mut qa = Q4QsaArgs {
            q_gate: self.scratch.d_q_gate.ptr(),
            k_in: self.scratch.d_k.ptr(),
            v_in: self.scratch.d_v.ptr(),
            qk_norms: mtp.qk_norms.ptr(),
            q_out: self.scratch.d_q.ptr(),
            gate_out: self.scratch.d_gate.ptr(),
            kv_cache: mtp_kv,
            part_o: self.scratch.d_part_o.ptr(),
            part_ml: self.scratch.d_part_ml.ptr(),
            out_bf16: self.scratch.d_attn_bf16.ptr(),
            out_q8: self.scratch.d_attn_q8.ptr(),
            out_ds: self.scratch.d_attn_ds.ptr(),
            frame: self.scratch.d_mtp_frame.ptr(),
            m: m as i32,
            layer: 0,
            ctx: self.ctx_cap as i32,
            n_head: nh as i32,
            n_kv: nkv as i32,
            hd: hd as i32,
            n_rot: self.full_cfg.rope_dims as i32,
            top_blk: i32::MAX,
            split_k_and_flags: (self.attn_split_k as i32) | if self.kv_q8 { 0x10000 } else { 0 },
            eps,
            rope_base: self.full_cfg.rope_base,
            kq_scale: (hd as f32).sqrt().recip(),
            ..Default::default()
        };
        let gqa_rep = nh / nkv;
        unsafe {
            self.kernels.launch("q4_qsa_prep", &LaunchConfig::new([(nh + nkv) as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa)?;
            if m > 4 {
                self.kernels.launch("q4_qsa_prefill_tc", &LaunchConfig::new([(m as u32).div_ceil(32), nh as u32, 1], [128, 1, 1], &self.stream), &mut qa)?;
            } else if gqa_rep <= 8 {
                let sk = self.attn_split_k;
                self.kernels.launch("q4_qsa_decode_gqa_part_v3", &LaunchConfig::new([nkv as u32, sk as u32, m as u32], [256, 1, 1], &self.stream), &mut qa)?;
                self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa)?;
            } else {
                self.kernels.launch("q4_qsa_attn_splitk_part", &LaunchConfig::new([nh as u32, Q35_SPLIT_K as u32, m as u32], [256, 1, 1], &self.stream), &mut qa)?;
                self.kernels.launch("q4_qsa_attn_reduce_gate_q8", &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa)?;
            }
        }
        let o_mode = if is_tp { 0 } else { 1 };
        mtp.w_o.launch_prequant(&self.kernels, &self.stream, self.scratch.d_attn_bf16.ptr(), self.scratch.d_attn_q8.ptr(), self.scratch.d_attn_ds.ptr(), self.scratch.d_sub_out.ptr(), m, o_mode, 0.0, 0)?;

        // Residual + post_attention_norm on d_mtp_h[m]
        if let Some(ep) = &self.tp_ep {
            if m == 1 {
                ep.launch_allreduce_bf16(&self.kernels, &self.stream, 0, self.scratch.d_sub_out.ptr(), 0, mtp.post_norm.ptr(), self.scratch.d_mtp_h.ptr(), x[0], x[1], x[2], 1, e, -eps)?;
            } else {
                ep.launch_allreduce_bf16(&self.kernels, &self.stream, 0, self.scratch.d_sub_out.ptr(), 0, 0, self.scratch.d_sub_out.ptr(), 0, 0, 0, m, e, eps)?;
                self.launch_res_add_norm_only(mtp.post_norm.ptr(), m, e, eps)?;
            }
        } else {
            let mut add = FlintElemArgs {
                h: self.scratch.d_mtp_h.ptr(),
                sub_in: self.scratch.d_sub_out.ptr(),
                norm_w: mtp.post_norm.ptr(),
                out_bf16: x[0],
                out_q8: x[1],
                out_ds: x[2],
                m: m as i32,
                dim: e as i32,
                flags: 0,
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut add)?;
            }
        }

        // 4. SwiGLU FFN + shared_head_norm
        let fused_gu = match &mtp.w_gu {
            DevQ35Gu::Fused(w) => {
                w.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0)?;
                true
            }
            DevQ35Gu::Split { w_gate, w_up } => {
                w_gate.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0)?;
                w_up.launch_prequant(&self.kernels, &self.stream, x[0], x[1], x[2], self.scratch.d_ffn_up.ptr(), m, 1, 0.0, 0)?;
                false
            }
        };
        let mut sw = FlintMoeArgs {
            gate_in: self.scratch.d_ffn_gate.ptr(),
            up_in: self.scratch.d_ffn_up.ptr(),
            sw_bf16: self.scratch.d_ffn_bf16.ptr(),
            sw_q8: self.scratch.d_ffn_q8.ptr(),
            sw_ds: self.scratch.d_ffn_ds.ptr(),
            m: m as i32,
            dim: lff as i32,
            gating_and_flags: if fused_gu { 0x400 } else { 0 },
            ..Default::default()
        };
        let sw_gx = if m > 1 { (lff as u32).div_ceil(1024).max(1) } else { (lff as u32).div_ceil(256) };
        unsafe {
            self.kernels.launch("fl_swiglu_q8", &LaunchConfig::new([sw_gx, m as u32, 1], [256, 1, 1], &self.stream), &mut sw)?;
        }
        mtp.w_down.launch_prequant(&self.kernels, &self.stream, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_sub_out.ptr(), m, partial_mode, 0.0, 0)?;
        if let Some(ep) = &self.tp_ep {
            if m == 1 {
                ep.launch_allreduce_bf16(&self.kernels, &self.stream, 1, self.scratch.d_sub_out.ptr(), 0, mtp.shared_head_norm.ptr(), self.scratch.d_mtp_h.ptr(), x[0], x[1], x[2], 1, e, -eps)?;
            } else {
                ep.launch_allreduce_bf16(&self.kernels, &self.stream, 1, self.scratch.d_sub_out.ptr(), 0, 0, self.scratch.d_sub_out.ptr(), 0, 0, 0, m, e, eps)?;
                self.launch_res_add_norm_only(mtp.shared_head_norm.ptr(), m, e, eps)?;
            }
        } else {
            let mut add = FlintElemArgs {
                h: self.scratch.d_mtp_h.ptr(),
                sub_in: self.scratch.d_sub_out.ptr(),
                norm_w: mtp.shared_head_norm.ptr(),
                out_bf16: x[0],
                out_q8: x[1],
                out_ds: x[2],
                m: m as i32,
                dim: e as i32,
                flags: 0,
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream), &mut add)?;
            }
        }
        self.mtp_kv_len = pos0 + m;
        self.stream.synchronize()?;
        Ok(())
    }

    pub fn prefill(&mut self, ids: &[u32], with_mtp: bool) -> Result<u32> {
        self.prefill_with_last_head(ids, with_mtp, Head::LastArgmax)
    }

    fn prefill_with_last_head(&mut self, ids: &[u32], with_mtp: bool, last_head: Head) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty prefill prompt");
        let pos0_init = self.tok_hist.len();
        ensure!(pos0_init + ids.len() <= self.ctx_cap, "prompt exceeds ctx_cap {}", self.ctx_cap);
        self.ctx.bind()?;

        let use_mtp = with_mtp && self.has_mtp && (pos0_init == 0 || self.mtp_kv_len + 1 == pos0_init);
        // After restoring an MTP-primed prefix of length `l = pos0_init > 0`, MTP KV slots `0..l-1`
        // are intact and `d_mtp_last_h` row 0 holds `restored_h_last = h[l-1]`. Prime boundary slot
        // `l - 1` with `(ids[0], restored_h_last)` BEFORE trunk launch / `d_mtp_last_h` update.
        if q35_needs_boundary_mtp_prime(use_mtp, pos0_init, self.mtp_kv_len) {
            let _ = self.run_mtp_step(ids[0], self.scratch.d_mtp_last_h.ptr(), pos0_init - 1, false)?;
        }
        let has_df = self.has_dflash();
        let mut off = 0usize;
        while off < ids.len() {
            cancel::check_single_rank(self.tp_ep.is_some())?;
            let m = (ids.len() - off).min(self.chunk);
            let is_last = off + m == ids.len();
            let pos0 = self.tok_hist.len();
            let slice = &ids[off..off + m];
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(slice), &self.stream)?;
            self.write_frame_1d(pos0, 0)?;
            let head = if is_last { last_head } else { Head::Skip };
            // `save_last_h` would copy rows `[m-n_save..m]` into `d_mtp_last_h` rows `[0..n_save]`, putting
            // `h[pos0+m-n_save]` in row 0 where the first MTP draft reads `h[N-1]`; copy that row alone below.
            self.launch_trunk_body_ex(m, head, false, false, has_df, false, Q35Arena::C1)?;
            if is_last {
                self.last_head_row0 = m - 1;
            }
            let head_wo = &self.weights.w_output;
            if let Some(df_st) = &mut self.dflash {
                if let Some(df) = &mut df_st.dflash {
                    let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                    df.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w_out, slice)?;
                    df.commit_taps_async(&self.kernels, &self.stream, pos0, 0, m)?;
                }
            }
            self.stream.synchronize()?;
            if self.has_mtp {
                // Keep `d_mtp_last_h` row 0 = `h[pos0+m-1]` across both final and interior chunks so
                // any `save_prefix_ckpt` (and the initial MTP draft at `N-1`) snapshots the exact tail `h`.
                let e = self.full_cfg.n_embd as usize;
                let src = self.scratch.d_h.ptr() + ((m - 1) * e * 4) as u64;
                copy_dtod_async(self.scratch.d_mtp_last_h.ptr(), src, e * 4, &self.stream)?;
            }
            self.record_kv_written(pos0, slice);
            self.tok_hist.extend_from_slice(slice);

            if use_mtp {
                // MTP KV slot `pos0+j` holds the pair `(tok[pos0+j+1], h[pos0+j])`. Every non-final chunk has
                // both operands in hand (`ids[off+m]` is the next chunk's first token), so only the final
                // token of the final chunk is deferred: the first draft at `pos = tok_hist.len()-1` writes it.
                let n_pairs = if is_last { m.saturating_sub(1) } else { m };
                let mut toks_next: Vec<u32> = Vec::with_capacity(n_pairs);
                for j in 0..n_pairs {
                    toks_next.push(if j + 1 < m { slice[j + 1] } else { ids[off + m] });
                }
                // Batched priming covers dense `nextn` FFNs; routed (MoE) MTP blocks keep the serial path.
                let mtp_routed = self.weights.mtp.as_ref().is_some_and(|m| m.routed.is_some());
                if mtp_routed || env_flag("LUNATIC_Q35_MTP_SERIAL") {
                    let e = self.full_cfg.n_embd as usize;
                    for (j, &tok_next) in toks_next.iter().enumerate() {
                        let h_ptr = self.scratch.d_h.ptr() + (j * e * 4) as u64;
                        let _ = self.run_mtp_step(tok_next, h_ptr, pos0 + j, false)?;
                    }
                } else {
                    self.prime_mtp_kv_batch(&toks_next, pos0)?;
                    // Host-side shadow of `d_mtp_kv_cache` (same bookkeeping the serial loop did per
                    // token) so prefix slots can be validated as MTP-primed on restore.
                    let hist_len = self.tok_hist.len();
                    for (j, &tok_next) in toks_next.iter().enumerate() {
                        let pos = pos0 + j;
                        if pos == 0 {
                            self.gpu_mtp_kv_tokens.clear();
                            if let Some(&t0) = self.tok_hist.first() {
                                self.gpu_mtp_kv_tokens.push(t0);
                                self.gpu_mtp_kv_tokens.push(tok_next);
                            }
                        } else if self.gpu_mtp_kv_tokens.len() >= pos + 1
                            && hist_len >= pos + 1
                            && self.gpu_mtp_kv_tokens[..=pos] == self.tok_hist[..=pos]
                        {
                            self.gpu_mtp_kv_tokens.truncate(pos + 1);
                            self.gpu_mtp_kv_tokens.push(tok_next);
                        } else if self.gpu_mtp_kv_tokens.len() > pos + 1 {
                            self.gpu_mtp_kv_tokens.truncate(pos + 1);
                        }
                    }
                }
            }

            // Save the pre-tail anchor AFTER the MTP priming loop so it records `mtp_primed = true`
            // (restoring it re-primes only the boundary slot instead of replaying MTP over the prompt).
            if !is_last && ids.len() - (off + m) <= self.chunk
                && (self.full_cfg.routed.is_some() || self.prefix_slots.len() >= 3)
            {
                self.save_prefix_ckpt()?;
            }
            off += m;
        }
        let mut next_tok = 0u32;
        if last_head != Head::LastLogits {
            self.scratch.d_argmax.read(0, bytemuck::bytes_of_mut(&mut next_tok))?;
        }
        Ok(next_tok)
    }

    /// Serial slot-aware prefill of one prompt into the batched arena's `slot`; returns the last row's
    /// greedy argmax (`Head::LastLogits` leaves the logits in `scratch.d_logits` row 0 instead).
    fn prefill_batched_slot_head(&mut self, slot: usize, ids: &[u32], last_head: Head) -> Result<u32> {
        ensure!(self.n_batch_slots > 0, "batched prefill requires LUNATIC_SLOTS >= 2");
        ensure!(slot < self.n_batch_slots, "slot {slot} >= num_slots {}", self.n_batch_slots);
        ensure!(!ids.is_empty(), "empty prefill prompt");
        ensure!(ids.len() <= self.ctx_cap, "prompt {} exceeds slot ctx_cap {}", ids.len(), self.ctx_cap);
        self.ctx.bind()?;
        let conv_base = self.d_conv_batch.as_ref().expect("batched arena conv").ptr();
        let gdn_base = self.d_gdn_batch.as_ref().expect("batched arena GDN").ptr();
        let conv_off = (slot * self.conv_slot_bytes) as u64;
        let gdn_off = (slot * self.gdn_slot_bytes_batch) as u64;
        // The snapshot is the slot's arena state after its last prefill, so it is only valid when the
        // cached tokens are a proper prefix of `ids`; otherwise the slot's stale state is zeroed first.
        let reuse = self
            .batch_cache
            .get(slot)
            .filter(|c| {
                c.tokens.len() >= Q35_BATCH_PREFIX_MIN && ids.len() > c.tokens.len() && ids.starts_with(&c.tokens)
            })
            .map(|c| c.tokens.len());
        // Drop the tag before touching the arena: a failing restore or a chunk error part-way through the
        // loop leaves a mix of old and new KV that still looks like the old prompt. The success path
        // below re-assigns `tokens` once the snapshot copy has synced.
        if let Some(c) = self.batch_cache.get_mut(slot) {
            c.tokens.clear();
        }
        let mut off = match reuse {
            Some(pos0) => {
                let c = &self.batch_cache[slot];
                copy_dtod_async(conv_base + conv_off, c.conv_copy.ptr(), self.conv_slot_bytes, &self.stream)?;
                copy_dtod_async(gdn_base + gdn_off, c.gdn_copy.ptr(), self.gdn_slot_bytes_batch, &self.stream)?;
                pos0
            }
            None => {
                memset_zero_async(conv_base + conv_off, self.conv_slot_bytes, &self.stream)?;
                memset_zero_async(gdn_base + gdn_off, self.gdn_slot_bytes_batch, &self.stream)?;
                0
            }
        };
        self.last_batch_prefix_hit = off;
        while off < ids.len() {
            cancel::check_single_rank(false)?;
            let m = (ids.len() - off).min(self.chunk);
            let is_last = off + m == ids.len();
            let slice = &ids[off..off + m];
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(slice), &self.stream)?;
            self.write_frame_slot(off, slot, 0)?;
            let head = if is_last { last_head } else { Head::Skip };
            // No `tok_hist`, `gpu_kv_tokens`, prefix anchor, MTP or DFlash bookkeeping: the batched arena is
            // invisible to the c=1 prefix cache and draft state.
            self.launch_trunk_body_ex(m, head, false, false, false, false, Q35Arena::Batch)?;
            self.stream.synchronize()?;
            off += m;
        }
        if let Some(c) = self.batch_cache.get_mut(slot) {
            // Save the post-prefill state so a later turn whose prompt extends `ids` reuses it. A prompt
            // shorter than `Q35_BATCH_PREFIX_MIN` can never be reused, so skip its snapshot copy.
            if ids.len() >= Q35_BATCH_PREFIX_MIN {
                copy_dtod_async(c.conv_copy.ptr(), conv_base + conv_off, self.conv_slot_bytes, &self.stream)?;
                copy_dtod_async(c.gdn_copy.ptr(), gdn_base + gdn_off, self.gdn_slot_bytes_batch, &self.stream)?;
                self.stream.synchronize()?;
                c.tokens = ids.to_vec();
            }
        }
        let mut next_tok = 0u32;
        if last_head != Head::LastLogits {
            self.scratch.d_argmax.read(0, bytemuck::bytes_of_mut(&mut next_tok))?;
        }
        Ok(next_tok)
    }

    pub fn prefill_batched_slot(&mut self, slot: usize, ids: &[u32]) -> Result<u32> {
        self.prefill_batched_slot_head(slot, ids, Head::LastArgmax)
    }

    fn prefill_batched_slot_logits(&mut self, slot: usize, ids: &[u32]) -> Result<()> {
        self.prefill_batched_slot_head(slot, ids, Head::LastLogits)?;
        Ok(())
    }

    pub fn prefill_slot_local_logits(&mut self, slot: usize, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_batched_slot_logits(slot, ids)?;
        self.read_local_logits()
    }

    pub fn set_last_batch_prefix_hits(&mut self, hits: Vec<usize>) {
        self.last_batch_prefix_hits = hits;
    }

    /// Serial per-slot prefill of the batched requests: greedy rows read `d_argmax`, sampled rows draw from
    /// `scratch.d_logits` row 0 with `ink2_sample_rows_f32` (1 row).
    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)],
    ) -> Result<Vec<u32>> {
        let mut first = Vec::with_capacity(reqs.len());
        self.last_batch_prefix_hits.clear();
        self.last_batch_prefix_hits.reserve(reqs.len());
        for &(slot, ids, sample) in reqs {
            let tok = match sample {
                None => self.prefill_batched_slot(slot, ids)?,
                Some((cfg, seed)) => {
                    self.prefill_batched_slot_logits(slot, ids)?;
                    self.sample_logits_rows_gpu(self.scratch.d_logits.ptr(), 1, &cfg, seed, 0)?[0]
                }
            };
            self.last_batch_prefix_hits.push(self.last_batch_prefix_hit);
            first.push(tok);
        }
        Ok(first)
    }

    /// Upload the per-row `(slot, logical position)` rows of a batched wave into `scratch.d_row_slot` /
    /// `scratch.d_row_pos` (every row-wise kernel reads them per row).
    fn write_row_slots(&self, slot_ids: &[usize], positions: &[usize]) -> Result<()> {
        let slots: Vec<i32> = slot_ids.iter().map(|&s| s as i32).collect();
        let pos: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        self.scratch.d_row_slot.write_async(0, bytemuck::cast_slice(&slots), &self.stream)?;
        self.scratch.d_row_pos.write_async(0, bytemuck::cast_slice(&pos), &self.stream)
    }

    /// Launch one b=2..64 batched-wave trunk through its captured `(B, greedy)` CUDA graph. Returns
    /// `false` when the caller must still launch the trunk itself (`Q35_NO_GRAPH`, a non-bucket `B`, the
    /// first graphless warm-up call of the bucket, or a bucket whose capture already failed); `true` when
    /// the trunk already ran (graph replay, or `try_capture_graph`'s capture-time launch).
    fn try_launch_batched_graph(&mut self, b: usize, greedy: bool) -> Result<bool> {
        if env_flag("Q35_NO_GRAPH") || env_flag("INK_NO_GRAPH") || self.moe_stream.is_some() || !BATCH_GRAPH_BUCKETS.contains(&b) {
            return Ok(false);
        }
        let key = (b, greedy);
        if let Some(g) = self.graph_batch.get(&key) {
            g.launch(&self.stream)?;
            return Ok(true);
        }
        if self.graph_batch_failed.contains(&key) {
            return Ok(false);
        }
        if self.graph_batch_seen.insert(key) {
            return Ok(false);
        }
        let captured = try_capture_graph(&self.stream, || {
            let head = if greedy { Head::AllArgmax } else { Head::AllLogits };
            self.launch_trunk_body_ex(b, head, false, false, false, false, Q35Arena::BatchRows)
        })?;
        match captured {
            Some(exec) => {
                self.graph_batch.insert(key, exec);
                Ok(true)
            }
            None => {
                eprintln!(
                    "Qwen35 CUDA: batched graph capture failed for b={b} greedy={greedy}; using the direct launch"
                );
                self.graph_batch_failed.insert(key);
                Ok(true)
            }
        }
    }

    /// Number of captured batched-wave bucket graphs (test accessor).
    pub fn batch_graph_count(&self) -> usize {
        self.graph_batch.len()
    }

    /// Batched decode wave across `B` independent slots: `B` single-token rows through one trunk pass on
    /// the batched arena (`Head::AllArgmax` when every row is greedy, `Head::AllLogits` + per-row
    /// sampling otherwise). Returns the next token of each row, in `slot_ids` order.
    pub fn step_batched_slots(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        let b = slot_ids.len();
        ensure!(self.n_batch_slots > 0, "batched decode requires LUNATIC_SLOTS >= 2");
        ensure!(b > 0, "empty batched wave");
        ensure!(
            toks.len() == b && positions.len() == b && samples.len() == b,
            "batched wave length mismatch: {b} slots, {} toks, {} positions, {} samples",
            toks.len(),
            positions.len(),
            samples.len()
        );
        ensure!(b <= MAX_BATCH_ROWS, "batched wave {b} rows exceeds MAX_BATCH_ROWS {MAX_BATCH_ROWS}");
        ensure!(b <= self.n_batch_slots, "batched wave {b} rows exceeds num_slots {}", self.n_batch_slots);
        // Every non-head scratch buffer carries `chunk` rows.
        ensure!(b <= self.chunk, "batched wave {b} rows exceeds scratch rows {}", self.chunk);
        for i in 0..b {
            ensure!(slot_ids[i] < self.n_batch_slots, "slot {} >= num_slots {}", slot_ids[i], self.n_batch_slots);
            ensure!(positions[i] < self.ctx_cap, "pos {} >= ctx_cap {}", positions[i], self.ctx_cap);
            for j in i + 1..b {
                ensure!(slot_ids[i] != slot_ids[j], "duplicate slot {} in batched wave", slot_ids[i]);
            }
        }
        self.ctx.bind()?;
        self.write_row_slots(slot_ids, positions)?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(toks), &self.stream)?;
        // `frame[2] = n_batch_slots` and zeroed tail words: rows take their slot/position from
        // `d_row_slot` / `d_row_pos`, never from `frame[0]` / `frame[1]`.
        self.write_frame_slot(0, 0, 0)?;
        let greedy = samples.iter().all(Option::is_none);
        let head = if greedy { Head::AllArgmax } else { Head::AllLogits };
        if !self.try_launch_batched_graph(b, greedy)? {
            self.launch_trunk_body_ex(b, head, false, false, false, false, Q35Arena::BatchRows)?;
        }
        self.stream.synchronize()?;
        if greedy {
            let mut out = vec![0u32; b];
            self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
            Ok(out)
        } else {
            self.sample_logits_rows_per_row(self.scratch.d_logits.ptr(), samples)
        }
    }

    /// Run one batched wave across `B` slots returning `[B * local_vocab]` raw local logits (for TP=2 host sampling).
    pub fn step_batched_slots_local_logits(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
    ) -> Result<Vec<f32>> {
        let b = slot_ids.len();
        ensure!(self.n_batch_slots > 0, "batched decode requires LUNATIC_SLOTS >= 2");
        ensure!(b > 0, "empty batched wave");
        ensure!(toks.len() == b && positions.len() == b, "batched wave length mismatch");
        ensure!(b <= MAX_BATCH_ROWS && b <= self.n_batch_slots && b <= self.chunk);
        self.ctx.bind()?;
        self.write_row_slots(slot_ids, positions)?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(toks), &self.stream)?;
        self.write_frame_slot(0, 0, 0)?;
        if !self.try_launch_batched_graph(b, false)? {
            self.launch_trunk_body_ex(b, Head::AllLogits, false, false, false, false, Q35Arena::BatchRows)?;
        }
        self.stream.synchronize()?;
        let lv = self.weights.local_vocab;
        let mut out = vec![0.0f32; b * lv];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Per-row sampling of a batched logits wave: `None` rows draw the argmax (`ink2_sample_rows_f32`
    /// with `temp = 0`), `Some((cfg, seed))` rows sample with their own params and seed.
    fn sample_logits_rows_per_row(
        &self,
        logits_ptr: u64,
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        let m = samples.len();
        ensure!(m <= MAX_BATCH_ROWS, "sample_logits_rows_per_row m={m} exceeds {MAX_BATCH_ROWS}");
        ensure!(self.tp_ep.is_none(), "Qwen35 GPU row sampling requires TP=1");
        let mut params = [[0.0f32; 4]; MAX_BATCH_ROWS];
        let mut seeds = [0u64; MAX_BATCH_ROWS];
        for (j, s) in samples.iter().enumerate() {
            match s {
                None => {
                    params[j] = [0.0, 1.0, 0.0, 1.0];
                    seeds[j] = 0;
                }
                Some((cfg, seed)) => {
                    params[j] = [
                        cfg.temp,
                        cfg.top_p,
                        cfg.min_p,
                        crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k),
                    ];
                    seeds[j] = *seed;
                }
            }
        }
        self.scratch.d_row_sample_temps.write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream)?;
        self.scratch.d_row_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds[..m]), &self.stream)?;
        let mut sa = Ink2VocabRedArgs {
            logits: logits_ptr,
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.d_row_sample_out.ptr(),
            temp_ptr: self.scratch.d_row_sample_temps.ptr(),
            rng_ptr: self.scratch.d_row_sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: self.weights.local_vocab as i32,
            unpadded_vocab: self.full_cfg.vocab_size as i32,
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
        self.scratch.d_row_sample_out.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        Ok(out_i32.into_iter().map(|v| v as u32).collect())
    }

    fn sample_logits_rows_gpu(
        &self,
        logits_ptr: u64,
        m: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<Vec<u32>> {
        ensure!((1..=16).contains(&m), "sample_logits_rows_gpu m={m} out of 1..=16");
        ensure!(self.tp_ep.is_none(), "Qwen35 GPU row sampling requires TP=1");
        let row = [cfg.temp, cfg.top_p, cfg.min_p, crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k)];
        let mut params = [[0.0f32; 4]; 16];
        let mut seeds = [0u64; 16];
        for j in 0..m {
            params[j] = row;
            seeds[j] = crate::host::inkling_sample_seed(base_seed, start_out_idx + j);
        }
        self.scratch.d_row_sample_temps.write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream)?;
        self.scratch.d_row_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds[..m]), &self.stream)?;
        let mut sa = Ink2VocabRedArgs {
            logits: logits_ptr,
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.d_row_sample_out.ptr(),
            temp_ptr: self.scratch.d_row_sample_temps.ptr(),
            rng_ptr: self.scratch.d_row_sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: self.weights.local_vocab as i32,
            unpadded_vocab: self.full_cfg.vocab_size as i32,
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
        self.scratch.d_row_sample_out.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        Ok(out_i32.into_iter().map(|v| v as u32).collect())
    }

    fn prefill_row_sampled(
        &mut self,
        prompt: &[u32],
        with_mtp: bool,
        cfg: &CudaSampleCfg,
        base_seed: u64,
    ) -> Result<u32> {
        let _ = self.prefill_with_last_head(prompt, with_mtp, Head::LastLogits)?;
        let drawn = self.sample_logits_rows_gpu(self.scratch.d_logits.ptr(), 1, cfg, base_seed, 0)?;
        Ok(drawn[0])
    }

    fn last_row_head_weight(&self) -> &QscLinear {
        if self.tp_ep.is_none() && self.weights.w_output.is_q6kp() {
            self.dflash.as_ref().and_then(|d| d.dflash_w_out.as_ref()).unwrap_or(&self.weights.w_output)
        } else {
            &self.weights.w_output
        }
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        self.advance_m1(tok, pos, Head::LastArgmax)?;
        let mut next_tok = 0u32;
        self.scratch.d_argmax.read(0, bytemuck::bytes_of_mut(&mut next_tok))?;
        Ok(next_tok)
    }

    fn advance_m1(&mut self, tok: u32, pos: usize, head: Head) -> Result<()> {
        ensure!(pos < self.ctx_cap, "pos {pos} >= ctx_cap {}", self.ctx_cap);
        self.ctx.bind()?;
        self.scratch.d_tokens.write_async(0, bytemuck::bytes_of(&tok), &self.stream)?;
        self.write_frame_1d(pos, 0)?;

        let use_graph = !env_flag("Q35_NO_GRAPH") && !env_flag("INK_NO_GRAPH") && self.moe_stream.is_none();
        let slot = usize::from(head == Head::LastLogits);
        if let Some(g) = &self.graph_m1[slot] {
            g.launch(&self.stream)?;
        } else if use_graph && self.m1_warmed[slot] {
            self.graph_m1[slot] = try_capture_graph(&self.stream, || self.launch_trunk_body(1, head, self.has_mtp))?;
        } else {
            self.launch_trunk_body(1, head, self.has_mtp)?;
            self.m1_warmed[slot] = true;
        }

        self.stream.synchronize()?;
        self.last_head_row0 = 0;
        self.record_kv_written(pos, &[tok]);
        if self.tok_hist.len() == pos {
            self.tok_hist.push(tok);
        }
        Ok(())
    }

    pub fn verify_batch(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = toks.len();
        ensure!((2..=4).contains(&m), "verify_batch expects m in 2..=4, got {m}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_batch exceeds ctx_cap");
        ensure!(self.n_state_slots >= Q35_STATE_SLOTS, "verify_batch requires ring GDN state slots");
        self.ctx.bind()?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(toks), &self.stream)?;
        self.write_frame_1d(pos0, 1)?;

        let slot = m - 2;
        let use_graph = !env_flag("Q35_NO_GRAPH") && !env_flag("INK_NO_GRAPH") && self.moe_stream.is_none();
        let save_mtp = self.has_mtp;
        if let Some(g) = &self.graph_verify[slot] {
            g.launch(&self.stream)?;
        } else if use_graph && self.verify_warmed[slot] {
            self.graph_verify[slot] = try_capture_graph(&self.stream, || self.launch_trunk_body(m, Head::VerifyAll, save_mtp))?;
        } else {
            self.launch_trunk_body(m, Head::VerifyAll, save_mtp)?;
            self.verify_warmed[slot] = true;
        }

        self.stream.synchronize()?;
        self.last_head_row0 = 0;
        let mut out = vec![0u32; m];
        self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn verify_batch_sampled(
        &mut self,
        toks: &[u32],
        pos0: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<Vec<u32>> {
        let m = toks.len();
        ensure!((2..=4).contains(&m), "verify_batch_sampled expects m in 2..=4, got {m}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_batch_sampled exceeds ctx_cap");
        ensure!(self.n_state_slots >= Q35_STATE_SLOTS, "verify_batch_sampled requires ring GDN state slots");
        self.ctx.bind()?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(toks), &self.stream)?;
        self.write_frame_1d(pos0, 1)?;

        let slot = m - 2;
        let use_graph = !env_flag("Q35_NO_GRAPH") && !env_flag("INK_NO_GRAPH") && self.moe_stream.is_none();
        let save_mtp = self.has_mtp;
        if let Some(g) = &self.graph_verify_logits[slot] {
            g.launch(&self.stream)?;
        } else if use_graph && self.verify_logits_warmed[slot] {
            self.graph_verify_logits[slot] = try_capture_graph(&self.stream, || {
                self.launch_trunk_body_ex(m, Head::AllLogits, save_mtp, false, false, false, Q35Arena::C1)
            })?;
        } else {
            self.launch_trunk_body_ex(m, Head::AllLogits, save_mtp, false, false, false, Q35Arena::C1)?;
            self.verify_logits_warmed[slot] = true;
        }
        let logits_ptr = self.dflash.as_ref().map_or(self.scratch.d_logits.ptr(), |df| df.d_logits.ptr());
        self.sample_logits_rows_gpu(logits_ptr, m, cfg, base_seed, start_out_idx)
    }

    /// Read-only DFlash block verify (`m = 2..=16`): leaves `live_slot` GDN/conv state UNTOUCHED
    /// (writes speculative end-state to `(live_slot + 1) % n_state_slots`), saves compact GDN inputs
    /// for 0.25 ms partial-accept replay, and captures all `m` DFlash hidden-state taps in `d_taps`!
    pub fn verify_dflash(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        self.verify_dflash_ex(toks, pos0, None)
    }

    fn verify_dflash_local_logits(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<f32>> {
        let m = toks.len();
        let max_b = self.dflash.as_ref().context("DFlash not attached")?.max_b;
        ensure!((2..=max_b).contains(&m), "verify_dflash_local_logits m={m} out of 2..={max_b}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_dflash_local_logits exceeds ctx_cap");
        self.ctx.bind()?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(toks), &self.stream)?;
        self.write_frame_1d(pos0, 2)?;
        let use_graph = std::env::var("QWEN35_NO_GRAPH").ok().as_deref() != Some("1")
            && self.moe_stream.is_none();
        if use_graph {
            let cached = self.dflash.as_ref().unwrap().verify_sample_graphs.contains_key(&m);
            if !cached {
                let cap = crate::runtime::Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_trunk_body_ex(m, Head::AllLogits, false, false, true, true, Q35Arena::C1)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                self.dflash.as_mut().unwrap().verify_sample_graphs.insert(m, ge);
            }
            self.dflash.as_ref().unwrap().verify_sample_graphs.get(&m).unwrap().launch(&self.stream)?;
        } else {
            self.launch_trunk_body_ex(m, Head::AllLogits, false, false, true, true, Q35Arena::C1)?;
        }
        self.last_head_row0 = 0;
        self.stream.synchronize()?;
        let lv = self.weights.local_vocab;
        let mut out = vec![0.0f32; m * lv];
        self.dflash.as_ref().unwrap().d_logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn verify_dflash_sampled(
        &mut self,
        toks: &[u32],
        pos0: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<Vec<u32>> {
        self.verify_dflash_ex(toks, pos0, Some((cfg, base_seed, start_out_idx)))
    }

    fn verify_dflash_ex(
        &mut self,
        toks: &[u32],
        pos0: usize,
        row_sample: Option<(&CudaSampleCfg, u64, usize)>,
    ) -> Result<Vec<u32>> {
        let m = toks.len();
        let max_b = self.dflash.as_ref().context("DFlash not attached")?.max_b;
        ensure!((2..=max_b).contains(&m), "verify_dflash m={m} out of 2..={max_b}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_dflash exceeds ctx_cap");
        self.ctx.bind()?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(toks), &self.stream)?;
        // `frame[3] = 2u32`: `ro_scratch` mode (`!ring`, writes final state to `(live_slot + 1) % n_slots`)!
        self.write_frame_1d(pos0, 2)?;
        let head = if row_sample.is_some() { Head::AllLogits } else { Head::VerifyAll };
        let use_graph = std::env::var("QWEN35_NO_GRAPH").ok().as_deref() != Some("1")
            && self.moe_stream.is_none();
        if use_graph {
            let cached = {
                let df = self.dflash.as_ref().unwrap();
                if row_sample.is_some() {
                    df.verify_sample_graphs.contains_key(&m)
                } else {
                    df.verify_graphs.contains_key(&m)
                }
            };
            if !cached {
                let cap = crate::runtime::Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_trunk_body_ex(m, head, false, false, true, true, Q35Arena::C1)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                let df = self.dflash.as_mut().unwrap();
                if row_sample.is_some() {
                    df.verify_sample_graphs.insert(m, ge);
                } else {
                    df.verify_graphs.insert(m, ge);
                }
            }
            let df = self.dflash.as_ref().unwrap();
            let ge = if row_sample.is_some() {
                df.verify_sample_graphs.get(&m).unwrap()
            } else {
                df.verify_graphs.get(&m).unwrap()
            };
            ge.launch(&self.stream)?;
        } else {
            self.launch_trunk_body_ex(m, head, false, false, true, true, Q35Arena::C1)?;
        }
        self.last_head_row0 = 0;
        if let Some((cfg, seed, start_out_idx)) = row_sample {
            let logits_ptr = self.dflash.as_ref().unwrap().d_logits.ptr();
            return self.sample_logits_rows_gpu(logits_ptr, m, cfg, seed, start_out_idx);
        }
        self.stream.synchronize()?;
        let mut out = vec![0u32; m];
        if m > 4 {
            let df = self.dflash.as_ref().unwrap();
            df.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        } else {
            self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        }
        Ok(out)
    }

    /// Replay ONLY the `n_keep` (`1..m`) accepted tokens through GDN conv + state recurrence from
    /// `live_slot -> live_slot` using the compact projections saved during `verify_dflash` (~0.25 ms, ZERO GEMMs!).
    fn replay_gdn_accepted(&mut self, pos0: usize, n_keep: usize) -> Result<()> {
        if n_keep == 0 {
            return Ok(());
        }
        let df = self.dflash.as_ref().context("DFlash not attached")?;
        let max_b = df.max_b;
        let qkv_rb = df.qkv_row_bytes;
        let ba_rb = df.ba_row_bytes;
        let rqkv_ptr = df.d_replay_qkv.ptr();
        let rba_ptr = df.d_replay_ba.ptr();
        let nk = self.local_cfg.n_group as usize;
        let nv = self.local_cfg.dt_rank as usize;
        let cd = self.local_cfg.conv_dim();
        let n_gdn = self.full_cfg.n_gdn_layers() as i32;
        let eps = self.full_cfg.rms_eps;
        let fp16_flag = if self.gdn_fp16 { 0x20000 } else { 0 };

        self.write_frame_1d(pos0, 0)?; // commit_ring = 0 -> live_slot -> live_slot!
        for lw in &self.weights.layers {
            if let DevQ35Attn::Gdn { gdn_idx, w_qkvz, w_ba, conv_w, ssm_dt, ssm_a, ssm_norm, .. } = &lw.attn {
                let gi = *gdn_idx as usize;
                let split_qkvz = matches!(w_qkvz, DevQ35GdnQkvz::Split { .. });
                let split_ba = matches!(w_ba, DevQ35GdnBa::Split { .. });
                let qkv_src = rqkv_ptr + (gi * max_b * qkv_rb) as u64;
                let ba_src = rba_ptr + (gi * max_b * ba_rb) as u64;

                let ba_use = if split_ba {
                    let nv_b = nv * 4;
                    copy_dtod_async(self.scratch.d_ba.ptr(), ba_src, n_keep * nv_b, &self.stream)?;
                    copy_dtod_async(
                        self.scratch.d_ba.ptr() + (n_keep * nv_b) as u64,
                        ba_src + (max_b * nv_b) as u64,
                        n_keep * nv_b,
                        &self.stream,
                    )?;
                    self.scratch.d_ba.ptr()
                } else {
                    ba_src
                };
                let mut ga = Q4GdnArgs {
                    qkvz: qkv_src,
                    ba: ba_use,
                    conv_w: conv_w.ptr(),
                    conv_state: self.d_conv_state.ptr(),
                    qkv_silu: self.scratch.d_qkv_silu.ptr(),
                    ssm_dt: ssm_dt.ptr(),
                    ssm_a: ssm_a.ptr(),
                    gb: self.scratch.d_gb.ptr(),
                    gdn_state: self.d_gdn_state.ptr(),
                    delta_out: self.scratch.d_delta_out.ptr(),
                    ssm_norm: ssm_norm.ptr(),
                    out_bf16: self.scratch.d_gdn_bf16.ptr(),
                    out_q8: self.scratch.d_gdn_q8.ptr(),
                    out_ds: self.scratch.d_gdn_ds.ptr(),
                    frame: self.scratch.d_frame.ptr(),
                    m: n_keep as i32,
                    gdn_idx: gi as i32,
                    n_gdn,
                    n_k_heads: nk as i32,
                    n_v_heads: nv as i32,
                    d_state: 128 | if split_qkvz { 0x10000 } else { 0 },
                    eps,
                    flags: 0,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                    ga.d_state = 128 | if split_ba { 0x10000 } else { 0 };
                    self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, n_keep as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    ga.d_state = 128 | fp16_flag;
                    self.kernels.launch("q4_gdn_state_step_256", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                }
            }
        }
        Ok(())
    }

    pub fn read_local_logits(&self) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        if self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p() {
            let e = self.full_cfg.n_embd as usize;
            let row0 = self.last_head_row0;
            self.last_row_head_weight().launch_prequant(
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
        }
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; self.weights.local_vocab];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok(logits)
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let arg = self.step_m1(tok, pos)?;
        let logits = self.read_local_logits()?;
        Ok((arg, logits))
    }

    pub fn eval_local_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        let hit = self.restore_prefix_or_reset(ids, false)?;
        let suffix = &ids[hit..];
        let _ = self.prefill(suffix, false)?;
        let logits = self.read_local_logits()?;
        Ok((logits, hit))
    }

    /// Multimodal prefill with spliced text+image embeddings and exact 3D interleaved M-RoPE (`[11, 11, 10, 0]`).
    pub fn prefill_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(u32, usize)> {
        let e = self.full_cfg.n_embd as usize;
        // Flatten into placeholder token IDs (`0` for image positions), per-token 3D M-RoPE coords,
        // and image span descriptors `(global_start, img_ref)`.
        let mut all_toks: Vec<u32> = Vec::new();
        let mut all_mrope: Vec<(u32, u32, u32)> = Vec::new();
        let mut img_spans: Vec<(usize, &model::vision::EncodedImage)> = Vec::new();
        let mut rpos = 0u32;
        for seg in segs {
            match seg {
                model::vision::InputSegment::Text(ids) => {
                    for &tok in *ids {
                        all_toks.push(tok);
                        all_mrope.push((rpos, rpos, rpos));
                        rpos += 1;
                    }
                }
                model::vision::InputSegment::Image(img) => {
                    ensure!(
                        img.embds.len() == img.n_tokens * e,
                        "qwen35 image embd dim mismatch: {} vs {}*{e}",
                        img.embds.len(),
                        img.n_tokens
                    );
                    let start = all_toks.len();
                    img_spans.push((start, *img));
                    let base = rpos;
                    for i in 0..img.n_tokens {
                        let iy = (i / img.nx) as u32;
                        let ix = (i % img.nx) as u32;
                        all_toks.push(0);
                        all_mrope.push((base, base + iy, base + ix));
                    }
                    rpos += img.nx.max(img.ny) as u32;
                }
            }
        }
        let total = all_toks.len();
        ensure!(total > 0, "empty multimodal prompt");
        ensure!(total <= self.ctx_cap, "multimodal prompt len {total} exceeds ctx_cap {}", self.ctx_cap);

        self.reset()?;
        self.ctx.bind()?;
        let n_slots = self.n_state_slots as u32;
        let mut off = 0usize;
        while off < total {
            let m = (total - off).min(self.chunk);
            let is_last = off + m == total;
            let chunk_toks = &all_toks[off..off + m];

            // 1. Lookup text embeddings on GPU into d_h [m, e]
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(chunk_toks), &self.stream)?;
            let mut emb = FlintElemArgs {
                tokens: self.scratch.d_tokens.ptr(),
                embed_w: self.weights.embed_w.ptr(),
                h: self.scratch.d_h.ptr(),
                m: m as i32,
                dim: e as i32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_embed_lookup", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut emb)?;
            }

            // 2. Overlay any image token spans intersecting `[off .. off + m)` directly into d_h!
            let mut synced = false;
            for &(s0, img) in &img_spans {
                let s1 = s0 + img.n_tokens;
                let lo = s0.max(off);
                let hi = s1.min(off + m);
                if lo < hi {
                    if !synced {
                        self.stream.synchronize()?;
                        synced = true;
                    }
                    let src_lo = (lo - s0) * e;
                    let src_hi = (hi - s0) * e;
                    let dst_byte = (lo - off) * e * 4;
                    self.scratch.d_h.write(dst_byte, bytemuck::cast_slice(&img.embds[src_lo..src_hi]))?;
                }
            }

            // 3. Upload 3D M-RoPE frame `[pos0, live_slot, n_slots, 0x80000000, 2, 0, 0, 0, t0, y0, x0, ...]`
            let mut fr = vec![0u32; 8 + m * 3];
            fr[0] = off as u32;
            fr[1] = self.live_slot as u32;
            fr[2] = n_slots;
            fr[3] = 0x8000_0000u32;
            fr[4] = 2u32;
            for mi in 0..m {
                let (pt, py, px) = all_mrope[off + mi];
                fr[8 + mi * 3] = pt;
                fr[8 + mi * 3 + 1] = py;
                fr[8 + mi * 3 + 2] = px;
            }
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;

            let head = if is_last { Head::LastArgmax } else { Head::Skip };
            self.launch_trunk_body_inner(m, head, false, true)?;
            if is_last {
                self.last_head_row0 = m - 1;
            }
            self.stream.synchronize()?;
            self.tok_hist.extend_from_slice(chunk_toks);
            off += m;
        }
        // Invalidate KV prefix-cache tracking for multimodal prompts and record exact M-RoPE decode delta
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.mrope_delta = total as i32 - rpos as i32;

        let mut next_tok = 0u32;
        self.scratch.d_argmax.read(0, bytemuck::bytes_of_mut(&mut next_tok))?;
        Ok((next_tok, total))
    }

    pub fn eval_local_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let _ = self.prefill_mm(segs)?;
        let logits = self.read_local_logits()?;
        Ok((logits, 0))
    }

    pub fn generate_stream_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let (mut next_tok, _total) = self.prefill_mm(segs)?;
        let mut rng = sample.map(|(_, s)| s).unwrap_or(1);
        let sampling = sample.filter(|(cfg, _)| !cfg.is_greedy());
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.weights.local_vocab,
        );
        let mut logits = Vec::new();
        if let Some((cfg, _)) = sampling {
            logits = self.read_local_logits()?;
            next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
        }
        pp.record(next_tok);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        while emitted < max_new && pos < self.ctx_cap {
            let tv = std::time::Instant::now();
            if let Some((cfg, _)) = sampling {
                self.advance_m1(next_tok, pos, Head::LastLogits)?;
                self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
            } else {
                next_tok = self.step_m1(next_tok, pos)?;
            }
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            emitted += 1;
            if !sink(next_tok) {
                break;
            }
        }
        Ok(stats)
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.len() < 16 {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset_ex(prefix, false, true)?;
        if hit < prefix.len() {
            let _ = self.prefill(&prefix[hit..], false)?;
            self.save_prefix_ckpt()?;
        }
        Ok(prefix.len())
    }

    /// Segmented read-only multi-question decision batching for `/v1/decisions` and `/v1/systemone`.
    /// Evaluates `prefix` once, then packs independent `suffixes` into shared trunk passes while
    /// keeping `[0..prefix.len())` KV + GDN + conv state strictly read-only and isolating every segment.
    pub fn eval_logits_batch(
        &mut self,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        ensure!(
            !suffixes.iter().any(|s| s.is_empty()),
            "empty suffix in eval_logits_batch"
        );
        let seq_fallback = |this: &mut Self| -> Result<(Vec<Vec<f32>>, usize)> {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_cached = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (logits, hit) = this.eval_local_logits(&full)?;
                total_cached += hit;
                out.push(logits);
            }
            Ok((out, total_cached))
        };
        if self.tp_ep.is_some()
            || self.full_cfg.head_dim != 256
            || self.full_cfg.d_state != 128
            || prefix.is_empty()
            || suffixes.len() == 1
        {
            return seq_fallback(self);
        }
        let pos0 = prefix.len();
        for suf in suffixes {
            ensure!(
                pos0 + suf.len() <= self.ctx_cap,
                "prompt len {} exceeds ctx {}",
                pos0 + suf.len(),
                self.ctx_cap
            );
        }
        let max_frame_u32 = self.scratch.d_frame.len() / 4;
        let max_segs = 256usize.min(max_frame_u32.saturating_sub(4) / 3).max(1);
        let frame_tok_cap = max_frame_u32.saturating_sub(4 + 2 * max_segs);
        let eff_cap = self.chunk.min(self.ctx_cap.saturating_sub(pos0)).min(frame_tok_cap);
        if eff_cap == 0 {
            return seq_fallback(self);
        }

        // 1. Ensure `prefix` sits live at `[0..pos0)` (reusing exact or partial prefix cache).
        let exact_live = self.tok_hist.len() == pos0
            && self.tok_hist.as_slice() == prefix
            && self.gpu_kv_tokens.len() >= pos0
            && self.gpu_kv_tokens[..pos0] == *prefix;
        let prefix_hit = if exact_live {
            pos0
        } else {
            let hit = self.restore_prefix_or_reset_ex(prefix, false, true)?;
            if hit < pos0 {
                let _ = self.prefill(&prefix[hit..], false)?;
                self.save_prefix_ckpt()?;
            }
            hit
        };
        // Truncate `gpu_kv_tokens` to `pos0`: segmented suffix writes overwrite slots `[pos0..)`
        // without touching `[0..pos0)` KV or live GDN/conv state.
        self.gpu_kv_tokens.truncate(pos0);

        let e = self.full_cfg.n_embd as usize;
        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut pending: Vec<usize> = (0..suffixes.len()).collect();
        let mut total_cached = prefix_hit;
        let mut oversized: Vec<usize> = Vec::new();
        pending.retain(|&i| {
            if suffixes[i].len() > eff_cap {
                oversized.push(i);
                false
            } else {
                true
            }
        });

        self.ctx.bind()?;
        let mut cursor = 0usize;
        while cursor < pending.len() {
            let mut batch: Vec<usize> = Vec::new();
            let mut sub_n = 0usize;
            while cursor < pending.len() && batch.len() < max_segs {
                let idx = pending[cursor];
                let slen = suffixes[idx].len();
                if !batch.is_empty() && sub_n + slen > eff_cap {
                    break;
                }
                batch.push(idx);
                sub_n += slen;
                cursor += 1;
            }
            if batch.len() == 1 {
                oversized.push(batch[0]);
                continue;
            }

            let n_segs = batch.len();
            let mut toks_i32 = Vec::with_capacity(sub_n);
            let stab = 4 + sub_n;
            let mut frame = vec![0u32; stab + 2 * n_segs];
            frame[0] = pos0 as u32;
            frame[1] = self.live_slot as u32;
            frame[2] = stab as u32;
            frame[3] = 16u32; // seg_mode bit 4
            let mut seg_off = 0usize;
            let mut max_seg_len = 0usize;
            let mut last_rows = Vec::with_capacity(n_segs);
            for (s, &idx) in batch.iter().enumerate() {
                let suf = suffixes[idx];
                for (lt, &t) in suf.iter().enumerate() {
                    toks_i32.push(t as i32);
                    frame[4 + seg_off + lt] = (pos0 + lt) as u32;
                }
                frame[stab + 2 * s] = seg_off as u32;
                frame[stab + 2 * s + 1] = suf.len() as u32;
                last_rows.push(seg_off + suf.len() - 1);
                max_seg_len = max_seg_len.max(suf.len());
                seg_off += suf.len();
            }

            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&toks_i32), &self.stream)?;
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;
            self.launch_trunk_body_seg(
                sub_n,
                Head::Skip,
                false,
                false,
                false,
                false,
                Q35Arena::C1,
                Some((n_segs, max_seg_len)),
            )?;

            for (&idx, &row) in batch.iter().zip(&last_rows) {
                self.weights.w_output.launch_prequant(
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
                self.stream.synchronize()?;
                let mut logits = vec![0.0f32; self.weights.local_vocab];
                self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                results[idx] = Some(logits);
            }
            if total_cached == prefix_hit && n_segs > 1 {
                total_cached += (n_segs - 1) * pos0;
            } else {
                total_cached += n_segs * pos0;
            }
        }

        for idx in oversized {
            let mut full = Vec::with_capacity(pos0 + suffixes[idx].len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suffixes[idx]);
            let (logits, hit) = self.eval_local_logits(&full)?;
            total_cached += hit;
            results[idx] = Some(logits);
        }

        let out = results
            .into_iter()
            .map(|r| r.expect("every suffix produced logits"))
            .collect();
        Ok((out, total_cached))
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_with_burst(prompt, max_new, sample, None, &[], sink)
    }

    pub fn generate_stream_with_burst(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let has_pp = sample.is_some_and(|(cfg, _)| cfg.has_presence_penalty());
        let sampling = sample.filter(|(cfg, _)| !cfg.is_greedy());
        let use_gpu_sample = sampling.is_some() && !has_pp && self.tp_ep.is_none();
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.weights.local_vocab,
        );
        let mut next_tok = if let Some((cfg, seed)) = sampling {
            if use_gpu_sample {
                self.prefill_row_sampled(prompt, false, cfg, seed)?
            } else {
                self.prefill(prompt, false)?
            }
        } else {
            self.prefill(prompt, false)?
        };
        let mut rng = sample.map(|(_, s)| s).unwrap_or(1);
        let mut logits = Vec::new();
        if let Some((cfg, _)) = sampling.filter(|_| !use_gpu_sample) {
            logits = self.read_local_logits()?;
            next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
        }
        pp.record(next_tok);
        let _ = self.save_generation_prefix();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();

        // Calibrated best-first DFlash tree speculation (`LUNATIC_Q35_TREE=2|4|16`, greedy, 1D RoPE).
        let tree_max_br = q35_tree_max_branches();
        if tree_max_br >= 2
            && sampling.is_none()
            && self.mrope_delta == 0
            && self.tp_ep.is_none()
            && self.has_dflash()
            && self.dflash.as_ref().is_some_and(|d| d.d_tree_gdn_scratch.is_some())
        {
            let e = self.full_cfg.n_embd as usize;
            let cfg_bs = self.dflash.as_ref().unwrap().dflash.as_ref().unwrap().cfg.block_size;
            let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg_bs)
                .clamp(2, cfg_bs.min(16));

            while emitted < max_new && pos < self.ctx_cap {
                let rem_ctx = self.ctx_cap - pos;
                let rem_gen = max_new - emitted;
                let max_nodes = req_bs.min(rem_ctx).min(16);
                if max_nodes < 2 || rem_gen == 0 {
                    let tv = std::time::Instant::now();
                    next_tok = self.step_m1(next_tok, pos)?;
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                    emitted += 1;
                    if !sink(next_tok) {
                        break;
                    }
                    continue;
                }

                let td = std::time::Instant::now();
                let anc_ptr = self.weights.embed_w.ptr() + (next_tok as u64) * (e as u64) * 2;
                let (prop, sel_parents) = {
                    let head_wo = &self.weights.w_output;
                    let df_st = self.dflash.as_mut().unwrap();
                    let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                    df_st.dflash.as_mut().unwrap().propose_block_tree(
                        &self.kernels,
                        &self.stream,
                        None,
                        w_out,
                        next_tok,
                        Some((anc_ptr, true)),
                        pos,
                        max_nodes,
                    )?
                };
                stats.draft_secs += td.elapsed().as_secs_f64();

                let tree = if let Some(ref sp) = sel_parents {
                    build_q35_tree_from_selector_parents(next_tok, &prop.tokens, sp, max_nodes)
                } else {
                    build_q35_best_first_tree(next_tok, &prop, max_nodes, rem_gen, tree_max_br)
                };
                let tv = std::time::Instant::now();
                let is_linear = tree.save_mask == 0;
                let preds = if is_linear {
                    self.verify_dflash(&tree.tokens, pos)?
                } else {
                    self.verify_dflash_tree(&tree, pos)?
                };
                stats.verify_secs += tv.elapsed().as_secs_f64();

                // Walk exact verified path from root (`node = 0`).
                let mut path = Vec::with_capacity(16);
                let mut acc_toks = Vec::with_capacity(16);
                let mut cur = 0usize;
                path.push(0);
                acc_toks.push(tree.tokens[0]);
                let bonus = loop {
                    let target_tok = preds[cur];
                    let next_child = (cur + 1..tree.tokens.len())
                        .find(|&c| tree.parent[c] == cur as i32 && tree.tokens[c] == target_tok);
                    if let Some(c) = next_child {
                        path.push(c);
                        acc_toks.push(target_tok);
                        cur = c;
                    } else {
                        break target_tok;
                    }
                };
                let n_acc = path.len() - 1;

                let mut stopped_at: Option<usize> = None;
                for (j, &dt) in acc_toks[1..].iter().enumerate() {
                    emitted += 1;
                    if !sink(dt) || emitted >= max_new {
                        stopped_at = Some(j + 1);
                        break;
                    }
                }
                let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                if is_linear && eff_keep == tree.tokens.len() {
                    // O(1) full-accept swap when tree collapsed to a linear chain!
                    self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                    let head_wo = &self.weights.w_output;
                    if let Some(df_st) = &mut self.dflash {
                        if let Some(df) = &mut df_st.dflash {
                            let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                            df.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w_out, &acc_toks[..eff_keep])?;
                            df.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                        }
                    }
                } else {
                    self.commit_dflash_tree_path(pos, &path[..eff_keep], &acc_toks[..eff_keep])?;
                }
                self.record_kv_written(pos, &acc_toks[..eff_keep]);
                self.tok_hist.extend_from_slice(&acc_toks[..eff_keep]);
                stats.rounds += 1;
                stats.drafted += tree.tokens.len() - 1;
                stats.accepted += n_acc;
                pos += eff_keep;

                if stopped_at.is_some() || emitted >= max_new {
                    break;
                }
                emitted += 1;
                next_tok = bonus;
                if !sink(bonus) {
                    break;
                }
            }
            let _ = self.save_generation_prefix();
            return Ok(stats);
        }

        // Lossless external GGUF DFlash / DFlash 2 block speculative loop (`M = 2..=B`, O(1) full-accept swap + 0.25 ms replay!)
        if self.has_dflash() && self.tp_ep.is_none() && (sampling.is_none() || use_gpu_sample) {
            let e = self.full_cfg.n_embd as usize;
            let cfg_bs = self.dflash.as_ref().unwrap().dflash.as_ref().unwrap().cfg.block_size;
            let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg_bs)
                .clamp(2, cfg_bs);
            let p_min: f32 = std::env::var("LUNATIC_DFLASH_PMIN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(if cfg_bs > 8 { 0.25 } else { 0.0 });
            let burst_ok = sampling.is_none()
                && !env_flag("LUNATIC_NO_BURST")
                && model::suffix::suffix_enabled();
            let mut burster = burst_ok.then(|| {
                model::burst_draft::ShadowBurstDrafter::new(&self.tok_hist, prediction_tokens, shadow_views)
            });

            while emitted < max_new && pos < self.ctx_cap {
                let rem_ctx = self.ctx_cap - pos;
                let rem_gen = max_new - emitted;
                let block_len = req_bs.min(rem_ctx).min(rem_gen + 1);
                if block_len < 2 {
                    let tv = std::time::Instant::now();
                    let old_tok = next_tok;
                    if let Some((cfg, seed)) = sampling {
                        self.advance_m1(next_tok, pos, Head::LastLogits)?;
                        next_tok = self.sample_logits_rows_gpu(
                            self.scratch.d_logits.ptr(),
                            1,
                            cfg,
                            seed,
                            emitted,
                        )?[0];
                    } else {
                        next_tok = self.step_m1(next_tok, pos)?;
                    }
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    if let Some(bd) = &mut burster {
                        bd.push_committed(&[old_tok]);
                    }
                    pos += 1;
                    emitted += 1;
                    if !sink(next_tok) {
                        break;
                    }
                    continue;
                }

                let max_burst = 15usize.min(rem_ctx.saturating_sub(1)).min(rem_gen);
                let mut batch = Vec::with_capacity(16);
                batch.push(next_tok);
                let mut d_use = 0usize;
                let mut burst_prop: Option<model::burst_draft::BurstProposal> = None;
                if let Some(bd) = burster.as_mut() {
                    if let Some(bp) = bd.propose(next_tok, max_burst) {
                        let n = bp
                            .tokens
                            .len()
                            .min(15)
                            .min(rem_ctx.saturating_sub(1))
                            .min(rem_gen);
                        if n >= 6 {
                            batch.extend_from_slice(&bp.tokens[..n]);
                            d_use = n;
                            burst_prop = Some(bp);
                        }
                    }
                }
                let td = std::time::Instant::now();
                if burst_prop.is_none() {
                    let anc_ptr = self.weights.embed_w.ptr() + (next_tok as u64) * (e as u64) * 2;
                    let head_wo = &self.weights.w_output;
                    let df_st = self.dflash.as_mut().unwrap();
                    let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                    let prop = df_st.dflash.as_mut().unwrap().propose_block(
                        &self.kernels,
                        &self.stream,
                        None,
                        w_out,
                        next_tok,
                        Some((anc_ptr, true)),
                        pos,
                        block_len,
                    )?;
                    let d_use_draft = if p_min > 0.0 {
                        prop.p1.iter().take_while(|&&p| p >= p_min).count().max(1)
                    } else {
                        prop.tokens.len()
                    };
                    let mut toks: Vec<u32> = prop.tokens[..d_use_draft].to_vec();
                    if let Some(bd) = burster.as_mut() {
                        if toks.len() == prop.tokens.len() && toks.len() < 15 {
                            if let Some(bp) = bd.propose(next_tok, max_burst) {
                                let old_len = toks.len();
                                if bp.tokens.len() > old_len && bp.tokens[..old_len] == toks[..] {
                                    let n = bp
                                        .tokens
                                        .len()
                                        .min(15)
                                        .min(rem_ctx.saturating_sub(1))
                                        .min(rem_gen);
                                    if n > old_len {
                                        toks.extend_from_slice(&bp.tokens[old_len..n]);
                                        toks.truncate(n);
                                        burst_prop = Some(bp);
                                    }
                                }
                            }
                        }
                    }
                    d_use = toks.len();
                    batch.extend_from_slice(&toks);
                }

                let preds = if let Some((cfg, seed)) = sampling {
                    self.verify_dflash_sampled(&batch, pos, cfg, seed, emitted)?
                } else {
                    self.verify_dflash(&batch, pos)?
                };
                let n_acc = (0..d_use).take_while(|&j| preds[j] == batch[j + 1]).count();
                let bonus = preds[n_acc];

                let mut stopped_at: Option<usize> = None;
                for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                    emitted += 1;
                    if !sink(dt) || emitted >= max_new {
                        stopped_at = Some(j + 1);
                        break;
                    }
                }
                let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                if eff_keep == batch.len() {
                    self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                } else {
                    self.replay_gdn_accepted(pos, eff_keep)?;
                }
                {
                    let head_wo = &self.weights.w_output;
                    if let Some(df_st) = &mut self.dflash {
                        if let Some(df) = &mut df_st.dflash {
                            let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                            df.ensure_shortlist_tokens_async(
                                &self.kernels,
                                &self.stream,
                                w_out,
                                &batch[..eff_keep],
                            )?;
                            df.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                        }
                    }
                }
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                if let Some(bd) = burster.as_mut() {
                    if let Some(bp) = burst_prop.as_ref() {
                        bd.record_outcome(bp, n_acc, bonus);
                    }
                    bd.push_committed(&batch[..eff_keep]);
                }
                stats.verify_secs += td.elapsed().as_secs_f64();
                stats.rounds += 1;
                stats.drafted += d_use;
                stats.accepted += n_acc;
                pos += eff_keep;

                if stopped_at.is_some() || emitted >= max_new {
                    break;
                }
                emitted += 1;
                next_tok = bonus;
                if !sink(bonus) {
                    break;
                }
            }
            let _ = self.save_generation_prefix();
            return Ok(stats);
        }

        let use_burst = sampling.is_none()
            && self.tp_ep.is_none()
            && self.n_state_slots >= Q35_STATE_SLOTS
            && !env_flag("LUNATIC_NO_BURST")
            && model::suffix::suffix_enabled();

        if use_burst {
            let mut drafter = model::burst_draft::ShadowBurstDrafter::new(
                &self.tok_hist,
                prediction_tokens,
                shadow_views,
            );
            let mut gov = model::burst_draft::SpecGovernor::new();
            while emitted < max_new && pos < self.ctx_cap {
                let cap = crate::host::max_burst_draft_tokens(emitted, max_new, pos, self.ctx_cap);
                if let Some(prop) = (cap > 0)
                    .then(|| drafter.propose(next_tok, cap))
                    .flatten()
                    .filter(|p| gov.allow_spec(p))
                {
                    let n_draft = prop.tokens.len();
                    let mut batch = Vec::with_capacity(1 + n_draft);
                    batch.push(next_tok);
                    batch.extend_from_slice(&prop.tokens);
                    let tv = std::time::Instant::now();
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
                        emitted += 1;
                        if !sink(dt) {
                            stopped_at = Some(j + 1);
                            break;
                        }
                    }
                    let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                    self.live_slot = (self.live_slot + eff_keep) % self.n_state_slots;
                    self.record_kv_written(pos, &batch[..eff_keep]);
                    self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                    pos += eff_keep;
                    drafter.record_outcome(&prop, n_acc, bonus);
                    drafter.push_committed(&batch[..eff_keep]);
                    gov.record_spec_step(elapsed * 1e3, eff_keep);

                    if stopped_at.is_some() {
                        break;
                    }
                    emitted += 1;
                    next_tok = bonus;
                    if !sink(bonus) || emitted >= max_new {
                        break;
                    }
                    continue;
                }

                let tv = std::time::Instant::now();
                let pred = self.step_m1(next_tok, pos)?;
                let elapsed = tv.elapsed().as_secs_f64();
                stats.verify_secs += elapsed;
                stats.rounds += 1;
                drafter.push_committed(&[next_tok]);
                gov.record_plain_step(elapsed * 1e3);
                pos += 1;
                emitted += 1;
                next_tok = pred;
                if !sink(next_tok) {
                    break;
                }
            }
            let _ = self.save_generation_prefix();
            return Ok(stats);
        }

        while emitted < max_new && pos < self.ctx_cap {
            let tv = std::time::Instant::now();
            if let Some((cfg, seed)) = sampling {
                self.advance_m1(next_tok, pos, Head::LastLogits)?;
                if use_gpu_sample {
                    next_tok = self.sample_logits_rows_gpu(
                        self.scratch.d_logits.ptr(),
                        1,
                        cfg,
                        seed,
                        emitted,
                    )?[0];
                } else {
                    self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                    next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
                }
            } else {
                next_tok = self.step_m1(next_tok, pos)?;
            }
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            emitted += 1;
            if !sink(next_tok) {
                break;
            }
        }
        let _ = self.save_generation_prefix();
        Ok(stats)
    }

    fn write_frame_tree(&self, pos0: usize, tree: &DraftTree) -> Result<()> {
        let mut fr = [0u32; 56];
        fr[0] = pos0 as u32;
        fr[1] = self.live_slot as u32;
        fr[2] = self.n_state_slots as u32;
        fr[3] = 2u32 | 8u32; // read-only scratch + tree mode
        for i in 0..16 {
            fr[4 + i] = tree.parent[i] as u32;
            fr[20 + i] = tree.depth[i];
            fr[36 + i] = tree.anc_mask[i];
        }
        fr[52] = tree.save_mask;
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)
    }

    /// Read-only target verification over an arbitrary 2..=16-node draft tree (`Q35Arena::C1Tree`).
    /// Returns target argmax `preds[0..m]` for every tree node (exact per-ancestor GDN + conv1d + RoPE + KV mask).
    fn verify_dflash_tree(&mut self, tree: &DraftTree, pos0: usize) -> Result<Vec<u32>> {
        let m = tree.tokens.len();
        ensure!((2..=16).contains(&m), "verify_dflash_tree m={m} out of 2..=16");
        ensure!(pos0 + m <= self.ctx_cap, "verify_dflash_tree exceeds ctx_cap");
        self.ctx.bind()?;
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&tree.tokens), &self.stream)?;
        self.write_frame_tree(pos0, tree)?;
        let use_graph = std::env::var("QWEN35_NO_GRAPH").ok().as_deref() != Some("1")
            && self.moe_stream.is_none();
        if use_graph {
            let cached = self.dflash.as_ref().unwrap().verify_tree_graphs.contains_key(&m);
            if !cached {
                let cap = crate::runtime::Graph::begin_capture_relaxed(&self.stream)?;
                self.launch_trunk_body_ex(m, Head::VerifyAll, false, false, true, true, Q35Arena::C1Tree)?;
                let ge = cap.end()?.instantiate(0)?;
                ge.upload(&self.stream)?;
                self.dflash.as_mut().unwrap().verify_tree_graphs.insert(m, ge);
            }
            let ge = self.dflash.as_ref().unwrap().verify_tree_graphs.get(&m).unwrap();
            ge.launch(&self.stream)?;
        } else {
            self.launch_trunk_body_ex(m, Head::VerifyAll, false, false, true, true, Q35Arena::C1Tree)?;
        }
        self.last_head_row0 = 0;
        self.stream.synchronize()?;
        let mut out = vec![0u32; m];
        if m > 4 {
            let df = self.dflash.as_ref().unwrap();
            df.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        } else {
            self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        }
        Ok(out)
    }

    /// Commit winning tree path `path[0..eff_keep]` (`path[0] == 0`, strictly increasing):
    /// 1. Compacts Attention KV `pos0 + path[r] -> pos0 + r` across all QSA layers.
    /// 2. Replays GDN + conv1d state along `path[0..eff_keep]` into `live_slot`.
    /// 3. Commits DFlash taps and updates dynamic shortlist for `accepted_toks[0..eff_keep]`.
    fn commit_dflash_tree_path(&mut self, pos0: usize, path: &[usize], accepted_toks: &[u32]) -> Result<()> {
        let eff_keep = path.len();
        ensure!(eff_keep >= 1 && eff_keep == accepted_toks.len(), "invalid tree commit path");
        let need_compact = eff_keep > 1 && path.iter().enumerate().any(|(r, &n)| r != n);
        if need_compact {
            let mut path_i32 = [0i32; 16];
            for (r, &n) in path.iter().enumerate() {
                path_i32[r] = n as i32;
            }
            let path_ptr = {
                let df = self.dflash.as_ref().context("DFlash not attached")?;
                df.d_tree_path.write_async(0, bytemuck::cast_slice(&path_i32[..eff_keep]), &self.stream)?;
                df.d_tree_path.ptr()
            };
            self.write_frame_1d(pos0, 0)?;
            let n_qsa = self
                .weights
                .layers
                .iter()
                .filter(|l| !matches!(l.attn, DevQ35Attn::Gdn { .. }))
                .count() as i32;
            let mut qa = Q4QsaArgs {
                kv_cache: self.d_kv_cache.ptr(),
                frame: self.scratch.d_frame.ptr(),
                m: eff_keep as i32,
                layer: n_qsa,
                ctx: self.ctx_cap as i32,
                n_kv: self.local_cfg.head_count_kv as i32,
                split_k_and_flags: if self.kv_q8 { 0x10000 } else { 0 },
                row_slot: path_ptr,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "q4_qsa_commit_tree_kv",
                    &LaunchConfig::new([n_qsa as u32, 1, 1], [256, 1, 1], &self.stream),
                    &mut qa,
                )?;
            }
        }
        if need_compact {
            self.replay_gdn_tree_path(pos0, path)?;
        } else {
            self.replay_gdn_accepted(pos0, eff_keep)?;
        }
        {
            let head_wo = &self.weights.w_output;
            if let Some(df_st) = &mut self.dflash {
                if let Some(df) = &mut df_st.dflash {
                    let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                    df.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w_out, accepted_toks)?;
                    if need_compact {
                        for (r, &node) in path.iter().enumerate() {
                            df.commit_taps_async(&self.kernels, &self.stream, pos0 + r, node, 1)?;
                        }
                    } else {
                        df.commit_taps_async(&self.kernels, &self.stream, pos0, 0, eff_keep)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn replay_gdn_tree_path(&mut self, pos0: usize, path: &[usize]) -> Result<()> {
        let n_keep = path.len();
        if n_keep == 0 {
            return Ok(());
        }
        let df = self.dflash.as_ref().context("DFlash not attached")?;
        let max_b = df.max_b;
        let qkv_rb = df.qkv_row_bytes;
        let ba_rb = df.ba_row_bytes;
        let rqkv_ptr = df.d_replay_qkv.ptr();
        let rba_ptr = df.d_replay_ba.ptr();
        let nk = self.local_cfg.n_group as usize;
        let nv = self.local_cfg.dt_rank as usize;
        let cd = self.local_cfg.conv_dim();
        let n_gdn = self.full_cfg.n_gdn_layers() as i32;
        let eps = self.full_cfg.rms_eps;
        let fp16_flag = if self.gdn_fp16 { 0x20000 } else { 0 };

        let path_ptr = df.d_tree_path.ptr();
        let qkv_floats = qkv_rb / 4;

        self.write_frame_1d(pos0, 0)?;
        for lw in &self.weights.layers {
            if let DevQ35Attn::Gdn { gdn_idx, w_qkvz, w_ba, conv_w, ssm_dt, ssm_a, ssm_norm, .. } = &lw.attn {
                let gi = *gdn_idx as usize;
                let split_qkvz = matches!(w_qkvz, DevQ35GdnQkvz::Split { .. });
                let split_ba = matches!(w_ba, DevQ35GdnBa::Split { .. });
                let qkv_src = rqkv_ptr + (gi * max_b * qkv_rb) as u64;
                let ba_src = rba_ptr + (gi * max_b * ba_rb) as u64;

                let mut gath = Q4GdnArgs {
                    qkvz: qkv_src,
                    qkv_silu: self.scratch.d_qkv.ptr(),
                    ba: ba_src,
                    gb: self.scratch.d_ba.ptr(),
                    m: n_keep as i32,
                    gdn_idx: max_b as i32,
                    n_v_heads: nv as i32,
                    d_state: (qkv_floats as i32) | if split_ba { 0x10000 } else { 0 },
                    row_slot: path_ptr,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch(
                        "q4_gdn_gather_replay_path",
                        &LaunchConfig::new([n_keep as u32, 1, 1], [256, 1, 1], &self.stream),
                        &mut gath,
                    )?;
                }
                let mut ga = Q4GdnArgs {
                    qkvz: self.scratch.d_qkv.ptr(),
                    ba: self.scratch.d_ba.ptr(),
                    conv_w: conv_w.ptr(),
                    conv_state: self.d_conv_state.ptr(),
                    qkv_silu: self.scratch.d_qkv_silu.ptr(),
                    ssm_dt: ssm_dt.ptr(),
                    ssm_a: ssm_a.ptr(),
                    gb: self.scratch.d_gb.ptr(),
                    gdn_state: self.d_gdn_state.ptr(),
                    delta_out: self.scratch.d_delta_out.ptr(),
                    ssm_norm: ssm_norm.ptr(),
                    out_bf16: self.scratch.d_gdn_bf16.ptr(),
                    out_q8: self.scratch.d_gdn_q8.ptr(),
                    out_ds: self.scratch.d_gdn_ds.ptr(),
                    frame: self.scratch.d_frame.ptr(),
                    m: n_keep as i32,
                    gdn_idx: gi as i32,
                    n_gdn,
                    n_k_heads: nk as i32,
                    n_v_heads: nv as i32,
                    d_state: 128 | if split_qkvz { 0x10000 } else { 0 },
                    eps,
                    flags: 0,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                    ga.d_state = 128 | if split_ba { 0x10000 } else { 0 };
                    self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, n_keep as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    ga.d_state = 128 | fp16_flag;
                    self.kernels.launch("q4_gdn_state_step_256", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                }
            }
        }
        Ok(())
    }

    /// Lockstep `TP=2` greedy DFlash / DFlash-2 speculative decoding with calibrated best-first tree
    /// support (`LUNATIC_Q35_TREE=4` default, `0` = linear chain). Rank 0 owns `DFlashCuda` and
    /// broadcasts either linear batches or DFS-ordered trees via `TpQ35TreeSync`; Rank 1 mirrors
    /// verification, KV compaction, and GDN replay in exact lockstep.
    pub fn generate_stream_dflash_tree_synced(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        tree_sync: (&TpQ35TreeSync, bool),
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let (sync, is_leader) = tree_sync;
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut next_tok = self.prefill(prompt, false)?;
        let _ = self.save_generation_prefix();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 {
            if is_leader {
                sync.abort();
            }
            return Ok(stats);
        }
        if is_leader && !sink(next_tok) {
            sync.abort();
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let mut round = 0u64;

        if is_leader {
            let e = self.full_cfg.n_embd as usize;
            let cfg_bs = self
                .dflash
                .as_ref()
                .and_then(|d| d.dflash.as_ref())
                .context("Qwen35 DFlash not attached")?
                .cfg
                .block_size;
            let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg_bs)
                .clamp(2, cfg_bs.min(16));
            let tree_max_br = if self.mrope_delta == 0
                && self.dflash.as_ref().is_some_and(|d| d.d_tree_gdn_scratch.is_some())
            {
                q35_tree_max_branches()
            } else {
                0
            };
            let p_min_lin: f32 = std::env::var("LUNATIC_DFLASH_PMIN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(if cfg_bs > 8 { 0.25 } else { 0.0 });

            let mut sent_done = false;
            while emitted < max_new && pos < self.ctx_cap {
                round += 1;
                let rem_ctx = self.ctx_cap - pos;
                let rem_gen = max_new - emitted;
                let block_len = req_bs.min(rem_ctx).min(if tree_max_br >= 2 { 16 } else { rem_gen + 1 });
                if block_len < 2 || rem_gen == 0 {
                    sync.publish_step(round, Q35TreeStepMsg::M1(next_tok));
                    let tv = std::time::Instant::now();
                    next_tok = self.step_m1(next_tok, pos)?;
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                    emitted += 1;
                    let done = !sink(next_tok) || emitted >= max_new || pos >= self.ctx_cap;
                    sync.publish_post(
                        round,
                        Q35TreePostMsg {
                            path: vec![0],
                            acc_toks: vec![next_tok],
                            is_linear_full: false,
                            done,
                        },
                    );
                    if done {
                        sent_done = true;
                        break;
                    }
                    continue;
                }

                let td = std::time::Instant::now();
                let anc_ptr = self.weights.embed_w.ptr() + (next_tok as u64) * (e as u64) * 2;
                let (prop, sel_parents) = {
                    let head_wo = &self.weights.w_output;
                    let df_st = self.dflash.as_mut().unwrap();
                    let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                    if tree_max_br >= 2 {
                        df_st.dflash.as_mut().unwrap().propose_block_tree(
                            &self.kernels,
                            &self.stream,
                            None,
                            w_out,
                            next_tok,
                            Some((anc_ptr, true)),
                            pos,
                            block_len,
                        )?
                    } else {
                        let p = df_st.dflash.as_mut().unwrap().propose_block(
                            &self.kernels,
                            &self.stream,
                            None,
                            w_out,
                            next_tok,
                            Some((anc_ptr, true)),
                            pos,
                            block_len,
                        )?;
                        (p, None)
                    }
                };
                stats.draft_secs += td.elapsed().as_secs_f64();

                let (tree, is_linear) = if tree_max_br >= 2 {
                    let t = if let Some(ref sp) = sel_parents {
                        build_q35_tree_from_selector_parents(next_tok, &prop.tokens, sp, block_len)
                    } else {
                        build_q35_best_first_tree(next_tok, &prop, block_len, rem_gen, tree_max_br)
                    };
                    let lin = t.save_mask == 0;
                    (t, lin)
                } else {
                    let d_use = if p_min_lin > 0.0 {
                        prop.p1.iter().take_while(|&&p| p >= p_min_lin).count().max(1)
                    } else {
                        prop.tokens.len()
                    };
                    let mut tokens = Vec::with_capacity(1 + d_use);
                    tokens.push(next_tok);
                    tokens.extend_from_slice(&prop.tokens[..d_use]);
                    let mut parent = [-1i32; 16];
                    let mut depth = [0u32; 16];
                    let mut anc_mask = [0u32; 16];
                    anc_mask[0] = 1u32;
                    for i in 1..tokens.len() {
                        parent[i] = (i - 1) as i32;
                        depth[i] = i as u32;
                        anc_mask[i] = anc_mask[i - 1] | (1u32 << i);
                    }
                    (DraftTree { tokens, parent, depth, anc_mask, save_mask: 0 }, true)
                };

                if is_linear {
                    sync.publish_step(round, Q35TreeStepMsg::Linear(tree.tokens.clone()));
                } else {
                    sync.publish_step(round, Q35TreeStepMsg::Tree(tree.clone()));
                }

                let tv = std::time::Instant::now();
                let preds = if is_linear {
                    self.verify_dflash(&tree.tokens, pos)?
                } else {
                    self.verify_dflash_tree(&tree, pos)?
                };
                stats.verify_secs += tv.elapsed().as_secs_f64();

                let mut path = Vec::with_capacity(16);
                let mut acc_toks = Vec::with_capacity(16);
                let mut cur = 0usize;
                path.push(0);
                acc_toks.push(tree.tokens[0]);
                let bonus = loop {
                    let target_tok = preds[cur];
                    let next_child = (cur + 1..tree.tokens.len())
                        .find(|&c| tree.parent[c] == cur as i32 && tree.tokens[c] == target_tok);
                    if let Some(c) = next_child {
                        path.push(c);
                        acc_toks.push(target_tok);
                        cur = c;
                    } else {
                        break target_tok;
                    }
                };
                let n_acc = path.len() - 1;

                let mut stopped_at: Option<usize> = None;
                for (j, &dt) in acc_toks[1..].iter().enumerate() {
                    emitted += 1;
                    if !sink(dt) || emitted >= max_new {
                        stopped_at = Some(j + 1);
                        break;
                    }
                }
                let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                let is_linear_full = is_linear && eff_keep == tree.tokens.len();
                let done = if stopped_at.is_some() || emitted >= max_new {
                    true
                } else {
                    emitted += 1;
                    next_tok = bonus;
                    !sink(bonus) || emitted >= max_new || pos + eff_keep >= self.ctx_cap
                };
                sync.publish_post(
                    round,
                    Q35TreePostMsg {
                        path: path[..eff_keep].to_vec(),
                        acc_toks: acc_toks[..eff_keep].to_vec(),
                        is_linear_full,
                        done,
                    },
                );
                if is_linear_full {
                    self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                    let head_wo = &self.weights.w_output;
                    if let Some(df_st) = &mut self.dflash {
                        if let Some(df) = &mut df_st.dflash {
                            let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                            df.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w_out, &acc_toks[..eff_keep])?;
                            df.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                        }
                    }
                } else {
                    self.commit_dflash_tree_path(pos, &path[..eff_keep], &acc_toks[..eff_keep])?;
                }
                self.record_kv_written(pos, &acc_toks[..eff_keep]);
                self.tok_hist.extend_from_slice(&acc_toks[..eff_keep]);
                stats.rounds += 1;
                stats.drafted += tree.tokens.len() - 1;
                stats.accepted += n_acc;
                pos += eff_keep;
                if done {
                    sent_done = true;
                    break;
                }
            }
            if !sent_done {
                sync.abort();
            }
        } else {
            loop {
                round += 1;
                let Some(step) = sync.wait_step(round) else {
                    break;
                };
                match step {
                    Q35TreeStepMsg::M1(tok) => {
                        let _ = self.step_m1(tok, pos)?;
                        pos += 1;
                        let Some(post) = sync.wait_post(round) else { break };
                        if post.done {
                            break;
                        }
                        continue;
                    }
                    Q35TreeStepMsg::Linear(toks) => {
                        let _ = self.verify_dflash(&toks, pos)?;
                    }
                    Q35TreeStepMsg::Tree(tree) => {
                        let _ = self.verify_dflash_tree(&tree, pos)?;
                    }
                }
                let Some(post) = sync.wait_post(round) else {
                    break;
                };
                if post.is_linear_full {
                    self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                } else {
                    self.commit_dflash_tree_path(pos, &post.path, &post.acc_toks)?;
                }
                self.record_kv_written(pos, &post.acc_toks);
                self.tok_hist.extend_from_slice(&post.acc_toks);
                pos += post.path.len();
                if post.done {
                    break;
                }
            }
        }

        let _ = self.save_generation_prefix();
        Ok(stats)
    }

    /// Lockstep `TP=2` greedy DFlash / DFlash-2 speculative decoding: Rank 0 (`is_leader == true`)
    /// owns `DFlashCuda` and broadcasts draft batches & commit lengths via `TpDraftSync`;
    /// Rank 1 (`is_leader == false`) mirrors trunk verification and GDN replay in exact lockstep.
    pub fn generate_stream_dflash_synced(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        draft_sync: (&crate::qwen4::TpDraftSync, bool),
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_dflash_synced_ex(prompt, max_new, None, draft_sync, sink)
    }

    /// Lockstep `TP=2` greedy (`sample == None`) or exact point-mass rejection-sampled (`T > 0`)
    /// DFlash / DFlash-2 speculative decoding over `TpDraftSync`.
    pub fn generate_stream_dflash_synced_ex(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        draft_sync: (&crate::qwen4::TpDraftSync, bool),
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let (sync, is_leader) = draft_sync;
        let sampling = sample.filter(|(c, _)| c.temp > 0.0);
        let mut rng = sampling.map_or(1u64, |(_, s)| s.max(1));
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut next_tok = self.prefill(prompt, false)?;
        if let Some((cfg, _)) = sampling {
            if is_leader {
                let mut full = self.read_local_logits()?;
                let Some(l1) = sync.wait_peer_logits(1) else {
                    return Ok(stats);
                };
                full.extend_from_slice(&l1);
                full.truncate(self.full_cfg.vocab_size as usize);
                next_tok = crate::runner::sample_host_logits(&full, cfg, &mut rng);
            } else {
                let l1 = self.read_local_logits()?;
                sync.publish_peer_logits(1, l1);
            }
        }
        let _ = self.save_generation_prefix();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 {
            if is_leader {
                sync.abort();
            }
            return Ok(stats);
        }
        if is_leader && !sink(next_tok) {
            sync.abort();
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let mut round = 1u64; // round 1 reserved for prefill peer logits

        if is_leader {
            let e = self.full_cfg.n_embd as usize;
            let lv = self.weights.local_vocab;
            let full_v = self.full_cfg.vocab_size as usize;
            let cfg_bs = self
                .dflash
                .as_ref()
                .and_then(|d| d.dflash.as_ref())
                .context("Qwen35 DFlash not attached")?
                .cfg
                .block_size;
            let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg_bs)
                .clamp(2, cfg_bs);
            let p_min: f32 = std::env::var("LUNATIC_DFLASH_PMIN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(if cfg_bs > 8 { 0.25 } else { 0.0 });
            let mut row_buf = if sampling.is_some() { Vec::with_capacity(full_v) } else { Vec::new() };

            let mut sent_done = false;
            while emitted < max_new && pos < self.ctx_cap {
                round += 1;
                let rem_ctx = self.ctx_cap - pos;
                let rem_gen = max_new - emitted;
                let block_len = req_bs.min(rem_ctx).min(rem_gen + 1);
                if block_len < 2 {
                    sync.publish_batch(round, 1, 0, &[next_tok]);
                    let tv = std::time::Instant::now();
                    if let Some((cfg, _)) = sampling {
                        self.advance_m1(next_tok, pos, Head::LastLogits)?;
                        let mut full = self.read_local_logits()?;
                        let Some(l1) = sync.wait_peer_logits(round) else {
                            break;
                        };
                        full.extend_from_slice(&l1);
                        full.truncate(full_v);
                        next_tok = crate::runner::sample_host_logits(&full, cfg, &mut rng);
                    } else {
                        next_tok = self.step_m1(next_tok, pos)?;
                    }
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                    emitted += 1;
                    let stop = !sink(next_tok) || emitted >= max_new || pos >= self.ctx_cap;
                    sync.publish_post(round, 1, next_tok as usize, stop);
                    if stop {
                        sent_done = true;
                        break;
                    }
                    continue;
                }

                let td = std::time::Instant::now();
                let anc_ptr = self.weights.embed_w.ptr() + (next_tok as u64) * (e as u64) * 2;
                let prop = {
                    let head_wo = &self.weights.w_output;
                    let df_st = self.dflash.as_mut().unwrap();
                    let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                    df_st.dflash.as_mut().unwrap().propose_block(
                        &self.kernels,
                        &self.stream,
                        None,
                        w_out,
                        next_tok,
                        Some((anc_ptr, true)),
                        pos,
                        block_len,
                    )?
                };
                stats.draft_secs += td.elapsed().as_secs_f64();

                let d_use = if p_min > 0.0 {
                    prop.p1.iter().take_while(|&&p| p >= p_min).count().max(1)
                } else {
                    prop.tokens.len()
                };
                let mut batch = Vec::with_capacity(1 + d_use);
                batch.push(next_tok);
                batch.extend_from_slice(&prop.tokens[..d_use]);

                sync.publish_batch(round, batch.len(), d_use, &batch);

                let tv = std::time::Instant::now();
                let (n_acc, bonus) = if let Some((cfg, _)) = sampling {
                    let l0 = self.verify_dflash_local_logits(&batch, pos)?;
                    let Some(l1) = sync.wait_peer_logits(round) else {
                        break;
                    };
                    let lv1 = l1.len() / batch.len();
                    let mut acc = 0usize;
                    let mut bon = 0u32;
                    let mut rejected = false;
                    for j in 0..d_use {
                        row_buf.clear();
                        row_buf.extend_from_slice(&l0[j * lv..(j + 1) * lv]);
                        row_buf.extend_from_slice(&l1[j * lv1..(j + 1) * lv1]);
                        row_buf.truncate(full_v);
                        let (ok, tok) = crate::runner::accept_or_resample_host(&row_buf, batch[j + 1], cfg, &mut rng);
                        if ok {
                            acc += 1;
                        } else {
                            bon = tok;
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected {
                        row_buf.clear();
                        row_buf.extend_from_slice(&l0[d_use * lv..(d_use + 1) * lv]);
                        row_buf.extend_from_slice(&l1[d_use * lv1..(d_use + 1) * lv1]);
                        row_buf.truncate(full_v);
                        bon = crate::runner::sample_host_logits(&row_buf, cfg, &mut rng);
                    }
                    (acc, bon)
                } else {
                    let preds = self.verify_dflash(&batch, pos)?;
                    let acc = (0..d_use).take_while(|&j| preds[j] == batch[j + 1]).count();
                    (acc, preds[acc])
                };
                stats.verify_secs += tv.elapsed().as_secs_f64();

                let mut stopped_at: Option<usize> = None;
                for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                    emitted += 1;
                    if !sink(dt) || emitted >= max_new {
                        stopped_at = Some(j + 1);
                        break;
                    }
                }
                let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                if eff_keep == batch.len() {
                    self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                } else {
                    self.replay_gdn_accepted(pos, eff_keep)?;
                }
                {
                    let head_wo = &self.weights.w_output;
                    if let Some(df_st) = &mut self.dflash {
                        if let Some(df) = &mut df_st.dflash {
                            let w_out = df_st.dflash_w_out.as_ref().unwrap_or(head_wo);
                            df.ensure_shortlist_tokens_async(
                                &self.kernels,
                                &self.stream,
                                w_out,
                                &batch[..eff_keep],
                            )?;
                            df.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                        }
                    }
                }
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                stats.rounds += 1;
                stats.drafted += d_use;
                stats.accepted += n_acc;
                pos += eff_keep;

                let done = if stopped_at.is_some() || emitted >= max_new {
                    true
                } else {
                    emitted += 1;
                    next_tok = bonus;
                    !sink(bonus) || emitted >= max_new || pos >= self.ctx_cap
                };
                sync.publish_post(round, eff_keep, bonus as usize, done);
                if done {
                    sent_done = true;
                    break;
                }
            }
            if !sent_done {
                sync.abort();
            }
        } else {
            let mut batch = [0u32; 16];
            loop {
                round += 1;
                let Some((verify_m, _d_use)) = sync.wait_batch(round, &mut batch) else {
                    break;
                };
                if verify_m == 1 {
                    if sampling.is_some() {
                        self.advance_m1(batch[0], pos, Head::LastLogits)?;
                        let l1 = self.read_local_logits()?;
                        sync.publish_peer_logits(round, l1);
                    } else {
                        let _ = self.step_m1(batch[0], pos)?;
                    }
                    pos += 1;
                    let Some((_keep, _bonus, done)) = sync.wait_post(round) else {
                        break;
                    };
                    if done {
                        break;
                    }
                    continue;
                }
                if sampling.is_some() {
                    let l1 = self.verify_dflash_local_logits(&batch[..verify_m], pos)?;
                    sync.publish_peer_logits(round, l1);
                } else {
                    let _ = self.verify_dflash(&batch[..verify_m], pos)?;
                }
                let Some((eff_keep, _bonus, done)) = sync.wait_post(round) else {
                    break;
                };
                if eff_keep == verify_m {
                    self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                } else {
                    self.replay_gdn_accepted(pos, eff_keep)?;
                }
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                pos += eff_keep;
                if done {
                    break;
                }
            }
        }

        let _ = self.save_generation_prefix();
        Ok(stats)
    }

    /// Lockstep `TP=2` greedy `BurstEdit` / `"prediction"` speculative decoding:
    /// Rank 0 (`is_leader == true`) owns `ShadowBurstDrafter` + `SpecGovernor` and broadcasts
    /// proposed bursts & commit lengths via `TpDraftSync`; Rank 1 mirrors trunk verification
    /// and GDN/KV bookkeeping in exact lockstep.
    pub fn generate_stream_burst_synced(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        draft_sync: (&crate::qwen4::TpDraftSync, bool),
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let (sync, is_leader) = draft_sync;
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut next_tok = self.prefill(prompt, false)?;
        let _ = self.save_generation_prefix();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 {
            if is_leader {
                sync.abort();
            }
            return Ok(stats);
        }
        if is_leader && !sink(next_tok) {
            sync.abort();
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let mut round = 0u64;

        if is_leader {
            let mut drafter = model::burst_draft::ShadowBurstDrafter::new(
                &self.tok_hist,
                prediction_tokens,
                shadow_views,
            );
            let mut gov = model::burst_draft::SpecGovernor::new();
            let mut sent_done = false;
            while emitted < max_new && pos < self.ctx_cap {
                round += 1;
                let cap = crate::host::max_burst_draft_tokens(emitted, max_new, pos, self.ctx_cap);
                if let Some(prop) = (cap > 0)
                    .then(|| drafter.propose(next_tok, cap))
                    .flatten()
                    .filter(|p| gov.allow_spec(p))
                {
                    let n_draft = prop.tokens.len().min(Q35_STATE_SLOTS - 1);
                    let mut batch = Vec::with_capacity(1 + n_draft);
                    batch.push(next_tok);
                    batch.extend_from_slice(&prop.tokens[..n_draft]);
                    sync.publish_batch(round, batch.len(), n_draft, &batch);

                    let tv = std::time::Instant::now();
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
                        emitted += 1;
                        if !sink(dt) {
                            stopped_at = Some(j + 1);
                            break;
                        }
                    }
                    let eff_keep = stopped_at.unwrap_or(n_acc + 1);
                    self.live_slot = (self.live_slot + eff_keep) % self.n_state_slots;
                    self.record_kv_written(pos, &batch[..eff_keep]);
                    self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                    pos += eff_keep;
                    drafter.record_outcome(&prop, n_acc, bonus);
                    drafter.push_committed(&batch[..eff_keep]);
                    gov.record_spec_step(elapsed * 1e3, eff_keep);

                    let done = if stopped_at.is_some() || emitted >= max_new {
                        true
                    } else {
                        emitted += 1;
                        next_tok = bonus;
                        !sink(bonus) || emitted >= max_new || pos >= self.ctx_cap
                    };
                    sync.publish_post(round, eff_keep, bonus as usize, done);
                    if done {
                        sent_done = true;
                        break;
                    }
                    continue;
                }

                sync.publish_batch(round, 1, 0, &[next_tok]);
                let tv = std::time::Instant::now();
                let pred = self.step_m1(next_tok, pos)?;
                let elapsed = tv.elapsed().as_secs_f64();
                stats.verify_secs += elapsed;
                stats.rounds += 1;
                drafter.push_committed(&[next_tok]);
                gov.record_plain_step(elapsed * 1e3);
                pos += 1;
                emitted += 1;
                next_tok = pred;
                let done = !sink(next_tok) || emitted >= max_new || pos >= self.ctx_cap;
                sync.publish_post(round, 1, next_tok as usize, done);
                if done {
                    sent_done = true;
                    break;
                }
            }
            if !sent_done {
                sync.abort();
            }
        } else {
            let mut batch = [0u32; 16];
            loop {
                round += 1;
                let Some((verify_m, _d_use)) = sync.wait_batch(round, &mut batch) else {
                    break;
                };
                if verify_m == 1 {
                    let _ = self.step_m1(batch[0], pos)?;
                    pos += 1;
                    let Some((_keep, _bonus, done)) = sync.wait_post(round) else {
                        break;
                    };
                    if done {
                        break;
                    }
                    continue;
                }
                let _ = self.verify_batch(&batch[..verify_m], pos)?;
                let Some((eff_keep, _bonus, done)) = sync.wait_post(round) else {
                    break;
                };
                self.live_slot = (self.live_slot + eff_keep) % self.n_state_slots;
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                pos += eff_keep;
                if done {
                    break;
                }
            }
        }

        let _ = self.save_generation_prefix();
        Ok(stats)
    }

    pub fn generate_stream_mtp(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        if !self.has_mtp
            || n_draft == 0
            || self.dflash.is_some()
            || !(self.tok_hist.is_empty() || self.mtp_kv_len + 1 == self.tok_hist.len())
        {
            return self.generate_stream(prompt, max_new, None, sink);
        }
        let nd = n_draft.min(1); // clean exact 1-draft verified loop (zero chain drift!)
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut cur_tok = self.prefill(prompt, true)?;
        let _ = self.save_generation_prefix();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let e = self.full_cfg.n_embd as usize;
        let mut emitted = 0usize;
        if !sink(cur_tok) {
            return Ok(stats);
        }
        emitted += 1;
        if emitted >= max_new || self.tok_hist.len() >= self.ctx_cap {
            return Ok(stats);
        }

        // Draft d1 from `(cur_tok, last_h)` at `pos = tok_hist.len() - 1`
        let td0 = std::time::Instant::now();
        let mut draft_tok = self.run_mtp_step(cur_tok, self.scratch.d_mtp_last_h.ptr(), self.tok_hist.len() - 1, true)?;
        stats.draft_secs += td0.elapsed().as_secs_f64();

        while emitted < max_new && self.tok_hist.len() + 2 <= self.ctx_cap {
            let pos0 = self.tok_hist.len();
            let batch = [cur_tok, draft_tok];
            let tv = std::time::Instant::now();
            let preds = self.verify_batch(&batch, pos0)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.drafted += nd;

            let accepted = preds[0] == draft_tok;
            let k_keep = if accepted { 2usize } else { 1usize };
            self.live_slot = (self.live_slot + k_keep) % Q35_STATE_SLOTS;
            self.record_kv_written(pos0, &batch[..k_keep]);
            self.tok_hist.extend_from_slice(&batch[..k_keep]);

            if accepted {
                stats.accepted += 1;
                if !sink(draft_tok) {
                    break;
                }
                emitted += 1;
                if emitted >= max_new {
                    break;
                }
                let bonus = preds[1];
                if !sink(bonus) {
                    break;
                }
                emitted += 1;
                cur_tok = bonus;
                if emitted >= max_new || self.tok_hist.len() + 2 > self.ctx_cap {
                    break;
                }
                // Advance MTP KV for accepted `draft_tok` (at pos0) and draft from `bonus` (at pos0+1)
                let td = std::time::Instant::now();
                let _ = self.run_mtp_step(draft_tok, self.scratch.d_mtp_last_h.ptr(), pos0, false)?;
                let h1_ptr = self.scratch.d_mtp_last_h.ptr() + (e * 4) as u64;
                draft_tok = self.run_mtp_step(cur_tok, h1_ptr, pos0 + 1, true)?;
                stats.draft_secs += td.elapsed().as_secs_f64();
            } else {
                cur_tok = preds[0];
                if !sink(cur_tok) {
                    break;
                }
                emitted += 1;
                if emitted >= max_new || self.tok_hist.len() + 2 > self.ctx_cap {
                    break;
                }
                let td = std::time::Instant::now();
                draft_tok = self.run_mtp_step(cur_tok, self.scratch.d_mtp_last_h.ptr(), pos0, true)?;
                stats.draft_secs += td.elapsed().as_secs_f64();
            }
        }
        // Close the deferred MTP boundary pair before snapshotting: when the loop exits right after a
        // verify (max_new / sink stop / ctx cap), the last primed slot is `len - 3` and the pair
        // `(tok[len - 1], h[len - 2])` for slot `len - 2` has not been written (`mtp_kv_len + 2 == len`).
        // `d_mtp_last_h` row 0 holds `h[len - 2]` from that verify, so priming it here restores the
        // `mtp_kv_len == len - 1` invariant `save_prefix_ckpt` / restore rely on, keeping the
        // conversation anchor MTP-valid for the next turn instead of forcing a cold prefill.
        let len = self.tok_hist.len();
        if self.has_mtp && len >= 2 && self.mtp_kv_len + 2 == len {
            let tok_next = self.tok_hist[len - 1];
            if let Ok(t) = self.run_mtp_step(tok_next, self.scratch.d_mtp_last_h.ptr(), len - 2, false) {
                let _ = t;
            }
        }
        let _ = self.save_generation_prefix();
        Ok(stats)
    }

    // MTP verifies multiple rows without tracking the completion's distinct emitted IDs.
    pub(crate) fn can_sample_mtp(cfg: &CudaSampleCfg) -> bool {
        !cfg.is_greedy() && !cfg.has_presence_penalty()
    }

    pub fn generate_stream_mtp_sampled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let Some((cfg, seed)) = sample.filter(|(cfg, _)| !cfg.is_greedy()) else {
            return self.generate_stream_mtp(prompt, max_new, n_draft, sink);
        };
        if !Self::can_sample_mtp(cfg)
            || !self.has_mtp
            || n_draft == 0
            || self.tp_ep.is_some()
            || self.dflash.is_some()
            || !(self.tok_hist.is_empty() || self.mtp_kv_len + 1 == self.tok_hist.len())
        {
            return self.generate_stream_with_burst(prompt, max_new, sample, None, &[], sink);
        }
        let nd = n_draft.min(1);
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut cur_tok = self.prefill_row_sampled(prompt, true, cfg, seed)?;
        let _ = self.save_generation_prefix();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let e = self.full_cfg.n_embd as usize;
        let mut emitted = 0usize;
        if !sink(cur_tok) {
            return Ok(stats);
        }
        emitted += 1;
        if emitted >= max_new || self.tok_hist.len() >= self.ctx_cap {
            return Ok(stats);
        }

        let td0 = std::time::Instant::now();
        let mut draft_tok = self.run_mtp_step(cur_tok, self.scratch.d_mtp_last_h.ptr(), self.tok_hist.len() - 1, true)?;
        stats.draft_secs += td0.elapsed().as_secs_f64();

        while emitted < max_new && self.tok_hist.len() + 2 <= self.ctx_cap {
            let pos0 = self.tok_hist.len();
            let batch = [cur_tok, draft_tok];
            let tv = std::time::Instant::now();
            let preds = self.verify_batch_sampled(&batch, pos0, cfg, seed, emitted)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.drafted += nd;

            let accepted = preds[0] == draft_tok;
            let k_keep = if accepted { 2usize } else { 1usize };
            self.live_slot = (self.live_slot + k_keep) % Q35_STATE_SLOTS;
            self.record_kv_written(pos0, &batch[..k_keep]);
            self.tok_hist.extend_from_slice(&batch[..k_keep]);

            if accepted {
                stats.accepted += 1;
                if !sink(draft_tok) {
                    break;
                }
                emitted += 1;
                if emitted >= max_new {
                    break;
                }
                let bonus = preds[1];
                if !sink(bonus) {
                    break;
                }
                emitted += 1;
                cur_tok = bonus;
                if emitted >= max_new || self.tok_hist.len() + 2 > self.ctx_cap {
                    break;
                }
                let td = std::time::Instant::now();
                let _ = self.run_mtp_step(draft_tok, self.scratch.d_mtp_last_h.ptr(), pos0, false)?;
                let h1_ptr = self.scratch.d_mtp_last_h.ptr() + (e * 4) as u64;
                draft_tok = self.run_mtp_step(cur_tok, h1_ptr, pos0 + 1, true)?;
                stats.draft_secs += td.elapsed().as_secs_f64();
            } else {
                cur_tok = preds[0];
                if !sink(cur_tok) {
                    break;
                }
                emitted += 1;
                if emitted >= max_new || self.tok_hist.len() + 2 > self.ctx_cap {
                    break;
                }
                let td = std::time::Instant::now();
                draft_tok = self.run_mtp_step(cur_tok, self.scratch.d_mtp_last_h.ptr(), pos0, true)?;
                stats.draft_secs += td.elapsed().as_secs_f64();
            }
        }
        let _ = self.save_generation_prefix();
        Ok(stats)
    }

}

fn record_q35_mtp_kv_step(
    gpu_mtp_kv_tokens: &mut Vec<u32>,
    tok_hist: &[u32],
    pos: usize,
    tok_next: u32,
) {
    if pos == 0 {
        gpu_mtp_kv_tokens.clear();
        if let Some(&t0) = tok_hist.first() {
            gpu_mtp_kv_tokens.push(t0);
            gpu_mtp_kv_tokens.push(tok_next);
        }
    } else if gpu_mtp_kv_tokens.len() >= pos + 1
        && tok_hist.len() >= pos + 1
        && gpu_mtp_kv_tokens[..=pos] == tok_hist[..=pos]
    {
        gpu_mtp_kv_tokens.truncate(pos + 1);
        gpu_mtp_kv_tokens.push(tok_next);
    } else if gpu_mtp_kv_tokens.len() > pos + 1 {
        gpu_mtp_kv_tokens.truncate(pos + 1);
    }
}

#[inline]
fn q35_slot_mtp_kv_valid(slot_tokens: &[u32], slot_mtp_primed: bool, gpu_mtp_kv_tokens: &[u32]) -> bool {
    let l = slot_tokens.len();
    slot_mtp_primed
        && l > 0
        && gpu_mtp_kv_tokens.len() >= l
        && gpu_mtp_kv_tokens[..l] == slot_tokens[..l]
}

#[inline]
fn q35_needs_boundary_mtp_prime(use_mtp: bool, pos0: usize, mtp_kv_len: usize) -> bool {
    use_mtp && pos0 > 0 && mtp_kv_len + 1 == pos0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen35_presence_penalty_excludes_both_mtp_paths() {
        for temp in [0.0, 0.6] {
            for presence_penalty in [-0.5, 0.0, 1.5] {
                let cfg = CudaSampleCfg { temp, presence_penalty, ..Default::default() };
                assert_eq!(cfg.is_greedy(), temp == 0.0 && presence_penalty == 0.0);
                assert_eq!(Qwen35Cuda::can_sample_mtp(&cfg), temp > 0.0 && presence_penalty == 0.0);
            }
        }
    }

    #[test]
    fn qwen35_mtp_kv_token_shadow_guards_foreign_kv_and_tracks_boundary_prime() {
        let mut gpu_mtp_kv = Vec::new();
        let p: Vec<u32> = (100..120).collect(); // len = 20

        // Cold prefill of `p` primes slots `0..19` (`j = 0..19`, pairing `(p[j+1], h[j])`).
        for j in 0..p.len() - 1 {
            record_q35_mtp_kv_step(&mut gpu_mtp_kv, &p, j, p[j + 1]);
        }
        assert_eq!(gpu_mtp_kv, p);
        assert!(q35_slot_mtp_kv_valid(&p, true, &gpu_mtp_kv));
        assert!(!q35_slot_mtp_kv_valid(&p, false, &gpu_mtp_kv));

        // Unrelated MTP request `q` overwrites `d_mtp_kv_cache` from `pos = 0`.
        // Even if a later non-MTP request re-populates trunk KV for `p`, `d_mtp_kv_cache` holds `q`,
        // so `q35_slot_mtp_kv_valid(&p, true, &gpu_mtp_kv)` MUST be false!
        let q: Vec<u32> = (500..516).collect();
        for j in 0..q.len() - 1 {
            record_q35_mtp_kv_step(&mut gpu_mtp_kv, &q, j, q[j + 1]);
        }
        assert!(!q35_slot_mtp_kv_valid(&p, true, &gpu_mtp_kv));
        assert!(q35_slot_mtp_kv_valid(&q, true, &gpu_mtp_kv));

        // Re-prime `p` (len 20), then restore a 16-token prefix `p[..16]` (`mtp_kv_len = 15`) and
        // prefill divergent suffix `suf = [901, 902, 903]`.
        gpu_mtp_kv.clear();
        for j in 0..p.len() - 1 {
            record_q35_mtp_kv_step(&mut gpu_mtp_kv, &p, j, p[j + 1]);
        }
        let mut hist = p[..16].to_vec();
        let mtp_kv_len = 15usize;
        assert!(q35_needs_boundary_mtp_prime(true, hist.len(), mtp_kv_len));
        assert!(!q35_needs_boundary_mtp_prime(false, hist.len(), mtp_kv_len));
        assert!(!q35_needs_boundary_mtp_prime(true, 0, 0));

        let suf = [901u32, 902, 903];
        // Boundary slot `l - 1 = 15` primed BEFORE trunk launch extends `hist`!
        record_q35_mtp_kv_step(&mut gpu_mtp_kv, &hist, hist.len() - 1, suf[0]);
        hist.extend_from_slice(&suf);
        for j in 0..suf.len() - 1 {
            record_q35_mtp_kv_step(&mut gpu_mtp_kv, &hist, 16 + j, suf[j + 1]);
        }
        assert_eq!(gpu_mtp_kv, hist);
        // Full 19-token warm turn is valid, 16-token shared prefix is still valid, old 20-token `p` is invalidated!
        assert!(q35_slot_mtp_kv_valid(&hist, true, &gpu_mtp_kv));
        assert!(q35_slot_mtp_kv_valid(&p[..16], true, &gpu_mtp_kv));
        assert!(!q35_slot_mtp_kv_valid(&p, true, &gpu_mtp_kv));

        // `reset()` clears `gpu_mtp_kv`, invalidating all MTP claims.
        gpu_mtp_kv.clear();
        assert!(!q35_slot_mtp_kv_valid(&hist, true, &gpu_mtp_kv));
    }

    #[test]
    fn qwen35_parse_batch_slots_clamps_for_tp1_and_tp2() {
        assert_eq!(parse_batch_slots(Some("8")), 8);
        assert_eq!(parse_batch_slots(Some("16")), 16);
        assert_eq!(parse_batch_slots(Some("1")), 0);
        assert_eq!(parse_batch_slots(Some("999")), MAX_BATCH_ROWS);
    }

    #[test]
    fn qwen35_ensure_batch_fits_names_both_numbers() {
        let need = 10usize << 30;
        let avail = 1usize << 30;
        let err = ensure_batch_fits(64, 32768, need, avail).unwrap_err().to_string();
        assert!(err.contains("LUNATIC_SLOTS=64"), "{err}");
        assert!(err.contains("32768"), "{err}");
        assert!(err.contains(&need.to_string()), "{err}");
        assert!(err.contains(&avail.to_string()), "{err}");
        // Strict headroom: exactly `need + 2 GiB` free is still rejected.
        assert!(ensure_batch_fits(2, 4096, avail, avail + (2usize << 30)).is_err());
        assert!(ensure_batch_fits(2, 4096, avail, avail + (2usize << 30) + 1).is_ok());
    }

    #[test]
    fn tp_q35_tree_sync_remote() -> Result<()> {
        if !crate::runtime::has_cuda_gpu()
            || crate::rdma::IbvLib::load().is_err()
            || crate::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
        {
            eprintln!("[skip] tp_q35_tree_sync_remote: no CUDA/RoCEv2");
            return Ok(());
        }
        let dev = Device::get(0)?;
        let ctx = Context::primary(&dev)?;
        let (tx01, rx01) = std::sync::mpsc::channel::<crate::rdma_proxy::RdmaRingHandshake>();
        let (tx10, rx10) = std::sync::mpsc::channel::<crate::rdma_proxy::RdmaRingHandshake>();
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

        let sync0 = TpQ35TreeSync::new_remote(Arc::clone(&mb0), true, 1);
        let sync1 = TpQ35TreeSync::new_remote(Arc::clone(&mb1), false, 1);

        // 1. M1 step + Post round-trip
        sync0.publish_step(1, Q35TreeStepMsg::M1(4242));
        match sync1.wait_step(1) {
            Some(Q35TreeStepMsg::M1(tok)) => assert_eq!(tok, 4242),
            other => panic!("expected M1(4242), got {other:?}"),
        }
        let post1 = Q35TreePostMsg {
            path: vec![0],
            acc_toks: vec![4242],
            is_linear_full: false,
            done: false,
        };
        sync0.publish_post(1, post1.clone());
        assert_eq!(sync1.wait_post(1), Some(post1));

        // 2. Linear step + Post round-trip
        let lin_toks = vec![10u32, 20, 30, 40, 50, 60, 70, 80];
        sync0.publish_step(2, Q35TreeStepMsg::Linear(lin_toks.clone()));
        match sync1.wait_step(2) {
            Some(Q35TreeStepMsg::Linear(v)) => assert_eq!(v, lin_toks),
            other => panic!("expected Linear, got {other:?}"),
        }
        let post2 = Q35TreePostMsg {
            path: vec![0, 1, 2, 3, 4, 5, 6, 7],
            acc_toks: lin_toks.clone(),
            is_linear_full: true,
            done: false,
        };
        sync0.publish_post(2, post2.clone());
        assert_eq!(sync1.wait_post(2), Some(post2));

        // 3. DraftTree step + Post round-trip
        let mut parent = [-1i32; 16];
        let mut depth = [0u32; 16];
        let mut anc_mask = [0u32; 16];
        parent[0] = -1;
        anc_mask[0] = 0b0001;
        parent[1] = 0;
        depth[1] = 1;
        anc_mask[1] = 0b0011;
        parent[2] = 1;
        depth[2] = 2;
        anc_mask[2] = 0b0111;
        parent[3] = 0;
        depth[3] = 1;
        anc_mask[3] = 0b1001;
        let tree = DraftTree {
            tokens: vec![101, 202, 303, 404],
            parent,
            depth,
            anc_mask,
            save_mask: 0b0001,
        };
        sync0.publish_step(3, Q35TreeStepMsg::Tree(tree.clone()));
        match sync1.wait_step(3) {
            Some(Q35TreeStepMsg::Tree(got)) => {
                assert_eq!(got.tokens, tree.tokens);
                assert_eq!(got.parent, tree.parent);
                assert_eq!(got.depth, tree.depth);
                assert_eq!(got.anc_mask, tree.anc_mask);
                assert_eq!(got.save_mask, tree.save_mask);
            }
            other => panic!("expected Tree, got {other:?}"),
        }
        let post3 = Q35TreePostMsg {
            path: vec![0, 3],
            acc_toks: vec![101, 404],
            is_linear_full: false,
            done: true,
        };
        sync0.publish_post(3, post3.clone());
        assert_eq!(sync1.wait_post(3), Some(post3));

        // 4. Round-mismatch rejection on step & post
        sync0.publish_step(6, Q35TreeStepMsg::M1(999));
        assert!(sync1.wait_step(5).is_none());
        sync0.publish_post(
            6,
            Q35TreePostMsg {
                path: vec![0],
                acc_toks: vec![999],
                is_linear_full: false,
                done: false,
            },
        );
        assert!(sync1.wait_post(5).is_none());

        // 5. Per-epoch remote abort unblocks waiting Rank 1 without poisoning next epoch
        let sync0_ref = &sync0;
        let sync1_ref = &sync1;
        std::thread::scope(|s| {
            let waiter = s.spawn(move || sync1_ref.wait_step(7));
            std::thread::sleep(std::time::Duration::from_millis(5));
            sync0_ref.abort();
            assert!(waiter.join().expect("waiter").is_none());
        });

        // 6. After advancing epoch, round-trip works again
        let sync0_e2 = TpQ35TreeSync::new_remote(Arc::clone(&mb0), true, 2);
        let sync1_e2 = TpQ35TreeSync::new_remote(Arc::clone(&mb1), false, 2);
        sync0_e2.publish_step(1, Q35TreeStepMsg::M1(777));
        match sync1_e2.wait_step(1) {
            Some(Q35TreeStepMsg::M1(tok)) => assert_eq!(tok, 777),
            other => panic!("expected M1(777) in epoch 2, got {other:?}"),
        }

        // 7. Local-side abort on Rank 1 poisons mailbox and unblocks wait_post immediately
        let sync1_e3 = Arc::new(TpQ35TreeSync::new_remote(Arc::clone(&mb1), false, 3));
        let sync1_e3_cl = Arc::clone(&sync1_e3);
        let waiter2 = std::thread::spawn(move || sync1_e3_cl.wait_post(1));
        std::thread::sleep(std::time::Duration::from_millis(5));
        sync1_e3.abort();
        assert!(waiter2.join().expect("waiter2").is_none());
        Ok(())
    }
}
