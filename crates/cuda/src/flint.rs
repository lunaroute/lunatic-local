//! Native zero-`cuBLAS` / zero-`NCCL` CUDA inference engine for **RecursiveSI Flint v1.1 (`flint`)**
//! supporting both single-card (`TP=1`, fits inside `24 GiB` RTX 3090 via host-mapped `token_embd` + `Q8_0` KV)
//! and dual-card PCIe (`TP=2`, `~11.6 GiB/card` @ `32K`, `~12.5 GiB/card` @ `128K`):
//!
//! - 49 pre-norm Transformer layers: 2 dense lead layers + 47 MoE layers (256 routed top-6 + 1 shared expert)
//! - Explicit F32 per-tensor & per-expert `[256]` `.scale` folding across all `NVFP4` weights
//! - Hybrid `SWA-513` (35 layers, NeoX RoPE) + Global `NoPE` (14 layers) GQA-8 (`hd = 128`) with learned `attn_sinks[32]`
//! - Captured `M = 1` CUDA Graph decode (`TP=1` & `TP=2`) + chunked `IMMA.16816` (`284 TOPS`) prefill
//! - GPU-resident SWA-ring multi-turn `PrefixSlot` cache (`~0.3 ms` restore, zero global KV copy).

use crate::params::{FlintAttnArgs, FlintElemArgs, FlintMoeArgs, Q4ArgmaxArgs};
use crate::qsc_cuda::{pdl_cfg, QscLinear, QscMoeExperts, QscMoeScratch};
use crate::runner::{align256, env_flag, sample_host_logits, try_capture_graph, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    copy_dtod_async, Context, Device, DeviceBuffer, Event, GraphExec, Kernels, LaunchConfig, MemBuffer, Sm, Stream,
};
use crate::tp::{Tp2Comm, TpRankEndpoints, TP2_DEFAULT_SYNCS_PER_STEP};
use crate::weights::upload_f32s;
use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use half::bf16;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::sync::Arc;

pub const FLINT_DEFAULT_CHUNK_TP1: usize = 512;
pub const FLINT_DEFAULT_CHUNK_TP2: usize = 1024;
const FLINT_SPLIT_K_SWA: usize = 16;
const FLINT_SPLIT_K_GLOB: usize = 32;

#[derive(Debug, Clone)]
pub struct FlintCudaConfig {
    pub n_layer: u32,
    pub n_layer_dense_lead: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_ff_exp: u32,
    pub n_ff_shexp: u32,
    pub expert_gating_func: u32, // 1 = softmax, 2 = sigmoid
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub n_swa: u32,
    pub is_swa: Vec<bool>,
    pub use_rope: Vec<bool>,
    pub vocab_size: u32,
    pub max_ctx: u32,
}

impl FlintCudaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        if arch != "flint" {
            bail!("FlintCudaConfig: expected architecture 'flint', got '{arch}'");
        }
        let n_layer = m.get_u32("flint.block_count").context("flint.block_count")?;
        let n_layer_dense_lead = m.get_u32("flint.leading_dense_block_count").unwrap_or(2);
        let n_embd = m.get_u32("flint.embedding_length").context("flint.embedding_length")?;
        let n_ff = m.get_u32("flint.feed_forward_length").context("flint.feed_forward_length")?;
        let n_head = m.get_u32("flint.attention.head_count").context("flint.attention.head_count")?;
        let n_kv = m.get_u32("flint.attention.head_count_kv").context("flint.attention.head_count_kv")?;
        let head_dim = m.get_u32("flint.attention.key_length").unwrap_or(128);
        let n_expert = m.get_u32("flint.expert_count").context("flint.expert_count")?;
        let n_expert_used = m.get_u32("flint.expert_used_count").context("flint.expert_used_count")?;
        let n_ff_exp = m.get_u32("flint.expert_feed_forward_length").context("flint.expert_feed_forward_length")?;
        let n_ff_shexp = m.get_u32("flint.expert_shared_feed_forward_length").context("flint.expert_shared_feed_forward_length")?;
        let expert_gating_func = m.get_u32("flint.expert_gating_func").unwrap_or(2);
        let expert_weights_norm = m.get_bool("flint.expert_weights_norm").unwrap_or(true);
        let expert_weights_scale = m.get_f32("flint.expert_weights_scale").unwrap_or(1.0);
        let rms_eps = m.get_f32("flint.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_base = m.get_f32("flint.rope.freq_base").unwrap_or(10_000.0);
        let n_swa = m.get_u32("flint.attention.sliding_window").unwrap_or(513);
        let is_swa = m
            .get_bool_array("flint.attention.sliding_window_pattern")
            .unwrap_or_else(|| vec![false; n_layer as usize]);
        let use_rope = m
            .get_bool_array("flint.attention.rope_pattern")
            .unwrap_or_else(|| is_swa.clone());
        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight" || t.name == "output.weight")
            .and_then(|t| t.dims.get(1).copied())
            .context("token_embd.weight dims")? as u32;
        let max_ctx = m.get_u32("flint.context_length").unwrap_or(262_144);

        Ok(Self {
            n_layer,
            n_layer_dense_lead,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            expert_gating_func,
            expert_weights_norm,
            expert_weights_scale,
            rms_eps,
            rope_base,
            n_swa,
            is_swa,
            use_rope,
            vocab_size,
            max_ctx,
        })
    }

    pub fn n_swa_layers(&self) -> usize {
        self.is_swa.iter().filter(|&&b| b).count()
    }

    pub fn n_global_layers(&self) -> usize {
        self.n_layer as usize - self.n_swa_layers()
    }

    pub fn sharded(&self, tp_size: usize) -> Result<Self> {
        if tp_size <= 1 {
            return Ok(self.clone());
        }
        ensure!(tp_size == 2, "unsupported Flint tp_size {tp_size} (expected 1 or 2)");
        ensure!(
            self.n_head % 2 == 0
                && self.n_kv % 2 == 0
                && self.n_ff % 2 == 0
                && self.n_ff_exp % 2 == 0
                && self.n_ff_shexp % 2 == 0,
            "Flint dims (nh={}, nkv={}, ff={}, ffe={}, ffsh={}) not divisible by 2",
            self.n_head,
            self.n_kv,
            self.n_ff,
            self.n_ff_exp,
            self.n_ff_shexp
        );
        let mut s = self.clone();
        s.n_head /= 2;
        s.n_kv /= 2;
        s.n_ff /= 2;
        s.n_ff_exp /= 2;
        s.n_ff_shexp /= 2;
        Ok(s)
    }
}

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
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
                        let b = bf16::from_f32(v).to_bits().to_le_bytes();
                        dst_r[c * 2] = b[0];
                        dst_r[c * 2 + 1] = b[1];
                    }
                }
            });
        }
    });
    Ok(out)
}

fn read_weight_scale_scalar(g: &Gguf, weight_name: &str) -> Result<Option<f32>> {
    let sname = weight_name.replace(".weight", ".scale");
    if let Some(t) = g.tensors.iter().find(|t| t.name == sname) {
        let bytes = g.tensor_bytes(&t.name)?;
        if bytes.len() >= 4 {
            return Ok(Some(f32::from_le_bytes(bytes[0..4].try_into().unwrap())));
        }
    }
    Ok(None)
}

fn read_expert_scales(g: &Gguf, weight_name: &str, n_expert: usize) -> Result<Option<Vec<f32>>> {
    let sname = weight_name.replace(".weight", ".scale");
    if let Some(t) = g.tensors.iter().find(|t| t.name == sname) {
        let bytes = g.tensor_bytes(&t.name)?;
        let n = (bytes.len() / 4).min(n_expert);
        let mut out = vec![1.0f32; n_expert];
        for i in 0..n {
            out[i] = f32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        return Ok(Some(out));
    }
    Ok(None)
}

enum DevQkv {
    Fused(QscLinear),
    Split {
        w_q: QscLinear,
        w_k: QscLinear,
        w_v: QscLinear,
    },
}

enum DevGu {
    Fused(QscLinear),
    Split {
        w_gate: QscLinear,
        w_up: QscLinear,
    },
}

enum DevFlintFfn {
    Dense {
        w_gu: DevGu,
        w_down: QscLinear,
    },
    Moe {
        w_router: QscLinear,
        experts: QscMoeExperts,
        w_sh_gu: DevGu,
        w_sh_down: QscLinear,
    },
}

struct DevFlintLayer {
    is_swa: bool,
    use_rope: bool,
    kv_slot: u32,
    attn_norm: DeviceBuffer,
    w_qkv: DevQkv,
    qk_norms: DeviceBuffer,
    sinks: DeviceBuffer,
    w_o: QscLinear,
    ffn_norm: DeviceBuffer,
    ffn: DevFlintFfn,
}

struct FlintWeights {
    embed_w: MemBuffer,
    layers: Vec<DevFlintLayer>,
    out_norm: DeviceBuffer,
    w_output: QscLinear,
    vocab_offset: usize,
    local_vocab: usize,
}

impl FlintWeights {
    #[allow(clippy::too_many_arguments)]
    fn load(
        ctx: &Context,
        g: &Gguf,
        sc: &Sidecar,
        full_cfg: &FlintCudaConfig,
        local_cfg: &FlintCudaConfig,
        shared_embed: Option<&MemBuffer>,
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
        let lnh = local_cfg.n_head as usize;
        let lnkv = local_cfg.n_kv as usize;
        let n_layer = full_cfg.n_layer as usize;
        let n_dense = full_cfg.n_layer_dense_lead as usize;
        let n_exp = full_cfg.n_expert as usize;

        let mut layers = Vec::with_capacity(n_layer);
        let mut swa_idx = 0u32;
        let mut glob_idx = 0u32;
        for il in 0..n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let is_swa = full_cfg.is_swa[il];
            let use_rope = full_cfg.use_rope[il];
            let kv_slot = if is_swa {
                let s = swa_idx;
                swa_idx += 1;
                s
            } else {
                let s = glob_idx;
                glob_idx += 1;
                s
            };
            let attn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let q_name = pfx("attn_q.weight");
            let k_name = pfx("attn_k.weight");
            let v_name = pfx("attn_v.weight");
            let o_name = pfx("attn_output.weight");
            let q_sc = read_weight_scale_scalar(g, &q_name)?;
            let k_sc = read_weight_scale_scalar(g, &k_name)?;
            let v_sc = read_weight_scale_scalar(g, &v_name)?;
            let o_sc = read_weight_scale_scalar(g, &o_name)?;

            let scales_eq = |a: Option<f32>, b: Option<f32>| match (a, b) {
                (None, None) => true,
                (Some(x), Some(y)) => (x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0),
                (Some(x), None) | (None, Some(x)) => (x - 1.0).abs() <= 1e-7,
            };

            let w_qkv = if scales_eq(q_sc, k_sc) && scales_eq(q_sc, v_sc) {
                let parts = [
                    (q_name.as_str(), tp_rank * lnh * hd, lnh * hd),
                    (k_name.as_str(), tp_rank * lnkv * hd, lnkv * hd),
                    (v_name.as_str(), tp_rank * lnkv * hd, lnkv * hd),
                ];
                if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, q_sc, dontneed)? {
                    DevQkv::Fused(fused)
                } else if tp_size == 1 {
                    DevQkv::Split {
                        w_q: QscLinear::upload_full(ctx, sc, &q_name, q_sc, dontneed)?,
                        w_k: QscLinear::upload_full(ctx, sc, &k_name, k_sc, dontneed)?,
                        w_v: QscLinear::upload_full(ctx, sc, &v_name, v_sc, dontneed)?,
                    }
                } else {
                    DevQkv::Split {
                        w_q: QscLinear::upload_submatrix(ctx, sc, &q_name, tp_rank * lnh * hd, lnh * hd, 0, h, q_sc, dontneed)?,
                        w_k: QscLinear::upload_submatrix(ctx, sc, &k_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, k_sc, dontneed)?,
                        w_v: QscLinear::upload_submatrix(ctx, sc, &v_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, v_sc, dontneed)?,
                    }
                }
            } else if tp_size == 1 {
                DevQkv::Split {
                    w_q: QscLinear::upload_full(ctx, sc, &q_name, q_sc, dontneed)?,
                    w_k: QscLinear::upload_full(ctx, sc, &k_name, k_sc, dontneed)?,
                    w_v: QscLinear::upload_full(ctx, sc, &v_name, v_sc, dontneed)?,
                }
            } else {
                DevQkv::Split {
                    w_q: QscLinear::upload_submatrix(ctx, sc, &q_name, tp_rank * lnh * hd, lnh * hd, 0, h, q_sc, dontneed)?,
                    w_k: QscLinear::upload_submatrix(ctx, sc, &k_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, k_sc, dontneed)?,
                    w_v: QscLinear::upload_submatrix(ctx, sc, &v_name, tp_rank * lnkv * hd, lnkv * hd, 0, h, v_sc, dontneed)?,
                }
            };
            let w_o = if tp_size == 1 {
                QscLinear::upload_full(ctx, sc, &o_name, o_sc, dontneed)?
            } else {
                QscLinear::upload_submatrix(ctx, sc, &o_name, 0, h, tp_rank * lnh * hd, lnh * hd, o_sc, dontneed)?
            };

            let mut qkn = gguf_f32(g, &pfx("attn_q_norm.weight"))?;
            qkn.extend(gguf_f32(g, &pfx("attn_k_norm.weight"))?);
            let qk_norms = upload_f32s(ctx, &qkn)?;
            let sinks_full = gguf_f32(g, &pfx("attn_sinks.weight"))?;
            let sinks = upload_f32s(ctx, &sinks_full[tp_rank * lnh..(tp_rank + 1) * lnh])?;
            let ffn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("ffn_norm.weight"))?)?;

            let ffn = if il < n_dense {
                let g_name = pfx("ffn_gate.weight");
                let u_name = pfx("ffn_up.weight");
                let d_name = pfx("ffn_down.weight");
                let g_sc = read_weight_scale_scalar(g, &g_name)?;
                let u_sc = read_weight_scale_scalar(g, &u_name)?;
                let d_sc = read_weight_scale_scalar(g, &d_name)?;
                let lff = local_cfg.n_ff as usize;
                let w_gu = if scales_eq(g_sc, u_sc) {
                    let parts = [(g_name.as_str(), tp_rank * lff, lff), (u_name.as_str(), tp_rank * lff, lff)];
                    if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, g_sc, dontneed)? {
                        DevGu::Fused(fused)
                    } else if tp_size == 1 {
                        DevGu::Split {
                            w_gate: QscLinear::upload_full(ctx, sc, &g_name, g_sc, dontneed)?,
                            w_up: QscLinear::upload_full(ctx, sc, &u_name, u_sc, dontneed)?,
                        }
                    } else {
                        DevGu::Split {
                            w_gate: QscLinear::upload_submatrix(ctx, sc, &g_name, tp_rank * lff, lff, 0, h, g_sc, dontneed)?,
                            w_up: QscLinear::upload_submatrix(ctx, sc, &u_name, tp_rank * lff, lff, 0, h, u_sc, dontneed)?,
                        }
                    }
                } else if tp_size == 1 {
                    DevGu::Split {
                        w_gate: QscLinear::upload_full(ctx, sc, &g_name, g_sc, dontneed)?,
                        w_up: QscLinear::upload_full(ctx, sc, &u_name, u_sc, dontneed)?,
                    }
                } else {
                    DevGu::Split {
                        w_gate: QscLinear::upload_submatrix(ctx, sc, &g_name, tp_rank * lff, lff, 0, h, g_sc, dontneed)?,
                        w_up: QscLinear::upload_submatrix(ctx, sc, &u_name, tp_rank * lff, lff, 0, h, u_sc, dontneed)?,
                    }
                };
                let w_down = if tp_size == 1 {
                    QscLinear::upload_full(ctx, sc, &d_name, d_sc, dontneed)?
                } else {
                    QscLinear::upload_submatrix(ctx, sc, &d_name, 0, h, tp_rank * lff, lff, d_sc, dontneed)?
                };
                DevFlintFfn::Dense { w_gu, w_down }
            } else {
                let r_name = pfx("ffn_gate_inp.weight");
                let r_sc = read_weight_scale_scalar(g, &r_name)?;
                // Upload F32 router `[256, 2048]` as BF16 -> 2x lower VRAM BW + vectorized `qsc_gemv_bf16_m4`!
                let r_bf16 = gguf_2d_bf16(g, &r_name)?;
                let w_router = QscLinear::from_host_streams(ctx, Canonical::Bf16, &r_bf16, &[], n_exp, h, r_sc)?;
                if dontneed {
                    if let Some(re) = sc.tensor(&r_name) {
                        sc.advise_dontneed(re);
                    }
                }

                let ge_name = pfx("ffn_gate_exps.weight");
                let ue_name = pfx("ffn_up_exps.weight");
                let de_name = pfx("ffn_down_exps.weight");
                let ge_sc = read_expert_scales(g, &ge_name, n_exp)?;
                let ue_sc = read_expert_scales(g, &ue_name, n_exp)?;
                let de_sc = read_expert_scales(g, &de_name, n_exp)?;
                let experts = QscMoeExperts::upload_split_gate_up(
                    ctx,
                    sc,
                    &ge_name,
                    &ue_name,
                    ge_sc.as_deref(),
                    ue_sc.as_deref(),
                    &de_name,
                    de_sc.as_deref(),
                    n_exp,
                    full_cfg.n_ff_exp as usize,
                    h,
                    tp_rank,
                    tp_size,
                    dontneed,
                )?;

                let sg_name = pfx("ffn_gate_shexp.weight");
                let su_name = pfx("ffn_up_shexp.weight");
                let sd_name = pfx("ffn_down_shexp.weight");
                let sg_sc = read_weight_scale_scalar(g, &sg_name)?;
                let su_sc = read_weight_scale_scalar(g, &su_name)?;
                let sd_sc = read_weight_scale_scalar(g, &sd_name)?;
                let lsh = local_cfg.n_ff_shexp as usize;
                let w_sh_gu = if scales_eq(sg_sc, su_sc) {
                    let parts = [(sg_name.as_str(), tp_rank * lsh, lsh), (su_name.as_str(), tp_rank * lsh, lsh)];
                    if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, sg_sc, dontneed)? {
                        DevGu::Fused(fused)
                    } else if tp_size == 1 {
                        DevGu::Split {
                            w_gate: QscLinear::upload_full(ctx, sc, &sg_name, sg_sc, dontneed)?,
                            w_up: QscLinear::upload_full(ctx, sc, &su_name, su_sc, dontneed)?,
                        }
                    } else {
                        DevGu::Split {
                            w_gate: QscLinear::upload_submatrix(ctx, sc, &sg_name, tp_rank * lsh, lsh, 0, h, sg_sc, dontneed)?,
                            w_up: QscLinear::upload_submatrix(ctx, sc, &su_name, tp_rank * lsh, lsh, 0, h, su_sc, dontneed)?,
                        }
                    }
                } else if tp_size == 1 {
                    DevGu::Split {
                        w_gate: QscLinear::upload_full(ctx, sc, &sg_name, sg_sc, dontneed)?,
                        w_up: QscLinear::upload_full(ctx, sc, &su_name, su_sc, dontneed)?,
                    }
                } else {
                    DevGu::Split {
                        w_gate: QscLinear::upload_submatrix(ctx, sc, &sg_name, tp_rank * lsh, lsh, 0, h, sg_sc, dontneed)?,
                        w_up: QscLinear::upload_submatrix(ctx, sc, &su_name, tp_rank * lsh, lsh, 0, h, su_sc, dontneed)?,
                    }
                };
                let w_sh_down = if tp_size == 1 {
                    QscLinear::upload_full(ctx, sc, &sd_name, sd_sc, dontneed)?
                } else {
                    QscLinear::upload_submatrix(ctx, sc, &sd_name, 0, h, tp_rank * lsh, lsh, sd_sc, dontneed)?
                };
                DevFlintFfn::Moe {
                    w_router,
                    experts,
                    w_sh_gu,
                    w_sh_down,
                }
            };

            layers.push(DevFlintLayer {
                is_swa,
                use_rope,
                kv_slot,
                attn_norm,
                w_qkv,
                qk_norms,
                sinks,
                w_o,
                ffn_norm,
                ffn,
            });
        }

        let out_norm = upload_f32s(ctx, &gguf_f32(g, "output_norm.weight")?)?;
        let out_sc = read_weight_scale_scalar(g, "output.weight")?;
        let vocab = full_cfg.vocab_size as usize;
        let (vocab_offset, local_vocab, w_output) = if tp_size == 2 && vocab >= 32 {
            let half_v = (vocab / 2) & !15;
            let v_off = if tp_rank == 0 { 0 } else { half_v };
            let v_len = if tp_rank == 0 { half_v } else { vocab - half_v };
            let wo = QscLinear::upload_submatrix(ctx, sc, "output.weight", v_off, v_len, 0, h, out_sc, dontneed)?;
            (v_off, v_len, wo)
        } else {
            let wo = QscLinear::upload_full(ctx, sc, "output.weight", out_sc, dontneed)?;
            (0, vocab, wo)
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
            vocab_offset,
            local_vocab,
        })
    }
}

struct FlintScratch {
    d_tokens: DeviceBuffer,
    d_frame: DeviceBuffer,
    d_h: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_part_o: DeviceBuffer,
    d_part_ml: DeviceBuffer,
    d_attn_bf16: DeviceBuffer,
    d_attn_q8: DeviceBuffer,
    d_attn_ds: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    moe: QscMoeScratch,
    d_ffn_gate: DeviceBuffer,
    d_ffn_up: DeviceBuffer,
    d_ffn_bf16: DeviceBuffer,
    d_ffn_q8: DeviceBuffer,
    d_ffn_ds: DeviceBuffer,
    d_ffn_down: DeviceBuffer,
    d_moe_bf16_part: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_q6kp_xabs: DeviceBuffer,
    d_q6kp_meta: DeviceBuffer,
    d_am_vals: DeviceBuffer,
    d_am_idxs: DeviceBuffer,
    d_argmax: DeviceBuffer,
}

impl FlintScratch {
    fn allocate(
        ctx: &Context,
        full_cfg: &FlintCudaConfig,
        local_cfg: &FlintCudaConfig,
        max_rows: usize,
        local_vocab: usize,
    ) -> Result<Self> {
        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, align256(bytes.max(16)));
        let e = full_cfg.n_embd as usize;
        let nh = local_cfg.n_head as usize;
        let nkv = local_cfg.n_kv as usize;
        let hd = local_cfg.head_dim as usize;
        let n_exp = full_cfg.n_expert as usize;
        let top_k = full_cfg.n_expert_used as usize;
        let lff_max = (local_cfg.n_ff as usize).max(local_cfg.n_ff_shexp as usize);
        let inter = local_cfg.n_ff_exp as usize;

        Ok(Self {
            d_tokens: alloc(max_rows * 4)?,
            d_frame: alloc(16)?,
            d_h: alloc(max_rows * e * 4)?,
            d_xn_bf16: alloc(max_rows * e * 2)?,
            d_xn_q8: alloc(max_rows * e)?,
            d_xn_ds: alloc(max_rows * (e / 16) * 8)?,
            d_q: alloc(max_rows * nh * hd * 4)?,
            d_k: alloc(max_rows * (nh + 2 * nkv) * hd * 4)?, // holds separate K OR fused `[Q ; K ; V]`
            d_v: alloc(max_rows * nkv * hd * 4)?,
            d_part_o: alloc(4 * FLINT_SPLIT_K_GLOB * nh * hd * 4)?,
            d_part_ml: alloc(4 * FLINT_SPLIT_K_GLOB * nh * 8)?,
            d_attn_bf16: alloc(max_rows * nh * hd * 2)?,
            d_attn_q8: alloc(max_rows * nh * hd)?,
            d_attn_ds: alloc(max_rows * (nh * hd / 16) * 8)?,
            d_attn_out: alloc(max_rows * e * 4)?,
            moe: QscMoeScratch::allocate(ctx, max_rows, n_exp, top_k, inter, e)?,
            d_ffn_gate: alloc(max_rows * 2 * lff_max * 4)?,   // holds separate gate OR fused `[gate ; up]`
            d_ffn_up: alloc(max_rows * lff_max * 4)?,
            d_ffn_bf16: alloc(max_rows * lff_max * 2)?,
            d_ffn_q8: alloc(max_rows * lff_max)?,
            d_ffn_ds: alloc(max_rows * (lff_max / 16).max(1) * 8)?,
            d_ffn_down: alloc(max_rows * e * 4)?,
            d_moe_bf16_part: alloc(max_rows * e * 2)?,
            d_logits: alloc(4 * local_vocab * 4)?,
            d_q6kp_xabs: alloc(4 * (e / 16).max(1) * 4)?,
            d_q6kp_meta: alloc(4 * 32)?,
            d_am_vals: alloc(4 * 64 * 4)?,
            d_am_idxs: alloc(4 * 64 * 4)?,
            d_argmax: alloc(16)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlintHead {
    Skip,
    LastArgmax,
    LastLogits,
    VerifyAll,
}

struct FlintPrefixSlot {
    tokens: Vec<u32>,
    d_swa_kv_copy: DeviceBuffer,
}

pub struct FlintCuda {
    pub dev: Device,
    pub sm: Sm,
    pub ctx: Context,
    pub stream: Stream,
    stream_aux: Stream,
    ev_fork: Event,
    ev_join: Event,
    pub kernels: Kernels,
    pub full_cfg: FlintCudaConfig,
    pub local_cfg: FlintCudaConfig,
    pub ctx_cap: usize,
    pub chunk: usize,
    pub kv_q8: bool,
    pub last_prefix_hit: usize,
    weights: FlintWeights,
    scratch: FlintScratch,
    tp_ep: Option<TpRankEndpoints>,
    swa_ring_len: usize,
    d_kv_swa: DeviceBuffer,
    swa_kv_bytes: usize,
    d_kv_glob: DeviceBuffer,
    prefix_slots: Vec<FlintPrefixSlot>,
    next_prefix_evict: usize,
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
    tok_hist: Vec<u32>,
    gpu_kv_tokens: Vec<u32>,
    graph_m1: [Option<GraphExec>; 2],
    graph_verify: [Option<GraphExec>; 3],
    m1_warmed: [bool; 2],
    verify_warmed: [bool; 3],
    last_head_row0: usize,
    vram_baseline_free: usize,
}

impl FlintCuda {
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
    ) -> Result<Self> {
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, _) = ctx.mem_info().unwrap_or((0, 0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let full_cfg = FlintCudaConfig::from_gguf(g)?;
        let weights = FlintWeights::load(&ctx, g, sc, &full_cfg, &full_cfg, None, 0, 1)?;
        let (_, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let max_ch = if total_vram >= 80 * (1usize << 30) {
            4096
        } else if total_vram >= 40 * (1usize << 30) {
            2048
        } else {
            FLINT_DEFAULT_CHUNK_TP2
        };
        Self::finish_open(
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg.clone(),
            full_cfg,
            weights,
            ctx_len,
            chunk.clamp(16, max_ch),
            None,
            free_before,
            total_vram,
        )
    }

    pub fn open_tp2(
        devices: [Device; 2],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        let full_cfg = FlintCudaConfig::from_gguf(g)?;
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

        let (_, total0) = ctx0.mem_info().unwrap_or((0, 0));
        let (_, total1) = ctx1.mem_info().unwrap_or((0, 0));
        // Both TP ranks must pick the same prefix-slot count, so size it from the smaller card.
        let cluster_total_vram = total0.min(total1);
        let max_ch = if total0.min(total1) >= 40 * (1usize << 30) { 2048 } else { 1024 };
        let eff_chunk = chunk.clamp(16, max_ch);
        let syncs_per_step = (2 * full_cfg.n_layer as usize + 8) as i32;
        let comm = Arc::new(Tp2Comm::open_auto(
            &ctx0,
            &ctx1,
            &k0,
            &k1,
            eff_chunk,
            full_cfg.n_embd as usize,
            syncs_per_step.max(TP2_DEFAULT_SYNCS_PER_STEP),
        )?);

        let w0 = FlintWeights::load(&ctx0, g, sc, &full_cfg, &local_cfg, None, 0, 2)?;
        let w1 = FlintWeights::load(&ctx1, g, sc, &full_cfg, &local_cfg, Some(&w0.embed_w), 1, 2)?;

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
        full_cfg: FlintCudaConfig,
        local_cfg: FlintCudaConfig,
        mut weights: FlintWeights,
        ctx_len: usize,
        chunk: usize,
        tp_ep: Option<TpRankEndpoints>,
        free_before: usize,
        cluster_total_vram: usize,
    ) -> Result<Self> {
        let _ = weights.w_output.enable_q6kp_screen(&ctx, &kernels, &stream)?;
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let eff_chunk = chunk.min(ctx_aligned).max(16);
        let kv_q8 = match std::env::var("FLINT_KV_Q8").ok().as_deref() {
            Some("0") | Some("false") => false,
            _ => true,
        };
        let nkv = local_cfg.n_kv as usize;
        let hd = local_cfg.head_dim as usize;
        let kv_head_u32 = if kv_q8 { 34usize } else { hd / 2 };
        let swa_ring_len = full_cfg.n_swa as usize + eff_chunk;
        let swa_kv_bytes = (full_cfg.n_swa_layers() * swa_ring_len * 2 * nkv * kv_head_u32 * 4).max(16);
        let glob_kv_bytes = (full_cfg.n_global_layers() * ctx_aligned * 2 * nkv * kv_head_u32 * 4).max(16);
        let d_kv_swa = DeviceBuffer::alloc(&ctx, swa_kv_bytes)?;
        let d_kv_glob = DeviceBuffer::alloc(&ctx, glob_kv_bytes)?;
        d_kv_swa.zero()?;
        d_kv_glob.zero()?;

        // `FlintPrefixSlot` only copies the 513-token SWA window (~10 MiB/slot), so keep 2 slots
        // on 16 GiB GPUs for full Turn-2 prefix-cache hit rate.
        let n_prefix_slots = if cluster_total_vram >= 40 * (1usize << 30) { 4usize } else { 2usize };
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        for _ in 0..n_prefix_slots {
            prefix_slots.push(FlintPrefixSlot {
                tokens: Vec::new(),
                d_swa_kv_copy: DeviceBuffer::alloc(&ctx, swa_kv_bytes)?,
            });
        }

        let scratch = FlintScratch::allocate(&ctx, &full_cfg, &local_cfg, eff_chunk, weights.local_vocab)?;
        let stream_aux = Stream::new(&ctx, 0)?;
        let ev_fork = Event::new_disable_timing(&ctx)?;
        let ev_join = Event::new_disable_timing(&ctx)?;

        Ok(Self {
            dev,
            sm,
            ctx,
            stream,
            stream_aux,
            ev_fork,
            ev_join,
            kernels,
            full_cfg,
            local_cfg,
            ctx_cap: ctx_aligned,
            chunk: eff_chunk,
            kv_q8,
            last_prefix_hit: 0,
            weights,
            scratch,
            tp_ep,
            swa_ring_len,
            d_kv_swa,
            swa_kv_bytes,
            d_kv_glob,
            prefix_slots,
            next_prefix_evict: 0,
            prompt_hints: prefix_cache::PromptHints::default(),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            tok_hist: Vec::new(),
            gpu_kv_tokens: Vec::new(),
            graph_m1: [None, None],
            graph_verify: [None, None, None],
            m1_warmed: [false, false],
            verify_warmed: [false, false, false],
            last_head_row0: 0,
            vram_baseline_free: free_before,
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

    pub fn reset(&mut self) -> Result<()> {
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.last_prefix_hit = 0;
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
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
        copy_dtod_async(
            self.prefix_slots[slot_idx].d_swa_kv_copy.ptr(),
            self.d_kv_swa.ptr(),
            self.swa_kv_bytes,
            &self.stream,
        )?;
        self.stream.synchronize()?;
        let ps = &mut self.prefix_slots[slot_idx];
        ps.tokens.clear();
        ps.tokens.extend_from_slice(&self.tok_hist);
        Ok(())
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        self.prefix_slots
            .iter()
            .filter(|ps| {
                let l = ps.tokens.len();
                l > 0
                    && l < prompt.len()
                    && prompt[..l] == ps.tokens[..l]
                    && self.gpu_kv_tokens.len() >= l
                    && self.gpu_kv_tokens[..l] == ps.tokens[..l]
            })
            .map(|ps| ps.tokens.len())
            .max()
            .unwrap_or(0)
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32]) -> Result<usize> {
        let mut best: Option<(usize, usize)> = None;
        let mut had_kv_evicted = false;
        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || l >= prompt.len() {
                continue;
            }
            if prompt[..l] != ps.tokens[..l] {
                continue;
            }
            if self.gpu_kv_tokens.len() < l || self.gpu_kv_tokens[..l] != ps.tokens[..l] {
                had_kv_evicted = true;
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
            false,
            had_kv_evicted && restored == 0,
            false,
        );
        let Some((si, l)) = best else {
            self.reset()?;
            return Ok(0);
        };
        self.ctx.bind()?;
        copy_dtod_async(
            self.d_kv_swa.ptr(),
            self.prefix_slots[si].d_swa_kv_copy.ptr(),
            self.swa_kv_bytes,
            &self.stream,
        )?;
        self.stream.synchronize()?;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.truncate(l);
        self.last_prefix_hit = l;
        Ok(l)
    }

    fn launch_trunk_body(&self, m: usize, head: FlintHead) -> Result<()> {
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        let e = self.full_cfg.n_embd as usize;
        let nh = self.local_cfg.n_head as usize;
        let nkv = self.local_cfg.n_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let eps = self.full_cfg.rms_eps;
        let n_layer = self.weights.layers.len();
        let is_tp = self.tp_ep.is_some();
        let partial_mode = if is_tp { 0 } else { 1 }; // BF16 partials for TP=2 AllReduce, F32 for TP=1!
        let use_pdl = m <= 4;

        // 1. Token embedding lookup -> d_h [M, e] + Layer 0 attn_norm -> d_xn_{bf16,q8,ds}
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
        let mut norm0 = FlintElemArgs {
            h: self.scratch.d_h.ptr(),
            norm_w: self.weights.layers[0].attn_norm.ptr(),
            out_bf16: self.scratch.d_xn_bf16.ptr(),
            out_q8: self.scratch.d_xn_q8.ptr(),
            out_ds: self.scratch.d_xn_ds.ptr(),
            m: m as i32,
            dim: e as i32,
            flags: 2, // skip residual add
            eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [256, 1, 1], &self.stream, use_pdl), &mut norm0)?;
        }

        // 2. All 49 Transformer layers
        for (il, lw) in self.weights.layers.iter().enumerate() {
            // Q, K, V projections (single fused launch when scales match!)
            let fused_qkv = match &lw.w_qkv {
                DevQkv::Fused(w_qkv) => {
                    w_qkv.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m, 1, 0.0, 0)?;
                    true
                }
                DevQkv::Split { w_q, w_k, w_v } => {
                    w_q.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q.ptr(), m, 1, 0.0, 0)?;
                    w_k.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m, 1, 0.0, 0)?;
                    w_v.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v.ptr(), m, 1, 0.0, 0)?;
                    false
                }
            };

            // Q/K RMSNorm + conditional RoPE + KV write + GQA-8 Attention + learned attn_sinks
            let (kv_ptr, kv_len, n_swa) = if lw.is_swa {
                (self.d_kv_swa.ptr(), self.swa_ring_len as i32, self.full_cfg.n_swa as i32)
            } else {
                (self.d_kv_glob.ptr(), self.ctx_cap as i32, 0i32)
            };
            let split_k = if lw.is_swa { FLINT_SPLIT_K_SWA } else { FLINT_SPLIT_K_GLOB };
            let sk_flags = (split_k as i32)
                | if self.kv_q8 { 0x10000 } else { 0 }
                | if lw.use_rope { 0x20000 } else { 0 }
                | if fused_qkv { 0x40000 } else { 0 };
            let mut aa = FlintAttnArgs {
                q: self.scratch.d_q.ptr(),
                k_in: self.scratch.d_k.ptr(),
                v_in: self.scratch.d_v.ptr(),
                qk_norms: lw.qk_norms.ptr(),
                sinks: lw.sinks.ptr(),
                kv_cache: kv_ptr,
                part_o: self.scratch.d_part_o.ptr(),
                part_ml: self.scratch.d_part_ml.ptr(),
                out_bf16: self.scratch.d_attn_bf16.ptr(),
                out_q8: self.scratch.d_attn_q8.ptr(),
                out_ds: self.scratch.d_attn_ds.ptr(),
                frame: self.scratch.d_frame.ptr(),
                m: m as i32,
                layer_slot: lw.kv_slot as i32,
                kv_len,
                n_head: nh as i32,
                n_kv: nkv as i32,
                n_swa,
                split_k_and_flags: sk_flags,
                eps,
                rope_base: self.full_cfg.rope_base,
                kq_scale: (hd as f32).sqrt().recip(),
            };
            let gqa_rep = nh / nkv;
            unsafe {
                self.kernels.launch("fl_qk_norm_rope_kv", &pdl_cfg([(nh + nkv) as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl), &mut aa)?;
                if m == 1 && gqa_rep <= 8 {
                    self.kernels.launch("fl_attn_decode_gqa8_part", &pdl_cfg([nkv as u32, split_k as u32, 1], [256, 1, 1], &self.stream, true), &mut aa)?;
                    self.kernels.launch("fl_attn_reduce_sink_q8", &pdl_cfg([nh as u32, 1, 1], [128, 1, 1], &self.stream, true), &mut aa)?;
                } else if m > 4 && gqa_rep <= 128 && (128 % gqa_rep) == 0 {
                    let toks_per_cta = (128 / gqa_rep).max(1);
                    self.kernels.launch("fl_attn_prefill_tc", &LaunchConfig::new([(m as u32).div_ceil(toks_per_cta as u32), nkv as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
                } else {
                    self.kernels.launch("fl_attn_splitk_part", &LaunchConfig::new([nh as u32, split_k as u32, m as u32], [128, 1, 1], &self.stream), &mut aa)?;
                    self.kernels.launch("fl_attn_reduce_sink_q8", &pdl_cfg([nh as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl), &mut aa)?;
                }
            }

            // Output projection `W_o` (+ TP=2 AllReduce #1, fused with F32 residual + ffn_norm at M=1!)
            lw.w_o.launch_prequant(&self.kernels, &self.stream, self.scratch.d_attn_bf16.ptr(), self.scratch.d_attn_q8.ptr(), self.scratch.d_attn_ds.ptr(), self.scratch.d_attn_out.ptr(), m, partial_mode, 0.0, 0)?;
            if let Some(ep) = &self.tp_ep {
                if m == 1 {
                    ep.launch_allreduce_bf16(
                        &self.kernels,
                        &self.stream,
                        (2 * il) as i32,
                        self.scratch.d_attn_out.ptr(),
                        0,
                        lw.ffn_norm.ptr(),
                        self.scratch.d_h.ptr(),
                        self.scratch.d_xn_bf16.ptr(),
                        self.scratch.d_xn_q8.ptr(),
                        self.scratch.d_xn_ds.ptr(),
                        1,
                        e,
                        -eps, // negative eps => F32 in-place residual + F32 norm_w fusion!
                    )?;
                } else {
                    ep.launch_allreduce_bf16(&self.kernels, &self.stream, (2 * il) as i32, self.scratch.d_attn_out.ptr(), 0, 0, self.scratch.d_attn_out.ptr(), 0, 0, 0, m, e, eps)?;
                    let mut add_fn = FlintElemArgs {
                        h: self.scratch.d_h.ptr(),
                        sub_in: self.scratch.d_attn_out.ptr(),
                        norm_w: lw.ffn_norm.ptr(),
                        out_bf16: self.scratch.d_xn_bf16.ptr(),
                        out_q8: self.scratch.d_xn_q8.ptr(),
                        out_ds: self.scratch.d_xn_ds.ptr(),
                        m: m as i32,
                        dim: e as i32,
                        flags: 1,
                        eps,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut add_fn)?;
                    }
                }
            } else {
                let mut add_fn = FlintElemArgs {
                    h: self.scratch.d_h.ptr(),
                    sub_in: self.scratch.d_attn_out.ptr(),
                    norm_w: lw.ffn_norm.ptr(),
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
                    self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [256, 1, 1], &self.stream, use_pdl), &mut add_fn)?;
                }
            }

            // FFN (Dense lead or MoE + Shared Expert) + next norm
            let next_norm_ptr = if il + 1 < n_layer {
                self.weights.layers[il + 1].attn_norm.ptr()
            } else if head != FlintHead::Skip {
                self.weights.out_norm.ptr()
            } else {
                0
            };

            match &lw.ffn {
                DevFlintFfn::Dense { w_gu, w_down } => {
                    let lff = self.local_cfg.n_ff as usize;
                    let fused_gu = match w_gu {
                        DevGu::Fused(w) => {
                            w.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0)?;
                            true
                        }
                        DevGu::Split { w_gate, w_up } => {
                            w_gate.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0)?;
                            w_up.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_up.ptr(), m, 1, 0.0, 0)?;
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
                    unsafe {
                        self.kernels.launch("fl_swiglu_q8", &pdl_cfg([(lff as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream, use_pdl), &mut sw)?;
                    }
                    w_down.launch_prequant(&self.kernels, &self.stream, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_ffn_down.ptr(), m, partial_mode, 0.0, 0)?;
                    if let Some(ep) = &self.tp_ep {
                        if m == 1 {
                            ep.launch_allreduce_bf16(
                                &self.kernels,
                                &self.stream,
                                (2 * il + 1) as i32,
                                self.scratch.d_ffn_down.ptr(),
                                0,
                                next_norm_ptr,
                                self.scratch.d_h.ptr(),
                                self.scratch.d_xn_bf16.ptr(),
                                self.scratch.d_xn_q8.ptr(),
                                self.scratch.d_xn_ds.ptr(),
                                1,
                                e,
                                -eps,
                            )?;
                        } else {
                            ep.launch_allreduce_bf16(&self.kernels, &self.stream, (2 * il + 1) as i32, self.scratch.d_ffn_down.ptr(), 0, 0, self.scratch.d_ffn_down.ptr(), 0, 0, 0, m, e, eps)?;
                            let mut add_next = FlintElemArgs {
                                h: self.scratch.d_h.ptr(),
                                sub_in: self.scratch.d_ffn_down.ptr(),
                                norm_w: next_norm_ptr,
                                out_bf16: self.scratch.d_xn_bf16.ptr(),
                                out_q8: self.scratch.d_xn_q8.ptr(),
                                out_ds: self.scratch.d_xn_ds.ptr(),
                                m: m as i32,
                                dim: e as i32,
                                flags: 1,
                                eps,
                                ..Default::default()
                            };
                            unsafe {
                                self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut add_next)?;
                            }
                        }
                    } else {
                        let mut add_next = FlintElemArgs {
                            h: self.scratch.d_h.ptr(),
                            sub_in: self.scratch.d_ffn_down.ptr(),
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
                            self.kernels.launch("fl_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [256, 1, 1], &self.stream, use_pdl), &mut add_next)?;
                        }
                    }
                }
                DevFlintFfn::Moe { w_router, experts, w_sh_gu, w_sh_down } => {
                    let lsh = self.local_cfg.n_ff_shexp as usize;
                    // Fork shared expert (`w_sh_gu` -> `fl_swiglu_q8` -> `w_sh_down`) onto `stream_aux` so it runs
                    // in parallel with `w_router` -> `fl_router_topk` -> `experts` (captured as a parallel CUDA Graph DAG)!
                    let use_aux = !env_flag("FLINT_NO_AUX_STREAM");
                    let sh_stream = if use_aux {
                        self.ev_fork.record(&self.stream)?;
                        self.ev_fork.wait_on(&self.stream_aux)?;
                        &self.stream_aux
                    } else {
                        &self.stream
                    };

                    w_router.launch_prequant(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.moe.router.ptr(), m, 1, 0.0, 0)?;
                    let fused_gu = match w_sh_gu {
                        DevGu::Fused(w) => {
                            w.launch_prequant(&self.kernels, sh_stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0)?;
                            true
                        }
                        DevGu::Split { w_gate, w_up } => {
                            w_gate.launch_prequant(&self.kernels, sh_stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0)?;
                            w_up.launch_prequant(&self.kernels, sh_stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_up.ptr(), m, 1, 0.0, 0)?;
                            false
                        }
                    };

                    let mut ma = FlintMoeArgs {
                        gate_in: self.scratch.d_ffn_gate.ptr(),
                        up_in: self.scratch.d_ffn_up.ptr(),
                        sw_bf16: self.scratch.d_ffn_bf16.ptr(),
                        sw_q8: self.scratch.d_ffn_q8.ptr(),
                        sw_ds: self.scratch.d_ffn_ds.ptr(),
                        sh_down: self.scratch.d_ffn_down.ptr(),
                        h_or_bf16: if is_tp { self.scratch.d_moe_bf16_part.ptr() } else { self.scratch.d_h.ptr() },
                        next_norm_w: if is_tp { 0 } else { next_norm_ptr },
                        next_bf16: self.scratch.d_xn_bf16.ptr(),
                        next_q8: self.scratch.d_xn_q8.ptr(),
                        next_ds: self.scratch.d_xn_ds.ptr(),
                        m: m as i32,
                        dim: lsh as i32,
                        n_experts: self.full_cfg.n_expert as i32,
                        top_k: self.full_cfg.n_expert_used as i32,
                        gating_and_flags: (self.full_cfg.expert_gating_func as i32)
                            | if self.full_cfg.expert_weights_norm { 0x100 } else { 0 }
                            | if is_tp { 0x200 } else { 0 }
                            | if fused_gu { 0x400 } else { 0 },
                        route_scale: self.full_cfg.expert_weights_scale,
                        eps,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("fl_swiglu_q8", &pdl_cfg([(lsh as u32).div_ceil(256), m as u32, 1], [256, 1, 1], sh_stream, use_pdl), &mut ma)?;
                    }
                    w_sh_down.launch_prequant(&self.kernels, sh_stream, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_ffn_down.ptr(), m, 1, 0.0, 0)?;
                    if use_aux {
                        self.ev_join.record(&self.stream_aux)?;
                    }
                    self.scratch.moe.launch_routed(
                        &self.kernels,
                        &self.stream,
                        experts,
                        &mut ma,
                        [self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr()],
                    )?;
                    if use_aux {
                        self.ev_join.wait_on(&self.stream)?;
                    }

                    ma.dim = e as i32;
                    unsafe {
                        self.kernels.launch("fl_moe_shexp_combine", &pdl_cfg([m as u32, 1, 1], [256, 1, 1], &self.stream, use_pdl), &mut ma)?;
                    }
                    if let Some(ep) = &self.tp_ep {
                        if m == 1 {
                            ep.launch_allreduce_bf16(
                                &self.kernels,
                                &self.stream,
                                (2 * il + 1) as i32,
                                self.scratch.d_moe_bf16_part.ptr(),
                                0,
                                next_norm_ptr,
                                self.scratch.d_h.ptr(),
                                self.scratch.d_xn_bf16.ptr(),
                                self.scratch.d_xn_q8.ptr(),
                                self.scratch.d_xn_ds.ptr(),
                                1,
                                e,
                                -eps,
                            )?;
                        } else {
                            ep.launch_allreduce_bf16(&self.kernels, &self.stream, (2 * il + 1) as i32, self.scratch.d_moe_bf16_part.ptr(), 0, 0, self.scratch.d_moe_bf16_part.ptr(), 0, 0, 0, m, e, eps)?;
                            let mut add_next = FlintElemArgs {
                                h: self.scratch.d_h.ptr(),
                                sub_in: self.scratch.d_moe_bf16_part.ptr(),
                                norm_w: next_norm_ptr,
                                out_bf16: self.scratch.d_xn_bf16.ptr(),
                                out_q8: self.scratch.d_xn_q8.ptr(),
                                out_ds: self.scratch.d_xn_ds.ptr(),
                                m: m as i32,
                                dim: e as i32,
                                flags: 1,
                                eps,
                                ..Default::default()
                            };
                            unsafe {
                                self.kernels.launch("fl_res_add_rmsnorm_q8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut add_next)?;
                            }
                        }
                    }
                }
            }
        }

        // 3. Final output head
        if head != FlintHead::Skip {
            let head_m = if head == FlintHead::VerifyAll { m } else { 1 };
            let row0 = m - head_m;
            let bf_ptr = self.scratch.d_xn_bf16.ptr() + (row0 * e * 2) as u64;
            let q8_ptr = self.scratch.d_xn_q8.ptr() + (row0 * e) as u64;
            let ds_ptr = self.scratch.d_xn_ds.ptr() + (row0 * (e / 16) * 8) as u64;
            if head != FlintHead::LastLogits && self.weights.w_output.is_q6kp() && head_m <= 4 {
                if let Some(ep) = &self.tp_ep {
                    self.weights.w_output.launch_q6kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        q8_ptr,
                        ds_ptr,
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        head_m,
                        0,
                    )?;
                    ep.launch_vocab_argmax_ex(
                        &self.kernels,
                        &self.stream,
                        (2 * n_layer) as i32,
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        self.scratch.d_argmax.ptr(),
                        head_m,
                        1,
                        self.weights.vocab_offset,
                        self.full_cfg.vocab_size as usize,
                        0.0,
                        2,
                    )?;
                } else {
                    self.weights.w_output.launch_q6kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        q8_ptr,
                        ds_ptr,
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        0,
                        self.scratch.d_argmax.ptr(),
                        head_m,
                        0,
                    )?;
                }
            } else {
                self.weights.w_output.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    bf_ptr,
                    q8_ptr,
                    ds_ptr,
                    self.scratch.d_logits.ptr(),
                    head_m,
                    1,
                    0.0,
                    0,
                )?;
                if head == FlintHead::LastLogits {
                    return Ok(());
                }
                if let Some(ep) = &self.tp_ep {
                    let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                    let mut aa = Q4ArgmaxArgs {
                        logits: self.scratch.d_logits.ptr(),
                        part_vals: self.scratch.d_am_vals.ptr(),
                        part_idxs: self.scratch.d_am_idxs.ptr(),
                        out_toks: self.scratch.d_argmax.ptr(),
                        m: head_m as i32,
                        vocab: self.weights.local_vocab as i32,
                        num_parts,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch("q4_argmax_stage1", &pdl_cfg([num_parts as u32, head_m as u32, 1], [256, 1, 1], &self.stream, head_m <= 4), &mut aa)?;
                    }
                    ep.launch_vocab_argmax_ex(
                        &self.kernels,
                        &self.stream,
                        (2 * n_layer) as i32,
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        self.scratch.d_argmax.ptr(),
                        head_m,
                        num_parts as usize,
                        self.weights.vocab_offset,
                        self.full_cfg.vocab_size as usize,
                        0.0,
                        2,
                    )?;
                } else {
                    let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                    let mut aa = Q4ArgmaxArgs {
                        logits: self.scratch.d_logits.ptr(),
                        part_vals: self.scratch.d_am_vals.ptr(),
                        part_idxs: self.scratch.d_am_idxs.ptr(),
                        out_toks: self.scratch.d_argmax.ptr(),
                        m: head_m as i32,
                        vocab: self.weights.local_vocab as i32,
                        num_parts,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch("q4_argmax_stage1", &pdl_cfg([num_parts as u32, head_m as u32, 1], [256, 1, 1], &self.stream, head_m == 1), &mut aa)?;
                        self.kernels.launch("q4_argmax_stage2", &pdl_cfg([1, head_m as u32, 1], [64, 1, 1], &self.stream, head_m == 1), &mut aa)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        self.advance_m1(tok, pos, FlintHead::LastArgmax)?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax.read(0, &mut id_bytes)?;
        Ok(u32::from_le_bytes(id_bytes))
    }

    fn advance_m1(&mut self, tok: u32, pos: usize, head: FlintHead) -> Result<()> {
        ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        self.scratch.d_tokens.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        let frame = [pos as u32, 0u32, 0u32, 1u32];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        let use_graph = !env_flag("FLINT_NO_GRAPH");
        let slot = usize::from(head == FlintHead::LastLogits);
        if use_graph {
            if let Some(exec) = self.graph_m1[slot].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.m1_warmed[slot] {
                self.launch_trunk_body(1, head)?;
                self.m1_warmed[slot] = true;
            } else {
                self.graph_m1[slot] = try_capture_graph(&self.stream, || self.launch_trunk_body(1, head))?;
            }
        } else {
            self.launch_trunk_body(1, head)?;
        }

        self.stream.synchronize()?;
        self.last_head_row0 = 0;
        if self.tok_hist.len() <= pos {
            self.tok_hist.resize(pos + 1, 0);
        }
        self.tok_hist[pos] = tok;
        self.record_kv_written(pos, &[tok]);
        Ok(())
    }

    pub fn verify_batch(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = toks.len();
        ensure!((2..=4).contains(&m), "Flint verify_batch expects m in 2..=4, got {m}");
        ensure!(pos0 + m <= self.ctx_cap, "Flint verify_batch exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        let toks_i32: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&toks_i32), &self.stream)?;
        let frame = [pos0 as u32, 0u32, 0u32, m as u32];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        let slot = m - 2;
        let use_graph = !env_flag("FLINT_NO_GRAPH");
        if use_graph {
            if let Some(exec) = self.graph_verify[slot].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.verify_warmed[slot] {
                self.launch_trunk_body(m, FlintHead::VerifyAll)?;
                self.verify_warmed[slot] = true;
            } else {
                self.graph_verify[slot] = try_capture_graph(&self.stream, || self.launch_trunk_body(m, FlintHead::VerifyAll))?;
            }
        } else {
            self.launch_trunk_body(m, FlintHead::VerifyAll)?;
        }
        self.stream.synchronize()?;
        self.last_head_row0 = 0;
        let mut out = vec![0u32; m];
        self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub fn read_local_logits(&self) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        if self.weights.w_output.is_q6kp() {
            let e = self.full_cfg.n_embd as usize;
            let row0 = self.last_head_row0;
            self.weights.w_output.launch_prequant(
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
            self.stream.synchronize()?;
        }
        let mut out = vec![0.0f32; self.weights.local_vocab];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let arg = self.step_m1(tok, pos)?;
        let logits = self.read_local_logits()?;
        Ok((arg, logits))
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.ctx_cap, "prompt len {} at pos {pos} exceeds ctx {}", prompt.len(), self.ctx_cap);
        self.ctx.bind()?;
        let mut off = 0usize;
        let mut last_pred = 0u32;
        while off < prompt.len() {
            cancel::check_single_rank(self.tp_ep.is_some())?;
            let take = (prompt.len() - off).min(self.chunk);
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            let toks_i32: Vec<i32> = slice.iter().map(|&t| t as i32).collect();
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&toks_i32), &self.stream)?;
            let frame = [pos as u32, 0u32, 0u32, take as u32];
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;
            let head = if is_last { FlintHead::LastArgmax } else { FlintHead::Skip };
            self.launch_trunk_body(take, head)?;
            if is_last {
                self.last_head_row0 = take - 1;
            }
            self.record_kv_written(pos, slice);
            self.tok_hist.extend_from_slice(slice);
            pos += take;
            off += take;
            if !is_last && prompt.len() - off <= self.chunk {
                self.save_prefix_ckpt()?;
            }
            if is_last {
                self.stream.synchronize()?;
                let mut id_bytes = [0u8; 4];
                self.scratch.d_argmax.read(0, &mut id_bytes)?;
                last_pred = i32::from_le_bytes(id_bytes) as u32;
            }
        }
        Ok(last_pred)
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.len() < 16 {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset(prefix)?;
        let suffix = &prefix[hit..];
        if !suffix.is_empty() {
            let _ = self.prefill(suffix)?;
            let _ = self.save_prefix_ckpt();
        }
        Ok(hit)
    }

    pub fn eval_local_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        let hit = self.restore_prefix_or_reset(ids)?;
        let suffix = &ids[hit..];
        if !suffix.is_empty() {
            let _ = self.prefill(suffix)?;
        }
        let logits = self.read_local_logits()?;
        Ok((logits, hit))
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
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut stats = CudaSpecStats::default();
        let sampling = sample.filter(|(cfg, _)| cfg.temp > 0.0);
        let mut rng = sample.map(|(_, seed)| seed).unwrap_or(1);

        let t0 = std::time::Instant::now();
        let mut next_tok = self.prefill(prompt)?;
        let mut logits = Vec::new();
        if let Some((cfg, _)) = sampling {
            logits = self.read_local_logits()?;
            next_tok = sample_host_logits(&logits, cfg, &mut rng);
        }
        let _ = self.save_prefix_ckpt();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let use_burst = sampling.is_none()
            && self.tp_ep.is_none()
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
                    self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                    self.record_kv_written(pos, &batch[..eff_keep]);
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
            let _ = self.save_prefix_ckpt();
            return Ok(stats);
        }

        while emitted < max_new && pos < self.ctx_cap {
            let tv = std::time::Instant::now();
            next_tok = if let Some((cfg, _)) = sampling {
                self.advance_m1(next_tok, pos, FlintHead::LastLogits)?;
                self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                sample_host_logits(&logits, cfg, &mut rng)
            } else {
                self.step_m1(next_tok, pos)?
            };
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            emitted += 1;
            if !sink(next_tok) {
                break;
            }
        }
        let _ = self.save_prefix_ckpt();
        Ok(stats)
    }
}
