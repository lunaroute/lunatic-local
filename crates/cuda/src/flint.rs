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

    /// Repack every `NVFP4` projection into the warp-coalesced `sm_120a`/`sm_121a` MMA layout so the
    /// `W4A16`/`W4A8`/`W4A4`/`MXFP8` kernels run instead of the generic `qsc_gemv`/`imma32_nvfp4` path.
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        for lw in &mut self.layers {
            match &mut lw.w_qkv {
                DevQkv::Fused(w) => {
                    w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
                DevQkv::Split { w_q, w_k, w_v } => {
                    w_q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_k.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    w_v.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
            }
            lw.w_o.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            match &mut lw.ffn {
                DevFlintFfn::Dense { w_gu, w_down } => {
                    match w_gu {
                        DevGu::Fused(w) => {
                            w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                        }
                        DevGu::Split { w_gate, w_up } => {
                            w_gate.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                            w_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                        }
                    }
                    w_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
                DevFlintFfn::Moe { w_router, w_sh_gu, w_sh_down, .. } => {
                    w_router.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                    match w_sh_gu {
                        DevGu::Fused(w) => {
                            w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                        }
                        DevGu::Split { w_gate, w_up } => {
                            w_gate.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                            w_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                        }
                    }
                    w_sh_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                }
            }
        }
        self.w_output.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        Ok(())
    }
}

/// Bytes for one stream's Split-K / `x`-quant scratch: the worst-case `x` is an MXFP8 quant
/// (`<= 2 B/elem`) plus up to 4 FP32 Split-K partial planes of a `min(max_rows, 512) x rows_out`
/// output (`split_k > 1` only exists while the grid is under `2 * sm_count` tiles, i.e. small `m`).
fn splitk_scratch_bytes(max_rows: usize, cols: usize, rows_out: usize) -> usize {
    max_rows.next_multiple_of(8) * cols * 2 + 65_536 + max_rows.min(512) * rows_out * 4 * 4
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
    /// Main-stream scratch for the repacked NVFP4 `x` quant + Split-K partial planes.
    d_splitk: DeviceBuffer,
    /// Shared-expert (`stream_aux`) copy: the shared expert overlaps the router + routed MoE, so
    /// the two streams never share Split-K partials.
    d_splitk_aux: DeviceBuffer,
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
        // Split-K / `x`-quant scratch for the repacked NVFP4 path: the shared expert runs on
        // `stream_aux` beside the router + routed MoE, so the two streams get separate buffers.
        let max_cols = e
            .max(local_cfg.n_ff as usize)
            .max(local_cfg.n_ff_shexp as usize)
            .max(local_cfg.n_ff_exp as usize);
        let max_out = (2 * local_cfg.n_ff as usize)
            .max((nh + 2 * nkv) * hd)
            .max(e)
            .max(2 * lff_max)
            .max(2 * inter);
        let splitk_bytes = splitk_scratch_bytes(max_rows, max_cols, max_out);
        let splitk_aux_bytes = splitk_scratch_bytes(
            max_rows,
            e.max(local_cfg.n_ff_shexp as usize),
            (2 * local_cfg.n_ff_shexp as usize).max(e),
        );

        Ok(Self {
            d_tokens: alloc(max_rows * 4)?,
            d_frame: alloc((4 + max_rows + 2 * 256) * 4)?,
            d_h: alloc(max_rows * e * 4)?,
            d_xn_bf16: alloc(max_rows * e * 2)?,
            d_xn_q8: alloc(max_rows * e)?,
            d_xn_ds: alloc(max_rows * (e / 16) * 8)?,
            d_q: alloc(max_rows * nh * hd * 4)?,
            d_k: alloc(max_rows * (nh + 2 * nkv) * hd * 4)?, // holds separate K OR fused `[Q ; K ; V]`
            d_v: alloc(max_rows * nkv * hd * 4)?,
            d_part_o: alloc(8 * FLINT_SPLIT_K_GLOB * nh * hd * 4)?,
            d_part_ml: alloc(8 * FLINT_SPLIT_K_GLOB * nh * 8)?,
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
            d_logits: alloc(8 * local_vocab * 4)?,
            d_q6kp_xabs: alloc(8 * (e / 16).max(1) * 4)?,
            d_q6kp_meta: alloc(8 * 32)?,
            d_am_vals: alloc(8 * 64 * 4)?,
            d_am_idxs: alloc(8 * 64 * 4)?,
            d_argmax: alloc(8 * 4)?,
            d_splitk: alloc(splitk_bytes)?,
            d_splitk_aux: alloc(splitk_aux_bytes)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlintHead {
    Skip,
    LastArgmax,
    LastLogits,
    VerifyAll,
    VerifyLogits,
}

struct FlintPrefixSlot {
    tokens: Vec<u32>,
    d_swa_kv_copy: DeviceBuffer,
    df_kv_copy: Option<crate::dflash::DFlashKvSnapshot>,
}

struct FlintDFlashState {
    dflash: crate::dflash::DFlashCuda,
    /// Full unsharded `output.weight` on Rank 0 at `TP=2` (since `self.weights.w_output` is vocab-sharded).
    dflash_w_out: Option<QscLinear>,
    graph_m1_tap: [Option<GraphExec>; 2],
    m1_tap_warmed: [bool; 2],
    graph_verify_tap: [Option<GraphExec>; 7],
    verify_tap_warmed: [bool; 7],
    graph_verify_logits_tap: [Option<GraphExec>; 7],
    verify_logits_tap_warmed: [bool; 7],
}

pub fn validate_flint_dflash_cfg(
    target_embd: usize,
    target_layers_total: usize,
    draft_embd: usize,
    block_size: usize,
    target_layers: &[usize],
) -> Result<()> {
    ensure!(
        draft_embd == target_embd,
        "Flint DFlash n_embd {draft_embd} != target n_embd {target_embd}"
    );
    ensure!(
        (2..=8).contains(&block_size),
        "Flint DFlash block_size {block_size} outside supported 2..=8"
    );
    ensure!(!target_layers.is_empty(), "Flint DFlash target_layers is empty");
    for &tl in target_layers {
        ensure!(
            tl < target_layers_total,
            "Flint DFlash target_layer {tl} >= target n_layer {target_layers_total}"
        );
    }
    Ok(())
}

pub fn check_flint_dflash_vram_headroom(free_bytes: usize, force: bool) -> Result<()> {
    const MIN_FREE: usize = 1usize << 30;
    ensure!(
        force || free_bytes >= MIN_FREE,
        "insufficient free VRAM ({:.2} GiB < 1.00 GiB) to attach Flint DFlash drafter",
        free_bytes as f64 / (1u64 << 30) as f64
    );
    Ok(())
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
    graph_verify: [Option<GraphExec>; 7],
    m1_warmed: [bool; 2],
    verify_warmed: [bool; 7],
    dflash: Option<FlintDFlashState>,
    last_head_row0: usize,
    vram_baseline_free: usize,
    model_path: std::path::PathBuf,
    kv_snapshot: Option<(std::path::PathBuf, [u64; 3])>,
}

/// Cluster-wide parameters planned by Rank 0 for 2-node RDMA `TP=2` Flint.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FlintClusterPlan {
    pub eff_chunk: usize,
    pub kv_q8: bool,
    pub n_prefix_slots: usize,
    pub cluster_total_vram: usize,
    pub slot_stride_elems: usize,
    pub syncs_per_step: i32,
}

/// Optional cluster-synced overrides for [`FlintCuda::open_single_tp_rank`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FlintRankOverrides {
    pub kv_q8: Option<bool>,
    pub n_prefix_slots: Option<usize>,
    pub cluster_total_vram: Option<usize>,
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
        let free_before = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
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
        let mut me = Self::finish_open(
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
            FlintRankOverrides::default(),
        )?;
        me.model_path = g.path.clone();
        me.kv_snapshot = crate::kv_snapshot::env_path(&g.path);
        Ok(me)
    }

    /// Cluster-wide parameters planned by Rank 0 and transmitted to Rank 1 during 2-node RDMA
    /// `TP=2` handshake so both nodes agree on chunk size, KV quantization, prefix-slot count,
    /// and RDMA ring sizing.
    pub(crate) fn plan_cluster_tp2_params(
        g: &Gguf,
        ctx_len: usize,
        chunk: usize,
        dev0: Device,
    ) -> Result<FlintClusterPlan> {
        let full_cfg = FlintCudaConfig::from_gguf(g)?;
        let _ = full_cfg.sharded(2)?;
        let ctx0 = Context::primary(&dev0)?;
        let (_, total0) = ctx0.mem_info().unwrap_or((0, 0));
        let max_ch = if total0 >= 40 * (1usize << 30) { 2048 } else { 1024 };
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let eff_chunk = chunk.clamp(16, max_ch).min(ctx_aligned).max(16);
        let kv_q8 = match std::env::var("FLINT_KV_Q8").ok().as_deref() {
            Some("0") | Some("false") => false,
            Some("1") | Some("true") => true,
            _ => !(total0 >= 80 * (1usize << 30) && ctx_aligned <= 131_072),
        };
        let n_prefix_slots = if total0 >= 40 * (1usize << 30) { 4usize } else { 2usize };
        let syncs_per_step = ((2 * full_cfg.n_layer as usize + 8) as i32).max(TP2_DEFAULT_SYNCS_PER_STEP);
        let slot_stride_elems = (eff_chunk.max(16) * (full_cfg.n_embd as usize).max(256)).next_multiple_of(128);
        Ok(FlintClusterPlan {
            eff_chunk,
            kv_q8,
            n_prefix_slots,
            cluster_total_vram: total0,
            slot_stride_elems,
            syncs_per_step,
        })
    }

    /// Open a single `TP=2` rank (`rank = 0` or `1`) bound to a caller-supplied `TpRankEndpoints`
    /// (used by 2-node RoCEv2 RDMA cluster `TP=2`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_single_tp_rank(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        eff_chunk: usize,
        tp_ep: TpRankEndpoints,
        overrides: FlintRankOverrides,
    ) -> Result<Self> {
        let rank = tp_ep.rank;
        ensure!(rank < 2 && tp_ep.n_ranks == 2, "Flint single TP rank requires rank 0/1 of 2");
        let full_cfg = FlintCudaConfig::from_gguf(g)?;
        let local_cfg = full_cfg.sharded(2)?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let weights = FlintWeights::load(&ctx, g, sc, &full_cfg, &local_cfg, None, rank, 2)?;
        let cluster_total_vram = overrides.cluster_total_vram.unwrap_or(total_vram);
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
            overrides,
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
            FlintRankOverrides::default(),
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
            FlintRankOverrides::default(),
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
        overrides: FlintRankOverrides,
    ) -> Result<Self> {
        let _ = weights.w_output.enable_q6kp_screen(&ctx, &kernels, &stream)?;
        weights.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let eff_chunk = chunk.min(ctx_aligned).max(16);
        let kv_q8 = overrides.kv_q8.unwrap_or_else(|| match std::env::var("FLINT_KV_Q8").ok().as_deref() {
            Some("0") | Some("false") => false,
            Some("1") | Some("true") => true,
            // Lossless FP16 KV on >=80 GiB cards / 128 GB GB10 up to 128K (+22% 32K prefill);
            // keep Q8_0 KV default on 16-48 GiB cards so 128K still fits a single 24 GiB GPU.
            _ => !(cluster_total_vram >= 80 * (1usize << 30) && ctx_aligned <= 131_072),
        });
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
        let n_prefix_slots = overrides
            .n_prefix_slots
            .unwrap_or_else(|| if cluster_total_vram >= 40 * (1usize << 30) { 4usize } else { 2usize });
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        for _ in 0..n_prefix_slots {
            prefix_slots.push(FlintPrefixSlot {
                tokens: Vec::new(),
                d_swa_kv_copy: DeviceBuffer::alloc(&ctx, swa_kv_bytes)?,
                df_kv_copy: None,
            });
        }

        let scratch = FlintScratch::allocate(&ctx, &full_cfg, &local_cfg, eff_chunk.max(8), weights.local_vocab)?;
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
            graph_verify: Default::default(),
            m1_warmed: [false, false],
            verify_warmed: [false; 7],
            dflash: None,
            last_head_row0: 0,
            vram_baseline_free: free_before,
            model_path: std::path::PathBuf::new(),
            kv_snapshot: None,
        })
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_summary(&self) -> Option<String> {
        let df = self.dflash.as_ref()?;
        let kind = if df.dflash.cfg.is_dflash2 { "dflash2" } else { "dflash" };
        Some(format!("{kind} B={}", df.dflash.cfg.block_size))
    }

    pub fn attach_dflash(&mut self, draft_path: &std::path::Path, g_tgt: &Gguf, sc_tgt: &Sidecar) -> Result<()> {
        self.ctx.bind()?;
        let free_b = self
            .ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| self.ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        check_flint_dflash_vram_headroom(free_b, env_flag("LUNATIC_FORCE_DFLASH"))?;
        let lm_name = if sc_tgt.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let sc_f = read_weight_scale_scalar(g_tgt, lm_name)?;
        let was_q6kp = self.weights.w_output.is_q6kp();
        if was_q6kp {
            self.weights.w_output = if self.tp_ep.is_some() {
                QscLinear::upload_submatrix(
                    &self.ctx,
                    sc_tgt,
                    lm_name,
                    self.weights.vocab_offset,
                    self.weights.local_vocab,
                    0,
                    self.full_cfg.n_embd as usize,
                    sc_f,
                    false,
                )?
            } else {
                QscLinear::upload_full(&self.ctx, sc_tgt, lm_name, sc_f, false)?
            };
            self.weights.w_output.enable_nvfp4_rep_sm120(&self.ctx, &self.kernels, &self.stream)?;
            self.graph_m1 = [None, None];
            self.graph_verify = Default::default();
            self.m1_warmed = [false, false];
            self.verify_warmed = [false; 7];
        }
        let dflash_w_out = if self.tp_ep.is_some() {
            let mut w = QscLinear::upload_full(&self.ctx, sc_tgt, lm_name, sc_f, false)?;
            w.enable_nvfp4_rep_sm120(&self.ctx, &self.kernels, &self.stream)?;
            Some(w)
        } else {
            None
        };
        let dflash = match crate::dflash::DFlashCuda::open_from_path(
            &self.ctx,
            draft_path,
            g_tgt,
            sc_tgt,
            self.full_cfg.vocab_size as usize,
            self.ctx_cap,
            self.chunk,
        ) {
            Ok(df) => df,
            Err(e) => {
                if was_q6kp {
                    let _ = self.weights.w_output.enable_q6kp_screen(&self.ctx, &self.kernels, &self.stream);
                }
                return Err(e);
            }
        };
        if let Err(e) = validate_flint_dflash_cfg(
            self.full_cfg.n_embd as usize,
            self.full_cfg.n_layer as usize,
            dflash.cfg.n_embd,
            dflash.cfg.block_size,
            &dflash.cfg.target_layers,
        ) {
            drop(dflash);
            if was_q6kp {
                let _ = self.weights.w_output.enable_q6kp_screen(&self.ctx, &self.kernels, &self.stream);
            }
            return Err(e);
        }
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.df_kv_copy = None;
        }
        self.dflash = Some(FlintDFlashState {
            dflash,
            dflash_w_out,
            graph_m1_tap: [None, None],
            m1_tap_warmed: [false, false],
            graph_verify_tap: Default::default(),
            verify_tap_warmed: [false; 7],
            graph_verify_logits_tap: Default::default(),
            verify_logits_tap_warmed: [false; 7],
        });
        Ok(())
    }

    /// Prepare Rank 1 of `Tp2Flint` for lockstep block-8 DFlash verification (0 drafter VRAM on Rank 1;
    /// unpacks `w_output` if it was `Q6KP`-repacked so `m = 5..=8` verification runs cleanly).
    pub fn attach_dflash_tp2_worker(&mut self, g_tgt: &Gguf, sc_tgt: &Sidecar) -> Result<()> {
        self.ctx.bind()?;
        if self.weights.w_output.is_q6kp() {
            let lm_name = if sc_tgt.tensor("output.weight").is_some() {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            let sc_f = read_weight_scale_scalar(g_tgt, lm_name)?;
            self.weights.w_output = QscLinear::upload_submatrix(
                &self.ctx,
                sc_tgt,
                lm_name,
                self.weights.vocab_offset,
                self.weights.local_vocab,
                0,
                self.full_cfg.n_embd as usize,
                sc_f,
                false,
            )?;
            self.weights.w_output.enable_nvfp4_rep_sm120(&self.ctx, &self.kernels, &self.stream)?;
            self.graph_m1 = [None, None];
            self.graph_verify = Default::default();
            self.m1_warmed = [false, false];
            self.verify_warmed = [false; 7];
        }
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.df_kv_copy = None;
        }
        Ok(())
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".to_string())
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
        let nkv = self.local_cfg.n_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let kv_head_u32 = if self.kv_q8 { 34usize } else { hd / 2 };
        let kv_tok_bytes = 2 * nkv * kv_head_u32 * 4;
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::Flint,
            ident,
            ctx_cap: self.ctx_cap,
            kv_q8: self.kv_q8,
            n_layers: self.full_cfg.n_swa_layers() + self.full_cfg.n_global_layers(),
            kv_tok_bytes,
            mtp: false,
        }
    }

    /// `serve --kv-snapshot`: dump the live `TP = 1` SWA + Global KV `[0..len)` atomically.
    pub fn save_kv_snapshot(&self) -> Result<bool> {
        if self.tp_ep.is_some() {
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

        let nkv = self.local_cfg.n_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let kv_head_u32 = if self.kv_q8 { 34usize } else { hd / 2 };
        let kv_tok_bytes = 2 * nkv * kv_head_u32 * 4;
        let glob_row_bytes = len * kv_tok_bytes;
        let glob_layer_stride = self.ctx_cap * kv_tok_bytes;
        let n_glob = self.full_cfg.n_global_layers();

        let mut w = crate::kv_snapshot::Writer::new(&self.kv_snapshot_header(ident));
        w.usize(self.swa_ring_len);
        w.usize(len);
        w.tokens(&self.tok_hist);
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
            "Flint: saved kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            raw.len() as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(true)
    }

    /// `serve --kv-snapshot`: restore a matching snapshot at startup; mismatches start cold cleanly.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        if self.tp_ep.is_some() {
            return Ok(false);
        }
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("Flint: kv snapshot {} unreadable: {e}", path.display());
                return Ok(false);
            }
        };
        let t0 = std::time::Instant::now();
        match self.apply_kv_snapshot(&bytes, ident) {
            Ok(len) => {
                eprintln!(
                    "Flint: restored kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Flint: kv snapshot {} ignored: {e}", path.display());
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

        let nkv = self.local_cfg.n_kv as usize;
        let hd = self.local_cfg.head_dim as usize;
        let kv_head_u32 = if self.kv_q8 { 34usize } else { hd / 2 };
        let kv_tok_bytes = 2 * nkv * kv_head_u32 * 4;
        let glob_row_bytes = len * kv_tok_bytes;
        let glob_layer_stride = self.ctx_cap * kv_tok_bytes;
        let n_glob = self.full_cfg.n_global_layers();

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

        if let Some(ref mut df) = self.dflash {
            df.dflash.reset();
        }
        self.tok_hist = tok_hist.clone();
        self.gpu_kv_tokens = tok_hist;
        self.last_prefix_hit = 0;
        let _ = self.save_prefix_ckpt();
        Ok(len)
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.last_prefix_hit = 0;
        if let Some(df) = &mut self.dflash {
            df.dflash.reset();
        }
        for ps in &mut self.prefix_slots {
            ps.tokens.clear();
            ps.df_kv_copy = None;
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
        let df_snap = match &self.dflash {
            Some(df) if df.dflash.committed_len >= len => Some(df.dflash.snapshot_kv(&self.stream, len)?),
            _ => None,
        };
        let ps = &mut self.prefix_slots[slot_idx];
        ps.tokens.clear();
        ps.tokens.extend_from_slice(&self.tok_hist);
        ps.df_kv_copy = df_snap;
        Ok(())
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        let need_df = self.dflash.is_some();
        self.prefix_slots
            .iter()
            .filter(|ps| {
                let l = ps.tokens.len();
                l > 0
                    && l < prompt.len()
                    && (!need_df || ps.df_kv_copy.as_ref().is_some_and(|s| s.pos >= l))
                    && prompt[..l] == ps.tokens[..l]
                    && self.gpu_kv_tokens.len() >= l
                    && self.gpu_kv_tokens[..l] == ps.tokens[..l]
            })
            .map(|ps| ps.tokens.len())
            .max()
            .unwrap_or(0)
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32]) -> Result<usize> {
        self.restore_prefix_or_reset_ex(prompt, false)
    }

    fn restore_prefix_or_reset_ex(&mut self, prompt: &[u32], allow_exact: bool) -> Result<usize> {
        let need_df = self.dflash.is_some();
        let mut best: Option<(usize, usize)> = None;
        let mut had_mode_mismatch = false;
        let mut had_kv_evicted = false;
        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || (allow_exact && l > prompt.len()) || (!allow_exact && l >= prompt.len()) {
                continue;
            }
            if prompt[..l] != ps.tokens[..l] {
                continue;
            }
            if self.gpu_kv_tokens.len() < l || self.gpu_kv_tokens[..l] != ps.tokens[..l] {
                had_kv_evicted = true;
                continue;
            }
            if need_df && ps.df_kv_copy.as_ref().is_none_or(|s| s.pos < l) {
                had_mode_mismatch = true;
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
        if let (Some(df), Some(snap)) = (&mut self.dflash, self.prefix_slots[si].df_kv_copy.as_ref()) {
            df.dflash.restore_kv(&self.stream, snap)?;
        }
        self.stream.synchronize()?;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.gpu_kv_tokens.truncate(l);
        self.last_prefix_hit = l;
        Ok(l)
    }

    fn launch_trunk_body(&self, m: usize, head: FlintHead) -> Result<()> {
        self.launch_trunk_body_ex(m, head, false)
    }

    fn launch_trunk_body_ex(&self, m: usize, head: FlintHead, capture_taps: bool) -> Result<()> {
        self.launch_trunk_body_seg(m, head, capture_taps, None)
    }

    fn launch_trunk_body_seg(
        &self,
        m: usize,
        head: FlintHead,
        capture_taps: bool,
        seg: Option<(usize, usize)>,
    ) -> Result<()> {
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
        // Dedicated Split-K / `x`-quant scratch for the repacked NVFP4 `W4A4` / `W4A16` / `MXFP8` path.
        let sk = Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len()));
        // Shared-expert calls run on `stream_aux`, so they must not touch `d_splitk`.
        let sk_aux = Some((self.scratch.d_splitk_aux.ptr(), self.scratch.d_splitk_aux.len()));
        // On Blackwell (`sm_120a` / `sm_121a`) `m >= 128` prefill, use `OMMA.SF.16864` `W4A4` on the repacked dense
        // projections (2x tensor-core throughput and 0.5x activation traffic vs `MXFP8`).
        let use_w4a4_pf = seg.is_none() && self.sm.has_nvfp4_hw() && m >= 128 && !env_flag("LUNATIC_NO_FLINT_W4A4_PF");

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
            // Pre-layer residual tap capture (GGUF `dflash.target_layers` = `[6, 16, 27, 37, 47]` lists 0-based layer inputs!)
            if capture_taps {
                if let Some(df) = &self.dflash {
                    if let Some(ti) = df.dflash.cfg.target_layers.iter().position(|&tl| tl == il) {
                        df.dflash.tap_pack_async(&self.kernels, &self.stream, self.scratch.d_h.ptr(), false, m, ti)?;
                    }
                }
            }
            // Q, K, V projections (single fused launch when scales match; keep MXFP8/W4A16 on attention
            // for prefix-cache parity across `m < 128` suffix vs `m >= 128` cold prefill).
            let fused_qkv = match &lw.w_qkv {
                DevQkv::Fused(w_qkv) => {
                    w_qkv.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m, 1, 0.0, 0, sk)?;
                    true
                }
                DevQkv::Split { w_q, w_k, w_v } => {
                    w_q.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q.ptr(), m, 1, 0.0, 0, sk)?;
                    w_k.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m, 1, 0.0, 0, sk)?;
                    w_v.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v.ptr(), m, 1, 0.0, 0, sk)?;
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
                | if fused_qkv { 0x40000 } else { 0 }
                | if seg.is_some() { 0x80000 } else { 0 };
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
                if let Some((n_segs, max_seg_len)) = seg {
                    let toks_per_cta = (128 / gqa_rep).max(1);
                    self.kernels.launch(
                        "fl_attn_prefill_tc",
                        &LaunchConfig::new(
                            [(max_seg_len as u32).div_ceil(toks_per_cta as u32), nkv as u32, n_segs as u32],
                            [256, 1, 1],
                            &self.stream,
                        ),
                        &mut aa,
                    )?;
                } else if m <= 8 && gqa_rep <= 8 {
                    self.kernels.launch("fl_attn_decode_gqa8_part", &pdl_cfg([nkv as u32, split_k as u32, m as u32], [256, 1, 1], &self.stream, use_pdl), &mut aa)?;
                    self.kernels.launch("fl_attn_reduce_sink_q8", &pdl_cfg([nh as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl), &mut aa)?;
                } else if m > 8 && gqa_rep <= 128 && (128 % gqa_rep) == 0 {
                    let toks_per_cta = (128 / gqa_rep).max(1);
                    self.kernels.launch("fl_attn_prefill_tc", &LaunchConfig::new([(m as u32).div_ceil(toks_per_cta as u32), nkv as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
                } else {
                    self.kernels.launch("fl_attn_splitk_part", &LaunchConfig::new([nh as u32, split_k as u32, m as u32], [128, 1, 1], &self.stream), &mut aa)?;
                    self.kernels.launch("fl_attn_reduce_sink_q8", &pdl_cfg([nh as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl), &mut aa)?;
                }
            }

            // Output projection `W_o` (+ TP=2 AllReduce #1, fused with F32 residual + ffn_norm at M=1!)
            lw.w_o.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_attn_bf16.ptr(), self.scratch.d_attn_q8.ptr(), self.scratch.d_attn_ds.ptr(), self.scratch.d_attn_out.ptr(), m, partial_mode, 0.0, 0, sk)?;
            if let Some(ep) = &self.tp_ep {
                if m <= 8 {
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
                        m,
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
            } else if head != FlintHead::Skip || seg.is_some() {
                self.weights.out_norm.ptr()
            } else {
                0
            };

            match &lw.ffn {
                DevFlintFfn::Dense { w_gu, w_down } => {
                    let lff = self.local_cfg.n_ff as usize;
                    let fused_gu = match w_gu {
                        DevGu::Fused(w) => {
                            w.launch_prequant_w4a4(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0, use_w4a4_pf, sk)?;
                            true
                        }
                        DevGu::Split { w_gate, w_up } => {
                            w_gate.launch_prequant_w4a4(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0, use_w4a4_pf, sk)?;
                            w_up.launch_prequant_w4a4(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_up.ptr(), m, 1, 0.0, 0, use_w4a4_pf, sk)?;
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
                    w_down.launch_prequant_w4a4(&self.kernels, &self.stream, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_ffn_down.ptr(), m, partial_mode, 0.0, 0, use_w4a4_pf, sk)?;
                    if let Some(ep) = &self.tp_ep {
                        if m <= 8 {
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
                                m,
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

                    // Split-K only for prefills (`m > 16`): at verify widths (`m = 2..16`) the BF16
                    // router must stay on the `M = 1`-identical GEMV/coalesced kernels or DFlash /
                    // BurstVerify greedy parity flips near-tie tokens.
                    w_router.launch_prequant_ex(&self.kernels, &self.stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.moe.router.ptr(), m, 1, 0.0, 0, if m > 16 { sk } else { None })?;
                    let fused_gu = match w_sh_gu {
                        DevGu::Fused(w) => {
                            w.launch_prequant_w4a4(&self.kernels, sh_stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0, use_w4a4_pf, sk_aux)?;
                            true
                        }
                        DevGu::Split { w_gate, w_up } => {
                            w_gate.launch_prequant_w4a4(&self.kernels, sh_stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m, 1, 0.0, 0, use_w4a4_pf, sk_aux)?;
                            w_up.launch_prequant_w4a4(&self.kernels, sh_stream, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_up.ptr(), m, 1, 0.0, 0, use_w4a4_pf, sk_aux)?;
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
                    w_sh_down.launch_prequant_w4a4(&self.kernels, sh_stream, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_ffn_down.ptr(), m, 1, 0.0, 0, use_w4a4_pf, sk_aux)?;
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
                        if m <= 8 {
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
                                m,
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
            let head_m = if matches!(head, FlintHead::VerifyAll | FlintHead::VerifyLogits) { m } else { 1 };
            let row0 = m - head_m;
            let bf_ptr = self.scratch.d_xn_bf16.ptr() + (row0 * e * 2) as u64;
            let q8_ptr = self.scratch.d_xn_q8.ptr() + (row0 * e) as u64;
            let ds_ptr = self.scratch.d_xn_ds.ptr() + (row0 * (e / 16) * 8) as u64;
            if !matches!(head, FlintHead::LastLogits | FlintHead::VerifyLogits)
                && self.weights.w_output.is_q6kp()
                && head_m <= 4
            {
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
                self.weights.w_output.launch_prequant_ex(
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
                    sk,
                )?;
                if matches!(head, FlintHead::LastLogits | FlintHead::VerifyLogits) {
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
        let has_df = self.dflash.is_some();
        if has_df {
            if use_graph {
                let exec_opt = self.dflash.as_ref().and_then(|df| df.graph_m1_tap[slot].as_ref());
                if let Some(exec) = exec_opt {
                    exec.launch(&self.stream)?;
                } else if !self.dflash.as_ref().unwrap().m1_tap_warmed[slot] {
                    self.launch_trunk_body_ex(1, head, true)?;
                    self.dflash.as_mut().unwrap().m1_tap_warmed[slot] = true;
                } else {
                    let g = try_capture_graph(&self.stream, || self.launch_trunk_body_ex(1, head, true))?;
                    self.dflash.as_mut().unwrap().graph_m1_tap[slot] = g;
                }
            } else {
                self.launch_trunk_body_ex(1, head, true)?;
            }
            if let Some(df) = &mut self.dflash {
                let w_out = df.dflash_w_out.as_ref().unwrap_or(&self.weights.w_output);
                df.dflash.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w_out, &[tok])?;
                df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, 1)?;
            }
        } else if use_graph {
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
        let max_m = if self.weights.w_output.is_q6kp() { 4 } else { 8 };
        ensure!((2..=max_m).contains(&m), "Flint verify_batch expects m in 2..={max_m}, got {m}");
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

    fn verify_dflash_tapped(&mut self, toks: &[u32], pos0: usize, head: FlintHead) -> Result<()> {
        let m = toks.len();
        ensure!((2..=8).contains(&m), "Flint DFlash verify expects m in 2..=8, got {m}");
        ensure!(pos0 + m <= self.ctx_cap, "Flint DFlash verify exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        let toks_i32: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&toks_i32), &self.stream)?;
        let frame = [pos0 as u32, 0u32, 0u32, m as u32];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        let slot = m - 2;
        if self.dflash.is_none() {
            self.launch_trunk_body_ex(m, head, false)?;
            self.stream.synchronize()?;
            self.last_head_row0 = 0;
            return Ok(());
        }
        let use_graph = !env_flag("FLINT_NO_GRAPH");
        let is_logits = head == FlintHead::VerifyLogits;
        if use_graph {
            let has_exec = self.dflash.as_ref().is_some_and(|df| {
                if is_logits { df.graph_verify_logits_tap[slot].is_some() } else { df.graph_verify_tap[slot].is_some() }
            });
            if has_exec {
                let df = self.dflash.as_ref().unwrap();
                let exec = if is_logits {
                    df.graph_verify_logits_tap[slot].as_ref().unwrap()
                } else {
                    df.graph_verify_tap[slot].as_ref().unwrap()
                };
                exec.launch(&self.stream)?;
            } else {
                let warmed = self.dflash.as_ref().unwrap();
                let w = if is_logits { warmed.verify_logits_tap_warmed[slot] } else { warmed.verify_tap_warmed[slot] };
                if !w {
                    self.launch_trunk_body_ex(m, head, true)?;
                    let df = self.dflash.as_mut().unwrap();
                    if is_logits {
                        df.verify_logits_tap_warmed[slot] = true;
                    } else {
                        df.verify_tap_warmed[slot] = true;
                    }
                } else {
                    let g = try_capture_graph(&self.stream, || self.launch_trunk_body_ex(m, head, true))?;
                    let df = self.dflash.as_mut().unwrap();
                    if is_logits {
                        df.graph_verify_logits_tap[slot] = g;
                    } else {
                        df.graph_verify_tap[slot] = g;
                    }
                }
            }
        } else {
            self.launch_trunk_body_ex(m, head, true)?;
        }
        self.stream.synchronize()?;
        self.last_head_row0 = 0;
        Ok(())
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
        let has_df = self.dflash.is_some();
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
            self.launch_trunk_body_ex(take, head, has_df)?;
            if is_last {
                self.last_head_row0 = take - 1;
            }
            if let Some(df) = &mut self.dflash {
                let w_out = df.dflash_w_out.as_ref().unwrap_or(&self.weights.w_output);
                df.dflash.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w_out, slice)?;
                df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, take)?;
            }
            self.stream.synchronize()?;
            self.record_kv_written(pos, slice);
            self.tok_hist.extend_from_slice(slice);
            pos += take;
            off += take;
            if !is_last && prompt.len() - off <= self.chunk {
                self.save_prefix_ckpt()?;
            }
            if is_last {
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
        let hit = self.restore_prefix_or_reset_ex(prefix, true)?;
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

    /// Segmented read-only multi-question decision batching for `/v1/decisions` and `/v1/systemone`.
    /// Evaluates `prefix` once, then packs independent `suffixes` into shared trunk passes while
    /// keeping `[0..prefix.len())` KV read-only and isolating every segment's RoPE & attention.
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
        let gqa_rep = self.local_cfg.n_head as usize / self.local_cfg.n_kv as usize;
        let can_tc = gqa_rep <= 128 && (128 % gqa_rep) == 0;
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
        if self.tp_ep.is_some() || !can_tc || prefix.is_empty() || suffixes.len() == 1 {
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
        let swa_free = self.swa_ring_len.saturating_sub(self.full_cfg.n_swa as usize);
        let glob_free = self.ctx_cap.saturating_sub(pos0);
        let eff_cap = self.chunk.min(swa_free).min(glob_free);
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
            let hit = self.restore_prefix_or_reset_ex(prefix, true)?;
            if hit < pos0 {
                let _ = self.prefill(&prefix[hit..])?;
                let _ = self.save_prefix_ckpt();
            }
            hit
        };
        // Truncate `gpu_kv_tokens` to `pos0`: segmented suffix writes overwrite slots `[pos0..)`
        // without corrupting `[0..pos0)`.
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
            while cursor < pending.len() && batch.len() < 256 {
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
            let mut frame = vec![0u32; 4 + sub_n + 2 * n_segs];
            let stab = 4 + sub_n;
            frame[0] = pos0 as u32;
            frame[1] = 0;
            frame[2] = stab as u32;
            frame[3] = sub_n as u32;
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
            self.launch_trunk_body_seg(sub_n, FlintHead::Skip, false, Some((n_segs, max_seg_len)))?;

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

        // Prefix `[0..pos0)` remains live and valid; handle any oversized/singleton suffixes sequentially.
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
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut stats = CudaSpecStats::default();
        let has_pp = sample.is_some_and(|(cfg, _)| cfg.has_presence_penalty());
        let sampling = sample.filter(|(cfg, _)| !cfg.is_greedy());
        let mut rng = sample.map(|(_, seed)| seed).unwrap_or(1);
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.weights.local_vocab,
        );

        let t0 = std::time::Instant::now();
        let mut next_tok = self.prefill(prompt)?;
        let mut logits = Vec::new();
        if let Some((cfg, _)) = sampling {
            logits = self.read_local_logits()?;
            next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
        }
        pp.record(next_tok);
        let _ = self.save_prefix_ckpt();
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();

        // External block-8 `Flint-DFlash2` speculative decoding (`T = 0` greedy & `T > 0` exact point-mass rejection sampling)!
        if !has_pp && self.dflash.is_some() && self.tp_ep.is_none() && !env_flag("LUNATIC_NO_DFLASH") {
            let e = self.full_cfg.n_embd as usize;
            let lv = self.weights.local_vocab;
            let cfg_bs = self.dflash.as_ref().unwrap().dflash.cfg.block_size;
            let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg_bs)
                .clamp(2, cfg_bs);
            let p_min: f32 = std::env::var("LUNATIC_DFLASH_PMIN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.45);
            let mut batch_logits = if sampling.is_some() {
                vec![0.0f32; req_bs * lv]
            } else {
                Vec::new()
            };

            while emitted < max_new && pos < self.ctx_cap {
                let rem_ctx = self.ctx_cap - pos;
                let rem_gen = max_new - emitted;
                let block_len = req_bs.min(rem_ctx).min(rem_gen + 1);
                if block_len < 2 {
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
                    continue;
                }

                let td = std::time::Instant::now();
                let anc_ptr = self.weights.embed_w.ptr() + (next_tok as u64) * (e as u64) * 2;
                let prop = {
                    let df = self.dflash.as_mut().unwrap();
                    let w_out = df.dflash_w_out.as_ref().unwrap_or(&self.weights.w_output);
                    df.dflash.propose_block(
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

                let d_use = if sampling.is_none() && p_min > 0.0 {
                    prop.p1.iter().take_while(|&&p| p >= p_min).count().max(1)
                } else {
                    prop.tokens.len()
                };
                let mut batch = Vec::with_capacity(1 + d_use);
                batch.push(next_tok);
                batch.extend_from_slice(&prop.tokens[..d_use]);

                let tv = std::time::Instant::now();
                let (n_acc, bonus) = if let Some((cfg, _)) = sampling {
                    self.verify_dflash_tapped(&batch, pos, FlintHead::VerifyLogits)?;
                    let m = batch.len();
                    self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut batch_logits[..m * lv]))?;
                    let mut acc = 0usize;
                    let mut bon = 0u32;
                    for j in 0..=d_use {
                        let drawn = sample_host_logits(&batch_logits[j * lv..(j + 1) * lv], cfg, &mut rng);
                        if j < d_use && drawn == batch[j + 1] {
                            acc += 1;
                        } else {
                            bon = drawn;
                            break;
                        }
                    }
                    (acc, bon)
                } else {
                    self.verify_dflash_tapped(&batch, pos, FlintHead::VerifyAll)?;
                    let mut preds = vec![0u32; batch.len()];
                    self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut preds))?;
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
                if let Some(df) = &mut self.dflash {
                    let w_out = df.dflash_w_out.as_ref().unwrap_or(&self.weights.w_output);
                    df.dflash.ensure_shortlist_tokens_async(
                        &self.kernels,
                        &self.stream,
                        w_out,
                        &batch[..eff_keep],
                    )?;
                    df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                }
                self.stream.synchronize()?;
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);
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
            let _ = self.save_prefix_ckpt();
            return Ok(stats);
        }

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
                crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
            } else {
                self.step_m1(next_tok, pos)?
            };
            pp.record(next_tok);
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

    /// Lockstep `TP=2` greedy DFlash-2 speculative decoding: Rank 0 (`is_leader == true`) owns the
    /// `DFlashCuda` drafter and broadcasts verified draft batches & commit lengths via `TpDraftSync`;
    /// Rank 1 (`is_leader == false`) mirrors trunk verification and KV bookkeeping in exact lockstep.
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
    /// DFlash-2 speculative decoding over `TpDraftSync`.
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
        let mut next_tok = self.prefill(prompt)?;
        if let Some((cfg, _)) = sampling {
            if is_leader {
                let mut full = self.read_local_logits()?;
                let Some(l1) = sync.wait_peer_logits(1) else {
                    return Ok(stats);
                };
                full.extend_from_slice(&l1);
                full.truncate(self.full_cfg.vocab_size as usize);
                next_tok = sample_host_logits(&full, cfg, &mut rng);
            } else {
                let l1 = self.read_local_logits()?;
                sync.publish_peer_logits(1, l1);
            }
        }
        let _ = self.save_prefix_ckpt();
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
            let cfg_bs = self.dflash.as_ref().context("Flint DFlash not attached")?.dflash.cfg.block_size;
            let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(cfg_bs)
                .clamp(2, cfg_bs);
            let p_min: f32 = std::env::var("LUNATIC_DFLASH_PMIN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.45);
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
                        self.advance_m1(next_tok, pos, FlintHead::LastLogits)?;
                        let mut full = self.read_local_logits()?;
                        let Some(l1) = sync.wait_peer_logits(round) else {
                            break;
                        };
                        full.extend_from_slice(&l1);
                        full.truncate(full_v);
                        next_tok = sample_host_logits(&full, cfg, &mut rng);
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
                    let df = self.dflash.as_mut().unwrap();
                    let w_out = df.dflash_w_out.as_ref().unwrap_or(&self.weights.w_output);
                    df.dflash.propose_block(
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
                    self.verify_dflash_tapped(&batch, pos, FlintHead::VerifyLogits)?;
                    let mut l0 = vec![0.0f32; batch.len() * lv];
                    self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut l0))?;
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
                        bon = sample_host_logits(&row_buf, cfg, &mut rng);
                    }
                    (acc, bon)
                } else {
                    self.verify_dflash_tapped(&batch, pos, FlintHead::VerifyAll)?;
                    let mut preds = vec![0u32; batch.len()];
                    self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut preds))?;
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
                if let Some(df) = &mut self.dflash {
                    let w_out = df.dflash_w_out.as_ref().unwrap_or(&self.weights.w_output);
                    df.dflash.ensure_shortlist_tokens_async(
                        &self.kernels,
                        &self.stream,
                        w_out,
                        &batch[..eff_keep],
                    )?;
                    df.dflash.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                }
                self.stream.synchronize()?;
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
            let lv = self.weights.local_vocab;
            let mut batch = [0u32; 16];
            loop {
                round += 1;
                let Some((verify_m, _d_use)) = sync.wait_batch(round, &mut batch) else {
                    break;
                };
                if verify_m == 1 {
                    if sampling.is_some() {
                        self.advance_m1(batch[0], pos, FlintHead::LastLogits)?;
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
                    self.verify_dflash_tapped(&batch[..verify_m], pos, FlintHead::VerifyLogits)?;
                    let mut l1 = vec![0.0f32; verify_m * lv];
                    self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut l1))?;
                    sync.publish_peer_logits(round, l1);
                } else {
                    let _ = self.verify_batch(&batch[..verify_m], pos)?;
                }
                let Some((eff_keep, _bonus, done)) = sync.wait_post(round) else {
                    break;
                };
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                pos += eff_keep;
                if done {
                    break;
                }
            }
        }

        let _ = self.save_prefix_ckpt();
        Ok(stats)
    }

    /// Lockstep `TP=2` greedy `BurstEdit` / `"prediction"` speculative decoding:
    /// Rank 0 (`is_leader == true`) owns `ShadowBurstDrafter` + `SpecGovernor` and broadcasts
    /// proposed bursts & commit lengths via `TpDraftSync`; Rank 1 mirrors trunk verification
    /// and KV bookkeeping in exact lockstep.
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
        let mut next_tok = self.prefill(prompt)?;
        let _ = self.save_prefix_ckpt();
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
                    let n_draft = prop.tokens.len().min(15);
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
                    self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                    self.record_kv_written(pos, &batch[..eff_keep]);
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
                self.record_kv_written(pos, &batch[..eff_keep]);
                self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                pos += eff_keep;
                if done {
                    break;
                }
            }
        }

        let _ = self.save_prefix_ckpt();
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::{check_flint_dflash_vram_headroom, splitk_scratch_bytes, validate_flint_dflash_cfg};

    #[test]
    fn flint_dflash_cfg_validation_rejects_mismatched_geometry() {
        assert!(validate_flint_dflash_cfg(2048, 49, 2048, 8, &[6, 16, 27, 37, 47]).is_ok());
        assert!(validate_flint_dflash_cfg(2048, 49, 1024, 8, &[6, 16, 27, 37, 47]).is_err());
        assert!(validate_flint_dflash_cfg(2048, 49, 2048, 16, &[6, 16, 27, 37, 47]).is_err());
        assert!(validate_flint_dflash_cfg(2048, 49, 2048, 8, &[]).is_err());
        assert!(validate_flint_dflash_cfg(2048, 49, 2048, 8, &[6, 16, 27, 37, 49]).is_err());
    }

    #[test]
    fn splitk_scratch_covers_every_repacked_path() {
        // Flint-v1.1 geometry: hidden 2048, n_ff 6144, 16 q / 4 kv heads x 128.
        let (e, chunk) = (2048usize, 4096usize);
        // Main stream: `w_down` (`[2048, 6144]`) at `chunk` needs the MXFP8 `x`, its pre-unpacked
        // weight copy and one plane.
        let b = splitk_scratch_bytes(chunk, 6144, 12_288);
        let x_need = chunk * 6144 + chunk * (6144 / 16);
        let w_need = (2048 / 16) * (6144 / 64) * (1024 + 64);
        assert!(b >= x_need + w_need + chunk * 2048 * 4, "{b} too small for MXFP8 prefill");
        // Shared expert (`[2048, 2048]`): `m = 512` (64 tiles < `2 * 48` SMs) takes 2 Split-K
        // planes, `m = chunk` (512 tiles) none, both on `x` + planes.
        let aux = splitk_scratch_bytes(chunk, e, 2048);
        let aux_x = |m: usize| m * e + m * (e / 16);
        assert!(aux >= aux_x(512) + 2 * 512 * 2048 * 4, "{aux} too small for a split shared expert");
        assert!(aux >= aux_x(chunk), "{aux} too small for a chunked shared expert");
    }

    #[test]
    fn flint_dflash_vram_guard_rejects_under_1gib_headroom() {
        assert!(check_flint_dflash_vram_headroom(512 << 20, false).is_err());
        assert!(check_flint_dflash_vram_headroom((1usize << 30) - 1, false).is_err());
        assert!(check_flint_dflash_vram_headroom(1usize << 30, false).is_ok());
        assert!(check_flint_dflash_vram_headroom(256 << 20, true).is_ok());
    }
}
