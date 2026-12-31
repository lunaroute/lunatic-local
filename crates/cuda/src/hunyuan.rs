//! Native zero-`cuBLAS` / zero-`NCCL` CUDA (`sm_86` RTX 3090 + `sm_120a` Blackwell) inference engine for
//! Tencent **Hy-MT3-1.8B** (`hunyuan-dense`):
//!
//! - 32 dense pre-norm layers: GQA-4 (`16Q / 4KV × hd 128`), per-head Q/K RMSNorm, full-128 NeoX RoPE,
//!   SwiGLU FFN (`6144`), tied `token_embd` LM head.
//! - No attention sinks (`attn_sinks`): the shared `flint_ops.cu` attention kernels fold `sinks[h]` into
//!   the softmax denominator; passing `-1e30` disables it exactly (`expf(-1e30 - m) == 0`).
//! - Reuses the dual-arch `flint_ops.cu` + `qsc_*` kernel suite (all 23 `.qsc` formats) and
//!   `QscLinear::launch_prequant`, so it works on RTX 3090 and Blackwell without new kernels.
//! - `TP=1` only (the full 1.8B model fits easily inside 24 GiB).
//!
//! Numerics follow `crates/model/src/qwen35_metal.rs` (`cfg.hunyuan`) / `gpu.rs`:
//! `h = embed(tok)`; per layer `xn = rmsnorm(h, attn_norm)`, `q,k,v = xn @ W`, per-head Q/K RMSNorm with
//! `attn_q_norm` / `attn_k_norm`, NeoX RoPE over all 128 dims (`rope.freq_base`), causal GQA softmax at
//! `1/sqrt(128)`, `h += attn`, `hnorm = rmsnorm(h, ffn_norm)`, SwiGLU `h += down(silu(gate)*up)`;
//! final `out_norm` then tied `token_embd.weight` logits.

use crate::params::{FlintAttnArgs, FlintElemArgs, FlintMoeArgs, Q4ArgmaxArgs, QscLinearArgs};
use crate::qsc_cuda::{pdl_cfg, QscLinear};
use crate::runner::{
    align256, env_flag, sample_host_logits_with_presence, try_capture_graph, CudaSampleCfg, CudaSpecStats,
};
use crate::runtime::{Context, Device, DeviceBuffer, GraphExec, Kernels, LaunchConfig, MemBuffer, Sm, Stream};
use crate::weights::upload_f32s;
use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::time::Instant;

/// `flint_ops.cu` attention Split-K factor for short contexts (pos < 1024).
const HY_SPLIT_K: usize = 32;
/// Split-K factor for long contexts (pos >= 1024): 64 keeps ~16 keys/split at 1K and still fits `s_ml[64]`.
const HY_SPLIT_K_LONG: usize = 64;
/// Long-context threshold where the attention Split-K switches from 32 to 64.
const HY_SPLIT_K_LONG_POS: usize = 1024;
/// Exact "no attention sink" value: the kernels compute `expf(sink - m_tot)` / `exp2f(sink_l2 - m_tot)`.
const HY_NO_SINK: f32 = -1.0e30;

#[derive(Debug, Clone)]
pub struct HyCudaConfig {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub vocab_size: u32,
    pub max_ctx: u32,
}

impl HyCudaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        if arch != "hunyuan-dense" {
            bail!("HyCuda: expected general.architecture 'hunyuan-dense', got '{arch}'");
        }
        let req = |k: &str| -> Result<u32> {
            m.get_u32(&format!("hunyuan-dense.{k}"))
                .with_context(|| format!("missing hunyuan-dense.{k}"))
        };
        let n_layer = req("block_count")?;
        let n_embd = req("embedding_length")?;
        let n_ff = req("feed_forward_length")?;
        let n_head = req("attention.head_count")?;
        let n_kv = req("attention.head_count_kv")?;
        let head_dim = req("attention.key_length")?;
        let value_dim = req("attention.value_length")?;
        ensure!(
            head_dim == 128 && value_dim == 128,
            "HyCuda requires head_dim == 128 (got {head_dim} / {value_dim}); the shared flint_ops kernels are 128-wide"
        );
        ensure!(n_head != 0 && n_kv != 0 && n_head % n_kv == 0, "HyCuda: n_head {n_head} not divisible by n_kv {n_kv}");
        let gqa_rep = n_head / n_kv;
        ensure!(gqa_rep <= 8, "HyCuda decode kernel requires gqa_rep <= 8 (got {gqa_rep})");
        ensure!(128 % gqa_rep == 0, "HyCuda prefill kernel requires 128 % gqa_rep == 0 (got gqa_rep {gqa_rep})");
        ensure!(
            n_embd == n_head * head_dim,
            "HyCuda requires embedding_length == head_count * head_dim (got {n_embd} vs {}*{head_dim})",
            n_head
        );
        ensure!(n_embd % 32 == 0 && n_ff % 32 == 0, "HyCuda: n_embd {n_embd} and n_ff {n_ff} must be multiples of 32");
        let rope_base = m.get_f32("hunyuan-dense.rope.freq_base").unwrap_or(10_000.0);
        let rms_eps = m.get_f32("hunyuan-dense.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .context("missing token_embd.weight")? as u32;
        let max_ctx = m.get_u32("hunyuan-dense.context_length").unwrap_or(8192);
        Ok(Self { n_layer, n_embd, n_ff, n_head, n_kv, head_dim, rope_base, rms_eps, vocab_size, max_ctx })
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
                        let b = half::bf16::from_f32(v).to_bits().to_le_bytes();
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

enum DevQkv {
    Fused(QscLinear),
    Split { w_q: QscLinear, w_k: QscLinear, w_v: QscLinear },
}

enum DevGu {
    Fused(QscLinear),
    Split { w_gate: QscLinear, w_up: QscLinear },
}

struct HyLayer {
    attn_norm: DeviceBuffer,
    w_qkv: DevQkv,
    qk_norms: DeviceBuffer,
    w_o: QscLinear,
    ffn_norm: DeviceBuffer,
    w_gu: DevGu,
    w_down: QscLinear,
}

struct HyWeights {
    embed_w: MemBuffer,
    layers: Vec<HyLayer>,
    out_norm: DeviceBuffer,
    w_output: QscLinear,
    local_vocab: usize,
}

impl HyWeights {
    fn load(ctx: &Context, g: &Gguf, sc: &Sidecar, cfg: &HyCudaConfig) -> Result<Self> {
        let embed_w = {
            let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
            // Prefer VRAM: host-mapped (PCIe) reads cost ~8 us per token vs ~1.5 us from HBM.
            let free = ctx
                .memory_for_slots()
                .ok()
                .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
            let force_dev = crate::runner::env_flag("HY_DEVICE_EMBED");
            let force_host = crate::runner::env_flag("HY_HOST_EMBED");
            if force_dev || (!force_host && free >= emb_bf.len().saturating_add(4usize << 30)) {
                let buf = DeviceBuffer::alloc(ctx, emb_bf.len().max(16))?;
                buf.write(0, &emb_bf)?;
                eprintln!(
                    "HunyuanCuda: token_embd bf16 table on device ({:.0} MiB)",
                    emb_bf.len() as f64 / (1024.0 * 1024.0)
                );
                MemBuffer::Device(buf)
            } else {
                MemBuffer::upload_host_mapped_or_device(ctx, &emb_bf)?
            }
        };
        if let Some(ee) = sc.tensor("token_embd.weight") {
            sc.advise_dontneed(ee);
        }
        let h = cfg.n_embd as usize;
        let hd = cfg.head_dim as usize;
        let nh = cfg.n_head as usize;
        let nkv = cfg.n_kv as usize;
        let nff = cfg.n_ff as usize;
        let scales_eq = |a: Option<f32>, b: Option<f32>| match (a, b) {
            (None, None) => true,
            (Some(x), Some(y)) => (x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0),
            (Some(x), None) | (None, Some(x)) => (x - 1.0).abs() <= 1e-7,
        };
        let mut layers = Vec::with_capacity(cfg.n_layer as usize);
        for il in 0..cfg.n_layer {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("attn_norm.weight"))?)?;
            let q_name = pfx("attn_q.weight");
            let k_name = pfx("attn_k.weight");
            let v_name = pfx("attn_v.weight");
            let q_sc = read_weight_scale_scalar(g, &q_name)?;
            let k_sc = read_weight_scale_scalar(g, &k_name)?;
            let v_sc = read_weight_scale_scalar(g, &v_name)?;
            let w_qkv = if scales_eq(q_sc, k_sc) && scales_eq(q_sc, v_sc) {
                let parts = [(q_name.as_str(), 0, nh * hd), (k_name.as_str(), 0, nkv * hd), (v_name.as_str(), 0, nkv * hd)];
                if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, q_sc, true)? {
                    DevQkv::Fused(fused)
                } else {
                    DevQkv::Split {
                        w_q: QscLinear::upload_full(ctx, sc, &q_name, q_sc, true)?,
                        w_k: QscLinear::upload_full(ctx, sc, &k_name, k_sc, true)?,
                        w_v: QscLinear::upload_full(ctx, sc, &v_name, v_sc, true)?,
                    }
                }
            } else {
                DevQkv::Split {
                    w_q: QscLinear::upload_full(ctx, sc, &q_name, q_sc, true)?,
                    w_k: QscLinear::upload_full(ctx, sc, &k_name, k_sc, true)?,
                    w_v: QscLinear::upload_full(ctx, sc, &v_name, v_sc, true)?,
                }
            };
            let mut qkn = gguf_f32(g, &pfx("attn_q_norm.weight"))?;
            qkn.extend(gguf_f32(g, &pfx("attn_k_norm.weight"))?);
            ensure!(qkn.len() == 2 * hd, "HyCuda: q/k norm weights must be 2*{hd} floats, got {}", qkn.len());
            let qk_norms = upload_f32s(ctx, &qkn)?;
            let o_name = pfx("attn_output.weight");
            let o_sc = read_weight_scale_scalar(g, &o_name)?;
            let w_o = QscLinear::upload_full(ctx, sc, &o_name, o_sc, true)?;
            let ffn_norm = upload_f32s(ctx, &gguf_f32(g, &pfx("ffn_norm.weight"))?)?;
            let g_name = pfx("ffn_gate.weight");
            let u_name = pfx("ffn_up.weight");
            let g_sc = read_weight_scale_scalar(g, &g_name)?;
            let u_sc = read_weight_scale_scalar(g, &u_name)?;
            let w_gu = if scales_eq(g_sc, u_sc) {
                let parts = [(g_name.as_str(), 0, nff), (u_name.as_str(), 0, nff)];
                if let Some(fused) = QscLinear::upload_merged_rows(ctx, sc, &parts, h, g_sc, true)? {
                    DevGu::Fused(fused)
                } else {
                    DevGu::Split {
                        w_gate: QscLinear::upload_full(ctx, sc, &g_name, g_sc, true)?,
                        w_up: QscLinear::upload_full(ctx, sc, &u_name, u_sc, true)?,
                    }
                }
            } else {
                DevGu::Split {
                    w_gate: QscLinear::upload_full(ctx, sc, &g_name, g_sc, true)?,
                    w_up: QscLinear::upload_full(ctx, sc, &u_name, u_sc, true)?,
                }
            };
            let d_name = pfx("ffn_down.weight");
            let d_sc = read_weight_scale_scalar(g, &d_name)?;
            let w_down = QscLinear::upload_full(ctx, sc, &d_name, d_sc, true)?;
            layers.push(HyLayer { attn_norm, w_qkv, qk_norms, w_o, ffn_norm, w_gu, w_down });
        }
        let out_norm = upload_f32s(ctx, &gguf_f32(g, "output_norm.weight")?)?;
        let out_name = if g.tensors.iter().any(|t| t.name == "output.weight") { "output.weight" } else { "token_embd.weight" };
        let out_sc = read_weight_scale_scalar(g, out_name)?;
        let w_output = QscLinear::upload_full(ctx, sc, out_name, out_sc, true)?;
        g.advise_dontneed();
        sc.advise_dontneed_all();
        Ok(Self { embed_w, layers, out_norm, w_output, local_vocab: cfg.vocab_size as usize })
    }
}

struct HyScratch {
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
    d_ffn_gate: DeviceBuffer,
    d_ffn_up: DeviceBuffer,
    d_ffn_bf16: DeviceBuffer,
    d_ffn_q8: DeviceBuffer,
    d_ffn_ds: DeviceBuffer,
    d_ffn_down: DeviceBuffer,
    d_logits: DeviceBuffer,
    d_q6kp_xabs: DeviceBuffer,
    d_q6kp_meta: DeviceBuffer,
    d_am_vals: DeviceBuffer,
    d_am_idxs: DeviceBuffer,
    d_argmax: DeviceBuffer,
    /// Deterministic prefill Split-K partial planes scratch (see `launch_prequant_ex`).
    d_splitk: DeviceBuffer,
}

impl HyScratch {
    fn allocate(ctx: &Context, cfg: &HyCudaConfig, max_rows: usize) -> Result<Self> {
        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, align256(bytes.max(16)));
        let e = cfg.n_embd as usize;
        let nh = cfg.n_head as usize;
        let nkv = cfg.n_kv as usize;
        let hd = cfg.head_dim as usize;
        let nff = cfg.n_ff as usize;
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
            d_part_o: alloc(4 * HY_SPLIT_K_LONG * nh * hd * 4)?,
            d_part_ml: alloc(4 * HY_SPLIT_K_LONG * nh * 8)?,
            d_attn_bf16: alloc(max_rows * nh * hd * 2)?,
            d_attn_q8: alloc(max_rows * nh * hd)?,
            d_attn_ds: alloc(max_rows * (nh * hd / 16) * 8)?,
            d_attn_out: alloc(max_rows * e * 4)?,
            d_ffn_gate: alloc(max_rows * 2 * nff * 4)?, // holds separate gate OR fused `[gate ; up]`
            d_ffn_up: alloc(max_rows * nff * 4)?,
            d_ffn_bf16: alloc(max_rows * nff * 2)?,
            d_ffn_q8: alloc(max_rows * nff)?,
            d_ffn_ds: alloc(max_rows * (nff / 16) * 8)?,
            d_ffn_down: alloc(max_rows * e * 4)?,
            d_logits: alloc(4 * cfg.vocab_size as usize * 4)?,
            d_q6kp_xabs: alloc(4 * (e / 16).max(1) * 4)?,
            d_q6kp_meta: alloc(4 * 32)?,
            d_am_vals: alloc(4 * 64 * 4)?,
            d_am_idxs: alloc(4 * 64 * 4)?,
            d_argmax: alloc(16)?,
            d_splitk: alloc(32 << 20)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HyHead {
    Skip,
    LastArgmax,
    LastLogits,
    VerifyAll,
}

/// Strict-`>` left-to-right argmax (first maximum wins, matching the GPU argmax kernels).
fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            best_i = i;
        }
    }
    best_i as u32
}

pub struct HunyuanCuda {
    pub dev: Device,
    pub sm: Sm,
    pub ctx: Context,
    pub stream: Stream,
    pub kernels: Kernels,
    pub cfg: HyCudaConfig,
    pub ctx_cap: usize,
    pub chunk: usize,
    pub kv_q8: bool,
    pub last_prefix_hit: usize,
    weights: HyWeights,
    scratch: HyScratch,
    d_kv: DeviceBuffer,
    d_sinks: DeviceBuffer,
    tok_hist: Vec<u32>,
    live_prompt: Option<(Vec<u32>, Vec<f32>)>,
    graph_m1: [Option<GraphExec>; 4],
    m1_warmed: [bool; 4],
    last_head_row0: usize,
    vram_baseline_free: usize,
    model_path: std::path::PathBuf,
    kv_snapshot: Option<(std::path::PathBuf, [u64; 3])>,
}

impl HunyuanCuda {
    pub fn open_on_device(dev: Device, g: &Gguf, sc: &Sidecar, ctx_len: usize, chunk: usize) -> Result<Self> {
        let t0 = Instant::now();
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let free_before = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let cfg = HyCudaConfig::from_gguf(g)?;
        let mut weights = HyWeights::load(&ctx, g, sc, &cfg)?;
        let _ = weights.w_output.enable_q6kp_screen(&ctx, &kernels, &stream)?;
        let _ = weights.w_output.enable_q8p_screen(&ctx, &kernels, &stream)?;

        let ctx_aligned = ctx_len.min(cfg.max_ctx as usize).next_multiple_of(32).max(64);
        let kv_q8 = env_flag("HY_KV_Q8");
        let eff_chunk = chunk.clamp(16, ctx_aligned).max(16);
        let nkv = cfg.n_kv as usize;
        let kv_head_u32 = if kv_q8 { 34usize } else { cfg.head_dim as usize / 2 };
        // Full attention on all layers: a single flat `[layer][ctx][2*n_kv][head_u32]` pool.
        let kv_bytes = (cfg.n_layer as usize * ctx_aligned * 2 * nkv * kv_head_u32 * 4).max(256);
        let d_kv = DeviceBuffer::alloc(&ctx, kv_bytes)?;
        d_kv.zero()?;

        // Learned attention sinks do not exist for Hy-MT3; disable them exactly.
        let sinks = vec![HY_NO_SINK; cfg.n_head as usize];
        let d_sinks = upload_f32s(&ctx, &sinks)?;

        let scratch = HyScratch::allocate(&ctx, &cfg, eff_chunk)?;

        let free_now = ctx
            .memory_for_slots()
            .ok()
            .unwrap_or_else(|| ctx.mem_info().map(|(f, _)| f).unwrap_or(0));
        let used_mib = free_before.saturating_sub(free_now) as f64 / (1024.0 * 1024.0);
        let dev_name = dev.name().unwrap_or_else(|_| "CUDA".into());
        eprintln!(
            "HunyuanCuda loaded ({dev_name} {}): {}L hunyuan-dense (E={}, FF={}, {}H/{}KV×{}D, vocab={}, ctx={}, chunk={}, kv={}) {:.1} MiB VRAM in {:.0} ms",
            sm.arch_name(),
            cfg.n_layer,
            cfg.n_embd,
            cfg.n_ff,
            cfg.n_head,
            cfg.n_kv,
            cfg.head_dim,
            cfg.vocab_size,
            ctx_aligned,
            eff_chunk,
            if kv_q8 { "q8_0" } else { "f16" },
            used_mib,
            t0.elapsed().as_secs_f64() * 1e3,
        );

        Ok(Self {
            dev,
            sm,
            ctx,
            stream,
            kernels,
            cfg,
            ctx_cap: ctx_aligned,
            chunk: eff_chunk,
            kv_q8,
            last_prefix_hit: 0,
            weights,
            scratch,
            d_kv,
            d_sinks,
            tok_hist: Vec::new(),
            live_prompt: None,
            graph_m1: [None, None, None, None],
            m1_warmed: [false, false, false, false],
            last_head_row0: 0,
            vram_baseline_free: free_before,
            model_path: g.path.clone(),
            kv_snapshot: crate::kv_snapshot::env_path(&g.path),
        })
    }

    pub fn open_default(
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        device_ordinal: Option<usize>,
    ) -> Result<Self> {
        let dev = crate::cohere_asr::resolve_asr_device(device_ordinal)?;
        Self::open_on_device(dev, g, sc, ctx_len, chunk)
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".to_string())
    }

    pub fn backend_summary(&self) -> String {
        format!(
            "cuda TP=1 ({}), hunyuan-dense, kv={}",
            self.device_name(),
            if self.kv_q8 { "q8_0" } else { "f16" }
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

    pub fn slot_ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    pub fn tok_hist(&self) -> &[u32] {
        &self.tok_hist
    }

    pub fn set_kv_snapshot_path(&mut self, path: Option<std::path::PathBuf>) -> Result<()> {
        self.kv_snapshot = path.map(|p| (p, crate::kv_snapshot::ident(&self.model_path)));
        Ok(())
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> crate::kv_snapshot::Header {
        let kv_head_u32 = if self.kv_q8 { 34usize } else { self.cfg.head_dim as usize / 2 };
        let kv_tok_bytes = 2 * self.cfg.n_kv as usize * kv_head_u32 * 4;
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::Hunyuan,
            ident,
            ctx_cap: self.ctx_cap,
            kv_q8: self.kv_q8,
            n_layers: self.cfg.n_layer as usize,
            kv_tok_bytes,
            mtp: false,
        }
    }

    /// `serve --kv-snapshot`: dump per-layer KV `[0..len)` and `tok_hist` atomically.
    pub fn save_kv_snapshot(&self) -> Result<bool> {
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

        let kv_head_u32 = if self.kv_q8 { 34usize } else { self.cfg.head_dim as usize / 2 };
        let kv_tok_bytes = 2 * self.cfg.n_kv as usize * kv_head_u32 * 4;
        let row_bytes = len * kv_tok_bytes;
        let layer_stride = self.ctx_cap * kv_tok_bytes;
        let n_layer = self.cfg.n_layer as usize;

        let mut w = crate::kv_snapshot::Writer::new(&self.kv_snapshot_header(ident));
        w.usize(len);
        w.tokens(&self.tok_hist);
        if row_bytes > 0 {
            let mut buf = vec![0u8; row_bytes];
            for l in 0..n_layer {
                let src = self.d_kv.ptr() + (l * layer_stride) as u64;
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, row_bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
        }
        let raw = w.finish();
        crate::kv_snapshot::write_atomic(path, &raw)?;
        eprintln!(
            "Hunyuan: saved kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            raw.len() as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(true)
    }

    /// `serve --kv-snapshot`: restore a matching snapshot at startup; mismatches start cold cleanly.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("Hunyuan: kv snapshot {} unreadable: {e}", path.display());
                return Ok(false);
            }
        };
        let t0 = std::time::Instant::now();
        match self.apply_kv_snapshot(&bytes, ident) {
            Ok(len) => {
                eprintln!(
                    "Hunyuan: restored kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Hunyuan: kv snapshot {} ignored: {e}", path.display());
                let _ = self.reset();
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot(&mut self, bytes: &[u8], ident: [u64; 3]) -> Result<usize> {
        let mut r = crate::kv_snapshot::Reader::new(bytes)?;
        self.kv_snapshot_header(ident).check(r.header())?;

        let len = r.usize()?;
        ensure!(len > 0 && len <= self.ctx_cap, "invalid snapshot length {len}");
        let tok_hist = r.tokens(len)?;

        let kv_head_u32 = if self.kv_q8 { 34usize } else { self.cfg.head_dim as usize / 2 };
        let kv_tok_bytes = 2 * self.cfg.n_kv as usize * kv_head_u32 * 4;
        let row_bytes = len * kv_tok_bytes;
        let layer_stride = self.ctx_cap * kv_tok_bytes;
        let n_layer = self.cfg.n_layer as usize;

        self.ctx.bind()?;
        for l in 0..n_layer {
            let dst = self.d_kv.ptr() + (l * layer_stride) as u64;
            let s = r.bytes(row_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(dst, s.as_ptr(), row_bytes, &self.stream)?;
            }
        }
        r.finish()?;
        self.stream.synchronize()?;

        self.tok_hist = tok_hist;
        self.live_prompt = None;
        self.last_prefix_hit = 0;
        Ok(len)
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.tok_hist.clear();
        self.live_prompt = None;
        self.last_prefix_hit = 0;
        Ok(())
    }

    /// Reuse any prefix still resident in the linear KV pool (dense causal attention has no ring buffer
    /// and no recurrent state, so the KV rows `[0..hit)` depend only on the shared prompt prefix).
    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32]) -> usize {
        let max = prompt.len().saturating_sub(1).min(self.tok_hist.len());
        let mut l = 0;
        while l < max && prompt[l] == self.tok_hist[l] {
            l += 1;
        }
        self.tok_hist.truncate(l);
        self.last_prefix_hit = l;
        l
    }

    /// Prefill tokens starting at `tok_hist.len()` (absolute KV position), chunked.
    fn prefill_ids(&mut self, ids: &[u32], end_head: HyHead) -> Result<()> {
        ensure!(!ids.is_empty(), "empty prompt");
        self.live_prompt = None;
        self.ctx.bind()?;
        let mut off = 0usize;
        while off < ids.len() {
            let m = (ids.len() - off).min(self.chunk);
            let pos0 = self.tok_hist.len();
            ensure!(pos0 + m <= self.ctx_cap, "prompt exceeds ctx_cap {}", self.ctx_cap);
            let is_last = off + m == ids.len();
            let slice = &ids[off..off + m];
            let i32s: Vec<i32> = slice.iter().map(|&t| t as i32).collect();
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32s), &self.stream)?;
            let frame = [pos0 as u32, 0u32, 0u32, m as u32];
            self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;
            let head = if is_last { end_head } else { HyHead::Skip };
            let sk = if pos0 + m >= HY_SPLIT_K_LONG_POS { HY_SPLIT_K_LONG } else { HY_SPLIT_K };
            self.launch_trunk_body(m, head, sk)?;
            if is_last && head != HyHead::Skip {
                self.last_head_row0 = m - 1;
            }
            self.tok_hist.extend_from_slice(slice);
            off += m;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// Run `ids` (appended at `tok_hist.len()`) and return the argmax token after the last id.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<u32> {
        self.prefill_ids(ids, HyHead::LastArgmax)?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax.read(0, &mut id_bytes)?;
        Ok(u32::from_le_bytes(id_bytes))
    }

    fn advance_m1(&mut self, tok: u32, pos: usize, head: HyHead) -> Result<()> {
        ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        self.live_prompt = None;
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        self.scratch.d_tokens.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        let frame = [pos as u32, 0u32, 0u32, 1u32];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        let sk = if pos >= HY_SPLIT_K_LONG_POS { HY_SPLIT_K_LONG } else { HY_SPLIT_K };
        let use_graph = !env_flag("HY_NO_GRAPH") && !env_flag("LUNATIC_NO_GRAPH");
        let slot = usize::from(head == HyHead::LastLogits) * 2 + usize::from(sk == HY_SPLIT_K_LONG);
        if use_graph {
            if let Some(exec) = self.graph_m1[slot].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.m1_warmed[slot] {
                self.launch_trunk_body(1, head, sk)?;
                self.m1_warmed[slot] = true;
            } else {
                self.graph_m1[slot] = try_capture_graph(&self.stream, || self.launch_trunk_body(1, head, sk))?;
            }
        } else {
            self.launch_trunk_body(1, head, sk)?;
        }
        self.stream.synchronize()?;
        self.last_head_row0 = 0;
        if self.tok_hist.len() <= pos {
            self.tok_hist.resize(pos + 1, 0);
        }
        self.tok_hist[pos] = tok;
        Ok(())
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        self.advance_m1(tok, pos, HyHead::LastArgmax)?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax.read(0, &mut id_bytes)?;
        Ok(u32::from_le_bytes(id_bytes))
    }

    pub fn verify_batch(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = toks.len();
        ensure!((2..=4).contains(&m), "verify_batch expects m in 2..=4, got {m}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_batch exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        let i32s: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32s), &self.stream)?;
        let frame = [pos0 as u32, 0u32, 0u32, m as u32];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;
        let sk = if pos0 + m >= HY_SPLIT_K_LONG_POS { HY_SPLIT_K_LONG } else { HY_SPLIT_K };
        self.launch_trunk_body(m, HyHead::VerifyAll, sk)?;
        self.stream.synchronize()?;
        self.last_head_row0 = 0;
        let mut out = vec![0u32; m];
        self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    pub fn read_local_logits(&self) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        if self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p() {
            let e = self.cfg.n_embd as usize;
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

    /// Evaluate `ids` in one forward pass and return `(final logits, cached prefix tokens)`.
    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        let hit = self.restore_prefix_or_reset(ids);
        let suffix = &ids[hit..];
        self.prefill_ids(suffix, HyHead::LastLogits)?;
        let logits = self.read_local_logits()?;
        Ok((logits, hit))
    }

    /// Evaluate multiple independent `suffixes` sharing `prefix`, reusing the already-prefilled
    /// prefix KV rows so each suffix runs from the identical base state (order-invariant results).
    pub fn eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
        ensure!(!suffixes.iter().any(|s| s.is_empty()), "empty suffix in eval_logits_batch");
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        // Reuse the longest already-cached prefix of `prefix` (exact match allowed here).
        let max = prefix.len().min(self.tok_hist.len());
        let mut l = 0;
        while l < max && prefix[l] == self.tok_hist[l] {
            l += 1;
        }
        self.tok_hist.truncate(l);
        self.live_prompt = None;
        if l < prefix.len() {
            self.prefill_ids(&prefix[l..], HyHead::Skip)?;
        }
        let base = prefix.len();
        ensure!(base < self.ctx_cap, "prefix exceeds ctx_cap {}", self.ctx_cap);
        let mut out = Vec::with_capacity(suffixes.len());
        for suf in suffixes {
            ensure!(base + suf.len() <= self.ctx_cap, "prefix + suffix exceeds ctx_cap {}", self.ctx_cap);
            self.tok_hist.truncate(base);
            self.prefill_ids(suf, HyHead::LastLogits)?;
            out.push(self.read_local_logits()?);
        }
        self.last_prefix_hit = l;
        Ok((out, l))
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            return Ok(0);
        }
        let hit = self.restore_prefix_or_reset(prefix);
        if hit < prefix.len() {
            self.prefill_ids(&prefix[hit..], HyHead::Skip)?;
        }
        Ok(hit)
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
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
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let (out, stats, prompt_logits) =
            self.generate_stream_inner(prompt, max_new, sample, prediction_tokens, shadow_views, sink)?;
        if let Some(lg) = prompt_logits {
            // KV rows [0..prompt.len()) stay intact across generation (dense causal attention only
            // appends past the prompt), so an identical prompt can reuse these prompt logits.
            self.live_prompt = Some((prompt.to_vec(), lg));
        }
        Ok((out, stats))
    }

    fn generate_stream_inner(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats, Option<Vec<f32>>)> {
        let mut out = Vec::with_capacity(max_new.min(256));
        let mut stats = CudaSpecStats::default();
        if prompt.is_empty() || max_new == 0 {
            return Ok((out, stats, None));
        }
        let sampling = sample.filter(|(cfg, _)| !cfg.is_greedy());
        let mut rng = sample.map(|(_, seed)| seed.max(1)).unwrap_or(1);
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.weights.local_vocab,
        );

        let t0 = Instant::now();
        // Exact prompt repeat: reuse saved prompt logits, KV rows [0..prompt.len()) are still valid.
        let (mut next_tok, prompt_logits, hit) = match self.live_prompt.take() {
            Some((prev, saved)) if prev.as_slice() == prompt => {
                self.tok_hist.truncate(prompt.len());
                let tok = match sampling {
                    Some((cfg, _)) => {
                        let mut lg = saved.clone();
                        sample_host_logits_with_presence(&mut lg, cfg, &mut rng, &pp)
                    }
                    None => argmax_f32(&saved),
                };
                (tok, saved, prompt.len())
            }
            _ => {
                let hit = self.restore_prefix_or_reset(prompt);
                self.prefill_ids(&prompt[hit..], HyHead::LastLogits)?;
                let lg = self.read_local_logits()?;
                let tok = match sampling {
                    Some((cfg, _)) => {
                        let mut lg_s = lg.clone();
                        sample_host_logits_with_presence(&mut lg_s, cfg, &mut rng, &pp)
                    }
                    None => argmax_f32(&lg),
                };
                (tok, lg, hit)
            }
        };
        pp.record(next_tok);
        stats.cached_tokens = hit;
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        out.push(next_tok);
        if !sink(next_tok) || out.len() >= max_new || self.tok_hist.len() >= self.ctx_cap {
            return Ok((out, stats, Some(prompt_logits)));
        }
        let mut pos = self.tok_hist.len();
        let mut logits = vec![0.0f32; self.weights.local_vocab];
        let use_burst = sampling.is_none() && !env_flag("LUNATIC_NO_BURST") && model::suffix::suffix_enabled();
        if use_burst {
            let mut drafter = model::burst_draft::ShadowBurstDrafter::new(&self.tok_hist, prediction_tokens, shadow_views);
            let mut gov = model::burst_draft::SpecGovernor::new();
            while out.len() < max_new && pos < self.ctx_cap {
                let cap = crate::host::max_burst_draft_tokens(out.len(), max_new, pos, self.ctx_cap);
                if let Some(prop) = (cap > 0).then(|| drafter.propose(next_tok, cap)).flatten().filter(|p| gov.allow_spec(p)) {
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
                    self.tok_hist.extend_from_slice(&batch[..eff_keep]);
                    pos += eff_keep;
                    drafter.record_outcome(&prop, n_acc, bonus);
                    drafter.push_committed(&batch[..eff_keep]);
                    gov.record_spec_step(elapsed * 1e3, eff_keep);
                    if stopped_at.is_some() {
                        break;
                    }
                    next_tok = bonus;
                    out.push(next_tok);
                    if !sink(next_tok) || out.len() >= max_new {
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
                next_tok = pred;
                out.push(next_tok);
                if !sink(next_tok) || out.len() >= max_new {
                    break;
                }
            }
            return Ok((out, stats, Some(prompt_logits)));
        }

        while out.len() < max_new && pos < self.ctx_cap {
            let tv = Instant::now();
            next_tok = if let Some((cfg, _)) = sampling {
                self.advance_m1(next_tok, pos, HyHead::LastLogits)?;
                self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
            } else {
                self.step_m1(next_tok, pos)?
            };
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            out.push(next_tok);
            if !sink(next_tok) {
                break;
            }
        }
        Ok((out, stats, Some(prompt_logits)))
    }

    #[inline]
    fn splitk_scratch(&self) -> Option<(u64, usize)> {
        Some((self.scratch.d_splitk.ptr(), self.scratch.d_splitk.len()))
    }

    /// Launch an M=1 projection with an explicitly chosen GEMV kernel (e.g. the streaming-load
    /// `qsc_gemv_q8_m1_cs`). Returns `Ok(false)` when the kernel/format pairing is unsupported.
    fn launch_m1_gemv_named(&self, w: &QscLinear, kernel: &str, grid_x: u32, x_q8: u64, x_ds: u64, out: u64) -> Result<bool> {
        let name_ok = match w.canonical {
            quant::Canonical::Q4K => kernel.starts_with("qsc_gemv_q4k_"),
            quant::Canonical::Q6K => kernel.starts_with("qsc_gemv_q6k_"),
            quant::Canonical::Q8 => kernel.starts_with("qsc_gemv_q8_"),
            _ => false,
        };
        if !name_ok || w.q6kp_lo2_off > 0 || w.q4kp_lo2_off > 0 || !self.kernels.has(kernel) {
            return Ok(false);
        }
        let mut la = QscLinearArgs {
            codes: w.codes.ptr(),
            params: w.params.as_ref().map_or(0, |b| b.ptr()),
            x: x_q8,
            x_q8_ds: x_ds,
            tensor_sc: w.tensor_scale.as_ref().map_or(0, |b| b.ptr()),
            out,
            m: 1,
            n: w.rows as i32,
            k: w.cols as i32,
            fmt: w.fmt,
            mode: 1,
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: 1,
        };
        unsafe {
            self.kernels.launch(kernel, &pdl_cfg([grid_x, 1, 1], [128, 1, 1], &self.stream, true), &mut la)?;
        }
        Ok(true)
    }

    /// Launch a projection (any `m`). For M=1 the shape/format-tuned GEMV kernels beat the shared
    /// `launch_prequant` dispatch: `qsc_gemv_q8_m1_cs` (2 rows/warp + `ld.global.cs.L2::256B` streaming
    /// weight loads, so activations/KV stay in L2) for Q8_0, and `qsc_gemv_*_m1_sk` (1 row/warp) for
    /// Q4_K/Q6_K. `HY_M1_GEMV=default` reverts to the generic dispatch.
    fn launch_proj(&self, w: &QscLinear, x_bf16: u64, x_q8: u64, x_ds: u64, out: u64, m: usize) -> Result<()> {
        if m == 1 && std::env::var("HY_M1_GEMV").ok().as_deref() != Some("default") {
            match w.canonical {
                quant::Canonical::Q8 => {
                    if self.launch_m1_gemv_named(w, "qsc_gemv_q8_m1_cs", w.rows.div_ceil(8) as u32, x_q8, x_ds, out)? {
                        return Ok(());
                    }
                }
                quant::Canonical::Q4K | quant::Canonical::Q6K => {
                    let fmt = if w.canonical == quant::Canonical::Q4K { "q4k" } else { "q6k" };
                    let kernel = format!("qsc_gemv_{fmt}_m1_sk");
                    if self.launch_m1_gemv_named(w, &kernel, w.rows.div_ceil(4) as u32, x_q8, x_ds, out)? {
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        w.launch_prequant_ex(&self.kernels, &self.stream, x_bf16, x_q8, x_ds, out, m, 1, 0.0, 0, self.splitk_scratch())
    }

    /// One trunk pass for `m` tokens starting at absolute position `frame[0]`.
    fn launch_trunk_body(&self, m: usize, head: HyHead, attn_sk: usize) -> Result<()> {
        let e = self.cfg.n_embd as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let hd = self.cfg.head_dim as usize;
        let nff = self.cfg.n_ff as usize;
        let eps = self.cfg.rms_eps;
        let n_layer = self.weights.layers.len();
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
        let norm_tpb = (e / 8) as u32;
        unsafe {
            self.kernels.launch("hy_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream, use_pdl), &mut norm0)?;
        }

        // 2. All trunk layers
        for (il, lw) in self.weights.layers.iter().enumerate() {
            // Q, K, V projections (single fused launch when scales match)
            let fused_qkv = match &lw.w_qkv {
                DevQkv::Fused(w_qkv) => {
                    self.launch_proj(w_qkv, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m)?;
                    true
                }
                DevQkv::Split { w_q, w_k, w_v } => {
                    self.launch_proj(w_q, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_q.ptr(), m)?;
                    self.launch_proj(w_k, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_k.ptr(), m)?;
                    self.launch_proj(w_v, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_v.ptr(), m)?;
                    false
                }
            };

            // Q/K RMSNorm (hd=128) + full-128 NeoX RoPE + KV write + GQA-4 attention
            let split_k: usize = if attn_sk == 0 { HY_SPLIT_K } else { attn_sk };
            let sk_flags = (split_k as i32)
                | if self.kv_q8 { 0x10000 } else { 0 }
                | 0x20000 // use RoPE (all layers)
                | if fused_qkv { 0x40000 } else { 0 };
            let mut aa = FlintAttnArgs {
                q: self.scratch.d_q.ptr(),
                k_in: self.scratch.d_k.ptr(),
                v_in: self.scratch.d_v.ptr(),
                qk_norms: lw.qk_norms.ptr(),
                sinks: self.d_sinks.ptr(),
                kv_cache: self.d_kv.ptr(),
                part_o: self.scratch.d_part_o.ptr(),
                part_ml: self.scratch.d_part_ml.ptr(),
                out_bf16: self.scratch.d_attn_bf16.ptr(),
                out_q8: self.scratch.d_attn_q8.ptr(),
                out_ds: self.scratch.d_attn_ds.ptr(),
                frame: self.scratch.d_frame.ptr(),
                m: m as i32,
                layer_slot: il as i32,
                kv_len: self.ctx_cap as i32,
                n_head: nh as i32,
                n_kv: nkv as i32,
                n_swa: 0, // full attention
                split_k_and_flags: sk_flags,
                eps,
                rope_base: self.cfg.rope_base,
                kq_scale: (hd as f32).sqrt().recip(),
            };
            let gqa_rep = nh / nkv;
            unsafe {
                self.kernels.launch("fl_qk_norm_rope_kv", &pdl_cfg([(nh + nkv) as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl), &mut aa)?;
                if m == 1 && gqa_rep <= 8 {
                    self.kernels.launch("fl_attn_decode_gqa8_part", &pdl_cfg([nkv as u32, split_k as u32, 1], [256, 1, 1], &self.stream, true), &mut aa)?;
                    self.kernels.launch("hy_attn_reduce_sink_q8", &pdl_cfg([(nh * 4) as u32, 1, 1], [128, 1, 1], &self.stream, true), &mut aa)?;
                } else if m > 4 && gqa_rep <= 128 && (128 % gqa_rep) == 0 {
                    let toks_per_cta = (128 / gqa_rep).max(1);
                    self.kernels.launch("fl_attn_prefill_tc", &LaunchConfig::new([(m as u32).div_ceil(toks_per_cta as u32), nkv as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
                } else {
                    self.kernels.launch("fl_attn_splitk_part", &LaunchConfig::new([nh as u32, split_k as u32, m as u32], [128, 1, 1], &self.stream), &mut aa)?;
                    self.kernels.launch("hy_attn_reduce_sink_q8", &pdl_cfg([(nh * 4) as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl), &mut aa)?;
                }
            }

            // Output projection `W_o` -> f32 partials (TP=1)
            self.launch_proj(&lw.w_o, self.scratch.d_attn_bf16.ptr(), self.scratch.d_attn_q8.ptr(), self.scratch.d_attn_ds.ptr(), self.scratch.d_attn_out.ptr(), m)?;
            // Residual add + ffn_norm -> new xn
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
                self.kernels.launch("hy_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream, use_pdl), &mut add_fn)?;
            }

            // SwiGLU FFN
            let fused_gu = match &lw.w_gu {
                DevGu::Fused(w_gu) => {
                    self.launch_proj(w_gu, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m)?;
                    true
                }
                DevGu::Split { w_gate, w_up } => {
                    self.launch_proj(w_gate, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_gate.ptr(), m)?;
                    self.launch_proj(w_up, self.scratch.d_xn_bf16.ptr(), self.scratch.d_xn_q8.ptr(), self.scratch.d_xn_ds.ptr(), self.scratch.d_ffn_up.ptr(), m)?;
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
                dim: nff as i32,
                gating_and_flags: if fused_gu { 0x400 } else { 0 },
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("fl_swiglu_q8", &pdl_cfg([(nff as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream, use_pdl), &mut sw)?;
            }
            self.launch_proj(&lw.w_down, self.scratch.d_ffn_bf16.ptr(), self.scratch.d_ffn_q8.ptr(), self.scratch.d_ffn_ds.ptr(), self.scratch.d_ffn_down.ptr(), m)?;

            // Residual add + next layer attn_norm (or out_norm after the last layer)
            let next_norm_ptr = if il + 1 < n_layer {
                self.weights.layers[il + 1].attn_norm.ptr()
            } else if head != HyHead::Skip {
                self.weights.out_norm.ptr()
            } else {
                0
            };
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
                self.kernels.launch("hy_res_add_rmsnorm_q8", &pdl_cfg([m as u32, 1, 1], [norm_tpb, 1, 1], &self.stream, use_pdl), &mut add_next)?;
            }
        }

        // 3. Final output head
        if head != HyHead::Skip {
            let head_m = if head == HyHead::VerifyAll { m } else { 1 };
            let row0 = m - head_m;
            let bf_ptr = self.scratch.d_xn_bf16.ptr() + (row0 * e * 2) as u64;
            let q8_ptr = self.scratch.d_xn_q8.ptr() + (row0 * e) as u64;
            let ds_ptr = self.scratch.d_xn_ds.ptr() + (row0 * (e / 16) * 8) as u64;
            if head != HyHead::LastLogits && self.weights.w_output.is_q6kp() && head_m <= 4 {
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
            } else if head != HyHead::LastLogits && self.weights.w_output.is_q8p() && head_m == 1 {
                self.weights.w_output.launch_q8p_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    q8_ptr,
                    ds_ptr,
                    self.scratch.d_q6kp_xabs.ptr(),
                    self.scratch.d_logits.ptr(),
                    self.scratch.d_q6kp_meta.ptr(),
                    0,
                    self.scratch.d_argmax.ptr(),
                    1,
                    0,
                )?;
            } else {
                if head_m == 1 {
                    self.launch_proj(&self.weights.w_output, bf_ptr, q8_ptr, ds_ptr, self.scratch.d_logits.ptr(), 1)?;
                } else {
                    self.weights.w_output.launch_prequant(&self.kernels, &self.stream, bf_ptr, q8_ptr, ds_ptr, self.scratch.d_logits.ptr(), head_m, 1, 0.0, 0)?;
                }
                if head == HyHead::LastLogits {
                    return Ok(());
                }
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
        Ok(())
    }
}
