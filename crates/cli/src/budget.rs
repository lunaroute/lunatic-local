//! Memory budget: what a given (ctx, slots) costs on this GPU.
//!
//! The GTT limit is soft — llama.cpp loads 32k here today — so this warns
//! rather than refuses. Refusing would reject configurations that work.

use anyhow::Result;
use gguf::Gguf;

// Metal Qwen4 keeps one live cache plus N independent prompt snapshots.
// Pooled keys follow each snapshot; only the live cache needs the 4096-row raw ring.
#[cfg(target_os = "macos")]
fn metal_history_bytes(ctx: u32, slots: u32, layers: u32, heads: u32, head_bytes: u64, idx_dim: u32) -> u64 {
    let ctx = u64::from(ctx).next_multiple_of(4).max(64);
    let idx_bytes = u64::from(idx_dim) * 2;
    let per_layer = ctx * 2 * u64::from(heads) * head_bytes + ctx / 4 * idx_bytes;
    u64::from(layers) * (per_layer * (u64::from(slots) + 1) + 4096 * idx_bytes)
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn metal_history_budget_includes_one_live_cache_and_index_ring() {
    // 2 layers, 64 tokens, 1 KV head, 8 FP16 components and 4 index components.
    let live = 2 * 64 * 2 * 8 * 2 + 2 * 16 * 4 * 2;
    let ring = 2 * 4096 * 4 * 2;
    assert_eq!(metal_history_bytes(64, 8, 2, 1, 16, 4), 9 * live + ring);
}

/// Non-weight costs that do not scale with context.
const UBATCH_GIB: f64 = 0.19; // prefill ubatch at -ub 1024
const DRIVER_GIB: f64 = 0.29; // driver + allocator reserve
/// `ttm.pages_limit` 4_047_454 pages x 4 KiB.
pub const LIMIT_GIB: f64 = 15.43;
/// Warn below the limit too: a config within 5 % of it is marginal, and the
/// design table calls those out (2 slots at 8k, 1 slot at 32k).
const MARGIN: f64 = 0.95;

#[derive(Debug, Clone)]
pub struct Hparams {
    pub full_attn: u32,
    pub ssm_layers: u32,
    pub kv_heads: u32,
    pub key_len: u32,
    pub value_len: u32,
    pub ssm_inner: u32,
    pub ssm_state: u32,
    pub weights_bytes: u64,
}

impl Hparams {
    pub fn from_model(g: &Gguf) -> Result<Hparams> {
        let arch = g.meta.get_str("general.architecture").unwrap_or("").to_string();
        let k = |suffix: &str, d: u32| {
            g.meta
                .get_u32(&format!("{arch}.{suffix}"))
                .or_else(|| {
                    g.meta
                        .get_u32_array(&format!("{arch}.{suffix}"))
                        .and_then(|v| v.first().copied())
                })
                .unwrap_or(d)
        };
        let (full_attn, ssm_layers) = if arch == "inkling2_loop" {
            let cfg = model::inkling::InklingConfig::from_gguf(g)?;
            let full = cfg.schedule().iter().filter(|&&(_, phys, _)| !cfg.is_swa[phys]).count() as u32;
            (full, 0)
        } else {
            let full = g
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("blk.") && t.name.ends_with("attn_q.weight"))
                .count() as u32;
            let ssm = g
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("blk.") && t.name.ends_with("ssm_a"))
                .count() as u32;
            (full, ssm)
        };
        Ok(Hparams {
            full_attn,
            ssm_layers,
            kv_heads: k("attention.head_count_kv", 0),
            key_len: k("attention.key_length", 0),
            value_len: k("attention.value_length", k("attention.key_length", 0)),
            ssm_inner: k("ssm.inner_size", 0),
            ssm_state: k("ssm.state_size", 0),
            weights_bytes: g.tensors.iter().map(|t| t.nbytes).sum(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct Budget {
    pub weights_gib: f64,
    pub kv_gib: f64,
    pub state_gib: f64,
    pub fixed_gib: f64,
    pub total_gib: f64,
    pub limit_gib: f64,
    pub warn: bool,
}

pub fn report(hp: &Hparams, ctx: u32, slots: u32) -> Budget {
    report_with_limit(hp, ctx, slots, LIMIT_GIB)
}

pub fn report_with_limit(hp: &Hparams, ctx: u32, slots: u32, limit_gib: f64) -> Budget {
    const GIB: f64 = 1_073_741_824.0;
    let kv_per_token = hp.kv_heads as f64
        * (hp.key_len + hp.value_len) as f64
        * 2.0 // fp16
        * hp.full_attn as f64;
    let state_per_slot = hp.ssm_layers as f64 * hp.ssm_inner as f64 * hp.ssm_state as f64 * 4.0;

    let weights_gib = hp.weights_bytes as f64 / GIB;
    let kv_gib = kv_per_token * ctx as f64 * slots as f64 / GIB;
    let state_gib = state_per_slot * slots as f64 / GIB;
    let fixed_gib = UBATCH_GIB + DRIVER_GIB;
    let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
    Budget {
        weights_gib,
        kv_gib,
        state_gib,
        fixed_gib,
        total_gib,
        limit_gib,
        warn: total_gib > limit_gib * MARGIN,
    }
}

/// Accurate GPU memory budget for any supported GGUF at `tp = 1` (single GPU).
pub fn report_gguf(g: &Gguf, ctx: u32, slots: u32, limit_gib: f64) -> Result<Budget> {
    report_gguf_tp(g, ctx, slots, 1, limit_gib)
}

/// Mirrors `cuda::qwen4::should_auto_vram_ple_tp1` against a per-card GiB VRAM limit.
pub fn should_auto_vram_ple_tp1_gib(limit_gib: f64, trunk_bytes: u64, ple_file_bytes: u64, ctx: u32) -> bool {
    if limit_gib < 40.0 || ple_file_bytes == 0 {
        return false;
    }
    const GIB: f64 = 1_073_741_824.0;
    const GIB_U64: u64 = 1u64 << 30;
    let usable_bytes = ((limit_gib - 0.6).max(0.0) * GIB) as u64;
    let req = trunk_bytes
        .max(22 * GIB_U64)
        .saturating_add(2 * GIB_U64)
        .saturating_add(ple_file_bytes)
        .saturating_add((ctx as u64).saturating_mul(24_576));
    usable_bytes >= req
}

/// Mirrors `cuda::qwen4::should_auto_vram_ple_tp2` against a per-card GiB VRAM limit.
pub fn should_auto_vram_ple_tp2_gib(
    limit_gib: f64,
    sharded_trunk_bytes: u64,
    replicated_trunk_bytes: u64,
    ple_file_bytes: u64,
    ctx: u32,
) -> bool {
    if limit_gib <= 0.0 || ple_file_bytes == 0 {
        return false;
    }
    const GIB: f64 = 1_073_741_824.0;
    const GIB_U64: u64 = 1u64 << 30;
    let usable_bytes = ((limit_gib - 0.6).max(0.0) * GIB) as u64;
    let margin = if limit_gib < 20.0 { 1536u64 << 20 } else { 2 * GIB_U64 };
    let req = sharded_trunk_bytes
        .div_ceil(2)
        .saturating_add(replicated_trunk_bytes)
        .saturating_add(ple_file_bytes.div_ceil(2))
        .saturating_add((ctx as u64).saturating_mul(14_336))
        .saturating_add(margin);
    usable_bytes >= req
}

/// Accurate **per-card** GPU memory budget for any supported GGUF across `tp ∈ {1, 2}` cards (`limit_gib` = per-card VRAM, e.g. `24.0` GiB on RTX 3090).
pub fn report_gguf_tp(g: &Gguf, ctx: u32, slots: u32, tp: u32, limit_gib: f64) -> Result<Budget> {
    report_gguf_tp_backend(g, ctx, slots, tp, limit_gib, !cfg!(target_os = "macos"))
}

/// Backend-aware per-card GPU memory budget (`is_cuda = false` on Metal & Vulkan where Qwen4 PLE is zero-copy `mmap`).
pub fn report_gguf_tp_backend(g: &Gguf, ctx: u32, slots: u32, tp: u32, limit_gib: f64, is_cuda: bool) -> Result<Budget> {
    let tp_f = tp.max(1) as f64;
    const GIB: f64 = 1_073_741_824.0;
    let embed_in_vram = limit_gib >= 40.0 && std::env::var("INK_HOST_EMBED").ok().as_deref() != Some("1");
    let arch = g.meta.get_str("general.architecture").unwrap_or("");
    if arch == "qwen4exp" {
        let cfg = model::qwen4::Qwen4Config::from_gguf(g)?;
        let mut sharded_weights = 0u64;
        let mut replicated_weights = 0u64;
        let n_trunk = cfg.n_layer();
        for t in &g.tensors {
            if t.name == "token_embd.weight" {
                if embed_in_vram {
                    replicated_weights += t.dims.iter().product::<u64>() * 2;
                }
                continue;
            }
            let is_mtp = t.name.starts_with(&format!("blk.{n_trunk}."));
            let is_sharded = !is_mtp
                && (t.name == "output.weight"
                    || t.name.ends_with("attn_qkv_gate.weight")
                    || t.name.ends_with("ssm_beta_alpha.weight")
                    || t.name.ends_with("ssm_out.weight")
                    || t.name.ends_with("attn_q.weight")
                    || t.name.ends_with("attn_k.weight")
                    || t.name.ends_with("attn_v.weight")
                    || t.name.ends_with("attn_output.weight")
                    || t.name.ends_with("ffn_gate_exps.weight")
                    || t.name.ends_with("ffn_up_exps.weight")
                    || t.name.ends_with("ffn_down_exps.weight")
                    || t.name.ends_with("ffn_gate_shexp.weight")
                    || t.name.ends_with("ffn_up_shexp.weight")
                    || t.name.ends_with("ffn_down_shexp.weight"));
            if is_sharded {
                sharded_weights += t.nbytes;
            } else {
                replicated_weights += t.nbytes;
            }
        }
        // Account for VRAM shard-2 PLE at TP=2 (when sharded trunk + half-PLE + KV fits!) and TP=1 on 48+ GiB cards.
        let ple_env = std::env::var("LUNATIC_PLE_MODE").ok();
        let ple_mode = ple_env.as_deref();
        let force_gpu_ple = matches!(ple_mode, Some("gpu" | "vram" | "1"));
        let ple_vram_bytes = if ple_mode == Some("cpu")
            || ple_mode == Some("pread")
            || ple_mode == Some("0")
            || (!is_cuda && !force_gpu_ple)
        {
            0
        } else {
            model::qwen4::default_ple_path(&g.path)
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| {
                    let force_gpu = matches!(ple_mode, Some("gpu") | Some("vram") | Some("1"));
                    if tp >= 2 {
                        if force_gpu
                            || should_auto_vram_ple_tp2_gib(limit_gib, sharded_weights, replicated_weights, m.len(), ctx)
                        {
                            m.len() / tp as u64
                        } else {
                            0
                        }
                    } else if force_gpu
                        || should_auto_vram_ple_tp1_gib(limit_gib, sharded_weights + replicated_weights, m.len(), ctx)
                    {
                        m.len()
                    } else {
                        0
                    }
                })
                .unwrap_or(0)
        };
        let kv_q8 = (limit_gib < 20.0 && ctx > 2048) || ctx > 8192;
        let kv_bytes_per_head = if kv_q8 { 68.0 * 4.0 } else { cfg.head_dim as f64 * 2.0 };
        let trunk_kv = (cfg.n_qsa_layers() as f64)
            * (ctx as f64)
            * 2.0
            * (cfg.head_count_kv as f64 / tp_f)
            * kv_bytes_per_head;
        let mtp_kv = if cfg.nextn_layers > 0 {
            (ctx as f64) * 2.0 * (cfg.head_count_kv as f64) * kv_bytes_per_head
        } else {
            0.0
        };
        let gdn_state = (cfg.n_gdn_layers() as f64)
            * (cfg.d_inner as f64 / tp_f)
            * (cfg.d_state as f64)
            * 4.0
            * 3.0; // ring slots
        let weights_gib = (sharded_weights as f64 / tp_f + replicated_weights as f64 + ple_vram_bytes as f64) / GIB;
        let kv_gib = (trunk_kv + mtp_kv) * slots as f64 / GIB;
        #[cfg(target_os = "macos")]
        let kv_gib = if !is_cuda && slots > 1 {
            let q8 = match std::env::var("QWEN4_KV_Q8").ok().as_deref() {
                Some("1" | "true") => true,
                Some("0" | "false") => false,
                _ => ctx > 8192,
            };
            let head_bytes = if q8 { 68 * 4 } else { u64::from(cfg.head_dim) * 2 };
            let mtp_eh = format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer());
            let has_inline_mtp = cfg.nextn_layers > 0 && g.tensors.iter().any(|t| t.name == mtp_eh);
            let n_qsa_budget = cfg.n_qsa_layers() + u32::from(has_inline_mtp);
            metal_history_bytes(ctx, slots, n_qsa_budget, cfg.head_count_kv, head_bytes, cfg.idx_head_dim) as f64 / GIB
        } else {
            kv_gib
        };
        let state_gib = gdn_state * slots as f64 / GIB;
        let fixed_gib = DRIVER_GIB;
        let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
        return Ok(Budget {
            weights_gib,
            kv_gib,
            state_gib,
            fixed_gib,
            total_gib,
            limit_gib,
            warn: total_gib > limit_gib * MARGIN,
        });
    }
    if arch == "flint" {
        let cfg = model::flint::FlintConfig::from_gguf(g)?;
        let mut sharded_weights = 0u64;
        let mut replicated_weights = 0u64;
        for t in &g.tensors {
            if t.name == "token_embd.weight" {
                if embed_in_vram {
                    replicated_weights += t.dims.iter().product::<u64>() * 2;
                }
                continue;
            }
            let is_sharded = t.name == "output.weight"
                || t.name.ends_with("attn_q.weight")
                || t.name.ends_with("attn_k.weight")
                || t.name.ends_with("attn_v.weight")
                || t.name.ends_with("attn_output.weight")
                || t.name.ends_with("ffn_gate.weight")
                || t.name.ends_with("ffn_up.weight")
                || t.name.ends_with("ffn_down.weight")
                || t.name.ends_with("ffn_gate_exps.weight")
                || t.name.ends_with("ffn_up_exps.weight")
                || t.name.ends_with("ffn_down_exps.weight")
                || t.name.ends_with("ffn_gate_shexp.weight")
                || t.name.ends_with("ffn_up_shexp.weight")
                || t.name.ends_with("ffn_down_shexp.weight");
            if is_sharded {
                sharded_weights += t.nbytes;
            } else {
                replicated_weights += t.nbytes;
            }
        }
        let kv_bytes_per_head = 34.0 * 4.0; // Q8_0 KV default (`hd=128`)
        let local_nkv = cfg.n_kv as f64 / tp_f;
        let swa_ring = cfg.n_swa as f64 + if tp <= 1 { 256.0 } else { 512.0 };
        let swa_kv = (cfg.n_swa_layers() as f64) * swa_ring * 2.0 * local_nkv * kv_bytes_per_head;
        let glob_kv = (cfg.n_global_layers() as f64) * (ctx as f64) * 2.0 * local_nkv * kv_bytes_per_head;
        let weights_gib = (sharded_weights as f64 / tp_f + replicated_weights as f64) / GIB;
        let kv_gib = (swa_kv + glob_kv) * slots as f64 / GIB;
        let state_gib = swa_kv / GIB; // GPU SWA-ring prefix slot
        let fixed_gib = DRIVER_GIB;
        let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
        return Ok(Budget {
            weights_gib,
            kv_gib,
            state_gib,
            fixed_gib,
            total_gib,
            limit_gib,
            warn: total_gib > limit_gib * MARGIN,
        });
    }
    if arch != "inkling2_loop" {
        let hp = Hparams::from_model(g)?;
        let mut b = report_with_limit(&hp, ctx, slots, limit_gib);
        if tp > 1 {
            b.weights_gib /= tp_f;
            b.kv_gib /= tp_f;
            b.state_gib /= tp_f;
            b.total_gib = b.weights_gib + b.kv_gib + b.state_gib + b.fixed_gib;
            b.warn = b.total_gib > limit_gib * MARGIN;
        }
        return Ok(b);
    }
    let cfg = model::inkling::InklingConfig::from_gguf(g)?;
    let sched = cfg.schedule();
    let n_swa_slots = sched.iter().filter(|&&(_, phys, _)| cfg.is_swa[phys]).count() as f64;
    let n_full_slots = sched.iter().filter(|&&(_, phys, _)| !cfg.is_swa[phys]).count() as f64;
    let swa_ring = (cfg.n_swa + 4).next_power_of_two() as f64;
    let ctx_pow2 = ctx.max(64).next_power_of_two() as f64;
    let kv_bytes_per_pos = ((cfg.n_head_kv * cfg.head_dim * 2 * 2) as f64) / tp_f; // K + V sharded by KV head!
    let kv_bytes = (n_swa_slots * swa_ring + n_full_slots * ctx_pow2) * kv_bytes_per_pos;

    // `token_embd.weight` is pinned in host RAM; sharded weights divide by `tp`, small replicated norms/router/controllers stay whole.
    let mut sharded_weights = 0u64;
    let mut replicated_weights = 0u64;
    for t in &g.tensors {
        if t.name == "token_embd.weight" {
            if embed_in_vram {
                replicated_weights += t.dims.iter().product::<u64>() * 2;
            }
            continue;
        }
        let is_sharded = t.name == "output.weight"
            || t.name.ends_with("ffn_gate_up_exps.weight")
            || t.name.ends_with("ffn_down_exps.weight")
            || t.name.ends_with("attn_q.weight")
            || t.name.ends_with("attn_k.weight")
            || t.name.ends_with("attn_v.weight")
            || t.name.ends_with("attn_rel.weight")
            || t.name.ends_with("attn_gate.weight")
            || t.name.ends_with("attn_sink_proj.weight")
            || t.name.ends_with("attn_output.weight");
        if is_sharded {
            sharded_weights += t.nbytes;
        } else {
            replicated_weights += t.nbytes;
        }
    }
    let kv_dim_local = (cfg.n_head_kv as f64 / tp_f) * cfg.head_dim as f64;
    let conv_bytes = (cfg.n_slots() as f64) * (kv_dim_local * 2.0 + (cfg.n_embd * 2) as f64) * 3.0 * 5.0 * 4.0;
    let weights_gib = (sharded_weights as f64 / tp_f + replicated_weights as f64) / GIB;
    let kv_gib = kv_bytes * slots as f64 / GIB;
    let state_gib = conv_bytes * slots as f64 / GIB;
    let fixed_gib = DRIVER_GIB;
    let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
    Ok(Budget {
        weights_gib,
        kv_gib,
        state_gib,
        fixed_gib,
        total_gib,
        limit_gib,
        warn: total_gib > limit_gib * MARGIN,
    })
}
