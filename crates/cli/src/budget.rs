//! Memory budget: what a given (ctx, slots) costs on this GPU.
//!
//! The GTT limit is soft — llama.cpp loads 32k here today — so this warns
//! rather than refuses. Refusing would reject configurations that work.

use anyhow::Result;
use gguf::Gguf;

#[cfg(target_os = "macos")]
fn macos_qwen4_exact_verify(env_exact: Option<&str>, apple_family: Option<u32>) -> bool {
    match env_exact {
        Some("1" | "true") => true,
        Some("0" | "false") => false,
        _ => apple_family == Some(8),
    }
}

#[cfg(target_os = "macos")]
fn macos_qwen4_kv_head_bytes(
    ctx: u32,
    head_dim: u32,
    exact_verify: bool,
    env_fmt: Option<&str>,
    env_q8: Option<&str>,
) -> u64 {
    match env_fmt.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("f16" | "fp16") => u64::from(head_dim) * 2,
        Some("q8" | "q8_0") => 68 * 4,
        Some("nvfp4") if head_dim == 256 => 36 * 4,
        Some("nvfp4") => 68 * 4,
        _ => match env_q8 {
            Some("1" | "true") => 68 * 4,
            Some("0" | "false") => u64::from(head_dim) * 2,
            _ if ctx > 8192 && head_dim == 256 && !exact_verify => 36 * 4,
            _ if ctx > 8192 => 68 * 4,
            _ => u64::from(head_dim) * 2,
        },
    }
}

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
pub const MARGIN: f64 = 0.95;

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
        } else if arch == "muse-glimmer" {
            let cfg = model::glimmer_vk::GlimmerConfig::from_gguf(g)?;
            (cfg.n_global_layers() as u32, 0)
        } else if arch == "nemochonk" {
            let cfg = model::nemochonk_config::NemoChonkConfig::from_gguf(g)?;
            (cfg.num_dsa_blocks() as u32, cfg.num_gdp_blocks() as u32)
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
    pub ple_vram_gib: f64,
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
        ple_vram_gib: 0.0,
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

/// Mirrors `cuda::qwen4::should_auto_vram_ple_tp` against a per-card GiB VRAM limit (`tp` in `{2, 4}`).
pub fn should_auto_vram_ple_tp_gib(
    tp: u32,
    limit_gib: f64,
    sharded_trunk_bytes: u64,
    replicated_trunk_bytes: u64,
    ple_file_bytes: u64,
    ctx: u32,
) -> bool {
    let tp_u64 = tp.max(1) as u64;
    if tp_u64 < 2 || limit_gib <= 0.0 || ple_file_bytes == 0 {
        return false;
    }
    const GIB: f64 = 1_073_741_824.0;
    const GIB_U64: u64 = 1u64 << 30;
    let usable_bytes = ((limit_gib - 0.6).max(0.0) * GIB) as u64;
    let margin = if limit_gib < 20.0 { 1536u64 << 20 } else { 2 * GIB_U64 };
    let req = sharded_trunk_bytes
        .div_ceil(tp_u64)
        .saturating_add(replicated_trunk_bytes)
        .saturating_add(ple_file_bytes.div_ceil(tp_u64))
        .saturating_add((ctx as u64).saturating_mul(14_336))
        .saturating_add(margin);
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
    should_auto_vram_ple_tp_gib(2, limit_gib, sharded_trunk_bytes, replicated_trunk_bytes, ple_file_bytes, ctx)
}

/// Per-card GPU memory budget across `tp` cards (`limit_gib` = per-card VRAM, e.g. `24.0` GiB on RTX 3090).
pub fn report_gguf_tp(g: &Gguf, ctx: u32, slots: u32, tp: u32, limit_gib: f64) -> Result<Budget> {
    report_gguf_tp_backend(g, ctx, slots, tp, limit_gib, !cfg!(target_os = "macos"))
}

/// Backend-aware per-card GPU memory budget (`is_cuda = false` on Metal & Vulkan where Qwen4 PLE is zero-copy `mmap`).
pub fn report_gguf_tp_backend(g: &Gguf, ctx: u32, slots: u32, tp: u32, limit_gib: f64, is_cuda: bool) -> Result<Budget> {
    report_gguf_tp_backend_with_family(g, ctx, slots, tp, limit_gib, is_cuda, None)
}

/// Backend- and Apple-GPU-family-aware per-card GPU memory budget (`apple_family = Some(8)` enables Apple8 `exact_verify`
/// default unless overridden by `QWEN4_EXACT_VERIFY=0|false`).
#[allow(unused_variables)]
pub fn report_gguf_tp_backend_with_family(
    g: &Gguf,
    ctx: u32,
    slots: u32,
    tp: u32,
    limit_gib: f64,
    is_cuda: bool,
    apple_family: Option<u32>,
) -> Result<Budget> {
    let tp_f = tp.max(1) as f64;
    const GIB: f64 = 1_073_741_824.0;
    let embed_in_vram = limit_gib >= 40.0 && std::env::var("INK_HOST_EMBED").ok().as_deref() != Some("1");
    let arch = g.meta.get_str("general.architecture").unwrap_or("");
    if arch == "nemotron_h" || arch == "nemotron_h_moe" {
        let cfg = model::nemotron_h::NemotronHConfig::from_gguf(g)?;
        let gpu_weights: u64 = g
            .tensors
            .iter()
            .filter(|t| t.name != "token_embd.weight")
            .map(|t| t.nbytes)
            .sum();
        let kv_slots = cfg.n_attn_layers + u32::from(cfg.has_inline_mtp);
        let kv_bytes = f64::from(kv_slots)
            * f64::from(ctx)
            * 2.0
            * f64::from(cfg.n_kv)
            * f64::from(cfg.head_dim)
            * 2.0;
        // 2 live ping-pong Mamba banks + 2 prefix checkpoints + 1 batch ckpt (or 0 when n_mamba==0)
        let n_banks = if cfg.n_mamba_layers > 0 { 5.0 } else { 0.0 };
        let mamba_per_layer = (3.0 * f64::from(cfg.ssm_xbc_dim())
            + f64::from(cfg.ssm_d_inner) * f64::from(cfg.ssm_d_state))
            * 4.0;
        let state_bytes = n_banks * f64::from(cfg.n_mamba_layers) * mamba_per_layer;
        let weights_gib = (gpu_weights as f64 / tp_f) / GIB;
        let kv_gib = (kv_bytes * f64::from(slots) / tp_f) / GIB;
        let state_gib = state_bytes / GIB;
        let fixed_gib = UBATCH_GIB + DRIVER_GIB;
        let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
        return Ok(Budget {
            weights_gib,
            ple_vram_gib: 0.0,
            kv_gib,
            state_gib,
            fixed_gib,
            total_gib,
            limit_gib,
            warn: total_gib > limit_gib * MARGIN,
        });
    }
    if model::nemotron_decision::is_nemotron_decision_gguf(g)
        || model::pplx_decider::is_pplx_decider_v4_gguf(g)
    {
        // Pure decision encoders have zero autoregressive KV cache / persistent recurrent state.
        // `token_embd.weight` is row-gathered on host and only readout rows (`readout.weight` or
        // label rows of `output.weight`) are retained on CPU; GPU buffers hold the trunk + scratch.
        let mut gpu_weights = 0u64;
        for t in &g.tensors {
            if t.name == "token_embd.weight" || t.name == "output.weight" || t.name == "readout.weight" {
                continue;
            }
            gpu_weights += t.nbytes;
        }
        let scratch_bytes = 384.0 * 1024.0 * 1024.0;
        let weights_gib = (gpu_weights as f64 / tp_f + scratch_bytes) / GIB;
        let total_gib = weights_gib + DRIVER_GIB;
        return Ok(Budget {
            weights_gib,
            ple_vram_gib: 0.0,
            kv_gib: 0.0,
            state_gib: 0.0,
            fixed_gib: DRIVER_GIB,
            total_gib,
            limit_gib,
            warn: total_gib > limit_gib * MARGIN,
        });
    }
    if arch == "nemochonk" {
        anyhow::ensure!(
            matches!(tp, 1 | 2 | 4),
            "NemoChonk GGUF runs on TP=1, TP=2 or TP=4, got --tp {tp}"
        );
        anyhow::ensure!(slots == 1, "NemoChonk GGUF supports only 1 slot (got --slots {slots})");
        let cfg = model::nemochonk_config::NemoChonkConfig::from_gguf(g)?;
        // Per-rank weights: mixers (`attn_q/k/v/output/gate`, `ssm_alpha/beta`), dense FFN, shared
        // experts, routed experts (`ffn_{up,down}_exps`) and the vocab-parallel LM head are sharded;
        // norms / hyper-connections / router / latent projections / `token_embd` are replicated.
        let emb_bytes = (cfg.vocab_size as u64) * (cfg.dim as u64) * 2;
        let mut sharded: u64 = 0;
        let mut replicated: u64 = 0;
        for t in &g.tensors {
            if t.name == "token_embd.weight" {
                replicated += emb_bytes;
                if cfg.tied_embeddings {
                    sharded += t.nbytes;
                }
                continue;
            }
            let is_sharded = t.name == "output.weight"
                || t.name.ends_with(".attn_q.weight")
                || t.name.ends_with(".attn_k.weight")
                || t.name.ends_with(".attn_v.weight")
                || t.name.ends_with(".attn_output.weight")
                || t.name.ends_with(".attn_gate.weight")
                || t.name.ends_with(".ssm_alpha.weight")
                || t.name.ends_with(".ssm_beta.weight")
                || t.name.ends_with(".ffn_up.weight")
                || t.name.ends_with(".ffn_down.weight")
                || t.name.ends_with(".ffn_up_shexp.weight")
                || t.name.ends_with(".ffn_down_shexp.weight")
                || t.name.ends_with(".ffn_up_exps.weight")
                || t.name.ends_with(".ffn_down_exps.weight");
            if is_sharded {
                sharded += t.nbytes;
            } else {
                replicated += t.nbytes;
            }
        }
        let tp_f = tp as f64;
        let gpu_weights = replicated + (sharded as f64 / tp_f) as u64;
        let kv_row = if cfg.dsa_fp8_kv_cache {
            (2 * cfg.head_dim + 16) as u64
        } else {
            (2 * cfg.head_dim * 2) as u64
        };
        let idx_row = (cfg.dsa_head_dim + 4) as u64;
        let kv_bytes = (cfg.num_dsa_blocks() as u64) * (ctx as u64) * (kv_row + idx_row);
        let gdp_one = (cfg.gdp_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4
            + cfg.gdp_conv_dim() * (cfg.gdp_conv_kernel - 1) * 2) as u64;
        let state_bytes = ((cfg.num_gdp_blocks() as u64) * gdp_one) / (tp as u64);
        let weights_gib = (gpu_weights as f64) / GIB;
        let kv_gib = (kv_bytes as f64) / GIB;
        let state_gib = (state_bytes as f64) / GIB;
        let fixed_gib = 0.55;
        let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
        return Ok(Budget {
            weights_gib,
            ple_vram_gib: 0.0,
            kv_gib,
            state_gib,
            fixed_gib,
            total_gib,
            limit_gib,
            warn: total_gib > limit_gib * MARGIN,
        });
    }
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
        // Device PLE is CUDA-only: `--ple-gpu` is refused by the host-PLE engines, so never count it here.
        let ple_env = std::env::var("LUNATIC_PLE_MODE").ok();
        let ple_mode = ple_env.as_deref();
        let ple_vram_bytes = if ple_mode == Some("cpu")
            || ple_mode == Some("pread")
            || ple_mode == Some("0")
            || !is_cuda
        {
            0
        } else {
            model::qwen4::default_ple_path(&g.path)
                .and_then(|p| std::fs::metadata(p).ok())
                .map(|m| {
                    let force_gpu = matches!(ple_mode, Some("gpu") | Some("vram") | Some("1"));
                    if tp >= 2 {
                        if force_gpu
                            || should_auto_vram_ple_tp_gib(tp, limit_gib, sharded_weights, replicated_weights, m.len(), ctx)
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
        // Mirrors `cuda::qwen4::default_qwen4_kv_q8`: >= 80 GiB parts keep FP16 KV up to 128K.
        let kv_q8 = if limit_gib >= 80.0 { ctx > 131_072 } else { (limit_gib < 20.0 && ctx > 2048) || ctx > 8192 };
        let kv_bytes_per_head = if kv_q8 { 68.0 * 4.0 } else { cfg.head_dim as f64 * 2.0 };
        let local_nkv = if tp >= 4 && cfg.head_count_kv == 2 {
            1.0
        } else {
            (cfg.head_count_kv as f64 / tp_f).max(1.0)
        };
        let trunk_kv = (cfg.n_qsa_layers() as f64)
            * (ctx as f64)
            * 2.0
            * local_nkv
            * kv_bytes_per_head;
        let mtp_kv = if cfg.nextn_layers > 0 {
            let mtp_nkv = if is_cuda && matches!(tp, 2 | 4) { local_nkv } else { cfg.head_count_kv as f64 };
            (ctx as f64) * 2.0 * mtp_nkv * kv_bytes_per_head
        } else {
            0.0
        };
        let gdn_state = (cfg.n_gdn_layers() as f64)
            * (cfg.d_inner as f64 / tp_f)
            * (cfg.d_state as f64)
            * 4.0
            * 3.0; // ring slots
        let weights_gib = (sharded_weights as f64 / tp_f + replicated_weights as f64 + ple_vram_bytes as f64) / GIB;
        // Vulkan & macOS Metal (non-lanes) Qwen4 `--slots N` (N > 1) runs `min(N, 8)` concurrent decode slots
        // and keeps the single-sequence scratch at region/state slot 0 (`conc + 1` regions).
        #[cfg(target_os = "macos")]
        let metal_q4_lanes = !is_cuda && apple_family >= Some(10) && (2..=4).contains(&slots);
        #[cfg(not(target_os = "macos"))]
        let metal_q4_lanes = false;
        let vk_batched = !is_cuda && slots > 1 && !metal_q4_lanes;
        let kv_mul = if vk_batched { slots.min(8) + 1 } else { slots } as f64;
        // CUDA `--slots N` (GGUF batched arena): batched slots carry trunk KV and their own indexer
        // pool + raw ring; the MTP KV bank belongs to the single-slot arena only.
        let cuda_batched = is_cuda && tp == 1 && slots > 1;
        let idx_per_slot_gib = if cuda_batched {
            let ctx_aligned = (ctx as u64).next_multiple_of(32).max(64);
            let n_qsa = cfg.n_qsa_layers() as u64;
            let idx_u32 = (cfg.idx_head_dim as u64 / 2) * 4;
            (n_qsa * ctx_aligned / 4 * idx_u32 + n_qsa * 4096 * idx_u32) as f64 / GIB
        } else {
            0.0
        };
        // Two arenas on CUDA `TP = 1`: the single-slot arena keeps its own KV, MTP bank and FP32 GDN ring;
        // each batched slot adds trunk KV + indexer and one FP16 GDN bank (+ conv, PLE history).
        let (trunk_mul, mtp_mul, idx_mul) = if cuda_batched { (1.0 + kv_mul, 1.0, kv_mul) } else { (kv_mul, kv_mul, 0.0) };
        let kv_gib = (trunk_kv * trunk_mul + mtp_kv * mtp_mul) / GIB + idx_per_slot_gib * idx_mul;
        #[cfg(target_os = "macos")]
        let kv_gib = if !is_cuda {
            let exact_verify = macos_qwen4_exact_verify(
                std::env::var("QWEN4_EXACT_VERIFY").ok().as_deref(),
                apple_family,
            );
            let head_bytes = macos_qwen4_kv_head_bytes(
                ctx,
                cfg.head_dim,
                exact_verify,
                std::env::var("QWEN4_KV_FMT").ok().as_deref(),
                std::env::var("QWEN4_KV_Q8").ok().as_deref(),
            );
            let mtp_eh = format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer());
            let has_inline_mtp = cfg.nextn_layers > 0 && g.tensors.iter().any(|t| t.name == mtp_eh);
            let n_qsa_budget = cfg.n_qsa_layers() + u32::from(has_inline_mtp);
            let extra_banks = if vk_batched { slots.min(8) } else if slots > 1 { slots } else { 0 };
            metal_history_bytes(ctx, extra_banks, n_qsa_budget, cfg.head_count_kv, head_bytes, cfg.idx_head_dim) as f64 / GIB
        } else {
            kv_gib
        };
        let state_gib = if cuda_batched {
            // Single-slot FP32 ring + per batched slot: one FP16 GDN bank, conv state, PLE conv history,
            // plus an equal-sized per-slot prefix snapshot copy (+ 3-row `idx_raw` tail per QSA layer;
            // `LUNATIC_NO_BATCH_PREFIX=1` disables the snapshot).
            let n_gdn = cfg.n_gdn_layers() as f64;
            let live_per_slot = n_gdn * cfg.d_inner as f64 * cfg.d_state as f64 * 2.0
                + n_gdn * cfg.conv_dim() as f64 * 3.0 * 4.0
                + cfg.hc_dim() as f64 * cfg.ple_conv_hist() as f64 * 4.0;
            let idx_tail_per_slot = cfg.n_qsa_layers() as f64 * 3.0 * (cfg.idx_head_dim as f64 / 2.0) * 4.0;
            (gdn_state + kv_mul * (2.0 * live_per_slot + idx_tail_per_slot)) / GIB
        } else if vk_batched {
            // Linux Vulkan `--slots N` (capped at 8): `conc + 1` live regions plus one per-slot
            // prefix snapshot copy (`LUNATIC_NO_BATCH_PREFIX=1` disables the snapshot).
            let conc = slots.min(8) as f64;
            let n_gdn = cfg.n_gdn_layers() as f64;
            let live_per_slot = n_gdn * cfg.d_inner as f64 * cfg.d_state as f64 * 2.0
                + n_gdn * cfg.conv_dim() as f64 * 3.0 * 4.0
                + cfg.hc_dim() as f64 * cfg.ple_conv_hist() as f64 * 4.0;
            let idx_tail_per_slot = cfg.n_qsa_layers() as f64 * 4.0 * cfg.idx_head_dim as f64 * 2.0;
            ((2.0 * conc + 1.0) * live_per_slot + conc * idx_tail_per_slot) / GIB
        } else {
            gdn_state * kv_mul / GIB
        };
        let fixed_gib = DRIVER_GIB;
        let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
        return Ok(Budget {
            weights_gib,
            ple_vram_gib: ple_vram_bytes as f64 / GIB,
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
            ple_vram_gib: 0.0,
            kv_gib,
            state_gib,
            fixed_gib,
            total_gib,
            limit_gib,
            warn: total_gib > limit_gib * MARGIN,
        });
    }
    if arch == "muse-glimmer" {
        let cfg = model::glimmer_vk::GlimmerConfig::from_gguf(g)?;
        let metal_multi = !is_cuda && cfg!(target_os = "macos") && tp == 1 && (1..=4).contains(&slots);
        anyhow::ensure!(
            (slots == 1 || metal_multi || (is_cuda && tp == 1 && (1..=64).contains(&slots)))
                && (tp == 1 || (is_cuda && matches!(tp, 2 | 4))),
            "Glimmer requires one slot (or --slots 1..=4 on macOS Metal / --slots 1..=64 on CUDA TP=1) and TP=1 (CUDA Q4_K also supports TP=2 or 4)"
        );
        let q4k = is_cuda && slots == 1 && glimmer_cuda_q4k(g, tp)?;
        let mut weights_bytes = 0u64;
        for t in &g.tensors {
            if t.name == "token_embd.weight" {
                if !q4k && tp == 1 && embed_in_vram {
                    weights_bytes += t.dims.iter().product::<u64>() * 2;
                }
                continue;
            }
            weights_bytes += t.nbytes;
        }
        let weights_gib = weights_bytes as f64 / tp_f / GIB;
        // Two KV heads: TP=4 replicates each head across a pair of ranks.
        let local_nkv = (cfg.n_kv / tp).max(1) as f64;
        let fp16 = cfg.head_dim as f64 * 2.0;
        let q8 = 34.0 * 4.0; // Q8_0 per 128-wide head
        let swa_bytes_per_head = if is_cuda { fp16 } else { q8 };
        let swa_ring = cfg.n_swa as f64 + if is_cuda && !q4k && limit_gib >= 40.0 { 2048.0 } else { 256.0 };
        let swa_kv = cfg.n_swa_layers() as f64 * swa_ring * 2.0 * local_nkv * swa_bytes_per_head;
        let fp16_glob_1 = cfg.n_global_layers() as f64 * ctx as f64 * 2.0 * local_nkv * fp16;
        let force_q8 = std::env::var("LUNATIC_GLIMMER_KV_Q8")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let force_f16 = std::env::var("LUNATIC_GLIMMER_KV_F16")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let roomy_fp16 = is_cuda
            && limit_gib >= 40.0
            && limit_gib >= weights_gib + (swa_kv + fp16_glob_1) / GIB + 6.0;
        let glob_bytes_per_head =
            if q4k || (is_cuda && !force_q8 && (force_f16 || roomy_fp16)) { fp16 } else { q8 };
        let glob_kv = cfg.n_global_layers() as f64 * ctx as f64 * 2.0 * local_nkv * glob_bytes_per_head;
        let kv_gib = if slots <= 1 {
            (swa_kv + glob_kv) * slots as f64 / GIB
        } else if metal_multi {
            let swa_ring_m = (ctx.min(cfg.n_swa + 1024)) as f64;
            let metal_bph = if force_q8 { q8 } else { fp16 };
            let all_swa = cfg.n_swa_layers() as f64 * swa_ring_m * 2.0 * local_nkv * metal_bph * slots as f64;
            let extra_ctx = std::env::var("LUNATIC_GLIMMER_SLOT_CTX")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .filter(|&v| v > 0)
                .map_or(ctx, |v| ctx.min(v)) as f64;
            let all_glob = cfg.n_global_layers() as f64
                * (ctx as f64 + extra_ctx * (slots - 1) as f64)
                * 2.0
                * local_nkv
                * metal_bph;
            (all_swa + all_glob) / GIB
        } else {
            let slot_swa_ring =
                cfg.n_swa as f64 + if limit_gib >= 60.0 && cfg.n_swa >= 1024 { 512.0 } else { 64.0 };
            let slot_swa_kv = cfg.n_swa_layers() as f64
                * slot_swa_ring
                * 2.0
                * local_nkv
                * swa_bytes_per_head
                * slots as f64;
            let paged_ctx = (ctx.div_ceil(256) * 256) as f64;
            let glob_pool = (cfg.n_global_layers() as f64
                * paged_ctx
                * 2.0
                * local_nkv
                * glob_bytes_per_head
                * slots as f64)
                .min(52.0 * GIB);
            (swa_kv + glob_kv + slot_swa_kv + glob_pool) / GIB
        };
        let state_gib = 0.25;
        let fixed_gib = DRIVER_GIB;
        let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
        return Ok(Budget {
            weights_gib,
            ple_vram_gib: 0.0,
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
        if (arch == "qwen35" || arch == "qwen35moe") && is_cuda && tp == 1 {
            // Two-arena CUDA `TP = 1` accounting: the c=1 arena always holds 1 KV slot and a 5-bank GDN
            // state ring (`Q35_STATE_SLOTS`), and `LUNATIC_SLOTS >= 2` adds that many more beside it.
            const GIB: f64 = 1_073_741_824.0;
            let arena_slots = if slots > 1 { slots.min(crate::catalog::QWEN35_MAX_SLOTS as u32) } else { 0 };
            let kv_per_token = hp.kv_heads as f64 * (hp.key_len + hp.value_len) as f64 * 2.0 * hp.full_attn as f64;
            let state_per_slot = hp.ssm_layers as f64 * hp.ssm_inner as f64 * hp.ssm_state as f64 * 4.0;
            b.kv_gib = kv_per_token * ctx as f64 * (1 + arena_slots) as f64 / GIB;
            // The c=1 ring stays FP32; each batched slot holds an FP16 GDN state bank (`/ 2`) plus an
            // equal-sized per-slot prefix snapshot copy (`LUNATIC_NO_BATCH_PREFIX` disables the copy).
            b.state_gib = (5.0 * state_per_slot + arena_slots as f64 * state_per_slot / 2.0 * 2.0) / GIB;
            b.total_gib = b.weights_gib + b.ple_vram_gib + b.kv_gib + b.state_gib + b.fixed_gib;
            b.warn = b.total_gib > limit_gib * MARGIN;
        }
        if (arch == "qwen35" || arch == "qwen35moe") && !is_cuda && slots > 1 {
            // Vulkan & macOS Metal `--slots N` (N > 1) decodes `min(N, 8)` concurrent rows and keeps the
            // single-sequence scratch at region/state slot 0 (`conc + 1` regions), plus one per-slot
            // prefix snapshot copy per concurrent slot (`LUNATIC_NO_BATCH_PREFIX=1` disables the copy).
            let conc = slots.min(8) as f64;
            let regions = conc + 1.0;
            b.kv_gib = b.kv_gib / slots as f64 * regions;
            b.state_gib = b.state_gib / slots as f64 * (regions + conc);
            b.total_gib = b.weights_gib + b.ple_vram_gib + b.kv_gib + b.state_gib + b.fixed_gib;
            b.warn = b.total_gib > limit_gib * MARGIN;
        }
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
    // Vulkan `--slots > 1` keeps one frozen SWA-ring snapshot copy per concurrent slot (`LUNATIC_NO_BATCH_PREFIX=1` disables).
    let swa_snap_bytes = if !is_cuda && slots > 1 {
        n_swa_slots * swa_ring * kv_bytes_per_pos
    } else {
        0.0
    };
    let state_gib = (conv_bytes + swa_snap_bytes) * slots as f64 / GIB;
    let fixed_gib = DRIVER_GIB;
    let total_gib = weights_gib + kv_gib + state_gib + fixed_gib;
    Ok(Budget {
        weights_gib,
        ple_vram_gib: 0.0,
        kv_gib,
        state_gib,
        fixed_gib,
        total_gib,
        limit_gib,
        warn: total_gib > limit_gib * MARGIN,
    })
}

#[derive(Debug, Clone, Copy)]
pub struct MoeStreamingBudget {
    pub pinned_trunk_gib: f64,
    pub routed_experts_gib: f64,
    pub min_working_set_gib: f64,
    pub fits_via_streaming: bool,
}

/// Evaluate whether an oversized MoE GGUF (`qwen4exp`, `qwen35moe`, `nemochonk`) can run via NVMe expert streaming
/// on Metal, UMA Vulkan, or CUDA (`qwen4exp` / `qwen35moe` at TP=1) (`pinned_trunk + kv + state + fixed + min_slot_pool <= limit_gib * 0.95`).
pub fn moe_streaming_budget(g: &Gguf, b: &Budget, is_cuda: bool) -> Option<MoeStreamingBudget> {
    let arch = g.meta.get_str("general.architecture").unwrap_or("");
    if is_cuda {
        if !matches!(arch, "qwen4exp" | "qwen35moe") {
            return None;
        }
    } else if !matches!(arch, "qwen4exp" | "qwen35moe" | "nemochonk") {
        return None;
    }
    const GIB: f64 = 1_073_741_824.0;
    let mut trunk_bytes = 0u64;
    let mut routed_bytes = 0u64;
    for t in &g.tensors {
        if t.name == "token_embd.weight" || (arch == "qwen4exp" && t.name.starts_with("per_layer_token_embd.")) {
            continue;
        }
        let is_routed = (t.dims.len() == 3 || (t.dims.len() == 4 && t.dims[3] == 1))
            && t.name.starts_with("blk.")
            && (t.name.ends_with(".ffn_gate_exps.weight")
                || t.name.ends_with(".ffn_up_exps.weight")
                || t.name.ends_with(".ffn_gate_up_exps.weight")
                || t.name.ends_with(".ffn_down_exps.weight"));
        if is_routed {
            routed_bytes = routed_bytes.saturating_add(t.nbytes);
        } else {
            trunk_bytes = trunk_bytes.saturating_add(t.nbytes);
        }
    }
    if routed_bytes == 0 {
        return None;
    }
    let pinned_trunk_gib = (trunk_bytes as f64) / GIB;
    let routed_experts_gib = (routed_bytes as f64) / GIB;
    let min_pool_gib = (routed_experts_gib * 0.0625).max(0.5);
    let min_working_set_gib = pinned_trunk_gib + b.kv_gib + b.state_gib + b.fixed_gib + min_pool_gib;
    Some(MoeStreamingBudget {
        pinned_trunk_gib,
        routed_experts_gib,
        min_working_set_gib,
        fits_via_streaming: min_working_set_gib <= b.limit_gib * MARGIN,
    })
}

/// Budget the same engine that serve will select, including explicit GPU ordinals.
pub fn glimmer_cuda_q4k(g: &Gguf, tp: u32) -> Result<bool> {
    #[cfg(feature = "cuda")]
    {
        let devices = std::env::args().skip_while(|s| s != "--devices").nth(1);
        cuda::glimmer_q4k::prefer_q4k(g, tp as usize, devices.as_deref())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = g;
        Ok(tp > 1)
    }
}

/// Header-only per-card GPU memory budget for an HF Muse Glimmer checkpoint directory (`MuseGlimmerForConditionalGeneration`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn report_glimmer_hf(
    dir: &std::path::Path,
    ctx: u32,
    slots: u32,
    tp: u32,
    kv_q8_override: bool,
    bf16: bool,
    no_draft: bool,
    explicit_draft: Option<&std::path::Path>,
    limit_gib: f64,
) -> Result<(cuda::glimmer_hf::GlimmerHfBudget, Budget, Option<(std::path::PathBuf, f64)>)> {
    anyhow::ensure!(
        matches!(tp, 1 | 2),
        "HF Muse Glimmer CUDA supports TP=1 or TP=2 (got TP={tp})"
    );
    anyhow::ensure!(
        slots == 1 || (tp == 1 && (1..=64).contains(&slots)),
        "HF Muse Glimmer CUDA multi-slot (--slots {slots}) requires TP=1 and 1..=64 slots"
    );
    const GIB: f64 = 1_073_741_824.0;
    let tp_f = f64::from(tp.max(1));
    let est_fp16 = cuda::glimmer_hf::glimmer_hf_budget(dir, ctx, slots, false, bf16)?;
    let weights_gib = (est_fp16.weights_bytes as f64) / GIB / tp_f;
    let fp16_kv_gib = (est_fp16.kv_bytes as f64) / GIB / tp_f;
    let force_f16 = std::env::var("LUNATIC_GLIMMER_KV_F16")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let auto_fp16_fits = limit_gib >= 30.0 && limit_gib >= weights_gib + fp16_kv_gib + 6.0;
    let use_q8 = kv_q8_override || est_fp16.kv_q8 || !(force_f16 || auto_fp16_fits);
    let est = if use_q8 != est_fp16.kv_q8 {
        cuda::glimmer_hf::glimmer_hf_budget(dir, ctx, slots, use_q8, bf16)?
    } else {
        est_fp16
    };
    let kv_gib = (est.kv_bytes as f64) / GIB / tp_f;
    let fixed_gib = (est.fixed_bytes as f64) / GIB;

    let drafter_info = if !no_draft && tp == 1 {
        cuda::glimmer_hf::discover_glimmer_drafter_any(dir, explicit_draft).map(|dp| {
            let raw_bytes: u64 = if dp.is_dir() {
                std::fs::read_dir(&dp)
                    .ok()
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("safetensors"))
                    .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                    .sum()
            } else {
                dp.metadata().map(|m| m.len()).unwrap_or(0)
            };
            let draft_kv_extra = if slots > 1 {
                ((slots as u64).min(64) * 9 * (5 << 20)).min(8 << 30)
            } else {
                0
            };
            let df_gib =
                (raw_bytes.saturating_add(136 << 20).saturating_add(draft_kv_extra) as f64) / GIB;
            (dp, df_gib)
        })
    } else {
        None
    };
    let draft_gib = drafter_info.as_ref().map_or(0.0, |(_, g)| *g);
    let total_gib = weights_gib + kv_gib + draft_gib + fixed_gib;
    let budget = Budget {
        weights_gib: weights_gib + draft_gib,
        ple_vram_gib: 0.0,
        kv_gib,
        state_gib: 0.0,
        fixed_gib,
        total_gib,
        limit_gib,
        warn: total_gib > limit_gib * MARGIN,
    };
    Ok((est, budget, drafter_info))
}

#[cfg(test)]
fn write_synth_budget_gguf(
    path: &std::path::Path,
    kv_bytes: &[u8],
    n_kv: u64,
    tensors: &[(&str, &[u64])],
) {
    fn put_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_u64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_str(v: &mut Vec<u8>, s: &str) {
        put_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, tensors.len() as u64);
    put_u64(&mut hdr, n_kv);
    hdr.extend_from_slice(kv_bytes);

    let mut off = 0u64;
    let mut total_elems = 0usize;
    for (name, dims) in tensors {
        put_str(&mut hdr, name);
        put_u32(&mut hdr, dims.len() as u32);
        for &d in *dims {
            put_u64(&mut hdr, d);
        }
        put_u32(&mut hdr, 0); // GGML_TYPE_F32
        put_u64(&mut hdr, off);
        let ne: usize = dims.iter().product::<u64>() as usize;
        off += (ne * 4) as u64;
        total_elems += ne;
    }
    let pad = (32 - (hdr.len() % 32)) % 32;
    hdr.resize(hdr.len() + pad, 0);
    hdr.resize(hdr.len() + total_elems * 4, 0);
    std::fs::write(path, hdr).unwrap();
}

#[test]
fn nemotron_h_and_decision_budgets_use_architecture_specific_paths() {
    fn put_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_u64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_str(v: &mut Vec<u8>, s: &str) {
        put_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }
    fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) {
        put_str(v, k);
        put_u32(v, 8);
        put_str(v, val);
    }
    fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
        put_str(v, k);
        put_u32(v, 4);
        put_u32(v, val);
    }

    let tmp = tempfile::tempdir().unwrap();

    // 1. Synthetic `nemotron_h` GGUF with 1 Mamba-2 layer + 1 Attention layer.
    let nh_path = tmp.path().join("synth-nemotron-h.gguf");
    let mut kv = Vec::new();
    put_kv_str(&mut kv, "general.architecture", "nemotron_h");
    put_kv_u32(&mut kv, "nemotron_h.block_count", 2);
    put_kv_u32(&mut kv, "nemotron_h.embedding_length", 64);
    put_kv_u32(&mut kv, "nemotron_h.attention.head_count", 4);
    put_kv_u32(&mut kv, "nemotron_h.attention.head_count_kv", 2);
    put_kv_u32(&mut kv, "nemotron_h.attention.key_length", 16);
    put_kv_u32(&mut kv, "nemotron_h.ssm.inner_size", 128);
    put_kv_u32(&mut kv, "nemotron_h.ssm.state_size", 16);
    put_kv_u32(&mut kv, "nemotron_h.ssm.conv_kernel", 4);
    put_kv_u32(&mut kv, "nemotron_h.ssm.group_count", 2);
    put_kv_u32(&mut kv, "nemotron_h.ssm.time_step_rank", 4);
    put_kv_u32(&mut kv, "nemotron_h.feed_forward_length", 128);
    write_synth_budget_gguf(
        &nh_path,
        &kv,
        12,
        &[
            ("token_embd.weight", &[64, 32]),
            ("blk.0.ssm_in.weight", &[64, 128]),
            ("blk.0.ssm_a", &[4]),
            ("blk.1.attn_q.weight", &[64, 64]),
        ],
    );
    let g_nh = Gguf::open(&nh_path).unwrap();
    let b_nh = report_gguf(&g_nh, 8192, 1, 100.0).unwrap();
    assert!(b_nh.weights_gib > 0.0, "weights={}", b_nh.weights_gib);
    assert!(b_nh.kv_gib > 0.0, "kv={}", b_nh.kv_gib);
    assert!(b_nh.state_gib > 0.0, "state={}", b_nh.state_gib);
    assert!(!b_nh.warn);

    // 2. Synthetic `mistral3` Nemotron-3.5-Decision GGUF (zero KV and zero recurrent state).
    let nd_path = tmp.path().join("synth-nemotron-decision.gguf");
    let mut kv2 = Vec::new();
    put_kv_str(&mut kv2, "general.architecture", "mistral3");
    put_kv_str(&mut kv2, "mistral3.decision.type", "nvidia-nemotron-decision");
    write_synth_budget_gguf(
        &nd_path,
        &kv2,
        2,
        &[
            ("token_embd.weight", &[64, 32]),
            ("blk.0.attn_q.weight", &[64, 64]),
            ("output.weight", &[64, 32]),
        ],
    );
    let g_nd = Gguf::open(&nd_path).unwrap();
    let b_nd = report_gguf(&g_nd, 8192, 1, 100.0).unwrap();
    assert_eq!(b_nd.kv_gib, 0.0);
    assert_eq!(b_nd.state_gib, 0.0);
    assert!(b_nd.total_gib > 0.0);
    assert!(!b_nd.warn);

    // 2b. Synthetic `qwen35` pplx-decider-v4 GGUF (zero KV and zero recurrent state).
    let px_path = tmp.path().join("synth-pplx-decider.gguf");
    let mut kv_px = Vec::new();
    put_kv_str(&mut kv_px, "general.architecture", "qwen35");
    put_kv_str(&mut kv_px, "qwen35.decision.type", "pplx-decider-v4");
    write_synth_budget_gguf(
        &px_path,
        &kv_px,
        2,
        &[
            ("token_embd.weight", &[64, 32]),
            ("blk.0.attn_qkv.weight", &[64, 64]),
            ("readout.weight", &[64, 8]),
        ],
    );
    let g_px = Gguf::open(&px_path).unwrap();
    let b_px = report_gguf(&g_px, 8192, 1, 100.0).unwrap();
    assert_eq!(b_px.kv_gib, 0.0);
    assert_eq!(b_px.state_gib, 0.0);
    assert!(b_px.total_gib > 0.0);
    assert!(!b_px.warn);

    // 3. Synthetic 52-layer `muse-glimmer` GGUF: `Hparams::from_model` must count only the 13 global layers!
    let gl_path = tmp.path().join("synth-glimmer.gguf");
    let mut kv3 = Vec::new();
    put_kv_str(&mut kv3, "general.architecture", "muse-glimmer");
    put_kv_u32(&mut kv3, "muse-glimmer.block_count", 52);
    put_kv_u32(&mut kv3, "muse-glimmer.embedding_length", 64);
    put_kv_u32(&mut kv3, "muse-glimmer.feed_forward_length", 128);
    put_kv_u32(&mut kv3, "muse-glimmer.attention.head_count", 4);
    put_kv_u32(&mut kv3, "muse-glimmer.attention.head_count_kv", 2);
    put_kv_u32(&mut kv3, "muse-glimmer.attention.key_length", 16);
    put_kv_u32(&mut kv3, "muse-glimmer.attention.sliding_window", 2048);
    let mut gl_tensors: Vec<(String, [u64; 2])> = Vec::new();
    gl_tensors.push(("token_embd.weight".into(), [64, 32]));
    for l in 0..52 {
        gl_tensors.push((format!("blk.{l}.attn_q.weight"), [64, 64]));
    }
    let gl_refs: Vec<(&str, &[u64])> = gl_tensors.iter().map(|(n, d)| (n.as_str(), &d[..])).collect();
    write_synth_budget_gguf(&gl_path, &kv3, 8, &gl_refs);
    let mut g_gl = Gguf::open(&gl_path).unwrap();
    let hp_gl = Hparams::from_model(&g_gl).unwrap();
    assert_eq!(hp_gl.full_attn, 13, "muse-glimmer full_attn should be 13 global layers, got {}", hp_gl.full_attn);
    // NVFP4 supports TP=1|2 (not TP=4); Q4_K/K-quant supports TP=1|2|4.
    for t in &mut g_gl.tensors {
        t.ty = Some(gguf::GgufType::Nvfp4);
    }
    #[cfg(feature = "cuda")]
    assert!(report_gguf_tp_backend(&g_gl, 8192, 1, 4, 24.0, true).is_err());
    assert!(report_gguf_tp_backend(&g_gl, 8192, 1, 2, 16.0, true).is_ok());
    for t in &mut g_gl.tensors {
        t.ty = Some(gguf::GgufType::Q4K);
        t.ty_raw = 12;
        t.nbytes = t.dims.iter().product::<u64>() / 256 * 144;
    }
    let tp2 = report_gguf_tp_backend(&g_gl, 8192, 1, 2, 24.0, true).unwrap();
    let tp4 = report_gguf_tp_backend(&g_gl, 8192, 1, 4, 24.0, true).unwrap();
    assert_eq!(tp4.weights_gib * 2.0, tp2.weights_gib);
    assert_eq!(tp4.kv_gib, tp2.kv_gib);
    assert!(report_gguf_tp_backend(&g_gl, 8192, 1, 8, 24.0, true).is_err());
    for t in &mut g_gl.tensors {
        t.ty = Some(gguf::GgufType::Nvfp4);
    }
    let ms64 = report_gguf_tp_backend(&g_gl, 131_072, 64, 1, 120.0, true).unwrap();
    assert!(
        ms64.kv_gib > 0.0 && ms64.kv_gib < 60.0,
        "multi-slot Glimmer GGUF KV pool must cap paged Global KV at 52 GiB (got {} GiB)",
        ms64.kv_gib
    );
}

#[test]
fn qwen35_budget_counts_the_c1_arena_and_batched_slots_on_cuda_tp1() {
    fn put_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_u64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_str(v: &mut Vec<u8>, s: &str) {
        put_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }
    fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
        put_str(v, k);
        put_u32(v, 4);
        put_u32(v, val);
    }

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("synth-qwen35.gguf");
    let mut kv = Vec::new();
    put_str(&mut kv, "general.architecture");
    put_u32(&mut kv, 8);
    put_str(&mut kv, "qwen35");
    put_kv_u32(&mut kv, "qwen35.attention.head_count_kv", 2);
    put_kv_u32(&mut kv, "qwen35.attention.key_length", 16);
    put_kv_u32(&mut kv, "qwen35.attention.value_length", 16);
    put_kv_u32(&mut kv, "qwen35.ssm.inner_size", 128);
    put_kv_u32(&mut kv, "qwen35.ssm.state_size", 16);
    write_synth_budget_gguf(
        &path,
        &kv,
        6,
        &[
            ("token_embd.weight", &[64, 32]),
            ("blk.0.ssm_a", &[4]),
            ("blk.1.ssm_a", &[4]),
            ("blk.2.attn_q.weight", &[64, 64]),
        ],
    );
    let g = Gguf::open(&path).unwrap();
    const GIB: f64 = 1_073_741_824.0;
    // 1 full-attention layer x 2 KV heads x (16 + 16) x fp16 per token.
    let kv_slot = 1.0 * 2.0 * (16.0 + 16.0) * 2.0 * 1024.0;
    // 2 GDN layers x dt_rank (128 / 16) x state 16 x 16 x f32.
    let state_bank = 2.0 * 8.0 * 16.0 * 16.0 * 4.0;

    // `--slots 1`: c=1 arena only — 1 KV slot and 5 GDN state banks.
    let b1 = report_gguf_tp_backend(&g, 1024, 1, 1, 100.0, true).unwrap();
    assert!(
        (b1.kv_gib - kv_slot / GIB).abs() < 1e-9,
        "slots=1 counts 1 KV slot, got {} vs {}",
        b1.kv_gib,
        kv_slot / GIB
    );
    assert!(
        (b1.state_gib - 5.0 * state_bank / GIB).abs() < 1e-9,
        "slots=1 counts the 5-bank c=1 GDN ring, got {} vs {}",
        b1.state_gib,
        5.0 * state_bank / GIB
    );
    // `--slots 8`: c=1 arena + 8 batched slots — 9 KV slots, 5 FP32 c=1 state banks + 8 batched
    // (FP16 state bank + equal-sized prefix snapshot).
    let b8 = report_gguf_tp_backend(&g, 1024, 8, 1, 100.0, true).unwrap();
    assert!(
        (b8.kv_gib - 9.0 * kv_slot / GIB).abs() < 1e-9,
        "slots=8 counts 9 KV slots, got {} vs {}",
        b8.kv_gib,
        9.0 * kv_slot / GIB
    );
    assert!(
        (b8.state_gib - (5.0 * state_bank + 8.0 * state_bank) / GIB).abs() < 1e-9,
        "slots=8 counts 5 FP32 c=1 banks + 8 batched (FP16 state + snapshot) banks, got {} vs {}",
        b8.state_gib,
        (5.0 * state_bank + 8.0 * state_bank) / GIB
    );
    // Vulkan & macOS Metal `Qwen35Gpu` decode `min(N, 8)` concurrent rows plus the single-sequence
    // scratch region (`9` KV regions) and one per-slot prefix snapshot copy (`17` state banks).
    let mp8 = report_gguf_tp_backend(&g, 1024, 8, 1, 100.0, false).unwrap();
    assert!((mp8.kv_gib - 9.0 * kv_slot / GIB).abs() < 1e-9, "{}", mp8.kv_gib);
    assert!((mp8.state_gib - 17.0 * state_bank / GIB).abs() < 1e-9, "{}", mp8.state_gib);
    // `TP = 2` ignores `LUNATIC_SLOTS`: generic per-card `slots / tp` accounting.
    let tp2 = report_gguf_tp_backend(&g, 1024, 8, 2, 100.0, true).unwrap();
    assert!((tp2.kv_gib - 4.0 * kv_slot / GIB).abs() < 1e-9);
    assert!((tp2.state_gib - 4.0 * state_bank / GIB).abs() < 1e-9);
}

#[cfg(test)]
fn write_synth_qwen4_gguf(path: &std::path::Path, head_dim: u32) {
    fn put_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_u64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_str(v: &mut Vec<u8>, s: &str) {
        put_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }
    fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) {
        put_str(v, k);
        put_u32(v, 8);
        put_str(v, val);
    }
    fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
        put_str(v, k);
        put_u32(v, 4);
        put_u32(v, val);
    }

    let mut kv = Vec::new();
    put_kv_str(&mut kv, "general.architecture", "qwen4exp");
    put_kv_u32(&mut kv, "qwen4exp.block_count", 4);
    put_kv_u32(&mut kv, "qwen4exp.embedding_length", 256);
    put_kv_u32(&mut kv, "qwen4exp.attention.head_count", 4);
    put_kv_u32(&mut kv, "qwen4exp.attention.head_count_kv", 2);
    put_kv_u32(&mut kv, "qwen4exp.attention.key_length", head_dim);
    put_kv_u32(&mut kv, "qwen4exp.attention.value_length", head_dim);
    put_kv_u32(&mut kv, "qwen4exp.full_attention_interval", 4);
    put_kv_u32(&mut kv, "qwen4exp.rope.dimension_count", 64);
    put_kv_u32(&mut kv, "qwen4exp.attention.indexer.head_count", 4);
    put_kv_u32(&mut kv, "qwen4exp.attention.indexer.key_length", 64);
    put_kv_u32(&mut kv, "qwen4exp.attention.indexer.top_k", 2048);
    put_kv_u32(&mut kv, "qwen4exp.ssm.inner_size", 64);
    put_kv_u32(&mut kv, "qwen4exp.ssm.state_size", 16);
    put_kv_u32(&mut kv, "qwen4exp.ssm.conv_kernel", 4);
    put_kv_u32(&mut kv, "qwen4exp.ssm.group_count", 2);
    put_kv_u32(&mut kv, "qwen4exp.ssm.time_step_rank", 4);
    put_kv_u32(&mut kv, "qwen4exp.hyper_connection.count", 4);
    put_kv_u32(&mut kv, "qwen4exp.hyper_connection.low_rank", 64);
    write_synth_budget_gguf(
        path,
        &kv,
        19,
        &[
            ("token_embd.weight", &[256, 32]),
            ("blk.3.attn_q.weight", &[256, 256]),
        ],
    );
}

#[cfg(all(test, target_os = "macos"))]
static QWEN4_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(target_os = "macos")]
#[test]
fn qwen4_macos_kv_head_bytes_matches_qwen4_kv_fmt_rules() {
    let _guard = QWEN4_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Explicit QWEN4_KV_FMT takes precedence over legacy QWEN4_KV_Q8 and QWEN4_EXACT_VERIFY.
    assert_eq!(macos_qwen4_kv_head_bytes(4096, 256, false, Some(" F16 "), Some("1")), 512);
    assert_eq!(macos_qwen4_kv_head_bytes(4096, 256, false, Some("q8_0"), Some("0")), 272);
    assert_eq!(macos_qwen4_kv_head_bytes(4096, 256, true, Some("NVFP4"), Some("0")), 144);
    assert_eq!(macos_qwen4_kv_head_bytes(16384, 128, false, Some("nvfp4"), None), 272);
    // Auto selection past 8K ctx: NVFP4 when head_dim == 256 && !exact_verify, else Q8.
    assert_eq!(macos_qwen4_kv_head_bytes(8192, 256, false, None, None), 512);
    assert_eq!(macos_qwen4_kv_head_bytes(8193, 256, false, None, None), 144);
    assert_eq!(macos_qwen4_kv_head_bytes(16384, 256, true, None, None), 272);
    assert_eq!(macos_qwen4_kv_head_bytes(16384, 128, false, None, None), 272);
    // Legacy QWEN4_KV_Q8 honored when QWEN4_KV_FMT is unset or unrecognized.
    assert_eq!(macos_qwen4_kv_head_bytes(16384, 256, false, Some(""), Some("1")), 272);
    assert_eq!(macos_qwen4_kv_head_bytes(16384, 256, false, Some("bogus"), Some("0")), 512);

    // End-to-end report_gguf_tp_backend check with QWEN4_EXACT_VERIFY=1 past 8K ctx.
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("synth-qwen4.gguf");
    write_synth_qwen4_gguf(&path, 256);
    let g = Gguf::open(&path).unwrap();
    const GIB: f64 = 1_073_741_824.0;
    let saved = [
        ("QWEN4_KV_FMT", std::env::var_os("QWEN4_KV_FMT")),
        ("QWEN4_KV_Q8", std::env::var_os("QWEN4_KV_Q8")),
        ("QWEN4_EXACT_VERIFY", std::env::var_os("QWEN4_EXACT_VERIFY")),
    ];
    unsafe {
        std::env::remove_var("QWEN4_KV_FMT");
        std::env::remove_var("QWEN4_KV_Q8");
        std::env::set_var("QWEN4_EXACT_VERIFY", "1");
    }
    let b_exact = report_gguf_tp_backend(&g, 16384, 2, 1, 48.0, false).unwrap();
    unsafe {
        for (k, v) in saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
    let expected_q8 = metal_history_bytes(16384, 2, 1, 2, 68 * 4, 64) as f64 / GIB;
    assert!(
        (b_exact.kv_gib - expected_q8).abs() < 1e-9,
        "QWEN4_EXACT_VERIFY=1 past 8K ctx must budget Q8 ({expected_q8:.6} GiB), got {:.6} GiB",
        b_exact.kv_gib
    );
}

#[cfg(target_os = "macos")]
#[test]
fn qwen4_macos_exact_verify_apple8_and_env_override() {
    // Default on Apple8 (M2) is exact_verify=true; Apple9+ / unknown is false.
    assert!(macos_qwen4_exact_verify(None, Some(8)));
    assert!(!macos_qwen4_exact_verify(None, Some(9)));
    assert!(!macos_qwen4_exact_verify(None, Some(10)));
    assert!(!macos_qwen4_exact_verify(None, None));
    // Explicit 0/false overrides Apple8 off; explicit 1/true overrides Apple9+ on.
    assert!(!macos_qwen4_exact_verify(Some("0"), Some(8)));
    assert!(!macos_qwen4_exact_verify(Some("false"), Some(8)));
    assert!(macos_qwen4_exact_verify(Some("1"), Some(10)));
    assert!(macos_qwen4_exact_verify(Some("true"), Some(10)));
}

#[cfg(target_os = "macos")]
#[test]
fn qwen4_macos_slots_1_uses_nvfp4_and_single_live_cache() {
    let _guard = QWEN4_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("synth-qwen4-s1.gguf");
    write_synth_qwen4_gguf(&path, 256);
    let g = Gguf::open(&path).unwrap();
    const GIB: f64 = 1_073_741_824.0;
    let saved = [
        ("QWEN4_KV_FMT", std::env::var_os("QWEN4_KV_FMT")),
        ("QWEN4_KV_Q8", std::env::var_os("QWEN4_KV_Q8")),
        ("QWEN4_EXACT_VERIFY", std::env::var_os("QWEN4_EXACT_VERIFY")),
    ];
    unsafe {
        std::env::remove_var("QWEN4_KV_FMT");
        std::env::remove_var("QWEN4_KV_Q8");
        std::env::remove_var("QWEN4_EXACT_VERIFY");
    }
    let b1 = report_gguf_tp_backend_with_family(&g, 16384, 1, 1, 48.0, false, Some(10)).unwrap();
    let b1_apple8 = report_gguf_tp_backend_with_family(&g, 16384, 1, 1, 48.0, false, Some(8)).unwrap();
    unsafe { std::env::set_var("QWEN4_EXACT_VERIFY", "0"); }
    let b1_apple8_override = report_gguf_tp_backend_with_family(&g, 16384, 1, 1, 48.0, false, Some(8)).unwrap();
    unsafe {
        for (k, v) in saved {
            match v {
                Some(val) => std::env::set_var(k, val),
                None => std::env::remove_var(k),
            }
        }
    }
    // slots == 1 on macOS Metal allocates 1 live cache + 4096-row index ring (0 extra history banks),
    // and auto-selects NVFP4 (36 * 4 bytes/head) at ctx > 8192 && head_dim == 256 && !exact_verify.
    let expected_nvfp4 = metal_history_bytes(16384, 0, 1, 2, 36 * 4, 64) as f64 / GIB;
    let expected_q8 = metal_history_bytes(16384, 0, 1, 2, 68 * 4, 64) as f64 / GIB;
    assert!(
        (b1.kv_gib - expected_nvfp4).abs() < 1e-9,
        "slots=1 macOS past 8K ctx must budget NVFP4 live cache ({expected_nvfp4:.6} GiB), got {:.6} GiB",
        b1.kv_gib
    );
    assert!(
        (b1_apple8.kv_gib - expected_q8).abs() < 1e-9,
        "Apple8 slots=1 past 8K ctx defaults exact_verify=true -> Q8 ({expected_q8:.6} GiB), got {:.6} GiB",
        b1_apple8.kv_gib
    );
    assert!(
        (b1_apple8_override.kv_gib - expected_nvfp4).abs() < 1e-9,
        "QWEN4_EXACT_VERIFY=0 must override Apple8 to NVFP4 ({expected_nvfp4:.6} GiB), got {:.6} GiB",
        b1_apple8_override.kv_gib
    );
}

#[test]
fn qwen4_cuda_batched_slots_budget_counts_per_slot_indexer_arena() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("synth-qwen4-slots.gguf");
    write_synth_qwen4_gguf(&path, 256);
    let g = Gguf::open(&path).unwrap();
    let cfg = model::qwen4::Qwen4Config::from_gguf(&g).unwrap();
    const GIB: f64 = 1_073_741_824.0;
    let one = report_gguf_tp_backend(&g, 32_768, 1, 1, 128.0, true).unwrap();
    let eight = report_gguf_tp_backend(&g, 32_768, 8, 1, 128.0, true).unwrap();
    let ctx_aligned = 32_768u64;
    // Each extra CUDA batched slot: its KV rows plus its indexer pool (`ctx/4` blocks) and raw ring;
    // its GDN state is one FP16 bank (plus conv and PLE history) beside the single-slot FP32 ring.
    let n_qsa = cfg.n_qsa_layers() as f64;
    let idx_hd = cfg.idx_head_dim as f64;
    let ctx_aligned = ctx_aligned as f64;
    let kv_per_slot = n_qsa * ctx_aligned * 2.0 * cfg.head_count_kv as f64 * (cfg.head_dim as f64 * 2.0);
    let idx_per_slot = n_qsa * ctx_aligned / 4.0 * (idx_hd / 2.0) * 4.0 + n_qsa * 4096.0 * (idx_hd / 2.0) * 4.0;
    let got_extra = eight.kv_gib - one.kv_gib;
    // The batched arena holds all `8` slots beside the single-slot arena (not 7 extra).
    let want_extra = 8.0 * (kv_per_slot + idx_per_slot) / GIB;
    assert!((got_extra - want_extra).abs() < 1e-6, "extra KV+indexer per slot: got {got_extra:.6} want {want_extra:.6}");
    assert!(eight.total_gib > one.total_gib);
    // GB10-class parts keep FP16 KV at 32K (mirrors `default_qwen4_kv_q8`).
    assert!((eight.kv_gib - one.kv_gib) / 8.0 * GIB / (kv_per_slot + idx_per_slot) >= 128.0 / 256.0);
    // Per-slot GDN state: live FP16 bank + conv + PLE history, plus the per-slot prefix snapshot copy (+ idx_raw tail).
    let n_gdn = cfg.n_gdn_layers() as f64;
    let live_per_slot = n_gdn * cfg.d_inner as f64 * cfg.d_state as f64 * 2.0 + n_gdn * cfg.conv_dim() as f64 * 3.0 * 4.0 + cfg.hc_dim() as f64 * cfg.ple_conv_hist() as f64 * 4.0;
    let idx_tail_per_slot = n_qsa * 3.0 * (idx_hd / 2.0) * 4.0;
    let state_per_slot = 2.0 * live_per_slot + idx_tail_per_slot;
    let got_state = eight.state_gib - one.state_gib;
    assert!((got_state - 8.0 * state_per_slot / GIB).abs() < 1e-6, "extra state per slot: got {got_state:.6} want {}", 8.0 * state_per_slot / GIB);
}

#[cfg(feature = "cuda")]
#[test]
fn qwen4_cuda_batched_slots_budget_matches_the_engine_arena_formula() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("synth-qwen4-slots-cuda.gguf");
    write_synth_qwen4_gguf(&path, 256);
    let g = Gguf::open(&path).unwrap();
    let cfg = model::qwen4::Qwen4Config::from_gguf(&g).unwrap();
    const GIB: f64 = 1_073_741_824.0;
    let one = report_gguf_tp_backend(&g, 8192, 1, 1, 128.0, true).unwrap();
    let four = report_gguf_tp_backend(&g, 8192, 4, 1, 128.0, true).unwrap();
    let arena = cuda::qwen4_slots::batched_arena_bytes(
        cfg.n_qsa_layers() as usize,
        cfg.head_count_kv as usize,
        cfg.head_dim as usize,
        cfg.n_gdn_layers() as usize,
        cfg.dt_rank as usize,
        cfg.d_state as usize,
        cfg.conv_dim() as usize,
        cfg.hc_dim() as usize,
        cfg.idx_head_dim as usize,
        cfg.ple_conv_hist() as usize,
        8192,
        4,
        false,
        true,
    );
    let snaps = cuda::qwen4_slots::batch_prefix_snap_bytes(
        cfg.n_qsa_layers() as usize,
        cfg.n_gdn_layers() as usize,
        cfg.dt_rank as usize,
        cfg.d_state as usize,
        cfg.conv_dim() as usize,
        cfg.hc_dim() as usize,
        cfg.idx_head_dim as usize,
        cfg.ple_conv_hist() as usize,
        4,
        true,
    );
    // The batched arena's KV + indexer and its live + snapshot state are exactly what `info` adds per slot.
    let kv_idx = (arena.kv + arena.idx_raw + arena.idx_pool) as f64 / GIB;
    let state = (arena.gdn_state + arena.gdn_conv + arena.ple_hist + snaps) as f64 / GIB;
    assert!((four.kv_gib - one.kv_gib - kv_idx).abs() < 1e-9, "KV+indexer: {} vs arena {kv_idx}", four.kv_gib - one.kv_gib);
    assert!((four.state_gib - one.state_gib - state).abs() < 1e-9, "state: {} vs arena {state}", four.state_gib - one.state_gib);
}
