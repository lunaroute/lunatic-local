//! Memory budget: what a given (ctx, slots) costs on this GPU.
//!
//! The GTT limit is soft — llama.cpp loads 32k here today — so this warns
//! rather than refuses. Refusing would reject configurations that work.

use anyhow::Result;
use gguf::Gguf;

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
                .unwrap_or(d)
        };
        let full_attn = g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("blk.") && t.name.ends_with("attn_q.weight"))
            .count() as u32;
        let ssm_layers = g
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("blk.") && t.name.ends_with("ssm_a"))
            .count() as u32;
        Ok(Hparams {
            full_attn,
            ssm_layers,
            kv_heads: k("attention.head_count_kv", 0),
            key_len: k("attention.key_length", 0),
            value_len: k("attention.value_length", 0),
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
        limit_gib: LIMIT_GIB,
        warn: total_gib > LIMIT_GIB * MARGIN,
    }
}
