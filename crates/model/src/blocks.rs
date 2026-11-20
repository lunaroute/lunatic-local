use crate::Config;
use anyhow::{bail, Result};
use gguf::Gguf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    Gdn,
    Attn,
    Mtp,
}

/// ne1 == 0 marks a 1-D tensor; WILDCARD accepts any dim value
/// (token_embd/output vocab is whatever the file says).
pub const WILDCARD: u64 = u64::MAX;

/// Expected (name, ne0, ne1) for one block, exactly as llama.cpp loads them.
fn expected_for_block(cfg: &Config, i: u32) -> Vec<(String, u64, u64)> {
    let e = cfg.n_embd as u64;
    let ff = cfg.n_ff as u64;
    let mut v: Vec<(String, u64, u64)> = vec![
        (format!("blk.{i}.attn_norm.weight"), e, 0),
        (format!("blk.{i}.post_attention_norm.weight"), e, 0),
        (format!("blk.{i}.ffn_gate.weight"), e, ff),
        (format!("blk.{i}.ffn_down.weight"), ff, e),
        (format!("blk.{i}.ffn_up.weight"), e, ff),
    ];
    match cfg.block_kind(i) {
        crate::BlockKind::Gdn => {
            let kd = cfg.key_dim() as u64;
            let vd = cfg.value_dim() as u64;
            let dt = cfg.dt_rank as u64;
            for (n, a, b) in [
                (format!("blk.{i}.attn_qkv.weight"), e, kd * 2 + vd),
                (format!("blk.{i}.attn_gate.weight"), e, vd),
                (format!("blk.{i}.ssm_conv1d.weight"), cfg.conv_kernel as u64, cfg.conv_dim() as u64),
                (format!("blk.{i}.ssm_dt.bias"), dt, 0),
                (format!("blk.{i}.ssm_a"), dt, 0),
                (format!("blk.{i}.ssm_alpha.weight"), e, dt),
                (format!("blk.{i}.ssm_beta.weight"), e, dt),
                (format!("blk.{i}.ssm_norm.weight"), cfg.d_state as u64, 0),
                (format!("blk.{i}.ssm_out.weight"), vd, e),
            ] {
                v.push((n, a, b));
            }
        }
        crate::BlockKind::Attn | crate::BlockKind::Mtp => {
            let hd = cfg.head_dim as u64;
            let h = cfg.head_count as u64;
            let kv = cfg.head_count_kv as u64;
            for (n, a, b) in [
                (format!("blk.{i}.attn_q.weight"), e, hd * 2 * h),
                (format!("blk.{i}.attn_k.weight"), e, hd * kv),
                (format!("blk.{i}.attn_v.weight"), e, hd * kv),
                (format!("blk.{i}.attn_q_norm.weight"), hd, 0),
                (format!("blk.{i}.attn_k_norm.weight"), hd, 0),
                (format!("blk.{i}.attn_output.weight"), hd * h, e),
            ] {
                v.push((n, a, b));
            }
            if cfg.block_kind(i) == crate::BlockKind::Mtp {
                for (n, a, b) in [
                    (format!("blk.{i}.nextn.eh_proj.weight"), 2 * e, e),
                    (format!("blk.{i}.nextn.enorm.weight"), e, 0),
                    (format!("blk.{i}.nextn.hnorm.weight"), e, 0),
                    (format!("blk.{i}.nextn.shared_head_norm.weight"), e, 0),
                ] {
                    v.push((n, a, b));
                }
            }
        }
    }
    v
}

fn expected_globals(cfg: &Config) -> Vec<(String, u64, u64)> {
    let e = cfg.n_embd as u64;
    vec![
        ("token_embd.weight".to_string(), e, WILDCARD),
        ("output_norm.weight".to_string(), e, 0),
        ("output.weight".to_string(), e, WILDCARD),
    ]
}

fn dims_of(t: &gguf::TensorInfo) -> (u64, u64) {
    match t.dims.len() {
        1 => (t.dims[0], 0),
        _ => (t.dims[0], t.dims[1]),
    }
}

#[derive(Debug, PartialEq)]
pub struct Inventory {
    pub tensors: u64,
    pub missing: usize,
    pub unexpected: usize,
    pub dim_mismatches: usize,
}

/// Every tensor in the GGUF must map to exactly one expected slot with
/// matching dims. Fails naming up to 5 offenders per category.
pub fn validate(g: &Gguf, cfg: &Config) -> Result<Inventory> {
    let mut expected: Vec<(String, u64, u64)> = expected_globals(cfg);
    for i in 0..cfg.block_count {
        expected.extend(expected_for_block(cfg, i));
    }

    let mut missing: Vec<&str> = Vec::new();
    let mut dim_mismatches: Vec<String> = Vec::new();
    for (name, ne0, ne1) in &expected {
        match g.tensors.iter().find(|t| &t.name == name) {
            None => missing.push(name),
            Some(t) => {
                let (a0, a1) = dims_of(t);
                if (a0 != *ne0 || (a1 != *ne1 && *ne1 != WILDCARD)) {
                    dim_mismatches.push(format!(
                        "{name}: expected [{ne0}, {ne1}], found [{a0}, {a1}]"
                    ));
                }
            }
        }
    }

    let mut unexpected: Vec<&str> = Vec::new();
    for t in &g.tensors {
        if !expected.iter().any(|(n, _, _)| *n == t.name) {
            unexpected.push(&t.name);
        }
    }

    let inv = Inventory {
        tensors: g.tensors.len() as u64,
        missing: missing.len(),
        unexpected: unexpected.len(),
        dim_mismatches: dim_mismatches.len(),
    };
    if missing.is_empty() && unexpected.is_empty() && dim_mismatches.is_empty() {
        return Ok(inv);
    }
    let mut msg = String::new();
    if !missing.is_empty() {
        msg.push_str(&format!("missing: {:?}; ", &missing[..missing.len().min(5)]));
    }
    if !unexpected.is_empty() {
        msg.push_str(&format!(
            "unexpected: {:?}; ",
            &unexpected[..unexpected.len().min(5)]
        ));
    }
    if !dim_mismatches.is_empty() {
        msg.push_str(&format!(
            "dim mismatches: {:?}",
            &dim_mismatches[..dim_mismatches.len().min(5)]
        ));
    }
    bail!("qwen35 tensor inventory mismatch: {msg}")
}
