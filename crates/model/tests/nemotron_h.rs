#![cfg(feature = "vulkan")]

//! Comprehensive GPU-vs-CPU parity, MTP speculative equivalence, LatentMoE, and
//! `eval_logits_batch` invariant tests for Nemotron 3 / 3.5 Hybrid (`nemotron_h`, `nemotron_h_moe`).

mod common;
use anyhow::Result;
use gguf::Gguf;
use half::{bf16, f16};
use model::nemotron_h::{NemotronHConfig, NemotronHCpu};
use model::nemotron_h_gpu::NemotronHGpu;
use quant::Canonical;
use sidecar::Sidecar;
use std::path::Path;
use vk::Gpu;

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
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) {
    put_str(v, k);
    put_u32(v, 6);
    v.extend_from_slice(&val.to_le_bytes());
}
fn put_kv_bool(v: &mut Vec<u8>, k: &str, val: bool) {
    put_str(v, k);
    put_u32(v, 7);
    v.push(u8::from(val));
}
fn put_kv_str_array(v: &mut Vec<u8>, k: &str, vals: &[&str]) {
    put_str(v, k);
    put_u32(v, 9);
    put_u32(v, 8);
    put_u64(v, vals.len() as u64);
    for s in vals {
        put_str(v, s);
    }
}

fn ggml_type_id(c: Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32)
        .find(|&id| gguf::GgufType::from_u32(id) == Some(want))
        .expect("ggml type id")
}

fn synth_f32_vec(n: usize, seed: u64, scale: f32, offset: f32) -> Vec<f32> {
    let mut s = ((seed << 1) | 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / (1u64 << 24) as f32;
        out.push((u * 2.0 - 1.0) * scale + offset);
    }
    out
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn synth_canon_bytes(c: Canonical, n_elems: usize, seed: u64) -> Vec<u8> {
    let be = c.block_elems() as usize;
    let bb = c.block_bytes() as usize;
    assert_eq!(n_elems % be, 0, "n_elems {n_elems} not divisible by block_elems {be} for {c:?}");
    let n_blks = n_elems / be;
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03) | 1;
    let mut out = vec![0u8; n_blks * bb];
    for b in out.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = (s >> 24) as u8;
    }
    let scale_for = |base: f32, bi: usize| -> [u8; 2] {
        let v = base * (0.7 + ((bi % 5) as f32) * 0.15);
        f16::from_f32(v).to_bits().to_le_bytes()
    };
    for (bi, blk) in out.chunks_exact_mut(bb).enumerate() {
        match c {
            Canonical::Q8 | Canonical::Iq4Nl => blk[0..2].copy_from_slice(&scale_for(0.0008, bi)),
            Canonical::Q4_0 => blk[0..2].copy_from_slice(&scale_for(0.015, bi)),
            Canonical::Q4_1 => {
                blk[0..2].copy_from_slice(&scale_for(0.012, bi));
                blk[2..4].copy_from_slice(&scale_for(-0.08, bi));
            }
            Canonical::Q5_0 => blk[0..2].copy_from_slice(&scale_for(0.010, bi)),
            Canonical::Q5_1 => {
                blk[0..2].copy_from_slice(&scale_for(0.010, bi));
                blk[2..4].copy_from_slice(&scale_for(-0.06, bi));
            }
            Canonical::Nvfp4 => {
                for byte in &mut blk[0..4] {
                    *byte = ((*byte) & 0x3F) | 0x20;
                    if *byte == 0 || *byte == 0x7F {
                        *byte = 0x38;
                    }
                }
            }
            Canonical::Bf16 => {
                for ch in blk.chunks_exact_mut(2) {
                    let bits = u16::from_le_bytes([ch[0], ch[1]]);
                    let v = ((bits % 200) as f32 - 100.0) * 0.001;
                    ch.copy_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            Canonical::F16 => {
                for ch in blk.chunks_exact_mut(2) {
                    let bits = u16::from_le_bytes([ch[0], ch[1]]);
                    let v = ((bits % 200) as f32 - 100.0) * 0.001;
                    ch.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            Canonical::F32 => {
                for ch in blk.chunks_exact_mut(4) {
                    let bits = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let v = ((bits % 200) as f32 - 100.0) * 0.001;
                    ch.copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => {}
        }
    }
    out
}

enum KvVal<'a> {
    Str(&'a str),
    U32(u32),
    F32(f32),
    Bool(bool),
    StrArr(&'a [&'a str]),
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    canon: Canonical,
    data: Vec<u8>,
}

fn write_gguf(path: &Path, kvs: &[(&str, KvVal<'_>)], tensors: &[TensorDef]) -> Result<()> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, tensors.len() as u64);
    put_u64(&mut hdr, kvs.len() as u64);
    for (k, v) in kvs {
        match v {
            KvVal::Str(s) => put_kv_str(&mut hdr, k, s),
            KvVal::U32(u) => put_kv_u32(&mut hdr, k, *u),
            KvVal::F32(f) => put_kv_f32(&mut hdr, k, *f),
            KvVal::Bool(b) => put_kv_bool(&mut hdr, k, *b),
            KvVal::StrArr(arr) => put_kv_str_array(&mut hdr, k, arr),
        }
    }
    let mut off = 0u64;
    for t in tensors {
        put_str(&mut hdr, &t.name);
        put_u32(&mut hdr, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut hdr, d);
        }
        put_u32(&mut hdr, ggml_type_id(t.canon));
        put_u64(&mut hdr, off);
        off += t.data.len() as u64;
    }
    let pad = (32 - (hdr.len() % 32)) % 32;
    hdr.resize(hdr.len() + pad, 0);
    let mut file_bytes = hdr;
    for t in tensors {
        file_bytes.extend_from_slice(&t.data);
    }
    std::fs::write(path, file_bytes)?;
    Ok(())
}

fn hardware_gpu() -> Option<Gpu> {
    let gpu = Gpu::new().ok()?;
    if gpu.subgroup.2 < 32 {
        return None;
    }
    Some(gpu)
}

fn cos_and_mad(a: &[f32], b: &[f32]) -> (f64, f32) {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb, mut mad) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite logit x={x} y={y}");
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        mad = mad.max((x - y).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (cos, mad)
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn push_weight(
    tensors: &mut Vec<TensorDef>,
    name: impl Into<String>,
    dims: Vec<u64>,
    canon: Canonical,
    seed: u64,
) {
    let name = name.into();
    let ne: usize = dims.iter().product::<u64>() as usize;
    let data = synth_canon_bytes(canon, ne, seed);
    let is_nv = canon == Canonical::Nvfp4;
    let ws_name = name
        .strip_suffix(".weight")
        .map(|p| format!("{p}.scale"))
        .unwrap_or_else(|| format!("{name}.scale"));
    tensors.push(TensorDef { name, dims: dims.clone(), canon, data });
    if is_nv {
        let sc = if dims.len() == 3 {
            vec![0.025f32; dims[2] as usize]
        } else {
            vec![0.025f32]
        };
        let ws_dims = if dims.len() == 3 { vec![dims[2]] } else { vec![1] };
        tensors.push(TensorDef {
            name: ws_name,
            dims: ws_dims,
            canon: Canonical::F32,
            data: f32_bytes(&sc),
        });
    }
}

fn add_mamba_layer(tensors: &mut Vec<TensorDef>, il: u32, e: u64, d_inner: u64, d_xbc: u64, d_in: u64, n_head_ssm: u64, q: Canonical, s: u64) {
    tensors.push(TensorDef {
        name: format!("blk.{il}.attn_norm.weight"),
        dims: vec![e],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(e as usize, s + 1, 0.15, 1.0)),
    });
    push_weight(tensors, format!("blk.{il}.ssm_in.weight"), vec![e, d_in], q, s + 2);
    tensors.push(TensorDef {
        name: format!("blk.{il}.ssm_conv1d.weight"),
        dims: vec![4, d_xbc],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(4 * d_xbc as usize, s + 3, 0.25, 0.0)),
    });
    tensors.push(TensorDef {
        name: format!("blk.{il}.ssm_conv1d.bias"),
        dims: vec![d_xbc],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(d_xbc as usize, s + 4, 0.1, 0.0)),
    });
    tensors.push(TensorDef {
        name: format!("blk.{il}.ssm_dt.bias"),
        dims: vec![n_head_ssm],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(n_head_ssm as usize, s + 5, 0.5, -0.5)),
    });
    // CRITICAL Mamba-2 GGUF convention: `ssm_a` is negative decay slope!
    tensors.push(TensorDef {
        name: format!("blk.{il}.ssm_a"),
        dims: vec![n_head_ssm],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(n_head_ssm as usize, s + 6, 0.8, -1.5)),
    });
    tensors.push(TensorDef {
        name: format!("blk.{il}.ssm_d"),
        dims: vec![n_head_ssm],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(n_head_ssm as usize, s + 7, 0.3, 0.5)),
    });
    tensors.push(TensorDef {
        name: format!("blk.{il}.ssm_norm.weight"),
        dims: vec![d_inner],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(d_inner as usize, s + 8, 0.2, 1.0)),
    });
    push_weight(tensors, format!("blk.{il}.ssm_out.weight"), vec![d_inner, e], q, s + 9);
}

fn add_attn_layer(tensors: &mut Vec<TensorDef>, il: u32, e: u64, qd: u64, kvd: u64, q: Canonical, s: u64) {
    tensors.push(TensorDef {
        name: format!("blk.{il}.attn_norm.weight"),
        dims: vec![e],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(e as usize, s + 1, 0.15, 1.0)),
    });
    push_weight(tensors, format!("blk.{il}.attn_q.weight"), vec![e, qd], q, s + 2);
    push_weight(tensors, format!("blk.{il}.attn_k.weight"), vec![e, kvd], q, s + 3);
    push_weight(tensors, format!("blk.{il}.attn_v.weight"), vec![e, kvd], q, s + 4);
    push_weight(tensors, format!("blk.{il}.attn_output.weight"), vec![qd, e], q, s + 5);
}

fn add_dense_mlp_layer(tensors: &mut Vec<TensorDef>, il: u32, e: u64, n_ff: u64, q: Canonical, s: u64) {
    tensors.push(TensorDef {
        name: format!("blk.{il}.attn_norm.weight"),
        dims: vec![e],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(e as usize, s + 1, 0.15, 1.0)),
    });
    push_weight(tensors, format!("blk.{il}.ffn_up.weight"), vec![e, n_ff], q, s + 2);
    push_weight(tensors, format!("blk.{il}.ffn_down.weight"), vec![n_ff, e], q, s + 3);
}

fn add_moe_tensors(
    tensors: &mut Vec<TensorDef>,
    il: u32,
    norm_name: &str,
    e: u64,
    moe_inp: u64,
    n_ff_exp: u64,
    n_ff_sh: u64,
    n_exp: u64,
    q: Canonical,
    s: u64,
) {
    tensors.push(TensorDef {
        name: format!("blk.{il}.{norm_name}"),
        dims: vec![e],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(e as usize, s + 1, 0.15, 1.0)),
    });
    tensors.push(TensorDef {
        name: format!("blk.{il}.ffn_gate_inp.weight"),
        dims: vec![e, n_exp],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec((e * n_exp) as usize, s + 2, 0.25, 0.0)),
    });
    tensors.push(TensorDef {
        name: format!("blk.{il}.exp_probs_b.bias"),
        dims: vec![n_exp],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(n_exp as usize, s + 3, 0.2, 0.0)),
    });
    if moe_inp != e {
        push_weight(tensors, format!("blk.{il}.ffn_latent_down.weight"), vec![e, moe_inp], q, s + 4);
        push_weight(tensors, format!("blk.{il}.ffn_latent_up.weight"), vec![moe_inp, e], q, s + 5);
    }
    push_weight(tensors, format!("blk.{il}.ffn_up_exps.weight"), vec![moe_inp, n_ff_exp, n_exp], q, s + 6);
    push_weight(tensors, format!("blk.{il}.ffn_down_exps.weight"), vec![n_ff_exp, moe_inp, n_exp], q, s + 7);
    push_weight(tensors, format!("blk.{il}.ffn_up_shexp.weight"), vec![e, n_ff_sh], q, s + 8);
    push_weight(tensors, format!("blk.{il}.ffn_down_shexp.weight"), vec![n_ff_sh, e], q, s + 9);
}

fn build_dense_gguf(path: &Path, q: Canonical) -> Result<()> {
    let e = 320u64;
    let vocab = 256u64;
    let n_ff = 640u64;
    let n_head = 4u64;
    let n_kv = 2u64;
    let hd = 64u64;
    let d_inner = 256u64;
    let n_head_ssm = 32u64;
    let hd_ssm = 8u64;
    let d_state = 64u64;
    let n_grp = 2u64;
    let d_xbc = d_inner + 2 * n_grp * d_state; // 512
    let d_in = d_inner + d_xbc + n_head_ssm; // 800

    let mut tensors = Vec::new();
    push_weight(&mut tensors, "token_embd.weight", vec![e, vocab], Canonical::F32, 100);
    // Note: keep token_embd F32 so `embed_token` is clean and scale norms to ~1.0!
    tensors.last_mut().unwrap().data = f32_bytes(&synth_f32_vec((e * vocab) as usize, 101, 0.5, 0.0));
    add_mamba_layer(&mut tensors, 0, e, d_inner, d_xbc, d_in, n_head_ssm, q, 200);
    add_attn_layer(&mut tensors, 1, e, n_head * hd, n_kv * hd, q, 300);
    add_dense_mlp_layer(&mut tensors, 2, e, n_ff, q, 400);
    tensors.push(TensorDef {
        name: "output_norm.weight".into(),
        dims: vec![e],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(e as usize, 500, 0.15, 1.0)),
    });
    push_weight(&mut tensors, "output.weight", vec![e, vocab], q, 600);

    let pattern = ["mamba", "attention", "mlp"];
    let kvs = vec![
        ("general.architecture", KvVal::Str("nemotron_h")),
        ("nemotron_h.block_count", KvVal::U32(3)),
        ("nemotron_h.embedding_length", KvVal::U32(e as u32)),
        ("nemotron_h.vocab_size", KvVal::U32(vocab as u32)),
        ("nemotron_h.context_length", KvVal::U32(1024)),
        ("nemotron_h.attention.head_count", KvVal::U32(n_head as u32)),
        ("nemotron_h.attention.head_count_kv", KvVal::U32(n_kv as u32)),
        ("nemotron_h.attention.key_length", KvVal::U32(hd as u32)),
        ("nemotron_h.attention.layer_norm_rms_epsilon", KvVal::F32(1e-5)),
        ("nemotron_h.feed_forward_length", KvVal::U32(n_ff as u32)),
        ("nemotron_h.ssm.inner_size", KvVal::U32(d_inner as u32)),
        ("nemotron_h.ssm.state_size", KvVal::U32(d_state as u32)),
        ("nemotron_h.ssm.group_count", KvVal::U32(n_grp as u32)),
        ("nemotron_h.ssm.time_step_rank", KvVal::U32(n_head_ssm as u32)),
        ("nemotron_h.ssm.head_dim", KvVal::U32(hd_ssm as u32)),
        ("nemotron_h.ssm.conv_kernel", KvVal::U32(4)),
        ("nemotron_h.hybrid.layer_type", KvVal::StrArr(&pattern)),
    ];
    write_gguf(path, &kvs, &tensors)
}

fn build_moe_gguf(path: &Path, q: Canonical, moe_inp: u64, with_mtp: bool) -> Result<()> {
    let e = 320u64;
    let vocab = 256u64;
    let n_ff_exp = 192u64;
    let n_ff_sh = 320u64;
    let n_exp = 8u64;
    let k_exp = 2u64;
    let n_head = 4u64;
    let n_kv = 2u64;
    let hd = 64u64;
    let d_inner = 256u64;
    let n_head_ssm = 32u64;
    let hd_ssm = 8u64;
    let d_state = 64u64;
    let n_grp = 2u64;
    let d_xbc = d_inner + 2 * n_grp * d_state;
    let d_in = d_inner + d_xbc + n_head_ssm;

    let mut tensors = Vec::new();
    tensors.push(TensorDef {
        name: "token_embd.weight".into(),
        dims: vec![e, vocab],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec((e * vocab) as usize, 1001, 0.5, 0.0)),
    });
    add_mamba_layer(&mut tensors, 0, e, d_inner, d_xbc, d_in, n_head_ssm, q, 2000);
    add_moe_tensors(&mut tensors, 1, "attn_norm.weight", e, moe_inp, n_ff_exp, n_ff_sh, n_exp, q, 3000);
    add_attn_layer(&mut tensors, 2, e, n_head * hd, n_kv * hd, q, 4000);
    add_moe_tensors(&mut tensors, 3, "attn_norm.weight", e, moe_inp, n_ff_exp, n_ff_sh, n_exp, q, 5000);
    if with_mtp {
        let il = 4u32;
        tensors.push(TensorDef {
            name: format!("blk.{il}.nextn.enorm.weight"),
            dims: vec![e],
            canon: Canonical::F32,
            data: f32_bytes(&synth_f32_vec(e as usize, 6001, 0.15, 1.0)),
        });
        tensors.push(TensorDef {
            name: format!("blk.{il}.nextn.hnorm.weight"),
            dims: vec![e],
            canon: Canonical::F32,
            data: f32_bytes(&synth_f32_vec(e as usize, 6002, 0.15, 1.0)),
        });
        push_weight(&mut tensors, format!("blk.{il}.nextn.eh_proj.weight"), vec![2 * e, e], q, 6003);
        add_attn_layer(&mut tensors, il, e, n_head * hd, n_kv * hd, q, 6100);
        add_moe_tensors(&mut tensors, il, "post_attention_norm.weight", e, moe_inp, n_ff_exp, n_ff_sh, n_exp, q, 6200);
        tensors.push(TensorDef {
            name: format!("blk.{il}.nextn.shared_head_norm.weight"),
            dims: vec![e],
            canon: Canonical::F32,
            data: f32_bytes(&synth_f32_vec(e as usize, 6300, 0.15, 1.0)),
        });
    }
    tensors.push(TensorDef {
        name: "output_norm.weight".into(),
        dims: vec![e],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(e as usize, 7000, 0.15, 1.0)),
    });
    push_weight(&mut tensors, "output.weight", vec![e, vocab], q, 8000);

    let block_count = if with_mtp { 5u32 } else { 4u32 };
    let pattern_4 = ["mamba", "moe", "attention", "moe"];
    let pattern_5 = ["mamba", "moe", "attention", "moe", "nextn"];
    let pat: &[&str] = if with_mtp { &pattern_5 } else { &pattern_4 };
    let kvs = vec![
        ("general.architecture", KvVal::Str("nemotron_h_moe")),
        ("nemotron_h_moe.block_count", KvVal::U32(block_count)),
        ("nemotron_h_moe.embedding_length", KvVal::U32(e as u32)),
        ("nemotron_h_moe.vocab_size", KvVal::U32(vocab as u32)),
        ("nemotron_h_moe.context_length", KvVal::U32(1024)),
        ("nemotron_h_moe.attention.head_count", KvVal::U32(n_head as u32)),
        ("nemotron_h_moe.attention.head_count_kv", KvVal::U32(n_kv as u32)),
        ("nemotron_h_moe.attention.key_length", KvVal::U32(hd as u32)),
        ("nemotron_h_moe.attention.layer_norm_rms_epsilon", KvVal::F32(1e-5)),
        ("nemotron_h_moe.attention.layer_norm_epsilon", KvVal::F32(1e-5)),
        ("nemotron_h_moe.ssm.inner_size", KvVal::U32(d_inner as u32)),
        ("nemotron_h_moe.ssm.state_size", KvVal::U32(d_state as u32)),
        ("nemotron_h_moe.ssm.group_count", KvVal::U32(n_grp as u32)),
        ("nemotron_h_moe.ssm.time_step_rank", KvVal::U32(n_head_ssm as u32)),
        ("nemotron_h_moe.ssm.head_dim", KvVal::U32(hd_ssm as u32)),
        ("nemotron_h_moe.ssm.conv_kernel", KvVal::U32(4)),
        ("nemotron_h_moe.expert_count", KvVal::U32(n_exp as u32)),
        ("nemotron_h_moe.expert_used_count", KvVal::U32(k_exp as u32)),
        ("nemotron_h_moe.expert_feed_forward_length", KvVal::U32(n_ff_exp as u32)),
        ("nemotron_h_moe.expert_shared_feed_forward_length", KvVal::U32(n_ff_sh as u32)),
        ("nemotron_h_moe.expert_weights_norm", KvVal::Bool(true)),
        ("nemotron_h_moe.expert_weights_scale", KvVal::F32(2.5)),
        ("nemotron_h_moe.hybrid.layer_type", KvVal::StrArr(pat)),
    ];
    write_gguf(path, &kvs, &tensors)
}

#[test]
fn nemotron_h_isolate_layers() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let dir = std::env::temp_dir().join("lunatic_nemotron_h_iso_test");
    std::fs::create_dir_all(&dir)?;

    let e = 320u64;
    let vocab = 256u64;
    let n_ff = 640u64;
    let n_head = 4u64;
    let n_kv = 2u64;
    let hd = 64u64;
    let d_inner = 256u64;
    let n_head_ssm = 32u64;
    let hd_ssm = 8u64;
    let d_state = 64u64;
    let n_grp = 2u64;
    let d_xbc = d_inner + 2 * n_grp * d_state;
    let d_in = d_inner + d_xbc + n_head_ssm;
    let prompt = [3u32, 17, 42, 99, 7, 128];

    for kind in ["mlp", "attention", "mamba", "moe"] {
        let p = dir.join(format!("iso_{kind}.gguf"));
        let is_moe = kind == "moe";
        let mut tensors = Vec::new();
        tensors.push(TensorDef {
            name: "token_embd.weight".into(),
            dims: vec![e, vocab],
            canon: Canonical::F32,
            data: f32_bytes(&synth_f32_vec((e * vocab) as usize, 101, 0.5, 0.0)),
        });
        match kind {
            "mamba" => add_mamba_layer(&mut tensors, 0, e, d_inner, d_xbc, d_in, n_head_ssm, Canonical::F16, 200),
            "attention" => add_attn_layer(&mut tensors, 0, e, n_head * hd, n_kv * hd, Canonical::F16, 300),
            "mlp" => add_dense_mlp_layer(&mut tensors, 0, e, n_ff, Canonical::F16, 400),
            "moe" => add_moe_tensors(&mut tensors, 0, "attn_norm.weight", e, e, 192, 320, 8, Canonical::Q8, 500),
            _ => unreachable!(),
        }
        tensors.push(TensorDef {
            name: "output_norm.weight".into(),
            dims: vec![e],
            canon: Canonical::F32,
            data: f32_bytes(&synth_f32_vec(e as usize, 500, 0.15, 1.0)),
        });
        push_weight(&mut tensors, "output.weight", vec![e, vocab], if is_moe { Canonical::Q8 } else { Canonical::F16 }, 600);
        let pat = [kind];
        let arch = if is_moe { "nemotron_h_moe" } else { "nemotron_h" };
        let mut kvs = vec![
            ("general.architecture", KvVal::Str(arch)),
            (if is_moe { "nemotron_h_moe.block_count" } else { "nemotron_h.block_count" }, KvVal::U32(1)),
            (if is_moe { "nemotron_h_moe.embedding_length" } else { "nemotron_h.embedding_length" }, KvVal::U32(e as u32)),
            (if is_moe { "nemotron_h_moe.vocab_size" } else { "nemotron_h.vocab_size" }, KvVal::U32(vocab as u32)),
            (if is_moe { "nemotron_h_moe.context_length" } else { "nemotron_h.context_length" }, KvVal::U32(256)),
            (if is_moe { "nemotron_h_moe.attention.head_count" } else { "nemotron_h.attention.head_count" }, KvVal::U32(n_head as u32)),
            (if is_moe { "nemotron_h_moe.attention.head_count_kv" } else { "nemotron_h.attention.head_count_kv" }, KvVal::U32(n_kv as u32)),
            (if is_moe { "nemotron_h_moe.attention.key_length" } else { "nemotron_h.attention.key_length" }, KvVal::U32(hd as u32)),
            (if is_moe { "nemotron_h_moe.attention.layer_norm_rms_epsilon" } else { "nemotron_h.attention.layer_norm_rms_epsilon" }, KvVal::F32(1e-5)),
            (if is_moe { "nemotron_h_moe.feed_forward_length" } else { "nemotron_h.feed_forward_length" }, KvVal::U32(n_ff as u32)),
            (if is_moe { "nemotron_h_moe.ssm.inner_size" } else { "nemotron_h.ssm.inner_size" }, KvVal::U32(d_inner as u32)),
            (if is_moe { "nemotron_h_moe.ssm.state_size" } else { "nemotron_h.ssm.state_size" }, KvVal::U32(d_state as u32)),
            (if is_moe { "nemotron_h_moe.ssm.group_count" } else { "nemotron_h.ssm.group_count" }, KvVal::U32(n_grp as u32)),
            (if is_moe { "nemotron_h_moe.ssm.time_step_rank" } else { "nemotron_h.ssm.time_step_rank" }, KvVal::U32(n_head_ssm as u32)),
            (if is_moe { "nemotron_h_moe.ssm.head_dim" } else { "nemotron_h.ssm.head_dim" }, KvVal::U32(hd_ssm as u32)),
            (if is_moe { "nemotron_h_moe.ssm.conv_kernel" } else { "nemotron_h.ssm.conv_kernel" }, KvVal::U32(4)),
            (if is_moe { "nemotron_h_moe.hybrid.layer_type" } else { "nemotron_h.hybrid.layer_type" }, KvVal::StrArr(&pat)),
        ];
        if is_moe {
            kvs.push(("nemotron_h_moe.expert_count", KvVal::U32(8)));
            kvs.push(("nemotron_h_moe.expert_used_count", KvVal::U32(2)));
            kvs.push(("nemotron_h_moe.expert_feed_forward_length", KvVal::U32(192)));
            kvs.push(("nemotron_h_moe.expert_shared_feed_forward_length", KvVal::U32(320)));
            kvs.push(("nemotron_h_moe.expert_weights_norm", KvVal::Bool(true)));
            kvs.push(("nemotron_h_moe.expert_weights_scale", KvVal::F32(2.5)));
        }
        write_gguf(&p, &kvs, &tensors)?;
        let g = Gguf::open(&p)?;
        let sp = p.with_extension("qsc");
        sidecar::build(&g, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let cfg = NemotronHConfig::from_gguf(&g)?;
        let cpu = NemotronHCpu::new(cfg.clone());
        let (cpu_logits, _, _) = cpu.eval_sequence(&g, None, &prompt, None)?;
        let mut rt = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
        let pf_logits = rt.prefill_range(&gpu, &prompt, 0, true)?.unwrap();
        rt.reset_state(&gpu)?;
        let mut st_logits = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            st_logits = rt.step(&gpu, t, i as u32)?.1;
        }
        let (cp, mp) = cos_and_mad(&cpu_logits, &pf_logits);
        let (cs, ms) = cos_and_mad(&cpu_logits, &st_logits);
        println!("ISO [{kind} n=6]: pf_vs_cpu cos={cp:.6} mad={mp:.6} | step_vs_cpu cos={cs:.6} mad={ms:.6}");
        assert!(cp >= 0.999 && cs >= 0.999, "ISO [{kind}] parity failed: pf={cp} step={cs}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_h_dense_multi_quant_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let dir = std::env::temp_dir().join("lunatic_nemotron_h_dense_test");
    std::fs::create_dir_all(&dir)?;

    let prompt = [3u32, 17, 42, 99, 7, 128];
    for q in [
        Canonical::F16,
        Canonical::Bf16,
        Canonical::Q8,
        Canonical::Q4_0,
        Canonical::Q5_0,
        Canonical::Nvfp4,
    ] {
        let p = dir.join(format!("dense_{q:?}.gguf"));
        build_dense_gguf(&p, q)?;
        let g = Gguf::open(&p)?;
        let sp = p.with_extension("qsc");
        sidecar::build(&g, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let cfg = NemotronHConfig::from_gguf(&g)?;

        let cpu = NemotronHCpu::new(cfg.clone());
        let (cpu_logits, _, _) = cpu.eval_sequence(&g, None, &prompt, None)?;

        let mut rt = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
        let pf_logits = rt.prefill_range(&gpu, &prompt, 0, true)?.unwrap();
        rt.reset_state(&gpu)?;
        let reset_logits = rt.prefill_range(&gpu, &prompt, 0, true)?.unwrap();
        assert!(pf_logits == reset_logits, "dense {q:?}: fresh Mamba state differs from reset");
        let (cos_pf, mad_pf) = cos_and_mad(&cpu_logits, &pf_logits);
        println!("dense {q:?} prefill vs cpu: cos={cos_pf:.6} mad={mad_pf:.6}");

        rt.reset_state(&gpu)?;
        let mut step_logits = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            step_logits = rt.step(&gpu, tok, i as u32)?.1;
        }
        let (cos_cpu_st, mad_cpu_st) = cos_and_mad(&cpu_logits, &step_logits);
        let (cos_st, mad_st) = cos_and_mad(&pf_logits, &step_logits);
        println!("dense {q:?} step vs cpu: cos={cos_cpu_st:.6} mad={mad_cpu_st:.6} max_abs={:.3} | step vs prefill: cos={cos_st:.6} mad={mad_st:.6}", cpu_logits.iter().fold(0.0f32, |a, &b| a.max(b.abs())));
        assert!(cos_pf >= 0.999, "dense {q:?} prefill cos={cos_pf}");
        assert!(mad_pf < 0.05, "dense {q:?} prefill mad={mad_pf}");
        assert!(cos_st >= 0.999, "dense {q:?} step cos={cos_st}");
        assert!(mad_st < 0.15, "dense {q:?} step mad={mad_st}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_h_moe_and_mtp_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let dir = std::env::temp_dir().join("lunatic_nemotron_h_moe_test");
    std::fs::create_dir_all(&dir)?;

    let prompt = [5u32, 11, 64, 210, 33];
    for q in [
        Canonical::F16,
        Canonical::Bf16,
        Canonical::Q8,
        Canonical::Q4_0,
        Canonical::Q5_0,
        Canonical::Iq4Nl,
    ] {
        let p = dir.join(format!("moe_{q:?}.gguf"));
        build_moe_gguf(&p, q, 320, true)?;
        let g = Gguf::open(&p)?;
        let sp = p.with_extension("qsc");
        sidecar::build(&g, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let cfg = NemotronHConfig::from_gguf(&g)?;
        assert!(cfg.has_inline_mtp);
        if q == Canonical::Q8 {
            common::assert_kv_estimate("nemotron_h", &g, &gpu, |ctx| {
                NemotronHGpu::new(&g, &cfg, &sc, &gpu, ctx, None).unwrap();
            });
        }

        let next_tok = 77u32;
        let mut mtp_toks = prompt[1..].to_vec();
        mtp_toks.push(next_tok);

        let cpu = NemotronHCpu::new(cfg.clone());
        let (cpu_trunk, _, cpu_mtp_opt) = cpu.eval_sequence(&g, None, &prompt, Some(&mtp_toks))?;
        let cpu_mtp = cpu_mtp_opt.unwrap();

        let mut rt = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
        let pf_trunk = rt.prefill_range(&gpu, &prompt, 0, true)?.unwrap();
        let (cos_tr, mad_tr) = cos_and_mad(&cpu_trunk, &pf_trunk);
        println!("moe {q:?} trunk prefill vs cpu: cos={cos_tr:.6} mad={mad_tr:.6}");
        assert!(cos_tr >= 0.999, "moe {q:?} trunk cos={cos_tr}");
        assert!(mad_tr < 0.05, "moe {q:?} trunk mad={mad_tr}");

        let gpu_mtp = rt.eval_mtp_after_prompt(&gpu, &prompt, next_tok)?;
        let (cos_mtp, mad_mtp) = cos_and_mad(&cpu_mtp, &gpu_mtp);
        println!("moe {q:?} mtp vs cpu: cos={cos_mtp:.6} mad={mad_mtp:.6} max_abs={:.3}", cpu_mtp.iter().fold(0.0f32, |a, &b| a.max(b.abs())));
        assert!(cos_mtp >= 0.999, "moe {q:?} mtp cos={cos_mtp}");
        assert!(mad_mtp < 0.15, "moe {q:?} mtp mad={mad_mtp}");
        assert_eq!(argmax(&cpu_mtp), argmax(&gpu_mtp), "moe {q:?} mtp argmax mismatch");

        if matches!(q, Canonical::Q8 | Canonical::Iq4Nl) {
            let (toks_nomtp, acc0, dr0) = rt.generate_greedy(&gpu, &prompt, 12, false)?;
            let (toks_mtp, acc1, dr1) = rt.generate_greedy(&gpu, &prompt, 12, true)?;
            println!(
                "moe {q:?} greedy: no_mtp={toks_nomtp:?} ({acc0}/{dr0}), with_mtp={toks_mtp:?} ({acc1}/{dr1})"
            );
            assert_eq!(toks_nomtp, toks_mtp, "MTP greedy tokens diverged from trunk greedy!");
            assert!(dr1 > 0, "expected MTP to propose drafts");
        }
        if q == Canonical::Iq4Nl {
            // Exercise all SG1 TROWS buckets (<=8, 9..16, 17..24, 25..32) across 8 experts (top-2),
            // plus segmented `eval_logits_batch` sequential parity & reverse-order invariance (`BAT`).
            for n_tok in [19usize, 53usize, 105usize] {
                let long_p: Vec<u32> = (0..n_tok).map(|i| ((i * 37 + 13) % 256) as u32).collect();
                let (cpu_lg, _, _) = cpu.eval_sequence(&g, None, &long_p, None)?;
                rt.reset_state(&gpu)?;
                let gpu_lg = rt.prefill_range(&gpu, &long_p, 0, true)?.unwrap();
                let (c, m) = cos_and_mad(&cpu_lg, &gpu_lg);
                println!("moe Iq4Nl long prefill N={n_tok}: cos={c:.6} mad={m:.6}");
                assert!(c >= 0.999 && m < 0.05, "moe Iq4Nl N={n_tok} cos={c} mad={m}");
            }
            let pref = [5u32, 11, 64, 210];
            let s0 = [3u32, 9, 17, 25, 41];
            let s1 = [88u32, 102, 14];
            let s2 = [7u32, 77, 155, 200, 12, 99];
            let (fwd, _) = rt.eval_logits_batch(&gpu, &pref, &[&s0, &s1, &s2])?;
            let (rev, _) = rt.eval_logits_batch(&gpu, &pref, &[&s2, &s1, &s0])?;
            for i in 0..3 {
                let (_, diff) = cos_and_mad(&fwd[i], &rev[2 - i]);
                assert!(diff < 1e-5, "Iq4Nl eval_logits_batch order delta {diff} on seg {i}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_h_latent_moe_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let dir = std::env::temp_dir().join("lunatic_nemotron_h_latent_test");
    std::fs::create_dir_all(&dir)?;

    let p = dir.join("latent_moe_q8.gguf");
    build_moe_gguf(&p, Canonical::Q8, 128, false)?;
    let g = Gguf::open(&p)?;
    let sp = p.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let cfg = NemotronHConfig::from_gguf(&g)?;
    assert_eq!(cfg.moe_latent_size, 128);

    let prompt = [9u32, 23, 88, 141, 200];
    let cpu = NemotronHCpu::new(cfg.clone());
    let (cpu_logits, _, _) = cpu.eval_sequence(&g, None, &prompt, None)?;

    let mut rt = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
    let pf_logits = rt.prefill_range(&gpu, &prompt, 0, true)?.unwrap();
    let (cos_pf, mad_pf) = cos_and_mad(&cpu_logits, &pf_logits);
    println!("latent moe prefill vs cpu: cos={cos_pf:.6} mad={mad_pf:.6}");
    assert!(cos_pf >= 0.999 && mad_pf < 0.05);

    rt.reset_state(&gpu)?;
    let mut step_logits = Vec::new();
    for (i, &tok) in prompt.iter().enumerate() {
        step_logits = rt.step(&gpu, tok, i as u32)?.1;
    }
    let (cos_st, mad_st) = cos_and_mad(&pf_logits, &step_logits);
    println!("latent moe step vs prefill: cos={cos_st:.6} mad={mad_st:.6}");
    assert!(cos_st >= 0.999 && mad_st < 0.15);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_h_eval_logits_batch_all_5_invariants() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let dir = std::env::temp_dir().join("lunatic_nemotron_h_batch_test");
    std::fs::create_dir_all(&dir)?;

    let p_dense = dir.join("batch_dense.gguf");
    let p_moe = dir.join("batch_moe.gguf");
    build_dense_gguf(&p_dense, Canonical::Q8)?;
    build_moe_gguf(&p_moe, Canonical::Q8, 320, false)?;

    for (label, path) in [("dense", &p_dense), ("moe", &p_moe)] {
        let g = Gguf::open(path)?;
        let sp = path.with_extension("qsc");
        sidecar::build(&g, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let cfg = NemotronHConfig::from_gguf(&g)?;
        let mut rt = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 64, None)?;

        let prefix: Vec<u32> = (10..28).collect(); // len = 18 (>= 16 triggers long-lived prefix_slot!)
        let s0 = [101u32, 102, 103];
        let s1 = [110u32, 111, 112, 113];
        let s2 = [120u32, 121];
        let s3 = [130u32, 131, 132, 133, 134];
        let s4 = [140u32, 141, 142];
        let sufs: Vec<&[u32]> = vec![&s0, &s1, &s2, &s3, &s4];

        // 1. Sequential Parity (< 1e-2)
        let mut seq_ref = Vec::new();
        for suf in &sufs {
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            rt.reset_state(&gpu)?;
            let l = rt.prefill_range(&gpu, &full, 0, true)?.unwrap();
            seq_ref.push(l);
        }
        let (batch_out, tot_tok) = rt.eval_logits_batch(&gpu, &prefix, &sufs)?;
        assert_eq!(tot_tok, sufs.iter().map(|s| s.len()).sum::<usize>());
        for (qi, (r, b)) in seq_ref.iter().zip(&batch_out).enumerate() {
            let (cos, mad) = cos_and_mad(r, b);
            println!("[{label}] seq parity q={qi}: cos={cos:.6} mad={mad:.6}");
            assert!(cos >= 0.9999 && mad < 1e-2, "[{label}] seq mismatch q={qi}: cos={cos} mad={mad}");
        }

        // 2. Reverse Order Invariance (0.000000)
        let mut rev_sufs = sufs.clone();
        rev_sufs.reverse();
        let (rev_out, _) = rt.eval_logits_batch(&gpu, &prefix, &rev_sufs)?;
        for (qi, b) in batch_out.iter().enumerate() {
            let rb = &rev_out[rev_sufs.len() - 1 - qi];
            let max_diff = b.iter().zip(rb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            println!("[{label}] reverse order q={qi}: max_diff={max_diff:.7}");
            assert_eq!(max_diff, 0.0, "[{label}] BAT violated at q={qi}: max_diff={max_diff}");
        }

        // 3. Prefix State Immutability + Repeat Calls
        let (batch_again, _) = rt.eval_logits_batch(&gpu, &prefix, &sufs)?;
        for (qi, (a, b)) in batch_out.iter().zip(&batch_again).enumerate() {
            let max_diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "[{label}] repeat call mutated prefix state q={qi}: {max_diff}");
        }

        // 4. Edge cases: Q=0, Q=1, empty prefix, empty suffix, ctx overflow fallback
        assert_eq!(rt.eval_logits_batch(&gpu, &prefix, &[])?.0.len(), 0);
        let (q1_out, _) = rt.eval_logits_batch(&gpu, &prefix, &[&s0])?;
        assert!(cos_and_mad(&seq_ref[0], &q1_out[0]).1 < 1e-2);
        let (emp_p, _) = rt.eval_logits_batch(&gpu, &[], &[&s0, &s1])?;
        assert_eq!(emp_p.len(), 2);
        let (emp_s, _) = rt.eval_logits_batch(&gpu, &prefix, &[&[], &s0])?;
        assert_eq!(emp_s.len(), 2);
        let long_s: Vec<u32> = (0..55).collect();
        let (ov_out, _) = rt.eval_logits_batch(&gpu, &prefix, &[&s0, &long_s])?;
        assert_eq!(ov_out.len(), 2);

        // 5. Chat Interleaving (generate_greedy between eval_logits_batch calls)
        let _ = rt.generate_greedy(&gpu, &[1, 2, 3, 4], 4, false)?;
        let (after_chat, _) = rt.eval_logits_batch(&gpu, &prefix, &sufs)?;
        for (qi, (a, b)) in batch_out.iter().zip(&after_chat).enumerate() {
            let max_diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-5, "[{label}] chat interleaving contaminated q={qi}: {max_diff}");
        }

        // 6. Prefix reporting: primed prefix is visible to CPU-only reuse and report queries.
        let follow: Vec<u32> = prefix.iter().copied().chain([200u32]).collect();
        assert_eq!(
            rt.reusable_prefix_len(&follow, false),
            prefix.len(),
            "[{label}] live primed prefix must be reported reusable"
        );
        assert_eq!(rt.reusable_prefix_len(&prefix, false), 0, "[{label}] a full prompt is not a strict prefix");
        rt.prime_prefix(&gpu, &prefix, true)?;
        assert_eq!(rt.last_prefix_report().restored_tokens, prefix.len(), "[{label}] exact primed report");
        assert!(rt.last_prefix_report().best_lcp_tokens >= prefix.len());
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_h_ssd_chunk_parity_and_bat() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let dir = std::env::temp_dir().join("lunatic_nemotron_h_ssd_chunk_test");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("ssd_chunk.gguf");

    // Configure exact Mamba-2 geometry used by Nano-4B / Lightning-30B-A3B (`ssm_head_dim=64`, `ssm_d_state=128`).
    let e = 256u64;
    let vocab = 128u64;
    let n_ff = 256u64;
    let n_head = 4u64;
    let n_kv = 2u64;
    let hd = 64u64;
    let d_inner = 256u64;
    let n_head_ssm = 4u64; // d_inner / 4 == 64!
    let d_state = 128u64;
    let n_grp = 2u64;
    let d_xbc = d_inner + 2 * n_grp * d_state; // 768
    let d_in = d_inner + d_xbc + n_head_ssm;   // 1028
    let q = Canonical::Q8;

    let mut tensors = Vec::new();
    tensors.push(TensorDef {
        name: "token_embd.weight".into(),
        dims: vec![e, vocab],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec((e * vocab) as usize, 101, 0.5, 0.0)),
    });
    add_mamba_layer(&mut tensors, 0, e, d_inner, d_xbc, d_in, n_head_ssm, q, 200);
    add_attn_layer(&mut tensors, 1, e, n_head * hd, n_kv * hd, q, 300);
    add_dense_mlp_layer(&mut tensors, 2, e, n_ff, q, 400);
    tensors.push(TensorDef {
        name: "output_norm.weight".into(),
        dims: vec![e],
        canon: Canonical::F32,
        data: f32_bytes(&synth_f32_vec(e as usize, 500, 0.15, 1.0)),
    });
    push_weight(&mut tensors, "output.weight", vec![e, vocab], q, 600);

    let kvs = [
        ("general.architecture", KvVal::Str("nemotron_h")),
        ("nemotron_h.block_count", KvVal::U32(3)),
        ("nemotron_h.embedding_length", KvVal::U32(e as u32)),
        ("nemotron_h.vocab_size", KvVal::U32(vocab as u32)),
        ("nemotron_h.context_length", KvVal::U32(1024)),
        ("nemotron_h.attention.layer_norm_rms_epsilon", KvVal::F32(1e-5)),
        ("nemotron_h.attention.head_count", KvVal::U32(n_head as u32)),
        ("nemotron_h.attention.head_count_kv", KvVal::U32(n_kv as u32)),
        ("nemotron_h.attention.key_length", KvVal::U32(hd as u32)),
        ("nemotron_h.ssm.inner_size", KvVal::U32(d_inner as u32)),
        ("nemotron_h.ssm.state_size", KvVal::U32(d_state as u32)),
        ("nemotron_h.ssm.group_count", KvVal::U32(n_grp as u32)),
        ("nemotron_h.ssm.time_step_rank", KvVal::U32(n_head_ssm as u32)),
        ("nemotron_h.ssm.conv_kernel", KvVal::U32(4)),
        ("nemotron_h.feed_forward_length", KvVal::U32(n_ff as u32)),
    ];
    write_gguf(&path, &kvs, &tensors)?;

    let g = Gguf::open(&path)?;
    let sp = path.with_extension("qsc");
    sidecar::build(&g, &sp, 4096)?;
    let sc = Sidecar::open(&sp)?;
    let cfg = NemotronHConfig::from_gguf(&g)?;
    assert_eq!(cfg.ssm_head_dim, 64);
    assert_eq!(cfg.ssm_d_state, 128);

    let cpu = NemotronHCpu::new(cfg.clone());
    let mut rt = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 512, None)?;

    // 1. CPU vs GPU SSD chunk parity across unaligned and multi-chunk lengths (`N = 32, 37, 64, 128, 256`)
    for len in [32usize, 37, 64, 128, 256] {
        let prompt: Vec<u32> = (0..len).map(|i| ((i * 17 + 3) % vocab as usize) as u32).collect();
        let (cl, _, _) = cpu.eval_sequence(&g, None, &prompt, None)?;
        rt.reset_state(&gpu)?;
        let (gl, _) = rt.eval_logits(&gpu, &prompt)?;
        let (cos, mad) = cos_and_mad(&cl, &gl);
        println!("ssd_chunk N={len}: cos={cos:.6} mad={mad:.6}");
        assert!(cos >= 0.999 && mad < 0.05, "ssd_chunk N={len} mismatch: cos={cos} mad={mad}");
    }

    // 2. Step-by-step vs SSD chunked prefill on `N = 35`
    let p35: Vec<u32> = (0..35).map(|i| ((i * 13 + 5) % vocab as usize) as u32).collect();
    rt.reset_state(&gpu)?;
    let (pf_35, _) = rt.eval_logits(&gpu, &p35)?;
    rt.reset_state(&gpu)?;
    let mut st_35 = Vec::new();
    for (i, &t) in p35.iter().enumerate() {
        st_35 = rt.step(&gpu, t, i as u32)?.1;
    }
    let (cos_sp, mad_sp) = cos_and_mad(&pf_35, &st_35);
    println!("ssd_chunk N=35 step vs pf: cos={cos_sp:.6} mad={mad_sp:.6}");
    assert!(cos_sp >= 0.999 && mad_sp < 0.05);

    // 3. Mixed-length segmented `eval_logits_batch` (`N_prefix=36`, suffixes `[5, 35, 48]`) -> Q=1 & BAT=0.0
    let prefix: Vec<u32> = (0..36).map(|i| ((i * 7 + 1) % vocab as usize) as u32).collect();
    let s0: Vec<u32> = (0..5).map(|i| ((i + 10) % vocab as usize) as u32).collect();
    let s1: Vec<u32> = (0..35).map(|i| ((i + 40) % vocab as usize) as u32).collect();
    let s2: Vec<u32> = (0..48).map(|i| ((i + 80) % vocab as usize) as u32).collect();
    let sufs: Vec<&[u32]> = vec![&s0, &s1, &s2];

    let mut seq_ref = Vec::new();
    for suf in &sufs {
        let mut full = prefix.clone();
        full.extend_from_slice(suf);
        rt.reset_state(&gpu)?;
        seq_ref.push(rt.prefill_range(&gpu, &full, 0, true)?.unwrap());
    }
    let (batch_out, _) = rt.eval_logits_batch(&gpu, &prefix, &sufs)?;
    for (qi, (r, b)) in seq_ref.iter().zip(&batch_out).enumerate() {
        let (cos, mad) = cos_and_mad(r, b);
        assert!(cos >= 0.9995 && mad < 1e-2, "ssd batch seq q={qi}: cos={cos} mad={mad}");
    }
    let mut rev = sufs.clone();
    rev.reverse();
    let (rev_out, _) = rt.eval_logits_batch(&gpu, &prefix, &rev)?;
    for (qi, b) in batch_out.iter().enumerate() {
        let rb = &rev_out[rev.len() - 1 - qi];
        let max_diff = b.iter().zip(rb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_diff, 0.0, "ssd batch BAT violated q={qi}: {max_diff}");
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_h_multi_bank_m4_and_burst_parity() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let dir = std::env::temp_dir().join("lunatic_nemotron_h_m4_burst_test");
    std::fs::create_dir_all(&dir)?;

    let p_dense = dir.join("m4_dense.gguf");
    let p_moe = dir.join("m4_moe.gguf");
    build_dense_gguf(&p_dense, Canonical::Q8)?;
    build_moe_gguf(&p_moe, Canonical::Q8, 320, true)?;

    for (label, path, has_mtp) in [("dense", &p_dense, false), ("moe_mtp", &p_moe, true)] {
        let g = Gguf::open(path)?;
        let sp = path.with_extension("qsc");
        sidecar::build(&g, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let cfg = NemotronHConfig::from_gguf(&g)?;
        let mut rt = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
        assert_eq!(rt.has_mtp(), has_mtp);

        let prompt = vec![4u32, 9, 17, 42, 77, 108];
        let (plain, acc0, dr0) = rt.generate_greedy(&gpu, &prompt, 24, false)?;
        assert_eq!((acc0, dr0), (0, 0));

        // Greedy skips the full score read; the next sampled step must still see the same bank.
        let last = (prompt.len() + plain.len() - 1) as u32;
        let after_greedy = rt.step(&gpu, *plain.last().unwrap(), last)?;
        let history = rt.tok_hist.clone();
        let (first, _, _) = rt.generate_greedy(&gpu, &prompt, 1, false)?;
        assert_eq!(first, plain[..1]);
        for (i, &tok) in plain.iter().enumerate() {
            let step = rt.step(&gpu, tok, (prompt.len() + i) as u32)?;
            if let Some(&next) = plain.get(i + 1) {
                assert_eq!(step.0, next);
            } else {
                assert_eq!(step, after_greedy);
            }
        }
        assert_eq!(rt.tok_hist, history);
        assert_eq!(history, [prompt.as_slice(), &plain].concat());

        // Craft a prediction buffer hitting a=3 (M=4 full accept), a=1, a=0, a=2, exercising ring-bank rollback.
        let mut pred = vec![prompt[4], prompt[5], plain[0], plain[1], plain[2], plain[3]];
        pred.extend_from_slice(&[plain[3], plain[4], plain[5], 250, 251]); // a=1 then bonus=plain[6]
        pred.extend_from_slice(&[plain[5], plain[6], 249, 248, 247]);      // a=0 then bonus=plain[7]
        pred.extend_from_slice(&[plain[6], plain[7], plain[8], plain[9], 246]); // a=2 then bonus=plain[10]
        pred.extend_from_slice(&plain[10..]);

        rt.set_prediction_tokens(Some(pred));
        let (spec, _, _) = rt.generate_greedy(&gpu, &prompt, 24, true)?;
        rt.set_prediction_tokens(None);
        assert_eq!(plain, spec, "[{label}] M=4 + Burst + MTP diverged from plain greedy!");
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_h_kv_snapshot_round_trip() -> Result<()> {
    let Some(gpu) = hardware_gpu() else { return Ok(()); };
    let tmp = tempfile::tempdir()?;
    let p_dense = tmp.path().join("nh_kvsnap_dense.gguf");
    let p_moe = tmp.path().join("nh_kvsnap_moe.gguf");
    build_dense_gguf(&p_dense, Canonical::Q8)?;
    build_moe_gguf(&p_moe, Canonical::Q8, 320, true)?;

    for (label, path, has_mtp) in [("dense", &p_dense, false), ("moe_mtp", &p_moe, true)] {
        let g = Gguf::open(path)?;
        let sp = path.with_extension("qsc");
        sidecar::build(&g, &sp, 4096)?;
        let sc = Sidecar::open(&sp)?;
        let cfg = NemotronHConfig::from_gguf(&g)?;
        let snap = tmp.path().join(format!("nh_{label}.kv"));

        let p1: Vec<u32> = (0..24).map(|i| 10 + (i * 7) % 240).collect();
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[29, 31, 37, 41, 43, 47]);

        let mut e1 = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
        e1.set_kv_snapshot(Some(snap.clone()), path);
        assert_eq!(e1.has_mtp(), has_mtp);
        let _ = e1.prime_prefix(&gpu, &p1, true)?;
        let _ = e1.generate_greedy(&gpu, &p1, 4, has_mtp)?;
        assert!(e1.save_kv_snapshot(&gpu)?, "[{label}] save_kv_snapshot returned false");
        assert_eq!(e1.reusable_prefix_len(&p2, false), p1.len(), "[{label}] expected in-mem reusable prefix");
        let (in_mem, hit1) = e1.eval_logits(&gpu, &p2)?;
        drop(e1);

        let mut e2 = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
        e2.set_kv_snapshot(Some(snap.clone()), path);
        assert!(e2.restore_kv_snapshot(&gpu)?, "[{label}] restore_kv_snapshot returned false");
        assert_eq!(e2.reusable_prefix_len(&p2, false), p1.len(), "[{label}] restored prefix_len mismatch");
        let (restored, hit2) = e2.eval_logits(&gpu, &p2)?;
        assert_eq!(hit1, hit2, "[{label}] restored hit mismatch");
        let max_diff = in_mem.iter().zip(&restored).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "[{label}] NemotronH kv_snapshot max_diff={max_diff}");

        let mut bad = std::fs::read(&snap)?;
        bad[0] ^= 0xff;
        std::fs::write(&snap, &bad)?;
        let mut e3 = NemotronHGpu::new(&g, &cfg, &sc, &gpu, 256, None)?;
        e3.set_kv_snapshot(Some(snap), path);
        assert!(!e3.restore_kv_snapshot(&gpu)?, "[{label}] corrupt snapshot should be ignored");
    }

    Ok(())
}
