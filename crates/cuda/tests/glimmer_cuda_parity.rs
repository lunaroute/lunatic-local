#![cfg(feature = "cuda")]

mod common;
use anyhow::Result;
use common::finite_quant_blocks;
use cuda::glimmer::{sample_point_mass_spec_step, GlimmerCuda};
use cuda::glimmer_dflash2::{discover_glimmer_dflash2, GlimmerDFlash2Config, GlimmerDFlash2Cuda};
use cuda::runner::CudaSampleCfg;
use cuda::runtime::{cubin_kernel_names, has_cuda_gpu, Context, Device, Kernels, MemBuffer, Sm, Stream};
use cuda::qsc_cuda::QscLinear;
use gguf::Gguf;
use model::glimmer_vk::{GlimmerConfig, GlimmerCpu};
use quant::Canonical;
use sidecar::Sidecar;
use std::collections::HashSet;
use std::path::Path;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    put_str(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    put_str(out, v);
}

fn put_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    put_str(out, k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
    put_str(out, k);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_kv_bool_arr(out: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&7u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &b in vals {
        out.push(u8::from(b));
    }
}

fn ggml_type_id(c: Canonical) -> u32 {
    match c {
        Canonical::F32 => 0,
        Canonical::F16 => 1,
        Canonical::Q8 => 8,
        Canonical::Q4K => 12,
        Canonical::Q6K => 14,
        Canonical::Iq4Xs => 23,
        Canonical::Bf16 => 30,
        Canonical::Nvfp4 => 40,
        _ => panic!("unmapped test type {c:?}"),
    }
}

fn put_kv_u32_arr(out: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &x in vals {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn put_kv_bool(out: &mut Vec<u8>, k: &str, v: bool) {
    put_str(out, k);
    out.extend_from_slice(&7u32.to_le_bytes());
    out.push(u8::from(v));
}

fn bf16_bytes(n: usize, seed: u64, amp: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    let mut s = seed ^ 0x517C_C1B7_2722_0A95;
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let b = half::bf16::from_f32(u * amp);
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

fn realistic_quant_blocks(c: Canonical, nb: usize, seed: u64) -> Vec<u8> {
    let mut data = finite_quant_blocks(c, nb, seed);
    if c == Canonical::Q6K {
        // `Q6_K` multiplies `d * int8_subscale[-128..127] * q6[-32..31]`; set `d = 1/1024` so weights
        // sit in `[-3.84, 3.84]` (matching `Q8_0`) instead of `±123` saturating `tanhf` to `1.0f32`.
        let d_bits = half::f16::from_f32(1.0 / 1024.0).to_bits().to_le_bytes();
        for blk in data.chunks_exact_mut(c.block_bytes() as usize) {
            blk[208..210].copy_from_slice(&d_bits);
        }
    }
    data
}

fn write_glimmer_dflash2_gguf(
    path: &Path,
    n_layer: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_swa: u32,
    vocab: u32,
    target_layers: &[u32],
    canon: Canonical,
) -> Result<()> {
    const ALIGN: u64 = 32;
    let rank = 256u32;
    let group_sz = 16u32;
    let kern = 2u32;
    let dyn_dim = 2 * kern * (n_embd / group_sz);
    let mask_id = vocab - 1;

    let mut kv = Vec::new();
    let mut n_kv_entries = 0u64;
    put_kv_u32(&mut kv, "general.alignment", ALIGN as u32);
    n_kv_entries += 1;
    put_kv_str(&mut kv, "general.architecture", "dflash");
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.block_count", n_layer);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.context_length", 8192);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.embedding_length", n_embd);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.head_count", n_head);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.head_count_kv", n_kv);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.key_length", head_dim);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.value_length", head_dim);
    n_kv_entries += 1;
    put_kv_bool(&mut kv, "dflash.attention.causal", false);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "dflash.rope.freq_base", 500_000.0);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "dflash.attention.layer_norm_rms_epsilon", 1e-5);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.block_size", 16);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.conv_kernel_size", kern);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.conv_group_size", group_sz);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.selector_rank", rank);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.selector_top_k", 16);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "dflash.attention.sliding_window", n_swa);
    n_kv_entries += 1;
    put_kv_u32_arr(&mut kv, "dflash.target_layers", target_layers);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", mask_id);
    n_kv_entries += 1;

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let push_q = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                  name: &str,
                  cols: u32,
                  rows: u32,
                  c: Canonical,
                  scale: Option<f32>,
                  seed: u64| {
        let be = c.block_elems() as usize;
        let nb = (cols as usize / be) * rows as usize;
        tensors.push((
            format!("{name}.weight"),
            vec![cols as u64, rows as u64],
            ggml_type_id(c),
            realistic_quant_blocks(c, nb, seed),
        ));
        if let Some(sc) = scale {
            tensors.push((format!("{name}.scale"), vec![1], 0, sc.to_le_bytes().to_vec()));
        }
    };

    tensors.push(("selector_hidden.weight".into(), vec![n_embd as u64, rank as u64], 30, bf16_bytes((n_embd * rank) as usize, 701, 0.05)));
    tensors.push(("selector_predecessor.weight".into(), vec![rank as u64, vocab as u64], 30, bf16_bytes((rank * vocab) as usize, 702, 0.05)));
    tensors.push(("selector_successor.weight".into(), vec![rank as u64, vocab as u64], 30, bf16_bytes((rank * vocab) as usize, 703, 0.05)));
    let fc_sc = if canon == Canonical::Nvfp4 { Some(1.2e-4) } else { None };
    push_q(&mut tensors, "fc", n_embd * target_layers.len() as u32, n_embd, canon, fc_sc, 704);
    tensors.push(("enc.output_norm.weight".into(), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, 705, 1.0, 0.1)));
    tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, 706, 1.0, 0.1)));

    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    for l in 0..n_layer {
        let p = format!("blk.{l}");
        let sl = (l as u64 + 1) * 5000;
        let asc = if canon == Canonical::Nvfp4 { Some(1.7e-4) } else { None };
        let fsc = if canon == Canonical::Nvfp4 { Some(2.0e-4) } else { None };
        tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 1, 1.0, 0.1)));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 2, 1.0, 0.1)));
        tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 3, 1.0, 0.1)));
        tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 4, 1.0, 0.1)));
        tensors.push((format!("{p}.attn_conv_base"), vec![n_embd as u64, 2, 2], 0, f32_bytes((n_embd * 4) as usize, sl + 5, 0.25, 0.1)));
        tensors.push((format!("{p}.attn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, bf16_bytes((n_embd * dyn_dim) as usize, sl + 6, 0.05)));
        tensors.push((format!("{p}.ffn_conv_base"), vec![n_embd as u64, 2, 2], 0, f32_bytes((n_embd * 4) as usize, sl + 7, 0.25, 0.1)));
        tensors.push((format!("{p}.ffn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, bf16_bytes((n_embd * dyn_dim) as usize, sl + 8, 0.05)));

        push_q(&mut tensors, &format!("{p}.attn_q"), n_embd, q_dim, canon, asc, sl + 10);
        push_q(&mut tensors, &format!("{p}.attn_k"), n_embd, kv_dim, canon, asc, sl + 11);
        push_q(&mut tensors, &format!("{p}.attn_v"), n_embd, kv_dim, canon, asc, sl + 12);
        push_q(&mut tensors, &format!("{p}.attn_output"), q_dim, n_embd, canon, asc, sl + 13);
        push_q(&mut tensors, &format!("{p}.ffn_gate"), n_embd, n_ff, canon, fsc, sl + 14);
        push_q(&mut tensors, &format!("{p}.ffn_up"), n_embd, n_ff, canon, fsc, sl + 15);
        push_q(&mut tensors, &format!("{p}.ffn_down"), n_ff, n_embd, canon, fsc, sl + 16);
    }

    let mut offs = Vec::with_capacity(tensors.len());
    let mut off = 0u64;
    for (_, _, _, data) in &tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&n_kv_entries.to_le_bytes());
    buf.extend_from_slice(&kv);
    for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
        put_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }
    let data_start = buf.len() as u64;
    for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    std::fs::write(path, buf)?;
    Ok(())
}

fn f32_bytes(n: usize, seed: u64, base: f32, amp: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let v = base + amp * u;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_glimmer_gguf(
    path: &Path,
    n_layer: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_swa: u32,
    vocab: u32,
    canon: Canonical,
    distinct_scales: bool,
) -> Result<()> {
    write_glimmer_gguf_with_head(
        path,
        n_layer,
        n_embd,
        n_ff,
        n_head,
        n_kv,
        head_dim,
        n_swa,
        vocab,
        canon,
        canon,
        distinct_scales,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_glimmer_gguf_with_head(
    path: &Path,
    n_layer: u32,
    n_embd: u32,
    n_ff: u32,
    n_head: u32,
    n_kv: u32,
    head_dim: u32,
    n_swa: u32,
    vocab: u32,
    canon: Canonical,
    head_canon: Canonical,
    distinct_scales: bool,
) -> Result<()> {
    const ALIGN: u64 = 32;
    let is_swa: Vec<bool> = (0..n_layer as usize).map(|i| (i + 1) % 4 != 0).collect();

    let mut kv = Vec::new();
    let mut n_kv_entries = 0u64;
    put_kv_u32(&mut kv, "general.alignment", ALIGN as u32);
    n_kv_entries += 1;
    put_kv_str(&mut kv, "general.architecture", "muse-glimmer");
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.block_count", n_layer);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.context_length", 8192);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.embedding_length", n_embd);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", n_ff);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", n_head);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", n_kv);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", head_dim);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", head_dim);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base", 500_000.0);
    n_kv_entries += 1;
    put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", n_swa);
    n_kv_entries += 1;
    put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &is_swa);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "muse-glimmer.logit_scale", 0.196_116_13);
    n_kv_entries += 1;
    put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", 20.0);
    n_kv_entries += 1;

    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let push_q = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                  name: &str,
                  cols: u32,
                  rows: u32,
                  c: Canonical,
                  scale: Option<f32>,
                  input_scale: Option<f32>,
                  seed: u64| {
        let be = c.block_elems() as usize;
        let nb = (cols as usize / be) * rows as usize;
        let ty = match c {
            Canonical::Nvfp4 => 40u32,
            Canonical::Q4K => 12u32,
            Canonical::Q8 => 8u32,
            _ => ggml_type_id(c),
        };
        tensors.push((
            format!("{name}.weight"),
            vec![cols as u64, rows as u64],
            ty,
            realistic_quant_blocks(c, nb, seed),
        ));
        if let Some(sc) = scale {
            tensors.push((format!("{name}.scale"), vec![1], 0, sc.to_le_bytes().to_vec()));
        }
        if let Some(isc) = input_scale {
            tensors.push((format!("{name}.input_scale"), vec![1], 0, isc.to_le_bytes().to_vec()));
        }
    };

    let emb_c = Canonical::Q8;
    push_q(&mut tensors, "token_embd", n_embd, vocab, emb_c, None, None, 101);
    let out_sc = if head_canon == Canonical::Nvfp4 { Some(1.15e-4) } else { None };
    push_q(&mut tensors, "output", n_embd, vocab, head_canon, out_sc, None, 202);
    tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, 303, 1.0, 0.15)));

    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    for l in 0..n_layer {
        let p = format!("blk.{l}");
        let base_attn_sc = 7.5e-5 + (l as f32) * 1e-6;
        let (sq, sk, sv, sg, so) = if canon == Canonical::Nvfp4 {
            if distinct_scales {
                (
                    Some(base_attn_sc),
                    Some(base_attn_sc * 1.15),
                    Some(base_attn_sc * 0.85),
                    Some(base_attn_sc * 1.05),
                    Some(base_attn_sc * 0.95),
                )
            } else {
                (Some(base_attn_sc), Some(base_attn_sc), Some(base_attn_sc), Some(base_attn_sc), Some(base_attn_sc))
            }
        } else {
            (None, None, None, None, None)
        };
        let base_ff_sc = 8.2e-5 + (l as f32) * 1e-6;
        let (sfg, sfu, sfd, isc) = if canon == Canonical::Nvfp4 {
            if distinct_scales {
                (Some(base_ff_sc), Some(base_ff_sc * 1.25), Some(base_ff_sc * 1.4), Some(0.05))
            } else {
                (Some(base_ff_sc), Some(base_ff_sc), Some(base_ff_sc * 1.4), Some(0.05))
            }
        } else {
            (None, None, None, None)
        };

        let sl = (l as u64 + 1) * 1000;
        tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 1, 1.0, 0.1)));
        tensors.push((format!("{p}.post_attention_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 2, 0.5, 0.05)));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 3, 1.0, 0.1)));
        tensors.push((format!("{p}.post_ffw_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 4, 0.5, 0.05)));
        tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 5, 1.0, 0.1)));
        tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 6, 1.0, 0.1)));

        push_q(&mut tensors, &format!("{p}.attn_q"), n_embd, q_dim, canon, sq, None, sl + 10);
        push_q(&mut tensors, &format!("{p}.attn_k"), n_embd, kv_dim, canon, sk, None, sl + 11);
        push_q(&mut tensors, &format!("{p}.attn_v"), n_embd, kv_dim, canon, sv, None, sl + 12);
        push_q(&mut tensors, &format!("{p}.attn_gate"), n_embd, q_dim, canon, sg, None, sl + 13);
        push_q(&mut tensors, &format!("{p}.attn_output"), q_dim, n_embd, canon, so, None, sl + 14);
        push_q(&mut tensors, &format!("{p}.ffn_gate"), n_embd, n_ff, canon, sfg, isc, sl + 15);
        push_q(&mut tensors, &format!("{p}.ffn_up"), n_embd, n_ff, canon, sfu, isc, sl + 16);
        push_q(&mut tensors, &format!("{p}.ffn_down"), n_ff, n_embd, canon, sfd, isc, sl + 17);
    }

    let mut offs = Vec::with_capacity(tensors.len());
    let mut off = 0u64;
    for (_, _, _, data) in &tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&n_kv_entries.to_le_bytes());
    buf.extend_from_slice(&kv);
    for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
        put_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&o.to_le_bytes());
    }
    while buf.len() as u64 % ALIGN != 0 {
        buf.push(0);
    }
    let data_start = buf.len() as u64;
    for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
        while buf.len() as u64 - data_start < *o {
            buf.push(0);
        }
        buf.extend_from_slice(data);
    }
    std::fs::write(path, buf)?;
    Ok(())
}

#[test]
fn glimmer_cuda_cubins_embedded_for_each_build_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in [
            "gl_embed_unweighted_rmsnorm_prenorm_q8",
            "gl_postnorm_res_tap_prenorm_q8",
            "gl_qk_norm_rope_kv",
            "gl_attn_gqa16_tc_part",
            "gl_attn_reduce_gate_q8",
            "gl_attn_prefill_tc",
            "gl_swiglu_q8",
            "gl_logit_softcap_argmax",
        ] {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }
    Ok(())
}

#[test]
fn glimmer_cuda_nvfp4_and_q4k_trunk_verify16_and_prefix_invalidation_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_cuda_nvfp4_and_q4k_trunk_verify16_and_prefix_invalidation_parity: no CUDA GPU");
        return Ok(());
    }

    for &(canon, distinct_scales, kv_bf16) in &[
        (Canonical::Nvfp4, false, true),
        (Canonical::Nvfp4, false, false),
        (Canonical::Nvfp4, true, false),
        (Canonical::Q4K, false, false),
    ] {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_test.gguf");
        let qsc_p = tmp.path().join("glimmer_test.qsc");
        write_glimmer_gguf(&gguf_p, 8, 256, 512, 32, 2, 128, 64, 512, canon, distinct_scales)?;
        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;
        let cfg = GlimmerConfig::from_gguf(&g)?;

        let mut cuda_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, kv_bf16, None, 0, Some(0))?;
        let mut cpu_eng = GlimmerCpu::new(cfg);

        // 1. M = 1 step_logits vs GlimmerCpu F32 oracle
        let seq = [3u32, 17, 42, 99, 128, 255];
        let mut last_cpu = Vec::new();
        let mut last_gpu = Vec::new();
        for (pos, &tok) in seq.iter().enumerate() {
            last_cpu = cpu_eng.step(&g, tok)?;
            let (_, gl) = cuda_eng.step_logits(tok, pos)?;
            last_gpu = gl;
        }
        let max_diff = last_cpu
            .iter()
            .zip(&last_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cpu_top = last_cpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let gpu_top = last_gpu.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let tol = if kv_bf16 { 0.08 } else { 0.12 };
        assert!(
            max_diff < tol,
            "{canon:?} distinct={distinct_scales} kv_bf16={kv_bf16}: M=1 max_diff={max_diff} >= {tol}"
        );
        assert_eq!(cpu_top, gpu_top, "{canon:?} M=1 argmax mismatch");

        // 2. M = 16 verify_batch_greedy vs sequential step_m1 (16/16 exact argmax match)
        let blk16: [u32; 16] = [5, 11, 23, 31, 47, 59, 71, 83, 97, 109, 127, 139, 151, 163, 181, 199];
        cuda_eng.reset()?;
        let v16 = cuda_eng.verify_batch_greedy(&blk16, 0)?;
        cuda_eng.reset()?;
        let mut s16 = Vec::with_capacity(16);
        for (i, &t) in blk16.iter().enumerate() {
            s16.push(cuda_eng.step_m1(t, i)?);
        }
        assert_eq!(v16, s16, "{canon:?} distinct={distinct_scales}: verify16 != step_m1");

        // 3. Prefill past SWA window (M = 96 > n_swa = 64) vs GlimmerCpu + PrefixSlot wrap hit & A->B->A invalidation
        let conv_a: Vec<u32> = (0..96u32).map(|i| (i * 7 + 3) % 500).collect();
        let mut cpu_pf = GlimmerCpu::new(GlimmerConfig::from_gguf(&g)?);
        let mut cpu_a_logits = Vec::new();
        for &t in &conv_a {
            cpu_a_logits = cpu_pf.step(&g, t)?;
        }

        cuda_eng.reset()?;
        let (cold_a, hit0) = cuda_eng.eval_logits(&conv_a)?;
        assert_eq!(hit0, 0);
        let pf_diff = cpu_a_logits
            .iter()
            .zip(&cold_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(pf_diff < tol, "{canon:?} prefill M=96 max_diff={pf_diff} >= {tol}");

        // Prime A[..80] (past SWA wrap 64!), then evaluate A[..96]: must hit 80 cached tokens and match cold_a!
        let primed = cuda_eng.prime_prefix(&conv_a[..80])?;
        assert_eq!(primed, 80);
        let (warm_a, hit_a) = cuda_eng.eval_logits(&conv_a)?;
        assert_eq!(hit_a, 80);
        let warm_diff = cold_a
            .iter()
            .zip(&warm_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(warm_diff < 1e-3, "{canon:?} SWA-wrap PrefixSlot hit mismatch: {warm_diff}");

        // Divergent conversation B diverges at token 16 (len 80), overwriting global KV [16..80)!
        let mut conv_b = conv_a[..16].to_vec();
        conv_b.extend((0..64u32).map(|i| (i * 13 + 211) % 500));
        let _ = cuda_eng.eval_logits(&conv_b)?;

        // Re-evaluating A[..96] MUST invalidate the stale 80-token slot (since global KV [16..80) now holds B!)
        // and still match cold_a cleanly!
        let (after_b_a, hit_after_b) = cuda_eng.eval_logits(&conv_a)?;
        assert!(
            hit_after_b <= 16,
            "{canon:?} stale 80-token PrefixSlot was NOT invalidated after divergent B (hit={hit_after_b})"
        );
        let after_b_diff = cold_a
            .iter()
            .zip(&after_b_a)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(after_b_diff < 1e-3, "{canon:?} A->B->A invalidation logits corrupted: {after_b_diff}");
    }

    // 4. 52-layer full-depth smoke test (`target_layers = [2, 14, 26, 38, 50]` tap bounds check!)
    {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_52l.gguf");
        let qsc_p = tmp.path().join("glimmer_52l.qsc");
        write_glimmer_gguf(&gguf_p, 52, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;
        let mut eng52 = GlimmerCuda::open_default(&g, &sc, 128, 32, false, None, 0, Some(0))?;
        let t0 = eng52.prefill(&[1, 2, 3, 4, 5])?;
        let t1 = eng52.step_m1(t0, 5)?;
        assert!(t1 < 512);
    }

    Ok(())
}

#[test]
fn glimmer_dflash2_cubins_and_point_mass_rejection_sampling_edge_cases() -> Result<()> {
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in [
            "gl_df2_init_block",
            "gl_df2_dyn_conv2_q8",
            "gl_df2_kv_commit",
            "gl_df2_attn_prep_noncausal",
            "gl_df2_topk16_stage1",
            "gl_df2_topk16_stage2",
            "gl_df2_selector_walk",
        ] {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }

    // 1. Edge case: p_target(d_k) == 1.0 (top_k = 1 on token 2) -> 100% accept, zero NaN/div-by-zero
    let logits = [0.2f32, 1.1, 3.5, 2.0, -0.5, 0.8];
    let cfg_top1 = CudaSampleCfg { temp: 0.8, top_k: 1, top_p: 1.0, min_p: 0.0 };
    let mut rng = 12345u64;
    for _ in 0..64 {
        let (acc, tok) = sample_point_mass_spec_step(&logits, 2, &cfg_top1, &mut rng);
        assert!(acc && tok == 2, "top_k=1 matching proposal must accept 100%");
    }

    // 2. Edge case: p_target(d_k) == 0.0 (top_k = 2 -> only tokens {2, 3} survive; propose token 4)
    let cfg_top2 = CudaSampleCfg { temp: 0.8, top_k: 2, top_p: 1.0, min_p: 0.0 };
    for _ in 0..64 {
        let (acc, tok) = sample_point_mass_spec_step(&logits, 4, &cfg_top2, &mut rng);
        assert!(!acc && (tok == 2 || tok == 3), "excluded proposal must reject and sample inside top-2");
    }

    // 3. Exact marginal distribution match across distinct proposals d_k
    let cfg_mix = CudaSampleCfg { temp: 0.9, top_k: 5, top_p: 0.92, min_p: 0.03 };
    let n_draws = 6000usize;
    let mut direct_counts = [0usize; 6];
    let mut r_dir = 0xCAFE_BABE_1234_5678u64;
    for _ in 0..n_draws {
        let t = cuda::runner::sample_host_logits(&logits, &cfg_mix, &mut r_dir) as usize;
        direct_counts[t] += 1;
    }
    for prop in [0u32, 2, 3, 4] {
        let mut spec_counts = [0usize; 6];
        let mut r_sp = 0xDEAD_BEEF_8765_4321u64 ^ (prop as u64 * 99991);
        for _ in 0..n_draws {
            let (_, t) = sample_point_mass_spec_step(&logits, prop, &cfg_mix, &mut r_sp);
            spec_counts[t as usize] += 1;
        }
        let max_tv = (0..6)
            .map(|i| ((spec_counts[i] as f64 - direct_counts[i] as f64) / n_draws as f64).abs())
            .fold(0.0f64, f64::max);
        assert!(max_tv < 0.03, "prop={prop} marginal TV={max_tv:.4} >= 0.03");
    }

    Ok(())
}

#[test]
fn glimmer_dflash2_nvfp4_block16_greedy_burst_and_prefix_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_dflash2_nvfp4_block16_greedy_burst_and_prefix_parity: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let qsc_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let df_dir = tmp.path().join("dflash");
    std::fs::create_dir_all(&df_dir)?;
    let df_p = df_dir.join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let df_qsc_p = df_dir.join("dflash-Muse-Glimmer-1.5-30B-NVFP4.qsc");

    write_glimmer_gguf(&gguf_p, 8, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(&df_p, 5, 256, 512, 32, 8, 128, 64, 512, &[1, 3, 5, 7, 8], Canonical::Nvfp4)?;

    assert_eq!(discover_glimmer_dflash2(&gguf_p, None).as_deref(), Some(df_p.as_path()));

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let mut plain_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, false, None, 0, Some(0))?;
    let mut spec_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, false, Some((&dg, &dsc)), 15, Some(0))?;
    assert!(spec_eng.has_draft());

    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 11 + 5) % 400).collect();
    let (plain_ids, _) = plain_eng.generate_stream(&prompt, 40, None, &mut |_| true)?;

    // 1. Greedy DFlash-2 (n_draft = 15 and n_draft = 7) bit-exact equivalence vs plain M = 1
    for nd in [15usize, 7] {
        spec_eng.reset()?;
        spec_eng.set_n_draft(nd);
        let (spec_ids, st) = spec_eng.chat_stream_with_prediction(&prompt, 40, None, None, &[], &mut |_| true)?;
        assert_eq!(spec_ids, plain_ids, "DFlash-2 n_draft={nd} greedy tokens diverged from plain M=1");
        assert!(st.drafted > 0 && st.rounds > 0, "DFlash-2 n_draft={nd} did not run speculative rounds");
    }

    // 2. Multi-turn PrefixSlot restore with DFlash-2 active matches cold plain M = 1
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&plain_ids[..16]);
    turn2.extend_from_slice(&[77, 88, 99, 111]);
    plain_eng.reset()?;
    let (plain_t2, _) = plain_eng.generate_stream(&turn2, 24, None, &mut |_| true)?;
    let (spec_t2, st_t2) = spec_eng.chat_stream_with_prediction(&turn2, 24, None, None, &[], &mut |_| true)?;
    assert!(st_t2.cached_tokens >= 24, "expected PrefixSlot hit on Turn 2, got {}", st_t2.cached_tokens);
    assert_eq!(spec_t2, plain_t2, "Turn 2 PrefixSlot + DFlash-2 diverged from cold plain M=1");

    // 3. BurstEdit (`prediction_tokens`) matching plain_ids achieves >= 14 accepted tokens in 1 M=16 round + exact parity
    spec_eng.reset()?;
    spec_eng.set_n_draft(15);
    let mut pred_span = vec![123, 234];
    pred_span.extend_from_slice(&plain_ids[..24]);
    let (burst_ids, st_burst) =
        spec_eng.chat_stream_with_prediction(&prompt, 40, None, Some(&pred_span), &[], &mut |_| true)?;
    assert_eq!(burst_ids, plain_ids, "BurstEdit + DFlash-2 tokens diverged from plain M=1");
    assert!(
        st_burst.accepted >= 14,
        "expected BurstEdit to accept >= 14 tokens from matching prediction span, got {}",
        st_burst.accepted
    );

    Ok(())
}

#[test]
fn glimmer_racecheck_all_kernels_smoke() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_rc.gguf");
    let qsc_p = tmp.path().join("glimmer_rc.qsc");
    let df_p = tmp.path().join("dflash_rc.gguf");
    let df_qsc_p = tmp.path().join("dflash_rc.qsc");

    // 4-layer target (3 SWA + 1 Global) + 2-layer DFlash-2 (`H = 1024` exercises `m1_4row`, `m16`, `w4a4`, and all 18 `gl_*` kernels)
    write_glimmer_gguf(&gguf_p, 4, 1024, 1024, 32, 2, 128, 32, 512, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(&df_p, 2, 1024, 1024, 32, 8, 128, 32, 512, &[1, 4], Canonical::Nvfp4)?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let mut eng = GlimmerCuda::open_default(&g, &sc, 128, 32, false, Some((&dg, &dsc)), 15, Some(0))?;
    // 1. Multi-chunk prefill M = 40 across chunk = 32 (> 16 -> FA2 prefill + W4A4 sm_120a FFN + deferred DFlash-2 commit_taps)
    let prompt: Vec<u32> = (1..=40).collect();
    // 2. Speculative DFlash-2 propose_block(16) (`gl_df2_attn_tc_part` + `gl_df2_attn_reduce`) + verify_batch(16) (`gl_attn_gqa16_tc_part_m16`)
    let (out, st) = eng.chat_stream_with_prediction(&prompt, 4, None, None, &[], &mut |_| true)?;
    assert_eq!(out.len(), 4);
    assert!(st.rounds >= 1);
    // 3. M = 1 step (`qsc_gemv_nvfp4_m1_4row` + `gl_attn_gqa16_tc_part` M=1)
    let pos = eng.pos();
    let t1 = eng.step_m1(out[3], pos)?;
    assert!(t1 < 512);
    Ok(())
}

struct EnvVarGuard(&'static str);
impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::remove_var(self.0) };
    }
}

#[test]
fn glimmer_q6kp_and_q8p_screened_head_keep_dflash2_shortlist_and_verify32_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_q6kp_and_q8p_screened_head_keep_dflash2_shortlist_and_verify32_parity: no CUDA GPU");
        return Ok(());
    }

    // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
    unsafe { std::env::set_var("LUNATIC_DFLASH2_VOCAB", "512") };
    let _guard = EnvVarGuard("LUNATIC_DFLASH2_VOCAB");

    // `vocab = 16384` (`>= 16384`) and `H = 256` (`H % 256 == 0`) activate `enable_q6kp_screen` / `enable_q8p_screen`
    // while `req_sl + 1024 = 1536 < 16384` keeps `Df2QscShortlist` active (`shortlist_len() == Some(512)`).
    // Test both pure `Q6_K`/`Q8_0` and `NVFP4` trunk + `Q6_K`/`Q8_0` head (`nvfp4_rep_sm120` trunk + `Q8_1_16` final norm!).
    let vocab = 16384u32;
    let blk24: [u32; 24] = [
        7, 19, 31, 43, 61, 79, 103, 127, 151, 181, 211, 241, 277, 313, 353, 397, 443, 491, 547, 601,
        659, 719, 787, 853,
    ];

    for &(trunk_c, head_c) in &[
        (Canonical::Q6K, Canonical::Q6K),
        (Canonical::Q8, Canonical::Q8),
        (Canonical::Nvfp4, Canonical::Q6K),
        (Canonical::Nvfp4, Canonical::Q8),
    ] {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_screen.gguf");
        let qsc_p = tmp.path().join("glimmer_screen.qsc");
        let df_p = tmp.path().join("dflash_screen.gguf");
        let df_qsc_p = tmp.path().join("dflash_screen.qsc");

        write_glimmer_gguf_with_head(
            &gguf_p, 4, 256, 512, 32, 2, 128, 64, vocab, trunk_c, head_c, false,
        )?;
        write_glimmer_dflash2_gguf(
            &df_p, 2, 256, 512, 32, 8, 128, 64, vocab, &[1, 2, 3, 4], trunk_c,
        )?;

        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;
        let dg = Gguf::open(&df_p)?;
        sidecar::build(&dg, &df_qsc_p, 4096)?;
        let dsc = Sidecar::open(&df_qsc_p)?;

        let mut eng = GlimmerCuda::open_default(&g, &sc, 256, 64, false, Some((&dg, &dsc)), 15, Some(0))?;
        assert!(eng.has_draft(), "({trunk_c:?}, {head_c:?}) expected active DFlash-2 draft");
        if head_c == Canonical::Q6K {
            assert!(eng.lm_head_is_q6kp(), "({trunk_c:?}, {head_c:?}) expected Q6KP screened head");
        } else {
            assert!(eng.lm_head_is_q8p(), "({trunk_c:?}, {head_c:?}) expected Q8P screened head");
        }
        assert_eq!(
            eng.shortlist_len(),
            Some(512),
            "({trunk_c:?}, {head_c:?}) expected DFlash-2 shortlist_len() == Some(512)"
        );

        // 1. M = 1 screened `step_m1` matches unscreened `step_logits` argmax
        for (pos, &tok) in [5u32, 42, 333, 1024, 4095].iter().enumerate() {
            eng.reset()?;
            for p in 0..pos {
                let _ = eng.step_m1(blk24[p], p)?;
            }
            let screened_id = eng.step_m1(tok, pos)?;
            eng.reset()?;
            for p in 0..pos {
                let _ = eng.step_m1(blk24[p], p)?;
            }
            let (_, logits) = eng.step_logits(tok, pos)?;
            let unscreened_argmax = logits
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            assert_eq!(
                screened_id, unscreened_argmax,
                "({trunk_c:?}, {head_c:?}) pos={pos}: screened step_m1={screened_id} != unscreened argmax={unscreened_argmax}"
            );
        }

        // 2. M = 24 (`17 <= M <= 32` two-chunk `Q6KP`/`Q8P` path) `verify_batch_greedy` matches 24 sequential `step_m1` 24/24 bit-for-bit
        eng.reset()?;
        let v24 = eng.verify_batch_greedy(&blk24, 0)?;
        eng.reset()?;
        let mut s24 = Vec::with_capacity(blk24.len());
        for (i, &t) in blk24.iter().enumerate() {
            s24.push(eng.step_m1(t, i)?);
        }
        assert_eq!(
            v24, s24,
            "({trunk_c:?}, {head_c:?}) M=24 two-chunk screened verify_batch_greedy != sequential step_m1"
        );

        // 3. Full DFlash-2 greedy speculative generation with shortlist + screened head matches plain M = 1
        let mut plain = GlimmerCuda::open_default(&g, &sc, 256, 64, false, None, 0, Some(0))?;
        let prompt: Vec<u32> = (0..20u32).map(|i| (i * 37 + 13) % vocab).collect();
        let (plain_out, _) = plain.generate_stream(&prompt, 24, None, &mut |_| true)?;
        eng.reset()?;
        let (spec_out, st) = eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
        assert_eq!(spec_out, plain_out, "({trunk_c:?}, {head_c:?}) DFlash-2 + screened head diverged from plain");
        assert!(st.drafted > 0 && st.rounds > 0);
    }

    Ok(())
}

#[test]
fn glimmer_eval_logits_batch_invariance_and_ephemeral_slot_preservation() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_eval_logits_batch_invariance_and_ephemeral_slot_preservation: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_batch.gguf");
    let qsc_p = tmp.path().join("glimmer_batch.qsc");
    write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;

    let mut eng = GlimmerCuda::open_default(&g, &sc, 256, 64, false, None, 0, Some(0))?;
    assert!(eng.prefix_slot_count() >= 2, "expected >= 2 prefix slots, got {}", eng.prefix_slot_count());
    if eng.sm == cuda::runtime::Sm::Sm121a
        && cuda::runtime::Device::get(0)?.total_mem()? >= 48 * (1usize << 30)
    {
        assert!(!eng.is_glob_kv_q8(), "expected FP16 Global KV on >= 48 GiB GB10 Sm121a");
        assert_eq!(eng.prefix_slot_count(), 8, "expected 8 prefix slots on >= 48 GiB GB10 Sm121a");
    } else {
        let _ = eng.is_glob_kv_q8();
    }

    let chat_pfx: Vec<u32> = (0..32u32).map(|i| 50 + i).collect();
    let mut chat_follow = chat_pfx.clone();
    chat_follow.extend_from_slice(&[91, 92, 93]);
    let (cold_chat_logits, _) = eng.eval_logits(&chat_follow)?;

    let decision_pfx: Vec<u32> = (0..24u32).map(|i| 200 + i).collect();
    let suffixes: [&[u32]; 3] = [&[11, 12], &[13, 14, 15], &[16]];

    // Compute cold sequential reference logits for `decision_pfx ++ suf_i`
    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for suf in &suffixes {
        eng.reset()?;
        let mut full = decision_pfx.clone();
        full.extend_from_slice(suf);
        let (l, _) = eng.eval_logits(&full)?;
        seq_ref.push(l);
    }

    // Cold vs warm `eval_logits_batch_with_cached` accounting (`decisions.rs` HTTP flow where
    // `CudaGraph::prime_prefix_ephemeral` is a no-op `Ok(0)` before `eval_logits_batch_with_cached`):
    // - Cold request: `last_prefix_hit() == 0` (`initial_hit == 0`), `total_cached == (Q - 1) * P`
    // - Warm repeat (no competing warm chat slot): `last_prefix_hit() == P`, `total_cached == Q * P`.
    eng.reset()?;
    let (_, cold_cached) = eng.eval_logits_batch_with_cached(&decision_pfx, &suffixes)?;
    assert_eq!(eng.last_prefix_hit(), 0, "cold decision batch must report initial_hit == 0");
    assert_eq!(
        cold_cached,
        (suffixes.len() - 1) * decision_pfx.len(),
        "cold decision batch must not over-count question 0 prefix as cached"
    );
    let (_, warm_cached) = eng.eval_logits_batch_with_cached(&decision_pfx, &suffixes)?;
    assert_eq!(
        eng.last_prefix_hit(),
        decision_pfx.len(),
        "warm repeat decision batch must hit ephemeral slot"
    );
    assert_eq!(
        warm_cached,
        suffixes.len() * decision_pfx.len(),
        "warm repeat decision batch must reuse prefix across all Q questions"
    );

    // Prime warm chat prefix (`ephemeral = false`)
    eng.reset()?;
    let primed = eng.prime_prefix_with_policy(&chat_pfx, false)?;
    assert_eq!(primed, chat_pfx.len());

    // (a) Empty suffix `&[]` returns `Err` containing `"empty suffix in eval_logits_batch"`
    let bad_sufs: [&[u32]; 2] = [&[11, 12], &[]];
    let err = eng
        .eval_logits_batch(&decision_pfx, &bad_sufs)
        .expect_err("empty suffix must fail");
    assert!(
        err.to_string().contains("empty suffix in eval_logits_batch"),
        "unexpected error message: {err:#}"
    );
    assert!(eng.eval_logits_batch(&decision_pfx, &[])?.is_empty());

    // (b) Batched logits match sequential `eval_logits(decision_pfx ++ suf_i)` within `< 1e-4`
    let batched = eng.eval_logits_batch(&decision_pfx, &suffixes)?;
    assert_eq!(batched.len(), suffixes.len());
    for (qi, (b, r)) in batched.iter().zip(&seq_ref).enumerate() {
        let diff = b.iter().zip(r).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "question {qi} batched vs sequential max_diff={diff} >= 1e-4");
    }

    // (c) Reversing suffix order produces `0.000000` max abs delta
    let rev_suffixes: [&[u32]; 3] = [suffixes[2], suffixes[1], suffixes[0]];
    let rev_batched = eng.eval_logits_batch(&decision_pfx, &rev_suffixes)?;
    for qi in 0..suffixes.len() {
        let rev_qi = suffixes.len() - 1 - qi;
        let delta = batched[qi]
            .iter()
            .zip(&rev_batched[rev_qi])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(delta, 0.0, "question {qi} reverse-order delta={delta} != 0.000000");
    }

    // Even after multiple distinct ephemeral decision batches — INCLUDING direct Rust callers invoking
    // `prime_prefix_with_policy(..., true)` before `eval_logits_batch` or standalone — the warm chat slot
    // & its Global KV remain 100% intact!
    for round in 0..eng.prefix_slot_count() + 2 {
        let other_pfx: Vec<u32> = (0..20u32).map(|i| 300 + (round as u32 * 7 + i) % 180).collect();
        if round % 2 == 0 {
            let ep = eng.prime_prefix_with_policy(&other_pfx, true)?;
            assert_eq!(ep, other_pfx.len());
        }
        let _ = eng.eval_logits_batch(&other_pfx, &[&[21, 22], &[23, 24]])?;
    }

    // Standalone `prime_prefix_with_policy(..., true)` without `eval_logits_batch` also preserves warm chat Global KV!
    let solo_ephemeral: Vec<u32> = (0..22u32).map(|i| 410 + i).collect();
    assert_eq!(eng.prime_prefix_with_policy(&solo_ephemeral, true)?, solo_ephemeral.len());

    // (d) `restore_prefix_or_reset` on a turn continuing `chat_pfx` still hits `chat_pfx.len()` and matches cold logits!
    let hit = eng.restore_prefix_or_reset(&chat_follow)?;
    assert_eq!(hit, chat_pfx.len(), "ephemeral decision evaluation evicted or invalidated warm chat slot");
    let (warm_chat_logits, hit2) = eng.eval_logits(&chat_follow)?;
    assert_eq!(hit2, chat_pfx.len());
    let chat_diff = warm_chat_logits
        .iter()
        .zip(&cold_chat_logits)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(chat_diff < 1e-4, "warm chat logits after ephemeral decisions diff={chat_diff} >= 1e-4");

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_controlled_markov_pair(
    tgt_path: &Path,
    df_path: &Path,
    vocab: u32,
    unary_scores: &[(u32, f32)],
    default_unary: f32,
    pred_rows: &[(u32, [f32; 4])],
    succ_rows: &[(u32, [f32; 4])],
    default_succ: [f32; 4],
) -> Result<()> {
    const ALIGN: u64 = 32;
    let n_layer = 2u32;
    let n_embd = 256u32;
    let n_ff = 512u32;
    let n_head = 32u32;
    let n_kv_tgt = 2u32;
    let n_kv_df = 8u32;
    let head_dim = 128u32;
    let n_swa = 32u32;
    let rank = 256u32;
    let mask_id = vocab - 1;
    let logit_scale = 0.196_116_13f32;
    let softcap = 20.0f32;

    // Target GGUF (`BF16` embed & head so `embed_w[mask_id] = [1, 0, ...]` -> `output_norm` = `[16, 0, ...]`)
    {
        let is_swa = vec![true, false];
        let mut kv = Vec::new();
        let mut n_kv_entries = 0u64;
        put_kv_u32(&mut kv, "general.alignment", ALIGN as u32);
        n_kv_entries += 1;
        put_kv_str(&mut kv, "general.architecture", "muse-glimmer");
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.block_count", n_layer);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.context_length", 8192);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.embedding_length", n_embd);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", n_ff);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", n_head);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", n_kv_tgt);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", head_dim);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", head_dim);
        n_kv_entries += 1;
        put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5);
        n_kv_entries += 1;
        put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base", 500_000.0);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", n_swa);
        n_kv_entries += 1;
        put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &is_swa);
        n_kv_entries += 1;
        put_kv_f32(&mut kv, "muse-glimmer.logit_scale", logit_scale);
        n_kv_entries += 1;
        put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", softcap);
        n_kv_entries += 1;

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let mut emb = bf16_bytes((vocab * n_embd) as usize, 9101, 0.4);
        // Set `mask_id` row to `[1.0, 0.0, ..., 0.0]` so zero-layer DFlash-2 produces `[16.0, 0, ...]` after RMSNorm!
        let m_off = (mask_id as usize) * (n_embd as usize) * 2;
        for b in &mut emb[m_off..m_off + (n_embd as usize) * 2] {
            *b = 0;
        }
        emb[m_off..m_off + 2].copy_from_slice(&half::bf16::from_f32(1.0).to_le_bytes());
        tensors.push(("token_embd.weight".into(), vec![n_embd as u64, vocab as u64], 30, emb));

        // Target `output.weight` (`BF16 [vocab, n_embd]`): column 0 drives DFlash-2 unary score (`16 * w0 * scale` + softcap),
        // while columns `1..n_embd` drive diverse target logits on non-mask embeddings.
        let mut out_w = bf16_bytes((vocab * n_embd) as usize, 9202, 1.5);
        let inv_16_sc = 1.0f32 / (16.0 * logit_scale);
        let invert_softcap = |target_u: f32| -> f32 {
            let clamped = (target_u / softcap).clamp(-0.999, 0.999);
            let pre_cap = softcap * clamped.atanh();
            pre_cap * inv_16_sc
        };
        if !unary_scores.is_empty() {
            let def_w0 = half::bf16::from_f32(invert_softcap(default_unary)).to_le_bytes();
            for v in 0..vocab as usize {
                let r0 = v * (n_embd as usize) * 2;
                out_w[r0..r0 + 2].copy_from_slice(&def_w0);
            }
            for &(vid, u_sc) in unary_scores {
                let r0 = (vid as usize) * (n_embd as usize) * 2;
                let w0 = half::bf16::from_f32(invert_softcap(u_sc)).to_le_bytes();
                out_w[r0..r0 + 2].copy_from_slice(&w0);
            }
        }
        tensors.push(("output.weight".into(), vec![n_embd as u64, vocab as u64], 30, out_w));
        let mut tgt_out_norm = f32_bytes(n_embd as usize, 9303, 1.0, 0.1);
        // Zero coordinate 0 of target `output_norm.weight` so column 0 of `output.weight` is a 100% orthogonal
        // DFlash-2 unary channel (`x_df2 = [16, 0, ...]`) that never alters target `ref_ids`!
        tgt_out_norm[0..4].copy_from_slice(&0.0f32.to_le_bytes());
        tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, tgt_out_norm));

        let q_dim = n_head * head_dim;
        let kv_dim = n_kv_tgt * head_dim;
        let push_nvfp4 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                          name: &str,
                          cols: u32,
                          rows: u32,
                          sc: f32,
                          isc: Option<f32>,
                          seed: u64| {
            let nb = (cols as usize / 16) * rows as usize;
            tensors.push((
                format!("{name}.weight"),
                vec![cols as u64, rows as u64],
                40,
                realistic_quant_blocks(Canonical::Nvfp4, nb, seed),
            ));
            tensors.push((format!("{name}.scale"), vec![1], 0, sc.to_le_bytes().to_vec()));
            if let Some(in_s) = isc {
                tensors.push((format!("{name}.input_scale"), vec![1], 0, in_s.to_le_bytes().to_vec()));
            }
        };
        for l in 0..n_layer {
            let p = format!("blk.{l}");
            let sl = (l as u64 + 1) * 3000;
            let asc = 7.5e-5 + (l as f32) * 1e-6;
            let fsc = 8.2e-5 + (l as f32) * 1e-6;
            tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 1, 1.0, 0.1)));
            tensors.push((format!("{p}.post_attention_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 2, 0.5, 0.05)));
            tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 3, 1.0, 0.1)));
            tensors.push((format!("{p}.post_ffw_norm.weight"), vec![n_embd as u64], 0, f32_bytes(n_embd as usize, sl + 4, 0.5, 0.05)));
            tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 5, 1.0, 0.1)));
            tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 0, f32_bytes(head_dim as usize, sl + 6, 1.0, 0.1)));
            push_nvfp4(&mut tensors, &format!("{p}.attn_q"), n_embd, q_dim, asc, None, sl + 10);
            push_nvfp4(&mut tensors, &format!("{p}.attn_k"), n_embd, kv_dim, asc, None, sl + 11);
            push_nvfp4(&mut tensors, &format!("{p}.attn_v"), n_embd, kv_dim, asc, None, sl + 12);
            push_nvfp4(&mut tensors, &format!("{p}.attn_gate"), n_embd, q_dim, asc, None, sl + 13);
            push_nvfp4(&mut tensors, &format!("{p}.attn_output"), q_dim, n_embd, asc, None, sl + 14);
            push_nvfp4(&mut tensors, &format!("{p}.ffn_gate"), n_embd, n_ff, fsc, Some(0.05), sl + 15);
            push_nvfp4(&mut tensors, &format!("{p}.ffn_up"), n_embd, n_ff, fsc, Some(0.05), sl + 16);
            push_nvfp4(&mut tensors, &format!("{p}.ffn_down"), n_ff, n_embd, fsc * 1.4, Some(0.05), sl + 17);
        }

        let mut offs = Vec::with_capacity(tensors.len());
        let mut off = 0u64;
        for (_, _, _, data) in &tensors {
            offs.push(off);
            off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&n_kv_entries.to_le_bytes());
        buf.extend_from_slice(&kv);
        for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
            put_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&o.to_le_bytes());
        }
        while buf.len() as u64 % ALIGN != 0 {
            buf.push(0);
        }
        let data_start = buf.len() as u64;
        for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
            while buf.len() as u64 - data_start < *o {
                buf.push(0);
            }
            buf.extend_from_slice(data);
        }
        std::fs::write(tgt_path, buf)?;
    }

    // DFlash-2 GGUF (`dflash.logit_scale` & `dflash.final_logit_softcapping` intentionally OMITTED!)
    {
        let dyn_dim = 4 * (n_embd / 16);
        let q_dim = n_head * head_dim;
        let kv_dim = n_kv_df * head_dim;
        let mut kv = Vec::new();
        let mut n_kv_entries = 0u64;
        put_kv_u32(&mut kv, "general.alignment", ALIGN as u32);
        n_kv_entries += 1;
        put_kv_str(&mut kv, "general.architecture", "dflash");
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.block_count", 1);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.context_length", 8192);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.embedding_length", n_embd);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.attention.head_count", n_head);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.attention.head_count_kv", n_kv_df);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.attention.key_length", head_dim);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.attention.value_length", head_dim);
        n_kv_entries += 1;
        put_kv_bool(&mut kv, "dflash.attention.causal", false);
        n_kv_entries += 1;
        put_kv_f32(&mut kv, "dflash.rope.freq_base", 500_000.0);
        n_kv_entries += 1;
        put_kv_f32(&mut kv, "dflash.attention.layer_norm_rms_epsilon", 1e-5);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.block_size", 16);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.conv_kernel_size", 2);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.conv_group_size", 16);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.selector_rank", rank);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.selector_top_k", 16);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "dflash.attention.sliding_window", n_swa);
        n_kv_entries += 1;
        put_kv_u32_arr(&mut kv, "dflash.target_layers", &[1, 2]);
        n_kv_entries += 1;
        put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", mask_id);
        n_kv_entries += 1;

        let mut sel_h = vec![0u8; (rank * n_embd * 2) as usize];
        let h_val = half::bf16::from_f32(1.0 / 16.0).to_le_bytes();
        for r in 0..4usize {
            let off = r * (n_embd as usize) * 2;
            sel_h[off..off + 2].copy_from_slice(&h_val);
        }

        let mut pred_b = vec![0u8; (vocab * rank * 2) as usize];
        for &(vid, coords) in pred_rows {
            for (c, &val) in coords.iter().enumerate() {
                let off = ((vid as usize) * (rank as usize) + c) * 2;
                pred_b[off..off + 2].copy_from_slice(&half::bf16::from_f32(val).to_le_bytes());
            }
        }
        let mut succ_b = vec![0u8; (vocab * rank * 2) as usize];
        for v in 0..vocab as usize {
            for (c, &val) in default_succ.iter().enumerate() {
                let off = (v * (rank as usize) + c) * 2;
                succ_b[off..off + 2].copy_from_slice(&half::bf16::from_f32(val).to_le_bytes());
            }
        }
        for &(vid, coords) in succ_rows {
            for (c, &val) in coords.iter().enumerate() {
                let off = ((vid as usize) * (rank as usize) + c) * 2;
                succ_b[off..off + 2].copy_from_slice(&half::bf16::from_f32(val).to_le_bytes());
            }
        }

        let ones_f32 = |n: u32| -> Vec<u8> {
            let mut b = Vec::with_capacity(n as usize * 4);
            for _ in 0..n {
                b.extend_from_slice(&1.0f32.to_le_bytes());
            }
            b
        };
        let zeros_bf16 = |n: u32| -> Vec<u8> { vec![0u8; n as usize * 2] };
        let zeros_f32 = |n: u32| -> Vec<u8> { vec![0u8; n as usize * 4] };

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        tensors.push(("selector_hidden.weight".into(), vec![n_embd as u64, rank as u64], 30, sel_h));
        tensors.push(("selector_predecessor.weight".into(), vec![rank as u64, vocab as u64], 30, pred_b));
        tensors.push(("selector_successor.weight".into(), vec![rank as u64, vocab as u64], 30, succ_b));
        tensors.push(("fc.weight".into(), vec![(n_embd * 2) as u64, n_embd as u64], 30, zeros_bf16(n_embd * 2 * n_embd)));
        tensors.push(("enc.output_norm.weight".into(), vec![n_embd as u64], 0, ones_f32(n_embd)));
        tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, ones_f32(n_embd)));

        let p = "blk.0";
        tensors.push((format!("{p}.attn_norm.weight"), vec![n_embd as u64], 0, ones_f32(n_embd)));
        tensors.push((format!("{p}.ffn_norm.weight"), vec![n_embd as u64], 0, ones_f32(n_embd)));
        tensors.push((format!("{p}.attn_q_norm.weight"), vec![head_dim as u64], 0, ones_f32(head_dim)));
        tensors.push((format!("{p}.attn_k_norm.weight"), vec![head_dim as u64], 0, ones_f32(head_dim)));
        tensors.push((format!("{p}.attn_conv_base"), vec![n_embd as u64, 2, 2], 0, zeros_f32(n_embd * 4)));
        tensors.push((format!("{p}.attn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, zeros_bf16(n_embd * dyn_dim)));
        tensors.push((format!("{p}.ffn_conv_base"), vec![n_embd as u64, 2, 2], 0, zeros_f32(n_embd * 4)));
        tensors.push((format!("{p}.ffn_conv_proj.weight"), vec![n_embd as u64, dyn_dim as u64], 30, zeros_bf16(n_embd * dyn_dim)));
        tensors.push((format!("{p}.attn_q.weight"), vec![n_embd as u64, q_dim as u64], 30, zeros_bf16(n_embd * q_dim)));
        tensors.push((format!("{p}.attn_k.weight"), vec![n_embd as u64, kv_dim as u64], 30, zeros_bf16(n_embd * kv_dim)));
        tensors.push((format!("{p}.attn_v.weight"), vec![n_embd as u64, kv_dim as u64], 30, zeros_bf16(n_embd * kv_dim)));
        tensors.push((format!("{p}.attn_output.weight"), vec![q_dim as u64, n_embd as u64], 30, zeros_bf16(q_dim * n_embd)));
        tensors.push((format!("{p}.ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 30, zeros_bf16(n_embd * n_ff)));
        tensors.push((format!("{p}.ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 30, zeros_bf16(n_embd * n_ff)));
        tensors.push((format!("{p}.ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 30, zeros_bf16(n_ff * n_embd)));

        let mut offs = Vec::with_capacity(tensors.len());
        let mut off = 0u64;
        for (_, _, _, data) in &tensors {
            offs.push(off);
            off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&n_kv_entries.to_le_bytes());
        buf.extend_from_slice(&kv);
        for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
            put_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&o.to_le_bytes());
        }
        while buf.len() as u64 % ALIGN != 0 {
            buf.push(0);
        }
        let data_start = buf.len() as u64;
        for ((_, _, _, data), o) in tensors.iter().zip(&offs) {
            while buf.len() as u64 - data_start < *o {
                buf.push(0);
            }
            buf.extend_from_slice(data);
        }
        std::fs::write(df_path, buf)?;
    }
    Ok(())
}

#[test]
fn glimmer_dflash2_inherits_target_logit_scale_and_viterbi_beats_greedy_trap() -> Result<()> {
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in [
            "gl_df2_transitions",
            "gl_df2_selector_viterbi",
            "gl_df2_selector_tree",
        ] {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_dflash2_inherits_target_logit_scale_and_viterbi_beats_greedy_trap: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let tgt_p = tmp.path().join("glimmer_trap.gguf");
    let tgt_qsc_p = tmp.path().join("glimmer_trap.qsc");
    let df_p = tmp.path().join("dflash_trap.gguf");
    let df_qsc_p = tmp.path().join("dflash_trap.qsc");

    let anchor = 1u32;
    let tok_a = 10u32;
    let tok_b = 11u32;
    let tok_c = 12u32;
    // Step 0 unary: A = 5.0 > B = 4.5 > C = 4.0 (others -15.0).
    // Transitions: A -> * = -10.0, B -> C = +8.0, C -> C = +8.0!
    // Myopic greedy walk picks `[anchor, A, ...]`, whereas 3-step Viterbi DP picks `[anchor, B, C, C]`!
    write_controlled_markov_pair(
        &tgt_p,
        &df_p,
        256,
        &[(tok_a, 5.0), (tok_b, 4.5), (tok_c, 4.0)],
        -15.0,
        &[
            (anchor, [0.0, 0.0, 0.0, 0.0]),
            (tok_a, [10.0, 0.0, 0.0, 0.0]),
            (tok_b, [0.0, 8.0, 0.0, 0.0]),
            (tok_c, [0.0, 8.0, 0.0, 0.0]),
        ],
        &[
            (tok_a, [-1.0, 0.0, 0.0, 0.0]),
            (tok_b, [-1.0, 0.0, 0.0, 0.0]),
            (tok_c, [-1.0, 1.0, 0.0, 0.0]),
        ],
        [-1.0, 0.0, 0.0, 0.0],
    )?;

    let g = Gguf::open(&tgt_p)?;
    let dg = Gguf::open(&df_p)?;

    // 1. Scale & softcap inheritance from target GGUF when omitted by `dflash` GGUF
    let inherited = GlimmerDFlash2Config::from_gguf_with_target(&dg, Some(&g), 256)?;
    assert!(
        (inherited.logit_scale - 0.196_116_13).abs() < 1e-6,
        "expected inherited logit_scale ~0.19611613, got {}",
        inherited.logit_scale
    );
    assert!(
        (inherited.final_logit_softcapping - 20.0).abs() < 1e-6,
        "expected inherited final_logit_softcapping 20.0, got {}",
        inherited.final_logit_softcapping
    );
    let standalone = GlimmerDFlash2Config::from_gguf_with_target(&dg, None, 256)?;
    assert_eq!((standalone.logit_scale, standalone.final_logit_softcapping), (1.0, 0.0));

    // 2. Live GPU 3-step Viterbi DP vs myopic greedy walk (`LUNATIC_GLIMMER_VITERBI=0`)
    sidecar::build(&g, &tgt_qsc_p, 4096)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let sc = Sidecar::open(&tgt_qsc_p)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let emb_bytes = g.tensor_bytes("token_embd.weight")?.to_vec();
    let embed_w = MemBuffer::upload_host_mapped_or_device(&ctx, &emb_bytes)?;
    let w_out = QscLinear::upload_full(&ctx, &sc, "output.weight", None, false)?;
    let d_dummy_taps = cuda::runtime::DeviceBuffer::alloc(&ctx, 64 * 1024)?;

    let mut viterbi_block = Vec::new();
    {
        let mut df2 = GlimmerDFlash2Cuda::open(&dg, &dsc, &g, &ctx, &stream, &w_out, 32, d_dummy_taps.ptr(), None)?;
        df2.propose_block(&kernels, &stream, &embed_w, &w_out, anchor, 4, 3, &mut viterbi_block)?;
    }
    assert_eq!(
        viterbi_block,
        vec![anchor, tok_b, tok_c, tok_c],
        "default Viterbi DP failed to escape greedy trap: got {viterbi_block:?}"
    );

    let mut greedy_block = Vec::new();
    {
        // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("LUNATIC_GLIMMER_VITERBI", "0") };
        let _g_vit = EnvVarGuard("LUNATIC_GLIMMER_VITERBI");
        let mut df2 = GlimmerDFlash2Cuda::open(&dg, &dsc, &g, &ctx, &stream, &w_out, 32, d_dummy_taps.ptr(), None)?;
        df2.propose_block(&kernels, &stream, &embed_w, &w_out, anchor, 4, 3, &mut greedy_block)?;
    }
    assert_eq!(greedy_block[0], anchor);
    assert_eq!(
        greedy_block[1], tok_a,
        "LUNATIC_GLIMMER_VITERBI=0 should take myopic step-0 greedy token A={tok_a}, got {greedy_block:?}"
    );

    Ok(())
}

#[test]
fn glimmer_tree16_and_tree32_zero_sync_greedy_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_tree16_and_tree32_zero_sync_greedy_parity: no CUDA GPU");
        return Ok(());
    }

    // Part A: Controlled synthetic model where `TREE=32` places the true target continuation at physical
    // node indices `>= 16` (outside `TREE=16`!), proving 32-bit `anc_mask` + 8-bit `gl_commit_path` compaction!
    {
        let tmp = tempfile::tempdir()?;
        let tgt_p = tmp.path().join("glimmer_t32.gguf");
        let tgt_qsc_p = tmp.path().join("glimmer_t32.qsc");
        let df_p = tmp.path().join("dflash_t32.gguf");
        let df_qsc_p = tmp.path().join("dflash_t32.qsc");

        // First write baseline pair so we can inspect target's exact 24-token greedy sequence on `prompt`
        write_controlled_markov_pair(&tgt_p, &df_p, 256, &[], -15.0, &[], &[], [0.0; 4])?;
        let g0 = Gguf::open(&tgt_p)?;
        sidecar::build(&g0, &tgt_qsc_p, 4096)?;
        let sc0 = Sidecar::open(&tgt_qsc_p)?;
        let prompt: Vec<u32> = (0..36u32).map(|i| (i * 5 + 3) % 200).collect(); // len 36 > n_swa=32 (wraps SWA!)

        let mut plain = GlimmerCuda::open_default(&g0, &sc0, 256, 64, true, None, 0, Some(0))?;
        // Verify `verify_block_check_n` 16/16 and 32/32 parity first
        let blk32: Vec<u32> = (0..32u32).map(|i| (i * 7 + 1) % 240).collect();
        plain.reset()?;
        let v16 = plain.verify_block_check_n(&blk32[..16])?;
        plain.reset()?;
        let v32 = plain.verify_block_check_n(&blk32)?;
        plain.reset()?;
        let mut s32 = Vec::with_capacity(32);
        for (pos, &t) in blk32.iter().enumerate() {
            s32.push(plain.step_m1(t, pos)?);
        }
        assert_eq!(v16, &s32[..16], "verify_block_check_n(16) != sequential step_m1");
        assert_eq!(v32, s32, "verify_block_check_n(32) != sequential step_m1");

        plain.reset()?;
        let (plain_ids, _) = plain.generate_stream(&prompt, 24, None, &mut |_| true)?;
        drop(plain);
        drop(sc0);
        drop(g0);

        // Pick 14 non-colliding decoy tokens `d[0..14]` distinct from `plain_ids`
        let used: HashSet<u32> = plain_ids.iter().copied().collect();
        let decoys: Vec<u32> = (20u32..240).filter(|t| !used.contains(t)).take(14).collect();
        let (t0, t1, t2) = (plain_ids[0], plain_ids[1], plain_ids[2]);

        // Exact 15-decoy log-softmax frontier budget (`14` decoys + `t1` + `t2` <= 16 top-K slots),
        // keeping `output.weight` column-0 values well-conditioned in `[-0.65, +1.45]`:
        // - Root `0 -> d[0..14]` = 14 nodes (`unary 4.40..4.14`, `path_score ~ -2.65..-3.17`)
        // - `d[0] -> d[1]` = 1 sharp depth-2 decoy node (`+12.0` transition to `d[1]` ONLY -> `mass ~ 1.0`,
        //   `path_score ~ -2.65`)
        // - `d[1..14] -> *` = uniform `0.0` transitions (`mass ~ 16`, depth-2 children at `~ -5.5 << -3.45`)
        // Total decoy nodes above `(0 -> t1)` (`unary = 4.00`, `path_score ~ -3.45`) = `14 + 1 = 15` (`nodes 1..=15`),
        // placing `(0 -> t1)` at physical node `16` (`>= 16`) and `(16 -> t2)` (`+12.0` sharp transition) at node `17`!
        let mut unary: Vec<(u32, f32)> = decoys
            .iter()
            .enumerate()
            .map(|(i, &d)| (d, 4.40 - (i as f32) * 0.02))
            .collect();
        unary.push((t1, 4.00));
        if t2 != t1 {
            unary.push((t2, 3.90));
        }

        let mut preds = vec![
            (decoys[0], [12.0, 0.0, 0.0, 0.0]),
            (t1, [0.0, 12.0, 0.0, 0.0]),
        ];
        if t0 != t1 && t0 != decoys[0] {
            preds.push((t0, [0.0, 0.0, 0.0, 0.0]));
        }

        let mut succs = vec![(decoys[1], [1.0, 0.0, 0.0, 0.0])];
        if t2 == t1 {
            succs.push((t1, [0.0, 1.0, 0.0, 0.0]));
        } else {
            succs.push((t2, [0.0, 1.0, 0.0, 0.0]));
        }

        write_controlled_markov_pair(&tgt_p, &df_p, 256, &unary, -2.0, &preds, &succs, [0.0, 0.0, 0.0, 0.0])?;
        let g = Gguf::open(&tgt_p)?;
        let dg = Gguf::open(&df_p)?;
        sidecar::build(&g, &tgt_qsc_p, 4096)?;
        sidecar::build(&dg, &df_qsc_p, 4096)?;
        let sc = Sidecar::open(&tgt_qsc_p)?;
        let dsc = Sidecar::open(&df_qsc_p)?;

        // Confirm directly with `enqueue_propose_tree_block(..., 32, ...)` + `read_proposed_tree`
        // that `t1` is placed at a physical node index `>= 16`!
        {
            let dev = Device::get(0)?;
            let sm = Sm::from_cc(dev.compute_capability()?);
            let ctx = Context::primary(&dev)?;
            let stream = Stream::new(&ctx, 0)?;
            let kernels = Kernels::load_auto(&ctx, sm)?;
            let emb_bytes = g.tensor_bytes("token_embd.weight")?.to_vec();
            let embed_w = MemBuffer::upload_host_mapped_or_device(&ctx, &emb_bytes)?;
            let w_out = QscLinear::upload_full(&ctx, &sc, "output.weight", None, false)?;
            let d_dummy_taps = cuda::runtime::DeviceBuffer::alloc(&ctx, 64 * 1024)?;
            let d_dst_toks = cuda::runtime::DeviceBuffer::alloc(&ctx, 256)?;
            let d_dst_frame = cuda::runtime::DeviceBuffer::alloc(&ctx, 256)?;
            let mut df2 = GlimmerDFlash2Cuda::open(&dg, &dsc, &g, &ctx, &stream, &w_out, 32, d_dummy_taps.ptr(), None)?;
            let n32 = df2.enqueue_propose_tree_block(
                &kernels,
                &stream,
                &embed_w,
                &w_out,
                t0,
                prompt.len(),
                32,
                d_dst_toks.ptr(),
                d_dst_frame.ptr(),
            )?;
            assert_eq!(n32, 32);
            stream.synchronize()?;
            let mut prop_toks = Vec::new();
            let mut prop_parents = [0u32; 32];
            df2.read_proposed_tree(32, &mut prop_toks, &mut prop_parents)?;
            assert!(
                !prop_toks[1..16].contains(&t1),
                "expected t1={t1} outside nodes 1..16, got {:?}",
                &prop_toks[..16]
            );
            let idx_hi = (16..32)
                .find(|&i| prop_toks[i] == t1 && prop_parents[i] == 0)
                .expect("expected t1 at physical node index >= 16 in 32-node tree");
            assert!(idx_hi >= 16);
            let idx_hi2 = (16..32)
                .find(|&i| prop_toks[i] == t2 && prop_parents[i] == idx_hi as u32)
                .expect("expected child t2 at physical node index >= 16 under t1");
            assert!(idx_hi2 > idx_hi);
        }

        // Re-check plain M = 1 on the rebuilt target GGUF (`tgt_out_norm[0] == 0` keeps target sequence identical)
        let mut plain2 = GlimmerCuda::open_default(&g, &sc, 256, 64, true, None, 0, Some(0))?;
        let (ref_ids, _) = plain2.generate_stream(&prompt, 24, None, &mut |_| true)?;
        let ref_follow = plain2.step_m1(*ref_ids.last().unwrap(), plain2.pos())?;

        // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");

        let mut accepted_by_mode = [0usize; 3];
        for (mi, tree_env) in ["0", "16", "32"].iter().enumerate() {
            unsafe { std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env) };
            let _g_tree = EnvVarGuard("LUNATIC_GLIMMER_TREE");
            let mut eng = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
            let (ids, st) = eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
            let follow = eng.step_m1(*ids.last().unwrap(), eng.pos())?;
            assert_eq!(ids, ref_ids, "LUNATIC_GLIMMER_TREE={tree_env} 24-token sequence diverged from M=1");
            assert_eq!(
                follow, ref_follow,
                "LUNATIC_GLIMMER_TREE={tree_env} post-compaction step_m1 token diverged from M=1"
            );
            accepted_by_mode[mi] = st.accepted;
        }
        assert!(
            accepted_by_mode[2] >= 2 && accepted_by_mode[2] > accepted_by_mode[1],
            "expected TREE=32 to accept >=2 tokens from physical >=16 branch missed by TREE=16 (accepted: tree16={}, tree32={})",
            accepted_by_mode[1],
            accepted_by_mode[2]
        );
    }

    // Part B: Multi-layer `NVFP4` target + 5-layer `NVFP4` `DFlash-2` past SWA wrap (`TREE=0`, `16`, `32` vs `--no-draft`)
    {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_nvfp4_tree.gguf");
        let qsc_p = tmp.path().join("glimmer_nvfp4_tree.qsc");
        let df_p = tmp.path().join("dflash_nvfp4_tree.gguf");
        let df_qsc_p = tmp.path().join("dflash_nvfp4_tree.qsc");

        write_glimmer_gguf(&gguf_p, 8, 256, 512, 32, 2, 128, 32, 512, Canonical::Nvfp4, false)?;
        write_glimmer_dflash2_gguf(&df_p, 5, 256, 512, 32, 8, 128, 32, 512, &[1, 3, 5, 7, 8], Canonical::Nvfp4)?;

        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;
        let dg = Gguf::open(&df_p)?;
        sidecar::build(&dg, &df_qsc_p, 4096)?;
        let dsc = Sidecar::open(&df_qsc_p)?;

        let prompt: Vec<u32> = (0..40u32).map(|i| (i * 9 + 7) % 400).collect();
        let mut plain = GlimmerCuda::open_default(&g, &sc, 256, 64, true, None, 0, Some(0))?;
        let (plain_ids, _) = plain.generate_stream(&prompt, 24, None, &mut |_| true)?;
        let plain_follow = plain.step_m1(*plain_ids.last().unwrap(), plain.pos())?;

        for tree_env in ["0", "16", "32"] {
            // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
            unsafe { std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env) };
            let _g_tree = EnvVarGuard("LUNATIC_GLIMMER_TREE");
            let mut spec = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
            let (ids, st) = spec.generate_stream(&prompt, 24, None, &mut |_| true)?;
            let follow = spec.step_m1(*ids.last().unwrap(), spec.pos())?;
            assert_eq!(ids, plain_ids, "NVFP4 LUNATIC_GLIMMER_TREE={tree_env} diverged from M=1");
            assert_eq!(follow, plain_follow, "NVFP4 LUNATIC_GLIMMER_TREE={tree_env} follow-up step_m1 diverged");
            assert!(st.drafted > 0 && st.rounds > 0);
        }
    }

    Ok(())
}

#[test]
fn glimmer_sampled_t06_on_gpu_dflash2_and_burst_exact_seeded_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_sampled_t06_on_gpu_dflash2_and_burst_exact_seeded_parity: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_sampled.gguf");
    let qsc_p = tmp.path().join("glimmer_sampled.qsc");
    let df_p = tmp.path().join("dflash_sampled.gguf");
    let df_qsc_p = tmp.path().join("dflash_sampled.qsc");

    // Wide-margin NVFP4 synthetic weights (`output.scale = 5.5e-4` gives well-separated logits across top-20
    // candidates at `T = 0.6` while remaining stochastic and below the `20.0` softcap).
    write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
    {
        // Patch `output.scale` from `1.15e-4` -> `5.5e-4` for wide-margin stochastic separation
        let mut raw = std::fs::read(&gguf_p)?;
        let pat = 1.15e-4f32.to_le_bytes();
        let rep = 5.5e-4f32.to_le_bytes();
        if let Some(pos) = raw.windows(4).rposition(|w| w == pat) {
            raw[pos..pos + 4].copy_from_slice(&rep);
            std::fs::write(&gguf_p, raw)?;
        }
    }
    write_glimmer_dflash2_gguf(&df_p, 2, 256, 512, 32, 8, 128, 64, 512, &[1, 2, 3, 4], Canonical::Nvfp4)?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 13 + 9) % 450).collect();
    let sample_cfg = CudaSampleCfg {
        temp: 0.6,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
    };
    let seed = 424_242u64;

    // 0. Greedy baseline to confirm `T = 0.6` is genuinely non-greedy
    let mut plain_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, true, None, 0, Some(0))?;
    let (greedy_ids, _) = plain_eng.generate_stream(&prompt, 32, None, &mut |_| true)?;

    // 1. Plain `M = 1` (`n_draft = 0`, `LUNATIC_SUFFIX=0`) on-GPU `ink2_sample_rows_f32`
    let m1_sampled_ids = {
        // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        plain_eng.reset()?;
        let (ids, st) = plain_eng.generate_stream(&prompt, 32, Some((&sample_cfg, seed)), &mut |_| true)?;
        assert_eq!(st.drafted, 0, "expected 0 drafted tokens with n_draft=0 + LUNATIC_SUFFIX=0");
        ids
    };
    assert_eq!(m1_sampled_ids.len(), 32);
    assert_ne!(m1_sampled_ids, greedy_ids, "expected T=0.6 sampled output to differ from T=0 greedy output");

    // 2. Speculative `n_draft = 15` (`DFlash-2` + `SuffixDrafter`) on-GPU `ink2_sample_rows_f32`
    let mut spec_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
    let (df2_sampled_ids, st_df2) =
        spec_eng.chat_stream_with_prediction(&prompt, 32, Some((&sample_cfg, seed)), None, &[], &mut |_| true)?;
    assert!(st_df2.drafted > 0 && st_df2.rounds > 0, "expected DFlash-2 speculative rounds at T=0.6");
    assert_eq!(
        df2_sampled_ids, m1_sampled_ids,
        "T=0.6 DFlash-2 + SuffixDrafter on-GPU sampled tokens diverged from M=1 (32/32 required)"
    );

    // 3. Speculative `n_draft = 15` + `BurstEdit` (`prediction_tokens` matching `m1_sampled_ids[..20]`)
    //    exercising multi-token acceptance (`accepted >= 8`) + position-seeded bonus token at `T = 0.6`!
    spec_eng.reset()?;
    let mut pred_span = vec![499, 500];
    pred_span.extend_from_slice(&m1_sampled_ids[..24]);
    let (burst_sampled_ids, st_burst) = spec_eng.chat_stream_with_prediction(
        &prompt,
        32,
        Some((&sample_cfg, seed)),
        Some(&pred_span),
        &[],
        &mut |_| true,
    )?;
    assert!(
        st_burst.accepted >= 8,
        "expected >= 8 accepted speculative tokens with matching BurstEdit span at T=0.6, got {}",
        st_burst.accepted
    );
    assert_eq!(
        burst_sampled_ids, m1_sampled_ids,
        "T=0.6 DFlash-2 + BurstEdit on-GPU sampled tokens diverged from M=1 (32/32 required)"
    );

    Ok(())
}
