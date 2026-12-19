#![cfg(feature = "cuda")]

mod common;
use anyhow::Result;
use common::finite_quant_blocks;
use cuda::glimmer::GlimmerCuda;
use cuda::runtime::{cubin_kernel_names, has_cuda_gpu};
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
    c.ggml() as u32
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
            finite_quant_blocks(c, nb, seed),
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
    let out_sc = if canon == Canonical::Nvfp4 { Some(1.15e-4) } else { None };
    push_q(&mut tensors, "output", n_embd, vocab, canon, out_sc, None, 202);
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
