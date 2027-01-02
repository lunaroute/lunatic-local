#![cfg(feature = "cuda")]

mod common;
use anyhow::Result;
use common::finite_quant_blocks;
use cuda::glimmer::{sample_point_mass_spec_step, GlimmerCuda};
use cuda::DFlashCuda;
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
use std::sync::Arc;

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
    common::write_toy_dflash2_selector(path, n_layer, n_embd, n_ff, n_head, n_kv, head_dim, n_swa, vocab, target_layers, canon, 16, 16)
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
    let cfg_top1 = CudaSampleCfg { temp: 0.8, top_k: 1, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
    let mut rng = 12345u64;
    for _ in 0..64 {
        let (acc, tok) = sample_point_mass_spec_step(&logits, 2, &cfg_top1, &mut rng);
        assert!(acc && tok == 2, "top_k=1 matching proposal must accept 100%");
    }

    // 2. Edge case: p_target(d_k) == 0.0 (top_k = 2 -> only tokens {2, 3} survive; propose token 4)
    let cfg_top2 = CudaSampleCfg { temp: 0.8, top_k: 2, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
    for _ in 0..64 {
        let (acc, tok) = sample_point_mass_spec_step(&logits, 4, &cfg_top2, &mut rng);
        assert!(!acc && (tok == 2 || tok == 3), "excluded proposal must reject and sample inside top-2");
    }

    // 3. Exact marginal distribution match across distinct proposals d_k
    let cfg_mix = CudaSampleCfg { temp: 0.9, top_k: 5, top_p: 0.92, min_p: 0.03, presence_penalty: 0.0 };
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

/// On Blackwell (`has_nvfp4_hw()`) every batch size of the NVFP4 trunk runs through the same
/// repacked `W4A4`/`W4A16` kernels, so a verify block reproduces sequential `M = 1` decode
/// bit-for-bit and these tests assert exact equality. On Ampere (`sm_86`) the trunk dispatches
/// `M = 1` to `qsc_gemv_nvfp4_m1*`, `M <= 16` to `qsc_gemm_imma32_nvfp4_m16` and `M >= 17` to
/// the `*_64x128`/`*_128x128` tiles: different reduction orders, and a token whose top-two
/// logits are within a hair of each other flips. The toy checkpoints here have `~1e-4` margins
/// almost everywhere, so the Ampere assertions allow a mismatch exactly where the sequential
/// path's own top-two margin is below [`NEAR_TIE`].
const NEAR_TIE: f32 = 1e-2;

fn cross_m_bit_exact() -> bool {
    if !cuda::runtime::has_cuda_gpu() {
        return false;
    }
    match Device::get(0) {
        Ok(d) => d.sm().map(|sm| sm.has_nvfp4_hw()).unwrap_or(false),
        Err(_) => false,
    }
}

/// Sequential `M = 1` argmaxes along `toks` plus each step's top-two logit margin.
fn sequential_ids_with_margins(eng: &mut GlimmerCuda, toks: &[u32]) -> Result<(Vec<u32>, Vec<f32>)> {
    eng.reset()?;
    let mut ids = Vec::with_capacity(toks.len());
    let mut margins = Vec::with_capacity(toks.len());
    for (pos, &t) in toks.iter().enumerate() {
        let (tok, logits) = eng.step_logits(t, pos)?;
        let mut sorted = logits.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        margins.push(sorted.first().zip(sorted.get(1)).map(|(a, b)| a - b).unwrap_or(f32::MAX));
        ids.push(tok);
    }
    Ok((ids, margins))
}

fn top2_margin(logits: &[f32]) -> f32 {
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted.first().zip(sorted.get(1)).map(|(a, b)| a - b).unwrap_or(f32::MAX)
}

/// Top-two margins of the `M = 1` logits that produced `ids` after `prompt` on `eng`
/// (`eval_logits(prompt)` then one `step_logits` per token), for [`assert_generated_matches`].
fn generated_margins(eng: &mut GlimmerCuda, prompt: &[u32], ids: &[u32]) -> Result<Vec<f32>> {
    eng.reset()?;
    let (logits, _) = eng.eval_logits(prompt)?;
    let mut margins = vec![top2_margin(&logits)];
    for (i, &t) in ids.iter().enumerate() {
        if i + 1 == ids.len() {
            break;
        }
        let (_, l) = eng.step_logits(t, prompt.len() + i)?;
        margins.push(top2_margin(&l));
    }
    Ok(margins)
}

/// A greedy generation (`got`) must equal plain `M = 1` decoding (`want`); off Blackwell the two
/// may part exactly at a near tie of the sequential path (`margins[i] < NEAR_TIE`), after which
/// they are different continuations. Returns the first differing index (or `want.len()`).
fn assert_generated_matches(what: &str, got: &[u32], want: &[u32], margins: &[f32]) -> usize {
    let div = got.iter().zip(want).position(|(g, w)| g != w).unwrap_or(if got.len() == want.len() { want.len() } else { got.len().min(want.len()) });
    if cross_m_bit_exact() || div == want.len() && got.len() == want.len() {
        assert_eq!(got, want, "{what}: greedy speculative tokens diverged from plain M = 1");
        return div;
    }
    let m = margins.get(div).copied().unwrap_or(f32::MAX);
    assert!(
        m < NEAR_TIE,
        "{what}: generated token {div} differs (got {:?}, want {:?}) with a sequential top-two margin of {m:.4e} >= {NEAR_TIE}: not a near tie",
        got.get(div),
        want.get(div)
    );
    eprintln!("{what}: parts from plain M = 1 at token {div} (sequential top-two margin {m:.4e})");
    div
}

/// `got` must equal `want`; off Blackwell every differing position must be a near tie of the
/// sequential path (`margins[i] < NEAR_TIE`).
fn assert_block_matches_sequential(what: &str, got: &[u32], want: &[u32], margins: &[f32]) {
    if cross_m_bit_exact() {
        assert_eq!(got, want, "{what}: verify block != sequential M = 1 decode");
        return;
    }
    assert_eq!(got.len(), want.len(), "{what}: length");
    let flips: Vec<(usize, u32, u32, f32)> = got
        .iter()
        .zip(want)
        .zip(margins)
        .enumerate()
        .filter(|(_, ((g, w), _))| g != w)
        .map(|(i, ((g, w), m))| (i, *g, *w, *m))
        .collect();
    for (i, g, w, m) in &flips {
        assert!(
            m < &NEAR_TIE,
            "{what}: position {i} differs (verify {g} vs sequential {w}) with a top-two margin of {m:.4e} >= {NEAR_TIE}: not a near tie"
        );
    }
    if !flips.is_empty() {
        eprintln!("{what}: {} near-tie argmax flip(s) on this architecture: {:?}", flips.len(), flips.iter().map(|(i, ..)| i).collect::<Vec<_>>());
    }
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
    let plain_margins = generated_margins(&mut plain_eng, &prompt, &plain_ids)?;

    // 1. Greedy DFlash-2 (n_draft = 15 and n_draft = 7) bit-exact equivalence vs plain M = 1
    for nd in [15usize, 7] {
        spec_eng.reset()?;
        spec_eng.set_n_draft(nd);
        let (spec_ids, st) = spec_eng.chat_stream_with_prediction(&prompt, 40, None, None, &[], &mut |_| true)?;
        assert_generated_matches(&format!("DFlash-2 n_draft={nd}"), &spec_ids, &plain_ids, &plain_margins);
        assert!(st.drafted > 0 && st.rounds > 0, "DFlash-2 n_draft={nd} did not run speculative rounds");
    }

    // 2. Multi-turn PrefixSlot restore with DFlash-2 active matches cold plain M = 1
    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&plain_ids[..16]);
    turn2.extend_from_slice(&[77, 88, 99, 111]);
    plain_eng.reset()?;
    let (plain_t2, _) = plain_eng.generate_stream(&turn2, 24, None, &mut |_| true)?;
    let t2_margins = generated_margins(&mut plain_eng, &turn2, &plain_t2)?;
    let (spec_t2, st_t2) = spec_eng.chat_stream_with_prediction(&turn2, 24, None, None, &[], &mut |_| true)?;
    assert!(st_t2.cached_tokens >= 24, "expected PrefixSlot hit on Turn 2, got {}", st_t2.cached_tokens);
    assert_generated_matches("Turn 2 PrefixSlot + DFlash-2", &spec_t2, &plain_t2, &t2_margins);

    // 3. BurstEdit (`prediction_tokens`) matching plain_ids achieves >= 14 accepted tokens in 1 M=16 round + exact parity
    spec_eng.reset()?;
    spec_eng.set_n_draft(15);
    let mut pred_span = vec![123, 234];
    pred_span.extend_from_slice(&plain_ids[..24]);
    let (burst_ids, st_burst) =
        spec_eng.chat_stream_with_prediction(&prompt, 40, None, Some(&pred_span), &[], &mut |_| true)?;
    let burst_div = assert_generated_matches("BurstEdit + DFlash-2", &burst_ids, &plain_ids, &plain_margins);
    if cross_m_bit_exact() || burst_div >= 24 {
        assert!(
            st_burst.accepted >= 14,
            "expected BurstEdit to accept >= 14 tokens from matching prediction span, got {}",
            st_burst.accepted
        );
    }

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

        // 2. M = 24 (`17 <= M <= 32` two-chunk `Q6KP`/`Q8P` path) `verify_batch_greedy` matches unscreened
        //    `M = 24` 24/24 bit-for-bit across all 4 pairs (and 24/24 vs sequential `step_m1` on `NVFP4`
        //    trunk; `>= 23/24` vs `step_m1` on `Q8_1_16`-activation `Q6_K`/`Q8_0` trunks where `_m32_tc`
        //    IMMA vs `_m1` GEMV reduction order can straddle one `Q8_1_16` `.5` rounding boundary).
        let no_scr_var = if head_c == Canonical::Q6K { "LUNATIC_NO_Q6KP" } else { "LUNATIC_NO_Q8P" };
        let mut unscreened_spec = {
            unsafe { std::env::set_var(no_scr_var, "1") };
            let _g_noscr = EnvVarGuard(no_scr_var);
            GlimmerCuda::open_default(&g, &sc, 256, 64, false, Some((&dg, &dsc)), 15, Some(0))?
        };
        assert!(!unscreened_spec.lm_head_is_q6kp() && !unscreened_spec.lm_head_is_q8p());
        eng.reset()?;
        let v24 = eng.verify_batch_greedy(&blk24, 0)?;
        let v24_unscreened = unscreened_spec.verify_batch_greedy(&blk24, 0)?;
        assert_eq!(
            v24, v24_unscreened,
            "({trunk_c:?}, {head_c:?}) M=24 two-chunk screened verify_batch_greedy != unscreened M=24"
        );
        eng.reset()?;
        let mut s24 = Vec::with_capacity(blk24.len());
        for (i, &t) in blk24.iter().enumerate() {
            s24.push(eng.step_m1(t, i)?);
        }
        if trunk_c == Canonical::Nvfp4 && cross_m_bit_exact() {
            assert_eq!(
                v24, s24,
                "({trunk_c:?}, {head_c:?}) M=24 two-chunk screened verify_batch_greedy != sequential step_m1"
            );
        } else {
            let m24_eq = v24.iter().zip(&s24).filter(|(a, b)| a == b).count();
            assert!(
                m24_eq >= 23,
                "({trunk_c:?}, {head_c:?}) M=24 verify vs step_m1 matched only {m24_eq}/24 (< 23/24)"
            );
        }

        // 3. Full DFlash-2 greedy speculative generation with shortlist + screened head matches unscreened
        //    DFlash-2 24/24 bit-for-bit across all 4 pairs (and plain M = 1 24/24 on `Q8`/`NVFP4` trunks).
        let mut plain = GlimmerCuda::open_default(&g, &sc, 256, 64, false, None, 0, Some(0))?;
        let prompt: Vec<u32> = (0..20u32).map(|i| (i * 37 + 13) % vocab).collect();
        let (plain_out, _) = plain.generate_stream(&prompt, 24, None, &mut |_| true)?;
        eng.reset()?;
        let (spec_out, st) = eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
        unscreened_spec.reset()?;
        let (unscreened_out, _) = unscreened_spec.generate_stream(&prompt, 24, None, &mut |_| true)?;
        assert_eq!(
            spec_out, unscreened_out,
            "({trunk_c:?}, {head_c:?}) DFlash-2 + screened head diverged from unscreened DFlash-2"
        );
        if trunk_c != Canonical::Q6K {
            assert_eq!(spec_out, plain_out, "({trunk_c:?}, {head_c:?}) DFlash-2 + screened head diverged from plain");
        }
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

    // (e) Partial `StashedChatGlobKv` safety: if `prime_prefix_with_policy(&short_ephemeral, true)` backs up
    // only `[0..12)` (`copy_end = 12 < chat_pfx.len() = 32`) and an unstashed `eval_logits` then overwrites
    // `[0..28)` (`write_end = 28 > copy_end`), `record_kv_written` must truncate `st.saved_tokens` so
    // `restore_prefix_or_reset(&chat_follow)` never claims corrupted un-backed-up Global KV in `[12..28)`.
    assert_eq!(eng.prime_prefix_with_policy(&chat_pfx, false)?, chat_pfx.len());
    let short_ephemeral: Vec<u32> = (0..12u32).map(|i| 440 + i).collect();
    assert_eq!(eng.prime_prefix_with_policy(&short_ephemeral, true)?, short_ephemeral.len());
    let longer_divergent: Vec<u32> = (0..28u32).map(|i| 460 + i).collect();
    let _ = eng.eval_logits(&longer_divergent)?;
    let hit_after_overwrite = eng.restore_prefix_or_reset(&chat_follow)?;
    assert_eq!(
        hit_after_overwrite, 0,
        "must not restore 32-tok chat slot when un-backed-up Global KV [12..28) was overwritten"
    );
    let (recomputed_chat_logits, hit3) = eng.eval_logits(&chat_follow)?;
    assert_eq!(hit3, 0);
    let recomputed_diff = recomputed_chat_logits
        .iter()
        .zip(&cold_chat_logits)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        recomputed_diff < 1e-4,
        "chat logits after partial-stash overwrite must match cold baseline, diff={recomputed_diff}"
    );

    // (f) Multi-token speculative verify partial-stash safety (`DFlash-2` greedy tree verify & `T > 0` sampled
    // block-16 verify): when `cur_pos = 8 < copy_end = 12 < cur_pos + m` (`24` or `40`) and `max_new = 2` keeps
    // `cur_pos + kv_consumed <= 10 <= copy_end` (`tok_hist.len() < 16` so `save_prefix_ckpt` is a no-op),
    // `note_glob_kv_dirtied(cur_pos, m)` must still truncate `st.saved_tokens` for the full `m` verified rows!
    let df_p = tmp.path().join("dflash_batch.gguf");
    let df_qsc_p = tmp.path().join("dflash_batch.qsc");
    write_glimmer_dflash2_gguf(&df_p, 2, 256, 512, 32, 8, 128, 64, 512, &[1, 2, 3, 4], Canonical::Nvfp4)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;
    let mut spec_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, false, Some((&dg, &dsc)), 15, Some(0))?;
    let (cold_spec_chat, _) = spec_eng.eval_logits(&chat_follow)?;
    let short_div_prompt: Vec<u32> = (0..8u32).map(|i| 380 + i).collect();
    let scfg = CudaSampleCfg {
        temp: 0.6,
        top_k: 32,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    for (mode_name, sample_opt) in [("greedy-tree", None), ("sampled-t06", Some((&scfg, 77u64)))] {
        spec_eng.reset()?;
        assert_eq!(spec_eng.prime_prefix_with_policy(&chat_pfx, false)?, chat_pfx.len());
        assert_eq!(
            spec_eng.prime_prefix_with_policy(&short_ephemeral, true)?,
            short_ephemeral.len()
        );
        let (gen_out, st_spec) = spec_eng.generate_stream(&short_div_prompt, 3, sample_opt, &mut |_| true)?;
        assert_eq!(gen_out.len(), 3, "{mode_name}: expected 3 generated tokens");
        assert!(
            st_spec.rounds >= 1 && st_spec.drafted > 0,
            "{mode_name}: expected multi-token speculative verify round to execute, got {st_spec:?}"
        );
        let hit_spec = spec_eng.restore_prefix_or_reset(&chat_follow)?;
        assert_eq!(
            hit_spec, 0,
            "{mode_name}: must not restore 32-tok chat slot after speculative verify dirtied [8..8+m)"
        );
        let (recomp_spec, hit_eval) = spec_eng.eval_logits(&chat_follow)?;
        assert_eq!(hit_eval, 0);
        let diff_spec = recomp_spec
            .iter()
            .zip(&cold_spec_chat)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_spec < 1e-4,
            "{mode_name}: chat logits after speculative partial-stash overwrite diff={diff_spec} >= 1e-4"
        );
    }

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

    // 1. `DFlash2DraftModel` (`model_type = "qwen3"`) folds its ~0.2x scale into `draft_norm`,
    //    so omitting `dflash.logit_scale` / `dflash.final_logit_softcapping` must keep `(1.0, 0.0)`
    //    even when paired with a `logit_scale = 0.196116, final_logit_softcapping = 20.0` target
    //    (preventing a 5.1x unary collapse against `selector_predecessor · selector_successor`),
    //    while honoring explicit `LUNATIC_DF2_LOGIT_SCALE` / `LUNATIC_DF2_SOFTCAP` overrides.
    let paired = GlimmerDFlash2Config::from_gguf_with_target(&dg, Some(&g), 256)?;
    assert_eq!(
        (paired.logit_scale, paired.final_logit_softcapping),
        (1.0, 0.0),
        "expected unscaled (1.0, 0.0) when omitted by DFlash-2 GGUF, got ({}, {})",
        paired.logit_scale,
        paired.final_logit_softcapping
    );
    let standalone = GlimmerDFlash2Config::from_gguf_with_target(&dg, None, 256)?;
    assert_eq!((standalone.logit_scale, standalone.final_logit_softcapping), (1.0, 0.0));
    {
        // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
        unsafe {
            std::env::set_var("LUNATIC_DF2_LOGIT_SCALE", "0.19611613");
            std::env::set_var("LUNATIC_DF2_SOFTCAP", "20.0");
        }
        let _g_sc = EnvVarGuard("LUNATIC_DF2_LOGIT_SCALE");
        let _g_cap = EnvVarGuard("LUNATIC_DF2_SOFTCAP");
        let overridden = GlimmerDFlash2Config::from_gguf_with_target(&dg, Some(&g), 256)?;
        assert!((overridden.logit_scale - 0.196_116_13).abs() < 1e-6);
        assert!((overridden.final_logit_softcapping - 20.0).abs() < 1e-6);
    }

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
        if cross_m_bit_exact() {
            assert!(
                accepted_by_mode[2] >= 2 && accepted_by_mode[2] > accepted_by_mode[1],
                "expected TREE=32 to accept >=2 tokens from physical >=16 branch missed by TREE=16 (accepted: tree16={}, tree32={})",
                accepted_by_mode[1],
                accepted_by_mode[2]
            );
        } else {
            // The wider tree must at least never accept less; the exact ">=" branch exploit is a
            // Blackwell expectation because the proposal kernels there are the calibrated ones.
            assert!(
                accepted_by_mode[2] >= accepted_by_mode[1],
                "TREE=32 accepted less than TREE=16 (accepted: tree16={}, tree32={})",
                accepted_by_mode[1],
                accepted_by_mode[2]
            );
        }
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
        presence_penalty: 0.0,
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

struct HfRawTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn write_safetensors_file(path: &Path, tensors: &[HfRawTensor]) -> Result<()> {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (idx, t) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let end = offset + t.data.len();
        let shape_s = t
            .shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            t.name, t.dtype, shape_s, offset, end
        ));
        offset = end;
    }
    header.push('}');
    let mut hdr_bytes = header.into_bytes();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + offset);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    for t in tensors {
        out.extend_from_slice(&t.data);
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn gguf_nvfp4_to_modelopt(
    gguf_blocks: &[u8],
    rows: usize,
    cols: usize,
    permuted_qk_hd: Option<usize>,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(cols % 64, 0);
    let nb_row = cols / 64;
    assert_eq!(gguf_blocks.len(), rows * nb_row * 36);
    let mut w_u8 = vec![0u8; rows * (cols / 2)];
    let mut s_f8 = vec![0u8; rows * (cols / 16)];
    for gguf_r in 0..rows {
        let hf_r = match permuted_qk_hd {
            Some(hd) => {
                let h = gguf_r / hd;
                let ri = gguf_r % hd;
                let half = hd / 2;
                h * hd + if ri % 2 == 0 { ri / 2 } else { half + ri / 2 }
            }
            None => gguf_r,
        };
        let src_row = &gguf_blocks[gguf_r * nb_row * 36..(gguf_r + 1) * nb_row * 36];
        let dst_w = &mut w_u8[hf_r * (cols / 2)..(hf_r + 1) * (cols / 2)];
        let dst_s = &mut s_f8[hf_r * (cols / 16)..(hf_r + 1) * (cols / 16)];
        for b in 0..nb_row {
            let blk = &src_row[b * 36..(b + 1) * 36];
            for s in 0..4 {
                let g = b * 4 + s;
                dst_s[g] = blk[s] & 0x7F;
                let qb = &blk[4 + s * 8..4 + (s + 1) * 8];
                let pg = &mut dst_w[g * 8..(g + 1) * 8];
                for k in 0..4 {
                    let e0 = qb[2 * k] & 0x0F;
                    let e1 = qb[2 * k + 1] & 0x0F;
                    pg[k] = e0 | (e1 << 4);
                    let e8 = (qb[2 * k] >> 4) & 0x0F;
                    let e9 = (qb[2 * k + 1] >> 4) & 0x0F;
                    pg[4 + k] = e8 | (e9 << 4);
                }
            }
        }
    }
    (w_u8, s_f8)
}

fn sample_bf16_vec(n: usize, seed: u64, base: f32, amp: f32) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut bf_bytes = Vec::with_capacity(n * 2);
    let mut unshifted_f32 = Vec::with_capacity(n);
    let mut plus_one_f32 = Vec::with_capacity(n);
    let mut s = seed ^ 0xA5A5_5A5A_F0F0_0F0F;
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        let b = half::bf16::from_f32(base + amp * u);
        bf_bytes.extend_from_slice(&b.to_le_bytes());
        let vf = b.to_f32();
        unshifted_f32.push(vf);
        plus_one_f32.push((1.0f64 + vf as f64) as f32);
    }
    (bf_bytes, unshifted_f32, plus_one_f32)
}

fn f32_slice_to_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

#[test]
fn glimmer_hf_nvfp4_target_and_dflash2_assistant_match_gguf_oracle() -> Result<()> {
    use cuda::glimmer_hf::{
        discover_glimmer_drafter_any, glimmer_hf_budget, is_glimmer_dflash2_hf_dir, is_glimmer_hf_dir,
        open_or_build_dflash2_hf_cache, open_or_build_glimmer_hf_cache,
    };
    use std::os::unix::fs::PermissionsExt;

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_hf_nvfp4_target_and_dflash2_assistant_match_gguf_oracle: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let ref_tgt_gguf = tmp.path().join("ref_glimmer.gguf");
    let ref_tgt_qsc = tmp.path().join("ref_glimmer.qsc");
    let ref_df_gguf = tmp.path().join("ref_dflash2.gguf");
    let ref_df_qsc = tmp.path().join("ref_dflash2.qsc");

    let hf_root = tmp.path().join("hf_models");
    let hf_tgt_dir = hf_root.join("Muse-Glimmer-Test-NVFP4");
    let hf_df_dir = hf_root.join("Muse-Glimmer-Test-NVFP4-assistant");
    std::fs::create_dir_all(&hf_tgt_dir)?;
    std::fs::create_dir_all(&hf_df_dir)?;

    let n_layer = 4usize;
    let df_layers = 2usize;
    let n_embd = 256usize;
    let n_ff = 512usize;
    let n_head = 32usize;
    let n_kv = 2usize;
    let df_nkv = 8usize;
    let hd = 128usize;
    let n_swa = 64usize;
    let vocab = 512usize;
    let rank = 256usize;
    let dyn_dim = 4 * (n_embd / 16);
    let q_dim = n_head * hd;
    let kv_dim = n_kv * hd;
    let df_kv_dim = df_nkv * hd;
    let qk_scale_factor = 3.87f32;
    let logit_scale = 0.196_116_13f32;
    let softcap = 20.0f32;
    let is_swa = [true, true, true, false];

    // ---- 1. Build paired Target GGUF + HF `MuseGlimmerForConditionalGeneration` directory ----
    let mut gg_tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut hf_tensors: Vec<HfRawTensor> = Vec::new();

    // Dummy vision tensor to confirm vision modules are ignored cleanly during HF import & budgeting
    hf_tensors.push(HfRawTensor {
        name: "model.vision_tower.patch_embedder.weight".into(),
        dtype: "BF16",
        shape: vec![16, 16],
        data: vec![0u8; 512],
    });

    let push_paired_nvfp4 = |gg_vec: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                                 hf_vec: &mut Vec<HfRawTensor>,
                                 gg_stem: &str,
                                 hf_prefix: &str,
                                 rows: usize,
                                 cols: usize,
                                 scale: f32,
                                 permuted_qk_hd: Option<usize>,
                                 with_input_scale: bool,
                                 seed: u64| {
        let nb = rows * (cols / 64);
        let blocks = realistic_quant_blocks(Canonical::Nvfp4, nb, seed);
        let (w_u8, s_f8) = gguf_nvfp4_to_modelopt(&blocks, rows, cols, permuted_qk_hd);
        gg_vec.push((
            format!("{gg_stem}.weight"),
            vec![cols as u64, rows as u64],
            ggml_type_id(Canonical::Nvfp4),
            blocks,
        ));
        gg_vec.push((format!("{gg_stem}.scale"), vec![1], 0, scale.to_le_bytes().to_vec()));

        hf_vec.push(HfRawTensor {
            name: format!("{hf_prefix}.weight"),
            dtype: "U8",
            shape: vec![rows, cols / 2],
            data: w_u8,
        });
        hf_vec.push(HfRawTensor {
            name: format!("{hf_prefix}.weight_scale"),
            dtype: "F8_E4M3",
            shape: vec![rows, cols / 16],
            data: s_f8,
        });
        // Exercise both 0-D `[]` and 1-D `[1]` scalar `weight_scale_2` shapes seen in ModelOpt shards.
        let gs_shape = if with_input_scale { vec![] } else { vec![1] };
        hf_vec.push(HfRawTensor {
            name: format!("{hf_prefix}.weight_scale_2"),
            dtype: "F32",
            shape: gs_shape,
            data: scale.to_le_bytes().to_vec(),
        });
        if with_input_scale {
            hf_vec.push(HfRawTensor {
                name: format!("{hf_prefix}.input_scale"),
                dtype: "F32",
                shape: vec![],
                data: 0.05f32.to_le_bytes().to_vec(),
            });
        }
    };

    push_paired_nvfp4(
        &mut gg_tensors,
        &mut hf_tensors,
        "token_embd",
        "model.language_model.embed_tokens",
        vocab,
        n_embd,
        1.25e-4,
        None,
        false,
        101,
    );
    push_paired_nvfp4(
        &mut gg_tensors,
        &mut hf_tensors,
        "output",
        "lm_head",
        vocab,
        n_embd,
        5.5e-4,
        None,
        false,
        202,
    );

    let (out_n_bf, _, out_n_p1) = sample_bf16_vec(n_embd, 303, 0.0, 0.15);
    gg_tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, f32_slice_to_bytes(&out_n_p1)));
    hf_tensors.push(HfRawTensor {
        name: "model.language_model.norm.weight".into(),
        dtype: "BF16",
        shape: vec![n_embd],
        data: out_n_bf,
    });

    let q_norm_synth = vec![qk_scale_factor; hd];
    let k_norm_synth = vec![1.0f32; hd];
    let mut tok_strs = Vec::with_capacity(vocab);
    for tid in 0..vocab {
        tok_strs.push(format!("tok_{tid}"));
    }

    for l in 0..n_layer {
        let gp = format!("blk.{l}");
        let hp = format!("model.language_model.layers.{l}");
        let sl = (l as u64 + 1) * 1000;

        for (g_nm, h_nm, base, amp, sd) in [
            ("attn_norm.weight", "input_layernorm.weight", 0.0f32, 0.1f32, sl + 1),
            ("post_attention_norm.weight", "post_attention_layernorm.weight", -0.5, 0.05, sl + 2),
            ("ffn_norm.weight", "pre_feedforward_layernorm.weight", 0.0, 0.1, sl + 3),
            ("post_ffw_norm.weight", "post_feedforward_layernorm.weight", -0.5, 0.05, sl + 4),
        ] {
            let (bf, _, p1) = sample_bf16_vec(n_embd, sd, base, amp);
            gg_tensors.push((format!("{gp}.{g_nm}"), vec![n_embd as u64], 0, f32_slice_to_bytes(&p1)));
            hf_tensors.push(HfRawTensor {
                name: format!("{hp}.{h_nm}"),
                dtype: "BF16",
                shape: vec![n_embd],
                data: bf,
            });
        }
        // Synthesized Q/K norms (`self_attn.{q,k}_norm.weight` omitted in HF target!)
        gg_tensors.push((format!("{gp}.attn_q_norm.weight"), vec![hd as u64], 0, f32_slice_to_bytes(&q_norm_synth)));
        gg_tensors.push((format!("{gp}.attn_k_norm.weight"), vec![hd as u64], 0, f32_slice_to_bytes(&k_norm_synth)));

        let asc = 7.5e-5 + (l as f32) * 1e-6;
        let fsc = 8.2e-5 + (l as f32) * 1e-6;
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.attn_q"), &format!("{hp}.self_attn.q_proj"), q_dim, n_embd, asc, Some(hd), false, sl + 10);
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.attn_k"), &format!("{hp}.self_attn.k_proj"), kv_dim, n_embd, asc * 1.15, Some(hd), false, sl + 11);
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.attn_v"), &format!("{hp}.self_attn.v_proj"), kv_dim, n_embd, asc * 0.85, None, false, sl + 12);
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.attn_gate"), &format!("{hp}.self_attn.gate_proj"), q_dim, n_embd, asc * 1.05, None, false, sl + 13);
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.attn_output"), &format!("{hp}.self_attn.o_proj"), n_embd, q_dim, asc * 0.95, None, false, sl + 14);
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.ffn_gate"), &format!("{hp}.mlp.gate_proj"), n_ff, n_embd, fsc, None, true, sl + 15);
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.ffn_up"), &format!("{hp}.mlp.up_proj"), n_ff, n_embd, fsc * 1.25, None, true, sl + 16);
        push_paired_nvfp4(&mut gg_tensors, &mut hf_tensors, &format!("{gp}.ffn_down"), &format!("{hp}.mlp.down_proj"), n_embd, n_ff, fsc * 1.4, None, true, sl + 17);
    }

    let write_raw_gguf = |path: &Path, kv: &[u8], n_kv_entries: u64, tensors: &[(String, Vec<u64>, u32, Vec<u8>)]| -> Result<()> {
        const ALIGN: u64 = 32;
        let mut offs = Vec::with_capacity(tensors.len());
        let mut off = 0u64;
        for (_, _, _, data) in tensors {
            offs.push(off);
            off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&n_kv_entries.to_le_bytes());
        buf.extend_from_slice(kv);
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
    };

    {
        let mut kv = Vec::new();
        let mut nkv = 0u64;
        put_kv_u32(&mut kv, "general.alignment", 32); nkv += 1;
        put_kv_str(&mut kv, "general.architecture", "muse-glimmer"); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.block_count", n_layer as u32); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.context_length", 8192); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.embedding_length", n_embd as u32); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", n_ff as u32); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", n_head as u32); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", n_kv as u32); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", hd as u32); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", hd as u32); nkv += 1;
        put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5); nkv += 1;
        put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base", 500_000.0); nkv += 1;
        put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", n_swa as u32); nkv += 1;
        put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &is_swa); nkv += 1;
        put_kv_f32(&mut kv, "muse-glimmer.logit_scale", logit_scale); nkv += 1;
        put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", softcap); nkv += 1;
        // Also embed exact `tokenizer.ggml.tokens` strings so shortlist `ascii_mask` matches HF `tokenizer.json`.
        put_str(&mut kv, "tokenizer.ggml.tokens");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&8u32.to_le_bytes());
        kv.extend_from_slice(&(tok_strs.len() as u64).to_le_bytes());
        for s in &tok_strs {
            put_str(&mut kv, s);
        }
        nkv += 1;
        write_raw_gguf(&ref_tgt_gguf, &kv, nkv, &gg_tensors)?;
    }

    let tgt_cfg_json = serde_json::json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": n_embd,
            "intermediate_size": n_ff,
            "num_hidden_layers": n_layer,
            "num_attention_heads": n_head,
            "num_key_value_heads": n_kv,
            "head_dim": hd,
            "max_position_embeddings": 8192,
            "sliding_window": n_swa,
            "vocab_size": vocab,
            "qk_scale_factor": qk_scale_factor,
            "output_multiplier": logit_scale,
            "final_logit_softcapping": softcap,
            "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "tie_word_embeddings": false
        }
    });
    std::fs::write(hf_tgt_dir.join("config.json"), serde_json::to_vec_pretty(&tgt_cfg_json)?)?;
    {
        let mut vocab_obj = serde_json::Map::new();
        for (tid, s) in tok_strs.iter().enumerate() {
            vocab_obj.insert(s.clone(), serde_json::Value::from(tid as u64));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": vocab_obj,
                "merges": []
            },
            "added_tokens": []
        });
        std::fs::write(hf_tgt_dir.join("tokenizer.json"), serde_json::to_vec(&tok_json)?)?;
    }
    write_safetensors_file(&hf_tgt_dir.join("model.safetensors"), &hf_tensors)?;

    // ---- 2. Build paired `DFlash-2` GGUF + HF `DFlash2DraftModel` directory ----
    let mut df_gg_tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut df_hf_tensors: Vec<HfRawTensor> = Vec::new();

    let sel_h_bf = bf16_bytes(n_embd * rank, 701, 0.05);
    let sel_p_bf = bf16_bytes(rank * vocab, 702, 0.05);
    let sel_s_bf = bf16_bytes(rank * vocab, 703, 0.05);
    df_gg_tensors.push(("selector_hidden.weight".into(), vec![n_embd as u64, rank as u64], 30, sel_h_bf.clone()));
    df_gg_tensors.push(("selector_predecessor.weight".into(), vec![rank as u64, vocab as u64], 30, sel_p_bf.clone()));
    df_gg_tensors.push(("selector_successor.weight".into(), vec![rank as u64, vocab as u64], 30, sel_s_bf.clone()));
    df_hf_tensors.push(HfRawTensor { name: "candidate_selector.hidden_projection.weight".into(), dtype: "BF16", shape: vec![rank, n_embd], data: sel_h_bf });
    df_hf_tensors.push(HfRawTensor { name: "candidate_selector.predecessor_codebook".into(), dtype: "BF16", shape: vec![vocab, rank], data: sel_p_bf });
    df_hf_tensors.push(HfRawTensor { name: "candidate_selector.successor_codebook".into(), dtype: "BF16", shape: vec![vocab, rank], data: sel_s_bf });

    push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, "fc", "fc", n_embd, n_embd * 4, 1.2e-4, None, true, 704);

    // Drafter norms are UNSHIFTED `w` (NO `1.0 + w`!)
    let (hn_bf, hn_f, _) = sample_bf16_vec(n_embd, 705, 1.0, 0.1);
    let (on_bf, on_f, _) = sample_bf16_vec(n_embd, 706, 1.0, 0.1);
    df_gg_tensors.push(("enc.output_norm.weight".into(), vec![n_embd as u64], 0, f32_slice_to_bytes(&hn_f)));
    df_gg_tensors.push(("output_norm.weight".into(), vec![n_embd as u64], 0, f32_slice_to_bytes(&on_f)));
    df_hf_tensors.push(HfRawTensor { name: "hidden_norm.weight".into(), dtype: "BF16", shape: vec![n_embd], data: hn_bf });
    df_hf_tensors.push(HfRawTensor { name: "norm.weight".into(), dtype: "BF16", shape: vec![n_embd], data: on_bf });

    for l in 0..df_layers {
        let gp = format!("blk.{l}");
        let hp = format!("layers.{l}");
        let sl = (l as u64 + 1) * 5000;
        for (g_nm, h_nm, dim, base, amp, sd) in [
            ("attn_norm.weight", "input_layernorm.weight", n_embd, 1.0f32, 0.1f32, sl + 1),
            ("ffn_norm.weight", "post_attention_layernorm.weight", n_embd, 1.0, 0.1, sl + 2),
            ("attn_q_norm.weight", "self_attn.q_norm.weight", hd, 1.0, 0.1, sl + 3),
            ("attn_k_norm.weight", "self_attn.k_norm.weight", hd, 1.0, 0.1, sl + 4),
        ] {
            let (bf, uf, _) = sample_bf16_vec(dim, sd, base, amp);
            df_gg_tensors.push((format!("{gp}.{g_nm}"), vec![dim as u64], 0, f32_slice_to_bytes(&uf)));
            df_hf_tensors.push(HfRawTensor { name: format!("{hp}.{h_nm}"), dtype: "BF16", shape: vec![dim], data: bf });
        }
        for (g_cb, g_cp, h_c, sd) in [
            ("attn_conv_base", "attn_conv_proj.weight", "attention_conv", sl + 5),
            ("ffn_conv_base", "ffn_conv_proj.weight", "mlp_conv", sl + 7),
        ] {
            let (cb_bf, cb_f, _) = sample_bf16_vec(n_embd * 4, sd, 0.25, 0.1);
            let cp_bf = bf16_bytes(n_embd * dyn_dim, sd + 1, 0.05);
            df_gg_tensors.push((format!("{gp}.{g_cb}"), vec![n_embd as u64, 2, 2], 0, f32_slice_to_bytes(&cb_f)));
            df_gg_tensors.push((format!("{gp}.{g_cp}"), vec![n_embd as u64, dyn_dim as u64], 30, cp_bf.clone()));
            df_hf_tensors.push(HfRawTensor { name: format!("{hp}.{h_c}.base_kernel"), dtype: "BF16", shape: vec![2, 2, n_embd], data: cb_bf });
            df_hf_tensors.push(HfRawTensor { name: format!("{hp}.{h_c}.kernel_projection.weight"), dtype: "BF16", shape: vec![dyn_dim, n_embd], data: cp_bf });
        }
        // Drafter `q_proj` and `k_proj` are UNPERMUTED (`None`)!
        let asc = 1.7e-4f32;
        let fsc = 2.0e-4f32;
        push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, &format!("{gp}.attn_q"), &format!("{hp}.self_attn.q_proj"), q_dim, n_embd, asc, None, true, sl + 10);
        push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, &format!("{gp}.attn_k"), &format!("{hp}.self_attn.k_proj"), df_kv_dim, n_embd, asc, None, true, sl + 11);
        push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, &format!("{gp}.attn_v"), &format!("{hp}.self_attn.v_proj"), df_kv_dim, n_embd, asc, None, true, sl + 12);
        push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, &format!("{gp}.attn_output"), &format!("{hp}.self_attn.o_proj"), n_embd, q_dim, asc, None, true, sl + 13);
        push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, &format!("{gp}.ffn_gate"), &format!("{hp}.mlp.gate_proj"), n_ff, n_embd, fsc, None, true, sl + 14);
        push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, &format!("{gp}.ffn_up"), &format!("{hp}.mlp.up_proj"), n_ff, n_embd, fsc, None, true, sl + 15);
        push_paired_nvfp4(&mut df_gg_tensors, &mut df_hf_tensors, &format!("{gp}.ffn_down"), &format!("{hp}.mlp.down_proj"), n_embd, n_ff, fsc, None, true, sl + 16);
    }

    {
        let mut kv = Vec::new();
        let mut nkv = 0u64;
        put_kv_u32(&mut kv, "general.alignment", 32); nkv += 1;
        put_kv_str(&mut kv, "general.architecture", "dflash"); nkv += 1;
        put_kv_u32(&mut kv, "dflash.block_count", df_layers as u32); nkv += 1;
        put_kv_u32(&mut kv, "dflash.context_length", 8192); nkv += 1;
        put_kv_u32(&mut kv, "dflash.embedding_length", n_embd as u32); nkv += 1;
        put_kv_u32(&mut kv, "dflash.feed_forward_length", n_ff as u32); nkv += 1;
        put_kv_u32(&mut kv, "dflash.attention.head_count", n_head as u32); nkv += 1;
        put_kv_u32(&mut kv, "dflash.attention.head_count_kv", df_nkv as u32); nkv += 1;
        put_kv_u32(&mut kv, "dflash.attention.key_length", hd as u32); nkv += 1;
        put_kv_u32(&mut kv, "dflash.attention.value_length", hd as u32); nkv += 1;
        put_kv_bool(&mut kv, "dflash.attention.causal", false); nkv += 1;
        put_kv_f32(&mut kv, "dflash.rope.freq_base", 500_000.0); nkv += 1;
        put_kv_f32(&mut kv, "dflash.attention.layer_norm_rms_epsilon", 1e-5); nkv += 1;
        put_kv_u32(&mut kv, "dflash.block_size", 16); nkv += 1;
        put_kv_u32(&mut kv, "dflash.conv_kernel_size", 2); nkv += 1;
        put_kv_u32(&mut kv, "dflash.conv_group_size", 16); nkv += 1;
        put_kv_u32(&mut kv, "dflash.selector_rank", rank as u32); nkv += 1;
        put_kv_u32(&mut kv, "dflash.selector_top_k", 16); nkv += 1;
        put_kv_u32(&mut kv, "dflash.attention.sliding_window", n_swa as u32); nkv += 1;
        put_kv_u32_arr(&mut kv, "dflash.target_layers", &[1, 2, 3, 4]); nkv += 1;
        put_kv_u32(&mut kv, "tokenizer.ggml.mask_token_id", (vocab - 1) as u32); nkv += 1;
        write_raw_gguf(&ref_df_gguf, &kv, nkv, &df_gg_tensors)?;
    }

    let df_cfg_json = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": n_embd,
        "intermediate_size": n_ff,
        "num_hidden_layers": df_layers,
        "num_attention_heads": n_head,
        "num_key_value_heads": df_nkv,
        "head_dim": hd,
        "max_position_embeddings": 8192,
        "sliding_window": n_swa,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-5,
        "is_causal": false,
        "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
        "dflash_config": {
            "block_size": 16,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": vocab - 1,
            "selector_rank": rank,
            "selector_top_k": 16,
            "target_layer_ids": [0, 1, 2, 3]
        }
    });
    std::fs::write(hf_df_dir.join("config.json"), serde_json::to_vec_pretty(&df_cfg_json)?)?;
    write_safetensors_file(&hf_df_dir.join("model.safetensors"), &df_hf_tensors)?;

    // ---- 3. Verify detection, budget, auto-discovery & bit-identical GPU parity ----
    assert!(is_glimmer_hf_dir(&hf_tgt_dir));
    assert!(!is_glimmer_hf_dir(&hf_df_dir));
    assert!(is_glimmer_dflash2_hf_dir(&hf_df_dir));
    assert!(!is_glimmer_dflash2_hf_dir(&hf_tgt_dir));
    assert_eq!(discover_glimmer_drafter_any(&hf_tgt_dir, None).as_deref(), Some(hf_df_dir.as_path()));
    let budget = glimmer_hf_budget(&hf_tgt_dir, 8192, 1, false, false)?;
    assert_eq!(budget.n_blocks, n_layer);
    assert_eq!(budget.n_swa, 3);
    assert_eq!(budget.n_global, 1);
    assert_eq!(budget.hidden, n_embd);
    assert!(budget.weights_bytes > 0 && budget.kv_bytes > 0);

    let g_ref = Gguf::open(&ref_tgt_gguf)?;
    sidecar::build(&g_ref, &ref_tgt_qsc, 4096)?;
    let sc_ref = Sidecar::open(&ref_tgt_qsc)?;
    let dg_ref = Gguf::open(&ref_df_gguf)?;
    sidecar::build(&dg_ref, &ref_df_qsc, 4096)?;
    let dsc_ref = Sidecar::open(&ref_df_qsc)?;

    let (g_hf, sc_hf) = open_or_build_glimmer_hf_cache(&hf_tgt_dir, false)?;
    let (dg_hf, dsc_hf) = open_or_build_dflash2_hf_cache(&hf_df_dir, false)?;
    assert_eq!(
        g_hf.meta.get_str_array("tokenizer.ggml.tokens").as_deref(),
        Some(tok_strs.as_slice()),
        "expected tokenizer.ggml.tokens embedded in HF cache GGUF"
    );

    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 11 + 5) % 450).collect();
    let sample_cfg = CudaSampleCfg {
        temp: 0.6,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };

    for tree_env in ["0", "16"] {
        // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env) };
        let _g_tree = EnvVarGuard("LUNATIC_GLIMMER_TREE");

        let mut eng_ref = GlimmerCuda::open_default(&g_ref, &sc_ref, 256, 64, true, Some((&dg_ref, &dsc_ref)), 15, Some(0))?;
        let mut eng_hf = GlimmerCuda::open_default(&g_hf, &sc_hf, 256, 64, true, Some((&dg_hf, &dsc_hf)), 15, Some(0))?;

        let (pf_ref, _) = eng_ref.eval_logits(&prompt)?;
        let (pf_hf, _) = eng_hf.eval_logits(&prompt)?;
        let max_abs = pf_ref
            .iter()
            .zip(&pf_hf)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_abs, 0.0, "HF vs GGUF prefill logits not bit-identical: max_abs={max_abs}");

        eng_ref.reset()?;
        eng_hf.reset()?;
        let (greedy_ref, st_ref) = eng_ref.generate_stream(&prompt, 16, None, &mut |_| true)?;
        let (greedy_hf, st_hf) = eng_hf.generate_stream(&prompt, 16, None, &mut |_| true)?;
        assert_eq!(greedy_hf, greedy_ref, "HF vs GGUF greedy DFlash-2 tokens diverged (TREE={tree_env})");
        assert_eq!(st_hf.accepted, st_ref.accepted, "HF vs GGUF DFlash-2 accepted count diverged (TREE={tree_env})");

        eng_ref.reset()?;
        eng_hf.reset()?;
        let (samp_ref, _) = eng_ref.generate_stream(&prompt, 16, Some((&sample_cfg, 77_777)), &mut |_| true)?;
        let (samp_hf, _) = eng_hf.generate_stream(&prompt, 16, Some((&sample_cfg, 77_777)), &mut |_| true)?;
        assert_eq!(samp_hf, samp_ref, "HF vs GGUF T=0.6 DFlash-2 tokens diverged (TREE={tree_env})");
    }

    // ---- 4. Read-only (`0o555`) HF directories fall back cleanly to `LUNATIC_QSC_CACHE_DIR` ----
    {
        let ro_tgt = tmp.path().join("ro_glimmer_hf");
        let ro_df = tmp.path().join("ro_dflash2_hf");
        let fallback_cache = tmp.path().join("qsc_fallback");
        std::fs::create_dir_all(&ro_tgt)?;
        std::fs::create_dir_all(&ro_df)?;
        std::fs::copy(hf_tgt_dir.join("config.json"), ro_tgt.join("config.json"))?;
        std::fs::copy(hf_tgt_dir.join("model.safetensors"), ro_tgt.join("model.safetensors"))?;
        std::fs::copy(hf_df_dir.join("config.json"), ro_df.join("config.json"))?;
        std::fs::copy(hf_df_dir.join("model.safetensors"), ro_df.join("model.safetensors"))?;

        let orig_tgt_perm = std::fs::metadata(&ro_tgt)?.permissions();
        let orig_df_perm = std::fs::metadata(&ro_df)?.permissions();
        let mut ro_perm = orig_tgt_perm.clone();
        ro_perm.set_mode(0o555);
        std::fs::set_permissions(&ro_tgt, ro_perm.clone())?;
        std::fs::set_permissions(&ro_df, ro_perm)?;

        // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
        unsafe { std::env::set_var("LUNATIC_QSC_CACHE_DIR", &fallback_cache) };
        let _g_cache = EnvVarGuard("LUNATIC_QSC_CACHE_DIR");

        let res_tgt = open_or_build_glimmer_hf_cache(&ro_tgt, false);
        let res_df = open_or_build_dflash2_hf_cache(&ro_df, false);

        std::fs::set_permissions(&ro_tgt, orig_tgt_perm)?;
        std::fs::set_permissions(&ro_df, orig_df_perm)?;

        let (g_ro, _) = res_tgt?;
        let (dg_ro, _) = res_df?;
        assert!(g_ro.path.starts_with(&fallback_cache));
        assert!(dg_ro.path.starts_with(&fallback_cache));
    }

    // ---- 5. Non-positive or `NaN` `weight_scale_2` must return `Err` ----
    for bad_scale in [0.0f32, -1.0f32, f32::NAN] {
        let bad_dir = tmp.path().join(format!("bad_scale_{}", bad_scale.to_bits()));
        std::fs::create_dir_all(&bad_dir)?;
        std::fs::copy(hf_tgt_dir.join("config.json"), bad_dir.join("config.json"))?;
        let mut bad_tensors: Vec<HfRawTensor> = hf_tensors
            .iter()
            .map(|t| HfRawTensor {
                name: t.name.clone(),
                dtype: t.dtype,
                shape: t.shape.clone(),
                data: if t.name == "lm_head.weight_scale_2" {
                    bad_scale.to_le_bytes().to_vec()
                } else {
                    t.data.clone()
                },
            })
            .collect();
        // Touch first element slightly so cache path/content is distinct
        let _ = &mut bad_tensors;
        write_safetensors_file(&bad_dir.join("model.safetensors"), &bad_tensors)?;
        let err = open_or_build_glimmer_hf_cache(&bad_dir, false);
        assert!(err.is_err(), "expected Err for invalid weight_scale_2={bad_scale}");
    }

    // ---- 6. `CudaEngine::open_auto` routes Glimmer HF directories + unquantized BF16 (`Q8_0` vs `--bf16` + tied head) ----
    {
        let mut auto_eng = cuda::CudaEngine::open_auto(
            &hf_tgt_dir,
            None,
            256,
            64,
            cuda::CudaOpts::fast(true),
            1,
            1,
            Some("0"),
        )?;
        assert!(auto_eng.is_glimmer());
        assert!(auto_eng.has_dflash());
        let (auto_log, _) = auto_eng.eval_logits(&prompt)?;
        assert_eq!(auto_log.len(), vocab);

        let bf_dir = tmp.path().join("hf_bf16_tied");
        std::fs::create_dir_all(&bf_dir)?;
        let mut bf_cfg = tgt_cfg_json.clone();
        bf_cfg["text_config"]["tie_word_embeddings"] = serde_json::Value::Bool(true);
        bf_cfg["text_config"]["num_hidden_layers"] = serde_json::Value::from(1u64);
        bf_cfg["text_config"]["layer_types"] = serde_json::json!(["full_attention"]);
        std::fs::write(bf_dir.join("config.json"), serde_json::to_vec(&bf_cfg)?)?;
        let bf_st = vec![
            HfRawTensor { name: "model.embed_tokens.weight".into(), dtype: "BF16", shape: vec![vocab, n_embd], data: bf16_bytes(vocab * n_embd, 11, 0.05) },
            HfRawTensor { name: "model.norm.weight".into(), dtype: "BF16", shape: vec![n_embd], data: bf16_bytes(n_embd, 12, 0.05) },
            HfRawTensor { name: "model.layers.0.input_layernorm.weight".into(), dtype: "BF16", shape: vec![n_embd], data: bf16_bytes(n_embd, 13, 0.05) },
            HfRawTensor { name: "model.layers.0.post_attention_layernorm.weight".into(), dtype: "BF16", shape: vec![n_embd], data: bf16_bytes(n_embd, 14, 0.05) },
            HfRawTensor { name: "model.layers.0.pre_feedforward_layernorm.weight".into(), dtype: "BF16", shape: vec![n_embd], data: bf16_bytes(n_embd, 15, 0.05) },
            HfRawTensor { name: "model.layers.0.post_feedforward_layernorm.weight".into(), dtype: "BF16", shape: vec![n_embd], data: bf16_bytes(n_embd, 16, 0.05) },
            HfRawTensor { name: "model.layers.0.self_attn.q_proj.weight".into(), dtype: "BF16", shape: vec![q_dim, n_embd], data: bf16_bytes(q_dim * n_embd, 17, 0.05) },
            HfRawTensor { name: "model.layers.0.self_attn.k_proj.weight".into(), dtype: "BF16", shape: vec![kv_dim, n_embd], data: bf16_bytes(kv_dim * n_embd, 18, 0.05) },
            HfRawTensor { name: "model.layers.0.self_attn.v_proj.weight".into(), dtype: "BF16", shape: vec![kv_dim, n_embd], data: bf16_bytes(kv_dim * n_embd, 19, 0.05) },
            HfRawTensor { name: "model.layers.0.self_attn.gate_proj.weight".into(), dtype: "BF16", shape: vec![q_dim, n_embd], data: bf16_bytes(q_dim * n_embd, 20, 0.05) },
            HfRawTensor { name: "model.layers.0.self_attn.o_proj.weight".into(), dtype: "BF16", shape: vec![n_embd, q_dim], data: bf16_bytes(n_embd * q_dim, 21, 0.05) },
            HfRawTensor { name: "model.layers.0.mlp.gate_proj.weight".into(), dtype: "BF16", shape: vec![n_ff, n_embd], data: bf16_bytes(n_ff * n_embd, 22, 0.05) },
            HfRawTensor { name: "model.layers.0.mlp.up_proj.weight".into(), dtype: "BF16", shape: vec![n_ff, n_embd], data: bf16_bytes(n_ff * n_embd, 23, 0.05) },
            HfRawTensor { name: "model.layers.0.mlp.down_proj.weight".into(), dtype: "BF16", shape: vec![n_embd, n_ff], data: bf16_bytes(n_embd * n_ff, 24, 0.05) },
        ];
        write_safetensors_file(&bf_dir.join("model.safetensors"), &bf_st)?;

        let (_, sc_q8) = open_or_build_glimmer_hf_cache(&bf_dir, false)?;
        let (_, sc_bf) = open_or_build_glimmer_hf_cache(&bf_dir, true)?;
        assert_eq!(sc_q8.tensor("output.weight").unwrap().canonical, Canonical::Q8);
        assert_eq!(sc_bf.tensor("output.weight").unwrap().canonical, Canonical::Bf16);
    }

    Ok(())
}

#[test]
fn glimmer_tree64_uint64_bitmask_fused_nvfp4_argmax_and_short_pf_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_tree64_uint64_bitmask_fused_nvfp4_argmax_and_short_pf_parity: no CUDA GPU");
        return Ok(());
    }

    let vocab = 2048u32;

    // Part 1: Direct M = 64 fused two-stage NVFP4 `w_output` greedy argmax with ALL-NEGATIVE valid logits
    // and exact cross-CTA ties (`lowest token ID` tie-breaking across 16 CTAs x 128 cols = 2048 rows).
    {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_allneg_nvfp4.gguf");
        let qsc_p = tmp.path().join("glimmer_allneg_nvfp4.qsc");
        write_glimmer_gguf(&gguf_p, 1, 256, 512, 32, 2, 128, 64, vocab, Canonical::Nvfp4, false)?;

        // Rewrite `output.weight` (`[2048, 256]` NVFP4 = `2048 * 4` 36-byte blocks) so every block has
        // positive E4M3 scales (`0x38` = 1.0) and negative E2M1 codes (`0xCC` = -2.0 everywhere, except
        // two tied winning rows `19` in CTA 0 and `1427` in CTA 11 with `0xAA` = -1.0 -> all logits < 0,
        // exact tie at -256.0 * scale, lowest token ID `19` MUST win!).
        let g0 = Gguf::open(&gguf_p)?;
        let abs_off = g0.tensor_file_location("output.weight")?.1 as usize;
        let n_blocks_per_row = 256 / 64;
        let row_bytes = n_blocks_per_row * 36;
        drop(g0);

        let mut raw = std::fs::read(&gguf_p)?;
        for r in 0..(vocab as usize) {
            // Rows `1900..2048` get `+6.0` (`0x77`) so `unpadded_n = 1900` proves padded rows
            // never win argmax even when all valid logits (`0..1900`) are strictly negative (`-1.0` / `-2.0`)!
            let code_byte = if r >= 1900 {
                0x77u8
            } else if r == 19 || r == 1427 {
                0xAAu8
            } else {
                0xCCu8
            };
            let r_off = abs_off + r * row_bytes;
            for b in 0..n_blocks_per_row {
                let b_off = r_off + b * 36;
                raw[b_off..b_off + 4].copy_from_slice(&[0x38, 0x38, 0x38, 0x38]);
                raw[b_off + 4..b_off + 36].fill(code_byte);
            }
        }
        std::fs::write(&gguf_p, raw)?;

        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;

        let dev = Device::get(0)?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let mut w_out = QscLinear::upload_full(&ctx, &sc, "output.weight", Some(1.15e-4), false)?;
        w_out.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;

        if sm == Sm::Sm121a {
            let m = 64usize;
            let pos_one = half::bf16::from_f32(1.0).to_bits();
            let x_host = vec![pos_one; m * 256];
            let d_x = cuda::runtime::DeviceBuffer::alloc(&ctx, x_host.len() * 2)?;
            d_x.write(0, bytemuck::cast_slice(&x_host))?;
            let gn128 = (vocab as usize).div_ceil(128);
            let d_pv = cuda::runtime::DeviceBuffer::alloc(&ctx, m * gn128 * 4)?;
            let d_pi = cuda::runtime::DeviceBuffer::alloc(&ctx, m * gn128 * 4)?;
            let d_ids = cuda::runtime::DeviceBuffer::alloc(&ctx, m * 4)?;

            // With `unpadded_n = 1900`, rows `1900..2048` (`+6.0`) must be masked out and tied `-1.0` rows `(19, 1427)` must pick `19`!
            let launched_unp = w_out.launch_nvfp4_w4a16_greedy_argmax_unpadded(
                &kernels,
                &stream,
                d_x.ptr(),
                m,
                d_pv.ptr(),
                d_pi.ptr(),
                d_ids.ptr(),
                1900,
            )?;
            assert!(launched_unp, "expected launch_nvfp4_w4a16_greedy_argmax_unpadded to launch on Sm121a");
            stream.synchronize()?;
            let mut got_ids = vec![0u32; m];
            d_ids.read(0, bytemuck::cast_slice_mut(&mut got_ids))?;
            assert_eq!(
                got_ids,
                vec![19u32; m],
                "all-negative + unpadded_n=1900 NVFP4 fused argmax tie-breaking failed (expected lowest ID 19)"
            );

            // Without `unpadded_n` (`0` = full `2048`), tied `+6.0` rows `1900..2048` must pick lowest tied ID `1900`!
            let launched_full = w_out.launch_nvfp4_w4a16_greedy_argmax(
                &kernels,
                &stream,
                d_x.ptr(),
                m,
                d_pv.ptr(),
                d_pi.ptr(),
                d_ids.ptr(),
            )?;
            assert!(launched_full);
            stream.synchronize()?;
            d_ids.read(0, bytemuck::cast_slice_mut(&mut got_ids))?;
            assert_eq!(
                got_ids,
                vec![1900u32; m],
                "full-vocab NVFP4 fused argmax tie-breaking failed (expected lowest tied ID 1900)"
            );
        }
    }

    // Part 2: 4-layer NVFP4 `muse-glimmer` (`vocab = 2048`):
    // - `verify_block_check_n` at 64 tokens (`64/64` exact match vs 64 sequential `step_m1` calls + cross-CTA tie row)
    // - Short-prompt `eval_logits` at `m = 68` and `m = 140` tokens (`33..255` `Sm::Sm121a` `need_q8 == false` path!)
    //   matching sequential `step_logits` within `< 5e-2` (`argmax` identical).
    {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_nvfp4_64.gguf");
        let qsc_p = tmp.path().join("glimmer_nvfp4_64.qsc");
        let df_p = tmp.path().join("dflash_nvfp4_64.gguf");
        let df_qsc_p = tmp.path().join("dflash_nvfp4_64.qsc");

        write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 64, vocab, Canonical::Nvfp4, false)?;
        write_glimmer_dflash2_gguf(&df_p, 2, 256, 512, 32, 8, 128, 64, vocab, &[1, 2, 3, 4], Canonical::Nvfp4)?;

        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;
        let dg = Gguf::open(&df_p)?;
        sidecar::build(&dg, &df_qsc_p, 4096)?;
        let dsc = Sidecar::open(&df_qsc_p)?;

        let mut eng = GlimmerCuda::open_default(&g, &sc, 512, 256, true, None, 0, Some(0))?;
        if eng.sm == Sm::Sm121a {
            assert_eq!(eng.runtime_burst_cap(), 64, "expected 64-token runtime_burst_cap on Sm121a NVFP4");
        }

        // (a) Short-prompt `eval_logits` at `m = 68` and `m = 140` (`33..255` `need_q8 == false` path on Sm121a)
        for &m_len in &[68usize, 140usize] {
            let prompt_m: Vec<u32> = (0..m_len as u32).map(|i| (i * 17 + 11) % (vocab - 16)).collect();
            eng.reset()?;
            let (pf_logits, _) = eng.eval_logits(&prompt_m)?;
            eng.reset()?;
            let mut dec_logits = Vec::new();
            for (pos, &t) in prompt_m.iter().enumerate() {
                dec_logits = eng.step_logits(t, pos)?.1;
            }
            let max_abs = pf_logits
                .iter()
                .zip(&dec_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let pf_top = pf_logits
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
            let dec_top = dec_logits
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
            assert!(
                max_abs < 5e-2,
                "short-prompt eval_logits(m={m_len}) vs step_logits max_abs={max_abs} >= 5e-2"
            );
            assert_eq!(
                pf_top, dec_top,
                "short-prompt eval_logits(m={m_len}) argmax={pf_top} != step_logits argmax={dec_top}"
            );
        }

        // (b) `verify_block_check_n` at 64 tokens (`64/64` exact match vs 64 sequential `step_m1` calls
        //     and vs `LUNATIC_NO_FUSED_NVFP4_ARGMAX=1`, including an exact cross-CTA duplicate tie row!)
        let blk64: Vec<u32> = (0..64u32).map(|i| (i * 23 + 7) % (vocab - 16)).collect();
        let (s64, m64) = sequential_ids_with_margins(&mut eng, &blk64)?;
        eng.reset()?;
        let v64 = eng.verify_block_check_n(&blk64)?;
        assert_block_matches_sequential("verify_block_check_n(64)", &v64, &s64, &m64);

        {
            // Confirm fused argmax matches unfused `gl_logit_softcap_argmax` 64/64!
            unsafe { std::env::set_var("LUNATIC_NO_FUSED_NVFP4_ARGMAX", "1") };
            let _g_nf = EnvVarGuard("LUNATIC_NO_FUSED_NVFP4_ARGMAX");
            let mut eng_unfused = GlimmerCuda::open_default(&g, &sc, 512, 256, true, None, 0, Some(0))?;
            let v64_unfused = eng_unfused.verify_block_check_n(&blk64)?;
            assert_eq!(v64, v64_unfused, "fused NVFP4 argmax != unfused gl_logit_softcap_argmax at M=64");
        }

        // Duplicate `s64[0]` (provided `< 1024`, else copy `s64[0]` down to `s64[0] - 1024`) across CTAs in `output.weight`
        // to prove `verify_block_check_n(64)` breaks exact ties by lowest vocab ID!
        {
            let tie_gguf_p = tmp.path().join("glimmer_nvfp4_tie64.gguf");
            let tie_qsc_p = tmp.path().join("glimmer_nvfp4_tie64.qsc");
            let abs_off = g.tensor_file_location("output.weight")?.1 as usize;
            let row_bytes = (256 / 64) * 36;
            let winner = s64[0] as usize;
            let (lo_row, hi_row) = if winner < 1024 {
                (winner, winner + 1024)
            } else {
                (winner - 1024, winner)
            };
            let mut raw = std::fs::read(&gguf_p)?;
            let src_slice = raw[abs_off + winner * row_bytes..abs_off + (winner + 1) * row_bytes].to_vec();
            raw[abs_off + lo_row * row_bytes..abs_off + (lo_row + 1) * row_bytes].copy_from_slice(&src_slice);
            raw[abs_off + hi_row * row_bytes..abs_off + (hi_row + 1) * row_bytes].copy_from_slice(&src_slice);
            std::fs::write(&tie_gguf_p, raw)?;
            let g_tie = Gguf::open(&tie_gguf_p)?;
            sidecar::build(&g_tie, &tie_qsc_p, 4096)?;
            let sc_tie = Sidecar::open(&tie_qsc_p)?;
            let mut eng_tie = GlimmerCuda::open_default(&g_tie, &sc_tie, 512, 256, true, None, 0, Some(0))?;
            let v64_tie = eng_tie.verify_block_check_n(&blk64)?;
            assert_eq!(
                v64_tie[0], lo_row as u32,
                "verify_block_check_n(64) tie-break failed: expected {lo_row} over tied {hi_row}, got {}",
                v64_tie[0]
            );
        }

        // (c) Multi-layer NVFP4 target + NVFP4 DFlash-2 with `LUNATIC_GLIMMER_TREE=48` & `64`
        //     (24-token greedy parity + follow-up step_m1) AND 64-token `BurstEdit` (`accepted >= 48` > 32 in 1 round!).
        let prompt40: Vec<u32> = (0..40u32).map(|i| (i * 13 + 9) % (vocab - 16)).collect();
        eng.reset()?;
        let (plain_ids, _) = eng.generate_stream(&prompt40, 64, None, &mut |_| true)?;
        let plain_follow = eng.step_m1(*plain_ids.last().unwrap(), eng.pos())?;
        for &tree_env in &["48", "64"] {
            unsafe { std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env) };
            let _g_tree = EnvVarGuard("LUNATIC_GLIMMER_TREE");
            let mut spec_tr = GlimmerCuda::open_default(&g, &sc, 512, 256, true, Some((&dg, &dsc)), 15, Some(0))?;
            let (ids_tr, st_tr) = spec_tr.generate_stream(&prompt40, 64, None, &mut |_| true)?;
            let follow_tr = spec_tr.step_m1(*ids_tr.last().unwrap(), spec_tr.pos())?;
            assert_eq!(ids_tr, plain_ids, "NVFP4 LUNATIC_GLIMMER_TREE={tree_env} diverged from M=1");
            assert_eq!(follow_tr, plain_follow, "NVFP4 LUNATIC_GLIMMER_TREE={tree_env} follow-up step_m1 diverged");
            assert!(st_tr.drafted > 0 && st_tr.rounds > 0);
        }
        if eng.sm == Sm::Sm121a {
            assert!(
                eng.lm_head_argmax_fused(),
                "expected GlimmerCuda::lm_head_argmax_fused() == true on Sm121a NVFP4 head"
            );
            let mut burst_eng = GlimmerCuda::open_default(&g, &sc, 512, 256, true, Some((&dg, &dsc)), 15, Some(0))?;
            let mut pred_span = prompt40[prompt40.len() - 4..].to_vec();
            pred_span.extend_from_slice(&plain_ids);
            let (burst_ids, st_burst) = burst_eng.chat_stream_with_prediction(
                &prompt40,
                64,
                None,
                Some(&pred_span),
                &[],
                &mut |_| true,
            )?;
            assert_eq!(burst_ids, plain_ids, "64-token BurstEdit diverged from M=1");
            assert!(
                st_burst.accepted >= 60 && st_burst.rounds <= 2,
                "expected 64-token BurstEdit to accept >= 60 tokens in <= 2 rounds, got {st_burst:?}"
            );

            // Half-wave `W4A16` `w_output` (`vocab = 6656 -> gn128 = 52`, `n_embd = 512 -> max_sk = 2`):
            // preserves Round-2 Split-K (`want_sk = 2`, so `lm_head_argmax_fused() == false`) and matches `step_m1`.
            let band_vocab = 6656u32;
            let band_gguf_p = tmp.path().join("glimmer_nvfp4_band52.gguf");
            let band_qsc_p = tmp.path().join("glimmer_nvfp4_band52.qsc");
            write_glimmer_gguf(&band_gguf_p, 1, 512, 1024, 32, 2, 128, 64, band_vocab, Canonical::Nvfp4, false)?;
            let g_band = Gguf::open(&band_gguf_p)?;
            sidecar::build(&g_band, &band_qsc_p, 4096)?;
            let sc_band = Sidecar::open(&band_qsc_p)?;
            let mut eng_band = GlimmerCuda::open_default(&g_band, &sc_band, 256, 128, true, None, 0, Some(0))?;
            let blk16: Vec<u32> = (0..16u32).map(|i| (i * 41 + 5) % (band_vocab - 16)).collect();
            let mut seq16 = Vec::with_capacity(16);
            for (pos, &t) in blk16.iter().enumerate() {
                seq16.push(eng_band.step_m1(t, pos)?);
                assert!(
                    !eng_band.lm_head_argmax_fused(),
                    "expected lm_head_argmax_fused() == false (Split-K sk=2) on Sm121a for step_m1 with vocab=6656 (gn128=52, max_sk=2)"
                );
            }
            eng_band.reset()?;
            let ver16 = eng_band.verify_block_check_n(&blk16)?;
            assert!(
                !eng_band.lm_head_argmax_fused(),
                "expected lm_head_argmax_fused() == false (Split-K sk=2) on Sm121a for verify_block_check_n(16) with vocab=6656 (gn128=52)"
            );
            assert_eq!(ver16, seq16, "band52 Split-K verify_block_check_n(16) != sequential step_m1");
        }
    }

    // Part 3: Controlled synthetic decoy frontier (`vocab = 2048`) placing the accepted branch at physical
    // tree indices `>= 33` (specifically nodes `43` and `44`, outside `TREE=16` AND `TREE=32`!), proving
    // `frame[2] == 2` `uint64_t` `1ULL << child` bits `32..63`, `__popcll`, and 8-bit `gl_commit_path` compaction!
    {
        let tmp = tempfile::tempdir()?;
        let tgt_p = tmp.path().join("glimmer_t64.gguf");
        let tgt_qsc_p = tmp.path().join("glimmer_t64.qsc");
        let df_p = tmp.path().join("dflash_t64.gguf");
        let df_qsc_p = tmp.path().join("dflash_t64.qsc");

        write_controlled_markov_pair(&tgt_p, &df_p, vocab, &[], -15.0, &[], &[], [0.0; 4])?;
        let g0 = Gguf::open(&tgt_p)?;
        sidecar::build(&g0, &tgt_qsc_p, 4096)?;
        let sc0 = Sidecar::open(&tgt_qsc_p)?;
        let prompt: Vec<u32> = (0..36u32).map(|i| (i * 5 + 3) % 400).collect(); // len 36 > n_swa=32 (wraps SWA!)

        let mut plain0 = GlimmerCuda::open_default(&g0, &sc0, 256, 64, true, None, 0, Some(0))?;
        let (plain_ids, _) = plain0.generate_stream(&prompt, 24, None, &mut |_| true)?;
        drop(plain0);
        drop(sc0);
        drop(g0);

        let mut used: HashSet<u32> = plain_ids.iter().copied().collect();
        used.extend(prompt.iter().copied());
        let decoys: Vec<u32> = (20u32..1800).filter(|t| !used.contains(t)).take(14).collect();
        let (t0, t1, t2) = (plain_ids[0], plain_ids[1], plain_ids[2]);

        // 2 full-depth decoy chains (`0 -> d[0] -> d[1]^14` = 15 nodes, `0 -> d[1]^15` = 15 nodes)
        // + 12 depth-1 decoys `0 -> d[2..14]` = 42 decoy nodes (`1..=42`) strictly above `(0 -> t1)`,
        // placing `(0 -> t1)` at physical node `43` (`>= 33`) and `(43 -> t2)` at physical node `44`!
        let mut unary: Vec<(u32, f32)> = decoys
            .iter()
            .enumerate()
            .map(|(i, &d)| (d, 4.40 - (i as f32) * 0.01))
            .collect();
        unary.push((t1, 4.00));
        if t2 != t1 {
            unary.push((t2, 3.90));
        }

        let mut preds = vec![
            (decoys[0], [16.0, 0.0, 0.0, 0.0]),
            (decoys[1], [16.0, 0.0, 0.0, 0.0]),
            (t1, [0.0, 16.0, 0.0, 0.0]),
        ];
        if t0 != t1 {
            preds.push((t0, [0.0, 0.0, 0.0, 0.0]));
        }
        let mut succs = vec![(decoys[1], [1.0, 0.0, 0.0, 0.0])];
        succs.push((t2, [0.0, 1.0, 0.0, 0.0]));

        write_controlled_markov_pair(&tgt_p, &df_p, vocab, &unary, -2.0, &preds, &succs, [0.0; 4])?;
        let g = Gguf::open(&tgt_p)?;
        let dg = Gguf::open(&df_p)?;
        sidecar::build(&g, &tgt_qsc_p, 4096)?;
        sidecar::build(&dg, &df_qsc_p, 4096)?;
        let sc = Sidecar::open(&tgt_qsc_p)?;
        let dsc = Sidecar::open(&df_qsc_p)?;

        // Confirm directly with `enqueue_propose_tree_block(..., 64, ...)` + `read_proposed_tree`
        // that `t1` is placed at a physical node index `>= 33` and `frame[2] == 2`!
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
            let d_dst_toks = cuda::runtime::DeviceBuffer::alloc(&ctx, 1024)?;
            let d_dst_frame = cuda::runtime::DeviceBuffer::alloc(&ctx, 1024)?;
            let mut df2 = GlimmerDFlash2Cuda::open(&dg, &dsc, &g, &ctx, &stream, &w_out, 32, d_dummy_taps.ptr(), None)?;
            let n64 = df2.enqueue_propose_tree_block(
                &kernels,
                &stream,
                &embed_w,
                &w_out,
                t0,
                prompt.len(),
                64,
                d_dst_toks.ptr(),
                d_dst_frame.ptr(),
            )?;
            assert_eq!(n64, 64);
            stream.synchronize()?;
            let mut prop_toks = Vec::new();
            let mut prop_parents = [0u32; 64];
            df2.read_proposed_tree(64, &mut prop_toks, &mut prop_parents)?;
            assert!(
                !prop_toks[1..33].contains(&t1),
                "expected t1={t1} outside nodes 1..33, got {:?}",
                &prop_toks[..33]
            );
            let idx_hi = (33..64)
                .find(|&i| prop_toks[i] == t1 && prop_parents[i] == 0)
                .expect("expected t1 at physical node index >= 33 in 64-node tree");
            let idx_hi2 = (33..64)
                .find(|&i| prop_toks[i] == t2 && prop_parents[i] == idx_hi as u32)
                .expect("expected child t2 at physical node index >= 33 under t1");
            assert!(idx_hi >= 33 && idx_hi2 > idx_hi);

            let mut frame_hdr = [0u32; 4];
            d_dst_frame.read(0, bytemuck::cast_slice_mut(&mut frame_hdr))?;
            assert_eq!(frame_hdr[2], 2, "expected frame[2] == 2 for 64-node uint64_t tree");
        }

        let mut plain2 = GlimmerCuda::open_default(&g, &sc, 256, 64, true, None, 0, Some(0))?;
        let (ref_ids, _) = plain2.generate_stream(&prompt, 24, None, &mut |_| true)?;
        let ref_follow = plain2.step_m1(*ref_ids.last().unwrap(), plain2.pos())?;

        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");

        let mut accepted_32 = 0usize;
        let mut accepted_64 = 0usize;
        for &tree_env in &["32", "64"] {
            unsafe { std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env) };
            let _g_tree = EnvVarGuard("LUNATIC_GLIMMER_TREE");
            let mut eng = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
            let (ids, st) = eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
            let follow = eng.step_m1(*ids.last().unwrap(), eng.pos())?;
            assert_eq!(ids, ref_ids, "LUNATIC_GLIMMER_TREE={tree_env} 24-token sequence diverged from M=1");
            assert_eq!(follow, ref_follow, "LUNATIC_GLIMMER_TREE={tree_env} post-compaction step_m1 diverged");
            if tree_env == "32" {
                accepted_32 = st.accepted;
            } else {
                accepted_64 = st.accepted;
            }
        }
        if cross_m_bit_exact() {
            assert!(
                accepted_64 >= 2 && accepted_64 > accepted_32,
                "expected TREE=64 to accept >=2 tokens from physical >=33 branch missed by TREE=32 (tree32={accepted_32}, tree64={accepted_64})"
            );
        } else {
            // See `NEAR_TIE`: the branch exploit is a Blackwell expectation; elsewhere the wider
            // tree must never accept less (the exact-sequence assertions above still hold).
            assert!(
                accepted_64 >= accepted_32,
                "TREE=64 accepted less than TREE=32 (tree32={accepted_32}, tree64={accepted_64})"
            );
        }
    }

    Ok(())
}

#[test]
fn glimmer_q8p_skips_duplicate_df2_w_output_and_single_q_decision_preserves_chat_kv() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_q8p_skips_duplicate_df2_w_output_and_single_q_decision_preserves_chat_kv: no CUDA GPU");
        return Ok(());
    }

    unsafe { std::env::set_var("LUNATIC_DFLASH2_VOCAB", "512") };
    let _guard = EnvVarGuard("LUNATIC_DFLASH2_VOCAB");

    let vocab = 16384u32;
    for &(head_c, expect_dup) in &[(Canonical::Q8, false), (Canonical::Q6K, true)] {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_dup_check.gguf");
        let qsc_p = tmp.path().join("glimmer_dup_check.qsc");
        let df_p = tmp.path().join("dflash_dup_check.gguf");
        let df_qsc_p = tmp.path().join("dflash_dup_check.qsc");

        write_glimmer_gguf_with_head(
            &gguf_p, 2, 256, 512, 32, 2, 128, 64, vocab, Canonical::Nvfp4, head_c, false,
        )?;
        write_glimmer_dflash2_gguf(
            &df_p, 1, 256, 512, 32, 8, 128, 64, vocab, &[1, 2], Canonical::Nvfp4,
        )?;

        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;
        let dg = Gguf::open(&df_p)?;
        sidecar::build(&dg, &df_qsc_p, 4096)?;
        let dsc = Sidecar::open(&df_qsc_p)?;

        let mut eng = GlimmerCuda::open_default(&g, &sc, 256, 64, false, Some((&dg, &dsc)), 15, Some(0))?;
        if head_c == Canonical::Q8 {
            assert!(eng.lm_head_is_q8p(), "expected Q8P screened head");
        } else {
            assert!(eng.lm_head_is_q6kp(), "expected Q6KP screened head");
        }
        assert_eq!(eng.shortlist_len(), Some(512));
        assert_eq!(
            eng.has_duplicate_df2_w_output(),
            expect_dup,
            "unexpected has_duplicate_df2_w_output() for head {head_c:?}"
        );

        if head_c == Canonical::Q8 {
            // Single-question (`Q = 1`) `eval_logits_batch(&decision_pfx, &[&[11, 12]])` preserves warm 32-token chat Global KV!
            let chat_pfx: Vec<u32> = (0..32u32).map(|i| 50 + i).collect();
            let mut chat_follow = chat_pfx.clone();
            chat_follow.extend_from_slice(&[91, 92, 93]);
            let (cold_chat_logits, _) = eng.eval_logits(&chat_follow)?;

            let decision_pfx: Vec<u32> = (0..24u32).map(|i| 200 + i).collect();
            let mut dec_full = decision_pfx.clone();
            dec_full.extend_from_slice(&[11, 12]);
            eng.reset()?;
            let (ref_dec_logits, _) = eng.eval_logits(&dec_full)?;

            eng.reset()?;
            assert_eq!(eng.prime_prefix_with_policy(&chat_pfx, false)?, 32);
            let q1_out = eng.eval_logits_batch(&decision_pfx, &[&[11, 12]])?;
            assert_eq!(q1_out.len(), 1);
            let dec_diff = q1_out[0]
                .iter()
                .zip(&ref_dec_logits)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(dec_diff < 1e-4, "Q=1 eval_logits_batch vs eval_logits diff={dec_diff} >= 1e-4");

            let hit = eng.restore_prefix_or_reset(&chat_follow)?;
            assert_eq!(hit, 32, "Q=1 eval_logits_batch failed to preserve 32-token warm chat Global KV");
            let (warm_chat_logits, hit2) = eng.eval_logits(&chat_follow)?;
            assert_eq!(hit2, 32);
            let chat_diff = warm_chat_logits
                .iter()
                .zip(&cold_chat_logits)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(chat_diff < 1e-4, "warm chat logits after Q=1 decision diff={chat_diff} >= 1e-4");
        }
    }

    Ok(())
}

#[test]
fn glimmer_dflash2_slim_q8_conv_and_fused_dyn_conv_nvfp4_parity() -> Result<()> {
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        assert!(
            names.contains("gl_df2_dyn_conv2_nvfp4_sm120"),
            "{arch} missing gl_df2_dyn_conv2_nvfp4_sm120"
        );
    }

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_dflash2_slim_q8_conv_and_fused_dyn_conv_nvfp4_parity: no CUDA GPU");
        return Ok(());
    }

    // SAFETY: GPU test runs single-threaded (`--test-threads=1`).
    unsafe { std::env::set_var("LUNATIC_DFLASH2_VOCAB", "512") };
    let _g_sl = EnvVarGuard("LUNATIC_DFLASH2_VOCAB");

    let vocab = 2048u32;
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_slim_df2.gguf");
    let qsc_p = tmp.path().join("glimmer_slim_df2.qsc");
    let df_p = tmp.path().join("dflash_slim_df2.gguf");
    let df_qsc_p = tmp.path().join("dflash_slim_df2.qsc");

    // `write_glimmer_dflash2_gguf` stores `blk.{l}.{attn,ffn}_conv_proj.weight` and `selector_hidden.weight`
    // as `GgufType::Bf16` (`30`), matching `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`.
    write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 64, vocab, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(&df_p, 2, 256, 512, 32, 8, 128, 64, vocab, &[1, 2, 3, 4], Canonical::Nvfp4)?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    // 1. Verify `draft_conv_canonical()` / `conv_proj_canonical()` across default Sm121a, `LUNATIC_DF2_Q8_CONV=1`, and `LUNATIC_DF2_BF16_CONV=1`.
    let mut plain_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, true, None, 0, Some(0))?;
    assert_eq!(plain_eng.draft_conv_canonical(), None);

    {
        let eng_def = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
        let compact_bw = eng_def.sm == Sm::Sm121a
            || (eng_def.sm == Sm::Sm120a
                && cuda::runtime::Device::get(0)?.sm_count().unwrap_or(82) <= 84);
        if compact_bw {
            assert_eq!(
                eng_def.draft_conv_canonical(),
                Some(Canonical::Q8),
                "expected compact-Blackwell default DFlash-2 conv/selector packing to be Canonical::Q8"
            );
        } else {
            assert_eq!(
                eng_def.draft_conv_canonical(),
                Some(Canonical::Bf16),
                "expected non-compact-Blackwell default DFlash-2 conv/selector to remain Canonical::Bf16"
            );
        }
    }
    {
        unsafe { std::env::set_var("LUNATIC_DF2_Q8_CONV", "1") };
        let _g_q8 = EnvVarGuard("LUNATIC_DF2_Q8_CONV");
        let eng_q8 = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
        assert_eq!(eng_q8.draft_conv_canonical(), Some(Canonical::Q8));

        // `LUNATIC_DF2_BF16_CONV=1` overrides both `Sm121a` default and `LUNATIC_DF2_Q8_CONV=1`.
        unsafe { std::env::set_var("LUNATIC_DF2_BF16_CONV", "1") };
        let _g_bf16 = EnvVarGuard("LUNATIC_DF2_BF16_CONV");
        let eng_bf16 = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
        assert_eq!(eng_bf16.draft_conv_canonical(), Some(Canonical::Bf16));
    }

    // 2. Direct drafter bit-identity check: fused `gl_df2_dyn_conv2_nvfp4_sm120` + `Q8_0` conv/selector
    //    must propose the exact same 64-node tree (`tokens` + `parents`) as unfused `LUNATIC_NO_FUSED_NVFP4_QUANT=1`,
    //    and toggling `LUNATIC_DF2_HEAD_W4A16=1` -> `LUNATIC_DF2_HEAD_W4A4=1` on the same instance must invalidate
    //    captured CUDA graphs cleanly.
    {
        unsafe {
            std::env::set_var("LUNATIC_DF2_Q8_CONV", "1");
            std::env::set_var("LUNATIC_DF2_HEAD_W4A4", "1");
        }
        let _g_q8 = EnvVarGuard("LUNATIC_DF2_Q8_CONV");
        let _g_hw4 = EnvVarGuard("LUNATIC_DF2_HEAD_W4A4");

        let dev = Device::get(0)?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let emb_bytes = bf16_bytes(vocab as usize * 256, 101, 0.25);
        let embed_w = MemBuffer::upload_host_mapped_or_device(&ctx, &emb_bytes)?;
        let mut w_out = QscLinear::upload_full(&ctx, &sc, "output.weight", Some(1.15e-4), false)?;
        w_out.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
        let d_taps = cuda::runtime::DeviceBuffer::alloc(&ctx, 32 * 4 * 256 * 2)?;
        d_taps.write(0, &bf16_bytes(16 * 4 * 256, 9191, 0.25))?;

        let mut df2 = GlimmerDFlash2Cuda::open(&dg, &dsc, &g, &ctx, &stream, &w_out, 32, d_taps.ptr(), None)?;
        assert_eq!(df2.conv_proj_canonical(), Canonical::Q8);
        df2.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
        df2.commit_taps(&kernels, &stream, d_taps.ptr(), 8, 0)?;

        let mut fused_toks = Vec::new();
        let mut fused_parents = [0u32; 64];
        // Run 3 calls to cover warmup -> graph capture -> graph replay!
        for _ in 0..3 {
            df2.propose_tree_block(&kernels, &stream, &embed_w, &w_out, 17, 8, 64, &mut fused_toks, &mut fused_parents)?;
        }

        let mut unfused_toks = Vec::new();
        let mut unfused_parents = [0u32; 64];
        {
            unsafe { std::env::set_var("LUNATIC_NO_FUSED_NVFP4_QUANT", "1") };
            let _g_nf = EnvVarGuard("LUNATIC_NO_FUSED_NVFP4_QUANT");
            df2.propose_tree_block(&kernels, &stream, &embed_w, &w_out, 17, 8, 64, &mut unfused_toks, &mut unfused_parents)?;
        }
        assert_eq!(fused_toks, unfused_toks, "gl_df2_dyn_conv2_nvfp4_sm120 draft tokens != unfused");
        assert_eq!(fused_parents, unfused_parents, "gl_df2_dyn_conv2_nvfp4_sm120 tree parents != unfused");

        // Toggle `LUNATIC_DF2_HEAD_W4A16=1` on the same `df2` instance (after graph capture) and back!
        {
            unsafe { std::env::set_var("LUNATIC_DF2_HEAD_W4A16", "1") };
            let _g_hw16 = EnvVarGuard("LUNATIC_DF2_HEAD_W4A16");
            let mut w16_toks = Vec::new();
            let mut w16_parents = [0u32; 64];
            for _ in 0..2 {
                df2.propose_tree_block(&kernels, &stream, &embed_w, &w_out, 17, 8, 64, &mut w16_toks, &mut w16_parents)?;
            }
            assert_eq!(w16_toks.len(), 64);
            assert_eq!(w16_toks[0], 17);
        }
        let mut replay_toks = Vec::new();
        let mut replay_parents = [0u32; 64];
        for _ in 0..2 {
            df2.propose_tree_block(&kernels, &stream, &embed_w, &w_out, 17, 8, 64, &mut replay_toks, &mut replay_parents)?;
        }
        assert_eq!(replay_toks, fused_toks, "W4A16 -> W4A4 graph recapture failed to restore exact W4A4 tree");
        assert_eq!(replay_parents, fused_parents);
    }

    // 3. Greedy (`TREE=0`, `TREE=32`, `TREE=64`) and `T = 0.6` sampled 24-token generations with
    //    `Q8_0` conv/selector + fused `gl_df2_dyn_conv2_nvfp4_sm120` + `LUNATIC_DF2_HEAD_W4A4=1`
    //    produce 24/24 exact target-verified parity against `--no-draft` `M = 1`!
    let prompt: Vec<u32> = (0..24u32).map(|i| (i * 19 + 7) % (vocab - 32)).collect();
    plain_eng.reset()?;
    let (plain_greedy, _) = plain_eng.generate_stream(&prompt, 24, None, &mut |_| true)?;

    let sample_cfg = CudaSampleCfg {
        temp: 0.6,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let seed = 606_060u64;
    let plain_sampled = {
        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        plain_eng.reset()?;
        let (ids, st) = plain_eng.generate_stream(&prompt, 24, Some((&sample_cfg, seed)), &mut |_| true)?;
        assert_eq!(st.drafted, 0);
        ids
    };
    assert_eq!(plain_greedy.len(), 24);
    assert_eq!(plain_sampled.len(), 24);

    unsafe {
        std::env::set_var("LUNATIC_DF2_Q8_CONV", "1");
        std::env::set_var("LUNATIC_DF2_HEAD_W4A4", "1");
    }
    let _g_q8 = EnvVarGuard("LUNATIC_DF2_Q8_CONV");
    let _g_hw4 = EnvVarGuard("LUNATIC_DF2_HEAD_W4A4");

    for &tree_env in &["0", "32", "64"] {
        unsafe { std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env) };
        let _g_tree = EnvVarGuard("LUNATIC_GLIMMER_TREE");

        let mut spec_eng = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
        assert_eq!(spec_eng.draft_conv_canonical(), Some(Canonical::Q8));
        assert_eq!(spec_eng.shortlist_len(), Some(512));

        let (spec_greedy, st_g) = spec_eng.generate_stream(&prompt, 24, None, &mut |_| true)?;
        assert_eq!(
            spec_greedy, plain_greedy,
            "greedy 24/24 parity failed for slim DFlash-2 (TREE={tree_env})"
        );
        assert!(st_g.drafted > 0 && st_g.rounds > 0);

        spec_eng.reset()?;
        let (spec_sampled, st_s) =
            spec_eng.generate_stream(&prompt, 24, Some((&sample_cfg, seed)), &mut |_| true)?;
        assert_eq!(
            spec_sampled, plain_sampled,
            "T=0.6 sampled 24/24 parity failed for slim DFlash-2 (TREE={tree_env})"
        );
        assert!(st_s.drafted > 0 && st_s.rounds > 0);
    }

    Ok(())
}

#[test]
fn glimmer_coalesced_swiglu_postnorm_and_bf16_ffn_gu_prefill_parity() -> Result<()> {
    use cuda::params::GlimmerElemArgs;
    use cuda::runtime::{DeviceBuffer, LaunchConfig};
    use cuda::toy_ckpt::{e2m1_from_f32, e4m3_from_f32, e4m3_to_f32};

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_coalesced_swiglu_postnorm_and_bf16_ffn_gu_prefill_parity: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping glimmer_coalesced_swiglu_postnorm_and_bf16_ffn_gu_prefill_parity: requires sm_120+");
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    fn cpu_quant_bf16_rows_to_nvfp4(
        bf_rows: &[half::bf16],
        m: usize,
        dim: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let m_pad8 = (m + 7) & !7;
        let n_b64 = dim / 64;
        let mut fp4_u32 = vec![0u32; (m_pad8 / 8) * n_b64 * 64];
        let mut sf_u32 = vec![0u32; (m_pad8 / 8) * n_b64 * 8];
        let mut outer = vec![0.0f32; m_pad8];

        for m_row in 0..m {
            let mb = m_row / 8;
            let mr8 = m_row % 8;
            let row = &bf_rows[m_row * dim..(m_row + 1) * dim];
            let mut amax = 0.0f32;
            for &b in row {
                amax = amax.max(b.to_f32().abs());
            }
            let out_sc = if amax > 0.0 {
                amax * (1.0f32 / (448.0f32 * 6.0f32))
            } else {
                1.0f32
            };
            let inv_o = if out_sc > 0.0 { 1.0f32 / out_sc } else { 0.0f32 };
            outer[m_row] = out_sc;

            for ks in 0..n_b64 {
                let mut q_sub = [(0u32, 0u32); 4];
                let mut sc_sub = [0u8; 4];
                for sub in 0..4 {
                    let mut fv = [0.0f32; 16];
                    let mut bmax = 0.0f32;
                    for j in 0..16 {
                        let v = row[ks * 64 + sub * 16 + j].to_f32() * inv_o;
                        fv[j] = v;
                        bmax = bmax.max(v.abs());
                    }
                    if bmax > 0.0 {
                        let sc_f = (bmax * (1.0f32 / 6.0f32)).min(448.0f32);
                        let mut sb = e4m3_from_f32(sc_f) & 0x7F;
                        if sb == 0x7F {
                            sb = 0x7E;
                        }
                        let s_val = e4m3_to_f32(sb);
                        let inv_s = if s_val > 0.0 { 1.0f32 / s_val } else { 0.0f32 };
                        let pack8 = |slice: &[f32]| -> u32 {
                            let mut w = 0u32;
                            for p in 0..4 {
                                let lo = e2m1_from_f32(slice[2 * p] * inv_s) & 0xF;
                                let hi = e2m1_from_f32(slice[2 * p + 1] * inv_s) & 0xF;
                                w |= ((lo | (hi << 4)) as u32) << (p * 8);
                            }
                            w
                        };
                        q_sub[sub] = (pack8(&fv[0..8]), pack8(&fv[8..16]));
                        sc_sub[sub] = sb;
                    }
                }
                let u32_base = ((mb * n_b64 + ks) * 32 + (mr8 << 2)) * 2;
                fp4_u32[u32_base] = q_sub[0].0;
                fp4_u32[u32_base + 1] = q_sub[2].0;
                fp4_u32[u32_base + 2] = q_sub[0].1;
                fp4_u32[u32_base + 3] = q_sub[2].1;
                fp4_u32[u32_base + 4] = q_sub[1].0;
                fp4_u32[u32_base + 5] = q_sub[3].0;
                fp4_u32[u32_base + 6] = q_sub[1].1;
                fp4_u32[u32_base + 7] = q_sub[3].1;
                sf_u32[(mb * n_b64 + ks) * 8 + mr8] = u32::from_le_bytes(sc_sub);
            }
        }
        (
            bytemuck::cast_slice(&fp4_u32).to_vec(),
            bytemuck::cast_slice(&sf_u32).to_vec(),
            outer,
        )
    }

    let gen_f32 = |n: usize, seed: u64, base: f32, step: f32| -> Vec<f32> {
        let mut s = seed ^ 0xA5A5_5A5A_F0F0_0F0F;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let k = ((s & 0x7F) as i32) - 64;
            out.push(base + (k as f32) * step);
        }
        out
    };

    // 1. Direct `gl_postnorm_res_prenorm_nvfp4_sm120` parity (`m = 19`, `m_pad8 = 24`)
    //    at `dim = 6656` (`104` b64 blocks, `block = [256, 1, 1]`), `dim = 512`, and `dim = 8320` (`130 > 128` fallback).
    for &dim in &[6656usize, 512, 8320] {
        let m = 19usize;
        let m_pad8 = (m + 7) & !7;
        let post_eps = 1e-8f32;
        let pre_eps = 1e-5f32;
        let y_in = gen_f32(m * dim, 1101 + dim as u64, 0.0, 0.0234375);
        let h_init = gen_f32(m * dim, 2202 + dim as u64, 0.0, 0.03125);
        let pw = gen_f32(dim, 3303 + dim as u64, 0.5, 0.00390625);
        let nw = gen_f32(dim, 4404 + dim as u64, 1.0, 0.00390625);

        let mut ref_h = h_init.clone();
        let mut ref_bf = vec![half::bf16::ZERO; m * dim];
        for r in 0..m {
            let yr = &y_in[r * dim..(r + 1) * dim];
            let hr = &mut ref_h[r * dim..(r + 1) * dim];
            let ss_y: f64 = yr.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let sc_y = ((ss_y / (dim as f64) + (post_eps as f64)).sqrt().recip()) as f32;
            let mut ss_h = 0.0f64;
            for c in 0..dim {
                hr[c] = (yr[c] * sc_y).mul_add(pw[c], hr[c]);
                ss_h += (hr[c] as f64) * (hr[c] as f64);
            }
            let sc_h = ((ss_h / (dim as f64) + (pre_eps as f64)).sqrt().recip()) as f32;
            for c in 0..dim {
                ref_bf[r * dim + c] = half::bf16::from_f32(hr[c] * sc_h * nw[c]);
            }
        }
        let (ref_fp4, ref_sf, ref_outer) = cpu_quant_bf16_rows_to_nvfp4(&ref_bf, m, dim);

        let d_y = DeviceBuffer::alloc(&ctx, y_in.len() * 4)?;
        let d_h = DeviceBuffer::alloc(&ctx, h_init.len() * 4)?;
        let d_pw = DeviceBuffer::alloc(&ctx, pw.len() * 4)?;
        let d_nw = DeviceBuffer::alloc(&ctx, nw.len() * 4)?;
        let fp4_bytes = m_pad8 * (dim / 2);
        let sf_bytes = m_pad8 * (dim / 16);
        let ds_bytes = sf_bytes + m_pad8 * 4;
        let d_fp4 = DeviceBuffer::alloc(&ctx, fp4_bytes)?;
        let d_ds = DeviceBuffer::alloc(&ctx, ds_bytes)?;

        d_y.write(0, bytemuck::cast_slice(&y_in))?;
        d_h.write(0, bytemuck::cast_slice(&h_init))?;
        d_pw.write(0, bytemuck::cast_slice(&pw))?;
        d_nw.write(0, bytemuck::cast_slice(&nw))?;
        d_fp4.write(0, &vec![0xA5u8; fp4_bytes])?;
        d_ds.write(0, &vec![0xA5u8; ds_bytes])?;

        let q_threads = if dim >= 4096 { 256u32 } else { 128u32 };
        let mut args = GlimmerElemArgs {
            tokens: 0,
            embed_w: 0,
            h: d_h.ptr(),
            sub_in: d_y.ptr(),
            post_norm_w: d_pw.ptr(),
            pre_norm_w: d_nw.ptr(),
            taps_bf16: 0,
            out_bf16: 0,
            out_q8: d_fp4.ptr(),
            out_ds: d_ds.ptr(),
            m: m as i32,
            dim: dim as i32,
            tap_or_flags: -1,
            n_taps: 0,
            post_eps,
            pre_eps,
        };
        unsafe {
            kernels.launch(
                "gl_postnorm_res_prenorm_nvfp4_sm120",
                &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &stream),
                &mut args,
            )?;
        }
        stream.synchronize()?;

        let mut got_h = vec![0.0f32; m * dim];
        let mut got_fp4 = vec![0u8; fp4_bytes];
        let mut got_ds = vec![0u8; ds_bytes];
        d_h.read(0, bytemuck::cast_slice_mut(&mut got_h))?;
        d_fp4.read(0, &mut got_fp4)?;
        d_ds.read(0, &mut got_ds)?;
        let got_sf = &got_ds[..sf_bytes];
        let got_outer: &[f32] = bytemuck::cast_slice(&got_ds[sf_bytes..]);

        let max_h_diff = got_h
            .iter()
            .zip(&ref_h)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_outer_diff = got_outer
            .iter()
            .zip(&ref_outer)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let fp4_diffs = got_fp4.iter().zip(&ref_fp4).filter(|(a, b)| a != b).count();
        let sf_diffs = got_sf.iter().zip(&ref_sf).filter(|(a, b)| a != b).count();
        assert!(
            max_h_diff < 1e-5,
            "gl_postnorm_res_prenorm_nvfp4_sm120 dim={dim} h max_diff={max_h_diff} >= 1e-5"
        );
        assert!(
            max_outer_diff < 1e-5,
            "gl_postnorm_res_prenorm_nvfp4_sm120 dim={dim} outer max_diff={max_outer_diff} >= 1e-5"
        );
        assert_eq!(
            fp4_diffs, 0,
            "gl_postnorm_res_prenorm_nvfp4_sm120 dim={dim} fp4 byte diffs={fp4_diffs}"
        );
        assert_eq!(
            sf_diffs, 0,
            "gl_postnorm_res_prenorm_nvfp4_sm120 dim={dim} sf byte diffs={sf_diffs}"
        );
    }

    // 2. Direct `gl_swiglu_quant_nvfp4_sm120` parity across `m = 19` (`m_pad8 = 24`)
    //    at `dim = 19968` (`312` b64 blocks), `dim = 512` (`8` b64 blocks), and `dim = 20736` (`324 > 312` fallback)
    //    for BOTH `FP32` fused (`tap_or_flags = 1`) and `BF16` fused (`tap_or_flags = 3`) inputs!
    for &dim in &[19968usize, 512, 20736] {
        let m = 19usize;
        let m_pad8 = (m + 7) & !7;
        let raw_gu = gen_f32(m * 2 * dim, 5505 + dim as u64, 0.0, 0.0234375);
        // Pre-round inputs to BF16 so `FP32` (`tap_or_flags = 1`) and `BF16` (`tap_or_flags = 3`)
        // compute `silu(bf16(g)) * bf16(u)` over identical numerical inputs!
        let gu_bf16: Vec<half::bf16> = raw_gu.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let gu_f32: Vec<f32> = gu_bf16.iter().map(|&b| b.to_f32()).collect();

        let mut ref_bf = vec![half::bf16::ZERO; m * dim];
        for r in 0..m {
            let gr = &gu_f32[r * 2 * dim..r * 2 * dim + dim];
            let ur = &gu_f32[r * 2 * dim + dim..(r + 1) * 2 * dim];
            for c in 0..dim {
                let g = gr[c];
                let sw = (g / (1.0f32 + (-g).exp())) * ur[c];
                ref_bf[r * dim + c] = half::bf16::from_f32(sw);
            }
        }
        let (ref_fp4, ref_sf, ref_outer) = cpu_quant_bf16_rows_to_nvfp4(&ref_bf, m, dim);
        let ref_outer_bytes: &[u8] = bytemuck::cast_slice(&ref_outer);

        let n_b64 = dim / 64;
        let q_threads = if n_b64 <= 128 {
            128u32
        } else if n_b64 <= 256 {
            256u32
        } else {
            320u32
        };
        let fp4_bytes = m_pad8 * (dim / 2);
        let sf_bytes = m_pad8 * (dim / 16);
        let ds_bytes = sf_bytes + m_pad8 * 4;
        let d_fp4 = DeviceBuffer::alloc(&ctx, fp4_bytes)?;
        let d_ds = DeviceBuffer::alloc(&ctx, ds_bytes)?;

        for &flags in &[0i32, 1i32, 2i32, 3i32] {
            let is_fused = (flags & 1) != 0;
            let is_bf16 = (flags & 2) != 0;
            let (d_g, d_u_opt) = if is_fused {
                if !is_bf16 {
                    let b = DeviceBuffer::alloc(&ctx, gu_f32.len() * 4)?;
                    b.write(0, bytemuck::cast_slice(&gu_f32))?;
                    (b, None)
                } else {
                    let raw_u16: Vec<u16> = gu_bf16.iter().map(|b| b.to_bits()).collect();
                    let b = DeviceBuffer::alloc(&ctx, raw_u16.len() * 2)?;
                    b.write(0, bytemuck::cast_slice(&raw_u16))?;
                    (b, None)
                }
            } else {
                let mut g_f32 = Vec::with_capacity(m * dim);
                let mut u_f32 = Vec::with_capacity(m * dim);
                for r in 0..m {
                    g_f32.extend_from_slice(&gu_f32[r * 2 * dim..r * 2 * dim + dim]);
                    u_f32.extend_from_slice(&gu_f32[r * 2 * dim + dim..(r + 1) * 2 * dim]);
                }
                if !is_bf16 {
                    let bg = DeviceBuffer::alloc(&ctx, g_f32.len() * 4)?;
                    let bu = DeviceBuffer::alloc(&ctx, u_f32.len() * 4)?;
                    bg.write(0, bytemuck::cast_slice(&g_f32))?;
                    bu.write(0, bytemuck::cast_slice(&u_f32))?;
                    (bg, Some(bu))
                } else {
                    let g_u16: Vec<u16> = g_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
                    let u_u16: Vec<u16> = u_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
                    let bg = DeviceBuffer::alloc(&ctx, g_u16.len() * 2)?;
                    let bu = DeviceBuffer::alloc(&ctx, u_u16.len() * 2)?;
                    bg.write(0, bytemuck::cast_slice(&g_u16))?;
                    bu.write(0, bytemuck::cast_slice(&u_u16))?;
                    (bg, Some(bu))
                }
            };
            d_fp4.write(0, &vec![0xA5u8; fp4_bytes])?;
            d_ds.write(0, &vec![0xA5u8; ds_bytes])?;

            let mut args = GlimmerElemArgs {
                tokens: 0,
                embed_w: 0,
                h: 0,
                sub_in: d_g.ptr(),
                post_norm_w: d_u_opt.as_ref().map_or(0, DeviceBuffer::ptr),
                pre_norm_w: 0,
                taps_bf16: 0,
                out_bf16: 0,
                out_q8: d_fp4.ptr(),
                out_ds: d_ds.ptr(),
                m: m as i32,
                dim: dim as i32,
                tap_or_flags: flags,
                n_taps: 0,
                post_eps: 0.0,
                pre_eps: 0.0,
            };
            unsafe {
                kernels.launch(
                    "gl_swiglu_quant_nvfp4_sm120",
                    &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &stream),
                    &mut args,
                )?;
            }
            stream.synchronize()?;

            let mut got_fp4 = vec![0u8; fp4_bytes];
            let mut got_ds = vec![0u8; ds_bytes];
            d_fp4.read(0, &mut got_fp4)?;
            d_ds.read(0, &mut got_ds)?;
            let got_sf = &got_ds[..sf_bytes];
            let got_outer_bytes = &got_ds[sf_bytes..];

            let fp4_diffs = got_fp4.iter().zip(&ref_fp4).filter(|(a, b)| a != b).count();
            let sf_diffs = got_sf.iter().zip(&ref_sf).filter(|(a, b)| a != b).count();
            let outer_diffs = got_outer_bytes
                .iter()
                .zip(ref_outer_bytes)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                fp4_diffs, 0,
                "gl_swiglu_quant_nvfp4_sm120 dim={dim} flags={flags} fp4 byte diffs={fp4_diffs}"
            );
            assert_eq!(
                sf_diffs, 0,
                "gl_swiglu_quant_nvfp4_sm120 dim={dim} flags={flags} sf byte diffs={sf_diffs}"
            );
            assert_eq!(
                outer_diffs, 0,
                "gl_swiglu_quant_nvfp4_sm120 dim={dim} flags={flags} outer byte diffs={outer_diffs}"
            );
        }
    }

    // 3. Synthetic `NVFP4` `GlimmerCuda` `160`-token prefill (`m >= 128`, exercising `qsc_rep_write_tile_epilogue`
    //    `base_mode == 0` `BF16` `d_ffn_gu` + `tap_or_flags = 3`) vs `LUNATIC_NO_BF16_FFN_GU=1` (`FP32` `d_ffn_gu`)
    //    and sequential `M = 1` `step_logits`!
    let vocab = 512u32;
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_bf16_ffn_gu.gguf");
    let qsc_p = tmp.path().join("glimmer_bf16_ffn_gu.qsc");
    write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 64, vocab, Canonical::Nvfp4, false)?;
    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;

    let prompt: Vec<u32> = (0..160u32).map(|i| (i * 17 + 5) % vocab).collect();
    let mut eng = GlimmerCuda::open_default(&g, &sc, 256, 256, true, None, 0, Some(0))?;
    let (logits_bf16_gu, _) = eng.eval_logits(&prompt)?;

    let logits_fp32_gu = {
        unsafe { std::env::set_var("LUNATIC_NO_BF16_FFN_GU", "1") };
        let _g_nobf = EnvVarGuard("LUNATIC_NO_BF16_FFN_GU");
        eng.reset()?;
        let (l, _) = eng.eval_logits(&prompt)?;
        l
    };

    eng.reset()?;
    let mut logits_seq = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let (_, l) = eng.step_logits(tok, pos)?;
        if pos + 1 == prompt.len() {
            logits_seq = l;
        }
    }

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    };

    let cos_fp32 = cosine(&logits_bf16_gu, &logits_fp32_gu);
    let cos_seq = cosine(&logits_bf16_gu, &logits_seq);
    assert!(
        cos_fp32 >= 0.9995,
        "160-tok prefill BF16 ffn_gu vs FP32 ffn_gu cosine={cos_fp32} < 0.9995"
    );
    assert!(
        cos_seq >= 0.9995,
        "160-tok prefill BF16 ffn_gu vs sequential M=1 step_logits cosine={cos_seq} < 0.9995"
    );
    assert_eq!(
        argmax(&logits_bf16_gu),
        argmax(&logits_fp32_gu),
        "160-tok prefill BF16 ffn_gu top-1 argmax mismatch vs FP32 ffn_gu"
    );
    assert_eq!(
        argmax(&logits_bf16_gu),
        argmax(&logits_seq),
        "160-tok prefill BF16 ffn_gu top-1 argmax mismatch vs sequential M=1 step_logits"
    );

    // Also verify `distinct_scales = true` (`DevGlimmerFfnGu::Split`) stays on `FP32` `base_mode = 1` at `m = 160`.
    let split_gguf_p = tmp.path().join("glimmer_split_ffn_gu.gguf");
    let split_qsc_p = tmp.path().join("glimmer_split_ffn_gu.qsc");
    write_glimmer_gguf(&split_gguf_p, 4, 256, 512, 32, 2, 128, 64, vocab, Canonical::Nvfp4, true)?;
    let sg = Gguf::open(&split_gguf_p)?;
    sidecar::build(&sg, &split_qsc_p, 4096)?;
    let ssc = Sidecar::open(&split_qsc_p)?;
    let mut split_eng = GlimmerCuda::open_default(&sg, &ssc, 256, 256, true, None, 0, Some(0))?;
    let (split_def, _) = split_eng.eval_logits(&prompt)?;
    let split_nobf = {
        unsafe { std::env::set_var("LUNATIC_NO_BF16_FFN_GU", "1") };
        let _g_nobf = EnvVarGuard("LUNATIC_NO_BF16_FFN_GU");
        split_eng.reset()?;
        let (l, _) = split_eng.eval_logits(&prompt)?;
        l
    };
    assert_eq!(
        split_def, split_nobf,
        "Split w_ffn_gu at m=160 must remain bit-identical under LUNATIC_NO_BF16_FFN_GU"
    );

    Ok(())
}

#[test]
fn glimmer_fa2_q256_global_and_cp_async_q8_long_prefill_parity() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        assert!(
            names.contains("gl_attn_prefill_tc_q256"),
            "{arch} missing gl_attn_prefill_tc_q256"
        );
        assert!(
            names.contains("gl_attn_prefill_q8_tc"),
            "{arch} missing gl_attn_prefill_q8_tc"
        );
    }

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_fa2_q256_global_and_cp_async_q8_long_prefill_parity: no CUDA GPU");
        return Ok(());
    }

    let vocab = 512u32;
    let tmp = tempfile::tempdir()?;
    let max_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    };

    // Test both `Canonical::Nvfp4` (`out_q8 == null` direct `bf16x2` epilogue) and
    // `Canonical::Q8` (`out_q8 != null` SMEM `Q8_1_16` epilogue across all 16 warps in `_q256`),
    // across:
    //  - 2,200 tokens with `chunk = 2048` (`2048 + 152` -> `pos0 = 0, m = 2048`, `pos0 + m >= 2048`),
    //  - 2,200 tokens with `chunk = 1024` (`1024 + 1024 + 152` -> `pos0 = 1024, m = 1024` cross-chunk Global KV!),
    //  - 2,205 tokens with `chunk = 2300` (`pos0 = 0, m = 2205` -> partial tail CTA `2205 % 16 = 13`, `2205 % 8 = 5`).
    let prompt_2200: Vec<u32> = (0..2200u32).map(|i| (i * 31 + 7) % vocab).collect();
    let prompt_2205: Vec<u32> = (0..2205u32).map(|i| (i * 29 + 11) % vocab).collect();

    for &canon in &[Canonical::Nvfp4, Canonical::Q8] {
        let tag = if canon == Canonical::Nvfp4 { "nvfp4" } else { "q8" };
        let gguf_p = tmp.path().join(format!("glimmer_fa2_q256_{tag}.gguf"));
        let qsc_p = tmp.path().join(format!("glimmer_fa2_q256_{tag}.qsc"));
        write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 64, vocab, canon, false)?;
        if canon == Canonical::Q8 {
            // `finite_quant_blocks(Q8)` uses `d = 1/32` (`w in [-4, 4]`, saturating `softcap = 20`);
            // rescale `Q8_0` block headers to `d = 1/256` (`w in [-0.5, 0.5]`, unsaturated below `softcap = 20`).
            let g0 = Gguf::open(&gguf_p)?;
            let q8_locs: Vec<(usize, usize)> = g0
                .tensors
                .iter()
                .filter(|t| t.name != "token_embd.weight" && t.ty_raw == 8)
                .map(|t| {
                    let (_, off, len) = g0.tensor_file_location(&t.name).unwrap();
                    (off as usize, len as usize)
                })
                .collect();
            drop(g0);
            let mut raw = std::fs::read(&gguf_p)?;
            let d_bits = half::f16::from_f32(1.0 / 256.0).to_bits().to_le_bytes();
            for (off, len) in q8_locs {
                for blk in raw[off..off + len].chunks_exact_mut(34) {
                    blk[0..2].copy_from_slice(&d_bits);
                }
            }
            std::fs::write(&gguf_p, raw)?;
        }
        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;

        for &(chunk, prompt) in &[
            (2048usize, prompt_2200.as_slice()),
            (1024usize, prompt_2200.as_slice()),
            (2300usize, prompt_2205.as_slice()),
        ] {
            // 1. `FP16` Global KV: opt-in `LUNATIC_FA2_Q256=1` (`gl_attn_prefill_tc_q256`) vs default (`gl_attn_prefill_tc`)
            let mut eng_fp16 = GlimmerCuda::open_default(&g, &sc, 4096, chunk, true, None, 0, Some(0))?;
            assert!(!eng_fp16.is_glob_kv_q8());
            let logits_q256 = {
                unsafe { std::env::set_var("LUNATIC_FA2_Q256", "1") };
                let _g_q256 = EnvVarGuard("LUNATIC_FA2_Q256");
                let (l, _) = eng_fp16.eval_logits(prompt)?;
                l
            };

            let logits_q128 = {
                unsafe {
                    std::env::set_var("LUNATIC_NO_FA2_Q256", "1");
                    std::env::set_var("LUNATIC_NO_MXFP8_FA3", "1");
                }
                let _g_no_q256 = EnvVarGuard("LUNATIC_NO_FA2_Q256");
                let _g_no_fa3 = EnvVarGuard("LUNATIC_NO_MXFP8_FA3");
                eng_fp16.reset()?;
                let (l, _) = eng_fp16.eval_logits(prompt)?;
                l
            };

            let diff_q256 = max_abs_diff(&logits_q256, &logits_q128);
            assert!(
                diff_q256 < 1e-3,
                "{canon:?} chunk={chunk} len={}: gl_attn_prefill_tc_q256 vs gl_attn_prefill_tc max_abs={diff_q256} >= 1e-3",
                prompt.len()
            );
            assert_eq!(
                argmax(&logits_q256),
                argmax(&logits_q128),
                "{canon:?} chunk={chunk} len={}: gl_attn_prefill_tc_q256 top-1 argmax mismatch",
                prompt.len()
            );

            // 2. `LUNATIC_GLIMMER_KV_Q8=1` (`Q8_0` Global KV): 2-stage `cp.async` `gl_attn_prefill_q8_tc`
            //    vs `FP16` Global KV prefill (`< 5e-2`, identical top-1 argmax).
            let logits_kv_q8 = {
                unsafe { std::env::set_var("LUNATIC_GLIMMER_KV_Q8", "1") };
                let _g_kv_q8 = EnvVarGuard("LUNATIC_GLIMMER_KV_Q8");
                let mut eng_q8 = GlimmerCuda::open_default(&g, &sc, 4096, chunk, false, None, 0, Some(0))?;
                assert!(eng_q8.is_glob_kv_q8());
                let (l, _) = eng_q8.eval_logits(prompt)?;
                l
            };

            let diff_q8_vs_fp16 = max_abs_diff(&logits_kv_q8, &logits_q256);
            assert!(
                diff_q8_vs_fp16 < 5e-2,
                "{canon:?} chunk={chunk} len={}: 2-stage gl_attn_prefill_q8_tc vs FP16 prefill max_abs={diff_q8_vs_fp16} >= 5e-2",
                prompt.len()
            );
            assert_eq!(
                argmax(&logits_kv_q8),
                argmax(&logits_q256),
                "{canon:?} chunk={chunk} len={}: 2-stage gl_attn_prefill_q8_tc top-1 argmax mismatch vs FP16 prefill",
                prompt.len()
            );
        }

        // 3. Direct `GlimmerCpu` F32 oracle parity on `300` tokens (`> n_swa = 64`, so `3` SWA layers wrap
        //    and Global layer 3 exercises 10-tile 2-stage `cp.async` `gl_attn_prefill_q8_tc` across both
        //    even `kh = 0` `0 mod 16` and odd `kh = 1` `8 mod 16` Global `Q8_0` KV heads!).
        let sub_prompt = &prompt_2205[..300];
        let cfg = GlimmerConfig::from_gguf(&g)?;
        let mut cpu = GlimmerCpu::new(cfg);
        let mut cpu_logits = Vec::new();
        for &t in sub_prompt {
            cpu_logits = cpu.step(&g, t)?;
        }
        let gpu_q8_logits = {
            unsafe { std::env::set_var("LUNATIC_GLIMMER_KV_Q8", "1") };
            let _g_kv_q8 = EnvVarGuard("LUNATIC_GLIMMER_KV_Q8");
            let mut eng_q8 = GlimmerCuda::open_default(&g, &sc, 4096, 1024, false, None, 0, Some(0))?;
            let (l, _) = eng_q8.eval_logits(sub_prompt)?;
            l
        };
        let diff_cpu = max_abs_diff(&gpu_q8_logits, &cpu_logits);
        assert!(
            diff_cpu < 5e-2,
            "{canon:?}: 2-stage gl_attn_prefill_q8_tc vs GlimmerCpu F32 oracle max_abs={diff_cpu} >= 5e-2"
        );
        assert_eq!(
            argmax(&gpu_q8_logits),
            argmax(&cpu_logits),
            "{canon:?}: 2-stage gl_attn_prefill_q8_tc vs GlimmerCpu F32 oracle top-1 argmax mismatch"
        );
    }

    Ok(())
}

#[test]
fn glimmer_cp_async_fp16_decode_tree_verify_and_16k_long_splitk_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_cp_async_fp16_decode_tree_verify_and_16k_long_splitk_parity: no CUDA GPU");
        return Ok(());
    }

    let vocab = 512u32;
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_long_dec.gguf");
    let qsc_p = tmp.path().join("glimmer_long_dec.qsc");
    let df_p = tmp.path().join("dflash_long_dec.gguf");
    let df_qsc_p = tmp.path().join("dflash_long_dec.qsc");

    // 4-layer synthetic muse-glimmer (3 SWA-2048 layers + 1 Global NoPE layer) + 2-layer DFlash-2 drafter.
    write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 2048, vocab, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(&df_p, 2, 256, 512, 32, 8, 128, 64, vocab, &[1, 2, 3, 4], Canonical::Nvfp4)?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;

    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let max_abs_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    };

    // 1. Verify `verify_block_check_n` at `8`, `16`, `32`, and `64` tokens vs sequential `step_m1`
    //    on `ctx = 20480` with `FP16` Global KV (`!is_glob_kv_q8()`).
    let mut eng = GlimmerCuda::open_default(&g, &sc, 20480, 2048, true, None, 0, Some(0))?;
    assert!(!eng.is_glob_kv_q8());

    let blk64: Vec<u32> = (0..64u32).map(|i| (i * 19 + 5) % (vocab - 16)).collect();
    eng.reset()?;
    let mut seq64 = Vec::with_capacity(64);
    for (i, &t) in blk64.iter().enumerate() {
        seq64.push(eng.step_m1(t, i)?);
    }
    for &w in &[8usize, 16, 32, 64] {
        eng.reset()?;
        let vw = eng.verify_block_check_n(&blk64[..w])?;
        assert_eq!(vw, &seq64[..w], "verify_block_check_n({w}) mismatch vs sequential step_m1");
    }

    // Also verify `LUNATIC_GLIMMER_TREE=32` & `TREE=64` 16-token greedy parity after prefilling `2,200`
    // tokens (crossing SWA-2048 wrap!). Disable `SuffixDrafter` so DFlash-2 tree verify runs every round.
    let prompt_2200: Vec<u32> = (0..2200u32)
        .map(|i| ((i.wrapping_mul(2654435761)) >> 19) % (vocab - 16))
        .collect();
    let (plain_tree_ref, plain_tree_follow) = {
        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        eng.reset()?;
        let (ids, _) = eng.generate_stream(&prompt_2200, 16, None, &mut |_| true)?;
        let follow = eng.step_m1(*ids.last().unwrap(), eng.pos())?;
        (ids, follow)
    };
    for &tree_env in &["32", "64"] {
        unsafe {
            std::env::set_var("LUNATIC_SUFFIX", "0");
            std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env);
        }
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        let _g_tree = EnvVarGuard("LUNATIC_GLIMMER_TREE");
        let mut spec_tr = GlimmerCuda::open_default(&g, &sc, 4096, 2048, true, Some((&dg, &dsc)), 15, Some(0))?;
        assert!(!spec_tr.is_glob_kv_q8());
        let (ids_tr, st_tr) = spec_tr.generate_stream(&prompt_2200, 16, None, &mut |_| true)?;
        let follow_tr = spec_tr.step_m1(*ids_tr.last().unwrap(), spec_tr.pos())?;
        assert_eq!(
            ids_tr, plain_tree_ref,
            "2200-tok SWA-2048-wrapped LUNATIC_GLIMMER_TREE={tree_env} 16-token output diverged from M=1"
        );
        assert_eq!(
            follow_tr, plain_tree_follow,
            "2200-tok SWA-2048-wrapped LUNATIC_GLIMMER_TREE={tree_env} post-compaction step_m1 diverged"
        );
        assert!(st_tr.drafted > 0 && st_tr.rounds > 0);
    }

    // 2. Advance/prefill across the `pos0 = 16384` boundary (`pos0 = 16380..16390`), running `step_m1`
    //    and `step_logits` before (`pos < 16384`, `split_k = 24` short graph) and after (`pos >= 16384`,
    //    `split_k = 48` `_long` graph, captured & replayed `>= 3` steps!), asserting `< 1e-3` max abs
    //    logit diff and identical argmax against `INK_NO_GRAPH=1` + `LUNATIC_NO_LONG_M1_SK48=1` (`split_k = 24`).
    let pfx_16380: Vec<u32> = (0..16380u32)
        .map(|i| ((i.wrapping_mul(2246822519) ^ (i >> 5)) >> 17) % (vocab - 16))
        .collect();
    let boundary_toks: [u32; 11] = [17, 43, 89, 131, 173, 211, 257, 307, 353, 401, 449]; // pos 16380..=16390 (7 steps >= 16384 -> warmup + capture + 5 replays!)

    // Reference: ungraphed `INK_NO_GRAPH=1`, `split_k = 24` (`LUNATIC_NO_LONG_M1_SK48=1`).
    let (ref_ids, ref_logits) = {
        unsafe {
            std::env::set_var("INK_NO_GRAPH", "1");
            std::env::set_var("LUNATIC_NO_LONG_M1_SK48", "1");
        }
        let _g_ng = EnvVarGuard("INK_NO_GRAPH");
        let _g_nosk = EnvVarGuard("LUNATIC_NO_LONG_M1_SK48");
        let mut ref_eng = GlimmerCuda::open_default(&g, &sc, 20480, 2048, true, None, 0, Some(0))?;
        let _ = ref_eng.prefill(&pfx_16380)?;
        let mut ids = Vec::with_capacity(boundary_toks.len());
        let mut logs = Vec::with_capacity(boundary_toks.len());
        for (k, &tok) in boundary_toks.iter().enumerate() {
            let (best, l) = ref_eng.step_logits(tok, 16380 + k)?;
            ids.push(best);
            logs.push(l);
        }
        (ids, logs)
    };

    // Graphed engine (`step_m1` across `16380..=16390`, then `step_logits` across `16380..=16390`):
    let mut long_eng = GlimmerCuda::open_default(&g, &sc, 20480, 2048, true, None, 0, Some(0))?;
    let _ = long_eng.prime_prefix(&pfx_16380)?;
    assert!(!long_eng.has_captured_long_m1_graph());
    for (k, &tok) in boundary_toks.iter().enumerate() {
        let pos = 16380 + k;
        if pos < 16384 {
            assert!(
                !long_eng.has_captured_long_m1_graph(),
                "long M=1 graph must not capture before pos=16384 (at pos={pos})"
            );
        }
        let got = long_eng.step_m1(tok, pos)?;
        assert_eq!(got, ref_ids[k], "step_m1 boundary argmax mismatch at pos={pos}");
    }
    if long_eng.sm == Sm::Sm121a {
        assert!(
            long_eng.has_captured_long_m1_graph(),
            "expected graph_m1_argmax_long captured after >=2 steps at pos >= 16384 on Sm121a"
        );
    }

    // Restore `pfx_16380` and exercise `step_logits` across `16380..=16390` (`graph_m1_logits` -> `graph_m1_logits_long`):
    let hit = long_eng.prime_prefix(&pfx_16380)?;
    assert_eq!(hit, pfx_16380.len());
    for (k, &tok) in boundary_toks.iter().enumerate() {
        let pos = 16380 + k;
        let (best, got_l) = long_eng.step_logits(tok, pos)?;
        let diff = max_abs_diff(&got_l, &ref_logits[k]);
        assert!(
            diff < 1e-3,
            "step_logits boundary pos={pos} max_abs={diff} >= 1e-3 vs ungraphed split_k=24 reference"
        );
        assert_eq!(best, ref_ids[k], "step_logits best_id mismatch at pos={pos}");
        assert_eq!(argmax(&got_l), argmax(&ref_logits[k]), "step_logits argmax mismatch at pos={pos}");
    }

    // Exercise `step_sampled_gpu` (`LUNATIC_SUFFIX=0`, `n_draft = 0`) across `pos = 16380..16392`
    // on a fresh engine so `step_sampled_gpu` warms, captures, and replays `graph_m1_logits_long` directly.
    {
        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        let scfg = CudaSampleCfg {
            temp: 0.01,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
        };
        let ref_samp = {
            unsafe {
                std::env::set_var("INK_NO_GRAPH", "1");
                std::env::set_var("LUNATIC_NO_LONG_M1_SK48", "1");
            }
            let _g_ng = EnvVarGuard("INK_NO_GRAPH");
            let _g_nosk = EnvVarGuard("LUNATIC_NO_LONG_M1_SK48");
            let mut r_eng = GlimmerCuda::open_default(&g, &sc, 20480, 2048, true, None, 0, Some(0))?;
            let (ids, _) = r_eng.generate_stream(&pfx_16380, 12, Some((&scfg, 42)), &mut |_| true)?;
            ids
        };
        let mut samp_eng = GlimmerCuda::open_default(&g, &sc, 20480, 2048, true, None, 0, Some(0))?;
        let (got_samp, _) = samp_eng.generate_stream(&pfx_16380, 12, Some((&scfg, 42)), &mut |_| true)?;
        assert_eq!(got_samp, ref_samp, "step_sampled_gpu across 16384 boundary diverged");
        if samp_eng.sm == Sm::Sm121a {
            assert!(
                samp_eng.has_captured_long_m1_graph(),
                "expected step_sampled_gpu to capture graph_m1_logits_long across pos >= 16384 on Sm121a"
            );
        }
    }

    // 3. Also verify `kv_q8 == true` (`LUNATIC_GLIMMER_KV_Q8=1`) decode vs `verify_block_check_n` (`8, 16, 32, 64`).
    {
        unsafe { std::env::set_var("LUNATIC_GLIMMER_KV_Q8", "1") };
        let _g_q8 = EnvVarGuard("LUNATIC_GLIMMER_KV_Q8");
        let mut eng_q8 = GlimmerCuda::open_default(&g, &sc, 512, 256, false, None, 0, Some(0))?;
        assert!(eng_q8.is_glob_kv_q8());
        let mut seq_q8 = Vec::with_capacity(64);
        for (i, &t) in blk64.iter().enumerate() {
            seq_q8.push(eng_q8.step_m1(t, i)?);
        }
        for &w in &[8usize, 16, 32, 64] {
            eng_q8.reset()?;
            let vw = eng_q8.verify_block_check_n(&blk64[..w])?;
            assert_eq!(vw, &seq_q8[..w], "kv_q8=true verify_block_check_n({w}) mismatch vs step_m1");
        }
    }

    Ok(())
}

#[test]
fn glimmer_w4a4_bf16_prefill_text_mm_and_dflash2_taps_parity() -> Result<()> {
    use cuda::params::GlimmerElemArgs;
    use cuda::runtime::{DeviceBuffer, LaunchConfig};
    use cuda::toy_ckpt::{e2m1_from_f32, e4m3_from_f32, e4m3_to_f32};

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_w4a4_bf16_prefill_text_mm_and_dflash2_taps_parity: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping glimmer_w4a4_bf16_prefill_text_mm_and_dflash2_taps_parity: requires sm_120+");
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    fn cpu_quant_bf16_rows_to_nvfp4(
        bf_rows: &[half::bf16],
        m: usize,
        dim: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
        let m_pad8 = (m + 7) & !7;
        let n_b64 = dim / 64;
        let mut fp4_u32 = vec![0u32; (m_pad8 / 8) * n_b64 * 64];
        let mut sf_u32 = vec![0u32; (m_pad8 / 8) * n_b64 * 8];
        let mut outer = vec![0.0f32; m_pad8];

        for m_row in 0..m {
            let mb = m_row / 8;
            let mr8 = m_row % 8;
            let row = &bf_rows[m_row * dim..(m_row + 1) * dim];
            let mut amax = 0.0f32;
            for &b in row {
                amax = amax.max(b.to_f32().abs());
            }
            let out_sc = if amax > 0.0 {
                amax * (1.0f32 / (448.0f32 * 6.0f32))
            } else {
                1.0f32
            };
            let inv_o = if out_sc > 0.0 { 1.0f32 / out_sc } else { 0.0f32 };
            outer[m_row] = out_sc;

            for ks in 0..n_b64 {
                let mut q_sub = [(0u32, 0u32); 4];
                let mut sc_sub = [0u8; 4];
                for sub in 0..4 {
                    let mut fv = [0.0f32; 16];
                    let mut bmax = 0.0f32;
                    for j in 0..16 {
                        let v = row[ks * 64 + sub * 16 + j].to_f32() * inv_o;
                        fv[j] = v;
                        bmax = bmax.max(v.abs());
                    }
                    if bmax > 0.0 {
                        let sc_f = (bmax * (1.0f32 / 6.0f32)).min(448.0f32);
                        let mut sb = e4m3_from_f32(sc_f) & 0x7F;
                        if sb == 0x7F {
                            sb = 0x7E;
                        }
                        let s_val = e4m3_to_f32(sb);
                        let inv_s = if s_val > 0.0 { 1.0f32 / s_val } else { 0.0f32 };
                        let pack8 = |slice: &[f32]| -> u32 {
                            let mut w = 0u32;
                            for p in 0..4 {
                                let lo = e2m1_from_f32(slice[2 * p] * inv_s) & 0xF;
                                let hi = e2m1_from_f32(slice[2 * p + 1] * inv_s) & 0xF;
                                w |= ((lo | (hi << 4)) as u32) << (p * 8);
                            }
                            w
                        };
                        q_sub[sub] = (pack8(&fv[0..8]), pack8(&fv[8..16]));
                        sc_sub[sub] = sb;
                    }
                }
                let u32_base = ((mb * n_b64 + ks) * 32 + (mr8 << 2)) * 2;
                fp4_u32[u32_base] = q_sub[0].0;
                fp4_u32[u32_base + 1] = q_sub[2].0;
                fp4_u32[u32_base + 2] = q_sub[0].1;
                fp4_u32[u32_base + 3] = q_sub[2].1;
                fp4_u32[u32_base + 4] = q_sub[1].0;
                fp4_u32[u32_base + 5] = q_sub[3].0;
                fp4_u32[u32_base + 6] = q_sub[1].1;
                fp4_u32[u32_base + 7] = q_sub[3].1;
                sf_u32[(mb * n_b64 + ks) * 8 + mr8] = u32::from_le_bytes(sc_sub);
            }
        }
        (
            bytemuck::cast_slice(&fp4_u32).to_vec(),
            bytemuck::cast_slice(&sf_u32).to_vec(),
            outer,
        )
    }

    let gen_f32 = |n: usize, seed: u64, base: f32, step: f32| -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let k = ((s & 0x7F) as i32) - 64;
            out.push(base + (k as f32) * step);
        }
        out
    };

    // Part A: Direct CPU-oracle byte-exact parity for the new warp-coalesced Sm120/Sm121a kernels:
    //  A1. `gl_quant_bf16_to_nvfp4_sm120` (`dim = 4096` & `dim = 8320` fallback)
    //  A2. `gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120` + unaligned `gl_prenorm_from_h_nvfp4_sm120` (`row_off = 6`, `span_m = 7` inside `m = 19`)
    //  A3. `gl_postnorm_res_tap_prenorm_nvfp4_sm120` (`BF16` `sub_in`, `tap_slot = 2` inside `n_taps = 5`, both `NVFP4` and final-layer `out_bf16`)
    for &dim in &[4096usize, 8320] {
        let m = 19usize;
        let m_pad8 = (m + 7) & !7;
        let raw = gen_f32(m * dim, 7001 + dim as u64, 0.0, 0.0234375);
        let bf_in: Vec<half::bf16> = raw.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let u16_in: Vec<u16> = bf_in.iter().map(|b| b.to_bits()).collect();
        let (ref_fp4, ref_sf, ref_outer) = cpu_quant_bf16_rows_to_nvfp4(&bf_in, m, dim);

        let fp4_bytes = m_pad8 * (dim / 2);
        let sf_bytes = m_pad8 * (dim / 16);
        let ds_bytes = sf_bytes + m_pad8 * 4;
        let d_in = DeviceBuffer::alloc(&ctx, u16_in.len() * 2)?;
        let d_fp4 = DeviceBuffer::alloc(&ctx, fp4_bytes)?;
        let d_ds = DeviceBuffer::alloc(&ctx, ds_bytes)?;
        d_in.write(0, bytemuck::cast_slice(&u16_in))?;
        d_fp4.write(0, &vec![0xA5u8; fp4_bytes])?;
        d_ds.write(0, &vec![0xA5u8; ds_bytes])?;

        let q_threads = if dim >= 4096 || (dim / 64) > 128 { 256u32 } else { 128u32 };
        let mut args = GlimmerElemArgs {
            tokens: 0,
            embed_w: 0,
            h: 0,
            sub_in: d_in.ptr(),
            post_norm_w: 0,
            pre_norm_w: 0,
            taps_bf16: 0,
            out_bf16: 0,
            out_q8: d_fp4.ptr(),
            out_ds: d_ds.ptr(),
            m: m as i32,
            dim: dim as i32,
            tap_or_flags: 0,
            n_taps: 0,
            post_eps: 0.0,
            pre_eps: 0.0,
        };
        unsafe {
            kernels.launch(
                "gl_quant_bf16_to_nvfp4_sm120",
                &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &stream),
                &mut args,
            )?;
        }
        stream.synchronize()?;

        let mut got_fp4 = vec![0u8; fp4_bytes];
        let mut got_ds = vec![0u8; ds_bytes];
        d_fp4.read(0, &mut got_fp4)?;
        d_ds.read(0, &mut got_ds)?;
        assert_eq!(got_fp4, ref_fp4, "gl_quant_bf16_to_nvfp4_sm120 dim={dim} fp4 mismatch");
        assert_eq!(&got_ds[..sf_bytes], &ref_sf[..], "gl_quant_bf16_to_nvfp4_sm120 dim={dim} sf mismatch");
        let got_outer: &[f32] = bytemuck::cast_slice(&got_ds[sf_bytes..]);
        assert_eq!(got_outer, &ref_outer[..], "gl_quant_bf16_to_nvfp4_sm120 dim={dim} outer mismatch");
    }

    {
        let dim = 6656usize;
        let m = 19usize;
        let m_pad8 = (m + 7) & !7;
        let vocab_t = 32usize;
        let pre_eps = 1e-5f32;
        let emb_f = gen_f32(vocab_t * dim, 8101, 0.0, 0.03125);
        let emb_bf: Vec<half::bf16> = emb_f.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let emb_u16: Vec<u16> = emb_bf.iter().map(|b| b.to_bits()).collect();
        let nw = gen_f32(dim, 8102, 1.0, 0.00390625);
        let toks: Vec<i32> = (0..m).map(|i| ((i * 5 + 3) % vocab_t) as i32).collect();
        let row_off = 6usize;
        let span_m = 7usize;
        let mm_span = gen_f32(span_m * dim, 8103, 0.1, 0.0234375);

        let mut ref_h = vec![0.0f32; m * dim];
        for r in 0..m {
            let er = &emb_bf[toks[r] as usize * dim..(toks[r] as usize + 1) * dim];
            let ss_e: f64 = er.iter().map(|b| (b.to_f32() as f64).powi(2)).sum();
            let sc_e = ((ss_e / (dim as f64) + (pre_eps as f64)).sqrt().recip()) as f32;
            for c in 0..dim {
                ref_h[r * dim + c] = er[c].to_f32() * sc_e;
            }
        }
        ref_h[row_off * dim..(row_off + span_m) * dim].copy_from_slice(&mm_span);

        let mut ref_bf = vec![half::bf16::ZERO; m * dim];
        for r in 0..m {
            let hr = &ref_h[r * dim..(r + 1) * dim];
            let ss_h: f64 = hr.iter().map(|&v| (v as f64).powi(2)).sum();
            let sc_h = ((ss_h / (dim as f64) + (pre_eps as f64)).sqrt().recip()) as f32;
            for c in 0..dim {
                ref_bf[r * dim + c] = half::bf16::from_f32(hr[c] * sc_h * nw[c]);
            }
        }
        let (ref_fp4, ref_sf, ref_outer) = cpu_quant_bf16_rows_to_nvfp4(&ref_bf, m, dim);

        let fp4_bytes = m_pad8 * (dim / 2);
        let sf_bytes = m_pad8 * (dim / 16);
        let ds_bytes = sf_bytes + m_pad8 * 4;
        let d_toks = DeviceBuffer::alloc(&ctx, toks.len() * 4)?;
        let d_emb = DeviceBuffer::alloc(&ctx, emb_u16.len() * 2)?;
        let d_h = DeviceBuffer::alloc(&ctx, ref_h.len() * 4)?;
        let d_nw = DeviceBuffer::alloc(&ctx, nw.len() * 4)?;
        let d_fp4 = DeviceBuffer::alloc(&ctx, fp4_bytes)?;
        let d_ds = DeviceBuffer::alloc(&ctx, ds_bytes)?;
        d_toks.write(0, bytemuck::cast_slice(&toks))?;
        d_emb.write(0, bytemuck::cast_slice(&emb_u16))?;
        d_nw.write(0, bytemuck::cast_slice(&nw))?;
        d_fp4.write(0, &vec![0xA5u8; fp4_bytes])?;
        d_ds.write(0, &vec![0xA5u8; ds_bytes])?;

        let mut emb_args = GlimmerElemArgs {
            tokens: d_toks.ptr(),
            embed_w: d_emb.ptr(),
            h: d_h.ptr(),
            sub_in: 0,
            post_norm_w: 0,
            pre_norm_w: d_nw.ptr(),
            taps_bf16: 0,
            out_bf16: 0,
            out_q8: d_fp4.ptr(),
            out_ds: d_ds.ptr(),
            m: m as i32,
            dim: dim as i32,
            tap_or_flags: -1,
            n_taps: 0,
            post_eps: 1e-8,
            pre_eps,
        };
        unsafe {
            kernels.launch(
                "gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120",
                &LaunchConfig::new([m_pad8 as u32, 1, 1], [256, 1, 1], &stream),
                &mut emb_args,
            )?;
        }
        d_h.write_async(row_off * dim * 4, bytemuck::cast_slice(&mm_span), &stream)?;
        let mut mm_args = GlimmerElemArgs {
            tokens: 0,
            embed_w: 0,
            h: d_h.ptr(),
            sub_in: 0,
            post_norm_w: 0,
            pre_norm_w: d_nw.ptr(),
            taps_bf16: 0,
            out_bf16: 0,
            out_q8: d_fp4.ptr(),
            out_ds: d_ds.ptr(),
            m: m as i32,
            dim: dim as i32,
            tap_or_flags: row_off as i32,
            n_taps: span_m as i32,
            post_eps: 1e-8,
            pre_eps,
        };
        unsafe {
            kernels.launch(
                "gl_prenorm_from_h_nvfp4_sm120",
                &LaunchConfig::new([span_m as u32, 1, 1], [256, 1, 1], &stream),
                &mut mm_args,
            )?;
        }
        stream.synchronize()?;

        let mut got_h = vec![0.0f32; m * dim];
        let mut got_fp4 = vec![0u8; fp4_bytes];
        let mut got_ds = vec![0u8; ds_bytes];
        d_h.read(0, bytemuck::cast_slice_mut(&mut got_h))?;
        d_fp4.read(0, &mut got_fp4)?;
        d_ds.read(0, &mut got_ds)?;
        let max_h_diff = got_h.iter().zip(&ref_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_h_diff < 1e-5, "embed+mm_prenorm h max_diff={max_h_diff}");
        assert_eq!(got_fp4, ref_fp4, "embed+mm_prenorm fp4 byte mismatch");
        assert_eq!(&got_ds[..sf_bytes], &ref_sf[..], "embed+mm_prenorm sf byte mismatch");
        let got_outer: &[f32] = bytemuck::cast_slice(&got_ds[sf_bytes..]);
        let max_o_diff = got_outer.iter().zip(&ref_outer).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o_diff < 1e-5, "embed+mm_prenorm outer max_diff={max_o_diff}");
    }

    {
        let dim = 6656usize;
        let m = 19usize;
        let m_pad8 = (m + 7) & !7;
        let n_taps = 5usize;
        let tap_slot = 2usize; // deliberately bit-1 set (`2 & 2 != 0`) to pin flag separation!
        let post_eps = 1e-8f32;
        let pre_eps = 1e-5f32;
        let y_raw = gen_f32(m * dim, 9101, 0.0, 0.0234375);
        let y_bf: Vec<half::bf16> = y_raw.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let y_u16: Vec<u16> = y_bf.iter().map(|b| b.to_bits()).collect();
        let h_init = gen_f32(m * dim, 9102, 0.0, 0.03125);
        let pw = gen_f32(dim, 9103, 0.5, 0.00390625);
        let nw = gen_f32(dim, 9104, 1.0, 0.00390625);

        let mut ref_h = h_init.clone();
        let mut ref_tap_u16 = vec![0xBEEFu16; m * n_taps * dim];
        let mut ref_bf = vec![half::bf16::ZERO; m * dim];
        for r in 0..m {
            let yr = &y_bf[r * dim..(r + 1) * dim];
            let hr = &mut ref_h[r * dim..(r + 1) * dim];
            let ss_y: f64 = yr.iter().map(|b| (b.to_f32() as f64).powi(2)).sum();
            let sc_y = ((ss_y / (dim as f64) + (post_eps as f64)).sqrt().recip()) as f32;
            let mut ss_h = 0.0f64;
            for c in 0..dim {
                hr[c] = (yr[c].to_f32() * sc_y).mul_add(pw[c], hr[c]);
                ref_tap_u16[(r * n_taps + tap_slot) * dim + c] = half::bf16::from_f32(hr[c]).to_bits();
                ss_h += (hr[c] as f64).powi(2);
            }
            let sc_h = ((ss_h / (dim as f64) + (pre_eps as f64)).sqrt().recip()) as f32;
            for c in 0..dim {
                ref_bf[r * dim + c] = half::bf16::from_f32(hr[c] * sc_h * nw[c]);
            }
        }
        let ref_out_u16: Vec<u16> = ref_bf.iter().map(|b| b.to_bits()).collect();
        let _ = &ref_out_u16;

        let fp4_bytes = m_pad8 * (dim / 2);
        let sf_bytes = m_pad8 * (dim / 16);
        let ds_bytes = sf_bytes + m_pad8 * 4;
        let d_y = DeviceBuffer::alloc(&ctx, y_u16.len() * 2)?;
        let d_h = DeviceBuffer::alloc(&ctx, h_init.len() * 4)?;
        let d_pw = DeviceBuffer::alloc(&ctx, pw.len() * 4)?;
        let d_nw = DeviceBuffer::alloc(&ctx, nw.len() * 4)?;
        let d_taps = DeviceBuffer::alloc(&ctx, ref_tap_u16.len() * 2)?;
        let d_out_bf = DeviceBuffer::alloc(&ctx, ref_out_u16.len() * 2)?;
        let d_fp4 = DeviceBuffer::alloc(&ctx, fp4_bytes)?;
        let d_ds = DeviceBuffer::alloc(&ctx, ds_bytes)?;
        d_y.write(0, bytemuck::cast_slice(&y_u16))?;
        d_h.write(0, bytemuck::cast_slice(&h_init))?;
        d_pw.write(0, bytemuck::cast_slice(&pw))?;
        d_nw.write(0, bytemuck::cast_slice(&nw))?;
        d_taps.write(0, bytemuck::cast_slice(&vec![0xBEEFu16; ref_tap_u16.len()]))?;
        d_fp4.write(0, &vec![0xA5u8; fp4_bytes])?;
        d_ds.write(0, &vec![0xA5u8; ds_bytes])?;

        let mut tap_args = GlimmerElemArgs {
            tokens: 0,
            embed_w: 0,
            h: d_h.ptr(),
            sub_in: d_y.ptr(),
            post_norm_w: d_pw.ptr(),
            pre_norm_w: d_nw.ptr(),
            taps_bf16: d_taps.ptr(),
            out_bf16: d_out_bf.ptr(),
            out_q8: d_fp4.ptr(),
            out_ds: d_ds.ptr(),
            m: m as i32,
            dim: dim as i32,
            tap_or_flags: (tap_slot as i32 & 0xFFFF) | (1 << 16),
            n_taps: n_taps as i32,
            post_eps,
            pre_eps,
        };
        unsafe {
            kernels.launch(
                "gl_postnorm_res_tap_prenorm_nvfp4_sm120",
                &LaunchConfig::new([m_pad8 as u32, 1, 1], [256, 1, 1], &stream),
                &mut tap_args,
            )?;
        }
        stream.synchronize()?;

        let mut got_h = vec![0.0f32; m * dim];
        let mut got_taps = vec![0u16; ref_tap_u16.len()];
        let mut got_out_bf = vec![0u16; ref_out_u16.len()];
        let mut got_fp4 = vec![0u8; fp4_bytes];
        let mut got_ds = vec![0u8; ds_bytes];
        d_h.read(0, bytemuck::cast_slice_mut(&mut got_h))?;
        d_taps.read(0, bytemuck::cast_slice_mut(&mut got_taps))?;
        d_out_bf.read(0, bytemuck::cast_slice_mut(&mut got_out_bf))?;
        d_fp4.read(0, &mut got_fp4)?;
        d_ds.read(0, &mut got_ds)?;

        // Also run `gl_postnorm_res_tap_prenorm_q8` on GPU with `FP32` `y` rounded to `BF16`
        // to verify `taps_bf16`, `out_bf16`, and `h` match `gl_postnorm_res_tap_prenorm_q8` bit-for-bit!
        let y_f32_from_bf: Vec<f32> = y_bf.iter().map(|b| b.to_f32()).collect();
        let d_y_f32 = DeviceBuffer::alloc(&ctx, y_f32_from_bf.len() * 4)?;
        let d_h_q8 = DeviceBuffer::alloc(&ctx, h_init.len() * 4)?;
        let d_taps_q8 = DeviceBuffer::alloc(&ctx, ref_tap_u16.len() * 2)?;
        let d_out_bf_q8 = DeviceBuffer::alloc(&ctx, ref_out_u16.len() * 2)?;
        d_y_f32.write(0, bytemuck::cast_slice(&y_f32_from_bf))?;
        d_h_q8.write(0, bytemuck::cast_slice(&h_init))?;
        d_taps_q8.write(0, bytemuck::cast_slice(&vec![0xBEEFu16; ref_tap_u16.len()]))?;
        let mut q8_ref_args = GlimmerElemArgs {
            tokens: 0,
            embed_w: 0,
            h: d_h_q8.ptr(),
            sub_in: d_y_f32.ptr(),
            post_norm_w: d_pw.ptr(),
            pre_norm_w: d_nw.ptr(),
            taps_bf16: d_taps_q8.ptr(),
            out_bf16: d_out_bf_q8.ptr(),
            out_q8: 0,
            out_ds: 0,
            m: m as i32,
            dim: dim as i32,
            tap_or_flags: tap_slot as i32,
            n_taps: n_taps as i32,
            post_eps,
            pre_eps,
        };
        unsafe {
            kernels.launch(
                "gl_postnorm_res_tap_prenorm_q8",
                &LaunchConfig::new([m as u32, 1, 1], [512, 1, 1], &stream),
                &mut q8_ref_args,
            )?;
        }
        stream.synchronize()?;
        let mut q8_taps = vec![0u16; ref_tap_u16.len()];
        let mut q8_out_bf = vec![0u16; ref_out_u16.len()];
        d_taps_q8.read(0, bytemuck::cast_slice_mut(&mut q8_taps))?;
        d_out_bf_q8.read(0, bytemuck::cast_slice_mut(&mut q8_out_bf))?;

        let max_h_diff = got_h.iter().zip(&ref_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_h_diff < 1e-5, "gl_postnorm_res_tap_prenorm_nvfp4_sm120 h max_diff={max_h_diff}");
        // Untouched tap slots (`s != tap_slot`) stay `0xBEEF`; active `tap_slot == 2` matches `bf16(got_h)` bit-for-bit
        // and agrees with 512-thread `gl_postnorm_res_tap_prenorm_q8` within `<= 1` BF16 ULP!
        for r in 0..m {
            for s in 0..n_taps {
                for c in 0..dim {
                    let idx = (r * n_taps + s) * dim + c;
                    if s != tap_slot {
                        assert_eq!(got_taps[idx], 0xBEEF, "untouched tap slot {s} overwritten at r={r} c={c}");
                    } else {
                        assert_eq!(
                            got_taps[idx],
                            half::bf16::from_f32(got_h[r * dim + c]).to_bits(),
                            "tap_slot=2 bf16 mismatch vs got_h at r={r} c={c}"
                        );
                        let ulp = (got_taps[idx] as i32 - q8_taps[idx] as i32).abs();
                        assert!(ulp <= 1, "tap_slot=2 >1 BF16 ULP vs q8 ref at r={r} c={c}: {ulp}");
                    }
                }
            }
        }
        for (i, (&u_got, &u_q8)) in got_out_bf.iter().zip(&q8_out_bf).enumerate() {
            let ulp = (u_got as i32 - u_q8 as i32).abs();
            assert!(ulp <= 1, "out_bf16 >1 BF16 ULP vs q8 ref at i={i}: {ulp}");
        }
        let got_bf_typed: Vec<half::bf16> = got_out_bf.iter().map(|&u| half::bf16::from_bits(u)).collect();
        let (exp_fp4, exp_sf, exp_outer) = cpu_quant_bf16_rows_to_nvfp4(&got_bf_typed, m, dim);
        assert_eq!(got_fp4, exp_fp4, "gl_postnorm_res_tap_prenorm_nvfp4_sm120 fp4 mismatch");
        assert_eq!(&got_ds[..sf_bytes], &exp_sf[..], "gl_postnorm_res_tap_prenorm_nvfp4_sm120 sf mismatch");
        let got_outer: &[f32] = bytemuck::cast_slice(&got_ds[sf_bytes..]);
        let max_o_diff = got_outer.iter().zip(&exp_outer).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o_diff < 1e-5, "gl_postnorm_res_tap_prenorm_nvfp4_sm120 outer max_diff={max_o_diff}");
    }

    // Part B: End-to-end repacked `NVFP4` toy Glimmer + `DFlash-2` (`m = 300 >= 128`, `chunk = 160`, `n_swa = 64`):
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let qsc_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let df_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let df_qsc_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.qsc");

    let n_embd = 256u32;
    let vocab = 64u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 8, n_embd, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    {
        // Scale `output.scale` (`0.05`) and target `output_norm.weight` (`* 3.0`) so target output logits
        // span `O(1)` (`[-2, +2]`) while `DFlash-2` (which has its own `output_norm`) keeps multi-branch entropy!
        let (out_sc_off, out_norm_off, out_norm_len) = {
            let g_tmp = Gguf::open(&gguf_p)?;
            let sc_off = g_tmp.tensor_file_location("output.scale")?.1 as usize;
            let (_, n_off, n_len) = g_tmp.tensor_file_location("output_norm.weight")?;
            (sc_off, n_off as usize, n_len as usize)
        };
        let mut raw_gguf = std::fs::read(&gguf_p)?;
        raw_gguf[out_sc_off..out_sc_off + 4].copy_from_slice(&0.05f32.to_le_bytes());
        for ch in raw_gguf[out_norm_off..out_norm_off + out_norm_len].chunks_exact_mut(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * 3.0;
            ch.copy_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&gguf_p, &raw_gguf)?;
    }
    write_glimmer_dflash2_gguf(&df_p, 5, n_embd, 512, 32, 8, 128, n_swa, vocab, &[1, 3, 5, 7, 8], Canonical::Nvfp4)?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    };

    // 1. Text `eval_logits` (`m = 300`, `chunk = 160` -> chunks of `160` and `140`, both `>= 128`) & `DFlash-2` tap/tree agreement:
    let prompt_300: Vec<u32> = (0..300u32).map(|i| (i * 19 + 7) % (vocab - 1)).collect();
    let mut eng_w4a4 = GlimmerCuda::open_default(&g, &sc, 512, 160, false, Some((&dg, &dsc)), 15, Some(0))?;
    let (logits_w4a4, _) = eng_w4a4.eval_logits(&prompt_300)?;

    let logits_mxfp8 = {
        unsafe { std::env::set_var("LUNATIC_NO_W4A4_ATTN_PREFILL", "1") };
        let _g_now4 = EnvVarGuard("LUNATIC_NO_W4A4_ATTN_PREFILL");
        eng_w4a4.reset()?;
        let (l, _) = eng_w4a4.eval_logits(&prompt_300)?;
        l
    };

    if sm == Sm::Sm121a {
        assert_ne!(
            logits_w4a4, logits_mxfp8,
            "W4A4 + BF16 prefill must activate on Sm121a for m >= 128 when LUNATIC_NO_W4A4_ATTN_PREFILL is unset"
        );
    }
    let cos_txt = cosine(&logits_w4a4, &logits_mxfp8);
    let diff_txt = max_abs(&logits_w4a4, &logits_mxfp8);
    eprintln!(
        "  [glimmer_w4a4_bf16_prefill text m=300 chunk=160] cos={cos_txt:.7} max_abs={diff_txt:.6} top1_eq={}",
        argmax(&logits_w4a4) == argmax(&logits_mxfp8)
    );
    assert!(
        cos_txt > 0.999,
        "text m=300 W4A4+BF16 prefill vs MXFP8 cosine={cos_txt} <= 0.999"
    );
    assert!(
        argmax(&logits_w4a4) == argmax(&logits_mxfp8) || diff_txt < 2e-2,
        "text m=300 W4A4+BF16 prefill top-1 mismatch and max_abs={diff_txt} >= 2e-2"
    );

    // Verify `DFlash-2` taps written by `gl_postnorm_res_tap_prenorm_nvfp4_sm120` drive valid tree drafting
    // (`LUNATIC_SUFFIX=0` so every acceptance comes strictly from the `DFlash-2` tree!)
    // and match plain `M = 1` greedy continuation after the `300`-token `W4A4 + BF16` prefill:
    let (spec_ids, spec_st, plain_ids) = {
        unsafe {
            std::env::set_var("LUNATIC_SUFFIX", "0");
            std::env::set_var("LUNATIC_DF2_HEAD_W4A4", "1");
        }
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        let _g_h4 = EnvVarGuard("LUNATIC_DF2_HEAD_W4A4");
        eng_w4a4.reset()?;
        let (s_ids, s_st) =
            eng_w4a4.chat_stream_with_prediction(&prompt_300, 32, None, None, &[], &mut |_| true)?;
        let mut p_eng = GlimmerCuda::open_default(&g, &sc, 512, 160, false, None, 0, Some(0))?;
        let (p_ids, _) = p_eng.generate_stream(&prompt_300, 32, None, &mut |_| true)?;
        (s_ids, s_st, p_ids)
    };
    let mut plain_eng = GlimmerCuda::open_default(&g, &sc, 512, 160, false, None, 0, Some(0))?;
    eprintln!(
        "  [glimmer_w4a4_bf16_prefill DFlash-2 tree] rounds={} drafted={} accepted={}",
        spec_st.rounds, spec_st.drafted, spec_st.accepted
    );
    assert_eq!(
        spec_ids, plain_ids,
        "DFlash-2 tree generation after 300-token W4A4+BF16 prefill diverged from plain M=1"
    );
    assert!(
        spec_st.drafted > 0 && spec_st.rounds > 0 && spec_st.accepted > 0,
        "expected non-zero DFlash-2 tree draft acceptances after 300-token W4A4+BF16 prefill, got {spec_st:?}"
    );

    // 2. Multimodal `eval_logits_mm`:
    //    Case 2a: `[Text(70), Image(80), Text(150)]` (`70 % 8 == 6` unaligned inside `chunk = 160`)
    //    Case 2b: `[Text(110), Image(90), Text(100)]` (`Image(90)` straddling `chunk = 160` boundary `[110..200)`)
    let make_img = |seed: u64, ny: usize, nx: usize, amp: f32| -> model::vision::EncodedImage {
        let n_tokens = ny * nx;
        let d = n_embd as usize;
        let noise = gen_f32(n_tokens * d, seed, 0.0, 0.08);
        let dir = gen_f32(d, seed ^ 0x55AA_AA55, 0.0, amp);
        let mut raw = vec![0.0f32; n_tokens * d];
        for r in 0..n_tokens {
            let r_sc = 1.5 + ((r % 5) as f32) * 0.4;
            for c in 0..d {
                raw[r * d + c] = dir[c] * r_sc + noise[r * d + c];
            }
        }
        model::vision::EncodedImage {
            embds: raw,
            nx,
            ny,
            n_tokens,
            is_mrope: false,
            encode_ms: 0.2,
        }
    };
    let img_80 = make_img(0xCAFE_1234, 8, 10, 0.55);
    let img_90 = make_img(0xBEEF_5678, 9, 10, 0.60);

    for (case_name, t0_len, img, t1_len) in [
        ("unaligned_in_chunk0", 70usize, &img_80, 150usize),
        ("straddling_chunk160", 110usize, &img_90, 100usize),
    ] {
        let t0: Vec<u32> = (0..t0_len as u32).map(|i| (i * 13 + 3) % (vocab - 1)).collect();
        let t1: Vec<u32> = (0..t1_len as u32).map(|i| (i * 23 + 11) % (vocab - 1)).collect();
        let segs = [
            model::vision::InputSegment::Text(&t0),
            model::vision::InputSegment::Image(img),
            model::vision::InputSegment::Text(&t1),
        ];

        eng_w4a4.reset()?;
        let (mm_w4a4, hit0) = eng_w4a4.eval_logits_mm(&segs)?;
        assert_eq!(hit0, 0);

        let mm_mxfp8 = {
            unsafe { std::env::set_var("LUNATIC_NO_W4A4_ATTN_PREFILL", "1") };
            let _g_now4 = EnvVarGuard("LUNATIC_NO_W4A4_ATTN_PREFILL");
            eng_w4a4.reset()?;
            let (l, _) = eng_w4a4.eval_logits_mm(&segs)?;
            l
        };

        // Text-only `<|patch|>` (`vocab - 1`) baseline without image injection:
        let mut flat_no_img = t0.clone();
        flat_no_img.resize(t0.len() + img.n_tokens, vocab - 1);
        flat_no_img.extend_from_slice(&t1);
        eng_w4a4.reset()?;
        let (no_img_logits, _) = eng_w4a4.eval_logits(&flat_no_img)?;

        let cos_mm = cosine(&mm_w4a4, &mm_mxfp8);
        let diff_mm = max_abs(&mm_w4a4, &mm_mxfp8);
        let diff_vs_forgotten = max_abs(&mm_w4a4, &no_img_logits);
        eprintln!(
            "  [glimmer_w4a4_bf16_prefill mm {case_name}] cos={cos_mm:.7} max_abs={diff_mm:.6} forgotten_img_delta={diff_vs_forgotten:.6}"
        );
        assert!(
            cos_mm > 0.999,
            "mm {case_name} W4A4+BF16 vs MXFP8 cosine={cos_mm} <= 0.999"
        );
        assert!(
            diff_vs_forgotten > 5e-2,
            "mm {case_name} W4A4+BF16 must reflect injected image embeddings (delta={diff_vs_forgotten} <= 5e-2)"
        );

        // Multimodal `chat_stream_mm` with `DFlash-2` tree after `W4A4 + BF16` prefill matches `--no-draft`:
        eng_w4a4.reset()?;
        let (mm_spec_ids, mm_st) = eng_w4a4.chat_stream_mm(&segs, 24, None, &mut |_| true)?;
        plain_eng.reset()?;
        let (mm_plain_ids, _) = plain_eng.chat_stream_mm(&segs, 24, None, &mut |_| true)?;
        assert_eq!(
            mm_spec_ids, mm_plain_ids,
            "mm {case_name} chat_stream_mm DFlash-2 diverged from plain M=1"
        );
        assert!(mm_st.drafted > 0 && mm_st.rounds > 0);
    }

    Ok(())
}

#[test]
fn glimmer_mxfp8_fa3_swa_wrap_and_long_global_parity() -> Result<()> {
    use cuda::params::{GlimmerAttnArgs, GlimmerDf2Args};
    use cuda::runtime::{DeviceBuffer, LaunchConfig};

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_mxfp8_fa3_swa_wrap_and_long_global_parity: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping glimmer_mxfp8_fa3_swa_wrap_and_long_global_parity: requires sm_120+");
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    };
    let gen_f32 = |n: usize, seed: u64, step: f32| -> Vec<f32> {
        let mut s = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let k = ((s & 0xFF) as i32) - 128;
            out.push((k as f32) * step);
        }
        out
    };

    // Part A: Direct 1-layer kernel comparison (`gl_pack_kv_mxfp8_from_fp16_sm120` + `gl_attn_prefill_mxfp8_sm120`
    // vs `gl_attn_prefill_tc`) across unaligned `pos0 = 37`, SWA wrap (`n_swa = 64`, `kv_len = 256`), Global (`n_swa = 0`),
    // and both `BF16` I/O (`GL_ATTN_FLAG_BF16_IO`) and `FP32` I/O:
    for &(is_swa, pos0, m, bf16_io) in &[
        (false, 0usize, 140usize, true),
        (false, 37usize, 133usize, false),
        (true, 94usize, 131usize, true),
    ] {
        let nh = 32usize;
        let nkv = 2usize;
        let hd = 128usize;
        let n_swa = if is_swa { 64i32 } else { 0 };
        let kv_len = if is_swa { 256usize } else { 320usize };
        let total_pos = pos0 + m;

        let q_f32 = gen_f32(m * nh * hd, 8100 + pos0 as u64, 0.0078125);
        let g_f32 = gen_f32(m * nh * hd, 8200 + m as u64, 0.015625);
        let k_f32 = gen_f32(total_pos * nkv * hd, 8300 + (is_swa as u64), 0.0078125);
        let v_f32 = gen_f32(total_pos * nkv * hd, 8400 + (bf16_io as u64), 0.001953125);

        let slot_stride_u32 = 2 * nkv * 64;
        // Fill FP16 KV with sentinel noise outside live slots so any out-of-range / stale SWA ring read fails loudly!
        let mut fp16_kv_u32 = vec![0x6400_6400u32; kv_len * slot_stride_u32];
        for kp in 0..total_pos {
            let slot = if is_swa { kp % kv_len } else { kp };
            for kh in 0..nkv {
                let k_dst = slot * slot_stride_u32 + kh * 64;
                let v_dst = slot * slot_stride_u32 + (nkv + kh) * 64;
                for d2 in 0..64 {
                    let k0 = half::f16::from_f32(k_f32[((kp * nkv + kh) * hd) + 2 * d2]).to_bits() as u32;
                    let k1 = half::f16::from_f32(k_f32[((kp * nkv + kh) * hd) + 2 * d2 + 1]).to_bits() as u32;
                    let v0 = half::f16::from_f32(v_f32[((kp * nkv + kh) * hd) + 2 * d2]).to_bits() as u32;
                    let v1 = half::f16::from_f32(v_f32[((kp * nkv + kh) * hd) + 2 * d2 + 1]).to_bits() as u32;
                    fp16_kv_u32[k_dst + d2] = k0 | (k1 << 16);
                    fp16_kv_u32[v_dst + d2] = v0 | (v1 << 16);
                }
            }
        }

        let d_fp16_kv = DeviceBuffer::alloc(&ctx, fp16_kv_u32.len() * 4)?;
        d_fp16_kv.write(0, bytemuck::cast_slice(&fp16_kv_u32))?;

        let n_blk32 = kv_len / 32;
        let shadow_bytes = n_blk32 * nkv * 8448;
        let d_mxfp8_kv = DeviceBuffer::alloc(&ctx, shadow_bytes)?;
        d_mxfp8_kv.write(0, &vec![0xFFu8; shadow_bytes])?;

        let pack_start = if is_swa {
            pos0.saturating_sub(n_swa as usize) & !31
        } else {
            0
        };
        let blk32_start = pack_start / 32;
        let num_blks32 = total_pos.div_ceil(32) - blk32_start;
        let mut pack_args = GlimmerDf2Args {
            p0: d_fp16_kv.ptr(),
            p1: d_mxfp8_kv.ptr(),
            i0: 0,
            i1: kv_len as i32,
            i2: nkv as i32,
            i3: i32::from(is_swa),
            i4: blk32_start as i32,
            i5: total_pos as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "gl_pack_kv_mxfp8_from_fp16_sm120",
                &LaunchConfig::new([num_blks32 as u32, nkv as u32, 1], [128, 1, 1], &stream),
                &mut pack_args,
            )?;
        }

        let (d_q, d_gate) = if bf16_io {
            let qb: Vec<u16> = q_f32.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();
            let gb: Vec<u16> = g_f32.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();
            let dq = DeviceBuffer::alloc(&ctx, qb.len() * 2)?;
            let dg = DeviceBuffer::alloc(&ctx, gb.len() * 2)?;
            dq.write(0, bytemuck::cast_slice(&qb))?;
            dg.write(0, bytemuck::cast_slice(&gb))?;
            (dq, dg)
        } else {
            let dq = DeviceBuffer::alloc(&ctx, q_f32.len() * 4)?;
            let dg = DeviceBuffer::alloc(&ctx, g_f32.len() * 4)?;
            dq.write(0, bytemuck::cast_slice(&q_f32))?;
            dg.write(0, bytemuck::cast_slice(&g_f32))?;
            (dq, dg)
        };
        let d_frame = DeviceBuffer::alloc(&ctx, 16)?;
        d_frame.write(0, bytemuck::cast_slice(&[pos0 as u32, m as u32, 0u32, 0u32]))?;
        let out_elems = m * nh * hd;
        let d_out_ref = DeviceBuffer::alloc(&ctx, out_elems * 2)?;
        let d_out_got = DeviceBuffer::alloc(&ctx, out_elems * 2)?;
        let q8_blocks = out_elems / 16;
        let d_q8_ref = DeviceBuffer::alloc(&ctx, out_elems)?;
        let d_ds_ref = DeviceBuffer::alloc(&ctx, q8_blocks * 8)?;
        let d_q8_got = DeviceBuffer::alloc(&ctx, out_elems)?;
        let d_ds_got = DeviceBuffer::alloc(&ctx, q8_blocks * 8)?;

        let flags = if bf16_io { 0x10_0000 } else { 0 };
        let gx = (m as u32).div_ceil(8);
        let mut aa_ref = GlimmerAttnArgs {
            q_out: d_q.ptr(),
            qkvg_or_q: 0,
            k_in: 0,
            v_in: 0,
            gate_in: d_gate.ptr(),
            qk_norms: 0,
            kv_cache: d_fp16_kv.ptr(),
            part_o: 0,
            part_ml: 0,
            out_bf16: d_out_ref.ptr(),
            out_q8: if bf16_io { 0 } else { d_q8_ref.ptr() },
            out_ds: if bf16_io { 0 } else { d_ds_ref.ptr() },
            frame: d_frame.ptr(),
            m: m as i32,
            layer_slot: 0,
            kv_len: kv_len as i32,
            n_head: nh as i32,
            n_kv: nkv as i32,
            n_swa,
            split_k_and_flags: flags,
            gate_row_stride: (nh * hd) as i32,
            eps: 1e-5,
            rope_base: 500_000.0,
            kq_scale: (hd as f32).powf(-0.5),
            _pad: 0,
        };
        let mut aa_got = aa_ref;
        aa_got.kv_cache = d_mxfp8_kv.ptr();
        aa_got.out_bf16 = d_out_got.ptr();
        aa_got.out_q8 = if bf16_io { 0 } else { d_q8_got.ptr() };
        aa_got.out_ds = if bf16_io { 0 } else { d_ds_got.ptr() };

        unsafe {
            kernels.launch(
                "gl_attn_prefill_tc",
                &LaunchConfig::new([gx, nkv as u32, 1], [256, 1, 1], &stream),
                &mut aa_ref,
            )?;
            kernels.launch(
                "gl_attn_prefill_mxfp8_sm120",
                &LaunchConfig::new([gx, nkv as u32, 1], [256, 1, 1], &stream),
                &mut aa_got,
            )?;
        }
        stream.synchronize()?;

        let mut ref_u16 = vec![0u16; out_elems];
        let mut got_u16 = vec![0u16; out_elems];
        d_out_ref.read(0, bytemuck::cast_slice_mut(&mut ref_u16))?;
        d_out_got.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
        let ref_f: Vec<f32> = ref_u16.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
        let got_f: Vec<f32> = got_u16.iter().map(|&u| half::bf16::from_bits(u).to_f32()).collect();
        let cos = cosine(&got_f, &ref_f);
        let diff = max_abs(&got_f, &ref_f);
        eprintln!(
            "  [gl_attn_prefill_mxfp8_sm120 1L swa={is_swa} pos0={pos0} m={m} bf16_io={bf16_io}] cos={cos:.7} max_abs={diff:.6}"
        );
        assert!(cos > 0.9988, "1L MXFP8 FA3 cosine={cos} <= 0.9988");
        assert!(diff < 2.0e-2, "1L MXFP8 FA3 max_abs={diff} >= 2.0e-2");
    }

    // Part B: 300-token & 384-token multi-chunk prefill (`chunk = 128`, `n_swa = 64` so SWA wraps multiple times
    // and Global spans 300..384 keys) + `chunk = 160` (`160 + 140`, both chunks >= 128):
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let qsc_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let n_embd = 256u32;
    let vocab = 64u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 8, n_embd, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    {
        let (out_sc_off, out_norm_off, out_norm_len) = {
            let g_tmp = Gguf::open(&gguf_p)?;
            let sc_off = g_tmp.tensor_file_location("output.scale")?.1 as usize;
            let (_, n_off, n_len) = g_tmp.tensor_file_location("output_norm.weight")?;
            (sc_off, n_off as usize, n_len as usize)
        };
        let mut raw_gguf = std::fs::read(&gguf_p)?;
        raw_gguf[out_sc_off..out_sc_off + 4].copy_from_slice(&0.05f32.to_le_bytes());
        for ch in raw_gguf[out_norm_off..out_norm_off + out_norm_len].chunks_exact_mut(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * 3.0;
            ch.copy_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&gguf_p, &raw_gguf)?;
    }
    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;

    for &(chunk_sz, prompt_len) in &[(128usize, 300usize), (128usize, 384usize), (160usize, 300usize)] {
        let prompt: Vec<u32> = (0..prompt_len as u32).map(|i| (i * 19 + 7) % (vocab - 1)).collect();
        let mut eng = GlimmerCuda::open_default(&g, &sc, 512, chunk_sz, true, None, 0, Some(0))?;
        let (logits_fa3, _) = eng.eval_logits(&prompt)?;
        let logits_fa2 = {
            unsafe { std::env::set_var("LUNATIC_NO_MXFP8_FA3", "1") };
            let _guard = EnvVarGuard("LUNATIC_NO_MXFP8_FA3");
            eng.reset()?;
            let (l, _) = eng.eval_logits(&prompt)?;
            l
        };
        if sm == Sm::Sm121a {
            assert_ne!(
                logits_fa3, logits_fa2,
                "MXFP8 FA3 must activate on Sm121a for m >= 128 (chunk={chunk_sz} len={prompt_len})"
            );
        }
        let cos = cosine(&logits_fa3, &logits_fa2);
        let diff = max_abs(&logits_fa3, &logits_fa2);
        eprintln!(
            "  [glimmer_mxfp8_fa3 chunk={chunk_sz} len={prompt_len}] cos={cos:.7} max_abs={diff:.6} top1_eq={}",
            argmax(&logits_fa3) == argmax(&logits_fa2)
        );
        assert!(cos > 0.9995, "chunk={chunk_sz} len={prompt_len} cosine={cos} <= 0.9995");
        assert!(diff < 2.5e-2, "chunk={chunk_sz} len={prompt_len} max_abs={diff} >= 2.5e-2");
        assert_eq!(
            argmax(&logits_fa3),
            argmax(&logits_fa2),
            "chunk={chunk_sz} len={prompt_len} greedy argmax mismatch"
        );
    }

    Ok(())
}

#[test]
fn glimmer_mxfp8_fa3_unaligned_decode_gap_and_prefix_restore_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_mxfp8_fa3_unaligned_decode_gap_and_prefix_restore_parity: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping glimmer_mxfp8_fa3_unaligned_decode_gap_and_prefix_restore_parity: requires sm_120+");
        return Ok(());
    }

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let qsc_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let vocab = 64u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 8, 256, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    {
        let (out_sc_off, out_norm_off, out_norm_len) = {
            let g_tmp = Gguf::open(&gguf_p)?;
            let sc_off = g_tmp.tensor_file_location("output.scale")?.1 as usize;
            let (_, n_off, n_len) = g_tmp.tensor_file_location("output_norm.weight")?;
            (sc_off, n_off as usize, n_len as usize)
        };
        let mut raw_gguf = std::fs::read(&gguf_p)?;
        raw_gguf[out_sc_off..out_sc_off + 4].copy_from_slice(&0.05f32.to_le_bytes());
        for ch in raw_gguf[out_norm_off..out_norm_off + out_norm_len].chunks_exact_mut(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * 3.0;
            ch.copy_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&gguf_p, &raw_gguf)?;
    }
    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;

    let mut eng = GlimmerCuda::open_default(&g, &sc, 512, 256, true, None, 0, Some(0))?;
    let cold_fp16_oracle = |ids: &[u32]| -> Result<Vec<f32>> {
        unsafe { std::env::set_var("LUNATIC_NO_MXFP8_FA3", "1") };
        let _guard = EnvVarGuard("LUNATIC_NO_MXFP8_FA3");
        let mut ref_eng = GlimmerCuda::open_default(&g, &sc, 512, 256, true, None, 0, Some(0))?;
        let (l, _) = ref_eng.eval_logits(ids)?;
        Ok(l)
    };

    // 1. Prefill 140 tokens (`Prompt A`), save `PrefixSlot`, decode 17 tokens via `step_m1` (`pos0 = 157`,
    //    `157 % 32 == 29` with 17 FP16-only decode KV rows), save `PrefixSlot`, then prefill 160 follow-up tokens `[157..317)`:
    let prompt_a: Vec<u32> = (0..140u32).map(|i| (i * 11 + 3) % (vocab - 1)).collect();
    let decode_17: Vec<u32> = (0..17u32).map(|i| (i * 7 + 19) % (vocab - 1)).collect();
    let followup_160: Vec<u32> = (0..160u32).map(|i| (i * 17 + 5) % (vocab - 1)).collect();

    let (_logits_a, hit0) = eng.eval_logits(&prompt_a)?;
    assert_eq!(hit0, 0);
    eng.save_prefix_ckpt()?;

    for (i, &tok) in decode_17.iter().enumerate() {
        let _ = eng.step_m1(tok, 140 + i)?;
    }
    eng.save_prefix_ckpt()?;

    let mut full_317 = prompt_a.clone();
    full_317.extend_from_slice(&decode_17);
    full_317.extend_from_slice(&followup_160);
    let (logits_317_got, hit_157) = eng.eval_logits(&full_317)?;
    assert_eq!(hit_157, 157, "expected PrefixSlot hit at pos0=157 after 17 step_m1 tokens");
    let logits_317_same_seq_fa2 = {
        unsafe { std::env::set_var("LUNATIC_NO_MXFP8_FA3", "1") };
        let _guard = EnvVarGuard("LUNATIC_NO_MXFP8_FA3");
        let mut seq_eng = GlimmerCuda::open_default(&g, &sc, 512, 256, true, None, 0, Some(0))?;
        let _ = seq_eng.eval_logits(&prompt_a)?;
        seq_eng.save_prefix_ckpt()?;
        for (i, &tok) in decode_17.iter().enumerate() {
            let _ = seq_eng.step_m1(tok, 140 + i)?;
        }
        seq_eng.save_prefix_ckpt()?;
        let (l, h) = seq_eng.eval_logits(&full_317)?;
        assert_eq!(h, 157);
        l
    };
    if sm == Sm::Sm121a {
        assert_ne!(
            logits_317_got, logits_317_same_seq_fa2,
            "MXFP8 FA3 must activate on Sm121a for Turn-2 m=160 >= 128"
        );
    }
    let logits_317_ref = cold_fp16_oracle(&full_317)?;
    let cos_317 = cosine(&logits_317_got, &logits_317_ref);
    let diff_317 = max_abs(&logits_317_got, &logits_317_ref);
    eprintln!("  [decode_gap pos0=157->317] cos={cos_317:.7} max_abs={diff_317:.6}");
    assert!(cos_317 > 0.9995, "decode-gap 157->317 cosine={cos_317} <= 0.9995");
    assert!(diff_317 < 2.5e-2, "decode-gap 157->317 max_abs={diff_317} >= 2.5e-2");

    // 2. Run an ephemeral multi-question `eval_logits_batch` on a DIFFERENT prompt `Prompt B` (`200` tokens total,
    //    stashing Prompt A's Global KV, overwriting `pos = 0..200` in both FP16 & MXFP8 shadow, then popping Prompt A's
    //    Global KV), followed by restoring `Prompt A` (`hit = 140`) + `160`-token Turn 2 (`[140..300)`):
    let prompt_b_pfx: Vec<u32> = (0..160u32).map(|i| (i * 29 + 41) % (vocab - 1)).collect();
    let suf_b0: Vec<u32> = (0..40u32).map(|i| (i * 5 + 1) % (vocab - 1)).collect();
    let suf_b1: Vec<u32> = (0..40u32).map(|i| (i * 13 + 9) % (vocab - 1)).collect();
    let batch_b = eng.eval_logits_batch(&prompt_b_pfx, &[&suf_b0, &suf_b1])?;
    let mut full_b0 = prompt_b_pfx.clone();
    full_b0.extend_from_slice(&suf_b0);
    let ref_b0 = cold_fp16_oracle(&full_b0)?;
    assert!(
        cosine(&batch_b[0], &ref_b0) > 0.9995,
        "Prompt B batch[0] cosine={} <= 0.9995",
        cosine(&batch_b[0], &ref_b0)
    );

    let turn2_160: Vec<u32> = (0..160u32).map(|i| (i * 23 + 13) % (vocab - 1)).collect();
    let mut full_a_turn2 = prompt_a.clone();
    full_a_turn2.extend_from_slice(&turn2_160);
    let (logits_turn2_got, hit_140) = eng.eval_logits(&full_a_turn2)?;
    assert_eq!(hit_140, 140, "Prompt A PrefixSlot must restore at hit=140 after Prompt B batch");
    if sm == Sm::Sm121a {
        assert_eq!(
            eng.mxfp8_shadow_valid_pos(),
            (full_a_turn2.len(), full_a_turn2.len()),
            "partial PrefixSlot hit (140 < gpu_kv_tokens=317) must advance MXFP8 watermarks to 300"
        );
    }
    let logits_turn2_ref = cold_fp16_oracle(&full_a_turn2)?;
    let cos_turn2 = cosine(&logits_turn2_got, &logits_turn2_ref);
    let diff_turn2 = max_abs(&logits_turn2_got, &logits_turn2_ref);
    eprintln!("  [PrefixSlot restore Prompt A 140->300 after Prompt B] cos={cos_turn2:.7} max_abs={diff_turn2:.6}");
    assert!(cos_turn2 > 0.9995, "Prompt A restore 140->300 cosine={cos_turn2} <= 0.9995");
    assert!(diff_turn2 < 2.5e-2, "Prompt A restore 140->300 max_abs={diff_turn2} >= 2.5e-2");

    // 3. Direct `eval_logits` on `Prompt B` (`200` tokens overwriting `pos = 0..200`, `hit = 0`) -> 0 stale Prompt A leakage,
    //    followed by multi-chunk `Prompt A2` (`420` tokens = `256 + 164`) -> multi-chunk `Prompt B` (`400` tokens = `256 + 144`)
    //    -> multi-chunk `Prompt C` (`300` tokens = `256 + 44`), proving `record_kv_written` never clobbers `mxfp8_{glob,swa}_valid_pos`:
    let prompt_b_200: Vec<u32> = (0..200u32).map(|i| (i * 31 + 27) % (vocab - 1)).collect();
    let (logits_b200_got, hit_b) = eng.eval_logits(&prompt_b_200)?;
    assert_eq!(hit_b, 0);
    if sm == Sm::Sm121a {
        assert_eq!(
            eng.mxfp8_shadow_valid_pos(),
            (prompt_b_200.len(), prompt_b_200.len()),
            "cache-miss Prompt B (200 < prior gpu_kv_tokens=300) must preserve MXFP8 watermarks at prompt_b_200.len()"
        );
    }
    let logits_b200_ref = cold_fp16_oracle(&prompt_b_200)?;
    let cos_b200 = cosine(&logits_b200_got, &logits_b200_ref);
    let diff_b200 = max_abs(&logits_b200_got, &logits_b200_ref);
    eprintln!("  [Prompt B overwrite pos=0..200] cos={cos_b200:.7} max_abs={diff_b200:.6}");
    assert!(cos_b200 > 0.9995, "Prompt B 200-tok overwrite cosine={cos_b200} <= 0.9995");
    assert!(diff_b200 < 2.5e-2, "Prompt B 200-tok overwrite max_abs={diff_b200} >= 2.5e-2");

    let prompt_a_420: Vec<u32> = (0..420u32).map(|i| (i * 19 + 7) % (vocab - 1)).collect();
    let (_logits_a420, hit_a420) = eng.eval_logits(&prompt_a_420)?;
    assert_eq!(hit_a420, 0);
    if sm == Sm::Sm121a {
        assert_eq!(eng.mxfp8_shadow_valid_pos(), (prompt_a_420.len(), prompt_a_420.len()));
    }

    let prompt_b_400: Vec<u32> = (0..400u32).map(|i| (i * 37 + 15) % (vocab - 1)).collect();
    let (logits_b400_got, hit_b400) = eng.eval_logits(&prompt_b_400)?;
    assert_eq!(hit_b400, 0);
    if sm == Sm::Sm121a {
        assert_eq!(
            eng.mxfp8_shadow_valid_pos(),
            (prompt_b_400.len(), prompt_b_400.len()),
            "multi-chunk Prompt B (256+144=400 after 420-tok Prompt A) must end with MXFP8 watermarks == prompt_b.len()"
        );
    }
    let logits_b400_ref = cold_fp16_oracle(&prompt_b_400)?;
    let cos_b400 = cosine(&logits_b400_got, &logits_b400_ref);
    let diff_b400 = max_abs(&logits_b400_got, &logits_b400_ref);
    eprintln!("  [Multi-chunk Prompt B 256+144=400 after 420-tok Prompt A] cos={cos_b400:.7} max_abs={diff_b400:.6}");
    assert!(cos_b400 > 0.9995, "Prompt B 400-tok multi-chunk cosine={cos_b400} <= 0.9995");
    assert!(diff_b400 < 2.5e-2, "Prompt B 400-tok multi-chunk max_abs={diff_b400} >= 2.5e-2");

    let prompt_c_300: Vec<u32> = (0..300u32).map(|i| (i * 41 + 21) % (vocab - 1)).collect();
    let (logits_c300_got, hit_c300) = eng.eval_logits(&prompt_c_300)?;
    assert_eq!(hit_c300, 0);
    if sm == Sm::Sm121a {
        assert_eq!(
            eng.mxfp8_shadow_valid_pos(),
            (256, 256),
            "multi-chunk Prompt C (256+44=300 after 400-tok Prompt B) must retain chunk-0 MXFP8 watermark 256"
        );
    }
    let logits_c300_ref = cold_fp16_oracle(&prompt_c_300)?;
    assert!(cosine(&logits_c300_got, &logits_c300_ref) > 0.9995);
    assert!(max_abs(&logits_c300_got, &logits_c300_ref) < 2.5e-2);

    Ok(())
}

#[test]
fn glimmer_bf16_prefill_h_and_q256_fa3_text_mm_parity() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        assert!(
            names.contains("gl_attn_prefill_mxfp8_q256_sm120"),
            "{arch} missing gl_attn_prefill_mxfp8_q256_sm120"
        );
    }

    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_bf16_prefill_h_and_q256_fa3_text_mm_parity: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping glimmer_bf16_prefill_h_and_q256_fa3_text_mm_parity: requires sm_120+");
        return Ok(());
    }

    let cosine = |a: &[f32], b: &[f32]| -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    };
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let argmax = |v: &[f32]| -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap()
    };
    let gen_f32 = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s & 0xFFFF) as f32 / 32767.5) - 1.0;
            out.push(half::bf16::from_f32(u * scale).to_f32());
        }
        out
    };

    // Part 0: Vectorized BF16 `gl_qk_norm_rope_kv` (`grid.y = m` and 4-tok/CTA `grid.y = ceil(m/4)`)
    // vs FP32 `gl_qk_norm_rope_kv` across odd `m = 1, 3, 131`, RoPE/NoPE, and SWA/Global:
    {
        use cuda::params::GlimmerAttnArgs;
        use cuda::runtime::{DeviceBuffer, LaunchConfig};
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let nh = 32usize;
        let nkv = 2usize;
        let hd = 128usize;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let qkvg_stride = q_dim + 2 * kv_dim + q_dim;
        for &(m, use_rope, is_swa) in &[(1usize, true, true), (3usize, false, false), (131usize, true, true)] {
            let kv_len = 256usize;
            let pos0 = 37usize;
            let qkvg_f32 = gen_f32(m * qkvg_stride, 7100 + m as u64, 0.75);
            let qkvg_bf16: Vec<u16> = qkvg_f32.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();
            let norms_f32 = gen_f32(256, 7200, 1.0);

            let d_qkvg_f = DeviceBuffer::alloc(&ctx, qkvg_f32.len() * 4)?;
            let d_qkvg_bf = DeviceBuffer::alloc(&ctx, qkvg_bf16.len() * 2)?;
            let d_norms = DeviceBuffer::alloc(&ctx, 256 * 4)?;
            let d_frame = DeviceBuffer::alloc(&ctx, 16)?;
            d_qkvg_f.write(0, bytemuck::cast_slice(&qkvg_f32))?;
            d_qkvg_bf.write(0, bytemuck::cast_slice(&qkvg_bf16))?;
            d_norms.write(0, bytemuck::cast_slice(&norms_f32))?;
            d_frame.write(0, bytemuck::cast_slice(&[pos0 as u32, m as u32, 0u32, 0u32]))?;

            let d_q_ref = DeviceBuffer::alloc(&ctx, m * q_dim * 4)?;
            let d_kv_ref = DeviceBuffer::alloc(&ctx, kv_len * 2 * nkv * 64 * 4)?;
            d_kv_ref.zero()?;
            let base_flags = ((use_rope as i32) << 17) | (1 << 18);
            let mut aa_f = GlimmerAttnArgs {
                q_out: d_q_ref.ptr(),
                qkvg_or_q: d_qkvg_f.ptr(),
                qk_norms: d_norms.ptr(),
                kv_cache: d_kv_ref.ptr(),
                frame: d_frame.ptr(),
                m: m as i32,
                layer_slot: 0,
                kv_len: kv_len as i32,
                n_head: nh as i32,
                n_kv: nkv as i32,
                n_swa: if is_swa { 64 } else { 0 },
                split_k_and_flags: base_flags,
                gate_row_stride: qkvg_stride as i32,
                eps: 1e-5,
                rope_base: 500_000.0,
                kq_scale: (hd as f32).powf(-0.5),
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    "gl_qk_norm_rope_kv",
                    &LaunchConfig::new([(nh + nkv) as u32, m as u32, 1], [128, 1, 1], &stream),
                    &mut aa_f,
                )?;
            }
            stream.synchronize()?;
            let mut q_ref_f32 = vec![0.0f32; m * q_dim];
            let mut kv_ref_u32 = vec![0u32; kv_len * 2 * nkv * 64];
            d_q_ref.read(0, bytemuck::cast_slice_mut(&mut q_ref_f32))?;
            d_kv_ref.read(0, bytemuck::cast_slice_mut(&mut kv_ref_u32))?;
            let q_ref_bf16: Vec<u16> = q_ref_f32.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();

            for gy in [m as u32, (m as u32).div_ceil(4)] {
                let d_q_got = DeviceBuffer::alloc(&ctx, m * q_dim * 2)?;
                let d_kv_got = DeviceBuffer::alloc(&ctx, kv_len * 2 * nkv * 64 * 4)?;
                d_kv_got.zero()?;
                let mut aa_bf = aa_f;
                aa_bf.q_out = d_q_got.ptr();
                aa_bf.qkvg_or_q = d_qkvg_bf.ptr();
                aa_bf.kv_cache = d_kv_got.ptr();
                aa_bf.split_k_and_flags = base_flags | 0x10_0000;
                unsafe {
                    kernels.launch(
                        "gl_qk_norm_rope_kv",
                        &LaunchConfig::new([(nh + nkv) as u32, gy, 1], [128, 1, 1], &stream),
                        &mut aa_bf,
                    )?;
                }
                stream.synchronize()?;
                let mut q_got_bf16 = vec![0u16; m * q_dim];
                let mut kv_got_u32 = vec![0u32; kv_len * 2 * nkv * 64];
                d_q_got.read(0, bytemuck::cast_slice_mut(&mut q_got_bf16))?;
                d_kv_got.read(0, bytemuck::cast_slice_mut(&mut kv_got_u32))?;
                for i in 0..q_got_bf16.len() {
                    let a = half::bf16::from_bits(q_ref_bf16[i]).to_f32();
                    let b = half::bf16::from_bits(q_got_bf16[i]).to_f32();
                    assert!(
                        (a - b).abs() <= 1e-3,
                        "gl_qk_norm_rope_kv BF16 Q mismatch at m={m} gy={gy} idx={i}: ref={a} got={b}"
                    );
                }
                for i in 0..kv_got_u32.len() {
                    let r_lo = half::f16::from_bits((kv_ref_u32[i] & 0xFFFF) as u16).to_f32();
                    let r_hi = half::f16::from_bits((kv_ref_u32[i] >> 16) as u16).to_f32();
                    let g_lo = half::f16::from_bits((kv_got_u32[i] & 0xFFFF) as u16).to_f32();
                    let g_hi = half::f16::from_bits((kv_got_u32[i] >> 16) as u16).to_f32();
                    assert!(
                        (r_lo - g_lo).abs() <= 1e-3 && (r_hi - g_hi).abs() <= 1e-3,
                        "gl_qk_norm_rope_kv BF16 KV mismatch at m={m} gy={gy} u32_idx={i}"
                    );
                }
            }
        }
    }

    // Build 8-layer repacked `NVFP4` Glimmer + `DFlash-2` toy model (`m = 300`, `chunk = 160`, `n_swa = 64`):
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let qsc_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let df_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let df_qsc_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.qsc");

    let n_embd = 256u32;
    let vocab = 64u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 8, n_embd, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    {
        let (out_sc_off, out_norm_off, out_norm_len) = {
            let g_tmp = Gguf::open(&gguf_p)?;
            let sc_off = g_tmp.tensor_file_location("output.scale")?.1 as usize;
            let (_, n_off, n_len) = g_tmp.tensor_file_location("output_norm.weight")?;
            (sc_off, n_off as usize, n_len as usize)
        };
        let mut raw_gguf = std::fs::read(&gguf_p)?;
        raw_gguf[out_sc_off..out_sc_off + 4].copy_from_slice(&0.05f32.to_le_bytes());
        for ch in raw_gguf[out_norm_off..out_norm_off + out_norm_len].chunks_exact_mut(4) {
            let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * 3.0;
            ch.copy_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&gguf_p, &raw_gguf)?;
    }
    write_glimmer_dflash2_gguf(&df_p, 5, n_embd, 512, 32, 8, 128, n_swa, vocab, &[1, 3, 5, 7, 8], Canonical::Nvfp4)?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    // Part 1: `BF16` `d_h` prefill vs `LUNATIC_NO_BF16_PREFILL_H=1` (`FP32` `d_h`) on text & multimodal + `32/32` `DFlash-2` tree:
    let prompt_300: Vec<u32> = (0..300u32).map(|i| (i * 19 + 7) % (vocab - 1)).collect();
    let mut eng = GlimmerCuda::open_default(&g, &sc, 512, 160, false, Some((&dg, &dsc)), 15, Some(0))?;
    let (logits_bf16_h, _) = eng.eval_logits(&prompt_300)?;
    let logits_fp32_h = {
        unsafe { std::env::set_var("LUNATIC_NO_BF16_PREFILL_H", "1") };
        let _guard = EnvVarGuard("LUNATIC_NO_BF16_PREFILL_H");
        eng.reset()?;
        let (l, _) = eng.eval_logits(&prompt_300)?;
        l
    };
    if sm == Sm::Sm121a {
        assert_ne!(
            logits_bf16_h, logits_fp32_h,
            "BF16 intra-prefill d_h must activate on Sm121a for m >= 128 when LUNATIC_NO_BF16_PREFILL_H is unset"
        );
    }
    let cos_bf16_h = cosine(&logits_bf16_h, &logits_fp32_h);
    let diff_bf16_h = max_abs(&logits_bf16_h, &logits_fp32_h);
    eprintln!(
        "  [glimmer_bf16_prefill_h text m=300 chunk=160] cos={cos_bf16_h:.7} max_abs={diff_bf16_h:.6} top1_eq={}",
        argmax(&logits_bf16_h) == argmax(&logits_fp32_h)
    );
    assert!(cos_bf16_h > 0.9995, "text BF16 d_h vs FP32 d_h cosine={cos_bf16_h} <= 0.9995");
    assert_eq!(
        argmax(&logits_bf16_h),
        argmax(&logits_fp32_h),
        "text BF16 d_h vs FP32 d_h top-1 mismatch"
    );

    // Also verify `NVFP4` trunk + `Q8_0` `output.weight` (`final_need_q8 == true` on `m = 300, chunk = 160` -> final chunk `m = 140 >= 128`
    // where layer N-1 dispatches `gl_postnorm_res_tap_prenorm_q8` reading `BF16` `d_h`):
    {
        let gguf_q8h_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4-q8head.gguf");
        let qsc_q8h_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4-q8head.qsc");
        write_glimmer_gguf_with_head(
            &gguf_q8h_p,
            8,
            n_embd,
            512,
            32,
            2,
            128,
            n_swa,
            vocab,
            Canonical::Nvfp4,
            Canonical::Q8,
            false,
        )?;
        let g_q8h = Gguf::open(&gguf_q8h_p)?;
        sidecar::build(&g_q8h, &qsc_q8h_p, 4096)?;
        let sc_q8h = Sidecar::open(&qsc_q8h_p)?;
        let mut eng_q8h = GlimmerCuda::open_default(&g_q8h, &sc_q8h, 512, 160, false, None, 0, Some(0))?;
        let (l_bf16_q8h, _) = eng_q8h.eval_logits(&prompt_300)?;
        let l_fp32_q8h = {
            unsafe { std::env::set_var("LUNATIC_NO_BF16_PREFILL_H", "1") };
            let _guard = EnvVarGuard("LUNATIC_NO_BF16_PREFILL_H");
            eng_q8h.reset()?;
            let (l, _) = eng_q8h.eval_logits(&prompt_300)?;
            l
        };
        let cos_q8h = cosine(&l_bf16_q8h, &l_fp32_q8h);
        eprintln!(
            "  [glimmer_bf16_prefill_h Q8_0 head m=300 chunk=160] cos={cos_q8h:.7} max_abs={:.6}",
            max_abs(&l_bf16_q8h, &l_fp32_q8h)
        );
        assert!(cos_q8h > 0.9995, "Q8_0-head BF16 d_h vs FP32 d_h cosine={cos_q8h} <= 0.9995");
        assert_eq!(argmax(&l_bf16_q8h), argmax(&l_fp32_q8h));
    }

    // 32/32 `DFlash-2` tree greedy parity vs `--no-draft` after `300`-token `BF16` `d_h` prefill:
    let mut plain_eng = GlimmerCuda::open_default(&g, &sc, 512, 160, false, None, 0, Some(0))?;
    {
        unsafe {
            std::env::set_var("LUNATIC_SUFFIX", "0");
            std::env::set_var("LUNATIC_DF2_HEAD_W4A4", "1");
        }
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        let _g_h4 = EnvVarGuard("LUNATIC_DF2_HEAD_W4A4");
        eng.reset()?;
        let (spec_ids, spec_st) =
            eng.chat_stream_with_prediction(&prompt_300, 32, None, None, &[], &mut |_| true)?;
        plain_eng.reset()?;
        let (plain_ids, _) = plain_eng.generate_stream(&prompt_300, 32, None, &mut |_| true)?;
        assert_eq!(spec_ids.len(), 32);
        assert_eq!(spec_ids, plain_ids, "32/32 DFlash-2 tree greedy parity failed after BF16 d_h prefill");
        assert!(spec_st.drafted > 0 && spec_st.rounds > 0 && spec_st.accepted > 0);
    }

    // Multimodal `eval_logits_mm` (`[Text(70), Image(80), Text(150)]` unaligned & `[Text(110), Image(90), Text(100)]` straddling `chunk = 160`):
    let make_img = |seed: u64, ny: usize, nx: usize, amp: f32| -> model::vision::EncodedImage {
        let n_tokens = ny * nx;
        let d = n_embd as usize;
        let noise = gen_f32(n_tokens * d, seed, 0.08);
        let dir = gen_f32(d, seed ^ 0x55AA_AA55, amp);
        let mut raw = vec![0.0f32; n_tokens * d];
        for r in 0..n_tokens {
            let r_sc = 1.5 + ((r % 5) as f32) * 0.4;
            for c in 0..d {
                raw[r * d + c] = dir[c] * r_sc + noise[r * d + c];
            }
        }
        model::vision::EncodedImage {
            embds: raw,
            nx,
            ny,
            n_tokens,
            is_mrope: false,
            encode_ms: 0.2,
        }
    };
    let img_80 = make_img(0xCAFE_1234, 8, 10, 0.55);
    let img_90 = make_img(0xBEEF_5678, 9, 10, 0.60);
    for (case_name, t0_len, img, t1_len) in [
        ("unaligned_70_80_150", 70usize, &img_80, 150usize),
        ("straddling_110_90_100", 110usize, &img_90, 100usize),
    ] {
        let t0: Vec<u32> = (0..t0_len as u32).map(|i| (i * 13 + 3) % (vocab - 1)).collect();
        let t1: Vec<u32> = (0..t1_len as u32).map(|i| (i * 23 + 11) % (vocab - 1)).collect();
        let segs = [
            model::vision::InputSegment::Text(&t0),
            model::vision::InputSegment::Image(img),
            model::vision::InputSegment::Text(&t1),
        ];
        eng.reset()?;
        let (mm_bf16_h, hit0) = eng.eval_logits_mm(&segs)?;
        assert_eq!(hit0, 0);
        let mm_fp32_h = {
            unsafe { std::env::set_var("LUNATIC_NO_BF16_PREFILL_H", "1") };
            let _guard = EnvVarGuard("LUNATIC_NO_BF16_PREFILL_H");
            eng.reset()?;
            let (l, _) = eng.eval_logits_mm(&segs)?;
            l
        };
        let mut flat_no_img = t0.clone();
        flat_no_img.resize(t0.len() + img.n_tokens, vocab - 1);
        flat_no_img.extend_from_slice(&t1);
        eng.reset()?;
        let (no_img_logits, _) = eng.eval_logits(&flat_no_img)?;

        let cos_mm = cosine(&mm_bf16_h, &mm_fp32_h);
        let diff_mm = max_abs(&mm_bf16_h, &mm_fp32_h);
        let delta_img = max_abs(&mm_bf16_h, &no_img_logits);
        eprintln!(
            "  [glimmer_bf16_prefill_h mm {case_name}] cos={cos_mm:.7} max_abs={diff_mm:.6} img_delta={delta_img:.6} top1_eq={}",
            argmax(&mm_bf16_h) == argmax(&mm_fp32_h)
        );
        assert!(cos_mm > 0.9995, "mm {case_name} BF16 d_h vs FP32 d_h cosine={cos_mm} <= 0.9995");
        assert_eq!(argmax(&mm_bf16_h), argmax(&mm_fp32_h), "mm {case_name} top-1 mismatch");
        assert!(delta_img > 5e-2, "mm {case_name} failed to reflect injected BF16 image embeddings");

        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        eng.reset()?;
        let (mm_spec_ids, mm_st) = eng.chat_stream_mm(&segs, 32, None, &mut |_| true)?;
        plain_eng.reset()?;
        let (mm_plain_ids, _) = plain_eng.chat_stream_mm(&segs, 32, None, &mut |_| true)?;
        assert_eq!(mm_spec_ids.len(), 32);
        assert_eq!(mm_spec_ids, mm_plain_ids, "mm {case_name} 32/32 DFlash-2 parity failed");
        assert!(mm_st.drafted > 0 && mm_st.rounds > 0);
    }

    // Part 2: `gl_attn_prefill_mxfp8_q256_sm120` (`LUNATIC_MXFP8_FA3_Q256=1`) vs `8`-token `gl_attn_prefill_mxfp8_sm120` (`LUNATIC_MXFP8_FA3_Q256=0`)
    // across odd/tail `m` (`128, 140, 160, 300`, `chunk = 160`, `n_swa = 64` SWA wrap) + 1-layer `cudaEvent` micro-timing at `M = 4096, pos0 = 0..28672`:
    for &m_len in &[128usize, 140, 160, 300] {
        let ids: Vec<u32> = (0..m_len as u32).map(|i| (i * 17 + 5) % (vocab - 1)).collect();
        let logits_q128 = {
            unsafe { std::env::set_var("LUNATIC_MXFP8_FA3_Q256", "0") };
            let _guard = EnvVarGuard("LUNATIC_MXFP8_FA3_Q256");
            eng.reset()?;
            let (l, _) = eng.eval_logits(&ids)?;
            l
        };
        let logits_q256 = {
            unsafe { std::env::set_var("LUNATIC_MXFP8_FA3_Q256", "1") };
            let _guard = EnvVarGuard("LUNATIC_MXFP8_FA3_Q256");
            eng.reset()?;
            let (l, _) = eng.eval_logits(&ids)?;
            l
        };
        let cos_q = cosine(&logits_q256, &logits_q128);
        let diff_q = max_abs(&logits_q256, &logits_q128);
        eprintln!(
            "  [glimmer_mxfp8_fa3_q256 vs q128 m={m_len}] cos={cos_q:.7} max_abs={diff_q:.6} top1_eq={}",
            argmax(&logits_q256) == argmax(&logits_q128)
        );
        assert!(cos_q > 0.9999, "q256 vs q128 m={m_len} cosine={cos_q} <= 0.9999");
        assert!(diff_q < 2e-3, "q256 vs q128 m={m_len} max_abs={diff_q} >= 2e-3");
        assert_eq!(argmax(&logits_q256), argmax(&logits_q128));
    }

    // 1-layer `cudaEvent` micro-benchmark (`M = 4096`, `nh = 32`, `nkv = 2`, `hd = 128`, `BF16` I/O) across `pos0 = 0..28672`:
    {
        use cuda::params::GlimmerAttnArgs;
        use cuda::runtime::{DeviceBuffer, Event, LaunchConfig};
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let nh = 32usize;
        let nkv = 2usize;
        let hd = 128usize;
        let m_bench = 4096usize;
        let max_kv_len = 32768usize;
        let d_q = DeviceBuffer::alloc(&ctx, m_bench * nh * hd * 2)?;
        let d_gate = DeviceBuffer::alloc(&ctx, m_bench * nh * hd * 2)?;
        let d_mxfp8_kv = DeviceBuffer::alloc(&ctx, (max_kv_len / 32) * nkv * 8448)?;
        let d_out128 = DeviceBuffer::alloc(&ctx, m_bench * nh * hd * 2)?;
        let d_out256 = DeviceBuffer::alloc(&ctx, m_bench * nh * hd * 2)?;
        let d_frame = DeviceBuffer::alloc(&ctx, 16)?;
        d_q.zero()?;
        d_gate.zero()?;
        d_mxfp8_kv.zero()?;

        for &(is_swa, pos0) in &[
            (true, 0usize),
            (true, 28672usize),
            (false, 0usize),
            (false, 4096usize),
            (false, 12288usize),
            (false, 28672usize),
        ] {
            let kv_len = if is_swa { 6208usize } else { max_kv_len };
            d_frame.write(0, bytemuck::cast_slice(&[pos0 as u32, m_bench as u32, 0u32, 0u32]))?;
            let mut aa128 = GlimmerAttnArgs {
                q_out: d_q.ptr(),
                gate_in: d_gate.ptr(),
                kv_cache: d_mxfp8_kv.ptr(),
                out_bf16: d_out128.ptr(),
                frame: d_frame.ptr(),
                m: m_bench as i32,
                layer_slot: 0,
                kv_len: kv_len as i32,
                n_head: nh as i32,
                n_kv: nkv as i32,
                n_swa: if is_swa { 2048 } else { 0 },
                split_k_and_flags: 0x10_0000,
                gate_row_stride: (nh * hd) as i32,
                eps: 1e-5,
                rope_base: 500_000.0,
                kq_scale: (hd as f32).powf(-0.5),
                ..Default::default()
            };
            let mut aa256 = aa128;
            aa256.out_bf16 = d_out256.ptr();
            let gx128 = (m_bench as u32).div_ceil(8);
            let gx256 = (m_bench as u32).div_ceil(16);
            let iters = 8u32;

            for _ in 0..2 {
                unsafe {
                    kernels.launch(
                        "gl_attn_prefill_mxfp8_sm120",
                        &LaunchConfig::new([gx128, nkv as u32, 1], [256, 1, 1], &stream),
                        &mut aa128,
                    )?;
                    kernels.launch(
                        "gl_attn_prefill_mxfp8_q256_sm120",
                        &LaunchConfig::new([gx256, nkv as u32, 1], [512, 1, 1], &stream),
                        &mut aa256,
                    )?;
                }
            }
            stream.synchronize()?;

            let ev_s1 = Event::new_timed(&ctx)?;
            let ev_e1 = Event::new_timed(&ctx)?;
            ev_s1.record(&stream)?;
            for _ in 0..iters {
                unsafe {
                    kernels.launch(
                        "gl_attn_prefill_mxfp8_sm120",
                        &LaunchConfig::new([gx128, nkv as u32, 1], [256, 1, 1], &stream),
                        &mut aa128,
                    )?;
                }
            }
            ev_e1.record(&stream)?;
            ev_e1.synchronize()?;
            let ms_q128 = ev_e1.elapsed_ms(&ev_s1)? / (iters as f32);

            let ev_s2 = Event::new_timed(&ctx)?;
            let ev_e2 = Event::new_timed(&ctx)?;
            ev_s2.record(&stream)?;
            for _ in 0..iters {
                unsafe {
                    kernels.launch(
                        "gl_attn_prefill_mxfp8_q256_sm120",
                        &LaunchConfig::new([gx256, nkv as u32, 1], [512, 1, 1], &stream),
                        &mut aa256,
                    )?;
                }
            }
            ev_e2.record(&stream)?;
            ev_e2.synchronize()?;
            let ms_q256 = ev_e2.elapsed_ms(&ev_s2)? / (iters as f32);
            eprintln!(
                "  [MXFP8 FA3 micro-timing M=4096 swa={is_swa} pos0={pos0:5}] q128={ms_q128:.4} ms  q256={ms_q256:.4} ms  speedup={:.3}x",
                ms_q128 / ms_q256.max(1e-6)
            );
        }

        // Also time `BF16` `d_h` vs `FP32` `d_h` (`M = 4096, dim = 6656`) and 4-tok/CTA vectorized `gl_qk_norm_rope_kv` (`M = 4096, 34 heads`):
        {
            use cuda::params::GlimmerElemArgs;
            let dim_30b = 6656usize;
            let d_h_buf = DeviceBuffer::alloc(&ctx, m_bench * dim_30b * 4)?;
            let d_y_bf = DeviceBuffer::alloc(&ctx, m_bench * dim_30b * 2)?;
            let d_pw = DeviceBuffer::alloc(&ctx, dim_30b * 4)?;
            let d_nw = DeviceBuffer::alloc(&ctx, dim_30b * 4)?;
            let d_fp4 = DeviceBuffer::alloc(&ctx, m_bench * (dim_30b / 2))?;
            let d_sf = DeviceBuffer::alloc(&ctx, m_bench * (dim_30b / 16) + m_bench * 4)?;
            d_h_buf.zero()?;
            d_y_bf.zero()?;
            d_pw.zero()?;
            d_nw.zero()?;
            for (label, flags) in [("fp32_d_h", 2i32), ("bf16_d_h", 2i32 | (1 << 17))] {
                let mut ea = GlimmerElemArgs {
                    h: d_h_buf.ptr(),
                    sub_in: d_y_bf.ptr(),
                    post_norm_w: d_pw.ptr(),
                    pre_norm_w: d_nw.ptr(),
                    out_q8: d_fp4.ptr(),
                    out_ds: d_sf.ptr(),
                    m: m_bench as i32,
                    dim: dim_30b as i32,
                    tap_or_flags: flags,
                    post_eps: 1e-8,
                    pre_eps: 1e-5,
                    ..Default::default()
                };
                for _ in 0..4 {
                    unsafe {
                        kernels.launch(
                            "gl_postnorm_res_prenorm_nvfp4_sm120",
                            &LaunchConfig::new([m_bench as u32, 1, 1], [256, 1, 1], &stream),
                            &mut ea,
                        )?;
                    }
                }
                stream.synchronize()?;
                let es = Event::new_timed(&ctx)?;
                let ee = Event::new_timed(&ctx)?;
                es.record(&stream)?;
                for _ in 0..32 {
                    unsafe {
                        kernels.launch(
                            "gl_postnorm_res_prenorm_nvfp4_sm120",
                            &LaunchConfig::new([m_bench as u32, 1, 1], [256, 1, 1], &stream),
                            &mut ea,
                        )?;
                    }
                }
                ee.record(&stream)?;
                ee.synchronize()?;
                eprintln!(
                    "  [postnorm_res_prenorm M=4096 dim=6656 {label}] {:.4} ms/launch (x104/chunk = {:.2} ms)",
                    ee.elapsed_ms(&es)? / 32.0,
                    (ee.elapsed_ms(&es)? / 32.0) * 104.0
                );
            }
        }
    }

    // Part 3: Backward in-place SWA rewind hazard (`step_m1` rewind after `!already_live` `PrefixSlot` restore > `n_swa`):
    // Assert `mxfp8_shadow_valid_pos().1 == 0` right after backward rewind and exact subsequent prefill parity.
    {
        let mut rw_eng = GlimmerCuda::open_default(&g, &sc, 512, 160, true, None, 0, Some(0))?;
        let pfx_160: Vec<u32> = (0..160u32).map(|i| (i * 11 + 3) % (vocab - 1)).collect();
        let mid_260: Vec<u32> = (0..260u32).map(|i| (i * 29 + 17) % (vocab - 1)).collect();
        let ext_160: Vec<u32> = (0..160u32).map(|i| (i * 7 + 23) % (vocab - 1)).collect();
        let tail_160: Vec<u32> = (0..160u32).map(|i| (i * 13 + 31) % (vocab - 1)).collect();

        // 1. Prefill `pfx_160` (`> n_swa = 64`) and checkpoint into `PrefixSlot`.
        let _ = rw_eng.eval_logits(&pfx_160)?;
        rw_eng.save_prefix_ckpt()?;

        // 2. Extend `pfx_160` to `420` tokens (`420 > swa_ring_len = 288`), preserving `gpu_kv_tokens[..160] == pfx_160`
        //    while wrapping and overwriting MXFP8 SWA shadow `[0..132)` (including `[64..96)`).
        let mut branch_420 = pfx_160.clone();
        branch_420.extend_from_slice(&mid_260);
        let (_, hit_b160) = rw_eng.eval_logits(&branch_420)?;
        assert_eq!(hit_b160, 160);

        // 3. `!already_live` `PrefixSlot` restore at `hit = 160` + `ext_160` (`[160..320)`):
        //    `swa_floor = (160 - 64) & !31 = 96`, so MXFP8 SWA shadow `[64..96)` is NOT repacked while `mxfp8_swa_valid_pos` becomes `320`.
        let mut restore_320 = pfx_160.clone();
        restore_320.extend_from_slice(&ext_160);
        let (_, hit_160) = rw_eng.eval_logits(&restore_320)?;
        assert_eq!(hit_160, 160);
        if sm == Sm::Sm121a {
            assert_eq!(rw_eng.mxfp8_shadow_valid_pos(), (320, 320));
        }

        // 4. Backward in-place `step_m1` rewind to `pos = 135` (`135 - 64 = 71` inside `[64..96)`!):
        let rewind_tok = pfx_160[135];
        let _ = rw_eng.step_m1(rewind_tok, 135)?;
        if sm == Sm::Sm121a {
            assert_eq!(
                rw_eng.mxfp8_shadow_valid_pos(),
                (135, 0),
                "backward rewind from 320 to 135 must reset mxfp8_swa_valid_pos to 0 (not clamp to 135)"
            );
        }
        rw_eng.save_prefix_ckpt()?;

        // 5. `already_live` continuation `eval_logits` (`[136..296)`, `m = 160 >= 128`) must repack `[64..296)` and match cold FP16 oracle!
        let mut rewound_296 = pfx_160[..136].to_vec();
        rewound_296.extend_from_slice(&tail_160);
        let (logits_rw_got, hit_136) = rw_eng.eval_logits(&rewound_296)?;
        assert_eq!(hit_136, 136);

        let logits_rw_ref = {
            unsafe { std::env::set_var("LUNATIC_NO_MXFP8_FA3", "1") };
            let _guard = EnvVarGuard("LUNATIC_NO_MXFP8_FA3");
            let mut ref_eng = GlimmerCuda::open_default(&g, &sc, 512, 160, true, None, 0, Some(0))?;
            let (l, _) = ref_eng.eval_logits(&rewound_296)?;
            l
        };
        let cos_rw = cosine(&logits_rw_got, &logits_rw_ref);
        let diff_rw = max_abs(&logits_rw_got, &logits_rw_ref);
        eprintln!(
            "  [backward SWA rewind 320->135->296] cos={cos_rw:.7} max_abs={diff_rw:.6} top1_eq={}",
            argmax(&logits_rw_got) == argmax(&logits_rw_ref)
        );
        assert!(cos_rw > 0.9995, "backward SWA rewind prefill cosine={cos_rw} <= 0.9995");
        assert!(diff_rw < 2.5e-2, "backward SWA rewind prefill max_abs={diff_rw} >= 2.5e-2");
        assert_eq!(argmax(&logits_rw_got), argmax(&logits_rw_ref));
    }

    Ok(())
}

#[test]
fn nvfp4_w4a16_greedy_argmax_single_launch_m256_matches_m1_row_by_row() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping nvfp4_w4a16_greedy_argmax_single_launch_m256_matches_m1_row_by_row: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping nvfp4_w4a16_greedy_argmax_single_launch_m256_matches_m1_row_by_row: {sm:?} has no NVFP4 hw");
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    // Ensure `gn128 = ceil(unpadded_n / 128) >= 4 * sm_count` so `want_sk == 1` holds across 36..84-SM Blackwell GPUs (incl. 70-SM RTX 5070 Ti).
    let vocab = 25088u32.max((dev.sm_count()? as u32).saturating_mul(4) * 128);
    let unpadded_n = (vocab as usize) - 75;
    let cols = 512usize;
    let max_m = 256usize;
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("argmax_m256_nvfp4.gguf");
    let qsc_p = tmp.path().join("argmax_m256_nvfp4.qsc");
    write_glimmer_gguf(&gguf_p, 1, cols as u32, 1024, 32, 2, 128, 64, vocab, Canonical::Nvfp4, false)?;

    // Ensure padded tail rows `unpadded_n..vocab` have huge positive weights so masking is exercised across all M.
    {
        let g0 = Gguf::open(&gguf_p)?;
        let abs_off = g0.tensor_file_location("output.weight")?.1 as usize;
        let n_blocks = cols / 64;
        let row_bytes = n_blocks * 36;
        drop(g0);
        let mut raw = std::fs::read(&gguf_p)?;
        for r in unpadded_n..(vocab as usize) {
            let r_off = abs_off + r * row_bytes;
            for b in 0..n_blocks {
                let b_off = r_off + b * 36;
                raw[b_off..b_off + 4].fill(0x58);
                raw[b_off + 4..b_off + 36].fill(0x77);
            }
        }
        std::fs::write(&gguf_p, raw)?;
    }

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let mut w_out = QscLinear::upload_full(&ctx, &sc, "output.weight", Some(1.15e-4), false)?;
    w_out.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let x_host: Vec<u16> = (0..max_m * cols)
        .map(|_| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let f = (((rng >> 32) as i32) as f32 / (i32::MAX as f32)) * 1.5;
            half::bf16::from_f32(f).to_bits()
        })
        .collect();
    let d_x = cuda::runtime::DeviceBuffer::alloc(&ctx, x_host.len() * 2)?;
    d_x.write(0, bytemuck::cast_slice(&x_host))?;
    let gn128 = (vocab as usize).div_ceil(128);
    let d_pv = cuda::runtime::DeviceBuffer::alloc(&ctx, max_m * gn128 * 4)?;
    let d_pi = cuda::runtime::DeviceBuffer::alloc(&ctx, max_m * gn128 * 4)?;
    let d_ids = cuda::runtime::DeviceBuffer::alloc(&ctx, max_m * 4)?;

    let mut ref_ids = vec![0u32; max_m];
    for r in 0..max_m {
        let ok = w_out.launch_nvfp4_w4a16_greedy_argmax_unpadded(
            &kernels,
            &stream,
            d_x.ptr() + (r * cols * 2) as u64,
            1,
            d_pv.ptr(),
            d_pi.ptr(),
            d_ids.ptr(),
            unpadded_n,
        )?;
        assert!(ok, "m=1 argmax failed to launch at row {r}");
        stream.synchronize()?;
        let mut one = [0u32; 1];
        d_ids.read(0, bytemuck::cast_slice_mut(&mut one))?;
        assert!((one[0] as usize) < unpadded_n, "unpadded_n mask failed at row {r}: got {}", one[0]);
        ref_ids[r] = one[0];
    }

    for &m in &[1usize, 32, 33, 64, 130, 256] {
        d_ids.zero()?;
        let ok = w_out.launch_nvfp4_w4a16_greedy_argmax_unpadded(
            &kernels,
            &stream,
            d_x.ptr(),
            m,
            d_pv.ptr(),
            d_pi.ptr(),
            d_ids.ptr(),
            unpadded_n,
        )?;
        assert!(ok, "expected single-launch argmax to succeed at m={m}");
        stream.synchronize()?;
        let mut got = vec![0u32; m];
        d_ids.read(0, bytemuck::cast_slice_mut(&mut got))?;
        assert_eq!(got, ref_ids[..m], "single-launch argmax mismatch vs m=1 at m={m}");
    }
    Ok(())
}

#[test]
fn df2_q8_splitk_matches_unsplit_at_m16_and_m256() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping df2_q8_splitk_matches_unsplit_at_m16_and_m256: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let cols = 6656usize;
    let max_m = 256usize;
    for &rows in &[1664usize, 256usize] {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join(format!("df2_q8_{rows}.gguf"));
        let qsc_p = tmp.path().join(format!("df2_q8_{rows}.qsc"));
        write_glimmer_gguf(&gguf_p, 1, cols as u32, 1024, 32, 2, 128, 64, rows as u32, Canonical::Q8, false)?;
        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;
        let w = QscLinear::upload_full(&ctx, &sc, "output.weight", None, false)?;

        let mut rng = 0xCAFE_BABE_1234_5678u64 ^ (rows as u64);
        let x_host: Vec<u16> = (0..max_m * cols)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let f = (((rng >> 32) as i32) as f32 / (i32::MAX as f32)) * 1.2;
                half::bf16::from_f32(f).to_bits()
            })
            .collect();
        let d_x_bf16 = cuda::runtime::DeviceBuffer::alloc(&ctx, x_host.len() * 2)?;
        d_x_bf16.write(0, bytemuck::cast_slice(&x_host))?;
        let d_x_q8 = cuda::runtime::DeviceBuffer::alloc(&ctx, max_m * cols)?;
        let d_x_ds = cuda::runtime::DeviceBuffer::alloc(&ctx, max_m * (cols / 16) * 8)?;
        let mut qa = cuda::params::QscQuantXArgs {
            x_bf16: d_x_bf16.ptr(),
            x_q8: d_x_q8.ptr(),
            x_ds: d_x_ds.ptr(),
            rows: max_m as i32,
            cols: cols as i32,
        };
        unsafe {
            kernels.launch(
                "qsc_quant_x_q8_1_16",
                &cuda::runtime::LaunchConfig::new([max_m as u32, 1, 1], [128, 1, 1], &stream),
                &mut qa,
            )?;
        }

        let d_ref = cuda::runtime::DeviceBuffer::alloc(&ctx, max_m * rows * 4)?;
        let d_got = cuda::runtime::DeviceBuffer::alloc(&ctx, max_m * rows * 4)?;
        let d_sk = cuda::runtime::DeviceBuffer::alloc(&ctx, 64 * 1024 * 1024)?;

        for &m in &[15usize, 16, 128, 256] {
            d_ref.zero()?;
            d_got.zero()?;
            w.launch_prequant_ex(
                &kernels,
                &stream,
                d_x_bf16.ptr(),
                d_x_q8.ptr(),
                d_x_ds.ptr(),
                d_ref.ptr(),
                m,
                1,
                0.0,
                0,
                None,
            )?;
            w.launch_df2_q8_splitk(
                &kernels,
                &stream,
                d_x_bf16.ptr(),
                d_x_q8.ptr(),
                d_x_ds.ptr(),
                d_got.ptr(),
                m,
                Some((d_sk.ptr(), d_sk.len())),
            )?;
            stream.synchronize()?;
            let mut v_ref = vec![0.0f32; m * rows];
            let mut v_got = vec![0.0f32; m * rows];
            d_ref.read(0, bytemuck::cast_slice_mut(&mut v_ref))?;
            d_got.read(0, bytemuck::cast_slice_mut(&mut v_got))?;
            let diff = v_ref
                .iter()
                .zip(&v_got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-3,
                "df2_q8_splitk mismatch at rows={rows}, m={m}: max_abs_diff={diff}"
            );
        }
    }
    Ok(())
}

#[test]
fn df2_topk16_stage1_vectorized_matches_cpu_reference() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping df2_topk16_stage1_vectorized_matches_cpu_reference: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let b = 16usize;
    let block_w = 16usize;
    let steps = block_w - 1;
    let top_k = 16usize;
    let logit_scale = 0.19611613f32;
    let softcap = 20.0f32;

    for &(sl_len, n_chunks) in &[(102_400usize, 16usize), (1_013usize, 8usize)] {
        let total_rows = b * block_w;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (sl_len as u64);
        let mut logits = vec![0.0f32; total_rows * sl_len];
        for v in logits.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((rng >> 32) as i32) as f32 / (i32::MAX as f32)) * 45.0;
        }
        for bi in 0..b {
            for s in 0..steps {
                let row_off = (bi * block_w + 1 + s) * sl_len;
                let ia = (bi * 17 + s * 31 + 3) % (sl_len - 9);
                let ib = ia + 5; // different float4 lane; sl_ids[ib] < sl_ids[ia] since sl_ids is descending
                logits[row_off + ia] = 49.0;
                logits[row_off + ib] = 49.0;
            }
        }
        let sl_ids: Vec<i32> = (0..sl_len).map(|i| ((sl_len - 1 - i) * 2 + 7) as i32).collect();

        let d_logits = cuda::runtime::DeviceBuffer::alloc(&ctx, logits.len() * 4)?;
        d_logits.write(0, bytemuck::cast_slice(&logits))?;
        let d_sl_ids = cuda::runtime::DeviceBuffer::alloc(&ctx, sl_ids.len() * 4)?;
        d_sl_ids.write(0, bytemuck::cast_slice(&sl_ids))?;
        let total_steps = b * steps;
        let d_part_v = cuda::runtime::DeviceBuffer::alloc(&ctx, total_steps * n_chunks * top_k * 4)?;
        let d_part_i = cuda::runtime::DeviceBuffer::alloc(&ctx, total_steps * n_chunks * top_k * 4)?;
        let d_top_v = cuda::runtime::DeviceBuffer::alloc(&ctx, total_steps * top_k * 4)?;
        let d_top_i = cuda::runtime::DeviceBuffer::alloc(&ctx, total_steps * top_k * 4)?;

        let mut t1 = cuda::params::GlimmerDf2Args {
            p0: d_logits.ptr(),
            p1: d_sl_ids.ptr(),
            p2: d_part_v.ptr(),
            p3: d_part_i.ptr(),
            i0: steps as i32,
            i1: sl_len as i32,
            i2: n_chunks as i32,
            i3: top_k as i32,
            i4: block_w as i32,
            f0: logit_scale,
            f1: softcap,
            ..Default::default()
        };
        let mut t2 = cuda::params::GlimmerDf2Args {
            p0: d_part_v.ptr(),
            p1: d_part_i.ptr(),
            p2: d_top_v.ptr(),
            p3: d_top_i.ptr(),
            i0: total_steps as i32,
            i2: n_chunks as i32,
            i3: top_k as i32,
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "gl_df2_topk16_stage1",
                &cuda::runtime::LaunchConfig::new([n_chunks as u32, steps as u32, b as u32], [256, 1, 1], &stream),
                &mut t1,
            )?;
            kernels.launch(
                "gl_df2_topk16_stage2",
                &cuda::runtime::LaunchConfig::new([total_steps as u32, 1, 1], [256, 1, 1], &stream),
                &mut t2,
            )?;
        }
        stream.synchronize()?;
        let mut got_v = vec![0.0f32; total_steps * top_k];
        let mut got_i = vec![0i32; total_steps * top_k];
        d_top_v.read(0, bytemuck::cast_slice_mut(&mut got_v))?;
        d_top_i.read(0, bytemuck::cast_slice_mut(&mut got_i))?;

        for bi in 0..b {
            for s in 0..steps {
                let lrow = &logits[(bi * block_w + 1 + s) * sl_len..(bi * block_w + 2 + s) * sl_len];
                let mut cands: Vec<(f32, i32)> = lrow
                    .iter()
                    .enumerate()
                    .map(|(idx, &raw)| {
                        let v = softcap * ((raw * logit_scale) / softcap).tanh();
                        (v, sl_ids[idx])
                    })
                    .collect();
                cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let base = (bi * steps + s) * top_k;
                // Explicit `raw = 49.0` cross-lane tie at `(ia, ib)` must pick lowest vocab ID (`sl_ids[ib] < sl_ids[ia]`) first!
                let ia = (bi * 17 + s * 31 + 3) % (sl_len - 9);
                let ib = ia + 5;
                assert_eq!(got_i[base], sl_ids[ib], "winning exact tie must pick lower vocab ID");
                assert_eq!(got_i[base + 1], sl_ids[ia], "second slot must be the tied partner");
                for k in 0..top_k {
                    assert!(
                        (got_v[base + k] - cands[k].0).abs() < 1e-4,
                        "topk16 val mismatch at sl_len={sl_len} bi={bi} s={s} k={k}: got={} exp={}",
                        got_v[base + k],
                        cands[k].0
                    );
                    let near_prev = k > 0 && (cands[k - 1].0 - cands[k].0).abs() <= 2e-5;
                    let near_next = k + 1 < cands.len() && (cands[k].0 - cands[k + 1].0).abs() <= 2e-5;
                    if !near_prev && !near_next {
                        assert_eq!(
                            got_i[base + k],
                            cands[k].1,
                            "topk16 id mismatch at sl_len={sl_len} bi={bi} s={s} k={k}"
                        );
                    } else {
                        let lo_k = k.saturating_sub(2);
                        let hi_k = (k + 2).min(cands.len() - 1);
                        assert!(
                            cands[lo_k..=hi_k].iter().any(|c| c.1 == got_i[base + k]),
                            "topk16 near-tie id {} not in 2e-5 neighborhood {:?}",
                            got_i[base + k],
                            &cands[lo_k..=hi_k]
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn mxfp8_fa3_slabbed_matches_single_pass_across_unaligned_slab_boundaries() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping mxfp8_fa3_slabbed_matches_single_pass_across_unaligned_slab_boundaries: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping mxfp8_fa3_slabbed test on {sm:?}");
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let nh = 32usize;
    let nkv = 2usize;
    let hd = 128usize;
    let kv_len = 135_168usize; // 3 x 65,536-key slabs (`0..65536`, `65536..131072`, `131072..135168`)
    let pos0 = 131_069usize;   // non-multiple-of-8: CTA `q_blk` straddles `131071 -> 131072` mid-CTA!
    let m = 256usize;
    let total_pos = pos0 + m;

    // Build a non-periodic 4096-row FP16 KV tile + perturb every 4096-row block so all 3 slabs carry distinct keys/values.
    let tile_rows = 4096usize;
    let slot_stride_u32 = 2 * nkv * 64;
    let mut rng = 0x51AB_FA30_1234_5678u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((rng >> 32) as i32) as f32 / (i32::MAX as f32)) * scale
    };
    let d_fp16_kv = cuda::runtime::DeviceBuffer::alloc(&ctx, kv_len * slot_stride_u32 * 4)?;
    for blk in 0..(kv_len / tile_rows) {
        let mut tile_u32 = vec![0u32; tile_rows * slot_stride_u32];
        let k_scale = 0.25 + (blk as f32) * 0.015;
        let v_scale = 0.30 + ((blk * 7 % 11) as f32) * 0.03;
        for r in 0..tile_rows {
            for kh in 0..nkv {
                let k_dst = r * slot_stride_u32 + kh * 64;
                let v_dst = r * slot_stride_u32 + (nkv + kh) * 64;
                for d2 in 0..64 {
                    let k0 = half::f16::from_f32(next_f(k_scale)).to_bits() as u32;
                    let k1 = half::f16::from_f32(next_f(k_scale)).to_bits() as u32;
                    let v0 = half::f16::from_f32(next_f(v_scale)).to_bits() as u32;
                    let v1 = half::f16::from_f32(next_f(v_scale)).to_bits() as u32;
                    tile_u32[k_dst + d2] = k0 | (k1 << 16);
                    tile_u32[v_dst + d2] = v0 | (v1 << 16);
                }
            }
        }
        d_fp16_kv.write(blk * tile_rows * slot_stride_u32 * 4, bytemuck::cast_slice(&tile_u32))?;
    }

    let n_blk32 = kv_len / 32;
    let d_mxfp8_kv = cuda::runtime::DeviceBuffer::alloc(&ctx, n_blk32 * nkv * 8448)?;
    let num_blks32 = total_pos.div_ceil(32);
    let mut pack_args = cuda::params::GlimmerDf2Args {
        p0: d_fp16_kv.ptr(),
        p1: d_mxfp8_kv.ptr(),
        i0: 0,
        i1: kv_len as i32,
        i2: nkv as i32,
        i3: 0,
        i4: 0,
        i5: total_pos as i32,
        ..Default::default()
    };
    unsafe {
        kernels.launch(
            "gl_pack_kv_mxfp8_from_fp16_sm120",
            &cuda::runtime::LaunchConfig::new([num_blks32 as u32, nkv as u32, 1], [128, 1, 1], &stream),
            &mut pack_args,
        )?;
    }

    let out_elems = m * nh * hd;
    let q_f32: Vec<f32> = (0..out_elems).map(|_| next_f(0.35)).collect();
    let g_f32: Vec<f32> = (0..out_elems).map(|_| next_f(1.25)).collect();
    let d_frame = cuda::runtime::DeviceBuffer::alloc(&ctx, 16)?;
    d_frame.write(0, bytemuck::cast_slice(&[pos0 as u32, m as u32, 0u32, 0u32]))?;
    let d_part_o = cuda::runtime::DeviceBuffer::alloc(&ctx, out_elems * 4)?;
    let d_part_ml = cuda::runtime::DeviceBuffer::alloc(&ctx, m * nh * 8)?;

    for &bf16_io in &[true, false] {
        let (d_q, d_gate) = if bf16_io {
            let qb: Vec<u16> = q_f32.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();
            let gb: Vec<u16> = g_f32.iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect();
            let dq = cuda::runtime::DeviceBuffer::alloc(&ctx, qb.len() * 2)?;
            let dg = cuda::runtime::DeviceBuffer::alloc(&ctx, gb.len() * 2)?;
            dq.write(0, bytemuck::cast_slice(&qb))?;
            dg.write(0, bytemuck::cast_slice(&gb))?;
            (dq, dg)
        } else {
            let dq = cuda::runtime::DeviceBuffer::alloc(&ctx, q_f32.len() * 4)?;
            let dg = cuda::runtime::DeviceBuffer::alloc(&ctx, g_f32.len() * 4)?;
            dq.write(0, bytemuck::cast_slice(&q_f32))?;
            dg.write(0, bytemuck::cast_slice(&g_f32))?;
            (dq, dg)
        };
        let d_out_ref = cuda::runtime::DeviceBuffer::alloc(&ctx, out_elems * 2)?;
        let d_out_got = cuda::runtime::DeviceBuffer::alloc(&ctx, out_elems * 2)?;
        // Poison output buffer with sentinel NaNs so any omitted straddling row fails immediately!
        d_out_got.write(0, &vec![0xFFu8; out_elems * 2])?;
        let q8_blocks = out_elems / 16;
        let d_q8_ref = cuda::runtime::DeviceBuffer::alloc(&ctx, out_elems)?;
        let d_ds_ref = cuda::runtime::DeviceBuffer::alloc(&ctx, q8_blocks * 8)?;
        let d_q8_got = cuda::runtime::DeviceBuffer::alloc(&ctx, out_elems)?;
        let d_ds_got = cuda::runtime::DeviceBuffer::alloc(&ctx, q8_blocks * 8)?;

        let flags = if bf16_io { 0x10_0000 } else { 0 };
        let gx = (m as u32).div_ceil(8);
        let kq_scale = 1.0f32 / (hd as f32).sqrt();
        let mut aa_ref = cuda::params::GlimmerAttnArgs {
            q_out: d_q.ptr(),
            qkvg_or_q: 0,
            k_in: 0,
            v_in: 0,
            gate_in: d_gate.ptr(),
            qk_norms: 0,
            kv_cache: d_mxfp8_kv.ptr(),
            part_o: 0,
            part_ml: 0,
            out_bf16: d_out_ref.ptr(),
            out_q8: if bf16_io { 0 } else { d_q8_ref.ptr() },
            out_ds: if bf16_io { 0 } else { d_ds_ref.ptr() },
            frame: d_frame.ptr(),
            m: m as i32,
            layer_slot: 0,
            kv_len: kv_len as i32,
            n_head: nh as i32,
            n_kv: nkv as i32,
            n_swa: 0,
            split_k_and_flags: flags,
            gate_row_stride: (nh * hd) as i32,
            eps: 1e-5,
            rope_base: 500_000.0,
            kq_scale,
            _pad: 0,
        };
        unsafe {
            kernels.launch(
                "gl_attn_prefill_mxfp8_sm120",
                &cuda::runtime::LaunchConfig::new([gx, nkv as u32, 1], [256, 1, 1], &stream),
                &mut aa_ref,
            )?;
        }

        let n_slabs = total_pos.div_ceil(65_536);
        assert_eq!(n_slabs, 3);
        for kh in 0..nkv {
            for slab_idx in 0..n_slabs {
                let mut aa_slab = aa_ref;
                aa_slab.part_o = d_part_o.ptr();
                aa_slab.part_ml = d_part_ml.ptr();
                aa_slab.out_bf16 = d_out_got.ptr();
                aa_slab.out_q8 = if bf16_io { 0 } else { d_q8_got.ptr() };
                aa_slab.out_ds = if bf16_io { 0 } else { d_ds_got.ptr() };
                aa_slab._pad = ((slab_idx as i32) << 8) | (kh as i32);
                unsafe {
                    kernels.launch(
                        "gl_attn_prefill_mxfp8_slab_sm120",
                        &cuda::runtime::LaunchConfig::new([gx, 1, 1], [256, 1, 1], &stream),
                        &mut aa_slab,
                    )?;
                }
            }
        }
        stream.synchronize()?;

        let mut ref_u16 = vec![0u16; out_elems];
        let mut got_u16 = vec![0u16; out_elems];
        d_out_ref.read(0, bytemuck::cast_slice_mut(&mut ref_u16))?;
        d_out_got.read(0, bytemuck::cast_slice_mut(&mut got_u16))?;
        let mut max_diff = 0.0f32;
        for i in 0..out_elems {
            let rf = half::bf16::from_bits(ref_u16[i]).to_f32();
            let gf = half::bf16::from_bits(got_u16[i]).to_f32();
            assert!(gf.is_finite(), "non-finite slabbed FA3 output at idx {i} (row {})", i / (nh * hd));
            max_diff = max_diff.max((rf - gf).abs());
        }
        assert!(
            max_diff < 1e-2,
            "slabbed MXFP8 FA3 mismatch (bf16_io={bf16_io}): max_abs_diff={max_diff}"
        );
    }
    Ok(())
}




/// `DFlashCuda` (the drafter of the `glimmer_q4k` engines) opens an NVFP4 drafter whose weights
/// carry stem-named per-tensor scales (`blk.0.attn_q.weight` -> `blk.0.attn_q.scale`) and proposes
/// in-vocabulary blocks. The scale lookup itself is pinned by `dflash::scale_tests`; this is the
/// engine's only end-to-end NVFP4-drafter coverage.
#[test]
fn dflash_cuda_nvfp4_drafter_loads_and_proposes() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping dflash_cuda_nvfp4_drafter_loads_and_proposes: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let tgt_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let tgt_qsc = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let df_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let df_qsc = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.qsc");
    write_glimmer_gguf(&tgt_p, 8, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(&df_p, 5, 256, 512, 32, 8, 128, 64, 512, &[1, 3, 5, 7, 8], Canonical::Nvfp4)?;

    let g_df = Gguf::open(&df_p)?;
    let scales: Vec<String> = g_df.tensors.iter().map(|t| t.name.clone()).filter(|n| n.ends_with(".scale")).collect();
    assert!(scales.iter().any(|n| n == "fc.scale") && scales.iter().any(|n| n == "blk.0.attn_q.scale"),
        "the toy NVFP4 drafter must use the stem-named `.scale` convention of the real exports: {scales:?}");
    assert!(g_df.tensors.iter().all(|t| !t.name.ends_with(".weight.scale")));

    let g_tgt = Gguf::open(&tgt_p)?;
    sidecar::build(&g_tgt, &tgt_qsc, 4096)?;
    let sc_tgt = Sidecar::open(&tgt_qsc)?;
    sidecar::build(&g_df, &df_qsc, 4096)?;
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let vocab = g_tgt.tensors.iter().find(|t| t.name == "output.weight").map(|t| t.dims[1] as usize).unwrap_or(512);
    let lm = QscLinear::upload_full(&ctx, &sc_tgt, "output.weight", None, false)?;
    let mut df = DFlashCuda::open_from_path(&ctx, &df_p, &g_tgt, &sc_tgt, vocab, 1024, 64)?;
    for &anchor in &[1u32, 7, 13] {
        let prop = df.propose_block(&kernels, &stream, Some(&g_tgt), &lm, anchor, None, 0, 16)?;
        assert_eq!(prop.tokens.len(), 15, "anchor {anchor}");
        assert!(prop.tokens.iter().all(|&t| (t as usize) < vocab), "anchor {anchor}: {:?} outside vocab {vocab}", prop.tokens);
    }
    Ok(())
}

/// The tiled `Q4_K` engine (`GlimmerQ4kCuda` / `TpNGlimmer`) builds its projections without the
/// per-tensor `.scale` that NVFP4/MXFP4 targets carry, so it must refuse such a checkpoint
/// instead of decoding garbage; `prefer_q4k` routes NVFP4 to `GlimmerCuda` at every TP size.
#[test]
fn tiled_q4k_engine_refuses_nvfp4_targets() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let tgt_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    write_glimmer_gguf(&tgt_p, 8, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
    let g = Arc::new(Gguf::open(&tgt_p)?);
    let qsc = tgt_p.with_extension("qsc");
    sidecar::build(&g, &qsc, 4096)?;
    let sc = Sidecar::open(&qsc)?;
    let dev = Device::get(0)?;
    let err = match cuda::GlimmerQ4kCuda::open(dev, g, &sc, 256, 64, None) {
        Ok(_) => panic!("the tiled Q4_K engine must refuse an NVFP4 target"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    assert!(msg.contains("per-tensor `.scale`"), "unexpected error: {msg}");
    Ok(())
}

/// Verifies zero-sync depth-seeded `T > 0` sampled tree verification (Tree-16, Tree-32, Tree-64)
/// and `LUNATIC_GLIMMER_TREE_{BETA0,BETA_DEEP,GAMMA}` calibration (including explicit `0.0` beta).
#[test]
fn glimmer_tree16_tree32_tree64_sampled_and_beta_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_tree16_tree32_tree64_sampled_and_beta_parity: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping glimmer_tree16_tree32_tree64_sampled_and_beta_parity: requires sm_120+");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let tgt_p = tmp.path().join("glimmer_tsamp.gguf");
    let tgt_qsc_p = tmp.path().join("glimmer_tsamp.qsc");
    let df_p = tmp.path().join("dflash_tsamp.gguf");
    let df_qsc_p = tmp.path().join("dflash_tsamp.qsc");

    let sample_cfg = CudaSampleCfg {
        temp: 0.6,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let seed = 42_042u64;
    let prompt: Vec<u32> = (0..36u32).map(|i| (i * 5 + 3) % 200).collect(); // len 36 > n_swa=32

    // Baseline target to get exact 24-token seeded T=0.6 sequence
    write_controlled_markov_pair(&tgt_p, &df_p, 256, &[], -15.0, &[], &[], [0.0; 4])?;
    let g0 = Gguf::open(&tgt_p)?;
    sidecar::build(&g0, &tgt_qsc_p, 4096)?;
    let sc0 = Sidecar::open(&tgt_qsc_p)?;
    let (plain_sampled, ref_follow) = {
        unsafe { std::env::set_var("LUNATIC_SUFFIX", "0") };
        let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
        let mut plain = GlimmerCuda::open_default(&g0, &sc0, 256, 64, true, None, 0, Some(0))?;
        let (ids, st) = plain.generate_stream(&prompt, 24, Some((&sample_cfg, seed)), &mut |_| true)?;
        assert_eq!(st.drafted, 0);
        let follow = plain.step_m1(*ids.last().unwrap(), plain.pos())?;
        (ids, follow)
    };
    assert_eq!(plain_sampled.len(), 24);
    drop(sc0);
    drop(g0);

    // Place `plain_sampled[1]` at physical node `>= 16` via 14 decoys + 1 sharp depth-2 decoy `d[0] -> d[1]`,
    // and `plain_sampled[2]` as a sharp child of `plain_sampled[1]` (`+12.0` transition).
    let used: HashSet<u32> = plain_sampled.iter().copied().collect();
    let decoys: Vec<u32> = (20u32..240).filter(|t| !used.contains(t)).take(14).collect();
    let (t0, t1, t2) = (plain_sampled[0], plain_sampled[1], plain_sampled[2]);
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
    write_controlled_markov_pair(&tgt_p, &df_p, 256, &unary, -2.0, &preds, &succs, [0.0; 4])?;
    let g = Gguf::open(&tgt_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&g, &tgt_qsc_p, 4096)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let sc = Sidecar::open(&tgt_qsc_p)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    // 1. Check explicit `BETA_DEEP=0.0` vs `1.0` actually alters the proposed tree (not silently 1.0!)
    {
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
        let mut blk_b1 = Vec::new();
        let mut par_b1 = vec![0u32; 32];
        let mut blk_b0 = Vec::new();
        let mut par_b0 = vec![0u32; 32];
        {
            unsafe {
                std::env::set_var("LUNATIC_GLIMMER_TREE_BETA0", "1.0");
                std::env::set_var("LUNATIC_GLIMMER_TREE_BETA_DEEP", "1.0");
                std::env::set_var("LUNATIC_GLIMMER_TREE_TEMP", "1.0");
            }
            let _g0 = EnvVarGuard("LUNATIC_GLIMMER_TREE_BETA0");
            let _g1 = EnvVarGuard("LUNATIC_GLIMMER_TREE_BETA_DEEP");
            let _g2 = EnvVarGuard("LUNATIC_GLIMMER_TREE_TEMP");
            df2.enqueue_propose_tree_block(
                &kernels, &stream, &embed_w, &w_out, t0, prompt.len(), 32,
                d_dst_toks.ptr(), d_dst_frame.ptr(),
            )?;
            stream.synchronize()?;
            df2.read_proposed_tree(32, &mut blk_b1, &mut par_b1)?;
        }
        {
            unsafe {
                std::env::set_var("LUNATIC_GLIMMER_TREE_BETA0", "1.0");
                std::env::set_var("LUNATIC_GLIMMER_TREE_BETA_DEEP", "0.0");
                std::env::set_var("LUNATIC_GLIMMER_TREE_TEMP", "1.0");
            }
            let _g0 = EnvVarGuard("LUNATIC_GLIMMER_TREE_BETA0");
            let _g1 = EnvVarGuard("LUNATIC_GLIMMER_TREE_BETA_DEEP");
            let _g2 = EnvVarGuard("LUNATIC_GLIMMER_TREE_TEMP");
            df2.enqueue_propose_tree_block(
                &kernels, &stream, &embed_w, &w_out, t0, prompt.len(), 32,
                d_dst_toks.ptr(), d_dst_frame.ptr(),
            )?;
            stream.synchronize()?;
            df2.read_proposed_tree(32, &mut blk_b0, &mut par_b0)?;
        }
        assert_ne!(
            (&blk_b1, &par_b1),
            (&blk_b0, &par_b0),
            "BETA_DEEP=0.0 must alter the proposed tree vs BETA_DEEP=1.0"
        );
    }

    // 2. Verify T=0.6 seeded exact 24/24 parity across TREE=0 (linear), 16, 32, 64, and calibrated beta/gamma;
    //    and confirm TREE=32 catches `t1` (placed at physical node >= 16) + `t2` on round 1!
    unsafe {
        std::env::set_var("LUNATIC_SUFFIX", "0");
        std::env::set_var("LUNATIC_GLIMMER_TREE_TEMP", "1.0");
    }
    let _g_suf = EnvVarGuard("LUNATIC_SUFFIX");
    let _g_tt = EnvVarGuard("LUNATIC_GLIMMER_TREE_TEMP");

    let mut acc_linear = 0usize;
    let mut acc_tree16 = 0usize;
    let mut acc_tree32 = 0usize;
    for &(tree_env, b0, bd, gam) in &[
        ("0", "1.0", "1.0", "1.0"),
        ("16", "1.0", "1.0", "1.0"),
        ("32", "1.0", "1.0", "1.0"),
        ("64", "1.0", "1.0", "1.0"),
        ("32", "0.5", "0.5", "0.9"),
        ("32", "0.0", "0.0", "1.0"),
    ] {
        unsafe {
            std::env::set_var("LUNATIC_GLIMMER_TREE", tree_env);
            std::env::set_var("LUNATIC_GLIMMER_TREE_BETA0", b0);
            std::env::set_var("LUNATIC_GLIMMER_TREE_BETA_DEEP", bd);
            std::env::set_var("LUNATIC_GLIMMER_TREE_GAMMA", gam);
        }
        let _gt = EnvVarGuard("LUNATIC_GLIMMER_TREE");
        let _gb0 = EnvVarGuard("LUNATIC_GLIMMER_TREE_BETA0");
        let _gbd = EnvVarGuard("LUNATIC_GLIMMER_TREE_BETA_DEEP");
        let _gg = EnvVarGuard("LUNATIC_GLIMMER_TREE_GAMMA");

        let mut eng = GlimmerCuda::open_default(&g, &sc, 256, 64, true, Some((&dg, &dsc)), 15, Some(0))?;
        let (got, st) = eng.generate_stream(&prompt, 24, Some((&sample_cfg, seed)), &mut |_| true)?;
        let follow = eng.step_m1(*got.last().unwrap(), eng.pos())?;
        assert_eq!(
            got, plain_sampled,
            "T=0.6 seeded 24/24 parity failed for TREE={tree_env} beta=({b0},{bd}) gamma={gam}"
        );
        assert_eq!(
            follow, ref_follow,
            "post-compaction step_m1 diverged for TREE={tree_env} beta=({b0},{bd}) gamma={gam}"
        );
        if tree_env == "0" {
            acc_linear = st.accepted;
        } else if tree_env == "16" {
            acc_tree16 = st.accepted;
        } else if tree_env == "32" && b0 == "1.0" {
            acc_tree32 = st.accepted;
        }
    }
    assert!(
        acc_tree32 >= 2 && acc_tree32 > acc_linear && acc_tree32 > acc_tree16,
        "sampled Tree-32 must accept >=2 tokens from slot >= 16 missed by linear/Tree-16: tree32={acc_tree32} tree16={acc_tree16} linear={acc_linear}"
    );
    Ok(())
}

/// Bit-exact CPU-oracle parity for `Q8_0` global KV (`34` u32s/head) tree compaction in both
/// single-slot `gl_commit_path` (`f0 = 1.0`) and multi-slot `gl_commit_path_paged_batched`
/// (`f0 = 1.0`, straddling a 256-token page boundary + SWA ring wrap). Runs on every `sm_86+` GPU.
#[test]
fn gl_commit_path_glob_q8_and_paged_match_cpu_oracle() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping gl_commit_path_glob_q8_and_paged_match_cpu_oracle: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    ctx.bind()?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let n_swa_l = 2usize;
    let n_glob_l = 2usize;
    let n_layer = n_swa_l + n_glob_l;
    let nkv = 2usize;
    let swa_ring_len = 64usize;
    let ctx_cap = 128usize;
    let swa_stride = 2 * nkv * 64; // u32s/tok
    let glob_stride = 2 * nkv * 34; // Q8_0 u32s/tok
    let tap_u4 = 64usize; // 64 uint4s = 256 u32s per tap row

    // 1. Single-slot `gl_commit_path` with `f0 = 1.0` (`glob_q8`) + SWA wrap at pos = 58
    let pos = 58usize;
    let path = [0usize, 2, 5, 7, 11, 14];
    let count = path.len();
    let mut h_swa: Vec<u32> = (0..(n_swa_l * swa_ring_len * swa_stride) as u32)
        .map(|i| i.wrapping_mul(2654435761).wrapping_add(17))
        .collect();
    let mut h_glob: Vec<u32> = (0..(n_glob_l * ctx_cap * glob_stride) as u32)
        .map(|i| i.wrapping_mul(2246822519).wrapping_add(91))
        .collect();
    let mut h_taps: Vec<u32> = (0..(16 * tap_u4 * 4) as u32)
        .map(|i| i.wrapping_mul(3266489917).wrapping_add(3))
        .collect();
    let mut exp_swa = h_swa.clone();
    let mut exp_glob = h_glob.clone();
    let mut exp_taps = h_taps.clone();
    for l in 0..n_swa_l {
        let base = l * swa_ring_len * swa_stride;
        let snap = exp_swa[base..base + swa_ring_len * swa_stride].to_vec();
        for (r, &src) in path.iter().enumerate() {
            let in_r = (pos + src) % swa_ring_len;
            let out_r = (pos + r) % swa_ring_len;
            exp_swa[base + out_r * swa_stride..base + (out_r + 1) * swa_stride]
                .copy_from_slice(&snap[in_r * swa_stride..(in_r + 1) * swa_stride]);
        }
    }
    for l in 0..n_glob_l {
        let base = l * ctx_cap * glob_stride;
        let snap = exp_glob[base..base + ctx_cap * glob_stride].to_vec();
        for (r, &src) in path.iter().enumerate() {
            let in_r = pos + src;
            let out_r = pos + r;
            exp_glob[base + out_r * glob_stride..base + (out_r + 1) * glob_stride]
                .copy_from_slice(&snap[in_r * glob_stride..(in_r + 1) * glob_stride]);
        }
    }
    {
        let snap = exp_taps.clone();
        let row_u32 = tap_u4 * 4;
        for (r, &src) in path.iter().enumerate() {
            exp_taps[r * row_u32..(r + 1) * row_u32]
                .copy_from_slice(&snap[src * row_u32..(src + 1) * row_u32]);
        }
    }

    let d_swa = cuda::runtime::DeviceBuffer::alloc(&ctx, h_swa.len() * 4)?;
    let d_glob = cuda::runtime::DeviceBuffer::alloc(&ctx, h_glob.len() * 4)?;
    let d_taps = cuda::runtime::DeviceBuffer::alloc(&ctx, h_taps.len() * 4)?;
    d_swa.write(0, bytemuck::cast_slice(&h_swa))?;
    d_glob.write(0, bytemuck::cast_slice(&h_glob))?;
    d_taps.write(0, bytemuck::cast_slice(&h_taps))?;
    let mut packed_lo = 0u64;
    for (r, &src) in path.iter().enumerate() {
        packed_lo |= ((src as u64) & 15) << (4 * r);
    }
    let mut args = cuda::params::AsrOpArgs {
        b0: d_swa.ptr(),
        b1: d_glob.ptr(),
        b2: d_taps.ptr(),
        b3: packed_lo,
        b4: nkv as u64,
        b5: tap_u4 as u64,
        b6: 0,
        a0: pos as u32,
        a1: count as u32,
        a2: n_swa_l as u32,
        a3: n_layer as u32,
        a4: swa_ring_len as u32,
        a5: ctx_cap as u32,
        f0: 1.0,
        ..Default::default()
    };
    let grid = (n_layer * nkv + tap_u4.div_ceil(32)) as u32;
    unsafe {
        kernels.launch("gl_commit_path", &cuda::runtime::LaunchConfig::new([grid, 1, 1], [512, 1, 1], &stream), &mut args)?;
    }
    stream.synchronize()?;
    d_swa.read(0, bytemuck::cast_slice_mut(&mut h_swa))?;
    d_glob.read(0, bytemuck::cast_slice_mut(&mut h_glob))?;
    d_taps.read(0, bytemuck::cast_slice_mut(&mut h_taps))?;
    assert_eq!(h_swa, exp_swa, "single-slot SWA compaction mismatch");
    assert_eq!(h_glob, exp_glob, "single-slot Q8_0 global KV compaction mismatch");
    assert_eq!(h_taps, exp_taps, "single-slot taps compaction mismatch");

    // 2. Multi-slot `gl_commit_path_paged_batched` with `f0 = 1.0` (`glob_q8`), crossing 256-tok page boundary!
    let n_slots = 2usize;
    let n_pages = 4usize;
    let max_pages = 2usize;
    let p_pos = 250usize; // path[0..6] spans 250..264 -> pages 0 and 1!
    let slot_id = 1usize;
    let page_table: [i32; 4] = [0, 1, 3, 2]; // slot 1 -> logical page 0 is phys 3, logical page 1 is phys 2
    let mut hp_swa: Vec<u32> = (0..(n_slots * n_swa_l * swa_ring_len * swa_stride) as u32)
        .map(|i| i.wrapping_mul(1664525).wrapping_add(1013904223))
        .collect();
    let mut hp_glob: Vec<u32> = (0..(n_pages * n_glob_l * 256 * glob_stride) as u32)
        .map(|i| i.wrapping_mul(1103515245).wrapping_add(12345))
        .collect();
    let mut exp_p_swa = hp_swa.clone();
    let mut exp_p_glob = hp_glob.clone();
    for l in 0..n_swa_l {
        let base = (slot_id * n_swa_l + l) * swa_ring_len * swa_stride;
        let snap = exp_p_swa[base..base + swa_ring_len * swa_stride].to_vec();
        for (r, &src) in path.iter().enumerate() {
            let in_r = (p_pos + src) % swa_ring_len;
            let out_r = (p_pos + r) % swa_ring_len;
            exp_p_swa[base + out_r * swa_stride..base + (out_r + 1) * swa_stride]
                .copy_from_slice(&snap[in_r * swa_stride..(in_r + 1) * swa_stride]);
        }
    }
    {
        let snap = exp_p_glob.clone();
        for l in 0..n_glob_l {
            for (r, &src) in path.iter().enumerate() {
                let in_p = p_pos + src;
                let out_p = p_pos + r;
                let in_pg = page_table[slot_id * max_pages + (in_p >> 8)] as usize;
                let out_pg = page_table[slot_id * max_pages + (out_p >> 8)] as usize;
                let in_off = ((in_pg * n_glob_l + l) * 256 + (in_p & 255)) * glob_stride;
                let out_off = ((out_pg * n_glob_l + l) * 256 + (out_p & 255)) * glob_stride;
                exp_p_glob[out_off..out_off + glob_stride]
                    .copy_from_slice(&snap[in_off..in_off + glob_stride]);
            }
        }
    }
    let d_pswa = cuda::runtime::DeviceBuffer::alloc(&ctx, hp_swa.len() * 4)?;
    let d_pglob = cuda::runtime::DeviceBuffer::alloc(&ctx, hp_glob.len() * 4)?;
    let d_pt = cuda::runtime::DeviceBuffer::alloc(&ctx, page_table.len() * 4)?;
    let rec = cuda::params::GlimmerPagedTreeCompactRec {
        slot_id: slot_id as i32,
        p0: p_pos as i32,
        count: count as i32,
        _pad: 0,
        packed_lo,
        packed_hi: 0,
    };
    let d_recs = cuda::runtime::DeviceBuffer::alloc(&ctx, std::mem::size_of::<cuda::params::GlimmerPagedTreeCompactRec>())?;
    d_pswa.write(0, bytemuck::cast_slice(&hp_swa))?;
    d_pglob.write(0, bytemuck::cast_slice(&hp_glob))?;
    d_pt.write(0, bytemuck::cast_slice(&page_table))?;
    d_recs.write(0, bytemuck::bytes_of(&rec))?;
    let mut ca = cuda::params::GlimmerDf2Args {
        p0: d_pswa.ptr(),
        p1: d_pglob.ptr(),
        p2: d_pt.ptr(),
        p3: d_recs.ptr(),
        i0: 1,
        i1: n_swa_l as i32,
        i2: n_glob_l as i32,
        i3: nkv as i32,
        i4: swa_ring_len as i32,
        i5: max_pages as i32,
        f0: 1.0,
        ..Default::default()
    };
    unsafe {
        kernels.launch(
            "gl_commit_path_paged_batched",
            &cuda::runtime::LaunchConfig::new([(n_layer * nkv) as u32, 1, 1], [512, 1, 1], &stream),
            &mut ca,
        )?;
    }
    stream.synchronize()?;
    d_pswa.read(0, bytemuck::cast_slice_mut(&mut hp_swa))?;
    d_pglob.read(0, bytemuck::cast_slice_mut(&mut hp_glob))?;
    assert_eq!(hp_swa, exp_p_swa, "paged SWA compaction mismatch");
    assert_eq!(hp_glob, exp_p_glob, "paged Q8_0 global KV compaction across page boundary mismatch");
    Ok(())
}

fn open_toy_dflash(kernels: &Kernels, ctx: &Context, tmp: &std::path::Path, block_size: u32, top_k: u32) -> Result<(DFlashCuda, QscLinear, Gguf)> {
    let tgt_p = tmp.join("tgt.gguf");
    write_glimmer_gguf(&tgt_p, 8, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
    let df_p = tmp.join("df.gguf");
    common::write_toy_dflash2_selector(&df_p, 5, 256, 512, 32, 8, 128, 64, 512, &[1, 3, 5, 7, 8], Canonical::Nvfp4, block_size, top_k)?;
    let tgt_qsc = tmp.join("tgt.qsc");
    let g_tgt = Gguf::open(&tgt_p)?;
    sidecar::build(&g_tgt, &tgt_qsc, 4096)?;
    let sc_tgt = sidecar::Sidecar::open(&tgt_qsc)?;
    let g_df = Gguf::open(&df_p)?;
    let df_qsc = tmp.join("df.qsc");
    sidecar::build(&g_df, &df_qsc, 4096)?;
    let lm_head = cuda::qsc_cuda::QscLinear::upload_full(ctx, &sc_tgt, "output.weight", None, false)?;
    let df = DFlashCuda::open_from_path_with_tree(ctx, &df_p, &g_tgt, &sc_tgt, 512, 1024, 64, None)?;
    let _ = kernels;
    Ok((df, lm_head, g_tgt))
}

#[test]
fn selector_tree_emits_up_to_16_nodes_within_depth_cap() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let (mut df, lm_head, g_tgt) = open_toy_dflash(&kernels, &ctx, tmp.path(), 8, 16)?;
    let (prop8, par8) = df.propose_block_tree(&kernels, &stream, Some(&g_tgt), &lm_head, 7, None, 0, 8)?;
    assert_eq!(prop8.tokens.len() + 1, 8, "requesting 8 tree nodes yields 8 nodes");
    let _ = par8.expect("selector drafter returns parents");
    let (prop, parents) = df.propose_block_tree(&kernels, &stream, Some(&g_tgt), &lm_head, 7, None, 0, 16)?;
    let parents = parents.expect("selector drafter returns parents");
    let n = prop.tokens.len() + 1;
    assert!(n == 16, "a block_size-8 selector tree with top_k 16 fills 16 nodes (got {n})");
    let mut depth = [0u32; 16];
    let mut max_d = 0u32;
    for i in 1..n {
        let p = parents[i] as usize;
        assert!(p < i, "node {i} parent {p} must precede it (DFS order)");
        depth[i] = depth[p] + 1;
        max_d = max_d.max(depth[i]);
        assert!(depth[i] <= 7, "depth {} exceeds block_size - 1", depth[i]);
    }
    assert!(prop.tokens.iter().any(|&t| t != 0), "nodes 8..15 must not be stale zero tokens");
    assert!(max_d >= 2, "tree should grow past depth 1 (got max_d={max_d})");
    Ok(())
}

#[test]
fn selector_tree_exhaustion_yields_fewer_valid_nodes() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let (mut df, lm_head, g_tgt) = open_toy_dflash(&kernels, &ctx, tmp.path(), 8, 2)?;
    let (prop, parents) = df.propose_block_tree(&kernels, &stream, Some(&g_tgt), &lm_head, 7, None, 0, 16)?;
    let parents = parents.expect("selector drafter returns parents");
    let n = prop.tokens.len() + 1;
    assert!((2..=16).contains(&n), "nodes {n}");
    for i in 1..n {
        let p = parents[i] as usize;
        assert!(p < i, "node {i}: parent {p} must be a valid earlier node (no garbage nodes after frontier exhaustion)");
    }
    Ok(())
}

#[test]
fn glimmer_cluster_rdma_tp2_general_and_q4k_parity() -> Result<()> {
    if !has_cuda_gpu()
        || cuda::rdma::IbvLib::load().is_err()
        || cuda::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
    {
        eprintln!("[skip] glimmer_cluster_rdma_tp2_general_and_q4k_parity: no CUDA/RoCEv2");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let n_layer = 4u32;
    let n_embd = 256u32;
    let n_ff = 512u32;
    let n_head = 32u32;
    let n_kv = 2u32;
    let head_dim = 128u32;
    let n_swa = 32u32;
    let vocab = 512u32;
    let prompt: Vec<u32> = vec![5, 11, 23, 37, 53, 71, 89, 101];

    // 1. General GlimmerCuda (NVFP4 + DFlash-2 Tree + sampled + eval_logits_batch) over RDMA TP=2.
    {
        let gguf_path = tmp.path().join("toy_glimmer_nvfp4_cluster.gguf");
        let df_path = tmp.path().join("toy_glimmer_dflash2_cluster.gguf");
        write_glimmer_gguf(
            &gguf_path, n_layer, n_embd, n_ff, n_head, n_kv, head_dim, n_swa, vocab, Canonical::Nvfp4, false,
        )?;
        write_glimmer_dflash2_gguf(
            &df_path, 2, n_embd, n_ff, n_head, 8, head_dim, n_swa, vocab, &[0, 2], Canonical::Q8,
        )?;
        let g = Gguf::open(&gguf_path)?;
        let sc_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = Sidecar::open(&sc_path)?;
        let dg = Gguf::open(&df_path)?;
        let dsc_path = df_path.with_extension("qsc");
        sidecar::build(&dg, &dsc_path, 4096)?;
        let dsc = Sidecar::open(&dsc_path)?;

        let mut tp1 = GlimmerCuda::open_with_tp(&g, &sc, 256, 64, true, None, 0, 1, Some("0"))?;
        let (l1, _) = tp1.eval_logits(&prompt)?;
        let bat1 = tp1.eval_logits_batch(&prompt[..4], &[&prompt[4..6], &prompt[6..8]])?;
        tp1.reset()?;
        let (ref_gen, _) = tp1.generate_stream(&prompt, 12, None, &mut |_| true)?;
        drop(tp1);

        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let worker = std::thread::spawn(move || {
            cuda::engine::run_cluster_worker_with_listener(listener, true, 0)
        });
        let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
        let mut eng = GlimmerCuda::open_cluster(
            &peer,
            &gguf_path,
            false,
            &g,
            &sc,
            256,
            64,
            true,
            Some((&dg, &dsc)),
            15,
            Some(0),
        )?;
        assert!(eng.is_cluster());

        let (l2, _) = eng.eval_logits(&prompt)?;
        let cos = {
            let dot: f64 = l1.iter().zip(&l2).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let n2: f64 = l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (n1 * n2)
        };
        assert!(cos > 0.999, "GlimmerCuda cluster eval_logits cos={cos:.6}");

        let bat2 = eng.eval_logits_batch(&prompt[..4], &[&prompt[4..6], &prompt[6..8]])?;
        assert_eq!(bat2.len(), 2);
        for q in 0..2 {
            let c: f64 = {
                let dot: f64 = bat1[q].iter().zip(&bat2[q]).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                let n1: f64 = bat1[q].iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
                let n2: f64 = bat2[q].iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
                dot / (n1 * n2)
            };
            assert!(c > 0.999, "GlimmerCuda cluster eval_logits_batch[{q}] cos={c:.6}");
        }

        // Greedy DFlash-2 Tree decode over RDMA TP=2
        eng.reset()?;
        let (df_gen, st_df) = eng.generate_stream(&prompt, 12, None, &mut |_| true)?;
        assert_eq!(df_gen.len(), 12);
        assert!(st_df.drafted > 0, "GlimmerCuda cluster DFlash-2 must draft tokens");
        // Verify plain M=1 greedy matches DFlash-2 tree greedy on the same cluster engine!
        eng.set_n_draft(0);
        eng.reset()?;
        let (plain_gen, _) = eng.generate_stream(&prompt, 12, None, &mut |_| true)?;
        assert_eq!(df_gen, plain_gen, "GlimmerCuda cluster DFlash-2 tree vs plain M=1 mismatch");
        assert_eq!(plain_gen[0], ref_gen[0], "GlimmerCuda cluster first token mismatch vs TP=1");

        // Sampled replay determinism over RDMA TP=2 (exercises GlVocabGather::ClusterMaster/Worker)
        let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 32, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        eng.reset()?;
        let (sa, _) = eng.generate_stream(&prompt, 8, Some((&scfg, 42)), &mut |_| true)?;
        eng.reset()?;
        let (sb, _) = eng.generate_stream(&prompt, 8, Some((&scfg, 42)), &mut |_| true)?;
        assert_eq!(sa, sb, "GlimmerCuda cluster sampled replay diverged");

        eng.shutdown_cluster();
        drop(eng);
        worker.join().expect("glimmer general worker join")?;
    }

    // 2. TpNGlimmer (Q4_K + multimodal PrefillChunkMm forwarding + eval_logits_batch) over RDMA TP=2.
    {
        let gguf_path = tmp.path().join("toy_glimmer_q4k_cluster.gguf");
        write_glimmer_gguf(
            &gguf_path, n_layer, n_embd, n_ff, n_head, n_kv, head_dim, n_swa, vocab, Canonical::Q4K, false,
        )?;
        let g = std::sync::Arc::new(Gguf::open(&gguf_path)?);
        let sc_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = Sidecar::open(&sc_path)?;

        let mut tp1 = cuda::glimmer_q4k::GlimmerQ4kCuda::open(
            Device::get(0)?, std::sync::Arc::clone(&g), &sc, 256, 64, None,
        )?;
        let (l1, _) = tp1.eval_logits(&prompt)?;
        let mm_emb: Vec<f32> = (0..2 * n_embd as usize)
            .map(|i| ((i * 19 + 3) % 131) as f32 * 0.01 - 0.6)
            .collect();
        let img = model::vision::EncodedImage {
            n_tokens: 2,
            nx: 2,
            ny: 1,
            is_mrope: false,
            encode_ms: 0.0,
            embds: mm_emb.clone(),
        };
        let segs = [
            model::vision::InputSegment::Text(&prompt[..3]),
            model::vision::InputSegment::Image(&img),
            model::vision::InputSegment::Text(&prompt[3..6]),
        ];
        tp1.reset()?;
        let (mm_l1, _) = tp1.eval_logits_mm(&segs)?;
        drop(tp1);

        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let worker = std::thread::spawn(move || {
            cuda::engine::run_cluster_worker_with_listener(listener, true, 0)
        });
        let peer = cuda::cluster::PeerSpec::Direct { addr: addr.to_string() };
        let mut eng = cuda::glimmer_q4k::TpNGlimmer::open_cluster(
            Device::get(0)?,
            std::sync::Arc::clone(&g),
            &sc_path,
            256,
            64,
            None,
            &peer,
        )?;
        assert!(eng.is_cluster());

        let (l2, _) = eng.eval_logits(&prompt)?;
        let cos = {
            let dot: f64 = l1.iter().zip(&l2).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let n1: f64 = l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let n2: f64 = l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (n1 * n2)
        };
        assert!(cos > 0.999, "TpNGlimmer cluster eval_logits cos={cos:.6}");

        // Multimodal PrefillChunkMm embedding blob forwarding over ClusterConn!
        eng.reset()?;
        let (mm_l2, _) = eng.eval_logits_mm(&segs)?;
        let mm_cos = {
            let dot: f64 = mm_l1.iter().zip(&mm_l2).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
            let n1: f64 = mm_l1.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let n2: f64 = mm_l2.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            dot / (n1 * n2)
        };
        assert!(mm_cos > 0.999, "TpNGlimmer cluster eval_logits_mm cos={mm_cos:.6}");

        // Sampled replay determinism on TpNGlimmer cluster
        let scfg = cuda::CudaSampleCfg { temp: 0.6, top_k: 32, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        eng.reset()?;
        let mut sa = Vec::new();
        let _ = eng.generate_stream(&prompt, 8, Some((&scfg, 42)), &mut |t| { sa.push(t); true })?;
        eng.reset()?;
        let mut sb = Vec::new();
        let _ = eng.generate_stream(&prompt, 8, Some((&scfg, 42)), &mut |t| { sb.push(t); true })?;
        assert_eq!(sa, sb, "TpNGlimmer cluster sampled replay diverged");

        eng.shutdown_cluster();
        drop(eng);
        worker.join().expect("glimmer q4k worker join")?;
    }

    Ok(())
}
