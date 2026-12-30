#![cfg(feature = "cuda")]

mod common;

use anyhow::Result;
use common::finite_quant_blocks;
use cuda::glimmer::GlimmerCuda;
use cuda::runner::CudaSampleCfg;
use cuda::runtime::{cubin_kernel_names, has_cuda_gpu, Device, Sm};
use gguf::Gguf;
use quant::Canonical;
use sidecar::Sidecar;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct ScopedEnvVar(&'static str);

impl ScopedEnvVar {
    fn set(key: &'static str, val: &str) -> Self {
        unsafe { std::env::set_var(key, val) };
        Self(key)
    }
}

impl Drop for ScopedEnvVar {
    fn drop(&mut self) {
        unsafe { std::env::remove_var(self.0) };
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    put_str(out, k);
    out.extend_from_slice(&8u32.to_le_bytes());
    put_str(v_out(out), v);
}

#[inline]
fn v_out(out: &mut Vec<u8>) -> &mut Vec<u8> {
    out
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

fn put_kv_bool(out: &mut Vec<u8>, k: &str, v: bool) {
    put_str(out, k);
    out.extend_from_slice(&7u32.to_le_bytes());
    out.push(u8::from(v));
}

fn put_kv_u32_arr(out: &mut Vec<u8>, k: &str, vals: &[u32]) {
    put_str(out, k);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn bf16_bytes(n: usize, seed: u64, span: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    let mut s = seed ^ 0x517C_C1B7_2722_0A95;
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        out.extend_from_slice(&half::bf16::from_f32(u * span).to_bits().to_le_bytes());
    }
    out
}

fn f32_bytes(n: usize, seed: u64, base: f32, span: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
        out.extend_from_slice(&(base + u * span).to_le_bytes());
    }
    out
}

fn realistic_quant_blocks(c: Canonical, nb: usize, seed: u64) -> Vec<u8> {
    let mut data = finite_quant_blocks(c, nb, seed);
    if c == Canonical::Q8 {
        // Keep `Q8_0` (`d * int8[-128..127]`) in realistic `1/sqrt(H)` range `[-0.25, 0.25]`
        // instead of `±4.0` saturating `20 * tanh(x / 20)` to `±20.0` flat asymptotes.
        let d_bits = half::f16::from_f32(1.0 / 512.0).to_bits().to_le_bytes();
        for blk in data.chunks_exact_mut(c.block_bytes() as usize) {
            blk[0..2].copy_from_slice(&d_bits);
        }
    }
    data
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

#[allow(clippy::too_many_arguments)]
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
    let is_swa: Vec<bool> = (0..n_layer as usize).map(|i| i % 2 == 0).collect();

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
        let ty = ggml_type_id(c);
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

    tensors.push((
        "token_embd.weight".into(),
        vec![n_embd as u64, vocab as u64],
        ggml_type_id(Canonical::Q8),
        finite_quant_blocks(Canonical::Q8, (n_embd as usize / 32) * vocab as usize, 101),
    ));
    let out_sc = if canon == Canonical::Nvfp4 { Some(1.15e-4) } else { None };
    push_q(&mut tensors, "output", n_embd, vocab, canon, out_sc, None, 202);
    tensors.push((
        "output_norm.weight".into(),
        vec![n_embd as u64],
        0,
        f32_bytes(n_embd as usize, 303, 1.0, 0.15),
    ));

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
                (
                    Some(base_attn_sc),
                    Some(base_attn_sc),
                    Some(base_attn_sc),
                    Some(base_attn_sc),
                    Some(base_attn_sc),
                )
            }
        } else {
            (None, None, None, None, None)
        };
        let base_ff_sc = 8.2e-5 + (l as f32) * 1e-6;
        let (sfg, sfu, sfd, isc) = if canon == Canonical::Nvfp4 {
            if distinct_scales {
                (
                    Some(base_ff_sc),
                    Some(base_ff_sc * 1.25),
                    Some(base_ff_sc * 1.4),
                    Some(0.05),
                )
            } else {
                (Some(base_ff_sc), Some(base_ff_sc), Some(base_ff_sc * 1.4), Some(0.05))
            }
        } else {
            (None, None, None, None)
        };

        let sl = (l as u64 + 1) * 1000;
        tensors.push((
            format!("{p}.attn_norm.weight"),
            vec![n_embd as u64],
            0,
            f32_bytes(n_embd as usize, sl + 1, 1.0, 0.1),
        ));
        tensors.push((
            format!("{p}.post_attention_norm.weight"),
            vec![n_embd as u64],
            0,
            f32_bytes(n_embd as usize, sl + 2, 0.5, 0.05),
        ));
        tensors.push((
            format!("{p}.ffn_norm.weight"),
            vec![n_embd as u64],
            0,
            f32_bytes(n_embd as usize, sl + 3, 1.0, 0.1),
        ));
        tensors.push((
            format!("{p}.post_ffw_norm.weight"),
            vec![n_embd as u64],
            0,
            f32_bytes(n_embd as usize, sl + 4, 0.5, 0.05),
        ));
        tensors.push((
            format!("{p}.attn_q_norm.weight"),
            vec![head_dim as u64],
            0,
            f32_bytes(head_dim as usize, sl + 5, 1.0, 0.1),
        ));
        tensors.push((
            format!("{p}.attn_k_norm.weight"),
            vec![head_dim as u64],
            0,
            f32_bytes(head_dim as usize, sl + 6, 1.0, 0.1),
        ));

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

fn make_prompt(len: usize, seed: u32, vocab: u32) -> Vec<u32> {
    (0..len)
        .map(|i| ((i as u32).wrapping_mul(37).wrapping_add(seed.wrapping_mul(97)) % (vocab - 8)) + 1)
        .collect()
}

fn run_single_slot_greedy(eng: &mut GlimmerCuda, prompt: &[u32], n_gen: usize) -> Result<Vec<u32>> {
    eng.reset()?;
    let mut out = Vec::with_capacity(n_gen);
    let mut cur = eng.prefill(prompt)?;
    out.push(cur);
    for step in 0..n_gen.saturating_sub(1) {
        cur = eng.step_m1(cur, prompt.len() + step)?;
        out.push(cur);
    }
    Ok(out)
}

fn run_multislot_batch(
    eng: &mut GlimmerCuda,
    slots: &[usize],
    prompts: &[Vec<u32>],
    samples: &[Option<(CudaSampleCfg, u64)>],
    n_gen: usize,
) -> Result<Vec<Vec<u32>>> {
    const BATCH_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;
    for &sl in slots {
        eng.reset_seq_slot(sl)?;
    }
    let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = slots
        .iter()
        .zip(prompts.iter())
        .zip(samples.iter())
        .map(|((&sl, p), &samp)| (sl, p.as_slice(), samp))
        .collect();
    let first = eng.prefill_ragged_slots(&reqs)?;
    assert_eq!(first.len(), slots.len());
    let mut outs: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut cur_toks = first;
    let mut cur_pos: Vec<usize> = prompts.iter().map(Vec::len).collect();
    let mut cur_samples: Vec<Option<(CudaSampleCfg, u64)>> = samples
        .iter()
        .map(|s| s.map(|(cfg, seed)| (cfg, seed.wrapping_add(BATCH_SEED_STEP))))
        .collect();

    for _ in 0..n_gen.saturating_sub(1) {
        let next = eng.step_batched_slots(slots, &cur_toks, &cur_pos, &cur_samples)?;
        assert_eq!(next.len(), slots.len());
        for i in 0..slots.len() {
            outs[i].push(next[i]);
            cur_toks[i] = next[i];
            cur_pos[i] += 1;
            if let Some((_, ref mut sd)) = cur_samples[i] {
                *sd = sd.wrapping_add(BATCH_SEED_STEP);
            }
        }
    }
    Ok(outs)
}

#[test]
fn glimmer_paged_batched_cubins_embedded_for_each_build_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in [
            "gl_qk_norm_rope_kv_paged_batched",
            "gl_attn_paged_batched_gqa16_tc_part",
            "gl_df2_gather_bf16_rows",
            "gl_df2_kv_commit_paged_batched",
            "gl_df2_init_block_batched",
            "gl_df2_qkv_prep_batched",
            "gl_df2_attn_paged_tc_part",
            "gl_df2_attn_paged_reduce",
            "gl_df2_attn_paged_noncausal",
            "gl_df2_selector_tree_batched",
            "gl_commit_path_paged_batched",
        ] {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }
    Ok(())
}

/// Batched multi-slot decode (`M = #slots`) and single-slot decode (`M = 1`) share kernels only on
/// Blackwell (`has_nvfp4_hw()`, repacked NVFP4 for every `M`), where they are bit-identical. On
/// Ampere they use different kernels, so a token whose top-two logits sit within `NEAR_TIE` may
/// go either way; the toy checkpoints here have `~1e-4` margins almost everywhere. Off Blackwell,
/// each slot's greedy sequence must therefore match single-slot decoding except at near ties.
const NEAR_TIE: f32 = 1e-2;

fn cross_m_bit_exact() -> bool {
    Device::get(0).map(|d| d.sm().map(|sm| sm.has_nvfp4_hw()).unwrap_or(false)).unwrap_or(false)
}

fn top2_margin(logits: &[f32]) -> f32 {
    let mut sorted = logits.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted.first().zip(sorted.get(1)).map(|(a, b)| a - b).unwrap_or(f32::MAX)
}

fn single_slot_margins(eng: &mut GlimmerCuda, prompt: &[u32], ids: &[u32]) -> Result<Vec<f32>> {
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

fn assert_slots_match_single_slot(
    what: &str,
    out: &[Vec<u32>],
    expected: &[Vec<u32>],
    single: &mut GlimmerCuda,
    prompts: &[Vec<u32>],
) -> Result<()> {
    if cross_m_bit_exact() {
        assert_eq!(out, expected, "{what}: multi-slot greedy output != single-slot greedy");
        return Ok(());
    }
    assert_eq!(out.len(), expected.len(), "{what}: slot count");
    for (s, (got, want)) in out.iter().zip(expected).enumerate() {
        let margins = single_slot_margins(single, &prompts[s], want)?;
        let div = got.iter().zip(want).position(|(g, w)| g != w).unwrap_or(want.len());
        if div == want.len() && got.len() == want.len() {
            continue;
        }
        let m = margins.get(div).copied().unwrap_or(f32::MAX);
        assert!(
            m < NEAR_TIE,
            "{what}: slot {s} token {div} differs (multi-slot {:?}, single-slot {:?}) with a single-slot top-two margin of {m:.4e} >= {NEAR_TIE}: not a near tie",
            got.get(div),
            want.get(div)
        );
        eprintln!("{what}: slot {s} parts from single-slot decode at token {div} (top-two margin {m:.4e})");
    }
    Ok(())
}

#[test]
fn glimmer_multislot_paged_decode_matches_single_slot_and_is_slot_order_invariant() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_multislot_paged_decode_matches_single_slot_and_is_slot_order_invariant: no CUDA GPU");
        return Ok(());
    }

    let prompts = vec![
        make_prompt(19, 1, 512),
        make_prompt(145, 2, 512),
        make_prompt(520, 3, 512),
        make_prompt(710, 5, 512),
    ];
    let n_gen = 24usize;
    let fwd_slots = [0usize, 2, 5, 7];
    let rev_slots = [7usize, 5, 2, 0];

    for &(canon, kv_bf16) in &[
        (Canonical::Nvfp4, true),
        (Canonical::Nvfp4, false),
        (Canonical::Q4K, true),
        (Canonical::Q4K, false),
        (Canonical::Q8, true),
        (Canonical::Q8, false),
    ] {
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("glimmer_mslot.gguf");
        let qsc_p = tmp.path().join("glimmer_mslot.qsc");
        write_glimmer_gguf(&gguf_p, 4, 256, 512, 32, 2, 128, 64, 512, canon, false)?;
        let g = Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = Sidecar::open(&qsc_p)?;

        let mut single = GlimmerCuda::open_with_tp_and_slots(&g, &sc, 1024, 64, kv_bf16, None, 0, 1, Some("0"), 1)?;
        assert_eq!(single.num_slots(), 1);
        assert_eq!(single.slot_ctx_cap(), 1024);
        assert_eq!(single.free_global_kv_pages(), None);

        let expected: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| run_single_slot_greedy(&mut single, p, n_gen))
            .collect::<Result<_>>()?;

        let mut multi = GlimmerCuda::open_with_tp_and_slots(&g, &sc, 1024, 64, kv_bf16, None, 0, 1, Some("0"), 8)?;
        assert_eq!(multi.num_slots(), 8);
        assert_eq!(multi.slot_ctx_cap(), 1024);
        let (free0, total0) = multi.free_global_kv_pages().expect("mslot page pool");
        assert_eq!(free0, total0);
        assert!(total0 >= 12);

        let greedy_samples = [None, None, None, None];
        let fwd_out = run_multislot_batch(&mut multi, &fwd_slots, &prompts, &greedy_samples, n_gen)?;
        assert_slots_match_single_slot(
            &format!("{canon:?} kv_bf16={kv_bf16}: forward"),
            &fwd_out,
            &expected,
            &mut single,
            &prompts,
        )?;

        let rev_out = run_multislot_batch(&mut multi, &rev_slots, &prompts, &greedy_samples, n_gen)?;
        assert_eq!(
            rev_out, fwd_out,
            "{canon:?} kv_bf16={kv_bf16}: reversed slot assignment changed greedy tokens"
        );

        // Also verify mid-decode 256-token page boundary crossing (`250 -> 274` and `506 -> 530`) vs single-slot!
        let boundary_prompts = vec![make_prompt(250, 11, 512), make_prompt(506, 12, 512)];
        let boundary_exp: Vec<Vec<u32>> = boundary_prompts
            .iter()
            .map(|p| run_single_slot_greedy(&mut single, p, n_gen))
            .collect::<Result<_>>()?;
        let boundary_out = run_multislot_batch(&mut multi, &[1, 6], &boundary_prompts, &[None, None], n_gen)?;
        assert_slots_match_single_slot(
            &format!("{canon:?} kv_bf16={kv_bf16}: mid-decode 256-token page crossing"),
            &boundary_out,
            &boundary_exp,
            &mut single,
            &boundary_prompts,
        )?;

        // Also verify packed ragged short-prompt wave (`[7, 11, 5, 9]` = 32 tokens packed into 1 wave)!
        let short_prompts = vec![
            make_prompt(7, 31, 512),
            make_prompt(11, 32, 512),
            make_prompt(5, 33, 512),
            make_prompt(9, 34, 512),
        ];
        let short_exp: Vec<Vec<u32>> = short_prompts
            .iter()
            .map(|p| run_single_slot_greedy(&mut single, p, n_gen))
            .collect::<Result<_>>()?;
        let short_out = run_multislot_batch(&mut multi, &fwd_slots, &short_prompts, &greedy_samples, n_gen)?;
        assert_slots_match_single_slot(
            &format!("{canon:?} kv_bf16={kv_bf16}: packed ragged short-prompt wave"),
            &short_out,
            &short_exp,
            &mut single,
            &short_prompts,
        )?;

        // On NVFP4 + FP16 KV, test T = 0.6 seeded sampling per slot (invariant to slot placement & neighbors)
        // plus duplicate-prompt DtoD cloning with distinct per-slot seeds, and m >= 128 (`chunk = 256`) W4A4 + BF16_IO!
        if canon == Canonical::Nvfp4 && kv_bf16 {
            let samp_cfg = CudaSampleCfg {
                temp: 0.6,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
                presence_penalty: 0.0,
            };
            let samp_a = [
                Some((samp_cfg, 0x1111_2222_3333_4444)),
                None,
                Some((samp_cfg, 0x5555_6666_7777_8888)),
                Some((samp_cfg, 0x9999_AAAA_BBBB_CCCC)),
            ];
            let sampled_fwd = run_multislot_batch(&mut multi, &fwd_slots, &prompts, &samp_a, n_gen)?;
            // Permute prompts + seeds across reversed slots AND change neighbor slot 2's seed:
            // prompts 0, 2, 3 must reproduce bit-for-bit identically regardless of slot ID or neighbor!
            let perm_prompts = vec![
                prompts[3].clone(),
                prompts[0].clone(),
                make_prompt(88, 99, 512),
                prompts[2].clone(),
            ];
            let perm_samp = [
                samp_a[3],
                samp_a[0],
                Some((samp_cfg, 0xDEAD_BEEF_CAFE_BABE)),
                samp_a[2],
            ];
            let sampled_perm = run_multislot_batch(&mut multi, &rev_slots, &perm_prompts, &perm_samp, n_gen)?;
            assert_eq!(sampled_perm[1], sampled_fwd[0], "seeded slot reproducibility failed for prompt 0");
            assert_eq!(sampled_perm[3], sampled_fwd[2], "seeded slot reproducibility failed for prompt 2");
            assert_eq!(sampled_perm[0], sampled_fwd[3], "seeded slot reproducibility failed for prompt 3");

            // Single-slot `chat_stream_with_prediction` seeded parity on prompt 2 (`520` tokens):
            single.reset()?;
            let (c1_sampled, _) = single.chat_stream_with_prediction(
                &prompts[2],
                n_gen,
                Some((&samp_cfg, 0x5555_6666_7777_8888)),
                None,
                &[],
                &mut |_| true,
            )?;
            // Seeded `T = 0.6` parity between the batched (`M = 4`) and single-slot (`M = 1`) decode
            // needs both batch sizes to run the same kernels: on Blackwell (`has_nvfp4_hw()`) the
            // repacked NVFP4 path does, so the draws are identical. On Ampere the batched and `M = 1`
            // kernels differ by ~1e-4 in the logits, and a draw at a near-tie probability goes
            // either way (the greedy comparisons above and the slot-permutation reproducibility
            // checks are exact on every architecture); there the two must still open identically.
            let cross_m_bit_exact = Device::get(0).map(|d| d.sm().map(|sm| sm.has_nvfp4_hw()).unwrap_or(false)).unwrap_or(false);
            if cross_m_bit_exact {
                assert_eq!(sampled_fwd[2], c1_sampled, "T=0.6 seeded multi-slot != C=1 chat_stream");
            } else {
                assert!(!c1_sampled.is_empty() && !sampled_fwd[2].is_empty());
                assert_eq!(sampled_fwd[2][0], c1_sampled[0], "the first seeded draw comes from the shared prefill logits and must agree");
            }

            // Duplicate-prompt burst cloning (`4` identical prompts with `2` greedy + `2` distinct seeds):
            let dup_prompts = vec![
                prompts[1].clone(),
                prompts[1].clone(),
                prompts[1].clone(),
                prompts[1].clone(),
            ];
            let dup_samps = [
                None,
                None,
                Some((samp_cfg, 0x1234_5678_9ABC_DEF0)),
                Some((samp_cfg, 0x0FED_CBA9_8765_4321)),
            ];
            let dup_out = run_multislot_batch(&mut multi, &[0, 3, 4, 7], &dup_prompts, &dup_samps, n_gen)?;
            assert_eq!(dup_out[0], expected[1]);
            assert_eq!(dup_out[1], expected[1]);

            // Exercise `chunk = 256` (`m = 128` at `pos0 = 0` -> W4A4 + BF16 d_h + BF16_IO paged QK-norm/GQA16)!
            let _no_fa3 = ScopedEnvVar::set("LUNATIC_NO_MXFP8_FA3", "1");
            let mut multi_w4 =
                GlimmerCuda::open_with_tp_and_slots(&g, &sc, 1024, 256, true, None, 0, 1, Some("0"), 8)?;
            let w4_fwd = run_multislot_batch(&mut multi_w4, &fwd_slots, &prompts, &greedy_samples, n_gen)?;
            let w4_rev = run_multislot_batch(&mut multi_w4, &rev_slots, &prompts, &greedy_samples, n_gen)?;
            assert_eq!(w4_fwd, w4_rev, "chunk=256 W4A4+BF16_IO reversed slot invariance failed");

            // Also confirm C=1 methods (`eval_logits` and `chat_stream_with_prediction`) still work on the `n_slots = 8` engine!
            let (c1_on_mslot, _) = multi.chat_stream_with_prediction(&prompts[0], n_gen, None, None, &[], &mut |_| true)?;
            assert_eq!(c1_on_mslot, expected[0], "C=1 chat_stream on n_slots=8 engine != expected");

            // Verify `M = B * W` (`4 * 8 = 32` rows across SWA wrap `125..133` & 256-tok page boundaries `252..260`, `509..517`)
            // intra-slot causal isolation AND unaccepted tail overwrite (`acc_len = 3 < 8`) vs single-slot greedy!
            let bw_lens = [19usize, 125, 252, 509];
            let bw_prompts: Vec<Vec<u32>> = bw_lens
                .iter()
                .enumerate()
                .map(|(i, &l)| make_prompt(l, 70 + i as u32, 512))
                .collect();
            let bw_ref: Vec<Vec<u32>> = bw_prompts
                .iter()
                .map(|p| run_single_slot_greedy(&mut single, p, 12))
                .collect::<Result<_>>()?;
            for &sl in &fwd_slots {
                multi.reset_seq_slot(sl)?;
            }
            let bw_reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = fwd_slots
                .iter()
                .zip(bw_prompts.iter())
                .map(|(&sl, p)| (sl, p.as_slice(), None))
                .collect();
            let bw_first = multi.prefill_ragged_slots(&bw_reqs)?;
            // Feed `[tok0, true_1, true_2, bogus_3, ..., bogus_7]` (`W = 8`, only first 3 match!)
            let cand_wins: Vec<[u32; 8]> = (0..4)
                .map(|i| {
                    [
                        bw_first[i],
                        bw_ref[i][1],
                        bw_ref[i][2],
                        (bw_ref[i][3] + 17) % 500 + 1,
                        411,
                        412,
                        413,
                        414,
                    ]
                })
                .collect();
            let win_refs: Vec<&[u32]> = cand_wins.iter().map(|w| w.as_slice()).collect();
            let ver = multi.verify_batched_slot_windows_greedy(&fwd_slots, &bw_lens, &win_refs)?;
            for i in 0..4 {
                // Positions 0, 1, 2 see only prefix + true tokens -> predictions 0, 1, 2 must match `bw_ref[i][1..=3]`!
                assert_eq!(&ver[i][..3], &bw_ref[i][1..=3], "M=B*W causal verify mismatch on slot {i}");
            }
            // Advance cursors by `acc_len = 3` (leaving positions `base + 3 .. base + 7` with bogus KV!)
            // and continue decoding 8 more tokens: bogus unaccepted tail KV must be cleanly overwritten!
            let mut cur_toks: Vec<u32> = (0..4).map(|i| ver[i][2]).collect();
            let mut cur_pos: Vec<usize> = bw_lens.iter().map(|&l| l + 3).collect();
            for step in 4..12 {
                cur_toks = multi.step_batched_slots(&fwd_slots, &cur_toks, &cur_pos, &greedy_samples)?;
                for i in 0..4 {
                    assert_eq!(
                        cur_toks[i], bw_ref[i][step],
                        "unaccepted tail KV overwrite corrupted slot {i} at step {step}"
                    );
                    cur_pos[i] += 1;
                }
            }
        }

        for sl in 0..8 {
            multi.reset_seq_slot(sl)?;
        }
        assert_eq!(multi.free_global_kv_pages(), Some((total0, total0)));
    }
    Ok(())
}

#[test]
fn glimmer_multislot_page_pool_no_leak_and_graceful_exhaustion() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_multislot_page_pool_no_leak_and_graceful_exhaustion: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_pool.gguf");
    let qsc_p = tmp.path().join("glimmer_pool.qsc");
    write_glimmer_gguf(&gguf_p, 8, 256, 512, 32, 2, 128, 64, 512, Canonical::Nvfp4, false)?;
    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;

    let prompts_600: Vec<Vec<u32>> = (0..4).map(|i| make_prompt(600, 20 + i, 512)).collect();
    let extra_600 = make_prompt(600, 99, 512);
    let n_gen = 8usize;

    let mut single = GlimmerCuda::open_with_tp_and_slots(&g, &sc, 1024, 64, true, None, 0, 1, Some("0"), 1)?;
    let ref_outs: Vec<Vec<u32>> = prompts_600
        .iter()
        .map(|p| run_single_slot_greedy(&mut single, p, n_gen))
        .collect::<Result<_>>()?;

    let _pool_cap = ScopedEnvVar::set("LUNATIC_KV_POOL_PAGES", "12");
    let mut multi = GlimmerCuda::open_with_tp_and_slots(&g, &sc, 1024, 64, true, None, 0, 1, Some("0"), 8)?;
    assert_eq!(multi.free_global_kv_pages(), Some((12, 12)));

    // 10 waves of admitting 4 x 600-tok prompts (3 pages/slot = 12 pages), testing graceful exhaustion
    // on a 5th 600-tok slot AND stepping across a 256-token boundary without corrupting active slots, then resetting!
    for wave in 0..10usize {
        let slots = [
            wave % 2,
            2 + (wave % 2),
            4 + (wave % 2),
            6 + (wave % 2),
        ];
        if wave % 2 == 0 {
            // 4 x 600 tokens = 3 pages/slot = all 12 pages consumed on admission.
            let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = slots
                .iter()
                .zip(prompts_600.iter())
                .map(|(&sl, p)| (sl, p.as_slice(), None))
                .collect();
            let first = multi.prefill_ragged_slots(&reqs)?;
            assert_eq!(multi.free_global_kv_pages(), Some((0, 12)), "wave {wave}: expected 0 free pages");

            // Attempting to admit a 5th 600-token slot while 12/12 pages are in use must fail cleanly!
            let fifth_slot = 1 - (wave % 2);
            let err = multi
                .prefill_ragged_slots(&[(fifth_slot, extra_600.as_slice(), None)])
                .expect_err("5th 600-token slot should fail when 12/12 pages are in use");
            assert!(
                err.to_string().contains("exhausted") || err.to_string().contains("page"),
                "unexpected error message: {err:#}"
            );
            assert_eq!(multi.free_global_kv_pages(), Some((0, 12)), "failed admission leaked pages!");

            // The 4 active slots must keep decoding uncorrupted and match single-slot reference!
            let mut outs: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
            let mut cur_toks = first;
            let mut cur_pos = [600usize; 4];
            let no_samp = [None, None, None, None];
            for _ in 0..(n_gen - 1) {
                let next = multi.step_batched_slots(&slots, &cur_toks, &cur_pos, &no_samp)?;
                for i in 0..4 {
                    outs[i].push(next[i]);
                    cur_toks[i] = next[i];
                    cur_pos[i] += 1;
                }
            }
            assert_eq!(outs, ref_outs, "wave {wave}: active slots corrupted after failed 5th admission");

            // Stepping across the 768-token (`page 2 -> page 3`) boundary when 0 pages remain must also fail cleanly!
            let oom_step = multi.step_batched_slots(&[slots[0]], &[cur_toks[0]], &[768], &[None]);
            assert!(oom_step.is_err(), "stepping into unallocated 4th page with 0 free pages must fail");
        } else {
            // Admit 4 x 508-token prompts (2 pages/slot = 8 pages used, 4 pages free), then step 8 tokens
            // across the `511 -> 512` (`page 1 -> page 2`) boundary so all 4 slots claim their 3rd page dynamically!
            let prompts_508: Vec<&[u32]> = prompts_600.iter().map(|p| &p[..508]).collect();
            let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = slots
                .iter()
                .zip(prompts_508.iter())
                .map(|(&sl, &p)| (sl, p, None))
                .collect();
            let mut cur_toks = multi.prefill_ragged_slots(&reqs)?;
            assert_eq!(multi.free_global_kv_pages(), Some((4, 12)), "wave {wave}: expected 4 free pages at len 508");
            let mut cur_pos = [508usize; 4];
            let no_samp = [None, None, None, None];
            for _ in 0..8 {
                cur_toks = multi.step_batched_slots(&slots, &cur_toks, &cur_pos, &no_samp)?;
                for p in &mut cur_pos {
                    *p += 1;
                }
            }
            assert_eq!(
                multi.free_global_kv_pages(),
                Some((0, 12)),
                "wave {wave}: expected 0 free pages after crossing 512-token boundary"
            );
        }

        for &sl in &slots {
            multi.reset_seq_slot(sl)?;
        }
        assert_eq!(
            multi.free_global_kv_pages(),
            Some((12, 12)),
            "wave {wave}: page leak after reset_seq_slot"
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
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

    tensors.push((
        "selector_hidden.weight".into(),
        vec![n_embd as u64, rank as u64],
        30,
        bf16_bytes((n_embd * rank) as usize, 701, 0.05),
    ));
    tensors.push((
        "selector_predecessor.weight".into(),
        vec![rank as u64, vocab as u64],
        30,
        bf16_bytes((rank * vocab) as usize, 702, 0.05),
    ));
    tensors.push((
        "selector_successor.weight".into(),
        vec![rank as u64, vocab as u64],
        30,
        bf16_bytes((rank * vocab) as usize, 703, 0.05),
    ));
    let fc_sc = if canon == Canonical::Nvfp4 { Some(1.2e-4) } else { None };
    push_q(&mut tensors, "fc", n_embd * target_layers.len() as u32, n_embd, canon, fc_sc, 704);
    tensors.push((
        "enc.output_norm.weight".into(),
        vec![n_embd as u64],
        0,
        f32_bytes(n_embd as usize, 705, 1.0, 0.1),
    ));
    tensors.push((
        "output_norm.weight".into(),
        vec![n_embd as u64],
        0,
        f32_bytes(n_embd as usize, 706, 1.0, 0.1),
    ));

    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    for l in 0..n_layer {
        let p = format!("blk.{l}");
        let sl = (l as u64 + 1) * 5000;
        let asc = if canon == Canonical::Nvfp4 { Some(1.7e-4) } else { None };
        let fsc = if canon == Canonical::Nvfp4 { Some(2.0e-4) } else { None };
        tensors.push((
            format!("{p}.attn_norm.weight"),
            vec![n_embd as u64],
            0,
            f32_bytes(n_embd as usize, sl + 1, 1.0, 0.1),
        ));
        tensors.push((
            format!("{p}.ffn_norm.weight"),
            vec![n_embd as u64],
            0,
            f32_bytes(n_embd as usize, sl + 2, 1.0, 0.1),
        ));
        tensors.push((
            format!("{p}.attn_q_norm.weight"),
            vec![head_dim as u64],
            0,
            f32_bytes(head_dim as usize, sl + 3, 1.0, 0.1),
        ));
        tensors.push((
            format!("{p}.attn_k_norm.weight"),
            vec![head_dim as u64],
            0,
            f32_bytes(head_dim as usize, sl + 4, 1.0, 0.1),
        ));
        tensors.push((
            format!("{p}.attn_conv_base"),
            vec![n_embd as u64, 2, 2],
            0,
            f32_bytes((n_embd * 4) as usize, sl + 5, 0.25, 0.1),
        ));
        tensors.push((
            format!("{p}.attn_conv_proj.weight"),
            vec![n_embd as u64, dyn_dim as u64],
            30,
            bf16_bytes((n_embd * dyn_dim) as usize, sl + 6, 0.05),
        ));
        tensors.push((
            format!("{p}.ffn_conv_base"),
            vec![n_embd as u64, 2, 2],
            0,
            f32_bytes((n_embd * 4) as usize, sl + 7, 0.25, 0.1),
        ));
        tensors.push((
            format!("{p}.ffn_conv_proj.weight"),
            vec![n_embd as u64, dyn_dim as u64],
            30,
            bf16_bytes((n_embd * dyn_dim) as usize, sl + 8, 0.05),
        ));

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

fn run_multislot_spec_batch(
    eng: &mut GlimmerCuda,
    slots: &[usize],
    prompts: &[Vec<u32>],
    samples: &[Option<(CudaSampleCfg, u64)>],
    n_gen: usize,
) -> Result<(Vec<Vec<u32>>, usize, usize)> {
    const BATCH_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;
    for &sl in slots {
        eng.reset_seq_slot(sl)?;
    }
    let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = slots
        .iter()
        .zip(prompts.iter())
        .zip(samples.iter())
        .map(|((&sl, p), &samp)| (sl, p.as_slice(), samp))
        .collect();
    let first = eng.prefill_ragged_slots(&reqs)?;
    assert_eq!(first.len(), slots.len());

    let mut outs: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
    let mut cur_toks = first;
    let mut cur_pos: Vec<usize> = prompts.iter().map(Vec::len).collect();
    let mut cur_samples: Vec<Option<(CudaSampleCfg, u64)>> = samples
        .iter()
        .map(|s| s.map(|(cfg, seed)| (cfg, seed.wrapping_add(BATCH_SEED_STEP))))
        .collect();
    let mut active_idx: Vec<usize> = (0..slots.len()).collect();
    let mut rounds = 0usize;
    let mut spec_emitted = 0usize;

    while !active_idx.is_empty() {
        let b_slots: Vec<usize> = active_idx.iter().map(|&i| slots[i]).collect();
        let b_toks: Vec<u32> = active_idx.iter().map(|&i| cur_toks[i]).collect();
        let b_pos: Vec<usize> = active_idx.iter().map(|&i| cur_pos[i]).collect();
        let b_samp: Vec<Option<(CudaSampleCfg, u64)>> = active_idx.iter().map(|&i| cur_samples[i]).collect();

        assert!(
            eng.can_batched_spec_with_samples(&b_slots, &b_pos, &b_samp),
            "expected can_batched_spec_with_samples=true for slots={b_slots:?} pos={b_pos:?}"
        );
        let multi = eng.step_batched_spec_slots_with_samples(&b_slots, &b_toks, &b_pos, &b_samp)?;
        assert_eq!(multi.len(), active_idx.len());
        rounds += 1;

        let mut next_active = Vec::new();
        for (&idx, toks) in active_idx.iter().zip(multi.into_iter()) {
            assert!(!toks.is_empty(), "spec round emitted 0 tokens for slot {}", slots[idx]);
            spec_emitted += toks.len();
            let mut used = 0usize;
            for tok in toks {
                if outs[idx].len() >= n_gen {
                    break;
                }
                outs[idx].push(tok);
                cur_toks[idx] = tok;
                cur_pos[idx] += 1;
                used += 1;
            }
            if let Some((_, ref mut sd)) = cur_samples[idx] {
                *sd = sd.wrapping_add((used as u64).wrapping_mul(BATCH_SEED_STEP));
            }
            if outs[idx].len() < n_gen {
                next_active.push(idx);
            } else {
                eng.reset_seq_slot(slots[idx])?;
            }
        }
        active_idx = next_active;
    }

    Ok((outs, rounds, spec_emitted))
}

#[test]
fn glimmer_multislot_batched_dflash2_greedy_and_sampled_parity() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_multislot_batched_dflash2_greedy_and_sampled_parity: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let qsc_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let df_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let df_qsc_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.qsc");

    let n_embd = 256u32;
    let vocab = 32u32;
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

    let prompts = vec![
        make_prompt(25, 1, vocab),
        make_prompt(140, 2, vocab),
        make_prompt(310, 3, vocab),
        make_prompt(520, 4, vocab),
    ];
    let n_gen = 32usize;
    let fwd_slots = [0usize, 2, 5, 7];
    let rev_slots = [7usize, 5, 2, 0];

    let mut single_plain =
        GlimmerCuda::open_with_tp_and_slots(&g, &sc, 1024, 64, true, None, 0, 1, Some("0"), 1)?;
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| run_single_slot_greedy(&mut single_plain, p, n_gen))
        .collect::<Result<_>>()?;
    drop(single_plain);

    write_glimmer_dflash2_gguf(
        &df_p,
        5,
        n_embd,
        512,
        32,
        8,
        128,
        n_swa,
        vocab,
        &[1, 3, 5, 7, 8],
        Canonical::Nvfp4,
    )?;
    // Plant realistic rank-256 Markov transitions along true target bigram pairs so `16x16` Viterbi DP
    // proposes multi-token accepted chains (`1 <= acc < W - 1`) without matching every token (`acc < W - 1` tests unaccepted tail KV overwrite!).
    {
        let (sh_off, sp_off, ss_off) = {
            let dg_tmp = Gguf::open(&df_p)?;
            (
                dg_tmp.tensor_file_location("selector_hidden.weight")?.1 as usize,
                dg_tmp.tensor_file_location("selector_predecessor.weight")?.1 as usize,
                dg_tmp.tensor_file_location("selector_successor.weight")?.1 as usize,
            )
        };
        let mut raw_df = std::fs::read(&df_p)?;
        let rank = 256usize;
        let ne = n_embd as usize;
        let pos_one = half::bf16::from_f32(0.5).to_bits().to_le_bytes();
        let boost = half::bf16::from_f32(4.0).to_bits().to_le_bytes();
        for r in 0..16usize {
            for c in 0..ne {
                let idx = sh_off + (r * ne + c) * 2;
                raw_df[idx..idx + 2].copy_from_slice(&pos_one);
            }
        }
        let mut chan = 0usize;
        for seq in &expected {
            for pair in seq.windows(2).take(4) {
                if chan >= 16 {
                    break;
                }
                let prev = pair[0] as usize;
                let succ = pair[1] as usize;
                let p_idx = sp_off + (prev * rank + chan) * 2;
                let s_idx = ss_off + (succ * rank + chan) * 2;
                raw_df[p_idx..p_idx + 2].copy_from_slice(&boost);
                raw_df[s_idx..s_idx + 2].copy_from_slice(&boost);
                chan += 1;
            }
        }
        std::fs::write(&df_p, &raw_df)?;
    }

    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let mut single = GlimmerCuda::open_with_tp_and_slots(
        &g,
        &sc,
        1024,
        64,
        true,
        Some((&dg, &dsc)),
        15,
        1,
        Some("0"),
        1,
    )?;
    let expected_with_df: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| run_single_slot_greedy(&mut single, p, n_gen))
        .collect::<Result<_>>()?;
    assert_eq!(expected_with_df, expected);

    let mut multi = GlimmerCuda::open_with_tp_and_slots(
        &g,
        &sc,
        1024,
        64,
        true,
        Some((&dg, &dsc)),
        15,
        1,
        Some("0"),
        8,
    )?;
    assert_eq!(multi.num_slots(), 8);
    let (glob_free0, glob_tot0) = multi.free_global_kv_pages().expect("global kv pages");
    let (df2_free0, df2_tot0) = multi.free_draft_kv_pages().expect("draft kv pages");
    assert_eq!(glob_free0, glob_tot0);
    assert_eq!(df2_free0, df2_tot0);

    // 1. Default adaptive `W` (`B = 4` -> `W = 8` on `Sm121a`, `W = 16` on discrete): 100% greedy parity + multi-token acceptances!
    let greedy_samps = [None, None, None, None];
    let (out_def, rounds_def, spec_emitted_def) =
        run_multislot_spec_batch(&mut multi, &fwd_slots, &prompts, &greedy_samps, n_gen)?;
    assert_eq!(out_def, expected, "default W batched DFlash-2 greedy output != single-slot greedy");
    assert!(
        spec_emitted_def > 4 * rounds_def,
        "default W expected genuine multi-token DFlash-2 acceptances (spec_emitted={spec_emitted_def} <= 4 * rounds={rounds_def})"
    );
    assert_eq!(multi.free_global_kv_pages(), Some((glob_tot0, glob_tot0)));
    assert_eq!(multi.free_draft_kv_pages(), Some((df2_tot0, df2_tot0)));

    let (rev_def, _, _) =
        run_multislot_spec_batch(&mut multi, &rev_slots, &prompts, &greedy_samps, n_gen)?;
    assert_eq!(rev_def, out_def, "default W reversed slot assignment changed tokens");

    // 2. Explicit `LUNATIC_GLIMMER_BATCH_DRAFT_W` across `{16, 8, 4}`: 100% greedy parity + genuine multi-token acceptances!
    for w_override in ["16", "8", "4"] {
        let _w_env = ScopedEnvVar::set("LUNATIC_GLIMMER_BATCH_DRAFT_W", w_override);
        let (out_w, rounds_w, spec_emitted_w) =
            run_multislot_spec_batch(&mut multi, &fwd_slots, &prompts, &greedy_samps, n_gen)?;
        assert_eq!(out_w, expected, "W={w_override} batched DFlash-2 greedy output != single-slot greedy");
        assert!(
            spec_emitted_w > 4 * rounds_w,
            "W={w_override} expected genuine multi-token DFlash-2 acceptances (spec_emitted={spec_emitted_w} <= 4 * rounds={rounds_w})"
        );
    }

    // 3. `T = 0.6` seeded sampling (`step_batched_spec_slots_with_samples`), mixed greedy + sampled slots,
    //    slot-order invariance, and clean retirement + re-admission without Global or Draft KV page leaks!
    let samp_cfg = CudaSampleCfg {
        temp: 0.6,
        top_k: 64,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let samps = [
        Some((samp_cfg, 0x1111_2222_3333_4444)),
        None,
        Some((samp_cfg, 0x5555_6666_7777_8888)),
        Some((samp_cfg, 0x9999_AAAA_BBBB_CCCC)),
    ];
    let (samp_run1, samp_rounds1, samp_emit1) =
        run_multislot_spec_batch(&mut multi, &fwd_slots, &prompts, &samps, n_gen)?;
    let (samp_run2, _, _) =
        run_multislot_spec_batch(&mut multi, &rev_slots, &prompts, &samps, n_gen)?;
    assert_eq!(samp_run1, samp_run2, "T=0.6 seeded batched DFlash-2 must be deterministic & slot-invariant");
    assert_eq!(samp_run1[1], expected[1], "greedy slot inside mixed greedy+sampled batch != expected");
    assert!(
        samp_emit1 > 4 * samp_rounds1,
        "T=0.6 expected genuine multi-token DFlash-2 acceptances (spec_emitted={samp_emit1} <= 4 * rounds={samp_rounds1})"
    );
    for seq in &samp_run1 {
        assert_eq!(seq.len(), n_gen);
        assert!(seq.iter().all(|&t| t < vocab));
    }

    // 4. All 8 slots active simultaneously (`B = 8, W = 16 -> M = 128`, exercising `W4A4 + BF16` batched verify + page cleanup)
    //    with prompt lengths >= 260 whose trailing `n_swa = 64` windows each straddle a 256-token boundary so all `16/16`
    //    ring draft pages are mapped (`df2_free == 0`)!
    let lens8 = [260usize, 268, 276, 284, 292, 300, 518, 528];
    let prompts8: Vec<Vec<u32>> = lens8
        .iter()
        .enumerate()
        .map(|(i, &len)| make_prompt(len, 50 + i as u32, vocab))
        .collect();
    let slots8 = [0usize, 1, 2, 3, 4, 5, 6, 7];
    let slots8_rev = [7usize, 6, 5, 4, 3, 2, 1, 0];
    let samps8 = [None; 8];
    let pos8: Vec<usize> = prompts8.iter().map(Vec::len).collect();
    {
        let reqs8: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = slots8
            .iter()
            .zip(prompts8.iter())
            .map(|(&sl, p)| (sl, p.as_slice(), None))
            .collect();
        let _ = multi.prefill_ragged_slots(&reqs8)?;
        assert_eq!(
            multi.free_draft_kv_pages(),
            Some((0, df2_tot0)),
            "all 16/16 ring draft KV pages must be mapped across 8 slots (len >= 260)"
        );
        assert!(
            multi.can_batched_spec_with_samples(&slots8, &pos8, &samps8),
            "can_batched_spec_with_samples must remain true at df2_free == 0 when all ring pages are already mapped"
        );
        for &sl in &slots8 {
            multi.reset_seq_slot(sl)?;
        }
    }
    {
        // Pin `W = 16` (`B = 8, M = 128` W4A4 + BF16 batched verify) AND default `W = 8` (`B = 8, M = 64`)!
        let _w16 = ScopedEnvVar::set("LUNATIC_GLIMMER_BATCH_DRAFT_W", "16");
        let (out8_w16, rounds8_w16, emit8_w16) =
            run_multislot_spec_batch(&mut multi, &slots8, &prompts8, &samps8, 24)?;
        let (out8_w16_rev, _, _) =
            run_multislot_spec_batch(&mut multi, &slots8_rev, &prompts8, &samps8, 24)?;
        assert_eq!(out8_w16, out8_w16_rev, "B=8 M=128 batched DFlash-2 reversed-slot invariance failed");
        assert!(emit8_w16 > 8 * rounds8_w16, "B=8 M=128 expected multi-token acceptances");
        for (i, p) in prompts8.iter().enumerate() {
            let single_exp = run_single_slot_greedy(&mut single, p, 24)?;
            assert_eq!(out8_w16[i], single_exp, "B=8 M=128 df2_free==0 slot {i} != single-slot greedy");
        }
    }
    let (out8_fwd, rounds8, emit8) = run_multislot_spec_batch(&mut multi, &slots8, &prompts8, &samps8, 24)?;
    let (out8_rev, _, _) = run_multislot_spec_batch(&mut multi, &slots8_rev, &prompts8, &samps8, 24)?;
    assert_eq!(out8_fwd, out8_rev, "B=8 default-W batched DFlash-2 reversed-slot invariance failed");
    assert!(emit8 > 8 * rounds8, "B=8 default-W expected multi-token acceptances");
    for (i, p) in prompts8.iter().enumerate() {
        let single_exp = run_single_slot_greedy(&mut single, p, 24)?;
        assert_eq!(out8_fwd[i], single_exp, "B=8 default-W df2_free==0 slot {i} != single-slot greedy");
    }

    assert_eq!(multi.free_global_kv_pages(), Some((glob_tot0, glob_tot0)));
    assert_eq!(multi.free_draft_kv_pages(), Some((df2_tot0, df2_tot0)));

    // 5. Tight draft KV pool (`1 <= df2_free < needed`): `can_batched_spec_with_samples` returns `false` cleanly
    //    when 8 slots at `pos = 256` (`[256..272)` entering unmapped `lp = 1`) need 8 pages with only 2 free,
    //    while 2 slots (`needed = 2 <= df2_free = 2`) still succeed, and direct `step_batched_spec_slots_with_samples`
    //    bails out atomically before allocating Global KV pages or mutating state!
    {
        let _tight_env = ScopedEnvVar::set("LUNATIC_DF2_POOL_PAGES", "10");
        let mut tight = GlimmerCuda::open_with_tp_and_slots(
            &g,
            &sc,
            1024,
            64,
            true,
            Some((&dg, &dsc)),
            15,
            1,
            Some("0"),
            8,
        )?;
        assert_eq!(tight.free_draft_kv_pages(), Some((10, 10)));
        let prompts_tight: Vec<Vec<u32>> = (0..8)
            .map(|i| make_prompt(256, 120 + i as u32, vocab))
            .collect();
        let reqs_tight: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = slots8
            .iter()
            .zip(prompts_tight.iter())
            .map(|(&sl, p)| (sl, p.as_slice(), None))
            .collect();
        let first_tight = tight.prefill_ragged_slots(&reqs_tight)?;
        assert_eq!(
            tight.free_draft_kv_pages(),
            Some((2, 10)),
            "8 slots at len=256 ([192..256)) must map 1 draft page each, leaving df2_free=2"
        );
        let glob_before = tight.free_global_kv_pages();
        assert!(
            !tight.can_batched_spec_with_samples(&slots8, &[256; 8], &samps8),
            "expected false when 1 <= df2_free (2) < needed (8)"
        );
        assert!(
            tight.can_batched_spec_with_samples(&slots8[..2], &[256, 256], &samps8[..2]),
            "expected true when needed (2) <= df2_free (2)"
        );
        let err = tight
            .step_batched_spec_slots_with_samples(&slots8, &first_tight, &[256; 8], &samps8)
            .expect_err("direct step_batched_spec_slots_with_samples must fail when needed (8) > df2_free (2)");
        assert!(
            err.to_string().contains("draft KV page pool exhausted"),
            "unexpected error: {err:#}"
        );
        assert_eq!(
            tight.free_global_kv_pages(),
            glob_before,
            "failed step_batched_spec_slots_with_samples must not allocate Global KV pages"
        );
        assert_eq!(tight.free_draft_kv_pages(), Some((2, 10)));
        let two_out = tight.step_batched_spec_slots_with_samples(
            &slots8[..2],
            &first_tight[..2],
            &[256, 256],
            &samps8[..2],
        )?;
        assert_eq!(two_out.len(), 2);
        assert_eq!(tight.free_draft_kv_pages(), Some((0, 10)));
        for &sl in &slots8 {
            tight.reset_seq_slot(sl)?;
        }
        assert_eq!(tight.free_draft_kv_pages(), Some((10, 10)));
    }
    Ok(())
}

#[test]
fn glimmer_multislot_c1_interleaving_parity() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_multislot_c1_interleaving_parity: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let qsc_p = tmp.path().join("Muse-Glimmer-1.5-30B-NVFP4.qsc");
    let df_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf");
    let df_qsc_p = tmp.path().join("dflash-Muse-Glimmer-1.5-30B-NVFP4.qsc");

    let n_embd = 256u32;
    let vocab = 64u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 8, n_embd, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(
        &df_p,
        5,
        n_embd,
        512,
        32,
        8,
        128,
        n_swa,
        vocab,
        &[1, 3, 5, 7, 8],
        Canonical::Nvfp4,
    )?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let mut c1_ref = GlimmerCuda::open_with_tp_and_slots(
        &g,
        &sc,
        1024,
        64,
        true,
        Some((&dg, &dsc)),
        15,
        1,
        Some("0"),
        1,
    )?;
    let mut multi = GlimmerCuda::open_with_tp_and_slots(
        &g,
        &sc,
        1024,
        64,
        true,
        Some((&dg, &dsc)),
        15,
        1,
        Some("0"),
        8,
    )?;

    let c1_prompt = make_prompt(150, 77, vocab);
    let mm_text_a = make_prompt(40, 81, vocab);
    let mm_text_b = make_prompt(35, 82, vocab);
    let img = model::vision::EncodedImage {
        embds: (0..(16 * n_embd as usize))
            .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.03)
            .collect(),
        n_tokens: 16,
        nx: 4,
        ny: 4,
        is_mrope: false,
        encode_ms: 0.0,
    };
    let mm_segs = [
        model::vision::InputSegment::Text(&mm_text_a),
        model::vision::InputSegment::Image(&img),
        model::vision::InputSegment::Text(&mm_text_b),
    ];

    c1_ref.reset()?;
    let (ref_logits, _) = c1_ref.eval_logits(&c1_prompt)?;
    c1_ref.reset()?;
    let (ref_chat, _) = c1_ref.chat_stream_with_prediction(&c1_prompt, 20, None, None, &[], &mut |_| true)?;
    c1_ref.reset()?;
    let (ref_mm_logits, _) = c1_ref.eval_logits_mm(&mm_segs)?;
    c1_ref.reset()?;
    let (ref_mm_chat, _) = c1_ref.chat_stream_mm(&mm_segs, 16, None, &mut |_| true)?;

    // Run C=1 methods BEFORE a multi-slot batched DFlash-2 wave (warming/capturing C=1 graphs):
    multi.reset()?;
    let (pre_logits, _) = multi.eval_logits(&c1_prompt)?;
    assert_eq!(pre_logits, ref_logits, "pre-batch eval_logits mismatch on n_slots=8 engine");
    multi.reset()?;
    let (pre_chat, _) = multi.chat_stream_with_prediction(&c1_prompt, 20, None, None, &[], &mut |_| true)?;
    assert_eq!(pre_chat, ref_chat, "pre-batch C=1 chat_stream_with_prediction mismatch");
    multi.reset()?;
    let (pre_mm_logits, _) = multi.eval_logits_mm(&mm_segs)?;
    assert_eq!(pre_mm_logits, ref_mm_logits, "pre-batch eval_logits_mm mismatch");
    multi.reset()?;
    let (pre_mm_chat, _) = multi.chat_stream_mm(&mm_segs, 16, None, &mut |_| true)?;
    assert_eq!(pre_mm_chat, ref_mm_chat, "pre-batch chat_stream_mm mismatch");

    // Run a 4-slot batched DFlash-2 wave on the SAME engine:
    let wave_prompts: Vec<Vec<u32>> = (0..4).map(|i| make_prompt(60 + i * 70, 90 + i as u32, vocab)).collect();
    let (wave_out, _, _) =
        run_multislot_spec_batch(&mut multi, &[1, 3, 5, 7], &wave_prompts, &[None; 4], 20)?;
    for (i, p) in wave_prompts.iter().enumerate() {
        let single_exp = run_single_slot_greedy(&mut c1_ref, p, 20)?;
        assert_eq!(wave_out[i], single_exp, "interleaved multi-slot wave slot {i} mismatch");
    }

    // Run all 4 C=1 methods AGAIN AFTER the multi-slot wave (replaying captured C=1 graphs!):
    multi.reset()?;
    let (post_logits, _) = multi.eval_logits(&c1_prompt)?;
    assert_eq!(post_logits, ref_logits, "post-batch eval_logits corrupted by multi-slot wave");
    multi.reset()?;
    let (post_chat, _) = multi.chat_stream_with_prediction(&c1_prompt, 20, None, None, &[], &mut |_| true)?;
    assert_eq!(post_chat, ref_chat, "post-batch C=1 chat_stream_with_prediction corrupted by multi-slot wave");
    multi.reset()?;
    let (post_mm_logits, _) = multi.eval_logits_mm(&mm_segs)?;
    assert_eq!(post_mm_logits, ref_mm_logits, "post-batch eval_logits_mm corrupted by multi-slot wave");
    multi.reset()?;
    let (post_mm_chat, _) = multi.chat_stream_mm(&mm_segs, 16, None, &mut |_| true)?;
    assert_eq!(post_mm_chat, ref_mm_chat, "post-batch chat_stream_mm corrupted by multi-slot wave");

    Ok(())
}

#[test]
fn glimmer_multislot_batched_tree_matches_single_slot_across_page_and_swa_boundaries() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_multislot_batched_tree_matches_single_slot_across_page_and_swa_boundaries: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping batched tree test on {sm:?} (requires NVFP4 hw)");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_tree_ms.gguf");
    let qsc_p = tmp.path().join("glimmer_tree_ms.qsc");
    let df_p = tmp.path().join("dflash_tree_ms.gguf");
    let df_qsc_p = tmp.path().join("dflash_tree_ms.qsc");

    let n_embd = 256u32;
    let vocab = 16u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 8, n_embd, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(
        &df_p,
        5,
        n_embd,
        512,
        32,
        8,
        128,
        n_swa,
        vocab,
        &[1, 3, 5, 7, 8],
        Canonical::Nvfp4,
    )?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let mut single = GlimmerCuda::open_with_tp_and_slots(
        &g, &sc, 1024, 64, true, None, 0, 1, Some("0"), 1,
    )?;
    let mut multi = GlimmerCuda::open_with_tp_and_slots(
        &g, &sc, 1024, 64, true, Some((&dg, &dsc)), 15, 1, Some("0"), 16,
    )?;

    // Lengths `[248, 251, 259, 262]` simultaneously straddle the `256`-token Global KV page boundary
    // (`251..266`) and the `SWA = 64` Split-K boundary (`pos = 262, split_k >= 3`).
    let prompts = vec![
        make_prompt(248, 11, vocab),
        make_prompt(251, 22, vocab),
        make_prompt(259, 33, vocab),
        make_prompt(262, 44, vocab),
    ];
    let fwd_slots = [0usize, 3, 7, 11];
    let rev_slots = [11usize, 7, 3, 0];
    let n_gen = 32usize;

    let run_tree_wave = |eng: &mut GlimmerCuda, slots: &[usize], ps: &[Vec<u32>]| -> Result<(Vec<Vec<u32>>, usize)> {
        for &sl in slots {
            eng.reset_seq_slot(sl)?;
        }
        let reqs: Vec<(usize, &[u32], Option<(CudaSampleCfg, u64)>)> = slots
            .iter()
            .zip(ps.iter())
            .map(|(&sl, p)| (sl, p.as_slice(), None))
            .collect();
        let first = eng.prefill_ragged_slots(&reqs)?;
        let mut outs: Vec<Vec<u32>> = first.iter().map(|&t| vec![t]).collect();
        let mut cur_toks = first;
        let mut cur_pos: Vec<usize> = ps.iter().map(|p| p.len()).collect();
        let mut active: Vec<usize> = (0..slots.len()).collect();
        let mut compacted_total = 0usize;
        while !active.is_empty() {
            let b_sl: Vec<usize> = active.iter().map(|&i| slots[i]).collect();
            let b_tk: Vec<u32> = active.iter().map(|&i| cur_toks[i]).collect();
            let b_ps: Vec<usize> = active.iter().map(|&i| cur_pos[i]).collect();
            let b_sm = vec![None; active.len()];
            let multi_toks = eng.step_batched_spec_slots_with_samples(&b_sl, &b_tk, &b_ps, &b_sm)?;
            assert!(
                eng.last_batch_spec_used_tree(),
                "expected batched tree path on greedy FP16-KV wave"
            );
            compacted_total += eng.last_batch_spec_compacted_slots();
            let mut next_active = Vec::new();
            for (&idx, toks) in active.iter().zip(multi_toks) {
                for tok in toks {
                    if outs[idx].len() >= n_gen {
                        break;
                    }
                    outs[idx].push(tok);
                    cur_toks[idx] = tok;
                    cur_pos[idx] += 1;
                }
                if outs[idx].len() < n_gen {
                    next_active.push(idx);
                } else {
                    eng.reset_seq_slot(slots[idx])?;
                }
            }
            active = next_active;
        }
        Ok((outs, compacted_total))
    };

    let (fwd_out, compacted_fwd) = run_tree_wave(&mut multi, &fwd_slots, &prompts)?;
    let (rev_out, _) = run_tree_wave(&mut multi, &rev_slots, &prompts)?;
    assert_eq!(fwd_out, rev_out, "batched tree verify reversed-slot invariance failed");
    assert!(
        compacted_fwd > 0,
        "expected non-trivial sibling tree branches (`path[r] != r`) to exercise gl_commit_path_paged_batched"
    );
    for (i, p) in prompts.iter().enumerate() {
        let exp = run_single_slot_greedy(&mut single, p, n_gen)?;
        assert_eq!(fwd_out[i], exp, "batched tree slot {i} (len={}) != single-slot M=1 greedy", p.len());
    }
    Ok(())
}

#[test]
fn glimmer_multislot_batched_tree_c16_wave_matches_single_slot() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_multislot_batched_tree_c16_wave_matches_single_slot: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping C=16 batched tree test on {sm:?}");
        return Ok(());
    }

    let _no_w4a4 = ScopedEnvVar::set("LUNATIC_NO_W4A4_ATTN_PREFILL", "1");
    let _no_bf16h = ScopedEnvVar::set("LUNATIC_NO_BF16_PREFILL_H", "1");

    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_tree_c16.gguf");
    let qsc_p = tmp.path().join("glimmer_tree_c16.qsc");
    let df_p = tmp.path().join("dflash_tree_c16.gguf");
    let df_qsc_p = tmp.path().join("dflash_tree_c16.qsc");

    let n_embd = 256u32;
    let vocab = 16u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 6, n_embd, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(
        &df_p, 5, n_embd, 512, 32, 8, 128, n_swa, vocab, &[1, 2, 3, 5, 6], Canonical::Nvfp4,
    )?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let mut single = GlimmerCuda::open_with_tp_and_slots(
        &g, &sc, 512, 64, true, None, 0, 1, Some("0"), 1,
    )?;
    let mut multi = GlimmerCuda::open_with_tp_and_slots(
        &g, &sc, 512, 64, true, Some((&dg, &dsc)), 15, 1, Some("0"), 16,
    )?;

    let slots16: Vec<usize> = (0..16).collect();
    let prompts16: Vec<Vec<u32>> = (0..16)
        .map(|i| make_prompt(30 + i * 15, 200 + i as u32, vocab))
        .collect();
    let samps16 = vec![None; 16];
    let (outs16, _, _) = run_multislot_spec_batch(&mut multi, &slots16, &prompts16, &samps16, 24)?;
    assert!(multi.last_batch_spec_used_tree(), "C=16 greedy wave must use batched tree");
    for (i, p) in prompts16.iter().enumerate() {
        let exp = run_single_slot_greedy(&mut single, p, 24)?;
        assert_eq!(outs16[i], exp, "C=16 batched tree slot {i} != single-slot M=1 greedy");
    }
    Ok(())
}

#[test]
fn glimmer_multislot_batched_tree_sampled_and_mixed_parity() -> Result<()> {
    let _guard = ENV_LOCK.lock().unwrap();
    if !has_cuda_gpu() {
        eprintln!("skipping glimmer_multislot_batched_tree_sampled_and_mixed_parity: no CUDA GPU");
        return Ok(());
    }
    let tmp = tempfile::tempdir()?;
    let gguf_p = tmp.path().join("glimmer_tree_mix.gguf");
    let qsc_p = tmp.path().join("glimmer_tree_mix.qsc");
    let df_p = tmp.path().join("dflash_tree_mix.gguf");
    let df_qsc_p = tmp.path().join("dflash_tree_mix.qsc");

    let n_embd = 256u32;
    let vocab = 16u32;
    let n_swa = 64u32;
    write_glimmer_gguf(&gguf_p, 4, n_embd, 512, 32, 2, 128, n_swa, vocab, Canonical::Nvfp4, false)?;
    write_glimmer_dflash2_gguf(
        &df_p, 3, n_embd, 512, 32, 8, 128, n_swa, vocab, &[1, 2, 3, 4], Canonical::Nvfp4,
    )?;

    let g = Gguf::open(&gguf_p)?;
    sidecar::build(&g, &qsc_p, 4096)?;
    let sc = Sidecar::open(&qsc_p)?;
    let dg = Gguf::open(&df_p)?;
    sidecar::build(&dg, &df_qsc_p, 4096)?;
    let dsc = Sidecar::open(&df_qsc_p)?;

    let mut single = GlimmerCuda::open_with_tp_and_slots(
        &g, &sc, 512, 64, true, None, 0, 1, Some("0"), 1,
    )?;
    let mut multi = GlimmerCuda::open_with_tp_and_slots(
        &g, &sc, 512, 64, true, Some((&dg, &dsc)), 15, 1, Some("0"), 4,
    )?;

    let p0 = make_prompt(45, 301, vocab);
    let p1 = make_prompt(55, 302, vocab);
    let samp_cfg = CudaSampleCfg {
        temp: 0.7,
        top_k: 8,
        top_p: 0.95,
        min_p: 0.0,
        presence_penalty: 0.0,
    };
    let samps_mix = [None, Some((samp_cfg, 42u64))];
    let samps_pure = [Some((samp_cfg, 42u64)), Some((samp_cfg, 99u64))];
    let prompts = vec![p0.clone(), p1.clone()];
    let n_gen = 24usize;
    let exp0 = run_single_slot_greedy(&mut single, &p0, n_gen)?;

    // Reference multi-slot linear-chain (`LUNATIC_NO_BATCH_TREE=1`) seeded outputs:
    let (ref_mix, ref_pure) = {
        let _no_tree = ScopedEnvVar::set("LUNATIC_NO_BATCH_TREE", "1");
        let (rm, _, _) = run_multislot_spec_batch(&mut multi, &[0, 2], &prompts, &samps_mix, n_gen)?;
        let (rp, _, _) = run_multislot_spec_batch(&mut multi, &[0, 2], &prompts, &samps_pure, n_gen)?;
        (rm, rp)
    };

    // 1. Mixed greedy + sampled batch runs batched tree and matches exact greedy + depth-seeded linear outputs
    multi.reset_seq_slot(0)?;
    multi.reset_seq_slot(2)?;
    let first = multi.prefill_ragged_slots(&[(0, p0.as_slice(), samps_mix[0]), (2, p1.as_slice(), samps_mix[1])])?;
    let _ = multi.step_batched_spec_slots_with_samples(&[0, 2], &first, &[p0.len(), p1.len()], &samps_mix)?;
    assert!(
        multi.last_batch_spec_used_tree(),
        "mixed greedy+sampled batch must use batched tree on Blackwell"
    );
    let (got_mix_fwd, _, _) = run_multislot_spec_batch(&mut multi, &[0, 2], &prompts, &samps_mix, n_gen)?;
    let (got_mix_rev, _, _) = run_multislot_spec_batch(&mut multi, &[2, 0], &prompts, &samps_mix, n_gen)?;
    assert_eq!(got_mix_fwd[0], exp0, "greedy slot 0 in mixed tree batch != single-slot greedy");
    assert_eq!(got_mix_fwd, got_mix_rev, "mixed tree batch must be slot-order invariant");
    assert_eq!(got_mix_fwd, ref_mix, "mixed tree batch diverged from depth-seeded linear reference");

    // 2. Pure-sampled batch runs batched tree and matches depth-seeded linear reference
    multi.reset_seq_slot(0)?;
    multi.reset_seq_slot(2)?;
    let first_p = multi.prefill_ragged_slots(&[(0, p0.as_slice(), samps_pure[0]), (2, p1.as_slice(), samps_pure[1])])?;
    let _ = multi.step_batched_spec_slots_with_samples(&[0, 2], &first_p, &[p0.len(), p1.len()], &samps_pure)?;
    assert!(
        multi.last_batch_spec_used_tree(),
        "pure-sampled batch must use batched tree on Blackwell"
    );
    let (got_pure_fwd, _, _) = run_multislot_spec_batch(&mut multi, &[0, 2], &prompts, &samps_pure, n_gen)?;
    let (got_pure_rev, _, _) = run_multislot_spec_batch(&mut multi, &[2, 0], &prompts, &samps_pure, n_gen)?;
    assert_eq!(got_pure_fwd, got_pure_rev, "pure-sampled tree batch must be slot-order invariant");
    assert_eq!(got_pure_fwd, ref_pure, "pure-sampled tree batch diverged from depth-seeded linear reference");
    Ok(())
}
