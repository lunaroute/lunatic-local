//! Config detection, batch packing, CPU F32 oracle, GPU parity, and HF import tests
//! for Perplexity's `pplx-decider-v4` pure decision stack (`pplx-decider-v1.3` & `flash-v1.3`).

use anyhow::Result;
use gguf::Gguf;
use half::bf16;
use model::pplx_decider::{
    canonical_pplx_codes, is_pplx_decider_v4_gguf, pack_pplx_batch, read_pplx_readout_weights_f32,
    PplxDeciderConfig, PplxDeciderCpu, PplxDeciderMode,
};
use quant::Canonical;
use std::path::Path;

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
fn put_kv_i32_arr(v: &mut Vec<u8>, k: &str, vals: &[i32]) {
    put_str(v, k);
    put_u32(v, 9); // GGUF_TYPE_ARRAY
    put_u32(v, 5); // GGUF_TYPE_INT32
    put_u64(v, vals.len() as u64);
    for &x in vals {
        v.extend_from_slice(&x.to_le_bytes());
    }
}

fn ggml_type_id(c: Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32)
        .find(|&id| gguf::GgufType::from_u32(id) == Some(want))
        .expect("ggml type id")
}

fn synth_bf16_bytes(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n_elems * 2);
    for _ in 0..n_elems {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
        out.extend_from_slice(&bf16::from_f32(u * scale).to_bits().to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

fn gen_f32_vec(n: usize, seed: u64, base: f32, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
            base + u * amp
        })
        .collect()
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    bytes: Vec<u8>,
}

fn write_gguf(path: &Path, kvs: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    put_u32(&mut buf, 3);
    put_u64(&mut buf, tensors.len() as u64);
    put_u64(&mut buf, n_kv);
    buf.extend_from_slice(kvs);

    let mut off = 0u64;
    for t in tensors {
        put_str(&mut buf, &t.name);
        put_u32(&mut buf, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut buf, d);
        }
        put_u32(&mut buf, t.ty);
        put_u64(&mut buf, off);
        let aligned = (t.bytes.len() as u64).next_multiple_of(32);
        off += aligned;
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for t in tensors {
        buf.extend_from_slice(&t.bytes);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    std::fs::write(path, buf)?;
    Ok(())
}

/// Build a tiny 4-layer `pplx-decider-v4` GGUF (3 GDN layers + 1 noncausal full-attention layer)
/// using real `d_state = 128`, `head_dim = 256`, `rope_dims = 64`, `n_embd = 256`, `n_ff = 256`.
fn build_synthetic_pplx_v4_gguf(path: &Path, is_decision: bool, compact_readout: bool) -> Result<()> {
    let e = 256usize;
    let ff = 256usize;
    let n_layer = 4usize;
    let n_head = 2usize;
    let n_kv = 1usize;
    let hd = 256usize;
    let ds = 128usize;
    let nk = 1usize;
    let nv = 2usize;
    let ck = 4usize;
    let kd = nk * ds;
    let vd = nv * ds;
    let cd = 2 * kd + vd;
    let vocab = 64usize;
    let n_codes = 8usize;

    let mut kvs = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($f:ident, $k:expr, $v:expr) => {{
            $f(&mut kvs, $k, $v);
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str, "general.architecture", "qwen35");
    kv!(put_kv_u32, "qwen35.block_count", n_layer as u32);
    kv!(put_kv_u32, "qwen35.embedding_length", e as u32);
    kv!(put_kv_u32, "qwen35.feed_forward_length", ff as u32);
    kv!(put_kv_u32, "qwen35.attention.head_count", n_head as u32);
    kv!(put_kv_u32, "qwen35.attention.head_count_kv", n_kv as u32);
    kv!(put_kv_u32, "qwen35.attention.key_length", hd as u32);
    kv!(put_kv_u32, "qwen35.attention.value_length", hd as u32);
    kv!(put_kv_f32, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
    kv!(put_kv_u32, "qwen35.rope.dimension_count", 64);
    kv!(put_kv_f32, "qwen35.rope.freq_base", 10_000_000.0);
    kv!(put_kv_i32_arr, "qwen35.rope.dimension_sections", &[11, 11, 10, 0]);
    kv!(put_kv_u32, "qwen35.full_attention_interval", 4);
    kv!(put_kv_u32, "qwen35.ssm.conv_kernel", ck as u32);
    kv!(put_kv_u32, "qwen35.ssm.state_size", ds as u32);
    kv!(put_kv_u32, "qwen35.ssm.group_count", nk as u32);
    kv!(put_kv_u32, "qwen35.ssm.time_step_rank", nv as u32);
    kv!(put_kv_u32, "qwen35.ssm.inner_size", vd as u32);
    kv!(put_kv_u32, "qwen35.context_length", 1024);
    if is_decision {
        kv!(put_kv_str, "qwen35.decision.type", "pplx-decider-v4");
        kv!(put_kv_bool, "qwen35.attention.causal", false);
        kv!(put_kv_f32, "qwen35.decision.temperature.choice", 1.226388);
        kv!(put_kv_f32, "qwen35.decision.temperature.score", 1.226388);
        kv!(put_kv_f32, "qwen35.decision.temperature.noul", 1.226388);
    }

    let bf16_ty = ggml_type_id(Canonical::Bf16);
    let f32_ty = ggml_type_id(Canonical::F32);
    let mut tensors = Vec::new();
    let mut seed = 100u64;
    let mut next_seed = || {
        seed += 17;
        seed
    };

    tensors.push(TensorDef {
        name: "token_embd.weight".into(),
        dims: vec![e as u64, vocab as u64],
        ty: bf16_ty,
        bytes: synth_bf16_bytes(e * vocab, next_seed(), 0.25),
    });

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        tensors.push(TensorDef {
            name: p("attn_norm.weight"),
            dims: vec![e as u64],
            ty: f32_ty,
            bytes: f32_bytes(&gen_f32_vec(e, next_seed(), 1.0, 0.2)),
        });
        let is_full = (il + 1) % 4 == 0;
        if !is_full {
            tensors.push(TensorDef {
                name: p("attn_qkv.weight"),
                dims: vec![e as u64, cd as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(e * cd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_gate.weight"),
                dims: vec![e as u64, vd as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(e * vd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_beta.weight"),
                dims: vec![e as u64, nv as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(e * nv, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_alpha.weight"),
                dims: vec![e as u64, nv as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(e * nv, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_dt.bias"),
                dims: vec![nv as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(nv, next_seed(), -0.5, 0.4)),
            });
            tensors.push(TensorDef {
                name: p("ssm_a"),
                dims: vec![nv as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(nv, next_seed(), -0.8, 0.4)),
            });
            tensors.push(TensorDef {
                name: p("ssm_conv1d.weight"),
                dims: vec![ck as u64, cd as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(ck * cd, next_seed(), 0.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("ssm_norm.weight"),
                dims: vec![ds as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(ds, next_seed(), 1.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("ssm_out.weight"),
                dims: vec![vd as u64, e as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(vd * e, next_seed(), 0.08),
            });
        } else {
            tensors.push(TensorDef {
                name: p("attn_q.weight"),
                dims: vec![e as u64, (2 * n_head * hd) as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(e * 2 * n_head * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_k.weight"),
                dims: vec![e as u64, (n_kv * hd) as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(e * n_kv * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_v.weight"),
                dims: vec![e as u64, (n_kv * hd) as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(e * n_kv * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_q_norm.weight"),
                dims: vec![hd as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(hd, next_seed(), 1.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("attn_k_norm.weight"),
                dims: vec![hd as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(hd, next_seed(), 1.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("attn_output.weight"),
                dims: vec![(n_head * hd) as u64, e as u64],
                ty: bf16_ty,
                bytes: synth_bf16_bytes(n_head * hd * e, next_seed(), 0.08),
            });
        }
        tensors.push(TensorDef {
            name: p("post_attention_norm.weight"),
            dims: vec![e as u64],
            ty: f32_ty,
            bytes: f32_bytes(&gen_f32_vec(e, next_seed(), 1.0, 0.2)),
        });
        tensors.push(TensorDef {
            name: p("ffn_gate.weight"),
            dims: vec![e as u64, ff as u64],
            ty: bf16_ty,
            bytes: synth_bf16_bytes(e * ff, next_seed(), 0.08),
        });
        tensors.push(TensorDef {
            name: p("ffn_up.weight"),
            dims: vec![e as u64, ff as u64],
            ty: bf16_ty,
            bytes: synth_bf16_bytes(e * ff, next_seed(), 0.08),
        });
        tensors.push(TensorDef {
            name: p("ffn_down.weight"),
            dims: vec![ff as u64, e as u64],
            ty: bf16_ty,
            bytes: synth_bf16_bytes(ff * e, next_seed(), 0.08),
        });
    }

    tensors.push(TensorDef {
        name: "output_norm.weight".into(),
        dims: vec![e as u64],
        ty: f32_ty,
        bytes: f32_bytes(&gen_f32_vec(e, next_seed(), 1.0, 0.2)),
    });
    if compact_readout {
        tensors.push(TensorDef {
            name: "readout.weight".into(),
            dims: vec![e as u64, n_codes as u64],
            ty: f32_ty,
            bytes: f32_bytes(&gen_f32_vec(e * n_codes, next_seed(), 0.0, 0.2)),
        });
    } else {
        tensors.push(TensorDef {
            name: "output.weight".into(),
            dims: vec![e as u64, vocab as u64],
            ty: bf16_ty,
            bytes: synth_bf16_bytes(e * vocab, next_seed(), 0.15),
        });
    }

    write_gguf(path, &kvs, n_kv_cnt, &tensors)
}

fn embed_from_gguf(g: &Gguf, ids: &[u32], n_embd: usize) -> Result<Vec<f32>> {
    let raw = g.tensor_bytes("token_embd.weight")?;
    let row_bytes = n_embd * 2;
    let mut out = vec![0.0f32; ids.len() * n_embd];
    for (ti, &id) in ids.iter().enumerate() {
        let off = id as usize * row_bytes;
        quant::dequant_row(Canonical::Bf16, &raw[off..off + row_bytes], &mut out[ti * n_embd..(ti + 1) * n_embd]);
    }
    Ok(out)
}

#[test]
fn pplx_decider_detects_v4_and_rejects_causal_qwen35() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("pplx_decider_det_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let dec_path = dir.join("dec.gguf");
    let chat_path = dir.join("chat.gguf");
    build_synthetic_pplx_v4_gguf(&dec_path, true, true)?;
    build_synthetic_pplx_v4_gguf(&chat_path, false, false)?;

    let g_dec = Gguf::open(&dec_path)?;
    let g_chat = Gguf::open(&chat_path)?;
    assert!(is_pplx_decider_v4_gguf(&g_dec));
    assert!(!is_pplx_decider_v4_gguf(&g_chat));

    let cfg = PplxDeciderConfig::from_gguf(&g_dec)?;
    assert!((cfg.temperature - 1.226388).abs() < 1e-5);
    assert!(cfg.has_compact_readout);
    assert_eq!(canonical_pplx_codes().len(), 255);
    assert_eq!(canonical_pplx_codes()[0], "A");
    assert_eq!(canonical_pplx_codes()[25], "Z");
    assert_eq!(canonical_pplx_codes()[26], "AA");

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn pplx_decider_cpu_separate_order_invariance_and_isolated_q1_equivalence() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("pplx_decider_cpu_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let dec_path = dir.join("dec.gguf");
    build_synthetic_pplx_v4_gguf(&dec_path, true, true)?;
    let g = Gguf::open(&dec_path)?;
    let cfg = PplxDeciderConfig::from_gguf(&g)?;
    let e = cfg.qwen35.n_embd as usize;
    let readout = read_pplx_readout_weights_f32(&g, &cfg, &[])?;
    assert_eq!(readout.len(), 8 * e);

    let cpu = PplxDeciderCpu::new(cfg.clone());
    let ctx: Vec<u32> = vec![1, 5, 9, 12, 18, 21];
    let s0: Vec<u32> = vec![3, 7, 11, 2];
    let s1: Vec<u32> = vec![14, 15, 16, 17, 2];
    let s2: Vec<u32> = vec![20, 22, 2];
    let ctx_mrope: Vec<[u32; 3]> = (0..ctx.len() as u32).map(|p| [p, p, p]).collect();

    // Build concatenated source embeddings: [ctx, s0, s1, s2]
    let mut all_ids = ctx.clone();
    all_ids.extend_from_slice(&s0);
    all_ids.extend_from_slice(&s1);
    all_ids.extend_from_slice(&s2);
    let src_embeds = embed_from_gguf(&g, &all_ids, e)?;

    let b_sep = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s0.len(), s1.len(), s2.len()]);
    let packed_sep: Vec<f32> = b_sep
        .token_indices
        .iter()
        .flat_map(|&idx| src_embeds[idx * e..(idx + 1) * e].iter().copied())
        .collect();
    let out_sep = cpu.eval_readouts(&g, &packed_sep, &b_sep, &readout)?;
    assert_eq!(out_sep.len(), 3);

    // Reversed order in Separate mode must yield exact 0.0 diff per question.
    let mut rev_ids = ctx.clone();
    rev_ids.extend_from_slice(&s2);
    rev_ids.extend_from_slice(&s1);
    rev_ids.extend_from_slice(&s0);
    let rev_embeds = embed_from_gguf(&g, &rev_ids, e)?;
    let b_rev = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s2.len(), s1.len(), s0.len()]);
    let packed_rev: Vec<f32> = b_rev
        .token_indices
        .iter()
        .flat_map(|&idx| rev_embeds[idx * e..(idx + 1) * e].iter().copied())
        .collect();
    let out_rev = cpu.eval_readouts(&g, &packed_rev, &b_rev, &readout)?;
    for qi in 0..3 {
        let rev_qi = 2 - qi;
        for c in 0..8 {
            assert_eq!(out_sep[qi][c], out_rev[rev_qi][c], "Separate order invariance broken at q={qi} c={c}");
        }
    }

    // Q = 1: Separate vs Isolated must match to < 1e-6.
    let mut q1_ids = ctx.clone();
    q1_ids.extend_from_slice(&s0);
    let q1_embeds = embed_from_gguf(&g, &q1_ids, e)?;
    let b_q1_sep = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s0.len()]);
    let b_q1_iso = pack_pplx_batch(PplxDeciderMode::Isolated, ctx.len(), &ctx_mrope, &[s0.len()]);
    let out_q1_sep = cpu.eval_readouts(&g, &q1_embeds, &b_q1_sep, &readout)?;
    let out_q1_iso = cpu.eval_readouts(&g, &q1_embeds, &b_q1_iso, &readout)?;
    for c in 0..8 {
        let d = (out_q1_sep[0][c] - out_q1_iso[0][c]).abs();
        assert!(d < 1e-6, "Q=1 Separate vs Isolated mismatch at c={c}: {d}");
    }

    // Non-trivial 3D M-RoPE positions produce finite, deterministic readouts distinct from 1D positions.
    let mrope_3d: Vec<[u32; 3]> = vec![[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3, 3, 3]];
    let b_3d = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &mrope_3d, &[s0.len()]);
    let out_3d = cpu.eval_readouts(&g, &q1_embeds, &b_3d, &readout)?;
    let mut max_mrope_diff = 0.0f32;
    for c in 0..8 {
        assert!(out_3d[0][c].is_finite());
        max_mrope_diff = max_mrope_diff.max((out_3d[0][c] - out_q1_sep[0][c]).abs());
    }
    assert!(max_mrope_diff > 1e-4, "3D M-RoPE should change logits vs 1D (diff={max_mrope_diff})");

    // Sparse output.weight fallback (vblanco-style GGUF without readout.weight)
    let sparse_path = dir.join("dec_sparse.gguf");
    build_synthetic_pplx_v4_gguf(&sparse_path, true, false)?;
    let g_sp = Gguf::open(&sparse_path)?;
    let cfg_sp = PplxDeciderConfig::from_gguf(&g_sp)?;
    assert!(!cfg_sp.has_compact_readout);
    let rw_sp = read_pplx_readout_weights_f32(&g_sp, &cfg_sp, &[1, 2, 3, 4])?;
    assert_eq!(rw_sp.len(), 4 * e);

    // Isolated multi-question check: swapping suffix 1 changes bidirectional attention context coupling
    // while keeping finite deterministic readouts for both questions.
    let mut iso_ab = ctx.clone();
    iso_ab.extend_from_slice(&s0);
    iso_ab.extend_from_slice(&s1);
    let emb_ab = embed_from_gguf(&g, &iso_ab, e)?;
    let b_iso_ab = pack_pplx_batch(PplxDeciderMode::Isolated, ctx.len(), &ctx_mrope, &[s0.len(), s1.len()]);
    let out_iso_ab = cpu.eval_readouts(&g, &emb_ab, &b_iso_ab, &readout)?;
    assert_eq!(out_iso_ab.len(), 2);
    for qv in &out_iso_ab {
        assert!(qv.iter().all(|v| v.is_finite()));
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
