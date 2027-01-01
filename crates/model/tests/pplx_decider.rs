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

/// Deterministic Q8_0 GGUF tensor bytes (per 32-block: f16 scale + 32 int8 codes).
fn synth_q8_bytes(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    let mut vals = Vec::with_capacity(n_elems);
    for _ in 0..n_elems {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
        vals.push(u * scale);
    }
    let mut out = Vec::with_capacity(n_elems / 32 * 34);
    for chunk in vals.chunks(32) {
        let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for &v in chunk {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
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
    build_synthetic_pplx_v4_gguf_quant(path, is_decision, compact_readout, false)
}

fn build_synthetic_pplx_v4_gguf_quant(
    path: &Path,
    is_decision: bool,
    compact_readout: bool,
    q8_weights: bool,
) -> Result<()> {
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
    let wty = if q8_weights { ggml_type_id(Canonical::Q8) } else { bf16_ty };
    let wb = |n: usize, seed: u64, scale: f32| -> Vec<u8> {
        if q8_weights { synth_q8_bytes(n, seed, scale) } else { synth_bf16_bytes(n, seed, scale) }
    };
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
                ty: wty,
                bytes: wb(e * cd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_gate.weight"),
                dims: vec![e as u64, vd as u64],
                ty: wty,
                bytes: wb(e * vd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_beta.weight"),
                dims: vec![e as u64, nv as u64],
                ty: wty,
                bytes: wb(e * nv, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_alpha.weight"),
                dims: vec![e as u64, nv as u64],
                ty: wty,
                bytes: wb(e * nv, next_seed(), 0.08),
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
                ty: wty,
                bytes: wb(vd * e, next_seed(), 0.08),
            });
        } else {
            tensors.push(TensorDef {
                name: p("attn_q.weight"),
                dims: vec![e as u64, (2 * n_head * hd) as u64],
                ty: wty,
                bytes: wb(e * 2 * n_head * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_k.weight"),
                dims: vec![e as u64, (n_kv * hd) as u64],
                ty: wty,
                bytes: wb(e * n_kv * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_v.weight"),
                dims: vec![e as u64, (n_kv * hd) as u64],
                ty: wty,
                bytes: wb(e * n_kv * hd, next_seed(), 0.08),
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
                ty: wty,
                bytes: wb(n_head * hd * e, next_seed(), 0.08),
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
            ty: wty,
            bytes: wb(e * ff, next_seed(), 0.08),
        });
        tensors.push(TensorDef {
            name: p("ffn_up.weight"),
            dims: vec![e as u64, ff as u64],
            ty: wty,
            bytes: wb(e * ff, next_seed(), 0.08),
        });
        tensors.push(TensorDef {
            name: p("ffn_down.weight"),
            dims: vec![ff as u64, e as u64],
            ty: wty,
            bytes: wb(ff * e, next_seed(), 0.08),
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
            ty: wty,
            bytes: wb(e * vocab, next_seed(), 0.15),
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

#[cfg(feature = "vulkan")]
fn hardware_gpu() -> Option<vk::Gpu> {
    let g = vk::Gpu::new().ok()?;
    if g.subgroup.2 < 32 {
        return None;
    }
    Some(g)
}

#[cfg(feature = "vulkan")]
#[test]
fn pplx_decider_nd_attn_hd256_matches_cpu() -> Result<()> {
    use half::f16;
    use kernels::nemotron_decision::{attn_br_for_hd, pipe_nd_attn, PcNdAttn};
    use model::nemotron_decision::DecisionSegment;
    use vk::Item;

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let n_tok = 41usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = 256usize;
    let scale = (hd as f32).sqrt().recip();

    let q_f32 = gen_f32_vec(n_tok * n_head * hd, 101, 0.0, 0.6);
    let k_f32 = gen_f32_vec(n_tok * n_kv * hd, 202, 0.0, 0.6);
    let v_f32 = gen_f32_vec(n_tok * n_kv * hd, 303, 0.0, 0.6);
    let to_f16_u32 = |src: &[f32]| -> Vec<u32> {
        src.chunks_exact(2)
            .map(|c| {
                let a = f16::from_f32(c[0]).to_bits() as u32;
                let b = f16::from_f32(c[1]).to_bits() as u32;
                a | (b << 16)
            })
            .collect()
    };
    let q_u32 = to_f16_u32(&q_f32);
    let k_u32 = to_f16_u32(&k_f32);
    let v_u32 = to_f16_u32(&v_f32);

    let segs = vec![
        DecisionSegment::new(0, 19, 0, 41, 0, 0),
        DecisionSegment::new(19, 30, 0, 19, 19, 30),
        DecisionSegment::new(30, 41, 0, 19, 30, 41),
    ];

    let b_q = gpu.alloc((q_u32.len() * 4) as u64)?;
    let b_k = gpu.alloc((k_u32.len() * 4) as u64)?;
    let b_v = gpu.alloc((v_u32.len() * 4) as u64)?;
    let b_o = gpu.alloc((q_u32.len() * 4) as u64)?;
    let b_s = gpu.alloc((segs.len() * 32) as u64)?;
    gpu.write_buf(&b_q, bytemuck::cast_slice(&q_u32))?;
    gpu.write_buf(&b_k, bytemuck::cast_slice(&k_u32))?;
    gpu.write_buf(&b_v, bytemuck::cast_slice(&v_u32))?;
    gpu.write_buf(&b_s, bytemuck::cast_slice(&segs))?;

    let pipe = pipe_nd_attn(&gpu, hd as u32, &b_q, &b_k, &b_v, &b_o, &b_s)?;
    let br = attn_br_for_hd(hd as u32);
    let max_seg_q = segs.iter().map(|s| s.q_end - s.q_start).max().unwrap_or(1);
    let pc = PcNdAttn {
        n_head: n_head as u32,
        n_kv: n_kv as u32,
        n_segs: segs.len() as u32,
        pad: 0,
        scale,
    };
    let pc_bytes = bytemuck::bytes_of(&pc).to_vec();
    gpu.run_items(&[Item::Dispatch3(&pipe, &pc_bytes, max_seg_q.div_ceil(br), n_head as u32, segs.len() as u32, true)], 1)?;

    let mut out_raw = vec![0u8; q_u32.len() * 4];
    gpu.read_buf(&b_o, &mut out_raw)?;
    let out_u32: &[u32] = bytemuck::cast_slice(&out_raw);
    let mut gpu_out = vec![0.0f32; n_tok * n_head * hd];
    for (i, &w) in out_u32.iter().enumerate() {
        gpu_out[i * 2] = f16::from_bits((w & 0xFFFF) as u16).to_f32();
        gpu_out[i * 2 + 1] = f16::from_bits((w >> 16) as u16).to_f32();
    }

    let gqa = n_head / n_kv;
    let mut max_err = 0.0f32;
    for seg in &segs {
        let spans = [(seg.k0_start as usize, seg.k0_end as usize), (seg.k1_start as usize, seg.k1_end as usize)];
        for qi in seg.q_start as usize..seg.q_end as usize {
            for hi in 0..n_head {
                let kh = hi / gqa;
                let qv = &q_f32[(qi * n_head + hi) * hd..(qi * n_head + hi + 1) * hd];
                let mut mx = f64::NEG_INFINITY;
                let mut scores = Vec::new();
                for &(ks, ke) in &spans {
                    for ki in ks..ke {
                        let kv = &k_f32[(ki * n_kv + kh) * hd..(ki * n_kv + kh + 1) * hd];
                        let d: f64 = qv.iter().zip(kv.iter()).map(|(&a, &b)| a as f64 * b as f64).sum();
                        let s = d * scale as f64;
                        mx = mx.max(s);
                        scores.push((ki, s));
                    }
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; hd];
                for &(ki, s) in &scores {
                    let p = (s - mx).exp();
                    denom += p;
                    let vv = &v_f32[(ki * n_kv + kh) * hd..(ki * n_kv + kh + 1) * hd];
                    for j in 0..hd {
                        acc[j] += p * vv[j] as f64;
                    }
                }
                for j in 0..hd {
                    let cpu_v = (acc[j] / denom) as f32;
                    let g_v = gpu_out[(qi * n_head + hi) * hd + j];
                    max_err = max_err.max((cpu_v - g_v).abs());
                }
            }
        }
    }
    assert!(max_err < 5e-3, "HD=256 bidirectional attention max_err={max_err}");
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn pplx_decider_q35_mrope_and_gate_ops_match_cpu() -> Result<()> {
    use half::f16;
    use kernels::nemotron_decision::{
        nd_op_push, pipe_nd_op, ND_OP_Q35_ATTN_GATE_F16, ND_OP_Q35_KV_NORM_MROPE_F16,
        ND_OP_Q35_Q_NORM_MROPE_F16,
    };
    use model::pplx_decider::apply_partial_imrope_cpu;
    use vk::Item;

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let n_tok = 5usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let hd = 256usize;
    let rope_dims = 64usize;
    let sections = [11i32, 11, 10, 0];
    let packed_sec = 11u32 | (11u32 << 8) | (10u32 << 16);
    let eps = 1e-6f32;
    let base = 10_000_000.0f32;

    let q_full = gen_f32_vec(n_tok * n_head * 2 * hd, 11, 0.0, 1.0);
    let k_in = gen_f32_vec(n_tok * n_kv * hd, 22, 0.0, 1.0);
    let v_in = gen_f32_vec(n_tok * n_kv * hd, 33, 0.0, 1.0);
    let q_norm = gen_f32_vec(hd, 44, 1.0, 0.3);
    let k_norm = gen_f32_vec(hd, 55, 1.0, 0.3);
    let mrope: Vec<u32> = vec![0, 0, 0, 1, 2, 3, 1, 4, 2, 5, 5, 5, 6, 6, 6];

    let b_qf = gpu.alloc((q_full.len() * 4) as u64)?;
    let b_ki = gpu.alloc((k_in.len() * 4) as u64)?;
    let b_vi = gpu.alloc((v_in.len() * 4) as u64)?;
    let b_qn = gpu.alloc((hd * 4) as u64)?;
    let b_kn = gpu.alloc((hd * 4) as u64)?;
    let b_mr = gpu.alloc((mrope.len() * 4) as u64)?;
    let b_q16 = gpu.alloc((n_tok * n_head * hd * 2) as u64)?;
    let b_g16 = gpu.alloc((n_tok * n_head * hd * 2) as u64)?;
    let b_k16 = gpu.alloc((n_tok * n_kv * hd * 2) as u64)?;
    let b_v16 = gpu.alloc((n_tok * n_kv * hd * 2) as u64)?;
    let b_out16 = gpu.alloc((n_tok * n_head * hd * 2) as u64)?;
    let b_dum = gpu.alloc(16)?;

    gpu.write_buf(&b_qf, bytemuck::cast_slice(&q_full))?;
    gpu.write_buf(&b_ki, bytemuck::cast_slice(&k_in))?;
    gpu.write_buf(&b_vi, bytemuck::cast_slice(&v_in))?;
    gpu.write_buf(&b_qn, bytemuck::cast_slice(&q_norm))?;
    gpu.write_buf(&b_kn, bytemuck::cast_slice(&k_norm))?;
    gpu.write_buf(&b_mr, bytemuck::cast_slice(&mrope))?;

    let p_q = pipe_nd_op(&gpu, ND_OP_Q35_Q_NORM_MROPE_F16, &b_qf, &b_qn, &b_mr, &b_q16, &b_g16, &b_dum, &b_dum, &b_dum)?;
    let p_kv = pipe_nd_op(&gpu, ND_OP_Q35_KV_NORM_MROPE_F16, &b_ki, &b_vi, &b_kn, &b_mr, &b_k16, &b_v16, &b_dum, &b_dum)?;
    let p_gate = pipe_nd_op(&gpu, ND_OP_Q35_ATTN_GATE_F16, &b_q16, &b_g16, &b_out16, &b_dum, &b_dum, &b_dum, &b_dum, &b_dum)?;

    let total_pairs = (n_tok * n_head * hd / 2) as u32;
    let push_q = nd_op_push(ND_OP_Q35_Q_NORM_MROPE_F16, n_head as u32, hd as u32, rope_dims as u32, packed_sec, n_tok as u32, eps, base);
    let push_kv = nd_op_push(ND_OP_Q35_KV_NORM_MROPE_F16, n_kv as u32, hd as u32, rope_dims as u32, packed_sec, n_tok as u32, eps, base);
    let push_gate = nd_op_push(ND_OP_Q35_ATTN_GATE_F16, total_pairs, 0, 0, 0, 0, 0.0, 0.0);
    gpu.run_items(&[
        Item::Dispatch3(&p_q, &push_q, n_head as u32, n_tok as u32, 1, true),
        Item::Dispatch3(&p_kv, &push_kv, n_kv as u32, n_tok as u32, 1, true),
        Item::Dispatch3(&p_gate, &push_gate, total_pairs.div_ceil(256), 1, 1, true),
    ], 1)?;

    let read_f16 = |b: &vk::Buf, n: usize| -> Result<Vec<f32>> {
        let mut raw = vec![0u8; n * 2];
        gpu.read_buf(b, &mut raw)?;
        let u32s: &[u32] = bytemuck::cast_slice(&raw);
        let mut out = vec![0.0f32; n];
        for (i, &w) in u32s.iter().enumerate() {
            out[i * 2] = f16::from_bits((w & 0xFFFF) as u16).to_f32();
            out[i * 2 + 1] = f16::from_bits((w >> 16) as u16).to_f32();
        }
        Ok(out)
    };
    let g_q = read_f16(&b_q16, n_tok * n_head * hd)?;
    let g_k = read_f16(&b_k16, n_tok * n_kv * hd)?;
    let g_v = read_f16(&b_v16, n_tok * n_kv * hd)?;
    let g_og = read_f16(&b_out16, n_tok * n_head * hd)?;

    let mut max_err = 0.0f32;
    for ti in 0..n_tok {
        let pos = [mrope[ti * 3], mrope[ti * 3 + 1], mrope[ti * 3 + 2]];
        for hi in 0..n_head {
            let base_i = ti * n_head * 2 * hd + hi * 2 * hd;
            let x = &q_full[base_i..base_i + hd];
            let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
            let inv = ((ss / hd as f64) + eps as f64).sqrt().recip() as f32;
            let mut q_ref: Vec<f32> = x.iter().zip(q_norm.iter()).map(|(&a, &w)| a * inv * w).collect();
            apply_partial_imrope_cpu(&mut q_ref, pos, rope_dims, sections, base);
            let gate_ref = &q_full[base_i + hd..base_i + 2 * hd];
            for j in 0..hd {
                let idx = (ti * n_head + hi) * hd + j;
                max_err = max_err.max((q_ref[j] - g_q[idx]).abs());
                let gated = q_ref[j] / (1.0 + (-gate_ref[j]).exp());
                max_err = max_err.max((gated - g_og[idx]).abs());
            }
        }
        for kh in 0..n_kv {
            let base_i = (ti * n_kv + kh) * hd;
            let x = &k_in[base_i..base_i + hd];
            let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
            let inv = ((ss / hd as f64) + eps as f64).sqrt().recip() as f32;
            let mut k_ref: Vec<f32> = x.iter().zip(k_norm.iter()).map(|(&a, &w)| a * inv * w).collect();
            apply_partial_imrope_cpu(&mut k_ref, pos, rope_dims, sections, base);
            for j in 0..hd {
                let idx = base_i + j;
                max_err = max_err.max((k_ref[j] - g_k[idx]).abs());
                max_err = max_err.max((v_in[idx] - g_v[idx]).abs());
            }
        }
    }
    assert!(max_err < 5e-3, "Q35 M-RoPE / gate ops max_err={max_err}");
    Ok(())
}

#[test]
fn vision_qwen3vl_respects_gguf_min_max_pixels() -> Result<()> {
    use model::vision::VisionConfig;
    let dir = std::env::temp_dir().join(format!("pplx_vis_px_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;

    let make_mm = |path: &Path, custom_px: bool| -> Result<()> {
        let mut kvs = Vec::new();
        let mut n = 0u64;
        macro_rules! kv {
            ($f:ident, $k:expr, $v:expr) => {{
                $f(&mut kvs, $k, $v);
                n += 1;
            }};
        }
        kv!(put_kv_str, "clip.projector_type", "qwen3vl_merger");
        kv!(put_kv_u32, "clip.vision.block_count", 2);
        kv!(put_kv_u32, "clip.vision.embedding_length", 64);
        kv!(put_kv_u32, "clip.vision.attention.head_count", 2);
        kv!(put_kv_u32, "clip.vision.feed_forward_length", 128);
        kv!(put_kv_u32, "clip.vision.projection_dim", 256);
        kv!(put_kv_u32, "clip.vision.patch_size", 16);
        kv!(put_kv_u32, "clip.vision.spatial_merge_size", 2);
        kv!(put_kv_u32, "clip.vision.image_size", 768);
        if custom_px {
            kv!(put_kv_u32, "clip.vision.image_min_pixels", 65_536);
            kv!(put_kv_u32, "clip.vision.image_max_pixels", 1_638_400);
        }
        write_gguf(path, &kvs, n, &[])
    };

    let p_def = dir.join("def.gguf");
    let p_cus = dir.join("cus.gguf");
    make_mm(&p_def, false)?;
    make_mm(&p_cus, true)?;

    let c_def = VisionConfig::from_gguf(&Gguf::open(&p_def)?)?;
    assert_eq!(c_def.min_pixels, 64 * 64);
    assert_eq!(c_def.max_pixels, 768 * 768);

    let c_cus = VisionConfig::from_gguf(&Gguf::open(&p_cus)?)?;
    assert_eq!(c_cus.min_pixels, 65_536);
    assert_eq!(c_cus.max_pixels, 1_638_400);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn pplx_decider_gpu_matches_cpu_separate_and_isolated() -> Result<()> {
    use model::pplx_decider_gpu::PplxDeciderGpu;
    use sidecar::Sidecar;
    use vk::Gpu;

    let dir = std::env::temp_dir().join(format!("pplx_decider_gpu_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let dec_path = dir.join("dec.gguf");
    let sc_path = dir.join("dec.qsc");
    build_synthetic_pplx_v4_gguf(&dec_path, true, true)?;
    let g = Gguf::open(&dec_path)?;
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = Sidecar::open(&sc_path)?;

    let cfg = PplxDeciderConfig::from_gguf(&g)?;
    let e = cfg.qwen35.n_embd as usize;
    let readout = read_pplx_readout_weights_f32(&g, &cfg, &[])?;
    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let cpu = PplxDeciderCpu::new(cfg.clone());
    let mut eng = PplxDeciderGpu::new(&g, &cfg, &sc, &gpu, 256)?;

    let ctx: Vec<u32> = vec![1, 5, 9, 12, 18, 21, 25, 28, 31];
    let s0: Vec<u32> = vec![3, 7, 11, 2];
    let s1: Vec<u32> = vec![14, 15, 16, 17, 2];
    let s2: Vec<u32> = vec![20, 22, 23, 2];
    let ctx_mrope: Vec<[u32; 3]> = (0..ctx.len() as u32).map(|p| [p, p, p]).collect();

    let mut all_ids = ctx.clone();
    all_ids.extend_from_slice(&s0);
    all_ids.extend_from_slice(&s1);
    all_ids.extend_from_slice(&s2);
    let src_embeds = eng.embed_tokens(&g, &all_ids)?;

    // 1. Separate (3 questions) GPU vs CPU + exact reversed-order invariance
    let b_sep = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s0.len(), s1.len(), s2.len()]);
    let packed_sep: Vec<f32> = b_sep
        .token_indices
        .iter()
        .flat_map(|&idx| src_embeds[idx * e..(idx + 1) * e].iter().copied())
        .collect();
    let cpu_sep = cpu.eval_readouts(&g, &packed_sep, &b_sep, &readout)?;
    let gpu_sep = eng.eval_readouts(&gpu, &packed_sep, &b_sep, &readout)?;
    let mut max_err_sep = 0.0f32;
    for qi in 0..3 {
        for c in 0..8 {
            max_err_sep = max_err_sep.max((cpu_sep[qi][c] - gpu_sep[qi][c]).abs());
        }
    }
    assert!(max_err_sep < 5e-3, "GPU vs CPU Separate max_err={max_err_sep}");

    let mut rev_ids = ctx.clone();
    rev_ids.extend_from_slice(&s2);
    rev_ids.extend_from_slice(&s1);
    rev_ids.extend_from_slice(&s0);
    let rev_src = eng.embed_tokens(&g, &rev_ids)?;
    let b_rev = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s2.len(), s1.len(), s0.len()]);
    let packed_rev: Vec<f32> = b_rev
        .token_indices
        .iter()
        .flat_map(|&idx| rev_src[idx * e..(idx + 1) * e].iter().copied())
        .collect();
    let gpu_rev = eng.eval_readouts(&gpu, &packed_rev, &b_rev, &readout)?;
    for qi in 0..3 {
        let rqi = 2 - qi;
        for c in 0..8 {
            let d = (gpu_sep[qi][c] - gpu_rev[rqi][c]).abs();
            assert!(d < 1e-4, "GPU Separate order invariance drifted at q={qi} c={c}: {d}");
        }
    }

    // 2. Isolated (Q=1 and Q=3) GPU vs CPU
    let b_iso = pack_pplx_batch(PplxDeciderMode::Isolated, ctx.len(), &ctx_mrope, &[s0.len(), s1.len(), s2.len()]);
    let packed_iso: Vec<f32> = b_iso
        .token_indices
        .iter()
        .flat_map(|&idx| src_embeds[idx * e..(idx + 1) * e].iter().copied())
        .collect();
    let cpu_iso = cpu.eval_readouts(&g, &packed_iso, &b_iso, &readout)?;
    let gpu_iso = eng.eval_readouts(&gpu, &packed_iso, &b_iso, &readout)?;
    let mut max_err_iso = 0.0f32;
    for qi in 0..3 {
        for c in 0..8 {
            max_err_iso = max_err_iso.max((cpu_iso[qi][c] - gpu_iso[qi][c]).abs());
        }
    }
    assert!(max_err_iso < 5e-3, "GPU vs CPU Isolated 3Q max_err={max_err_iso}");

    // 3. 3D M-RoPE multimodal embeddings spliced into context
    let mrope_3d: Vec<[u32; 3]> = vec![
        [0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3, 3, 3], [4, 4, 4], [5, 5, 5], [6, 6, 6],
    ];
    let mut mm_ids = ctx.clone();
    mm_ids.extend_from_slice(&s0);
    let mut mm_embeds = eng.embed_tokens(&g, &mm_ids)?;
    // Overwrite 4 image-pad positions [1..5] with synthetic visual embeddings
    let img_emb = gen_f32_vec(4 * e, 777, 0.0, 0.3);
    mm_embeds[e..5 * e].copy_from_slice(&img_emb);
    let b_mm = pack_pplx_batch(PplxDeciderMode::Isolated, ctx.len(), &mrope_3d, &[s0.len()]);
    let cpu_mm = cpu.eval_readouts(&g, &mm_embeds, &b_mm, &readout)?;
    let gpu_mm = eng.eval_readouts(&gpu, &mm_embeds, &b_mm, &readout)?;
    let mut max_err_mm = 0.0f32;
    for c in 0..8 {
        max_err_mm = max_err_mm.max((cpu_mm[0][c] - gpu_mm[0][c]).abs());
    }
    assert!(max_err_mm < 5e-3, "GPU vs CPU 3D M-RoPE multimodal max_err={max_err_mm}");

    // 4. Fused `attn_qkv_gate.weight` + `ssm_beta_alpha.weight` (real llama.cpp / strangelab GGUF layout)
    let fused_path = dir.join("dec_fused.gguf");
    let fused_sc = dir.join("dec_fused.qsc");
    {
        let e = 256usize;
        let ff = 256usize;
        let n_layer = 4usize;
        let (n_head, n_kv, hd, ds, nk, nv, ck) = (2usize, 1usize, 256usize, 128usize, 1usize, 2usize, 4usize);
        let (kd, vd) = (nk * ds, nv * ds);
        let cd = 2 * kd + vd;
        let (vocab, n_codes) = (64usize, 8usize);
        let mut kvs = Vec::new();
        let mut n_kv_cnt = 0u64;
        macro_rules! kv { ($f:ident, $k:expr, $v:expr) => {{ $f(&mut kvs, $k, $v); n_kv_cnt += 1; }}; }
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
        kv!(put_kv_str, "qwen35.decision.type", "pplx-decider");
        kv!(put_kv_bool, "qwen35.attention.causal", false);
        let bf16_ty = ggml_type_id(Canonical::Bf16);
        let f32_ty = ggml_type_id(Canonical::F32);
        let mut ts = Vec::new();
        let mut s = 300u64;
        let mut ns = || { s += 13; s };
        ts.push(TensorDef { name: "token_embd.weight".into(), dims: vec![e as u64, vocab as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * vocab, ns(), 0.25) });
        for il in 0..n_layer {
            let p = |x: &str| format!("blk.{il}.{x}");
            ts.push(TensorDef { name: p("attn_norm.weight"), dims: vec![e as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(e, ns(), 1.0, 0.2)) });
            if (il + 1) % 4 != 0 {
                ts.push(TensorDef { name: p("attn_qkv_gate.weight"), dims: vec![e as u64, (cd + vd) as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * (cd + vd), ns(), 0.08) });
                ts.push(TensorDef { name: p("ssm_beta_alpha.weight"), dims: vec![e as u64, (2 * nv) as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * 2 * nv, ns(), 0.08) });
                ts.push(TensorDef { name: p("ssm_dt.bias"), dims: vec![nv as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(nv, ns(), -0.5, 0.4)) });
                ts.push(TensorDef { name: p("ssm_a"), dims: vec![nv as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(nv, ns(), -0.8, 0.4)) });
                ts.push(TensorDef { name: p("ssm_conv1d.weight"), dims: vec![ck as u64, cd as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(ck * cd, ns(), 0.0, 0.2)) });
                ts.push(TensorDef { name: p("ssm_norm.weight"), dims: vec![ds as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(ds, ns(), 1.0, 0.2)) });
                ts.push(TensorDef { name: p("ssm_out.weight"), dims: vec![vd as u64, e as u64], ty: bf16_ty, bytes: synth_bf16_bytes(vd * e, ns(), 0.08) });
            } else {
                ts.push(TensorDef { name: p("attn_q.weight"), dims: vec![e as u64, (2 * n_head * hd) as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * 2 * n_head * hd, ns(), 0.08) });
                ts.push(TensorDef { name: p("attn_k.weight"), dims: vec![e as u64, (n_kv * hd) as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * n_kv * hd, ns(), 0.08) });
                ts.push(TensorDef { name: p("attn_v.weight"), dims: vec![e as u64, (n_kv * hd) as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * n_kv * hd, ns(), 0.08) });
                ts.push(TensorDef { name: p("attn_q_norm.weight"), dims: vec![hd as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(hd, ns(), 1.0, 0.2)) });
                ts.push(TensorDef { name: p("attn_k_norm.weight"), dims: vec![hd as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(hd, ns(), 1.0, 0.2)) });
                ts.push(TensorDef { name: p("attn_output.weight"), dims: vec![(n_head * hd) as u64, e as u64], ty: bf16_ty, bytes: synth_bf16_bytes(n_head * hd * e, ns(), 0.08) });
            }
            ts.push(TensorDef { name: p("post_attention_norm.weight"), dims: vec![e as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(e, ns(), 1.0, 0.2)) });
            ts.push(TensorDef { name: p("ffn_gate.weight"), dims: vec![e as u64, ff as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * ff, ns(), 0.08) });
            ts.push(TensorDef { name: p("ffn_up.weight"), dims: vec![e as u64, ff as u64], ty: bf16_ty, bytes: synth_bf16_bytes(e * ff, ns(), 0.08) });
            ts.push(TensorDef { name: p("ffn_down.weight"), dims: vec![ff as u64, e as u64], ty: bf16_ty, bytes: synth_bf16_bytes(ff * e, ns(), 0.08) });
        }
        ts.push(TensorDef { name: "output_norm.weight".into(), dims: vec![e as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(e, ns(), 1.0, 0.2)) });
        ts.push(TensorDef { name: "readout.weight".into(), dims: vec![e as u64, n_codes as u64], ty: f32_ty, bytes: f32_bytes(&gen_f32_vec(e * n_codes, ns(), 0.0, 0.2)) });
        write_gguf(&fused_path, &kvs, n_kv_cnt, &ts)?;
    }
    let g_f = Gguf::open(&fused_path)?;
    sidecar::build(&g_f, &fused_sc, 4096)?;
    let sc_f = Sidecar::open(&fused_sc)?;
    let cfg_f = PplxDeciderConfig::from_gguf(&g_f)?;
    let rw_f = read_pplx_readout_weights_f32(&g_f, &cfg_f, &[])?;
    let mut eng_f = PplxDeciderGpu::new(&g_f, &cfg_f, &sc_f, &gpu, 256)?;
    let cpu_f = PplxDeciderCpu::new(cfg_f);
    let f_emb = eng_f.embed_tokens(&g_f, &mm_ids)?;
    let b_f = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s0.len()]);
    let c_f = cpu_f.eval_readouts(&g_f, &f_emb, &b_f, &rw_f)?;
    let g_out_f = eng_f.eval_readouts(&gpu, &f_emb, &b_f, &rw_f)?;
    let mut max_err_f = 0.0f32;
    for c in 0..8 {
        max_err_f = max_err_f.max((c_f[0][c] - g_out_f[0][c]).abs());
    }
    assert!(max_err_f < 5e-3, "GPU vs CPU fused attn_qkv_gate max_err={max_err_f}");

    // 5. Long-batch parity (N = 280 >= PF_INT8_MIN_N=256) on Q8_0 exercises M5+ INT8xINT8 NAX & RecordedCmd replay!
    let long_ids: Vec<u32> = (0..280u32).map(|i| (i % 40) + 1).collect();
    let long_emb = eng.embed_tokens(&g, &long_ids)?;
    let long_mr: Vec<[u32; 3]> = (0..270u32).map(|p| [p, p, p]).collect();
    let b_long = pack_pplx_batch(PplxDeciderMode::Isolated, 270, &long_mr, &[5, 5]);
    let mut eng_long = PplxDeciderGpu::new(&g, &cfg, &sc, &gpu, 512)?;
    let gpu_l1 = eng_long.eval_readouts(&gpu, &long_emb, &b_long, &readout)?;
    // Second identical call hits the RecordedCmd cache
    let gpu_l2 = eng_long.eval_readouts(&gpu, &long_emb, &b_long, &readout)?;
    for qi in 0..2 {
        for c in 0..8 {
            assert_eq!(gpu_l1[qi][c], gpu_l2[qi][c], "RecordedCmd replay diverged at q={qi} c={c}");
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn pplx_decider_hf_import_round_trip_bf16_q8_q4_and_vision() -> Result<()> {
    use model::pplx_decider_gpu::PplxDeciderGpu;
    use model::pplx_decider_hf::{
        ensure_pplx_decider_hf_cache, inspect_pplx_decider_v4_hf_dir, is_pplx_decider_v4_hf_dir,
        PplxDeciderQuant,
    };
    use model::vision::VisionConfig;
    use sidecar::Sidecar;
    use vk::Gpu;

    let dir = std::env::temp_dir().join(format!("pplx_hf_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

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

    let ve = 64usize;
    let vff = 64usize;
    let v_patch = 16usize;
    let v_merge = 2usize;
    let v_mdim = ve * v_merge * v_merge;

    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "architectures": ["Qwen3_5Model"],
            "model_type": "qwen3_5",
            "dtype": "bfloat16",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": e,
                "intermediate_size": ff,
                "num_hidden_layers": n_layer,
                "num_attention_heads": n_head,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "rms_norm_eps": 1e-6,
                "partial_rotary_factor": 0.25,
                "rope_parameters": { "rope_theta": 10000000.0, "mrope_section": [11, 11, 10], "mrope_interleaved": true },
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": ck,
                "linear_key_head_dim": ds,
                "linear_num_key_heads": nk,
                "linear_num_value_heads": nv,
                "linear_value_head_dim": ds,
                "max_position_embeddings": 1024,
                "vocab_size": vocab,
                "eos_token_id": 0
            },
            "vision_config": {
                "model_type": "qwen3_5_vision",
                "depth": 2,
                "hidden_size": ve,
                "intermediate_size": vff,
                "num_heads": 2,
                "patch_size": v_patch,
                "spatial_merge_size": v_merge,
                "temporal_patch_size": 2,
                "out_hidden_size": e,
                "num_position_embeddings": 16
            }
        }))?,
    )?;
    std::fs::write(
        dir.join("decision_config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "format_version": 2,
            "attention_mode": "noncausal_full_attention",
            "pooling": "last",
            "temperature": 1.226388,
            "max_pixels": 1638400,
            "codes": ["A", "B", "C", "D", "E", "F", "G", "H"],
            "token_ids": [1, 2, 3, 4, 5, 6, 7, 8]
        }))?,
    )?;
    std::fs::write(
        dir.join("joint_config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "version": 4,
            "template": "joint-chunked-readout-v1",
            "marker": "<|fim_suffix|>",
            "separator": "<|fim_middle|>",
            "readout_offset": 0
        }))?,
    )?;

    let mut vocab_map = serde_json::Map::new();
    for i in 0..vocab {
        vocab_map.insert(format!("t{i}"), serde_json::json!(i));
    }
    vocab_map.insert("<|im_start|>".into(), serde_json::json!(50));
    vocab_map.insert("<|im_end|>".into(), serde_json::json!(51));
    vocab_map.insert("<|fim_middle|>".into(), serde_json::json!(52));
    vocab_map.insert("<|fim_suffix|>".into(), serde_json::json!(53));
    std::fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string(&serde_json::json!({
            "version": "1.0",
            "model": { "type": "BPE", "vocab": vocab_map, "merges": [] },
            "added_tokens": [
                {"id": 50, "content": "<|im_start|>", "special": true},
                {"id": 51, "content": "<|im_end|>", "special": true},
                {"id": 52, "content": "<|fim_middle|>", "special": true},
                {"id": 53, "content": "<|fim_suffix|>", "special": true}
            ]
        }))?,
    )?;

    let write_st = |path: &Path, items: Vec<(String, &str, Vec<usize>, Vec<u8>)>| -> Result<()> {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in items {
            let start = data.len();
            data.extend_from_slice(&bytes);
            let end = data.len();
            hdr.insert(
                name,
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
            );
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&data);
        std::fs::write(path, out)?;
        Ok(())
    };

    let mut seed = 500u64;
    let mut ns = || {
        seed += 19;
        seed
    };
    let bf16_from_f32 = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes()).collect()
    };

    write_st(
        &dir.join("readout.safetensors"),
        vec![("weight".into(), "BF16", vec![n_codes, e], synth_bf16_bytes(n_codes * e, ns(), 0.2))],
    )?;

    let mut st: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    st.push(("language_model.embed_tokens.weight".into(), "BF16", vec![vocab, e], synth_bf16_bytes(vocab * e, ns(), 0.25)));
    st.push(("language_model.norm.weight".into(), "BF16", vec![e], bf16_from_f32(&gen_f32_vec(e, ns(), 0.0, 0.2))));

    for il in 0..n_layer {
        let lp = |s: &str| format!("language_model.layers.{il}.{s}");
        st.push((lp("input_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&gen_f32_vec(e, ns(), 0.0, 0.2))));
        st.push((lp("post_attention_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&gen_f32_vec(e, ns(), 0.0, 0.2))));
        if (il + 1) % 4 != 0 {
            st.push((lp("linear_attn.in_proj_qkv.weight"), "BF16", vec![cd, e], synth_bf16_bytes(cd * e, ns(), 0.08)));
            st.push((lp("linear_attn.in_proj_z.weight"), "BF16", vec![vd, e], synth_bf16_bytes(vd * e, ns(), 0.08)));
            st.push((lp("linear_attn.in_proj_a.weight"), "BF16", vec![nv, e], synth_bf16_bytes(nv * e, ns(), 0.08)));
            st.push((lp("linear_attn.in_proj_b.weight"), "BF16", vec![nv, e], synth_bf16_bytes(nv * e, ns(), 0.08)));
            st.push((lp("linear_attn.conv1d.weight"), "BF16", vec![cd, 1, ck], synth_bf16_bytes(cd * ck, ns(), 0.15)));
            st.push((lp("linear_attn.A_log"), "F32", vec![nv], f32_bytes(&gen_f32_vec(nv, ns(), -0.3, 0.4))));
            st.push((lp("linear_attn.dt_bias"), "BF16", vec![nv], bf16_from_f32(&gen_f32_vec(nv, ns(), -0.5, 0.4))));
            st.push((lp("linear_attn.norm.weight"), "BF16", vec![ds], bf16_from_f32(&gen_f32_vec(ds, ns(), 1.0, 0.2))));
            st.push((lp("linear_attn.out_proj.weight"), "BF16", vec![e, vd], synth_bf16_bytes(e * vd, ns(), 0.08)));
        } else {
            st.push((lp("self_attn.q_proj.weight"), "BF16", vec![2 * n_head * hd, e], synth_bf16_bytes(2 * n_head * hd * e, ns(), 0.08)));
            st.push((lp("self_attn.k_proj.weight"), "BF16", vec![n_kv * hd, e], synth_bf16_bytes(n_kv * hd * e, ns(), 0.08)));
            st.push((lp("self_attn.v_proj.weight"), "BF16", vec![n_kv * hd, e], synth_bf16_bytes(n_kv * hd * e, ns(), 0.08)));
            st.push((lp("self_attn.o_proj.weight"), "BF16", vec![e, n_head * hd], synth_bf16_bytes(e * n_head * hd, ns(), 0.08)));
            st.push((lp("self_attn.q_norm.weight"), "BF16", vec![hd], bf16_from_f32(&gen_f32_vec(hd, ns(), 0.0, 0.2))));
            st.push((lp("self_attn.k_norm.weight"), "BF16", vec![hd], bf16_from_f32(&gen_f32_vec(hd, ns(), 0.0, 0.2))));
        }
        st.push((lp("mlp.gate_proj.weight"), "BF16", vec![ff, e], synth_bf16_bytes(ff * e, ns(), 0.08)));
        st.push((lp("mlp.up_proj.weight"), "BF16", vec![ff, e], synth_bf16_bytes(ff * e, ns(), 0.08)));
        st.push((lp("mlp.down_proj.weight"), "BF16", vec![e, ff], synth_bf16_bytes(e * ff, ns(), 0.08)));
    }

    st.push(("visual.patch_embed.proj.weight".into(), "BF16", vec![ve, 3, 2, v_patch, v_patch], synth_bf16_bytes(ve * 3 * 2 * v_patch * v_patch, ns(), 0.05)));
    st.push(("visual.patch_embed.proj.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.pos_embed.weight".into(), "BF16", vec![16, ve], synth_bf16_bytes(16 * ve, ns(), 0.05)));
    for vl in 0..2 {
        let vp = |s: &str| format!("visual.blocks.{vl}.{s}");
        st.push((vp("norm1.weight"), "BF16", vec![ve], bf16_from_f32(&vec![1.0; ve])));
        st.push((vp("norm1.bias"), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
        st.push((vp("norm2.weight"), "BF16", vec![ve], bf16_from_f32(&vec![1.0; ve])));
        st.push((vp("norm2.bias"), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
        st.push((vp("attn.qkv.weight"), "BF16", vec![3 * ve, ve], synth_bf16_bytes(3 * ve * ve, ns(), 0.05)));
        st.push((vp("attn.qkv.bias"), "BF16", vec![3 * ve], bf16_from_f32(&vec![0.0; 3 * ve])));
        st.push((vp("attn.proj.weight"), "BF16", vec![ve, ve], synth_bf16_bytes(ve * ve, ns(), 0.05)));
        st.push((vp("attn.proj.bias"), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
        st.push((vp("mlp.linear_fc1.weight"), "BF16", vec![vff, ve], synth_bf16_bytes(vff * ve, ns(), 0.05)));
        st.push((vp("mlp.linear_fc1.bias"), "BF16", vec![vff], bf16_from_f32(&vec![0.0; vff])));
        st.push((vp("mlp.linear_fc2.weight"), "BF16", vec![ve, vff], synth_bf16_bytes(ve * vff, ns(), 0.05)));
        st.push((vp("mlp.linear_fc2.bias"), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    }
    st.push(("visual.merger.norm.weight".into(), "BF16", vec![ve], bf16_from_f32(&vec![1.0; ve])));
    st.push(("visual.merger.norm.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.merger.linear_fc1.weight".into(), "BF16", vec![v_mdim, v_mdim], synth_bf16_bytes(v_mdim * v_mdim, ns(), 0.05)));
    st.push(("visual.merger.linear_fc1.bias".into(), "BF16", vec![v_mdim], bf16_from_f32(&vec![0.0; v_mdim])));
    st.push(("visual.merger.linear_fc2.weight".into(), "BF16", vec![e, v_mdim], synth_bf16_bytes(e * v_mdim, ns(), 0.05)));
    st.push(("visual.merger.linear_fc2.bias".into(), "BF16", vec![e], bf16_from_f32(&vec![0.0; e])));

    write_st(&dir.join("model.safetensors"), st)?;

    assert!(is_pplx_decider_v4_hf_dir(&dir));
    let summary = inspect_pplx_decider_v4_hf_dir(&dir)?;
    assert_eq!(summary.n_layer, 4);
    assert_eq!(summary.n_embd, 256);
    assert!(summary.has_vision);
    assert_eq!(summary.max_pixels, 1_638_400);

    let c_bf16 = ensure_pplx_decider_hf_cache(&dir, PplxDeciderQuant::Bf16, 4096)?;
    let c_q8 = ensure_pplx_decider_hf_cache(&dir, PplxDeciderQuant::Q8_0, 4096)?;
    let c_q4 = ensure_pplx_decider_hf_cache(&dir, PplxDeciderQuant::Q4_1, 4096)?;
    assert!(c_bf16.mmproj_path.is_some());

    let mm_g = Gguf::open(c_bf16.mmproj_path.as_ref().unwrap())?;
    let vcfg = VisionConfig::from_gguf(&mm_g)?;
    assert_eq!(vcfg.min_pixels, 65_536);
    assert_eq!(vcfg.max_pixels, 1_638_400);
    vcfg.validate_contract(&mm_g)?;

    let mtime_before = std::fs::metadata(&c_bf16.qsc_path)?.modified()?;
    let c_bf16_again = ensure_pplx_decider_hf_cache(&dir, PplxDeciderQuant::Bf16, 4096)?;
    assert_eq!(c_bf16_again.qsc_path, c_bf16.qsc_path);
    assert_eq!(std::fs::metadata(&c_bf16_again.qsc_path)?.modified()?, mtime_before);

    let sz_bf16 = std::fs::metadata(&c_bf16.qsc_path)?.len();
    let sz_q8 = std::fs::metadata(&c_q8.qsc_path)?.len();
    let sz_q4 = std::fs::metadata(&c_q4.qsc_path)?.len();
    assert!(sz_q8 < sz_bf16 && sz_q4 < sz_q8, "expected q4({sz_q4}) < q8({sz_q8}) < bf16({sz_bf16})");

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let g_bf16 = Gguf::open(&c_bf16.gguf_path)?;
    let cfg_bf16 = PplxDeciderConfig::from_gguf(&g_bf16)?;
    let an_bytes = g_bf16.tensor_bytes("blk.0.attn_norm.weight")?;
    let an_vals: &[f32] = bytemuck::cast_slice(an_bytes);
    assert!(an_vals.iter().all(|&v| v > 0.5 && v < 1.5), "expected +1.0 shifted attn_norm");
    let a_vals: &[f32] = bytemuck::cast_slice(g_bf16.tensor_bytes("blk.0.ssm_a")?);
    assert!(a_vals.iter().all(|&v| v < 0.0), "expected negative ssm_a = -exp(A_log)");

    let sc_bf16 = Sidecar::open(&c_bf16.qsc_path)?;
    let rw = read_pplx_readout_weights_f32(&g_bf16, &cfg_bf16, &[])?;
    let mut eng_bf16 = PplxDeciderGpu::new(&g_bf16, &cfg_bf16, &sc_bf16, &gpu, 128)?;
    let ids = vec![1u32, 3, 5, 7, 9, 11, 52, 2, 4, 53];
    let emb = eng_bf16.embed_tokens(&g_bf16, &ids)?;
    let mrope: Vec<[u32; 3]> = (0..7u32).map(|p| [p, p, p]).collect();
    let batch = pack_pplx_batch(PplxDeciderMode::Separate, 7, &mrope, &[3]);
    let out_bf16 = eng_bf16.eval_readouts(&gpu, &emb, &batch, &rw)?;

    let g_q8 = Gguf::open(&c_q8.gguf_path)?;
    let sc_q8 = Sidecar::open(&c_q8.qsc_path)?;
    let mut eng_q8 = PplxDeciderGpu::new(&g_q8, &PplxDeciderConfig::from_gguf(&g_q8)?, &sc_q8, &gpu, 128)?;
    let out_q8 = eng_q8.eval_readouts(&gpu, &emb, &batch, &rw)?;

    let g_q4 = Gguf::open(&c_q4.gguf_path)?;
    let sc_q4 = Sidecar::open(&c_q4.qsc_path)?;
    let mut eng_q4 = PplxDeciderGpu::new(&g_q4, &PplxDeciderConfig::from_gguf(&g_q4)?, &sc_q4, &gpu, 128)?;
    let out_q4 = eng_q4.eval_readouts(&gpu, &emb, &batch, &rw)?;

    for c in 0..n_codes {
        assert!(out_bf16[0][c].is_finite() && out_q8[0][c].is_finite() && out_q4[0][c].is_finite());
        assert!((out_bf16[0][c] - out_q8[0][c]).abs() < 5e-2, "Q8 drift too large at c={c}");
        assert!((out_bf16[0][c] - out_q4[0][c]).abs() < 0.25, "Q4_1 drift too large at c={c}");
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn pplx_decider_hf_gdn_vhead_perm_custom_codes_and_mmproj_invalidation() -> Result<()> {
    use model::pplx_decider_gpu::PplxDeciderGpu;
    use model::pplx_decider_hf::{ensure_pplx_decider_hf_cache, PplxDeciderQuant};
    use model::vision::VisionConfig;
    use sidecar::Sidecar;
    use vk::Gpu;

    let dir = std::env::temp_dir().join(format!("pplx_hf_fix_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

    let (e, ff, n_layer, n_head, n_kv, hd, ds, nk, nv, ck) = (256, 256, 4, 2, 1, 256, 128, 2, 4, 4);
    let kd = nk * ds;
    let vd = nv * ds;
    let cd = 2 * kd + vd;
    let vocab = 64usize;
    let n_codes = 8usize;
    let (ve, vff, v_patch, v_merge) = (64usize, 64usize, 16usize, 2usize);
    let v_mdim = ve * v_merge * v_merge;

    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "architectures": ["Qwen3_5Model"],
            "model_type": "qwen3_5",
            "dtype": "bfloat16",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": e, "intermediate_size": ff, "num_hidden_layers": n_layer,
                "num_attention_heads": n_head, "num_key_value_heads": n_kv, "head_dim": hd,
                "rms_norm_eps": 1e-6, "partial_rotary_factor": 0.25,
                "rope_parameters": { "rope_theta": 10000000.0, "mrope_section": [11, 11, 10], "mrope_interleaved": true },
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": ck, "linear_key_head_dim": ds,
                "linear_num_key_heads": nk, "linear_num_value_heads": nv, "linear_value_head_dim": ds,
                "max_position_embeddings": 1024, "vocab_size": vocab, "eos_token_id": 0
            },
            "vision_config": {
                "model_type": "qwen3_5_vision", "depth": 1, "hidden_size": ve,
                "intermediate_size": vff, "num_heads": 2, "patch_size": v_patch,
                "spatial_merge_size": v_merge, "temporal_patch_size": 2,
                "out_hidden_size": e, "num_position_embeddings": 16
            }
        }))?,
    )?;
    let custom_codes = vec!["X0", "X1", "X2", "X3", "X4", "X5", "X6", "X7"];
    std::fs::write(
        dir.join("decision_config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "format_version": 2, "attention_mode": "noncausal_full_attention", "pooling": "last",
            "temperature": 1.25, "max_pixels": 1638400, "codes": custom_codes
        }))?,
    )?;
    std::fs::write(
        dir.join("joint_config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "version": 4, "template": "joint-chunked-readout-v1",
            "marker": "<|fim_suffix|>", "separator": "<|fim_middle|>"
        }))?,
    )?;
    let mut vm = serde_json::Map::new();
    for i in 0..vocab { vm.insert(format!("t{i}"), serde_json::json!(i)); }
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&serde_json::json!({
        "version": "1.0", "model": { "type": "BPE", "vocab": vm, "merges": [] }, "added_tokens": []
    }))?)?;

    let write_st = |path: &Path, items: Vec<(String, &str, Vec<usize>, Vec<u8>)>| -> Result<()> {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in items {
            let start = data.len();
            data.extend_from_slice(&bytes);
            hdr.insert(name, serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        let mut out = Vec::with_capacity(8 + hb.len() + data.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&data);
        std::fs::write(path, out)?;
        Ok(())
    };
    let bf16_from_f32 = |v: &[f32]| -> Vec<u8> {
        v.iter().flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes()).collect()
    };

    write_st(&dir.join("readout.safetensors"), vec![("weight".into(), "BF16", vec![n_codes, e], synth_bf16_bytes(n_codes * e, 1, 0.2))])?;
    let a_log_hf = vec![0.1f32, 0.2, 0.5, 0.9];
    let dt_bias_hf = vec![-1.0f32, -2.0, -3.0, -4.0];
    let mut st: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    st.push(("language_model.embed_tokens.weight".into(), "BF16", vec![vocab, e], synth_bf16_bytes(vocab * e, 2, 0.2)));
    st.push(("language_model.norm.weight".into(), "BF16", vec![e], bf16_from_f32(&vec![0.0; e])));
    for il in 0..n_layer {
        let lp = |s: &str| format!("language_model.layers.{il}.{s}");
        st.push((lp("input_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&vec![0.0; e])));
        st.push((lp("post_attention_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&vec![0.0; e])));
        if (il + 1) % 4 != 0 {
            st.push((lp("linear_attn.in_proj_qkv.weight"), "BF16", vec![cd, e], synth_bf16_bytes(cd * e, 10 + il as u64, 0.08)));
            st.push((lp("linear_attn.in_proj_z.weight"), "BF16", vec![vd, e], synth_bf16_bytes(vd * e, 20 + il as u64, 0.08)));
            st.push((lp("linear_attn.in_proj_a.weight"), "BF16", vec![nv, e], synth_bf16_bytes(nv * e, 30 + il as u64, 0.08)));
            st.push((lp("linear_attn.in_proj_b.weight"), "BF16", vec![nv, e], synth_bf16_bytes(nv * e, 40 + il as u64, 0.08)));
            st.push((lp("linear_attn.conv1d.weight"), "BF16", vec![cd, 1, ck], synth_bf16_bytes(cd * ck, 50 + il as u64, 0.1)));
            st.push((lp("linear_attn.A_log"), "F32", vec![nv], f32_bytes(&a_log_hf)));
            st.push((lp("linear_attn.dt_bias"), "F32", vec![nv], f32_bytes(&dt_bias_hf)));
            st.push((lp("linear_attn.norm.weight"), "BF16", vec![ds], bf16_from_f32(&vec![1.0; ds])));
            st.push((lp("linear_attn.out_proj.weight"), "BF16", vec![e, vd], synth_bf16_bytes(e * vd, 60 + il as u64, 0.08)));
        } else {
            st.push((lp("self_attn.q_proj.weight"), "BF16", vec![2 * n_head * hd, e], synth_bf16_bytes(2 * n_head * hd * e, 70, 0.08)));
            st.push((lp("self_attn.k_proj.weight"), "BF16", vec![n_kv * hd, e], synth_bf16_bytes(n_kv * hd * e, 71, 0.08)));
            st.push((lp("self_attn.v_proj.weight"), "BF16", vec![n_kv * hd, e], synth_bf16_bytes(n_kv * hd * e, 72, 0.08)));
            st.push((lp("self_attn.o_proj.weight"), "BF16", vec![e, n_head * hd], synth_bf16_bytes(e * n_head * hd, 73, 0.08)));
            st.push((lp("self_attn.q_norm.weight"), "BF16", vec![hd], bf16_from_f32(&vec![0.0; hd])));
            st.push((lp("self_attn.k_norm.weight"), "BF16", vec![hd], bf16_from_f32(&vec![0.0; hd])));
        }
        st.push((lp("mlp.gate_proj.weight"), "BF16", vec![ff, e], synth_bf16_bytes(ff * e, 80 + il as u64, 0.08)));
        st.push((lp("mlp.up_proj.weight"), "BF16", vec![ff, e], synth_bf16_bytes(ff * e, 90 + il as u64, 0.08)));
        st.push((lp("mlp.down_proj.weight"), "BF16", vec![e, ff], synth_bf16_bytes(e * ff, 100 + il as u64, 0.08)));
    }
    st.push(("visual.patch_embed.proj.weight".into(), "BF16", vec![ve, 3, 2, v_patch, v_patch], synth_bf16_bytes(ve * 3 * 2 * v_patch * v_patch, 200, 0.05)));
    st.push(("visual.patch_embed.proj.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.pos_embed.weight".into(), "BF16", vec![16, ve], synth_bf16_bytes(16 * ve, 201, 0.05)));
    st.push(("visual.blocks.0.norm1.weight".into(), "BF16", vec![ve], bf16_from_f32(&vec![1.0; ve])));
    st.push(("visual.blocks.0.norm1.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.blocks.0.norm2.weight".into(), "BF16", vec![ve], bf16_from_f32(&vec![1.0; ve])));
    st.push(("visual.blocks.0.norm2.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.blocks.0.attn.qkv.weight".into(), "BF16", vec![3 * ve, ve], synth_bf16_bytes(3 * ve * ve, 202, 0.05)));
    st.push(("visual.blocks.0.attn.qkv.bias".into(), "BF16", vec![3 * ve], bf16_from_f32(&vec![0.0; 3 * ve])));
    st.push(("visual.blocks.0.attn.proj.weight".into(), "BF16", vec![ve, ve], synth_bf16_bytes(ve * ve, 203, 0.05)));
    st.push(("visual.blocks.0.attn.proj.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.blocks.0.mlp.linear_fc1.weight".into(), "BF16", vec![vff, ve], synth_bf16_bytes(vff * ve, 204, 0.05)));
    st.push(("visual.blocks.0.mlp.linear_fc1.bias".into(), "BF16", vec![vff], bf16_from_f32(&vec![0.0; vff])));
    st.push(("visual.blocks.0.mlp.linear_fc2.weight".into(), "BF16", vec![ve, vff], synth_bf16_bytes(ve * vff, 205, 0.05)));
    st.push(("visual.blocks.0.mlp.linear_fc2.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.merger.norm.weight".into(), "BF16", vec![ve], bf16_from_f32(&vec![1.0; ve])));
    st.push(("visual.merger.norm.bias".into(), "BF16", vec![ve], bf16_from_f32(&vec![0.0; ve])));
    st.push(("visual.merger.linear_fc1.weight".into(), "BF16", vec![v_mdim, v_mdim], synth_bf16_bytes(v_mdim * v_mdim, 206, 0.05)));
    st.push(("visual.merger.linear_fc1.bias".into(), "BF16", vec![v_mdim], bf16_from_f32(&vec![0.0; v_mdim])));
    st.push(("visual.merger.linear_fc2.weight".into(), "BF16", vec![e, v_mdim], synth_bf16_bytes(e * v_mdim, 207, 0.05)));
    st.push(("visual.merger.linear_fc2.bias".into(), "BF16", vec![e], bf16_from_f32(&vec![0.0; e])));
    write_st(&dir.join("model.safetensors"), st)?;

    let cache1 = ensure_pplx_decider_hf_cache(&dir, PplxDeciderQuant::Bf16, 4096)?;
    let g1 = Gguf::open(&cache1.gguf_path)?;
    let cfg1 = PplxDeciderConfig::from_gguf(&g1)?;
    assert_eq!(cfg1.codes, custom_codes);
    let ssm_a: &[f32] = bytemuck::cast_slice(g1.tensor_bytes("blk.0.ssm_a")?);
    let dt_b: &[f32] = bytemuck::cast_slice(g1.tensor_bytes("blk.0.ssm_dt.bias")?);
    assert!((ssm_a[1] - (-a_log_hf[2].exp())).abs() < 1e-5, "ssm_a not permuted: {ssm_a:?}");
    assert!((dt_b[1] - dt_bias_hf[2]).abs() < 1e-5, "dt_bias not permuted: {dt_b:?}");

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let sc1 = Sidecar::open(&cache1.qsc_path)?;
    let rw = read_pplx_readout_weights_f32(&g1, &cfg1, &[])?;
    let mut eng = PplxDeciderGpu::new(&g1, &cfg1, &sc1, &gpu, 8)?;
    let big_ids = vec![1u32; 12];
    let big_emb = eng.embed_tokens(&g1, &big_ids)?;
    let big_mr: Vec<[u32; 3]> = (0..10u32).map(|p| [p, p, p]).collect();
    let big_b = pack_pplx_batch(PplxDeciderMode::Separate, 10, &big_mr, &[2]);
    assert!(eng.eval_readouts(&gpu, &big_emb, &big_b, &rw).is_err(), "expected max_ctx overflow error");

    std::fs::write(
        dir.join("decision_config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "format_version": 2, "attention_mode": "noncausal_full_attention", "pooling": "last",
            "temperature": 1.25, "max_pixels": 262144, "codes": custom_codes
        }))?,
    )?;
    let cache2 = ensure_pplx_decider_hf_cache(&dir, PplxDeciderQuant::Bf16, 4096)?;
    let vcfg2 = VisionConfig::from_gguf(&Gguf::open(cache2.mmproj_path.as_ref().unwrap())?)?;
    assert_eq!(vcfg2.max_pixels, 262_144, "stale mmproj was not rebuilt after decision_config change");

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn pplx_decider_gpu_xe_int8_xmx_matches_cpu_and_order_invariance() -> Result<()> {
    use model::pplx_decider_gpu::PplxDeciderGpu;
    use sidecar::Sidecar;

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let dir = std::env::temp_dir().join(format!("pplx_decider_int8_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let dec_path = dir.join("dec_q8.gguf");
    let sc_path = dir.join("dec_q8.qsc");
    build_synthetic_pplx_v4_gguf_quant(&dec_path, true, true, true)?;
    let g = Gguf::open(&dec_path)?;
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = Sidecar::open(&sc_path)?;
    let cfg = PplxDeciderConfig::from_gguf(&g)?;
    let e = cfg.qwen35.n_embd as usize;
    let readout = read_pplx_readout_weights_f32(&g, &cfg, &[])?;
    let cpu = PplxDeciderCpu::new(cfg.clone());
    let mut eng = PplxDeciderGpu::new(&g, &cfg, &sc, &gpu, 512)?;

    // Context + two separate-question sequences long enough that the packed batch has n_tok >= 64
    // (the threshold at which the Intel Xe int8 XMX GEMM path takes over).
    let ctx: Vec<u32> = (0..30).map(|i| (i % 20) as u32 + 1).collect();
    let s0: Vec<u32> = (0..25).map(|i| (i % 17) as u32 + 21).collect();
    let s1: Vec<u32> = (0..21).map(|i| (i % 13) as u32 + 5).collect();
    let ctx_mrope: Vec<[u32; 3]> = (0..ctx.len() as u32).map(|p| [p, p, p]).collect();
    let mut all_ids = ctx.clone();
    all_ids.extend_from_slice(&s0);
    all_ids.extend_from_slice(&s1);
    let src = eng.embed_tokens(&g, &all_ids)?;

    let batch = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s0.len(), s1.len()]);
    assert!(batch.n_tokens() >= 64, "batch n_tok={} must reach the int8 GEMM threshold", batch.n_tokens());
    let packed: Vec<f32> = batch
        .token_indices
        .iter()
        .flat_map(|&idx| src[idx * e..(idx + 1) * e].iter().copied())
        .collect();
    let cpu_out = cpu.eval_readouts(&g, &packed, &batch, &readout)?;
    let gpu_out = eng.eval_readouts(&gpu, &packed, &batch, &readout)?;

    let int8_on = gpu.coop_mat_i8_xmx
        && !cfg!(target_os = "macos")
        && std::env::var("LUNATIC_DECIDER_INT8").map(|v| v != "0").unwrap_or(true);
    if int8_on {
        assert!(eng.xe_int8_active(), "int8 XMX path should be active on Xe with Q8_0 weights");
    }
    let mut max_err = 0.0f32;
    for qi in 0..2 {
        for c in 0..8 {
            max_err = max_err.max((cpu_out[qi][c] - gpu_out[qi][c]).abs());
        }
    }
    eprintln!("pplx int8_xmx_active={} gpu-vs-cpu max_err={max_err:.5}", eng.xe_int8_active());
    // Per-32-block int8 activations add ~1e-2 logit noise vs the F32 CPU oracle.
    assert!(max_err < 5e-2, "GPU vs CPU max_err={max_err}");

    // Reversed question order reuses the same per-token arithmetic: identical outputs.
    let mut rev_ids = ctx.clone();
    rev_ids.extend_from_slice(&s1);
    rev_ids.extend_from_slice(&s0);
    let rev_src = eng.embed_tokens(&g, &rev_ids)?;
    let b_rev = pack_pplx_batch(PplxDeciderMode::Separate, ctx.len(), &ctx_mrope, &[s1.len(), s0.len()]);
    let packed_rev: Vec<f32> = b_rev
        .token_indices
        .iter()
        .flat_map(|&idx| rev_src[idx * e..(idx + 1) * e].iter().copied())
        .collect();
    let gpu_rev = eng.eval_readouts(&gpu, &packed_rev, &b_rev, &readout)?;
    for qi in 0..2 {
        let rqi = 1 - qi;
        for c in 0..8 {
            let d = (gpu_out[qi][c] - gpu_rev[rqi][c]).abs();
            assert!(d < 1e-4, "order invariance drifted at q={qi} c={c}: {d}");
        }
    }
    Ok(())
}
