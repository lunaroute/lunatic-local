#![cfg(feature = "cuda")]

mod common;
use common::finite_quant_blocks;
use anyhow::Result;
use cuda::qsc_cuda::{slice_qsc_submatrix_host, QscLinear};
use cuda::runtime::{cubin_kernel_names, has_cuda_gpu, Context, Device, DeviceBuffer, Kernels, LaunchConfig, Sm, Stream};
use half::{bf16, f16};
use quant::{gemv_ref, gemv_ref_f32, Canonical};
use std::collections::HashSet;
use std::path::Path;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn make_gguf(path: &Path, tensors: &[(&str, &[u64], u32, Vec<u8>)]) {
    const ALIGN: u64 = 32;
    let mut offs = Vec::new();
    let mut off = 0u64;
    for (_, _, _, data) in tensors {
        offs.push(off);
        off = (off + data.len() as u64).div_ceil(ALIGN) * ALIGN;
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    put_str(&mut buf, "general.alignment");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(ALIGN as u32).to_le_bytes());
    for ((name, dims, ty, _), o) in tensors.iter().zip(&offs) {
        put_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims.iter() {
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
    std::fs::write(path, buf).unwrap();
}

#[test]
fn qsc_cuda_kernels_are_embedded_for_each_build_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in [
            "qsc_quant_x_q8_1_16",
            "qsc_gemv_dp4a",
            "qsc_gemm_imma_64x32",
            "qsc_moe_w13_act_dp4a",
            "qsc_moe_w2_dp4a",
            "qsc_moe_w13_act_imma",
            "qsc_moe_w2_imma",
        ] {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }
    Ok(())
}

fn ggml_type_id(c: Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32)
        .find(|&id| gguf::GgufType::from_u32(id) == Some(want))
        .expect("ggml type id")
}

#[test]
fn qsc_tp2_submatrix_slicer_handles_aligned_and_straddled_256_superblock_splits() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("split.gguf");
    let qsc_path = tmp.path().join("split.qsc");

    // `K = 512` (`512 / 2 = 256` -> exact 256-superblock boundary!) and
    // `K = 768` (`768 / 2 = 384` -> cuts straight through superblock #1 at element 128 -> auto Q8_0 repack!)
    let rows = 8u64;
    make_gguf(
        &gguf_path,
        &[
            ("aligned_512.weight", &[512, rows], ggml_type_id(Canonical::Iq4Xs), finite_quant_blocks(Canonical::Iq4Xs, (rows * 512 / 256) as usize, 11)),
            ("straddled_768.weight", &[768, rows], ggml_type_id(Canonical::Iq4Xs), finite_quant_blocks(Canonical::Iq4Xs, (rows * 768 / 256) as usize, 29)),
        ],
    );
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc_path)?;

    // 1. Aligned K=512 -> 256 + 256 keeps `Canonical::Iq4Xs` with zero re-quantization
    let e512 = sc.tensor("aligned_512.weight").unwrap();
    let x512: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.13).sin() * 0.8).collect();
    let ref512 = gemv_ref_f32(e512.canonical, sc.codes(e512), sc.params(e512), rows, 512, &x512);
    let (c0, cd0, pd0) = slice_qsc_submatrix_host(&sc, e512, 512, 0, rows as usize, 0, 256)?;
    let (c1, cd1, pd1) = slice_qsc_submatrix_host(&sc, e512, 512, 0, rows as usize, 256, 256)?;
    assert_eq!(c0, Canonical::Iq4Xs);
    assert_eq!(c1, Canonical::Iq4Xs);
    let y0 = gemv_ref_f32(c0, &cd0, &pd0, rows, 256, &x512[..256]);
    let y1 = gemv_ref_f32(c1, &cd1, &pd1, rows, 256, &x512[256..]);
    for r in 0..rows as usize {
        let diff = (y0[r] + y1[r] - ref512[r]).abs();
        let rel = diff / ref512[r].abs().max(1.0);
        assert!(rel < 1e-5, "row {r} aligned 512 split rel {rel} (diff {diff})");
    }

    // 2. Straddled K=768 -> 384 + 384 slices `Iq4Xs` sub-blocks directly into 4.5-bpw `Canonical::Iq4Nl`!
    let e768 = sc.tensor("straddled_768.weight").unwrap();
    let x768: Vec<f32> = (0..768).map(|i| ((i as f32) * 0.07).cos() * 0.9).collect();
    let ref768 = gemv_ref_f32(e768.canonical, sc.codes(e768), sc.params(e768), rows, 768, &x768);
    let (s0_c, s0_cd, s0_pd) = slice_qsc_submatrix_host(&sc, e768, 768, 0, rows as usize, 0, 384)?;
    let (s1_c, s1_cd, s1_pd) = slice_qsc_submatrix_host(&sc, e768, 768, 0, rows as usize, 384, 384)?;
    assert_eq!(s0_c, Canonical::Iq4Nl);
    assert_eq!(s1_c, Canonical::Iq4Nl);
    let sy0 = gemv_ref_f32(s0_c, &s0_cd, &s0_pd, rows, 384, &x768[..384]);
    let sy1 = gemv_ref_f32(s1_c, &s1_cd, &s1_pd, rows, 384, &x768[384..]);
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for r in 0..rows as usize {
        let got_r = sy0[r] + sy1[r];
        let want_r = ref768[r];
        dot += (got_r as f64) * (want_r as f64);
        na += (got_r as f64) * (got_r as f64);
        nb += (want_r as f64) * (want_r as f64);
        let diff = (got_r - want_r).abs();
        let rel = diff / want_r.abs().max(1.0);
        assert!(rel < 5e-3, "row {r} straddled 768 split rel_err {rel} (got {got_r}, want {want_r})");
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos > 0.99999, "straddled 768 Q8_0 repack cosine {cos}");
    Ok(())
}

#[test]
fn inkling2_config_parses_looped_gguf_and_dflash_dspark_metadata_cleanly() -> Result<()> {
    fn put_kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
        put_str(out, k);
        out.extend_from_slice(&8u32.to_le_bytes()); // STRING
        put_str(out, v);
    }
    fn put_kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
        put_str(out, k);
        out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn put_kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
        put_str(out, k);
        out.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn put_kv_bool_arr(out: &mut Vec<u8>, k: &str, vals: &[bool]) {
        put_str(out, k);
        out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        out.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            out.push(u8::from(b));
        }
    }
    fn put_kv_u32_arr(out: &mut Vec<u8>, k: &str, vals: &[u32]) {
        put_str(out, k);
        out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    let tmp = tempfile::tempdir()?;
    let tgt_p = tmp.path().join("ink.gguf");
    let mut tb = Vec::new();
    tb.extend_from_slice(b"GGUF");
    tb.extend_from_slice(&3u32.to_le_bytes());
    tb.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor (`blk.0.exp_probs_b.bias`)
    tb.extend_from_slice(&23u64.to_le_bytes()); // 23 KV pairs
    put_kv_str(&mut tb, "general.architecture", "inkling2_loop");
    put_kv_u32(&mut tb, "inkling2_loop.block_count", 24);
    put_kv_u32(&mut tb, "inkling2_loop.loop.start", 6);
    put_kv_u32(&mut tb, "inkling2_loop.loop.end", 18);
    put_kv_u32(&mut tb, "inkling2_loop.loop.count", 3);
    put_kv_u32(&mut tb, "inkling2_loop.loop.gate_rank", 64);
    put_kv_u32(&mut tb, "inkling2_loop.embedding_length", 2304);
    put_kv_u32(&mut tb, "inkling2_loop.expert_feed_forward_length", 1152);
    put_kv_u32(&mut tb, "inkling2_loop.attention.head_count", 24);
    put_kv_u32(&mut tb, "inkling2_loop.attention.head_count_kv", 8);
    put_kv_u32(&mut tb, "inkling2_loop.attention.key_length", 128);
    put_kv_u32(&mut tb, "inkling2_loop.expert_count", 128);
    put_kv_u32(&mut tb, "inkling2_loop.expert_used_count", 8);
    put_kv_f32(&mut tb, "inkling2_loop.expert_weights_scale", 2.5);
    put_kv_f32(&mut tb, "inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
    put_kv_f32(&mut tb, "inkling2_loop.attention.qk_clip", 16.0);
    put_kv_u32(&mut tb, "inkling2_loop.attn_res.block_size", 6);
    put_kv_u32(&mut tb, "inkling2_loop.shortconv.l_cache", 4);
    put_kv_u32(&mut tb, "inkling2_loop.attention.relative_length", 16);
    put_kv_u32(&mut tb, "inkling2_loop.attention.relative_extent", 512);
    put_kv_f32(&mut tb, "inkling2_loop.attention.relative_clip", 8.0);
    put_kv_u32(&mut tb, "inkling2_loop.vocab_size", 200064);
    put_kv_u32(&mut tb, "inkling2_loop.vocab_size_unpadded", 200058);
    // rewrite KV count dynamically below:
    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! add_kv {
        ($e:expr) => {{
            $e;
            n_kv += 1;
        }};
    }
    add_kv!(put_kv_str(&mut kv, "general.architecture", "inkling2_loop"));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.block_count", 24));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.start", 6));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.end", 18));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.count", 3));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.loop.gate_rank", 64));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.embedding_length", 2304));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.expert_feed_forward_length", 1152));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.head_count", 24));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.head_count_kv", 8));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.key_length", 128));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.expert_count", 128));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.expert_used_count", 8));
    add_kv!(put_kv_f32(&mut kv, "inkling2_loop.expert_weights_scale", 2.5));
    add_kv!(put_kv_f32(&mut kv, "inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6));
    add_kv!(put_kv_f32(&mut kv, "inkling2_loop.attention.qk_clip", 16.0));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.attn_res.block_size", 6));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.shortconv.l_cache", 4));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.relative_length", 16));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.relative_extent", 512));
    add_kv!(put_kv_f32(&mut kv, "inkling2_loop.attention.relative_clip", 8.0));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.vocab_size", 200064));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.vocab_size_unpadded", 200058));
    add_kv!(put_kv_f32(&mut kv, "inkling2_loop.activation.situ_beta", 4.0));
    add_kv!(put_kv_f32(&mut kv, "inkling2_loop.activation.situ_linear_beta", 25.0));
    add_kv!(put_kv_f32(&mut kv, "inkling2_loop.final_logit_softcapping", 30.0));
    add_kv!(put_kv_u32(&mut kv, "inkling2_loop.attention.sliding_window", 1024));
    let mut swa_pat = vec![true; 24];
    swa_pat[5] = false;
    swa_pat[11] = false;
    swa_pat[17] = false;
    swa_pat[23] = false;
    add_kv!(put_kv_bool_arr(&mut kv, "inkling2_loop.attention.sliding_window_pattern", &swa_pat));

    tb.clear();
    tb.extend_from_slice(b"GGUF");
    tb.extend_from_slice(&3u32.to_le_bytes());
    tb.extend_from_slice(&1u64.to_le_bytes());
    tb.extend_from_slice(&n_kv.to_le_bytes());
    tb.extend_from_slice(&kv);
    put_str(&mut tb, "blk.0.exp_probs_b.bias");
    tb.extend_from_slice(&1u32.to_le_bytes());
    tb.extend_from_slice(&128u64.to_le_bytes());
    tb.extend_from_slice(&0u32.to_le_bytes()); // F32
    tb.extend_from_slice(&0u64.to_le_bytes());
    while tb.len() % 32 != 0 {
        tb.push(0);
    }
    tb.extend_from_slice(&vec![0u8; 128 * 4]);
    std::fs::write(&tgt_p, &tb)?;

    // Build synthetic `dflash` DSpark GGUF
    let dft_p = tmp.path().join("dspark.gguf");
    let mut dkv = Vec::new();
    let mut dn_kv = 0u64;
    macro_rules! add_dkv {
        ($e:expr) => {{
            $e;
            dn_kv += 1;
        }};
    }
    add_dkv!(put_kv_str(&mut dkv, "general.architecture", "dflash"));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.block_count", 3));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.embedding_length", 2304));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.feed_forward_length", 9216));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.attention.head_count", 24));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.attention.head_count_kv", 8));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.attention.key_length", 128));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.attention.sliding_window", 1025));
    add_dkv!(put_kv_bool_arr(&mut dkv, "dflash.attention.sliding_window_pattern", &[true, false, true]));
    add_dkv!(put_kv_u32(&mut dkv, "dflash.block_size", 8));
    add_dkv!(put_kv_u32_arr(&mut dkv, "dflash.target_layers", &[5, 23, 41, 48]));

    let mut db = Vec::new();
    db.extend_from_slice(b"GGUF");
    db.extend_from_slice(&3u32.to_le_bytes());
    db.extend_from_slice(&1u64.to_le_bytes()); // `markov_w1.weight`
    db.extend_from_slice(&dn_kv.to_le_bytes());
    db.extend_from_slice(&dkv);
    put_str(&mut db, "markov_w1.weight");
    db.extend_from_slice(&2u32.to_le_bytes());
    db.extend_from_slice(&256u64.to_le_bytes());
    db.extend_from_slice(&16u64.to_le_bytes());
    db.extend_from_slice(&30u32.to_le_bytes()); // BF16
    db.extend_from_slice(&0u64.to_le_bytes());
    while db.len() % 32 != 0 {
        db.push(0);
    }
    db.extend_from_slice(&vec![0u8; 256 * 16 * 2]);
    std::fs::write(&dft_p, &db)?;

    let g_tgt = gguf::Gguf::open(&tgt_p)?;
    let g_dft = gguf::Gguf::open(&dft_p)?;
    let full = cuda::config::Inkling2Config::from_gguf(&g_tgt, Some(&g_dft))?;
    assert_eq!(full.text.num_visits(), 48);
    assert!(full.text.use_gate_bias);
    assert_eq!(full.mtp.as_ref().unwrap().markov_rank, 256);

    let tp2_cfg = full.sharded(2)?;
    assert_eq!(tp2_cfg.text.num_attention_heads, 12);
    assert_eq!(tp2_cfg.text.num_key_value_heads, 4);
    assert_eq!(tp2_cfg.text.intermediate_size, 576);
    assert_eq!(tp2_cfg.mtp.as_ref().unwrap().num_attention_heads, 24);
    Ok(())
}

#[test]
fn qsc_gemv_2r_m1_to_m4_parity_for_compact_iq_formats() -> Result<()> {
    // Exercises the `qsc_gemv_*_2r_m{1,2,3,4}_pf` fast paths (`cols >= 1024`, `rows >= 512`,
    // `cols % 256 == 0`) used by dense GDN/Qwen3.x decoders and MTP `M = 2..4` verification.
    if !has_cuda_gpu() {
        eprintln!("skipping qsc compact-IQ 2r parity test: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let formats = [
        Canonical::Iq3S,
        Canonical::Iq3Xxs,
        Canonical::Iq2S,
        Canonical::Iq2Xs,
        Canonical::Iq2Xxs,
        Canonical::Q2K,
        Canonical::Iq4Xs,
        Canonical::Q4K,
        Canonical::Q6K,
    ];
    let (rows, k) = (512usize, 1024usize);
    let tmp = tempfile::tempdir()?;
    let mut specs = Vec::new();
    for (idx, &c) in formats.iter().enumerate() {
        let n_blks = rows * k / (c.block_elems() as usize);
        specs.push((format!("w_{idx}.weight"), c, finite_quant_blocks(c, n_blks, 700 + idx as u64)));
    }
    let dims = [k as u64, rows as u64];
    let tensor_refs: Vec<(&str, &[u64], u32, Vec<u8>)> = specs
        .iter()
        .map(|(n, c, b)| (n.as_str(), &dims[..], ggml_type_id(*c), b.clone()))
        .collect();
    let gguf_path = tmp.path().join("compact.gguf");
    let qsc_path = tmp.path().join("compact.qsc");
    make_gguf(&gguf_path, &tensor_refs);
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc_path)?;

    for m in [1usize, 2, 3, 4] {
        let mut x_bf16 = Vec::with_capacity(m * k * 2);
        let mut x_f32_rows = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = Vec::with_capacity(k);
            for c_i in 0..k {
                let bf = bf16::from_f32((((r * 53 + c_i) as f32) * 0.07).sin() * 1.1);
                x_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
                row.push(bf.to_f32());
            }
            x_f32_rows.push(row);
        }
        let d_x = DeviceBuffer::alloc(&ctx, x_bf16.len())?;
        d_x.write(0, &x_bf16)?;
        let d_xq = DeviceBuffer::alloc(&ctx, m * k)?;
        let d_xds = DeviceBuffer::alloc(&ctx, m * (k / 16) * 8)?;
        let d_out = DeviceBuffer::alloc(&ctx, m * rows * 4)?;

        for (idx, &canon) in formats.iter().enumerate() {
            let name = format!("w_{idx}.weight");
            let e = sc.tensor(&name).unwrap();
            let ql = QscLinear::upload_full(&ctx, &sc, &name, None, false)?;
            ql.launch(&kernels, &stream, d_x.ptr(), (d_xq.ptr(), d_xds.ptr()), d_out.ptr(), m, 1, 0.0, 0)?;
            stream.synchronize()?;
            let mut raw = vec![0u8; m * rows * 4];
            d_out.read(0, &mut raw)?;
            let got: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            for mr in 0..m {
                let want = gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, k as u64, &x_f32_rows[mr]);
                let row_max = want.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
                let tol = row_max * 3e-3 + 2e-2;
                for c_i in 0..rows {
                    let g_v = got[mr * rows + c_i];
                    let diff = (g_v - want[c_i]).abs();
                    assert!(diff < tol, "fmt {canon:?} m={m} row={mr} col={c_i}: got {g_v}, want {} (diff {diff}, tol {tol})", want[c_i]);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_scalar_gemv_waits_for_normalized_activations() -> Result<()> {
    use cuda::params::{FlintElemArgs, QscLinearArgs};
    use cuda::runtime::Graph;

    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_pdl() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let (k, n) = (2048usize, 256usize);
    let weights = DeviceBuffer::alloc(&ctx, n * k * 4)?;
    let norm = DeviceBuffer::alloc(&ctx, k * 4)?;
    norm.write(0, &1.0f32.to_le_bytes().repeat(k))?;
    for m in 1..=4 {
        let h = DeviceBuffer::alloc(&ctx, m * k * 4)?;
        h.write(0, &1.0f32.to_le_bytes().repeat(m * k))?;
        let x = DeviceBuffer::alloc(&ctx, m * k * 2)?;
        let out = DeviceBuffer::alloc(&ctx, m * n * 4)?;
        let mut producer = FlintElemArgs {
            h: h.ptr(),
            norm_w: norm.ptr(),
            out_bf16: x.ptr(),
            m: m as i32,
            dim: k as i32,
            ..Default::default()
        };
        let mut consumer = QscLinearArgs {
            codes: weights.ptr(),
            x: x.ptr(),
            out: out.ptr(),
            m: m as i32,
            n: n as i32,
            k: k as i32,
            mode: 1,
            ..Default::default()
        };
        for (fmt, one) in [
            ("f32", 1.0f32.to_le_bytes().to_vec()),
            ("f16", f16::from_f32(1.0).to_bits().to_le_bytes().to_vec()),
            ("bf16", bf16::from_f32(1.0).to_bits().to_le_bytes().to_vec()),
        ] {
            weights.write(0, &one.repeat(n * k))?;
            for (suffix, rows) in [("1r_m4", 1), ("m4", 4)] {
                let name = format!("qsc_gemv_{fmt}_{suffix}");
                let mut cfg = LaunchConfig::new([(n / rows) as u32, 1, 1], [128, 1, 1], &stream);
                cfg.pdl = true;
                x.zero()?;
                out.zero()?;
                let cap = Graph::begin_capture_relaxed(&stream)?;
                unsafe {
                    let grid = LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &stream);
                    kernels.launch("fl_res_add_rmsnorm_q8", &grid, &mut producer)?;
                    kernels.launch(&name, &cfg, &mut consumer)?;
                }
                let exec = cap.end()?.instantiate(0)?;
                exec.launch(&stream)?;
                stream.synchronize()?;
                let mut raw = vec![0u8; m * n * 4];
                out.read(0, &mut raw)?;
                for (i, b) in raw.chunks_exact(4).enumerate() {
                    let y = f32::from_le_bytes(b.try_into().unwrap());
                    assert_eq!(y, k as f32, "{name} m={m} output {i}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_gpu_dp4a_and_imma_match_cpu_gemv_ref_across_all_canonical_families() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping qsc GPU parity test: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let formats = [
        Canonical::Q8,
        Canonical::Q4_0,
        Canonical::Q4_1,
        Canonical::Q5_0,
        Canonical::Q5_1,
        Canonical::Nvfp4,
        Canonical::Mxfp4,
        Canonical::Iq4Xs,
        Canonical::Iq4Nl,
        Canonical::Q2K,
        Canonical::Q3K,
        Canonical::Q4K,
        Canonical::Q5K,
        Canonical::Q6K,
        Canonical::Iq1S,
        Canonical::Iq1M,
        Canonical::Iq2Xxs,
        Canonical::Iq2Xs,
        Canonical::Iq2S,
        Canonical::Iq3Xxs,
        Canonical::Iq3S,
        Canonical::F16,
        Canonical::Bf16,
        Canonical::F32,
    ];
    let k = 256usize;
    let rows = 36usize;
    let tmp = tempfile::tempdir()?;
    let mut specs = Vec::new();
    for (idx, &c) in formats.iter().enumerate() {
        let n_blks = rows * k / (c.block_elems() as usize);
        specs.push((format!("w_{idx}.weight"), c, finite_quant_blocks(c, n_blks, 100 + idx as u64)));
    }
    let tensor_refs: Vec<(&str, &[u64], u32, Vec<u8>)> = specs
        .iter()
        .map(|(n, c, b)| (n.as_str(), &[256u64, 36u64][..], ggml_type_id(*c), b.clone()))
        .collect();
    let gguf_path = tmp.path().join("all.gguf");
    let qsc_path = tmp.path().join("all.qsc");
    make_gguf(&gguf_path, &tensor_refs);
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc_path)?;

    // Test `M = 1` (`qsc_gemv_*_m1`), `M = 4` (`qsc_gemv_*_m4`), `M = 7` (`m8`/dp4a), `M = 16` (`64x32`), and `M = 64` (`128x128`)
    // (`Canonical::Mxfp4` / ggml type 39 is decoded by the generic `qsc_unpack_sub16_s8` path).
    for m in [1usize, 4usize, 7usize, 16usize, 64usize] {
        let mut x_bf16 = Vec::with_capacity(m * k * 2);
        let mut x_f32_rows = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = Vec::with_capacity(k);
            for c_i in 0..k {
                let bf = bf16::from_f32((((r * 37 + c_i) as f32) * 0.09).sin() * 1.25);
                x_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
                row.push(bf.to_f32());
            }
            x_f32_rows.push(row);
        }
        let d_x = DeviceBuffer::alloc(&ctx, x_bf16.len())?;
        d_x.write(0, &x_bf16)?;
        let d_xq = DeviceBuffer::alloc(&ctx, m * k)?;
        let d_xds = DeviceBuffer::alloc(&ctx, m * (k / 16) * 8)?;
        let d_out = DeviceBuffer::alloc(&ctx, m * rows * 4)?;

        for (idx, &canon) in formats.iter().enumerate() {
            let name = format!("w_{idx}.weight");
            let e = sc.tensor(&name).unwrap();
            let ql = QscLinear::upload_full(&ctx, &sc, &name, None, false)?;
            ql.launch(&kernels, &stream, d_x.ptr(), (d_xq.ptr(), d_xds.ptr()), d_out.ptr(), m, 1, 0.0, 0)?;
            stream.synchronize()?;
            let mut raw = vec![0u8; m * rows * 4];
            d_out.read(0, &mut raw)?;
            let got: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();

            let is_scalar = matches!(canon, Canonical::Bf16 | Canonical::F16 | Canonical::F32);
            let uses_hmma = is_scalar
                || (m >= 16
                    && matches!(
                        canon,
                        Canonical::Bf16 | Canonical::F16 | Canonical::F32
                    ))
                || ((16..32).contains(&m) && canon == Canonical::Q6K);
            for mr in 0..m {
                let want = if uses_hmma {
                    gemv_ref_f32(canon, sc.codes(e), sc.params(e), rows as u64, k as u64, &x_f32_rows[mr])
                } else {
                    gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, k as u64, &x_f32_rows[mr])
                };
                let row_max = want.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
                let tol = if uses_hmma { row_max * 5e-3 + 0.05 } else { row_max * 2e-3 + 1e-2 };
                for c_i in 0..rows {
                    let g_v = got[mr * rows + c_i];
                    let w_v = want[c_i];
                    let diff = (g_v - w_v).abs();
                    assert!(
                        diff < tol,
                        "fmt {canon:?} m={m} row={mr} col={c_i}: got {g_v}, want {w_v} (diff {diff}, tol {tol})"
                    );
                }
            }
        }
    }

    // Verify Q6KP planar bit-plane repack + screened exact argmax (`m = 1` & `m = 3`) vs full exact `Q6_K`!
    {
        let (rows, k) = (16384usize, 512usize);
        let nb = k / 256;
        let mut raw_q6 = vec![0u8; rows * nb * 210];
        let mut rng: u64 = 0x517cc1b727220a95;
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * 210;
                for j in 0..192 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    raw_q6[off + j] = (rng >> 32) as u8;
                }
                for j in 0..16 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    raw_q6[off + 192 + j] = (((rng >> 40) % 31) as i8 - 15) as u8;
                }
                let d_bits = half::f16::from_f32(0.015 + (r % 7) as f32 * 0.002).to_bits().to_le_bytes();
                raw_q6[off + 208] = d_bits[0];
                raw_q6[off + 209] = d_bits[1];
            }
        }
        // Build sidecar streams for Q6_K (`codes = 192B`, `params = 18B`)
        let mut codes_b = Vec::with_capacity(rows * nb * 192);
        let mut params_b = Vec::with_capacity(rows * nb * 18);
        for rb in 0..(rows * nb) {
            let off = rb * 210;
            codes_b.extend_from_slice(&raw_q6[off..off + 192]);
            params_b.extend_from_slice(&raw_q6[off + 192..off + 210]);
        }
        let mut lin_q6kp = QscLinear::from_host_streams(&ctx, Canonical::Q6K, &codes_b, &params_b, rows, k, None)?;
        let lin_raw = QscLinear::from_host_streams(&ctx, Canonical::Q6K, &codes_b, &params_b, rows, k, None)?;
        assert!(lin_q6kp.enable_q6kp_screen(&ctx, &kernels, &stream)?);

        let d_xbf = DeviceBuffer::alloc(&ctx, 4 * k * 2)?;
        let d_xq8 = DeviceBuffer::alloc(&ctx, 4 * k)?;
        let d_xds = DeviceBuffer::alloc(&ctx, 4 * (k / 16) * 8)?;
        let d_xabs = DeviceBuffer::alloc(&ctx, 4 * (k / 16) * 4)?;
        let d_out_raw = DeviceBuffer::alloc(&ctx, 4 * rows * 4)?;
        let d_out_q6kp = DeviceBuffer::alloc(&ctx, 4 * rows * 4)?;
        let d_meta = DeviceBuffer::alloc(&ctx, 4 * 32)?;
        let d_vals = DeviceBuffer::alloc(&ctx, 4 * 4)?;
        let d_idxs = DeviceBuffer::alloc(&ctx, 4 * 4)?;

        for m in [1usize, 3usize] {
            let mut x_bf = vec![0u16; m * k];
            for t in 0..m {
                for c in 0..k {
                    let v = (((t * 53 + c * 17) as f32) * 0.031).sin() * 1.25;
                    x_bf[t * k + c] = bf16::from_f32(v).to_bits();
                }
            }
            d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
            // Quantize x once via `qsc_quant_x_q8_1_16`
            let mut qa = cuda::params::QscQuantXArgs {
                x_bf16: d_xbf.ptr(),
                x_q8: d_xq8.ptr(),
                x_ds: d_xds.ptr(),
                rows: m as i32,
                cols: k as i32,
            };
            unsafe {
                kernels.launch("qsc_quant_x_q8_1_16", &cuda::runtime::LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
            }
            lin_raw.launch_prequant(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_out_raw.ptr(), m, 1, 0.0, 0)?;
            lin_q6kp.launch_prequant(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_out_q6kp.ptr(), m, 1, 0.0, 0)?;
            stream.synchronize()?;

            let mut raw_logits = vec![0.0f32; m * rows];
            let mut q6kp_logits = vec![0.0f32; m * rows];
            d_out_raw.read(0, bytemuck::cast_slice_mut(&mut raw_logits))?;
            d_out_q6kp.read(0, bytemuck::cast_slice_mut(&mut q6kp_logits))?;
            let max_diff = raw_logits.iter().zip(&q6kp_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Q6KP full GEMV m={m} mismatch vs raw Q6_K: max_diff={max_diff}");

            // Now run screened exact argmax and verify bit-exact winner + value!
            lin_q6kp.launch_q6kp_screened_argmax(
                &kernels, &stream, d_xq8.ptr(), d_xds.ptr(), d_xabs.ptr(),
                d_out_q6kp.ptr(), d_meta.ptr(), d_vals.ptr(), d_idxs.ptr(), m, 1000,
            )?;
            stream.synchronize()?;
            let mut got_vals = vec![0.0f32; m];
            let mut got_idxs = vec![0u32; m];
            d_vals.read(0, bytemuck::cast_slice_mut(&mut got_vals))?;
            d_idxs.read(0, bytemuck::cast_slice_mut(&mut got_idxs))?;
            for t in 0..m {
                let row_slice = &raw_logits[t * rows..(t + 1) * rows];
                let (want_idx, want_val) = row_slice.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                });
                assert_eq!(got_idxs[t] as usize, want_idx + 1000, "Q6KP screened argmax m={m} t={t} mismatch");
                assert!((got_vals[t] - want_val).abs() < 1e-4, "Q6KP screened val m={m} t={t} mismatch: {} vs {}", got_vals[t], want_val);
            }
        }
        // The host-side guard (`QscLinear::launch_prequant_ex`) must refuse m > 4 for a
        // Q6KP-repacked matrix rather than decoding its planar layout as interleaved Q6_K.
        assert!(
            lin_q6kp.launch_prequant(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_out_q6kp.ptr(), 8, 1, 0.0, 0).is_err(),
            "Q6KP-repacked matrix must reject m > 4"
        );
    }

    // Exercise Q4KP planar `hi2 + lo2` repack & screened M=1 argmax (`rows = 16384, k = 2048`, exact Qwen4 blk.40 K!)
    {
        let rows = 16384usize;
        let k = 2048usize;
        let nb = k / 256;
        let raw_q4 = finite_quant_blocks(Canonical::Q4K, rows * nb, 99123);
        let mut codes_b = Vec::with_capacity(rows * nb * 128);
        let mut params_b = Vec::with_capacity(rows * nb * 16);
        for rb in 0..(rows * nb) {
            let off = rb * 144;
            params_b.extend_from_slice(&raw_q4[off..off + 16]);
            codes_b.extend_from_slice(&raw_q4[off + 16..off + 144]);
        }
        let mut lin_q4kp = QscLinear::from_host_streams(&ctx, Canonical::Q4K, &codes_b, &params_b, rows, k, None)?;
        let lin_raw = QscLinear::from_host_streams(&ctx, Canonical::Q4K, &codes_b, &params_b, rows, k, None)?;
        assert!(lin_q4kp.enable_q4kp_screen(&ctx, &kernels, &stream)?);

        let d_xbf = DeviceBuffer::alloc(&ctx, k * 2)?;
        let d_xq8 = DeviceBuffer::alloc(&ctx, k)?;
        let d_xds = DeviceBuffer::alloc(&ctx, (k / 16) * 8)?;
        let d_xabs = DeviceBuffer::alloc(&ctx, (k / 16) * 4)?;
        let d_out_raw = DeviceBuffer::alloc(&ctx, rows * 4)?;
        let d_upper = DeviceBuffer::alloc(&ctx, rows * 4)?;
        let d_meta = DeviceBuffer::alloc(&ctx, 32)?;
        let d_vals = DeviceBuffer::alloc(&ctx, 4)?;
        let d_idxs = DeviceBuffer::alloc(&ctx, 4)?;

        let mut x_bf = vec![0u16; k];
        for c in 0..k {
            let v = ((c * 23) as f32 * 0.019).sin() * 1.35 + ((c * 7) as f32 * 0.041).cos() * 0.6;
            x_bf[c] = bf16::from_f32(v).to_bits();
        }
        d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
        let mut qa = cuda::params::QscQuantXArgs {
            x_bf16: d_xbf.ptr(),
            x_q8: d_xq8.ptr(),
            x_ds: d_xds.ptr(),
            rows: 1,
            cols: k as i32,
        };
        unsafe {
            kernels.launch("qsc_quant_x_q8_1_16", &cuda::runtime::LaunchConfig::new([1, 1, 1], [128, 1, 1], &stream), &mut qa)?;
        }
        lin_raw.launch_prequant(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_out_raw.ptr(), 1, 1, 0.0, 0)?;
        lin_q4kp.launch_q4kp_screened_argmax(
            &kernels, &stream, d_xq8.ptr(), d_xds.ptr(), d_xabs.ptr(),
            d_upper.ptr(), d_meta.ptr(), d_vals.ptr(), d_idxs.ptr(), 0,
        )?;
        stream.synchronize()?;

        let mut raw_logits = vec![0.0f32; rows];
        let mut got_val = [0.0f32; 1];
        let mut got_idx = [0u32; 1];
        d_out_raw.read(0, bytemuck::cast_slice_mut(&mut raw_logits))?;
        d_vals.read(0, bytemuck::cast_slice_mut(&mut got_val))?;
        d_idxs.read(0, bytemuck::cast_slice_mut(&mut got_idx))?;
        let (want_idx, want_val) = raw_logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        });
        assert_eq!(got_idx[0] as usize, want_idx, "Q4KP screened argmax mismatch vs raw Q4_K");
        assert!((got_val[0] - want_val).abs() < 1e-3, "Q4KP screened val mismatch: {} vs {}", got_val[0], want_val);
    }

    // Exercise `split_k > 1` (unaligned `b64_lo` across 256-elem IQ4_XS/Q4_K/Q5_K superblocks at `k = 512`) and `k = 64` single-step `Q8`!
    for &(canon, k_sz) in &[
        (Canonical::Iq4Xs, 512usize),
        (Canonical::Q4K, 512),
        (Canonical::Q5K, 512),
        (Canonical::Q8, 512),
        (Canonical::Q8, 64),
    ] {
        let rows_sk = 64usize;
        let m_sk = 48usize;
        let n_blks = rows_sk * k_sz / (canon.block_elems() as usize);
        let bytes = finite_quant_blocks(canon, n_blks, 777 + k_sz as u64);
        let dims = [k_sz as u64, rows_sk as u64];
        let refs = [("w_sk.weight", &dims[..], ggml_type_id(canon), bytes)];
        let gp = tmp.path().join(format!("sk_{canon:?}_{k_sz}.gguf"));
        let sp = tmp.path().join(format!("sk_{canon:?}_{k_sz}.qsc"));
        make_gguf(&gp, &refs);
        let g2 = gguf::Gguf::open(&gp)?;
        sidecar::build(&g2, &sp, 4096)?;
        let sc2 = sidecar::Sidecar::open(&sp)?;
        let e2 = sc2.tensor("w_sk.weight").unwrap();
        let ql2 = QscLinear::upload_full(&ctx, &sc2, "w_sk.weight", None, false)?;

        let mut xb = Vec::with_capacity(m_sk * k_sz * 2);
        let mut xf = Vec::with_capacity(m_sk);
        for r in 0..m_sk {
            let mut row = Vec::with_capacity(k_sz);
            for c_i in 0..k_sz {
                let bf = bf16::from_f32((((r * 29 + c_i) as f32) * 0.07).cos() * 1.1);
                xb.extend_from_slice(&bf.to_bits().to_le_bytes());
                row.push(bf.to_f32());
            }
            xf.push(row);
        }
        let d_x = DeviceBuffer::alloc(&ctx, xb.len())?;
        d_x.write(0, &xb)?;
        let d_xq = DeviceBuffer::alloc(&ctx, m_sk * k_sz)?;
        let d_xds = DeviceBuffer::alloc(&ctx, m_sk * (k_sz / 16) * 8)?;
        let d_out = DeviceBuffer::alloc(&ctx, m_sk * rows_sk * 4)?;
        ql2.launch(&kernels, &stream, d_x.ptr(), (d_xq.ptr(), d_xds.ptr()), d_out.ptr(), m_sk, 1, 0.0, 0)?;
        stream.synchronize()?;
        let mut raw = vec![0u8; m_sk * rows_sk * 4];
        d_out.read(0, &mut raw)?;
        let got: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        for mr in 0..m_sk {
            let want = gemv_ref(canon, sc2.codes(e2), sc2.params(e2), rows_sk as u64, k_sz as u64, &xf[mr]);
            let row_max = want.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
            // `qsc_quant_x_q8_1_16` uses round-to-even (`__float2int_rn`) vs Rust `f32::round` ties-away-from-zero
            let tol = row_max * 5e-3 + 0.1;
            for c_i in 0..rows_sk {
                let diff = (got[mr * rows_sk + c_i] - want[c_i]).abs();
                assert!(diff < tol, "split_k/k64 {canon:?} k={k_sz} row={mr} col={c_i}: diff={diff} tol={tol}");
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_moe_all_23_formats_and_mixed_gate_up_parity() -> Result<()> {
    use cuda::qsc_cuda::QscMoeExperts;
    if !has_cuda_gpu() {
        eprintln!("skipping qsc MoE parity test: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let hidden = 256usize;
    let inter = 256usize;
    let n_exp = 4usize;
    let top_k = 2usize;

    // Test every newly added / scalar / exotic format + mismatched (gate, up, down) triples!
    let cases: &[(Canonical, Canonical, Canonical)] = &[
        (Canonical::Q4_0, Canonical::Q4_0, Canonical::Q4_0),
        (Canonical::Q4_1, Canonical::Q4_1, Canonical::Q4_1),
        (Canonical::Q5_0, Canonical::Q5_0, Canonical::Q5_0),
        (Canonical::Q5_1, Canonical::Q5_1, Canonical::Q5_1),
        (Canonical::Iq1S, Canonical::Iq1S, Canonical::Iq1S),
        (Canonical::Iq1M, Canonical::Iq1M, Canonical::Iq1M),
        (Canonical::Iq2Xxs, Canonical::Iq2Xs, Canonical::Iq2S),
        (Canonical::Iq3Xxs, Canonical::Iq3S, Canonical::Iq4Nl),
        (Canonical::Q2K, Canonical::Q3K, Canonical::Q6K),
        (Canonical::Bf16, Canonical::F16, Canonical::F32),
        (Canonical::Iq1S, Canonical::Iq1M, Canonical::Bf16),
    ];

    let tmp = tempfile::tempdir()?;
    for (ci, &(cg, cu, cd)) in cases.iter().enumerate() {
        let g_bytes = finite_quant_blocks(cg, (n_exp * inter * hidden) / (cg.block_elems() as usize), 1000 + ci as u64 * 3);
        let u_bytes = finite_quant_blocks(cu, (n_exp * inter * hidden) / (cu.block_elems() as usize), 1001 + ci as u64 * 3);
        let d_bytes = finite_quant_blocks(cd, (n_exp * hidden * inter) / (cd.block_elems() as usize), 1002 + ci as u64 * 3);
        let dims13 = [hidden as u64, inter as u64, n_exp as u64];
        let dims2 = [inter as u64, hidden as u64, n_exp as u64];
        let refs = [
            ("g.weight", &dims13[..], ggml_type_id(cg), g_bytes),
            ("u.weight", &dims13[..], ggml_type_id(cu), u_bytes),
            ("d.weight", &dims2[..], ggml_type_id(cd), d_bytes),
        ];
        let gp = tmp.path().join(format!("moe_{ci}.gguf"));
        let sp = tmp.path().join(format!("moe_{ci}.qsc"));
        make_gguf(&gp, &refs);
        let gg = gguf::Gguf::open(&gp)?;
        sidecar::build(&gg, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;

        let exps = QscMoeExperts::upload_split_gate_up(
            &ctx, &sc, "g.weight", "u.weight", None, None, "d.weight", None,
            n_exp, inter, hidden, 0, 1, false,
        )?;
        let eg = sc.tensor("g.weight").unwrap();
        let eu = sc.tensor("u.weight").unwrap();
        let ed = sc.tensor("d.weight").unwrap();

        // Test both decode (`tokens=2`, total_pairs=4 -> dp4a) and prefill (`tokens=70`, total_pairs=140 -> IMMA)!
        for &tokens in &[2usize, 70usize] {
            let total_pairs = tokens * top_k;
            let mut x_bf16 = Vec::with_capacity(tokens * hidden * 2);
            let mut x_f32 = Vec::with_capacity(tokens);
            for t in 0..tokens {
                let mut row = Vec::with_capacity(hidden);
                for c in 0..hidden {
                    let bf = bf16::from_f32((((t * 19 + c * 7) as f32) * 0.05).sin() * 0.75);
                    x_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
                    row.push(bf.to_f32());
                }
                x_f32.push(row);
            }
            // Build deterministic routing: token `t` picks experts `(t % n_exp, (t + 1) % n_exp)`
            let mut buckets: Vec<Vec<i32>> = vec![Vec::new(); n_exp];
            let mut weights = vec![0.0f32; total_pairs];
            let mut pair_exp = vec![0usize; total_pairs];
            for t in 0..tokens {
                for k_i in 0..top_k {
                    let pid = t * top_k + k_i;
                    let eid = (t + k_i) % n_exp;
                    buckets[eid].push(pid as i32);
                    weights[pid] = if k_i == 0 { 0.6 } else { 0.4 };
                    pair_exp[pid] = eid;
                }
            }
            let mut offsets = vec![0i32; n_exp + 1];
            let mut dst2src = Vec::with_capacity(total_pairs);
            for e in 0..n_exp {
                offsets[e] = dst2src.len() as i32;
                dst2src.extend_from_slice(&buckets[e]);
            }
            offsets[n_exp] = dst2src.len() as i32;

            let d_x = DeviceBuffer::alloc(&ctx, x_bf16.len())?;
            d_x.write(0, &x_bf16)?;
            let d_xq = DeviceBuffer::alloc(&ctx, tokens * hidden)?;
            let d_xds = DeviceBuffer::alloc(&ctx, tokens * (hidden / 16) * 8)?;
            let d_d2s = DeviceBuffer::alloc(&ctx, total_pairs * 4)?;
            d_d2s.write(0, bytemuck::cast_slice(&dst2src))?;
            let d_off = DeviceBuffer::alloc(&ctx, (n_exp + 1) * 4)?;
            d_off.write(0, bytemuck::cast_slice(&offsets))?;
            let d_w = DeviceBuffer::alloc(&ctx, total_pairs * 4)?;
            d_w.write(0, bytemuck::cast_slice(&weights))?;
            let d_mid_q8 = DeviceBuffer::alloc(&ctx, total_pairs * inter)?;
            let d_mid_ds = DeviceBuffer::alloc(&ctx, total_pairs * (inter / 16) * 8)?;
            let d_part = DeviceBuffer::alloc(&ctx, total_pairs * hidden * 4)?;

            exps.launch(
                &kernels, &stream,
                d_x.ptr(), d_xq.ptr(), d_xds.ptr(),
                d_d2s.ptr(), d_off.ptr(), d_w.ptr(),
                d_mid_q8.ptr(), d_mid_ds.ptr(), d_part.ptr(),
                tokens, top_k, 1, 0.0, 0.0, // act_kind = 1 (SwiGLU)
            )?;
            stream.synchronize()?;

            let mut got = vec![0.0f32; total_pairs * hidden];
            d_part.read(0, bytemuck::cast_slice_mut(&mut got))?;

            // Check first 4 pairs against CPU f32 reference!
            let (cpb_g, ppb_g) = cuda::qsc_cuda::stream_bytes_per_block(cg);
            let (cpb_u, ppb_u) = cuda::qsc_cuda::stream_bytes_per_block(cu);
            let (cpb_d, ppb_d) = cuda::qsc_cuda::stream_bytes_per_block(cd);
            let bpr_g = hidden / cg.block_elems() as usize;
            let bpr_u = hidden / cu.block_elems() as usize;
            let bpr_d = inter / cd.block_elems() as usize;
            for pid in 0..4usize {
                let t = pid / top_k;
                let eid = pair_exp[pid];
                let gc = &sc.codes(eg)[eid * inter * bpr_g * cpb_g..(eid + 1) * inter * bpr_g * cpb_g];
                let gp_s = &sc.params(eg)[eid * inter * bpr_g * ppb_g..(eid + 1) * inter * bpr_g * ppb_g];
                let uc = &sc.codes(eu)[eid * inter * bpr_u * cpb_u..(eid + 1) * inter * bpr_u * cpb_u];
                let up_s = &sc.params(eu)[eid * inter * bpr_u * ppb_u..(eid + 1) * inter * bpr_u * ppb_u];
                let dc = &sc.codes(ed)[eid * hidden * bpr_d * cpb_d..(eid + 1) * hidden * bpr_d * cpb_d];
                let dp_s = &sc.params(ed)[eid * hidden * bpr_d * ppb_d..(eid + 1) * hidden * bpr_d * ppb_d];

                let gate = gemv_ref_f32(cg, gc, gp_s, inter as u64, hidden as u64, &x_f32[t]);
                let up = gemv_ref_f32(cu, uc, up_s, inter as u64, hidden as u64, &x_f32[t]);
                let mid: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
                let mut down = gemv_ref_f32(cd, dc, dp_s, hidden as u64, inter as u64, &mid);
                for v in &mut down {
                    *v *= weights[pid];
                }
                let max_abs = down.iter().fold(0.5f32, |m, &v| m.max(v.abs()));
                let tol = max_abs * 3e-2 + 0.05;
                for h_i in 0..hidden {
                    let g_v = got[pid * hidden + h_i];
                    let w_v = down[h_i];
                    assert!(
                        (g_v - w_v).abs() < tol,
                        "MoE case=({cg:?},{cu:?},{cd:?}) tokens={tokens} pid={pid} h={h_i}: got {g_v}, want {w_v} (tol {tol})"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_splitk_reduce_cubin_is_embedded_for_each_build_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "qsc_gemm_imma")
            .unwrap_or_else(|| panic!("missing qsc_gemm_imma in {arch}"));
        let syms = cuda::runtime::kernel_names_from_elf(elf)?;
        assert!(
            syms.iter().any(|s| s == "qsc_splitk_reduce_f32"),
            "{arch} qsc_gemm_imma missing qsc_splitk_reduce_f32"
        );
    }
    Ok(())
}

#[test]
fn qsc_splitk_deterministic_and_scratch_clamp() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping split-k determinism test: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let tmp = tempfile::tempdir()?;

    for &(canon, k_sz) in &[
        (Canonical::Iq4Xs, 1024usize),
        (Canonical::Q4K, 1024),
        (Canonical::Q5K, 1024),
        (Canonical::Q8, 1024),
        (Canonical::Bf16, 1024),
    ] {
        let rows = 128usize;
        let m = 48usize;
        let n_blks = rows * k_sz / (canon.block_elems() as usize);
        let bytes = finite_quant_blocks(canon, n_blks, 919 + k_sz as u64);
        let dims = [k_sz as u64, rows as u64];
        let refs = [("w_det.weight", &dims[..], ggml_type_id(canon), bytes)];
        let gp = tmp.path().join(format!("det_{canon:?}.gguf"));
        let sp = tmp.path().join(format!("det_{canon:?}.qsc"));
        make_gguf(&gp, &refs);
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let e = sc.tensor("w_det.weight").unwrap();
        let ql = QscLinear::upload_full(&ctx, &sc, "w_det.weight", None, false)?;

        let mut xb = Vec::with_capacity(m * k_sz * 2);
        let mut xf = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = Vec::with_capacity(k_sz);
            for c_i in 0..k_sz {
                let bf = bf16::from_f32((((r * 31 + c_i) as f32) * 0.05).sin() * 1.2);
                xb.extend_from_slice(&bf.to_bits().to_le_bytes());
                row.push(bf.to_f32());
            }
            xf.push(row);
        }
        let d_x = DeviceBuffer::alloc(&ctx, xb.len())?;
        d_x.write(0, &xb)?;
        let d_xq = DeviceBuffer::alloc(&ctx, m * k_sz)?;
        let d_xds = DeviceBuffer::alloc(&ctx, m * (k_sz / 16) * 8)?;
        let mut qa = cuda::params::QscQuantXArgs {
            x_bf16: d_x.ptr(),
            x_q8: d_xq.ptr(),
            x_ds: d_xds.ptr(),
            rows: m as i32,
            cols: k_sz as i32,
        };
        unsafe {
            kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
        }
        let d_out = DeviceBuffer::alloc(&ctx, m * rows * 4)?;
        let d_sk = DeviceBuffer::alloc(&ctx, 8 * m * rows * 4)?;

        // 10 repeated deterministic Split-K runs must match bit-for-bit
        let mut ref_bytes: Option<Vec<u8>> = None;
        for rep in 0..10 {
            ql.launch_prequant_ex(
                &kernels,
                &stream,
                d_x.ptr(),
                d_xq.ptr(),
                d_xds.ptr(),
                d_out.ptr(),
                m,
                1,
                0.0,
                0,
                Some((d_sk.ptr(), d_sk.len())),
            )?;
            stream.synchronize()?;
            let mut raw = vec![0u8; m * rows * 4];
            d_out.read(0, &mut raw)?;
            if let Some(ref first) = ref_bytes {
                assert_eq!(&raw, first, "non-deterministic Split-K output on {canon:?} rep {rep}");
            } else {
                let got: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                for mr in 0..m {
                    let want = gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, k_sz as u64, &xf[mr]);
                    let row_max = want.iter().fold(1.0f32, |mx, &v| mx.max(v.abs()));
                    let tol = row_max * 5e-3 + 0.1;
                    for c_i in 0..rows {
                        let diff = (got[mr * rows + c_i] - want[c_i]).abs();
                        assert!(diff < tol, "det split_k {canon:?} row={mr} col={c_i}: diff={diff} tol={tol}");
                    }
                }
                ref_bytes = Some(raw);
            }
        }

        // Too-small scratch and None must both clamp split_k=1 cleanly without OOB writes or error
        for scratch in [Some((d_sk.ptr(), 16usize)), None] {
            ql.launch_prequant_ex(
                &kernels,
                &stream,
                d_x.ptr(),
                d_xq.ptr(),
                d_xds.ptr(),
                d_out.ptr(),
                m,
                1,
                0.0,
                0,
                scratch,
            )?;
            stream.synchronize()?;
            let mut raw = vec![0u8; m * rows * 4];
            d_out.read(0, &mut raw)?;
            let got: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            for mr in 0..m {
                let want = gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, k_sz as u64, &xf[mr]);
                let row_max = want.iter().fold(1.0f32, |mx, &v| mx.max(v.abs()));
                let tol = row_max * 5e-3 + 0.1;
                for c_i in 0..rows {
                    let diff = (got[mr * rows + c_i] - want[c_i]).abs();
                    assert!(diff < tol, "clamped split_k {canon:?} row={mr} col={c_i}: diff={diff} tol={tol}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_moe_m2_iq4xs_and_iq4nl_cubins_are_embedded_for_each_build_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "qsc_gemv")
            .unwrap_or_else(|| panic!("missing qsc_gemv in {arch}"));
        let syms = cuda::runtime::kernel_names_from_elf(elf)?;
        for expected in [
            "qsc_moe_w2_iq4xs_dp4a",
            "qsc_moe_w13_q4k_dp4a",
            "qsc_moe_w13_iq4nl_m1",
            "qsc_moe_w2_iq4nl_m1",
            "qsc_moe_w13_iq4nl_dp4a",
            "qsc_moe_w2_iq4nl_dp4a",
        ] {
            assert!(syms.iter().any(|s| s == expected), "{arch} qsc_gemv missing {expected}");
        }
    }
    Ok(())
}

#[test]
fn qsc_moe_m2_iq4xs_and_iq4nl_parity() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    use cuda::qsc_cuda::QscMoeExperts;
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let (hidden, inter, n_exp, top_k) = (256usize, 256usize, 4usize, 2usize);
    let tmp = tempfile::tempdir()?;
    for (ci, &(c13, c2)) in [
        (Canonical::Iq4Xs, Canonical::Iq4Xs),
        (Canonical::Q4K, Canonical::Iq4Xs),
        (Canonical::Iq4Nl, Canonical::Iq4Nl),
    ]
    .iter()
    .enumerate()
    {
        let g_b = finite_quant_blocks(c13, n_exp * inter * hidden / c13.block_elems() as usize, 100 + ci as u64);
        let u_b = finite_quant_blocks(c13, n_exp * inter * hidden / c13.block_elems() as usize, 200 + ci as u64);
        let d_b = finite_quant_blocks(c2, n_exp * hidden * inter / c2.block_elems() as usize, 300 + ci as u64);
        let dims_gu = [hidden as u64, inter as u64, n_exp as u64];
        let dims_dn = [inter as u64, hidden as u64, n_exp as u64];
        let gp = tmp.path().join(format!("m2_moe_{ci}.gguf"));
        let sp = tmp.path().join(format!("m2_moe_{ci}.qsc"));
        make_gguf(
            &gp,
            &[
                ("g.weight", &dims_gu[..], ggml_type_id(c13), g_b),
                ("u.weight", &dims_gu[..], ggml_type_id(c13), u_b),
                ("d.weight", &dims_dn[..], ggml_type_id(c2), d_b),
            ],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let eg = sc.tensor("g.weight").unwrap();
        let eu = sc.tensor("u.weight").unwrap();
        let ed = sc.tensor("d.weight").unwrap();
        let exps = QscMoeExperts::upload_split_gate_up(
            &ctx, &sc, "g.weight", "u.weight", None, None, "d.weight", None, n_exp, inter, hidden, 0, 1, false,
        )?;
        for &tokens in &[1usize, 2usize] {
            let total_pairs = tokens * top_k;
            let mut x_bf16 = Vec::with_capacity(tokens * hidden * 2);
            let mut x_f32 = Vec::with_capacity(tokens);
            for t in 0..tokens {
                let mut row = Vec::with_capacity(hidden);
                for h_i in 0..hidden {
                    let bf = bf16::from_f32((((t * 43 + h_i) as f32) * 0.09).sin() * 0.8);
                    x_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
                    row.push(bf.to_f32());
                }
                x_f32.push(row);
            }
            let mut buckets = vec![Vec::<i32>::new(); n_exp];
            let mut pair_exp = vec![0usize; total_pairs];
            let mut weights = vec![0.0f32; total_pairs];
            for t in 0..tokens {
                for k in 0..top_k {
                    let pid = t * top_k + k;
                    let eid = (t + k) % n_exp;
                    pair_exp[pid] = eid;
                    weights[pid] = if k == 0 { 0.65 } else { 0.35 };
                    buckets[eid].push(pid as i32);
                }
            }
            let mut offsets = vec![0i32; n_exp + 1 + top_k];
            let mut dst2src = Vec::with_capacity(total_pairs);
            for e in 0..n_exp {
                offsets[e] = dst2src.len() as i32;
                dst2src.extend_from_slice(&buckets[e]);
            }
            offsets[n_exp] = dst2src.len() as i32;
            if tokens == 1 {
                for k in 0..top_k {
                    offsets[n_exp + 1 + k] = pair_exp[k] as i32;
                }
            }
            let d_x = DeviceBuffer::alloc(&ctx, x_bf16.len())?;
            d_x.write(0, &x_bf16)?;
            let d_xq = DeviceBuffer::alloc(&ctx, tokens * hidden)?;
            let d_xds = DeviceBuffer::alloc(&ctx, tokens * (hidden / 16) * 8)?;
            let d_d2s = DeviceBuffer::alloc(&ctx, total_pairs * 4)?;
            d_d2s.write(0, bytemuck::cast_slice(&dst2src))?;
            let d_off = DeviceBuffer::alloc(&ctx, offsets.len() * 4)?;
            d_off.write(0, bytemuck::cast_slice(&offsets))?;
            let d_w = DeviceBuffer::alloc(&ctx, total_pairs * 4)?;
            d_w.write(0, bytemuck::cast_slice(&weights))?;
            let d_mid_q8 = DeviceBuffer::alloc(&ctx, total_pairs * inter)?;
            let d_mid_ds = DeviceBuffer::alloc(&ctx, total_pairs * (inter / 16) * 8)?;
            let d_part = DeviceBuffer::alloc(&ctx, total_pairs * hidden * 4)?;
            let act_kind = if tokens == 1 { 1 | 0x100 } else { 1 };
            exps.launch(
                &kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(),
                d_d2s.ptr(), d_off.ptr(), d_w.ptr(), d_mid_q8.ptr(), d_mid_ds.ptr(), d_part.ptr(),
                tokens, top_k, act_kind, 0.0, 0.0,
            )?;
            stream.synchronize()?;
            let mut got = vec![0.0f32; total_pairs * hidden];
            d_part.read(0, bytemuck::cast_slice_mut(&mut got))?;
            let (cpb_g, ppb_g) = cuda::qsc_cuda::stream_bytes_per_block(c13);
            let (cpb_d, ppb_d) = cuda::qsc_cuda::stream_bytes_per_block(c2);
            let bpr_g = hidden / c13.block_elems() as usize;
            let bpr_d = inter / c2.block_elems() as usize;
            for pid in 0..total_pairs {
                let t = pid / top_k;
                let eid = pair_exp[pid];
                let gc = &sc.codes(eg)[eid * inter * bpr_g * cpb_g..(eid + 1) * inter * bpr_g * cpb_g];
                let gp_s = &sc.params(eg)[eid * inter * bpr_g * ppb_g..(eid + 1) * inter * bpr_g * ppb_g];
                let uc = &sc.codes(eu)[eid * inter * bpr_g * cpb_g..(eid + 1) * inter * bpr_g * cpb_g];
                let up_s = &sc.params(eu)[eid * inter * bpr_g * ppb_g..(eid + 1) * inter * bpr_g * ppb_g];
                let dc = &sc.codes(ed)[eid * hidden * bpr_d * cpb_d..(eid + 1) * hidden * bpr_d * cpb_d];
                let dp_s = &sc.params(ed)[eid * hidden * bpr_d * ppb_d..(eid + 1) * hidden * bpr_d * ppb_d];
                let gate = gemv_ref_f32(c13, gc, gp_s, inter as u64, hidden as u64, &x_f32[t]);
                let up = gemv_ref_f32(c13, uc, up_s, inter as u64, hidden as u64, &x_f32[t]);
                let mid: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
                let mut down = gemv_ref_f32(c2, dc, dp_s, hidden as u64, inter as u64, &mid);
                for v in &mut down {
                    *v *= weights[pid];
                }
                let max_abs = down.iter().fold(0.5f32, |m, &v| m.max(v.abs()));
                let tol = max_abs * 3e-2 + 0.05;
                for h_i in 0..hidden {
                    assert!(
                        (got[pid * hidden + h_i] - down[h_i]).abs() < tol,
                        "MoE M={tokens} ({c13:?},{c2:?}) pid={pid} h={h_i}: got {}, want {}",
                        got[pid * hidden + h_i],
                        down[h_i]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_m1_splitk_cubins_are_embedded_for_each_build_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "qsc_gemv")
            .unwrap_or_else(|| panic!("missing qsc_gemv in {arch}"));
        let syms = cuda::runtime::kernel_names_from_elf(elf)?;
        for expected in [
            "qsc_gemv_iq4xs_m1_sk",
            "qsc_gemv_q4k_m1_sk",
            "qsc_gemv_q5k_m1_sk",
            "qsc_gemv_q6k_m1_sk",
            "qsc_gemv_q8_m1_sk",
            "qsc_gemv_bf16_m1_sk",
            "qsc_gemv_f32_m1_sk",
        ] {
            assert!(syms.iter().any(|s| s == expected), "{arch} qsc_gemv missing {expected}");
        }
    }
    Ok(())
}

#[test]
fn qsc_m1_splitk_and_moe_imma32_bk128_parity() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    use cuda::qsc_cuda::QscMoeExperts;
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let tmp = tempfile::tempdir()?;

    // 1. M=1 Split-K GEMV across all 7 hot formats (`N = 260, K = 1024, split_k = 2, 4`)
    for &canon in &[
        Canonical::Iq4Xs,
        Canonical::Q4K,
        Canonical::Q5K,
        Canonical::Q6K,
        Canonical::Q8,
        Canonical::Bf16,
        Canonical::F32,
    ] {
        let (rows, cols) = (260usize, 1024usize);
        let bytes = finite_quant_blocks(canon, rows * cols / canon.block_elems() as usize, 505);
        let dims = [cols as u64, rows as u64];
        let gp = tmp.path().join(format!("m1sk_{canon:?}.gguf"));
        let sp = tmp.path().join(format!("m1sk_{canon:?}.qsc"));
        make_gguf(&gp, &[("w.weight", &dims[..], ggml_type_id(canon), bytes)]);
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let e = sc.tensor("w.weight").unwrap();
        let ql = QscLinear::upload_full(&ctx, &sc, "w.weight", None, false)?;

        let mut xb = Vec::with_capacity(cols * 2);
        let mut xf = Vec::with_capacity(cols);
        for c in 0..cols {
            let bf = bf16::from_f32(((c as f32) * 0.043).sin() * 1.1);
            xb.extend_from_slice(&bf.to_bits().to_le_bytes());
            xf.push(bf.to_f32());
        }
        let d_x = DeviceBuffer::alloc(&ctx, xb.len())?;
        d_x.write(0, &xb)?;
        let d_xq = DeviceBuffer::alloc(&ctx, cols)?;
        let d_xds = DeviceBuffer::alloc(&ctx, (cols / 16) * 8)?;
        let mut qa = cuda::params::QscQuantXArgs {
            x_bf16: d_x.ptr(),
            x_q8: d_xq.ptr(),
            x_ds: d_xds.ptr(),
            rows: 1,
            cols: cols as i32,
        };
        unsafe {
            kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([1, 1, 1], [128, 1, 1], &stream), &mut qa)?;
        }
        let want = gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, cols as u64, &xf);
        let row_max = want.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
        let tol = row_max * 1e-2 + 0.1;

        for &sk in &[2usize, 4usize] {
            let d_part = DeviceBuffer::alloc(&ctx, sk * rows * 4)?;
            let launched = ql.try_launch_m1_splitk(
                &kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(), d_part.ptr(), sk,
            )?;
            assert!(launched, "expected try_launch_m1_splitk=true for {canon:?}");
            stream.synchronize()?;
            let mut parts = vec![0.0f32; sk * rows];
            d_part.read(0, bytemuck::cast_slice_mut(&mut parts))?;
            for r in 0..rows {
                let mut got = 0.0f32;
                for s in 0..sk {
                    got += parts[s * rows + r];
                }
                assert!(
                    (got - want[r]).abs() < tol,
                    "m1_splitk {canon:?} sk={sk} row={r}: got={got}, want={} (tol={tol})",
                    want[r]
                );
            }
        }
    }

    // 2. MoE `IMMA32` `BK=128` (`M = 64, total_pairs = 128 -> use top_k=3 so total_pairs = 192 > 128!`)
    if sm.has_imma_s8() {
        let (hidden, inter, n_exp, top_k, tokens) = (512usize, 256usize, 4usize, 3usize, 64usize);
        let total_pairs = tokens * top_k;
        for &canon in &[Canonical::Iq4Xs, Canonical::Q4K, Canonical::Q5K] {
            let g_b = finite_quant_blocks(canon, n_exp * inter * hidden / canon.block_elems() as usize, 701);
            let u_b = finite_quant_blocks(canon, n_exp * inter * hidden / canon.block_elems() as usize, 702);
            let d_b = finite_quant_blocks(canon, n_exp * hidden * inter / canon.block_elems() as usize, 703);
            let dims_gu = [hidden as u64, inter as u64, n_exp as u64];
            let dims_dn = [inter as u64, hidden as u64, n_exp as u64];
            let gp = tmp.path().join(format!("bk128_moe_{canon:?}.gguf"));
            let sp = tmp.path().join(format!("bk128_moe_{canon:?}.qsc"));
            make_gguf(
                &gp,
                &[
                    ("g.weight", &dims_gu[..], ggml_type_id(canon), g_b),
                    ("u.weight", &dims_gu[..], ggml_type_id(canon), u_b),
                    ("d.weight", &dims_dn[..], ggml_type_id(canon), d_b),
                ],
            );
            let g = gguf::Gguf::open(&gp)?;
            sidecar::build(&g, &sp, 4096)?;
            let sc = sidecar::Sidecar::open(&sp)?;
            let eg = sc.tensor("g.weight").unwrap();
            let eu = sc.tensor("u.weight").unwrap();
            let ed = sc.tensor("d.weight").unwrap();
            let exps = QscMoeExperts::upload_split_gate_up(
                &ctx, &sc, "g.weight", "u.weight", None, None, "d.weight", None, n_exp, inter, hidden, 0, 1, false,
            )?;

            let mut x_bf16 = Vec::with_capacity(tokens * hidden * 2);
            let mut x_f32 = Vec::with_capacity(tokens);
            for t in 0..tokens {
                let mut row = Vec::with_capacity(hidden);
                for h_i in 0..hidden {
                    let bf = bf16::from_f32((((t * 17 + h_i) as f32) * 0.05).cos() * 0.7);
                    x_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
                    row.push(bf.to_f32());
                }
                x_f32.push(row);
            }
            let mut buckets = vec![Vec::<i32>::new(); n_exp];
            let mut pair_exp = vec![0usize; total_pairs];
            let mut weights = vec![0.0f32; total_pairs];
            for t in 0..tokens {
                for k in 0..top_k {
                    let pid = t * top_k + k;
                    let eid = (t + k) % n_exp;
                    pair_exp[pid] = eid;
                    weights[pid] = 0.25 + 0.1 * k as f32;
                    buckets[eid].push(pid as i32);
                }
            }
            let mut offsets = vec![0i32; n_exp + 1];
            let mut dst2src = Vec::with_capacity(total_pairs);
            for e in 0..n_exp {
                offsets[e] = dst2src.len() as i32;
                dst2src.extend_from_slice(&buckets[e]);
            }
            offsets[n_exp] = dst2src.len() as i32;

            let d_x = DeviceBuffer::alloc(&ctx, x_bf16.len())?;
            d_x.write(0, &x_bf16)?;
            let d_xq = DeviceBuffer::alloc(&ctx, tokens * hidden)?;
            let d_xds = DeviceBuffer::alloc(&ctx, tokens * (hidden / 16) * 8)?;
            let d_d2s = DeviceBuffer::alloc(&ctx, total_pairs * 4)?;
            d_d2s.write(0, bytemuck::cast_slice(&dst2src))?;
            let d_off = DeviceBuffer::alloc(&ctx, offsets.len() * 4)?;
            d_off.write(0, bytemuck::cast_slice(&offsets))?;
            let d_w = DeviceBuffer::alloc(&ctx, total_pairs * 4)?;
            d_w.write(0, bytemuck::cast_slice(&weights))?;
            let d_mid_q8 = DeviceBuffer::alloc(&ctx, total_pairs * inter)?;
            let d_mid_ds = DeviceBuffer::alloc(&ctx, total_pairs * (inter / 16) * 8)?;
            let d_part = DeviceBuffer::alloc(&ctx, total_pairs * hidden * 4)?;

            exps.launch(
                &kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(),
                d_d2s.ptr(), d_off.ptr(), d_w.ptr(), d_mid_q8.ptr(), d_mid_ds.ptr(), d_part.ptr(),
                tokens, top_k, 1, 0.0, 0.0,
            )?;
            stream.synchronize()?;
            let mut got = vec![0.0f32; total_pairs * hidden];
            d_part.read(0, bytemuck::cast_slice_mut(&mut got))?;

            let (cpb, ppb) = cuda::qsc_cuda::stream_bytes_per_block(canon);
            let bpr_g = hidden / canon.block_elems() as usize;
            let bpr_d = inter / canon.block_elems() as usize;
            for pid in [0usize, 1, 7, 95, 191] {
                let t = pid / top_k;
                let eid = pair_exp[pid];
                let gc = &sc.codes(eg)[eid * inter * bpr_g * cpb..(eid + 1) * inter * bpr_g * cpb];
                let gp_s = &sc.params(eg)[eid * inter * bpr_g * ppb..(eid + 1) * inter * bpr_g * ppb];
                let uc = &sc.codes(eu)[eid * inter * bpr_g * cpb..(eid + 1) * inter * bpr_g * cpb];
                let up_s = &sc.params(eu)[eid * inter * bpr_g * ppb..(eid + 1) * inter * bpr_g * ppb];
                let dc = &sc.codes(ed)[eid * hidden * bpr_d * cpb..(eid + 1) * hidden * bpr_d * cpb];
                let dp_s = &sc.params(ed)[eid * hidden * bpr_d * ppb..(eid + 1) * hidden * bpr_d * ppb];
                let gate = gemv_ref_f32(canon, gc, gp_s, inter as u64, hidden as u64, &x_f32[t]);
                let up = gemv_ref_f32(canon, uc, up_s, inter as u64, hidden as u64, &x_f32[t]);
                let mid: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
                let mut down = gemv_ref_f32(canon, dc, dp_s, hidden as u64, inter as u64, &mid);
                for v in &mut down {
                    *v *= weights[pid];
                }
                let max_abs = down.iter().fold(0.5f32, |m, &v| m.max(v.abs()));
                let tol = max_abs * 3e-2 + 0.05;
                for h_i in 0..hidden {
                    assert!(
                        (got[pid * hidden + h_i] - down[h_i]).abs() < tol,
                        "BK=128 MoE IMMA32 {canon:?} pid={pid} h={h_i}: got {}, want {}",
                        got[pid * hidden + h_i],
                        down[h_i]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_lowbit_dense_cubins_are_embedded_for_each_build_target() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf_v) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "qsc_gemv")
            .unwrap_or_else(|| panic!("missing qsc_gemv in {arch}"));
        let syms_v = cuda::runtime::kernel_names_from_elf(elf_v)?;
        for fmt in ["iq1s", "iq1m", "iq2xxs", "iq2xs", "iq2s", "iq3xxs", "iq3s", "iq4nl", "q2k", "q3k"] {
            for sfx in ["m1", "m4"] {
                let k = format!("qsc_gemv_{fmt}_{sfx}");
                assert!(syms_v.iter().any(|s| s == &k), "{arch} qsc_gemv missing {k}");
            }
        }
        for fmt in ["iq3s", "iq3xxs", "iq2s", "iq2xxs", "iq4nl", "q3k"] {
            let k = format!("qsc_gemv_{fmt}_m1_sk");
            assert!(syms_v.iter().any(|s| s == &k), "{arch} qsc_gemv missing {k}");
        }
        let (_, elf_m) = tbl
            .iter()
            .find(|&&(stem, _)| stem == "qsc_gemm_imma")
            .unwrap_or_else(|| panic!("missing qsc_gemm_imma in {arch}"));
        let syms_m = cuda::runtime::kernel_names_from_elf(elf_m)?;
        for fmt in ["iq1s", "iq1m", "iq2xxs", "iq2xs", "iq2s", "iq3xxs", "iq3s", "iq4nl", "q2k", "q3k"] {
            let k = format!("qsc_gemm_imma32_{fmt}_128x128");
            assert!(syms_m.iter().any(|s| s == &k), "{arch} qsc_gemm_imma missing {k}");
        }
    }
    Ok(())
}

#[test]
fn qsc_lowbit_dense_parity_all_modes() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let tmp = tempfile::tempdir()?;

    let fmts = [
        Canonical::Iq1S,
        Canonical::Iq1M,
        Canonical::Iq2Xxs,
        Canonical::Iq2Xs,
        Canonical::Iq2S,
        Canonical::Iq3Xxs,
        Canonical::Iq3S,
        Canonical::Iq4Nl,
        Canonical::Q2K,
        Canonical::Q3K,
    ];
    let sk_fmts = [
        Canonical::Iq3S,
        Canonical::Iq3Xxs,
        Canonical::Iq2S,
        Canonical::Iq2Xxs,
        Canonical::Iq4Nl,
        Canonical::Q3K,
    ];

    for (fi, &canon) in fmts.iter().enumerate() {
        for &(rows, cols, m_list) in &[
            (515usize, 256usize, &[1usize][..]),
            (515usize, 1024usize, &[1usize, 3usize, 64usize][..]),
        ] {
            let bytes = finite_quant_blocks(canon, rows * cols / canon.block_elems() as usize, 800 + fi as u64 * 17 + cols as u64);
            let dims = [cols as u64, rows as u64];
            let gp = tmp.path().join(format!("lb_{canon:?}_{rows}_{cols}.gguf"));
            let sp = tmp.path().join(format!("lb_{canon:?}_{rows}_{cols}.qsc"));
            make_gguf(&gp, &[("w.weight", &dims[..], ggml_type_id(canon), bytes)]);
            let g = gguf::Gguf::open(&gp)?;
            sidecar::build(&g, &sp, 4096)?;
            let sc = sidecar::Sidecar::open(&sp)?;
            let e = sc.tensor("w.weight").unwrap();
            let tsc = 0.75f32;
            let ql = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;

            for &m in m_list {
                let mut xb = Vec::with_capacity(m * cols * 2);
                let mut xf = Vec::with_capacity(m * cols);
                for r in 0..m {
                    for c in 0..cols {
                        let bf = bf16::from_f32((((r * 31 + c) as f32) * 0.037).sin() * 1.15);
                        xb.extend_from_slice(&bf.to_bits().to_le_bytes());
                        xf.push(bf.to_f32());
                    }
                }
                let d_x = DeviceBuffer::alloc(&ctx, xb.len())?;
                d_x.write(0, &xb)?;
                let d_xq = DeviceBuffer::alloc(&ctx, m * cols)?;
                let d_xds = DeviceBuffer::alloc(&ctx, m * (cols / 16) * 8)?;
                let mut qa = cuda::params::QscQuantXArgs {
                    x_bf16: d_x.ptr(),
                    x_q8: d_xq.ptr(),
                    x_ds: d_xds.ptr(),
                    rows: m as i32,
                    cols: cols as i32,
                };
                unsafe {
                    kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
                }
                let d_out = DeviceBuffer::alloc(&ctx, m * rows * 4)?;
                ql.launch_prequant(&kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(), d_out.ptr(), m, 1, 0.0, 0)?;
                stream.synchronize()?;
                let mut got = vec![0.0f32; m * rows];
                d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut sq_err = 0.0f64;
                for r in 0..m {
                    let want = gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, cols as u64, &xf[r * cols..(r + 1) * cols]);
                    for j in 0..rows {
                        let w = want[j] * tsc;
                        let g_v = got[r * rows + j];
                        dot += (g_v as f64) * (w as f64);
                        na += (g_v as f64).powi(2);
                        nb += (w as f64).powi(2);
                        sq_err += ((g_v - w) as f64).powi(2);
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                let rel_rmse = (sq_err / nb.max(1e-12)).sqrt();
                assert!(
                    cos >= 0.999 && rel_rmse < 1.5e-2,
                    "lowbit dense {canon:?} rows={rows} cols={cols} m={m}: cos={cos:.6} rel_rmse={rel_rmse:.5}"
                );

                // Deterministic M=1 split_k = 2 parity
                if m == 1 && cols == 1024 && sk_fmts.contains(&canon) {
                    let d_part = DeviceBuffer::alloc(&ctx, 2 * rows * 4)?;
                    let ok1 = ql.try_launch_m1_splitk(&kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(), d_part.ptr(), 2)?;
                    assert!(ok1, "expected try_launch_m1_splitk=true for {canon:?}");
                    stream.synchronize()?;
                    let mut p1 = vec![0.0f32; 2 * rows];
                    d_part.read(0, bytemuck::cast_slice_mut(&mut p1))?;
                    let ok2 = ql.try_launch_m1_splitk(&kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(), d_part.ptr(), 2)?;
                    assert!(ok2);
                    stream.synchronize()?;
                    let mut p2 = vec![0.0f32; 2 * rows];
                    d_part.read(0, bytemuck::cast_slice_mut(&mut p2))?;
                    assert_eq!(
                        bytemuck::cast_slice::<f32, u32>(&p1),
                        bytemuck::cast_slice::<f32, u32>(&p2),
                        "split_k=2 must be bit-exact deterministic for {canon:?}"
                    );
                    let want = gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, cols as u64, &xf[..cols]);
                    let mut dot_s = 0.0f64;
                    let mut na_s = 0.0f64;
                    let mut nb_s = 0.0f64;
                    for j in 0..rows {
                        let g_v = p1[j] + p1[rows + j];
                        let w = want[j] * tsc;
                        dot_s += (g_v as f64) * (w as f64);
                        na_s += (g_v as f64).powi(2);
                        nb_s += (w as f64).powi(2);
                    }
                    let cos_s = dot_s / (na_s.sqrt() * nb_s.sqrt()).max(1e-12);
                    assert!(cos_s >= 0.999, "split_k=2 {canon:?}: cos={cos_s:.6}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_moe_q2k_q3k_q6k_parity_and_cubins() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf_v) = tbl.iter().find(|&&(s, _)| s == "qsc_gemv").unwrap();
        let syms_v = cuda::runtime::kernel_names_from_elf(elf_v)?;
        let (_, elf_m) = tbl.iter().find(|&&(s, _)| s == "qsc_gemm_imma").unwrap();
        let syms_m = cuda::runtime::kernel_names_from_elf(elf_m)?;
        for fmt in ["q2k", "q3k", "q6k"] {
            for side in ["w13", "w2"] {
                for sfx in ["m1", "dp4a"] {
                    let k = format!("qsc_moe_{side}_{fmt}_{sfx}");
                    assert!(syms_v.iter().any(|s| s == &k), "{arch} qsc_gemv missing {k}");
                }
                let km = format!("qsc_moe_{side}_{fmt}_imma32");
                assert!(syms_m.iter().any(|s| s == &km), "{arch} qsc_gemm_imma missing {km}");
            }
        }
    }
    if !has_cuda_gpu() {
        return Ok(());
    }
    use cuda::qsc_cuda::QscMoeExperts;
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let tmp = tempfile::tempdir()?;

    let (hidden, inter, n_exp, top_k) = (512usize, 256usize, 16usize, 4usize);
    for (fi, &canon) in [Canonical::Q2K, Canonical::Q3K, Canonical::Q6K].iter().enumerate() {
        let g_b = finite_quant_blocks(canon, n_exp * inter * hidden / canon.block_elems() as usize, 910 + fi as u64 * 3);
        let u_b = finite_quant_blocks(canon, n_exp * inter * hidden / canon.block_elems() as usize, 911 + fi as u64 * 3);
        let d_b = finite_quant_blocks(canon, n_exp * hidden * inter / canon.block_elems() as usize, 912 + fi as u64 * 3);
        let dims_gu = [hidden as u64, inter as u64, n_exp as u64];
        let dims_dn = [inter as u64, hidden as u64, n_exp as u64];
        let gp = tmp.path().join(format!("moe_k_{canon:?}.gguf"));
        let sp = tmp.path().join(format!("moe_k_{canon:?}.qsc"));
        make_gguf(
            &gp,
            &[
                ("g.weight", &dims_gu[..], ggml_type_id(canon), g_b),
                ("u.weight", &dims_gu[..], ggml_type_id(canon), u_b),
                ("d.weight", &dims_dn[..], ggml_type_id(canon), d_b),
            ],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let eg = sc.tensor("g.weight").unwrap();
        let eu = sc.tensor("u.weight").unwrap();
        let ed = sc.tensor("d.weight").unwrap();
        let exps = QscMoeExperts::upload_split_gate_up(
            &ctx, &sc, "g.weight", "u.weight", None, None, "d.weight", None, n_exp, inter, hidden, 0, 1, false,
        )?;
        let (cpb, ppb) = cuda::qsc_cuda::stream_bytes_per_block(canon);
        let bpr_g = hidden / canon.block_elems() as usize;
        let bpr_d = inter / canon.block_elems() as usize;

        for &tokens in &[1usize, 3usize, 64usize] {
            for &act_kind in &[1i32, 0i32] {
                let total_pairs = tokens * top_k;
                let mut x_bf16 = Vec::with_capacity(tokens * hidden * 2);
                let mut x_f32 = Vec::with_capacity(tokens);
                for t in 0..tokens {
                    let mut row = Vec::with_capacity(hidden);
                    for c in 0..hidden {
                        let bf = bf16::from_f32((((t * 19 + c) as f32) * 0.041).sin() * 1.1);
                        x_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
                        row.push(bf.to_f32());
                    }
                    x_f32.push(row);
                }
                let mut per_exp: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
                let mut pair_exp = vec![0usize; total_pairs];
                let mut weights = vec![0.0f32; total_pairs];
                for t in 0..tokens {
                    for k_i in 0..top_k {
                        let pid = t * top_k + k_i;
                        let eid = (t * 3 + k_i * 5) % n_exp;
                        per_exp[eid].push(pid);
                        pair_exp[pid] = eid;
                        weights[pid] = 0.2 + 0.1 * (k_i as f32);
                    }
                }
                let mut eoff = vec![0i32; n_exp + 1];
                let mut dst2src = Vec::with_capacity(total_pairs);
                for eid in 0..n_exp {
                    eoff[eid] = dst2src.len() as i32;
                    for &pid in &per_exp[eid] {
                        dst2src.push(pid as i32);
                    }
                }
                eoff[n_exp] = dst2src.len() as i32;

                let d_x = DeviceBuffer::alloc(&ctx, x_bf16.len())?;
                d_x.write(0, &x_bf16)?;
                let d_xq = DeviceBuffer::alloc(&ctx, tokens * hidden)?;
                let d_xds = DeviceBuffer::alloc(&ctx, tokens * (hidden / 16) * 8)?;
                let mut qa = cuda::params::QscQuantXArgs {
                    x_bf16: d_x.ptr(),
                    x_q8: d_xq.ptr(),
                    x_ds: d_xds.ptr(),
                    rows: tokens as i32,
                    cols: hidden as i32,
                };
                unsafe {
                    kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([tokens as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
                }
                let d_dst2src = DeviceBuffer::alloc(&ctx, dst2src.len() * 4)?;
                d_dst2src.write(0, bytemuck::cast_slice(&dst2src))?;
                let d_eoff = DeviceBuffer::alloc(&ctx, eoff.len() * 4)?;
                d_eoff.write(0, bytemuck::cast_slice(&eoff))?;
                let d_wts = DeviceBuffer::alloc(&ctx, weights.len() * 4)?;
                d_wts.write(0, bytemuck::cast_slice(&weights))?;
                let d_mid_q8 = DeviceBuffer::alloc(&ctx, total_pairs * inter)?;
                let d_mid_ds = DeviceBuffer::alloc(&ctx, total_pairs * (inter / 16) * 8)?;
                let d_part = DeviceBuffer::alloc(&ctx, total_pairs * hidden * 4)?;

                let (gcap, ucap) = if act_kind == 0 { (7.0f32, 7.0f32) } else { (0.0, 0.0) };
                exps.launch_prequant(
                    &kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(),
                    d_dst2src.ptr(), d_eoff.ptr(), d_wts.ptr(),
                    d_mid_q8.ptr(), d_mid_ds.ptr(), d_part.ptr(),
                    tokens, top_k, act_kind, gcap, ucap,
                )?;
                stream.synchronize()?;
                let mut got = vec![0.0f32; total_pairs * hidden];
                d_part.read(0, bytemuck::cast_slice_mut(&mut got))?;

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for pid in 0..total_pairs.min(24) {
                    let t = pid / top_k;
                    let eid = pair_exp[pid];
                    let gc = &sc.codes(eg)[eid * inter * bpr_g * cpb..(eid + 1) * inter * bpr_g * cpb];
                    let gp_s = &sc.params(eg)[eid * inter * bpr_g * ppb..(eid + 1) * inter * bpr_g * ppb];
                    let uc = &sc.codes(eu)[eid * inter * bpr_g * cpb..(eid + 1) * inter * bpr_g * cpb];
                    let up_s = &sc.params(eu)[eid * inter * bpr_g * ppb..(eid + 1) * inter * bpr_g * ppb];
                    let dc = &sc.codes(ed)[eid * hidden * bpr_d * cpb..(eid + 1) * hidden * bpr_d * cpb];
                    let dp_s = &sc.params(ed)[eid * hidden * bpr_d * ppb..(eid + 1) * hidden * bpr_d * ppb];
                    let gate = gemv_ref_f32(canon, gc, gp_s, inter as u64, hidden as u64, &x_f32[t]);
                    let up = gemv_ref_f32(canon, uc, up_s, inter as u64, hidden as u64, &x_f32[t]);
                    let mid: Vec<f32> = gate
                        .iter()
                        .zip(&up)
                        .map(|(&gv, &uv)| {
                            if act_kind == 0 {
                                let g = if gcap > 0.0 { gcap * (gv / gcap).tanh() } else { gv };
                                let act = g / (1.0 + (-gv).exp());
                                let lin = if ucap > 0.0 { ucap * (uv / ucap).tanh() } else { uv };
                                act * lin
                            } else {
                                (gv / (1.0 + (-gv).exp())) * uv
                            }
                        })
                        .collect();
                    let down = gemv_ref_f32(canon, dc, dp_s, hidden as u64, inter as u64, &mid);
                    for h_i in 0..hidden {
                        let w = down[h_i] * weights[pid];
                        let g_v = got[pid * hidden + h_i];
                        dot += (g_v as f64) * (w as f64);
                        na += (g_v as f64).powi(2);
                        nb += (w as f64).powi(2);
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
                assert!(
                    cos >= 0.999,
                    "MoE {canon:?} tokens={tokens} act={act_kind}: cos={cos:.6}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_nvfp4_sm120_cubins_embedded() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let (_, elf_m) = tbl.iter().find(|&&(s, _)| s == "qsc_gemm_imma").unwrap();
        let syms = cuda::runtime::kernel_names_from_elf(elf_m)?;
        for expected in [
            "qsc_gemm_imma32_nvfp4_128x128",
            "qsc_gemm_nvfp4_sm120_128x128",
            "qsc_moe_w13_nvfp4_sm120",
            "qsc_moe_w2_nvfp4_sm120",
        ] {
            assert!(syms.iter().any(|s| s == expected), "{arch} qsc_gemm_imma missing {expected}");
        }
    }
    Ok(())
}

#[test]
fn qsc_nvfp4_sm120_dense_and_moe_parity() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    use cuda::qsc_cuda::QscMoeExperts;
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let tmp = tempfile::tempdir()?;

    // 1. Dense NVFP4 sm_120a prefill (aligned M=64 & unaligned M=129, unaligned N=515, K=2048, tensor_scale=0.65)
    {
        let canon = Canonical::Nvfp4;
        let (rows, cols) = (515usize, 2048usize);
        let tsc = 0.65f32;
        let bytes = finite_quant_blocks(canon, rows * cols / 64, 1201);
        let dims = [cols as u64, rows as u64];
        let gp = tmp.path().join("nvfp4_sm120_dense.gguf");
        let sp = tmp.path().join("nvfp4_sm120_dense.qsc");
        make_gguf(&gp, &[("w.weight", &dims[..], ggml_type_id(canon), bytes)]);
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let e = sc.tensor("w.weight").unwrap();
        let ql = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;

        for &m in &[64usize, 129usize] {
            let mut xb = Vec::with_capacity(m * cols * 2);
            let mut xf = Vec::with_capacity(m * cols);
            for r in 0..m {
                for c in 0..cols {
                    let bf = bf16::from_f32((((r * 23 + c) as f32) * 0.031).sin() * 1.25);
                    xb.extend_from_slice(&bf.to_bits().to_le_bytes());
                    xf.push(bf.to_f32());
                }
            }
            let d_x = DeviceBuffer::alloc(&ctx, xb.len())?;
            d_x.write(0, &xb)?;
            let d_out = DeviceBuffer::alloc(&ctx, m * rows * 4)?;
            let d_sk = DeviceBuffer::alloc(&ctx, 4 * m * rows * 4)?;

            // Run twice with split_k scratch to verify bit-exact determinism + parity
            ql.launch_prequant_ex(&kernels, &stream, d_x.ptr(), 0, 0, d_out.ptr(), m, 1, 0.0, 0, Some((d_sk.ptr(), d_sk.len())))?;
            stream.synchronize()?;
            let mut got1 = vec![0.0f32; m * rows];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got1))?;

            ql.launch_prequant_ex(&kernels, &stream, d_x.ptr(), 0, 0, d_out.ptr(), m, 1, 0.0, 0, Some((d_sk.ptr(), d_sk.len())))?;
            stream.synchronize()?;
            let mut got2 = vec![0.0f32; m * rows];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got2))?;
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(&got1),
                bytemuck::cast_slice::<f32, u32>(&got2),
                "sm120 NVFP4 dense m={m} must be bit-exact deterministic"
            );

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for r in 0..m {
                let want = gemv_ref(canon, sc.codes(e), sc.params(e), rows as u64, cols as u64, &xf[r * cols..(r + 1) * cols]);
                for j in 0..rows {
                    let w = want[j] * tsc;
                    let gv = got1[r * rows + j];
                    dot += (gv as f64) * (w as f64);
                    na += (gv as f64).powi(2);
                    nb += (w as f64).powi(2);
                }
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            assert!(cos >= 0.992, "sm120 NVFP4 dense m={m}: cos={cos:.6}");
        }
    }

    // 2. MoE NVFP4 sm_120a prefill (`tokens=64, hidden=2048, inter=512, top_k=6, n_exp=32`, non-1.0 per-expert scales, SwiGLU + SiTU)
    {
        let canon = Canonical::Nvfp4;
        let (hidden, inter, n_exp, top_k, tokens) = (2048usize, 512usize, 32usize, 6usize, 64usize);
        let total_pairs = tokens * top_k;
        let g_b = finite_quant_blocks(canon, n_exp * inter * hidden / 64, 1210);
        let u_b = finite_quant_blocks(canon, n_exp * inter * hidden / 64, 1211);
        let d_b = finite_quant_blocks(canon, n_exp * hidden * inter / 64, 1212);
        let g_sc: Vec<f32> = (0..n_exp).map(|i| 0.5 + 0.03 * (i as f32)).collect();
        let u_sc: Vec<f32> = (0..n_exp).map(|i| 0.7 + 0.02 * (i as f32)).collect();
        let d_sc: Vec<f32> = (0..n_exp).map(|i| 0.6 + 0.025 * (i as f32)).collect();
        let dims_gu = [hidden as u64, inter as u64, n_exp as u64];
        let dims_dn = [inter as u64, hidden as u64, n_exp as u64];
        let gp = tmp.path().join("nvfp4_sm120_moe.gguf");
        let sp = tmp.path().join("nvfp4_sm120_moe.qsc");
        make_gguf(
            &gp,
            &[
                ("g.weight", &dims_gu[..], ggml_type_id(canon), g_b),
                ("u.weight", &dims_gu[..], ggml_type_id(canon), u_b),
                ("d.weight", &dims_dn[..], ggml_type_id(canon), d_b),
            ],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let eg = sc.tensor("g.weight").unwrap();
        let eu = sc.tensor("u.weight").unwrap();
        let ed = sc.tensor("d.weight").unwrap();
        let exps = QscMoeExperts::upload_split_gate_up(
            &ctx, &sc, "g.weight", "u.weight", Some(&g_sc), Some(&u_sc), "d.weight", Some(&d_sc),
            n_exp, inter, hidden, 0, 1, false,
        )?;
        let (cpb, ppb) = cuda::qsc_cuda::stream_bytes_per_block(canon);
        let bpr_g = hidden / 64;
        let bpr_d = inter / 64;

        let mut x_bf16 = Vec::with_capacity(tokens * hidden * 2);
        let mut x_f32 = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let mut row = Vec::with_capacity(hidden);
            for c in 0..hidden {
                let bf = bf16::from_f32((((t * 17 + c) as f32) * 0.029).sin() * 1.1);
                x_bf16.extend_from_slice(&bf.to_bits().to_le_bytes());
                row.push(bf.to_f32());
            }
            x_f32.push(row);
        }
        let mut per_exp: Vec<Vec<usize>> = vec![Vec::new(); n_exp];
        let mut pair_exp = vec![0usize; total_pairs];
        let mut weights = vec![0.0f32; total_pairs];
        for t in 0..tokens {
            for k_i in 0..top_k {
                let pid = t * top_k + k_i;
                let eid = (t * 5 + k_i * 7) % n_exp;
                per_exp[eid].push(pid);
                pair_exp[pid] = eid;
                weights[pid] = 0.15 + 0.08 * (k_i as f32);
            }
        }
        let mut eoff = vec![0i32; n_exp + 1];
        let mut dst2src = Vec::with_capacity(total_pairs);
        for eid in 0..n_exp {
            eoff[eid] = dst2src.len() as i32;
            for &pid in &per_exp[eid] {
                dst2src.push(pid as i32);
            }
        }
        eoff[n_exp] = dst2src.len() as i32;

        let d_x = DeviceBuffer::alloc(&ctx, x_bf16.len())?;
        d_x.write(0, &x_bf16)?;
        let d_xq = DeviceBuffer::alloc(&ctx, tokens * hidden)?;
        let d_xds = DeviceBuffer::alloc(&ctx, tokens * (hidden / 16) * 8)?;
        let d_dst2src = DeviceBuffer::alloc(&ctx, dst2src.len() * 4)?;
        d_dst2src.write(0, bytemuck::cast_slice(&dst2src))?;
        let d_eoff = DeviceBuffer::alloc(&ctx, eoff.len() * 4)?;
        d_eoff.write(0, bytemuck::cast_slice(&eoff))?;
        let d_wts = DeviceBuffer::alloc(&ctx, weights.len() * 4)?;
        d_wts.write(0, bytemuck::cast_slice(&weights))?;
        let d_mid_q8 = DeviceBuffer::alloc(&ctx, total_pairs * inter)?;
        let d_mid_ds = DeviceBuffer::alloc(&ctx, total_pairs * (inter / 16) * 8)?;
        let d_part = DeviceBuffer::alloc(&ctx, total_pairs * hidden * 4)?;

        // Force the sm_120a MoE NVFP4 kernel even on small synthetic M so parity is verified on GPU.
        unsafe { std::env::set_var("LUNATIC_FORCE_SM120_NVFP4_MOE", "1"); }
        for &act_kind in &[1i32, 0i32] {
            let (gcap, ucap) = if act_kind == 0 { (7.0f32, 7.0f32) } else { (0.0, 0.0) };
            exps.launch_prequant(
                &kernels, &stream, d_x.ptr(), d_xq.ptr(), d_xds.ptr(),
                d_dst2src.ptr(), d_eoff.ptr(), d_wts.ptr(),
                d_mid_q8.ptr(), d_mid_ds.ptr(), d_part.ptr(),
                tokens, top_k, act_kind, gcap, ucap,
            )?;
            stream.synchronize()?;
            let mut got = vec![0.0f32; total_pairs * hidden];
            d_part.read(0, bytemuck::cast_slice_mut(&mut got))?;

            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for pid in 0..16usize {
                let t = pid / top_k;
                let eid = pair_exp[pid];
                let gc = &sc.codes(eg)[eid * inter * bpr_g * cpb..(eid + 1) * inter * bpr_g * cpb];
                let gp_s = &sc.params(eg)[eid * inter * bpr_g * ppb..(eid + 1) * inter * bpr_g * ppb];
                let uc = &sc.codes(eu)[eid * inter * bpr_g * cpb..(eid + 1) * inter * bpr_g * cpb];
                let up_s = &sc.params(eu)[eid * inter * bpr_g * ppb..(eid + 1) * inter * bpr_g * ppb];
                let dc = &sc.codes(ed)[eid * hidden * bpr_d * cpb..(eid + 1) * hidden * bpr_d * cpb];
                let dp_s = &sc.params(ed)[eid * hidden * bpr_d * ppb..(eid + 1) * hidden * bpr_d * ppb];
                let gate: Vec<f32> = gemv_ref_f32(canon, gc, gp_s, inter as u64, hidden as u64, &x_f32[t])
                    .into_iter()
                    .map(|v| v * g_sc[eid])
                    .collect();
                let up: Vec<f32> = gemv_ref_f32(canon, uc, up_s, inter as u64, hidden as u64, &x_f32[t])
                    .into_iter()
                    .map(|v| v * u_sc[eid])
                    .collect();
                let mid: Vec<f32> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&gv, &uv)| {
                        if act_kind == 0 {
                            let g = gcap * (gv / gcap).tanh();
                            let act = g / (1.0 + (-gv).exp());
                            let lin = ucap * (uv / ucap).tanh();
                            act * lin
                        } else {
                            (gv / (1.0 + (-gv).exp())) * uv
                        }
                    })
                    .collect();
                let down = gemv_ref_f32(canon, dc, dp_s, hidden as u64, inter as u64, &mid);
                for h_i in 0..hidden {
                    let w = down[h_i] * d_sc[eid] * weights[pid];
                    let gv = got[pid * hidden + h_i];
                    dot += (gv as f64) * (w as f64);
                    na += (gv as f64).powi(2);
                    nb += (w as f64).powi(2);
                }
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            // Cascaded double-4-bit (E2M1 -> act -> E2M1) theoretical SQNR floor is ~0.985 vs FP32 reference.
            assert!(cos >= 0.985, "sm120 NVFP4 MoE act={act_kind}: cos={cos:.6}");
        }
    }
    Ok(())
}

#[test]
fn qsc_nvfp4_m16_and_scale_oracle_cubins_embedded() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in [
            "qsc_gemv_nvfp4_m1_4row",
            "qsc_gemv_nvfp4_2r_m2_pf",
            "qsc_gemv_nvfp4_2r_m3_pf",
            "qsc_gemv_nvfp4_2r_m4_pf",
            "qsc_gemv_nvfp4_m8_coal",
            "qsc_gemv_nvfp4_m16_coal",
            "qsc_moe_w13_nvfp4_o1_16_lpt",
            "qsc_moe_w2_nvfp4_m1_8l",
            "qsc_moe_w2_nvfp4_o1_8l_lpt",
            "nt_moe_up_relu2_nvfp4_batch",
            "qsc_gemm_imma32_nvfp4_m8",
            "qsc_gemm_imma32_nvfp4_m16",
            "qsc_gemm_imma32_q4k_m16",
            "qsc_gemm_imma32_q8_m16",
            "qsc_gemm_imma32_iq4xs_m16",
        ] {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }

    // Verify `dequant_gguf_row` and `GlimmerCpu` fold `.scale` tensors on NVFP4 GGUFs.
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("nvfp4_scale.gguf");
    let k = 64usize;
    let rows = 4usize;
    let raw_nv = finite_quant_blocks(Canonical::Nvfp4, rows * (k / 64), 4242);
    let sc_val = 2.5e-4f32;
    make_gguf(
        &path,
        &[
            ("token_embd.weight", &[k as u64, rows as u64], ggml_type_id(Canonical::Nvfp4), raw_nv.clone()),
            ("token_embd.scale", &[1u64], 0u32, sc_val.to_le_bytes().to_vec()),
        ],
    );
    let g = gguf::Gguf::open(&path)?;
    for r in 0..rows {
        let mut got = vec![0.0f32; k];
        model::flint::dequant_gguf_row(&g, "token_embd.weight", r, &mut got)?;
        let mut unscaled = vec![0.0f32; k];
        quant::dequant_row(Canonical::Nvfp4, &raw_nv[r * 36..(r + 1) * 36], &mut unscaled);
        for i in 0..k {
            let want = unscaled[i] * sc_val;
            assert!(
                (got[i] - want).abs() <= 1e-9,
                "row {r} col {i}: dequant_gguf_row={} != unscaled*scale={}",
                got[i],
                want
            );
        }
    }
    Ok(())
}

#[test]
fn qsc_coal_m8_and_imma_m16_tc_match_cpu_ref() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev_idx: usize = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(dev_idx)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;

    let fmts = [
        Canonical::Iq4Xs,
        Canonical::Q4K,
        Canonical::Q5K,
        Canonical::Q6K,
        Canonical::Q8,
        Canonical::Iq4Nl,
        Canonical::Q5_0,
        Canonical::Bf16,
    ];
    let cases = [
        (5usize, 256usize, 256usize),
        (6, 512, 1024),
        (8, 1024, 2048),
        (9, 1024, 1024),
        (13, 1024, 1024),
        (16, 1024, 1024),
    ];
    let tmp = tempfile::tempdir()?;
    for (fi, &fmt) in fmts.iter().enumerate() {
        for &(m, n, k) in &cases {
            let gguf_path = tmp.path().join(format!("t_{fi}_{m}_{n}_{k}.gguf"));
            let qsc_path = tmp.path().join(format!("t_{fi}_{m}_{n}_{k}.qsc"));
            let nb = (n * k) / fmt.ggml().block_elems() as usize;
            let raw = finite_quant_blocks(fmt, nb, (fi as u64 + 1) * 97 + (m * 13 + n) as u64);
            make_gguf(&gguf_path, &[("w.weight", &[k as u64, n as u64], ggml_type_id(fmt), raw)]);
            let g = gguf::Gguf::open(&gguf_path)?;
            sidecar::build(&g, &qsc_path, 4096)?;
            let sc = sidecar::Sidecar::open(&qsc_path)?;
            let entry = sc.tensor("w.weight").unwrap();
            let lin = QscLinear::upload_full(&ctx, &sc, "w.weight", None, false)?;

            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i.wrapping_mul(1103515245).wrapping_add(12345 + fi)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0)
                .collect();
            let x_bf16: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            let mut x_q8 = vec![0i8; m * k];
            let mut x_ds = vec![[0.0f32; 2]; m * (k / 16)];
            let mut x_deq = vec![0.0f32; m * k];
            for t in 0..m {
                for b32 in 0..(k / 32) {
                    let base = t * k + b32 * 32;
                    let amax = x_f32[base..base + 32].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let d = amax / 127.0;
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let mut s0 = 0i32;
                    let mut s1 = 0i32;
                    for j in 0..16 {
                        let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        x_q8[base + j] = q;
                        x_deq[base + j] = q as f32 * d;
                        s0 += q as i32;
                    }
                    for j in 16..32 {
                        let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        x_q8[base + j] = q;
                        x_deq[base + j] = q as f32 * d;
                        s1 += q as i32;
                    }
                    x_ds[t * (k / 16) + b32 * 2] = [d, d * s0 as f32];
                    x_ds[t * (k / 16) + b32 * 2 + 1] = [d, d * s1 as f32];
                }
            }
            let d_x_bf = DeviceBuffer::alloc(&ctx, x_bf16.len() * 2)?;
            let d_x_q8 = DeviceBuffer::alloc(&ctx, x_q8.len())?;
            let d_x_ds = DeviceBuffer::alloc(&ctx, x_ds.len() * 8)?;
            let d_out = DeviceBuffer::alloc(&ctx, m * n * 4)?;
            d_x_bf.write(0, bytemuck::cast_slice(&x_bf16))?;
            d_x_q8.write(0, bytemuck::cast_slice(&x_q8))?;
            d_x_ds.write(0, bytemuck::cast_slice(&x_ds))?;
            lin.launch_prequant(&kernels, &stream, d_x_bf.ptr(), d_x_q8.ptr(), d_x_ds.ptr(), d_out.ptr(), m, 1, 0.0, 0)?;
            stream.synchronize()?;
            let mut got = vec![0.0f32; m * n];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;

            let mut max_err = 0.0f32;
            let mut ref_rms = 0.0f64;
            let x_bf_ref: Vec<f32> = x_bf16.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
            let x_ref = if matches!(fmt, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                &x_bf_ref
            } else {
                &x_deq
            };
            for t in 0..m {
                let want = gemv_ref_f32(entry.canonical, sc.codes(entry), sc.params(entry), n as u64, k as u64, &x_ref[t * k..(t + 1) * k]);
                for r in 0..n {
                    let diff = (got[t * n + r] - want[r]).abs();
                    max_err = max_err.max(diff);
                    ref_rms += (want[r] as f64).powi(2);
                }
            }
            let rms = (ref_rms / (m * n) as f64).sqrt() as f32;
            let rel = max_err / rms.max(1e-3);
            assert!(
                rel < 1e-4,
                "coal/imma_m16_tc parity FAIL fmt={fmt:?} m={m} n={n} k={k}: max_err={max_err:.6} rms={rms:.4} rel={rel:.6}"
            );
        }
    }
    Ok(())
}

#[test]
fn qsc_nvfp4_m16_m1_4row_and_scoped_w4a4_gpu_parity() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping qsc_nvfp4_m16_m1_4row_and_scoped_w4a4_gpu_parity: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let rows = 1536usize;
    let k = 2048usize;
    let max_m = 128usize;
    let d_xbf = DeviceBuffer::alloc(&ctx, max_m * k * 2)?;
    let d_xq8 = DeviceBuffer::alloc(&ctx, max_m * k)?;
    let d_xds = DeviceBuffer::alloc(&ctx, max_m * (k / 16) * 8)?;
    let d_out = DeviceBuffer::alloc(&ctx, max_m * rows * 4)?;

    let mut x_bf = vec![0u16; max_m * k];
    let mut x_f32 = vec![vec![0.0f32; k]; max_m];
    for m_i in 0..max_m {
        for c in 0..k {
            let v = (((m_i * 37 + c * 13) % 97) as f32 - 48.0) * 0.03125;
            let b = bf16::from_f32(v);
            x_bf[m_i * k + c] = b.to_bits();
            x_f32[m_i][c] = b.to_f32();
        }
    }
    d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
    let mut qa = cuda::params::QscQuantXArgs {
        x_bf16: d_xbf.ptr(),
        x_q8: d_xq8.ptr(),
        x_ds: d_xds.ptr(),
        rows: max_m as i32,
        cols: k as i32,
    };
    unsafe {
        kernels.launch(
            "qsc_quant_x_q8_1_16",
            &LaunchConfig::new([max_m as u32, 1, 1], [128, 1, 1], &stream),
            &mut qa,
        )?;
    }

    for &(canon, scale_opt) in &[
        (Canonical::Nvfp4, Some(7.5204e-5f32)),
        (Canonical::Q4K, None),
        (Canonical::Q8, None),
        (Canonical::Iq4Xs, None),
    ] {
        let be = canon.block_elems() as usize;
        let bpr = k / be;
        let raw = finite_quant_blocks(canon, rows * bpr, 8181 + canon as u64);
        let tmp = tempfile::tempdir()?;
        let gguf_p = tmp.path().join("m16.gguf");
        let qsc_p = tmp.path().join("m16.qsc");
        make_gguf(&gguf_p, &[("w.weight", &[k as u64, rows as u64], ggml_type_id(canon), raw)]);
        let g = gguf::Gguf::open(&gguf_p)?;
        sidecar::build(&g, &qsc_p, 4096)?;
        let sc = sidecar::Sidecar::open(&qsc_p)?;
        let lin = QscLinear::upload_full(&ctx, &sc, "w.weight", scale_opt, false)?;
        let e = sc.tensor("w.weight").unwrap();
        let sc_mul = scale_opt.unwrap_or(1.0);

        for &m in &[1usize, 6, 8, 9, 15, 16, 128] {
            for &allow_w4a4 in &[false, true] {
                if allow_w4a4 && !(canon == Canonical::Nvfp4 && m == 128) {
                    continue;
                }
                lin.launch_prequant_w4a4(
                    &kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(),
                    d_out.ptr(), m, 1, 0.0, 0, allow_w4a4, None,
                )?;
                stream.synchronize()?;
                let mut got = vec![0.0f32; m * rows];
                d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for t in 0..m {
                    let want = gemv_ref_f32(canon, sc.codes(e), sc.params(e), rows as u64, k as u64, &x_f32[t]);
                    for r in 0..rows {
                        let wv = (want[r] * sc_mul) as f64;
                        let gv = got[t * rows + r] as f64;
                        dot += gv * wv;
                        na += gv * gv;
                        nb += wv * wv;
                    }
                }
                let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-20);
                let floor = if allow_w4a4 { 0.992 } else { 0.9995 };
                assert!(
                    cos >= floor,
                    "{canon:?} m={m} w4a4={allow_w4a4}: cos={cos:.6} < {floor}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_moe_m8_o1_lpt_matches_m1_exact() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev_idx: usize = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(dev_idx)?;
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;
    use cuda::qsc_cuda::QscMoeExperts;

    // Exact Qwen4-35B-A3B MoE geometry (`E=64`, `K=2048`, `I=512`, `top_k=8`, `M=8`) across UD-IQ4_XS, UD-Q4_K_M (incl. layers 32..39 Q5K/Q6K), and UD-Q6_K!
    for &(w13_fmt, w2_fmt) in &[
        (Canonical::Iq4Xs, Canonical::Q4K),
        (Canonical::Q5K, Canonical::Q5K),
        (Canonical::Iq4Xs, Canonical::Q5K),
        (Canonical::Q5K, Canonical::Q6K),
        (Canonical::Q6K, Canonical::Q6K),
    ] {
    let ne = 64usize;
    let hidden = 2048usize;
    let inter = 512usize;
    let top_k = 8usize;
    let m = 8usize;
    let tmp = tempfile::tempdir()?;
    let gguf_path = tmp.path().join("moe_m8.gguf");
    let qsc_path = tmp.path().join("moe_m8.qsc");
    let raw_g = finite_quant_blocks(w13_fmt, ne * inter * (hidden / 256), 101);
    let raw_u = finite_quant_blocks(w13_fmt, ne * inter * (hidden / 256), 202);
    let raw_d = finite_quant_blocks(w2_fmt, ne * hidden * (inter / 256), 303);
    make_gguf(
        &gguf_path,
        &[
            ("blk.0.ffn_gate_exps.weight", &[hidden as u64, inter as u64, ne as u64], ggml_type_id(w13_fmt), raw_g),
            ("blk.0.ffn_up_exps.weight", &[hidden as u64, inter as u64, ne as u64], ggml_type_id(w13_fmt), raw_u),
            ("blk.0.ffn_down_exps.weight", &[inter as u64, hidden as u64, ne as u64], ggml_type_id(w2_fmt), raw_d),
        ],
    );
    let g = gguf::Gguf::open(&gguf_path)?;
    sidecar::build(&g, &qsc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&qsc_path)?;
    let moe = QscMoeExperts::upload_split_gate_up(
        &ctx, &sc,
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", None, None,
        "blk.0.ffn_down_exps.weight", None,
        ne, inter, hidden, 0, 1, false,
    )?;

    // Build activations (M=8) and routing where some experts get 6 tokens (>4 chunk!), some 2, some 1
    let x_f32: Vec<f32> = (0..m * hidden)
        .map(|i| (((i.wrapping_mul(1103515245).wrapping_add(54321)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0)
        .collect();
    let x_bf16: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    let mut x_q8 = vec![0i8; m * hidden];
    let mut x_ds = vec![[0.0f32; 2]; m * (hidden / 16)];
    for t in 0..m {
        for b32 in 0..(hidden / 32) {
            let base = t * hidden + b32 * 32;
            let amax = x_f32[base..base + 32].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            let (mut s0, mut s1) = (0i32, 0i32);
            for j in 0..16 { let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8; x_q8[base + j] = q; s0 += q as i32; }
            for j in 16..32 { let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8; x_q8[base + j] = q; s1 += q as i32; }
            x_ds[t * (hidden / 16) + b32 * 2] = [d, d * s0 as f32];
            x_ds[t * (hidden / 16) + b32 * 2 + 1] = [d, d * s1 as f32];
        }
    }
    let mut exp_ids = vec![0i32; m * top_k];
    let mut exp_wts = vec![0.0f32; m * top_k];
    for t in 0..m {
        // Force expert 0 (all 8 tokens), expert 1 (6 tokens), expert 2 (5 tokens), rest distinct
        let picks = [0, if t < 6 { 1 } else { 10 + t }, if t < 5 { 2 } else { 20 + t }, 3 + (t % 3), 30 + t, 38 + t, 46 + t, 54 + t];
        for r in 0..top_k {
            exp_ids[t * top_k + r] = picks[r] as i32;
            exp_wts[t * top_k + r] = 1.0 / top_k as f32;
        }
    }
    // Build CSR + LPT active list matching `q4_router_top8_softmax`
    let mut counts = vec![0i32; ne];
    for &e in &exp_ids { counts[e as usize] += 1; }
    let mut eoff = vec![0i32; ne + 2 + 128];
    let mut cur = vec![0i32; ne];
    let mut run = 0i32;
    for e in 0..ne { eoff[e] = run; cur[e] = run; run += counts[e]; }
    eoff[ne] = run;
    let mut n_act = 0usize;
    for pass in 0..4 {
        for e in 0..ne {
            let active = if pass == 0 { counts[e] >= 4 } else { counts[e] == 4 - pass };
            if active { eoff[ne + 2 + n_act] = e as i32; n_act += 1; }
        }
    }
    eoff[ne + 1] = n_act as i32;
    let mut dst2src = vec![0i32; m * top_k];
    for (pid, &e) in exp_ids.iter().enumerate() {
        let p = cur[e as usize] as usize;
        cur[e as usize] += 1;
        dst2src[p] = pid as i32;
    }

    let d_x_bf = DeviceBuffer::alloc(&ctx, x_bf16.len() * 2)?;
    let d_x_q8 = DeviceBuffer::alloc(&ctx, x_q8.len())?;
    let d_x_ds = DeviceBuffer::alloc(&ctx, x_ds.len() * 8)?;
    let d_dst = DeviceBuffer::alloc(&ctx, dst2src.len() * 4)?;
    let d_eoff = DeviceBuffer::alloc(&ctx, eoff.len() * 4)?;
    let d_wts = DeviceBuffer::alloc(&ctx, exp_wts.len() * 4)?;
    let d_mid_q8 = DeviceBuffer::alloc(&ctx, m * top_k * inter)?;
    let d_mid_ds = DeviceBuffer::alloc(&ctx, m * top_k * (inter / 16) * 8)?;
    let d_out_o1 = DeviceBuffer::alloc(&ctx, m * top_k * hidden * 4)?;
    let d_out_dp = DeviceBuffer::alloc(&ctx, m * top_k * hidden * 4)?;
    d_x_bf.write(0, bytemuck::cast_slice(&x_bf16))?;
    d_x_q8.write(0, bytemuck::cast_slice(&x_q8))?;
    d_x_ds.write(0, bytemuck::cast_slice(&x_ds))?;
    d_dst.write(0, bytemuck::cast_slice(&dst2src))?;
    d_eoff.write(0, bytemuck::cast_slice(&eoff))?;
    d_wts.write(0, bytemuck::cast_slice(&exp_wts))?;
    d_out_o1.zero()?;
    d_out_dp.zero()?;

    // Also verify `qsc_moe_w2_*_dp4a` (`qsc_accum_b32_spec`) consumes 16-elem `mid_ds` (`d_mid_q8`/`d_mid_ds` written by `1 | 0x200`) cleanly!
    moe.launch_prequant(&kernels, &stream, d_x_bf.ptr(), d_x_q8.ptr(), d_x_ds.ptr(), d_dst.ptr(), d_eoff.ptr(), d_wts.ptr(), d_mid_q8.ptr(), d_mid_ds.ptr(), d_out_o1.ptr(), m, top_k, 1 | 0x200, 0.0, 0.0)?;
    let w2_dp_name = match w2_fmt {
        Canonical::Q4K => "qsc_moe_w2_q4k_dp4a",
        Canonical::Q5K => "qsc_moe_w2_q5k_dp4a",
        Canonical::Q6K => "qsc_moe_w2_q6k_dp4a",
        _ => "qsc_moe_w2_dp4a",
    };
    let mut ma_dp = cuda::params::QscMoeArgs {
        dst2src: d_dst.ptr(),
        expert_offsets: d_eoff.ptr(),
        weights: d_wts.ptr(),
        w2_codes: moe.w2_codes.ptr(),
        w2_params: moe.w2_params.as_ref().map_or(0, DeviceBuffer::ptr),
        mid_q8: d_mid_q8.ptr(),
        mid_ds: d_mid_ds.ptr(),
        partials: d_out_dp.ptr(),
        tokens: m as i32,
        hidden: hidden as i32,
        inter: inter as i32,
        top_k: top_k as i32,
        n_experts: ne as i32,
        w2_fmt: moe.w2_fmt,
        ..Default::default()
    };
    unsafe {
        kernels.launch(w2_dp_name, &LaunchConfig::new([(m * top_k) as u32, (hidden as u32).div_ceil(16), 1], [256, 1, 1], &stream), &mut ma_dp)?;
    }
    stream.synchronize()?;

    let mut o1 = vec![0.0f32; m * top_k * hidden];
    let mut dp = vec![0.0f32; m * top_k * hidden];
    d_out_o1.read(0, bytemuck::cast_slice_mut(&mut o1))?;
    d_out_dp.read(0, bytemuck::cast_slice_mut(&mut dp))?;

    // Compare against M=1 `1 | 0x100` for every single token!
    let mut max_o1_vs_m1 = 0.0f32;
    let mut max_dp_vs_m1 = 0.0f32;
    let mut rms_acc = 0.0f64;
    let d_eoff_m1 = DeviceBuffer::alloc(&ctx, (ne + 1 + top_k) * 4)?;
    let d_out_m1 = DeviceBuffer::alloc(&ctx, top_k * hidden * 4)?;
    for t in 0..m {
        let mut eo1 = vec![0i32; ne + 1 + top_k];
        for r in 0..top_k { eo1[ne + 1 + r] = exp_ids[t * top_k + r]; }
        d_eoff_m1.write(0, bytemuck::cast_slice(&eo1))?;
        d_out_m1.zero()?;
        moe.launch_prequant(
            &kernels, &stream,
            d_x_bf.ptr() + (t * hidden * 2) as u64,
            d_x_q8.ptr() + (t * hidden) as u64,
            d_x_ds.ptr() + (t * (hidden / 16) * 8) as u64,
            d_dst.ptr(),
            d_eoff_m1.ptr(),
            d_wts.ptr() + (t * top_k * 4) as u64,
            d_mid_q8.ptr(), d_mid_ds.ptr(), d_out_m1.ptr(),
            1, top_k, 1 | 0x100, 0.0, 0.0,
        )?;
        stream.synchronize()?;
        let mut m1 = vec![0.0f32; top_k * hidden];
        d_out_m1.read(0, bytemuck::cast_slice_mut(&mut m1))?;
        for r in 0..top_k {
            for c in 0..hidden {
                let refv = m1[r * hidden + c];
                let vo1 = o1[(t * top_k + r) * hidden + c];
                let vdp = dp[(t * top_k + r) * hidden + c];
                max_o1_vs_m1 = max_o1_vs_m1.max((vo1 - refv).abs());
                max_dp_vs_m1 = max_dp_vs_m1.max((vdp - refv).abs());
                rms_acc += (refv as f64).powi(2);
            }
        }
    }
    let rms = (rms_acc / (m * top_k * hidden) as f64).sqrt() as f32;
    eprintln!("MoE M=8 ({w13_fmt:?}/{w2_fmt:?}) vs M=1: rms={rms:.5} | max_o1_vs_m1={max_o1_vs_m1:.6} (rel={:.6}) | max_dp_vs_m1={max_dp_vs_m1:.6} (rel={:.6})", max_o1_vs_m1 / rms.max(1e-6), max_dp_vs_m1 / rms.max(1e-6));
    assert_eq!(max_o1_vs_m1, 0.0, "o1_lpt ({w13_fmt:?}/{w2_fmt:?}) M=8 vs M=1 must share identical reduction tree (rms={rms})");
    assert!(max_dp_vs_m1 / rms.max(1e-6) < 1e-4, "dp4a ({w13_fmt:?}/{w2_fmt:?}) M=8 vs M=1 16-elem mid_ds scale bug: {max_dp_vs_m1} (rms={rms})");
    }
    Ok(())
}

#[test]
fn qsc_smallm_tc_all_formats_embedded() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for stem in [
            "iq1s", "iq1m", "iq2xxs", "iq2xs", "iq2s", "iq3xxs", "iq3s",
            "q2k", "q3k", "q6k", "q4_0", "q5_1",
        ] {
            for suf in ["m8_tc", "m16_tc"] {
                let k = format!("qsc_gemm_imma32_{stem}_{suf}");
                assert!(names.contains(&k), "{arch} missing {k}");
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_smallm_tc_all_formats_parity() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev_idx: usize = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(dev_idx)?;
    if !dev.sm()?.has_imma_s8() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;

    let fmts = [
        Canonical::Iq1S,
        Canonical::Iq1M,
        Canonical::Iq2Xxs,
        Canonical::Iq2Xs,
        Canonical::Iq2S,
        Canonical::Iq3Xxs,
        Canonical::Iq3S,
        Canonical::Q2K,
        Canonical::Q3K,
        Canonical::Q6K,
        Canonical::Q4_0,
        Canonical::Q5_1,
    ];
    let cases = [(6usize, 1040usize, 512usize), (8, 1040, 512), (9, 528, 512), (16, 1040, 512)];
    let scale = 0.75f32;
    let tmp = tempfile::tempdir()?;
    for (fi, &fmt) in fmts.iter().enumerate() {
        for &(m, n, k) in &cases {
            let gguf_path = tmp.path().join(format!("smtc_{fi}_{m}_{n}_{k}.gguf"));
            let qsc_path = tmp.path().join(format!("smtc_{fi}_{m}_{n}_{k}.qsc"));
            let nb = (n * k) / fmt.ggml().block_elems() as usize;
            let raw = finite_quant_blocks(fmt, nb, (fi as u64 + 3) * 131 + (m * 17 + n) as u64);
            make_gguf(&gguf_path, &[("w.weight", &[k as u64, n as u64], ggml_type_id(fmt), raw)]);
            let g = gguf::Gguf::open(&gguf_path)?;
            sidecar::build(&g, &qsc_path, 4096)?;
            let sc = sidecar::Sidecar::open(&qsc_path)?;
            let entry = sc.tensor("w.weight").unwrap();
            let lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(scale), false)?;

            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i.wrapping_mul(1103515245).wrapping_add(54321 + fi)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0)
                .collect();
            let x_bf16: Vec<u16> = x_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
            let mut x_q8 = vec![0i8; m * k];
            let mut x_ds = vec![[0.0f32; 2]; m * (k / 16)];
            let mut x_deq = vec![0.0f32; m * k];
            for t in 0..m {
                for b32 in 0..(k / 32) {
                    let base = t * k + b32 * 32;
                    let amax = x_f32[base..base + 32].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let d = amax * (1.0 / 127.0);
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let mut s0 = 0i32;
                    let mut s1 = 0i32;
                    for j in 0..16 {
                        let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        x_q8[base + j] = q;
                        x_deq[base + j] = q as f32 * d;
                        s0 += q as i32;
                    }
                    for j in 16..32 {
                        let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        x_q8[base + j] = q;
                        x_deq[base + j] = q as f32 * d;
                        s1 += q as i32;
                    }
                    x_ds[t * (k / 16) + b32 * 2] = [d, d * s0 as f32];
                    x_ds[t * (k / 16) + b32 * 2 + 1] = [d, d * s1 as f32];
                }
            }
            let d_x_bf = DeviceBuffer::alloc(&ctx, x_bf16.len() * 2)?;
            let d_x_q8 = DeviceBuffer::alloc(&ctx, x_q8.len())?;
            let d_x_ds = DeviceBuffer::alloc(&ctx, x_ds.len() * 8)?;
            let d_out = DeviceBuffer::alloc(&ctx, m * n * 4)?;
            d_x_bf.write(0, bytemuck::cast_slice(&x_bf16))?;
            d_x_q8.write(0, bytemuck::cast_slice(&x_q8))?;
            d_x_ds.write(0, bytemuck::cast_slice(&x_ds))?;
            lin.launch_prequant(&kernels, &stream, d_x_bf.ptr(), d_x_q8.ptr(), d_x_ds.ptr(), d_out.ptr(), m, 1, 0.0, 0)?;
            stream.synchronize()?;
            let mut got = vec![0.0f32; m * n];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;

            let mut max_err = 0.0f32;
            let mut ref_rms = 0.0f64;
            for t in 0..m {
                let want = gemv_ref_f32(entry.canonical, sc.codes(entry), sc.params(entry), n as u64, k as u64, &x_deq[t * k..(t + 1) * k]);
                for r in 0..n {
                    let want_r = want[r] * scale;
                    let diff = (got[t * n + r] - want_r).abs();
                    max_err = max_err.max(diff);
                    ref_rms += (want_r as f64).powi(2);
                }
            }
            let rms = (ref_rms / (m * n) as f64).sqrt() as f32;
            let rel = max_err / rms.max(1e-3);
            assert!(
                rel < 1.5e-4,
                "smallm_tc parity FAIL fmt={fmt:?} m={m} n={n} k={k}: max_err={max_err:.6} rms={rms:.4} rel={rel:.6}"
            );
        }
    }
    Ok(())
}

#[test]
fn qsc_64x128_short_prefill_embedded() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for stem in [
            "iq4xs", "q4k", "q5k", "q6k", "q8", "iq3s", "iq3xxs", "iq4nl",
            "q5_0", "q4_0", "q5_1", "iq2xxs", "iq2s", "iq2xs", "iq1s", "iq1m",
            "q3k", "q2k", "nvfp4",
        ] {
            let k64 = format!("qsc_gemm_imma32_{stem}_64x128");
            assert!(names.contains(&k64), "{arch} missing {k64}");
        }
        for stem in ["q4_0", "q5_1"] {
            let k128 = format!("qsc_gemm_imma32_{stem}_128x128");
            assert!(names.contains(&k128), "{arch} missing {k128}");
        }
    }
    Ok(())
}

#[test]
fn qsc_64x128_short_prefill_parity() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev_idx: usize = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(dev_idx)?;
    if !dev.sm()?.has_imma_s8() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;

    let fmts = [
        Canonical::Iq4Xs, Canonical::Q4K, Canonical::Q5K, Canonical::Q6K, Canonical::Q8,
        Canonical::Iq3S, Canonical::Iq3Xxs, Canonical::Iq4Nl, Canonical::Q5_0, Canonical::Q4_0,
        Canonical::Q5_1, Canonical::Iq2Xxs, Canonical::Iq2S, Canonical::Iq2Xs, Canonical::Iq1S,
        Canonical::Iq1M, Canonical::Q3K, Canonical::Q2K, Canonical::Nvfp4,
    ];
    let d_splitk = DeviceBuffer::alloc(&ctx, 8 << 20)?;
    let tmp = tempfile::tempdir()?;
    for (fi, &fmt) in fmts.iter().enumerate() {
        for &(m, n, k) in &[(19usize, 272usize, 512usize), (48, 528, 512), (64, 384, 512), (96, 272, 512)] {
            let gguf_path = tmp.path().join(format!("pf64_{fi}_{m}_{n}_{k}.gguf"));
            let qsc_path = tmp.path().join(format!("pf64_{fi}_{m}_{n}_{k}.qsc"));
            let nb = (n * k) / fmt.ggml().block_elems() as usize;
            let raw = finite_quant_blocks(fmt, nb, (fi as u64 + 7) * 157 + (m * 23 + n) as u64);
            make_gguf(&gguf_path, &[("w.weight", &[k as u64, n as u64], ggml_type_id(fmt), raw)]);
            let g = gguf::Gguf::open(&gguf_path)?;
            sidecar::build(&g, &qsc_path, 4096)?;
            let sc = sidecar::Sidecar::open(&qsc_path)?;
            let entry = sc.tensor("w.weight").unwrap();
            let lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(0.85), false)?;

            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i.wrapping_mul(1103515245).wrapping_add(9876 + fi)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0)
                .collect();
            let mut x_q8 = vec![0i8; m * k];
            let mut x_ds = vec![[0.0f32; 2]; m * (k / 16)];
            let mut x_deq = vec![0.0f32; m * k];
            for t in 0..m {
                for b32 in 0..(k / 32) {
                    let base = t * k + b32 * 32;
                    let amax = x_f32[base..base + 32].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let d = amax * (1.0 / 127.0);
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let (mut s0, mut s1) = (0i32, 0i32);
                    for j in 0..32 {
                        let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        x_q8[base + j] = q;
                        x_deq[base + j] = q as f32 * d;
                        if j < 16 { s0 += q as i32; } else { s1 += q as i32; }
                    }
                    x_ds[t * (k / 16) + b32 * 2] = [d, d * s0 as f32];
                    x_ds[t * (k / 16) + b32 * 2 + 1] = [d, d * s1 as f32];
                }
            }
            let d_x_q8 = DeviceBuffer::alloc(&ctx, x_q8.len())?;
            let d_x_ds = DeviceBuffer::alloc(&ctx, x_ds.len() * 8)?;
            let d_out = DeviceBuffer::alloc(&ctx, m * n * 4)?;
            d_x_q8.write(0, bytemuck::cast_slice(&x_q8))?;
            d_x_ds.write(0, bytemuck::cast_slice(&x_ds))?;
            lin.launch_prequant_w4a4(&kernels, &stream, 0, d_x_q8.ptr(), d_x_ds.ptr(), d_out.ptr(), m, 1, 0.0, 0, false, Some((d_splitk.ptr(), d_splitk.len())))?;
            stream.synchronize()?;
            let mut got = vec![0.0f32; m * n];
            d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;

            let (mut max_err, mut ref_rms) = (0.0f32, 0.0f64);
            for t in 0..m {
                let want = gemv_ref_f32(entry.canonical, sc.codes(entry), sc.params(entry), n as u64, k as u64, &x_deq[t * k..(t + 1) * k]);
                for r in 0..n {
                    let want_r = want[r] * 0.85;
                    max_err = max_err.max((got[t * n + r] - want_r).abs());
                    ref_rms += (want_r as f64).powi(2);
                }
            }
            let rms = (ref_rms / (m * n) as f64).sqrt() as f32;
            let rel = max_err / rms.max(1e-3);
            assert!(rel < 2e-4, "64x128 parity FAIL fmt={fmt:?} m={m} n={n} k={k}: rel={rel:.6} max_err={max_err:.6}");
        }
    }
    Ok(())
}

#[test]
fn nvfp4_m1_vs_m2_to_m8_bit_exact_dense_and_moe() -> Result<()> {
    use cuda::params::{AsrOpArgs, FlintMoeArgs, QscMoeArgs};
    use cuda::qsc_cuda::QscMoeExperts;

    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let tmp = tempfile::tempdir()?;

    // 1. Dense NVFP4 across 4-row (1536x2048), 2-row (640x2048), and narrow-K (1024x512) with distinct 16-elem Q8_1_16 scales!
    for &(n, k) in &[(1536usize, 2048usize), (640, 2048), (1024, 512)] {
        let raw_w = finite_quant_blocks(Canonical::Nvfp4, n * (k / 64), (n ^ k) as u64 + 77);
        let gp = tmp.path().join(format!("nvfp4_dense_{n}x{k}.gguf"));
        let sp = tmp.path().join(format!("nvfp4_dense_{n}x{k}.qsc"));
        make_gguf(&gp, &[("w.weight", &[k as u64, n as u64], ggml_type_id(Canonical::Nvfp4), raw_w)]);
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(0.37), false)?;

        let max_m = 8usize;
        let mut x_q8 = vec![0i8; max_m * k];
        let mut x_ds = vec![[0.0f32; 2]; max_m * (k / 16)];
        for t in 0..max_m {
            for s16 in 0..(k / 16) {
                // Intentionally distinct 16-elem scales `ds0.x != ds1.x`!
                let d = 0.0125f32 * (1.0 + ((t * 17 + s16 * 5) % 13) as f32 * 0.19);
                let mut qsum = 0i32;
                for j in 0..16 {
                    let q = (((t * 131 + s16 * 29 + j * 7) % 251) as i32 - 125) as i8;
                    x_q8[t * k + s16 * 16 + j] = q;
                    qsum += q as i32;
                }
                x_ds[t * (k / 16) + s16] = [d, d * qsum as f32];
            }
        }
        let d_xq = DeviceBuffer::alloc(&ctx, x_q8.len())?;
        let d_xds = DeviceBuffer::alloc(&ctx, x_ds.len() * 8)?;
        d_xq.write(0, bytemuck::cast_slice(&x_q8))?;
        d_xds.write(0, bytemuck::cast_slice(&x_ds))?;

        let d_ref = DeviceBuffer::alloc(&ctx, max_m * n * 4)?;
        for t in 0..max_m {
            lin.launch_prequant(
                &kernels,
                &stream,
                0,
                d_xq.ptr() + (t * k) as u64,
                d_xds.ptr() + (t * (k / 16) * 8) as u64,
                d_ref.ptr() + (t * n * 4) as u64,
                1,
                1,
                0.0,
                0,
            )?;
        }
        stream.synchronize()?;
        let mut ref_out = vec![0.0f32; max_m * n];
        d_ref.read(0, bytemuck::cast_slice_mut(&mut ref_out))?;

        let d_got = DeviceBuffer::alloc(&ctx, max_m * n * 4)?;
        for &m in &[2usize, 3, 4, 5, 8] {
            d_got.zero()?;
            lin.launch_prequant(&kernels, &stream, 0, d_xq.ptr(), d_xds.ptr(), d_got.ptr(), m, 1, 0.0, 0)?;
            stream.synchronize()?;
            let mut got = vec![0.0f32; m * n];
            d_got.read(0, bytemuck::cast_slice_mut(&mut got))?;
            let max_diff = got
                .iter()
                .zip(&ref_out[..m * n])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                max_diff, 0.0,
                "dense NVFP4 M=1 vs M={m} ({n}x{k}) drift: max_diff={max_diff:e}"
            );
        }
    }

    // 2. Routed SwiGLU MoE (`fl_router_topk` + `QscMoeExperts::launch_prequant` O(1) LPT `M=1` vs `M=2,4,8`)
    let (n_exp, top_k, inter, hidden) = (32usize, 6usize, 256usize, 512usize);
    let g_b = finite_quant_blocks(Canonical::Nvfp4, n_exp * inter * hidden / 64, 501);
    let u_b = finite_quant_blocks(Canonical::Nvfp4, n_exp * inter * hidden / 64, 502);
    let d_b = finite_quant_blocks(Canonical::Nvfp4, n_exp * hidden * inter / 64, 503);
    let gp = tmp.path().join("nvfp4_flint_moe.gguf");
    let sp = tmp.path().join("nvfp4_flint_moe.qsc");
    make_gguf(
        &gp,
        &[
            ("g.weight", &[hidden as u64, inter as u64, n_exp as u64], ggml_type_id(Canonical::Nvfp4), g_b),
            ("u.weight", &[hidden as u64, inter as u64, n_exp as u64], ggml_type_id(Canonical::Nvfp4), u_b),
            ("d.weight", &[inter as u64, hidden as u64, n_exp as u64], ggml_type_id(Canonical::Nvfp4), d_b),
        ],
    );
    let g = gguf::Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = sidecar::Sidecar::open(&sp)?;
    let g_sc: Vec<f32> = (0..n_exp).map(|e| 0.4 + e as f32 * 0.01).collect();
    let u_sc: Vec<f32> = (0..n_exp).map(|e| 0.5 + e as f32 * 0.01).collect();
    let d_sc: Vec<f32> = (0..n_exp).map(|e| 0.3 + e as f32 * 0.01).collect();
    let exps = QscMoeExperts::upload_split_gate_up(
        &ctx, &sc, "g.weight", "u.weight", Some(&g_sc), Some(&u_sc), "d.weight", Some(&d_sc), n_exp, inter, hidden, 0, 1, false,
    )?;

    let max_m = 8usize;
    let mut x_q8 = vec![0i8; max_m * hidden];
    let mut x_ds = vec![[0.0f32; 2]; max_m * (hidden / 16)];
    let mut rtr = vec![0.0f32; max_m * n_exp];
    for t in 0..max_m {
        for e in 0..n_exp {
            rtr[t * n_exp + e] = (((t * 19 + e * 7) % 31) as f32 - 15.0) * 0.21 + (e as f32) * 1e-3;
        }
        for s16 in 0..(hidden / 16) {
            let d = 0.02f32 * (1.0 + ((t * 11 + s16 * 3) % 9) as f32 * 0.15);
            let mut qs = 0i32;
            for j in 0..16 {
                let q = (((t * 97 + s16 * 13 + j * 5) % 241) as i32 - 120) as i8;
                x_q8[t * hidden + s16 * 16 + j] = q;
                qs += q as i32;
            }
            x_ds[t * (hidden / 16) + s16] = [d, d * qs as f32];
        }
    }
    let d_xq = DeviceBuffer::alloc(&ctx, x_q8.len())?;
    let d_xds = DeviceBuffer::alloc(&ctx, x_ds.len() * 8)?;
    let d_rtr = DeviceBuffer::alloc(&ctx, rtr.len() * 4)?;
    d_xq.write(0, bytemuck::cast_slice(&x_q8))?;
    d_xds.write(0, bytemuck::cast_slice(&x_ds))?;
    d_rtr.write(0, bytemuck::cast_slice(&rtr))?;

    let d_ids = DeviceBuffer::alloc(&ctx, max_m * top_k * 4)?;
    let d_wts = DeviceBuffer::alloc(&ctx, max_m * top_k * 4)?;
    let d_off = DeviceBuffer::alloc(&ctx, (n_exp + 2 + 128) * 4)?;
    let d_d2s = DeviceBuffer::alloc(&ctx, max_m * top_k * 4)?;
    let d_mid_q8 = DeviceBuffer::alloc(&ctx, max_m * top_k * inter)?;
    let d_mid_ds = DeviceBuffer::alloc(&ctx, max_m * top_k * (inter / 16) * 8)?;
    let d_mid_q8_ref = DeviceBuffer::alloc(&ctx, max_m * top_k * inter)?;
    let d_mid_ds_ref = DeviceBuffer::alloc(&ctx, max_m * top_k * (inter / 16) * 8)?;
    let d_part_ref = DeviceBuffer::alloc(&ctx, max_m * top_k * hidden * 4)?;
    let mut ref_ids = vec![0i32; max_m * top_k];
    for t in 0..max_m {
        d_off.zero()?;
        stream.synchronize()?;
        let mut fma = FlintMoeArgs {
            router_logits: d_rtr.ptr() + (t * n_exp * 4) as u64,
            out_ids: d_ids.ptr(),
            out_weights: d_wts.ptr(),
            expert_offsets: d_off.ptr(),
            dst2src: d_d2s.ptr(),
            m: 1,
            n_experts: n_exp as i32,
            top_k: top_k as i32,
            gating_and_flags: 2 | 0x100,
            route_scale: 1.0,
            ..Default::default()
        };
        unsafe {
            kernels.launch("fl_router_topk", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut fma)?;
        }
        exps.launch_prequant(
            &kernels,
            &stream,
            0,
            d_xq.ptr() + (t * hidden) as u64,
            d_xds.ptr() + (t * (hidden / 16) * 8) as u64,
            d_d2s.ptr(),
            d_off.ptr(),
            d_wts.ptr(),
            d_mid_q8_ref.ptr() + (t * top_k * inter) as u64,
            d_mid_ds_ref.ptr() + (t * top_k * (inter / 16) * 8) as u64,
            d_part_ref.ptr() + (t * top_k * hidden * 4) as u64,
            1,
            top_k,
            1 | 0x100,
            0.0,
            0.0,
        )?;
        stream.synchronize()?;
        d_ids.read(0, bytemuck::cast_slice_mut(&mut ref_ids[t * top_k..(t + 1) * top_k]))?;
    }
    let mut ref_mid = vec![0i8; max_m * top_k * inter];
    d_mid_q8_ref.read(0, bytemuck::cast_slice_mut(&mut ref_mid))?;
    let mut ref_moe = vec![0.0f32; max_m * top_k * hidden];
    d_part_ref.read(0, bytemuck::cast_slice_mut(&mut ref_moe))?;

    let d_part_got = DeviceBuffer::alloc(&ctx, max_m * top_k * hidden * 4)?;
    for &m in &[2usize, 4, 8] {
        d_off.zero()?;
        d_mid_q8.zero()?;
        d_part_got.zero()?;
        stream.synchronize()?;
        let mut fma = FlintMoeArgs {
            router_logits: d_rtr.ptr(),
            out_ids: d_ids.ptr(),
            out_weights: d_wts.ptr(),
            expert_offsets: d_off.ptr(),
            dst2src: d_d2s.ptr(),
            m: m as i32,
            n_experts: n_exp as i32,
            top_k: top_k as i32,
            gating_and_flags: 2 | 0x100,
            route_scale: 1.0,
            ..Default::default()
        };
        unsafe {
            kernels.launch("fl_router_topk", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut fma)?;
        }
        exps.launch_prequant(
            &kernels,
            &stream,
            0,
            d_xq.ptr(),
            d_xds.ptr(),
            d_d2s.ptr(),
            d_off.ptr(),
            d_wts.ptr(),
            d_mid_q8.ptr(),
            d_mid_ds.ptr(),
            d_part_got.ptr(),
            m,
            top_k,
            1 | 0x200,
            0.0,
            0.0,
        )?;
        stream.synchronize()?;
        let mut got_ids = vec![0i32; m * top_k];
        d_ids.read(0, bytemuck::cast_slice_mut(&mut got_ids))?;
        assert_eq!(&got_ids[..], &ref_ids[..m * top_k], "router topk ids mismatch at m={m}");
        let mut got_mid = vec![0i8; m * top_k * inter];
        d_mid_q8.read(0, bytemuck::cast_slice_mut(&mut got_mid))?;
        if got_mid[..] != ref_mid[..m * top_k * inter] {
            let bi = got_mid.iter().zip(&ref_mid[..m * top_k * inter]).position(|(a, b)| a != b).unwrap();
            let mut h_off = vec![0i32; n_exp + 2 + 16];
            d_off.read(0, bytemuck::cast_slice_mut(&mut h_off))?;
            panic!(
                "w13 mid_q8 mismatch at m={m} bi={bi} (pid={}, col={}, exp={}): ref={} got={} eoff={:?}",
                bi / inter, bi % inter, got_ids[bi / inter], ref_mid[bi], got_mid[bi], h_off
            );
        }
        let mut got_moe = vec![0.0f32; m * top_k * hidden];
        d_part_got.read(0, bytemuck::cast_slice_mut(&mut got_moe))?;
        let rms = (ref_moe[..m * top_k * hidden].iter().map(|&v| (v as f64).powi(2)).sum::<f64>()
            / (m * top_k * hidden) as f64)
            .sqrt() as f32;
        let (bad_i, max_diff) = got_moe
            .iter()
            .zip(&ref_moe[..m * top_k * hidden])
            .enumerate()
            .map(|(i, (a, b))| (i, (a - b).abs()))
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap();
        assert_eq!(
            max_diff, 0.0,
            "Flint routed NVFP4 MoE M=1 vs M={m} drift at idx={bad_i}: ref={} got={} max_diff={max_diff:e} rms={rms:e}",
            ref_moe[bad_i], got_moe[bad_i]
        );
    }

    // 3. Nemotron-H ungated ReLU^2 NVFP4 MoE (`nh_moe_up_relu2_nvfp4_m1` vs `nt_moe_up_relu2_nvfp4_batch`)
    let up_e = sc.tensor("g.weight").unwrap();
    let d_up_c = DeviceBuffer::alloc(&ctx, sc.codes(up_e).len())?;
    let d_up_p = DeviceBuffer::alloc(&ctx, sc.params(up_e).len())?;
    let d_up_sc = DeviceBuffer::alloc(&ctx, g_sc.len() * 4)?;
    d_up_c.write(0, sc.codes(up_e))?;
    d_up_p.write(0, sc.params(up_e))?;
    d_up_sc.write(0, bytemuck::cast_slice(&g_sc))?;

    let top_ids_m2: Vec<i32> = (0..(2 * top_k)).map(|i| ((i * 5 + 3) % n_exp) as i32).collect();
    let d_top_ids = DeviceBuffer::alloc(&ctx, top_ids_m2.len() * 4)?;
    d_top_ids.write(0, bytemuck::cast_slice(&top_ids_m2))?;

    let d_nh_mid_ref = DeviceBuffer::alloc(&ctx, 2 * top_k * inter)?;
    let d_nh_ds_ref = DeviceBuffer::alloc(&ctx, 2 * top_k * (inter / 16) * 8)?;
    for t in 0..2usize {
        let mut h_off = vec![0i32; n_exp + 1 + top_k];
        for r in 0..top_k {
            h_off[n_exp + 1 + r] = top_ids_m2[t * top_k + r];
        }
        d_off.write(0, bytemuck::cast_slice(&h_off))?;
        let mut ma = QscMoeArgs {
            x_q8: d_xq.ptr() + (t * hidden) as u64,
            x_ds: d_xds.ptr() + (t * (hidden / 16) * 8) as u64,
            expert_offsets: d_off.ptr(),
            w13_codes: d_up_c.ptr(),
            w13_params: d_up_p.ptr(),
            w13_exp_scale: d_up_sc.ptr(),
            mid_q8: d_nh_mid_ref.ptr() + (t * top_k * inter) as u64,
            mid_ds: d_nh_ds_ref.ptr() + (t * top_k * (inter / 16) * 8) as u64,
            tokens: 1,
            hidden: hidden as i32,
            inter: inter as i32,
            top_k: top_k as i32,
            n_experts: n_exp as i32,
            w13_fmt: 3, // QSC_FMT_NVFP4
            ..Default::default()
        };
        unsafe {
            kernels.launch(
                "nh_moe_up_relu2_nvfp4_m1",
                &LaunchConfig::new([top_k as u32, (inter / 32) as u32, 1], [256, 1, 1], &stream),
                &mut ma,
            )?;
        }
        stream.synchronize()?;
    }

    d_off.zero()?;
    stream.synchronize()?;
    let mut csr = AsrOpArgs {
        b0: d_top_ids.ptr(),
        b1: d_off.ptr(),
        b2: d_d2s.ptr(),
        a0: (2 * top_k) as u32,
        a1: n_exp as u32,
        a2: 1u32,
        ..Default::default()
    };
    let d_nh_mid_got = DeviceBuffer::alloc(&ctx, 2 * top_k * inter)?;
    let d_nh_ds_got = DeviceBuffer::alloc(&ctx, 2 * top_k * (inter / 16) * 8)?;
    let mut ma_b = QscMoeArgs {
        x_q8: d_xq.ptr(),
        x_ds: d_xds.ptr(),
        dst2src: d_d2s.ptr(),
        expert_offsets: d_off.ptr(),
        w13_codes: d_up_c.ptr(),
        w13_params: d_up_p.ptr(),
        w13_exp_scale: d_up_sc.ptr(),
        mid_q8: d_nh_mid_got.ptr(),
        mid_ds: d_nh_ds_got.ptr(),
        tokens: 2,
        hidden: hidden as i32,
        inter: inter as i32,
        top_k: top_k as i32,
        n_experts: n_exp as i32,
        w13_fmt: 3,
        ..Default::default()
    };
    unsafe {
        kernels.launch("nt_moe_sort_csr", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut csr)?;
        kernels.launch(
            "nt_moe_up_relu2_nvfp4_batch",
            &LaunchConfig::new([(inter / 32) as u32, 32, 1], [256, 1, 1], &stream),
            &mut ma_b,
        )?;
    }
    stream.synchronize()?;

    let mut q_ref = vec![0i8; 2 * top_k * inter];
    let mut q_got = vec![0i8; 2 * top_k * inter];
    let mut ds_ref = vec![0.0f32; 2 * top_k * (inter / 16) * 2];
    let mut ds_got = vec![0.0f32; 2 * top_k * (inter / 16) * 2];
    d_nh_mid_ref.read(0, bytemuck::cast_slice_mut(&mut q_ref))?;
    d_nh_mid_got.read(0, bytemuck::cast_slice_mut(&mut q_got))?;
    d_nh_ds_ref.read(0, bytemuck::cast_slice_mut(&mut ds_ref))?;
    d_nh_ds_got.read(0, bytemuck::cast_slice_mut(&mut ds_got))?;
    assert_eq!(q_ref, q_got, "Nemotron-H NVFP4 MoE ReLU^2 mid_q8 M=1 vs M=2 mismatch");
    assert_eq!(ds_ref, ds_got, "Nemotron-H NVFP4 MoE ReLU^2 mid_ds M=1 vs M=2 mismatch");

    // 4. Scalar F32 router `[256, 2048]` M=1 vs M=2..8 bit-exact parity (`qsc_gemv_f32_1r_m4` across M=1..8!)
    let (rn, rk) = (256usize, 2048usize);
    let r_w: Vec<f32> = (0..rn * rk).map(|i| (((i * 37 + 11) % 997) as f32 - 498.0) * 1e-3).collect();
    let gp = tmp.path().join("f32_router_256x2048.gguf");
    let sp = tmp.path().join("f32_router_256x2048.qsc");
    make_gguf(&gp, &[("w.weight", &[rk as u64, rn as u64], 0u32, bytemuck::cast_slice(&r_w).to_vec())]);
    let g_r = gguf::Gguf::open(&gp)?;
    sidecar::build(&g_r, &sp, 4096)?;
    let sc_r = sidecar::Sidecar::open(&sp)?;
    let lin_r = QscLinear::upload_full(&ctx, &sc_r, "w.weight", None, false)?;
    let x_bf: Vec<u16> = (0..8 * rk).map(|i| bf16::from_f32((((i * 23 + 7) % 509) as f32 - 254.0) * 0.01).to_bits()).collect();
    let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
    d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
    let d_rref = DeviceBuffer::alloc(&ctx, 8 * rn * 4)?;
    let d_rgot = DeviceBuffer::alloc(&ctx, 8 * rn * 4)?;
    for t in 0..8usize {
        lin_r.launch_prequant(&kernels, &stream, d_xbf.ptr() + (t * rk * 2) as u64, 0, 0, d_rref.ptr() + (t * rn * 4) as u64, 1, 1, 0.0, 0)?;
    }
    stream.synchronize()?;
    let mut r_ref = vec![0.0f32; 8 * rn];
    d_rref.read(0, bytemuck::cast_slice_mut(&mut r_ref))?;
    for &m in &[2usize, 4, 5, 8] {
        d_rgot.zero()?;
        stream.synchronize()?;
        lin_r.launch_prequant(&kernels, &stream, d_xbf.ptr(), 0, 0, d_rgot.ptr(), m, 1, 0.0, 0)?;
        stream.synchronize()?;
        let mut r_got = vec![0.0f32; m * rn];
        d_rgot.read(0, bytemuck::cast_slice_mut(&mut r_got))?;
        assert_eq!(&r_got[..], &r_ref[..m * rn], "F32 router [256, 2048] M=1 vs M={m} drift");
    }
    Ok(())
}

#[test]
fn qwen4_vocab_shape_q8p_screen_matches_unscreened_argmax() -> Result<()> {
    // Pin the helper contracts from `cuda::qwen4` even without a GPU.
    assert!(!cuda::qwen4::dflash_needs_unpacked_lm_head(false, false));
    assert!(cuda::qwen4::dflash_needs_unpacked_lm_head(true, false));
    assert!(cuda::qwen4::dflash_needs_unpacked_lm_head(false, true));
    assert!(cuda::qwen4::should_retain_q6kp_with_dflash(false, 2usize << 30));
    assert!(!cuda::qwen4::should_retain_q6kp_with_dflash(false, 512usize << 20));
    assert!(!cuda::qwen4::should_retain_q6kp_with_dflash(true, 16usize << 30));
    if !has_cuda_gpu() {
        return Ok(());
    }

    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let (rows, cols) = (16_384usize, 2_048usize);
    let raw_q8 = finite_quant_blocks(Canonical::Q8, rows * (cols / 32), 0x51A8_4020);
    let raw_q6k = finite_quant_blocks(Canonical::Q6K, rows * (cols / 256), 0x66AA_1234);
    let tmp = tempfile::tempdir()?;
    let gp = tmp.path().join("q4_q8p_head.gguf");
    let sp = tmp.path().join("q4_q8p_head.qsc");
    make_gguf(
        &gp,
        &[
            ("out_q8.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Q8), raw_q8),
            ("out_q6k.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Q6K), raw_q6k),
        ],
    );
    let g = gguf::Gguf::open(&gp)?;
    sidecar::build(&g, &sp, 4096)?;
    let sc = sidecar::Sidecar::open(&sp)?;
    let mut w_q8 = QscLinear::upload_full(&ctx, &sc, "out_q8.weight", None, false)?;
    let mut w_q6k = QscLinear::upload_full(&ctx, &sc, "out_q6k.weight", None, false)?;

    let n_vecs = 16usize;
    let x_bf: Vec<u16> = (0..n_vecs * cols)
        .map(|i| bf16::from_f32((((i * 131 + 17) % 1021) as f32 - 510.0) * 0.0075).to_bits())
        .collect();
    let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
    d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
    let d_xq8 = DeviceBuffer::alloc(&ctx, n_vecs * cols)?;
    let d_xds = DeviceBuffer::alloc(&ctx, n_vecs * (cols / 16) * 8)?;
    let d_logits = DeviceBuffer::alloc(&ctx, n_vecs * rows * 4)?;
    let d_xabs = DeviceBuffer::alloc(&ctx, n_vecs * (cols / 16) * 4)?;
    let d_meta = DeviceBuffer::alloc(&ctx, n_vecs * 32)?;
    let d_out_idx = DeviceBuffer::alloc(&ctx, n_vecs * 4)?;
    let mut qa = cuda::params::QscQuantXArgs {
        x_bf16: d_xbf.ptr(),
        x_q8: d_xq8.ptr(),
        x_ds: d_xds.ptr(),
        rows: n_vecs as i32,
        cols: cols as i32,
    };
    unsafe {
        kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([n_vecs as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
    }

    let collect_ref_argmax = |w: &QscLinear| -> Result<Vec<u32>> {
        let mut out = vec![0u32; n_vecs];
        for (t, slot) in out.iter_mut().enumerate() {
            let x_off = (t * cols * 2) as u64;
            let q8_off = (t * cols) as u64;
            let ds_off = (t * (cols / 16) * 8) as u64;
            w.launch_prequant(&kernels, &stream, d_xbf.ptr() + x_off, d_xq8.ptr() + q8_off, d_xds.ptr() + ds_off, d_logits.ptr(), 1, 1, 0.0, 0)?;
            stream.synchronize()?;
            let mut h_log = vec![0.0f32; rows];
            d_logits.read(0, bytemuck::cast_slice_mut(&mut h_log))?;
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (idx, &v) in h_log.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = idx as u32;
                }
            }
            *slot = best_i;
        }
        Ok(out)
    };

    let ref_q8 = collect_ref_argmax(&w_q8)?;
    let ref_q6k = collect_ref_argmax(&w_q6k)?;
    w_q8.launch_prequant(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_logits.ptr(), 8, 1, 0.0, 0)?;
    stream.synchronize()?;
    let mut ref_m8 = vec![0.0f32; 8 * rows];
    d_logits.read(0, bytemuck::cast_slice_mut(&mut ref_m8))?;

    // Enable Q8P and Q6KP screens and verify exact M=1, 4, 8, 12, 16 multi-row argmax!
    assert!(w_q8.enable_q8p_screen(&ctx, &kernels, &stream)?);
    assert!(w_q8.is_q8p());
    assert!(w_q6k.enable_q6kp_screen(&ctx, &kernels, &stream)?);
    assert!(w_q6k.is_q6kp());

    for &m in &[1usize, 4, 8, 12, 16] {
        d_out_idx.zero()?;
        w_q8.launch_q8p_screened_argmax(
            &kernels,
            &stream,
            d_xq8.ptr(),
            d_xds.ptr(),
            d_xabs.ptr(),
            d_logits.ptr(),
            d_meta.ptr(),
            0,
            d_out_idx.ptr(),
            m,
            0,
        )?;
        stream.synchronize()?;
        let mut got_q8 = vec![0u32; m];
        d_out_idx.read(0, bytemuck::cast_slice_mut(&mut got_q8))?;
        assert_eq!(&got_q8[..], &ref_q8[..m], "Q8P M={m} screened argmax mismatch");

        d_out_idx.zero()?;
        w_q6k.launch_q6kp_screened_argmax(
            &kernels,
            &stream,
            d_xq8.ptr(),
            d_xds.ptr(),
            d_xabs.ptr(),
            d_logits.ptr(),
            d_meta.ptr(),
            0,
            d_out_idx.ptr(),
            m,
            0,
        )?;
        stream.synchronize()?;
        let mut got_q6k = vec![0u32; m];
        d_out_idx.read(0, bytemuck::cast_slice_mut(&mut got_q6k))?;
        assert_eq!(&got_q6k[..], &ref_q6k[..m], "Q6KP M={m} screened argmax mismatch");
    }

    d_logits.zero()?;
    w_q8.launch_prequant(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_logits.ptr(), 8, 1, 0.0, 0)?;
    stream.synchronize()?;
    let mut got_m8 = vec![0.0f32; 8 * rows];
    d_logits.read(0, bytemuck::cast_slice_mut(&mut got_m8))?;
    assert_eq!(got_m8, ref_m8, "enable_q8p_screen must keep M=8 launch_prequant bit-identical");
    Ok(())
}

#[test]
fn qsc_nvfp4_smallm128_w4a4_and_w4a16_m1_to_192_parity() -> Result<()> {
    assert!(!QscLinear::nvfp4_rep_needs_q8(Sm::Sm121a, 68));
    assert!(!QscLinear::nvfp4_rep_needs_q8(Sm::Sm120a, 68));
    assert!(!QscLinear::nvfp4_rep_needs_q8(Sm::Sm120a, 64));
    assert!(!QscLinear::nvfp4_rep_needs_q8(Sm::Sm120a, 32));
    assert!(!QscLinear::nvfp4_rep_needs_q8(Sm::Sm120a, 256));
    assert!(QscLinear::nvfp4_rep_needs_q8(Sm::Sm86, 16));
    assert!(QscLinear::nvfp4_rep_needs_q8(Sm::Sm89, 16));

    for &(arch, tbl) in cuda::CUBIN_TABLES {
        if arch == "sm_120a" || arch == "sm_121a" {
            let mut names = HashSet::new();
            for &(_, bytes) in tbl {
                names.extend(cubin_kernel_names(bytes)?);
            }
            for req in [
                "qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120",
                "qsc_gemm_nvfp4_w4a4_rep_m64_sm120",
                "qsc_gemm_nvfp4_w4a16_rep_m64_sm120",
            ] {
                assert!(names.contains(req), "{arch} missing {req}");
            }
        }
    }

    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let tsc = 0.03125f32;
    let ms = [1usize, 7, 16, 17, 24, 32, 48, 64, 96, 128, 192];
    let max_m = *ms.iter().max().unwrap();
    let tmp = tempfile::tempdir()?;

    for &(rows, cols) in &[(384usize, 256usize), (320, 256), (320, 512)] {
        let gp = tmp.path().join(format!("nvfp4_sm128_{rows}x{cols}.gguf"));
        let sp = tmp.path().join(format!("nvfp4_sm128_{rows}x{cols}.qsc"));
        let nb = (rows * cols) / 64;
        let raw = finite_quant_blocks(Canonical::Nvfp4, nb, (rows * 31 + cols) as u64 + 0x4E56_4650);
        make_gguf(
            &gp,
            &[("w.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Nvfp4), raw)],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let entry = sc.tensor("w.weight").unwrap();
        let mut lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;
        assert!(lin.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?);

        let x_bf: Vec<u16> = (0..max_m * cols)
            .map(|i| {
                let v = (((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0;
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let x_f32: Vec<f32> = x_bf.iter().map(|&b| bf16::from_bits(b).to_f32()).collect();
        let mut cpu_ref = vec![0.0f32; max_m * rows];
        for t in 0..max_m {
            let row_ref = gemv_ref_f32(
                entry.canonical,
                sc.codes(entry),
                sc.params(entry),
                rows as u64,
                cols as u64,
                &x_f32[t * cols..(t + 1) * cols],
            );
            for r in 0..rows {
                cpu_ref[t * rows + r] = row_ref[r] * tsc;
            }
        }

        let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
        d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
        let d_xq8 = DeviceBuffer::alloc(&ctx, max_m * cols)?;
        let d_xds = DeviceBuffer::alloc(&ctx, max_m * (cols / 16) * 8)?;
        let d_out = DeviceBuffer::alloc(&ctx, max_m * rows * 4)?;
        let d_splitk = DeviceBuffer::alloc(&ctx, 16 * 1024 * 1024)?;

        for &m in &ms {
            let need_q8 = QscLinear::nvfp4_rep_needs_q8(sm, m);
            let (q8_ptr, ds_ptr) = if need_q8 {
                let mut qa = cuda::params::QscQuantXArgs {
                    x_bf16: d_xbf.ptr(),
                    x_q8: d_xq8.ptr(),
                    x_ds: d_xds.ptr(),
                    rows: m as i32,
                    cols: cols as i32,
                };
                unsafe {
                    kernels.launch(
                        "qsc_quant_x_q8_1_16",
                        &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream),
                        &mut qa,
                    )?;
                }
                (d_xq8.ptr(), d_xds.ptr())
            } else {
                (0, 0)
            };

            let sk_scratch = Some((d_splitk.ptr(), d_splitk.len()));
            for &allow_w4a4 in &[true, false] {
                if allow_w4a4 {
                    let (x_fp4_ptr, x_sf_ptr) = lin
                        .nvfp4_w4a4_prequant_layout(&kernels, m, sk_scratch)
                        .expect("expected Some prequant layout");
                    let m_pad8 = (m + 7) & !7;
                    let mut qa_fp4 = cuda::params::QscQuantXArgs {
                        x_bf16: d_xbf.ptr(),
                        x_q8: x_fp4_ptr,
                        x_ds: x_sf_ptr,
                        rows: m as i32,
                        cols: cols as i32,
                    };
                    unsafe {
                        kernels.launch(
                            "qsc_quant_x_nvfp4_sm120",
                            &LaunchConfig::new([m_pad8 as u32, 1, 1], [128, 1, 1], &stream),
                            &mut qa_fp4,
                        )?;
                    }
                    d_out.zero()?;
                    lin.launch_prequant_w4a4(
                        &kernels,
                        &stream,
                        u64::MAX,
                        0,
                        0,
                        d_out.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                        true,
                        sk_scratch,
                    )?;
                    stream.synchronize()?;
                    let mut preq_got = vec![0.0f32; m * rows];
                    d_out.read(0, bytemuck::cast_slice_mut(&mut preq_got))?;

                    d_out.zero()?;
                    lin.launch_prequant_w4a4(
                        &kernels,
                        &stream,
                        d_xbf.ptr(),
                        q8_ptr,
                        ds_ptr,
                        d_out.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                        true,
                        sk_scratch,
                    )?;
                    stream.synchronize()?;
                    let mut got = vec![0.0f32; m * rows];
                    d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;
                    assert_eq!(preq_got, got, "prequant u64::MAX mismatch at rows={rows} cols={cols} m={m}");

                    if m <= 127 {
                        d_out.zero()?;
                        let mut la_sm128 = cuda::params::QscLinearArgs {
                            codes: lin.codes.ptr(),
                            params: lin.params.as_ref().map_or(0, DeviceBuffer::ptr),
                            x: x_fp4_ptr,
                            x_q8_ds: x_sf_ptr,
                            tensor_sc: lin.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                            out: d_out.ptr(),
                            m: m as i32,
                            n: rows as i32,
                            k: cols as i32,
                            fmt: lin.fmt,
                            mode: 1 | (1 << 8),
                            softcap: 0.0,
                            unpadded_n: 0,
                            x_is_q8: 0,
                        };
                        unsafe {
                            kernels.launch(
                                "qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120",
                                &LaunchConfig::new(
                                    [(rows as u32).div_ceil(128), (m as u32).div_ceil(32), 1],
                                    [256, 1, 1],
                                    &stream,
                                ),
                                &mut la_sm128,
                            )?;
                        }
                        stream.synchronize()?;
                        let mut sm128_got = vec![0.0f32; m * rows];
                        d_out.read(0, bytemuck::cast_slice_mut(&mut sm128_got))?;
                        for i in 0..(m * rows) {
                            let d = (sm128_got[i] - preq_got[i]).abs();
                            assert!(
                                d < 1e-4,
                                "smallm128 vs default W4A4 mismatch at rows={rows} cols={cols} m={m} idx={i}: {} vs {}",
                                sm128_got[i],
                                preq_got[i]
                            );
                        }
                    }
                    if (33..=64).contains(&m) && sm != Sm::Sm121a {
                        d_out.zero()?;
                        let mut la_m64 = cuda::params::QscLinearArgs {
                            codes: lin.codes.ptr(),
                            params: lin.params.as_ref().map_or(0, DeviceBuffer::ptr),
                            x: x_fp4_ptr,
                            x_q8_ds: x_sf_ptr,
                            tensor_sc: lin.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                            out: d_out.ptr(),
                            m: m as i32,
                            n: rows as i32,
                            k: cols as i32,
                            fmt: lin.fmt,
                            mode: 1 | (1 << 8),
                            softcap: 0.0,
                            unpadded_n: 0,
                            x_is_q8: 0,
                        };
                        unsafe {
                            kernels.launch(
                                "qsc_gemm_nvfp4_w4a4_rep_m64_sm120",
                                &LaunchConfig::new([(rows as u32).div_ceil(32), 1, 1], [64, 1, 1], &stream),
                                &mut la_m64,
                            )?;
                        }
                        stream.synchronize()?;
                        let mut m64_got = vec![0.0f32; m * rows];
                        d_out.read(0, bytemuck::cast_slice_mut(&mut m64_got))?;
                        for i in 0..(m * rows) {
                            let d = (m64_got[i] - preq_got[i]).abs();
                            assert!(
                                d < 1e-4,
                                "m64 vs default W4A4 mismatch at rows={rows} cols={cols} m={m} idx={i}: {} vs {}",
                                m64_got[i],
                                preq_got[i]
                            );
                        }
                    }

                    let mut dot = 0.0f64;
                    let mut na = 0.0f64;
                    let mut nb_s = 0.0f64;
                    for i in 0..(m * rows) {
                        let a = got[i] as f64;
                        let b = cpu_ref[i] as f64;
                        assert!(a.is_finite(), "non-finite output at rows={rows} cols={cols} m={m} w4a4=true idx={i}");
                        dot += a * b;
                        na += a * a;
                        nb_s += b * b;
                    }
                    let cos = dot / (na.sqrt() * nb_s.sqrt()).max(1e-30);
                    assert!(
                        cos >= 0.995,
                        "NVFP4 rep W4A4 parity failed (rows={rows}, cols={cols}, m={m}): cos={cos:.6} < 0.995"
                    );
                    continue;
                }
                d_out.zero()?;
                lin.launch_prequant_w4a4(
                    &kernels,
                    &stream,
                    d_xbf.ptr(),
                    q8_ptr,
                    ds_ptr,
                    d_out.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                    allow_w4a4,
                    sk_scratch,
                )?;
                stream.synchronize()?;
                let mut got = vec![0.0f32; m * rows];
                d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb_s = 0.0f64;
                for i in 0..(m * rows) {
                    let a = got[i] as f64;
                    let b = cpu_ref[i] as f64;
                    assert!(a.is_finite(), "non-finite output at rows={rows} cols={cols} m={m} w4a4={allow_w4a4} idx={i}");
                    dot += a * b;
                    na += a * a;
                    nb_s += b * b;
                }
                let cos = dot / (na.sqrt() * nb_s.sqrt()).max(1e-30);
                let is_mxfp8 = m >= 65;
                let min_cos = if allow_w4a4 {
                    0.995
                } else if is_mxfp8 {
                    0.999
                } else {
                    0.9999
                };
                assert!(
                    cos >= min_cos,
                    "NVFP4 rep parity failed (rows={rows}, cols={cols}, m={m}, w4a4={allow_w4a4}): cos={cos:.6} < {min_cos}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_imma32_m32_tc_swap_ab_matches_m1_across_quants() -> Result<()> {
    let req_m32 = [
        "qsc_gemm_imma32_iq4xs_m32_tc",
        "qsc_gemm_imma32_q4k_m32_tc",
        "qsc_gemm_imma32_q5k_m32_tc",
        "qsc_gemm_imma32_q6k_m32_tc",
        "qsc_gemm_imma32_q8_m32_tc",
        "qsc_gemm_imma32_iq4nl_m32_tc",
        "qsc_gemm_imma32_q5_0_m32_tc",
        "qsc_gemm_imma32_q4_0_m32_tc",
        "qsc_gemm_imma32_q5_1_m32_tc",
        "qsc_gemm_imma32_iq1s_m32_tc",
        "qsc_gemm_imma32_iq1m_m32_tc",
        "qsc_gemm_imma32_iq2xxs_m32_tc",
        "qsc_gemm_imma32_iq2xs_m32_tc",
        "qsc_gemm_imma32_iq2s_m32_tc",
        "qsc_gemm_imma32_iq3xxs_m32_tc",
        "qsc_gemm_imma32_iq3s_m32_tc",
        "qsc_gemm_imma32_q2k_m32_tc",
        "qsc_gemm_imma32_q3k_m32_tc",
    ];
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        for req in req_m32 {
            assert!(names.contains(req), "{arch} missing {req}");
        }
    }

    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_imma_s8() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let cols = 256usize;
    let max_m = 32usize;
    let quants = [
        Canonical::Q4K,
        Canonical::Iq4Xs,
        Canonical::Q8,
        Canonical::Iq2Xxs,
        Canonical::Iq2S,
        Canonical::Q6K,
    ];
    let x_bf: Vec<u16> = (0..max_m * cols)
        .map(|i| bf16::from_f32((((i * 97 + 19) % 503) as f32 - 251.0) * 0.004).to_bits())
        .collect();
    let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
    d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
    let d_xq8 = DeviceBuffer::alloc(&ctx, max_m * cols)?;
    let d_xds = DeviceBuffer::alloc(&ctx, max_m * (cols / 16) * 8)?;
    let mut qa = cuda::params::QscQuantXArgs {
        x_bf16: d_xbf.ptr(),
        x_q8: d_xq8.ptr(),
        x_ds: d_xds.ptr(),
        rows: max_m as i32,
        cols: cols as i32,
    };
    unsafe {
        kernels.launch(
            "qsc_quant_x_q8_1_16",
            &LaunchConfig::new([max_m as u32, 1, 1], [128, 1, 1], &stream),
            &mut qa,
        )?;
    }

    let d_ref = DeviceBuffer::alloc(&ctx, max_m * 264 * 4)?;
    let d_got = DeviceBuffer::alloc(&ctx, max_m * 264 * 4)?;
    let tmp = tempfile::tempdir()?;

    for &rows in &[256usize, 264] {
        for (qi, &fmt) in quants.iter().enumerate() {
            let gp = tmp.path().join(format!("m32_tc_{rows}_{qi}.gguf"));
            let sp = tmp.path().join(format!("m32_tc_{rows}_{qi}.qsc"));
            let nb = (rows * cols) / fmt.ggml().block_elems() as usize;
            let raw = finite_quant_blocks(fmt, nb, 0x32_5443 + (rows as u64) * 13 + (qi as u64) * 997);
            make_gguf(&gp, &[("w.weight", &[cols as u64, rows as u64], ggml_type_id(fmt), raw)]);
            let g = gguf::Gguf::open(&gp)?;
            sidecar::build(&g, &sp, 4096)?;
            let sc = sidecar::Sidecar::open(&sp)?;
            let lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(0.75), false)?;

            d_ref.zero()?;
            for t in 0..max_m {
                lin.launch_prequant_ex(
                    &kernels,
                    &stream,
                    d_xbf.ptr() + (t * cols * 2) as u64,
                    d_xq8.ptr() + (t * cols) as u64,
                    d_xds.ptr() + (t * (cols / 16) * 8) as u64,
                    d_ref.ptr() + (t * rows * 4) as u64,
                    1,
                    1,
                    0.0,
                    0,
                    None,
                )?;
            }
            stream.synchronize()?;
            let mut h_ref = vec![0.0f32; max_m * rows];
            d_ref.read(0, bytemuck::cast_slice_mut(&mut h_ref))?;

            for &m in &[17usize, 24, 32] {
                d_got.zero()?;
                lin.launch_prequant_ex(
                    &kernels,
                    &stream,
                    d_xbf.ptr(),
                    d_xq8.ptr(),
                    d_xds.ptr(),
                    d_got.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                    None,
                )?;
                stream.synchronize()?;
                let mut h_got = vec![0.0f32; m * rows];
                d_got.read(0, bytemuck::cast_slice_mut(&mut h_got))?;

                let mut max_diff = 0.0f32;
                for i in 0..(m * rows) {
                    max_diff = max_diff.max((h_got[i] - h_ref[i]).abs());
                }
                assert!(
                    max_diff < 1e-3,
                    "_m32_tc vs M=1 mismatch for {fmt:?} rows={rows} M={m}: max_diff={max_diff}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn qsc_nvfp4_smallm64_bit_exact_vs_smallm() -> Result<()> {
    assert!(!cuda::CUBIN_TABLES.is_empty());
    for &(arch, tbl) in cuda::CUBIN_TABLES {
        let mut names = HashSet::new();
        for &(_, bytes) in tbl {
            names.extend(cubin_kernel_names(bytes)?);
        }
        assert!(
            names.contains("qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120"),
            "{arch} missing qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120"
        );
    }

    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let tsc = 0.03125f32;
    let ms = [1usize, 8, 16, 24, 32];
    let max_m = *ms.iter().max().unwrap();
    let shapes = [
        (256usize, 256usize),
        (272, 256),
        (304, 256),
        (320, 256),
        (6656, 6656),
        (8704, 6656),
    ];
    let tmp = tempfile::tempdir()?;

    for &(rows, cols) in &shapes {
        let gp = tmp.path().join(format!("nvfp4_sm64_{rows}x{cols}.gguf"));
        let sp = tmp.path().join(format!("nvfp4_sm64_{rows}x{cols}.qsc"));
        let nb = (rows * cols) / 64;
        let raw = finite_quant_blocks(Canonical::Nvfp4, nb, (rows * 37 + cols) as u64 + 0x534D_3634);
        make_gguf(
            &gp,
            &[("w.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Nvfp4), raw)],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let mut lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;
        assert!(lin.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?);

        let x_bf: Vec<u16> = (0..max_m * cols)
            .map(|i| {
                let v = (((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0;
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
        d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
        let d_splitk = DeviceBuffer::alloc(&ctx, 16 * 1024 * 1024)?;
        let d_ref = DeviceBuffer::alloc(&ctx, max_m * rows * 4)?;
        let d_got = DeviceBuffer::alloc(&ctx, max_m * rows * 4)?;
        let d_partials = DeviceBuffer::alloc(&ctx, 2 * max_m * rows * 4)?;
        let d_sk2 = DeviceBuffer::alloc(&ctx, max_m * rows * 4)?;
        let sk_scratch = Some((d_splitk.ptr(), d_splitk.len()));

        let n_b64_q = cols / 64;
        let q_threads = if n_b64_q <= 128 {
            128u32
        } else if n_b64_q <= 256 {
            256u32
        } else if n_b64_q <= 320 {
            320u32
        } else {
            512u32
        };

        for &m in &ms {
            let (x_fp4_ptr, x_sf_ptr) = lin
                .nvfp4_w4a4_prequant_layout(&kernels, m, sk_scratch)
                .expect("expected Some prequant layout");
            let m_pad8 = (m + 7) & !7;
            let mut qa_fp4 = cuda::params::QscQuantXArgs {
                x_bf16: d_xbf.ptr(),
                x_q8: x_fp4_ptr,
                x_ds: x_sf_ptr,
                rows: m as i32,
                cols: cols as i32,
            };
            unsafe {
                kernels.launch(
                    "qsc_quant_x_nvfp4_sm120",
                    &LaunchConfig::new([m_pad8 as u32, 1, 1], [q_threads, 1, 1], &stream),
                    &mut qa_fp4,
                )?;
            }

            d_ref.zero()?;
            let mut la_ref = cuda::params::QscLinearArgs {
                codes: lin.codes.ptr(),
                params: lin.params.as_ref().map_or(0, DeviceBuffer::ptr),
                x: x_fp4_ptr,
                x_q8_ds: x_sf_ptr,
                tensor_sc: lin.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                out: d_ref.ptr(),
                m: m as i32,
                n: rows as i32,
                k: cols as i32,
                fmt: lin.fmt,
                mode: 1 | (1 << 8),
                softcap: 0.0,
                unpadded_n: 0,
                x_is_q8: 0,
            };
            unsafe {
                kernels.launch(
                    "qsc_gemm_nvfp4_w4a4_rep_smallm_sm120",
                    &LaunchConfig::new([(rows as u32).div_ceil(32), 1, 1], [64, 1, 1], &stream),
                    &mut la_ref,
                )?;
            }

            d_got.zero()?;
            let mut la_got = cuda::params::QscLinearArgs {
                out: d_got.ptr(),
                ..la_ref
            };
            unsafe {
                kernels.launch(
                    "qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120",
                    &LaunchConfig::new([(rows as u32).div_ceil(64), 1, 1], [128, 1, 1], &stream),
                    &mut la_got,
                )?;
            }

            d_partials.zero()?;
            d_sk2.zero()?;
            let mut la_sk2 = cuda::params::QscLinearArgs {
                out: d_partials.ptr(),
                mode: 1 | (2 << 8),
                ..la_ref
            };
            unsafe {
                kernels.launch(
                    "qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120",
                    &LaunchConfig::new([(rows as u32).div_ceil(64), 1, 2], [128, 1, 1], &stream),
                    &mut la_sk2,
                )?;
            }
            let total = (m * rows) as i32;
            let mut ra = cuda::params::QscSplitKReduceArgs {
                partials: d_partials.ptr(),
                out: d_sk2.ptr(),
                total_elems: total,
                split_k: 2,
                mode: 1,
                unpadded_n: 0,
                n: rows as i32,
                softcap: 0.0,
            };
            unsafe {
                kernels.launch(
                    "qsc_splitk_reduce_f32",
                    &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                    &mut ra,
                )?;
            }

            stream.synchronize()?;
            let mut h_ref = vec![0.0f32; m * rows];
            let mut h_got = vec![0.0f32; m * rows];
            let mut h_sk2 = vec![0.0f32; m * rows];
            d_ref.read(0, bytemuck::cast_slice_mut(&mut h_ref))?;
            d_got.read(0, bytemuck::cast_slice_mut(&mut h_got))?;
            d_sk2.read(0, bytemuck::cast_slice_mut(&mut h_sk2))?;

            let mut max_abs_diff = 0.0f32;
            let mut max_sk2_diff = 0.0f32;
            for i in 0..(m * rows) {
                assert!(h_got[i].is_finite(), "non-finite smallm64 output at rows={rows} cols={cols} m={m} idx={i}");
                assert!(h_sk2[i].is_finite(), "non-finite smallm64 sk=2 output at rows={rows} cols={cols} m={m} idx={i}");
                max_abs_diff = max_abs_diff.max((h_got[i] - h_ref[i]).abs());
                max_sk2_diff = max_sk2_diff.max((h_sk2[i] - h_got[i]).abs());
            }
            assert_eq!(
                max_abs_diff, 0.0,
                "smallm64 vs smallm not bit-exact at rows={rows} cols={cols} m={m}: max_abs_diff={max_abs_diff}"
            );
            assert!(
                max_sk2_diff < 1e-3,
                "smallm64 sk=2 vs sk=1 mismatch at rows={rows} cols={cols} m={m}: max_sk2_diff={max_sk2_diff}"
            );
        }
    }
    Ok(())
}

#[test]
fn qsc_nvfp4_sm121a_sk_band_forces_sk1_on_48_to_143_ctas() {
    use cuda::qsc_cuda::sm121a_sk_band;

    // GB10 (`sm_count = 48`): opt-in `W4A4` `smallm64` `[48, 144)` band forces `sk = 1`.
    assert_eq!(sm121a_sk_band(48, 48, 8, 4), 1);
    assert_eq!(sm121a_sk_band(48, 64, 8, 2), 1);
    assert_eq!(sm121a_sk_band(48, 104, 8, 2), 1); // ffn_down W4A4 smallm64 (gn64 = 104 across M=1..=64)
    assert_eq!(sm121a_sk_band(48, 136, 8, 2), 1); // 8704-row W4A4 smallm64 (gn64 = 136 across M=1..=64)
    assert_eq!(sm121a_sk_band(48, 143, 8, 2), 1);

    // Below `sm_count` and `>= 3 * sm_count` preserve `sk_raw`.
    assert_eq!(sm121a_sk_band(48, 47, 8, 2), 2);
    assert_eq!(sm121a_sk_band(48, 144, 8, 2), 2);
    assert_eq!(sm121a_sk_band(48, 208, 8, 2), 2); // ffn_down W4A4 default smallm (gn32 = 208 across M=1..=64)

    // Discrete-class `sm_count` (`170`, `ctas = 68 < sm_count`) preserves `sk_raw`.
    assert_eq!(sm121a_sk_band(170, 68, 8, 4), 4);
}

#[test]
fn qsc_nvfp4_smallm64_dispatch_sk1_on_gb10_rows() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if sm != Sm::Sm121a {
        eprintln!("skipping qsc_nvfp4_smallm64_dispatch_sk1_on_gb10_rows: device sm={sm:?} != Sm121a");
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    let cols = 6656usize;
    let tsc = 0.03125f32;
    let max_m = 64usize;
    let tmp = tempfile::tempdir()?;

    unsafe {
        std::env::remove_var("LUNATIC_W4A4_SMALLM64");
        std::env::remove_var("LUNATIC_NO_W4A4_SMALLM64");
    }

    let x_bf: Vec<u16> = (0..max_m * cols)
        .map(|i| {
            let v = (((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0;
            bf16::from_f32(v).to_bits()
        })
        .collect();
    let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
    d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;

    for &rows in &[6656usize, 8704usize] {
        let gp = tmp.path().join(format!("nvfp4_gb10_sk1_{rows}x{cols}.gguf"));
        let sp = tmp.path().join(format!("nvfp4_gb10_sk1_{rows}x{cols}.qsc"));
        let nb = (rows * cols) / 64;
        let raw = finite_quant_blocks(Canonical::Nvfp4, nb, (rows * 53 + cols) as u64 + 0x4742_3130);
        make_gguf(
            &gp,
            &[("w.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Nvfp4), raw)],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let mut lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;
        assert!(lin.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?);

        // 1. Default W4A16 (`allow_w4a4_sm120 = false`, `gn128` in `{52, 68}`): preserves Round-2 `sk = 2`
        //    (writes Split-K partials and matches `sk = 2` reference).
        for &m in &[1usize, 32usize] {
            let plane = m * rows * 4;
            let d_part_ref = DeviceBuffer::alloc(&ctx, plane * 2)?;
            d_part_ref.zero()?;
            let d_ref_w4a16 = DeviceBuffer::alloc(&ctx, plane)?;
            d_ref_w4a16.zero()?;
            let mut la_ref16 = cuda::params::QscLinearArgs {
                codes: lin.codes.ptr(),
                params: lin.params.as_ref().map_or(0, DeviceBuffer::ptr),
                x: d_xbf.ptr(),
                x_q8_ds: 0,
                tensor_sc: lin.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                out: d_part_ref.ptr(),
                m: m as i32,
                n: rows as i32,
                k: cols as i32,
                fmt: lin.fmt,
                mode: 1 | (2 << 8),
                softcap: 0.0,
                unpadded_n: 0,
                x_is_q8: 0,
            };
            unsafe {
                kernels.launch(
                    "qsc_gemm_nvfp4_w4a16_rep_smallm_sm120",
                    &LaunchConfig::new([(rows as u32).div_ceil(128), 1, 2], [256, 1, 1], &stream),
                    &mut la_ref16,
                )?;
            }
            let total = (m * rows) as i32;
            let mut ra16 = cuda::params::QscSplitKReduceArgs {
                partials: d_part_ref.ptr(),
                out: d_ref_w4a16.ptr(),
                total_elems: total,
                split_k: 2,
                mode: 1,
                unpadded_n: 0,
                n: rows as i32,
                softcap: 0.0,
            };
            unsafe {
                kernels.launch(
                    "qsc_splitk_reduce_f32",
                    &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                    &mut ra16,
                )?;
            }

            let poison = vec![0xA5u8; plane * 2];
            let d_sk_poison = DeviceBuffer::alloc(&ctx, plane * 4)?;
            d_sk_poison.write(0, &poison)?;
            let d_got_poison = DeviceBuffer::alloc(&ctx, plane)?;
            d_got_poison.zero()?;
            lin.launch_prequant_w4a4(
                &kernels,
                &stream,
                d_xbf.ptr(),
                0,
                0,
                d_got_poison.ptr(),
                m,
                1,
                0.0,
                0,
                false,
                Some((d_sk_poison.ptr(), d_sk_poison.len())),
            )?;
            stream.synchronize()?;

            let mut after_poison = vec![0u8; poison.len()];
            d_sk_poison.read(0, &mut after_poison)?;
            assert!(
                after_poison.iter().any(|&b| b != 0xA5),
                "W4A16 rows={rows} m={m} expected default sk=2 partials write on Sm121a"
            );
            let mut h_ref16 = vec![0.0f32; m * rows];
            let mut h_got_p = vec![0.0f32; m * rows];
            d_ref_w4a16.read(0, bytemuck::cast_slice_mut(&mut h_ref16))?;
            d_got_poison.read(0, bytemuck::cast_slice_mut(&mut h_got_p))?;
            assert_eq!(h_got_p, h_ref16, "W4A16 rows={rows} m={m} mismatch vs sk=2 reference");
        }

        // 2. Opt-out legacy W4A4 (`LUNATIC_NO_W4A4_SMALLM64=1`): `ctas_for_sk = gn32` (`208` / `272`)
        //    preserves Round-2 `smallm` + `sk = 2` consistently across `m = 1` and `m = 64`.
        struct OptOutGuard;
        impl Drop for OptOutGuard {
            fn drop(&mut self) {
                unsafe {
                    std::env::remove_var("LUNATIC_NO_W4A4_SMALLM64");
                }
            }
        }
        unsafe { std::env::set_var("LUNATIC_NO_W4A4_SMALLM64", "1") };
        let _g_out = OptOutGuard;
        let mut h_def_m1 = vec![0.0f32; rows];
        for &m in &[1usize, 64usize] {
            let m_pad8 = (m + 7) & !7;
            let fp4_bytes = (m_pad8 * (cols / 2) + 255) & !255;
            let sf_and_outer = (m_pad8 * (cols / 16) + m_pad8 * 4 + 255) & !255;
            let x_need = fp4_bytes + sf_and_outer;
            let plane = m * rows * 4;
            let d_sk_def = DeviceBuffer::alloc(&ctx, x_need + plane * 4)?;
            let poison = vec![0xA5u8; plane * 2];
            d_sk_def.write(x_need, &poison)?;
            let d_got_def = DeviceBuffer::alloc(&ctx, plane)?;
            d_got_def.zero()?;
            lin.launch_prequant_w4a4(
                &kernels,
                &stream,
                d_xbf.ptr(),
                0,
                0,
                d_got_def.ptr(),
                m,
                1,
                0.0,
                0,
                true,
                Some((d_sk_def.ptr(), d_sk_def.len())),
            )?;
            stream.synchronize()?;
            let mut after_poison = vec![0u8; poison.len()];
            d_sk_def.read(x_need, &mut after_poison)?;
            assert!(
                after_poison.iter().any(|&b| b != 0xA5),
                "opt-out W4A4 rows={rows} m={m} expected Round-2 sk=2 partials write"
            );
            let mut h_got_def = vec![0.0f32; m * rows];
            d_got_def.read(0, bytemuck::cast_slice_mut(&mut h_got_def))?;
            if m == 1 {
                h_def_m1.copy_from_slice(&h_got_def[..rows]);
            } else {
                assert_eq!(
                    &h_got_def[..rows],
                    &h_def_m1[..],
                    "opt-out W4A4 rows={rows} m=64 row 0 diverged from m=1"
                );
            }
        }
        drop(_g_out);

        // 3. Default `Sm::Sm121a` W4A4 `smallm64` (`gn64` in `{104, 136}` -> `[48, 144)` -> `sk = 1`
        //    across `M = 1..=64`): partials sentinel stays `0xA5` at `m = 1`, `m = 32`, AND `m = 64`, `m <= 32` is
        //    bit-exact vs `smallm` (`sk = 1`), `m = 64` row 0 is bit-exact vs `m = 1`, and `x_need + plane` succeeds.
        struct OptInGuard;
        impl Drop for OptInGuard {
            fn drop(&mut self) {
                unsafe {
                    std::env::remove_var("LUNATIC_W4A4_SMALLM64");
                    std::env::remove_var("LUNATIC_NO_W4A4_SMALLM64");
                }
            }
        }
        unsafe { std::env::remove_var("LUNATIC_NO_W4A4_SMALLM64") };
        let _g_in = OptInGuard;

        let mut h_m1_row0 = vec![0.0f32; rows];
        for &m in &[1usize, 32usize, 64usize] {
            let m_pad8 = (m + 7) & !7;
            let fp4_bytes = (m_pad8 * (cols / 2) + 255) & !255;
            let sf_and_outer = (m_pad8 * (cols / 16) + m_pad8 * 4 + 255) & !255;
            let x_need = fp4_bytes + sf_and_outer;
            let plane = m * rows * 4;

            let d_sk_ample = DeviceBuffer::alloc(&ctx, x_need + plane * 4)?;
            let poison = vec![0xA5u8; plane * 4];
            d_sk_ample.write(x_need, &poison)?;
            let d_got = DeviceBuffer::alloc(&ctx, plane)?;
            d_got.zero()?;
            lin.launch_prequant_w4a4(
                &kernels,
                &stream,
                d_xbf.ptr(),
                0,
                0,
                d_got.ptr(),
                m,
                1,
                0.0,
                0,
                true,
                Some((d_sk_ample.ptr(), d_sk_ample.len())),
            )?;

            let d_sk_tight = DeviceBuffer::alloc(&ctx, x_need + plane)?;
            let d_got_tight = DeviceBuffer::alloc(&ctx, plane)?;
            d_got_tight.zero()?;
            lin.launch_prequant_w4a4(
                &kernels,
                &stream,
                d_xbf.ptr(),
                0,
                0,
                d_got_tight.ptr(),
                m,
                1,
                0.0,
                0,
                true,
                Some((d_sk_tight.ptr(), d_sk_tight.len())),
            )?;

            if m <= 32 {
                let d_ref = DeviceBuffer::alloc(&ctx, plane)?;
                d_ref.zero()?;
                let mut la_ref = cuda::params::QscLinearArgs {
                    codes: lin.codes.ptr(),
                    params: lin.params.as_ref().map_or(0, DeviceBuffer::ptr),
                    x: d_sk_ample.ptr(),
                    x_q8_ds: d_sk_ample.ptr() + fp4_bytes as u64,
                    tensor_sc: lin.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    out: d_ref.ptr(),
                    m: m as i32,
                    n: rows as i32,
                    k: cols as i32,
                    fmt: lin.fmt,
                    mode: 1 | (1 << 8),
                    softcap: 0.0,
                    unpadded_n: 0,
                    x_is_q8: 0,
                };
                unsafe {
                    kernels.launch(
                        "qsc_gemm_nvfp4_w4a4_rep_smallm_sm120",
                        &LaunchConfig::new([(rows as u32).div_ceil(32), 1, 1], [64, 1, 1], &stream),
                        &mut la_ref,
                    )?;
                }
                stream.synchronize()?;
                let mut h_ref = vec![0.0f32; m * rows];
                let mut h_got = vec![0.0f32; m * rows];
                let mut h_tight = vec![0.0f32; m * rows];
                d_ref.read(0, bytemuck::cast_slice_mut(&mut h_ref))?;
                d_got.read(0, bytemuck::cast_slice_mut(&mut h_got))?;
                d_got_tight.read(0, bytemuck::cast_slice_mut(&mut h_tight))?;
                assert_eq!(h_got, h_ref, "W4A4 rows={rows} m={m} not bit-exact vs smallm sk=1");
                assert_eq!(h_tight, h_ref, "W4A4 rows={rows} m={m} tight plane*1 scratch not bit-exact vs smallm sk=1");
                if m == 1 {
                    h_m1_row0.copy_from_slice(&h_got[..rows]);
                }
            } else {
                stream.synchronize()?;
                let mut h_got = vec![0.0f32; m * rows];
                let mut h_tight = vec![0.0f32; m * rows];
                d_got.read(0, bytemuck::cast_slice_mut(&mut h_got))?;
                d_got_tight.read(0, bytemuck::cast_slice_mut(&mut h_tight))?;
                assert_eq!(h_got, h_tight, "W4A4 rows={rows} m={m} tight plane*1 scratch mismatch");
                assert_eq!(
                    &h_got[..rows],
                    &h_m1_row0[..],
                    "W4A4 rows={rows} m=64 row 0 diverged from m=1 (Split-K sk must match across M=1 and M=64)"
                );
            }

            let mut after_poison = vec![0u8; poison.len()];
            d_sk_ample.read(x_need, &mut after_poison)?;
            assert!(
                after_poison.iter().all(|&b| b == 0xA5),
                "opt-in LUNATIC_W4A4_SMALLM64=1 rows={rows} m={m} touched split-K partials buffer (expected sk=1)"
            );
        }

        // 4. `LUNATIC_NO_W4A4_SMALLM64=1` overrides `LUNATIC_W4A4_SMALLM64=1` back to `sk = 2`.
        unsafe { std::env::set_var("LUNATIC_NO_W4A4_SMALLM64", "1") };
        let m = 1usize;
        let m_pad8 = 8usize;
        let fp4_bytes = (m_pad8 * (cols / 2) + 255) & !255;
        let sf_and_outer = (m_pad8 * (cols / 16) + m_pad8 * 4 + 255) & !255;
        let x_need = fp4_bytes + sf_and_outer;
        let plane = m * rows * 4;
        let d_sk_opt = DeviceBuffer::alloc(&ctx, x_need + plane * 4)?;
        let poison = vec![0xA5u8; plane * 2];
        d_sk_opt.write(x_need, &poison)?;
        let d_got_opt = DeviceBuffer::alloc(&ctx, plane)?;
        d_got_opt.zero()?;
        lin.launch_prequant_w4a4(
            &kernels,
            &stream,
            d_xbf.ptr(),
            0,
            0,
            d_got_opt.ptr(),
            m,
            1,
            0.0,
            0,
            true,
            Some((d_sk_opt.ptr(), d_sk_opt.len())),
        )?;
        stream.synchronize()?;
        let mut after_poison = vec![0u8; poison.len()];
        d_sk_opt.read(x_need, &mut after_poison)?;
        assert!(
            after_poison.iter().any(|&b| b != 0xA5),
            "LUNATIC_NO_W4A4_SMALLM64=1 override rows={rows} expected sk=2 partials write"
        );
        drop(_g_in);
    }
    Ok(())
}

#[test]
fn qsc_w4a4_128x128_l2_swizzle_and_3stage_bit_exact() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    if !sm.has_nvfp4_hw() {
        eprintln!("skipping qsc_w4a4_128x128_l2_swizzle_and_3stage_bit_exact: device sm={sm:?} lacks NVFP4 OMMA");
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;

    struct L2SwizzleEnvGuard;
    impl Drop for L2SwizzleEnvGuard {
        fn drop(&mut self) {
            unsafe {
                std::env::remove_var("LUNATIC_NO_L2_SWIZZLE");
            }
        }
    }
    let _env_guard = L2SwizzleEnvGuard;
    unsafe {
        std::env::remove_var("LUNATIC_NO_L2_SWIZZLE");
    }

    fn fast_nvfp4_blocks(n_blocks: usize, seed: u64) -> Vec<u8> {
        const PERIOD: usize = 65_521; // prime -> non-periodic across 6656/8704/19968/39936 rows
        let base = finite_quant_blocks(Canonical::Nvfp4, n_blocks.min(PERIOD), seed);
        if n_blocks <= PERIOD {
            return base;
        }
        let total_bytes = n_blocks * 36;
        let mut out = Vec::with_capacity(total_bytes);
        while out.len() < total_bytes {
            let take = (total_bytes - out.len()).min(base.len());
            out.extend_from_slice(&base[..take]);
        }
        out
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    let tsc = 0.03125f32;
    let tmp = tempfile::tempdir()?;

    // 1. Small/edge `K` (`64, 128, 192, 256, 512` -> `n_b64 = 1, 2, 3, 4, 8`) across non-multiple & multi-group
    //    `(M, N)` (`M = 128, 300, 600, 1100`, `N = 560, 640`), both `BF16` (`base_mode == 0`) and
    //    `FP32` (`base_mode == 1`) epilogues, and explicit `split_k = 1` & `split_k = 2`.
    let mut edge_fnv1a: u64 = 0xcbf2_9ce4_8422_2325;
    for &(rows, cols) in &[
        (560usize, 64usize),
        (560usize, 128usize),
        (560usize, 192usize),
        (560usize, 256usize),
        (640usize, 512usize),
    ] {
        let gp = tmp.path().join(format!("w4a4_edge_{rows}x{cols}.gguf"));
        let sp = tmp.path().join(format!("w4a4_edge_{rows}x{cols}.qsc"));
        let raw = fast_nvfp4_blocks((rows * cols) / 64, (rows * 97 + cols) as u64 + 0x3132_3858);
        make_gguf(
            &gp,
            &[("w.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Nvfp4), raw)],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let e = sc.tensor("w.weight").unwrap();
        let mut lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;
        assert!(lin.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?);

        let max_m = 1100usize;
        let mut x_bf = Vec::with_capacity(max_m * cols);
        let mut x_f32 = Vec::with_capacity(max_m * cols);
        for i in 0..max_m * cols {
            let v = (((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0;
            let b = bf16::from_f32(v);
            x_bf.push(b.to_bits());
            x_f32.push(b.to_f32());
        }
        let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
        d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;

        for &m in &[128usize, 300usize, 600usize, 1100usize] {
            let m_pad8 = (m + 7) & !7;
            let fp4_bytes = (m_pad8 * (cols / 2) + 255) & !255;
            let sf_and_outer = (m_pad8 * (cols / 16) + m_pad8 * 4 + 255) & !255;
            let x_need = fp4_bytes + sf_and_outer;
            let plane = m * rows * 4;
            let d_scratch = DeviceBuffer::alloc(&ctx, x_need + plane * 4)?;

            // Populate quantized X once via QscLinear (`M >= 128` always runs 128x128 W4A4).
            for &base_mode in &[0i32, 1i32] {
                let out_bytes = if base_mode == 0 { m * rows * 2 } else { m * rows * 4 };
                let d_swz = DeviceBuffer::alloc(&ctx, out_bytes)?;
                let d_noswz = DeviceBuffer::alloc(&ctx, out_bytes)?;

                unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };
                d_swz.zero()?;
                lin.launch_prequant_w4a4(
                    &kernels, &stream, d_xbf.ptr(), 0, 0, d_swz.ptr(), m, base_mode, 0.0, 0, true,
                    Some((d_scratch.ptr(), d_scratch.len())),
                )?;

                unsafe { std::env::set_var("LUNATIC_NO_L2_SWIZZLE", "1") };
                d_noswz.zero()?;
                lin.launch_prequant_w4a4(
                    &kernels, &stream, d_xbf.ptr(), 0, 0, d_noswz.ptr(), m, base_mode, 0.0, 0, true,
                    Some((d_scratch.ptr(), d_scratch.len())),
                )?;
                unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };
                stream.synchronize()?;

                let mut b_swz = vec![0u8; out_bytes];
                let mut b_noswz = vec![0u8; out_bytes];
                d_swz.read(0, &mut b_swz)?;
                d_noswz.read(0, &mut b_noswz)?;
                assert_eq!(
                    b_swz, b_noswz,
                    "W4A4 128x128 swizzled vs unswizzled mismatch at M={m} N={rows} K={cols} base_mode={base_mode}"
                );
                for &byte in &b_swz {
                    edge_fnv1a ^= byte as u64;
                    edge_fnv1a = edge_fnv1a.wrapping_mul(0x0000_0100_0000_01b3);
                }

                // Also verify `qsc_gemm_mxfp8_w8a8_rep_128x128_sm120` (`gm >= 8` at `m = 1100`, `gx = 9 >= 4, gy = 5 >= 4`)
                // across both `split_k = 1` (tight scratch) and `split_k = 2` (ample scratch) when `cols == 512`.
                if m == 1100 && cols == 512 {
                    let mxfp8_x_need = ((m_pad8 * cols + 255) & !255) + ((m_pad8 * (cols / 16) + 255) & !255);
                    let mxfp8_w_need = (((rows / 16) * (cols / 64) * 1024 + 255) & !255)
                        + (((rows / 16) * (cols / 64) * 64 + 255) & !255);
                    let d_mx_sk1 = DeviceBuffer::alloc(&ctx, mxfp8_x_need + mxfp8_w_need)?;
                    let d_mx_sk2 = DeviceBuffer::alloc(&ctx, mxfp8_x_need + mxfp8_w_need + plane * 4)?;
                    for (mx_sc, mx_tag) in [(&d_mx_sk1, "sk1"), (&d_mx_sk2, "sk2")] {
                        let d_mx_swz = DeviceBuffer::alloc(&ctx, out_bytes)?;
                        let d_mx_noswz = DeviceBuffer::alloc(&ctx, out_bytes)?;
                        unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };
                        d_mx_swz.zero()?;
                        lin.launch_prequant_w4a4(
                            &kernels, &stream, d_xbf.ptr(), 0, 0, d_mx_swz.ptr(), m, base_mode, 0.0, 0, false,
                            Some((mx_sc.ptr(), mx_sc.len())),
                        )?;
                        unsafe { std::env::set_var("LUNATIC_NO_L2_SWIZZLE", "1") };
                        d_mx_noswz.zero()?;
                        lin.launch_prequant_w4a4(
                            &kernels, &stream, d_xbf.ptr(), 0, 0, d_mx_noswz.ptr(), m, base_mode, 0.0, 0, false,
                            Some((mx_sc.ptr(), mx_sc.len())),
                        )?;
                        unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };
                        stream.synchronize()?;
                        let mut mx_b0 = vec![0u8; out_bytes];
                        let mut mx_b1 = vec![0u8; out_bytes];
                        d_mx_swz.read(0, &mut mx_b0)?;
                        d_mx_noswz.read(0, &mut mx_b1)?;
                        assert_eq!(
                            mx_b0, mx_b1,
                            "MXFP8 128x128 ({mx_tag}) swizzled vs unswizzled mismatch at M={m} N={rows} K={cols} base_mode={base_mode}"
                        );
                    }
                }

                // Direct explicit `split_k = 1` and `split_k = 2` (for `K >= 128`) swizzled vs unswizzled check.
                let sk_list: &[u32] = if cols >= 128 { &[1, 2] } else { &[1] };
                for &sk in sk_list {
                    let gm = (m as u32).div_ceil(128);
                    let gn = (rows as u32).div_ceil(128);
                    let mut outs = [vec![0u8; out_bytes], vec![0u8; out_bytes]];
                    for (idx, &swz_bit) in [0i32, 0x10000i32].iter().enumerate() {
                        let d_out = DeviceBuffer::alloc(&ctx, out_bytes)?;
                        d_out.zero()?;
                        let partials_ptr = d_scratch.ptr() + x_need as u64;
                        let mut la = cuda::params::QscLinearArgs {
                            codes: lin.codes.ptr(),
                            params: lin.params.as_ref().map_or(0, DeviceBuffer::ptr),
                            x: d_scratch.ptr(),
                            x_q8_ds: d_scratch.ptr() + fp4_bytes as u64,
                            tensor_sc: lin.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                            out: if sk > 1 { partials_ptr } else { d_out.ptr() },
                            m: m as i32,
                            n: rows as i32,
                            k: cols as i32,
                            fmt: lin.fmt,
                            mode: (if sk > 1 { 1 } else { base_mode }) | ((sk as i32) << 8) | swz_bit,
                            softcap: 0.0,
                            unpadded_n: 0,
                            x_is_q8: 0,
                        };
                        unsafe {
                            kernels.launch(
                                "qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120",
                                &LaunchConfig::new([gm, gn, sk], [256, 1, 1], &stream),
                                &mut la,
                            )?;
                        }
                        if sk > 1 {
                            let total = (m * rows) as i32;
                            let mut ra = cuda::params::QscSplitKReduceArgs {
                                partials: partials_ptr,
                                out: d_out.ptr(),
                                total_elems: total,
                                split_k: sk as i32,
                                mode: base_mode,
                                unpadded_n: 0,
                                n: rows as i32,
                                softcap: 0.0,
                            };
                            unsafe {
                                kernels.launch(
                                    "qsc_splitk_reduce_f32",
                                    &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                                    &mut ra,
                                )?;
                            }
                        }
                        stream.synchronize()?;
                        d_out.read(0, &mut outs[idx])?;
                    }
                    assert_eq!(
                        outs[0], outs[1],
                        "direct W4A4 128x128 sk={sk} swizzled vs unswizzled mismatch at M={m} N={rows} K={cols} base_mode={base_mode}"
                    );
                    for &byte in &outs[1] {
                        edge_fnv1a ^= byte as u64;
                        edge_fnv1a = edge_fnv1a.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                }

                // CPU oracle cosine parity across sampled rows spanning multiple M-tiles & tail rows.
                let sample_rows = [0usize, 1, 7, 63, 127, m / 2, m - 1];
                let mut ref_all = Vec::with_capacity(sample_rows.len() * rows);
                let mut got_all = Vec::with_capacity(sample_rows.len() * rows);
                for &r in &sample_rows {
                    let mut y_ref = gemv_ref_f32(
                        e.canonical,
                        sc.codes(e),
                        sc.params(e),
                        rows as u64,
                        cols as u64,
                        &x_f32[r * cols..(r + 1) * cols],
                    );
                    for v in &mut y_ref {
                        *v *= tsc;
                    }
                    ref_all.extend_from_slice(&y_ref);
                    if base_mode == 0 {
                        let u16s: &[u16] = bytemuck::cast_slice(&b_swz);
                        for &bits in &u16s[r * rows..(r + 1) * rows] {
                            got_all.push(bf16::from_bits(bits).to_f32());
                        }
                    } else {
                        let f32s: &[f32] = bytemuck::cast_slice(&b_swz);
                        got_all.extend_from_slice(&f32s[r * rows..(r + 1) * rows]);
                    }
                }
                let cos = cosine_sim(&got_all, &ref_all);
                assert!(
                    cos > 0.995,
                    "W4A4 128x128 CPU oracle cosine={cos:.6} <= 0.995 at M={m} N={rows} K={cols} base_mode={base_mode}"
                );
            }
        }
    }
    assert_eq!(
        edge_fnv1a, 0x9a04_eb72_fb87_cf2a,
        "W4A4 128x128 3-stage output diverged from baseline d0a6f6d bitwise FNV-1a"
    );

    // 2. Real Glimmer `qkvg` / `ffn_gu` / `ffn_down` shapes (`M = 128, 300, 4096`, `N = 6656, 8704, 19968`,
    //    `K = 6656, 19968`), testing both `W4A4` (`128x128`) and `MXFP8` (`128x128`, `gm >= 8` at `M = 4096`),
    //    both `BF16` & `FP32` epilogues, and `split_k = 1` & `split_k = 2`.
    for &(label, rows, cols) in &[
        ("qkvg", 8704usize, 6656usize),
        ("ffn_gu_half", 19968usize, 6656usize),
        ("ffn_down", 6656usize, 19968usize),
    ] {
        let gp = tmp.path().join(format!("glimmer_{label}_{rows}x{cols}.gguf"));
        let sp = tmp.path().join(format!("glimmer_{label}_{rows}x{cols}.qsc"));
        let raw = fast_nvfp4_blocks((rows * cols) / 64, (rows * 131 + cols) as u64 + 0x474C_4D52);
        make_gguf(
            &gp,
            &[("w.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Nvfp4), raw)],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let e = sc.tensor("w.weight").unwrap();
        let mut lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;
        assert!(lin.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?);

        let max_m = 4096usize;
        let mut x_bf = Vec::with_capacity(max_m * cols);
        let mut x_f32 = Vec::with_capacity(max_m * cols);
        for i in 0..max_m * cols {
            let v = (((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0;
            let b = bf16::from_f32(v);
            x_bf.push(b.to_bits());
            x_f32.push(b.to_f32());
        }
        let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
        d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;

        // Ample scratch for both W4A4 Split-K and MXFP8 pre-unpacked W + X + Split-K.
        let m_pad8_max = (max_m + 7) & !7;
        let mxfp8_x_need = ((m_pad8_max * cols + 255) & !255) + ((m_pad8_max * (cols / 16) + 255) & !255);
        let mxfp8_w_need = (((rows / 16) * (cols / 64) * 1024 + 255) & !255)
            + (((rows / 16) * (cols / 64) * 64 + 255) & !255);
        let d_scratch_ample = DeviceBuffer::alloc(&ctx, mxfp8_x_need + mxfp8_w_need + max_m * rows * 4 * 2)?;

        for &m in &[128usize, 300usize, 4096usize] {
            let m_pad8 = (m + 7) & !7;
            let w4a4_fp4 = (m_pad8 * (cols / 2) + 255) & !255;
            let w4a4_sf = (m_pad8 * (cols / 16) + m_pad8 * 4 + 255) & !255;
            let w4a4_x_need = w4a4_fp4 + w4a4_sf;
            let d_scratch_sk1 = DeviceBuffer::alloc(&ctx, w4a4_x_need)?;

            for &allow_w4a4 in &[true, false] {
                if !allow_w4a4 && m < 256 && sm != Sm::Sm121a {
                    continue;
                }
                // Exercise both `sk = 1` (tight scratch on W4A4, or large M) and `sk = 2` (ample scratch on small M, plus explicit sk=2 on MXFP8).
                let scratch_modes: &[(&DeviceBuffer, &str)] = if allow_w4a4 && m == 128 {
                    &[(&d_scratch_sk1, "sk1_tight"), (&d_scratch_ample, "ample")]
                } else {
                    &[(&d_scratch_ample, "ample")]
                };
                for &(scratch_buf, sc_tag) in scratch_modes {
                    for &base_mode in &[0i32, 1i32] {
                        let out_bytes = if base_mode == 0 { m * rows * 2 } else { m * rows * 4 };
                        let d_swz = DeviceBuffer::alloc(&ctx, out_bytes)?;
                        let d_noswz = DeviceBuffer::alloc(&ctx, out_bytes)?;

                        unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };
                        d_swz.zero()?;
                        lin.launch_prequant_w4a4(
                            &kernels, &stream, d_xbf.ptr(), 0, 0, d_swz.ptr(), m, base_mode, 0.0, 0,
                            allow_w4a4, Some((scratch_buf.ptr(), scratch_buf.len())),
                        )?;

                        unsafe { std::env::set_var("LUNATIC_NO_L2_SWIZZLE", "1") };
                        d_noswz.zero()?;
                        lin.launch_prequant_w4a4(
                            &kernels, &stream, d_xbf.ptr(), 0, 0, d_noswz.ptr(), m, base_mode, 0.0, 0,
                            allow_w4a4, Some((scratch_buf.ptr(), scratch_buf.len())),
                        )?;
                        unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };
                        stream.synchronize()?;

                        let mut b_swz = vec![0u8; out_bytes];
                        let mut b_noswz = vec![0u8; out_bytes];
                        d_swz.read(0, &mut b_swz)?;
                        d_noswz.read(0, &mut b_noswz)?;
                        assert_eq!(
                            b_swz, b_noswz,
                            "{label} allow_w4a4={allow_w4a4} ({sc_tag}) swizzled vs unswizzled mismatch at M={m} N={rows} K={cols} base_mode={base_mode}"
                        );

                        // Sampled CPU oracle cosine parity (> 0.995).
                        let sample_rows = [0usize, 1, 127, m / 2, m - 1];
                        let mut ref_all = Vec::with_capacity(sample_rows.len() * rows);
                        let mut got_all = Vec::with_capacity(sample_rows.len() * rows);
                        for &r in &sample_rows {
                            let mut y_ref = gemv_ref_f32(
                                e.canonical,
                                sc.codes(e),
                                sc.params(e),
                                rows as u64,
                                cols as u64,
                                &x_f32[r * cols..(r + 1) * cols],
                            );
                            for v in &mut y_ref {
                                *v *= tsc;
                            }
                            ref_all.extend_from_slice(&y_ref);
                            if base_mode == 0 {
                                let u16s: &[u16] = bytemuck::cast_slice(&b_swz);
                                for &bits in &u16s[r * rows..(r + 1) * rows] {
                                    got_all.push(bf16::from_bits(bits).to_f32());
                                }
                            } else {
                                let f32s: &[f32] = bytemuck::cast_slice(&b_swz);
                                got_all.extend_from_slice(&f32s[r * rows..(r + 1) * rows]);
                            }
                        }
                        let cos = cosine_sim(&got_all, &ref_all);
                        assert!(
                            cos > 0.995,
                            "{label} allow_w4a4={allow_w4a4} CPU oracle cosine={cos:.6} <= 0.995 at M={m} N={rows} K={cols} base_mode={base_mode}"
                        );
                    }
                }
            }
        }
    }

    // 3. Timed pure-GEMM TFLOPS probe (`cudaEvent`) on full Glimmer `ffn_down` `[M=4096, N=6656, K=19968]`
    //    and fused `ffn_gu` `[M=4096, N=39936, K=6656]` comparing `LUNATIC_NO_L2_SWIZZLE=1` vs swizzled default.
    let mut ffn_down_tflops = [0.0f64; 2];
    for &(label, rows, cols) in &[
        ("ffn_down", 6656usize, 19968usize),
        ("ffn_gu", 39936usize, 6656usize),
    ] {
        let m = 4096usize;
        let gp = tmp.path().join(format!("bench_{label}_{rows}x{cols}.gguf"));
        let sp = tmp.path().join(format!("bench_{label}_{rows}x{cols}.qsc"));
        let raw = fast_nvfp4_blocks((rows * cols) / 64, (rows * 173 + cols) as u64 + 0x5446_4C50);
        make_gguf(
            &gp,
            &[("w.weight", &[cols as u64, rows as u64], ggml_type_id(Canonical::Nvfp4), raw)],
        );
        let g = gguf::Gguf::open(&gp)?;
        sidecar::build(&g, &sp, 4096)?;
        let sc = sidecar::Sidecar::open(&sp)?;
        let mut lin = QscLinear::upload_full(&ctx, &sc, "w.weight", Some(tsc), false)?;
        assert!(lin.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?);

        let x_bf: Vec<u16> = (0..m * cols)
            .map(|i| {
                let v = (((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0;
                bf16::from_f32(v).to_bits()
            })
            .collect();
        let d_xbf = DeviceBuffer::alloc(&ctx, x_bf.len() * 2)?;
        d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;

        let m_pad8 = (m + 7) & !7;
        let w4a4_x_need = ((m_pad8 * (cols / 2) + 255) & !255) + ((m_pad8 * (cols / 16) + m_pad8 * 4 + 255) & !255);
        let d_scratch = DeviceBuffer::alloc(&ctx, w4a4_x_need + 4096)?;
        let d_out_swz = DeviceBuffer::alloc(&ctx, m * rows * 4)?;
        let d_out_noswz = DeviceBuffer::alloc(&ctx, m * rows * 4)?;

        // Populate pre-quantized NVFP4 X once, then benchmark pure W4A4 128x128 GEMM (`x_bf16_ptr = u64::MAX`).
        lin.launch_prequant_w4a4(
            &kernels, &stream, d_xbf.ptr(), 0, 0, d_out_swz.ptr(), m, 0, 0.0, 0, true,
            Some((d_scratch.ptr(), d_scratch.len())),
        )?;
        stream.synchronize()?;

        let flops = 2.0 * (m as f64) * (rows as f64) * (cols as f64);
        let iters = 20usize;
        for &(ep_mode, ep_tag, out_bytes) in &[(0i32, "BF16", m * rows * 2), (1i32, "FP32", m * rows * 4)] {
            let mut tflops = [0.0f64; 2];
            let mut ms_per = [0.0f64; 2];
            for (idx, &(no_swz, d_out)) in [(true, &d_out_noswz), (false, &d_out_swz)].iter().enumerate() {
                if no_swz {
                    unsafe { std::env::set_var("LUNATIC_NO_L2_SWIZZLE", "1") };
                } else {
                    unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };
                }
                for _ in 0..5 {
                    lin.launch_prequant_w4a4(
                        &kernels, &stream, u64::MAX, 0, 0, d_out.ptr(), m, ep_mode, 0.0, 0, true,
                        Some((d_scratch.ptr(), d_scratch.len())),
                    )?;
                }
                stream.synchronize()?;
                let ev_start = cuda::runtime::Event::new_timed(&ctx)?;
                let ev_end = cuda::runtime::Event::new_timed(&ctx)?;
                ev_start.record(&stream)?;
                for _ in 0..iters {
                    lin.launch_prequant_w4a4(
                        &kernels, &stream, u64::MAX, 0, 0, d_out.ptr(), m, ep_mode, 0.0, 0, true,
                        Some((d_scratch.ptr(), d_scratch.len())),
                    )?;
                }
                ev_end.record(&stream)?;
                ev_end.synchronize()?;
                let avg_ms = (ev_end.elapsed_ms(&ev_start)? as f64) / (iters as f64);
                ms_per[idx] = avg_ms;
                tflops[idx] = flops / (avg_ms * 1e-3) / 1e12;
            }
            unsafe { std::env::remove_var("LUNATIC_NO_L2_SWIZZLE") };

            let mut b_swz = vec![0u8; out_bytes];
            let mut b_noswz = vec![0u8; out_bytes];
            d_out_swz.read(0, &mut b_swz)?;
            d_out_noswz.read(0, &mut b_noswz)?;
            assert_eq!(b_swz, b_noswz, "bench {label} ({ep_tag}) [M={m}, N={rows}, K={cols}] bit-exact mismatch");
            eprintln!(
                "[W4A4-128x128-BENCH] {label} ({ep_tag}) [M={m}, N={rows}, K={cols}]: LUNATIC_NO_L2_SWIZZLE=1 {:.3} ms ({:.1} TFLOPS) -> swizzled {:.3} ms ({:.1} TFLOPS, {:.2}x)",
                ms_per[0],
                tflops[0],
                ms_per[1],
                tflops[1],
                tflops[1] / tflops[0].max(1e-9),
            );
            if label == "ffn_down" && ep_mode == 0 {
                ffn_down_tflops = tflops;
            }
        }

        // Also log pure-GEMM `MXFP8` (`qsc_gemm_mxfp8_w8a8_rep_128x128_sm120`) L2 swizzle speedup on `ffn_down`.
        if label == "ffn_down" {
            let mx_fp8_bytes = (m_pad8 * cols + 255) & !255;
            let mx_ue8_bytes = (m_pad8 * (cols / 16) + 255) & !255;
            let mx_x_need = mx_fp8_bytes + mx_ue8_bytes;
            let n_tiles16 = rows / 16;
            let n_b64 = cols / 64;
            let mx_w_fp8 = (n_tiles16 * n_b64 * 1024 + 255) & !255;
            let mx_ws_ue8 = (n_tiles16 * n_b64 * 64 + 255) & !255;
            let d_mx_buf = DeviceBuffer::alloc(&ctx, mx_x_need + mx_w_fp8 + mx_ws_ue8)?;
            let x_fp8_ptr = d_mx_buf.ptr();
            let x_ue8_ptr = x_fp8_ptr + mx_fp8_bytes as u64;
            let w_fp8_ptr = x_fp8_ptr + mx_x_need as u64;
            let ws_ue8_ptr = w_fp8_ptr + mx_w_fp8 as u64;

            let mut qa = cuda::params::QscQuantXArgs {
                x_bf16: d_xbf.ptr(),
                x_q8: x_fp8_ptr,
                x_ds: x_ue8_ptr,
                rows: m as i32,
                cols: cols as i32,
            };
            unsafe {
                kernels.launch(
                    "qsc_quant_x_mxfp8_sm120",
                    &LaunchConfig::new([m_pad8 as u32, 1, 1], [512, 1, 1], &stream),
                    &mut qa,
                )?;
            }
            let mut ua = cuda::params::QscLinearArgs {
                codes: lin.codes.ptr(),
                params: lin.params.as_ref().map_or(0, DeviceBuffer::ptr),
                x: w_fp8_ptr,
                x_q8_ds: ws_ue8_ptr,
                tensor_sc: lin.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                out: 0,
                m: m as i32,
                n: rows as i32,
                k: cols as i32,
                fmt: lin.fmt,
                mode: 0,
                softcap: 0.0,
                unpadded_n: 0,
                x_is_q8: 0,
            };
            unsafe {
                kernels.launch(
                    "qsc_unpack_w_nvfp4_to_mxfp8_sm120",
                    &LaunchConfig::new([n_b64 as u32, (n_tiles16 as u32).div_ceil(8), 1], [256, 1, 1], &stream),
                    &mut ua,
                )?;
            }
            stream.synchronize()?;

            let gm = (m as u32).div_ceil(128);
            let gn = (rows as u32).div_ceil(128);
            let mut mx_tf = [0.0f64; 2];
            let mut mx_ms = [0.0f64; 2];
            for (idx, &(swz_bit, d_out)) in [(0i32, &d_out_noswz), (0x10000i32, &d_out_swz)].iter().enumerate() {
                let mut ga = ua;
                ga.codes = w_fp8_ptr;
                ga.params = ws_ue8_ptr;
                ga.x = x_fp8_ptr;
                ga.x_q8_ds = x_ue8_ptr;
                ga.out = d_out.ptr();
                ga.mode = (1 << 8) | swz_bit;
                for _ in 0..5 {
                    unsafe {
                        kernels.launch(
                            "qsc_gemm_mxfp8_w8a8_rep_128x128_sm120",
                            &LaunchConfig::new([gm, gn, 1], [256, 1, 1], &stream),
                            &mut ga,
                        )?;
                    }
                }
                stream.synchronize()?;
                let ev_start = cuda::runtime::Event::new_timed(&ctx)?;
                let ev_end = cuda::runtime::Event::new_timed(&ctx)?;
                ev_start.record(&stream)?;
                for _ in 0..iters {
                    unsafe {
                        kernels.launch(
                            "qsc_gemm_mxfp8_w8a8_rep_128x128_sm120",
                            &LaunchConfig::new([gm, gn, 1], [256, 1, 1], &stream),
                            &mut ga,
                        )?;
                    }
                }
                ev_end.record(&stream)?;
                ev_end.synchronize()?;
                let avg_ms = (ev_end.elapsed_ms(&ev_start)? as f64) / (iters as f64);
                mx_ms[idx] = avg_ms;
                mx_tf[idx] = flops / (avg_ms * 1e-3) / 1e12;
            }
            let mut mx_b0 = vec![0u8; m * rows * 2];
            let mut mx_b1 = vec![0u8; m * rows * 2];
            d_out_noswz.read(0, &mut mx_b0)?;
            d_out_swz.read(0, &mut mx_b1)?;
            assert_eq!(mx_b0, mx_b1, "MXFP8 bench ffn_down BF16 bit-exact mismatch");
            eprintln!(
                "[MXFP8-128x128-BENCH] ffn_down (BF16) [M={m}, N={rows}, K={cols}]: LUNATIC_NO_L2_SWIZZLE=1 {:.3} ms ({:.1} TFLOPS) -> swizzled {:.3} ms ({:.1} TFLOPS, {:.2}x)",
                mx_ms[0],
                mx_tf[0],
                mx_ms[1],
                mx_tf[1],
                mx_tf[1] / mx_tf[0].max(1e-9),
            );
        }
    }
    if sm == Sm::Sm121a {
        assert!(
            ffn_down_tflops[1] > ffn_down_tflops[0] * 1.10,
            "expected GB10 L2 Group-M swizzle speedup > 1.10x on ffn_down [4096, 6656, 19968], got {:.1} vs {:.1} TFLOPS",
            ffn_down_tflops[1],
            ffn_down_tflops[0],
        );
    }

    Ok(())
}



/// The coalesced `_m{8,16,32}_tc` kernels (`qsc_gemm_imma32_coal_m_impl`) accept deterministic
/// Split-K through `mode >> 16` and write one FP32 partial plane per `blockIdx.y`. Check that
/// `launch_verify_splitk` matches the split-free launch, is deterministic across runs, and works
/// for every split-capable canonical format (the RTX 3090 Glimmer `Q8_0` TP path uses this).
#[test]
fn qsc_coal_m_splitk_parity_and_determinism() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev_idx: usize = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dev = Device::get(dev_idx)?;
    if !dev.sm()?.has_imma_s8() {
        return Ok(());
    }
    let ctx = Context::primary(&dev)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = Stream::new(&ctx, 0)?;
    let tmp = tempfile::tempdir()?;
    let partials = DeviceBuffer::alloc(&ctx, 16 << 20)?;

    let fmts = [
        Canonical::Q8,
        Canonical::Q4K,
        Canonical::Q6K,
        Canonical::Iq4Xs,
        Canonical::Iq3S,
        Canonical::Q4_0,
        Canonical::Iq2Xxs,
    ];
    let cases = [(4usize, 256usize, 1024usize), (5, 256, 1024), (7, 256, 1024), (8, 256, 1024), (9, 256, 1024), (16, 256, 1024)];
    for (fi, &fmt) in fmts.iter().enumerate() {
        for &(m, n, k) in &cases {
            let gguf_path = tmp.path().join(format!("coal_{fi}_{m}.gguf"));
            let qsc_path = tmp.path().join(format!("coal_{fi}_{m}.qsc"));
            let nb = (n * k) / fmt.ggml().block_elems() as usize;
            let raw = finite_quant_blocks(fmt, nb, (fi as u64 + 5) * 173 + (m * 13) as u64);
            make_gguf(&gguf_path, &[("w.weight", &[k as u64, n as u64], ggml_type_id(fmt), raw)]);
            let g = gguf::Gguf::open(&gguf_path)?;
            sidecar::build(&g, &qsc_path, 4096)?;
            let sc = sidecar::Sidecar::open(&qsc_path)?;
            let lin = QscLinear::upload_full(&ctx, &sc, "w.weight", None, false)?;
            assert!(
                lin.verify_splitk_kernel(m).is_some(),
                "fmt={fmt:?} m={m} has no split-capable verify kernel"
            );

            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i.wrapping_mul(1103515245).wrapping_add(7777 + fi)) >> 16) & 0x7FFF) as f32 / 16384.0 - 1.0)
                .collect();
            let mut x_q8 = vec![0i8; m * k];
            let mut x_ds = vec![[0.0f32; 2]; m * (k / 16)];
            for t in 0..m {
                for b32 in 0..(k / 32) {
                    let base = t * k + b32 * 32;
                    let amax = x_f32[base..base + 32].iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let d = amax * (1.0 / 127.0);
                    let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                    let (mut s0, mut s1) = (0i32, 0i32);
                    for j in 0..16 {
                        let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        x_q8[base + j] = q;
                        s0 += q as i32;
                    }
                    for j in 16..32 {
                        let q = (x_f32[base + j] * inv).round().clamp(-127.0, 127.0) as i8;
                        x_q8[base + j] = q;
                        s1 += q as i32;
                    }
                    x_ds[t * (k / 16) + b32 * 2] = [d, d * s0 as f32];
                    x_ds[t * (k / 16) + b32 * 2 + 1] = [d, d * s1 as f32];
                }
            }
            let d_x_q8 = DeviceBuffer::alloc(&ctx, x_q8.len())?;
            let d_x_ds = DeviceBuffer::alloc(&ctx, x_ds.len() * 8)?;
            let d_ref = DeviceBuffer::alloc(&ctx, m * n * 4)?;
            let d_out = DeviceBuffer::alloc(&ctx, m * n * 4)?;
            d_x_q8.write(0, bytemuck::cast_slice(&x_q8))?;
            d_x_ds.write(0, bytemuck::cast_slice(&x_ds))?;
            lin.launch_prequant(&kernels, &stream, 0, d_x_q8.ptr(), d_x_ds.ptr(), d_ref.ptr(), m, 1, 0.0, 0)?;
            stream.synchronize()?;
            let mut reference = vec![0.0f32; m * n];
            d_ref.read(0, bytemuck::cast_slice_mut(&mut reference))?;

            for split in [2usize, 4, 7] {
                let mut first = vec![0.0f32; m * n];
                for attempt in 0..2 {
                    d_out.write(0, bytemuck::cast_slice(&vec![0.0f32; m * n]))?;
                    let launched = lin.launch_verify_splitk(
                        &kernels, &stream, d_x_q8.ptr(), d_x_ds.ptr(), d_out.ptr(), 1,
                        partials.ptr(), m, split,
                    )?;
                    assert!(launched, "fmt={fmt:?} m={m} split={split} did not launch");
                    stream.synchronize()?;
                    let mut got = vec![0.0f32; m * n];
                    d_out.read(0, bytemuck::cast_slice_mut(&mut got))?;
                    if attempt == 0 {
                        first = got;
                    } else {
                        assert_eq!(first, got, "fmt={fmt:?} m={m} split={split} is not deterministic");
                    }
                }
                let mut max_err = 0.0f32;
                let mut rms = 0.0f64;
                for (a, b) in reference.iter().zip(&first) {
                    max_err = max_err.max((a - b).abs());
                    rms += (*a as f64).powi(2);
                }
                let rms = (rms / (m * n) as f64).sqrt() as f32;
                let rel = max_err / rms.max(1e-3);
                assert!(
                    rel < 1.0e-4,
                    "coal_m splitk parity FAIL fmt={fmt:?} m={m} n={n} k={k} split={split}: max_err={max_err:.6} rms={rms:.4} rel={rel:.6}"
                );
            }
        }
    }
    Ok(())
}

/// Dense `Q8_0` W8A8 prefill GEMM rate (`TOPS`) on the local GPU at the Qwen4-35B GDN / MoE / head shapes.
/// `cargo test --release --no-default-features --features cuda -p cuda --test qsc_parity q8_dense_prefill_gemm_bench -- --ignored --nocapture`
#[test]
#[ignore = "micro-benchmark"]
fn q8_dense_prefill_gemm_bench() -> Result<()> {
    if !has_cuda_gpu() {
        eprintln!("skipping q8 dense bench: no CUDA GPU");
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    for (rows, cols) in [(12288usize, 2048usize), (2048usize, 4096usize), (256usize, 8192usize), (520usize, 8192usize)] {
        let nb = cols / 32;
        let mut codes_b = vec![0u8; rows * nb * 32];
        let mut params_b = vec![0u8; rows * nb * 2];
        let mut rng: u64 = 0x517cc1b727220a95;
        for i in 0..codes_b.len() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            codes_b[i] = (rng >> 33) as u8;
        }
        for b in 0..(rows * nb) {
            let d_bits = half::f16::from_f32(0.01 + (b % 7) as f32 * 0.002).to_bits().to_le_bytes();
            params_b[b * 2..b * 2 + 2].copy_from_slice(&d_bits);
        }
        let lin = QscLinear::from_host_streams(&ctx, Canonical::Q8, &codes_b, &params_b, rows, cols, None)?;
        for m in [2048usize, 4096usize] {
            let d_xbf = DeviceBuffer::alloc(&ctx, m * cols * 2)?;
            let d_xq8 = DeviceBuffer::alloc(&ctx, m * cols)?;
            let d_xds = DeviceBuffer::alloc(&ctx, m * (cols / 16) * 8)?;
            let d_out = DeviceBuffer::alloc(&ctx, m * rows * 4)?;
            let mut x_bf = vec![0u16; m * cols];
            for t in 0..m {
                for c in 0..cols {
                    x_bf[t * cols + c] = bf16::from_f32((((t * 53 + c * 17) as f32) * 0.031).sin() * 1.25).to_bits();
                }
            }
            d_xbf.write(0, bytemuck::cast_slice(&x_bf))?;
            let mut qa = cuda::params::QscQuantXArgs {
                x_bf16: d_xbf.ptr(),
                x_q8: d_xq8.ptr(),
                x_ds: d_xds.ptr(),
                rows: m as i32,
                cols: cols as i32,
            };
            unsafe {
                kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &stream), &mut qa)?;
            }
            for _ in 0..2 {
                lin.launch_prequant_ex(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_out.ptr(), m, 0, 0.0, 0, None)?;
            }
            stream.synchronize()?;
            let e0 = cuda::runtime::Event::new_timed(&ctx)?;
            e0.record(&stream)?;
            for _ in 0..5 {
                lin.launch_prequant_ex(&kernels, &stream, d_xbf.ptr(), d_xq8.ptr(), d_xds.ptr(), d_out.ptr(), m, 0, 0.0, 0, None)?;
            }
            let e1 = cuda::runtime::Event::new_timed(&ctx)?;
            e1.record(&stream)?;
            stream.synchronize()?;
            let ms = (e1.elapsed_ms(&e0)? / 5.0) as f64;
            let tops = 2.0 * m as f64 * rows as f64 * cols as f64 / (ms * 1e-3) / 1e12;
            let gbs = (rows * cols + m * cols) as f64 / (ms * 1e-3) / 1e9;
            println!(
                "Q8 dense [{rows}x{cols}] m={m}: {ms:.3} ms = {tops:.1} TOPS, weight+act {gbs:.0} GB/s"
            );
        }
    }
    Ok(())
}

#[test]
fn qsc_apply_presence_penalty_f32_matches_cpu_across_tp_shards() -> Result<()> {
    if cuda::runtime::init().is_err() || Device::count().unwrap_or(0) == 0 {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let sm = Sm::from_cc(dev.compute_capability()?);
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let vocab = 1024usize;
    let penalty = 1.5f32;
    let base: Vec<f32> = (0..vocab).map(|i| ((i as f32) * 0.037).sin() * 4.0).collect();
    let seen_raw = [0u32, 7, 255, 256, 511, 512, 777, 1023, 7, 512];
    let mut pp = model::sample::PresencePenalty::new(penalty, vocab);
    for &id in &seen_raw {
        pp.record(id);
    }
    let mut cpu_ref = base.clone();
    pp.apply_f32(&mut cpu_ref);

    let d_seen = DeviceBuffer::alloc(&ctx, pp.seen_ids().len() * 4)?;
    d_seen.write(0, bytemuck::cast_slice(pp.seen_ids()))?;

    // Check TP=1 (full vocab) and TP=4 (4 disjoint 256-row shards)
    for (v_off, v_len) in [(0usize, vocab), (0, 256), (256, 256), (512, 256), (768, 256)] {
        let d_logits = DeviceBuffer::alloc(&ctx, v_len * 4)?;
        d_logits.write(0, bytemuck::cast_slice(&base[v_off..v_off + v_len]))?;
        let mut pa = cuda::params::QscPresencePenaltyArgs {
            logits: d_logits.ptr(),
            seen_ids: d_seen.ptr(),
            n_seen: pp.seen_ids().len() as i32,
            vocab_offset: v_off as i32,
            local_vocab: v_len as i32,
            penalty,
        };
        unsafe {
            kernels.launch(
                "qsc_apply_presence_penalty_f32",
                &LaunchConfig::new([(pp.seen_ids().len() as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream),
                &mut pa,
            )?;
        }
        stream.synchronize()?;
        let mut got = vec![0.0f32; v_len];
        d_logits.read(0, bytemuck::cast_slice_mut(&mut got))?;
        assert_eq!(got, &cpu_ref[v_off..v_off + v_len], "shard [{v_off}..+{v_len}] mismatch");
    }
    Ok(())
}
