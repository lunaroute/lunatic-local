#![cfg(all(feature = "vulkan", not(target_os = "macos")))]
//! Synthetic tiny Muse Glimmer GGUF + `.qsc` sidecar exercising `GlimmerGpu`'s Vulkan decode,
//! prefill (`gemm_kq_wmma`) and `verify_block8`/`verify_block16` paths for Q8_0 and IQ4_XS weights
//! against the FP32 CPU oracle (`GlimmerCpu`).
use gguf::Gguf;
use model::glimmer_gpu::GlimmerGpu;
use model::glimmer_vk::{GlimmerConfig, GlimmerCpu};
use std::path::Path;
use vk::Gpu;

fn put_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_u64(v: &mut Vec<u8>, x: u64) { v.extend_from_slice(&x.to_le_bytes()); }
fn put_str(v: &mut Vec<u8>, s: &str) { put_u64(v, s.len() as u64); v.extend_from_slice(s.as_bytes()); }
fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) { put_str(v, k); put_u32(v, 8); put_str(v, val); }
fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) { put_str(v, k); put_u32(v, 4); put_u32(v, val); }
fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) { put_str(v, k); put_u32(v, 6); v.extend_from_slice(&val.to_le_bytes()); }
fn put_kv_bool_arr(v: &mut Vec<u8>, k: &str, vals: &[bool]) {
    put_str(v, k); put_u32(v, 9); put_u32(v, 7); put_u64(v, vals.len() as u64);
    for &b in vals { v.push(u8::from(b)); }
}

struct TensorDef { name: String, dims: Vec<u64>, ty: u32, bytes: Vec<u8> }

fn write_gguf(path: &Path, kvs: &[u8], n_kv: u64, tensors: &[TensorDef]) -> anyhow::Result<()> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, tensors.len() as u64);
    put_u64(&mut hdr, n_kv);
    hdr.extend_from_slice(kvs);
    let mut cur_off = 0u64;
    for t in tensors {
        put_str(&mut hdr, &t.name);
        put_u32(&mut hdr, t.dims.len() as u32);
        for &d in &t.dims { put_u64(&mut hdr, d); }
        put_u32(&mut hdr, t.ty);
        put_u64(&mut hdr, cur_off);
        cur_off = (cur_off + t.bytes.len() as u64).next_multiple_of(32);
    }
    let data_start = hdr.len().next_multiple_of(32);
    hdr.resize(data_start, 0);
    let mut file_bytes = hdr;
    for t in tensors {
        file_bytes.extend_from_slice(&t.bytes);
        let pad = file_bytes.len().next_multiple_of(32) - file_bytes.len();
        file_bytes.resize(file_bytes.len() + pad, 0);
    }
    std::fs::write(path, file_bytes)?;
    Ok(())
}

fn gen_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n).map(|_| {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        (((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.05
    }).collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Q8_0 GGML block: 2-byte f16 scale + 32 signed codes (34 B / 32 weights).
fn q8_0_block(seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut b = vec![0u8; 34];
    b[0..2].copy_from_slice(&half::f16::from_f32(0.0078125).to_bits().to_le_bytes());
    for v in b[2..].iter_mut() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        *v = ((s >> 40) as i8 / 16) as u8;
    }
    b
}

/// IQ4_XS GGML block: `d f16 | u16 scales_h | u32 scales_l | 128 B qs` (136 B / 256 weights).
fn iq4xs_block(seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut b = vec![0u8; 136];
    b[0..2].copy_from_slice(&half::f16::from_f32(0.015625).to_bits().to_le_bytes());
    for v in b[2..8].iter_mut() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        *v = (s >> 40) as u8;
    }
    for v in b[8..].iter_mut() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        *v = (s >> 40) as u8;
    }
    b
}

const QUANT_Q8: u8 = 0;
const QUANT_IQ4XS: u8 = 1;

struct Dims { n_layer: usize, n_embd: usize, n_ff: usize, n_head: usize, n_kv: usize, hd: usize, vocab: usize }

fn build_toy_glimmer(path: &Path, quant: u8, d: &Dims) -> anyhow::Result<()> {
    let mut kv = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv { ($e:expr) => {{ $e; n_kv_cnt += 1; }}; }
    kv!(put_kv_str(&mut kv, "general.architecture", "muse-glimmer"));
    kv!(put_kv_str(&mut kv, "general.name", "Toy-Glimmer"));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.block_count", d.n_layer as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.embedding_length", d.n_embd as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.feed_forward_length", d.n_ff as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count", d.n_head as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.head_count_kv", d.n_kv as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.key_length", d.hd as u32));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.value_length", d.hd as u32));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.rope.freq_base_swa", 500000.0));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.logit_scale", 0.25));
    kv!(put_kv_f32(&mut kv, "muse-glimmer.final_logit_softcapping", 20.0));
    kv!(put_kv_u32(&mut kv, "muse-glimmer.attention.sliding_window", 16));
    kv!({
        let pat: Vec<bool> = (0..d.n_layer).map(|i| i % 2 == 0).collect();
        put_kv_bool_arr(&mut kv, "muse-glimmer.attention.sliding_window_pattern", &pat)
    });
    kv!(put_kv_u32(&mut kv, "muse-glimmer.context_length", 256));

    let mut tensors: Vec<TensorDef> = Vec::new();
    fn push_tensor(tensors: &mut Vec<TensorDef>, quant: u8, name: &str, dims: Vec<u64>, seed: u64) {
        let ne: usize = dims.iter().product::<u64>() as usize;
        let k = dims[0] as usize;
        if dims.len() == 2 && quant == QUANT_Q8 && k % 32 == 0 {
            let nb = ne / 32;
            let mut bytes = Vec::with_capacity(nb * 34);
            for blk in 0..nb { bytes.extend_from_slice(&q8_0_block(seed.wrapping_mul(131).wrapping_add(blk as u64))); }
            tensors.push(TensorDef { name: name.to_string(), dims, ty: 8, bytes });
        } else if dims.len() == 2 && quant == QUANT_IQ4XS && k % 256 == 0 {
            let nb = ne / 256;
            let mut bytes = Vec::with_capacity(nb * 136);
            for blk in 0..nb { bytes.extend_from_slice(&iq4xs_block(seed.wrapping_mul(131).wrapping_add(blk as u64))); }
            tensors.push(TensorDef { name: name.to_string(), dims, ty: 23, bytes });
        } else {
            tensors.push(TensorDef { name: name.to_string(), dims, ty: 0, bytes: f32_bytes(&gen_f32(ne, seed)) });
        }
    }
    let h = d.n_embd as u64;
    let qd = (d.n_head * d.hd) as u64;
    let kvd = (d.n_kv * d.hd) as u64;
    let ff = d.n_ff as u64;
    push_tensor(&mut tensors, quant, "token_embd.weight", vec![h, d.vocab as u64], 11);
    push_tensor(&mut tensors, quant, "output.weight", vec![h, d.vocab as u64], 12);
    push_tensor(&mut tensors, quant, "output_norm.weight", vec![h], 13);
    for l in 0..d.n_layer {
        let s = 100 + l as u64 * 40;
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_q.weight"), vec![h, qd], s + 1);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_k.weight"), vec![h, kvd], s + 2);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_v.weight"), vec![h, kvd], s + 3);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_gate.weight"), vec![h, qd], s + 4);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_output.weight"), vec![qd, h], s + 5);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_gate.weight"), vec![h, ff], s + 6);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_up.weight"), vec![h, ff], s + 7);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_down.weight"), vec![ff, h], s + 8);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_norm.weight"), vec![h], s + 9);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.post_attention_norm.weight"), vec![h], s + 10);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.ffn_norm.weight"), vec![h], s + 11);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.post_ffw_norm.weight"), vec![h], s + 12);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_q_norm.weight"), vec![d.hd as u64], s + 13);
        push_tensor(&mut tensors, quant, &format!("blk.{l}.attn_k_norm.weight"), vec![d.hd as u64], s + 14);
    }
    write_gguf(path, &kv, n_kv_cnt, &tensors)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    (dot / (na * nb).max(1e-30)) as f32
}

fn check_quant(quant: u8, label: &str) {
    let Ok(gpu) = Gpu::new() else { return };
    let dir = std::env::temp_dir().join(format!("lunatic-glimmer-toy-{label}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("toy.gguf");
    let qsc_path = dir.join("toy.qsc");
    let d = Dims { n_layer: 2, n_embd: 256, n_ff: 512, n_head: 4, n_kv: 1, hd: 128, vocab: 256 };
    build_toy_glimmer(&gguf_path, quant, &d).unwrap();
    let g = Gguf::open(&gguf_path).unwrap();
    sidecar::build(&g, &qsc_path, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&qsc_path).unwrap();
    let cfg = GlimmerConfig::from_gguf(&g).unwrap();

    // Deterministic token ids.
    let mut st = 0x1234_5678u64;
    let mut next = || { st ^= st >> 12; st ^= st << 25; st ^= st >> 27; (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as u32 % d.vocab as u32 };
    let prompt: Vec<u32> = (0..12).map(|_| next()).collect();
    let block: Vec<u32> = (0..16).map(|_| next()).collect();

    let mut cpu = GlimmerCpu::new(cfg.clone());
    let mut cpu_last = Vec::new();
    for &t in &prompt { cpu_last = cpu.step(&g, t).unwrap(); }

    // Prefill vs CPU oracle.
    let mut eng = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    let pre = eng.prefill(&g, &gpu, &prompt).unwrap().to_vec();
    let c_pre = cosine(&pre, &cpu_last);
    eprintln!("[{label}] prefill vs CPU cosine {c_pre:.6}, top {} vs {}", argmax(&pre), argmax(&cpu_last));
    assert!(c_pre > 0.98, "[{label}] prefill cosine {c_pre}");

    // Decode M=1 vs prefill (int8 activations both; GEMV vs WMMA accumulation order only).
    let mut eng_dec = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    let mut dec_last = Vec::new();
    for &t in &prompt { dec_last = eng_dec.step(&g, &gpu, t).unwrap().to_vec(); }
    let c_dec = cosine(&pre, &dec_last);
    eprintln!("[{label}] decode vs prefill cosine {c_dec:.6}");
    assert!(c_dec > 0.999, "[{label}] decode/prefill cosine {c_dec}");

    // verify_block{8,16}_greedy vs sequential decode: argmax must match wherever the decode
    // top-2 margin is not a near-tie (verify/attn op 2 and decode/attn op 0+3 accumulate in a
    // different order, so a sub-1% margin can flip; Q8_0/IQ4_XS are not bit-exact to decode).
    let check_verify = |w: usize, tokens: &[u32]| {
        let mut ev = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
        let pre_tokens = &prompt[..4];
        ev.prefill(&g, &gpu, pre_tokens).unwrap();
        let got: Vec<u32> = if w == 16 {
            let b: [u32; 16] = tokens.try_into().unwrap();
            ev.verify_block16_greedy(&g, &gpu, &b).unwrap().to_vec()
        } else {
            let b: [u32; 8] = tokens.try_into().unwrap();
            ev.verify_block8_greedy(&g, &gpu, &b).unwrap().to_vec()
        };
        let mut ed = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
        ed.prefill(&g, &gpu, pre_tokens).unwrap();
        let mut exact = 0;
        for (j, &t) in tokens.iter().enumerate() {
            let lg = ed.step(&g, &gpu, t).unwrap().to_vec();
            let mut srt = lg.clone();
            srt.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let gap = (srt[0] - srt[1]).abs();
            let scale = lg.iter().fold(0f32, |m, &v| m.max(v.abs())).max(1e-3);
            let ref_tok = argmax(&lg) as u32;
            if got[j] == ref_tok {
                exact += 1;
            } else {
                eprintln!("[{label}] verify{w} row {j}: {} vs decode {ref_tok}, gap {:.5} / scale {scale:.3} = {:.4}", got[j], gap, gap / scale);
                assert!(gap / scale < 0.01, "[{label}] verify{w} row {j} argmax mismatch above near-tie margin");
            }
        }
        eprintln!("[{label}] verify_block{w} vs decode: {exact}/{w} exact");
        assert!(exact >= w - 2, "[{label}] verify_block{w}: only {exact}/{w} exact");
    };
    check_verify(16, &block[..16]);
    check_verify(8, &block[..8]);

    let _ = std::fs::remove_dir_all(&dir);
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0)
}

#[test]
fn glimmer_gpu_q8_0_prefill_decode_verify() { check_quant(QUANT_Q8, "q8_0"); }

#[test]
fn glimmer_gpu_iq4xs_prefill_decode_verify() { check_quant(QUANT_IQ4XS, "iq4xs"); }

/// Verify a branching 8-node tree (with SWA wrap + KV compaction on a non-linear winning branch)
/// matches sequential `step_greedy` on every tree branch and follow-up steps.
#[test]
fn glimmer_gpu_tree_verify_and_compact_matches_decode() {
    let Ok(gpu) = Gpu::new() else { return };
    let dir = std::env::temp_dir().join(format!("lunatic-glimmer-tree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("toy.gguf");
    let qsc_path = dir.join("toy.qsc");
    let d = Dims { n_layer: 2, n_embd: 256, n_ff: 512, n_head: 4, n_kv: 1, hd: 128, vocab: 256 };
    build_toy_glimmer(&gguf_path, QUANT_Q8, &d).unwrap();
    let g = Gguf::open(&gguf_path).unwrap();
    sidecar::build(&g, &qsc_path, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&qsc_path).unwrap();
    let cfg = GlimmerConfig::from_gguf(&g).unwrap();

    // Prefix length 20 > n_swa (16) so SWA ring wraps across prefix + tree slots!
    let prefix: Vec<u32> = (0..20).map(|i| (i * 17 + 5) % d.vocab as u32).collect();

    // 8-node branching tree:
    //   0 (root, d=0)
    //   ├── 1 (d=1) ── 3 (d=2) ── 6 (d=3)
    //   │           └── 4 (d=2)
    //   └── 2 (d=1) ── 5 (d=2) ── 7 (d=3)
    let parents: [usize; 8] = [0, 0, 0, 1, 1, 2, 3, 5];
    let depths: [u8; 8] = [0, 1, 1, 2, 2, 2, 3, 3];
    let mut anc = [0u16; 8];
    for i in 0..8 {
        let mut m = 1u16 << i;
        let mut cur = i;
        while cur != 0 {
            cur = parents[cur];
            m |= 1u16 << cur;
        }
        anc[i] = m;
    }
    let toks: [u32; 8] = [10, 20, 30, 40, 50, 60, 70, 80];

    let mut eng_t = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    eng_t.prefill(&g, &gpu, &prefix).unwrap();
    let old_pos = eng_t.pos;
    let pred = eng_t.verify_tree8_greedy(&g, &gpu, &toks, &anc, &depths).unwrap();

    for node in 0..8 {
        let mut path = Vec::new();
        let mut cur = node;
        path.push(cur);
        while cur != 0 {
            cur = parents[cur];
            path.push(cur);
        }
        path.reverse();
        let mut eng_ref = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
        eng_ref.prefill(&g, &gpu, &prefix).unwrap();
        let mut last_pred = 0u32;
        for &n_idx in &path {
            last_pred = eng_ref.step_greedy(&g, &gpu, toks[n_idx]).unwrap();
        }
        assert_eq!(pred[node], last_pred, "tree node {node} (path {path:?}) mismatch vs sequential decode");
    }

    // Compact the NON-LINEAR side branch [0, 2, 5, 7] and verify 4 follow-up decode steps match cold decode!
    let win_path = [0usize, 2, 5, 7];
    let win_inputs: Vec<u32> = win_path.iter().map(|&i| toks[i]).collect();
    eng_t.compact_tree_kv(&gpu, old_pos, &win_path, &win_inputs).unwrap();

    let mut eng_ref = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    eng_ref.prefill(&g, &gpu, &prefix).unwrap();
    for &tk in &win_inputs {
        eng_ref.step_greedy(&g, &gpu, tk).unwrap();
    }
    for extra in [91u32, 92, 93, 94] {
        let a = eng_t.step_greedy(&g, &gpu, extra).unwrap();
        let b = eng_ref.step_greedy(&g, &gpu, extra).unwrap();
        assert_eq!(a, b, "post-compaction follow-up token {extra} mismatch");
    }

    // Also verify a 16-node branching tree (`verify_tree16_greedy`) matches sequential decode!
    let p16: [usize; 16] = [0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let d16: [u8; 16]    = [0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,  4,  5];
    let mut anc16 = [0u16; 16];
    for i in 0..16 {
        let mut m = 1u16 << i;
        let mut cur = i;
        while cur != 0 { cur = p16[cur]; m |= 1u16 << cur; }
        anc16[i] = m;
    }
    let toks16: [u32; 16] = [11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111, 121, 131, 141, 151, 161];
    let mut eng16 = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    eng16.prefill(&g, &gpu, &prefix).unwrap();
    let pred16 = eng16.verify_tree16_greedy(&g, &gpu, &toks16, &anc16, &d16).unwrap();
    for node in [0usize, 2, 6, 10, 14, 15] {
        let mut path = Vec::new();
        let mut cur = node;
        path.push(cur);
        while cur != 0 { cur = p16[cur]; path.push(cur); }
        path.reverse();
        let mut eng_r = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
        eng_r.prefill(&g, &gpu, &prefix).unwrap();
        let mut lp = 0u32;
        for &n_idx in &path { lp = eng_r.step_greedy(&g, &gpu, toks16[n_idx]).unwrap(); }
        assert_eq!(pred16[node], lp, "16-node tree node {node} (path {path:?}) mismatch");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glimmer_gpu_kv_snapshot_round_trip() {
    let Ok(gpu) = Gpu::new() else { return };
    let dir = std::env::temp_dir().join(format!("lunatic-glimmer-kvsnap-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("toy.gguf");
    let qsc_path = dir.join("toy.qsc");
    let snap_path = dir.join("glimmer.kv");
    let d = Dims { n_layer: 2, n_embd: 256, n_ff: 512, n_head: 4, n_kv: 1, hd: 128, vocab: 256 };
    build_toy_glimmer(&gguf_path, QUANT_Q8, &d).unwrap();
    let g = Gguf::open(&gguf_path).unwrap();
    sidecar::build(&g, &qsc_path, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&qsc_path).unwrap();
    let cfg = GlimmerConfig::from_gguf(&g).unwrap();

    // Prefix length 36 (> n_swa=16) so both SWA ring wrap and Global KV are exercised.
    let p1: Vec<u32> = (0..36).map(|i| (i * 13 + 7) % d.vocab as u32).collect();
    let mut p2 = p1.clone();
    p2.extend_from_slice(&[19, 23, 29, 31, 37, 41]);

    let mut eng1 = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    eng1.set_kv_snapshot(Some(snap_path.clone()), &gguf_path);
    let _ = eng1.eval_logits(&g, &gpu, &p1).unwrap();
    assert!(eng1.save_kv_snapshot(&gpu, None).unwrap());
    let in_mem = eng1.eval_logits(&g, &gpu, &p2).unwrap();
    assert_eq!(eng1.last_prefix_report().restored_tokens, p1.len());
    drop(eng1);

    let mut eng2 = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    eng2.set_kv_snapshot(Some(snap_path.clone()), &gguf_path);
    assert!(eng2.restore_kv_snapshot(&gpu, &sc, None).unwrap());
    let restored = eng2.eval_logits(&g, &gpu, &p2).unwrap();
    assert_eq!(eng2.last_prefix_report().restored_tokens, p1.len());
    let max_diff = in_mem
        .iter()
        .zip(&restored)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "glimmer kv_snapshot vs in-memory max_diff={max_diff}");

    // Corrupt header byte -> ignored cleanly.
    let mut bad = std::fs::read(&snap_path).unwrap();
    bad[0] ^= 0xff;
    std::fs::write(&snap_path, &bad).unwrap();
    let mut eng3 = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    eng3.set_kv_snapshot(Some(snap_path), &gguf_path);
    assert!(!eng3.restore_kv_snapshot(&gpu, &sc, None).unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glimmer_gpu_eval_logits_batch_parity_and_invariance() {
    let Ok(gpu) = Gpu::new() else { return };
    let dir = std::env::temp_dir().join(format!("lunatic-glimmer-batch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("toy_batch.gguf");
    let qsc_path = dir.join("toy_batch.qsc");
    let d = Dims { n_layer: 2, n_embd: 256, n_ff: 512, n_head: 4, n_kv: 1, hd: 128, vocab: 256 };
    build_toy_glimmer(&gguf_path, QUANT_Q8, &d).unwrap();
    let g = Gguf::open(&gguf_path).unwrap();
    sidecar::build(&g, &qsc_path, 4096).unwrap();
    let sc = sidecar::Sidecar::open(&qsc_path).unwrap();
    let cfg = GlimmerConfig::from_gguf(&g).unwrap();

    // Prefix length 24 (> n_swa=16) so both SWA ring wrap and Global NoPE KV are exercised.
    let prefix: Vec<u32> = (0..24).map(|i| (i * 11 + 5) % d.vocab as u32).collect();
    let s0 = vec![10u32, 20, 30];
    let s1 = vec![40u32, 50, 60, 70, 80, 90, 100, 110, 120];
    let s2 = vec![13u32];
    let s3 = vec![77u32, 88, 99, 111, 122];
    let suffixes: Vec<&[u32]> = vec![&s0, &s1, &s2, &s3];

    // 1. Sequential reference
    let mut seq_ref = Vec::new();
    {
        let mut eng = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
        for suf in &suffixes {
            let mut full = prefix.clone();
            full.extend_from_slice(suf);
            eng.reset();
            seq_ref.push(eng.eval_logits(&g, &gpu, &full).unwrap());
        }
    }

    // 2. Segmented batch vs sequential parity (< 1e-3)
    let mut eng = GlimmerGpu::new(&g, &cfg, &sc, &gpu, 128).unwrap();
    let (fwd, cached_fwd) = eng.eval_logits_batch(&g, &gpu, &prefix, &suffixes).unwrap();
    assert_eq!(fwd.len(), suffixes.len());
    assert_eq!(cached_fwd, prefix.len() * suffixes.len());
    for (i, (got, want)) in fwd.iter().zip(&seq_ref).enumerate() {
        let max_diff = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "glimmer batch seg {i} vs sequential max_diff={max_diff}");
    }

    // 3. Order invariance (reversed suffix order -> 0.000000 delta)
    let rev_suffixes: Vec<&[u32]> = suffixes.iter().rev().copied().collect();
    let (rev, _) = eng.eval_logits_batch(&g, &gpu, &prefix, &rev_suffixes).unwrap();
    for (i, (a, b)) in fwd.iter().zip(rev.iter().rev()).enumerate() {
        let max_diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff == 0.0, "glimmer batch order invariance seg {i} max_diff={max_diff}");
    }

    // 4. Edge cases: Q=0, Q=1, empty prefix, empty suffix error, > ctx error
    let (empty_out, empty_c) = eng.eval_logits_batch(&g, &gpu, &prefix, &[]).unwrap();
    assert!(empty_out.is_empty() && empty_c == 0);
    let (q1_out, _) = eng.eval_logits_batch(&g, &gpu, &prefix, &[&s1]).unwrap();
    let q1_diff = q1_out[0].iter().zip(&seq_ref[1]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(q1_diff < 1e-3, "Q=1 diff={q1_diff}");
    let (no_pfx, _) = eng.eval_logits_batch(&g, &gpu, &[], &[&s0, &s1]).unwrap();
    assert_eq!(no_pfx.len(), 2);
    assert!(eng.eval_logits_batch(&g, &gpu, &prefix, &[&[]]).is_err());
    let huge = vec![1u32; 120];
    assert!(eng.eval_logits_batch(&g, &gpu, &prefix, &[&huge]).is_err());

    // 5. Follow-up eval_logits sharing prefix matches cold baseline
    let _ = eng.eval_logits_batch(&g, &gpu, &prefix, &suffixes).unwrap();
    let mut follow = prefix.clone();
    follow.extend_from_slice(&s3);
    let after = eng.eval_logits(&g, &gpu, &follow).unwrap();
    assert_eq!(eng.last_prefix_report().restored_tokens, prefix.len());
    let after_diff = after.iter().zip(&seq_ref[3]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(after_diff < 1e-3, "follow-up eval_logits diff={after_diff}");

    let _ = std::fs::remove_dir_all(&dir);
}
