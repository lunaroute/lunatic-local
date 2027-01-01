#![cfg(all(feature = "metal", target_os = "macos"))]
//! Stock vs Apple10+ NAX Qwen3.5 prefill-attention parity on real text.
//!
//! Q35_MODEL=<gguf> Q35_QSC=<qsc> [Q35_N=32768] [Q35_NEW=32]
//! [Q35_TEXT_FILE=frozen.txt] \
//!   cargo test --release --locked --features metal -p model \
//!     --test q35_prefill_nax_parity -- --ignored --nocapture
use anyhow::Result;
use gguf::Gguf;
use model::config::Config;
use model::gpu::GpuDecode;
use model::gpu_prefill::GpuPrefill;
use sidecar::Sidecar;
use tokenizer::Tokenizer;
use vk::Gpu;

fn engine(g: &Gguf, sc: &Sidecar, cfg: &Config, gpu: &Gpu, nax: &str) -> Result<(GpuDecode, GpuPrefill)> {
    let dec = GpuDecode::new(g, cfg, sc, gpu, 131072)?;
    // SAFETY: single-threaded test; the NAX pipes are selected when GpuPrefill builds its pipes.
    unsafe {
        std::env::set_var("LUNATIC_ATTN_NAX", nax);
    }
    let pf = GpuPrefill::new(&dec, g, sc, gpu, 512)?;
    Ok((dec, pf))
}

fn tokens_for(g: &Gguf, n: usize) -> Result<Vec<u32>> {
    if let Ok(path) = std::env::var("Q35_TEXT_FILE") {
        let text = std::fs::read_to_string(path)?;
        let tok = Tokenizer::from_gguf(g)?;
        let mut ids = tok.encode(&text)?;
        assert!(!ids.is_empty(), "frozen text has no tokens");
        while ids.len() < n {
            let copy = ids.clone();
            ids.extend_from_slice(&copy);
        }
        ids.truncate(n);
        Ok(ids)
    } else {
        Ok((0..n).map(|i| 1 + ((i * 7 + 3) % 1000) as u32).collect())
    }
}

#[test]
#[ignore = "needs Q35_MODEL/Q35_QSC"]
fn q35_prefill_nax_matches_stock() -> Result<()> {
    let model = std::env::var("Q35_MODEL")?;
    let qsc = std::env::var("Q35_QSC")?;
    let n: usize = std::env::var("Q35_N").ok().and_then(|v| v.parse().ok()).unwrap_or(32768);
    let new_tokens: usize = std::env::var("Q35_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let gpu = Gpu::new()?;
    let g = Gguf::open(std::path::Path::new(&model))?;
    let cfg = Config::from_gguf(&g)?;
    let sc = Sidecar::open(std::path::Path::new(&qsc))?;
    let tokens = tokens_for(&g, n)?;

    let (stock, pf_stock) = engine(&g, &sc, &cfg, &gpu, "0")?;
    let (nax, pf_nax) = engine(&g, &sc, &cfg, &gpu, "1")?;

    let (a, _) = pf_stock.run_logits(&stock, &gpu, &g, &tokens, 0)?;
    let (b, _) = pf_nax.run_logits(&nax, &gpu, &g, &tokens, 0)?;
    assert_eq!(a.len(), b.len());
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    let mut max_abs = 0f32;
    let mut sum_abs = 0f64;
    let mut arg_a = (0usize, f32::NEG_INFINITY);
    let mut arg_b = (0usize, f32::NEG_INFINITY);
    for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
        max_abs = max_abs.max((x - y).abs());
        sum_abs += (x - y).abs() as f64;
        if x > arg_a.1 { arg_a = (i, x); }
        if y > arg_b.1 { arg_b = (i, y); }
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    println!(
        "prefill logits N={n}: cos={cos:.9} max_abs={max_abs:.6} mean_abs={:.8} argmax={} / {}",
        sum_abs / a.len() as f64,
        arg_a.0,
        arg_b.0
    );

    let (mut tok_a, _) = pf_stock.run(&stock, &gpu, &g, &tokens, 0)?;
    let (mut tok_b, _) = pf_nax.run(&nax, &gpu, &g, &tokens, 0)?;
    let mut mismatches = 0usize;
    for i in 0..new_tokens {
        if tok_a != tok_b {
            mismatches += 1;
            if mismatches == 1 {
                println!("first teacher-forced divergence at generated token {i}: stock={tok_a} nax={tok_b}");
            }
        }
        let pos = (n + i) as u32;
        let (a_next, _) = stock.step(&gpu, &g, tok_a, pos)?;
        let (b_next, _) = nax.step(&gpu, &g, tok_a, pos)?;
        tok_a = a_next;
        tok_b = b_next;
    }
    println!("teacher-forced next-token mismatches: {mismatches}/{new_tokens}");

    let (mut free_a, _) = pf_stock.run(&stock, &gpu, &g, &tokens, 0)?;
    let (mut free_b, _) = pf_nax.run(&nax, &gpu, &g, &tokens, 0)?;
    let mut free_mismatches = 0usize;
    for i in 0..new_tokens {
        if free_a != free_b {
            free_mismatches += 1;
            if free_mismatches == 1 {
                println!("first free-running divergence at generated token {i}: stock={free_a} nax={free_b}");
            }
        }
        let pos = (n + i) as u32;
        free_a = stock.step(&gpu, &g, free_a, pos)?.0;
        free_b = nax.step(&gpu, &g, free_b, pos)?.0;
    }
    println!("free-running greedy mismatches: {free_mismatches}/{new_tokens}");

    assert_eq!(arg_a.0, arg_b.0, "prefill argmax differs");
    assert_eq!(mismatches, 0, "teacher-forced greedy tokens differ");
    assert_eq!(free_mismatches, 0, "free-running greedy tokens differ");
    assert!(cos > 0.99999, "prefill logits cosine too low: {cos}");
    Ok(())
}
