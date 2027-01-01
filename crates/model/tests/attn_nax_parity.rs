#![cfg(all(feature = "metal", target_os = "macos"))]
//! Synthetic small-shape check of the M5+ NAX prefill kernel against stock.
use anyhow::Result;
use half::f16;
use kernels::{attn_nax_pipe, attn_pipe_pos, AttnPush};
use vk::{Gpu, Item};

fn fill(seed: &mut u32, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((*seed >> 8) & 0xFFFF) as f32 / 65535.0;
            (u - 0.5) * scale
        })
        .collect()
}

fn pack_h(vals: &[f32]) -> Vec<u32> {
    vals.chunks_exact(2)
        .map(|p| {
            let lo = f16::from_f32(p[0]).to_bits() as u32;
            let hi = f16::from_f32(p[1]).to_bits() as u32;
            lo | (hi << 16)
        })
        .collect()
}

fn max_err(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs())
        .fold(0f32, f32::max)
}

fn run_case(n_tok: u32, pos0: u32, n_heads: u32, n_kv: u32, ctx: u32) -> Result<()> {
    let hd = 256u32;
    let gpu = Gpu::new()?;
    let mut seed = 7u32;
    let a = fill(&mut seed, (n_tok * 2 * n_heads * hd) as usize, 2.0);
    let k = pack_h(&fill(&mut seed, (ctx * n_kv * hd) as usize, 1.0));
    let v = pack_h(&fill(&mut seed, (ctx * n_kv * hd) as usize, 1.0));
    let b_a = gpu.alloc((a.len() * 4) as u64)?;
    let b_k = gpu.alloc((k.len() * 4) as u64)?;
    let b_v = gpu.alloc((v.len() * 4) as u64)?;
    let b_dummy = gpu.alloc(4096)?;
    let b_out = gpu.alloc((n_tok * n_heads * hd * 2) as u64)?;
    let b_pos = gpu.alloc(4)?;
    gpu.write_buf(&b_a, bytemuck::cast_slice(&a))?;
    gpu.write_buf(&b_k, bytemuck::cast_slice(&k))?;
    gpu.write_buf(&b_v, bytemuck::cast_slice(&v))?;
    gpu.write_buf(&b_pos, bytemuck::cast_slice(&[0u32]))?;
    let pc = AttnPush {
        op: 2,
        pos: pos0,
        ctx,
        n_heads,
        n_kv,
        hd,
        scale: 1.0 / (hd as f32).sqrt(),
        meta: n_tok,
    };
    let push = bytemuck::bytes_of(&pc);
    let out_len = (n_tok * n_heads * hd) as usize;
    let stock = attn_pipe_pos(&gpu, &b_a, &b_dummy, &b_k, &b_v, &b_out, &b_dummy, &b_pos)?;
    let nax = attn_nax_pipe(&gpu, &b_a, &b_dummy, &b_k, &b_v, &b_out, &b_dummy, &b_pos)?;
    let run = |pipe: &vk::Pipe, gx: u32| -> Result<Vec<u16>> {
        gpu.run_items(&[Item::Dispatch3(pipe, push, gx, 1, 1, true)], 1)?;
        let mut out = vec![0u16; out_len];
        gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    };
    let a = run(&stock, n_tok.div_ceil(32) * n_heads)?;
    assert!(a.iter().any(|&x| f16::from_bits(x).to_f32().abs() > 1e-3), "stock output is all zero");
    let b = run(&nax, n_tok.div_ceil(32) * n_heads)?;
    println!(
        "n_tok={n_tok} pos0={pos0} heads={n_heads}/{n_kv}: nax max={:.6} mean={:.8}",
        max_err(&a, &b),
        a.iter().zip(&b).map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs() as f64).sum::<f64>() / a.len() as f64,
    );
    assert!(max_err(&a, &b) < 2e-2, "NAX mismatch: max={}", max_err(&a, &b));
    Ok(())
}

#[test]
#[ignore = "needs an Apple10+ GPU"]
fn attn_nax_matches_stock_small() -> Result<()> {
    run_case(64, 100, 16, 4, 512)
}

#[test]
#[ignore = "needs an Apple10+ GPU"]
fn attn_nax_matches_stock_tail() -> Result<()> {
    run_case(48, 33, 16, 4, 512)
}
