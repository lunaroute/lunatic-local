#![cfg(all(feature = "metal", target_os = "macos"))]
//! Synthetic F16-KV parity for the Apple10+ NAX Qwen QSA prefill kernel.
//!
//! cargo test --release --locked --features metal -p model \
//!   --test qsa_prefill_nax_parity -- --ignored --nocapture
use anyhow::Result;
use half::f16;
use kernels::qwen4::{pipe_q4_qsa_fa_nax, pipe_q4_qsa_fa_opt, PcQ4QsaFa, Qwen4KvFmt};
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

fn max_errors(a: &[u16], b: &[u16]) -> (f32, f64) {
    let mut max_abs = 0f32;
    let mut sum = 0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs();
        max_abs = max_abs.max(d);
        sum += d as f64;
    }
    (max_abs, sum / a.len() as f64)
}

#[test]
#[ignore = "needs an Apple10+ GPU"]
fn qsa_prefill_nax_matches_stock_f16() -> Result<()> {
    let n_tok: u32 = 512;
    let pos0: u32 = 1000;
    let n_head: u32 = 16;
    let n_kv: u32 = 4;
    let hd: u32 = 256;
    let ctx: u32 = 4096;
    let gpu = Gpu::new()?;
    let mut seed = 12345u32;
    let q = fill(&mut seed, (n_tok * n_head * hd) as usize, 4.0);
    let gate = fill(&mut seed, (n_tok * n_head * hd) as usize, 4.0);
    let kv_f = fill(&mut seed, (ctx * 2 * n_kv * hd) as usize, 2.0);
    let kv: Vec<u32> = kv_f
        .chunks_exact(2)
        .map(|p| {
            let lo = f16::from_f32(p[0]).to_bits() as u32;
            let hi = f16::from_f32(p[1]).to_bits() as u32;
            lo | (hi << 16)
        })
        .collect();
    let b_q = gpu.alloc((q.len() * 4) as u64)?;
    let b_g = gpu.alloc((gate.len() * 4) as u64)?;
    let b_kv = gpu.alloc((kv.len() * 4) as u64)?;
    let b_out = gpu.alloc((n_tok * n_head * hd * 2) as u64)?;
    let b_fr = gpu.alloc(8 * 4)?;
    gpu.write_buf(&b_q, bytemuck::cast_slice(&q))?;
    gpu.write_buf(&b_g, bytemuck::cast_slice(&gate))?;
    gpu.write_buf(&b_kv, bytemuck::cast_slice(&kv))?;
    let mut fr = [0u32; 8];
    fr[0] = pos0;
    gpu.write_buf(&b_fr, bytemuck::cast_slice(&fr))?;
    let pc = PcQ4QsaFa {
        layer: 0,
        ctx,
        n_head,
        n_kv,
        n_tokens: n_tok,
        scale: 1.0 / (hd as f32).sqrt(),
        mask_stride: 0,
        tmask_stride: 0,
    };
    let push = bytemuck::bytes_of(&pc);
    let stock = pipe_q4_qsa_fa_opt(&gpu, Qwen4KvFmt::F16, false, &b_q, &b_g, &b_kv, &b_out, &b_fr, &b_fr, &b_fr)?;
    let nax = pipe_q4_qsa_fa_nax(&gpu, &b_q, &b_g, &b_kv, &b_out, &b_fr)?;
    let run = |pipe: &vk::Pipe, q_rows: u32| -> Result<()> {
        gpu.run_items(
            &[Item::Dispatch3(pipe, push, n_tok.div_ceil(q_rows), n_head, 1, true)],
            1,
        )?;
        Ok(())
    };
    run(&stock, 32)?;
    let mut a = vec![0u16; (n_tok * n_head * hd) as usize];
    gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut a))?;
    run(&nax, 16)?;
    let mut b = vec![0u16; (n_tok * n_head * hd) as usize];
    gpu.read_buf(&b_out, bytemuck::cast_slice_mut(&mut b))?;
    let (max_abs, mean_abs) = max_errors(&a, &b);
    println!("qsa prefill NAX vs stock: max_abs={max_abs:.6} mean_abs={mean_abs:.8}");
    assert!(max_abs < 1e-3, "NAX prefill differs from stock: max_abs={max_abs}");
    Ok(())
}
