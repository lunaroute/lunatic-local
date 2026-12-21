//! No checkpoint required. Test both DFlash attention masks and split argmax.
#![cfg(not(target_os = "macos"))]
use anyhow::Result;
use half::f16;
use kernels::{elementwise, AttnPush, DFLASH35_SPV};
use vk::{Gpu, Item};

#[test]
fn wave32_dflash_matches_cpu() -> Result<()> {
    let gpu = match Gpu::new() {
        Ok(gpu) => gpu,
        Err(e) if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() => return Err(e),
        Err(_) => return Ok(()),
    };
    if !kernels::vision::use_vit_wmma(&gpu) {
        return Ok(());
    }
    let upload = |bytes: &[u8]| -> Result<_> {
        let buf = gpu.alloc(bytes.len() as u64)?;
        gpu.write_buf(&buf, bytes)?;
        Ok(buf)
    };
    const D: usize = 128;
    const HEADS: usize = 4;
    const KV: usize = 2;
    let (pos, nt) = (19usize, 7usize);
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((i * seed % 157) as f32 - 78.) / 64.)
            .collect::<Vec<_>>()
    };
    let kv = |s| {
        values((pos + nt) * KV * D, s)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect::<Vec<_>>()
    };
    let (q, k, v) = (values(nt * HEADS * D, 19), kv(13), kv(47));
    let qb = upload(bytemuck::cast_slice(&q))?;
    let kb = upload(bytemuck::cast_slice(&k))?;
    let vb = upload(bytemuck::cast_slice(&v))?;
    let out = gpu.alloc((q.len() * 2) as u64)?;
    let pipe = gpu.new_pipe_sg(
        DFLASH35_SPV,
        &[&qb, &qb, &kb, &vb, &out, &qb],
        std::mem::size_of::<AttnPush>() as u32,
        256,
        &[],
        32,
    )?;
    for window in [0usize, 5, 17] {
        let pc = AttnPush {
            op: 4,
            pos: pos as u32,
            ctx: window as u32,
            n_heads: HEADS as u32,
            n_kv: KV as u32,
            hd: D as u32,
            scale: 1. / (D as f32).sqrt(),
            meta: nt as u32,
        };
        gpu.run_items(
            &[Item::Dispatch2(
                &pipe,
                bytemuck::bytes_of(&pc),
                (nt * HEADS) as u32,
                1,
                false,
            )],
            1,
        )?;
        let mut result = vec![0u16; q.len()];
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut result))?;
        for row in 0..nt * HEADS {
            let end = if window == 0 {
                pos + nt
            } else {
                pos + row / HEADS + 1
            };
            let start = if window == 0 {
                0
            } else {
                end.saturating_sub(window)
            };
            let mut acc = [0f32; D];
            let mut den = 0.;
            for i in start..end {
                let base = (i * KV + row % HEADS / (HEADS / KV)) * D;
                let s = (0..D)
                    .map(|d| q[row * D + d] * f16::from_bits(k[base + d]).to_f32())
                    .sum::<f32>();
                let p = (pc.scale * s).exp();
                den += p;
                for d in 0..D {
                    acc[d] += p * f16::from_bits(v[base + d]).to_f32();
                }
            }
            for d in 0..D {
                assert!(
                    (f16::from_bits(result[row * D + d]).to_f32() - acc[d] / den).abs() < 0.001
                );
            }
        }
    }
    let mut logits = values(2 * 9000, 31);
    logits[8197] = 7.;
    logits[8999] = 7.;
    logits[9001] = 9.;
    let x = upload(bytemuck::cast_slice(&logits))?;
    let vals = gpu.alloc(256)?;
    let ids = gpu.alloc(256)?;
    let a = gpu.new_pipe_sg(
        DFLASH35_SPV,
        &[&x, &vals, &x, &x, &ids, &x],
        std::mem::size_of::<AttnPush>() as u32,
        256,
        &[],
        32,
    )?;
    let b = gpu.new_pipe_sg(
        DFLASH35_SPV,
        &[&vals, &ids, &x, &x, &out, &x],
        std::mem::size_of::<AttnPush>() as u32,
        256,
        &[],
        32,
    )?;
    let push = |stage| {
        let mut p = elementwise::push(elementwise::PF_BATCH_ARGMAX, 9000, 0., 0., stage, 0, 2);
        p.extend_from_slice(&0u32.to_ne_bytes());
        p
    };
    gpu.run_items(
        &[
            Item::Dispatch2(&a, &push(0), 64, 1, false),
            Item::Dispatch2(&b, &push(1), 2, 1, true),
        ],
        1,
    )?;
    let mut got = [0u32; 2];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut got))?;
    assert_eq!(got, [8197, 1]);
    let ranks = gpu.new_pipe_sg(DFLASH35_SPV, &[&x, &vals, &x, &x, &out, &x], std::mem::size_of::<AttnPush>() as u32, 256, &[], 32)?;
    gpu.run_items(&[Item::Dispatch2(&ranks, &push(2), 2, 1, false)], 1)?;
    let mut ranked = [0u32; 8];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut ranked))?;
    assert_eq!(ranked[4], 8999); // tied winner, next smallest ID
    for (i, row) in logits.chunks_exact(9000).enumerate() {
        let mut order: Vec<_> = (0..row.len()).collect();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let den: f64 = row.iter().map(|&x| f64::from(x).exp()).sum();
        for rank in 0..2 {
            let id = order[rank];
            assert_eq!(ranked[i + rank * 4] as usize, id);
            let expected = f64::from(row[id]).exp() / den;
            let got = f32::from_bits(ranked[i + rank * 4 + 2]);
            assert!((f64::from(got) - expected).abs() < 1e-6);
        }
    }
    Ok(())
}
