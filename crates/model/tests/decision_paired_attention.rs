//! The paired-head tile of the decision attention kernel against the stock tile: every packed
//! output word equal, on one full segment and on the multi-segment, partial-tile case.

#![cfg(all(feature = "vulkan", target_os = "macos"))]

use anyhow::{ensure, Context, Result};
use half::f16;
use kernels::nemotron_decision::{pipe_nd_attn, pipe_nd_attn_paired, PcNdAttn, ND_ATTN_PAIRED_BR};
use model::nemotron_decision::DecisionSegment;
use model::nemotron_decision_gpu::paired_head_geometry;
use vk::{Gpu, Item};

const HEADS: u32 = 32;
const KV: u32 = 8;
const HD: u32 = 128;
const STOCK_BR: u32 = 32;
const MAX: usize = 4096;

fn words(g: &Gpu, n: usize, seed: u32) -> Result<vk::Buf> {
    let mut state = seed;
    let mut next_half = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f16::from_f32(((state >> 16) as i32 - 32_768) as f32 / 16384.0).to_bits() as u32
    };
    let values: Vec<u32> = (0..n).map(|_| next_half() | (next_half() << 16)).collect();
    let b = g.alloc((n * 4) as u64)?;
    g.write_buf(&b, bytemuck::cast_slice(&values))?;
    Ok(b)
}

#[test]
fn decision_paired_head_tile_matches_the_stock_tile() -> Result<()> {
    let g = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipped: no Metal device ({e})");
            return Ok(());
        }
    };
    if g.has_nax() {
        eprintln!("skipped: the paired tile is not requested on {}", g.device_name());
        return Ok(());
    }
    ensure!(paired_head_geometry(HD, HEADS, KV));
    ensure!(paired_head_geometry(HD, HEADS, 16), "two heads to one key-value head pair inside it");
    ensure!(!paired_head_geometry(HD, 24, 8), "three heads to one key-value head would pair across two");
    ensure!(!paired_head_geometry(HD, 18, 4), "heads that do not divide evenly into key-value heads");
    ensure!(!paired_head_geometry(HD, 0, KV), "a model without query heads");
    ensure!(!paired_head_geometry(256, HEADS, KV), "the 16-row tile of head size 256 is not paired");

    let q_words = MAX * (HEADS * HD / 2) as usize;
    let kv_words = MAX * (KV * HD / 2) as usize;
    let q = words(&g, q_words, 0x41)?;
    let k = words(&g, kv_words, 0x9a)?;
    let v = words(&g, kv_words, 0xde)?;
    let out = [g.alloc((q_words * 4) as u64)?, g.alloc((q_words * 4) as u64)?];
    let seg = g.alloc((4 * std::mem::size_of::<DecisionSegment>()) as u64)?;
    let stock = pipe_nd_attn(&g, HD, &q, &k, &v, &out[0], &seg)?;
    let paired = pipe_nd_attn_paired(&g, &q, &k, &v, &out[1], &seg)?;
    let mut a = vec![0u32; q_words];
    let mut b = vec![0u32; q_words];

    for n in [257u32, 512, 2048, 4096] {
        let (segments, max_q): (Vec<DecisionSegment>, u32) = if n == 257 {
            (
                vec![
                    DecisionSegment::new(3, 18, 1, 57, 59, 82),
                    DecisionSegment::new(22, 73, 3, 257, 0, 0),
                    DecisionSegment::new(80, 113, 0, 0, 0, 0),
                    DecisionSegment::new(116, 257, 61, 64, 111, 257),
                ],
                141,
            )
        } else {
            (vec![DecisionSegment::new(0, n, 0, n, 0, 0)], n)
        };
        let pc = PcNdAttn {
            n_head: HEADS,
            n_kv: KV,
            n_segs: segments.len() as u32,
            pad: 0,
            scale: 1.0 / (HD as f32).sqrt(),
        };
        let push = bytemuck::bytes_of(&pc);
        g.write_buf(&seg, bytemuck::cast_slice(&segments))?;
        let words = n as usize * (HEADS * HD / 2) as usize;
        a[..words].fill(0x3c00_3c00);
        for o in &out {
            g.write_buf(o, bytemuck::cast_slice(&a[..words]))?;
        }
        // The grid of each tile: its query rows per threadgroup, and one or two heads a threadgroup.
        let item = |i: usize| {
            let (pipe, br, heads) =
                [(&stock, STOCK_BR, HEADS), (&paired, ND_ATTN_PAIRED_BR, HEADS / 2)][i];
            Item::Dispatch3(pipe, push, max_q.div_ceil(br), heads, pc.n_segs, true)
        };
        g.run_items(&[item(0), item(1)], 1)
            .with_context(|| format!("n={n}: the two attention dispatches failed"))?;
        g.read_buf(&out[0], bytemuck::cast_slice_mut(&mut a[..words]))?;
        g.read_buf(&out[1], bytemuck::cast_slice_mut(&mut b[..words]))?;
        ensure!(
            a[..words].iter().any(|&w| w != 0 && w != 0x3c00_3c00),
            "n={n}: the attention output was not computed"
        );
        let differing = a[..words].iter().zip(&b[..words]).filter(|(x, y)| x != y).count();
        ensure!(differing == 0, "n={n}: {differing} of {words} packed output words differ");
        eprintln!("n={n}: {words} packed output words equal");
    }
    Ok(())
}
