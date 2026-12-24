#![cfg(all(feature = "metal", target_os = "macos"))]

//! Dory 2.0 Metal engine (`Dory2Gpu`) on the synthetic toy checkpoint,
//! against the CPU reference (`Dory2Cpu`). Tests that need a GPU skip when
//! none is present.
//!
//! Single-token calls on both sides are exact f32, so decode is held to 1e-3.
//! Multi-token batches on the GPU stage multiply operands as f16; there the
//! CPU reference runs with `half_operands_in_batches` and the same batch
//! partition, and the bound is 1e-2. Each comparison also prints the
//! difference against the exact CPU reference.

use gguf::Gguf;
use model::dory2::{
    dory2_memory_bytes, write_toy_dory2_gguf, Dory2Config, Dory2Cpu, Dory2CpuOpts, Dory2CpuState,
    Dory2KvMode, Dory2ToyOpts,
};
use model::dory2_gpu::{Dory2Gpu, Dory2Opts};
use sidecar::Sidecar;
use std::collections::HashMap;
use vk::Gpu;

const CTX: usize = 64;
const DECODE_TOL: f32 = 1e-3;
const BATCH_TOL: f32 = 1e-2;

fn maybe_gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skip: no GPU ({e})");
            None
        }
    }
}

struct Toy {
    _dir: tempfile::TempDir,
    g: Gguf,
    sc: Sidecar,
    cfg: Dory2Config,
}

fn toy() -> Toy {
    toy_with(|_, _| {})
}

/// The toy checkpoint, with `patch(gguf, file bytes)` applied to the file
/// before it is opened.
fn toy_with(patch: impl FnOnce(&Gguf, &mut Vec<u8>)) -> Toy {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("toy.gguf");
    let cfg = write_toy_dory2_gguf(&path, &Dory2ToyOpts { seed: 7, logit_bias: None }).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    patch(&Gguf::open(&path).unwrap(), &mut bytes);
    std::fs::write(&path, bytes).unwrap();
    let g = Gguf::open(&path).unwrap();
    sidecar::build(&g, &path.with_extension("qsc"), 16384).unwrap();
    let sc = Sidecar::open(&path.with_extension("qsc")).unwrap();
    Toy { _dir: dir, g, sc, cfg }
}

fn opts(loops: usize, max_loops: usize, chunk: usize) -> Dory2Opts {
    Dory2Opts { ctx: CTX, loops, max_loops, kv_mode: Dory2KvMode::PerLoop, chunk }
}

fn engine(gpu: &Gpu, t: &Toy, o: Dory2Opts) -> Dory2Gpu {
    Dory2Gpu::new(gpu, &t.g, &t.sc, o).unwrap()
}

fn cpu(t: &Toy, half: bool) -> Dory2Cpu {
    Dory2Cpu::open(&t.g, Dory2CpuOpts { half_operands_in_batches: half }).unwrap()
}

/// Twenty byte-token ids (ids 0-17 are control and marker tokens).
fn prompt() -> Vec<u32> {
    b"The quick brown fox!".iter().map(|&b| 18 + b as u32).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0
}

fn max_abs_diff(gpu: &[f32], cpu: &[f32]) -> f32 {
    assert_eq!(gpu.len(), cpu.len(), "logit row lengths differ");
    let mut m = 0f32;
    for (i, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
        assert!(g.is_finite(), "GPU logit {i} = {g}");
        m = m.max((g - c).abs());
    }
    m
}

/// Feed `ids` to the CPU reference in the batches given by `bounds` (interior
/// cut points); returns the last token's logits.
fn cpu_partitioned(c: &Dory2Cpu, st: &mut Dory2CpuState, ids: &[u32], bounds: &[usize]) -> Vec<f32> {
    let mut cuts = vec![0];
    cuts.extend_from_slice(bounds);
    cuts.push(ids.len());
    let mut last = Vec::new();
    for w in cuts.windows(2) {
        last = c.eval_last(st, &ids[w[0]..w[1]]).unwrap();
    }
    last
}

#[test]
fn gpu_matches_cpu_decode() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let exact = cpu(&t, false);
    let ids = prompt();
    let mut gpu_e = engine(&gpu, &t, opts(1, 4, 32));
    for k in 1..=4 {
        gpu_e.set_loops(&gpu, k).unwrap();
        assert_eq!(gpu_e.n_tokens(), 0);
        let mut st = exact.new_state(k);
        let mut worst = 0f32;
        for (i, &id) in ids.iter().enumerate() {
            let g = gpu_e.step(&gpu, id).unwrap();
            let c = exact.eval(&mut st, &[id]).unwrap().pop().unwrap();
            let d = max_abs_diff(&g, &c);
            assert!(d <= DECODE_TOL, "K={k} step {i}: max abs diff {d:e}");
            assert_eq!(argmax(&g), argmax(&c), "K={k} step {i}: argmax differs");
            worst = worst.max(d);
        }
        assert_eq!(gpu_e.n_tokens(), ids.len());
        println!("gpu_matches_cpu_decode K={k}: worst max abs diff vs exact CPU over 20 steps {worst:.3e}");
    }
}

#[test]
fn gpu_matches_cpu_prefill() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let (half, exact) = (cpu(&t, true), cpu(&t, false));
    let ids = prompt();
    for k in 1..=4 {
        let mut e = engine(&gpu, &t, opts(k, 4, 32));
        let g = e.prefill(&gpu, &ids).unwrap();
        assert_eq!(e.n_tokens(), ids.len());
        let ch = half.eval_last(&mut half.new_state(k), &ids).unwrap();
        let ce = exact.eval_last(&mut exact.new_state(k), &ids).unwrap();
        let (dh, de) = (max_abs_diff(&g, &ch), max_abs_diff(&g, &ce));
        println!("gpu_matches_cpu_prefill K={k}: 20 tokens in one batch, vs half CPU {dh:.3e}, vs exact CPU {de:.3e}");
        assert!(dh <= BATCH_TOL, "K={k}: max abs diff vs half-mode CPU {dh:e}");
        assert_eq!(argmax(&g), argmax(&ch), "K={k}: argmax differs");
    }
}

#[test]
fn gpu_matches_cpu_chunked() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let (half, exact) = (cpu(&t, true), cpu(&t, false));
    let ids = prompt();
    let steps: Vec<u32> = b"jumps!".iter().map(|&b| 18 + b as u32).collect();
    let chunk4: Vec<usize> = (4..ids.len()).step_by(4).collect();
    for k in 1..=4 {
        let mut e = engine(&gpu, &t, opts(k, 4, 4));
        let g = e.prefill(&gpu, &ids).unwrap();
        let mut sh = half.new_state(k);
        let ch = cpu_partitioned(&half, &mut sh, &ids, &chunk4);
        let mut se = exact.new_state(k);
        let ce = cpu_partitioned(&exact, &mut se, &ids, &chunk4);
        let (dh, de) = (max_abs_diff(&g, &ch), max_abs_diff(&g, &ce));
        println!("gpu_matches_cpu_chunked K={k}: chunk 4 prefill vs half CPU (same partition) {dh:.3e}, vs exact CPU {de:.3e}");
        assert!(dh <= BATCH_TOL, "K={k} chunked prefill: max abs diff {dh:e}");
        assert_eq!(argmax(&g), argmax(&ch), "K={k} chunked prefill: argmax differs");
        // The chunk size reached the batcher: chunk 4 is the same computation
        // as explicit cuts every 4 tokens, and not the one-batch prefill.
        let cut4 = engine(&gpu, &t, opts(k, 4, 32)).prefill_partitioned(&gpu, &ids, &chunk4).unwrap();
        let one = engine(&gpu, &t, opts(k, 4, 32)).prefill(&gpu, &ids).unwrap();
        println!("gpu_matches_cpu_chunked K={k}: GPU chunk 4 vs GPU one batch {:.3e}", max_abs_diff(&g, &one));
        assert!(g == cut4, "K={k}: chunk 4 differs from cuts every 4 tokens");
        assert!(g != one, "K={k}: chunk 4 gives the one-batch result");
        let mut worst = (0f32, 0f32);
        for (i, &id) in steps.iter().enumerate() {
            let g = e.step(&gpu, id).unwrap();
            let ch = half.eval(&mut sh, &[id]).unwrap().pop().unwrap();
            let ce = exact.eval(&mut se, &[id]).unwrap().pop().unwrap();
            let (dh, de) = (max_abs_diff(&g, &ch), max_abs_diff(&g, &ce));
            assert!(dh <= BATCH_TOL, "K={k} step {i} after chunked prefill: max abs diff {dh:e}");
            assert_eq!(argmax(&g), argmax(&ch), "K={k} step {i}: argmax differs");
            worst = (worst.0.max(dh), worst.1.max(de));
        }
        assert_eq!(e.n_tokens(), ids.len() + steps.len());
        println!("gpu_matches_cpu_chunked K={k}: 6 steps after, worst vs half CPU {:.3e}, vs exact CPU {:.3e}", worst.0, worst.1);
    }
}

#[test]
fn chunk_one_is_stepping() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt();
    for k in [1, 4] {
        let pf = engine(&gpu, &t, opts(k, 4, 1)).prefill(&gpu, &ids).unwrap();
        let mut e = engine(&gpu, &t, opts(k, 4, 32));
        let mut st = Vec::new();
        for &id in &ids {
            st = e.step(&gpu, id).unwrap();
        }
        assert!(pf == st, "K={k}: prefill with chunk 1 differs from stepping");
    }
}

#[test]
fn gpu_matches_cpu_partitioned() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let (half, exact) = (cpu(&t, true), cpu(&t, false));
    let ids = prompt();
    // Batches of 3, 7, 1 (exact single-token path) and 9 tokens.
    let bounds = [3usize, 10, 11];
    for k in [1, 3] {
        let mut e = engine(&gpu, &t, opts(k, 4, 32));
        let g = e.prefill_partitioned(&gpu, &ids, &bounds).unwrap();
        assert_eq!(e.n_tokens(), ids.len());
        let ch = cpu_partitioned(&half, &mut half.new_state(k), &ids, &bounds);
        let ce = cpu_partitioned(&exact, &mut exact.new_state(k), &ids, &bounds);
        let (dh, de) = (max_abs_diff(&g, &ch), max_abs_diff(&g, &ce));
        println!("gpu_matches_cpu_partitioned K={k}: bounds {bounds:?}, vs half CPU {dh:.3e}, vs exact CPU {de:.3e}");
        assert!(dh <= BATCH_TOL, "K={k}: max abs diff {dh:e}");
        assert_eq!(argmax(&g), argmax(&ch), "K={k}: argmax differs");
    }
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    assert!(e.prefill_partitioned(&gpu, &ids, &[5, 5]).is_err(), "repeated bound accepted");
    assert!(e.prefill_partitioned(&gpu, &ids, &[0]).is_err(), "bound 0 accepted");
    assert!(e.prefill_partitioned(&gpu, &ids, &[ids.len()]).is_err(), "bound at the end accepted");
    assert_eq!(e.n_tokens(), 0, "a rejected partition changed the state");
}

#[test]
fn set_loops_resets() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt();
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    e.prefill(&gpu, &ids).unwrap();
    e.step(&gpu, 18 + b'x' as u32).unwrap();
    e.set_loops(&gpu, 3).unwrap();
    assert_eq!(e.n_tokens(), 0);
    assert_eq!(e.loops(), 3);
    assert_eq!(e.default_loops(), 2);
    let after = e.prefill(&gpu, &ids).unwrap();
    let after_step = e.step(&gpu, 18 + b'y' as u32).unwrap();
    let mut fresh = engine(&gpu, &t, opts(3, 4, 32));
    let want = fresh.prefill(&gpu, &ids).unwrap();
    let want_step = fresh.step(&gpu, 18 + b'y' as u32).unwrap();
    assert!(after == want, "prefill after set_loops(3) differs from a fresh engine at 3 loops");
    assert!(after_step == want_step, "step after set_loops(3) differs from a fresh engine at 3 loops");

    // reset_state clears every cache and state too.
    e.reset_state(&gpu).unwrap();
    assert_eq!(e.n_tokens(), 0);
    assert!(e.prefill(&gpu, &ids).unwrap() == want, "prefill after reset_state differs from a fresh engine");
}

#[test]
fn set_loops_same_is_noop() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt();
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    let mut control = engine(&gpu, &t, opts(2, 4, 32));
    e.prefill(&gpu, &ids).unwrap();
    control.prefill(&gpu, &ids).unwrap();
    e.set_loops(&gpu, 2).unwrap();
    assert_eq!(e.n_tokens(), ids.len());
    let tok = 18 + b'q' as u32;
    assert!(e.step(&gpu, tok).unwrap() == control.step(&gpu, tok).unwrap(), "set_loops(same) changed the state");
}

#[test]
fn max_loops_enforced() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    assert_eq!(e.max_loops(), 4);
    assert!(e.set_loops(&gpu, 0).is_err(), "set_loops(0) accepted");
    assert!(e.set_loops(&gpu, 5).is_err(), "set_loops(5) accepted");
    assert_eq!(e.loops(), 2);
    let mut e2 = engine(&gpu, &t, opts(2, 2, 32));
    assert_eq!(e2.max_loops(), 2);
    assert!(e2.set_loops(&gpu, 3).is_err(), "set_loops above max_loops accepted");
    e2.set_loops(&gpu, 1).unwrap();
    assert!(Dory2Gpu::new(&gpu, &t.g, &t.sc, opts(3, 2, 32)).is_err(), "loops above max_loops accepted at load");
    assert!(Dory2Gpu::new(&gpu, &t.g, &t.sc, opts(2, 5, 32)).is_err(), "max_loops above the file's accepted at load");
}

#[test]
fn last_loop_rejected() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let o = Dory2Opts { kv_mode: Dory2KvMode::LastLoop, ..opts(2, 4, 32) };
    let err = Dory2Gpu::new(&gpu, &t.g, &t.sc, o).err().expect("last_loop accepted");
    assert!(err.to_string().contains("last_loop cache mode is not supported yet"), "{err}");
}

#[test]
fn opts_from_lookup() {
    let run = |vars: &[(&str, &str)]| {
        let m: HashMap<String, String> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Dory2Opts::from_lookup(2048, 4, &|k: &str| m.get(k).cloned())
    };
    let d = run(&[]).unwrap();
    assert_eq!((d.ctx, d.loops, d.max_loops, d.kv_mode), (2048, 2, 4, Dory2KvMode::PerLoop));
    assert!(d.chunk >= 1 && d.chunk <= 2048);
    assert_eq!(run(&[("LUNATIC_DORY_LOOPS", "3")]).unwrap().loops, 3);
    assert_eq!(run(&[("LUNATIC_DORY_MAX_LOOPS", "2")]).unwrap().max_loops, 2);
    assert_eq!(run(&[("LUNATIC_DORY_KV_MODE", "per_loop")]).unwrap().kv_mode, Dory2KvMode::PerLoop);
    for bad in [
        &[("LUNATIC_DORY_LOOPS", "0")][..],
        &[("LUNATIC_DORY_LOOPS", "5")],
        &[("LUNATIC_DORY_LOOPS", "two")],
        &[("LUNATIC_DORY_LOOPS", "3"), ("LUNATIC_DORY_MAX_LOOPS", "2")],
        &[("LUNATIC_DORY_MAX_LOOPS", "0")],
        &[("LUNATIC_DORY_MAX_LOOPS", "5")],
        &[("LUNATIC_DORY_KV_MODE", "bogus")],
    ] {
        assert!(run(bad).is_err(), "{bad:?} accepted");
    }
    let err = run(&[("LUNATIC_DORY_KV_MODE", "last_loop")]).unwrap_err();
    assert!(err.to_string().contains("last_loop cache mode is not supported yet"), "{err}");
    // A file that allows fewer loops caps the default maximum.
    let small = Dory2Opts::from_lookup(2048, 2, &|_| None).unwrap();
    assert_eq!((small.loops, small.max_loops), (2, 2));
}

#[test]
fn memory_bytes_counts_lanes() {
    let t = toy();
    let c = &t.cfg;
    let kv_tok = (2 * c.n_head_kv * c.head_dim * 2) as u64;
    let st = ((c.gdp_val_heads * c.gdp_val_dim * c.gdp_key_dim + (c.gdp_conv_kernel - 1) * c.conv_dim()) * 4) as u64;
    // Doubling ctx above the chunk size adds exactly the KV pool for the extra tokens.
    let (a, b) = (dory2_memory_bytes(c, 2048, 4), dory2_memory_bytes(c, 4096, 4));
    assert_eq!(b - a, c.attn_caches(4) as u64 * 2048 * kv_tok);
    // One more loop adds its caches and DeltaProduct states (and conditioning).
    let (l3, l4) = (dory2_memory_bytes(c, 2048, 3), dory2_memory_bytes(c, 2048, 4));
    let lane = (c.attn_caches(4) - c.attn_caches(3)) as u64 * 2048 * kv_tok
        + (c.gdp_instances(4) - c.gdp_instances(3)) as u64 * st;
    assert!(l4 - l3 >= lane && l4 - l3 < lane + (1 << 20), "loop 4 adds {} bytes, lane is {lane}", l4 - l3);
}

/// A layer whose `relu²` output and the residual stream after it exceed the
/// f16 range: the batched multiplies that read them get clamped operands, so
/// the logits stay finite and agree with the half-mode CPU, which clamps the
/// same way.
#[test]
fn f16_overflow_is_clamped() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy_with(|g, bytes| {
        // Layer 1 is an MLP in the input block.
        let (_, off, len) = g.tensor_file_location("blk.1.ffn_up.weight").unwrap();
        for c in bytes[off as usize..(off + len) as usize].chunks_exact_mut(2) {
            let v = half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32() * 4096.0;
            c.copy_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
        }
    });
    let (half, exact) = (cpu(&t, true), cpu(&t, false));
    let ids = prompt();
    for k in [1, 2] {
        let g = engine(&gpu, &t, opts(k, 4, 32)).prefill(&gpu, &ids).unwrap();
        let ch = half.eval_last(&mut half.new_state(k), &ids).unwrap();
        let ce = exact.eval_last(&mut exact.new_state(k), &ids).unwrap();
        let (dh, de) = (max_abs_diff(&g, &ch), max_abs_diff(&g, &ce));
        println!("f16_overflow_is_clamped K={k}: vs half CPU {dh:.3e}, vs exact CPU {de:.3e}");
        assert!(dh <= BATCH_TOL, "K={k}: max abs diff vs half-mode CPU {dh:e}");
        assert_eq!(argmax(&g), argmax(&ch), "K={k}: argmax differs");
        // Not vacuous: the clamp changed the result (the exact CPU does not clamp).
        assert!(de > 0.1, "K={k}: no value reached the f16 limit (diff vs exact CPU {de:e})");
    }
}

#[test]
fn ctx_above_trained_rejected() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let limit = t.cfg.n_ctx_train;
    let o = Dory2Opts { ctx: limit, ..opts(2, 4, 32) };
    Dory2Gpu::new(&gpu, &t.g, &t.sc, o).expect("ctx at the trained context rejected");
    let o = Dory2Opts { ctx: limit + 1, ..opts(2, 4, 32) };
    let err = Dory2Gpu::new(&gpu, &t.g, &t.sc, o).err().expect("ctx above the trained context accepted");
    assert!(err.to_string().contains(&limit.to_string()), "message does not name the limit {limit}: {err}");
}

/// The shared KV write and attention kernels index the pool in 32-bit u32
/// words, `n_kv × head_dim` words per position per cache. The real model at
/// 4 loops has 15 caches of 8 × 128.
#[test]
fn kv_index_limit() {
    use model::dory2_gpu::kv_index_fits;
    kv_index_fits(15, 262_144, 8, 128).expect("the real model's trained context rejected");
    kv_index_fits(15, 279_620, 8, 128).expect("the largest addressable context rejected");
    let err = kv_index_fits(15, 279_621, 8, 128).unwrap_err();
    assert!(err.to_string().contains("4294967296"), "message does not name the limit: {err}");
}
