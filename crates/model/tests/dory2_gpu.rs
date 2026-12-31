#![cfg(any(all(feature = "metal", target_os = "macos"), all(feature = "vulkan", not(target_os = "macos"))))]

//! Dory 2.0 Metal engine (`Dory2Gpu`) on the synthetic toy checkpoint,
//! against the CPU reference (`Dory2Cpu`). Tests that need a GPU skip when
//! none is present or it lacks simdgroup-matrix support (`LUNATIC_WMMA=0`, or
//! an Apple GPU family below 7), which the engine requires.
//!
//! Single-token calls on both sides are exact f32, so decode is held to 1e-3.
//! Multi-token batches on the GPU stage multiply operands as f16; there the
//! CPU reference runs with `half_operands_in_batches` and the same batch
//! partition, and the bound is [`BATCH_TOL`]. Each comparison also prints the
//! difference against the exact CPU reference.

use gguf::Gguf;
use model::dory2::{
    dory2_memory_bytes, write_toy_dory2_gguf, Dory2Config, Dory2Cpu, Dory2CpuOpts, Dory2CpuState,
    Dory2KvMode, Dory2LoopSettings, Dory2ToyOpts, DORY2_DEFAULT_CHUNK,
};
use model::dory2_gpu::{Dory2Gpu, Dory2Opts};
use model::sample::SampleCfg;
use prefix_cache::PromptHints;
use sidecar::Sidecar;
use std::collections::HashMap;
use vk::Gpu;

const CTX: usize = 64;
/// Decode steps are exact-f32 matrix-vector products on both backends; the toy amplifies the
/// platform's `rsqrt` / `exp` / f16-KV rounding into the logits (1e-6 in a norm weight moves the
/// CPU reference by 1e-2 at 4 loops), so RDNA's slightly different transcendental precision lands
/// just over the Apple bound (measured 1.4e-3 at 1 loop to 2.3e-3 at 4 loops on a Radeon 890M,
/// argmax equal on every step).
#[cfg(target_os = "macos")]
const DECODE_TOL: f32 = 1e-3;
#[cfg(not(target_os = "macos"))]
const DECODE_TOL: f32 = 3e-3;
/// Bound for multi-token batches against the half-mode CPU reference. On the
/// toy, perturbing one norm weight by 1e-6 moves the half-mode CPU reference
/// itself by up to 1.05e-2 at 4 loops: single f16 rounding flips carry
/// through the tiny model. The GPU's worst difference measured on an M4 Max
/// is 9.0e-3, inside that noise, so another Apple GPU can exceed 1e-2 with
/// correct arithmetic. Argmax agreement is asserted beside every use.
const BATCH_TOL: f32 = 3e-2;

/// A GPU the engine can open: present, with simdgroup-matrix support.
fn maybe_gpu() -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) if g.coopmat.supported => Some(g),
        Ok(_) => {
            eprintln!("skip: no simdgroup-matrix support (LUNATIC_WMMA=0 or pre-Apple7 GPU)");
            None
        }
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
    toy_full(None, patch)
}

/// The toy checkpoint with one output row biased by `bias`.
fn toy_biased(token: u32, bias: f32) -> Toy {
    toy_full(Some((token, bias)), |_, _| {})
}

fn toy_full(logit_bias: Option<(u32, f32)>, patch: impl FnOnce(&Gguf, &mut Vec<u8>)) -> Toy {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("toy.gguf");
    let cfg = write_toy_dory2_gguf(&path, &Dory2ToyOpts { seed: 7, logit_bias }).unwrap();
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
        // On Metal the tile shape changes the reduction order, so chunking must show. The Vulkan
        // GEMM accumulates every output element on its own, so chunked and one-batch results are
        // bit-identical there; the cut4 equality above is what proves the chunk size took effect.
        #[cfg(target_os = "macos")]
        assert!(g != one, "K={k}: chunk 4 gives the one-batch result");
        #[cfg(not(target_os = "macos"))]
        let _ = one;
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

#[cfg(not(target_os = "macos"))]
#[test]
fn xmx_prefill_matches_scalar_across_quants() {
    let Some(gpu) = maybe_gpu() else { return };
    if gpu.coopmat.f16_m != 8 {
        eprintln!("skip: not an 8x16x16 F16 cooperative-matrix device (f16_m={})", gpu.coopmat.f16_m);
        return;
    }
    assert!(kernels::dory2::use_dory2_xmx(&gpu), "engine must select XMX prefill GEMM on f16_m=8");
    let t = toy();
    // 140 tokens (within `t.cfg.n_ctx_train`) exercises multi-tile prefill (`BN=64` x 2 + `BN=16` tail
    // on the toy, and `BN=128` + `BN=16` on real shapes) alongside a 20-token single-tile prefill,
    // compared against `chunk = 1` exact `M = 1` GEMV stepping (`OP 12` + `OP 14/15`, zero process-env mutation).
    let long_ids = toks(140, 3);
    for quant in [model::dory2::Dory2Quant::Bf16, model::dory2::Dory2Quant::Q8_0, model::dory2::Dory2Quant::Q4_1] {
        for ids in [&prompt()[..], &long_ids[..]] {
            let pf_opts = Dory2Opts { ctx: t.cfg.n_ctx_train, ..opts(2, 4, 256) };
            let step_opts = Dory2Opts { ctx: t.cfg.n_ctx_train, ..opts(2, 4, 1) };
            let xmx = Dory2Gpu::new_with_quant(&gpu, &t.g, &t.sc, pf_opts, quant)
                .unwrap()
                .prefill(&gpu, ids)
                .unwrap();
            let exact_step = Dory2Gpu::new_with_quant(&gpu, &t.g, &t.sc, step_opts, quant)
                .unwrap()
                .prefill(&gpu, ids)
                .unwrap();
            let d = max_abs_diff(&xmx, &exact_step);
            println!("xmx prefill vs exact step quant={quant:?} n={}: max abs diff {d:.3e}", ids.len());
            assert!(d <= 2e-2, "quant={quant:?} n={} XMX prefill vs step diff {d:e}", ids.len());
            assert_eq!(argmax(&xmx), argmax(&exact_step), "quant={quant:?} n={} argmax differs", ids.len());
        }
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

/// The variable parsing itself is tested beside `Dory2LoopSettings` in
/// `model::dory2`; this checks what `Dory2Opts` adds.
#[test]
fn opts_from_lookup() {
    let vars: HashMap<String, String> = HashMap::from([("LUNATIC_DORY_LOOPS".into(), "3".into())]);
    let lookup = |k: &str| vars.get(k).cloned();
    let o = Dory2Opts::from_lookup(2048, 4, &lookup).unwrap();
    let s = Dory2LoopSettings::from_lookup(4, &lookup).unwrap();
    assert_eq!((o.ctx, o.loops, o.max_loops, o.kv_mode), (2048, s.loops, s.max_loops, s.kv_mode));
    assert_eq!(o.loops, 3);
    assert_eq!(o.chunk, DORY2_DEFAULT_CHUNK.min(2048));
    assert_eq!(Dory2Opts::from_lookup(100, 4, &|_| None).unwrap().chunk, 100);
    assert!(Dory2Opts::from_lookup(0, 4, &|_| None).is_err(), "ctx 0 accepted");
    let last_loop = |k: &str| (k == "LUNATIC_DORY_KV_MODE").then(|| "last_loop".to_string());
    let err = Dory2Opts::from_lookup(2048, 4, &last_loop).unwrap_err();
    assert!(err.to_string().contains("last_loop cache mode is not supported yet"), "{err}");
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

// ---------------------------------------------------------------------------
// Anchors, prefix reuse, generation, batch evaluation
// ---------------------------------------------------------------------------

/// Bit-equality bound for runs that take the same batches.
const SAME_PARTITION_TOL: f32 = 1e-5;
/// A restored prefix was prefilled in a different batch split from an
/// unpartitioned cold run, so f16 rounding in the batched multiply differs.
/// On the toy this alone moves logits by 1.5e-3 (one cut at 20 of 25 tokens)
/// to 4.9e-3 (cuts every 4 tokens, `gpu_matches_cpu_chunked`), so the bound
/// is 1e-2, with argmax required to agree.
const OTHER_PARTITION_TOL: f32 = 1e-2;

fn hints(base_end: Option<usize>, breakpoints: &[usize]) -> PromptHints {
    PromptHints { base_end, breakpoints: breakpoints.to_vec(), ..Default::default() }
}

/// `n` distinct ordinary token ids (ids 0-17 are control and marker tokens).
fn toks(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 18 + (i * 7 + salt * 13) % 260).collect()
}

fn cat(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut v = a.to_vec();
    v.extend_from_slice(b);
    v
}

/// Greedy tokens from `generate_stream`, with the sink accepting everything.
fn generate(e: &mut Dory2Gpu, gpu: &Gpu, ids: &[u32], max_new: usize, sample: Option<(&SampleCfg, u64)>) -> (Vec<u32>, usize) {
    let mut out = Vec::new();
    let (n, cached) = e
        .generate_stream(gpu, ids, max_new, sample, &mut |t| {
            out.push(t);
            true
        })
        .unwrap();
    assert_eq!(n, out.len(), "generate_stream count differs from the tokens sent to the sink");
    (out, cached)
}

#[test]
fn anchor_restore_equals_cold() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let a = toks(30, 1);
    // The first 20 tokens of `a`, then 5 that differ from a[20..25].
    let b = cat(&a[..20], &[250, 251, 252, 253, 254]);
    assert_ne!(a[20], b[20]);
    for k in [1, 3] {
        let mut e = engine(&gpu, &t, opts(k, 4, 32));
        e.set_prompt_hints(hints(None, &[20]));
        let (_, r0) = e.eval_logits(&gpu, &a).unwrap();
        assert_eq!(r0, 0, "K={k}: a fresh engine reused tokens");
        assert_eq!(e.n_tokens(), 30);
        assert_eq!(e.reusable_prefix_len(&b), 20, "K={k}: reusable_prefix_len");
        let (warm, reused) = e.eval_logits(&gpu, &b).unwrap();
        assert_eq!(reused, 20, "K={k}: the anchor at 20 was not reused");
        assert_eq!(e.last_prefix_report().restored_tokens, 20);
        assert_eq!(e.n_tokens(), b.len());

        let mut cold = engine(&gpu, &t, opts(k, 4, 32));
        let cold_part = cold.prefill_partitioned(&gpu, &b, &[20]).unwrap();
        let cold_one = engine(&gpu, &t, opts(k, 4, 32)).prefill(&gpu, &b).unwrap();
        let (d_part, d_one) = (max_abs_diff(&warm, &cold_part), max_abs_diff(&warm, &cold_one));
        println!("anchor_restore_equals_cold K={k}: vs cold [0, 20] {d_part:.3e}, vs cold one batch {d_one:.3e}");
        assert!(d_part <= SAME_PARTITION_TOL, "K={k}: warm vs cold with the same partition {d_part:e}");
        assert!(d_one <= OTHER_PARTITION_TOL, "K={k}: warm vs unpartitioned cold {d_one:e}");
        assert_eq!(argmax(&warm), argmax(&cold_one), "K={k}: argmax differs from the unpartitioned cold run");
        // The restored recurrent state carries on: the next step agrees too.
        let tok = 18 + b'z' as u32;
        let d_step = max_abs_diff(&e.step(&gpu, tok).unwrap(), &cold.step(&gpu, tok).unwrap());
        assert!(d_step <= SAME_PARTITION_TOL, "K={k}: step after restore {d_step:e}");
    }
}

#[test]
fn no_anchor_means_cold() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let a = toks(30, 2);
    let c = cat(&a[..10], &[260, 261, 262, 263, 264]);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    e.eval_logits(&gpu, &a).unwrap();
    assert_eq!(e.reusable_prefix_len(&c), 0);
    let (l, reused) = e.eval_logits(&gpu, &c).unwrap();
    assert_eq!(reused, 0, "reused tokens with no anchor at the shared prefix");
    let want = engine(&gpu, &t, opts(2, 4, 32)).prefill(&gpu, &c).unwrap();
    let d = max_abs_diff(&l, &want);
    assert!(d <= SAME_PARTITION_TOL, "cold path differs from a fresh engine by {d:e}");
}

/// When the lane's history is a strict prefix of the prompt, only the rest
/// is prefilled; an exact repeat of the history is not a strict prefix.
#[test]
fn history_prefix_continues() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let a = toks(30, 3);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    e.eval_logits(&gpu, &a[..20]).unwrap();
    assert_eq!(e.reusable_prefix_len(&a), 20);
    let (l, reused) = e.eval_logits(&gpu, &a).unwrap();
    assert_eq!(reused, 20);
    let want = engine(&gpu, &t, opts(2, 4, 32)).prefill_partitioned(&gpu, &a, &[20]).unwrap();
    assert!(max_abs_diff(&l, &want) <= SAME_PARTITION_TOL);
    assert_eq!(e.reusable_prefix_len(&a), 0, "the whole history counted as a strict prefix of itself");
    let (again, r2) = e.eval_logits(&gpu, &a).unwrap();
    assert_eq!(r2, 0);
    let cold = engine(&gpu, &t, opts(2, 4, 32)).prefill(&gpu, &a).unwrap();
    assert!(max_abs_diff(&again, &cold) <= SAME_PARTITION_TOL);
}

#[test]
fn base_anchor_is_pinned() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let base = toks(20, 4);
    let tail = toks(40, 5);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    // A growing conversation: prompt i is the base plus 4·i tokens, with its
    // own breakpoint two tokens before its end. The first prompt also takes
    // the pinned base anchor; each takes one more structural anchor, so the
    // ring of 8 overflows and evicts.
    let mut bps = Vec::new();
    for i in 1..=10usize {
        let p = cat(&base, &tail[..4 * i]);
        let bp = 20 + 4 * i - 2;
        bps.push(bp);
        e.set_prompt_hints(hints(Some(20), &[bp]));
        let (_, reused) = e.eval_logits(&gpu, &p).unwrap();
        assert_eq!(reused, if i == 1 { 0 } else { 20 + 4 * (i - 1) }, "prompt {i}: the history did not continue");
    }
    e.set_prompt_hints(PromptHints::default());
    // The oldest structural anchors were evicted (prompts 1-3); the fourth survives.
    let at = |bp: usize| cat(&cat(&base, &tail[..bp - 20]), &[270, 271]);
    assert_eq!(e.reusable_prefix_len(&at(bps[3])), bps[3], "the anchor of prompt 4 was evicted");
    assert_eq!(e.reusable_prefix_len(&at(bps[2])), 20, "the anchor of prompt 3 survived 8 newer anchors");
    // Only the base is shared: the pinned anchor is still there.
    let fresh = cat(&base, &[272, 273, 274, 275]);
    assert_eq!(e.reusable_prefix_len(&fresh), 20);
    let (l, reused) = e.eval_logits(&gpu, &fresh).unwrap();
    assert_eq!(reused, 20, "the pinned base anchor was evicted");
    let want = engine(&gpu, &t, opts(2, 4, 32)).prefill_partitioned(&gpu, &fresh, &[20]).unwrap();
    assert!(max_abs_diff(&l, &want) <= SAME_PARTITION_TOL);
}

/// Review Focus 2: a request after a loop change runs cold at the new count.
#[test]
fn loop_change_is_cold() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let a = toks(30, 6);
    let h = hints(Some(16), &[20]);
    let fresh2 = {
        let mut f = engine(&gpu, &t, opts(2, 4, 32));
        f.set_prompt_hints(h.clone());
        f.eval_logits(&gpu, &a).unwrap().0
    };
    // Prefill at K=4, then switch to 2.
    let mut e = engine(&gpu, &t, opts(4, 4, 32));
    e.set_prompt_hints(h.clone());
    e.eval_logits(&gpu, &a).unwrap();
    e.set_loops(&gpu, 2).unwrap();
    assert_eq!(e.reusable_prefix_len(&a), 0, "anchors taken at K=4 survived set_loops(2)");
    let (l, reused) = e.eval_logits(&gpu, &a).unwrap();
    assert_eq!(reused, 0);
    assert!(max_abs_diff(&l, &fresh2) <= SAME_PARTITION_TOL, "after set_loops(2) differs from a fresh K=2 run");

    // Default 2, a request at 4, then back to the default.
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    e.set_prompt_hints(h.clone());
    e.eval_logits(&gpu, &a).unwrap();
    e.set_loops(&gpu, 4).unwrap();
    assert_eq!(e.eval_logits(&gpu, &a).unwrap().1, 0, "K=2 anchors reused at K=4");
    e.set_loops(&gpu, 2).unwrap();
    let (l, reused) = e.eval_logits(&gpu, &a).unwrap();
    assert_eq!(reused, 0, "K=2 anchors survived a round trip through K=4");
    assert!(max_abs_diff(&l, &fresh2) <= SAME_PARTITION_TOL, "2 -> 4 -> 2 differs from a fresh K=2 run");
}

#[test]
fn overflow_recovers() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let a = toks(30, 7);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    e.eval_logits(&gpu, &a).unwrap();
    let long = toks(CTX + 1, 8);
    let unchanged = |e: &Dory2Gpu, what: &str| {
        assert_eq!(e.n_tokens(), a.len(), "{what} changed n_tokens");
        assert_eq!(e.reusable_prefix_len(&cat(&a, &[19])), a.len(), "{what} changed the history");
    };
    assert!(e.eval_logits(&gpu, &long).is_err(), "eval_logits above ctx accepted");
    unchanged(&e, "eval_logits above ctx");
    let mut sunk = 0;
    let r = e.generate_stream(&gpu, &long, 4, None, &mut |_| {
        sunk += 1;
        true
    });
    assert!(r.is_err(), "a prompt above ctx accepted by generate_stream");
    assert_eq!(sunk, 0, "a rejected generation emitted tokens");
    unchanged(&e, "generate_stream above ctx");
    assert!(e.prime_prefix(&gpu, &long, true).is_err(), "prime_prefix above ctx accepted");
    unchanged(&e, "prime_prefix above ctx");
    assert!(e.eval_logits_batch(&gpu, &a, &[&toks(CTX - a.len() + 1, 9)]).is_err(), "batch above ctx accepted");
    unchanged(&e, "eval_logits_batch above ctx");
    assert!(e.eval_logits(&gpu, &cat(&a, &[9999])).is_err(), "a token outside the vocabulary accepted");
    unchanged(&e, "an out-of-vocabulary token");

    // The lane carries on where it was, and a cold prompt matches a fresh engine.
    let ax = cat(&a, &[19]);
    let (l, reused) = e.eval_logits(&gpu, &ax).unwrap();
    assert_eq!(reused, a.len());
    let want = engine(&gpu, &t, opts(2, 4, 32)).prefill_partitioned(&gpu, &ax, &[a.len()]).unwrap();
    assert!(max_abs_diff(&l, &want) <= SAME_PARTITION_TOL);
    let b = toks(25, 10);
    let (l, reused) = e.eval_logits(&gpu, &b).unwrap();
    assert_eq!(reused, 0);
    assert!(max_abs_diff(&l, &engine(&gpu, &t, opts(2, 4, 32)).prefill(&gpu, &b).unwrap()) <= SAME_PARTITION_TOL);
}

#[test]
fn stops_on_eos() {
    let Some(gpu) = maybe_gpu() else { return };
    let ids = prompt();
    for stop in [11u32, 2] {
        let t = toy_biased(stop, 100.0);
        let mut e = engine(&gpu, &t, opts(2, 4, 32));
        let (got, _) = generate(&mut e, &gpu, &ids, 8, None);
        assert_eq!(got, vec![stop], "greedy generation did not stop after id {stop}");
        let cfg = SampleCfg { temp: 1.0, ..SampleCfg::greedy() };
        let mut e = engine(&gpu, &t, opts(2, 4, 32));
        let (got, _) = generate(&mut e, &gpu, &ids, 8, Some((&cfg, 3)));
        assert_eq!(got, vec![stop], "sampled generation did not stop after id {stop}");
    }
}

/// Greedy `generate_stream` is prefill then argmax-and-step; generated
/// tokens extend the history; the sink can stop it; a seed fixes sampling.
#[test]
fn generate_matches_stepping() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt();
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    let (got, cached) = generate(&mut e, &gpu, &ids, 6, None);
    assert_eq!(cached, 0);
    let mut r = engine(&gpu, &t, opts(2, 4, 32));
    let mut logits = r.prefill(&gpu, &ids).unwrap();
    let mut want = Vec::new();
    loop {
        let tok = argmax(&logits) as u32;
        want.push(tok);
        if tok == 2 || tok == 11 || want.len() == 6 {
            break;
        }
        logits = r.step(&gpu, tok).unwrap();
    }
    assert_eq!(got, want, "greedy generation differs from prefill + argmax steps");
    // The emitted tokens but the last went through the lane.
    assert_eq!(e.n_tokens(), ids.len() + got.len() - 1);
    let next = cat(&cat(&ids, &got), &[19]);
    assert_eq!(e.reusable_prefix_len(&next), ids.len() + got.len() - 1);
    let (_, reused) = e.eval_logits(&gpu, &next).unwrap();
    assert_eq!(reused, ids.len() + got.len() - 1, "generated tokens did not extend the history");

    // The sink returning false stops generation after that token.
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    let mut seen = 0;
    let (n, _) = e
        .generate_stream(&gpu, &ids, 6, None, &mut |_| {
            seen += 1;
            seen < 2
        })
        .unwrap();
    assert_eq!((n, seen), (2, 2));
    assert_eq!(e.generate_stream(&gpu, &ids, 0, None, &mut |_| panic!("max_new 0 emitted")).unwrap(), (0, 0));

    // Sampling is fixed by the seed, differs from greedy, and depends on the seed.
    let cfg = SampleCfg { temp: 1.5, ..SampleCfg::greedy() };
    let sampled = |seed: u64| generate(&mut engine(&gpu, &t, opts(2, 4, 32)), &gpu, &ids, 12, Some((&cfg, seed))).0;
    let greedy12 = generate(&mut engine(&gpu, &t, opts(2, 4, 32)), &gpu, &ids, 12, None).0;
    let (s1, s2, s3) = (sampled(42), sampled(42), sampled(43));
    println!("generate_matches_stepping: greedy {greedy12:?}, seed 42 {s1:?}, seed 43 {s3:?}");
    assert_eq!(s1, s2, "the same seed gave different samples");
    assert_ne!(s1, greedy12, "sampling at temperature 1.5 gave the greedy tokens");
    assert_ne!(s1, s3, "a different seed gave the same samples");
}

#[test]
fn empty_suffix_rejected() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    let p = toks(20, 11);
    for sufs in [&[&[][..]][..], &[&[19u32, 20][..], &[][..]]] {
        let err = e.eval_logits_batch(&gpu, &p, sufs).err().expect("empty suffix accepted");
        assert!(err.to_string().contains("empty suffix in eval_logits_batch"), "{err}");
    }
    assert_eq!(e.n_tokens(), 0, "a rejected batch changed the lane");
    assert_eq!(e.eval_logits_batch(&gpu, &p, &[]).unwrap().0.len(), 0);
}

/// `prime_prefix` primes `prefix` (or all but its last token without
/// `allow_exact`) and anchors there; a later prompt restores it.
#[test]
fn prime_prefix_anchors() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let p = toks(24, 12);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    assert_eq!(e.num_slots(), 1);
    assert_eq!(e.prime_prefix(&gpu, &p, false).unwrap(), p.len() - 1);
    assert_eq!(e.n_tokens(), p.len() - 1);
    assert_eq!(e.prime_prefix(&gpu, &p, true).unwrap(), p.len());
    assert_eq!(e.n_tokens(), p.len());
    assert_eq!(e.prime_prefix(&gpu, &[], true).unwrap(), 0);
    // Move the lane past the prefix, then come back to it. (A prompt that
    // diverges before the anchor overwrites the KV the anchor relies on.)
    e.eval_logits(&gpu, &cat(&p, &toks(10, 13))).unwrap();
    let q = cat(&p, &[19, 20, 21]);
    assert_eq!(e.reusable_prefix_len(&q), p.len());
    let (l, reused) = e.eval_logits(&gpu, &q).unwrap();
    assert_eq!(reused, p.len());
    // Priming exact took [0, 23] then [23, 24].
    let want = engine(&gpu, &t, opts(2, 4, 32)).prefill_partitioned(&gpu, &q, &[23, 24]).unwrap();
    assert!(max_abs_diff(&l, &want) <= SAME_PARTITION_TOL);
}

/// A prompt that diverges before an anchor rewrites the KV under it, so the
/// anchor goes; restoring it would pair its state with another prompt's KV.
#[test]
fn overwritten_anchor_is_dropped() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let a = toks(30, 14);
    let b = cat(&a[..20], &[250, 251, 252, 253, 254]);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    e.set_prompt_hints(hints(None, &[20]));
    e.eval_logits(&gpu, &a).unwrap();
    e.set_prompt_hints(PromptHints::default());
    assert_eq!(e.reusable_prefix_len(&b), 20);
    // Diverges at 10: cold, and its KV replaces a's from position 0.
    e.eval_logits(&gpu, &cat(&a[..10], &toks(15, 15))).unwrap();
    assert_eq!(e.reusable_prefix_len(&b), 0, "an anchor survived a rewrite of the KV below it");
    let (l, reused) = e.eval_logits(&gpu, &b).unwrap();
    assert_eq!(reused, 0);
    assert!(max_abs_diff(&l, &engine(&gpu, &t, opts(2, 4, 32)).prefill(&gpu, &b).unwrap()) <= SAME_PARTITION_TOL);
}

/// As NemotronH: a prompt that fits runs however large `max_new` is, and
/// generation stops once the lane holds `ctx` tokens, having emitted
/// `ctx - ids.len() + 1` tokens (the last is not fed).
#[test]
fn generation_stops_at_context() {
    let Some(gpu) = maybe_gpu() else { return };
    // Bias an ordinary token so greedy generation never picks a stop id.
    let t = toy_biased(100, 100.0);
    let a = toks(30, 16);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    let (got, _) = generate(&mut e, &gpu, &a, 1000, None);
    assert_eq!(got.len(), CTX - a.len() + 1, "generation did not run to the context limit");
    assert!(got.iter().all(|&x| x == 100), "the biased token was not generated: {got:?}");
    assert_eq!(e.n_tokens(), CTX);
    // A prompt that fills the context emits one token.
    let full = toks(CTX, 17);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    let (got, _) = generate(&mut e, &gpu, &full, 5, None);
    assert_eq!(got.len(), 1);
    assert_eq!(e.n_tokens(), CTX);
}

/// Turn 2 of a chat: the anchor at `pre_gen_end` (just after the final
/// assistant header) serves the next prompt, which re-renders the reply.
#[test]
fn pre_gen_end_anchor_serves_next_turn() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let a = toks(30, 18);
    let mut e = engine(&gpu, &t, opts(2, 4, 32));
    e.set_prompt_hints(PromptHints { pre_gen_end: Some(24), ..Default::default() });
    generate(&mut e, &gpu, &a, 4, None);
    e.set_prompt_hints(PromptHints::default());
    // Diverges right after position 24.
    let b = cat(&a[..24], &[276, 277, 278, 279]);
    assert_eq!(e.reusable_prefix_len(&b), 24);
    let (l, reused) = e.eval_logits(&gpu, &b).unwrap();
    assert_eq!(reused, 24, "the pre_gen_end anchor was not reused");
    let want = engine(&gpu, &t, opts(2, 4, 32)).prefill_partitioned(&gpu, &b, &[24]).unwrap();
    let d = max_abs_diff(&l, &want);
    assert!(d <= SAME_PARTITION_TOL, "turn 2 differs from a cold run with the same partition by {d:e}");
}

#[test]
fn quant_q8_0_and_q4_1_prefill_and_decode_track_bf16() {
    use model::dory2::{dory2_memory_bytes_quant, Dory2Quant};

    assert_eq!(Dory2Quant::parse("bf16").unwrap(), Dory2Quant::Bf16);
    assert_eq!(Dory2Quant::parse("q8_0").unwrap(), Dory2Quant::Q8_0);
    assert_eq!(Dory2Quant::parse("q4_1").unwrap(), Dory2Quant::Q4_1);
    assert!(Dory2Quant::parse("bogus").is_err());

    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let b16 = dory2_memory_bytes_quant(&t.cfg, 2048, 4, Dory2Quant::Bf16);
    let bq8 = dory2_memory_bytes_quant(&t.cfg, 2048, 4, Dory2Quant::Q8_0);
    let bq4 = dory2_memory_bytes_quant(&t.cfg, 2048, 4, Dory2Quant::Q4_1);
    assert!(b16 > bq8 && bq8 > bq4, "expected Bf16 ({b16}) > Q8_0 ({bq8}) > Q4_1 ({bq4})");

    let ids = prompt();
    let mut e_bf = Dory2Gpu::new_with_quant(&gpu, &t.g, &t.sc, opts(2, 4, 32), Dory2Quant::Bf16).unwrap();
    let bf_pf = e_bf.prefill(&gpu, &ids).unwrap();
    let bf_st = e_bf.step(&gpu, 25).unwrap();

    let cosine = |a: &[f32], b: &[f32]| -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt())) as f32
    };

    for (q, min_cos) in [(Dory2Quant::Q8_0, 0.995f32), (Dory2Quant::Q4_1, 0.75)] {
        let mut eq = Dory2Gpu::new_with_quant(&gpu, &t.g, &t.sc, opts(2, 4, 32), q).unwrap();
        assert_eq!(eq.quant(), q);
        let q_pf = eq.prefill(&gpu, &ids).unwrap();
        let q_st = eq.step(&gpu, 25).unwrap();

        // Step-by-step decode (`OP 12` + `OP 14/15` sparse `ffn_down`) must agree with prefill (`OP 13`).
        let mut eq_dec = Dory2Gpu::new_with_quant(&gpu, &t.g, &t.sc, opts(2, 4, 32), q).unwrap();
        let mut dec_last = Vec::new();
        for &tok in &ids {
            dec_last = eq_dec.step(&gpu, tok).unwrap();
        }
        let d_self = max_abs_diff(&q_pf, &dec_last);
        let cos_pf = cosine(&q_pf, &bf_pf);
        let cos_st = cosine(&q_st, &bf_st);
        println!("{q:?}: self prefill-vs-step diff {d_self:.3e}, cos vs BF16 prefill {cos_pf:.5} step {cos_st:.5}");
        assert!(d_self <= BATCH_TOL, "{q:?}: prefill vs step diff {d_self:e} > {BATCH_TOL:e}");
        assert!(cos_pf >= min_cos && cos_st >= min_cos, "{q:?}: cosine vs BF16 ({cos_pf}, {cos_st}) < {min_cos}");
    }
}

#[cfg(target_os = "macos")] // W8A8 prefill (OP 16 / 17) and the MPP / simdgroup GEMMs are Metal-only
#[test]
fn w8a8_nax_prefill_and_metal3_simdgroup_fallback_match_reference() {
    use model::dory2::Dory2Quant;

    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt(); // 20 tokens -> exercises `mm32`
    let short = &ids[..7]; // 7 tokens -> exercises `mm8`

    // 1. Metal 3 `simdgroup_float8x8` `#else` fallback (`disable_mpp = true`, i.e. `LUNATIC_ENABLE_NAX=0`)
    //    must match Metal 4 `MPP` (`device bfloat x device half`) within `BATCH_TOL`.
    let mut e_mpp = Dory2Gpu::new_with_flags(&gpu, &t.g, &t.sc, opts(2, 4, 32), Dory2Quant::Bf16, None, false).unwrap();
    let mut e_sg = Dory2Gpu::new_with_flags(&gpu, &t.g, &t.sc, opts(2, 4, 32), Dory2Quant::Bf16, None, true).unwrap();
    let l_mpp = e_mpp.prefill(&gpu, &ids).unwrap();
    let l_sg = e_sg.prefill(&gpu, &ids).unwrap();
    let d_fb = max_abs_diff(&l_mpp, &l_sg);
    println!("MPP vs Metal3 simdgroup_float8x8 fallback diff: {d_fb:.3e}");
    assert!(d_fb <= 2e-3, "Metal 3 fallback diff {d_fb:e}");
    assert_eq!(argmax(&l_mpp), argmax(&l_sg));

    // 2. M5 NAX `W8A8` (`OP 16 + OP 17` `int8_t x int8_t -> int32_t`) prefill & `BN=8` verify must match FP16 `Q8_0`.
    let mut e_q8_f16 = Dory2Gpu::new_with_flags(&gpu, &t.g, &t.sc, opts(2, 4, 32), Dory2Quant::Q8_0, Some(false), false).unwrap();
    let mut e_q8_i8 = Dory2Gpu::new_with_flags(&gpu, &t.g, &t.sc, opts(2, 4, 32), Dory2Quant::Q8_0, Some(true), false).unwrap();
    assert!(!e_q8_f16.is_w8a8() && e_q8_i8.is_w8a8());
    for slice in [&ids[..], short] {
        e_q8_f16.reset_state(&gpu).unwrap();
        e_q8_i8.reset_state(&gpu).unwrap();
        let lf = e_q8_f16.prefill(&gpu, slice).unwrap();
        let li = e_q8_i8.prefill(&gpu, slice).unwrap();
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in lf.iter().zip(&li) {
            assert!(b.is_finite());
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = (dot / (na.sqrt() * nb.sqrt())) as f32;
        let diff = max_abs_diff(&lf, &li);
        println!("W8A8 NAX n={}: max diff vs Q8_0 FP16 {diff:.3e}, cosine {cos:.6}", slice.len());
        assert!(cos >= 0.998, "W8A8 cosine {cos} < 0.998 (diff {diff:e})");
    }
}

#[test]
fn speculative_burst_edit_matches_plain_decode_on_hit_and_partial_reject() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt();

    // Baseline greedy tokens from `generate_stream`.
    let mut e_ref = engine(&gpu, &t, opts(2, 4, 32));
    let (want, _) = generate(&mut e_ref, &gpu, &ids, 10, None);
    assert_eq!(want.len(), 10);

    // 1. Exact prediction hit (`[ids[len-2..], want]` gives an immediate 3-gram lock into multi-token bursts!).
    let mut pred_exact = ids[ids.len() - 2..].to_vec();
    pred_exact.extend_from_slice(&want);
    let mut e_hit = engine(&gpu, &t, opts(2, 4, 32));
    let mut got_hit = Vec::new();
    let (n_hit, c_hit) = e_hit
        .generate_stream_spec(&gpu, &ids, 10, None, Some(&pred_exact), &[], &mut |tok| {
            got_hit.push(tok);
            true
        })
        .unwrap();
    assert_eq!((n_hit, c_hit), (10, 0));
    assert_eq!(got_hit, want, "100%-accepted BurstEdit diverged from greedy decode");
    assert_eq!(e_hit.n_tokens(), ids.len() + want.len() - 1);

    // 2. Partial prediction mismatch (corrupt token 3 and token 7 to force mid-burst rollback + merged replay!).
    let mut pred_part = pred_exact.clone();
    pred_part[2 + 3] ^= 1;
    pred_part[2 + 7] ^= 1;
    let mut e_part = engine(&gpu, &t, opts(2, 4, 32));
    let mut got_part = Vec::new();
    let (n_part, _) = e_part
        .generate_stream_spec(&gpu, &ids, 10, None, Some(&pred_part), &[], &mut |tok| {
            got_part.push(tok);
            true
        })
        .unwrap();
    assert_eq!(n_part, 10);
    assert_eq!(got_part, want, "partially-rejected BurstEdit diverged after rollback");
    assert_eq!(e_part.n_tokens(), ids.len() + want.len() - 1);

    // Follow-up turn reuses the exact post-burst lane history!
    let follow = cat(&cat(&ids, &want), &[25]);
    assert_eq!(e_part.reusable_prefix_len(&follow), ids.len() + want.len() - 1);
}

#[test]
fn loop_spec_greedy_parity_across_loops_and_followup_turn() {
    use model::dory2::Dory2Quant;
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt();

    // `allow_loop_spec = false` cleanly disables the drafter.
    let e_off = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, opts(2, 4, 32), Dory2Quant::Bf16, false).unwrap();
    assert!(!e_off.has_loop_drafter(), "allow_loop_spec=false must disable loop drafter");

    for loops in [2usize, 3, 4] {
        let mut e_ref = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, opts(loops, 4, 32), Dory2Quant::Bf16, false).unwrap();
        let (want, _) = generate(&mut e_ref, &gpu, &ids, 20, None);
        assert_eq!(want.len(), 20);

        let mut e_spec = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, opts(loops, 4, 32), Dory2Quant::Bf16, true).unwrap();
        assert!(e_spec.has_loop_drafter(), "loop drafter should auto-enable on toy BF16 loops={loops}");
        let mut got = Vec::new();
        let (n_got, _) = e_spec
            .generate_stream_spec(&gpu, &ids, 20, None, None, &[], &mut |tok| {
                got.push(tok);
                true
            })
            .unwrap();
        assert_eq!(n_got, 20);
        assert_eq!(got, want, "loops={loops}: loop-spec greedy diverged from plain decode");
        assert_eq!(e_spec.n_tokens(), ids.len() + want.len() - 1);

        // Next-turn continuation must reuse the lane history and produce matching logits!
        let follow = cat(&cat(&ids, &want), &[25, 26]);
        let (l_ref, r_ref) = e_ref.eval_logits(&gpu, &follow).unwrap();
        let (l_spec, r_spec) = e_spec.eval_logits(&gpu, &follow).unwrap();
        assert_eq!(r_spec, r_ref, "loops={loops}: follow-up reuse mismatch");
        let diff = max_abs_diff(&l_ref, &l_spec);
        assert!(diff < 0.05, "loops={loops}: follow-up logit diff {diff:e} too large");
    }
}

#[test]
fn loop_spec_early_stops_loop_switch_and_sampling() {
    use model::dory2::Dory2Quant;
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let ids = prompt();

    // 1. sink returns false at various cut points, plus max_new caps.
    let mut e_ref = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, opts(4, 4, 32), Dory2Quant::Bf16, false).unwrap();
    let (want_full, _) = generate(&mut e_ref, &gpu, &ids, 18, None);
    for cut in [1usize, 2, 3, 5, 7, 11] {
        let mut e_spec = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, opts(4, 4, 32), Dory2Quant::Bf16, true).unwrap();
        let mut got = Vec::new();
        let (n, _) = e_spec
            .generate_stream_spec(&gpu, &ids, 18, None, None, &[], &mut |tok| {
                got.push(tok);
                got.len() < cut
            })
            .unwrap();
        assert_eq!(n, cut);
        assert_eq!(got, &want_full[..cut], "sink cut={cut} diverged");
        assert_eq!(e_spec.n_tokens(), ids.len() + cut - 1, "sink cut={cut} history length");
    }

    // 2. EOS token inside a speculative batch stops immediately with exact history.
    for eos in [2u32, 11u32] {
        let tb = toy_biased(eos, 100.0);
        let mut eb = Dory2Gpu::new_with_quant_and_spec(&gpu, &tb.g, &tb.sc, opts(4, 4, 32), Dory2Quant::Bf16, true).unwrap();
        let mut got = Vec::new();
        let (n, _) = eb
            .generate_stream_spec(&gpu, &ids, 16, None, None, &[], &mut |tok| {
                got.push(tok);
                true
            })
            .unwrap();
        assert_eq!(got, vec![eos], "eos={eos} must stop on first emitted EOS");
        assert_eq!(n, 1);
        assert_eq!(eb.n_tokens(), ids.len());
    }

    // 3. Context boundary hit inside verify batch.
    let small_ctx = ids.len() + 5;
    let o_small = Dory2Opts { ctx: small_ctx, loops: 4, max_loops: 4, kv_mode: Dory2KvMode::PerLoop, chunk: 32 };
    let mut e_ref_ctx = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, o_small, Dory2Quant::Bf16, false).unwrap();
    let (want_ctx, _) = generate(&mut e_ref_ctx, &gpu, &ids, 64, None);
    let mut e_spec_ctx = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, o_small, Dory2Quant::Bf16, true).unwrap();
    let mut got_ctx = Vec::new();
    let (n_ctx, _) = e_spec_ctx
        .generate_stream_spec(&gpu, &ids, 64, None, None, &[], &mut |tok| {
            got_ctx.push(tok);
            true
        })
        .unwrap();
    assert_eq!(n_ctx, 6, "ctx - ids.len() + 1 = 6 tokens emitted");
    assert_eq!(got_ctx, want_ctx, "ctx boundary output diverged");
    assert_eq!(e_spec_ctx.n_tokens(), small_ctx);

    // 4. Loop switching (4 -> 1 -> 2) with drafter attached + T > 0 sampling.
    let mut e = Dory2Gpu::new_with_quant_and_spec(&gpu, &t.g, &t.sc, opts(4, 4, 32), Dory2Quant::Bf16, true).unwrap();
    let scfg = SampleCfg { temp: 1.0, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    for target_loops in [4usize, 1, 2] {
        e.set_loops(&gpu, target_loops).unwrap();
        let mut got = Vec::new();
        let (n, _) = e
            .generate_stream_spec(&gpu, &ids, 16, Some((&scfg, 42 + target_loops as u64)), None, &[], &mut |tok| {
                got.push(tok);
                true
            })
            .unwrap();
        assert!((1..=16).contains(&n), "sampled loops={target_loops}: n={n}");
        if n < 16 {
            assert!(matches!(got.last(), Some(2 | 11)), "sampled loops={target_loops}: stopped early without EOS: {got:?}");
        }
        assert_eq!(e.n_tokens(), ids.len() + n - 1, "sampled loops={target_loops} history length");
        assert!(got.iter().all(|&tok| (tok as usize) < t.cfg.n_vocab));
        // Confirm follow-up eval_logits stays finite and reuses live state.
        let follow = cat(&cat(&ids, &got), &[20]);
        let (lg, reused) = e.eval_logits(&gpu, &follow).unwrap();
        assert_eq!(reused, ids.len() + n - 1);
        assert!(lg.iter().all(|x| x.is_finite()));
    }

    // 5. Non-zero presence_penalty disables both BurstEdit and loop-spec, matching generate_stream.
    let pcfg = SampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 1.5 };
    e.set_loops(&gpu, 4).unwrap();
    let (want_pp, _) = generate(&mut e, &gpu, &ids, 16, Some((&pcfg, 7)));
    let mut got_pp = Vec::new();
    let (n_pp, _) = e
        .generate_stream_spec(&gpu, &ids, 16, Some((&pcfg, 7)), None, &[], &mut |tok| {
            got_pp.push(tok);
            true
        })
        .unwrap();
    assert_eq!(n_pp, want_pp.len());
    assert_eq!(got_pp, want_pp, "presence_penalty must fall back to generate_stream identically");
}

#[test]
fn eval_logits_batch_segmented_parity_and_invariance() {
    let Some(gpu) = maybe_gpu() else { return };
    let t = toy();
    let prefix = toks(20, 17);
    let s0 = toks(1, 31);
    let s1 = toks(5, 41);
    let s2 = toks(11, 53);
    let s3 = toks(3, 67);
    let suffixes: [&[u32]; 4] = [&s0, &s1, &s2, &s3];

    // Cold sequential reference for every suffix.
    let mut seq_ref = Vec::with_capacity(suffixes.len());
    for s in suffixes {
        let mut e = engine(&gpu, &t, opts(2, 4, 64));
        let full = [prefix.as_slice(), s].concat();
        seq_ref.push(e.eval_logits(&gpu, &full).unwrap().0);
    }

    // Single-pass segmented eval_logits_batch (forward & reversed order).
    let mut e = engine(&gpu, &t, opts(2, 4, 64));
    let (fwd, _) = e.eval_logits_batch(&gpu, &prefix, &suffixes).unwrap();
    let rev_sufs: [&[u32]; 4] = [&s3, &s2, &s1, &s0];
    let (rev, _) = e.eval_logits_batch(&gpu, &prefix, &rev_sufs).unwrap();

    for i in 0..suffixes.len() {
        let ri = suffixes.len() - 1 - i;
        let max_seq = fwd[i]
            .iter()
            .zip(&seq_ref[i])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_ord = fwd[i]
            .iter()
            .zip(&rev[ri])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_seq < 5e-3, "suffix {i} sequential parity max_diff={max_seq}");
        assert_eq!(max_ord, 0.0, "suffix {i} order invariance max_diff={max_ord}");
    }

    // Prefix state stays untouched: a follow-up eval_logits extending `prefix` matches cold baseline.
    let follow = [prefix.as_slice(), &s2].concat();
    let (after, _) = e.eval_logits(&gpu, &follow).unwrap();
    let max_after = after
        .iter()
        .zip(&seq_ref[2])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_after < 5e-3, "follow-up eval_logits after batch max_diff={max_after}");
}

