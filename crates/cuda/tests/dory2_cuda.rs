//! Synthetic parity suite for the native CUDA Dory 2.0 engine (`Dory2Cuda`) on
//! the toy BF16 checkpoint, against the plain-CPU f32 reference (`Dory2Cpu`).
//!
//! Single-token calls compare against the exact CPU reference (`half_operands_in_batches:
//! false`); multi-token batches run the CPU reference in half mode under the same batch
//! partition and use a batch bound, as the Metal suite does. The `QscLinear` M=1
//! path stages activations as BF16, so even a single token differs from the exact
//! reference by up to `TOL_ABS + TOL_REL * |logit|`; every comparison
//! asserts argmax agreement as well.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::dory2::Dory2Cuda;
use cuda::runner::CudaSampleCfg;
use cuda::runtime::{init, Device};
use gguf::Gguf;
use model::dory2::{
    write_toy_dory2_gguf, write_toy_dory2_hf_dir, write_toy_dory2_oracle_gguf, Dory2Config, Dory2Cpu,
    Dory2CpuOpts, Dory2CpuState, Dory2KvMode, Dory2Opts, Dory2Quant, Dory2ToyOpts, ToyHfKind,
};
use model::dory2_hf::open_or_build_dory2_hf_cache;
use prefix_cache::PromptHints;
use sidecar::Sidecar;

const CTX: usize = 64;
/// Every layer's projection output token: the toy biases this token's logit by +100,
/// so both engines must return it at every position.
const X_TOKEN: u32 = 106;
/// Parity bound against the CPU reference: `|gpu - cpu| <= TOL_ABS + TOL_REL *
/// |cpu|`. Unlike the Metal engine's private f32-activation GEMV, every CUDA
/// projection goes through `QscLinear`, whose BF16 path stages its activation
/// vector as BF16 (2^-9 relative), so even a single token is not the CPU's
/// exact-f32 arithmetic. On this 52-layer, width-96 toy that staging compounds
/// to a measured worst difference of 0.15 (1 token, on a logit biased to ~82),
/// 0.42 (20-token batch, logit ~117) and `|gpu - cpu| / (1 + |cpu|)` 3.6e-2 on
/// near-zero logits; every comparison prints its measured figures. A real
/// kernel error (the convolution tail stride, once) showed up at ~7.0 absolute.
const TOL_ABS: f32 = 1e-1;
const TOL_REL: f32 = 2e-2;
/// Parity bound of the native-cache engine against the exact-f32 CPU reference
/// on its F32 oracle GGUF (`half_operands_in_batches: false`): `|gpu - cpu| <=
/// NATIVE_ABS + NATIVE_REL * |cpu|`. The oracle holds the cache's own dequantized
/// weights, so the figure is the GPU's quantized activation staging (BF16 and
/// `Q8_1_16`), which compounds through 52 layers and up to 4 loops. On this toy
/// (E=128, FF=256) the worst measured difference is 0.66 absolute (0.116 scaled)
/// at K=2 for one token and 0.62 absolute (0.054 scaled) for four tokens at K=1;
/// the `--bf16` cache against the same oracle measures 0.18 / 0.094. Every
/// comparison also asserts the argmax is the +100-biased token; on its own that
/// only guards catastrophic error (the +100 bias dominates the row).
const NATIVE_ABS: f32 = 1.0;
const NATIVE_REL: f32 = 0.15;
/// Bound between the `native` and the `--bf16` cache of the same toy: the two
/// hold different weights (NVFP4 / Q8 vs lossless BF16), so the figure is the
/// checkpoint's quantization error. Measured worst: 0.78 absolute, 0.098 scaled
/// over four tokens at K=2.
const QUANT_ABS: f32 = 1.0;
const QUANT_REL: f32 = 2e-2;
/// Bound between two GPU paths of the same arithmetic (a 4-token batch vs a
/// 3-token batch plus an M=1 decode step): the GEMM tile shapes may differ.
/// Measured on the toy: 0.000000 (today's kernels agree bit for bit); the bound
/// stays loose enough for a kernel dispatch change that is not bit-exact.
const STEP_ABS: f32 = 1e-1;
const STEP_REL: f32 = 2e-2;
/// Bound between two GPU runs that should be arithmetically identical (a cold
/// engine vs one whose lane was reset, same batch partition).
const EXACT_TOL: f32 = 1e-6;

fn test_device_ord() -> Option<usize> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    let ord = std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    if let Err(e) = init() {
        if req {
            panic!("CUDA required: {e}");
        }
        return None;
    }
    match Device::get(ord) {
        Ok(_) => Some(ord),
        Err(e) => {
            if req {
                panic!("CUDA device required: {e}");
            }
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

/// The toy with an optional `+100` bias on one token's logit; without it the
/// logits are an ordinary distribution (so seeded sampling has choices to make).
fn toy_with(logit_bias: Option<(u32, f32)>) -> Toy {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("toy.gguf");
    let cfg = write_toy_dory2_gguf(&path, &Dory2ToyOpts { seed: 11, logit_bias }).unwrap();
    let g = Gguf::open(&path).unwrap();
    sidecar::build(&g, &path.with_extension("qsc"), 4096).unwrap();
    let sc = Sidecar::open(&path.with_extension("qsc")).unwrap();
    Toy { _dir: dir, g, sc, cfg }
}

fn toy() -> Toy {
    toy_with(Some((X_TOKEN, 100.0)))
}

fn opts(ctx: usize, loops: usize, max_loops: usize, chunk: usize) -> Dory2Opts {
    Dory2Opts { ctx, loops, max_loops, kv_mode: Dory2KvMode::PerLoop, chunk }
}

fn engine(ord: usize, t: &Toy, o: Dory2Opts) -> Result<Dory2Cuda> {
    Dory2Cuda::open_on_device(Device::get(ord)?, &t.g, &t.sc, o.ctx, o.chunk, o)
}

fn cpu(t: &Toy, half: bool) -> Dory2Cpu {
    Dory2Cpu::open(&t.g, Dory2CpuOpts { half_operands_in_batches: half }).unwrap()
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0
}

/// `(max |gpu - cpu|, max |gpu - cpu| / (1 + |cpu|))`, asserting every GPU
/// logit is finite and the row lengths agree.
fn diff_stats(what: &str, gpu: &[f32], cpu: &[f32]) -> (f32, f32) {
    assert_eq!(gpu.len(), cpu.len(), "{what}: logit row lengths differ");
    let mut abs = 0f32;
    let mut scaled = 0f32;
    for (i, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
        assert!(g.is_finite(), "{what}: GPU logit {i} = {g}");
        abs = abs.max((g - c).abs());
        scaled = scaled.max((g - c).abs() / (1.0 + c.abs()));
    }
    (abs, scaled)
}

/// Assert `|gpu - cpu| <= abs_tol + rel_tol * |cpu|` elementwise (and by
/// argmax when asked), printing the measured absolute and relative figures.
fn assert_matches(what: &str, gpu: &[f32], cpu: &[f32], abs_tol: f32, rel_tol: f32, argmax_eq: bool) {
    let (abs, scaled) = diff_stats(what, gpu, cpu);
    eprintln!("{what}: max |gpu - cpu| = {abs:.6}, max |gpu - cpu|/(1+|cpu|) = {scaled:.6}");
    if argmax_eq {
        assert_eq!(argmax(gpu), argmax(cpu), "{what}: argmax differs ({:?} vs {:?})", argmax(gpu), argmax(cpu));
    }
    let worst = gpu
        .iter()
        .zip(cpu)
        .fold(f32::NEG_INFINITY, |m, (&g, &c)| m.max((g - c).abs() - rel_tol * c.abs()));
    assert!(
        worst <= abs_tol,
        "{what}: |gpu - cpu| - {rel_tol} * |cpu| = {worst:.6} exceeds {abs_tol:.3} (abs {abs:.6}, scaled {scaled:.6})"
    );
}

/// Two GPU runs of the same arithmetic (same batch partition, same loop count,
/// one cold engine vs one whose lane was reset) must agree exactly.
fn assert_identical(what: &str, a: &[f32], b: &[f32]) {
    let (abs, _) = diff_stats(what, a, b);
    eprintln!("{what}: max |a - b| = {abs:.6}");
    assert_eq!(argmax(a), argmax(b), "{what}: argmax differs");
    assert!(abs <= EXACT_TOL, "{what}: max |a - b| = {abs:.6} exceeds {EXACT_TOL:e}");
}

fn cpu_last(c: &Dory2Cpu, st: &mut Dory2CpuState, ids: &[u32]) -> Vec<f32> {
    c.eval_last(st, ids).unwrap()
}

/// Feed `ids` to the CPU reference in the batches given by the interior `bounds`.
fn cpu_partitioned(c: &Dory2Cpu, st: &mut Dory2CpuState, ids: &[u32], bounds: &[usize]) -> Vec<f32> {
    let mut cuts = vec![0];
    cuts.extend_from_slice(bounds);
    cuts.push(ids.len());
    let mut last = Vec::new();
    for w in cuts.windows(2) {
        last = cpu_last(c, st, &ids[w[0]..w[1]]);
    }
    last
}

/// Twenty byte-token ids (ids 0-17 are control and marker tokens).
fn prompt() -> Vec<u32> {
    b"The quick brown fox!".iter().map(|&b| 18 + b as u32).collect()
}

/// A different short prompt sharing no prefix with [`prompt`].
fn other_prompt() -> Vec<u32> {
    b"Zzz".iter().map(|&b| 18 + b as u32).collect()
}

#[test]
fn dory2_cuda_eval_logits_matches_cpu_at_each_loop_count() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let p = prompt();
    let exact = cpu(&t, false);
    let half = cpu(&t, true);
    let mut worst_dec = 0f32;
    let mut worst_batch = 0f32;
    for k in 1..=4usize {
        let mut e = engine(ord, &t, opts(CTX, k, 4, 32))?;
        // Single token: the exact M=1 decode path against the exact CPU reference.
        let mut st_exact = exact.new_state(k);
        let (lg1, reused) = e.eval_logits(&p[..1])?;
        assert_eq!(reused, 0, "K={k}: first token must be cold");
        let c1 = cpu_last(&exact, &mut st_exact, &p[..1]);
        assert_matches(&format!("K={k} 1 token"), &lg1, &c1, TOL_ABS, TOL_REL, true);
        assert_eq!(argmax(&lg1), X_TOKEN as usize, "K={k} 1 token: biased token must win");
        worst_dec = worst_dec.max(diff_stats("1 tok", &lg1, &c1).1);

        // Six tokens in one batch against the half-mode CPU reference, same partition.
        e.reset_state()?;
        let mut st_half = half.new_state(k);
        let (lg6, reused) = e.eval_logits(&p[..6])?;
        assert_eq!(reused, 0, "K={k}: after reset_state the prompt must be cold");
        let c6 = cpu_last(&half, &mut st_half, &p[..6]);
        assert_matches(&format!("K={k} 6 tokens"), &lg6, &c6, TOL_ABS, TOL_REL, true);
        assert_eq!(argmax(&lg6), X_TOKEN as usize, "K={k} 6 tokens: biased token must win");
        worst_batch = worst_batch.max(diff_stats("6 tok", &lg6, &c6).0);
        assert_eq!(e.loops(), k);
        assert_eq!(e.max_loops(), 4);
        assert_eq!(e.slot_ctx_cap(), CTX);
    }
    eprintln!("measured: worst 1-token scaled diff {worst_dec:.6}, worst 6-token abs diff {worst_batch:.6}");
    Ok(())
}

#[test]
fn dory2_cuda_chunked_prefill_carries_state_and_kv() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let p = prompt(); // 20 tokens
    assert_eq!(p.len(), 20);
    let half = cpu(&t, true);
    let k = 2usize;

    // Engine A: chunk 8 -> batches 8, 8, 4. Engine B: chunk 32 -> one batch of 20.
    let mut a = engine(ord, &t, opts(CTX, k, 4, 8))?;

    let mut st_chunked = half.new_state(k);
    let (mut logits_a, _) = a.eval_logits(&p)?;
    let mut cpu_a = cpu_partitioned(&half, &mut st_chunked, &p, &[8, 16]);
    assert_matches("K=2 chunked 20-token prompt", &logits_a, &cpu_a, TOL_ABS, TOL_REL, true);

    let mut b = engine(ord, &t, opts(CTX, k, 4, 32))?;
    let mut st_one = half.new_state(k);
    let (mut logits_b, hit) = b.eval_logits(&p)?;
    assert_eq!(hit, 0, "one-part engine must start cold");
    let mut cpu_b = cpu_partitioned(&half, &mut st_one, &p, &[]);
    assert_matches("K=2 one-part 20-token prompt", &logits_b, &cpu_b, TOL_ABS, TOL_REL, true);

    // Chunked and one-part prefill of the same tokens agree (partitions differ, so
    // the bound is the partition tolerance; argmax must match).
    assert_matches("K=2 chunked vs one-part prefill", &logits_a, &logits_b, TOL_ABS, TOL_REL, true);

    // Decode two more tokens on both engines and on both CPU partitions.
    for step in 0..2 {
        let tok = argmax(&logits_a) as u32;
        assert_eq!(tok as usize, X_TOKEN as usize, "step {step}: biased token must win");
        logits_a = a.step(tok)?;
        cpu_a = cpu_last(&half, &mut st_chunked, &[tok]);
        assert_matches(&format!("chunked decode step {step}"), &logits_a, &cpu_a, TOL_ABS, TOL_REL, true);

        logits_b = b.step(tok)?;
        cpu_b = cpu_last(&half, &mut st_one, &[tok]);
        assert_matches(&format!("one-part decode step {step}"), &logits_b, &cpu_b, TOL_ABS, TOL_REL, true);

        assert_matches(
            &format!("chunked vs one-part decode step {step}"),
            &logits_a,
            &logits_b,
            TOL_ABS,
            TOL_REL,
            true,
        );
    }
    Ok(())
}

#[test]
fn dory2_cuda_set_loops_resets_the_lane() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let p = prompt();
    let mut e = engine(ord, &t, opts(CTX, 4, 4, 32))?;
    let (warm, _) = e.eval_logits(&p[..6])?;
    assert_eq!(argmax(&warm), X_TOKEN as usize, "K=4 warm prompt: biased token must win");

    // A different K resets the lane: the next request is cold and equals a fresh K=2 engine.
    e.set_loops(2)?;
    let (after, reused) = e.eval_logits(&p[6..12])?;
    assert_eq!(reused, 0, "a loop-count change must drop the lane (reused == 0)");

    let mut fresh = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (cold, reused) = fresh.eval_logits(&p[6..12])?;
    assert_eq!(reused, 0);
    assert_identical("K=2 after set_loops vs fresh K=2 engine", &after, &cold);

    // The same K is a no-op: the cached prompt is still reusable as a prefix
    // of a longer prompt (a repeated prompt itself reuses 0: the DeltaProduct
    // state at the prompt end cannot be truncated to an earlier position).
    e.set_loops(2)?;
    let reused = e.eval_logits(&p[6..12])?.1;
    assert_eq!(reused, 0, "a repeated prompt keeps no state to truncate to");
    let mut probe = p[6..12].to_vec();
    probe.push(p[12]);
    let (_, reused) = e.eval_logits(&probe)?;
    assert_eq!(reused, 6, "the same K must keep the lane's cached prefix");
    e.set_loops(2)?;
    assert_eq!(e.loops(), 2);

    assert!(e.set_loops(5).is_err(), "loop count above max_loops must be an error");
    assert!(e.set_loops(0).is_err(), "loop count 0 must be an error");
    assert_eq!(e.loops(), 2, "a rejected loop count leaves the lane's K intact");
    Ok(())
}

#[test]
fn dory2_cuda_context_limit_is_enforced_at_load_and_at_eval() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    // Load-time check against the model's trained context (`dory2.context_length`).
    let over = t.cfg.n_ctx_train + 1;
    let err = engine(ord, &t, opts(over, 2, 4, 32)).err().expect("ctx above dory2.context_length must fail at open");
    let msg = format!("{err:#}");
    assert!(msg.contains("dory2.context_length"), "open error must name dory2.context_length, got: {msg}");
    // The trained length itself is accepted (a small chunk keeps the scratch small).
    let _ = engine(ord, &t, opts(t.cfg.n_ctx_train, 1, 4, 8))?;

    // A prompt that would reach past `ctx` errors and leaves the lane's state intact.
    let mut e = engine(ord, &t, opts(32, 2, 4, 8))?;
    let p = prompt();
    let (before, _) = e.eval_logits(&p[..16])?;
    assert_eq!(argmax(&before), X_TOKEN as usize);
    let long: Vec<u32> = (0..40).map(|i| 18 + (i % 60) as u32).collect();
    let err = e.eval_logits(&long).err().expect("a prompt longer than ctx must error");
    assert!(format!("{err:#}").to_lowercase().contains("context"), "eval error must mention the context: {err:#}");
    // The history was not touched: a 17-token prompt with the cached 16 tokens
    // as its prefix still reuses all 16.
    let mut probe = p[..16].to_vec();
    probe.push(18);
    let (_, reused) = e.eval_logits(&probe)?;
    assert_eq!(reused, 16, "a rejected prompt must leave the cached history intact");
    // And a prompt sharing no prefix with the lane runs cold.
    let (after, reused) = e.eval_logits(&p[6..12])?;
    assert_eq!(reused, 0);
    assert_eq!(argmax(&after), X_TOKEN as usize);
    // And a different prompt runs cold and equals a fresh engine (no corrupted KV/state).
    let mut fresh = engine(ord, &t, opts(32, 2, 4, 8))?;
    let q = other_prompt();
    assert_ne!(q[0], p[0], "the second prompt must share no prefix token");
    let (gpu_q, reused) = e.eval_logits(&q)?;
    assert_eq!(reused, 0, "an unrelated prompt must run cold");
    let (fresh_q, _) = fresh.eval_logits(&q)?;
    assert_identical("eval after a rejected prompt vs a fresh engine", &gpu_q, &fresh_q);
    Ok(())
}

/// The toy HF checkpoint's stored formats: NVFP4 on the 128-wide (and the
/// 64-wide `loop_adapter_up`) sidecar matrices, MXFP8 on the 96-wide
/// `attn_output` / `ssm_out`, BF16 on the embedding and the conditioning
/// matrices the importer keeps in the GGUF.
fn hf_toy_kind(name: &str) -> ToyHfKind {
    if name.ends_with("attn_output.weight") || name.ends_with("ssm_out.weight") {
        ToyHfKind::Mxfp8
    } else if name == "output.weight"
        || name == "state_update.weight"
        || name.ends_with(".attn_q.weight")
        || name.ends_with(".attn_k.weight")
        || name.ends_with(".attn_v.weight")
        || name.ends_with(".attn_gate.weight")
        || name.ends_with(".ffn_up.weight")
        || name.ends_with(".ffn_down.weight")
        || name.ends_with(".ssm_alpha.weight")
        || name.ends_with(".ssm_beta.weight")
        || name.ends_with(".loop_adapter_down.weight")
        || name.ends_with(".loop_adapter_up.weight")
    {
        ToyHfKind::Nvfp4
    } else {
        ToyHfKind::Bf16
    }
}

/// A toy HF checkpoint directory (`write_toy_dory2_hf_dir`, biased like the
/// BF16 toy) plus the F32 oracle GGUF written from its native cache.
struct HfToy {
    _dir: tempfile::TempDir,
    hf: std::path::PathBuf,
    oracle: Gguf,
}

fn hf_toy() -> HfToy {
    let dir = tempfile::tempdir().unwrap();
    let hf = dir.path().join("hf");
    write_toy_dory2_hf_dir(
        &hf,
        &Dory2ToyOpts { seed: 11, logit_bias: Some((X_TOKEN, 100.0)) },
        &hf_toy_kind,
    )
    .unwrap();
    let path = dir.path().join("oracle.gguf");
    write_toy_dory2_oracle_gguf(&hf, &path).unwrap();
    let oracle = Gguf::open(&path).unwrap();
    HfToy { _dir: dir, hf, oracle }
}

#[test]
fn dory2_cuda_native_cache_matches_oracle() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let h = hf_toy();
    let p = prompt();
    // Exact-f32 CPU reference on the dequantized weights of the cache, so the
    // measured figure is the GPU's activation staging, not CPU f16 rounding.
    let cpu = Dory2Cpu::open(&h.oracle, Dory2CpuOpts { half_operands_in_batches: false })?;
    let (g, sc) = open_or_build_dory2_hf_cache(&h.hf, false)?;
    let mut worst1 = 0f32;
    let mut worst4 = 0f32;
    for k in 1..=4usize {
        let mut e = Dory2Cuda::open_on_device(Device::get(ord)?, &g, &sc, CTX, 32, opts(CTX, k, 4, 32))?;
        assert_eq!(e.quant(), Dory2Quant::Native, "K={k}: the native cache must report quant native");
        let summary = e.backend_summary();
        assert!(
            summary.contains("dory2") && summary.contains("native"),
            "K={k}: backend summary {summary:?} must name dory2 and native"
        );

        // One token against the exact CPU reference.
        let mut st1 = cpu.new_state(k);
        let (lg1, reused) = e.eval_logits(&p[..1])?;
        assert_eq!(reused, 0, "K={k}: first token must be cold");
        let c1 = cpu_last(&cpu, &mut st1, &p[..1]);
        assert_eq!(argmax(&lg1), X_TOKEN as usize, "K={k} 1 token: biased token must win");
        assert_matches(&format!("native K={k} 1 token"), &lg1, &c1, NATIVE_ABS, NATIVE_REL, true);
        worst1 = worst1.max(diff_stats("1 tok", &lg1, &c1).0);

        // Four tokens in one batch against the same exact reference.
        e.reset_state()?;
        let mut st4 = cpu.new_state(k);
        let (lg4, reused) = e.eval_logits(&p[..4])?;
        assert_eq!(reused, 0, "K={k}: after reset_state the prompt must be cold");
        let c4 = cpu_last(&cpu, &mut st4, &p[..4]);
        assert_eq!(argmax(&lg4), X_TOKEN as usize, "K={k} 4 tokens: biased token must win");
        assert_matches(&format!("native K={k} 4 tokens"), &lg4, &c4, NATIVE_ABS, NATIVE_REL, true);
        worst4 = worst4.max(diff_stats("4 tok", &lg4, &c4).0);
    }
    eprintln!("native cache vs oracle: worst 1-token abs diff {worst1:.6}, worst 4-token abs diff {worst4:.6}");

    // The `--bf16` cache of the same checkpoint opened as Dory2Quant::Bf16
    // matches the same oracle.
    let (gb, scb) = open_or_build_dory2_hf_cache(&h.hf, true)?;
    let mut eb = Dory2Cuda::open_on_device(Device::get(ord)?, &gb, &scb, CTX, 32, opts(CTX, 2, 4, 32))?;
    assert_eq!(eb.quant(), Dory2Quant::Bf16);
    let summary = eb.backend_summary();
    assert!(summary.contains("dory2") && summary.contains("bf16"), "backend summary {summary:?}");
    let mut stb = cpu.new_state(2);
    let (lgb, _) = eb.eval_logits(&p[..4])?;
    let cb = cpu_last(&cpu, &mut stb, &p[..4]);
    assert_matches("bf16 cache K=2 4 tokens", &lgb, &cb, NATIVE_ABS, NATIVE_REL, true);
    Ok(())
}

#[test]
fn dory2_cuda_native_and_bf16_caches_agree() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let h = hf_toy();
    let p = prompt();
    let (gn, scn) = open_or_build_dory2_hf_cache(&h.hf, false)?;
    let (gb, scb) = open_or_build_dory2_hf_cache(&h.hf, true)?;
    let mut en = Dory2Cuda::open_on_device(Device::get(ord)?, &gn, &scn, CTX, 32, opts(CTX, 2, 4, 32))?;
    let mut eb = Dory2Cuda::open_on_device(Device::get(ord)?, &gb, &scb, CTX, 32, opts(CTX, 2, 4, 32))?;
    assert_eq!(en.quant(), Dory2Quant::Native);
    assert_eq!(eb.quant(), Dory2Quant::Bf16);
    let (ln, _) = en.eval_logits(&p[..4])?;
    let (lb, _) = eb.eval_logits(&p[..4])?;
    assert_eq!(argmax(&ln), X_TOKEN as usize, "native: biased token must win");
    assert_eq!(argmax(&lb), X_TOKEN as usize, "bf16: biased token must win");
    // The two caches store different weights (NVFP4 / Q8 vs lossless BF16), so
    // this difference is the quantization error of the checkpoint itself.
    let (abs, scaled) = diff_stats("native vs bf16", &ln, &lb);
    eprintln!(
        "native vs bf16 cache: max |native - bf16| = {abs:.6}, max |native - bf16|/(1+|bf16|) = {scaled:.6} (the quantization figure)"
    );
    let worst = ln
        .iter()
        .zip(&lb)
        .fold(f32::NEG_INFINITY, |m, (&n, &b)| m.max((n - b).abs() - QUANT_REL * b.abs()));
    assert!(worst <= QUANT_ABS, "native vs bf16: |native - bf16| - {QUANT_REL} * |bf16| = {worst:.6} exceeds {QUANT_ABS}");
    Ok(())
}

#[test]
fn dory2_cuda_eval_logits_batch_invariants() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let prefix = prompt(); // 20 tokens
    let suffixes: Vec<Vec<u32>> = [b"core".as_slice(), b"few".as_slice(), b"semantics".as_slice(), b"Z".as_slice()]
        .iter()
        .map(|s| s.iter().map(|&b| 18 + b as u32).collect())
        .collect();
    let refs: Vec<&[u32]> = suffixes.iter().map(|s| s.as_slice()).collect();

    let mut e = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (rows, reused) = e.eval_logits_batch(&prefix, &refs)?;
    assert_eq!(rows.len(), 4);
    assert_eq!(reused, 3 * prefix.len(), "every suffix after the first reuses the whole prefix");
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(argmax(row), X_TOKEN as usize, "suffix {i}: the biased token must win");
    }

    // Each suffix matches a cold engine's single-suffix batch within the GEMM-vs-GEMV
    // partition tolerance (and preserves argmax); reverse-order invariance below stays bit-exact.
    for (i, s) in refs.iter().enumerate() {
        let mut fresh = engine(ord, &t, opts(CTX, 2, 4, 32))?;
        let (one, hit) = fresh.eval_logits_batch(&prefix, &[s])?;
        assert_eq!(hit, 0, "suffix {i}: a fresh engine primes the prefix cold");
        assert_matches(&format!("batch suffix {i} vs one-suffix batch"), &rows[i], &one[0], TOL_ABS, TOL_REL, true);
    }

    // The chat turn after the batch still reuses the prefix (Review Focus 3).
    let mut chat = prefix.clone();
    chat.extend(b"q!9".iter().map(|&b| 18 + b as u32));
    let (chat_logits, hit) = e.eval_logits(&chat)?;
    assert_eq!(hit, prefix.len(), "the batch must leave the prefix anchor restorable");
    assert_eq!(argmax(&chat_logits), X_TOKEN as usize);
    // A cold engine runs that turn as one batch, so the bound is the partition
    // tolerance rather than exactness.
    let mut fresh = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (cold_chat, cold_hit) = fresh.eval_logits(&chat)?;
    assert_eq!(cold_hit, 0);
    assert_matches("chat turn after a batch vs cold", &chat_logits, &cold_chat, TOL_ABS, TOL_REL, true);

    // Reverse order: no cross-suffix leakage (0.00000000).
    let mut reversed: Vec<&[u32]> = refs.clone();
    reversed.reverse();
    let mut rev = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (rev_rows, rev_reused) = rev.eval_logits_batch(&prefix, &reversed)?;
    assert_eq!(rev_reused, 3 * prefix.len());
    for (i, row) in rev_rows.iter().enumerate() {
        assert_identical(&format!("reversed suffix {i}"), row, &rows[refs.len() - 1 - i]);
    }

    // Repeating a batch on the same engine reuses the primed prefix in full.
    let (again, hit) = e.eval_logits_batch(&prefix, &refs[..1])?;
    assert_eq!(hit, prefix.len(), "the primed prefix anchor is still there");
    // Repeating a batch with fewer suffixes matches within the GEMM partition tolerance.
    assert_matches("repeated batch suffix 0", &again[0], &rows[0], TOL_ABS, TOL_REL, true);

    // Q = 0 returns nothing and changes nothing.
    let (none, zero_hit) = e.eval_logits_batch(&prefix, &[])?;
    assert!(none.is_empty());
    assert_eq!(zero_hit, 0);

    // An empty prefix starts every suffix cold: each equals eval_logits(suffix).
    let mut bare = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (bare_rows, bare_hit) = bare.eval_logits_batch(&[], &refs[..2])?;
    assert_eq!(bare_hit, 0);
    for (i, s) in refs[..2].iter().enumerate() {
        let mut fresh = engine(ord, &t, opts(CTX, 2, 4, 32))?;
        let (lg, _) = fresh.eval_logits(s)?;
        assert_identical(&format!("empty prefix suffix {i}"), &bare_rows[i], &lg);
    }

    // An empty suffix is rejected before anything changes.
    let err = e.eval_logits_batch(&prefix, &[refs[0], &[]]).err().expect("an empty suffix must error");
    assert!(
        format!("{err:#}").contains("empty suffix in eval_logits_batch"),
        "error must name the empty suffix: {err:#}"
    );

    // A suffix that would reach past ctx errors, names the context, and leaves
    // the cached history and anchors intact (Review Focus 4).
    let long: Vec<u32> = (0..50).map(|i| 18 + (i % 60) as u32).collect();
    assert!(prefix.len() + long.len() > CTX);
    let err = e.eval_logits_batch(&prefix, &[&long]).err().expect("a suffix past ctx must error");
    assert!(format!("{err:#}").to_lowercase().contains("context"), "error must name the context: {err:#}");
    let mut probe = prefix.clone();
    probe.extend_from_slice(&suffixes[0]);
    probe.push(18);
    let (_, hit) = e.eval_logits(&probe)?;
    assert_eq!(
        hit,
        prefix.len() + suffixes[0].len(),
        "a rejected batch must leave the cached history intact"
    );
    let q = other_prompt();
    let (after, hit) = e.eval_logits(&q)?;
    assert_eq!(hit, 0, "an unrelated prompt must run cold");
    let (cold_q, _) = fresh.eval_logits(&q)?;
    assert_identical("eval after a rejected batch vs a fresh engine", &after, &cold_q);
    Ok(())
}

#[test]
fn dory2_cuda_prefix_anchors_restore_and_report() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let p = &prompt()[..8];
    // chunk 4: the prefix and every suffix are whole batches, so a restored
    // anchor and a cold start of the same tokens take identical batches.
    let mut e = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    assert_eq!(e.prime_prefix(p, true)?, p.len());
    assert_eq!(e.last_prefix_hit(), 0, "a cold prime reuses nothing");
    // The anchor is the prompt tip: `reusable_prefix_len` holds one token back.
    assert_eq!(e.reusable_prefix_len(p), 0, "an exact match leaves no token to run");
    let mut tip = p.to_vec();
    tip.push(18);
    assert_eq!(e.reusable_prefix_len(&tip), p.len());

    // Priming the same prefix again hits the anchor instead of re-taking it.
    assert_eq!(e.prime_prefix(p, true)?, p.len());
    assert_eq!(e.last_prefix_hit(), p.len());

    // A prompt that extends the primed prefix reuses the live history and
    // matches a cold engine (same batches: 4 / 4 / 2).
    let mut full_a = p.to_vec();
    full_a.extend(b"ab".iter().map(|&b| 18 + b as u32));
    let (lg_a, hit) = e.eval_logits(&full_a)?;
    assert_eq!(hit, p.len());
    let mut fresh = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    let (cold_a, cold_hit) = fresh.eval_logits(&full_a)?;
    assert_eq!(cold_hit, 0);
    assert_identical("live history vs cold start", &lg_a, &cold_a);

    // A prompt whose tail diverges after the anchor restores the anchor at 8
    // and matches a cold engine's logits too.
    let mut full_b = p.to_vec();
    full_b.extend(b"cd".iter().map(|&b| 18 + b as u32));
    let (lg_b, hit) = e.eval_logits(&full_b)?;
    assert_eq!(hit, p.len(), "the diverged tail must restore the anchor at 8");
    let report = e.last_prefix_report();
    assert_eq!(report.prompt_tokens, full_b.len());
    assert_eq!(report.restored_tokens, p.len());
    assert_eq!(e.last_prefix_hit(), p.len());
    let mut cold_engine = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    let (cold_b, cold_hit) = cold_engine.eval_logits(&full_b)?;
    assert_eq!(cold_hit, 0);
    assert_identical("restored anchor vs cold start", &lg_b, &cold_b);

    // `prime_prefix` without `allow_exact` primes all but the last token, and
    // `reusable_prefix_len` reports exactly the primed length.
    let mut e2 = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    let primed = e2.prime_prefix(p, false)?;
    assert_eq!(primed, p.len() - 1);
    assert_eq!(e2.reusable_prefix_len(p), primed);

    // A `base_end` prompt hint anchors (pinned) at its offset (20, the minimum
    // anchor length is 16): a prompt that shares only that leading block
    // restores the anchor there.
    let mut e3 = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    e3.set_prompt_hints(PromptHints { base_end: Some(20), ..PromptHints::default() });
    let long: Vec<u32> = (0..24).map(|i| 18 + (i % 60) as u32).collect();
    assert_eq!(e3.eval_logits(&long)?.1, 0);
    let mut div = long[..20].to_vec();
    div.extend((0..4).map(|i| 18 + 40 + i as u32));
    let (lg_div, hit) = e3.eval_logits(&div)?;
    assert_eq!(hit, 20, "the base_end hint anchor must be restored");
    let mut cold3 = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    let (cold_div, _) = cold3.eval_logits(&div)?;
    assert_identical("base_end anchor vs cold start", &lg_div, &cold_div);

    // The same hint anchors inside a primed prefix: `prime_prefix` cuts at
    // `base_end` and keeps the pinned anchor, so a later prompt sharing only
    // the leading block restores it instead of running cold.
    let mut e4 = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    e4.set_prompt_hints(PromptHints { base_end: Some(20), ..PromptHints::default() });
    assert_eq!(e4.prime_prefix(&long, false)?, long.len() - 1);
    assert_eq!(e4.reusable_prefix_len(&long), long.len() - 1);
    let (lg_p, hit) = e4.eval_logits(&div)?;
    assert_eq!(hit, 20, "prime_prefix must keep the pinned base_end anchor");
    let report = e4.last_prefix_report();
    assert_eq!(report.restored_tokens, 20);
    let mut cold4 = engine(ord, &t, opts(CTX, 2, 4, 4))?;
    let (cold_p, _) = cold4.eval_logits(&div)?;
    assert_identical("base_end anchor after prime_prefix vs cold start", &lg_p, &cold_p);
    Ok(())
}

#[test]
fn dory2_cuda_prefill_and_step_paths_agree() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let p = prompt();
    // `prefill` is what `eval_logits` runs on a cold lane.
    let mut a = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let pre = a.prefill(&p[..4])?;
    let mut b = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (ev, hit) = b.eval_logits(&p[..4])?;
    assert_eq!(hit, 0);
    assert_identical("prefill vs eval_logits", &pre, &ev);

    // A 3-token prefill plus a 1-token decode step runs the batched prefill
    // kernels and then the M=1 decode path: the last token's logits must still
    // match a 4-token batch (argmax and a tight bound, not bit-exactness, as
    // the two paths reduce their GEMMs in different tile shapes).
    let mut c = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let _ = c.prefill(&p[..3])?;
    let st = c.step(p[3])?;
    assert_eq!(argmax(&st), X_TOKEN as usize);
    assert_matches("prefill(3) + step vs eval_logits(4)", &st, &ev, STEP_ABS, STEP_REL, true);
    Ok(())
}

#[test]
fn greedy_matches_eval_logits_and_seeded_sampling_repeats() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let p = prompt();

    // Greedy `generate_stream` over 8 tokens equals the `argmax` chain of `step()`.
    let mut e = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    assert!(!e.m1_graph_captured(2), "a fresh engine has captured no M=1 graph");
    let mut seen = Vec::new();
    let (greedy, stats) = e.generate_stream(&p, 8, None, &mut |tok| {
        seen.push(tok);
        true
    })?;
    assert_eq!(greedy.len(), 8, "eight tokens requested");
    assert_eq!(seen, greedy, "the sink sees every emitted token in order");
    assert!(
        greedy.iter().all(|&tok| tok == X_TOKEN),
        "the +100 bias must win every greedy token, got {greedy:?}"
    );
    assert_eq!(stats.cached_tokens, 0, "a fresh lane reuses no prompt tokens");
    assert_eq!(stats.rounds, 7, "eight tokens take seven M=1 decode steps");
    assert!(
        e.m1_graph_captured(2),
        "the M=1 decode graph for K=2 must be captured after seven decode steps"
    );

    let mut r = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (mut logits, _) = r.eval_logits(&p)?;
    let mut chain = Vec::new();
    for i in 0..8 {
        let tok = argmax(&logits) as u32;
        chain.push(tok);
        if i + 1 < 8 {
            logits = r.step(tok)?;
        }
    }
    assert_eq!(greedy, chain, "greedy generate_stream must follow the eval_logits/step argmax chain");

    // The next decode step after the generation still attends the whole 28-token
    // history, so it matches a fresh engine's one-batch `eval_logits` of the same
    // tokens (catches a captured graph that baked the position in as a host value).
    let mut full = p.clone();
    full.extend_from_slice(&greedy);
    let next = e.step(greedy[7])?;
    let mut fresh = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (cold, hit) = fresh.eval_logits(&full)?;
    assert_eq!(hit, 0);
    assert_eq!(argmax(&next), X_TOKEN as usize);
    assert_matches("greedy tail step vs fresh full-batch eval", &next, &cold, STEP_ABS, STEP_REL, true);

    // Sampled (temp 0.6, top_k 20, top_p 0.95): the same seed on a fresh lane
    // repeats, and a different seed draws different tokens.
    let t2 = toy_with(None);
    let cfg = CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let run = |seed: u64| -> Result<Vec<u32>> {
        let mut s = engine(ord, &t2, opts(CTX, 2, 4, 32))?;
        let mut emitted = Vec::new();
        let (out, _) = s.generate_stream(&p, 8, Some((&cfg, seed)), &mut |tok| {
            emitted.push(tok);
            true
        })?;
        assert_eq!(emitted, out, "the sink sees every sampled token");
        Ok(out)
    };
    let a = run(42)?;
    let b = run(42)?;
    assert_eq!(a, b, "the same seed on a fresh lane must repeat: {a:?} vs {b:?}");
    let c = run(43)?;
    assert_ne!(a, c, "a different seed must change the sampled tokens: {a:?} vs {c:?}");
    Ok(())
}

/// Direct kernel parity for the real-geometry fast paths (`d2_gdp_recur_fast` vs
/// `d2_gdp_recur` at `dv=32, kd=64, m=3`; `d2_attn_decode_hd128_g3` vs
/// `d2_attn_decode` at `nh=24, nkv=8, hd=128`), plus `step_greedy` vs `argmax(step)`.
#[test]
fn dory2_fast_kernels_match_generic_and_step_greedy() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let dev = Device::get(ord)?;
    let ctx = cuda::runtime::Context::primary(&dev)?;
    let kernels = cuda::runtime::Kernels::load_auto(&ctx, dev.sm()?)?;
    let stream = cuda::runtime::Stream::new(&ctx, 0)?;

    let det = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    };

    // 1. `d2_gdp_recur_fast` vs `d2_gdp_recur` at real Dory 2.0 dims (hv=96, dv=32, kh=8, kd=64, m=3, rows=19).
    {
        let (rows, hv, dv, kh, kd, m) = (19usize, 96usize, 32usize, 8usize, 64usize, 3usize);
        let vd = hv * dv;
        let cd = m * vd + (m + 1) * kh * kd;
        let conv = cuda::weights::upload_f32s(&ctx, &det(rows * cd, 101, 0.25))?;
        let decay = cuda::weights::upload_f32s(
            &ctx,
            &det(rows * hv, 102, 1.0).into_iter().map(|v| (0.5 + 0.4 * v).clamp(0.05, 0.99)).collect::<Vec<_>>(),
        )?;
        let beta = cuda::weights::upload_f32s(
            &ctx,
            &det(rows * m * hv, 103, 1.0).into_iter().map(|v| (0.5 + 0.4 * v).clamp(0.05, 0.95)).collect::<Vec<_>>(),
        )?;
        let init_s = det(hv * dv * kd, 104, 0.1);
        let s_ref = cuda::weights::upload_f32s(&ctx, &init_s)?;
        let s_fast = cuda::weights::upload_f32s(&ctx, &init_s)?;
        let o_ref = cuda::runtime::DeviceBuffer::alloc(&ctx, rows * vd * 4)?;
        let o_fast = cuda::runtime::DeviceBuffer::alloc(&ctx, rows * vd * 4)?;

        let mk_args = |state: u64, o: u64| cuda::params::Dory2GdpArgs {
            rows: rows as i32,
            conv_dim: cd as i32,
            conv_kernel: 4,
            householder: m as i32,
            key_heads: kh as i32,
            key_dim: kd as i32,
            val_heads: hv as i32,
            val_dim: dv as i32,
            conv: conv.ptr(),
            decay: decay.ptr(),
            beta: beta.ptr(),
            state,
            o,
            ..Default::default()
        };
        let mut a_ref = mk_args(s_ref.ptr(), o_ref.ptr());
        let mut a_fast = mk_args(s_fast.ptr(), o_fast.ptr());
        let smem = ((m + 1) * kd + m * dv + m) * 4;
        let mut lc_ref = cuda::runtime::LaunchConfig::new([hv as u32, 1, 1], [256, 1, 1], &stream);
        lc_ref.smem = smem as u32;
        unsafe {
            kernels.launch("d2_gdp_recur", &lc_ref, &mut a_ref)?;
            kernels.launch(
                "d2_gdp_recur_fast",
                &cuda::runtime::LaunchConfig::new([hv as u32, 1, 1], [256, 1, 1], &stream),
                &mut a_fast,
            )?;
        }
        stream.synchronize()?;
        let mut vr = vec![0f32; rows * vd];
        let mut vf = vec![0f32; rows * vd];
        o_ref.read(0, bytemuck::cast_slice_mut(&mut vr))?;
        o_fast.read(0, bytemuck::cast_slice_mut(&mut vf))?;
        let mut sr = vec![0f32; hv * dv * kd];
        let mut sf = vec![0f32; hv * dv * kd];
        s_ref.read(0, bytemuck::cast_slice_mut(&mut sr))?;
        s_fast.read(0, bytemuck::cast_slice_mut(&mut sf))?;
        let o_diff = vr.iter().zip(&vf).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let s_diff = sr.iter().zip(&sf).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(o_diff <= 1e-5, "d2_gdp_recur_fast output max diff {o_diff:e} > 1e-5");
        assert!(s_diff <= 1e-5, "d2_gdp_recur_fast state max diff {s_diff:e} > 1e-5");

        let s_m1 = cuda::weights::upload_f32s(&ctx, &init_s)?;
        let o_m1 = cuda::runtime::DeviceBuffer::alloc(&ctx, rows * vd * 4)?;
        let mut a_m1 = mk_args(s_m1.ptr(), o_m1.ptr());
        unsafe {
            kernels.launch(
                "d2_gdp_recur_m1",
                &cuda::runtime::LaunchConfig::new([hv as u32, 1, 1], [512, 1, 1], &stream),
                &mut a_m1,
            )?;
        }
        stream.synchronize()?;
        let mut vm1 = vec![0f32; rows * vd];
        let mut sm1 = vec![0f32; hv * dv * kd];
        o_m1.read(0, bytemuck::cast_slice_mut(&mut vm1))?;
        s_m1.read(0, bytemuck::cast_slice_mut(&mut sm1))?;
        let om1 = vr.iter().zip(&vm1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let sm1d = sr.iter().zip(&sm1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(om1 <= 1e-5, "d2_gdp_recur_m1 output max diff {om1:e} > 1e-5");
        assert!(sm1d <= 1e-5, "d2_gdp_recur_m1 state max diff {sm1d:e} > 1e-5");
    }

    // 2. `d2_attn_decode_hd128_g3` vs `d2_attn_decode` at real dims (nh=24, nkv=8, hd=128, len=137).
    {
        let (nh, nkv, hd, len, sk) = (24usize, 8usize, 128usize, 137usize, 24i32);
        let q = cuda::weights::upload_f32s(&ctx, &det(nh * hd, 201, 0.5))?;
        let kv_f32 = det(len * 2 * nkv * hd, 202, 0.5);
        let kv_f16: Vec<u16> = kv_f32.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let kv = cuda::weights::upload_bytes(&ctx, bytemuck::cast_slice(&kv_f16))?;
        let pos_i = (len - 1) as i32;
        let pos = cuda::weights::upload_bytes(&ctx, bytemuck::bytes_of(&pos_i))?;
        let part_o = cuda::runtime::DeviceBuffer::alloc(&ctx, sk as usize * nh * hd * 4)?;
        let part_ml = cuda::runtime::DeviceBuffer::alloc(&ctx, sk as usize * nh * 2 * 4)?;
        let out_ref = cuda::runtime::DeviceBuffer::alloc(&ctx, nh * hd * 4)?;
        let out_fast = cuda::runtime::DeviceBuffer::alloc(&ctx, nh * hd * 4)?;

        let run_one = |kname: &str, out: u64| -> Result<Vec<f32>> {
            let mut aa = cuda::params::Dory2AttnArgs {
                q: q.ptr(),
                kv_cache: kv.ptr(),
                out,
                part_o: part_o.ptr(),
                part_ml: part_ml.ptr(),
                pos: pos.ptr(),
                rows: 1,
                slot: 0,
                kv_len: len as i32,
                n_head: nh as i32,
                n_kv: nkv as i32,
                head_dim: hd as i32,
                split_k: sk,
                scale: 1.0 / (hd as f32).sqrt(),
                ..Default::default()
            };
            unsafe {
                kernels.launch(
                    kname,
                    &cuda::runtime::LaunchConfig::new([nkv as u32, sk as u32, 1], [128, 1, 1], &stream),
                    &mut aa,
                )?;
                kernels.launch(
                    "d2_attn_reduce",
                    &cuda::runtime::LaunchConfig::new([nh as u32, 1, 1], [128, 1, 1], &stream),
                    &mut aa,
                )?;
            }
            stream.synchronize()?;
            let mut v = vec![0f32; nh * hd];
            if out == out_ref.ptr() {
                out_ref.read(0, bytemuck::cast_slice_mut(&mut v))?;
            } else {
                out_fast.read(0, bytemuck::cast_slice_mut(&mut v))?;
            }
            Ok(v)
        };
        let vr = run_one("d2_attn_decode", out_ref.ptr())?;
        let vf = run_one("d2_attn_decode_hd128_g3", out_fast.ptr())?;
        let diff = vr.iter().zip(&vf).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= 1e-5, "d2_attn_decode_hd128_g3 max diff {diff:e} > 1e-5");
    }

    // 2b. `d2_ffn_down_sparse_q8` matches `d2_ffn_down_sparse` (BF16) on synthetic active rows.
    {
        let (n_ff, dim, sk) = (256usize, 128usize, 4i32);
        let w_f32 = det(n_ff * dim, 301, 0.5);
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        let nb32 = dim / 32;
        let mut qcodes = vec![0u8; n_ff * dim];
        let mut qscales = vec![0u16; n_ff * nb32];
        for r in 0..n_ff {
            for b in 0..nb32 {
                let sb = &w_f32[r * dim + b * 32..r * dim + (b + 1) * 32];
                let amax = sb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let dh = half::f16::from_f32(amax * (1.0 / 127.0));
                qscales[r * nb32 + b] = dh.to_bits();
                let inv = if dh.to_f32() > 0.0 { 1.0 / dh.to_f32() } else { 0.0 };
                for j in 0..32 {
                    qcodes[r * dim + b * 32 + j] = (sb[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        let x_raw: Vec<f32> = det(n_ff, 302, 1.0).into_iter().map(|v| if v > 0.6 { v } else { -v.abs() }).collect();
        let x_dev = cuda::weights::upload_f32s(&ctx, &x_raw)?;
        let wb_dev = cuda::weights::upload_bytes(&ctx, bytemuck::cast_slice(&w_bf16))?;
        let wq_dev = cuda::weights::upload_bytes(&ctx, &qcodes)?;
        let ws_dev = cuda::weights::upload_bytes(&ctx, bytemuck::cast_slice(&qscales))?;
        let idx_dev = cuda::runtime::DeviceBuffer::alloc(&ctx, n_ff * 4)?;
        let val_dev = cuda::runtime::DeviceBuffer::alloc(&ctx, n_ff * 4)?;
        let cnt_dev = cuda::runtime::DeviceBuffer::alloc(&ctx, 16)?;
        let part_dev = cuda::runtime::DeviceBuffer::alloc(&ctx, sk as usize * dim * 4)?;
        let ob_dev = cuda::runtime::DeviceBuffer::alloc(&ctx, dim * 4)?;
        let oq_dev = cuda::runtime::DeviceBuffer::alloc(&ctx, dim * 4)?;
        let mut sa = cuda::params::Dory2SparseArgs {
            x: x_dev.ptr(),
            out: ob_dev.ptr(),
            out_idx: idx_dev.ptr(),
            out_val: val_dev.ptr(),
            cnt: cnt_dev.ptr(),
            w: wb_dev.ptr(),
            w_scales: 0,
            part: part_dev.ptr(),
            dim: dim as i32,
            n_ff: n_ff as i32,
            sk,
            pad: 0,
        };
        unsafe {
            kernels.launch("d2_sparse_compact", &cuda::runtime::LaunchConfig::new([1, 1, 1], [256, 1, 1], &stream), &mut sa)?;
            kernels.launch("d2_ffn_down_sparse", &cuda::runtime::LaunchConfig::new([((dim / 8) as u32).div_ceil(128), sk as u32, 1], [128, 1, 1], &stream), &mut sa)?;
            kernels.launch("d2_sparse_reduce", &cuda::runtime::LaunchConfig::new([((dim / 4) as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut sa)?;
        }
        sa.out = oq_dev.ptr();
        sa.w = wq_dev.ptr();
        sa.w_scales = ws_dev.ptr();
        unsafe {
            kernels.launch("d2_ffn_down_sparse_q8", &cuda::runtime::LaunchConfig::new([((dim / 16) as u32).div_ceil(64), sk as u32, 1], [64, 1, 1], &stream), &mut sa)?;
            kernels.launch("d2_sparse_reduce", &cuda::runtime::LaunchConfig::new([((dim / 4) as u32).div_ceil(256), 1, 1], [256, 1, 1], &stream), &mut sa)?;
        }
        stream.synchronize()?;
        let mut vb = vec![0f32; dim];
        let mut vq = vec![0f32; dim];
        ob_dev.read(0, bytemuck::cast_slice_mut(&mut vb))?;
        oq_dev.read(0, bytemuck::cast_slice_mut(&mut vq))?;
        let diff = vb.iter().zip(&vq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff <= 2e-2, "d2_ffn_down_sparse_q8 max diff vs BF16 {diff:e} > 2e-2");
    }

    // 2c. `d2_adapter_up_add_q8` matches exact host `y_in + W_q8 * (ad_raw * gate)`.
    {
        let (dim, rank) = (128usize, 256usize);
        let nb32 = rank / 32;
        let ad_raw = det(rank, 401, 0.7);
        let gate = det(rank, 402, 0.5);
        let y_in = det(dim, 403, 0.6);
        let w_f32 = det(dim * rank, 404, 0.4);
        let mut qcodes = vec![0u8; dim * rank];
        let mut qscales = vec![0u16; dim * nb32];
        for r in 0..dim {
            for b in 0..nb32 {
                let sb = &w_f32[r * rank + b * 32..r * rank + (b + 1) * 32];
                let amax = sb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let dh = half::f16::from_f32(amax * (1.0 / 127.0));
                qscales[r * nb32 + b] = dh.to_bits();
                let inv = if dh.to_f32() > 0.0 { 1.0 / dh.to_f32() } else { 0.0 };
                for j in 0..32 {
                    qcodes[r * rank + b * 32 + j] = (sb[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        }
        let d_ad = cuda::weights::upload_f32s(&ctx, &ad_raw)?;
        let d_g = cuda::weights::upload_f32s(&ctx, &gate)?;
        let d_y = cuda::weights::upload_f32s(&ctx, &y_in)?;
        let d_c = cuda::weights::upload_bytes(&ctx, &qcodes)?;
        let d_p = cuda::weights::upload_bytes(&ctx, bytemuck::cast_slice(&qscales))?;
        let d_of = cuda::runtime::DeviceBuffer::alloc(&ctx, dim * 4)?;
        let d_ob = cuda::runtime::DeviceBuffer::alloc(&ctx, dim * 2)?;
        let d_oq = cuda::runtime::DeviceBuffer::alloc(&ctx, dim)?;
        let d_od = cuda::runtime::DeviceBuffer::alloc(&ctx, (dim / 16) * 8)?;
        let mut aa = cuda::params::Dory2AdapterArgs {
            ad_raw: d_ad.ptr(),
            gate: d_g.ptr(),
            y_in: d_y.ptr(),
            codes: d_c.ptr(),
            params: d_p.ptr(),
            tensor_sc: 0,
            out_f32: d_of.ptr(),
            out_bf16: d_ob.ptr(),
            out_q8: d_oq.ptr(),
            out_ds: d_od.ptr(),
            dim: dim as i32,
            rank: rank as i32,
        };
        unsafe {
            kernels.launch(
                "d2_adapter_up_add_q8",
                &cuda::runtime::LaunchConfig::new([(dim as u32).div_ceil(32), 1, 1], [256, 1, 1], &stream),
                &mut aa,
            )?;
        }
        stream.synchronize()?;
        let mut got = vec![0f32; dim];
        d_of.read(0, bytemuck::cast_slice_mut(&mut got))?;
        let mut max_err = 0.0f32;
        for r in 0..dim {
            let mut acc = y_in[r];
            for b in 0..nb32 {
                let dl = half::f16::from_bits(qscales[r * nb32 + b]).to_f32();
                for j in 0..32 {
                    let c = b * 32 + j;
                    let xv = half::bf16::from_f32(ad_raw[c] * gate[c]).to_f32();
                    acc += dl * (qcodes[r * rank + c] as i8 as f32) * xv;
                }
            }
            max_err = max_err.max((got[r] - acc).abs());
        }
        assert!(max_err <= 2e-2, "d2_adapter_up_add_q8 max err {max_err:e} > 2e-2");
    }

    // 2d. `d2_relu2_nvfp4_sm120` is bit-exact with `d2_elem(RELU2)` -> `qsc_quant_x_nvfp4_sm120` on sm_120+.
    if kernels.sm.has_nvfp4_hw() {
        let (rows, cols) = (17usize, 512usize);
        let m_pad8 = (rows + 7) & !7;
        let x_f32 = det(rows * cols, 501, 1.2);
        let d_x = cuda::weights::upload_f32s(&ctx, &x_f32)?;
        let d_bf = cuda::runtime::DeviceBuffer::alloc(&ctx, rows * cols * 2)?;
        let fp4_bytes = m_pad8 * (cols / 2);
        let sf_bytes = m_pad8 * (cols / 16) + m_pad8 * 4;
        let d_fp4_a = cuda::runtime::DeviceBuffer::alloc(&ctx, fp4_bytes)?;
        let d_sf_a = cuda::runtime::DeviceBuffer::alloc(&ctx, sf_bytes)?;
        let d_fp4_b = cuda::runtime::DeviceBuffer::alloc(&ctx, fp4_bytes)?;
        let d_sf_b = cuda::runtime::DeviceBuffer::alloc(&ctx, sf_bytes)?;
        let mut ea = cuda::params::Dory2ElemArgs {
            x: d_x.ptr(),
            out_bf16: d_bf.ptr(),
            rows: rows as i32,
            dim: cols as i32,
            op: 3, // DORY2_OP_RELU2
            ..Default::default()
        };
        let mut qa = cuda::params::QscQuantXArgs {
            x_bf16: d_bf.ptr(),
            x_q8: d_fp4_a.ptr(),
            x_ds: d_sf_a.ptr(),
            rows: rows as i32,
            cols: cols as i32,
        };
        let mut qb = cuda::params::QscQuantXArgs {
            x_bf16: d_x.ptr(),
            x_q8: d_fp4_b.ptr(),
            x_ds: d_sf_b.ptr(),
            rows: rows as i32,
            cols: cols as i32,
        };
        unsafe {
            kernels.launch("d2_elem", &cuda::runtime::LaunchConfig::new([rows as u32, 1, 1], [64, 1, 1], &stream), &mut ea)?;
            kernels.launch("qsc_quant_x_nvfp4_sm120", &cuda::runtime::LaunchConfig::new([m_pad8 as u32, 1, 1], [32, 1, 1], &stream), &mut qa)?;
            kernels.launch("d2_relu2_nvfp4_sm120", &cuda::runtime::LaunchConfig::new([m_pad8 as u32, 1, 1], [32, 1, 1], &stream), &mut qb)?;
        }
        stream.synchronize()?;
        let (mut fa, mut fb) = (vec![0u8; fp4_bytes], vec![0u8; fp4_bytes]);
        let (mut sa, mut sb) = (vec![0u8; sf_bytes], vec![0u8; sf_bytes]);
        d_fp4_a.read(0, &mut fa)?;
        d_fp4_b.read(0, &mut fb)?;
        d_sf_a.read(0, &mut sa)?;
        d_sf_b.read(0, &mut sb)?;
        assert_eq!(fa, fb, "d2_relu2_nvfp4_sm120 fp4 codes must be bit-exact with RELU2 + qsc_quant_x_nvfp4_sm120");
        assert_eq!(sa, sb, "d2_relu2_nvfp4_sm120 scales must be bit-exact with RELU2 + qsc_quant_x_nvfp4_sm120");
    }

    // 3. `step_greedy` matches `argmax(&step())` on the toy engine.
    {
        let t = toy();
        let p = prompt();
        let mut a = engine(ord, &t, opts(CTX, 2, 4, 32))?;
        let mut b = engine(ord, &t, opts(CTX, 2, 4, 32))?;
        let (la, _) = a.eval_logits(&p)?;
        let (lb, _) = b.eval_logits(&p)?;
        let mut tok = argmax(&la) as u32;
        assert_eq!(tok, argmax(&lb) as u32);
        for _ in 0..4 {
            let ta = argmax(&a.step(tok)?) as u32;
            let tb = b.step_greedy(tok)?;
            assert_eq!(ta, tb, "step_greedy must match argmax(step)");
            tok = ta;
        }
    }
    Ok(())
}

#[test]
fn dory2_cuda_burst_edit_matches_plain_greedy() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let ord = 0usize;
    let t = toy();
    let p = prompt();
    let mut eng = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (plain, plain_st) = eng.generate_stream(&p, 24, None, &mut |_| true)?;
    assert_eq!(plain.len(), 24);
    assert_eq!(plain_st.rounds, 23);

    // 1. Exact prediction match -> full BurstEdit acceleration + bit-exact token parity.
    let mut eng1 = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (burst_exact, st_exact) = eng1.generate_stream_with_burst(&p, 24, None, Some(&plain), &[], &mut |_| true)?;
    assert_eq!(burst_exact, plain, "Dory2 BurstEdit exact prediction diverged from plain M=1");
    assert!(st_exact.accepted > 0, "expected Dory2 BurstEdit to accept drafted tokens");
    assert!(st_exact.rounds < plain_st.rounds, "expected fewer rounds ({} < {})", st_exact.rounds, plain_st.rounds);

    // 2. Partially corrupted prediction (exercises rollback + partial replay!) -> still bit-exact!
    let mut partial = plain.clone();
    partial[5] = (partial[5] + 1) % 288;
    partial[14] = (partial[14] + 2) % 288;
    let mut eng2 = engine(ord, &t, opts(CTX, 2, 4, 32))?;
    let (burst_partial, st_partial) = eng2.generate_stream_with_burst(&p, 24, None, Some(&partial), &[], &mut |_| true)?;
    assert_eq!(burst_partial, plain, "Dory2 BurstEdit partial-accept rollback diverged from plain M=1");
    assert!(st_partial.drafted > 0, "expected Dory2 BurstEdit to draft on partial prediction");
    Ok(())
}

#[test]
fn dory2_cuda_on_load_q8_0_and_q4_1_match_bf16_oracle() -> Result<()> {
    if !cuda::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let t = toy();
    let p = prompt();
    let o = opts(CTX, 2, 4, 32);

    let mut e_bf16 = Dory2Cuda::open_on_device_with_quant(dev, &t.g, &t.sc, o.ctx, o.chunk, o, model::dory2::Dory2Quant::Bf16)?;
    let mut e_q8 = Dory2Cuda::open_on_device_with_quant(dev, &t.g, &t.sc, o.ctx, o.chunk, o, model::dory2::Dory2Quant::Q8_0)?;
    let mut e_q4 = Dory2Cuda::open_on_device_with_quant(dev, &t.g, &t.sc, o.ctx, o.chunk, o, model::dory2::Dory2Quant::Q4_1)?;
    assert_eq!(e_bf16.quant(), model::dory2::Dory2Quant::Bf16);
    assert_eq!(e_q8.quant(), model::dory2::Dory2Quant::Q8_0);
    assert_eq!(e_q4.quant(), model::dory2::Dory2Quant::Q4_1);

    let (l_bf16, _) = e_bf16.eval_logits(&p)?;
    let (l_q8, _) = e_q8.eval_logits(&p)?;
    let (l_q4, _) = e_q4.eval_logits(&p)?;

    let cos = |a: &[f32], b: &[f32]| -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64) * (y as f64)).sum::<f64>().sqrt();
        dot / (na * nb)
    };
    let c_q8 = cos(&l_bf16, &l_q8);
    let c_q4 = cos(&l_bf16, &l_q4);
    eprintln!("Dory2 CUDA on-load quant cosine vs BF16: Q8_0={c_q8:.6}, Q4_1={c_q4:.6}");
    assert!(c_q8 > 0.999, "Q8_0 cosine {c_q8:.6} too low");
    assert!(c_q4 > 0.97, "Q4_1 cosine {c_q4:.6} too low");

    // Verify Q8_0 & Q4_1 step_greedy + BurstEdit parity against their own plain M=1.
    for q in [model::dory2::Dory2Quant::Q8_0, model::dory2::Dory2Quant::Q4_1] {
        let mut a = Dory2Cuda::open_on_device_with_quant(dev, &t.g, &t.sc, o.ctx, o.chunk, o, q)?;
        let (plain, plain_st) = a.generate_stream(&p, 16, None, &mut |_| true)?;
        let mut b = Dory2Cuda::open_on_device_with_quant(dev, &t.g, &t.sc, o.ctx, o.chunk, o, q)?;
        let (burst, burst_st) = b.generate_stream_with_burst(&p, 16, None, Some(&plain), &[], &mut |_| true)?;
        assert_eq!(burst, plain, "Dory2 {q:?} BurstEdit diverged from plain M=1");
        assert!(burst_st.accepted > 0 && burst_st.rounds < plain_st.rounds);
    }
    Ok(())
}

#[test]
fn dory2_cuda_eval_logits_batch_segmented_invariants() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let dev = Device::get(ord)?;
    // Use chunk=16 so 5 suffixes (lengths 3, 5, 4, 6, 3 = 21 tokens) span multiple sub-batches
    // AND include a trailing singleton sub-batch!
    let o = opts(128, 2, 4, 16);
    let prefix: Vec<u32> = (0..12u32).map(|i| 1 + (i * 5) % 24).collect();
    let s0: Vec<u32> = vec![3, 7, 11];
    let s1: Vec<u32> = vec![2, 6, 10, 14, 18];
    let s2: Vec<u32> = vec![4, 8, 12, 16];
    let s3: Vec<u32> = vec![5, 9, 13, 17, 21, 1];
    let s4: Vec<u32> = vec![15, 19, 23];
    let suffixes: Vec<&[u32]> = vec![&s0, &s1, &s2, &s3, &s4];
    let rev_suffixes: Vec<&[u32]> = suffixes.iter().rev().copied().collect();

    for q in [model::dory2::Dory2Quant::Bf16, model::dory2::Dory2Quant::Q8_0] {
        let mut e = Dory2Cuda::open_on_device_with_quant(dev, &t.g, &t.sc, o.ctx, o.chunk, o, q)?;
        for loops in [1usize, 2, 4] {
            e.set_loops(loops)?;

            // Sequential oracle: prime(prefix) once, then each suffix individually.
            let mut seq_ref = Vec::with_capacity(suffixes.len());
            for suf in &suffixes {
                e.reset_state()?;
                let (mut one, _) = e.eval_logits_batch(&prefix, &[suf])?;
                seq_ref.push(one.pop().unwrap());
            }

            // Segmented forward order.
            e.reset_state()?;
            let (bat_fwd, reused_fwd) = e.eval_logits_batch(&prefix, &suffixes)?;
            assert_eq!(bat_fwd.len(), suffixes.len());
            assert_eq!(reused_fwd, (suffixes.len() - 1) * prefix.len());

            // Segmented reverse order -> must be 0.000000 diff!
            let (bat_rev, reused_rev) = e.eval_logits_batch(&prefix, &rev_suffixes)?;
            assert_eq!(reused_rev, suffixes.len() * prefix.len());

            let mut max_seq = 0.0f32;
            let mut max_rev = 0.0f32;
            let mut min_cos = 1.0f64;
            for i in 0..suffixes.len() {
                let ds = seq_ref[i]
                    .iter()
                    .zip(&bat_fwd[i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let dr = bat_fwd[i]
                    .iter()
                    .zip(&bat_rev[suffixes.len() - 1 - i])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let dot: f64 = seq_ref[i].iter().zip(&bat_fwd[i]).map(|(&a, &b)| a as f64 * b as f64).sum();
                let na = seq_ref[i].iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
                let nb = bat_fwd[i].iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
                let c = dot / (na * nb);
                min_cos = min_cos.min(c);
                max_seq = max_seq.max(ds);
                max_rev = max_rev.max(dr);
                assert_eq!(argmax(&bat_fwd[i]), argmax(&seq_ref[i]), "Dory2 ({q:?}, K={loops}) argmax mismatch on suffix {i}");
            }
            eprintln!(
                "Dory2 segmented ({q:?}, K={loops}): min_cos={min_cos:.6}, max_seq_diff={max_seq:.6}, order_rev_diff={max_rev:.6}"
            );
            let cos_min = if q == model::dory2::Dory2Quant::Bf16 { 0.9999 } else { 0.985 };
            assert!(min_cos > cos_min, "Dory2 ({q:?}, K={loops}) min_cos {min_cos:.6} < {cos_min}");
            assert_eq!(max_rev, 0.0, "Dory2 ({q:?}, K={loops}) reverse-order invariance broken: {max_rev:.6}");

            // Follow-up chat decode sharing prefix must match cold decode bit-exact.
            let mut cont = prefix.clone();
            cont.extend_from_slice(&s0);
            let (warm_gen, _) = e.generate_stream(&cont, 8, None, &mut |_| true)?;
            e.reset_state()?;
            let (cold_gen, _) = e.generate_stream(&cont, 8, None, &mut |_| true)?;
            assert_eq!(warm_gen, cold_gen, "follow-up decode after segmented eval_logits_batch diverged");
        }

        // Edge cases: Q=0, Q=1, empty prefix.
        let (empty_res, r0) = e.eval_logits_batch(&prefix, &[])?;
        assert!(empty_res.is_empty() && r0 == 0);
        let (one_res, _) = e.eval_logits_batch(&prefix, &[&s0])?;
        assert_eq!(one_res.len(), 1);
        let (nopfx_res, r_np) = e.eval_logits_batch(&[], &[&s0, &s1])?;
        assert_eq!(nopfx_res.len(), 2);
        assert_eq!(r_np, 0);
    }
    Ok(())
}

#[test]
fn dory2_cuda_kv_snapshot_round_trip() -> Result<()> {
    let Some(ord) = test_device_ord() else {
        eprintln!("skip: no CUDA device");
        return Ok(());
    };
    let t = toy();
    let dev = Device::get(ord)?;
    let o = opts(128, 2, 4, 32);
    let snap = std::env::temp_dir().join(format!("lunatic_dory2_kv_snap_{}.kv", std::process::id()));
    let _ = std::fs::remove_file(&snap);

    let turn1: Vec<u32> = (0..18u32).map(|i| 1 + (i * 5) % 24).collect();
    let suffix: Vec<u32> = vec![4, 9, 14, 19];

    // Save at non-default loops = 3.
    let mut r1 = Dory2Cuda::open_on_device(dev, &t.g, &t.sc, o.ctx, o.chunk, o)?;
    r1.set_loops(3)?;
    r1.set_kv_snapshot_path(Some(snap.clone()))?;
    let (_t1, _) = r1.generate_stream(&turn1, 6, None, &mut |_| true)?;
    let saved_hist = r1.tok_hist().to_vec();
    assert!(r1.save_kv_snapshot()?);

    let mut turn2 = saved_hist.clone();
    turn2.extend_from_slice(&suffix);
    let (ref_out, _) = r1.generate_stream(&turn2, 8, None, &mut |_| true)?;

    // Fresh engine starting at default loops = 2 -> restore switches cleanly to loops = 3!
    let mut r2 = Dory2Cuda::open_on_device(dev, &t.g, &t.sc, o.ctx, o.chunk, o)?;
    r2.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(r2.restore_kv_snapshot()?);
    assert_eq!(r2.loops(), 3, "restored Dory2 must adopt snapshot loop count");
    assert_eq!(r2.tok_hist(), saved_hist.as_slice());

    let (got_out, _) = r2.generate_stream(&turn2, 8, None, &mut |_| true)?;
    assert_eq!(r2.last_prefix_hit(), saved_hist.len());
    assert_eq!(got_out, ref_out, "Dory2Cuda restored Turn-2 output must be bit-exact");

    // Mismatched ctx -> ignored cleanly.
    let mut r_bad = Dory2Cuda::open_on_device(dev, &t.g, &t.sc, 256, o.chunk, opts(256, 2, 4, 32))?;
    r_bad.set_kv_snapshot_path(Some(snap.clone()))?;
    assert!(!r_bad.restore_kv_snapshot()?);
    assert!(r_bad.tok_hist().is_empty());

    // Truncated/corrupt -> ignored cleanly.
    std::fs::write(&snap, b"QKC1short")?;
    assert!(!r2.restore_kv_snapshot()?);
    assert!(r2.tok_hist().is_empty());

    let _ = std::fs::remove_file(&snap);
    eprintln!("Dory2Cuda KV snapshot round-trip (loops=3, hit={}, 8/8 bit-exact) PASSED!", saved_hist.len());
    Ok(())
}
