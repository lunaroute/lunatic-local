//! Real-model checks of the native CUDA Dory 2.0 engine (`Dory2Cuda`): NVIDIA's
//! llama.cpp greedy fixture, the NVFP4 HF cache against the BF16 GGUF, and the
//! performance table. Every test here needs the weights and is `#[ignore]`.
//!
//! `DORY2_GGUF` is the BF16 GGUF from `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`;
//! `DORY2_NVFP4_DIR` is the `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`
//! Hugging Face directory. On the GB10 run with `--ignored -- --test-threads=1`.
#![cfg(feature = "cuda")]

use anyhow::Result;
use cuda::dory2::Dory2Cuda;
use cuda::runtime::{init, Device};
use gguf::Gguf;
use model::dory2::{Dory2KvMode, Dory2Opts, Dory2Quant, DORY2_DEFAULT_CHUNK};
use model::dory2_hf::open_or_build_dory2_hf_cache;
use sidecar::Sidecar;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Context of the fixture runs: llama.cpp recorded them at `--ctx-size 4096`.
const CTX: usize = 4096;
/// Context of the performance table.
const PERF_CTX: usize = 32768;
/// A step whose fixture top-two log-probabilities are closer than this may
/// pick either token (the margin `crates/model/tests/dory2_real.rs` uses).
const NEAR_TIE: f32 = 0.005;

fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var(key).unwrap_or_else(|_| panic!("{key} is not set")))
}

/// The CUDA ordinal the tests open: `LUNATIC_CUDA_DEVICE`, unlike `serve`, which reads
/// `--devices` / `LUNATIC_DEVICES`.
fn device_ord() -> usize {
    std::env::var("LUNATIC_CUDA_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0)
}

fn device() -> Result<Device> {
    init().map_err(|e| anyhow::anyhow!("CUDA required: {e}"))?;
    Ok(Device::get(device_ord())?)
}

/// The BF16 GGUF with its sidecar, built on first use as `serve` does.
fn open_gguf() -> Result<(Gguf, Sidecar)> {
    let path = env_path("DORY2_GGUF");
    let g = Gguf::open(&path)?;
    let qsc = path.with_extension("qsc");
    if Sidecar::open(&qsc).map_or(true, |s| s.needs_rebuild(&g)) {
        println!("building sidecar {}", qsc.display());
        sidecar::build(&g, &qsc, 4096)?;
    }
    let sc = Sidecar::open(&qsc)?;
    Ok((g, sc))
}

/// Open on `dev` with explicit loop settings: no `LUNATIC_DORY_*` variable takes part.
/// (`LUNATIC_HF_BF16=1` is still read by `dory2_hf::open_or_build_dory2_hf_cache`; it would
/// pick the BF16 cache pair and fail the `quant() == Native` assert of the NVFP4 test.)
fn open_engine(dev: Device, g: &Gguf, sc: &Sidecar, ctx: usize, loops: usize, max_loops: usize) -> Result<Dory2Cuda> {
    let chunk = DORY2_DEFAULT_CHUNK.min(ctx);
    let opts = Dory2Opts { ctx, loops, max_loops, kv_mode: Dory2KvMode::PerLoop, chunk };
    Dory2Cuda::open_on_device(dev, g, sc, ctx, chunk, opts)
}

/// `(argmax, log-softmax normaliser)`.
fn score(logits: &[f32]) -> (u32, f32) {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = (logits.iter().map(|&l| ((l - mx) as f64).exp()).sum::<f64>()).ln() as f32 + mx;
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap()
        .0 as u32;
    (best, lse)
}

// ---------------------------------------------------------------------------
// NVIDIA's llama.cpp fixture (same file the Metal and CPU parity tests use).
// ---------------------------------------------------------------------------

struct Case {
    name: String,
    loops: usize,
    batch_boundaries: Vec<usize>,
    prompt: Vec<u32>,
    generated: Vec<u32>,
    chosen_logprob: Vec<f32>,
    /// Per step, the fixture's top candidates as `(id, logprob)`, best first.
    top: Vec<Vec<(u32, f32)>>,
}

fn cases() -> Vec<Case> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../model/tests/fixtures/dory2_llama_parity.json");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let ids = |x: &serde_json::Value| -> Vec<u32> {
        x.as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect()
    };
    v["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            assert_eq!(c["kv_mode"], "per_loop");
            Case {
                name: c["name"].as_str().unwrap().to_string(),
                loops: c["loops"].as_u64().unwrap() as usize,
                batch_boundaries: ids(&c["batch_boundaries"]).into_iter().map(|b| b as usize).collect(),
                prompt: ids(&c["prompt_tokens"]),
                generated: ids(&c["generated"]),
                chosen_logprob: c["chosen_logprob"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
                top: c["top"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| {
                        s.as_array()
                            .unwrap()
                            .iter()
                            .map(|e| (e["id"].as_u64().unwrap() as u32, e["logprob"].as_f64().unwrap() as f32))
                            .collect()
                    })
                    .collect(),
            }
        })
        .collect()
}

/// `DORY2_GGUF` teacher-forced over NVIDIA's llama.cpp greedy fixture at `K = 2` and `4`.
///
/// The prompt is fed in the batches the fixture's `batch_boundaries` name; those boundaries
/// are multiples of this engine's chunk (512), so `eval_logits(prompt)` takes the same
/// partition llama.cpp recorded. Then each of the fixture's generated tokens is fed one at a
/// time and the next logits are compared.
///
/// Rule at every step: the engine's argmax must be the fixture's token unless the fixture's
/// top-two log-probabilities are within [`NEAR_TIE`] (the near-tie margin of
/// `crates/model/tests/dory2_real.rs`). Log-probabilities are printed per case but not
/// asserted: every CUDA projection stages its activations as BF16 (`QscLinear`), and that
/// error on real weights has not been measured on the GB10 (the toy suite measures 0.15-0.42
/// absolute at 52 layers / 1-4 loops), so no bound here is invented. The chat cases also
/// carry llama.cpp's own bfloat16 prefill staging, which sits 0.006-0.019 from exact f32.
///
/// Prints, per case, the exact-match count, the near-tie count and the worst |logprob err|.
#[test]
#[ignore = "needs the real model: DORY2_GGUF (+ DORY2_NVFP4_DIR)"]
fn dory2_cuda_real_greedy_vs_llama_fixture() -> Result<()> {
    let all = cases();
    let mut failed = Vec::new();
    let mut total_steps = 0usize;
    let mut total_exact = 0usize;
    let mut total_ties = 0usize;

    let (g, sc) = open_gguf()?;
    let dev = device()?;
    // One open at the default K; `set_loops` reselects the lane per case.
    let mut e = open_engine(dev, &g, &sc, CTX, 2, 4)?;
    assert_eq!(e.quant(), Dory2Quant::Bf16, "the BF16 GGUF must load as bf16");
    assert_eq!(e.max_loops(), 4);

    for c in all.iter().filter(|c| c.loops == 2 || c.loops == 4) {
        assert_eq!(c.batch_boundaries.first(), Some(&0), "{}: batch boundaries {:?}", c.name, c.batch_boundaries);
        for w in c.batch_boundaries.windows(2) {
            assert_eq!((w[1] - w[0]) % DORY2_DEFAULT_CHUNK, 0, "{}: interior boundary {:?}", c.name, w);
        }
        assert_eq!(c.top.len(), c.generated.len(), "{}: fixture top rows", c.name);
        assert_eq!(c.chosen_logprob.len(), c.generated.len(), "{}: fixture logprob rows", c.name);

        e.set_loops(c.loops)?;
        e.reset_state()?;
        let (mut logits, reused) = e.eval_logits(&c.prompt)?;
        assert_eq!(reused, 0, "{}: a reset lane must run the prompt cold", c.name);
        let steps = c.generated.len();
        let (mut exact, mut ties, mut worst_err) = (0usize, 0usize, 0f32);
        let mut failures = Vec::new();
        for i in 0..steps {
            let want = c.generated[i];
            assert_eq!(c.top[i][0].0, want, "{} step {i}: fixture's chosen token is not its top token", c.name);
            if let Some(bad) = logits.iter().position(|l| !l.is_finite()) {
                failures.push(format!("step {i}: logit {bad} is {}", logits[bad]));
            }
            let (best, lse) = score(&logits);
            let lp = logits[want as usize] - lse;
            let err = (lp - c.chosen_logprob[i]).abs();
            // NaN-safe: a non-finite error is always the worst.
            if !(err <= worst_err) {
                worst_err = err;
            }
            let gap = c.top[i][0].1 - c.top[i][1].1;
            if best == want {
                exact += 1;
            } else if gap < NEAR_TIE {
                ties += 1;
                println!("  {} step {i}: near tie (fixture gap {gap:.4}), CUDA picked {best}, fixture {want}", c.name);
            } else {
                failures.push(format!("step {i}: CUDA argmax {best}, fixture {want}, fixture gap {gap:.4}"));
            }
            if i + 1 < steps {
                logits = e.step(want)?;
            }
        }
        println!(
            "{:<22} K={} prompt {:>4} steps {:>3} exact {:>3} near ties {:>2} worst |logprob err| {:.5} {}",
            c.name,
            c.loops,
            c.prompt.len(),
            steps,
            exact,
            ties,
            worst_err,
            if failures.is_empty() { "pass" } else { "FAIL" }
        );
        for f in &failures {
            println!("  FAIL {}: {f}", c.name);
        }
        if !failures.is_empty() {
            failed.push(c.name.clone());
        }
        total_steps += steps;
        total_exact += exact;
        total_ties += ties;
    }
    println!(
        "fixture total: {total_exact}/{total_steps} exact, {total_ties} near ties (margin {NEAR_TIE}), {} case(s) failed",
        failed.len()
    );
    assert!(total_steps > 0, "no fixture case ran at K = 2 or 4");
    assert!(failed.is_empty(), "cases with a step outside the near-tie rule: {failed:?}");
    Ok(())
}

// ---------------------------------------------------------------------------
// NVFP4 HF cache against the BF16 GGUF.
// ---------------------------------------------------------------------------

/// Greedy `n` tokens after `prompt` on a reset lane, through `eval_logits`/`step`.
fn greedy_tokens(e: &mut Dory2Cuda, prompt: &[u32], n: usize) -> Result<Vec<u32>> {
    e.reset_state()?;
    let (mut logits, reused) = e.eval_logits(prompt)?;
    assert_eq!(reused, 0, "a reset lane must run the prompt cold");
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let tok = score(&logits).0;
        out.push(tok);
        if i + 1 < n {
            logits = e.step(tok)?;
        }
    }
    Ok(out)
}

/// `DORY2_NVFP4_DIR` (the native cache: NVFP4 / Q8 / BF16 per tensor) against `DORY2_GGUF`:
/// 32 greedy tokens after the fixture's `raw_loopsK` prompt at `K = 2` and `4`.
///
/// The one environment variable that would change the cache pick is `LUNATIC_HF_BF16=1`
/// (`dory2_hf::effective_bf16_flag`), which builds the BF16 pair and fails `quant() == Native`.
///
/// The official NVFP4 conversion is lossy, so the identical-token count is the measured
/// figure; no ratio is asserted (it has not been measured on the GB10). The one assertion
/// rejects a cache that shares no token at all with the BF16 output, which a misloaded
/// cache produces.
#[test]
#[ignore = "needs the real model: DORY2_GGUF (+ DORY2_NVFP4_DIR)"]
fn dory2_cuda_nvfp4_vs_bf16_gguf() -> Result<()> {
    const TOKENS: usize = 32;
    let all = cases();
    let (g, sc) = open_gguf()?;
    let dir = env_path("DORY2_NVFP4_DIR");
    let (gn, scn) = open_or_build_dory2_hf_cache(&dir, false)?;
    let dev = device()?;

    let mut eb = open_engine(dev, &g, &sc, CTX, 2, 4)?;
    let mut en = open_engine(dev, &gn, &scn, CTX, 2, 4)?;
    assert_eq!(eb.quant(), Dory2Quant::Bf16, "the BF16 GGUF must load as bf16");
    assert_eq!(en.quant(), Dory2Quant::Native, "the HF directory must load in its own formats");

    println!("{:<6} {:>8} {:>8}", "K", "tokens", "identical");
    for k in [2usize, 4] {
        let name = format!("raw_loops{k}");
        let c = all.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no fixture case {name}"));
        assert_eq!(c.loops, k);
        let prompt = &c.prompt;
        eb.set_loops(k)?;
        en.set_loops(k)?;
        let bf16 = greedy_tokens(&mut eb, prompt, TOKENS)?;
        let nvfp4 = greedy_tokens(&mut en, prompt, TOKENS)?;
        let identical = bf16.iter().zip(&nvfp4).filter(|(a, b)| a == b).count();
        println!("{k:<6} {TOKENS:>8} {identical:>8}");
        println!("  bf16:  {bf16:?}");
        println!("  nvfp4: {nvfp4:?}");
        assert_eq!(bf16.len(), TOKENS);
        assert_eq!(nvfp4.len(), TOKENS);
        assert!(
            identical >= 1,
            "K={k}: the NVFP4 cache shares no token with the BF16 GGUF in {TOKENS} greedy tokens"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Performance table.
// ---------------------------------------------------------------------------

struct Row {
    loops: usize,
    prefill512: f64,
    prefill4096: f64,
    decode: f64,
    cold_ttft_ms: f64,
    warm_ttft_ms: f64,
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Prefill, `M = 1` decode and TTFT at `ctx 32768` for `K = 1..=4`, one row per loop count.
///
/// A fresh engine per loop count, dropped before the next opens.
fn perf_rows(label: &str, g: &Gguf, sc: &Sidecar, long: &[u32]) -> Result<Vec<Row>> {
    let dev = device()?;
    let p512 = &long[..512];
    let p4096 = &long[..4096];
    let mut rows = Vec::new();
    for k in 1..=4usize {
        let mut e = open_engine(dev, g, sc, PERF_CTX, k, 4)?;
        assert_eq!(e.loops(), k);

        // Cold 512-token prefill: prefill tok/s and cold TTFT (the same time).
        e.reset_state()?;
        let t = Instant::now();
        let (l512, reused) = e.eval_logits(p512)?;
        let cold = t.elapsed();
        assert_eq!(reused, 0, "K={k}: a reset lane must run the prompt cold");
        assert!(l512.iter().all(|l| l.is_finite()), "K={k}: cold 512-token logits must be finite");

        // Warm TTFT: the 512 tokens are the live history, so a request with one more
        // token reuses all 512 and runs a single prefill token.
        let mut p513 = p512.to_vec();
        p513.push(p512[0]);
        let t = Instant::now();
        let (l513, reused) = e.eval_logits(&p513)?;
        let warm = t.elapsed();
        assert_eq!(reused, 512, "K={k}: the warm request must reuse the 512-token prompt");
        assert!(l513.iter().all(|l| l.is_finite()), "K={k}: warm logits must be finite");

        // Plain M=1 decode: 4 warm-up steps (the second captures the per-K graph), then 64.
        e.reset_state()?;
        let (mut logits, _) = e.eval_logits(p512)?;
        for _ in 0..4 {
            logits = e.step(score(&logits).0)?;
        }
        let t = Instant::now();
        for _ in 0..64 {
            logits = e.step(score(&logits).0)?;
        }
        let dec = t.elapsed();

        // Cold 4096-token prefill (8 chunks of 512): prefill tok/s at a long prompt.
        e.reset_state()?;
        let t = Instant::now();
        let (l4096, reused) = e.eval_logits(p4096)?;
        let big = t.elapsed();
        assert_eq!(reused, 0, "K={k}: a reset lane must run the 4096-token prompt cold");
        assert!(l4096.iter().all(|l| l.is_finite()), "K={k}: cold 4096-token logits must be finite");
        drop(e);

        let row = Row {
            loops: k,
            prefill512: 512.0 / cold.as_secs_f64(),
            prefill4096: 4096.0 / big.as_secs_f64(),
            decode: 64.0 / dec.as_secs_f64(),
            cold_ttft_ms: ms(cold),
            warm_ttft_ms: ms(warm),
        };
        println!(
            "{:<14} K={} prefill512 {:>9.1} tok/s  prefill4096 {:>9.1} tok/s  M=1 decode {:>7.1} tok/s  cold TTFT {:>8.1} ms  warm TTFT {:>7.1} ms",
            label, row.loops, row.prefill512, row.prefill4096, row.decode, row.cold_ttft_ms, row.warm_ttft_ms
        );
        rows.push(row);
    }
    Ok(rows)
}

/// `K = 1..=4` at `ctx 32768`: prefill tok/s at a 512- and a 4096-token prompt, plain `M = 1`
/// decode tok/s, cold and warm TTFT, on `DORY2_GGUF` and — when `DORY2_NVFP4_DIR` is set —
/// on the NVFP4 cache. No drafting, one slot, greedy.
///
/// Repetition: a cold 512-token prefill measures prefill and cold TTFT; a request with one
/// extra token after that reuses the 512 cached tokens and measures warm TTFT; 64 one-token
/// `step` calls after a 4-token warm-up measure decode. The prompt token ids are the fixture's
/// `chat_long_loops1` prompt (900 tokens) cycled to the required lengths.
#[test]
#[ignore = "needs the real model: DORY2_GGUF (+ DORY2_NVFP4_DIR)"]
fn dory2_cuda_perf() -> Result<()> {
    let all = cases();
    let base = &all.iter().find(|c| c.name == "chat_long_loops1").expect("chat_long_loops1 case").prompt;
    assert!(
        base.len() >= 512,
        "the fixture prompt is {} tokens, need at least 512 for the 512-token prompt",
        base.len()
    );
    let long: Vec<u32> = (0..4096).map(|i| base[i % base.len()]).collect();

    println!(
        "{:<14} {:>3} {:>18} {:>20} {:>24} {:>18} {:>16}",
        "weights", "K", "prefill 512 tok/s", "prefill 4096 tok/s", "M=1 decode tok/s", "cold TTFT ms", "warm TTFT ms"
    );

    let (g, sc) = open_gguf()?;
    let bf16 = perf_rows("BF16 GGUF", &g, &sc, &long)?;
    drop(g);
    drop(sc);

    let nvfp4 = if std::env::var_os("DORY2_NVFP4_DIR").is_some() {
        let dir = env_path("DORY2_NVFP4_DIR");
        let (gn, scn) = open_or_build_dory2_hf_cache(&dir, false)?;
        perf_rows("NVFP4 cache", &gn, &scn, &long)?
    } else {
        println!("DORY2_NVFP4_DIR is unset: the NVFP4 cache rows were not measured");
        Vec::new()
    };

    for row in bf16.iter().chain(&nvfp4) {
        for (what, v) in [
            ("prefill512", row.prefill512),
            ("prefill4096", row.prefill4096),
            ("decode", row.decode),
            ("cold_ttft_ms", row.cold_ttft_ms),
            ("warm_ttft_ms", row.warm_ttft_ms),
        ] {
            assert!(v.is_finite() && v > 0.0, "K={}: {what} = {v}", row.loops);
        }
    }
    assert_eq!(bf16.len(), 4, "one row per loop count");
    Ok(())
}
