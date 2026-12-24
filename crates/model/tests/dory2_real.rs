//! Reads the real Dory 2.0 4B GGUF header. Needs `DORY2_GGUF`; no GPU.

use gguf::Gguf;
use model::dory2::Dory2Config;
use std::path::PathBuf;

#[test]
#[ignore = "needs the real model: set DORY2_GGUF"]
fn dory2_real_config() {
    let path = PathBuf::from(std::env::var("DORY2_GGUF").expect("DORY2_GGUF"));
    let g = Gguf::open(&path).unwrap();
    let c = Dory2Config::from_gguf(&g).unwrap();
    assert_eq!(c.n_embd, 3072);
    assert_eq!(c.n_vocab, 131072);
    assert_eq!(c.max_loops, 4);
    assert!(c.eos_ids.contains(&2) && c.eos_ids.contains(&11), "eos_ids {:?}", c.eos_ids);
    assert_eq!(g.tensors.len(), 774);
    assert_eq!(c.conv_dim(), 11264);
    assert_eq!(c.schedule(4).len(), 124);
}

// ---------------------------------------------------------------------------
// CPU reference against NVIDIA's llama.cpp (fixtures recorded by
// tools/dory2_reference/record.py on the reference build, Metal, greedy).
// ---------------------------------------------------------------------------

use model::dory2::{Dory2Cpu, Dory2CpuOpts};
use std::time::Instant;

// Both bounds are four times the worst error measured with the f32 CPU
// reference over the raw case at 1-4 loops (192 steps, 2026-12-25), raised to
// the 0.005 floor: worst |logprob err| 0.00095 (K=2), so 4x = 0.0038. Every
// one of those steps matched the fixture's argmax; no near ties occurred.

/// A step whose fixture top-two log-probabilities are closer than this may
/// pick either token.
const NEAR_TIE: f32 = 0.005;
/// Largest allowed |CPU logprob - llama.cpp logprob| of the chosen token.
const LOGPROB_TOL: f32 = 0.005;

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
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/dory2_llama_parity.json");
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

fn case<'a>(all: &'a [Case], name: &str) -> &'a Case {
    all.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no fixture case {name}"))
}

#[derive(Debug, Default)]
struct Outcome {
    steps: usize,
    exact: usize,
    near_ties: usize,
    worst_err: f32,
    worst_step: usize,
    /// Worst |CPU - fixture| logprob over each step's fixture top 5: close to
    /// the error in logit differences, which the chosen token's logprob
    /// damps by (1 - p).
    worst_top5: f32,
    /// Per step: the CPU's argmax and its logprobs of the fixture's top 5.
    argmax: Vec<u32>,
    top5_lp: Vec<Vec<f32>>,
    failures: Vec<String>,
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

/// Replay the prompt in the fixture's batches, then teacher-force the
/// first `steps` generated tokens one at a time.
fn teacher_force(cpu: &Dory2Cpu, c: &Case, steps: usize, near_tie: f32, tol: f32) -> Outcome {
    let t0 = Instant::now();
    let mut st = cpu.new_state(c.loops);
    let mut bounds = c.batch_boundaries.clone();
    bounds.push(c.prompt.len());
    let mut logits = Vec::new();
    for w in bounds.windows(2) {
        logits = cpu.eval_last(&mut st, &c.prompt[w[0]..w[1]]).unwrap();
    }
    let t_prompt = t0.elapsed();
    let mut o = Outcome { steps, ..Default::default() };
    for i in 0..steps {
        let want = c.generated[i];
        assert_eq!(c.top[i][0].0, want, "{} step {i}: fixture's chosen token is not its top token", c.name);
        let (best, lse) = score(&logits);
        let lp = logits[want as usize] - lse;
        let top5 = c.top[i].iter().map(|&(id, l)| (logits[id as usize] - lse - l).abs()).fold(0f32, f32::max);
        o.worst_top5 = o.worst_top5.max(top5);
        o.argmax.push(best);
        o.top5_lp.push(c.top[i].iter().map(|&(id, _)| logits[id as usize] - lse).collect());
        if std::env::var_os("DORY2_TRACE_STEPS").is_some() {
            println!("  {} step {i}: logprob {lp:.5} fixture {:.5} top5 err {top5:.5}", c.name, c.chosen_logprob[i]);
        }
        let gap = c.top[i][0].1 - c.top[i][1].1;
        let err = (lp - c.chosen_logprob[i]).abs();
        if err > o.worst_err {
            o.worst_err = err;
            o.worst_step = i;
        }
        if best == want {
            o.exact += 1;
        } else if gap < near_tie {
            o.near_ties += 1;
            println!("  {} step {i}: near tie (gap {gap:.4}), CPU picked {best}, fixture {want}", c.name);
        } else {
            o.failures.push(format!("step {i}: CPU argmax {best}, fixture {want}, fixture gap {gap:.4}"));
        }
        if err > tol {
            o.failures.push(format!("step {i}: logprob {lp:.5} vs fixture {:.5} (err {err:.5})", c.chosen_logprob[i]));
        }
        if i == 0 {
            println!("  {} step 0: CPU logprob {lp:.5}, fixture {:.5}", c.name, c.chosen_logprob[0]);
        }
        if i + 1 < steps {
            logits = cpu.eval_last(&mut st, &[want]).unwrap();
        }
    }
    println!(
        "{}: {} steps, {} exact, {} near ties, worst |logprob err| {:.5} at step {}, worst top-5 err {:.5}; prompt {:.1}s, total {:.1}s",
        c.name,
        o.steps,
        o.exact,
        o.near_ties,
        o.worst_err,
        o.worst_step,
        o.worst_top5,
        t_prompt.as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    for f in &o.failures {
        println!("  FAIL {}: {f}", c.name);
    }
    o
}

fn real_cpu(half: bool) -> Dory2Cpu {
    let path = PathBuf::from(std::env::var("DORY2_GGUF").expect("DORY2_GGUF"));
    let g = Gguf::open(&path).unwrap();
    Dory2Cpu::open(&g, Dory2CpuOpts { half_operands_in_batches: half }).unwrap()
}

#[test]
#[ignore = "needs the real model: set DORY2_GGUF"]
fn dory2_cpu_matches_llama() {
    let cpu = real_cpu(false);
    let all = cases();
    let mut failed = Vec::new();
    for k in 1..=4 {
        let c = case(&all, &format!("raw_loops{k}"));
        let o = teacher_force(&cpu, c, c.generated.len(), NEAR_TIE, LOGPROB_TOL);
        if !o.failures.is_empty() {
            failed.push(c.name.clone());
        }
    }
    assert!(failed.is_empty(), "cases outside tolerance: {failed:?}");
}

/// Task 5 Step 6: does rounding every batched multiply's operands to f16, as
/// the shared Metal prefill kernels do, stay within the Step 5 tolerances?
///
/// The raw case's 5-token prompt ran through llama.cpp's f32 small-batch
/// multiply (`mul_mv_ext`, batches of 2-8), so there the half-operand CPU is
/// held to the fixture. Longer prompts ran through `kernel_mul_mm_bf16_f32`,
/// which stages activations as bfloat; the fixture's logprobs then carry that
/// rounding. Measured with the f32 CPU: worst |logprob err| 0.0055-0.019 on
/// the chat cases (top-5 0.03-0.10) against 0.0009 on raw, and rounding the
/// CPU's own batched activations to bf16 moves them by 0.003-0.015. So on the
/// 900-token chat case the half-operand CPU is held to the f32 CPU at the
/// Step 5 tolerances, and to the fixture's argmax only.
#[test]
#[ignore = "needs the real model: set DORY2_GGUF"]
fn dory2_cpu_half_prefill_within_tolerance() {
    let all = cases();
    let chat = ["chat_long_loops1", "chat_long_loops4"];
    let exact = real_cpu(false);
    let mut controls = Vec::new();
    for name in chat {
        let c = case(&all, name);
        println!("f32 control (fixture logprobs not asserted):");
        let o = teacher_force(&exact, c, c.generated.len(), NEAR_TIE, f32::INFINITY);
        assert!(o.failures.is_empty(), "f32 control {name} picks a different token from llama.cpp");
        controls.push(o);
    }
    drop(exact);
    let half = real_cpu(true);
    let mut failed = Vec::new();
    for name in ["raw_loops1", "raw_loops4"] {
        let c = case(&all, name);
        println!("half-operand batches against the fixture:");
        if !teacher_force(&half, c, c.generated.len(), NEAR_TIE, LOGPROB_TOL).failures.is_empty() {
            failed.push(c.name.clone());
        }
    }
    for (name, ctl) in chat.into_iter().zip(&controls) {
        let c = case(&all, name);
        println!("half-operand batches (fixture logprobs not asserted):");
        let o = teacher_force(&half, c, c.generated.len(), NEAR_TIE, f32::INFINITY);
        let mut bad = o.failures.clone();
        let (mut worst, mut worst5) = (0f32, 0f32);
        for i in 0..o.steps {
            let gap = c.top[i][0].1 - c.top[i][1].1;
            if o.argmax[i] != ctl.argmax[i] && gap >= NEAR_TIE {
                bad.push(format!("step {i}: half argmax {}, f32 argmax {}", o.argmax[i], ctl.argmax[i]));
            }
            let d = (o.top5_lp[i][0] - ctl.top5_lp[i][0]).abs();
            worst = worst.max(d);
            for (a, b) in o.top5_lp[i].iter().zip(&ctl.top5_lp[i]) {
                worst5 = worst5.max((a - b).abs());
            }
            if d > LOGPROB_TOL {
                bad.push(format!("step {i}: half logprob {:.5} vs f32 {:.5}", o.top5_lp[i][0], ctl.top5_lp[i][0]));
            }
        }
        println!("{name}: half vs f32 worst |logprob diff| {worst:.5}, worst top-5 diff {worst5:.5}");
        for b in &bad {
            println!("  FAIL {name}: {b}");
        }
        if !bad.is_empty() {
            failed.push(c.name.clone());
        }
    }
    assert!(failed.is_empty(), "cases outside tolerance with half-operand batches: {failed:?}");
}
