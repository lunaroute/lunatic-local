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

/// An engine `teacher_force` drives: the CPU reference or the Metal engine.
trait Forward {
    /// Names the engine in printed lines.
    fn label(&self) -> &'static str;
    /// Clear all state and run at `loops` loops from now on.
    fn start(&mut self, loops: usize);
    /// Feed `ids` as one batch; returns the last token's logits.
    fn batch(&mut self, ids: &[u32]) -> Vec<f32>;
    /// Feed `ids` in batches starting at `starts` (the fixture's
    /// `batch_boundaries`, first entry 0); returns the last token's logits.
    fn prompt(&mut self, ids: &[u32], starts: &[usize]) -> Vec<f32> {
        assert_eq!(starts.first(), Some(&0), "batch boundaries {starts:?} do not start at 0");
        let mut bounds = starts.to_vec();
        bounds.push(ids.len());
        let mut logits = Vec::new();
        for w in bounds.windows(2) {
            logits = self.batch(&ids[w[0]..w[1]]);
        }
        logits
    }
}

struct CpuRun<'a> {
    cpu: &'a Dory2Cpu,
    st: Option<model::dory2::Dory2CpuState>,
}

impl<'a> CpuRun<'a> {
    fn new(cpu: &'a Dory2Cpu) -> Self {
        CpuRun { cpu, st: None }
    }
}

impl Forward for CpuRun<'_> {
    fn label(&self) -> &'static str {
        "CPU"
    }
    fn start(&mut self, loops: usize) {
        self.st = Some(self.cpu.new_state(loops));
    }
    fn batch(&mut self, ids: &[u32]) -> Vec<f32> {
        self.cpu.eval_last(self.st.as_mut().expect("start first"), ids).unwrap()
    }
}

/// Replay the prompt in the fixture's batches, then teacher-force the
/// first `steps` generated tokens one at a time.
fn teacher_force(eng: &mut dyn Forward, c: &Case, steps: usize, near_tie: f32, tol: f32) -> Outcome {
    assert!(steps >= 1 && steps <= c.generated.len(), "{}: {steps} steps of {} generated", c.name, c.generated.len());
    assert!(c.top.len() >= steps && c.chosen_logprob.len() >= steps, "{}: fixture rows shorter than generated", c.name);
    let who = eng.label();
    let t0 = Instant::now();
    eng.start(c.loops);
    let mut logits = eng.prompt(&c.prompt, &c.batch_boundaries);
    let t_prompt = t0.elapsed();
    let mut o = Outcome { steps, ..Default::default() };
    for i in 0..steps {
        let want = c.generated[i];
        assert_eq!(c.top[i][0].0, want, "{} step {i}: fixture's chosen token is not its top token", c.name);
        if let Some(bad) = logits.iter().position(|l| !l.is_finite()) {
            o.failures.push(format!("step {i}: {who} logit {bad} is {}", logits[bad]));
        }
        let (best, lse) = score(&logits);
        let lp = logits[want as usize] - lse;
        let top5 = c.top[i].iter().map(|&(id, l)| (logits[id as usize] - lse - l).abs()).fold(0f32, f32::max);
        o.worst_top5 = o.worst_top5.max(top5);
        o.argmax.push(best);
        o.top5_lp.push(c.top[i].iter().map(|&(id, _)| logits[id as usize] - lse).collect());
        if std::env::var_os("DORY2_TRACE_STEPS").is_some() {
            println!("  {} step {i}: {who} logprob {lp:.5} fixture {:.5} top5 err {top5:.5}", c.name, c.chosen_logprob[i]);
        }
        let gap = c.top[i][0].1 - c.top[i][1].1;
        let err = (lp - c.chosen_logprob[i]).abs();
        // NaN-safe: a non-finite error is always the worst.
        if !(err <= o.worst_err) {
            o.worst_err = err;
            o.worst_step = i;
        }
        if best == want {
            o.exact += 1;
        } else if gap < near_tie {
            o.near_ties += 1;
            println!("  {} step {i}: near tie (gap {gap:.4}), {who} picked {best}, fixture {want}", c.name);
        } else {
            o.failures.push(format!("step {i}: {who} argmax {best}, fixture {want}, fixture gap {gap:.4}"));
        }
        if !(err <= tol) {
            o.failures.push(format!("step {i}: {who} logprob {lp:.5} vs fixture {:.5} (err {err:.5})", c.chosen_logprob[i]));
        }
        if i == 0 {
            println!("  {} step 0: {who} logprob {lp:.5}, fixture {:.5}", c.name, c.chosen_logprob[0]);
        }
        if i + 1 < steps {
            logits = eng.batch(&[want]);
        }
    }
    assert_eq!(o.argmax.len(), steps);
    println!(
        "{} ({who}): {} steps, {} exact, {} near ties, worst |logprob err| {:.5} at step {}, worst top-5 err {:.5}; prompt {:.1}s, total {:.1}s (busy machine)",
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
        println!("  FAIL {} ({who}): {f}", c.name);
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
        let o = teacher_force(&mut CpuRun::new(&cpu), c, c.generated.len(), NEAR_TIE, LOGPROB_TOL);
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
        let o = teacher_force(&mut CpuRun::new(&exact), c, c.generated.len(), NEAR_TIE, f32::INFINITY);
        assert!(o.failures.is_empty(), "f32 control {name} picks a different token from llama.cpp");
        controls.push(o);
    }
    drop(exact);
    let half = real_cpu(true);
    let mut failed = Vec::new();
    for name in ["raw_loops1", "raw_loops4"] {
        let c = case(&all, name);
        println!("half-operand batches against the fixture:");
        if !teacher_force(&mut CpuRun::new(&half), c, c.generated.len(), NEAR_TIE, LOGPROB_TOL).failures.is_empty() {
            failed.push(c.name.clone());
        }
    }
    for (name, ctl) in chat.into_iter().zip(&controls) {
        let c = case(&all, name);
        println!("half-operand batches (fixture logprobs not asserted):");
        let o = teacher_force(&mut CpuRun::new(&half), c, c.generated.len(), NEAR_TIE, f32::INFINITY);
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

// ---------------------------------------------------------------------------
// Metal engine against NVIDIA's llama.cpp and the CPU reference.
// ---------------------------------------------------------------------------

#[cfg(feature = "vulkan")]
struct GpuRun<'a> {
    gpu: &'a vk::Gpu,
    e: &'a mut model::dory2_gpu::Dory2Gpu,
}

#[cfg(feature = "vulkan")]
impl Forward for GpuRun<'_> {
    fn label(&self) -> &'static str {
        if cfg!(target_os = "macos") { "Metal" } else { "Vulkan" }
    }
    fn start(&mut self, loops: usize) {
        self.e.set_loops(self.gpu, loops).unwrap();
        self.e.reset_state(self.gpu).unwrap();
        assert_eq!(self.e.n_tokens(), 0);
    }
    /// Teacher forcing feeds one token at a time: the engine's `step`.
    fn batch(&mut self, ids: &[u32]) -> Vec<f32> {
        assert_eq!(ids.len(), 1, "GpuRun feeds prompts through prefill_partitioned");
        self.e.step(self.gpu, ids[0]).unwrap()
    }
    /// The whole prompt in one `prefill_partitioned` call, cut at the
    /// fixture's interior boundaries; a decode step is one-token `step`.
    fn prompt(&mut self, ids: &[u32], starts: &[usize]) -> Vec<f32> {
        assert_eq!(starts.first(), Some(&0), "batch boundaries {starts:?} do not start at 0");
        let mut cuts = starts.to_vec();
        cuts.push(ids.len());
        // The engine cuts batches longer than its chunk further; the CPU
        // reference would then see a different partition.
        for w in cuts.windows(2) {
            assert!(w[1] - w[0] <= METAL_CHUNK, "fixture batch {w:?} is longer than the engine's chunk {METAL_CHUNK}");
        }
        let before = self.e.n_tokens();
        let logits = self.e.prefill_partitioned(self.gpu, ids, &starts[1..]).unwrap();
        assert_eq!(self.e.n_tokens(), before + ids.len());
        logits
    }
}

/// Most tokens per Metal prefill batch: the server's default, and at least
/// the fixture's longest batch (512).
#[cfg(feature = "vulkan")]
const METAL_CHUNK: usize = model::dory2::DORY2_DEFAULT_CHUNK;

/// The one case and step of `dory2_metal_matches_llama` held to
/// `ROUNDED_STEP_TOL` against the CPU reference instead of `LOGPROB_TOL`.
#[cfg(all(feature = "metal", target_os = "macos"))]
const ROUNDED_STEP: (&str, usize) = ("chat_thinking_loops1", 0);
/// Limit for `ROUNDED_STEP`. The step follows a 27-token batch whose multiplies
/// round operands to f16, so harmless changes move it. Measured on an M4 Max
/// with two other implementations of the recurrence, its output scaled by 1 to
/// 64 float steps (64 draws each): sd up to 0.00197, mean 0.0027 from the CPU
/// value, largest miss 0.0081. 0.0027 + 3.7 sd = 0.010. The engine at 44172ec
/// measures 0.0046. `dory2_metal_steps_match_cpu` holds the same prompt at
/// 0.001 without the rounding.
#[cfg(all(feature = "metal", target_os = "macos"))]
const ROUNDED_STEP_TOL: f32 = 0.010;

/// Task 9: the Metal engine on every fixture case, 1-4 loops.
///
/// Every case: the Metal argmax equals the fixture's token at every step
/// except a near tie. Raw cases (5-token prompt, which llama.cpp multiplies
/// in f32): chosen-token logprob within `LOGPROB_TOL` of the fixture. Chat
/// cases: chosen-token logprob within `LOGPROB_TOL` of the CPU reference
/// with `half_operands_in_batches` and the same batch partition, because
/// llama.cpp's batched multiply rounds activations to bfloat16 and its
/// logprobs there sit 0.006-0.019 from exact arithmetic (see
/// `dory2_cpu_half_prefill_within_tolerance`). One step, `ROUNDED_STEP`, is
/// held to `ROUNDED_STEP_TOL` instead.
///
/// The Metal runs come first and the engine is dropped before the CPU
/// reference opens, so the two never hold the model at the same time.
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "needs the real model and a GPU: set DORY2_GGUF"]
fn dory2_gpu_matches_llama() {
    use model::dory2::Dory2KvMode;
    use model::dory2_gpu::{Dory2Gpu, Dory2Opts};
    use sidecar::Sidecar;

    let all = cases();
    assert_eq!(all.len(), 12, "fixture cases");
    for c in &all {
        assert!(!c.generated.is_empty(), "{}: no generated tokens", c.name);
    }
    let is_raw = |c: &Case| c.name.starts_with("raw_");
    assert_eq!(all.iter().filter(|c| is_raw(c)).count(), 4, "raw cases (held to the fixture)");

    let metal: Vec<Outcome> = {
        let gpu = match vk::Gpu::new() {
            Ok(g) if g.coopmat.supported => g,
            Ok(_) => {
                eprintln!("skip: no simdgroup-matrix support (LUNATIC_WMMA=0 or pre-Apple7 GPU)");
                return;
            }
            Err(e) => {
                eprintln!("skip: no GPU ({e})");
                return;
            }
        };
        let path = PathBuf::from(std::env::var("DORY2_GGUF").expect("DORY2_GGUF"));
        let g = Gguf::open(&path).unwrap();
        let qsc = path.with_extension("qsc");
        if Sidecar::open(&qsc).map_or(true, |s| s.needs_rebuild(&g)) {
            println!("building sidecar {}", qsc.display());
            sidecar::build(&g, &qsc, 16384).unwrap();
        }
        let sc = Sidecar::open(&qsc).unwrap();
        let opts = Dory2Opts { ctx: 4096, loops: 1, max_loops: 4, kv_mode: Dory2KvMode::PerLoop, chunk: METAL_CHUNK };
        let mut e = Dory2Gpu::new(&gpu, &g, &sc, opts).unwrap();
        let mut out = Vec::new();
        for c in &all {
            let tol = if is_raw(c) { LOGPROB_TOL } else { f32::INFINITY };
            out.push(teacher_force(&mut GpuRun { gpu: &gpu, e: &mut e }, c, c.generated.len(), NEAR_TIE, tol));
        }
        out
    };

    let half = real_cpu(true);
    let reference: Vec<Outcome> = all
        .iter()
        .map(|c| teacher_force(&mut CpuRun::new(&half), c, c.generated.len(), NEAR_TIE, f32::INFINITY))
        .collect();
    drop(half);

    println!();
    println!(
        "{:<22} {:>5} {:>5} {:>5} {:>9} {:>9} {:>9} {:>6}",
        "case", "steps", "exact", "ties", "|d fix|", "|d cpu|", "held to", "result"
    );
    let mut failed = Vec::new();
    let mut exceptions = 0;
    for ((c, m), r) in all.iter().zip(&metal).zip(&reference) {
        assert_eq!(m.steps, c.generated.len(), "{}: Metal steps", c.name);
        assert_eq!(r.steps, m.steps, "{}: CPU reference steps", c.name);
        let mut bad = m.failures.clone();
        let mut worst_cpu = 0f32;
        let mut exception = None;
        for i in 0..m.steps {
            let d = (m.top5_lp[i][0] - r.top5_lp[i][0]).abs();
            let mut tol = LOGPROB_TOL;
            if (c.name.as_str(), i) == ROUNDED_STEP {
                assert!(!is_raw(c), "{}: raw cases are held to the fixture", c.name);
                assert_eq!((c.prompt.len(), &c.batch_boundaries[..]), (27, &[0][..]), "{}: prompt batch", c.name);
                tol = ROUNDED_STEP_TOL;
                exceptions += 1;
                exception = Some(d);
            }
            if !(d <= worst_cpu) {
                worst_cpu = d;
            }
            if !is_raw(c) && !(d <= tol) {
                bad.push(format!(
                    "step {i}: Metal logprob {:.5} vs half-mode CPU {:.5} (diff {d:.5})",
                    m.top5_lp[i][0], r.top5_lp[i][0]
                ));
            }
        }
        println!(
            "{:<22} {:>5} {:>5} {:>5} {:>9.5} {:>9.5} {:>9} {:>6}",
            c.name,
            m.steps,
            m.exact,
            m.near_ties,
            m.worst_err,
            worst_cpu,
            if is_raw(c) { "fixture" } else { "CPU" },
            if bad.is_empty() { "pass" } else { "FAIL" }
        );
        if let Some(d) = exception {
            println!("  exception: step {} |d cpu| {d:.5} held to {ROUNDED_STEP_TOL}, other steps to {LOGPROB_TOL}", ROUNDED_STEP.1);
        }
        for b in &bad {
            println!("  FAIL {}: {b}", c.name);
        }
        if !bad.is_empty() {
            failed.push(c.name.clone());
        }
    }
    assert_eq!(exceptions, 1, "{ROUNDED_STEP:?} must match exactly one step");
    assert!(failed.is_empty(), "Metal cases outside tolerance: {failed:?}");
}

/// Largest allowed |Metal - CPU| logprob of the fixture's token after a prompt
/// fed one token at a time.
#[cfg(feature = "vulkan")]
const STEP_LOGPROB_TOL: f32 = 0.001;

/// The `chat_thinking` prompts fed one token at a time. One-token batches use
/// f32 matrix-vector multiplies in both engines, so unlike batched prefill no
/// f16 operand rounding separates them and the limit can be tighter.
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "needs the real model and a GPU: set DORY2_GGUF"]
fn dory2_metal_steps_match_cpu() {
    use model::dory2::Dory2KvMode;
    use model::dory2_gpu::{Dory2Gpu, Dory2Opts};
    use sidecar::Sidecar;

    let all = cases();
    let chosen: Vec<&Case> = all.iter().filter(|c| c.name.starts_with("chat_thinking_")).collect();
    assert_eq!(chosen.iter().map(|c| c.loops).collect::<Vec<_>>(), [1, 2, 3, 4], "chat_thinking cases");
    let last_logprob = |eng: &mut dyn Forward, c: &Case| -> f32 {
        eng.start(c.loops);
        let mut logits = Vec::new();
        for &id in &c.prompt {
            logits = eng.batch(&[id]);
        }
        logits[c.generated[0] as usize] - score(&logits).1
    };

    // The engine is dropped before the CPU reference opens the model.
    let metal: Vec<f32> = {
        let gpu = match vk::Gpu::new() {
            Ok(g) if g.coopmat.supported => g,
            Ok(_) => {
                eprintln!("skip: no simdgroup-matrix support (LUNATIC_WMMA=0 or pre-Apple7 GPU)");
                return;
            }
            Err(e) => {
                eprintln!("skip: no GPU ({e})");
                return;
            }
        };
        let path = PathBuf::from(std::env::var("DORY2_GGUF").expect("DORY2_GGUF"));
        let g = Gguf::open(&path).unwrap();
        let qsc = path.with_extension("qsc");
        if Sidecar::open(&qsc).map_or(true, |s| s.needs_rebuild(&g)) {
            println!("building sidecar {}", qsc.display());
            sidecar::build(&g, &qsc, 16384).unwrap();
        }
        let sc = Sidecar::open(&qsc).unwrap();
        let opts = Dory2Opts { ctx: 1024, loops: 1, max_loops: 4, kv_mode: Dory2KvMode::PerLoop, chunk: METAL_CHUNK };
        let mut e = Dory2Gpu::new(&gpu, &g, &sc, opts).unwrap();
        chosen.iter().map(|c| last_logprob(&mut GpuRun { gpu: &gpu, e: &mut e }, c)).collect()
    };

    let cpu = real_cpu(true);
    let mut failed = Vec::new();
    for (c, &m) in chosen.iter().zip(&metal) {
        let r = last_logprob(&mut CpuRun::new(&cpu), c);
        let d = (m - r).abs();
        println!("{} ({} steps): Metal logprob {m:.6}, CPU {r:.6}, diff {d:.6}", c.name, c.prompt.len());
        if !(d <= STEP_LOGPROB_TOL) {
            failed.push(c.name.clone());
        }
    }
    assert!(failed.is_empty(), "one-token steps outside {STEP_LOGPROB_TOL}: {failed:?}");
}
