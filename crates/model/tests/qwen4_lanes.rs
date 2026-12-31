#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! Several conversations in one pass (`qwen4_lanes`) against each of them alone, on a small random model with the real
//! model's widths, which its kernels need. Needs an M5 or later; elsewhere the tests pass without running.

use anyhow::Result;
use gguf::Gguf;
use half::f16;
use model::qwen4::Qwen4Config;
use model::qwen4_dflash2_gpu::Df2DraftTree;
use model::qwen4_gpu::lanes::{Admission, LaneEnd, LaneRequest, Why};
use model::qwen4_gpu::Qwen4Gpu;
use model::sample::SampleCfg;
use sidecar::Sidecar;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use vk::Gpu;

#[path = "common/qwen4_toy.rs"]
mod toy;
use toy::*;

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

struct Setup {
    gpu: Gpu,
    toy: &'static Toy,
    _lock: std::sync::MutexGuard<'static, ()>,
}

/// `None` where the GPU has no matrix units.
fn setup() -> Result<Option<Setup>> {
    let lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = Gpu::new() else { return Ok(None) };
    if !kernels::qwen4::verify_nax_ok(&gpu) {
        return Ok(None);
    }
    Ok(Some(Setup { gpu, toy: toy(), _lock: lock }))
}

impl Setup {
    fn engine(&self, ctx: u32, drafter: bool, slots: usize, lanes: usize) -> Result<Qwen4Gpu> {
        let draft = drafter.then_some(self.toy.drafter.as_path());
        let t = self.toy;
        let eng = Qwen4Gpu::new_with_lanes(&t.target, &t.cfg, &t.sc, &self.gpu, ctx, 8, None, false, draft, slots, lanes)?;
        assert_eq!(eng.dflash2.is_some(), drafter);
        assert_eq!(eng.max_lanes(), if lanes > 1 { lanes.min(slots) } else { 0 }, "the toy qualifies for lanes");
        Ok(eng)
    }
}

fn request(prompt: &[u32], max_new: usize) -> LaneRequest<'_> {
    LaneRequest { prompt, max_new, n_draft: 7, sample: None, prediction: None, shadow_views: &[] }
}

/// A random draft tree of `n` nodes, linear every other time.
fn random_tree(r: &mut Rng, n: usize) -> Df2DraftTree {
    let mut t = Df2DraftTree::default();
    t.clear_with_root(r.tokens(1)[0]);
    let linear = r.below(2) == 0;
    for node in 1..n {
        let parent = if linear { node - 1 } else { r.below(node) };
        t.push(r.tokens(1)[0], parent as u8, 0.5, 0.5);
    }
    t
}

/// A random path from the root down, as an accepted one.
fn random_path(r: &mut Rng, t: &Df2DraftTree) -> Vec<usize> {
    let mut path = vec![0];
    loop {
        let at = *path.last().unwrap();
        let children: Vec<usize> = (at + 1..t.tokens.len()).filter(|&c| usize::from(t.parents[c]) == at).collect();
        if children.is_empty() || r.below(8) == 0 {
            return path;
        }
        path.push(children[r.below(children.len())]);
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// Names of the parts in which two states differ.
fn differing(a: &[(&'static str, Vec<u8>)], b: &[(&'static str, Vec<u8>)]) -> Vec<&'static str> {
    a.iter().zip(b).filter(|(x, y)| x != y).map(|(x, _)| x.0).collect()
}

/// One conversation: a prompt, then for each pass a draft tree and what is accepted of it.
struct Script {
    prompt: Vec<u32>,
    rounds: Vec<(Df2DraftTree, Vec<usize>, usize)>,
}

impl Script {
    fn random(r: &mut Rng, prompt: usize, rounds: usize, widths: &[usize]) -> Self {
        let rounds = (0..rounds)
            .map(|_| {
                let width = widths[r.below(widths.len())];
                let n = 1 + r.below(width);
                let tree = random_tree(r, n);
                let path = random_path(r, &tree);
                (tree, path, width)
            })
            .collect();
        Self { prompt: r.tokens(prompt), rounds }
    }

    fn len_after(&self, rounds: usize) -> usize {
        self.prompt.len() + self.rounds[..rounds].iter().map(|r| r.1.len()).sum::<usize>()
    }
}

type State = Vec<(&'static str, Vec<u8>)>;

/// The script through today's path for one conversation: every pass's logits, and the state at the end.
fn run_single(s: &Setup, eng: &mut Qwen4Gpu, script: &Script) -> Result<(Vec<Vec<f32>>, State)> {
    eng.reset_state(&s.gpu)?;
    eng.prefill_fast(&s.gpu, &script.prompt, false)?;
    let mut logits = Vec::new();
    for (i, (tree, path, width)) in script.rounds.iter().enumerate() {
        let pos = script.len_after(i) as u32;
        // Rows up to the width, as the lanes have them: the single path would take 2 rows for 2 nodes.
        let mut padded = tree.clone();
        while padded.tokens.len() < *width && tree.tokens.len() <= width / 2 {
            let last = padded.tokens.len() - 1;
            let tok = padded.tokens[last];
            padded.push(tok, if tree.is_linear { last as u8 } else { 0 }, 0.1, 0.1);
        }
        let mut lg = Vec::new();
        eng.step_verify_tree(&s.gpu, &padded, pos, Some(&mut lg))?;
        lg.truncate(tree.tokens.len() * VOCAB);
        logits.push(lg);
        let toks: Vec<u32> = path.iter().map(|&n| tree.tokens[n]).collect();
        let slots: Vec<u8> = path.iter().map(|&n| n as u8).collect();
        eng.commit_tree_path(&s.gpu, &toks, &slots, pos)?;
    }
    let state = eng.conversation_state(&s.gpu, None, script.len_after(script.rounds.len()))?;
    Ok((logits, state))
}

/// The scripts together, one lane each, their rows in the order `order` gives for each pass. Logits and state per script.
fn run_lanes(s: &Setup, eng: &mut Qwen4Gpu, scripts: &[&Script], mut order: impl FnMut(usize) -> Vec<usize>) -> Result<Vec<(Vec<Vec<f32>>, State)>> {
    eng.reset_state(&s.gpu)?;
    let mut lanes = Vec::new();
    for script in scripts {
        let a = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &request(&script.prompt, 1000), &mut |_| Ok(true))?;
        let Admission::Lane(lane) = a.outcome else { panic!("{:?}", a.outcome) };
        lanes.push(lane);
    }
    let mut out: Vec<(Vec<Vec<f32>>, State)> = scripts.iter().map(|_| (Vec::new(), State::new())).collect();
    for i in 0..scripts.iter().map(|s| s.rounds.len()).max().unwrap() {
        let who: Vec<usize> = order(i).into_iter().filter(|&j| i < scripts[j].rounds.len()).collect();
        let trees: Vec<_> = who.iter().map(|&j| (lanes[j], scripts[j].rounds[i].2, &scripts[j].rounds[i].0)).collect();
        let logits = eng.lanes_verify(&s.gpu, &trees)?;
        for (&j, lg) in who.iter().zip(logits) {
            out[j].0.push(lg);
            eng.lane_keep(lanes[j], &scripts[j].rounds[i].0, &scripts[j].rounds[i].1);
        }
    }
    for ((o, script), &lane) in out.iter_mut().zip(scripts).zip(&lanes) {
        o.1 = eng.conversation_state(&s.gpu, Some(lane), script.len_after(script.rounds.len()))?;
    }
    Ok(out)
}

/// Every pass over several lanes gives each of them the logits and the state of today's passes over one conversation, bit
/// for bit: 1 to 4 lanes of 4 or 8 rows in any order, some rows unused, some lanes with the whole context in reach and
/// some not. The kernels promise that a token's result does not depend on the others, so there is nothing to tolerate.
#[test]
fn passes_over_lanes_match_single_passes_bit_for_bit() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(1024, false, 4, 4)?;
    let r = &mut Rng(77);
    for round in 0..16 {
        let n = if round == 0 { 1 } else { [2, 2, 3, 4][round % 4] };
        let widths: &[usize] = match n {
            2 => [&[4][..], &[4, 8]][round / 4 % 2],
            _ => &[4],
        };
        let scripts: Vec<Script> = (0..n)
            .map(|i| {
                let most = [50, 200][r.below(2)];
                let len = 16 + r.below(most);
                // Of three lanes one can have 8 rows.
                Script::random(r, len, 6, if n == 3 && i == 0 { &[8] } else { widths })
            })
            .collect();
        let refs: Vec<&Script> = scripts.iter().collect();
        let mut place = Rng(round as u64 + 5);
        let together = run_lanes(&s, &mut eng, &refs, |_| {
            let mut order: Vec<usize> = (0..n).collect();
            (1..n).for_each(|i| order.swap(i, place.below(i + 1)));
            order
        })?;
        for (i, (script, (logits, state))) in scripts.iter().zip(&together).enumerate() {
            let (want, want_state) = run_single(&s, &mut eng, script)?;
            assert!(want[0][..VOCAB] != want[1][..VOCAB], "the toy says the same whatever it reads");
            for (pass, (got, want)) in logits.iter().zip(&want).enumerate() {
                let worst = got.chunks(VOCAB).zip(want.chunks(VOCAB)).map(|(a, b)| cosine(a, b)).fold(1.0, f64::min);
                assert!(got == want, "round {round}, lane {i} of {n}, pass {pass}: other logits, worst cosine {worst}");
            }
            let bad = differing(state, &want_state);
            assert!(bad.is_empty(), "round {round}, lane {i} of {n}: another state left in {bad:?}");
        }
    }
    Ok(())
}

/// What the sink of one request saw and, once it has ended, how.
#[derive(Default)]
struct Reply {
    toks: Vec<u32>,
    end: Option<LaneEnd>,
}

/// Serve `prompts` with lanes, up to `most` at a time, each joining when a lane is free and `wait[i]` rounds have run.
fn serve(s: &Setup, eng: &mut Qwen4Gpu, reqs: &[LaneRequest], wait: &[usize], most: usize) -> Result<Vec<Reply>> {
    let mut replies: Vec<Reply> = reqs.iter().map(|_| Reply::default()).collect();
    let (mut lane_of, mut next, mut round) = (vec![None; 4], 0, 0);
    while next < reqs.len() || lane_of.iter().any(Option::is_some) {
        while next < reqs.len() && eng.running_lanes() < most && round >= wait[next] {
            let a = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &reqs[next], &mut |_| Ok(true))?;
            replies[next].toks.extend(a.first);
            match a.outcome {
                Admission::Lane(lane) => lane_of[lane] = Some(next),
                Admission::Done => replies[next].end = Some(LaneEnd::Length),
                Admission::Alone(why) => replies[next].end = Some(LaneEnd::Alone(why)),
            }
            next += 1;
        }
        let ended = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |lane, tok| {
            replies[lane_of[lane].expect("a running lane")].toks.push(tok);
            true
        })?;
        for (lane, end) in ended {
            replies[lane_of[lane].take().unwrap()].end = Some(end);
        }
        round += 1;
    }
    Ok(replies)
}

/// How many tokens of `reply` M=1 decoding would have said too, each after the text that `reply` has before it, with the
/// same random numbers. One token's rounding must not decide over the rest: the toy is chaotic.
fn agreement(s: &Setup, eng: &mut Qwen4Gpu, prompt: &[u32], reply: &[u32], sample: Option<(&SampleCfg, u64)>) -> Result<usize> {
    eng.reset_state(&s.gpu)?;
    eng.prefill_fast(&s.gpu, &prompt[..prompt.len() - 1], false)?;
    let mut rng = sample.map(|(_, seed)| model::sample::Rng::new(seed));
    let mut hits = 0;
    let fed = [&prompt[prompt.len() - 1..], reply].concat();
    for (i, &want) in reply.iter().enumerate() {
        let (greedy, logits, _) = eng.step_logits(&s.gpu, fed[i], (prompt.len() - 1 + i) as u32)?;
        let said = match (sample, &mut rng) {
            (Some((cfg, _)), Some(rng)) => model::sample::sample(&logits, cfg, rng),
            _ => greedy,
        };
        hits += usize::from(said == want);
    }
    Ok(hits)
}

/// Whole replies, with drafts from the drafter and from text that is right in places, of 2 to 4 conversations that join
/// at different times: greedy and sampled, they follow the target as closely as today's path for one conversation does.
#[test]
fn replies_in_lanes_follow_the_target_as_single_ones_do() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let r = &mut Rng(4242);
    let cfg = SampleCfg { temp: 0.15, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    for (drafter, sampled) in [(true, false), (true, true), (false, false), (false, true)] {
        let mut eng = s.engine(1024, drafter, 4, 4)?;
        // `agreement()` replays M=1 with the same RNG seed, which tests the `--spec-reject off` seeded-identity mode.
        eng.set_spec_reject(false);
        let (mut hits, mut total) = ([0usize; 2], 0);
        let (mut turns, mut tokens, mut rows) = (0, 0, 0);
        for set in 0..5u64 {
            let n = 2 + set as usize % 3;
            let prompts: Vec<Vec<u32>> = (0..n)
                .map(|_| {
                    let len = 16 + r.below(120);
                    r.tokens(len)
                })
                .collect();
            let most: Vec<usize> = (0..n).map(|_| 20 + r.below(40)).collect();
            let sample = |i: usize| sampled.then_some((&cfg, set * 10 + i as u64));
            let bare: Vec<LaneRequest> = (0..n).map(|i| LaneRequest { sample: sample(i), ..request(&prompts[i], most[i]) }).collect();
            eng.reset_state(&s.gpu)?;
            // A first run's replies, with a wrong token here and there, draft for the second.
            let hints: Vec<Vec<u32>> = serve(&s, &mut eng, &bare, &[0, 0, 3, 7], 4)?
                .into_iter()
                .zip(&prompts)
                .map(|(reply, p)| {
                    let mut hint = [&p[8..], &reply.toks[..]].concat();
                    hint.iter_mut().skip(p.len() + 4).step_by(29).for_each(|t| *t = (*t + 1) % VOCAB as u32);
                    hint
                })
                .collect();
            let before = eng.lane_totals();
            let reqs: Vec<LaneRequest> =
                (0..n).map(|i| LaneRequest { sample: sample(i), prediction: Some(&hints[i]), ..request(&prompts[i], most[i]) }).collect();
            eng.reset_state(&s.gpu)?;
            let replies = serve(&s, &mut eng, &reqs, &[0, 0, 3, 7], 4)?;
            let t = eng.lane_totals();
            turns += t.turns - before.turns;
            tokens += t.tokens - before.tokens;
            rows += t.rows - before.rows;
            for (i, (p, reply)) in prompts.iter().zip(&replies).enumerate() {
                assert_eq!((reply.toks.len(), reply.end), (most[i], Some(LaneEnd::Length)));
                let mut single = Vec::new();
                eng.reset_state(&s.gpu)?;
                eng.generate_stream_spec(&s.gpu, Some(&s.toy.sc), p, most[i], 7, sample(i), Some(&hints[i]), &[], &mut |t| {
                    single.push(t);
                    true
                })?;
                hits[0] += agreement(&s, &mut eng, p, &reply.toks, sample(i))?;
                hits[1] += agreement(&s, &mut eng, p, &single, sample(i))?;
                total += most[i];
            }
        }
        eprintln!("drafter {drafter}, sampled {sampled}: of {total} tokens M=1 agrees with {} in lanes, {} alone; {turns} turns, {rows} rows, {tokens} tokens", hits[0], hits[1]);
        assert!(tokens * 20 > turns * if sampled { 23 } else { 28 }, "too few accepted drafts to mean anything");
        assert!(hits[0] * 2 > total && hits[0] + total / 25 >= hits[1], "lanes lose the target");
    }
    Ok(())
}

/// Default `spec_reject == true` in multi-lane decoding: accepts stochastic drafts across lanes, repeats
/// deterministically for seeded requests, and leaves the exact same GPU state as plain decoding on the emitted text.
#[test]
fn spec_reject_lanes_accept_repeat_and_preserve_state() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(1024, true, 4, 4)?;
    assert!(eng.spec_reject(), "spec_reject must default to ON");
    let prev_vr = std::env::var("LUNATIC_VERIFY_ROWS").ok();
    // SAFETY: `setup()` holds `GPU_TEST_LOCK`, serializing tests in this binary.
    unsafe { std::env::set_var("LUNATIC_VERIFY_ROWS", "all") };
    let cfg = SampleCfg { temp: 0.15, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let r = &mut Rng(9001);
    let prompts: Vec<Vec<u32>> = (0..3)
        .map(|_| {
            let len = 32 + r.below(40);
            r.tokens(len)
        })
        .collect();
    // First pass gets realistic shadow views (with edits) so hybrid DFlash-2 + ShadowBurst trees exercise both
    // stochastic and deterministic siblings in multi-lane rejection sampling.
    let bare: Vec<LaneRequest> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| LaneRequest { sample: Some((&cfg, 100 + i as u64)), ..request(p, 36) })
        .collect();
    eng.reset_state(&s.gpu)?;
    let warm = serve(&s, &mut eng, &bare, &[0, 0, 2], 4)?;
    let views: Vec<Vec<Vec<u32>>> = warm
        .iter()
        .zip(&prompts)
        .map(|(rep, p)| {
            let mut h = [p.as_slice(), &rep.toks[..]].concat();
            h.iter_mut().skip(p.len() + 4).step_by(7).for_each(|t| *t = (*t + 1) % VOCAB as u32);
            vec![h]
        })
        .collect();
    let reqs: Vec<LaneRequest> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| LaneRequest {
            sample: Some((&cfg, 100 + i as u64)),
            shadow_views: &views[i],
            ..request(p, 36)
        })
        .collect();

    eng.reset_state(&s.gpu)?;
    let before = eng.lane_totals();
    let run1 = serve(&s, &mut eng, &reqs, &[0, 0, 2], 4)?;
    let after = eng.lane_totals();
    let (turns, rows, tokens) = (after.turns - before.turns, after.rows - before.rows, after.tokens - before.tokens);
    eprintln!(
        "spec_reject lanes: {turns} turns, {rows} rows, {tokens} tokens ({:.2} tok/turn)",
        tokens as f64 / turns.max(1) as f64
    );

    eng.reset_state(&s.gpu)?;
    let run2 = serve(&s, &mut eng, &reqs, &[0, 0, 2], 4)?;
    match prev_vr {
        Some(v) => unsafe { std::env::set_var("LUNATIC_VERIFY_ROWS", v) },
        None => unsafe { std::env::remove_var("LUNATIC_VERIFY_ROWS") },
    }
    assert!(rows > turns * 2, "expected multi-row stochastic trees in lanes (turns={turns}, rows={rows})");
    assert!(tokens > turns, "expected multi-lane stochastic rejection to accept drafts (turns={turns}, tokens={tokens})");

    for (i, (a, b)) in run1.iter().zip(&run2).enumerate() {
        assert_eq!(a.toks, b.toks, "lane {i}: seeded spec_reject=true must repeat identically");
        assert_eq!(a.end, Some(LaneEnd::Length));
        // Verify the cached turn-end state matches plain decoding on prompt + emitted tokens (excluding last).
        let mut full = prompts[i].clone();
        full.extend_from_slice(&a.toks);
        let hit = eng.restore_prefix_or_reset(&s.gpu, &full, false)?;
        assert_eq!(hit, full.len() - 1, "lane {i}: turn-end prefix anchor missing");
        let got = eng.step_logits(&s.gpu, *full.last().unwrap(), hit as u32)?.1;
        let mut fresh = s.engine(1024, true, 1, 0)?;
        fresh.prefill_fast(&s.gpu, &prompts[i], false)?;
        for (k, &tok) in a.toks[..a.toks.len() - 1].iter().enumerate() {
            fresh.step(&s.gpu, tok, (prompts[i].len() + k) as u32)?;
        }
        let want_step = fresh.step_logits(&s.gpu, *full.last().unwrap(), hit as u32)?.1;
        let cos_step = cosine(&got, &want_step);
        fresh.reset_state(&s.gpu)?;
        fresh.prefill_fast(&s.gpu, &full[..hit], false)?;
        let want_pf = fresh.step_logits(&s.gpu, *full.last().unwrap(), hit as u32)?.1;
        let cos_pf = cosine(&got, &want_pf);
        eprintln!("lane {i}: cos_vs_plain_step={cos_step:.6}, cos_vs_prefill_fast={cos_pf:.6}");
        assert!(cos_step > 0.999, "lane {i}: post-turn logits drifted from plain decode (cos={cos_step}, pf={cos_pf})");
    }
    Ok(())
}

impl Setup {
    fn admit(&self, eng: &mut Qwen4Gpu, req: &LaneRequest) -> Result<(usize, usize, u32)> {
        let a = eng.lane_admit(&self.gpu, Some(&self.toy.sc), req, &mut |_| Ok(true))?;
        let Admission::Lane(lane) = a.outcome else { panic!("{:?}", a.outcome) };
        Ok((lane, a.cached_tokens, a.first.expect("a first token")))
    }

    /// Rounds until `n` have run or a lane has ended; tokens go to `out[lane]`.
    fn rounds(&self, eng: &mut Qwen4Gpu, n: usize, out: &mut [Vec<u32>]) -> Result<Vec<(usize, LaneEnd)>> {
        for _ in 0..n {
            let ended = eng.lanes_round(&self.gpu, Some(&self.toy.sc), &mut |lane, tok| {
                out[lane].push(tok);
                true
            })?;
            if !ended.is_empty() {
                return Ok(ended);
            }
        }
        Ok(Vec::new())
    }

    /// Resume `toks` and one token more from the prefix cache: how much of it was there, and that state.
    fn resumed(&self, eng: &mut Qwen4Gpu, toks: &[u32]) -> Result<(usize, State)> {
        let hit = eng.restore_prefix_or_reset(&self.gpu, &[toks, &[7]].concat(), false)?;
        Ok((hit, eng.conversation_state(&self.gpu, None, hit)?))
    }
}

fn assert_same(got: &State, want: &State, what: &str) {
    let bad = differing(got, want);
    assert!(bad.is_empty(), "{what}: {bad:?} differ");
}

/// Two requests over one document, a third whose prompt goes on from a running lane's text, and an exact repeat of a
/// running lane's prompt. Each gets a bank of its own, resumes where the text is shared, and leaves the others' state
/// alone. What a lane leaves behind is resumed to the bit.
#[test]
fn lanes_with_shared_text_keep_apart() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    for drafter in [false, true] {
        let mut eng = s.engine(1024, drafter, 4, 4)?;
        eng.set_prefill_chunk_cap(Some(64));
        let r = &mut Rng(91);
        let document = r.tokens(200);
        let ask = |r: &mut Rng| [&document[..], &r.tokens(20)].concat();
        let (a, b) = (ask(r), ask(r));
        // What the prompts leave when nothing else runs.
        let mut alone = Vec::new();
        for p in [&a, &b] {
            eng.reset_state(&s.gpu)?;
            eng.prefill_fast(&s.gpu, p, false)?;
            alone.push(eng.conversation_state(&s.gpu, None, p.len())?);
        }
        eng.reset_state(&s.gpu)?;

        let mut out = vec![Vec::new(); 4];
        let (la, hit, first) = s.admit(&mut eng, &request(&a, 300))?;
        assert_eq!(hit, 0);
        out[la].push(first);
        assert_same(&eng.conversation_state(&s.gpu, Some(la), a.len())?, &alone[0], "a's prompt");
        s.rounds(&mut eng, 5, &mut out)?;
        let (lb, hit, first) = s.admit(&mut eng, &request(&b, 300))?;
        assert_eq!(hit, 192, "b resumes at the last chunk end inside the document");
        out[lb].push(first);
        assert_same(&eng.conversation_state(&s.gpu, Some(lb), b.len())?, &alone[1], "b's prompt");
        s.rounds(&mut eng, 5, &mut out)?;

        // Goes on from the text of `a`, prompt and part of the reply, while `a` runs in the only bank that begins so.
        let on = [&a[..], &out[la][..4], &r.tokens(9)].concat();
        let held = |eng: &mut Qwen4Gpu, lane: usize, out: &[Vec<u32>], prompt: &[u32]| {
            eng.conversation_state(&s.gpu, Some(lane), prompt.len() + out[lane].len() - 1)
        };
        let (before_a, before_b) = (held(&mut eng, la, &out, &a)?, held(&mut eng, lb, &out, &b)?);
        let (lc, hit, first) = s.admit(&mut eng, &request(&on, 300))?;
        assert_eq!(hit, a.len(), "resumes at the end of a's prompt");
        out[lc].push(first);
        let (ld, hit, first) = s.admit(&mut eng, &request(&b, 300))?;
        assert_eq!((hit, first), (b.len(), out[lb][0]), "the repeat finds b's prompt and its first token");
        out[ld].push(first);
        assert_same(&eng.conversation_state(&s.gpu, Some(ld), b.len())?, &alone[1], "b's prompt again");
        assert_same(&held(&mut eng, la, &out, &a)?, &before_a, "a after others joined");
        assert_same(&held(&mut eng, lb, &out, &b)?, &before_b, "b after others joined");
        assert_eq!(eng.running_lanes(), 4);
        let fifth = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &request(&a, 5), &mut |_| Ok(true))?;
        assert_eq!(fifth.outcome, Admission::Alone(Why::AllLanesTaken));

        s.rounds(&mut eng, 8, &mut out)?;
        // Each ends in turn, while the rest go on, and is found again to the bit.
        for (lane, prompt) in [(la, &a), (lb, &b), (lc, &on), (ld, &b)] {
            s.rounds(&mut eng, 2, &mut out)?;
            let want = held(&mut eng, lane, &out, prompt)?;
            eng.lane_end(&s.gpu, lane)?;
            eng.lane_end(&s.gpu, lane)?; // a second time does nothing
            let text = [prompt, &out[lane][..out[lane].len() - 1]].concat();
            let (hit, got) = s.resumed(&mut eng, &text)?;
            assert_eq!(hit, text.len(), "the turn's end is in the prefix cache");
            assert_same(&got, &want, "a resumed turn end");
        }
        assert_eq!(eng.running_lanes(), 0);
    }
    Ok(())
}

/// A long prompt joins while a lane runs: the lane gets rounds between the chunks, and neither notices the other. The
/// newcomer given up half way leaves nothing wrong behind.
#[test]
fn lanes_run_on_while_a_newcomer_prefills() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(2048, true, 4, 4)?;
    eng.set_prefill_chunk_cap(Some(64));
    let r = &mut Rng(17);
    let (a, long) = (r.tokens(70), r.tokens(900));
    eng.reset_state(&s.gpu)?;
    eng.prefill_fast(&s.gpu, &long, false)?;
    let want_long = eng.conversation_state(&s.gpu, None, long.len())?;
    for give_up in [true, false] {
        eng.reset_state(&s.gpu)?;
        let (la, _, first) = s.admit(&mut eng, &request(&a, 500))?;
        let mut reply = vec![first];
        let mut pauses = 0;
        let joined = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &request(&long, 50), &mut |eng| {
            pauses += 1;
            for _ in 0..2 {
                eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |lane, tok| {
                    assert_eq!(lane, la);
                    reply.push(tok);
                    true
                })?;
            }
            Ok(!(give_up && pauses == 7))
        });
        if give_up {
            assert!(joined.is_err() && pauses == 7);
        } else {
            let Admission::Lane(lane) = joined?.outcome else { panic!("no lane") };
            assert!(pauses >= 13);
            assert_same(&eng.conversation_state(&s.gpu, Some(lane), long.len())?, &want_long, "the newcomer");
        }
        // `a` said what it says alone, by the agreement of the tokens and the state it left.
        let text = [&a[..], &reply[..reply.len() - 1]].concat();
        let want = eng.conversation_state(&s.gpu, Some(la), text.len())?;
        eng.lane_end(&s.gpu, la)?;
        let (hit, got) = s.resumed(&mut eng, &text)?;
        assert_eq!(hit, text.len());
        assert_same(&got, &want, "the lane that ran on");
        let (hit, _) = s.resumed(&mut eng, &long)?;
        if hit < long.len() {
            eng.prefill_fast(&s.gpu, &long[hit..], false)?;
        }
        assert_same(&eng.conversation_state(&s.gpu, None, long.len())?, &want_long, "the long prompt sent again");
        let hits = agreement(&s, &mut eng, &a, &reply, None)?;
        assert!(hits * 10 > reply.len() * 8, "{hits} of {} tokens", reply.len());
    }
    Ok(())
}

/// A disconnected sink can stop inside an accepted draft while another prompt is between chunks.
/// Closing that lane must leave the live prefill state intact, including the drafter's rings.
#[test]
fn stopping_inside_a_draft_preserves_the_newcomers_prefill() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    if !model::qwen4_decode_ahead::decode_ahead_enabled() {
        return Ok(());
    }
    let mut eng = s.engine(1024, true, 2, 2)?;
    assert!(eng.decode_ahead_active());
    assert!(eng.relax_think().is_none());
    eng.set_prefill_chunk_cap(Some(64));
    let mut r = Rng(404);
    let (prompt, newcomer) = (r.tokens(60), r.tokens(128));

    // Seed a prediction with the prompt's last two tokens and the target's own greedy continuation.
    // This gives the lookup a matching trigram as soon as the first token is emitted.
    let plain = LaneRequest { n_draft: 0, ..request(&prompt, 4) };
    let greedy = serve(&s, &mut eng, &[plain], &[0], 2)?.remove(0).toks;
    assert_eq!(greedy.len(), 4);
    let hint = [&prompt[prompt.len() - 2..], &greedy[..]].concat();
    let req = LaneRequest { prediction: Some(&hint), ..request(&prompt, 8) };

    let mut run = |stop: bool| -> Result<(Option<u32>, State)> {
        eng.reset_state(&s.gpu)?;
        let (old, _, first) = s.admit(&mut eng, &req)?;
        assert_eq!(first, greedy[0]);
        let old_state = eng.conversation_state(&s.gpu, Some(old), prompt.len())?;
        let mut pauses = 0;
        let joined = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &request(&newcomer, 8), &mut |eng| {
            pauses += 1;
            let report = eng.last_prefix_report().clone();
            let before = eng.conversation_state(&s.gpu, None, 64)?;
            let rows = eng.lane_totals().rows;
            let mut sent = Vec::new();
            let ended = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |lane, tok| {
                assert_eq!(lane, old);
                sent.push(tok);
                !stop
            })?;
            assert!(eng.lane_totals().rows > rows + 1, "no draft was verified");
            if stop {
                assert_eq!(ended, [(old, LaneEnd::Stopped)]);
                assert_eq!(sent, [greedy[1]]);
            } else {
                assert!(sent.len() >= 2, "the control round must accept a draft");
                assert_eq!(sent[0], greedy[1]);
            }
            assert_same(&eng.conversation_state(&s.gpu, None, 64)?, &before, "live state between chunks");
            assert_eq!(eng.last_prefix_report(), &report);
            Ok(true)
        })?;
        assert_eq!(pauses, 1);
        let Admission::Lane(lane) = joined.outcome else { panic!("newcomer was not admitted") };
        let state = eng.conversation_state(&s.gpu, Some(lane), newcomer.len())?;
        if stop {
            // A retry starts at the old prompt. No row of the discarded draft may count as a hit.
            let retry = [&prompt[..], &greedy[..2]].concat();
            let (hit, restored) = s.resumed(&mut eng, &retry)?;
            assert_eq!(hit, prompt.len());
            assert_same(&restored, &old_state, "the stopped lane's prompt");
        }
        Ok((joined.first, state))
    };
    let (first, want) = run(false)?;
    let (got_first, got) = run(true)?;
    assert_eq!(got_first, first);
    assert_same(&got, &want, "newcomer after the interrupted round");
    // A callback error must also release the live slot. Outside a pause the exact rewind still runs.
    eng.reset_state(&s.gpu)?;
    let (old, _, _) = s.admit(&mut eng, &req)?;
    let failed = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &request(&newcomer, 8), &mut |_| {
        anyhow::bail!("stop prefill")
    });
    assert!(matches!(failed, Err(e) if e.to_string().contains("stop prefill")));
    let ended = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |_, _| false)?;
    assert_eq!(ended, [(old, LaneEnd::Stopped)]);
    let retry = [&prompt[..], &greedy[..2]].concat();
    assert_eq!(eng.restore_prefix_or_reset(&s.gpu, &retry, false)?, prompt.len() + 1);
    Ok(())
}

/// A lane outgrows its bank's storage and moves to a larger one, beside another lane: as if there had been room at once.
/// Where memory forbids it, the lane ends alone, with everything it said in the prefix cache, and the other goes on.
#[test]
fn a_lane_outgrows_its_bank() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(16384, false, 3, 3)?;
    let r = &mut Rng(23);
    let long = Script::random(r, 4080, 12, &[8]);
    let short = Script::random(r, 60, 12, &[4]);
    assert!(long.len_after(12) > 4096);
    let base = eng.history_bank_bytes();
    let got = run_lanes(&s, &mut eng, &[&long, &short], |_| vec![0, 1])?;
    assert!(eng.history_bank_bytes() > base, "a bank grew");
    for (script, (logits, state)) in [&long, &short].into_iter().zip(&got) {
        let (want, want_state) = run_single(&s, &mut eng, script)?;
        assert!(*logits == want, "logits differ");
        assert_same(state, &want_state, "the state at the end");
    }

    let mut eng = s.engine(16384, false, 3, 3)?;
    let mut out = vec![Vec::new(); 3];
    let (small, _, first) = s.admit(&mut eng, &request(&short.prompt, 400))?;
    out[small].push(first);
    let (big, _, first) = s.admit(&mut eng, &request(&long.prompt, 400))?;
    out[big].push(first);
    eng.set_bank_cap_bytes(Some(s.gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) + (1 << 20)));
    let ended = s.rounds(&mut eng, 100, &mut out)?;
    assert_eq!(ended, [(big, LaneEnd::Alone(Why::Memory))]);
    let n = out[small].len();
    assert!(s.rounds(&mut eng, 5, &mut out)?.is_empty() && out[small].len() > n, "the other lane goes on");
    let text = [&long.prompt[..], &out[big]].concat();
    assert_eq!(eng.restore_prefix_or_reset(&s.gpu, &text, false)?, text.len() - 1, "all but the last token");
    Ok(())
}

/// The context's end: the lane goes on alone, and the single path takes it to the last row.
#[test]
fn a_lane_near_the_context_end_goes_on_alone() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(128, true, 2, 2)?;
    let prompt = Rng(5).tokens(80);
    let mut out = vec![Vec::new(); 2];
    let (lane, _, first) = s.admit(&mut eng, &request(&prompt, 400))?;
    out[lane].push(first);
    let ended = s.rounds(&mut eng, 200, &mut out)?;
    assert_eq!(ended, [(lane, LaneEnd::Alone(Why::ContextEnd))]);
    let text = [&prompt[..], &out[lane]].concat();
    assert!(text.len() > 128 - 8 - 8);
    let hit = eng.restore_prefix_or_reset(&s.gpu, &text, false)?;
    assert_eq!(hit, text.len() - 1);
    let mut more = 0;
    eng.generate_stream_spec(&s.gpu, Some(&s.toy.sc), &text[hit..], 400, 7, None, None, &[], &mut |_| {
        more += 1;
        true
    })?;
    assert_eq!(text.len() + more, 129, "one token after the last row");
    Ok(())
}

/// Replies that stop inside a round's accepted drafts, cancelled lanes, an error and random prompts that share text,
/// under a changing memory cap: whatever the prefix cache then gives back is, bit for bit, a state some run had after
/// exactly those tokens.
#[test]
fn the_prefix_cache_survives_random_lanes() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    // By tokens, all values that each part of the state had.
    type Known = std::collections::HashMap<Vec<u32>, Vec<State>>;
    fn check(s: &Setup, eng: &mut Qwen4Gpu, known: &Known, toks: &[u32]) -> Result<bool> {
        let (hit, got) = s.resumed(eng, toks)?;
        let Some(states) = known.get(&toks[..hit.min(toks.len())]) else { return Ok(false) };
        for (i, part) in got.iter().enumerate() {
            // Without a whole window the rings may hold anything.
            let rings = part.0 == "drafter rings" && eng.last_prefix_report().degraded_spec;
            assert!(rings || states.iter().any(|st| st[i] == *part), "{} after {hit} tokens was never so", part.0);
        }
        Ok(true)
    }
    let mut checked = 0;
    for (seed, drafter) in [(1u64, true), (2, false), (3, true)] {
        let mut eng = s.engine(1024, drafter, 4, 4)?;
        eng.set_prefill_chunk_cap(Some(64));
        let r = &mut Rng(0xF00D + seed);
        let mut known = Known::new();
        let mut texts: Vec<Vec<u32>> = vec![r.tokens(150)];
        // Lane -> its prompt and reply.
        let mut running: Vec<Option<(Vec<u32>, Vec<u32>)>> = vec![None; 4];
        for _ in 0..200 {
            match r.below(10) {
                0..=3 if running.iter().any(Option::is_none) => {
                    // A new text, or an old one cut somewhere and gone on with.
                    let old = &texts[r.below(texts.len())];
                    let cut = 16 + r.below(old.len() - 15);
                    let n = 1 + r.below(90);
                    let mut prompt = if r.below(4) == 0 { r.tokens(16 + n) } else { [&old[..cut], &r.tokens(n)].concat() };
                    if r.below(5) == 0 {
                        prompt = old.clone(); // sent again as it was
                    }
                    prompt.truncate(700);
                    let (lane, _, first) = s.admit(&mut eng, &request(&prompt, 1000))?;
                    let state = eng.conversation_state(&s.gpu, Some(lane), prompt.len())?;
                    known.entry(prompt.clone()).or_default().push(state);
                    running[lane] = Some((prompt, vec![first]));
                }
                4..=7 => {
                    let quit = (r.below(4) == 0).then(|| (r.below(4), r.below(5)));
                    let mut seen = [0; 4];
                    let ended = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |lane, tok| {
                        running[lane].as_mut().unwrap().1.push(tok);
                        seen[lane] += 1;
                        quit.is_none_or(|(l, n)| l != lane || seen[lane] <= n)
                    })?;
                    for (lane, end) in ended {
                        assert_eq!(end, LaneEnd::Stopped);
                        let (prompt, reply) = running[lane].take().unwrap();
                        let text = [&prompt[..], &reply].concat();
                        // Stopped by the sink, the state was not seen before; the anchor ends where the reply did.
                        let (hit, got) = s.resumed(&mut eng, &text[..text.len() - 1])?;
                        assert!(hit >= prompt.len(), "at least the prompt's end is there");
                        known.entry(text[..hit].to_vec()).or_default().push(got);
                        texts.push(text);
                    }
                }
                8 => {
                    let lane = r.below(4);
                    if let Some((prompt, reply)) = running[lane].take() {
                        let text = [&prompt[..], &reply[..reply.len() - 1]].concat();
                        let state = eng.conversation_state(&s.gpu, Some(lane), text.len())?;
                        known.entry(text.clone()).or_default().push(state);
                        eng.lane_end(&s.gpu, lane)?;
                        checked += usize::from(check(&s, &mut eng, &known, &text)?);
                        texts.push(text);
                    }
                }
                _ => {
                    if r.below(6) == 0 {
                        eng.lanes_abort();
                        running.iter_mut().for_each(|l| *l = None);
                    }
                    let text = texts[r.below(texts.len())].clone();
                    checked += usize::from(check(&s, &mut eng, &known, &text)?);
                }
            }
        }
    }
    eprintln!("{checked} resumed states checked");
    assert!(checked > 50);
    Ok(())
}

/// A request that runs alone: the same tokens and the same state with lanes set up or not, before and after lanes ran.
#[test]
fn a_lone_request_does_not_notice_lanes() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let r = &mut Rng(31);
    let cfg = SampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let prompts: Vec<Vec<u32>> = [40, 90, 300].map(|n| r.tokens(n)).into();
    let mut all = Vec::new();
    for lanes in [0, 4] {
        let mut eng = s.engine(1024, true, 4, lanes)?;
        for used in [false, true] {
            if used && lanes > 0 {
                let reqs: Vec<LaneRequest> = prompts.iter().map(|p| request(p, 30)).collect();
                serve(&s, &mut eng, &reqs, &[0, 0, 1], 4)?;
            }
            let mut runs = Vec::new();
            for (i, p) in prompts.iter().enumerate() {
                for sample in [None, Some((&cfg, i as u64))] {
                    eng.reset_state(&s.gpu)?;
                    let mut toks = Vec::new();
                    eng.generate_stream_spec(&s.gpu, Some(&s.toy.sc), p, 60, 7, sample, None, &[p[5..].to_vec()], &mut |t| {
                        toks.push(t);
                        true
                    })?;
                    let state = eng.conversation_state(&s.gpu, None, p.len() + 59)?;
                    runs.push((toks, state));
                }
            }
            all.push(runs);
        }
    }
    assert!(all.iter().all(|runs| *runs == all[0]));
    Ok(())
}

/// A reply that ends on an accepted draft, by the sink or by its length, leaves the state after all its tokens but the
/// last, as plain decoding does: that text is found again whole, and what follows it is what M=1 says.
#[test]
fn a_reply_that_ends_inside_accepted_drafts_leaves_the_right_state() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(1024, true, 2, 2)?;
    let r = &mut Rng(404);
    let (mut inside, mut worst) = (0, 1.0f64);
    for _ in 0..6 {
        let prompt = r.tokens(60);
        eng.reset_state(&s.gpu)?;
        let hint = serve(&s, &mut eng, &[request(&prompt, 40)], &[0], 2)?.remove(0).toks;
        for stop in 2..16 {
            for by_sink in [true, false] {
                eng.reset_state(&s.gpu)?;
                let req = LaneRequest { prediction: Some(&hint), ..request(&prompt, if by_sink { 1000 } else { stop }) };
                let (lane, _, first) = s.admit(&mut eng, &req)?;
                let (mut reply, mut in_round, mut ended) = (vec![first], 0, Vec::new());
                while ended.is_empty() {
                    in_round = 0;
                    ended = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |_, tok| {
                        reply.push(tok);
                        in_round += 1;
                        !by_sink || reply.len() < stop
                    })?;
                }
                assert_eq!(ended, [(lane, if by_sink { LaneEnd::Stopped } else { LaneEnd::Length })]);
                assert_eq!(reply.len(), stop);
                // More than one token in the round and the text goes on as the hint does: the last one was a draft.
                inside += usize::from(in_round > 1 && in_round < 8 && hint.starts_with(&reply));
                let text = [&prompt[..], &reply].concat();
                let hit = eng.restore_prefix_or_reset(&s.gpu, &[&text[..], &[7]].concat(), false)?;
                assert_eq!(hit, text.len() - 1, "all but the last token");
                let got = eng.step_logits(&s.gpu, text[hit], hit as u32)?.1;
                eng.reset_state(&s.gpu)?;
                let mut want = Vec::new();
                for (i, &t) in text.iter().enumerate() {
                    want = eng.step_logits(&s.gpu, t, i as u32)?.1;
                }
                worst = worst.min(cosine(&got, &want));
            }
        }
    }
    eprintln!("{inside} replies ended inside a round's drafts; worst cosine to M=1 {worst:.4}");
    assert!(inside > 60);
    assert!(worst > 0.97, "cosine {worst}");
    Ok(())
}

/// Accepted rows wait in the pass's scratch for the next round, and a newcomer's prefill overwrites that scratch. A lane
/// that is interrupted so, before the prefill and between its chunks, ends up bit for bit where it does undisturbed.
#[test]
fn a_newcomer_does_not_disturb_what_waits_for_its_commit() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(1024, true, 3, 3)?;
    eng.set_prefill_chunk_cap(Some(64));
    let r = &mut Rng(203);
    // The last few tokens of a prompt go through the single step, which shares the most scratch.
    let (a, newcomers) = (r.tokens(70), [r.tokens(20), r.tokens(64 * 3 + 5)]);
    let round = |eng: &mut Qwen4Gpu, reply: &mut Vec<u32>| -> Result<()> {
        eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |_, tok| {
            reply.push(tok);
            true
        })?;
        Ok(())
    };
    for new in &newcomers {
        let mut runs = Vec::new();
        for disturbed in [false, true] {
            eng.reset_state(&s.gpu)?;
            let (lane, _, first) = s.admit(&mut eng, &request(&a, 500))?;
            let mut reply = vec![first];
            (0..3).try_for_each(|_| round(&mut eng, &mut reply))?;
            let pauses = new.len() / 64;
            if disturbed {
                let mut n = 0;
                eng.lane_admit(&s.gpu, Some(&s.toy.sc), &request(new, 1), &mut |eng| {
                    n += 1;
                    round(eng, &mut reply)?;
                    Ok(true)
                })?;
                assert_eq!(n, pauses);
            } else {
                (0..pauses).try_for_each(|_| round(&mut eng, &mut reply))?;
            }
            let state = eng.conversation_state(&s.gpu, Some(lane), a.len() + reply.len() - 1)?;
            runs.push((reply, state));
        }
        assert_eq!(runs[0].0, runs[1].0, "newcomer of {}", new.len());
        assert_same(&runs[1].1, &runs[0].1, "the lane beside a newcomer");
    }
    Ok(())
}

/// The bank grows while a branch of a draft tree waits for its commit, which moves rows inside the bank.
#[test]
fn a_bank_grows_under_an_uncommitted_branch() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(16384, false, 3, 3)?;
    let r = &mut Rng(29);
    let prompt = r.tokens(4086);
    let mut tree = Df2DraftTree::default();
    tree.clear_with_root(r.tokens(1)[0]);
    for parent in [0, 0, 2, 3, 0, 4, 6] {
        tree.push(r.tokens(1)[0], parent, 0.5, 0.5);
    }
    let path = [0, 2, 3, 4, 6, 7];
    let mut runs = Vec::new();
    // The bank keeps its size when the engine is reset, so the second run has room from the start.
    for grows in [true, false] {
        eng.reset_state(&s.gpu)?;
        let (lane, ..) = s.admit(&mut eng, &request(&prompt, 500))?;
        eng.lanes_verify(&s.gpu, &[(lane, 8, &tree)])?;
        eng.lane_keep(lane, &tree, &path);
        let before = eng.history_bank_bytes();
        let mut reply = Vec::new();
        eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |_, tok| {
            reply.push(tok);
            true
        })?;
        assert_eq!(eng.history_bank_bytes() > before, grows);
        let state = eng.conversation_state(&s.gpu, Some(lane), prompt.len() + path.len() + reply.len())?;
        runs.push((reply, state));
    }
    assert_eq!(runs[0].0, runs[1].0);
    assert_same(&runs[0].1, &runs[1].1, "after growing");
    Ok(())
}

/// Tokens of `reply` that greedy M=1 decoding would have chosen too, each after the text before it.
fn greedy_agreement(gpu: &Gpu, eng: &mut Qwen4Gpu, prompt: &[u32], reply: &[u32]) -> Result<usize> {
    eng.reset_state(gpu)?;
    let mut said = eng.prefill_fast(gpu, prompt, false)?.0;
    let mut hits = 0;
    for (i, &t) in reply.iter().enumerate() {
        hits += usize::from(said == t);
        said = eng.step(gpu, t, (prompt.len() + i) as u32)?.0;
    }
    Ok(hits)
}

/// Real weights: twelve tasks, three at a time, greedy, follow the target as closely as each alone does. The replies part
/// at near-ties, so only the sums compare: misses are rare and independent enough to allow three standard deviations.
#[test]
#[ignore = "needs QWEN4_GGUF and QWEN4_DRAFT; takes two minutes"]
fn real_model_replies_in_lanes_follow_the_target() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = Gpu::new()?;
    let g = Gguf::open(Path::new(&std::env::var("QWEN4_GGUF")?))?;
    let draft = PathBuf::from(std::env::var("QWEN4_DRAFT")?);
    let (cfg, tok) = (Qwen4Config::from_gguf(&g)?, tokenizer::Tokenizer::from_gguf(&g)?);
    let sc = model::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut eng = Qwen4Gpu::new_with_lanes(&g, &cfg, &sc, &gpu, 8192, 8, None, true, Some(&draft), 3, 3)?;
    assert_eq!(eng.max_lanes(), 3);
    let tasks = [
        "Write an LRU cache in Python.", "Write a B-tree insertion in C.", "Write an ISO 8601 date parser in Rust.",
        "Explain how tides work.", "Tell a story about a lighthouse keeper.", "Compare TCP and QUIC.",
        "Write a SQL query for the top three sellers per region.", "Summarize the causes of the First World War.", "Write a haiku cycle on winter.",
        "Explain quicksort to a child.", "Write a bash script that rotates logs.", "Plan a three-day trip to Lisbon.",
    ];
    const N: usize = 200;
    let (mut missed, mut total) = ([0usize; 2], 0);
    for set in tasks.chunks(3) {
        let prompts = set
            .iter()
            .map(|t| Ok(tok.encode(&format!("<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))?))
            .collect::<Result<Vec<_>>>()?;
        eng.reset_state(&gpu)?;
        let mut lanes = vec![Vec::new(); 3];
        for (i, p) in prompts.iter().enumerate() {
            let a = eng.lane_admit(&gpu, Some(&sc), &request(p, N), &mut |_| Ok(true))?;
            assert_eq!(a.outcome, Admission::Lane(i));
            lanes[i].extend(a.first);
        }
        while eng.running_lanes() > 0 {
            eng.lanes_round(&gpu, Some(&sc), &mut |lane, t| {
                lanes[lane].push(t);
                true
            })?;
        }
        for (p, together) in prompts.iter().zip(&lanes) {
            let mut alone = Vec::new();
            eng.reset_state(&gpu)?;
            eng.generate_stream_spec(&gpu, Some(&sc), p, N, 7, None, None, &[], &mut |t| {
                alone.push(t);
                true
            })?;
            let miss = [together, &alone].map(|r| greedy_agreement(&gpu, &mut eng, p, r).map(|hits| r.len() - hits));
            let [a, b] = miss;
            let (a, b) = (a?, b?);
            eprintln!("misses against M=1 in {N} tokens: {a} in a lane, {b} alone");
            missed[0] += a;
            missed[1] += b;
            total += N;
        }
    }
    eprintln!("sum over {total} tokens: {} in lanes, {} alone", missed[0], missed[1]);
    let spread = 3.0 * ((missed[0] + missed[1]) as f64).sqrt();
    assert!(missed[0] as f64 <= missed[1] as f64 + spread && missed[0] * 20 < total, "lanes lose the target");
    Ok(())
}

/// What a round accepts waits in the pass's scratch for the next one. Whatever runs in between leaves the lanes where they
/// would be without it, also what finds its prefix live and so restores nothing.
#[test]
fn what_runs_between_rounds_leaves_waiting_rows_alone() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(1024, true, 4, 4)?;
    let r = &mut Rng(811);
    let (a, b, other) = (r.tokens(70), r.tokens(90), r.tokens(120));
    let ends: Vec<Vec<u32>> = (0..5).map(|i| r.tokens(9 + i)).collect();
    let ends: Vec<&[u32]> = ends.iter().map(|e| &e[..]).collect();
    let mut want: Option<Vec<State>> = None;
    for what in ["nothing", "decisions", "one decision", "a primed prefix", "a lone request", "another lane's end", "a newcomer"] {
        eng.reset_state(&s.gpu)?;
        let mut out = vec![Vec::new(); 4];
        let mut lanes = Vec::new();
        for p in [&other, &a, &b] {
            let (lane, _, first) = s.admit(&mut eng, &request(p, 500))?;
            out[lane].push(first);
            lanes.push(lane);
        }
        s.rounds(&mut eng, 4, &mut out)?;
        match what {
            "decisions" => drop(eng.eval_logits_batch(&s.gpu, &b, &ends)?), // `b` is what the live buffers hold
            "one decision" => drop(eng.eval_logits(&s.gpu, &[&b[..], ends[0]].concat())?),
            "a primed prefix" => drop(eng.prime_prefix_ephemeral(&s.gpu, &[&b[..], ends[1]].concat())?),
            "a lone request" => {
                let hit = eng.restore_prefix_or_reset(&s.gpu, &a, false)?;
                eng.generate_stream_spec(&s.gpu, Some(&s.toy.sc), &a[hit..], 30, 7, None, None, &[], &mut |_| true)?;
            }
            "another lane's end" => eng.lane_end(&s.gpu, lanes[0])?,
            "a newcomer" => drop(s.admit(&mut eng, &request(&[&a[..], ends[2]].concat(), 9))?),
            _ => {}
        }
        let mut states = Vec::new();
        for (&lane, p) in lanes[1..].iter().zip([&a, &b]) {
            states.push(eng.conversation_state(&s.gpu, Some(lane), p.len() + out[lane].len() - 1)?);
        }
        let want = want.get_or_insert_with(|| states.clone());
        for (got, want) in states.iter().zip(want.iter()) {
            assert_same(got, want, what);
        }
    }
    Ok(())
}

/// Lanes that don't fit are refused before the prompt cache gives anything up for them.
#[test]
fn lanes_that_do_not_fit_cost_no_history() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(16384, true, 3, 3)?;
    let prompt = Rng(61).tokens(4200); // a bank that could be emptied
    eng.reset_state(&s.gpu)?;
    eng.generate_stream_spec(&s.gpu, Some(&s.toy.sc), &prompt, 5, 7, None, None, &[], &mut |_| true)?;
    assert_eq!(eng.reusable_prefix_len(&prompt), prompt.len());
    let used = s.gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    eng.set_bank_cap_bytes(Some(used - eng.history_bank_bytes()));
    assert!(eng.lanes_prepare(&s.gpu).is_err());
    assert_eq!(s.gpu.allocated.load(std::sync::atomic::Ordering::Relaxed), used);
    assert_eq!(eng.reusable_prefix_len(&prompt), prompt.len(), "the prompt is still there");
    eng.set_bank_cap_bytes(None);
    eng.lanes_prepare(&s.gpu)
}

/// Ordinary requests of awkward sizes: each is served, ends as it should, and never panics.
#[test]
fn requests_of_any_size_end() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(256, true, 3, 3)?;
    let r = &mut Rng(977);
    let views = [r.tokens(3), Vec::new(), r.tokens(40)];
    for len in (1..=20).chain([240, 246, 247, 248, 249, 250, 254, 255, 256, 257]) {
        let prompt = r.tokens(len);
        for max_new in [0, 1, 2, 3, usize::MAX] {
            for (n_draft, prediction) in [(7, None), (0, None), (0, Some(&prompt[..])), (7, Some(&[][..]))] {
                eng.reset_state(&s.gpu)?;
                let req = LaneRequest { n_draft, prediction, shadow_views: &views[..n_draft % 4], ..request(&prompt, max_new) };
                for again in [false, true] {
                    let tag = format!("prompt {len}, max_new {max_new}, n_draft {n_draft}, again {again}");
                    let admitted = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &req, &mut |_| Ok(true));
                    if len > 256 {
                        assert!(admitted.is_err(), "{tag}");
                        continue;
                    }
                    let a = admitted?;
                    let mut n = usize::from(a.first.is_some());
                    match a.outcome {
                        Admission::Done => assert!(max_new < 2 && n == max_new, "{tag}"),
                        Admission::Alone(why) => assert!(len < 16 && why == Why::Memory, "{tag}: {why:?}"),
                        Admission::Lane(lane) => {
                            let mut end = Vec::new();
                            while end.is_empty() {
                                end = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |_, _| {
                                    n += 1;
                                    true
                                })?;
                            }
                            if n == max_new {
                                assert_eq!(end, [(lane, LaneEnd::Length)], "{tag}");
                            } else {
                                assert_eq!(end, [(lane, LaneEnd::Alone(Why::ContextEnd))], "{tag}");
                                assert!(len + n + 8 > 256, "{tag}: {n} tokens");
                            }
                        }
                    }
                    assert_eq!(eng.running_lanes(), 0);
                }
            }
        }
    }
    Ok(())
}

/// How alike two copies of a part of the state are: the convolution inputs are FP32, the KV cache may be Q8_0 or NVFP4,
/// the rest is FP16.
fn state_cosine(part: &str, a: &[u8], b: &[u8], kv_fmt: model::qwen4_gpu::Qwen4KvFmt) -> f64 {
    const NVFP4_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let floats = |v: &[u8]| -> Vec<f32> {
        if part == "kv" && kv_fmt == model::qwen4_gpu::Qwen4KvFmt::Nvfp4 {
            let mut out = Vec::with_capacity((v.len() / 144) * 256);
            for head in v.chunks_exact(144) {
                for b in 0..16 {
                    let sc = f16::from_bits(u16::from(head[b] & 0x7F) << 7).to_f32() * 256.0;
                    for i in 0..8 {
                        let byte = head[16 + b * 8 + i];
                        for k in 0..2 {
                            let nib = (byte >> (4 * k)) & 0xF;
                            let mag = NVFP4_MAG[(nib & 7) as usize] * sc;
                            out.push(if (nib & 8) != 0 { -mag } else { mag });
                        }
                    }
                }
            }
            out
        } else if part == "kv" && kv_fmt == model::qwen4_gpu::Qwen4KvFmt::Q8 {
            v.iter().map(|&x| f32::from(x as i8)).collect()
        } else if part.ends_with("conv") {
            v.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
        } else {
            v.chunks_exact(2).map(|x| f16::from_le_bytes([x[0], x[1]]).to_f32()).collect()
        }
    };
    if a == b { 1.0 } else { cosine(&floats(a), &floats(b)) }
}

/// Lanes among everything else an engine serves, at random: requests that run alone, parked ones, decisions, newcomers
/// that give up or fail between their chunks while lanes end, aborted rounds and a changing memory cap, all on texts that
/// share beginnings. What the prefix cache then gives back is a state that some run had after those tokens, and says next
/// what a fresh engine says.
#[test]
fn lanes_and_everything_else_share_one_prefix_cache() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let steps: usize = std::env::var("LANES_STEPS").ok().map_or(150, |v| v.parse().unwrap());
    let first_seed: u64 = std::env::var("LANES_SEED").ok().map_or(1, |v| v.parse().unwrap());
    let seeds: u64 = std::env::var("LANES_SEEDS").ok().map_or(3, |v| v.parse().unwrap());
    let cfg = SampleCfg { temp: 0.3, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let (mut whole, mut mixed, mut unknown, mut lowest) = (0, 0, 0, std::collections::BTreeMap::new());
    let mut did = std::collections::BTreeMap::<&str, usize>::new();
    for seed in first_seed..first_seed + seeds {
        let long = seed % 3 == 0; // texts around the end of a bank's first storage
        let drafter = seed % 4 != 2;
        let mut eng = s.engine(if long { 16384 } else { 1024 }, drafter, 4, 4)?;
        let mut fresh = s.engine(if long { 16384 } else { 1024 }, drafter, 1, 0)?;
        eng.set_prefill_chunk_cap(Some(if long { 1024 } else { 64 }));
        eng.lanes_prepare(&s.gpu)?;
        let most = if long { 5000 } else { 800 };
        let r = &mut Rng(0xABCD_0000 + seed);
        let mut known = std::collections::HashMap::<Vec<u32>, Vec<State>>::new();
        let mut texts: Vec<Vec<u32>> = vec![r.tokens(if long { 4050 } else { 150 })];
        let mut running: Vec<Option<(Vec<u32>, Vec<u32>)>> = vec![None; 4];
        let mut parked: Vec<(prefix_cache::ParkLease, Vec<u32>)> = Vec::new();
        let roomy = s.gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) + (400 << 20);
        let check = |eng: &mut Qwen4Gpu, fresh: &mut Qwen4Gpu, known: &std::collections::HashMap<Vec<u32>, Vec<State>>, text: &[u32], tally: &mut [usize; 3], lowest: &mut std::collections::BTreeMap<&'static str, f64>, tag: &str| -> Result<usize> {
            let (hit, got) = s.resumed(eng, text)?;
            if hit == 0 {
                return Ok(0);
            }
            let degraded = eng.last_prefix_report().degraded_spec;
            fresh.reset_state(&s.gpu)?;
            fresh.prefill_fast(&s.gpu, &text[..hit], false)?;
            let want = fresh.conversation_state(&s.gpu, None, hit)?;
            let (mut same, seen) = (true, known.get(&text[..hit]));
            for (i, (part, want)) in got.iter().zip(&want).enumerate() {
                // The prefill that follows fills the drafter's window, except behind a whole hit.
                if part.0 == "drafter rings" && (degraded || hit < text.len()) || seen.is_some_and(|states| states.iter().any(|st| st[i] == *part)) {
                    continue;
                }
                same = false;
                let cos = state_cosine(part.0, &part.1, &want.1, eng.kv_fmt);
                let low = lowest.entry(part.0).or_insert(1.0f64);
                *low = low.min(cos);
                assert!(cos > 0.9, "{tag}: {} after {hit} tokens has cosine {cos} to a fresh one", part.0);
            }
            tally[if seen.is_none() { 2 } else { usize::from(!same) }] += 1;
            let next = text.get(hit).copied().unwrap_or(7);
            let got = eng.step_logits(&s.gpu, next, hit as u32)?.1;
            let want = fresh.step_logits(&s.gpu, next, hit as u32)?.1;
            let cos = cosine(&got, &want);
            assert!(cos > 0.9, "{tag}: after {hit} tokens cosine {cos}");
            let low = lowest.entry("next logits").or_insert(1.0f64);
            *low = low.min(cos);
            Ok(hit)
        };
        let mut tally = [0; 3];
        for step in 0..steps {
            let new_prompt = |r: &mut Rng, texts: &[Vec<u32>]| {
                let old = &texts[r.below(texts.len())];
                let n = 1 + r.below(90);
                let mut p = match r.below(5) {
                    0 => r.tokens(16 + n),
                    1 => old.clone(),
                    _ => {
                        let cut = if r.below(2) == 0 { old.len() } else { 16 + r.below(old.len() - 15) };
                        [&old[..cut], &r.tokens(n)].concat()
                    }
                };
                p.truncate(most);
                p
            };
            let op = r.below(16);
            let mut finished: Vec<(usize, LaneEnd)> = Vec::new();
            let name = match op {
                0..=3 if running.iter().any(Option::is_none) => {
                    let prompt = new_prompt(r, &texts);
                    let (give_up, fail, end) = (r.below(12), r.below(12), r.below(8));
                    let sample = (r.below(3) == 0).then_some((&cfg, step as u64));
                    let mut pauses = 0;
                    let mut ends = Vec::new();
                    let a = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &LaneRequest { sample, ..request(&prompt, 1000) }, &mut |eng| {
                        pauses += 1;
                        let e = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |lane, tok| {
                            running[lane].as_mut().unwrap().1.push(tok);
                            true
                        })?;
                        ends.extend(e);
                        if pauses == end {
                            if let Some(lane) = running.iter().position(Option::is_some).filter(|&l| ends.iter().all(|e| e.0 != l)) {
                                eng.lane_end(&s.gpu, lane)?;
                                ends.push((lane, LaneEnd::Stopped));
                            }
                        }
                        anyhow::ensure!(pauses != fail, "the caller failed");
                        Ok(pauses != give_up)
                    });
                    finished = ends;
                    match a {
                        Err(e) => {
                            assert!(pauses > 0 && (pauses == fail || pauses == give_up), "seed {seed} step {step}: {e}");
                            "given up"
                        }
                        Ok(a) => match a.outcome {
                            Admission::Lane(lane) => {
                                let state = eng.conversation_state(&s.gpu, Some(lane), prompt.len())?;
                                known.entry(prompt.clone()).or_default().push(state);
                                running[lane] = Some((prompt, a.first.into_iter().collect()));
                                "admitted"
                            }
                            Admission::Alone(Why::Memory) => "no bank",
                            other => panic!("{other:?}"),
                        },
                    }
                }
                4..=8 => {
                    let quit = (r.below(4) == 0).then(|| (r.below(4), r.below(5)));
                    let mut seen = [0; 4];
                    finished = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |lane, tok| {
                        running[lane].as_mut().unwrap().1.push(tok);
                        seen[lane] += 1;
                        quit.is_none_or(|(l, n)| l != lane || seen[lane] <= n)
                    })?;
                    "round"
                }
                9 | 10 => {
                    let prompt = new_prompt(r, &texts);
                    let hit = eng.restore_prefix_or_reset(&s.gpu, &prompt, false)?;
                    let (mut text, n) = (prompt.clone(), 1 + r.below(30));
                    let sample = (r.below(3) == 0).then_some((&cfg, step as u64));
                    let draft = 7 * r.below(2);
                    eng.generate_stream_spec(&s.gpu, Some(&s.toy.sc), &prompt[hit..], n, draft, sample, None, &[], &mut |t| {
                        text.push(t);
                        true
                    })?;
                    text.pop();
                    let state = eng.conversation_state(&s.gpu, None, text.len())?;
                    known.entry(text.clone()).or_default().push(state);
                    if eng.can_park() && r.below(2) == 0 {
                        if let Some(lease) = eng.park_turn_end() {
                            parked.push((lease, text.clone()));
                        }
                    }
                    texts.push(text);
                    "alone"
                }
                11 => {
                    let prompt = new_prompt(r, &texts);
                    let ends: Vec<Vec<u32>> = (0..3).map(|i| r.tokens(8 + i)).collect();
                    let ends: Vec<&[u32]> = ends.iter().map(|e| &e[..]).collect();
                    for _ in 0..1 + r.below(2) {
                        match r.below(3) {
                            0 => drop(eng.eval_logits(&s.gpu, &prompt)?),
                            1 => drop(eng.prime_prefix(&s.gpu, &prompt)?),
                            _ => drop(eng.eval_logits_batch(&s.gpu, &prompt, &ends)?),
                        }
                    }
                    "decisions"
                }
                12 => {
                    if let Some(lane) = (0..4).filter(|&l| running[l].is_some()).last() {
                        eng.lane_end(&s.gpu, lane)?;
                        finished.push((lane, LaneEnd::Stopped));
                    }
                    "ended"
                }
                13 => match r.below(6) {
                    0 => {
                        eng.lanes_abort();
                        running.iter_mut().for_each(|l| *l = None);
                        "aborted"
                    }
                    1 | 2 => {
                        let used = s.gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
                        eng.set_bank_cap_bytes(Some([roomy, used, used - (1 << 20)][r.below(3)]));
                        "cap"
                    }
                    _ => {
                        parked.drain(..parked.len().min(1));
                        "unparked"
                    }
                },
                _ => {
                    let text = texts[r.below(texts.len())].clone();
                    check(&mut eng, &mut fresh, &known, &text, &mut tally, &mut lowest, &format!("seed {seed} step {step}"))?;
                    "checked"
                }
            };
            *did.entry(name).or_default() += 1;
            for (lane, _) in finished {
                let (prompt, reply) = running[lane].take().unwrap();
                let text = [&prompt[..], &reply[..reply.len() - 1]].concat();
                let tag = format!("seed {seed} step {step} lane {lane} ({name})");
                let hit = check(&mut eng, &mut fresh, &known, &text, &mut tally, &mut lowest, &tag)?;
                // One that ended while a newcomer prefilled may have had the only bank left for it.
                let own = matches!(name, "round" | "ended");
                assert!(!own || hit > 0 && hit + prefix_cache::DEGRADE_AUX_MIN_GAIN > prompt.len(), "{tag}: {hit} of {}", prompt.len());
                texts.push(text);
            }
            for (_, text) in &parked {
                let hit = eng.reusable_prefix_len(&[&text[..], &[7]].concat());
                // A little less with the drafter's window is better than all of it without.
                assert!(hit + prefix_cache::DEGRADE_AUX_MIN_GAIN > text.len(), "seed {seed} step {step} ({name}): a parked reply is gone, {hit} of {}", text.len());
            }
            assert_eq!(eng.running_lanes(), running.iter().flatten().count());
        }
        whole += tally[0];
        mixed += tally[1];
        unknown += tally[2];
    }
    eprintln!("{did:?}; resumed states: {whole} known to the bit, {mixed} with rows of several runs, {unknown} new; lowest cosines to a fresh engine {lowest:.4?}");
    Ok(())
}

/// Wide packed passes (`20`, `24` = 3×8, `28`, `32` = 4×8 rows) match single-conversation passes bit-for-bit on logits
/// and final state.
#[test]
fn wide_packed_lanes_24_and_32_match_single_bit_for_bit() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(1024, false, 4, 4)?;
    let r = &mut Rng(2026);
    for (cfg_idx, widths_per_lane) in [
        vec![8usize, 8, 4],     // 20 rows
        vec![8, 8, 8],          // 24 rows (3-lane 8+8+8)
        vec![8, 8, 8, 4],       // 28 rows
        vec![8, 8, 8, 8],       // 32 rows (4-lane 8+8+8+8)
    ]
    .into_iter()
    .enumerate()
    {
        let n = widths_per_lane.len();
        let scripts: Vec<Script> = widths_per_lane
            .iter()
            .map(|&w| {
                let len = 24 + r.below(96);
                Script::random(r, len, 4, &[w])
            })
            .collect();
        let refs: Vec<&Script> = scripts.iter().collect();
        let together = run_lanes(&s, &mut eng, &refs, |_| (0..n).collect())?;
        for (i, (script, (logits, state))) in scripts.iter().zip(&together).enumerate() {
            let (want, want_state) = run_single(&s, &mut eng, script)?;
            for (pass, (got, want)) in logits.iter().zip(&want).enumerate() {
                let worst = got.chunks(VOCAB).zip(want.chunks(VOCAB)).map(|(a, b)| cosine(a, b)).fold(1.0, f64::min);
                assert!(
                    got == want,
                    "wide cfg {cfg_idx} ({widths_per_lane:?}), lane {i}, pass {pass}: logits differ, worst cosine {worst}"
                );
            }
            let bad = differing(state, &want_state);
            assert!(
                bad.is_empty(),
                "wide cfg {cfg_idx} ({widths_per_lane:?}), lane {i}: state differs in {bad:?}"
            );
        }
    }
    Ok(())
}

/// Single-stream `M=16` branched trees (16-node trees with nodes 8..15 on accepted paths, 24-word `i_frame`, 16-bit
/// ancestor masks) match sequential linear `M=1` decoding on every node along the path and leave matching state after
/// `commit_tree_path`.
#[test]
fn single_stream_m16_tree_verify_and_commit_matches_linear() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut eng = s.engine(1024, true, 1, 1)?;
    assert_eq!(eng.batch_m, 16, "M5 with DFlash-2 should enable M=16 single-stream verify");
    let r = &mut Rng(4242);
    let prompt = r.tokens(48);

    // Build a 16-node branched tree whose deepest path visits node indices >= 8 (e.g. 0 -> 2 -> 6 -> 10 -> 14 -> 15).
    let mut tree = Df2DraftTree::default();
    tree.clear_with_root(r.tokens(1)[0]);
    let parents: [u8; 15] = [0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 6, 8, 9, 10, 14];
    for &p in &parents {
        tree.push(r.tokens(1)[0], p, 0.5, 0.5);
    }
    assert_eq!(tree.tokens.len(), 16);
    assert!(!tree.is_linear);
    let win_slots: [u8; 6] = [0, 2, 6, 10, 14, 15];
    let win_toks: Vec<u32> = win_slots.iter().map(|&i| tree.tokens[i as usize]).collect();
    let follow_tok = r.tokens(1)[0];

    // 1. Verify the 16-node tree in one M=16 pass, commit the path visiting slots 10, 14, 15, then step `follow_tok`.
    eng.reset_state(&s.gpu)?;
    eng.prefill_fast(&s.gpu, &prompt, false)?;
    let pos0 = prompt.len() as u32;
    let mut tree_logits = Vec::new();
    let (tree_preds, _) = eng.step_verify_tree(&s.gpu, &tree, pos0, Some(&mut tree_logits))?;
    assert_eq!(tree_preds.len(), 16);
    eng.commit_tree_path(&s.gpu, &win_toks, &win_slots, pos0)?;
    let (tree_follow_pred, tree_follow_logits, _) = eng.step_logits(&s.gpu, follow_tok, pos0 + win_toks.len() as u32)?;

    // 2. Reference: replay the exact winning path via M=1 steps and compare every path node + follow-up logits.
    eng.reset_state(&s.gpu)?;
    eng.prefill_fast(&s.gpu, &prompt, false)?;
    let mut ref_logits_on_path = Vec::new();
    for (step_i, &tok) in win_toks.iter().enumerate() {
        let (_, lg, _) = eng.step_logits(&s.gpu, tok, pos0 + step_i as u32)?;
        ref_logits_on_path.push(lg);
    }
    let (ref_follow_pred, ref_follow_logits, _) = eng.step_logits(&s.gpu, follow_tok, pos0 + win_toks.len() as u32)?;

    for (k, &slot) in win_slots.iter().enumerate() {
        let got = &tree_logits[slot as usize * VOCAB..(slot as usize + 1) * VOCAB];
        let want = &ref_logits_on_path[k];
        let cos = cosine(got, want);
        assert!(cos > 0.9995, "M=16 tree node {slot} (depth {k}) cosine {cos:.6} < 0.9995");
    }
    let follow_cos = cosine(&tree_follow_logits, &ref_follow_logits);
    assert!(
        follow_cos > 0.9995 && tree_follow_pred == ref_follow_pred,
        "post-commit follow-up mismatch: pred {tree_follow_pred} vs {ref_follow_pred}, cos={follow_cos:.6}"
    );
    Ok(())
}

/// `lanes_admit_batch` admits multiple simultaneous cold prompts with identical token-0 outputs,
/// conversation states, and multi-round replies as sequential `lane_admit`, and handles
/// `max_new == 1`, `on_first == false`, `AllLanesTaken`, and mid-batch cancel/errors cleanly.
#[test]
fn lanes_admit_batch_matches_single_admit_and_handles_edge_cases() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let r = &mut Rng(707);
    let prompts = [r.tokens(96), r.tokens(104), r.tokens(112)];
    let cfg = SampleCfg { temp: 0.7, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };

    // 1. Greedy + sampled parity against sequential `lane_admit`.
    for sampled in [false, true] {
        let mut eng_single = s.engine(1024, true, 4, 3)?;
        let mut eng_batch = s.engine(1024, true, 4, 3)?;
        let reqs: Vec<LaneRequest<'_>> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| LaneRequest {
                sample: sampled.then_some((&cfg, 100 + i as u64)),
                ..request(p, 24)
            })
            .collect();

        let mut single_first = Vec::new();
        let mut single_lanes = Vec::new();
        for req in &reqs {
            let a = eng_single.lane_admit(&s.gpu, Some(&s.toy.sc), req, &mut |_| Ok(true))?;
            let Admission::Lane(l) = a.outcome else { panic!("expected lane") };
            single_first.push((a.first, a.cached_tokens));
            single_lanes.push(l);
        }

        let mut cb_seen = Vec::new();
        let batch_out = eng_batch.lanes_admit_batch(
            &s.gpu,
            Some(&s.toy.sc),
            &reqs,
            &[None, None, None],
            &mut |idx, _, tok, cached| {
                cb_seen.push((idx, tok, cached));
                true
            },
        );
        assert_eq!(batch_out.len(), 3);
        let mut batch_first = Vec::new();
        let mut batch_lanes = Vec::new();
        for res in batch_out {
            let a = res?;
            let Admission::Lane(l) = a.outcome else { panic!("expected lane") };
            batch_first.push((a.first, a.cached_tokens));
            batch_lanes.push(l);
        }
        assert_eq!(batch_first, single_first, "sampled={sampled}: first token / cached mismatch");
        assert_eq!(cb_seen.len(), 3);
        for (i, (&sl, &bl)) in single_lanes.iter().zip(&batch_lanes).enumerate() {
            let st_s = eng_single.conversation_state(&s.gpu, Some(sl), prompts[i].len())?;
            let st_b = eng_batch.conversation_state(&s.gpu, Some(bl), prompts[i].len())?;
            assert_same(&st_b, &st_s, "batch vs single admitted lane state");
        }

        let mut out_s = vec![Vec::new(); 3];
        let mut out_b = vec![Vec::new(); 3];
        for i in 0..3 {
            out_s[single_lanes[i]].push(single_first[i].0.unwrap());
            out_b[batch_lanes[i]].push(batch_first[i].0.unwrap());
        }
        s.rounds(&mut eng_single, 40, &mut out_s)?;
        s.rounds(&mut eng_batch, 40, &mut out_b)?;
        for i in 0..3 {
            assert_eq!(out_b[batch_lanes[i]], out_s[single_lanes[i]], "sampled={sampled}: reply mismatch on lane {i}");
        }
    }

    // 2. Edge cases: `max_new == 1`, `on_first == false`, mid-batch cancel, empty prompt error, `AllLanesTaken`.
    let mut eng = s.engine(1024, true, 4, 2)?;
    let p_a = r.tokens(64);
    let p_b = r.tokens(72);
    let p_c = r.tokens(80);
    let p_d = r.tokens(84);
    let p_e = r.tokens(88);
    let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let reqs = [
        request(&p_a, 16), // lane 0
        request(&p_b, 1),  // Admission::Done (max_new == 1)
        request(&p_c, 16), // Admission::Done via on_first == false
        request(&p_d, 16), // cancelled mid-batch -> Err
        request(&[], 16),  // empty prompt -> Err
        request(&p_e, 16), // lane 1 (earlier lane 0 stays intact!)
        request(&p_a, 16), // AllLanesTaken (only 2 lanes)
    ];
    let cancels = [None, None, None, Some(cancelled), None, None, None];
    let outcomes = eng.lanes_admit_batch(&s.gpu, Some(&s.toy.sc), &reqs, &cancels, &mut |idx, _, _, _| idx != 2);
    assert_eq!(outcomes.len(), 7);
    let l0 = match outcomes[0].as_ref().unwrap().outcome {
        Admission::Lane(l) => l,
        other => panic!("expected Lane for idx 0, got {other:?}"),
    };
    assert_eq!(outcomes[1].as_ref().unwrap().outcome, Admission::Done);
    assert_eq!(outcomes[2].as_ref().unwrap().outcome, Admission::Done);
    assert!(outcomes[3].is_err(), "cancelled item should error");
    assert!(outcomes[4].is_err(), "empty prompt should error");
    let l1 = match outcomes[5].as_ref().unwrap().outcome {
        Admission::Lane(l) => l,
        other => panic!("expected Lane for idx 5, got {other:?}"),
    };
    assert_ne!(l0, l1);
    assert_eq!(outcomes[6].as_ref().unwrap().outcome, Admission::Alone(Why::AllLanesTaken));
    assert_eq!(eng.running_lanes(), 2);

    let mut out = vec![Vec::new(); 2];
    out[l0].push(outcomes[0].as_ref().unwrap().first.unwrap());
    out[l1].push(outcomes[5].as_ref().unwrap().first.unwrap());
    while eng.running_lanes() > 0 {
        s.rounds(&mut eng, 40, &mut out)?;
    }
    assert_eq!((out[l0].len(), out[l1].len()), (16, 16));
    Ok(())
}

/// 1-pass segmented cold-lane prefill admission: 2 and 3 prompts of varying (including non-4-aligned!) lengths
/// (64, 103, 128), identical prompts `[p, p]`, and mixed lengths with mid-batch cancellation produce identical
/// first-token logits, exact conversation states, and multi-round replies vs sequential `lane_admit` and fresh
/// single-stream `generate_stream_spec`, while executing in ONE segmented prefill pass.
#[test]
fn segmented_cold_lane_admit_matches_single_and_handles_identicals_and_cancel() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let r = &mut Rng(20261227);
    let p48 = r.tokens(48);
    let p63 = r.tokens(63);   // non-4-aligned (63 % 4 == 3), dense (<= 66)
    let p64 = r.tokens(64);
    let p72 = r.tokens(72);   // sparse (> 66)
    let p103 = r.tokens(103); // non-4-aligned (103 % 4 == 3) -> exercises raw indexer tail copy!
    let p128 = r.tokens(128);
    let p77 = r.tokens(77);   // non-4-aligned (77 % 4 == 1)
    let cfg = SampleCfg { temp: 0.65, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };

    // 1. Dense-only (48, 63), sparse-only (72, 103, 128), and cross-threshold (64, 103, 128) cold batches,
    //    with and without DFlash-2, greedy & sampled.
    //    Same-regime batches (all <= 66 or all > 66 on the toy's top_k=64) must match BIT-FOR-BIT;
    //    cross-threshold (64 vs 103 on toy) switches dense->sparse QSA (same keys, different reduction order -> >0.999999 cos).
    let cases: &[(&str, &[&[u32]], bool)] = &[
        ("dense_2", &[p48.as_slice(), p63.as_slice()], true),
        ("sparse_3", &[p72.as_slice(), p103.as_slice(), p128.as_slice()], true),
        ("cross_3", &[p64.as_slice(), p103.as_slice(), p128.as_slice()], false),
    ];
    for &(drafter, sampled) in &[(false, false), (true, false), (true, true)] {
        for &(label, prompts, bit_exact) in cases {
            let n = prompts.len();
            let mut eng_single = s.engine(1024, drafter, 4, 4)?;
            let mut eng_batch = s.engine(1024, drafter, 4, 4)?;
            let reqs: Vec<LaneRequest<'_>> = prompts
                .iter()
                .enumerate()
                .map(|(i, p)| LaneRequest {
                    sample: sampled.then_some((&cfg, 500 + i as u64)),
                    ..request(p, 24)
                })
                .collect();

            let mut single_first = Vec::new();
            let mut single_lanes = Vec::new();
            for req in &reqs {
                let a = eng_single.lane_admit(&s.gpu, Some(&s.toy.sc), req, &mut |_| Ok(true))?;
                let Admission::Lane(l) = a.outcome else { panic!("expected lane") };
                single_first.push(a.first.unwrap());
                single_lanes.push(l);
            }

            let cancels = vec![None; n];
            let batch_out = eng_batch.lanes_admit_batch(&s.gpu, Some(&s.toy.sc), &reqs, &cancels, &mut |_, _, _, _| true);
            assert_eq!(batch_out.len(), n);
            let totals = eng_batch.lane_totals();
            assert_eq!(totals.seg_admit_passes, 1, "{label}: expected 1 segmented cold-lane prefill pass (drafter={drafter}, sampled={sampled})");
            assert_eq!(totals.seg_admit_lanes, n);

            let mut batch_first = Vec::new();
            let mut batch_lanes = Vec::new();
            for res in batch_out {
                let a = res?;
                assert_eq!(a.cached_tokens, 0);
                let Admission::Lane(l) = a.outcome else { panic!("expected lane") };
                batch_first.push(a.first.unwrap());
                batch_lanes.push(l);
            }
            assert_eq!(batch_first, single_first, "{label} drafter={drafter}, sampled={sampled}: token-0 mismatch");

            // Compare exact conversation state (recurrent, conv, ple conv, kv, index pool, index ring, drafter rings).
            for i in 0..n {
                let st_s = eng_single.conversation_state(&s.gpu, Some(single_lanes[i]), prompts[i].len())?;
                let st_b = eng_batch.conversation_state(&s.gpu, Some(batch_lanes[i]), prompts[i].len())?;
                if bit_exact {
                    assert_same(&st_b, &st_s, &format!("{label} drafter={drafter} sampled={sampled} lane={i}"));
                } else {
                    for (a, b) in st_b.iter().zip(&st_s) {
                        let cos = state_cosine(a.0, &a.1, &b.1, model::qwen4_gpu::Qwen4KvFmt::F16);
                        assert!(cos > 0.99999, "{label} drafter={drafter} sampled={sampled} lane={i} part {}: cos={cos:.8}", a.0);
                    }
                }
            }

            // Compare multi-round generated replies.
            let mut out_s = vec![Vec::new(); 4];
            let mut out_b = vec![Vec::new(); 4];
            for i in 0..n {
                out_s[single_lanes[i]].push(single_first[i]);
                out_b[batch_lanes[i]].push(batch_first[i]);
            }
            while eng_single.running_lanes() > 0 {
                s.rounds(&mut eng_single, 40, &mut out_s)?;
            }
            while eng_batch.running_lanes() > 0 {
                s.rounds(&mut eng_batch, 40, &mut out_b)?;
            }
            for i in 0..n {
                if bit_exact || !sampled {
                    assert_eq!(
                        out_b[batch_lanes[i]], out_s[single_lanes[i]],
                        "{label} drafter={drafter}, sampled={sampled}, lane={i}: reply mismatch"
                    );
                } else {
                    assert_eq!(out_b[batch_lanes[i]].len(), 24);
                    assert_eq!(out_b[batch_lanes[i]][0], out_s[single_lanes[i]][0]);
                }
            }

            // Also verify saved PromptEnd anchors match on follow-up restore!
            for (i, p) in prompts.iter().enumerate() {
                let probe = [&p[..], &[42u32]].concat();
                let hit = eng_batch.restore_prefix_or_reset(&s.gpu, &probe, false)?;
                assert_eq!(hit, p.len(), "{label}: PromptEnd anchor for prompt {i} missing after segmented admit");
            }
        }
    }

    // 2. Identical cold prompts `[p, p]` run in 1 segmented pass, get distinct banks/lanes, and match fresh single-stream!
    {
        let mut eng = s.engine(1024, true, 4, 3)?;
        let reqs = [request(&p103, 20), request(&p103, 20)];
        let outs = eng.lanes_admit_batch(&s.gpu, Some(&s.toy.sc), &reqs, &[None, None], &mut |_, _, _, _| true);
        assert_eq!(eng.lane_totals().seg_admit_passes, 1);
        assert_eq!(eng.lane_totals().seg_admit_lanes, 2);
        let a0 = outs[0].as_ref().unwrap();
        let a1 = outs[1].as_ref().unwrap();
        let (Admission::Lane(l0), Admission::Lane(l1)) = (a0.outcome, a1.outcome) else { panic!("expected 2 lanes") };
        assert_ne!(l0, l1);
        assert_eq!(a0.first, a1.first, "identical cold prompts must emit identical first token");

        let mut fresh = s.engine(1024, true, 2, 0)?;
        let mut want = Vec::new();
        fresh.generate_stream_spec(&s.gpu, Some(&s.toy.sc), &p103, 20, 7, None, None, &[], &mut |t| {
            want.push(t);
            true
        })?;
        assert_eq!(a0.first.unwrap(), want[0]);

        let st0 = eng.conversation_state(&s.gpu, Some(l0), p103.len())?;
        let st1 = eng.conversation_state(&s.gpu, Some(l1), p103.len())?;
        assert_same(&st0, &st1, "identical prompts state equality");

        let mut out = vec![Vec::new(); 3];
        out[l0].push(a0.first.unwrap());
        out[l1].push(a1.first.unwrap());
        while eng.running_lanes() > 0 {
            s.rounds(&mut eng, 40, &mut out)?;
        }
        assert_eq!(out[l0], out[l1], "identical prompts must produce identical replies");
        assert_eq!(out[l0].len(), 20);
    }

    // 3. Mixed lengths with pre-cancelled item in the middle `[p64, cancelled(p77), p103]`:
    //    `p64` and `p103` still batch in 1 segmented pass while the cancelled item returns Err!
    {
        let mut eng = s.engine(1024, true, 4, 3)?;
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let reqs = [request(&p64, 16), request(&p77, 16), request(&p103, 16)];
        let cancels = [None, Some(cancelled), None];
        let outs = eng.lanes_admit_batch(&s.gpu, Some(&s.toy.sc), &reqs, &cancels, &mut |_, _, _, _| true);
        assert_eq!(eng.lane_totals().seg_admit_passes, 1);
        assert_eq!(eng.lane_totals().seg_admit_lanes, 2);
        let l0 = match outs[0].as_ref().unwrap().outcome {
            Admission::Lane(l) => l,
            other => panic!("expected Lane for idx 0, got {other:?}"),
        };
        assert!(outs[1].is_err(), "cancelled middle item must return Err");
        let l2 = match outs[2].as_ref().unwrap().outcome {
            Admission::Lane(l) => l,
            other => panic!("expected Lane for idx 2, got {other:?}"),
        };
        assert_ne!(l0, l2);
        assert_eq!(eng.running_lanes(), 2);

        let mut out = vec![Vec::new(); 3];
        out[l0].push(outs[0].as_ref().unwrap().first.unwrap());
        out[l2].push(outs[2].as_ref().unwrap().first.unwrap());
        while eng.running_lanes() > 0 {
            s.rounds(&mut eng, 40, &mut out)?;
        }
        assert_eq!((out[l0].len(), out[l2].len()), (16, 16));
    }

    // 4. Active running lane (lane 0 busy & decoded several rounds) + arriving 2-prompt cold batch
    //    (`free_lanes = [1, 2]`), followed by read-only `eval_logits_batch` (verifies zero `fr[7]` bit-31
    //    `seg_write` leakage into read-only segmented evaluation, order invariance = 0.0, and prefix immutability).
    {
        let mut eng_ref = s.engine(1024, true, 4, 3)?;
        let a0_ref = eng_ref.lane_admit(&s.gpu, Some(&s.toy.sc), &request(&p103, 24), &mut |_| Ok(true))?;
        let Admission::Lane(l0_ref) = a0_ref.outcome else { panic!("expected lane 0 ref") };
        let mut out_ref = vec![Vec::new(); 3];
        out_ref[l0_ref].push(a0_ref.first.unwrap());
        while eng_ref.running_lanes() > 0 {
            s.rounds(&mut eng_ref, 40, &mut out_ref)?;
        }

        let mut eng = s.engine(1024, true, 4, 3)?;
        let a0 = eng.lane_admit(&s.gpu, Some(&s.toy.sc), &request(&p103, 24), &mut |_| Ok(true))?;
        let Admission::Lane(l0) = a0.outcome else { panic!("expected lane 0") };
        assert_eq!(l0, 0);
        let mut out = vec![Vec::new(); 3];
        out[l0].push(a0.first.unwrap());
        // Advance lane 0 for 2 rounds so it has live recurrent/KV state and pending commits.
        for _ in 0..2 {
            s.rounds(&mut eng, 1, &mut out)?;
        }
        assert!(out[l0].len() > 1 && eng.running_lanes() == 1);

        // Now admit a 2-prompt cold batch while lane 0 is active -> must land in lanes 1 & 2 in 1 segmented pass!
        let reqs = [request(&p63, 18), request(&p72, 18)];
        let outs = eng.lanes_admit_batch(&s.gpu, Some(&s.toy.sc), &reqs, &[None, None], &mut |_, _, _, _| true);
        assert_eq!(eng.lane_totals().seg_admit_passes, 1);
        assert_eq!(eng.lane_totals().seg_admit_lanes, 2);
        let l1 = match outs[0].as_ref().unwrap().outcome { Admission::Lane(l) => l, o => panic!("{o:?}") };
        let l2 = match outs[1].as_ref().unwrap().outcome { Admission::Lane(l) => l, o => panic!("{o:?}") };
        assert_eq!((l1, l2), (1, 2), "cold batch while lane 0 busy must use free_lanes [1, 2]");
        out[l1].push(outs[0].as_ref().unwrap().first.unwrap());
        out[l2].push(outs[1].as_ref().unwrap().first.unwrap());

        while eng.running_lanes() > 0 {
            s.rounds(&mut eng, 40, &mut out)?;
        }
        assert_eq!(out[l0], out_ref[l0_ref], "active lane 0 corrupted by arriving segmented cold batch");
        assert_eq!((out[l1].len(), out[l2].len()), (18, 18));

        // Immediately run read-only `eval_logits_batch` after `lanes_admit_batch` (`seg_write` bit 31 was set in `i_pf_frame[7]`):
        // verify sequential parity, exact order invariance (0.0), and prefix immutability in both dense & sparse regimes!
        for &(label, prefix, s1, s2) in &[
            ("dense", p48.as_slice(), &p77[..15], &p64[..11]),
            ("sparse", p72.as_slice(), &p77[..19], &p64[..11]),
        ] {
            let (bat_fwd, _) = eng.eval_logits_batch(&s.gpu, prefix, &[s1, s2])?;
            let (bat_rev, _) = eng.eval_logits_batch(&s.gpu, prefix, &[s2, s1])?;
            let max_order_diff = bat_fwd[0]
                .iter()
                .zip(&bat_rev[1])
                .chain(bat_fwd[1].iter().zip(&bat_rev[0]))
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert_eq!(
                max_order_diff, 0.0,
                "eval_logits_batch ({label}) order invariance broken after seg_write (max_diff={max_order_diff})"
            );
            let (seq1, _) = eng.eval_logits(&s.gpu, &[prefix, s1].concat())?;
            let (seq2, _) = eng.eval_logits(&s.gpu, &[prefix, s2].concat())?;
            for (i, (got, want)) in [(0, (&bat_fwd[0], &seq1)), (1, (&bat_fwd[1], &seq2))] {
                let md = got.iter().zip(want.iter()).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(
                    md < 1e-3,
                    "eval_logits_batch ({label}) vs sequential parity broken on suffix {i} after seg_write (max_diff={md})"
                );
            }
        }
    }
    Ok(())
}

/// End-to-end test on a `vocab = 4096` Q8_0 LM-head toy model (which activates the true `5+3` split
/// LM head + `cmd_out_ranked_m1`):
/// 1. Sampled `prefill_fast` tail (`prompt.len() >= 16`, `top_k = 20`) via `lane_admit` matches full
///    `eval_logits` + `sample` AND does not cache sparse logits on prompt-cache exact-hit repeats.
/// 2. Sampled segmented cold-lane admit (`lanes_admit_batch`, `top_k = 20`) matches single `lane_admit`
///    and full `eval_logits` + `sample`, and exact-hit repeats also match full logits.
/// 3. `eval_logits` / `eval_logits_batch` remain 100% full finite logits after `cmd_out_ranked_m1`.
#[test]
fn ranked_prefill_tail_m1_and_seg_admit_match_full_logits() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let tmp = tempfile::tempdir()?;
    let trunk_path = tmp.path().join("trunk_4096.gguf");
    let qsc_path = tmp.path().join("trunk_4096.qsc");
    write_trunk_vocab(&trunk_path, 4096)?;
    let target = Gguf::open(&trunk_path)?;
    sidecar::build(&target, &qsc_path, 16384)?;
    let sc = Sidecar::open(&qsc_path)?;
    let cfg = Qwen4Config::from_gguf(&target)?;

    let mut eng = Qwen4Gpu::new_with_lanes(&target, &cfg, &sc, &s.gpu, 512, 8, None, false, None, 4, 3)?;
    let mut r = Rng(0x4096_5353_CAFE_1234);
    let p1: Vec<u32> = (0..64).map(|_| 3 + r.below(4093) as u32).collect();
    let p2: Vec<u32> = (0..72).map(|_| 3 + r.below(4093) as u32).collect();
    let scfg = SampleCfg { temp: 0.8, top_k: 20, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
    let seed1 = 0x1111_2222_3333_4444u64;
    let seed2 = 0x5555_6666_7777_8888u64;

    // Ground truth from full `eval_logits` (`cmd_out_logits_m1`, static most=0).
    let (lg1_ref, _) = eng.eval_logits(&s.gpu, &p1)?;
    let (lg2_ref, _) = eng.eval_logits(&s.gpu, &p2)?;
    assert_eq!(lg1_ref.len(), 4096);
    assert!(lg1_ref.iter().all(|v| v.is_finite()), "eval_logits must return all finite logits");
    let want_tok1 = model::sample::sample(&lg1_ref, &scfg, &mut model::sample::Rng::new(seed1));
    let want_tok2 = model::sample::sample(&lg2_ref, &scfg, &mut model::sample::Rng::new(seed2));

    // 1. Sampled single-lane `prefill_fast` tail (`cmd_out_ranked_m1`).
    {
        let mut eng_single = Qwen4Gpu::new_with_lanes(&target, &cfg, &sc, &s.gpu, 512, 8, None, false, None, 4, 3)?;
        let req1 = LaneRequest { prompt: &p1, max_new: 1, n_draft: 0, sample: Some((&scfg, seed1)), prediction: None, shadow_views: &[] };
        let a1 = eng_single.lane_admit(&s.gpu, Some(&sc), &req1, &mut |_| Ok(true))?;
        assert_eq!(a1.first, Some(want_tok1), "sampled prefill_fast ranked tail token-0 mismatch");
        assert_eq!(a1.outcome, Admission::Done);

        // Repeat exact prompt with DIFFERENT wider `top_k = 0` (must NOT have cached sparse logits!).
        let scfg_wide = SampleCfg { temp: 0.8, top_k: 0, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
        let want_wide = model::sample::sample(&lg1_ref, &scfg_wide, &mut model::sample::Rng::new(seed1 ^ 0xFF));
        let req1_rep = LaneRequest { prompt: &p1, max_new: 1, n_draft: 0, sample: Some((&scfg_wide, seed1 ^ 0xFF)), prediction: None, shadow_views: &[] };
        let a1_rep = eng_single.lane_admit(&s.gpu, Some(&sc), &req1_rep, &mut |_| Ok(true))?;
        assert_eq!(a1_rep.cached_tokens, p1.len(), "exact repeat should hit PromptEnd anchor");
        assert_eq!(a1_rep.first, Some(want_wide), "exact repeat after ranked prefill tail must materialize full logits");

        // `eval_logits` right after `cmd_out_ranked_m1` on the same single-stream prompt must be bit-identical to `lg1_ref`!
        let (lg1_single_after, _) = eng_single.eval_logits(&s.gpu, &p1)?;
        assert_eq!(lg1_single_after, lg1_ref, "eval_logits after single ranked prefill tail must match lg1_ref bit-for-bit");
    }

    // 2. Sampled segmented cold-lane admit (`lanes_admit_batch` -> `cmd_out_ranked_m1`).
    {
        let mut eng_seg = Qwen4Gpu::new_with_lanes(&target, &cfg, &sc, &s.gpu, 512, 8, None, false, None, 4, 3)?;
        let reqs = [
            LaneRequest { prompt: &p1, max_new: 4, n_draft: 0, sample: Some((&scfg, seed1)), prediction: None, shadow_views: &[] },
            LaneRequest { prompt: &p2, max_new: 4, n_draft: 0, sample: Some((&scfg, seed2)), prediction: None, shadow_views: &[] },
        ];
        let outs = eng_seg.lanes_admit_batch(&s.gpu, Some(&sc), &reqs, &[None, None], &mut |_, _, _, _| true);
        assert_eq!(eng_seg.lane_totals().seg_admit_passes, 1);
        assert_eq!(eng_seg.lane_totals().seg_admit_lanes, 2);
        let a1 = outs[0].as_ref().unwrap();
        let a2 = outs[1].as_ref().unwrap();
        assert_eq!(a1.first, Some(want_tok1), "sampled seg_admit lane 0 token-0 mismatch");
        assert_eq!(a2.first, Some(want_tok2), "sampled seg_admit lane 1 token-0 mismatch");
        // Drain the two admitted lanes.
        let mut out = vec![Vec::new(); 3];
        while eng_seg.running_lanes() > 0 {
            s.rounds(&mut eng_seg, 20, &mut out)?;
        }

        // Exact repeat of `p1` with `top_k = 0` must materialize full logits (proving `cap_logits = None`).
        let scfg_wide = SampleCfg { temp: 0.8, top_k: 0, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
        let want_wide = model::sample::sample(&lg1_ref, &scfg_wide, &mut model::sample::Rng::new(seed1 ^ 0xAA));
        let req1_rep = LaneRequest { prompt: &p1, max_new: 1, n_draft: 0, sample: Some((&scfg_wide, seed1 ^ 0xAA)), prediction: None, shadow_views: &[] };
        let a1_rep = eng_seg.lane_admit(&s.gpu, Some(&sc), &req1_rep, &mut |_| Ok(true))?;
        assert_eq!(a1_rep.cached_tokens, p1.len());
        assert_eq!(a1_rep.first, Some(want_wide), "exact repeat after seg_admit ranked tail must materialize full logits");

        // 3. `eval_logits` / `eval_logits_batch` right after segmented ranked tail remain 100% full exact logits!
        //    - Cached `p1` was prefilled in a 136-tok segmented batch vs 64-tok single prefill (small BF16 tiling delta).
        //    - Fresh uncached prompt `p3` must match `eng.eval_logits` bit-for-bit (`max_diff == 0.0`)!
        let (lg1_after, _) = eng_seg.eval_logits(&s.gpu, &p1)?;
        assert!(lg1_after.iter().all(|v| v.is_finite()));
        let md = lg1_after.iter().zip(&lg1_ref).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(md < 5e-2, "eval_logits on seg-cached p1 drifted unexpectedly: max_diff={md}");
        let p3: Vec<u32> = (0..48).map(|_| 3 + r.below(4093) as u32).collect();
        let (lg3_ref, _) = eng.eval_logits(&s.gpu, &p3)?;
        let (lg3_after, _) = eng_seg.eval_logits(&s.gpu, &p3)?;
        assert_eq!(lg3_after, lg3_ref, "eval_logits on fresh prompt after seg_admit ranked tail must be bit-identical");
        let (bat, _) = eng_seg.eval_logits_batch(&s.gpu, &p1[..32], &[&p1[32..], &p2[32..]])?;
        assert!(bat[0].iter().all(|v| v.is_finite()) && bat[1].iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn tight_variable_widths_match_single_conversation() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut r = Rng(0x7164_5543_2109_8765);
    // Test canonical tight variable slot widths (`6+5+5=16`, `7+5+4=16`, `6+6+4=16`, `8+6+6=20`, `5+5+6=16`) across 3 lanes.
    let schedule: [[usize; 3]; 5] = [
        [6, 5, 5],
        [7, 5, 4],
        [6, 6, 4],
        [8, 6, 6],
        [5, 5, 6],
    ];
    // Mix short (18) and sparse (>64 = short_limit, exercising SPEC_0==7 / QSA_OP_IDX_TOPK / sparse SPEC_0==8)
    // prompts across 3 lanes with DFlash-2 enabled (`drafter = true`) so taps compaction & CommitLe16/Gt16 are covered.
    let prompt_lens = [18usize, 80, 96];
    let scripts: Vec<Script> = (0..3)
        .map(|lane_idx| {
            let rounds = schedule
                .iter()
                .map(|row| {
                    let w = row[lane_idx];
                    let n = 1 + r.below(w);
                    let tree = random_tree(&mut r, n);
                    let path = random_path(&mut r, &tree);
                    (tree, path, w)
                })
                .collect();
            Script { prompt: r.tokens(prompt_lens[lane_idx]), rounds }
        })
        .collect();
    let mut eng = s.engine(512, true, 4, 3)?;
    let refs: Vec<&Script> = scripts.iter().collect();
    let got_outs = run_lanes(&s, &mut eng, &refs, |_| vec![0, 1, 2])?;
    let safe_math = std::env::var("LUNATIC_MTL_MATH").ok().as_deref() == Some("safe");
    for (j, (sc, (got_lg, got_st))) in scripts.iter().zip(&got_outs).enumerate() {
        let (want_lg, want_st) = run_single(&s, &mut eng, sc)?;
        assert_eq!(got_lg.len(), want_lg.len(), "lane {j} round count");
        for (ri, (w, g)) in want_lg.iter().zip(got_lg).enumerate() {
            let cos = cosine(w, g);
            assert!(cos > 0.9999, "lane {j} round {ri} (w={}) logit mismatch: cos={cos}", schedule[ri][j]);
            if safe_math {
                assert_eq!(w, g, "lane {j} round {ri} (w={}) must be bit-exact under safe math", schedule[ri][j]);
            }
        }
        let target_diff: Vec<&str> = differing(&want_st, got_st)
            .into_iter()
            .filter(|&name| name != "drafter rings")
            .collect();
        if safe_math {
            assert!(target_diff.is_empty(), "lane {j} committed target state differed under safe math in {target_diff:?}");
        }
        // DFlash-2 multi-lane commit uses NAX FP16 matmul2d while single-lane commit uses FP32 GEMV,
        // so check high cosine similarity on `drafter rings` (proving `taps_row` & compaction match!).
        if let (Some((_, w_dr)), Some((_, g_dr))) = (
            want_st.iter().find(|(n, _)| *n == "drafter rings"),
            got_st.iter().find(|(n, _)| *n == "drafter rings"),
        ) {
            let wf: &[f32] = bytemuck::cast_slice(w_dr);
            let gf: &[f32] = bytemuck::cast_slice(g_dr);
            let cos = cosine(wf, gf);
            assert!(cos > 0.9999, "lane {j} drafter rings cosine too low: {cos}");
        }
    }
    Ok(())
}

/// Criterion E62 (3-lane batches): `LUNATIC_DECODE_AHEAD=1` and `LUNATIC_DECODE_AHEAD=0` produce
/// bit-for-bit identical replies and finish reasons across greedy, sampled (`T=1.0`, fixed seed),
/// and mixed 3-lane batches with staggered lane arrival/departure.
#[test]
fn decode_ahead_3_lane_matches_legacy_greedy_and_sampled_bit_for_bit() -> Result<()> {
    let Some(s) = setup()? else { return Ok(()) };
    let mut r = Rng(0xDECA_DE01_2026_1230);
    let p0 = r.tokens(36);
    let p1 = r.tokens(74); // sparse (> short_limit)
    let p2 = r.tokens(52);
    let p3 = r.tokens(88); // joins after one of the first 3 lanes ends
    let cfg_t1 = SampleCfg { temp: 1.0, top_k: 20, top_p: 0.95, min_p: 0.02, presence_penalty: 0.0 };
    let cfg_t07 = SampleCfg { temp: 0.7, top_k: 32, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };

    let run_batch = |da_val: &str, reqs: &[LaneRequest<'_>], wait: &[usize]| -> Result<Vec<Reply>> {
        let prev = std::env::var_os("LUNATIC_DECODE_AHEAD");
        unsafe { std::env::set_var("LUNATIC_DECODE_AHEAD", da_val) };
        let res = (|| -> Result<Vec<Reply>> {
            let mut eng = s.engine(1024, true, 4, 3)?;
            if da_val == "1" {
                assert!(eng.decode_ahead_active(), "DecodeAhead must be initialized when LUNATIC_DECODE_AHEAD=1");
            }
            serve(&s, &mut eng, reqs, wait, 3)
        })();
        match prev {
            Some(v) => unsafe { std::env::set_var("LUNATIC_DECODE_AHEAD", v) },
            None => unsafe { std::env::remove_var("LUNATIC_DECODE_AHEAD") },
        }
        res
    };

    // 1. Greedy 3-lane batch + 4th newcomer joining mid-flight.
    let greedy_reqs = [
        request(&p0, 22),
        request(&p1, 16),
        request(&p2, 26),
        request(&p3, 18),
    ];
    let g_da = run_batch("1", &greedy_reqs, &[0, 0, 0, 2])?;
    let g_ref = run_batch("0", &greedy_reqs, &[0, 0, 0, 2])?;
    for i in 0..greedy_reqs.len() {
        assert_eq!(g_da[i].toks, g_ref[i].toks, "3-lane greedy req {i}: DA=1 vs DA=0 reply mismatch");
        assert_eq!(g_da[i].end, g_ref[i].end, "3-lane greedy req {i}: DA=1 vs DA=0 end mismatch");
    }

    // 2. Sampled T=1.0 3-lane batch + 4th newcomer joining mid-flight.
    let sampled_reqs = [
        LaneRequest { sample: Some((&cfg_t1, 101)), ..request(&p0, 20) },
        LaneRequest { sample: Some((&cfg_t1, 202)), ..request(&p1, 15) },
        LaneRequest { sample: Some((&cfg_t1, 303)), ..request(&p2, 24) },
        LaneRequest { sample: Some((&cfg_t1, 404)), ..request(&p3, 16) },
    ];
    let s_da = run_batch("1", &sampled_reqs, &[0, 0, 0, 2])?;
    let s_ref = run_batch("0", &sampled_reqs, &[0, 0, 0, 2])?;
    for i in 0..sampled_reqs.len() {
        assert_eq!(s_da[i].toks, s_ref[i].toks, "3-lane T=1.0 req {i}: DA=1 vs DA=0 reply mismatch");
        assert_eq!(s_da[i].end, s_ref[i].end, "3-lane T=1.0 req {i}: DA=1 vs DA=0 end mismatch");
    }

    // 3. Mixed batch (greedy + T=1.0 + T=0.7) exercising Q4_DA_OP==3 per-lane mode switching.
    let mixed_reqs = [
        request(&p0, 20),
        LaneRequest { sample: Some((&cfg_t1, 555)), ..request(&p1, 20) },
        LaneRequest { sample: Some((&cfg_t07, 777)), ..request(&p2, 20) },
    ];
    let m_da = run_batch("1", &mixed_reqs, &[0, 0, 0])?;
    let m_ref = run_batch("0", &mixed_reqs, &[0, 0, 0])?;
    for i in 0..mixed_reqs.len() {
        assert_eq!(m_da[i].toks, m_ref[i].toks, "3-lane mixed req {i}: DA=1 vs DA=0 reply mismatch");
        assert_eq!(m_da[i].end, m_ref[i].end, "3-lane mixed req {i}: DA=1 vs DA=0 end mismatch");
    }

    // 4. Multi-lane `set_lane_stops` + custom early-sink stop (`need_exact_rewind`) with sibling lanes still active.
    let stop_tok = g_ref[0].toks[g_ref[0].toks.len().min(6) - 1];
    let run_stop_and_rewind = |da_val: &str| -> Result<(Vec<Vec<u32>>, Vec<u32>)> {
        let prev = std::env::var_os("LUNATIC_DECODE_AHEAD");
        unsafe { std::env::set_var("LUNATIC_DECODE_AHEAD", da_val) };
        let res = (|| -> Result<(Vec<Vec<u32>>, Vec<u32>)> {
            let mut eng = s.engine(1024, true, 4, 3)?;
            if da_val == "1" {
                assert!(eng.decode_ahead_active(), "DecodeAhead must be active in stop/rewind test");
            }
            let reqs = [
                request(&p0, 24),
                LaneRequest { sample: Some((&cfg_t1, 808)), ..request(&p1, 18) },
                request(&p2, 22),
            ];
            let mut toks = vec![Vec::new(); 3];
            let mut lane_ids = [0usize; 3];
            for (idx, req) in reqs.iter().enumerate() {
                let adm = eng.lane_admit(&s.gpu, Some(&s.toy.sc), req, &mut |_| Ok(true))?;
                let Admission::Lane(l) = adm.outcome else { anyhow::bail!("expected lane admission") };
                lane_ids[idx] = l;
                if let Some(f) = adm.first {
                    toks[idx].push(f);
                }
            }
            // Lane 0 uses GPU `set_lane_stops`; lane 2 uses custom sink stop after 5 tokens (not in `stops` -> `need_exact_rewind`)!
            eng.set_lane_stops(lane_ids[0], &[stop_tok]);
            let mut active = [true; 3];
            while active.iter().any(|&a| a) {
                let ended = eng.lanes_round(&s.gpu, Some(&s.toy.sc), &mut |l, tok| {
                    let idx = lane_ids.iter().position(|&id| id == l).unwrap();
                    toks[idx].push(tok);
                    if idx == 0 && tok == stop_tok {
                        return false;
                    }
                    if idx == 2 && toks[idx].len() >= 5 {
                        return false;
                    }
                    true
                })?;
                for (l, _) in ended {
                    let idx = lane_ids.iter().position(|&id| id == l).unwrap();
                    active[idx] = false;
                }
            }
            // Verify lane 2's rewound `GenEnd` prefix checkpoint is exact by continuing from `p2 + toks[2]`.
            let mut cont_prompt = p2.clone();
            cont_prompt.extend_from_slice(&toks[2]);
            let mut cont = Vec::new();
            let _ = eng.generate_stream_spec(&s.gpu, Some(&s.toy.sc), &cont_prompt, 8, 7, None, None, &[], &mut |t| {
                cont.push(t);
                true
            })?;
            Ok((toks, cont))
        })();
        match prev {
            Some(v) => unsafe { std::env::set_var("LUNATIC_DECODE_AHEAD", v) },
            None => unsafe { std::env::remove_var("LUNATIC_DECODE_AHEAD") },
        }
        res
    };
    let (st_da, cont_da) = run_stop_and_rewind("1")?;
    let (st_ref, cont_ref) = run_stop_and_rewind("0")?;
    assert_eq!(st_da, st_ref, "3-lane set_lane_stops + early-sink stop mismatch DA=1 vs DA=0");
    assert_eq!(cont_da, cont_ref, "3-lane post-need_exact_rewind continuation mismatch DA=1 vs DA=0");
    Ok(())
}
