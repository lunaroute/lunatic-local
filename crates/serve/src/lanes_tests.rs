//! The scheduler's rules, and the server's queue with lanes on a small random Qwen4. The latter need an M5 or later;
//! elsewhere they pass without running.

use super::*;
use crate::{drain_generation_queue, logprobs};
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::Arc;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};
use toy::{toy, Rng, VOCAB};

#[path = "../../model/tests/common/qwen4_toy.rs"]
mod toy;

const LONG_ALONE: (usize, usize) = (LONE_ROUNDS, LONE_LEFT);

#[test]
fn one_request_alone_stays_on_the_single_path() {
    assert_eq!(next_move(0, 3, Kind::Nobody, Kind::Nobody, (0, 0)), Move::Leave);
    assert_eq!(next_move(0, 3, Kind::Lane, Kind::Nobody, (0, 0)), Move::Leave);
    assert_eq!(next_move(0, 3, Kind::Lane, Kind::Alone, (0, 0)), Move::Leave);
}

#[test]
fn two_that_can_run_together_do() {
    assert_eq!(next_move(0, 3, Kind::Lane, Kind::Lane, (0, 0)), Move::Admit);
    assert_eq!(next_move(1, 3, Kind::Lane, Kind::Nobody, (0, 0)), Move::Admit);
    assert_eq!(next_move(3, 3, Kind::Lane, Kind::Lane, (0, 0)), Move::Round, "no lane is free");
}

#[test]
fn nobody_is_admitted_past_a_request_that_must_run_alone() {
    for running in 1..=3 {
        assert_eq!(next_move(running, 4, Kind::Alone, Kind::Lane, LONG_ALONE), Move::Round);
    }
    assert_eq!(next_move(0, 4, Kind::Alone, Kind::Lane, (0, 0)), Move::Leave, "its turn once the lanes have ended");
}

#[test]
fn a_reply_at_the_context_end_does_not_wait_for_the_lanes() {
    for running in 0..=4 {
        assert_eq!(next_move(running, 4, Kind::LastRows, Kind::Lane, (0, 0)), Move::Leave);
    }
}

#[test]
fn the_last_lane_goes_back_after_a_while_if_it_pays() {
    assert_eq!(next_move(1, 3, Kind::Nobody, Kind::Nobody, LONG_ALONE), Move::StepOut);
    assert_eq!(next_move(1, 3, Kind::Nobody, Kind::Nobody, (LONE_ROUNDS - 1, 5000)), Move::Round, "too soon");
    assert_eq!(next_move(1, 3, Kind::Nobody, Kind::Nobody, (500, LONE_LEFT - 1)), Move::Round, "nearly done");
    assert_eq!(next_move(2, 3, Kind::Nobody, Kind::Nobody, LONG_ALONE), Move::Round);
}

#[test]
fn without_lanes_everything_is_left_to_the_single_path() {
    for first in [Kind::Nobody, Kind::Lane, Kind::LastRows, Kind::Alone] {
        assert_eq!(next_move(0, 0, first, Kind::Lane, (0, 0)), Move::Leave);
    }
}

#[test]
fn what_a_lane_takes() {
    assert_eq!(kind_of(16, 100, false, false, false), Kind::Lane);
    assert_eq!(kind_of(15, 100, false, false, false), Kind::Alone, "gets no history bank");
    assert_eq!(kind_of(50, 100, true, false, false), Kind::Alone);
    assert_eq!(kind_of(50, 100, false, true, true), Kind::Alone);
    assert_eq!(kind_of(92, 100, false, false, true), Kind::Lane);
    assert_eq!(kind_of(93, 100, false, false, true), Kind::LastRows);
    assert_eq!(kind_of(93, 100, false, true, true), Kind::LastRows, "a few tokens, whatever happened before");
    assert_eq!(kind_of(93, 100, false, false, false), Kind::Alone, "still has its whole prompt to read");
}

#[test]
fn a_single_request_steps_aside_for_one_that_can_join_it() {
    assert!(steps_aside(50, 1000, 100, Kind::Lane));
    assert!(!steps_aside(50, 1000, 100, Kind::Alone));
    assert!(!steps_aside(50, 1000, 100, Kind::Nobody));
    assert!(!steps_aside(50, 1000, WORTH_MOVING - 1, Kind::Lane), "nearly done");
    assert!(!steps_aside(995, 1000, 100, Kind::Lane), "no room for a pass");
    assert!(!steps_aside(15, 1000, 100, Kind::Lane), "too short for a lane yet");
}

#[test]
fn decisions_and_lanes_take_turns() {
    let ms = Duration::from_millis;
    assert!(decision_is_due(true, Duration::MAX, Duration::ZERO));
    assert!(!decision_is_due(false, Duration::MAX, Duration::ZERO));
    assert!(!decision_is_due(true, ms(20), ms(300)));
    assert!(decision_is_due(true, ms(300), ms(300)));
}

// ---- With an engine

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

struct Server {
    engine: SharedEngine,
    queue: Arc<Mutex<VecDeque<QueuedGenReq>>>,
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    _lock: MutexGuard<'static, ()>,
}

/// A client: what it sent, and what comes back.
struct Client {
    prompt: Vec<u32>,
    max_new: usize,
    rx: Option<UnboundedReceiver<u32>>,
    got: Vec<u32>,
    cached: Arc<AtomicUsize>,
    report: Arc<Mutex<Option<prefix_cache::PrefixReport>>>,
    error: Arc<Mutex<Option<String>>>,
    cancel: Arc<AtomicBool>,
    scored: bool,
}

impl Client {
    /// Wait until `n` tokens are here, or the reply has ended.
    fn read(&mut self, n: usize) -> usize {
        while self.got.len() < n {
            match self.rx.as_mut().expect("connected").blocking_recv() {
                Some(t) => self.got.push(t),
                None => break,
            }
        }
        self.got.len()
    }

    /// Take what has arrived.
    fn poll(&mut self) -> usize {
        while let Ok(t) = self.rx.as_mut().expect("connected").try_recv() {
            self.got.push(t);
        }
        self.got.len()
    }
}

impl Server {
    /// `None` where the GPU has no matrix units.
    fn start(ctx: u32, lanes: usize) -> Option<Self> {
        let lock = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = vk::Gpu::new().ok()?;
        if !gpu.has_nax() {
            return None;
        }
        let t = toy();
        let q4 = Qwen4Gpu::new_with_lanes(&t.target, &t.cfg, &t.sc, &gpu, ctx, 8, None, false, Some(&t.drafter), 6, lanes).unwrap();
        assert_eq!(q4.max_lanes(), lanes, "the toy qualifies for lanes");
        let sc = Some(sidecar::Sidecar::open(&t.drafter.with_file_name("trunk.qsc")).unwrap());
        let engine = Arc::new(Mutex::new(Engine {
            backend: Backend::Vulkan { graph: ModelGraph::Qwen4(q4, 7), vision: None, gpu, sc, g: None },
            tok: Arc::new(crate::http::tests::test_tokenizer("qwen4")),
            model_name: "toy".into(),
            max_model_len: ctx,
            extra_stops: Vec::new(),
        }));
        let (queue, stop) = (Arc::new(Mutex::new(VecDeque::new())), Arc::new(AtomicBool::new(false)));
        let (e, q, s) = (engine.clone(), queue.clone(), stop.clone());
        let worker = std::thread::spawn(move || {
            while !s.load(Ordering::Acquire) || !q.lock().unwrap().is_empty() {
                drain_generation_queue(&e, &q);
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        Some(Self { engine, queue, stop, worker: Some(worker), _lock: lock })
    }

    fn send_as(&self, prompt: &[u32], max_new: usize, change: impl FnOnce(&mut QueuedGenReq)) -> Client {
        let (tx, rx) = unbounded_channel();
        let tx = crate::status::JobSender::untracked(tx);
        let mut c = Client {
            prompt: prompt.to_vec(),
            max_new,
            rx: Some(rx),
            got: Vec::new(),
            cached: Arc::new(AtomicUsize::new(usize::MAX)),
            report: Arc::default(),
            error: Arc::default(),
            cancel: Arc::default(),
            scored: false,
        };
        let mut r = QueuedGenReq {
            ids: c.prompt.clone(),
            mm: None,
            mm_protocol_tokens: false,
            prediction_tokens: None,
            shadow_views: Vec::new(),
            prompt_hints: Default::default(),
            cached_out: Some(c.cached.clone()),
            prompt_tokens_out: None,
            prefix_report_out: Some(c.report.clone()),
            error_out: Some(c.error.clone()),
            cancel: c.cancel.clone(),
            enqueued_at: Instant::now(),
            max_new,
            sample: None,
            stops: Vec::new(),
            scores: None,
            tx,
            agent: "test".into(),
            batch: false,
            slice: None,
            alone: false,
            short_yielded: false,
            park: None,
            num_loops: None,
        };
        change(&mut r);
        c.scored = r.scores.is_some();
        self.queue.lock().unwrap().push_back(r);
        c
    }

    fn send(&self, prompt: &[u32], max_new: usize) -> Client {
        self.send_as(prompt, max_new, |_| ())
    }

    /// Work on the engine between two rounds, as a decision does.
    fn aside<T>(&self, f: impl FnOnce(&mut Qwen4Gpu, &vk::Gpu) -> T) -> T {
        let mut eng = crate::ASIDE.lock(&self.engine).unwrap();
        let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), gpu, .. } = &mut eng.backend else { panic!() };
        f(q4, gpu)
    }

    fn running(&self) -> usize {
        self.aside(|q4, _| q4.running_lanes())
    }

    /// Wait for all to end, and check that each got the whole of its own reply. The prefix cache then holds the text as
    /// the engine wrote it, which must be the text that the client has: a token lost, doubled or sent to another client
    /// makes them differ.
    fn check(mut self, clients: &mut [&mut Client]) {
        for c in clients.iter_mut() {
            c.read(usize::MAX);
        }
        self.stop();
        for (i, c) in clients.iter().enumerate() {
            assert_eq!(*c.error.lock().unwrap(), None, "client {i}");
            assert_eq!(c.got.len(), c.max_new, "client {i}: tokens");
            let report = c.report.lock().unwrap().clone().expect("a report");
            assert_eq!(report.prompt_tokens, c.prompt.len(), "client {i}: the report is of its own prompt");
            assert_eq!(report.restored_tokens, c.cached.load(Ordering::Acquire), "client {i}: cached tokens");
            let text = [&c.prompt[..], &c.got].concat();
            let known = self.aside(|q4, _| q4.reusable_prefix_len(&text));
            // The scored path keeps only the prompt.
            let written = if c.scored { c.prompt.len() } else { text.len() - 1 };
            assert!(known >= written, "client {i}: only {known} of its {} tokens are what the engine wrote", text.len());
        }
        for (i, c) in clients.iter().enumerate() {
            let (hits, of) = self.agreement(&c.prompt, &c.got);
            assert!(hits * 2 >= of, "client {i}: {hits} of {of} tokens are the target's");
        }
    }

    /// How many of up to 60 tokens, spread over the reply, are the target's choice after the text before them. Not all
    /// are, as every path rounds differently and the toy has many near-ties: about three quarters, with lanes or
    /// without. In a wrong state hardly any would be.
    fn agreement(&self, prompt: &[u32], reply: &[u32]) -> (usize, usize) {
        self.aside(|q4, gpu| {
            q4.reset_state(gpu).unwrap();
            let at: Vec<usize> = (0..reply.len()).step_by(reply.len().div_ceil(60)).collect();
            let hits = at.iter().filter(|&&i| {
                let text = [prompt, &reply[..i]].concat();
                let (logits, _) = q4.eval_logits(gpu, &text).unwrap();
                (0..VOCAB).max_by(|&a, &b| logits[a].total_cmp(&logits[b])) == Some(reply[i] as usize)
            });
            (hits.count(), at.len())
        })
    }

    /// Let the worker finish. No lane may be left.
    fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(w) = self.worker.take() {
            w.join().expect("the worker");
            assert_eq!(self.running(), 0, "a lane was left running");
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[test]
fn replies_that_join_and_leave_are_whole() {
    let Some(s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(41);
    let p: Vec<_> = [90, 300, 20, 700, 40, 64].iter().map(|&n| r.tokens(n)).collect();
    let mut a = s.send(&p[0], 400);
    a.read(30);
    let mut b = s.send(&p[1], 60); // `a` steps aside for it
    b.read(5);
    assert!(s.running() == 2 && a.poll() < 400, "both write");
    let mut c = s.send(&p[2], 1);
    let mut d = s.send(&p[3], 150);
    let mut e = s.send(&p[4], 200); // a fourth waits for a lane
    e.read(1);
    let mut f = s.send(&p[0], 33); // the same prompt again
    s.check(&mut [&mut a, &mut b, &mut c, &mut d, &mut e, &mut f]);
}

#[test]
fn the_last_lane_goes_back_and_comes_again() {
    let Some(s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(42);
    let mut a = s.send(&r.tokens(80), 1500);
    let mut others = Vec::new();
    for i in 0..3 {
        let seen = a.poll();
        a.read(seen + 40);
        let mut b = s.send(&r.tokens(50 + i), 30);
        b.read(30);
        others.push(b);
        let t = Instant::now();
        while s.running() > 0 {
            assert!(t.elapsed().as_secs() < 20 && a.poll() < 1500, "the last lane stays");
        }
    }
    let mut all = vec![&mut a];
    all.extend(others.iter_mut());
    s.check(&mut all);
}

#[test]
fn a_client_that_leaves_ends_its_lane_only() {
    let Some(mut s) = Server::start(8192, 3) else { return };
    let r = &mut Rng(43);
    let mut a = s.send(&r.tokens(60), 300);
    let mut gone = s.send(&r.tokens(70), 7000);
    let mut cancelled = s.send(&r.tokens(75), 7000);
    gone.read(20);
    cancelled.read(20);
    gone.rx = None;
    cancelled.cancel.store(true, Ordering::Release);
    let before = a.poll();
    a.read(before + 40);
    assert!(s.running() <= 1, "a deserted lane runs on");
    a.read(usize::MAX);
    cancelled.read(usize::MAX);
    let tokens = s.aside(|q4, _| q4.lane_totals().tokens);
    assert!(tokens < 1000, "{tokens} tokens were written, mostly for nobody");
    s.stop();
    s.check(&mut [&mut a]);
}

#[test]
fn lanes_that_vanish_go_on() {
    let Some(s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(44);
    let (mut a, mut b) = (s.send(&r.tokens(60), 300), s.send(&r.tokens(200), 300));
    for n in [20, 60, 100] {
        a.read(n);
        b.read(n);
        s.aside(|q4, gpu| if n == 60 { q4.reset_state(gpu).unwrap() } else { q4.lanes_abort() });
    }
    s.check(&mut [&mut a, &mut b]);
}

#[test]
fn decisions_get_their_turn_between_rounds() {
    let Some(s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(45);
    let (prefix, tails) = (r.tokens(120), [r.tokens(9), r.tokens(12)]);
    let ask = |s: &Server| s.aside(|q4, gpu| q4.eval_logits_batch(gpu, &prefix, &[&tails[0], &tails[1]]).unwrap().0);
    let want = ask(&s);
    let (mut a, mut b) = (s.send(&r.tokens(60), 600), s.send(&r.tokens(200), 600));
    a.read(5);
    b.read(5);
    for _ in 0..5 {
        let got = ask(&s);
        for (got, want) in got.iter().zip(&want) {
            let off = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(off < 1e-3, "a decision differs by {off}");
        }
    }
    assert!(a.poll() < 600 && b.poll() < 600, "the decisions waited for the replies");
    s.check(&mut [&mut a, &mut b]);
}

#[test]
fn a_request_that_lanes_do_not_take_is_not_passed() {
    let Some(s) = Server::start(4096, 4) else { return };
    let r = &mut Rng(46);
    let (mut a, mut b) = (s.send(&r.tokens(60), 200), s.send(&r.tokens(80), 260));
    a.read(5);
    b.read(5);
    let mut scored = s.send_as(&r.tokens(40), 12, |q| q.scores = Some(logprobs::Capture::new(1)));
    let mut short = s.send(&r.tokens(9), 40);
    let mut later = s.send(&r.tokens(50), 40);
    later.read(1);
    assert!(scored.poll() == 12 && short.poll() > 0, "a later request went first");
    assert_eq!((a.poll(), b.poll()), (200, 260), "it did not wait for the lanes");
    s.check(&mut [&mut a, &mut b, &mut scored, &mut short, &mut later]);
}

#[test]
fn replies_reach_the_context_end() {
    let Some(s) = Server::start(512, 3) else { return };
    let r = &mut Rng(47);
    let (mut a, mut b, mut c) = (s.send(&r.tokens(200), 312), s.send(&r.tokens(60), 440), s.send(&r.tokens(507), 5));
    a.read(usize::MAX);
    assert!(b.poll() < 440, "its last tokens waited for the other lane");
    s.check(&mut [&mut a, &mut b, &mut c]);
}

#[test]
fn sampled_replies_have_their_length_and_stops_end_them() {
    let Some(mut s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(48);
    let cfg = model::sample::SampleCfg { temp: 1.0, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
    let mut a = s.send_as(&r.tokens(60), 300, |q| q.sample = Some((cfg.clone(), 7)));
    let mut b = s.send_as(&r.tokens(60), 300, |q| q.sample = Some((cfg.clone(), 7)));
    let stops: Vec<u32> = (0..VOCAB as u32 / 8).collect();
    let mut c = s.send_as(&r.tokens(90), 3000, |q| (q.sample, q.stops) = (Some((cfg.clone(), 9)), stops.clone()));
    for c in [&mut a, &mut b, &mut c] {
        c.read(usize::MAX);
    }
    s.stop();
    assert_eq!((a.got.len(), b.got.len()), (300, 300));
    assert!(c.got.len() < 3000 && c.got.iter().all(|t| !stops.contains(t)), "a stop token was sent");
}

#[test]
fn lanes_write_on_while_a_newcomer_is_read() {
    let Some(s) = Server::start(4096, 3) else { return };
    s.aside(|q4, _| q4.set_prefill_chunk_cap(Some(64)));
    let r = &mut Rng(49);
    let (mut a, mut b) = (s.send(&r.tokens(60), 1500), s.send(&r.tokens(80), 1500));
    a.read(5);
    b.read(5);
    let mut long = s.send(&r.tokens(2500), 40);
    let was = (a.poll(), b.poll());
    long.read(1);
    let wrote = (a.poll() - was.0, b.poll() - was.1);
    assert!(wrote.0 > 40 && wrote.1 > 40, "they wrote {wrote:?} tokens meanwhile");
    s.check(&mut [&mut a, &mut b, &mut long]);
}

#[test]
fn a_newcomer_that_leaves_while_it_is_read_harms_nobody() {
    let Some(s) = Server::start(4096, 3) else { return };
    s.aside(|q4, _| q4.set_prefill_chunk_cap(Some(64)));
    let r = &mut Rng(51);
    let (mut a, mut b) = (s.send(&r.tokens(60), 900), s.send(&r.tokens(80), 900));
    a.read(5);
    b.read(5);
    let mut gone = s.send(&r.tokens(3500), 40);
    let seen = a.poll();
    a.read(seen + 60);
    assert_eq!(gone.poll(), 0, "still reads its prompt");
    gone.cancel.store(true, Ordering::Release);
    let mut c = s.send(&r.tokens(50), 40);
    c.read(1);
    assert!(gone.read(usize::MAX) == 0 && gone.error.lock().unwrap().is_none());
    assert!(a.poll() < 900 && b.poll() < 900, "the next one waited for the lanes");
    s.check(&mut [&mut a, &mut b, &mut c]);
}

#[test]
fn without_memory_for_lanes_requests_take_turns() {
    let Some(s) = Server::start(4096, 3) else { return };
    s.aside(|q4, gpu| q4.set_bank_cap_bytes(Some(gpu.allocated.load(Ordering::Relaxed))));
    let r = &mut Rng(50);
    let (mut a, mut b, mut c) = (s.send(&r.tokens(60), 100), s.send(&r.tokens(80), 100), s.send(&r.tokens(30), 50));
    a.read(1);
    assert_eq!(b.poll(), 0);
    a.read(100);
    b.read(100);
    assert_eq!(s.engine.lock().unwrap().lanes(), 0);
    s.check(&mut [&mut a, &mut b, &mut c]);
}

/// Requests that have begun, in lanes, on their way back to the queue, and in it: a reply that was cut short must not
/// look complete.
#[test]
fn a_panic_with_the_engine_is_told_to_all_whose_replies_it_cuts() {
    let Some(s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(60);
    let (mut a, mut b) = (s.send(&r.tokens(60), 2000), s.send(&r.tokens(80), 2000));
    a.read(5);
    b.read(5);
    let mut waits = s.send_as(&r.tokens(50), 100, |q| {
        let mut seg = Segment::start();
        seg.wrote(1);
        q.step_aside(&seg, false);
        q.alone = true;
    });
    let e = s.engine.clone();
    let decision = std::thread::spawn(move || {
        let _eng = crate::ASIDE.lock(&e).unwrap();
        panic!("a decision fails: this test wants it");
    });
    assert!(decision.join().is_err());
    for (c, name) in [(&mut a, "in a lane"), (&mut b, "in a lane"), (&mut waits, "in the queue")] {
        c.read(usize::MAX);
        assert!(c.got.len() < c.max_new && c.error.lock().unwrap().is_some(), "a cut reply looks complete: {name}");
    }
}

#[test]
fn requests_that_lanes_still_hold_at_the_end_are_told() {
    let request = || {
        let (tx, _) = unbounded_channel();
        let tx = crate::status::JobSender::untracked(tx);
        let error = Arc::new(Mutex::new(None));
        let item = QueuedGenReq {
            ids: vec![1; 50],
            mm: None,
            mm_protocol_tokens: false,
            prediction_tokens: None,
            shadow_views: Vec::new(),
            prompt_hints: Default::default(),
            cached_out: None,
            prompt_tokens_out: None,
            prefix_report_out: None,
            error_out: Some(error.clone()),
            cancel: Arc::default(),
            enqueued_at: Instant::now(),
            max_new: 10,
            sample: None,
            stops: Vec::new(),
            scores: None,
            tx,
            agent: "test".into(),
            batch: false,
            slice: None,
            alone: false,
            short_yielded: false,
            park: None,
            num_loops: None,
        };
        (item, error)
    };
    let ((a, a_error), (b, b_error), (c, c_error)) = (request(), request(), request());
    let mut set = Lanes::default();
    set.running.push(Running { lane: 0, item: a, seg: Segment::start(), over: false });
    set.running.push(Running { lane: 1, item: b, seg: Segment::start(), over: true });
    set.back.push(c);
    drop(set);
    let told = [a_error, b_error, c_error].map(|e| e.lock().unwrap().is_some());
    assert_eq!(told, [true, false, true], "all but the complete one");
}

/// The banks of the first two cannot grow, and the third finds none for its prompt.
#[test]
fn lanes_whose_memory_runs_out_go_on_alone() {
    let Some(mut s) = Server::start(16384, 3) else { return };
    let r = &mut Rng(61);
    let (mut a, mut b) = (s.send(&r.tokens(60), 5000), s.send(&r.tokens(80), 5000));
    a.read(5);
    b.read(5);
    s.aside(|q4, gpu| q4.set_bank_cap_bytes(Some(gpu.allocated.load(Ordering::Relaxed))));
    let mut c = s.send(&r.tokens(5000), 300);
    for c in [&mut a, &mut b, &mut c] {
        assert_eq!(c.read(usize::MAX), c.max_new);
    }
    s.stop();
    for c in [&a, &b, &c] {
        let (hits, of) = s.agreement(&c.prompt, &c.got);
        assert!(hits * 2 >= of, "{hits} of {of} tokens are the target's");
    }
}

/// The server believes in a longer context than the engine has, so `lane_admit` fails for two of these.
#[test]
fn a_failing_admission_ends_no_other_request() {
    let Some(mut s) = Server::start(1024, 3) else { return };
    s.engine.lock().unwrap().max_model_len = 8192;
    let r = &mut Rng(62);
    let [mut a, mut b, mut c, mut d] = [(60, 900), (900, 700), (1500, 50), (50, 50)].map(|(len, n)| s.send(&r.tokens(len), n));
    assert_eq!((a.read(usize::MAX), d.read(usize::MAX)), (900, 50));
    for c in [&mut b, &mut c] {
        assert!(c.read(usize::MAX) < c.max_new && c.error.lock().unwrap().is_some(), "a cut reply looks complete");
    }
    s.stop();
}

/// When a newcomer hits `Admission::Alone(Why::Memory)` or a running lane hits `LaneEnd::Alone(Why::Memory)` while
/// another lane still has thousands of tokens left to write, the ejected reply must keep streaming (interleaved with
/// the running lane) instead of freezing mid-reply, and once it finishes, a queued `Kind::Lane` request behind it must
/// join the running lane instead of head-of-line stalling behind it.
#[test]
fn memory_alone_does_not_freeze_while_other_lane_runs() {
    let Some(mut s) = Server::start(16384, 3) else { return };
    let r = &mut Rng(63);
    // `a` fits inside its initial 4096-row bank, so `a` never hits `Why::Memory`.
    // `b` starts near 4096 rows, so it hits `LaneEnd::Alone(Why::Memory)` right after `bank_cap` freezes.
    let mut a = s.send(&r.tokens(60), 2500);
    let mut b = s.send(&r.tokens(4050), 120);
    a.read(5);
    b.read(5);
    // Freeze bank memory right here so `b`'s bank cannot grow past 4096 rows (`LaneEnd::Alone(Why::Memory)`)
    // and `c` (5000 tokens > 4096) cannot get a bank (`Admission::Alone(Why::Memory)`).
    s.aside(|q4, gpu| q4.set_bank_cap_bytes(Some(gpu.allocated.load(Ordering::Relaxed))));
    let mut c = s.send(&r.tokens(5000), 80);
    // Both `b` and `c` must finish while `a` is still mid-reply (not frozen until `a` writes all 2500 tokens).
    assert_eq!(b.read(120), 120);
    assert_eq!(c.read(80), 80);
    assert!(
        a.poll() < 2000,
        "b/c froze mid-reply until running lane a finished (a={})",
        a.poll()
    );
    // A short lane-eligible request arriving behind them can now join `a` without waiting for `a` to finish.
    let mut d = s.send(&r.tokens(50), 40);
    d.read(1);
    assert!(
        a.poll() < 2400,
        "d head-of-line stalled behind running lane a (a={})",
        a.poll()
    );
    for cl in [&mut a, &mut b, &mut c, &mut d] {
        assert_eq!(cl.read(usize::MAX), cl.max_new);
    }
    s.stop();
    for cl in [&a, &b, &c, &d] {
        let (hits, of) = s.agreement(&cl.prompt, &cl.got);
        assert!(hits * 2 >= of, "{hits} of {of} tokens are the target's");
    }
}

/// A decision (`ASIDE`) arriving while a long newcomer is being admitted must not starve until the entire prompt
/// finishes prefilling; `between` checkpoints and yields so the decision runs mid-prefill.
#[test]
fn decision_does_not_starve_during_long_lane_admit() {
    let Some(s) = Server::start(4096, 3) else { return };
    s.aside(|q4, _| q4.set_prefill_chunk_cap(Some(64)));
    let r = &mut Rng(64);
    let (prefix, tail) = (r.tokens(80), r.tokens(10));
    let want = s.aside(|q4, gpu| q4.eval_logits_batch(gpu, &prefix, &[&tail]).unwrap().0);

    let (mut a, mut b) = (s.send(&r.tokens(60), 1500), s.send(&r.tokens(80), 1500));
    a.read(5);
    b.read(5);
    let mut long = s.send(&r.tokens(2500), 40);
    // Let `long` enter `lane_admit` and run a chunk or two.
    let seen = a.poll();
    a.read(seen + 15);
    assert_eq!(long.poll(), 0, "long should still be prefilling");

    // Decision must run while `long` is still prefilling (`long.poll() == 0`) and return exact logits.
    let got = s.aside(|q4, gpu| q4.eval_logits_batch(gpu, &prefix, &[&tail]).unwrap().0);
    assert_eq!(long.poll(), 0, "decision starved until long finished prefilling");
    let off = got[0].iter().zip(&want[0]).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(off < 1e-3, "decision logits differed by {off}");

    s.check(&mut [&mut a, &mut b, &mut long]);
}

/// A short chat arriving while a long newcomer is being admitted must not starve behind the long prompt's remaining
/// prefill chunks when a lane can admit it.
#[test]
fn short_chat_does_not_starve_during_long_lane_admit() {
    let Some(s) = Server::start(4096, 3) else { return };
    s.aside(|q4, _| q4.set_prefill_chunk_cap(Some(64)));
    let r = &mut Rng(65);
    let mut a = s.send(&r.tokens(60), 1500);
    let mut b = s.send(&r.tokens(80), 1500);
    a.read(5);
    b.read(5);
    // End `b` soon or let `a` run alone so a lane is free; here `a` and `b` run and `long` takes the 3rd lane.
    // Wait until `b` is done? Even better: test with 1 running lane (`running = 1 < max_lanes = 3`),
    // where `short` and `long` both fit alongside `a`!
    drop(b);
    let mut long = s.send(&r.tokens(2500), 40);
    let seen = a.poll();
    a.read(seen + 15);
    assert_eq!(long.poll(), 0, "long should still be prefilling");

    let mut short = s.send(&r.tokens(50), 30);
    short.read(1);
    assert_eq!(long.poll(), 0, "short chat starved until long finished prefilling");
    s.check(&mut [&mut a, &mut short, &mut long]);
}

fn dummy_req(len: usize) -> (QueuedGenReq, UnboundedReceiver<u32>) {
    let (tx, rx) = unbounded_channel();
        let tx = crate::status::JobSender::untracked(tx);
    let req = QueuedGenReq {
        ids: (0..len).map(|i| (i % 100) as u32 + 1).collect(),
        mm: None,
        mm_protocol_tokens: false,
        prediction_tokens: None,
        shadow_views: Vec::new(),
        prompt_hints: Default::default(),
        cached_out: None,
        prompt_tokens_out: None,
        prefix_report_out: None,
        error_out: None,
        cancel: Arc::default(),
        enqueued_at: Instant::now(),
        max_new: 32,
        sample: None,
        stops: Vec::new(),
        scores: None,
        tx,
        agent: "test".into(),
        batch: false,
        slice: None,
        alone: false,
        short_yielded: false,
        park: None,
        num_loops: None,
    };
    (req, rx)
}

#[test]
fn should_coalesce_lanes_only_skips_warm_long_and_alone() {
    let ctx = 4096usize;
    let empty: VecDeque<QueuedGenReq> = VecDeque::new();
    assert!(!crate::should_coalesce_lanes_only(&empty, ctx, |_| 0));

    // Short cold lane-eligible prompt -> coalesce.
    let (r_short, _rx1) = dummy_req(100);
    let mut q = VecDeque::from([r_short]);
    assert!(crate::should_coalesce_lanes_only(&q, ctx, |_| 0));

    // Warm prefix hit -> skip coalescing sleep (0 ms TTFT wait).
    assert!(!crate::should_coalesce_lanes_only(&q, ctx, |_| 64));

    // Long prompt (> BATCH_ADMIT_MAX_TOKENS) -> skip coalescing sleep.
    let (r_long, _rx2) = dummy_req(BATCH_ADMIT_MAX_TOKENS + 1);
    q = VecDeque::from([r_long]);
    assert!(!crate::should_coalesce_lanes_only(&q, ctx, |_| 0));

    // Too short for a lane (< 16), `alone`, `scores`, or stepped-aside `slice` -> skip sleep.
    let (r_tiny, _rx3) = dummy_req(12);
    assert!(!crate::should_coalesce_lanes_only(&VecDeque::from([r_tiny]), ctx, |_| 0));

    let (mut r_alone, _rx4) = dummy_req(80);
    r_alone.alone = true;
    assert!(!crate::should_coalesce_lanes_only(&VecDeque::from([r_alone]), ctx, |_| 0));

    let (mut r_scored, _rx5) = dummy_req(80);
    r_scored.scores = Some(logprobs::Capture::new(1));
    assert!(!crate::should_coalesce_lanes_only(&VecDeque::from([r_scored]), ctx, |_| 0));

    let (mut r_sliced, _rx6) = dummy_req(80);
    let mut seg = Segment::start();
    seg.wrote(1);
    r_sliced.step_aside(&seg, false);
    assert!(!crate::should_coalesce_lanes_only(&VecDeque::from([r_sliced]), ctx, |_| 0));

    let (mut r_zero, _rx_zero) = dummy_req(80);
    r_zero.max_new = 0;
    assert!(!crate::should_coalesce_lanes_only(&VecDeque::from([r_zero]), ctx, |_| 0));

    // Disconnected request followed by a short cold one -> still coalesces.
    let (r_dead, rx_dead) = dummy_req(80);
    drop(rx_dead);
    let (r_live, _rx7) = dummy_req(90);
    assert!(crate::should_coalesce_lanes_only(&VecDeque::from([r_dead, r_live]), ctx, |_| 0));

    // Anchor hints (`base_end` / `breakpoints`) stay on single admit; ordinary `session_key` still coalesces.
    let (mut r_sk, _rx_sk) = dummy_req(80);
    r_sk.prompt_hints.session_key = Some(42);
    assert!(crate::should_coalesce_lanes_only(&VecDeque::from([r_sk]), ctx, |_| 0));
    let (mut r_bp, _rx_bp) = dummy_req(80);
    r_bp.prompt_hints.breakpoints.push(40);
    assert!(!crate::should_coalesce_lanes_only(&VecDeque::from([r_bp]), ctx, |_| 0));
}

#[test]
fn collect_batch_admits_groups_short_cold_lanes_and_respects_barriers() {
    let ctx = 4096usize;

    // 3 short cold prompts (100 + 105 + 110 = 315 <= 512) with 3 free lanes -> take all 3 in order.
    let (r0, _x0) = dummy_req(100);
    let (r1, _x1) = dummy_req(105);
    let (r2, _x2) = dummy_req(110);
    let mut q = VecDeque::from([r0, r1, r2]);
    let batch = collect_batch_admits(&mut q, ctx, 3, false, |_| 0).expect("batch of 3");
    assert_eq!(batch.iter().map(|r| r.ids.len()).collect::<Vec<_>>(), vec![100, 105, 110]);
    assert!(q.is_empty());

    // An interactive request goes before batch ones that arrived first (FIFO and SJF).
    let (mut r0, _x0) = dummy_req(100);
    r0.batch = true;
    let (mut r1, _x1) = dummy_req(105);
    r1.batch = true;
    let (r2, _x2) = dummy_req(110);
    let mut q = VecDeque::from([r0, r1, r2]);
    let batch = collect_batch_admits(&mut q, ctx, 2, false, |_| 0).expect("chat and one batch");
    assert_eq!(batch.iter().map(|r| (r.ids.len(), r.batch)).collect::<Vec<_>>(), vec![(110, false), (100, true)]);

    // Respect `free_lanes` cap (2 free lanes out of 3 queued).
    let (r0, _x0) = dummy_req(100);
    let (r1, _x1) = dummy_req(105);
    let (r2, _x2) = dummy_req(110);
    let mut q = VecDeque::from([r0, r1, r2]);
    let batch = collect_batch_admits(&mut q, ctx, 2, false, |_| 0).expect("batch of 2");
    assert_eq!(batch.iter().map(|r| r.ids.len()).collect::<Vec<_>>(), vec![100, 105]);
    assert_eq!(q.len(), 1);

    // Respect `BATCH_ADMIT_MAX_TOKENS` (200 + 200 <= 512, + 200 > 512 -> take 2, leave 3rd).
    let (r0, _x0) = dummy_req(200);
    let (r1, _x1) = dummy_req(200);
    let (r2, _x2) = dummy_req(200);
    let mut q = VecDeque::from([r0, r1, r2]);
    let batch = collect_batch_admits(&mut q, ctx, 3, false, |_| 0).expect("capped at 512");
    assert_eq!(batch.len(), 2);
    assert_eq!(q.len(), 1);

    // Never bypass `Kind::Alone`: `[Lane, Alone, Lane]` -> < 2 contiguous -> `None`, queue untouched.
    let (r0, _x0) = dummy_req(80);
    let (mut r1, _x1) = dummy_req(80);
    r1.alone = true;
    let (r2, _x2) = dummy_req(80);
    let mut q = VecDeque::from([r0, r1, r2]);
    assert!(collect_batch_admits(&mut q, ctx, 3, false, |_| 0).is_none());
    assert_eq!(q.len(), 3);

    // Requests with anchor hints (`base_end` / `breakpoints`) stay on single `admit()`, while plain `session_key` batches.
    let (mut r0, _x0) = dummy_req(80);
    r0.prompt_hints.session_key = Some(1);
    let (mut r1, _x1) = dummy_req(80);
    r1.prompt_hints.base_end = Some(64);
    let (mut r2, _x2) = dummy_req(80);
    r2.prompt_hints.session_key = Some(2);
    let mut q = VecDeque::from([r0, r1, r2]);
    assert!(collect_batch_admits(&mut q, ctx, 3, false, |_| 0).is_none());
    assert_eq!(q.len(), 3);
    let (mut s0, _sx0) = dummy_req(80);
    s0.prompt_hints.session_key = Some(1);
    let (mut s1, _sx1) = dummy_req(80);
    s1.prompt_hints.session_key = Some(2);
    let mut q = VecDeque::from([s0, s1]);
    assert_eq!(collect_batch_admits(&mut q, ctx, 3, false, |_| 0).unwrap().len(), 2);
    assert!(q.is_empty());

    // Warm-prefix prompt stops batching (`reusable_prefix_len > 0`).
    let (r0, _x0) = dummy_req(80);
    let (r1, _x1) = dummy_req(90);
    let mut q = VecDeque::from([r0, r1]);
    assert!(collect_batch_admits(&mut q, ctx, 3, false, |ids| if ids.len() == 90 { 32 } else { 0 }).is_none());
    assert_eq!(q.len(), 2);

    // SJF orders shortest prompts first when all are unstarted `Kind::Lane`.
    let (r0, _x0) = dummy_req(180);
    let (r1, _x1) = dummy_req(80);
    let (r2, _x2) = dummy_req(120);
    let mut q = VecDeque::from([r0, r1, r2]);
    let batch = collect_batch_admits(&mut q, ctx, 3, true, |_| 0).expect("sjf batch");
    assert_eq!(batch.iter().map(|r| r.ids.len()).collect::<Vec<_>>(), vec![80, 120, 180]);
    assert!(q.is_empty());
}

/// Three simultaneous short cold prompts enqueued atomically enter `admit_batch` together,
/// receive valid prefix reports and complete replies matching the target.
#[test]
fn batched_cold_burst_admits_all_lanes_and_matches_target() {
    let Some(s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(66);
    let prompts = [r.tokens(100), r.tokens(104), r.tokens(110)];
    let mut clients: Vec<Client> = Vec::with_capacity(3);
    {
        let mut q = s.queue.lock().unwrap();
        for p in &prompts {
            let (tx, rx) = unbounded_channel();
            let tx = crate::status::JobSender::untracked(tx);
            let c = Client {
                prompt: p.clone(),
                max_new: 80,
                rx: Some(rx),
                got: Vec::new(),
                cached: Arc::new(AtomicUsize::new(usize::MAX)),
                report: Arc::default(),
                error: Arc::default(),
                cancel: Arc::default(),
                scored: false,
            };
            q.push_back(QueuedGenReq {
                ids: c.prompt.clone(),
                mm: None,
                mm_protocol_tokens: false,
                prediction_tokens: None,
                shadow_views: Vec::new(),
                prompt_hints: Default::default(),
                cached_out: Some(c.cached.clone()),
                prompt_tokens_out: None,
                prefix_report_out: Some(c.report.clone()),
                error_out: Some(c.error.clone()),
                cancel: c.cancel.clone(),
                enqueued_at: Instant::now(),
                max_new: 80,
                sample: None,
                stops: Vec::new(),
                scores: None,
                tx,
                agent: "test".into(),
                batch: false,
                slice: None,
                alone: false,
                short_yielded: false,
                park: None,
                num_loops: None,
            });
            clients.push(c);
        }
    }
    let [mut a, mut b, mut c]: [Client; 3] = clients.try_into().ok().unwrap();
    s.check(&mut [&mut a, &mut b, &mut c]);
}

#[test]
fn collect_batch_admits_sjf_skips_left_and_respects_aging() {
    let ctx = 4096usize;

    // 1) In SJF mode, a disconnected/cancelled short request must be skipped (not break batching),
    // matching the FIFO branch right below it.
    let (r_dead, rx_dead) = dummy_req(50);
    drop(rx_dead);
    let (r_a, _xa) = dummy_req(100);
    let (r_b, _xb) = dummy_req(120);
    let mut q = VecDeque::from([r_dead, r_a, r_b]);
    let batch = collect_batch_admits(&mut q, ctx, 3, true, |_| 0)
        .expect("SJF should skip dead entry and batch the 2 live short prompts");
    assert_eq!(batch.iter().map(|r| r.ids.len()).collect::<Vec<_>>(), vec![100, 120]);
    assert_eq!(q.len(), 1);

    // 2) `max_new == 0` never enters a lane and must not join a batched cold admit.
    let (mut r_z0, _xz0) = dummy_req(100);
    r_z0.max_new = 0;
    let (r_z1, _xz1) = dummy_req(120);
    let mut qz = VecDeque::from([r_z0, r_z1]);
    assert!(collect_batch_admits(&mut qz, ctx, 3, false, |_| 0).is_none());
    assert_eq!(qz.len(), 2);

    // 3) In SJF mode with `LUNATIC_QUEUE_MAX_WAIT_SECS` set, an aged long `Kind::Lane` request
    // must not be starved by continuously batching shorter arrivals ahead of it.
    let (mut r_old, _xo) = dummy_req(1000);
    r_old.enqueued_at = Instant::now() - Duration::from_secs(60);
    let (r_s1, _x1) = dummy_req(100);
    let (r_s2, _x2) = dummy_req(120);
    let mut q2 = VecDeque::from([r_old, r_s1, r_s2]);
    unsafe { std::env::set_var("LUNATIC_QUEUE_MAX_WAIT_SECS", "1") };
    let res = collect_batch_admits(&mut q2, ctx, 3, true, |_| 0);
    unsafe { std::env::remove_var("LUNATIC_QUEUE_MAX_WAIT_SECS") };
    assert!(
        res.is_none(),
        "SJF batching bypassed LUNATIC_QUEUE_MAX_WAIT_SECS and starved an aged long prompt"
    );
    assert_eq!(q2.len(), 3);
}

#[test]
fn admit_batch_max_new_zero_preserves_own_prefix_report() {
    let Some(mut s) = Server::start(4096, 3) else { return };
    let r = &mut Rng(67);
    let p0 = r.tokens(100);
    let p1 = r.tokens(120);
    let mut clients: Vec<Client> = Vec::with_capacity(2);
    {
        let mut q = s.queue.lock().unwrap();
        for (p, max_new) in [(&p0, 0usize), (&p1, 32usize)] {
            let (tx, rx) = unbounded_channel();
            let tx = crate::status::JobSender::untracked(tx);
            let c = Client {
                prompt: p.clone(),
                max_new,
                rx: Some(rx),
                got: Vec::new(),
                cached: Arc::new(AtomicUsize::new(usize::MAX)),
                report: Arc::default(),
                error: Arc::default(),
                cancel: Arc::default(),
                scored: false,
            };
            q.push_back(QueuedGenReq {
                ids: c.prompt.clone(),
                mm: None,
                mm_protocol_tokens: false,
                prediction_tokens: None,
                shadow_views: Vec::new(),
                prompt_hints: Default::default(),
                cached_out: Some(c.cached.clone()),
                prompt_tokens_out: None,
                prefix_report_out: Some(c.report.clone()),
                error_out: Some(c.error.clone()),
                cancel: c.cancel.clone(),
                enqueued_at: Instant::now(),
                max_new,
                sample: None,
                stops: Vec::new(),
                scores: None,
                tx,
                agent: "test".into(),
                batch: false,
                slice: None,
                alone: false,
                short_yielded: false,
                park: None,
                num_loops: None,
            });
            clients.push(c);
        }
    }
    let [mut c0, mut c1]: [Client; 2] = clients.try_into().ok().unwrap();
    assert_eq!(c0.read(usize::MAX), 0);
    assert_eq!(c1.read(usize::MAX), 32);
    s.stop();
    let rep0 = c0.report.lock().unwrap().clone().expect("c0 must receive a prefix report");
    let rep1 = c1.report.lock().unwrap().clone().expect("c1 must receive a prefix report");
    assert_eq!(
        rep0.prompt_tokens,
        p0.len(),
        "c0 (max_new=0) got wrong prefix report (leaked c1's prompt_tokens={})",
        rep0.prompt_tokens
    );
    assert_eq!(rep1.prompt_tokens, p1.len());
}

#[test]
fn admit_batch_why_memory_before_lane_interleaves_in_mem_alone() {
    let Some(s) = Server::start(16384, 3) else { return };
    let r = &mut Rng(68);
    let mut lanes = Lanes::default();
    let (mut item_mem, _rx0) = dummy_req(4200);
    item_mem.ids = r.tokens(4200);
    let (mut item_ok, _rx1) = dummy_req(80);
    item_ok.ids = r.tokens(80);
    let mut eng = s.engine.lock().unwrap();
    {
        let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), gpu, .. } = &mut eng.backend else {
            unreachable!()
        };
        q4.lanes_prepare(gpu).unwrap();
        // Freeze bank cap right after initial 4096-row bank sizing: item 0 (4200 tokens > 4096) hits
        // `Admission::Alone(Why::Memory)`, while item 1 (80 tokens <= 4096) fits in an existing bank
        // and enters `Admission::Lane(0)`.
        q4.set_bank_cap_bytes(Some(gpu.allocated.load(Ordering::Relaxed)));
    }
    lanes.admit_batch(&mut eng, vec![item_mem, item_ok]);
    assert_eq!(lanes.running.len(), 1, "item 1 must be running in a lane");
    assert_eq!(
        lanes.mem_alone.len(),
        1,
        "item 0 (Why::Memory) must enter mem_alone to interleave with item 1 instead of freezing in back (back={})",
        lanes.back.len()
    );
    assert!(lanes.back.is_empty(), "item 0 should not be stranded in self.back");
    // Clean up lanes before Drop so CUT_SHORT isn't reported on dummy items.
    let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), gpu, .. } = &mut eng.backend else {
        unreachable!()
    };
    for run in lanes.running.drain(..) {
        let _ = q4.lane_end(gpu, run.lane);
    }
    lanes.mem_alone.clear();
    lanes.back.clear();
}
