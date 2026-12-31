//! Several Qwen4 conversations decoded together ("lanes"): `--slots 2` to `4` on Apple M5 and later.
//!
//! One text request alone is served as without lanes. When a second one waits, the first steps aside as decode slices do
//! (`slice.rs`): its turn's end goes to the prefix cache, and prompt plus reply so far to the front of the queue. From
//! there both are admitted to lanes, which write in shared passes (`model::qwen4_lanes`). Later requests join from the
//! front of the queue, in order. When one lane is left and nobody waits, it goes back to the single path the same way.
//!
//! Images, scored requests and very short prompts can't run in a lane. Nobody is admitted past one that waits, so it runs
//! when the lanes before it have ended.
//!
//! A reply that leaves its lane early, for whatever reason, goes on as a request with the reply so far in its prompt. What
//! was sent to the client is what counts: `Running::take` is the only place that sends, and writes down what it sent.

use crate::slice::Segment;
use crate::{Backend, Engine, ModelGraph, QueuedGenReq, SharedEngine};
use model::qwen4_gpu::lanes::{Admission, LaneEnd, LaneRequest, LaneTotals, Why};
use model::qwen4_gpu::Qwen4Gpu;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The engine saves no history for shorter prompts, and a lane needs it.
const MIN_PROMPT: usize = 16;
/// Rows that a pass may write for one lane: with fewer left in the context, a reply ends on the single path.
const PASS_ROWS: usize = 8;
/// A lane that is left alone goes back to the single path after this many rounds (about half a second), and only with
/// this many tokens still to write. So short requests that come and go beside a long one don't move it each time.
const LONE_ROUNDS: usize = 32;
const LONE_LEFT: usize = 64;
/// A single request with fewer tokens to write than this finishes instead of stepping aside.
const WORTH_MOVING: usize = 16;
/// Single-path slice size (tokens) for a reply ejected by `Why::Memory` while other lanes are still running.
pub(crate) const MEM_ALONE_SLICE: usize = 64;
/// Lane rounds run between slices of an active `Why::Memory` reply so neither freezes mid-reply.
const MEM_ALONE_ROUNDS: usize = 12;
/// Maximum per-prompt and combined prompt tokens admitted together in one batched cold-lane burst.
pub(crate) const BATCH_ADMIT_MAX_TOKENS: usize = 512;

/// What the queue's next request needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Nobody waits.
    Nobody,
    /// Can run in a lane.
    Lane,
    /// A reply that has reached the context's last rows: the single path finishes it at once, while the lanes wait.
    LastRows,
    /// Needs the engine to itself.
    Alone,
}

/// `len`: tokens of the prompt, with the reply so far. `special`: images or scores. `alone`: lanes failed it before.
fn kind_of(len: usize, ctx: usize, special: bool, alone: bool, spoken: bool) -> Kind {
    if special || len < MIN_PROMPT {
        Kind::Alone
    } else if len + PASS_ROWS > ctx {
        if spoken { Kind::LastRows } else { Kind::Alone }
    } else if alone {
        Kind::Alone
    } else {
        Kind::Lane
    }
}

fn kind(r: &QueuedGenReq, ctx: usize) -> Kind {
    kind_of(
        r.ids.len(),
        ctx,
        r.mm.is_some() || r.scores.is_some() || r.sample.as_ref().is_some_and(|(s, _)| s.has_presence_penalty()),
        r.alone,
        r.slice.is_some(),
    )
}

fn left(r: &QueuedGenReq) -> bool {
    r.tx.is_closed() || r.cancel.load(Ordering::Acquire)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Move {
    /// Take the queue's next request into a lane.
    Admit,
    /// Decode one round.
    Round,
    /// Send the last lane back to the single path.
    StepOut,
    /// Nothing to do here: the single path serves the queue's next request, if there is one.
    Leave,
}

/// `first` and `second` in the queue; `lone`: rounds that the only lane has run alone, and the tokens it may still write.
fn next_move(running: usize, lanes: usize, first: Kind, second: Kind, lone: (usize, usize)) -> Move {
    match first {
        Kind::LastRows => Move::Leave,
        Kind::Lane if running == 0 && second != Kind::Lane => Move::Leave,
        Kind::Lane if running < lanes => Move::Admit,
        _ if running == 0 => Move::Leave,
        Kind::Nobody if running == 1 && lone.0 >= LONE_ROUNDS && lone.1 >= LONE_LEFT => Move::StepOut,
        _ => Move::Round,
    }
}

/// Whether the request that runs alone steps aside: `len` tokens of prompt and reply, `left` more to write.
fn steps_aside(len: usize, ctx: usize, left: usize, next: Kind) -> bool {
    next == Kind::Lane && left >= WORTH_MOVING && kind_of(len, ctx, false, false, true) == Kind::Lane
}

/// Whether a decision gets the engine now: lanes run for as long as the last one took before the next has its turn.
fn decision_is_due(waiting: bool, since_last: Duration, last_took: Duration) -> bool {
    waiting && since_last >= last_took
}

/// Whether a request carries mid-prompt anchor hints (`base_end`, `pre_gen_end`, or explicit
/// `cache_control`/turn `breakpoints`) that single-request `admit()` pins during prefill.
/// Batched 1-pass segmented cold admission cannot place mid-prompt anchors, so these stay on single `admit()`.
pub(crate) fn has_anchor_hints(h: &prefix_cache::PromptHints) -> bool {
    h.base_end.is_some() || h.pre_gen_end.is_some() || !h.breakpoints.is_empty()
}

/// Select `>= 2` contiguous unstarted short cold `Kind::Lane` requests from the front of `q`
/// (up to `free_lanes` and `BATCH_ADMIT_MAX_TOKENS` total tokens) without bypassing `Kind::Alone`
/// or `Kind::LastRows`. Returns `None` when fewer than 2 items qualify, leaving `q` untouched.
pub(crate) fn collect_batch_admits(
    q: &mut VecDeque<QueuedGenReq>,
    ctx: usize,
    free_lanes: usize,
    sjf: bool,
    mut reusable_prefix_len: impl FnMut(&[u32]) -> usize,
) -> Option<Vec<QueuedGenReq>> {
    if free_lanes < 2 || q.len() < 2 {
        return None;
    }
    let use_sjf = sjf && q.iter().all(|r| r.slice.is_none() && kind(r, ctx) == Kind::Lane);
    let mut indices: Vec<usize> = Vec::with_capacity(free_lanes.min(q.len()));
    let mut total_tokens = 0usize;
    if use_sjf {
        if let Some(mw) = crate::queue_max_wait() {
            if q.iter().any(|r| !left(r) && crate::past_wait_bound(r, mw)) {
                return None;
            }
        }
        let mut order: Vec<usize> = (0..q.len()).collect();
        // A person's chat goes before batch requests, then the shortest prefill first.
        order.sort_by_key(|&i| (q[i].batch, q[i].ids.len(), i));
        for idx in order {
            if indices.len() >= free_lanes {
                break;
            }
            let r = &q[idx];
            if left(r) {
                continue;
            }
            if r.slice.is_some()
                || has_anchor_hints(&r.prompt_hints)
                || r.max_new == 0
                || r.ids.len() > BATCH_ADMIT_MAX_TOKENS
                || total_tokens + r.ids.len() > BATCH_ADMIT_MAX_TOKENS
                || reusable_prefix_len(&r.ids) > 0
            {
                break;
            }
            total_tokens += r.ids.len();
            indices.push(idx);
        }
    } else {
        // The run of admissible requests at the front (a blocker ends it); within it a person's chat goes
        // before batch requests that arrived first.
        let mut order: Vec<usize> = Vec::new();
        for (idx, r) in q.iter().enumerate() {
            if left(r) {
                continue;
            }
            if kind(r, ctx) != Kind::Lane
                || r.slice.is_some()
                || has_anchor_hints(&r.prompt_hints)
                || r.max_new == 0
                || r.ids.len() > BATCH_ADMIT_MAX_TOKENS
                || total_tokens + r.ids.len() > BATCH_ADMIT_MAX_TOKENS
                || reusable_prefix_len(&r.ids) > 0
            {
                break;
            }
            total_tokens += r.ids.len();
            order.push(idx);
        }
        order.sort_by_key(|&i| (q[i].batch, i));
        indices.extend(order.into_iter().take(free_lanes));
    }
    if indices.len() < 2 {
        return None;
    }
    // Remove in descending index order, then restore selection order.
    let mut indexed_order: Vec<(usize, usize)> = indices.into_iter().enumerate().collect();
    indexed_order.sort_by(|a, b| b.1.cmp(&a.1));
    let mut taken: Vec<(usize, QueuedGenReq)> = Vec::with_capacity(indexed_order.len());
    for (ord, idx) in indexed_order {
        taken.push((ord, q.remove(idx).expect("valid index")));
    }
    taken.sort_by_key(|(ord, _)| *ord);
    Some(taken.into_iter().map(|(_, item)| item).collect())
}

/// `steps_aside` for `item`, which has written `written` tokens in this segment. Asked after every token.
pub(crate) fn single_steps_aside(item: &QueuedGenReq, written: usize, ctx: usize, queue: &Mutex<VecDeque<QueuedGenReq>>) -> bool {
    let next = queue.lock().unwrap().iter().find(|r| !left(r)).map_or(Kind::Nobody, |r| kind(r, ctx));
    steps_aside(item.ids.len() + written, ctx, item.max_new - written, next)
}

/// A request in a lane.
struct Running {
    lane: usize,
    item: QueuedGenReq,
    seg: Segment,
    /// The reply is complete, or nobody reads it any more.
    over: bool,
}

impl Running {
    /// Send one token to the client. `false` ends the reply.
    fn take(&mut self, t: u32) -> bool {
        if self.over || self.item.stops.contains(&t) || self.item.cancel.load(Ordering::Acquire) {
            self.over = true;
            return false;
        }
        self.seg.wrote(t);
        if self.item.tx.send(t).is_err() {
            self.item.cancel.store(true, Ordering::Release);
            self.over = true;
        } else if self.seg.toks.len() >= self.item.max_new {
            self.over = true;
        }
        !self.over
    }

    fn finish(self) {
        self.item.log_done(&self.seg);
    }
}

/// The requests in lanes. Lives as long as the queue is drained; empty while a request runs on the single path, unless
/// that is `Kind::LastRows`.
#[derive(Default)]
pub(crate) struct Lanes {
    running: Vec<Running>,
    /// Replies that go on outside their lane: to the front of the queue at the next chance.
    back: Vec<QueuedGenReq>,
    /// Replies ejected due to `Why::Memory` while other lanes still run: they alternate bounded
    /// single-path slices (`MEM_ALONE_SLICE` tokens, reusing the unbanked live KV buffer) with
    /// `MEM_ALONE_ROUNDS` lane rounds so neither they nor the running lanes freeze mid-reply.
    mem_alone: VecDeque<QueuedGenReq>,
    /// Lane rounds run since the last slice of `mem_alone`.
    mem_rounds: usize,
    /// Set by `lanes::run` when the front of `mem_alone` is due for its next single-path slice.
    mem_due: bool,
    /// Rounds that the only lane has run alone.
    lone_rounds: usize,
    /// When a decision last had the engine, and for how long.
    decision: Option<(Instant, Duration)>,
    /// With `LUNATIC_LOG_SPEC`: the engine's counters when the first lane began.
    began: Option<(Instant, LaneTotals)>,
}

impl Drop for Lanes {
    /// Not empty only after a panic, here or in a decision.
    fn drop(&mut self) {
        let cut_short = self
            .running
            .iter()
            .filter(|r| !r.over)
            .map(|r| &r.item)
            .chain(&self.back)
            .chain(&self.mem_alone);
        cut_short.for_each(|item| crate::set_gen_error(&item.error_out, crate::CUT_SHORT));
    }
}

impl Lanes {
    pub fn is_empty(&self) -> bool {
        self.running.is_empty()
    }

    pub fn has_pending(&self) -> bool {
        !self.running.is_empty() || !self.mem_alone.is_empty()
    }

    /// Take the `Why::Memory` reply that `lanes::run` scheduled for a single-path slice now.
    pub fn take_due_mem_alone(&mut self) -> Option<QueuedGenReq> {
        if self.mem_due {
            self.mem_due = false;
            self.mem_alone.pop_front()
        } else {
            None
        }
    }

    /// Return a `Why::Memory` reply after it finished its single-path slice so lanes get their turn next.
    pub fn return_mem_alone(&mut self, item: QueuedGenReq) {
        self.mem_rounds = 0;
        self.mem_alone.push_front(item);
    }

    /// Whether `item` may not run on the single path now: only a reply that ends at once may, while lanes wait.
    pub fn must_go_first(&self, item: &QueuedGenReq, ctx: usize) -> bool {
        !self.running.is_empty() && kind(item, ctx) != Kind::LastRows
    }

    /// The reply of `r` goes on as a new request; without lanes if `alone`.
    fn go_on(&mut self, r: Running, alone: bool) {
        if r.over {
            return r.finish();
        }
        let mut item = r.item;
        item.step_aside(&r.seg, false);
        item.alone |= alone;
        self.back.push(item);
    }

    /// A reply ejected by `Why::Memory`: if other lanes still run, schedule it for interleaved
    /// single-path slices instead of freezing it at the front of the queue until all lanes finish.
    fn go_on_memory(&mut self, r: Running) {
        if r.over {
            return r.finish();
        }
        let mut item = r.item;
        item.step_aside(&r.seg, false);
        item.alone = true;
        if self.running.is_empty() {
            self.back.push(item);
        } else {
            if self.mem_alone.is_empty() {
                // Run its first slice immediately while its live KV (for `Admission::Alone`) or bank is warm.
                self.mem_rounds = MEM_ALONE_ROUNDS;
            }
            self.mem_alone.push_back(item);
        }
    }

    /// The engine drops lanes without a word when a commit fails or a prompt with images resets it.
    fn find_dropped(&mut self, q4: &Qwen4Gpu) {
        for i in (0..self.running.len()).rev() {
            if !q4.lane_is_running(self.running[i].lane) {
                let r = self.running.remove(i);
                self.go_on(r, false);
            }
        }
    }

    /// End the lanes whose clients have left.
    fn end_deserted(&mut self, q4: &mut Qwen4Gpu, gpu: &vk::Gpu) {
        for i in (0..self.running.len()).rev() {
            if left(&self.running[i].item) {
                let mut r = self.running.remove(i);
                r.over = true;
                if let Err(e) = q4.lane_end(gpu, r.lane) {
                    lane_error("ending a lane", &e);
                }
                r.finish();
            }
        }
        self.find_dropped(q4);
    }

    fn round(&mut self, q4: &mut Qwen4Gpu, gpu: &vk::Gpu, sc: Option<&sidecar::Sidecar>) {
        self.end_deserted(q4, gpu);
        if self.running.is_empty() {
            return;
        }
        self.lone_rounds = if self.running.len() == 1 { self.lone_rounds + 1 } else { 0 };
        let running = &mut self.running;
        let ended = q4.lanes_round(gpu, sc, &mut |lane, t| running.iter_mut().find(|r| r.lane == lane).is_some_and(|r| r.take(t)));
        match ended {
            Ok(ended) => {
                for (lane, end) in ended {
                    let Some(i) = self.running.iter().position(|r| r.lane == lane) else { continue };
                    let r = self.running.remove(i);
                    match end {
                        LaneEnd::Stopped | LaneEnd::Length => r.finish(),
                        LaneEnd::Alone(Why::Memory) => self.go_on_memory(r),
                        LaneEnd::Alone(why) => self.go_on(r, why != Why::ContextEnd),
                    }
                }
                self.find_dropped(q4);
                if !self.mem_alone.is_empty() {
                    self.mem_rounds = self.mem_rounds.saturating_add(1);
                }
            }
            Err(e) => {
                // All lanes are gone. Whatever is wrong shows again on the single path, which reports it to the client.
                lane_error("a round", &e);
                for r in std::mem::take(&mut self.running) {
                    self.go_on(r, true);
                }
            }
        }
    }

    fn admit(&mut self, eng: &mut Engine, mut item: QueuedGenReq, queue: &Mutex<VecDeque<QueuedGenReq>>, prefetch_next: &[Vec<u32>]) {
        let max_len = eng.max_model_len as usize;
        let max_lanes = eng.lanes();
        let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, n_draft), gpu, sc, .. } = &mut eng.backend else {
            unreachable!("only Qwen4 has lanes")
        };
        let (gpu, sc) = (&*gpu, sc.as_ref());
        // Pre-fault queued concurrent prompts' mmap PLE pages asynchronously while this request prefills on GPU.
        for next_ids in prefetch_next {
            q4.prefetch_mmap_ple(next_ids, 512);
        }
        if self.running.is_empty() {
            for lane in 0..q4.max_lanes() {
                if let Err(e) = q4.lane_end(gpu, lane) {
                    lane_error("ending a stray lane", &e);
                }
            }
            if let Err(e) = q4.lanes_prepare(gpu) {
                eprintln!("lunatic: cannot decode several requests at once, so they take turns: {e:#}");
                q4.give_up_lanes();
                self.back.push(item);
                return;
            }
            self.began = std::env::var("LUNATIC_LOG_SPEC").is_ok().then(|| (Instant::now(), q4.lane_totals()));
        }

        item.park = None;
        let views = crate::shadow_views_for(&eng.tok, &item.ids, &item.shadow_views);
        q4.set_prompt_hints(item.prompt_hints.clone());
        q4.set_cancel_flag(Some(item.cancel.clone()));
        let _cancel_scope = cancel::scope(item.cancel.clone());
        let mut seg = Segment::start();
        let mut first_emitted = false;
        let mut early_over = false;
        let tok_ref = &eng.tok;
        let req = LaneRequest {
            prompt: &item.ids,
            max_new: item.max_new.min(max_len),
            n_draft: *n_draft,
            sample: item.sample.as_ref().map(|(c, s)| (c, *s)),
            prediction: item.prediction_tokens.as_deref(),
            shadow_views: &views,
        };
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum AdmitYield {
            AsideOrSingle,
            ShortChat,
        }
        let already_short_yielded = item.short_yielded;
        let mut yielded: Option<AdmitYield> = None;
        // Lanes and the newcomer's prompt take turns of the same length.
        let mut chunk = Instant::now();
        let mut on_first = |q4: &Qwen4Gpu, t: u32, cached: usize| -> bool {
            first_emitted = true;
            seg.cached = cached;
            if item.slice.is_none() {
                // Before the first token: streams report it at their start.
                crate::publish_cached_out(item.cached_out.as_deref(), cached);
                crate::publish_prefix_report(tok_ref, q4.last_prefix_report().clone(), &item.prefix_report_out);
            }
            if early_over || item.stops.contains(&t) || item.cancel.load(Ordering::Acquire) {
                early_over = true;
                return false;
            }
            seg.wrote(t);
            if item.tx.send(t).is_err() {
                item.cancel.store(true, Ordering::Release);
                early_over = true;
            } else if seg.toks.len() >= item.max_new {
                early_over = true;
            }
            !early_over
        };
        let admitted = q4.lane_admit_with_first(
            gpu,
            sc,
            &req,
            &mut |q4| {
                let (took, t) = (chunk.elapsed(), Instant::now());
                while !self.running.is_empty() && t.elapsed() < took {
                    self.round(q4, gpu, sc);
                }
                chunk = Instant::now();
                if left(&item) {
                    return Ok(false);
                }
                let (since, last_took) = self.decision.map_or((Duration::MAX, Duration::ZERO), |(t, took)| (t.elapsed(), took));
                let aside_due = decision_is_due(crate::ASIDE.waiting(), since, last_took);
                let need_single = !self.mem_alone.is_empty()
                    || self.back.iter().any(|r| kind(r, max_len) == Kind::LastRows);
                let short_waiter = !already_short_yielded && {
                    let q = queue.lock().unwrap();
                    let mut found = false;
                    for r in q.iter() {
                        if left(r) {
                            continue;
                        }
                        // Never admit a request past a `Kind::Alone` waiter.
                        if kind(r, max_len) != Kind::Lane {
                            break;
                        }
                        // An interactive prefill does not give way to a batch request; the queue would only
                        // put the interactive one first again.
                        if (item.batch || !r.batch)
                            && r.ids.len() < item.ids.len()
                            && (self.running.len() + 1 < max_lanes || r.ids.len().saturating_mul(2) <= item.ids.len())
                        {
                            found = true;
                            break;
                        }
                    }
                    found
                };
                if aside_due || need_single || short_waiter {
                    // Persist chunks prefilled so far so the next admit resumes with zero wasted work.
                    let _ = q4.save_prefix_ckpt(gpu, false);
                    yielded = Some(if aside_due || need_single {
                        AdmitYield::AsideOrSingle
                    } else {
                        AdmitYield::ShortChat
                    });
                    return Ok(false);
                }
                Ok(true)
            },
            &mut on_first,
        );
        drop(on_first);
        q4.set_cancel_flag(None);
        self.lone_rounds = 0;
        match admitted {
            Ok(a) => {
                let mut r = Running { lane: usize::MAX, item, seg, over: early_over };
                if !first_emitted {
                    r.seg.cached = a.cached_tokens;
                    if r.item.slice.is_none() {
                        // Before the first token: streams report it at their start.
                        crate::publish_cached_out(r.item.cached_out.as_deref(), a.cached_tokens);
                        crate::publish_prefix_report(&eng.tok, q4.last_prefix_report().clone(), &r.item.prefix_report_out);
                    }
                    if let Some(t) = a.first {
                        r.take(t);
                    }
                }
                match a.outcome {
                    Admission::Lane(lane) if r.over => {
                        if let Err(e) = q4.lane_end(gpu, lane) {
                            lane_error("ending a lane", &e);
                        }
                        r.finish();
                    }
                    Admission::Lane(lane) => {
                        q4.set_lane_stops(lane, &r.item.stops);
                        r.lane = lane;
                        self.running.push(r);
                    }
                    Admission::Done => {
                        r.over = true;
                        r.finish();
                    }
                    Admission::Alone(Why::Memory) => self.go_on_memory(r),
                    Admission::Alone(_) => self.go_on(r, true),
                }
            }
            Err(_) if yielded.is_some() => {
                match yielded.unwrap() {
                    AdmitYield::AsideOrSingle => {
                        queue.lock().unwrap().push_front(item);
                    }
                    AdmitYield::ShortChat => {
                        item.short_yielded = true;
                        let mut q = queue.lock().unwrap();
                        let mut pos = 0usize;
                        while pos < q.len() {
                            let r = &q[pos];
                            if left(r) {
                                pos += 1;
                                continue;
                            }
                            if kind(r, max_len) != Kind::Lane
                                || !(item.batch || !r.batch)
                                || r.ids.len() >= item.ids.len()
                            {
                                break;
                            }
                            pos += 1;
                        }
                        q.insert(pos, item);
                    }
                }
            }
            Err(_) if left(&item) => {
                item.log_done(&seg);
            }
            Err(e) => {
                lane_error("admitting a request", &e);
                if first_emitted && !early_over {
                    item.step_aside(&seg, false);
                }
                if !early_over {
                    item.alone = true;
                    self.back.push(item);
                } else {
                    item.log_done(&seg);
                }
            }
        }
        self.find_dropped(q4);
    }

    fn admit_batch(&mut self, eng: &mut Engine, mut items: Vec<QueuedGenReq>) {
        let max_len = eng.max_model_len as usize;
        let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, n_draft), gpu, sc, .. } = &mut eng.backend else {
            unreachable!("only Qwen4 has lanes")
        };
        let (gpu, sc) = (&*gpu, sc.as_ref());
        if self.running.is_empty() {
            for lane in 0..q4.max_lanes() {
                if let Err(e) = q4.lane_end(gpu, lane) {
                    lane_error("ending a stray lane", &e);
                }
            }
            if let Err(e) = q4.lanes_prepare(gpu) {
                eprintln!("lunatic: cannot decode several requests at once, so they take turns: {e:#}");
                q4.give_up_lanes();
                self.back.extend(items);
                return;
            }
            self.began = std::env::var("LUNATIC_LOG_SPEC").is_ok().then(|| (Instant::now(), q4.lane_totals()));
        }

        for item in &mut items {
            item.park = None;
        }
        let views_list: Vec<_> = items
            .iter()
            .map(|item| crate::shadow_views_for(&eng.tok, &item.ids, &item.shadow_views))
            .collect();
        let cancels: Vec<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>> =
            items.iter().map(|item| Some(item.cancel.clone())).collect();
        let reqs: Vec<LaneRequest<'_>> = items
            .iter()
            .zip(&views_list)
            .map(|(item, views)| LaneRequest {
                prompt: &item.ids,
                max_new: item.max_new.min(max_len),
                n_draft: *n_draft,
                sample: item.sample.as_ref().map(|(c, s)| (c, *s)),
                prediction: item.prediction_tokens.as_deref(),
                shadow_views: views,
            })
            .collect();

        let mut states: Vec<(Segment, bool, bool)> = (0..items.len()).map(|_| (Segment::start(), false, false)).collect();
        let tok_ref = &eng.tok;
        let outcomes = q4.lanes_admit_batch(gpu, sc, &reqs, &cancels, &mut |idx, q4, t, cached| {
            let item = &items[idx];
            let (seg, first_emitted, early_over) = &mut states[idx];
            *first_emitted = true;
            seg.cached = cached;
            if item.slice.is_none() {
                crate::publish_cached_out(item.cached_out.as_deref(), cached);
                crate::publish_prefix_report(tok_ref, q4.last_prefix_report().clone(), &item.prefix_report_out);
            }
            if *early_over || item.stops.contains(&t) || item.cancel.load(Ordering::Acquire) {
                *early_over = true;
                return false;
            }
            seg.wrote(t);
            if item.tx.send(t).is_err() {
                item.cancel.store(true, Ordering::Release);
                *early_over = true;
            } else if seg.toks.len() >= item.max_new {
                *early_over = true;
            }
            !*early_over
        });
        drop(reqs);
        drop(views_list);

        self.lone_rounds = 0;
        let mut mem_alone_pending: Vec<Running> = Vec::new();
        for ((mut item, (seg, first_emitted, early_over)), admitted) in
            items.into_iter().zip(states).zip(outcomes)
        {
            match admitted {
                Ok(a) => {
                    if !first_emitted && matches!(a.outcome, Admission::Alone(Why::AllLanesTaken)) {
                        // Never ran in this batch: requeue cleanly without publishing another item's
                        // `last_prefix_report` or marking `slice` started.
                        self.back.push(item);
                        continue;
                    }
                    let mut r = Running { lane: usize::MAX, item, seg, over: early_over };
                    if !first_emitted {
                        r.seg.cached = a.cached_tokens;
                        if r.item.slice.is_none() {
                            crate::publish_cached_out(r.item.cached_out.as_deref(), a.cached_tokens);
                            crate::publish_prefix_report(&eng.tok, q4.last_prefix_report().clone(), &r.item.prefix_report_out);
                        }
                        if let Some(t) = a.first {
                            r.take(t);
                        }
                    }
                    match a.outcome {
                        Admission::Lane(lane) if r.over => {
                            if let Err(e) = q4.lane_end(gpu, lane) {
                                lane_error("ending a lane", &e);
                            }
                            r.finish();
                        }
                        Admission::Lane(lane) => {
                            q4.set_lane_stops(lane, &r.item.stops);
                            r.lane = lane;
                            self.running.push(r);
                        }
                        Admission::Done => {
                            r.over = true;
                            r.finish();
                        }
                        Admission::Alone(Why::Memory) => mem_alone_pending.push(r),
                        Admission::Alone(_) => self.go_on(r, true),
                    }
                }
                Err(_) if left(&item) => {
                    item.log_done(&seg);
                }
                Err(e) => {
                    lane_error("admitting a request", &e);
                    if first_emitted && !early_over {
                        item.step_aside(&seg, false);
                    }
                    if !early_over {
                        item.alone = true;
                        self.back.push(item);
                    } else {
                        item.log_done(&seg);
                    }
                }
            }
        }
        for r in mem_alone_pending {
            self.go_on_memory(r);
        }
        self.find_dropped(q4);
    }

    /// Send the only lane back to the single path.
    fn step_out(&mut self, eng: &mut Engine) {
        let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), gpu, .. } = &mut eng.backend else { return };
        for r in std::mem::take(&mut self.running) {
            if let Err(e) = q4.lane_end(gpu, r.lane) {
                lane_error("ending a lane", &e);
            }
            self.go_on(r, false);
        }
    }

    /// Put the replies that go on outside their lane at the front of the queue, the oldest first.
    fn requeue(&mut self, queue: &mut VecDeque<QueuedGenReq>, ctx: usize) {
        self.back.sort_by_key(|r| (kind(r, ctx) != Kind::LastRows, r.enqueued_at));
        for item in self.back.drain(..).rev() {
            queue.push_front(item);
        }
    }

    fn log(&mut self, q4: &Qwen4Gpu) {
        let Some((t, was)) = self.began.take() else { return };
        let (now, secs) = (q4.lane_totals(), t.elapsed().as_secs_f64());
        let n = (now.rounds - was.rounds).max(1) as f64;
        eprintln!(
            "lunatic: lanes {secs:.2}s rounds={} round_ms={:.1} (draft {:.1} [gpu {:.1}], pass {:.1} [gpu {:.1}]) lanes={:.2} rows={:.1} tokens={:.1} outside_rounds={:.2}s",
            now.rounds - was.rounds,
            1e3 * (now.round_secs - was.round_secs) / n,
            1e3 * (now.draft_secs - was.draft_secs) / n,
            1e3 * (now.draft_gpu_secs - was.draft_gpu_secs) / n,
            1e3 * (now.pass_secs - was.pass_secs) / n,
            1e3 * (now.pass_gpu_secs - was.pass_gpu_secs) / n,
            (now.turns - was.turns) as f64 / n,
            (now.rows - was.rows) as f64 / n,
            (now.tokens - was.tokens) as f64 / n,
            secs - (now.round_secs - was.round_secs),
        );
    }
}

fn lane_error(what: &str, e: &anyhow::Error) {
    eprintln!("lunatic: {what} failed, so its requests go on alone: {e:#}");
    crate::exit_if_device_lost(e);
}

/// Serve with lanes until the single path is to serve the queue's next request, or nobody waits. `None`: a decision
/// panicked with the engine.
pub(crate) fn run<'a>(
    engine: &'a SharedEngine,
    mut eng: MutexGuard<'a, Engine>,
    queue: &Mutex<VecDeque<QueuedGenReq>>,
    set: &mut Lanes,
    sjf: bool,
) -> Option<MutexGuard<'a, Engine>> {
    let ctx = eng.max_model_len as usize;
    if let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), .. } = &eng.backend {
        set.find_dropped(q4); // by what ran on the single path meanwhile
    }
    loop {
        // Prune cancelled/disconnected `Why::Memory` continuations before scheduling.
        let mut i = 0;
        while i < set.mem_alone.len() {
            if left(&set.mem_alone[i]) {
                let gone = set.mem_alone.remove(i).unwrap();
                gone.log_done(&Segment::start());
                if i == 0 && !set.mem_alone.is_empty() {
                    set.mem_rounds = MEM_ALONE_ROUNDS;
                }
            } else {
                i += 1;
            }
        }
        if set.running.is_empty() && !set.mem_alone.is_empty() {
            set.back.extend(set.mem_alone.drain(..));
            set.mem_rounds = 0;
            set.mem_due = false;
        }
        let (next, item, batch, prefetch_next) = {
            let mut q = queue.lock().unwrap();
            set.requeue(&mut q, ctx);
            for line in crate::prune_gone_lines(&mut q, crate::unix_ms()) {
                eprintln!("{line}");
            }
            let at = |i: usize| q.get(i).map_or(Kind::Nobody, |r| kind(r, ctx));
            let first = at(0);
            if !set.running.is_empty() && !set.mem_alone.is_empty() {
                if first == Kind::LastRows {
                    (Move::Leave, None, Vec::new(), Vec::new())
                } else if set.mem_rounds >= MEM_ALONE_ROUNDS {
                    set.mem_due = true;
                    (Move::Leave, None, Vec::new(), Vec::new())
                } else {
                    (Move::Round, None, Vec::new(), Vec::new())
                }
            } else {
                let lone = (set.lone_rounds, set.running.first().map_or(0, |r| r.item.max_new - r.seg.toks.len()));
                let next = next_move(set.running.len(), eng.lanes(), first, at(1), lone);
                let (item, batch, prefetch_next) = if next == Move::Admit {
                    let free_lanes = eng.lanes().saturating_sub(set.running.len());
                    if let Some(batch) = collect_batch_admits(&mut q, ctx, free_lanes, sjf, |ids| eng.reusable_prefix_len(ids)) {
                        (None, batch, Vec::new())
                    } else {
                        // Shortest first only among requests that have not begun, and never past one that lanes don't take.
                        let i = if sjf && q.iter().all(|r| r.slice.is_none() && kind(r, ctx) == Kind::Lane) {
                            crate::sjf_index(&eng, &q).unwrap_or(0)
                        } else {
                            // FIFO: a person's chat goes before batch requests that arrived first, but never past
                            // a request the lanes cannot take.
                            let run = q
                                .iter()
                                .position(|r| r.slice.is_some() || kind(r, ctx) != Kind::Lane)
                                .unwrap_or(q.len());
                            let batch: Vec<bool> = q.iter().take(run).map(|r| r.batch).collect();
                            crate::first_interactive(&batch).unwrap_or(0)
                        };
                        let item = q.remove(i);
                        let slots_left = eng.lanes().saturating_sub(set.running.len() + 1);
                        let mut pref = Vec::with_capacity(slots_left);
                        if slots_left > 0 {
                            for r in q.iter() {
                                if pref.len() >= slots_left {
                                    break;
                                }
                                if left(r) {
                                    continue;
                                }
                                if kind(r, ctx) != Kind::Lane {
                                    break;
                                }
                                pref.push(r.ids[..r.ids.len().min(512)].to_vec());
                            }
                        }
                        (item, Vec::new(), pref)
                    }
                } else {
                    (None, Vec::new(), Vec::new())
                };
                (next, item, batch, prefetch_next)
            }
        };
        match next {
            Move::Admit if !batch.is_empty() => set.admit_batch(&mut eng, batch),
            Move::Admit => set.admit(&mut eng, item.expect("someone waits"), queue, &prefetch_next),
            Move::StepOut => set.step_out(&mut eng),
            Move::Round => {
                let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), gpu, sc, .. } = &mut eng.backend else { return Some(eng) };
                set.round(q4, gpu, sc.as_ref());
            }
            Move::Leave => {
                if let (true, Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), .. }) = (set.is_empty(), &eng.backend) {
                    set.log(q4);
                }
                return Some(eng);
            }
        }
        let (since, took) = set.decision.map_or((Duration::MAX, Duration::ZERO), |(t, took)| (t.elapsed(), took));
        if decision_is_due(crate::ASIDE.waiting(), since, took) {
            let t = Instant::now();
            drop(eng);
            crate::ASIDE.let_one_in();
            eng = match engine.lock() {
                Ok(eng) => eng,
                Err(_) => return None,
            };
            set.decision = Some((Instant::now(), t.elapsed()));
            if let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), .. } = &eng.backend {
                set.find_dropped(q4);
            }
        }
    }
}

#[cfg(test)]
#[path = "lanes_tests.rs"]
mod tests;
