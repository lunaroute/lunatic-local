//! Up to four conversations decoded together ("lanes"), on Macs with matrix units (M5+).
//!
//! One pass of the target verifies up to 16 rows, 4 or 8 for each lane. The steps that treat every row alike run once,
//! over all rows. Those that read or write a conversation's state (`state_steps`) run once per lane on its part of the
//! row buffers, side by side. `Gpu::submit_runs` puts the parts together from one recording for each number of rows and
//! one for each lane, width and first row.
//!
//! A lane decodes in the history bank that its prompt was saved to: its rows from `bank.tokens.len()` on belong to the
//! lane, the ones before stay as they are, so other requests may resume from them. While it runs, nothing else writes to
//! that bank, resizes or empties it (`lane_owns`). Its other state (recurrent, index ring, the drafter's rings) lies in
//! buffers of the lane. The live buffers serve prompts: `lane_admit` prefills there and copies the state over.
//!
//! What a round accepts is committed by the next one, in the same submission as its drafts, and until then waits in the
//! row buffers. So whatever else runs the target must call `flush_lanes` first; restoring a prefix and
//! `eval_logits_batch` do.
//!
//! Use: `new_with_lanes`, then `lane_admit` for each request and `lanes_round` until all have ended.

use super::*;
use crate::qwen4_dflash2_lanes::{LaneCommit, LaneDraft, LaneDraftAnchor, PendingLanesDraft};
use crate::qwen4_spec::{lane_slot_widths, share_rows_calibrated, LanePassCosts, LookupAcceptance, LookupAgreement, LookupOutcome};
use std::collections::HashMap;
use std::time::Instant;
use vk::Run;

pub const MAX_LANES: usize = crate::qwen4_dflash2_lanes::MAX_LANES;
/// Most rows of a pass.
pub(super) const PASS_ROWS: usize = kernels::qwen4::VERIFY_NAX_TOKENS as usize;
/// Rows of the recorded passes (multiples of 4 up to `PASS_ROWS = 32`).
pub(super) const PASS_WIDTHS: [u32; 8] = [4, 8, 12, 16, 20, 24, 28, 32];
/// Tokens of a prefill chunk while lanes wait for it: about 0.4 s on an M5 Pro.
const SHARED_CHUNK: usize = 1024;

/// A pass's steps that treat all rows alike. Before step `cuts[i]` go the lanes' steps of `LaneLayer` i.
pub(super) struct Pass {
    pub cmd: RecordedCmd,
    pub cuts: Vec<usize>,
    /// `(cut_count, step_idx)` right before the first block that reads `i_ple_emb`, if block 0 does not.
    /// Splitting `runs` here lets `pass_for_lanes` run layers `0..first_ple` asynchronously on GPU while
    /// CPU `PleTable::gather_into` + `i_ple_emb` upload run in parallel.
    pub pre_ple: Option<(usize, u32)>,
    /// Per-step category label for `profile_lanes_pass`.
    pub step_tags: Vec<&'static str>,
    /// `(cut_end, step_end)` after each transformer block `0..n_layer`.
    pub layer_ends: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassSeg {
    Stateless(u32, u32),
    Cut(usize),
}

/// Split a lane pass (`cuts`, `n_steps`) into `(pre, post)` segments around `pre_ple = Some((pre_cuts, pre_step))`.
/// When `pre_ple` is `None` (or empty), `pre` is empty and `post` holds the full pass.
fn pass_segments(cuts: &[usize], n_steps: u32, pre_ple: Option<(usize, u32)>) -> (Vec<PassSeg>, Vec<PassSeg>) {
    let mut pre = Vec::new();
    let mut post = Vec::new();
    let (split_cuts, split_step) = match pre_ple {
        Some((c, s))
            if c <= cuts.len()
                && s <= n_steps
                && (c > 0 || s > 0)
                && (c < cuts.len() || s < n_steps)
                && (c == 0 || cuts[c - 1] as u32 <= s)
                && (c == cuts.len() || s <= cuts[c] as u32) =>
        {
            (c, s)
        }
        _ => (0, 0),
    };
    let mut from = 0u32;
    if split_cuts > 0 || split_step > 0 {
        for (c, &cut) in cuts[..split_cuts].iter().enumerate() {
            let cut_u32 = cut as u32;
            if cut_u32 > from {
                pre.push(PassSeg::Stateless(from, cut_u32 - from));
            }
            pre.push(PassSeg::Cut(c));
            from = cut_u32;
        }
        if split_step > from {
            pre.push(PassSeg::Stateless(from, split_step - from));
        }
        from = split_step;
    }
    for (rel_c, &cut) in cuts[split_cuts..].iter().enumerate() {
        let c = split_cuts + rel_c;
        let cut_u32 = cut as u32;
        if cut_u32 > from {
            post.push(PassSeg::Stateless(from, cut_u32 - from));
        }
        post.push(PassSeg::Cut(c));
        from = cut_u32;
    }
    if n_steps > from {
        post.push(PassSeg::Stateless(from, n_steps - from));
    }
    (pre, post)
}

fn build_runs_from_segs<'a>(pass: &'a Pass, recs: &[&'a Recording], segs: &[PassSeg]) -> Vec<Run<'a>> {
    let mut runs = Vec::new();
    for &seg in segs {
        match seg {
            PassSeg::Stateless(first, count) => {
                runs.push(Run { cmd: &pass.cmd, first, count, barrier: true });
            }
            PassSeg::Cut(c) => {
                let lanes: Vec<_> = recs.iter().map(|r| (&r.cmd, &r.cuts[c][..])).collect();
                side_by_side(&lanes, &mut runs);
            }
        }
    }
    runs
}

/// Indices into `keep` of the pass's scratch, all with a row for each token.
pub(super) struct RowBufs {
    pub res_hc: usize,
    pub ple_normed: usize,
    pub ple_gated: usize,
    pub qkvz: Vec<usize>,
    pub ba: Vec<usize>,
    pub qkv_silu: usize,
    pub gb: usize,
    pub delta_out: usize,
    pub attn_q8: usize,
    pub attn_sa: usize,
    pub q_gate: usize,
    pub k_in: usize,
    pub v_in: usize,
    pub q_buf: usize,
    pub gate_buf: usize,
    pub idx_q: usize,
    pub idx_k: usize,
    pub idx_scores: usize,
    pub idx_sel: usize,
    pub part_o: usize,
    pub part_ml: usize,
    pub dummy: usize,
    /// One word: bit t says that row t is in use.
    pub used: usize,
}

/// Weights (indices into `keep`) of the steps that touch a conversation's state, in the order of the pass.
enum LaneLayer {
    Ple(usize),
    Gdn(u32, [usize; 4], bool),
    Qsa { idx: u32, qk_norms: usize, idx_norms: usize, wht128: bool },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    /// `short`: attention reads the whole context, so nothing is chosen from the index.
    Verify { short: bool },
    Commit,
}

/// Steps that may run side by side: the first and how many.
type Phase = (u32, u32);

struct Recording {
    cmd: RecordedCmd,
    /// For each cut of the pass its phases, one after the other. A commit has one "cut".
    cuts: Vec<Vec<Phase>>,
    /// Per-step category label for `profile_lanes_pass`.
    step_tags: Vec<&'static str>,
}

/// A lane's own state, in the layout of the live one.
struct LaneBufs {
    frame: Buf,
    gdn_state: Buf,
    gdn_conv: Buf,
    ple_conv: Buf,
    idx_raw: Buf,
}

/// Rows of the last pass that wait for their commit.
#[derive(Clone, Copy)]
struct Pending {
    first: usize,
    width: usize,
    n: usize,
    /// The accepted rows, four bits each (up to 16 nibbles across `frame[12]` and `frame[15]`),
    /// if they aren't the first ones.
    path: Option<u64>,
    start: u32,
}

struct Lane {
    bank: usize,
    /// The conversation as far as it went through the target. The bank and the state hold it once `pending` is committed.
    toks: Vec<u32>,
    /// Emitted, but not yet through the target.
    next: u32,
    pending: Option<Pending>,
    /// `PrefixSlot::df2_from`.
    df2_from: usize,
    prompt_len: usize,
    left: usize,
    drafting: bool,
    in_think: bool,
    sample: Option<(SampleCfg, Rng)>,
    draft_rng: Option<Rng>,
    burst: ShadowBurstDrafter,
    policy: DraftPolicy,
    stops: Vec<u32>,
    need_exact_rewind: bool,
}

enum PendingAsyncLaneDraft {
    Legacy {
        pend: PendingLanesDraft,
        /// Ordered `(lane, anchor_tok, ctx_pos)` for every lane submitted in `pend`.
        anchors: Vec<(usize, u32, u32)>,
    },
    DecodeAhead {
        tail_ticket: vk::GpuCmdTicket,
        head_ticket: Option<vk::GpuCmdTicket>,
        needs_head: bool,
        /// Ordered `(lane, anchor_tok, ctx_pos)` for each GPU draft slot `0..n`.
        anchors: Vec<(usize, u32, u32)>,
        deferred_observed: Vec<u32>,
    },
}

pub(super) struct Lanes {
    n: usize,
    shape: StateShape,
    rows: RowBufs,
    layers: Vec<LaneLayer>,
    passes: Vec<Pass>,
    /// Allocated by the first `lanes_prepare`.
    bufs: Vec<LaneBufs>,
    /// Keyed by `(bank_idx, kind, width, first)` so recordings survive across requests on warm banks.
    /// Entries referencing bank `bi` are dropped by `drop_bank_recordings` before `replace_bank_storage` replaces `kv`/`pool`.
    recordings: Vec<HashMap<(usize, Kind, usize, usize), Recording>>,
    /// Contiguous backing buffers for `bufs[lane].{gdn_state, gdn_conv, ple_conv}` (enables 1-pass segmented cold-lane prefill).
    /// Declared after `bufs` and `recordings` so subviews and recorded commands drop before their backing allocations.
    gdn_state_all: Option<Buf>,
    gdn_conv_all: Option<Buf>,
    ple_conv_all: Option<Buf>,
    lanes: Vec<Option<Lane>>,
    /// Greedy (`[0]`) and sampled (`[1]`) multi-lane pass cost models.
    pass_costs: [LanePassCosts; 2],
    // The newcomer owns the live slot while other lanes run between its prefill chunks.
    prefill_paused: bool,
    pending_draft: Option<PendingAsyncLaneDraft>,
    /// Tokens whose DFlash-2 shortlist observation was deferred while a `DecodeAhead` draft tail ran
    /// and later drained before `draft_for_lanes` could observe them (e.g. lane arrival/eviction/bank grow).
    pending_observe: Vec<u32>,
    totals: LaneTotals,
}

/// A request for `lane_admit`; the fields mean what `generate_stream_spec`'s arguments do.
#[derive(Clone, Copy)]
pub struct LaneRequest<'a> {
    /// The whole prompt: `lane_admit` restores what it can of it.
    pub prompt: &'a [u32],
    pub max_new: usize,
    /// 0: no drafts.
    pub n_draft: usize,
    pub sample: Option<(&'a SampleCfg, u64)>,
    pub prediction: Option<&'a [u32]>,
    pub shadow_views: &'a [Vec<u32>],
}

pub struct Admitted {
    /// The reply's first token. The caller streams it, and calls `lane_end` if it ends the reply.
    pub first: Option<u32>,
    pub cached_tokens: usize,
    pub outcome: Admission,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// Runs in this lane from the next round on.
    Lane(usize),
    /// `max_new` is reached already.
    Done,
    /// Served its first token but found no lane; as `LaneEnd::Alone`.
    Alone(Why),
}

/// Why a reply has to go on alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// No history bank could take the conversation, or its bank could not grow. Prompts under 16 tokens never get one.
    Memory,
    /// Fewer than 8 rows are left of the context.
    ContextEnd,
    AllLanesTaken,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneEnd {
    /// The sink returned `false`.
    Stopped,
    /// `max_new` tokens are out.
    Length,
    /// The reply is not finished. To go on, send prompt and reply so far as the prompt of a new request; the prefix cache
    /// holds all of it but the last token.
    Alone(Why),
}

/// Where rounds spent their time, summed since the engine was built.
#[derive(Clone, Copy, Debug, Default)]
pub struct LaneTotals {
    pub rounds: usize,
    /// Lanes in those rounds.
    pub turns: usize,
    /// Rows verified, and tokens emitted for them.
    pub rows: usize,
    pub tokens: usize,
    /// Commit and draft; the target pass. Both as the caller sees them, waiting included.
    pub draft_secs: f64,
    pub pass_secs: f64,
    /// The GPU's part of the two.
    pub draft_gpu_secs: f64,
    pub pass_gpu_secs: f64,
    /// Whole rounds, sinks included.
    pub round_secs: f64,
    /// Number of 1-pass segmented cold-lane prefill admissions executed, and total lanes admitted through them.
    pub seg_admit_passes: usize,
    pub seg_admit_lanes: usize,
}

/// One lane's rows of a pass. `tree.tokens` go to the rows from `first` on.
struct Part<'a> {
    lane: usize,
    first: usize,
    width: usize,
    tree: &'a Df2DraftTree,
}

/// Whether the model's formats and shapes have kernels for 16 rows.
pub(super) fn fits(gpu: &Gpu, cfg: &Qwen4Config, blocks: &[BlockW], head: [&DenseW; 3], qctx: QuantCtx) -> bool {
    let off = |var: &str, vals: [&str; 2]| std::env::var(var).is_ok_and(|v| vals.contains(&v.as_str()));
    let qctx = QuantCtx { nax_rows: PASS_ROWS as u32, ..qctx };
    let any = qctx.i_dummy + 1;
    // `floats`: the projection has FP32 activations at hand, not only quantized ones.
    let dense = |w: &DenseW, floats: bool| {
        w.nax_verify_tile(gpu, PASS_ROWS as u32, if floats { any } else { qctx.i_dummy }, any, any, qctx).is_some()
    };
    let experts = |w: &ExpsW| moe_verify_nax_supported(gpu, canonical_moe_fmt(w.canon), w.rows, w.k);
    verify_nax_ok(gpu)
        && !off("LUNATIC_QWEN4_MM_MOE", ["0", "false"])
        && cfg.hc_mult == 4
        && (cfg.n_embd, cfg.n_expert, cfg.n_expert_used) == (2048, 256, 8)
        && head.iter().all(|w| dense(w, true))
        && blocks.iter().all(|b| {
            let mixer = match &b.mixer {
                MixerW::Gdn { w_qkvz, w_ba, w_out, .. } => dense(w_qkvz, true) && dense(w_ba, true) && dense(w_out, false),
                MixerW::Qsa { w_q, w_k, w_v, w_idx_q, w_idx_k, w_out, .. } => {
                    [w_q, w_k, w_v, w_idx_q, w_idx_k].iter().all(|w| dense(w, true)) && dense(w_out, false)
                }
            };
            let shared = match &b.w_sh_gate_up {
                Some(w) => dense(w, true),
                None => dense(&b.w_sh_gate, true) && dense(&b.w_sh_up, true),
            };
            mixer
                && shared
                && dense(&b.w_sh_down, false)
                && b.ple.as_ref().is_none_or(|p| dense(&p.w_key, true) && dense(&p.w_val, true))
                && [&b.w_hc_attn_down, &b.w_hc_attn_up, &b.w_hc_ffn_down, &b.w_hc_ffn_up, &b.w_router].iter().all(|w| dense(w, true))
                && b.w_gate_exps.canon == b.w_up_exps.canon
                && experts(&b.w_gate_exps)
                && experts(&b.w_down_exps)
        })
}

/// The phases of `steps`, whose first has index `at`.
fn phases(steps: &[Q4Step], at: usize) -> Vec<Phase> {
    let mut out: Vec<Phase> = Vec::new();
    for (i, step) in (at as u32..).zip(steps) {
        match out.last_mut().filter(|_| !step.4) {
            Some((_, n)) => *n += 1,
            None => out.push((i, 1)),
        }
    }
    out
}

/// Phase k of all `lanes` side by side, after phase k - 1 of all.
fn side_by_side<'a>(lanes: &[(&'a RecordedCmd, &[Phase])], runs: &mut Vec<Run<'a>>) {
    for k in 0..lanes.iter().map(|(_, phases)| phases.len()).max().unwrap_or(0) {
        let mut barrier = true;
        for (cmd, phases) in lanes {
            if let Some(&(first, count)) = phases.get(k) {
                runs.push(Run { cmd, first, count, barrier });
                barrier = false;
            }
        }
    }
}

impl Lanes {
    pub(super) fn new(shape: StateShape, rows: RowBufs, blocks: &[BlockW], passes: Vec<Pass>, n: usize) -> Self {
        let mut layers = Vec::new();
        for b in blocks {
            layers.extend(b.ple.as_ref().map(|p| LaneLayer::Ple(p.i_conv_w)));
            layers.push(match &b.mixer {
                MixerW::Gdn { gdn_idx, i_conv_w, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out, .. } => {
                    LaneLayer::Gdn(*gdn_idx, [*i_conv_w, *i_ssm_dt, *i_ssm_a, *i_ssm_norm], w_out.wht128)
                }
                MixerW::Qsa { qsa_idx, i_qk_norms, i_idx_norms, w_out, .. } => {
                    LaneLayer::Qsa { idx: *qsa_idx, qk_norms: *i_qk_norms, idx_norms: *i_idx_norms, wht128: w_out.wht128 }
                }
            });
        }
        assert!(passes.iter().all(|p| p.cuts.len() == layers.len()));
        Self {
            n,
            shape,
            rows,
            layers,
            passes,
            gdn_state_all: None,
            gdn_conv_all: None,
            ple_conv_all: None,
            bufs: Vec::new(),
            recordings: Vec::new(),
            lanes: (0..n).map(|_| None).collect(),
            pass_costs: [LanePassCosts::m5_pro_default(), LanePassCosts::m5_pro_default()],
            prefill_paused: false,
            pending_draft: None,
            pending_observe: Vec::new(),
            totals: LaneTotals::default(),
        }
    }

    pub(super) fn owns(&self, bank: usize) -> bool {
        self.lanes.iter().flatten().any(|l| l.bank == bank)
    }

    fn running(&self) -> Vec<usize> {
        (0..self.n).filter(|&i| self.lanes[i].is_some()).collect()
    }

    /// Record the steps that touch the state of `lane`, for `width` rows from row `first` on. `kv`, `pool` and `cap`:
    /// its bank.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        taps: Option<(&Buf, usize)>,
        commit_backing: Option<&Buf>,
        bank: &AttentionBank,
        lane: usize,
        kind: Kind,
        width: usize,
        first: usize,
    ) -> Result<Recording> {
        let (s, r, own) = (&self.shape, &self.rows, &self.bufs[lane]);
        // A pipeline points to its buffers until it is recorded, so all views live until then.
        let view = |i: usize, row_bytes: u32| -> Result<Buf> {
            gpu.subview(&keep[i], first as u64 * u64::from(row_bytes), width as u64 * u64::from(row_bytes))
        };
        let (hc, val, qh, kvh) = (s.hc_dim * 4, s.nv * s.d_state, s.nh * s.hd, s.nkv * s.hd);
        let res_hc = view(r.res_hc, hc)?;
        let (ple_normed, ple_gated) = (view(r.ple_normed, hc)?, view(r.ple_gated, hc)?);
        let qkvz = r.qkvz.iter().map(|&i| view(i, s.qkvz_dim * 4)).collect::<Result<Vec<_>>>()?;
        let ba = r.ba.iter().map(|&i| view(i, 2 * s.nv * 4)).collect::<Result<Vec<_>>>()?;
        let (qkv_silu, gb) = (view(r.qkv_silu, s.conv_dim * 4)?, view(r.gb, 2 * s.nv * 4)?);
        let delta_out = view(r.delta_out, val * 4)?;
        // Recurrent and attention layers have rows of different lengths here.
        let [gdn_out, qsa_out] = [val, qh].map(|n| Ok::<_, anyhow::Error>((view(r.attn_q8, n)?, view(r.attn_sa, n / 32 * 4)?)));
        let (gdn_out, qsa_out) = (gdn_out?, qsa_out?);
        let (q_gate, k_in, v_in) = (view(r.q_gate, 2 * qh * 4)?, view(r.k_in, kvh * 4)?, view(r.v_in, kvh * 4)?);
        let (q_buf, gate_buf) = (view(r.q_buf, qh * 4)?, view(r.gate_buf, qh * 4)?);
        let (idx_q, idx_k) = (view(r.idx_q, s.idx_h * s.idx_hd * 4)?, view(r.idx_k, s.idx_hd * 4)?);
        // The bank has no more blocks than the live pool, for which the scores have room.
        let idx_scores = view(r.idx_scores, (keep[r.idx_scores].size / PASS_ROWS as u64) as u32)?;
        let idx_sel = view(r.idx_sel, s.top_blk * 4)?;
        let (part_o, part_ml) = (view(r.part_o, s.qsa_dec_sk * qh * 4)?, view(r.part_ml, s.qsa_dec_sk * s.nh * 2 * 4)?);
        let gdn = StateBufs {
            frame: &own.frame,
            gdn_state: &own.gdn_state,
            gdn_conv: &own.gdn_conv,
            ple_conv: &own.ple_conv,
            kv: &bank.kv,
            idx_raw: &own.idx_raw,
            idx_pool: &bank.pool,
            kv_rows: bank.cap as u32,
            res_hc: &res_hc,
            ple_normed: &ple_normed,
            ple_gated: &ple_gated,
            qkvz: qkvz.iter().collect(),
            ba: ba.iter().collect(),
            qkv_silu: &qkv_silu,
            gb: &gb,
            delta_out: &delta_out,
            attn_q8: &gdn_out.0,
            attn_sa: &gdn_out.1,
            q_gate: &q_gate,
            k_in: &k_in,
            v_in: &v_in,
            q_buf: &q_buf,
            gate_buf: &gate_buf,
            idx_q: &idx_q,
            idx_k: &idx_k,
            idx_scores: &idx_scores,
            idx_sel: &idx_sel,
            part_o: &part_o,
            part_ml: &part_ml,
            dummy: &keep[r.dummy],
        };
        let qsa = StateBufs { attn_q8: &qsa_out.0, attn_sa: &qsa_out.1, ..gdn.clone() };

        let m = width as u32;
        let (mut steps, mut pipes, mut cuts) = (Vec::new(), Vec::new(), Vec::new());
        // The rows of a draft tree's accepted path move up behind each other, in the bank and among the taps.
        let taps = taps.map(|(b, row_bytes)| Ok::<_, anyhow::Error>((view_of(gpu, b, first, width, row_bytes)?, row_bytes))).transpose()?;
        let n_gdn = self.layers.iter().filter(|l| matches!(l, LaneLayer::Gdn(..))).count();
        let silu_row_b = u64::from(s.conv_dim) * 4;
        let gb_row_b = u64::from(2 * s.nv) * 4;
        let silu_layer_b = (PASS_ROWS as u64 * silu_row_b).next_multiple_of(256);
        let gb_layer_b = (PASS_ROWS as u64 * gb_row_b).next_multiple_of(256);
        let parallel_commit = kind == Kind::Commit
            && n_gdn > 0
            && (first as u64 * silu_row_b) % 256 == 0
            && (first as u64 * gb_row_b) % 256 == 0
            && commit_backing.is_some_and(|b| b.size >= n_gdn as u64 * (silu_layer_b + gb_layer_b));

        let mut step_tags: Vec<&'static str> = Vec::new();
        if kind == Kind::Commit {
            let n_qsa = self.layers.iter().filter(|l| matches!(l, LaneLayer::Qsa { .. })).count() as u32;
            let head_words = s.kv_fmt.head_u32(s.hd as usize) as u32;
            let tap_words = taps.as_ref().map_or(0, |(_, bytes)| (bytes / 4) as u32);
            let (d, t) = (gdn.dummy, taps.as_ref().map_or(gdn.dummy, |(b, _)| b));
            let p = push_pipe(&mut pipes, pipe_q4_op(gpu, Q4_OP_TREE_COMPACT_KV, m, &bank.kv, t, d, d, d, &own.frame)?);
            let push = q4_op_push(Q4_OP_TREE_COMPACT_KV, n_qsa, bank.cap as u32, 2 * s.nkv * head_words, tap_words, 0, 0.0, 0.0);
            steps.push(q4_step(p, push, n_qsa + u32::from(tap_words > 0), 1, !parallel_commit));
            step_tags.push("lane_commit_kv");
        }
        let (mut _rep_silu_keep, mut _rep_gb_keep) = (Vec::new(), Vec::new());
        if parallel_commit {
            let backing = commit_backing.unwrap();
            let gb_base = n_gdn as u64 * silu_layer_b;
            let mut rep_silu = Vec::with_capacity(n_gdn);
            let mut rep_gb = Vec::with_capacity(n_gdn);
            for gi in 0..n_gdn {
                rep_silu.push(gpu.subview(backing, gi as u64 * silu_layer_b + first as u64 * silu_row_b, width as u64 * silu_row_b)?);
                rep_gb.push(gpu.subview(backing, gb_base + gi as u64 * gb_layer_b + first as u64 * gb_row_b, width as u64 * gb_row_b)?);
            }
            let fuse_rep_conv_qk = s.fuse_conv_qk(gpu, m);
            for layer in &self.layers {
                match layer {
                    LaneLayer::Ple(w) => ple_conv_step(&mut steps, &mut pipes, gpu, s, m, &gdn, &keep[*w], false)?,
                    LaneLayer::Qsa { idx, idx_norms, .. } => {
                        idx_commit_step(&mut steps, &mut pipes, gpu, s, m, &qsa, *idx, &keep[*idx_norms], false)?;
                    }
                    LaneLayer::Gdn(i, w, _) => {
                        if fuse_rep_conv_qk {
                            gdn_replay_conv_qk_step(
                                &mut steps,
                                &mut pipes,
                                gpu,
                                s,
                                m,
                                &gdn,
                                *i,
                                &keep[w[0]],
                                &keep[w[1]],
                                &keep[w[2]],
                                &rep_silu[*i as usize],
                                &rep_gb[*i as usize],
                                false,
                            )?;
                        } else {
                            gdn_replay_conv_step(&mut steps, &mut pipes, gpu, s, m, &gdn, *i, &keep[w[0]], &rep_silu[*i as usize], false)?;
                        }
                    }
                }
            }
            if !fuse_rep_conv_qk {
                let mut first_w1 = true;
                for layer in &self.layers {
                    if let LaneLayer::Gdn(i, w, _) = layer {
                        gdn_replay_qk_step(&mut steps, &mut pipes, gpu, s, m, m, &gdn, *i, &keep[w[1]], &keep[w[2]], &rep_silu[*i as usize], &rep_gb[*i as usize], first_w1)?;
                        first_w1 = false;
                    }
                }
            }
            let mut first_w2 = true;
            for layer in &self.layers {
                if let LaneLayer::Gdn(i, _, _) = layer {
                    gdn_replay_delta_step(&mut steps, &mut pipes, gpu, s, m, &gdn, *i, &rep_silu[*i as usize], &rep_gb[*i as usize], first_w2)?;
                    first_w2 = false;
                }
            }
            cuts.push(phases(&steps, 0));
            step_tags.resize(steps.len(), "lane_commit_state");
            _rep_silu_keep = rep_silu;
            _rep_gb_keep = rep_gb;
        } else {
            for layer in &self.layers {
                let at = steps.len();
                match (layer, kind) {
                    (LaneLayer::Ple(w), _) => {
                        ple_conv_step(&mut steps, &mut pipes, gpu, s, m, &gdn, &keep[*w], true)?;
                        step_tags.resize(steps.len(), "lane_ple_conv");
                    }
                    (LaneLayer::Gdn(i, w, wht128), _) => {
                        let fused_conv_qk = s.fuse_conv_qk(gpu, m);
                        let is_commit = kind == Kind::Commit;
                        gdn_state_steps(&mut steps, &mut pipes, gpu, s, m, &gdn, *i, w.map(|i| &keep[i]), is_commit, *wht128)?;
                        for (k, _) in steps[at..].iter().enumerate() {
                            step_tags.push(gdn_state_step_tag(fused_conv_qk, is_commit, k));
                        }
                    }
                    (LaneLayer::Qsa { idx, idx_norms, .. }, Kind::Commit) => {
                        idx_commit_step(&mut steps, &mut pipes, gpu, s, m, &qsa, *idx, &keep[*idx_norms], true)?;
                        step_tags.resize(steps.len(), "lane_commit_idx");
                    }
                    (LaneLayer::Qsa { idx, qk_norms, idx_norms, wht128 }, Kind::Verify { short }) => {
                        qsa_state_steps(&mut steps, &mut pipes, gpu, s, m, &qsa, *idx, &keep[*qk_norms], &keep[*idx_norms], !short, false, *wht128)?;
                        for st in &steps[at..] {
                            let tag = if st.1.len() == 40 {
                                let op = u32::from_le_bytes(st.1[0..4].try_into().unwrap());
                                match op {
                                    QSA_OP_PREP | QSA_OP_IDX_PREP => "lane_qsa_prep",
                                    QSA_OP_IDX_SCORE | QSA_OP_IDX_TOPK => "lane_qsa_idx",
                                    _ => "lane_qsa_attn",
                                }
                            } else {
                                "lane_qsa_attn"
                            };
                            step_tags.push(tag);
                        }
                    }
                }
                if kind != Kind::Commit {
                    cuts.push(phases(&steps[at..], at));
                }
            }
            if kind == Kind::Commit {
                cuts.push(phases(&steps, 0));
            }
        }
        let items: Vec<Item> = steps.iter().map(|Q4Step(p, push, gx, gy, bar, _)| Item::Dispatch2(&pipes[*p], push, *gx, *gy, *bar)).collect();
        Ok(Recording { cmd: gpu.record_items(&items)?, cuts, step_tags })
    }
}

fn view_of(gpu: &Gpu, b: &Buf, first: usize, width: usize, row_bytes: usize) -> Result<Buf> {
    gpu.subview(b, (first * row_bytes) as u64, (width * row_bytes) as u64)
}

impl Qwen4Gpu {
    /// How many conversations this engine can decode at once: 0 unless it was built with `new_with_lanes`, on an M5 or
    /// later, for a model whose formats have the kernels, without MTP head or expert streaming; and never more than there
    /// are history banks.
    pub fn max_lanes(&self) -> usize {
        let n = self.lanes.as_ref().map_or(0, |l| l.n).min(self.attn_banks.len());
        if n > 1 { n } else { 0 }
    }

    /// Lanes that are running.
    pub fn running_lanes(&self) -> usize {
        self.lanes.as_ref().map_or(0, |l| l.running().len())
    }

    /// Whether lane `i` runs. All lanes are gone after an error of `lanes_round`, and also when `reset_state` (as for a
    /// prompt with images) or a failed commit while another request was served took them: a caller compares its own list
    /// after each call, and sends what is missing again with the reply so far, as after `LaneEnd::Alone`.
    pub fn lane_is_running(&self, i: usize) -> bool {
        self.lanes.as_ref().is_some_and(|l| l.lanes.get(i).is_some_and(Option::is_some))
    }

    pub fn lane_totals(&self) -> LaneTotals {
        self.lanes.as_ref().map(|l| l.totals).unwrap_or_default()
    }

    /// Bytes that `lanes_prepare` allocates: the state of every lane.
    pub fn lane_state_bytes(&self) -> u64 {
        let own = (self.gdn_state_bytes as u64).next_multiple_of(256)
            + (self.gdn_conv_bytes as u64).next_multiple_of(256)
            + (self.ple_conv_bytes as u64).next_multiple_of(256);
        let rings = self.dflash2.as_ref().map_or(0, |d| d.lane_ring_bytes());
        self.max_lanes() as u64 * (own + self.keep[self.i_idx_raw].size + rings)
    }

    /// Allocate the lanes' state, once; `lane_admit` does it if nobody did. Prompt history gives way where memory is short.
    /// Fails if it does not fit even so, or if the drafter's formats have no kernels for lanes. `lane_admit` then fails
    /// too, so call this first, and serve one request at a time if it fails: nothing has changed for those, nor in the
    /// prompt history.
    pub fn lanes_prepare(&mut self, gpu: &Gpu) -> Result<()> {
        let n = self.max_lanes();
        if n == 0 {
            bail!("this engine has no lanes");
        }
        if !self.lanes.as_ref().unwrap().bufs.is_empty() {
            return Ok(());
        }
        if let Some(sc) = self.step_costs {
            self.lanes.as_mut().unwrap().pass_costs = [
                LanePassCosts::from_step_costs(sc.greedy),
                LanePassCosts::from_step_costs(sc.sampled),
            ];
        }
        // Validate drafter lane support before emptying any cached prompt history banks.
        if let Some(df2) = &self.dflash2 {
            df2.check_lanes_supported(gpu, n, PASS_ROWS)?;
        }
        let bytes = self.lane_state_bytes();
        let used = || gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
        // Look before any history is given up.
        let banks = (0..self.attn_banks.len()).filter(|&i| self.can_empty_bank(i, usize::MAX)).map(|i| &self.attn_banks[i]);
        let freed: u64 = banks.map(|b| b.kv.size + b.pool.size - self.emptied_bank().1).sum();
        if self.bank_cap(gpu).is_some_and(|cap| used() + bytes > cap + freed) {
            bail!("{} MiB for lanes would pass the GPU memory cap", bytes >> 20);
        }
        self.empty_other_banks(gpu, usize::MAX, bytes)?;
        let before_alloc = used();
        let gdn_state_stride = (self.gdn_state_bytes as u64).next_multiple_of(256);
        let gdn_conv_stride = (self.gdn_conv_bytes as u64).next_multiple_of(256);
        let ple_conv_stride = (self.ple_conv_bytes as u64).next_multiple_of(256);
        let alloc_all = (|| -> Result<(Buf, Buf, Buf, Vec<LaneBufs>)> {
            let gdn_state_all = gpu.alloc(n as u64 * gdn_state_stride)?;
            let gdn_conv_all = gpu.alloc(n as u64 * gdn_conv_stride)?;
            let ple_conv_all = gpu.alloc(n as u64 * ple_conv_stride)?;
            let bufs = (0..n)
                .map(|i| {
                    Ok(LaneBufs {
                        frame: gpu.alloc(96)?,
                        gdn_state: gpu.subview(&gdn_state_all, i as u64 * gdn_state_stride, self.gdn_state_bytes as u64)?,
                        gdn_conv: gpu.subview(&gdn_conv_all, i as u64 * gdn_conv_stride, self.gdn_conv_bytes as u64)?,
                        ple_conv: gpu.subview(&ple_conv_all, i as u64 * ple_conv_stride, self.ple_conv_bytes as u64)?,
                        idx_raw: gpu.alloc(self.keep[self.i_idx_raw].size)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok((gdn_state_all, gdn_conv_all, ple_conv_all, bufs))
        })();
        let ready = alloc_all.and_then(|(gs, gc, pc, b)| {
            if let Some(df2) = &mut self.dflash2 {
                df2.enable_lanes(gpu, n, PASS_ROWS)?;
            }
            if let Some(pf) = &mut self.prefill {
                let gdn_elem_bytes = if self.gdn_f16 { 2u64 } else { 4u64 };
                pf.attach_lane_state_bufs(
                    gpu,
                    &self.keep,
                    &gs,
                    (gdn_state_stride / gdn_elem_bytes) as u32,
                    &gc,
                    (gdn_conv_stride / 4) as u32,
                    &pc,
                    (ple_conv_stride / 4) as u32,
                )?;
            }
            Ok((gs, gc, pc, b))
        });
        match ready {
            Ok((gs, gc, pc, b)) => {
                let l = self.lanes.as_mut().unwrap();
                l.recordings = b.iter().map(|_| HashMap::new()).collect();
                l.gdn_state_all = Some(gs);
                l.gdn_conv_all = Some(gc);
                l.ple_conv_all = Some(pc);
                l.bufs = b;
                if let (Some(da), Some(df2)) = (&mut self.decode_ahead, &self.dflash2) {
                    let lane_frames: Vec<&Buf> = self.lanes.as_ref().unwrap().bufs.iter().map(|lb| &lb.frame).collect();
                    let slot_frames = df2.lane_slot_frame_bufs();
                    let slot_anchors = df2.lane_slot_anchor_bufs();
                    da.bind_lanes(
                        gpu,
                        &lane_frames,
                        df2.lane_commit_frames_buf(),
                        &slot_frames,
                        &slot_anchors,
                        &self.keep[self.lanes.as_ref().unwrap().rows.dummy],
                    )?;
                }
                Ok(())
            }
            Err(e) => {
                let delta = used().saturating_sub(before_alloc);
                gpu.allocated.fetch_sub(delta, std::sync::atomic::Ordering::Relaxed);
                Err(e)
            }
        }
    }

    /// Free what lanes hold and never offer them again: `max_lanes` is 0 from here on. For after `lanes_prepare` failed.
    pub fn give_up_lanes(&mut self) {
        if let Some(pf) = &mut self.prefill {
            pf.clear_lane_write();
        }
        self.lanes = None;
    }

    /// Start a request as a lane: restore what the prefix cache holds of its prompt, prefill the rest, choose its first
    /// token and set the lane up.
    ///
    /// `between` runs after each chunk of a long prompt while other lanes are running, so that the caller can give them
    /// rounds (`lanes_round`, `lane_end`), but it must not admit. It returns `false` to give this request up, which is an
    /// error here. The cancel flag works as for any prefill.
    ///
    /// Requests admitted while none runs start the drafter's shortlist afresh; later ones add to it. `sc` is the target's
    /// sidecar, from which the drafter takes the rows of new tokens.
    pub fn lane_admit(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        req: &LaneRequest,
        between: &mut dyn FnMut(&mut Self) -> Result<bool>,
    ) -> Result<Admitted> {
        self.lane_admit_with_first(gpu, sc, req, between, &mut |_, _, _| true)
    }

    /// Like `lane_admit`, invoking `on_first(self, first_tok, cached_tokens)` as soon as token 0 is
    /// sampled (before `PromptEnd` bank checkpointing, live->lane state copy, shortlist observation,
    /// and `ShadowBurstDrafter` setup). Returning `false` from `on_first` ends the reply immediately.
    pub fn lane_admit_with_first(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        req: &LaneRequest,
        between: &mut dyn FnMut(&mut Self) -> Result<bool>,
        on_first: &mut dyn FnMut(&Self, u32, usize) -> bool,
    ) -> Result<Admitted> {
        if req.prompt.is_empty() {
            bail!("empty prompt");
        }
        self.lanes_prepare(gpu)?;
        self.drain_pending_lanes_draft(gpu)?;
        self.flush_pending_lanes_observe(gpu, sc)?;
        let l = self.lanes.as_ref().unwrap();
        let Some(lane) = l.lanes.iter().take(l.bufs.len()).position(Option::is_none) else {
            return Ok(Admitted { first: None, cached_tokens: 0, outcome: Admission::Alone(Why::AllLanesTaken) });
        };
        let alone = l.running().is_empty();

        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        self.prefetch_mmap_ple(req.prompt, 512);
        let cached = self.restore_prefix_or_reset(gpu, req.prompt, false)?;
        let exact_hit = if cached == req.prompt.len() {
            self.take_restored_exact()
        } else {
            self.clear_restored_exact();
            None
        };

        let mut rng = req.sample.map(|(_, seed)| Rng::new(seed));
        let sample = req.sample.map(|(cfg, _)| cfg);
        let mut pause = |eng: &mut Self| -> Result<bool> {
            eng.lanes.as_mut().unwrap().prefill_paused = true;
            let result = between(eng);
            eng.lanes.as_mut().unwrap().prefill_paused = false;
            let go_on = result?;
            eng.flush_lanes(gpu)?; // the next chunk overwrites what pending commits read
            Ok(go_on)
        };
        let old_chunk = self.prefill.as_ref().and_then(|pf| pf.chunk_override());
        if !alone {
            let chunk = self.prefill.as_ref().map_or(SHARED_CHUNK, |pf| pf.chunk_cap().min(SHARED_CHUNK));
            self.set_prefill_chunk_cap(Some(chunk));
        }
        let pause: Option<&mut dyn FnMut(&mut Self) -> Result<bool>> = if alone { None } else { Some(&mut pause) };
        let first_res = self.first_token_inner(gpu, &req.prompt[cached..], false, exact_hit, sample, rng.as_mut(), pause, true, None);
        self.set_prefill_chunk_cap(old_chunk);
        let (first, pending_ft) = first_res?;
        let emitted = req.max_new > 0;
        let keep_going = emitted && on_first(self, first, cached);
        let admitted = |outcome| Ok(Admitted { first: emitted.then_some(first), cached_tokens: cached, outcome });
        if req.max_new <= 1 || !keep_going {
            if let Some(p) = pending_ft {
                let _ = self.finish_first_token_ckpt(gpu, p, false, None);
            }
            return admitted(Admission::Done);
        }

        // The lane needs a bank that holds the prompt and nothing after it, plus its own copy of
        // the live recurrent/index/drafter state. Fuse both GPU copies into one submission when possible.
        let mut lane_copied = false;
        if let Some(p) = pending_ft {
            lane_copied = self.finish_first_token_ckpt(gpu, p, false, Some(lane))?;
        }
        if self.bank_for_lane().is_none() {
            lane_copied = self.save_prefix_ckpt_exact_inner(
                gpu,
                false,
                None,
                None,
                prefix_cache::AnchorKind::PromptEnd,
                (!lane_copied).then_some(lane),
            )?;
        }
        let Some(bank) = self.bank_for_lane() else { return admitted(Admission::Alone(Why::Memory)) };

        if !lane_copied {
            let mut items = Vec::with_capacity(8);
            self.append_lane_from_live_items(lane, &mut items);
            gpu.run_items(&items, 1)?;
        }

        if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc) {
            if alone {
                df2.restart_shortlist(gpu, sc)?;
            }
            df2.observe_tokens(gpu, sc, req.prompt)?;
            df2.observe_tokens(gpu, sc, req.prediction.unwrap_or_default())?;
            df2.observe_tokens(gpu, sc, &[first])?;
        }

        let toks = self.tok_hist.clone();
        let sample = req.sample.filter(|(cfg, _)| cfg.temp > 0.0).map(|(cfg, _)| (cfg.clone(), rng.expect("a seed comes with it")));
        let draft_rng = req
            .sample
            .filter(|(cfg, _)| cfg.temp > 0.0)
            .map(|(_, seed)| Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9));
        let costs = self.step_costs.map(|t| if sample.is_none() { t.greedy } else { t.sampled });
        let mut policy = DraftPolicy::new(costs.unwrap_or_else(|| StepCosts::untimed(true)), costs.is_some());
        if sample.is_none() || !self.spec_reject {
            policy.set_acceptance(self.verify_budget.acceptance(sample.is_some()));
        } else {
            policy.set_acceptance(crate::qwen4_spec::Acceptance::LEGACY);
        }
        let in_think = self.relax_think.is_some_and(|rc| rc.state_after(&toks, first));
        let state = Lane {
            bank,
            next: first,
            pending: None,
            df2_from: self.df2_from_at(toks.len()),
            prompt_len: toks.len(),
            left: req.max_new - 1,
            drafting: req.n_draft > 0 || req.prediction.is_some_and(|p| !p.is_empty()) || !req.shadow_views.is_empty(),
            in_think,
            sample,
            draft_rng,
            burst: ShadowBurstDrafter::new(&toks, req.prediction, req.shadow_views),
            policy,
            stops: Vec::new(),
            need_exact_rewind: false,
            toks,
        };
        let l = self.lanes.as_mut().unwrap();
        l.lanes[lane] = Some(state);
        admitted(Admission::Lane(lane))
    }

    /// Admit a batch of simultaneous queued `Kind::Lane` requests (`1..=free_lanes`), emitting each
    /// request's first token via `on_first(idx, self, first_tok, cached_tokens)` as soon as it is
    /// ready.
    ///
    /// Overlaps each request's GPU prefill with async PLE (`pread` or `mmap`) prefetch for the next
    /// queued prompt and defers non-TTFT drafter shortlist observation and `ShadowBurstDrafter`
    /// construction until after every request in the batch has emitted token 0.
    ///
    /// If any request fails partway through the batch, all lanes already admitted earlier in the
    /// batch are finalized cleanly so their state stays intact.
    pub fn lanes_admit_batch(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        reqs: &[LaneRequest],
        cancels: &[Option<std::sync::Arc<std::sync::atomic::AtomicBool>>],
        on_first: &mut dyn FnMut(usize, &Self, u32, usize) -> bool,
    ) -> Vec<Result<Admitted>> {
        let mut results: Vec<Result<Admitted>> = Vec::with_capacity(reqs.len());
        if reqs.is_empty() {
            return results;
        }
        let _ = self.drain_pending_lanes_draft(gpu);
        if let Err(e) = self.lanes_prepare(gpu) {
            for idx in 0..reqs.len() {
                results.push(Err(anyhow::anyhow!("{e:#}")));
                let _ = idx;
            }
            return results;
        }
        if let Err(e) = self.drain_pending_lanes_draft(gpu) {
            for _ in 0..reqs.len() {
                results.push(Err(anyhow::anyhow!("{e:#}")));
            }
            return results;
        }
        if let Err(e) = self.flush_pending_lanes_observe(gpu, sc) {
            for _ in 0..reqs.len() {
                results.push(Err(anyhow::anyhow!("{e:#}")));
            }
            return results;
        }
        let alone_before = self.lanes.as_ref().unwrap().running().is_empty();
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        self.set_prompt_hints(Default::default());
        for req in reqs {
            self.prefetch_mmap_ple(req.prompt, 512);
        }

        struct DeferredLane<'a> {
            lane: usize,
            bank: usize,
            first: u32,
            toks: Vec<u32>,
            df2_from: usize,
            req: &'a LaneRequest<'a>,
            rng: Option<Rng>,
        }
        let mut deferred: Vec<DeferredLane<'_>> = Vec::with_capacity(reqs.len());
        let mut slot_results: Vec<Option<Result<Admitted>>> = (0..reqs.len()).map(|_| None).collect();

        // Fast path: 1-pass segmented cold-lane prefill when >= 2 cold lane-eligible prompts fit in `<= 512` tokens.
        // Reads the MoE weights ONCE for the entire batch, writes each segment's final recurrent states directly into
        // its assigned lane's backing buffers, emits all token 0s immediately, and finalizes banks/anchors post-TTFT.
        let can_try_seg = self.prefill.as_ref().is_some_and(|pf| pf.has_lane_write())
            && self.banked()
            && self.moe_streamer.is_none();
        if can_try_seg && reqs.len() >= 2 {
            let (seg_cap, seg_table_off, sparse_q_sub, max_union_groups, allow_sparse, top_blk) = {
                let pf = self.prefill.as_ref().unwrap();
                let mut cap = pf.chunk_cap().min(pf.n_cap()).min(512).min(self.ctx_rows().min(self.ctx as usize));
                if let Some(ref df2) = self.dflash2 {
                    cap = cap.min(df2.max_commit);
                }
                (cap, pf.seg_table_off(), pf.sparse_q_sub(), pf.max_union_groups(), pf.allow_sparse(), pf.top_blk())
            };
            let max_pool = (self.ctx as usize) / 4;
            let free_lanes: Vec<usize> = {
                let l = self.lanes.as_ref().unwrap();
                l.lanes
                    .iter()
                    .enumerate()
                    .take(l.bufs.len())
                    .filter(|(_, s)| s.is_none())
                    .map(|(li, _)| li)
                    .collect()
            };
            let free_banks = (0..self.attn_banks.len()).filter(|&bi| !self.pinned_bank(bi)).count();
            let max_segs = free_lanes.len().min(free_banks).min(MAX_LANES);
            let mut seg_indices: Vec<usize> = Vec::with_capacity(max_segs);
            let (mut sum_n, mut max_len, mut sum_groups, mut sum_pools) = (0usize, 0usize, 0usize, 0usize);
            for (idx, req) in reqs.iter().enumerate() {
                if seg_indices.len() >= max_segs {
                    break;
                }
                if req.prompt.is_empty()
                    || cancels
                        .get(idx)
                        .and_then(|c| c.as_ref())
                        .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
                {
                    continue;
                }
                let len = req.prompt.len();
                if req.max_new < 2
                    || len < prefix_cache::MIN_ANCHOR_LEN
                    || len > self.ctx as usize
                    || self.reusable_prefix_len_with_mtp(req.prompt, false) > 0
                {
                    continue;
                }
                let grp = len.div_ceil(4);
                let pcount = len >> 2;
                let new_max_len = max_len.max(len);
                let new_sp = allow_sparse && new_max_len > top_blk * 4 + 2;
                let n_limit = if new_sp { seg_cap.min(sparse_q_sub) } else { seg_cap };
                if sum_n + len > n_limit || sum_groups + grp > max_union_groups || sum_pools + pcount > max_pool {
                    continue;
                }
                seg_indices.push(idx);
                sum_n += len;
                max_len = new_max_len;
                sum_groups += grp;
                sum_pools += pcount;
            }

            if seg_indices.len() >= 2 {
                let seg_res: Result<()> = (|| {
                    self.flush_lanes(gpu)?;
                    self.clear_restored_exact();
                    self.tok_hist.clear();
                    self.gpu_kv_tokens.clear();
                    self.gpu_mtp_kv_tokens.clear();
                    self.truncate_df2_kv(0);
                    self.live_bank_idx = None;
                    self.live_restored_len = 0;
                    self.live_slot = 0;
                    self.mrope_delta = 0;
                    self.clear_pending_live_anchors();

                    let k_segs = seg_indices.len();
                    let e = self.cfg.n_embd as usize;
                    let hc = self.cfg.hc_mult as usize;
                    let hc_dim = self.cfg.hc_dim() as usize;
                    let hc_bytes = (hc_dim * std::mem::size_of::<f32>()) as u64;
                    let pe_dim = self.cfg.ple_emb_dim() as usize;
                    let vocab = self.cfg.vocab_size as usize;

                    #[derive(Clone, Copy)]
                    struct SegMeta {
                        orig_idx: usize,
                        lane: usize,
                        off: usize,
                        len: usize,
                        pbase: usize,
                        end_tok: usize,
                    }
                    let mut segs: Vec<SegMeta> = Vec::with_capacity(k_segs);
                    let mut frame_buf = vec![0u32; seg_table_off + k_segs * 4];
                    let mut lane_word = 0x8000_0000u32;
                    let (mut cur_off, mut cur_pbase, mut cur_gbase) = (0usize, 0usize, 0usize);
                    let (mut max_seg_len, mut max_seg_pcount, mut max_seg_grp) = (0usize, 0usize, 0usize);
                    let mut packed_toks: Vec<u32> = Vec::with_capacity(sum_n);
                    let mut ple_rows = if self.ple_table.is_some() {
                        Vec::with_capacity(sum_n * self.cfg.ple_n_heads as usize)
                    } else {
                        Vec::new()
                    };

                    for (zi, &orig_idx) in seg_indices.iter().enumerate() {
                        let prompt = reqs[orig_idx].prompt;
                        let seg_len = prompt.len();
                        let seg_pcount = seg_len >> 2;
                        let seg_grp = seg_len.div_ceil(4);
                        let lane = free_lanes[zi];
                        lane_word |= (lane as u32 & 0xF) << (4 * zi);

                        let stab = seg_table_off + zi * 4;
                        frame_buf[stab] = cur_off as u32;
                        frame_buf[stab + 1] = seg_len as u32;
                        frame_buf[stab + 2] = cur_pbase as u32;
                        frame_buf[stab + 3] = cur_gbase as u32;

                        let mut tmp_hist: Vec<u32> = if self.ple_table.is_some() {
                            Vec::with_capacity(seg_len)
                        } else {
                            Vec::new()
                        };
                        let ple_hist_len = self.cfg.ple_ngram_size.saturating_sub(1) as usize;
                        for (local_j, &tok) in prompt.iter().enumerate() {
                            let gtok = cur_off + local_j;
                            packed_toks.push(tok);
                            if self.ple_table.is_some() {
                                let hs = tmp_hist.len().saturating_sub(ple_hist_len);
                                ple_rows.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist[hs..]));
                                tmp_hist.push(tok);
                            }
                            let rp = local_j as u32;
                            let mb = 8 + gtok * 3;
                            frame_buf[mb] = rp;
                            frame_buf[mb + 1] = rp;
                            frame_buf[mb + 2] = rp;
                        }
                        segs.push(SegMeta {
                            orig_idx,
                            lane,
                            off: cur_off,
                            len: seg_len,
                            pbase: cur_pbase,
                            end_tok: cur_off + seg_len - 1,
                        });
                        max_seg_len = max_seg_len.max(seg_len);
                        max_seg_pcount = max_seg_pcount.max(seg_pcount);
                        max_seg_grp = max_seg_grp.max(seg_grp);
                        cur_off += seg_len;
                        cur_pbase += seg_pcount;
                        cur_gbase += seg_grp;
                    }

                    frame_buf[0] = 0;
                    frame_buf[1] = 0;
                    frame_buf[2] = self.n_state_slots as u32;
                    frame_buf[3] = (sum_n as u32) | 0x8000_0000 | 0x4000_0000;
                    frame_buf[4] = 2;
                    frame_buf[5] = k_segs as u32;
                    frame_buf[6] = seg_table_off as u32;
                    frame_buf[7] = lane_word;

                    // Start async PLE `pread` prefetch BEFORE `embed_token` so SSD I/O overlaps both CPU
                    // embedding and Layer-0 GPU execution via `submit_runs_gated`.
                    if let Some(ple) = self.ple_table.as_mut() {
                        if ple.is_mmap() {
                            for ch in ple_rows.chunks(256) {
                                ple.start_prefetch(ch);
                            }
                        } else {
                            ple.start_prefetch(&ple_rows);
                        }
                    }

                    // Zero-copy direct UMA token embedding + replicated `res_hc [sum_n, hc, e]` write.
                    {
                        let eb = self.emb_bytes.as_bytes();
                        let (canon, rb) = (self.emb_canon, self.emb_row_bytes);
                        let pf = self.prefill.as_ref().unwrap();
                        let res_bytes = sum_n * hc_dim * std::mem::size_of::<f32>();
                        gpu.write_buf_with(pf.buf(pf.i_pf_res_hc), 0, res_bytes, |dst_bytes| {
                            let res_out: &mut [f32] = bytemuck::cast_slice_mut(dst_bytes);
                            if sum_n >= 128 {
                                let n_workers = 4usize.min(sum_n.div_ceil(64)).max(1);
                                let rows_per = sum_n.div_ceil(n_workers);
                                std::thread::scope(|sc| {
                                    for (tok_ch, out_ch) in packed_toks.chunks(rows_per).zip(res_out.chunks_mut(rows_per * hc_dim)) {
                                        sc.spawn(move || {
                                            for (mi, &tok) in tok_ch.iter().enumerate() {
                                                let base = mi * hc_dim;
                                                let row = &eb[tok as usize * rb..(tok as usize + 1) * rb];
                                                dequant_row(canon, row, &mut out_ch[base..base + e]);
                                                let (first, rest) = out_ch[base..base + hc_dim].split_at_mut(e);
                                                for s in 0..(hc - 1) {
                                                    rest[s * e..(s + 1) * e].copy_from_slice(first);
                                                }
                                            }
                                        });
                                    }
                                });
                            } else {
                                for (mi, &tok) in packed_toks.iter().enumerate() {
                                    let base = mi * hc_dim;
                                    let row = &eb[tok as usize * rb..(tok as usize + 1) * rb];
                                    dequant_row(canon, row, &mut res_out[base..base + e]);
                                    let (first, rest) = res_out[base..base + hc_dim].split_at_mut(e);
                                    for s in 0..(hc - 1) {
                                        rest[s * e..(s + 1) * e].copy_from_slice(first);
                                    }
                                }
                            }
                        })?;
                    }
                    let overlap_ple_l0 = self.prefill.as_ref().is_some_and(|pf| pf.has_ple_cut())
                        && self.ple_table.as_ref().is_some_and(|p| !p.is_mmap() && p.has_prefetch_in_flight())
                        && std::env::var("LUNATIC_NO_ASYNC_PLE").ok().as_deref() != Some("1");
                    if self.ple_table.is_some() && !overlap_ple_l0 {
                        let t_ple = Instant::now();
                        let ple_bytes = sum_n * pe_dim * std::mem::size_of::<f32>();
                        let (pf_ref, ple_ref) = (&self.prefill, &mut self.ple_table);
                        let pf = pf_ref.as_ref().unwrap();
                        let ple = ple_ref.as_mut().unwrap();
                        gpu.try_write_buf_with(pf.buf(pf.i_pf_ple_emb), 0, ple_bytes, |dst_bytes| {
                            ple.gather_into(&ple_rows, bytemuck::cast_slice_mut(dst_bytes))
                        })?;
                        self.ple_io_secs += t_ple.elapsed().as_secs_f64();
                    }

                    {
                        let ple_bytes = sum_n * pe_dim * std::mem::size_of::<f32>();
                        let ple_ref = &mut self.ple_table;
                        let ple_io_ref = &mut self.ple_io_secs;
                        let mut prep_ple_fn = |ple_buf: &vk::Buf| -> Result<()> {
                            let t_ple = Instant::now();
                            let ple = ple_ref.as_mut().unwrap();
                            gpu.try_write_buf_with(ple_buf, 0, ple_bytes, |dst_bytes| {
                                ple.gather_into(&ple_rows, bytemuck::cast_slice_mut(dst_bytes))
                            })?;
                            *ple_io_ref += t_ple.elapsed().as_secs_f64();
                            Ok(())
                        };
                        let prep_opt: Option<&mut dyn FnMut(&vk::Buf) -> Result<()>> = if overlap_ple_l0 {
                            Some(&mut prep_ple_fn)
                        } else {
                            None
                        };
                        let pf = self.prefill.as_mut().unwrap();
                        gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame_buf))?;
                        let _ = pf.run_chunk_segmented_lane_admit(
                            gpu,
                            sum_n,
                            k_segs,
                            max_seg_len,
                            max_seg_pcount,
                            max_seg_grp,
                            prep_opt,
                        )?;
                    }
                    {
                        let totals = &mut self.lanes.as_mut().unwrap().totals;
                        totals.seg_admit_passes += 1;
                        totals.seg_admit_lanes += k_segs;
                    }

                    // TTFT critical path: run LM head + sample + emit token 0 for every segment immediately.
                    struct SegPost {
                        meta: SegMeta,
                        raw_pred: u32,
                        chosen: u32,
                        cap_logits: Option<Vec<f32>>,
                        rng: Option<Rng>,
                        keep_going: bool,
                    }
                    let mut posts: Vec<SegPost> = Vec::with_capacity(k_segs);
                    let mut logits_buf: Vec<f32> = Vec::new();
                    for meta in segs {
                        if cancels
                            .get(meta.orig_idx)
                            .and_then(|c| c.as_ref())
                            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
                        {
                            slot_results[meta.orig_idx] = Some(Err(anyhow::anyhow!("generation cancelled by client")));
                            continue;
                        }
                        let req = &reqs[meta.orig_idx];
                        {
                            let pf = self.prefill.as_ref().unwrap();
                            gpu.run_items(
                                &[Item::Copy(
                                    pf.buf(pf.i_pf_res_hc),
                                    meta.end_tok as u64 * hc_bytes,
                                    &self.keep[self.i_res_hc],
                                    0,
                                    hc_bytes,
                                )],
                                1,
                            )?;
                        }
                        let greedy = req.sample.is_none_or(|(sc, _)| sc.temp <= 0.0);
                        let mut rng = req.sample.map(|(_, seed)| Rng::new(seed));
                        let (raw_pred, chosen, cap_logits) = if greedy {
                            let _ = gpu.submit_recorded(&self.cmd_out_head)?;
                            let mut pred = [0u32; 1];
                            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
                            let cap = if self.cmd_lm_full_m1.is_none() {
                                let mut v = vec![0.0f32; vocab];
                                gpu.read_buf_at(&self.keep[self.i_logits], 0, bytemuck::cast_slice_mut(&mut v))
                                    .ok()
                                    .map(|()| v)
                            } else {
                                None
                            };
                            (pred[0], pred[0], cap)
                        } else {
                            let sc = req.sample.unwrap().0;
                            let use_ranked = self.cmd_lm_full_m1.is_some()
                                && sc.top_k > 0
                                && sc.top_k <= kernels::qwen4_lm_head::LM_HEAD_RANKED_MAX_K
                                && self.cmd_out_ranked_m1.is_some()
                                && self.i_lm_cfg.is_some();
                            if use_ranked {
                                gpu.write_buf(
                                    &self.keep[self.i_lm_cfg.unwrap()],
                                    bytemuck::cast_slice(&[sc.top_k, 0u32, 0u32, 0u32]),
                                )?;
                                let _ = gpu.submit_recorded(self.cmd_out_ranked_m1.as_ref().unwrap())?;
                                let mut pred = [0u32; 1];
                                gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
                                let mut tiles_buf = Vec::new();
                                let sparse_n = self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?;
                                let lo = self.logits_row(gpu, 0, &mut logits_buf)?;
                                let (tok, cap) = if let Some(n) = sparse_n {
                                    (
                                        sample_logits_sparse_tiles(
                                            lo,
                                            &tiles_buf[..n],
                                            kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize,
                                            vocab,
                                            sc,
                                            rng.as_mut().unwrap(),
                                        ),
                                        None,
                                    )
                                } else {
                                    (sample_logits(lo, sc, rng.as_mut().unwrap()), Some(lo.to_vec()))
                                };
                                (pred[0], tok, cap)
                            } else if self.cmd_lm_full_m1.is_some() {
                                let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
                                let lo = self.logits_row(gpu, 0, &mut logits_buf)?;
                                let mut best_i = 0usize;
                                let mut best_v = f32::NEG_INFINITY;
                                for (i, &v) in lo.iter().enumerate() {
                                    if v > best_v {
                                        best_v = v;
                                        best_i = i;
                                    }
                                }
                                let tok = sample_logits(lo, sc, rng.as_mut().unwrap());
                                (best_i as u32, tok, Some(lo.to_vec()))
                            } else {
                                let _ = gpu.submit_recorded(&self.cmd_out_head)?;
                                let mut pred = [0u32; 1];
                                gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
                                let lo = self.logits_row(gpu, 0, &mut logits_buf)?;
                                let tok = sample_logits(lo, sc, rng.as_mut().unwrap());
                                (pred[0], tok, Some(lo.to_vec()))
                            }
                        };
                        self.last_prefix_report = self.best_prefix_with_report(req.prompt, false, false, true).1;
                        let keep_going = on_first(meta.orig_idx, self, chosen, 0);
                        posts.push(SegPost { meta, raw_pred, chosen, cap_logits, rng, keep_going });
                    }

                    // Post-TTFT finalization in ascending segment order (so DFlash-2 tap commits never clobber later segments).
                    let idx_bytes = self.cfg.idx_head_dim as u64 * 2;
                    let live_kv_stride = self.ctx_rows() as u64 * self.kv_token_bytes;
                    let live_pool_stride = (self.ctx_rows() as u64 / 4) * idx_bytes;
                    let ring_layer_bytes = 4096 * idx_bytes;
                    let tail_layer_bytes = 4 * idx_bytes;

                    for post in posts {
                        let meta = post.meta;
                        let req = &reqs[meta.orig_idx];
                        if !post.keep_going {
                            slot_results[meta.orig_idx] = Some(Ok(Admitted {
                                first: Some(post.chosen),
                                cached_tokens: 0,
                                outcome: Admission::Done,
                            }));
                            continue;
                        }
                        let Some(bi) = self
                            .attn_banks
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| !self.pinned_bank(*i))
                            .min_by_key(|(i, b)| (!b.tokens.is_empty(), Some(*i) == self.live_bank_idx, b.last_used_tick))
                            .map(|(i, _)| i)
                        else {
                            slot_results[meta.orig_idx] = Some(Ok(Admitted {
                                first: Some(post.chosen),
                                cached_tokens: 0,
                                outcome: Admission::Alone(Why::Memory),
                            }));
                            continue;
                        };
                        if let Err(e) = self.grow_bank(gpu, bi, meta.len, 0, 0) {
                            eprintln!("Qwen4: history bank {bi} could not grow to {} tokens ({e}); lane goes on alone", meta.len);
                            slot_results[meta.orig_idx] = Some(Ok(Admitted {
                                first: Some(post.chosen),
                                cached_tokens: 0,
                                outcome: Admission::Alone(Why::Memory),
                            }));
                            continue;
                        }
                        self.attn_banks[bi].tokens.clear();
                        self.attn_banks[bi].mtp_kv_len = 0;
                        for a in &mut self.prefix_slots {
                            if a.bank == AnchorBank::Bank(bi) {
                                a.tokens.clear();
                                a.park = Default::default();
                                a.has_res_end = false;
                                a.exact_pred = None;
                                a.exact_logits = None;
                            }
                        }

                        let df2_from = if let Some(ref df2) = self.dflash2 {
                            let skipped = meta.len.saturating_sub(df2.cfg.sliding_window);
                            let count = meta.len - skipped;
                            if count < df2.cfg.sliding_window {
                                df2.reset_state(gpu)?;
                            }
                            if count > 0 {
                                df2.commit_staged_taps_from(gpu, meta.off + skipped, count, skipped as u32)?;
                            }
                            skipped
                        } else {
                            meta.len
                        };

                        let slot_idx = self.choose_anchor_slot(
                            AnchorBank::Bank(bi),
                            meta.len,
                            prefix_cache::AnchorKind::PromptEnd,
                            KNOWN,
                            Some((bi, 0)),
                        );
                        if let Some(si) = slot_idx {
                            let ps = &mut self.prefix_slots[si];
                            ps.park = Default::default();
                            ps.tokens.clear();
                            ps.has_res_end = false;
                            ps.exact_pred = None;
                            ps.exact_logits = None;
                        }

                        let tail_z = (meta.len & !3) & 4095;
                        let tail_rem = meta.len % 4;
                        {
                            let bank = &self.attn_banks[bi];
                            let own = &self.lanes.as_ref().unwrap().bufs[meta.lane];
                            let pf = self.prefill.as_ref().unwrap();
                            let bank_kv_stride = bank.cap as u64 * self.kv_token_bytes;
                            let bank_pool_stride = (bank.cap as u64 / 4) * idx_bytes;
                            let kv_src_off = meta.off as u64 * self.kv_token_bytes;
                            let kv_bytes = meta.len as u64 * self.kv_token_bytes;
                            let pool_cnt = (meta.len / 4) as u64;
                            let pool_src_off = meta.pbase as u64 * idx_bytes;
                            let pool_bytes = pool_cnt * idx_bytes;

                            let mut items = Vec::with_capacity(16 + 4 * self.n_qsa_total);
                            for layer in 0..self.n_qsa_total as u64 {
                                items.push(Item::Copy(
                                    &self.keep[self.i_kv_cache],
                                    layer * live_kv_stride + kv_src_off,
                                    &bank.kv,
                                    layer * bank_kv_stride,
                                    kv_bytes,
                                ));
                            }
                            if pool_bytes > 0 {
                                for layer in 0..self.n_qsa_total as u64 {
                                    items.push(Item::Copy(
                                        &self.keep[self.i_idx_pool],
                                        layer * live_pool_stride + pool_src_off,
                                        &bank.pool,
                                        layer * bank_pool_stride,
                                        pool_bytes,
                                    ));
                                }
                            }
                            if tail_rem > 0 {
                                let src_tail = (meta.off + tail_z) as u64 * idx_bytes;
                                let dst_tail = tail_z as u64 * idx_bytes;
                                let rem_bytes = tail_rem as u64 * idx_bytes;
                                for layer in 0..self.n_qsa_total as u64 {
                                    items.push(Item::Copy(
                                        &self.keep[self.i_idx_raw],
                                        layer * ring_layer_bytes + src_tail,
                                        &own.idx_raw,
                                        layer * ring_layer_bytes + dst_tail,
                                        rem_bytes,
                                    ));
                                }
                            }
                            if let Some(ref df2) = self.dflash2 {
                                df2.append_lane_from_live(meta.lane, &mut items);
                            }
                            if let Some(si) = slot_idx {
                                let ps = &self.prefix_slots[si];
                                items.push(Item::Copy(&own.gdn_state, 0, &self.keep[ps.i_gdn], 0, own.gdn_state.size));
                                items.push(Item::Copy(&own.gdn_conv, 0, &self.keep[ps.i_gconv], 0, own.gdn_conv.size));
                                items.push(Item::Copy(&own.ple_conv, 0, &self.keep[ps.i_pconv], 0, own.ple_conv.size));
                                items.push(Item::Copy(
                                    pf.buf(pf.i_pf_res_hc),
                                    meta.end_tok as u64 * hc_bytes,
                                    &self.keep[ps.i_res_end],
                                    0,
                                    hc_bytes,
                                ));
                                if tail_rem > 0 {
                                    let src_tail = (meta.off + tail_z) as u64 * idx_bytes;
                                    let rem_bytes = tail_rem as u64 * idx_bytes;
                                    for layer in 0..self.n_qsa_total as u64 {
                                        items.push(Item::Copy(
                                            &self.keep[self.i_idx_raw],
                                            layer * ring_layer_bytes + src_tail,
                                            &self.keep[ps.i_idx_tail],
                                            layer * tail_layer_bytes,
                                            rem_bytes,
                                        ));
                                    }
                                }
                                if let (Some(df2), Some(i_dkv)) = (&self.dflash2, ps.i_df2_kv) {
                                    if df2_from < meta.len {
                                        df2.append_save_kv_items(&self.keep[i_dkv], &mut items);
                                    }
                                }
                            }
                            gpu.run_items(&items, 1)?;
                        }

                        let tick = self.next_tick();
                        let bank = &mut self.attn_banks[bi];
                        bank.tokens.extend_from_slice(req.prompt);
                        bank.mtp_kv_len = 0;
                        bank.last_prompt_len = meta.len;
                        bank.last_used_tick = tick;

                        if let Some(si) = slot_idx {
                            if post.cap_logits.is_some() {
                                evict_oldest_exact_logits_slot(&mut self.prefix_slots);
                            }
                            let ps = &mut self.prefix_slots[si];
                            ps.bank = AnchorBank::Bank(bi);
                            ps.tokens.extend_from_slice(req.prompt);
                            ps.has_mtp = false;
                            ps.df2_from = df2_from;
                            ps.kind = prefix_cache::AnchorKind::PromptEnd;
                            ps.worth = KNOWN;
                            ps.last_used_tick = tick;
                            ps.tail_base_slot = tail_z as u32;
                            ps.has_res_end = true;
                            ps.exact_pred = Some(post.raw_pred);
                            ps.exact_logits = post.cap_logits;
                        }

                        let toks = req.prompt.to_vec();
                        let placeholder = Lane {
                            bank: bi,
                            next: post.chosen,
                            pending: None,
                            df2_from,
                            prompt_len: meta.len,
                            left: req.max_new - 1,
                            drafting: false,
                            in_think: false,
                            sample: None,
                            draft_rng: None,
                            burst: ShadowBurstDrafter::new(&[], None, &[]),
                            policy: DraftPolicy::new(StepCosts::untimed(true), false),
                            stops: Vec::new(),
                            need_exact_rewind: false,
                            toks: Vec::new(),
                        };
                        let l = self.lanes.as_mut().unwrap();
                        l.lanes[meta.lane] = Some(placeholder);
                        deferred.push(DeferredLane {
                            lane: meta.lane,
                            bank: bi,
                            first: post.chosen,
                            toks,
                            df2_from,
                            req,
                            rng: post.rng,
                        });
                        slot_results[meta.orig_idx] = Some(Ok(Admitted {
                            first: Some(post.chosen),
                            cached_tokens: 0,
                            outcome: Admission::Lane(meta.lane),
                        }));
                    }
                    self.truncate_df2_kv(0);
                    Ok(())
                })();
                if let Err(e) = seg_res {
                    if let Some(ple) = self.ple_table.as_mut() {
                        ple.finish_prefetch();
                    }
                    for &orig_idx in &seg_indices {
                        if slot_results[orig_idx].is_none() {
                            slot_results[orig_idx] = Some(Err(anyhow::anyhow!("{e:#}")));
                        }
                    }
                }
            }
        }

        for (idx, req) in reqs.iter().enumerate() {
            if slot_results[idx].is_some() {
                continue;
            }
            if req.prompt.is_empty() {
                slot_results[idx] = Some(Err(anyhow::anyhow!("empty prompt")));
                continue;
            }
            let free_lane = {
                let l = self.lanes.as_ref().unwrap();
                l.lanes
                    .iter()
                    .enumerate()
                    .take(l.bufs.len())
                    .find(|(li, s)| s.is_none() && !deferred.iter().any(|d| d.lane == *li))
                    .map(|(li, _)| li)
            };
            let Some(lane) = free_lane else {
                slot_results[idx] = Some(Ok(Admitted {
                    first: None,
                    cached_tokens: 0,
                    outcome: Admission::Alone(Why::AllLanesTaken),
                }));
                continue;
            };

            let cancel_flag = cancels.get(idx).and_then(|c| c.clone());
            self.set_cancel_flag(cancel_flag.clone());
            let _cancel_scope = cancel_flag.map(cancel::scope);
            if self.is_cancelled() {
                slot_results[idx] = Some(Err(anyhow::anyhow!("generation cancelled by client")));
                continue;
            }

            let res: Result<Admitted> = (|| {
                let cached = self.restore_prefix_or_reset(gpu, req.prompt, false)?;
                let exact_hit = if cached == req.prompt.len() {
                    self.take_restored_exact()
                } else {
                    self.clear_restored_exact();
                    None
                };
                let mut rng = req.sample.map(|(_, seed)| Rng::new(seed));
                let sample = req.sample.map(|(cfg, _)| cfg);
                let next_ple = reqs.get(idx + 1).map(|r| r.prompt);
                let (first, pending_ft) = self.first_token_inner(
                    gpu,
                    &req.prompt[cached..],
                    false,
                    exact_hit,
                    sample,
                    rng.as_mut(),
                    None,
                    true,
                    next_ple,
                )?;
                let emitted = req.max_new > 0;
                let keep_going = emitted && on_first(idx, self, first, cached);
                let admitted = |outcome| {
                    Ok(Admitted {
                        first: emitted.then_some(first),
                        cached_tokens: cached,
                        outcome,
                    })
                };
                if req.max_new <= 1 || !keep_going {
                    if let Some(p) = pending_ft {
                        let _ = self.finish_first_token_ckpt(gpu, p, false, None);
                    }
                    return admitted(Admission::Done);
                }

                let mut lane_copied = false;
                if let Some(p) = pending_ft {
                    lane_copied = self.finish_first_token_ckpt(gpu, p, false, Some(lane))?;
                }
                if self.bank_for_lane().is_none() {
                    lane_copied = self.save_prefix_ckpt_exact_inner(
                        gpu,
                        false,
                        None,
                        None,
                        prefix_cache::AnchorKind::PromptEnd,
                        (!lane_copied).then_some(lane),
                    )?;
                }
                let Some(bank) = self.bank_for_lane() else {
                    return admitted(Admission::Alone(Why::Memory));
                };
                if !lane_copied {
                    let mut items = Vec::with_capacity(8);
                    self.append_lane_from_live_items(lane, &mut items);
                    gpu.run_items(&items, 1)?;
                }
                let toks = self.tok_hist.clone();
                let df2_from = self.df2_from_at(toks.len());
                // Reserve this lane's bank immediately so subsequent items in the batch cannot reuse/overwrite it.
                let placeholder = Lane {
                    bank,
                    next: first,
                    pending: None,
                    df2_from,
                    prompt_len: toks.len(),
                    left: req.max_new - 1,
                    drafting: false,
                    in_think: false,
                    sample: None,
                    draft_rng: None,
                    burst: ShadowBurstDrafter::new(&[], None, &[]),
                    policy: DraftPolicy::new(StepCosts::untimed(true), false),
                    stops: Vec::new(),
                    need_exact_rewind: false,
                    toks: Vec::new(),
                };
                let l = self.lanes.as_mut().unwrap();
                l.lanes[lane] = Some(placeholder);
                deferred.push(DeferredLane { lane, bank, first, toks, df2_from, req, rng });
                admitted(Admission::Lane(lane))
            })();
            slot_results[idx] = Some(res);
        }
        self.set_cancel_flag(None);
        results.extend(slot_results.into_iter().map(|r| r.expect("every request produces a result")));

        // Finalize deferred drafter shortlist observation + `ShadowBurstDrafter` setup after all
        // requests in the batch have emitted token 0.
        if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc) {
            if alone_before && !deferred.is_empty() {
                let _ = df2.restart_shortlist(gpu, sc);
            }
            for d in &deferred {
                let _ = df2.observe_tokens(gpu, sc, d.req.prompt);
                let _ = df2.observe_tokens(gpu, sc, d.req.prediction.unwrap_or_default());
                let _ = df2.observe_tokens(gpu, sc, &[d.first]);
            }
        }
        let step_costs = self.step_costs;
        let spec_reject = self.spec_reject;
        let relax_think = self.relax_think;
        let acc_greedy = self.verify_budget.acceptance(false);
        let acc_sampled = self.verify_budget.acceptance(true);
        for d in deferred {
            let sample = d
                .req
                .sample
                .filter(|(cfg, _)| cfg.temp > 0.0)
                .map(|(cfg, _)| (cfg.clone(), d.rng.expect("a seed comes with it")));
            let draft_rng = d
                .req
                .sample
                .filter(|(cfg, _)| cfg.temp > 0.0)
                .map(|(_, seed)| Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9));
            let costs = step_costs.map(|t| if sample.is_none() { t.greedy } else { t.sampled });
            let mut policy = DraftPolicy::new(costs.unwrap_or_else(|| StepCosts::untimed(true)), costs.is_some());
            if sample.is_none() || !spec_reject {
                policy.set_acceptance(if sample.is_some() { acc_sampled } else { acc_greedy });
            } else {
                policy.set_acceptance(crate::qwen4_spec::Acceptance::LEGACY);
            }
            let in_think = relax_think.is_some_and(|rc| rc.state_after(&d.toks, d.first));
            let state = Lane {
                bank: d.bank,
                next: d.first,
                pending: None,
                df2_from: d.df2_from,
                prompt_len: d.toks.len(),
                left: d.req.max_new - 1,
                drafting: d.req.n_draft > 0
                    || d.req.prediction.is_some_and(|p| !p.is_empty())
                    || !d.req.shadow_views.is_empty(),
                in_think,
                sample,
                draft_rng,
                burst: ShadowBurstDrafter::new(&d.toks, d.req.prediction, d.req.shadow_views),
                policy,
                stops: Vec::new(),
                need_exact_rewind: false,
                toks: d.toks,
            };
            let l = self.lanes.as_mut().unwrap();
            l.lanes[d.lane] = Some(state);
        }
        results
    }

    /// Append the GPU copies that initialize `lane`'s private recurrent/index/drafter buffers from live state.
    pub(super) fn append_lane_from_live_items<'a>(&'a self, lane: usize, items: &mut Vec<Item<'a>>) {
        let own = &self.lanes.as_ref().unwrap().bufs[lane];
        let k = |i: usize| &self.keep[i];
        items.push(Item::Copy(k(self.i_gdn_state), 0, &own.gdn_state, 0, own.gdn_state.size));
        items.push(Item::Copy(k(self.i_gdn_conv), 0, &own.gdn_conv, 0, own.gdn_conv.size));
        items.push(Item::Copy(k(self.i_ple_conv), 0, &own.ple_conv, 0, own.ple_conv.size));
        items.push(Item::Copy(k(self.i_idx_raw), 0, &own.idx_raw, 0, own.idx_raw.size));
        if let Some(df2) = &self.dflash2 {
            df2.append_lane_from_live(lane, items);
        }
    }

    /// The live conversation's bank, if a lane can have it.
    fn bank_for_lane(&self) -> Option<usize> {
        self.live_bank_idx.filter(|&b| !self.lane_owns(b) && self.attn_banks[b].tokens == self.tok_hist)
    }

    /// Supply stop token IDs for an admitted lane so GPU `DecodeAhead` (`SpecVerifierGpu`) stops at the exact token.
    pub fn set_lane_stops(&mut self, lane: usize, stops: &[u32]) {
        if let Some(l) = self.lanes.as_mut() {
            if let Some(Some(st)) = l.lanes.get_mut(lane) {
                st.stops.clear();
                st.stops.extend_from_slice(stops);
            }
        }
    }

    /// One round: commit what the last one accepted, draft for every lane, verify all drafts in one pass, and hand the
    /// accepted tokens to `sink(lane, token)`, which returns `false` to end that lane's reply. Returns the lanes that ended.
    /// The turn's end goes to the prefix cache. If a sink stops inside an already committed draft
    /// during another prompt's prefill, only the stopped lane's prompt is retained.
    ///
    /// After an error all lanes are gone, without a trace in the prefix cache but for their prompts.
    pub fn lanes_round(&mut self, gpu: &Gpu, sc: Option<&Sidecar>, sink: &mut dyn FnMut(usize, u32) -> bool) -> Result<Vec<(usize, LaneEnd)>> {
        if self.running_lanes() == 0 {
            return Ok(Vec::new());
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let round = self.lanes_round_inner(gpu, sc, sink);
        if round.is_err() {
            let _ = self.drain_pending_lanes_draft(gpu);
            self.drop_lanes();
        }
        round
    }

    fn lanes_round_inner(&mut self, gpu: &Gpu, sc: Option<&Sidecar>, sink: &mut dyn FnMut(usize, u32) -> bool) -> Result<Vec<(usize, LaneEnd)>> {
        let t0 = Instant::now();
        let mut ended = Vec::new();
        for i in self.lanes.as_ref().unwrap().running() {
            if let Err(why) = self.room_for_pass(gpu, i)? {
                self.close_lane(gpu, i)?;
                ended.push((i, LaneEnd::Alone(why)));
            }
        }
        let running = self.lanes.as_ref().unwrap().running();
        if running.is_empty() {
            return Ok(ended);
        }

        let (draft_before, pass_before) = {
            let l = self.lanes.as_ref().unwrap();
            (l.totals.draft_secs, l.totals.pass_secs)
        };
        let (mut trees, bursts, drafted) = self.draft_for_lanes(gpu, sc, &running)?;
        let verify_all = std::env::var("LUNATIC_VERIFY_ROWS").is_ok_and(|v| v == "all");
        let cost_idx = {
            let l = self.lanes.as_ref().unwrap();
            lanes_pass_cost_idx(
                self.relax_think,
                running.iter().zip(&trees).map(|(&i, t)| {
                    let lane = l.lanes[i].as_ref().unwrap();
                    (lane.sample.is_some(), lane.in_think, t.tokens.as_slice())
                }),
            )
        };
        let reach: Vec<&[f32]> = trees.iter().map(|t| &t.cum_probs[1..]).collect();
        let rows = share_rows_calibrated(&reach, &self.lanes.as_ref().unwrap().pass_costs[cost_idx], PASS_ROWS, verify_all);
        trees.iter_mut().zip(&rows).for_each(|(t, &n)| t.truncate(n));
        // Pack lanes into canonical tight slot templates (widest slots first, deterministic tie-break by lane order)
        // so 3 lanes fit e.g. `6+5+5=16`, `6+6+4=16`, `7+5+4=16`, or `8+4+4=16` inside `FRAGS=1` with only ~6-8
        // unique `(width, first)` recordings per lane.
        let slot_w = lane_slot_widths(&rows);
        let mut order: Vec<usize> = (0..running.len()).collect();
        order.sort_by_key(|&j| (std::cmp::Reverse(slot_w[j]), j));
        let mut first = 0;
        let parts: Vec<Part> = order
            .iter()
            .map(|&j| {
                let width = slot_w[j];
                first += width;
                Part { lane: running[j], first: first - width, width, tree: &trees[j] }
            })
            .collect();
        let pass_width = first;
        let active_rows: usize = parts.iter().map(|p| p.tree.tokens.len()).sum();
        let obs_cost_idx = {
            let l = self.lanes.as_ref().unwrap();
            lanes_pass_cost_idx(
                self.relax_think,
                parts.iter().map(|p| {
                    let lane = l.lanes[p.lane].as_ref().unwrap();
                    (lane.sample.is_some(), lane.in_think, p.tree.tokens.as_slice())
                }),
            )
        };

        let use_da_round = crate::qwen4_decode_ahead::decode_ahead_enabled()
            && self.relax_think.is_none()
            && self.dflash2.is_some()
            && self.decode_ahead.as_ref().is_some_and(|da| da.has_lanes_pipes())
            && parts.len() <= crate::spec_gpu::SPEC_DEFAULT_MAX_LANES
            && parts.iter().all(|p| {
                let lane = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().unwrap();
                p.width > 0
                    && p.width <= 16
                    && !p.tree.tokens.is_empty()
                    && lane.stops.len() <= crate::spec_gpu::SPEC_MAX_STOPS
                    && match lane.sample.as_ref() {
                        None => true,
                        Some((cfg, _)) => !crate::sample::is_sampled_temp_f32(cfg.temp) || self.use_gpu_reject(cfg),
                    }
            });

        let mut seen: Vec<u32> = Vec::new();
        let mut budget_batches: Vec<(bool, Vec<crate::qwen4_spec::BudgetLabel>)> = Vec::with_capacity(parts.len());
        let mut lookup_batches: Vec<(bool, usize, LookupOutcome)> = Vec::with_capacity(parts.len());
        struct PostLaneBook {
            lane: usize,
            j: usize,
            kept: Vec<u32>,
            path: Vec<usize>,
            bonus: u32,
            tree_tokens_len: usize,
            raw_pred_acc: f32,
            ended: bool,
        }
        let mut post_books: Vec<PostLaneBook> = Vec::with_capacity(parts.len());

        if use_da_round {
            let mut spec_ins = Vec::with_capacity(parts.len());
            let mut reject_ins = Vec::with_capacity(parts.len());
            let mut da_cfgs = Vec::with_capacity(parts.len());
            let mut any_sampled = false;
            {
                let l = self.lanes.as_ref().unwrap();
                for p in &parts {
                    let lane = l.lanes[p.lane].as_ref().unwrap();
                    let mut si = crate::spec_gpu::SpecLaneIn::default();
                    si.row_offset = p.first as u32;
                    si.max_retained = lane.left as u32;
                    let mut pars = Vec::with_capacity(p.tree.tokens.len());
                    pars.push(-1i32);
                    for k in 1..p.tree.tokens.len() {
                        pars.push(if p.tree.is_linear { (k - 1) as i32 } else { p.tree.parents[k] as i32 });
                    }
                    si.set_tree(&p.tree.tokens, &pars);
                    let _ = si.set_stops(&lane.stops);
                    let mut rej = crate::qwen4_decode_ahead::Q4RejectLaneIn::default();
                    if let Some((ref cfg, ref rng)) = lane.sample {
                        if crate::sample::is_sampled_temp_f32(cfg.temp) {
                            any_sampled = true;
                            si.input_mode = crate::spec_gpu::SPEC_INPUT_TOP64;
                            si.set_sample_cfg(cfg);
                            rej.set_rng(rng);
                            rej.mode = crate::qwen4_decode_ahead::Q4_REJECT_MODE_SPEC_REJECT;
                            if !p.tree.proposals.is_empty() {
                                rej.set_proposals(&p.tree.proposals, &p.tree.is_deterministic);
                            }
                        } else {
                            si.input_mode = crate::spec_gpu::SPEC_INPUT_WINNERS;
                            rej.mode = crate::qwen4_decode_ahead::Q4_REJECT_MODE_GREEDY;
                        }
                    } else {
                        si.input_mode = crate::spec_gpu::SPEC_INPUT_WINNERS;
                        rej.mode = crate::qwen4_decode_ahead::Q4_REJECT_MODE_GREEDY;
                    }
                    spec_ins.push(si);
                    reject_ins.push(rej);
                    da_cfgs.push(crate::qwen4_decode_ahead::Q4DaLaneCfg {
                        start_pos: lane.toks.len() as u32,
                        first_row: p.first as u32,
                        width: p.width as u32,
                        target_lane: p.lane as u32,
                        live_slot: 0,
                        n_state_slots: 1,
                        flags: if !p.tree.is_linear { crate::qwen4_decode_ahead::Q4_DA_FLAG_TREE } else { 0 },
                        rpos: 0,
                    });
                }
            }
            let draft_slot_lanes: Vec<usize> = {
                let l = self.lanes.as_ref().unwrap();
                let all_draft = parts.iter().all(|p| {
                    let lane = l.lanes[p.lane].as_ref().unwrap();
                    lane.drafting && lane.left > 1
                });
                if all_draft {
                    parts.iter().map(|p| p.lane).collect()
                } else {
                    Vec::new()
                }
            };
            let include_head = !draft_slot_lanes.is_empty()
                && self.dflash2.as_ref().is_some_and(|df2| !df2.has_shortlist());

            let (outs, new_rngs, tail_tk) = self.pass_for_lanes_da_async(
                gpu,
                &parts,
                &spec_ins,
                any_sampled.then_some(reject_ins.as_slice()),
                &da_cfgs,
                any_sampled,
                &draft_slot_lanes,
                include_head,
            )?;
            if self.cfg.vocab_size >= 4096 && std::env::var_os("LUNATIC_SPEC_COSTS").is_none() {
                let l = self.lanes.as_mut().unwrap();
                let draft_ms = ((l.totals.draft_secs - draft_before) * 1e3) as f32;
                let pass_ms = ((l.totals.pass_secs - pass_before) * 1e3) as f32;
                l.pass_costs[obs_cost_idx].observe_round(pass_width, running.len(), active_rows, draft_ms, pass_ms);
            }

            let mut any_early_sink_stop = false;
            for (b, part) in parts.iter().enumerate() {
                let out = outs[b];
                let gpu_retained = (out.retained_count as usize).clamp(1, part.tree.tokens.len());
                let mut path = Vec::with_capacity(gpu_retained - 1);
                for s in 1..gpu_retained {
                    path.push(out.retained_rows[s] as usize);
                }
                let bonus = out.output_tokens[gpu_retained - 1];
                let l = self.lanes.as_mut().unwrap();
                let lane = l.lanes[part.lane].as_mut().unwrap();
                if let (Some(rngs), Some((cfg, rng))) = (new_rngs.as_ref(), lane.sample.as_mut()) {
                    if crate::sample::is_sampled_temp_f32(cfg.temp) {
                        rng.set_state(rngs[b]);
                    }
                }
                let mut end = None;
                let mut n = 1;
                for &tok in &out.output_tokens[..gpu_retained] {
                    lane.next = tok;
                    lane.left -= 1;
                    l.totals.tokens += 1;
                    seen.push(tok);
                    if !sink(part.lane, tok) {
                        end = Some(LaneEnd::Stopped);
                    } else if lane.left == 0 {
                        end = Some(LaneEnd::Length);
                    }
                    if end.is_some() || n >= gpu_retained {
                        break;
                    }
                    n += 1;
                }
                if n < gpu_retained {
                    lane.need_exact_rewind = true;
                    any_early_sink_stop = true;
                }
                let kept: Vec<u32> = [0].iter().chain(&path[..n - 1]).map(|&node| part.tree.tokens[node]).collect();
                // Target state (`ReplaySSM` + `Q4_OP_TREE_COMPACT_KV`) ALREADY committed in `main_cmd`
                // and DFlash-2 taps are ALREADY committing in `tail_cmd`.
                lane.pending = None;
                lane.toks.extend_from_slice(&kept);
                let j = running.iter().position(|&i| i == part.lane).expect("a running lane");
                if drafted[j] && (lane.sample.is_none() || !self.spec_reject) {
                    budget_batches.push((lane.sample.is_some(), part.tree.budget_labels(&path, bonus)));
                }
                if let Some(ref bp) = bursts[j] {
                    if bp.match_len >= 3 && !bp.from_prediction {
                        let out_l = part.tree.lookup_outcome(&bp.tokens, &path, bonus);
                        if !out_l.verified.is_empty() {
                            lookup_batches.push((lane.sample.is_some(), bp.match_len, out_l));
                        }
                    }
                }
                l.totals.turns += 1;
                l.totals.rows += part.tree.tokens.len();
                ended.extend(end.map(|e| (part.lane, e)));
                post_books.push(PostLaneBook {
                    lane: part.lane,
                    j,
                    kept,
                    path,
                    bonus,
                    tree_tokens_len: part.tree.tokens.len(),
                    raw_pred_acc: part.tree.raw_pred_acc,
                    ended: end.is_some(),
                });
            }

            let can_keep_da = ended.is_empty()
                && !any_early_sink_stop
                && !draft_slot_lanes.is_empty()
                && running.iter().all(|&i| {
                    let l = self.lanes.as_ref().unwrap();
                    let lane = l.lanes[i].as_ref().unwrap();
                    lane.drafting
                        && lane.left > 0
                        && lane.toks.len() + 8 <= self.attn_banks[lane.bank].cap
                        && lane.toks.len() + 8 <= self.ctx_rows().min(self.ctx as usize)
                });
            if can_keep_da {
                let anchor_meta: Vec<(usize, u32, u32)> = {
                    let l = self.lanes.as_ref().unwrap();
                    draft_slot_lanes
                        .iter()
                        .map(|&lane_id| {
                            let lane = l.lanes[lane_id].as_ref().unwrap();
                            (lane_id, lane.next, lane.toks.len() as u32)
                        })
                        .collect()
                };
                if include_head {
                    self.lanes.as_mut().unwrap().pending_draft = Some(PendingAsyncLaneDraft::DecodeAhead {
                        tail_ticket: tail_tk,
                        head_ticket: None,
                        needs_head: false,
                        anchors: anchor_meta,
                        deferred_observed: Vec::new(),
                    });
                } else if self.dflash2.as_ref().is_some_and(|df2| !df2.needs_observe(&seen)) {
                    // Queue deferred draft head IMMEDIATELY onto Ticket 3 while 5 draft layers execute!
                    let head_runs = self.dflash2.as_ref().unwrap().lanes_da_head_runs(draft_slot_lanes.len())?;
                    let htk = match gpu.submit_runs_async(&head_runs) {
                        Ok(t) => t,
                        Err(err) => {
                            let _ = gpu.settle_async();
                            return Err(err);
                        }
                    };
                    self.lanes.as_mut().unwrap().pending_draft = Some(PendingAsyncLaneDraft::DecodeAhead {
                        tail_ticket: tail_tk,
                        head_ticket: Some(htk),
                        needs_head: false,
                        anchors: anchor_meta,
                        deferred_observed: Vec::new(),
                    });
                } else {
                    self.lanes.as_mut().unwrap().pending_draft = Some(PendingAsyncLaneDraft::DecodeAhead {
                        tail_ticket: tail_tk,
                        head_ticket: None,
                        needs_head: true,
                        anchors: anchor_meta,
                        deferred_observed: seen.clone(),
                    });
                }
            } else {
                // Drain `tail_tk` so DFlash-2 tap commits complete before `close_lane` or next round.
                match gpu.wait_cmd(tail_tk) {
                    Ok(secs) => self.lanes.as_mut().unwrap().totals.draft_gpu_secs += secs,
                    Err(err) => {
                        let _ = gpu.settle_async();
                        return Err(err);
                    }
                }
            }
        } else {
            self.pass_for_lanes(gpu, &parts, false)?;
            if self.cfg.vocab_size >= 4096 && std::env::var_os("LUNATIC_SPEC_COSTS").is_none() {
                let l = self.lanes.as_mut().unwrap();
                let draft_ms = ((l.totals.draft_secs - draft_before) * 1e3) as f32;
                let pass_ms = ((l.totals.pass_secs - pass_before) * 1e3) as f32;
                l.pass_costs[obs_cost_idx].observe_round(pass_width, running.len(), active_rows, draft_ms, pass_ms);
            }

            // Follow the target through each lane's drafts.
            let vocab = self.cfg.vocab_size as usize;
            let mut preds = [0u32; PASS_ROWS];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut preds))?;
            let mut tiles_buf = Vec::new();
            let sparse_tiles: Option<&[u32]> = self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?.map(|n| &tiles_buf[..n]);
            let logits = &self.keep[self.i_logits];
            assert!(logits.host_visible && logits.size >= (PASS_ROWS * vocab * 4) as u64);
            // SAFETY: in bounds and page-aligned, and the GPU is done with it until the next submission, after the last use.
            let logits: &[f32] = unsafe { std::slice::from_raw_parts(logits.ptr as *const f32, PASS_ROWS * vocab) };
            let spec_reject = self.spec_reject;
            let relax_think = self.relax_think;
            let walk = |part: &Part, sample: &mut Option<(SampleCfg, Rng)>, in_think: bool, stops: &[u32], left: usize| {
                if let Some((ref cfg, ref mut rng)) = *sample {
                    if spec_reject
                        && relax_think.is_none()
                        && !cfg.has_presence_penalty()
                        && crate::sample::is_sampled_temp_f32(cfg.temp)
                        && cfg.top_k > 0
                        && cfg.top_k <= crate::spec_gpu::SPEC_TOP_K as u32
                        && part.tree.tokens.len() <= crate::qwen4_decode_ahead::Q4_REJECT_MAX_NODES
                        && stops.len() <= crate::spec_gpu::SPEC_MAX_STOPS
                    {
                        let t = part.tree;
                        let mut si = crate::spec_gpu::SpecLaneIn::default();
                        si.row_offset = 0;
                        si.max_retained = left as u32;
                        let mut pars = Vec::with_capacity(t.tokens.len());
                        pars.push(-1i32);
                        for k in 1..t.tokens.len() {
                            pars.push(if t.is_linear { (k - 1) as i32 } else { t.parents[k] as i32 });
                        }
                        si.set_tree(&t.tokens, &pars);
                        let _ = si.set_stops(stops);
                        si.input_mode = crate::spec_gpu::SPEC_INPUT_TOP64;
                        si.set_sample_cfg(cfg);
                        let mut rej = crate::qwen4_decode_ahead::Q4RejectLaneIn::default();
                        rej.set_rng(rng);
                        rej.mode = crate::qwen4_decode_ahead::Q4_REJECT_MODE_SPEC_REJECT;
                        if !t.proposals.is_empty() {
                            rej.set_proposals(&t.proposals, &t.is_deterministic);
                        }
                        let mut top64_all =
                            vec![crate::spec_gpu::TopPair::default(); t.tokens.len() * crate::spec_gpu::SPEC_TOP_K];
                        for node in 0..t.tokens.len() {
                            let row = part.first + node;
                            let row_lg = &logits[row * vocab..][..vocab];
                            let row_t64 = Self::cpu_extract_top64(row_lg, sparse_tiles, vocab);
                            top64_all[node * crate::spec_gpu::SPEC_TOP_K..(node + 1) * crate::spec_gpu::SPEC_TOP_K]
                                .copy_from_slice(&row_t64);
                        }
                        let (out, new_rng) = crate::qwen4_decode_ahead::verify_lane_reject_cpu(&top64_all, &[], &si, &rej);
                        rng.set_state(new_rng);
                        let retained = (out.retained_count as usize).clamp(1, t.tokens.len());
                        let mut path = Vec::with_capacity(retained - 1);
                        for s in 1..retained {
                            path.push(out.retained_rows[s] as usize);
                        }
                        return Ok((path, out.output_tokens[retained - 1]));
                    }
                }
                let t = part.tree;
                let parents = (!t.is_linear).then_some(&t.parents[..]);
                let proposals = (!t.proposals.is_empty()).then_some((&t.proposals[..], &t.is_deterministic[..]));
                let sample_pair = sample.as_mut().map(|(cfg, rng)| (&*cfg, rng));
                verify_draft_tree_relaxed(
                    &t.tokens,
                    parents,
                    proposals,
                    spec_reject,
                    sample_pair,
                    relax_think,
                    in_think,
                    |node| Ok(preds[part.first + node]),
                    |node, cfg| {
                        let row = part.first + node;
                        let row_lg = &logits[row * vocab..][..vocab];
                        Ok(match sparse_tiles {
                            Some(t) => target_distribution_sparse_tiles(row_lg, t, kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize, vocab, cfg),
                            None => target_distribution(row_lg, cfg),
                        })
                    },
                )
            };
            let l = self.lanes.as_mut().unwrap();
            let mut samplers: Vec<_> = parts
                .iter()
                .map(|p| {
                    let lane = l.lanes[p.lane].as_mut().unwrap();
                    (lane.sample.take(), lane.in_think, lane.stops.clone(), lane.left)
                })
                .collect();
            let walked: Vec<Result<(Vec<usize>, u32)>> = std::thread::scope(|scope| {
                let mut jobs = parts.iter().zip(&mut samplers);
                let own = jobs.next();
                // A draw costs a pass over the vocabulary; reading an argmax costs nothing.
                let others: Vec<_> = jobs
                    .map(|(p, (s, th, stops, left))| {
                        let th = *th;
                        let left = *left;
                        if s.is_some() || relax_think.is_some_and(|rc| rc.needs_logits(th, &p.tree.tokens)) {
                            Err(scope.spawn(move || walk(p, s, th, stops, left)))
                        } else {
                            Ok(walk(p, s, th, stops, left))
                        }
                    })
                    .collect();
                own.map(|(p, (s, th, stops, left))| walk(p, s, *th, stops, *left))
                    .into_iter()
                    .chain(others.into_iter().map(|w| w.unwrap_or_else(|t| t.join().expect("sampling"))))
                    .collect()
            });

            for ((part, (sampler, _, _, _)), walked) in parts.iter().zip(samplers).zip(walked) {
                let (path, bonus) = walked?;
                let l = self.lanes.as_mut().unwrap();
                let lane = l.lanes[part.lane].as_mut().unwrap();
                lane.sample = sampler;
                // A reply that ends on an accepted draft keeps what plain decoding would have: all tokens but the last.
                let mut end = None;
                let mut n = 1;
                for tok in path.iter().map(|&node| part.tree.tokens[node]).chain([bonus]) {
                    lane.next = tok;
                    if let Some(rc) = relax_think {
                        lane.in_think = rc.advance(lane.in_think, tok);
                    }
                    lane.left -= 1;
                    l.totals.tokens += 1;
                    seen.push(tok);
                    if !sink(part.lane, tok) {
                        end = Some(LaneEnd::Stopped);
                    } else if lane.left == 0 {
                        end = Some(LaneEnd::Length);
                    }
                    if end.is_some() || n > path.len() {
                        break;
                    }
                    n += 1;
                }
                let kept: Vec<u32> = [0].iter().chain(&path[..n - 1]).map(|&node| part.tree.tokens[node]).collect();
                let pack = pack_pending_path(&path[..n - 1], 1);
                lane.pending = Some(Pending {
                    first: part.first,
                    width: part.width,
                    n,
                    path: (!part.tree.is_linear).then_some(pack),
                    start: lane.toks.len() as u32,
                });
                lane.toks.extend_from_slice(&kept);
                let j = running.iter().position(|&i| i == part.lane).expect("a running lane");
                if drafted[j] && (lane.sample.is_none() || !self.spec_reject) {
                    budget_batches.push((lane.sample.is_some(), part.tree.budget_labels(&path, bonus)));
                }
                if let Some(ref bp) = bursts[j] {
                    if bp.match_len >= 3 && !bp.from_prediction {
                        let out = part.tree.lookup_outcome(&bp.tokens, &path, bonus);
                        if !out.verified.is_empty() {
                            lookup_batches.push((lane.sample.is_some(), bp.match_len, out));
                        }
                    }
                }
                l.totals.turns += 1;
                l.totals.rows += part.tree.tokens.len();
                ended.extend(end.map(|e| (part.lane, e)));
                post_books.push(PostLaneBook {
                    lane: part.lane,
                    j,
                    kept,
                    path,
                    bonus,
                    tree_tokens_len: part.tree.tokens.len(),
                    raw_pred_acc: part.tree.raw_pred_acc,
                    ended: end.is_some(),
                });
            }

            // Launch next round's GPU commit + draft asynchronously BEFORE CPU burst/policy/VerifyBudget/PLE bookkeeping
            // when all lanes survive with bank room and no shortlist update is needed!
            let can_async_lanes = ended.is_empty()
                && self.dflash2.as_ref().is_some_and(|df2| !df2.needs_observe(&seen))
                && running.iter().all(|&i| {
                    let l = self.lanes.as_ref().unwrap();
                    let lane = l.lanes[i].as_ref().unwrap();
                    lane.drafting
                        && lane.left > 0
                        && lane.toks.len() + 8 <= self.attn_banks[lane.bank].cap
                        && lane.toks.len() + 8 <= self.ctx_rows().min(self.ctx as usize)
                });
            if can_async_lanes {
                let e = self.cfg.n_embd as usize;
                let mut anchor_embs: Vec<Vec<f32>> = vec![vec![0.0f32; e]; running.len()];
                let mut anchor_meta: Vec<(usize, u32, u32)> = Vec::with_capacity(running.len());
                for (j, &i) in running.iter().enumerate() {
                    let (next, pos) = {
                        let lane = self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap();
                        (lane.next, lane.toks.len() as u32)
                    };
                    self.embed_token(next, &mut anchor_embs[j]);
                    anchor_meta.push((i, next, pos));
                }
                self.write_commits(gpu, &running)?;
                let l = self.lanes.as_ref().unwrap();
                let (before, commits) = l.commit_runs(&running);
                let anchors: Vec<LaneDraftAnchor<'_>> = anchor_meta
                    .iter()
                    .enumerate()
                    .map(|(j, &(lane_id, next, pos))| {
                        let lane = l.lanes[lane_id].as_ref().unwrap();
                        LaneDraftAnchor {
                            lane: lane_id,
                            anchor_tok: next,
                            anchor_emb: &anchor_embs[j],
                            ctx_pos: pos,
                            max_drafts: lane.left.min(7),
                        }
                    })
                    .collect();
                let pend = self
                    .dflash2
                    .as_mut()
                    .unwrap()
                    .submit_lanes_commit_and_draft_async(gpu, &before, &commits, &anchors)?;
                self.committed(&running);
                self.lanes.as_mut().unwrap().pending_draft = Some(PendingAsyncLaneDraft::Legacy { pend, anchors: anchor_meta });
            }
        }

        // Run CPU post-verify bookkeeping IN PARALLEL with the in-flight GPU commit+draft!
        for pb in &post_books {
            let l = self.lanes.as_mut().unwrap();
            let lane = l.lanes[pb.lane].as_mut().unwrap();
            lane.burst.push_committed(&pb.kept);
            if let Some(bp) = &bursts[pb.j] {
                let part = parts.iter().find(|p| p.lane == pb.lane).unwrap();
                let hits = bp.tokens.iter().zip(pb.path.iter().map(|&node| part.tree.tokens[node])).take_while(|&(&a, b)| a == b).count();
                let after = pb.path.get(hits).map_or(pb.bonus, |&node| part.tree.tokens[node]);
                lane.burst.record_cut_outcome(bp, hits, after);
            }
            if drafted[pb.j] {
                lane.policy.stepped(true, pb.tree_tokens_len - 1, 1 + pb.path.len(), Some(pb.raw_pred_acc));
            }
            let _ = pb.ended;
        }
        if !budget_batches.is_empty() {
            let refs: Vec<(bool, &[crate::qwen4_spec::BudgetLabel])> =
                budget_batches.iter().map(|(s, v)| (*s, v.as_slice())).collect();
            self.verify_budget.observe(&refs);
            let acc_g = self.verify_budget.acceptance(false);
            let acc_s = self.verify_budget.acceptance(true);
            let spec_reject = self.spec_reject;
            let l = self.lanes.as_mut().unwrap();
            for &i in &running {
                if let Some(lane) = l.lanes[i].as_mut() {
                    if lane.sample.is_none() || !spec_reject {
                        lane.policy.set_acceptance(if lane.sample.is_some() { acc_s } else { acc_g });
                    }
                }
            }
        }
        for (sampled, mlen, out) in lookup_batches {
            self.lookup_acceptance.observe(sampled, mlen, &out.verified, out.accepted);
        }
        drop(parts);
        if self.lanes.as_ref().unwrap().pending_draft.is_none() {
            if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc) {
                df2.observe_tokens(gpu, sc, &seen)?;
            }
        }
        for &(i, _) in ended.iter().filter(|(_, e)| !matches!(e, LaneEnd::Alone(_))) {
            self.close_lane(gpu, i)?;
        }
        let totals = &mut self.lanes.as_mut().unwrap().totals;
        totals.rounds += 1;
        totals.round_secs += t0.elapsed().as_secs_f64();
        Ok(ended)
    }

    /// Flush any deferred DFlash-2 shortlist observations queued when a `DecodeAhead` draft tail
    /// was drained outside `draft_for_lanes` (e.g. lane admission, close, or bank growth).
    fn flush_pending_lanes_observe(&mut self, gpu: &Gpu, sc: Option<&Sidecar>) -> Result<()> {
        let Some(sc) = sc else {
            return Ok(());
        };
        let obs = match self.lanes.as_mut() {
            Some(l) if !l.pending_observe.is_empty() => std::mem::take(&mut l.pending_observe),
            _ => return Ok(()),
        };
        if let Some(df2) = &mut self.dflash2 {
            df2.observe_tokens(gpu, sc, &obs)?;
        }
        Ok(())
    }

    /// Wait for any in-flight async commit+draft submission on lanes so GPU state is settled.
    pub(super) fn drain_pending_lanes_draft(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(pend) = self.lanes.as_mut().and_then(|l| l.pending_draft.take()) else {
            return Ok(());
        };
        match pend {
            PendingAsyncLaneDraft::Legacy { pend, .. } => {
                if let Some(df2) = &self.dflash2 {
                    let secs = df2.drain_pending_lanes_draft(gpu, pend)?;
                    self.lanes.as_mut().unwrap().totals.draft_gpu_secs += secs;
                }
            }
            PendingAsyncLaneDraft::DecodeAhead {
                tail_ticket,
                head_ticket,
                deferred_observed,
                ..
            } => {
                if !deferred_observed.is_empty() {
                    self.lanes.as_mut().unwrap().pending_observe.extend_from_slice(&deferred_observed);
                }
                let r1 = gpu.wait_cmd(tail_ticket);
                let r2 = if let Some(htk) = head_ticket { gpu.wait_cmd(htk) } else { Ok(0.0) };
                match (r1, r2) {
                    (Ok(s1), Ok(s2)) => {
                        self.lanes.as_mut().unwrap().totals.draft_gpu_secs += s1 + s2;
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        let _ = gpu.settle_async();
                        return Err(e);
                    }
                }
            }
        }
        Ok(())
    }

    /// Make sure that lane `i` can write 8 more rows, or say why it can't.
    fn room_for_pass(&mut self, gpu: &Gpu, i: usize) -> Result<std::result::Result<(), Why>> {
        let lane = self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap();
        let (bi, need) = (lane.bank, lane.toks.len() + 8);
        if need > self.ctx_rows().min(self.ctx as usize) {
            return Ok(Err(Why::ContextEnd));
        }
        if need <= self.attn_banks[bi].cap {
            return Ok(Ok(()));
        }
        // The pending commit moves rows in the old storage.
        self.flush_some(gpu, &[i])?;
        let toks = self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap().toks.clone();
        let rows = toks.len();
        self.attn_banks[bi].tokens = toks;
        let cap = grown_bank_capacity(need, self.ctx_rows());
        let (kv_b, pool_b) = self.bank_bytes(cap);
        let grown = self
            .check_bank_fits(gpu, bi, kv_b + pool_b, false)
            .and_then(|()| self.empty_other_banks(gpu, bi, kv_b + pool_b))
            .and_then(|()| self.copy_bank(gpu, bi, cap, rows));
        match grown {
            Ok((kv, pool)) => {
                self.replace_bank_storage(gpu, bi, kv, pool, cap);
                Ok(Ok(()))
            }
            Err(e) => {
                eprintln!("Qwen4: history bank {bi} could not grow to {need} tokens ({e}); its request goes on alone");
                Ok(Err(Why::Memory))
            }
        }
    }

    /// Drafts for the lanes `running`, and the commits of all pending rows in the same submission. Per lane its tree
    /// (at least the root), the lookup's proposal, and whether the drafter ran.
    #[allow(clippy::type_complexity)]
    fn draft_for_lanes(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        running: &[usize],
    ) -> Result<(Vec<Df2DraftTree>, Vec<Option<BurstProposal>>, Vec<bool>)> {
        let t0 = Instant::now();
        self.flush_pending_lanes_observe(gpu, sc)?;
        let mut trees: Vec<Df2DraftTree> = running.iter().map(|_| Df2DraftTree::default()).collect();
        let (mut bursts, mut drafted) = (Vec::new(), Vec::new());
        let has_df2 = self.dflash2.is_some();
        let mut anchors = vec![Vec::new(); running.len()];
        let mut ple_rows = Vec::new();
        for (j, &i) in running.iter().enumerate() {
            let lane = self.lanes.as_mut().unwrap().lanes[i].as_mut().unwrap();
            let (max_k, next) = (lane.left.min(7), lane.next);
            trees[j].clear_with_root(next);
            let bp = if lane.drafting && max_k > 0 { lane.burst.propose(next, max_k) } else { None };
            let sampled = lane.sample.is_some();
            let sure_chances = bp.as_ref().filter(|bp| has_df2 && bp.from_prompt && bp.match_len >= 3).map(|bp| {
                self.lookup_acceptance.chances(sampled, bp.match_len, max_k.min(bp.tokens.len()))
            });
            let sure = bp.as_ref().is_some_and(|bp| {
                if has_df2 {
                    bp.from_prompt
                        && (bp.from_prediction
                            || sure_chances
                                .as_deref()
                                .is_some_and(|ch| !LookupAcceptance::needs_draft(ch, 1 + max_k)))
                } else {
                    !bp.tokens.is_empty()
                }
            });
            if let (Some(bp), true) = (&bp, sure) {
                let fallback_step = if bp.from_prediction { 0.95f32 } else if has_df2 { 0.9 } else { 0.7 };
                for (k, &tok) in (0u8..).zip(bp.tokens.iter().take(max_k)) {
                    let p = if bp.from_prediction {
                        fallback_step.powi(i32::from(k) + 1)
                    } else {
                        sure_chances
                            .as_deref()
                            .and_then(|ch| ch.get(usize::from(k)).copied())
                            .unwrap_or_else(|| fallback_step.powi(i32::from(k) + 1))
                    };
                    trees[j].push_lookup(tok, k, p, p, LookupAgreement::Unknown);
                }
            }
            drafted.push(has_df2 && lane.drafting && !sure && max_k > 0);
            bursts.push(bp);
            let toks = &self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap().toks;
            if self.ple_table.is_some() {
                ple_rows.extend(self.cfg.ple_row_indices(next, &toks[toks.len().saturating_sub(2)..]));
            }
            if drafted[j] {
                anchors[j].resize(self.cfg.n_embd as usize, 0.0);
                self.embed_token(next, &mut anchors[j]);
            }
        }
        if let Some(ple) = &mut self.ple_table {
            ple.start_prefetch(&ple_rows);
        }

        let mut stoch_seeds = vec![None; running.len()];
        if self.spec_reject {
            let l = self.lanes.as_mut().unwrap();
            for (j, &i) in running.iter().enumerate() {
                if drafted[j] {
                    if let Some(drng) = l.lanes[i].as_mut().unwrap().draft_rng.as_mut() {
                        stoch_seeds[j] = Some(drng.next_u64());
                    }
                }
            }
        }
        let all = self.lanes.as_ref().unwrap().running();
        let mut pending_async = self.lanes.as_mut().unwrap().pending_draft.take();
        let picked: Vec<usize> = (0..running.len()).filter(|&j| drafted[j]).collect();
        // Check `DecodeAhead` hit (matches by lane_id regardless of `parts` slot ordering) or legacy async hit.
        let da_slot_map: Option<Vec<(usize, usize)>> = match pending_async.as_ref() {
            Some(PendingAsyncLaneDraft::DecodeAhead { anchors: pa_anchors, .. }) if pa_anchors.len() == picked.len() => {
                let l = self.lanes.as_ref().unwrap();
                let mut map = Vec::with_capacity(pa_anchors.len());
                let mut ok = true;
                for &(la, tok, pos) in pa_anchors {
                    if let Some(picked_idx) = picked.iter().position(|&j| running[j] == la) {
                        let lane = l.lanes[la].as_ref().unwrap();
                        if tok == lane.next && pos == lane.toks.len() as u32 && lane.pending.is_none() {
                            map.push((picked_idx, lane.left.min(7)));
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                ok.then_some(map)
            }
            _ => None,
        };
        let legacy_matches = match pending_async.as_ref() {
            Some(PendingAsyncLaneDraft::Legacy { anchors: pa_anchors, .. }) => {
                let l = self.lanes.as_ref().unwrap();
                pa_anchors.len() == picked.len()
                    && pa_anchors.iter().zip(&picked).all(|(&(la, tok, pos), &j)| {
                        let lane_id = running[j];
                        let lane = l.lanes[lane_id].as_ref().unwrap();
                        la == lane_id && tok == lane.next && pos == lane.toks.len() as u32 && lane.pending.is_none()
                    })
            }
            _ => false,
        };

        let secs = if let (Some(slot_to_job), true) = (da_slot_map, self.dflash2.is_some()) {
            let Some(PendingAsyncLaneDraft::DecodeAhead {
                tail_ticket,
                head_ticket,
                needs_head,
                anchors: pa_anchors,
                deferred_observed,
            }) = pending_async.take()
            else {
                unreachable!()
            };
            let t_da_wait = Instant::now();
            if let Err(e) = gpu.wait_cmd(tail_ticket) {
                let _ = gpu.settle_async();
                return Err(e);
            }
            if let Some(htk) = head_ticket {
                if let Err(e) = gpu.wait_cmd(htk) {
                    let _ = gpu.settle_async();
                    return Err(e);
                }
            } else if needs_head {
                if !deferred_observed.is_empty() {
                    if let (Some(df2), Some(sc_ref)) = (&mut self.dflash2, sc) {
                        df2.observe_tokens(gpu, sc_ref, &deferred_observed)?;
                    }
                }
                let head_runs = self.dflash2.as_ref().unwrap().lanes_da_head_runs(pa_anchors.len())?;
                gpu.submit_runs(&head_runs)?;
            }
            let secs = t_da_wait.elapsed().as_secs_f64();
            let l = self.lanes.as_ref().unwrap();
            let df2 = self.dflash2.as_mut().unwrap();
            let drafts: Vec<LaneDraft> = picked
                .iter()
                .map(|&j| {
                    let lane = l.lanes[running[j]].as_ref().unwrap();
                    LaneDraft {
                        lane: running[j],
                        anchor_tok: lane.next,
                        anchor_emb: &anchors[j],
                        ctx_pos: lane.toks.len() as u32,
                        max_drafts: lane.left.min(7),
                        policy: &lane.policy,
                        verify_all: true,
                        burst_alt: bursts[j].as_ref().filter(|bp| !bp.tokens.is_empty() && bp.match_len >= 3).map(|bp| {
                            let eff_mlen = if bp.from_prediction { bp.match_len.max(64) } else { bp.match_len };
                            (bp.tokens.as_slice(), eff_mlen)
                        }),
                        stoch: stoch_seeds[j].and_then(|seed| lane.sample.as_ref().map(|(cfg, _)| (cfg, seed))),
                    }
                })
                .collect();
            let picked_sampled: Vec<bool> = picked
                .iter()
                .map(|&j| l.lanes[running[j]].as_ref().unwrap().sample.is_some())
                .collect();
            let mut grown: Vec<Df2DraftTree> = picked.iter().map(|&j| std::mem::take(&mut trees[j])).collect();
            df2.read_lanes_draft_with_lookup(
                gpu,
                &slot_to_job,
                &drafts,
                Some(&self.lookup_acceptance),
                &picked_sampled,
                &mut grown,
            )?;
            for (j, tree) in picked.into_iter().zip(grown) {
                trees[j] = tree;
            }
            secs
        } else if legacy_matches && self.dflash2.is_some() {
            let Some(PendingAsyncLaneDraft::Legacy { pend, .. }) = pending_async.take() else {
                unreachable!()
            };
            let l = self.lanes.as_ref().unwrap();
            let df2 = self.dflash2.as_mut().unwrap();
            let drafts: Vec<LaneDraft> = picked
                .iter()
                .map(|&j| {
                    let lane = l.lanes[running[j]].as_ref().unwrap();
                    LaneDraft {
                        lane: running[j],
                        anchor_tok: lane.next,
                        anchor_emb: &anchors[j],
                        ctx_pos: lane.toks.len() as u32,
                        max_drafts: lane.left.min(7),
                        policy: &lane.policy,
                        verify_all: true,
                        burst_alt: bursts[j].as_ref().filter(|bp| !bp.tokens.is_empty() && bp.match_len >= 3).map(|bp| {
                            let eff_mlen = if bp.from_prediction { bp.match_len.max(64) } else { bp.match_len };
                            (bp.tokens.as_slice(), eff_mlen)
                        }),
                        stoch: stoch_seeds[j].and_then(|seed| lane.sample.as_ref().map(|(cfg, _)| (cfg, seed))),
                    }
                })
                .collect();
            let picked_sampled: Vec<bool> = picked
                .iter()
                .map(|&j| l.lanes[running[j]].as_ref().unwrap().sample.is_some())
                .collect();
            let mut grown: Vec<Df2DraftTree> = picked.iter().map(|&j| std::mem::take(&mut trees[j])).collect();
            let secs = df2.finish_lanes_draft_with_lookup(
                gpu,
                pend,
                &drafts,
                Some(&self.lookup_acceptance),
                &picked_sampled,
                &mut grown,
            )?;
            for (j, tree) in picked.into_iter().zip(grown) {
                trees[j] = tree;
            }
            secs
        } else {
            let mut drained_secs = 0.0;
            if let Some(pa) = pending_async.take() {
                match pa {
                    PendingAsyncLaneDraft::Legacy { pend, .. } => {
                        if let Some(df2) = &self.dflash2 {
                            drained_secs += df2.drain_pending_lanes_draft(gpu, pend)?;
                        }
                    }
                    PendingAsyncLaneDraft::DecodeAhead { tail_ticket, head_ticket, deferred_observed, .. } => {
                        let r1 = gpu.wait_cmd(tail_ticket);
                        let r2 = if let Some(htk) = head_ticket { gpu.wait_cmd(htk) } else { Ok(0.0) };
                        match (r1, r2) {
                            (Ok(s1), Ok(s2)) => drained_secs += s1 + s2,
                            (Err(e), _) | (_, Err(e)) => {
                                let _ = gpu.settle_async();
                                return Err(e);
                            }
                        }
                        if !deferred_observed.is_empty() {
                            if let (Some(df2), Some(sc_ref)) = (&mut self.dflash2, sc) {
                                df2.observe_tokens(gpu, sc_ref, &deferred_observed)?;
                            }
                        }
                    }
                }
            }
            self.write_commits(gpu, &all)?;
            let l = self.lanes.as_ref().unwrap();
            let (before, commits) = l.commit_runs(&all);
            drained_secs + if let Some(df2) = &mut self.dflash2 {
                let drafts: Vec<LaneDraft> = picked
                    .iter()
                    .map(|&j| {
                        let lane = l.lanes[running[j]].as_ref().unwrap();
                        LaneDraft {
                            lane: running[j],
                            anchor_tok: lane.next,
                            anchor_emb: &anchors[j],
                            ctx_pos: lane.toks.len() as u32,
                            max_drafts: lane.left.min(7),
                            policy: &lane.policy,
                            verify_all: true, // `share_rows_calibrated` weighs the lanes' drafts against each other
                            burst_alt: bursts[j].as_ref().filter(|bp| !bp.tokens.is_empty() && bp.match_len >= 3).map(|bp| {
                                let eff_mlen = if bp.from_prediction { bp.match_len.max(64) } else { bp.match_len };
                                (bp.tokens.as_slice(), eff_mlen)
                            }),
                            stoch: stoch_seeds[j].and_then(|seed| lane.sample.as_ref().map(|(cfg, _)| (cfg, seed))),
                        }
                    })
                    .collect();
                let picked_sampled: Vec<bool> = picked
                    .iter()
                    .map(|&j| l.lanes[running[j]].as_ref().unwrap().sample.is_some())
                    .collect();
                let mut grown: Vec<Df2DraftTree> = picked.iter().map(|&j| std::mem::take(&mut trees[j])).collect();
                let secs = df2.lanes_commit_and_draft_with_lookup(
                    gpu,
                    &before,
                    &commits,
                    &drafts,
                    Some(&self.lookup_acceptance),
                    &picked_sampled,
                    &mut grown,
                )?;
                for (j, tree) in picked.into_iter().zip(grown) {
                    trees[j] = tree;
                }
                secs
            } else {
                gpu.submit_runs(&before)?
            }
        };
        self.committed(&all);
        let totals = &mut self.lanes.as_mut().unwrap().totals;
        totals.draft_gpu_secs += secs;
        totals.draft_secs += t0.elapsed().as_secs_f64();
        Ok((trees, bursts, drafted))
    }

    /// Record what `lanes` need for committing their pending rows, and write the frames.
    fn write_commits(&mut self, gpu: &Gpu, lanes: &[usize]) -> Result<()> {
        for &i in lanes {
            let Some(p) = self.lanes.as_ref().unwrap().lanes[i].as_ref().and_then(|l| l.pending) else { continue };
            self.ensure_recording(gpu, i, Kind::Commit, p.width, p.first)?;
            let tree = if p.path.is_some() { Q4_RMODE_TREE } else { 0 };
            let mut frame = [0u32; 24];
            (frame[0], frame[2], frame[6]) = (p.start, 1, 0x5000_0000 | tree | p.n as u32);
            write_pending_path_frame(p.path, &mut frame);
            gpu.write_buf(&self.lanes.as_ref().unwrap().bufs[i].frame, bytemuck::cast_slice(&frame))?;
        }
        Ok(())
    }

    /// The pending rows of `lanes` are in their state now.
    fn committed(&mut self, lanes: &[usize]) {
        for &i in lanes {
            if let Some(lane) = &mut self.lanes.as_mut().unwrap().lanes[i] {
                lane.pending = None;
            }
        }
    }

    /// Commit the pending rows of `lanes`.
    fn flush_some(&mut self, gpu: &Gpu, lanes: &[usize]) -> Result<()> {
        self.drain_pending_lanes_draft(gpu)?;
        self.write_commits(gpu, lanes)?;
        let (before, commits) = self.lanes.as_ref().unwrap().commit_runs(lanes);
        if !before.is_empty() {
            match &mut self.dflash2 {
                Some(df2) => df2.lanes_commit_and_draft(gpu, &before, &commits, &[], &mut [])?,
                None => gpu.submit_runs(&before)?,
            };
        }
        self.committed(lanes);
        Ok(())
    }

    /// Commit what the last round accepted. Needed before anything else runs the target.
    pub(super) fn flush_lanes(&mut self, gpu: &Gpu) -> Result<()> {
        let Some(l) = &self.lanes else { return Ok(()) };
        let running = l.running();
        let flushed = self.flush_some(gpu, &running);
        if flushed.is_err() {
            let _ = self.drain_pending_lanes_draft(gpu);
            self.drop_lanes();
        }
        flushed
    }

    /// Give up all lanes. Their banks keep the prompts, below which no lane wrote.
    pub(super) fn drop_lanes(&mut self) {
        let default_costs = self
            .step_costs
            .map(|sc| [LanePassCosts::from_step_costs(sc.greedy), LanePassCosts::from_step_costs(sc.sampled)])
            .unwrap_or_else(|| [LanePassCosts::m5_pro_default(), LanePassCosts::m5_pro_default()]);
        if let Some(l) = &mut self.lanes {
            l.pending_draft = None;
            l.pass_costs = default_costs;
            l.lanes.iter_mut().for_each(|s| *s = None);
            l.recordings.iter_mut().for_each(HashMap::clear);
        }
    }

    /// End lane `i` now: its reply is complete, its client is gone, or it is to go on alone. Its state goes to the prefix
    /// cache, so that the next turn, or the same request sent again with the reply so far, resumes there. No-op for a lane
    /// that isn't running.
    pub fn lane_end(&mut self, gpu: &Gpu, i: usize) -> Result<()> {
        if self.lanes.as_ref().is_none_or(|l| l.lanes.get(i).is_none_or(Option::is_none)) {
            return Ok(());
        }
        let closed = self.close_lane(gpu, i);
        if closed.is_err() {
            let _ = self.drain_pending_lanes_draft(gpu);
            self.drop_lanes();
        }
        closed
    }

    fn close_lane(&mut self, gpu: &Gpu, i: usize) -> Result<()> {
        self.flush_some(gpu, &[i])?;
        let l = self.lanes.as_mut().unwrap();
        let lane = l.lanes[i].take().expect("a running lane");
        if lane.need_exact_rewind {
            // Custom caller sink stopped mid-round inside accepted drafts (`n < gpu_retained`),
            // so `main_cmd` already committed past `lane.toks.len()`. Truncate the bank back to
            // `prompt_len`, flush any other lanes' scratch, restore from `PromptEnd` (or earlier),
            // replay only the exact suffix in the live slot, and save the exact `GenEnd` anchor.
            let bank_idx = lane.bank;
            self.attn_banks[bank_idx].tokens.truncate(lane.prompt_len);
            self.attn_banks[bank_idx].mtp_kv_len = self.attn_banks[bank_idx].mtp_kv_len.min(lane.prompt_len);
            // Replaying even one token here would overwrite the newcomer's live state.
            // Keep PromptEnd and let a retry compute the suffix on its own turn.
            if l.prefill_paused {
                return Ok(());
            }
            self.flush_lanes(gpu)?;
            let target = lane.toks;
            let hit = self.restore_prefix_or_reset(gpu, &target, false)?;
            if hit < target.len() {
                let _ = self.prefill_fast(gpu, &target[hit..], false)?;
            }
            if target.len() > lane.prompt_len {
                let _ = self.save_prefix_ckpt_exact(gpu, false, None, None, prefix_cache::AnchorKind::GenEnd)?;
            }
            return Ok(());
        }
        let len = lane.toks.len();
        let tick = self.next_tick();
        let bank = &mut self.attn_banks[lane.bank];
        bank.tokens = lane.toks;
        bank.mtp_kv_len = bank.mtp_kv_len.min(lane.prompt_len);
        bank.last_used_tick = tick;
        if len == lane.prompt_len || self.prefix_slots.len() <= self.attn_banks.len() {
            return Ok(());
        }

        // The turn's end, as `save_prefix_ckpt_exact` saves the live one.
        let target = AnchorBank::Bank(lane.bank);
        let kind = prefix_cache::AnchorKind::GenEnd;
        let toks = self.attn_banks[lane.bank].tokens.clone();
        let live = std::mem::replace(&mut self.tok_hist, toks);
        let slot = self.choose_anchor_slot(target, len, kind, KNOWN, None);
        let toks = std::mem::replace(&mut self.tok_hist, live);
        let Some(si) = slot else { return Ok(()) };
        let ps = &mut self.prefix_slots[si];
        ps.tokens.clear();
        ps.park = Default::default();
        (ps.has_res_end, ps.has_mtp, ps.exact_pred, ps.exact_logits) = (false, false, None, None);

        let own = &self.lanes.as_ref().unwrap().bufs[i];
        let ps = &self.prefix_slots[si];
        let k = |i: usize| &self.keep[i];
        let mut items = vec![
            Item::Copy(&own.gdn_state, 0, k(ps.i_gdn), 0, own.gdn_state.size),
            Item::Copy(&own.gdn_conv, 0, k(ps.i_gconv), 0, own.gdn_conv.size),
            Item::Copy(&own.ple_conv, 0, k(ps.i_pconv), 0, own.ple_conv.size),
        ];
        let key = self.cfg.idx_head_dim as u64 * 2;
        let tail = ((len & !3) & 4095) as u64;
        for layer in 0..self.n_qsa_total as u64 {
            items.push(Item::Copy(&own.idx_raw, (layer * 4096 + tail) * key, k(ps.i_idx_tail), layer * 4 * key, 4 * key));
        }
        if let (Some(df2), Some(dst), true) = (&self.dflash2, ps.i_df2_kv, lane.df2_from < len) {
            df2.append_lane_save(i, k(dst), &mut items);
        }
        gpu.run_items(&items, 1)?;
        drop(items);
        let tick = self.next_tick();
        let ps = &mut self.prefix_slots[si];
        (ps.bank, ps.tokens, ps.df2_from) = (target, toks, lane.df2_from);
        (ps.kind, ps.worth, ps.last_used_tick, ps.tail_base_slot) = (kind, KNOWN, tick, tail as u32);
        Ok(())
    }

    fn ensure_recording(&mut self, gpu: &Gpu, i: usize, kind: Kind, width: usize, first: usize) -> Result<()> {
        let l = self.lanes.as_ref().unwrap();
        let bank_idx = l.lanes[i].as_ref().expect("a running lane").bank;
        let key = (bank_idx, kind, width, first);
        if l.recordings[i].contains_key(&key) {
            return Ok(());
        }
        let bank = &self.attn_banks[bank_idx];
        let taps = self.dflash2.as_ref().map(|d| (d.lane_taps_buf(), d.cfg.target_layers.len() * self.cfg.n_embd as usize * 2));
        let commit_backing = self.prefill.as_ref().map(|pf| pf.big2_buf());
        let rec = l.record(gpu, &self.keep, taps, commit_backing, bank, i, kind, width, first)?;
        self.lanes.as_mut().unwrap().recordings[i].insert(key, rec);
        Ok(())
    }

    /// Verify the trees of `parts` in one pass. Leaves every row's logits and argmax in `i_logits` and `i_argmax`.
    /// When `full_logits` is true, forces full exact logits (`most = 0`) even when the split ranked LM head is active.
    fn pass_for_lanes(&mut self, gpu: &Gpu, parts: &[Part], full_logits: bool) -> Result<()> {
        let t0 = Instant::now();
        let total: usize = parts.iter().map(|p| p.width).sum();
        let pass_width = total.next_multiple_of(4).clamp(4, PASS_ROWS);
        debug_assert!(parts.iter().all(|p| p.first + p.width <= pass_width));
        let short_limit = self.cfg.idx_top_k / self.cfg.idx_kpool.max(1) * 4;
        let (e, hc_dim) = (self.cfg.n_embd as usize, self.cfg.hc_dim() as usize);
        let mut kinds = Vec::new();
        let (mut used, mut ple_rows) = (0u32, Vec::new());
        if self.ple_table.is_some() {
            for p in parts {
                let lane = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().expect("a running lane");
                let (pos, n) = (lane.toks.len() as u32, p.tree.tokens.len());
                ple_rows.extend(self.ple_rows_after(&lane.toks, &p.tree.tokens, n, pos, Some(p.tree)));
            }
            self.ple_table.as_mut().unwrap().start_prefetch(&ple_rows);
        }
        self.scratch_res_in.clear();
        self.scratch_res_in.resize(pass_width * hc_dim, 0.0); // unused rows start from zeros
        let mut emb_stack = [0.0f32; 2048];
        let mut emb_heap = Vec::new();
        let emb: &mut [f32] = if e <= emb_stack.len() {
            &mut emb_stack[..e]
        } else {
            emb_heap.resize(e, 0.0);
            &mut emb_heap[..]
        };
        for p in parts {
            let lane = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().expect("a running lane");
            let (pos, n) = (lane.toks.len() as u32, p.tree.tokens.len());
            debug_assert!(n <= p.width && pos as usize + p.width <= self.attn_banks[lane.bank].cap);
            for (row, &tok) in (p.first..).zip(&p.tree.tokens) {
                used |= 1 << row;
                self.embed_token(tok, emb);
                self.scratch_res_in[row * hc_dim..][..hc_dim].chunks_exact_mut(e).for_each(|s| s.copy_from_slice(emb));
            }
            let tree = if p.tree.is_linear { 0 } else { Q4_RMODE_TREE };
            let mut frame = [0u32; 24];
            (frame[0], frame[2], frame[6]) = (pos, 1, 0x2000_0000 | tree | n as u32);
            if !p.tree.is_linear {
                p.tree.write_frame_tree(p.width, &mut frame);
            }
            gpu.write_buf(&self.lanes.as_ref().unwrap().bufs[p.lane].frame, bytemuck::cast_slice(&frame))?;
            let bank_idx = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().expect("a running lane").bank;
            let kind = Kind::Verify { short: pos + p.width as u32 <= short_limit };
            self.ensure_recording(gpu, p.lane, kind, p.width, p.first)?;
            kinds.push((bank_idx, kind, p.width, p.first));
        }
        gpu.write_buf(&self.keep[self.i_res_hc], bytemuck::cast_slice(&self.scratch_res_in))?;
        {
            let l = self.lanes.as_ref().unwrap();
            gpu.write_buf(&self.keep[l.rows.used], bytemuck::cast_slice(&[used, 0, 0, 0]))?;
            if let Some(i_cfg) = self.i_lm_cfg {
                let most = if full_logits {
                    0u32
                } else {
                    // True 5+3 split ranking (w0 5-bit + w1 3-bit residual) beats single-pass `most=0` up to
                    // top_k=64 across M=1..24 (1.46-1.51x at realistic survival, 1.05-1.10x even at 50% survival)
                    // and enables compact sparse-tile CPU sampling across all lanes.
                    let cap = kernels::qwen4_lm_head::LM_HEAD_RANKED_MAX_K;
                    let mut max_k = 1u32;
                    for p in parts {
                        let lane = l.lanes[p.lane].as_ref().unwrap();
                        if let Some((ref sc, _)) = lane.sample {
                            if sc.temp > 0.0 {
                                max_k = if sc.top_k == 0 || sc.top_k > cap { 0 } else { max_k.max(sc.top_k) };
                                if max_k == 0 {
                                    break;
                                }
                            }
                        } else if self.relax_think.is_some_and(|rc| rc.needs_logits(lane.in_think, &p.tree.tokens)) {
                            max_k = max_k.max(RELAX_THINK_GREEDY_CFG.top_k.min(cap));
                        }
                    }
                    max_k
                };
                gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[most, used, 0u32, 0u32]))?;
            }
        }

        let pass_idx = pass_width / 4 - 1;
        let allow_ple_overlap = self.ple_table.as_ref().is_some_and(|p| p.has_prefetch_in_flight())
            && std::env::var("LUNATIC_NO_ASYNC_PLE").ok().as_deref() != Some("1");
        let (pre_segs, post_segs) = {
            let pass = &self.lanes.as_ref().unwrap().passes[pass_idx];
            pass_segments(&pass.cuts, pass.cmd.n_steps(), if allow_ple_overlap { pass.pre_ple } else { None })
        };
        let dim = self.cfg.ple_emb_dim() as usize;
        let i_ple_emb = self.i_ple_emb;
        let keep = &self.keep;
        let ple_table = &mut self.ple_table;
        let scratch_ple_in = &mut self.scratch_ple_in;
        let ple_io_secs = &mut self.ple_io_secs;
        let secs = {
            let l = self.lanes.as_ref().unwrap();
            let pass = &l.passes[pass_idx];
            let recs: Vec<&Recording> = parts.iter().zip(&kinds).map(|(p, key)| &l.recordings[p.lane][key]).collect();
            let runs_pre = build_runs_from_segs(pass, &recs, &pre_segs);
            let runs_post = build_runs_from_segs(pass, &recs, &post_segs);
            gpu.submit_runs_gated(&runs_pre, &runs_post, || -> Result<()> {
                if let Some(ple) = ple_table.as_mut() {
                    let t_ple = Instant::now();
                    let n: usize = parts.iter().map(|p| p.tree.tokens.len()).sum();
                    scratch_ple_in.resize(n * dim, 0.0);
                    ple.gather_into(&ple_rows, scratch_ple_in)?;
                    let mut at = 0;
                    for p in parts {
                        let len = p.tree.tokens.len() * dim;
                        gpu.write_buf_at(
                            &keep[i_ple_emb],
                            (p.first * dim * 4) as u64,
                            bytemuck::cast_slice(&scratch_ple_in[at..at + len]),
                        )?;
                        at += len;
                    }
                    *ple_io_secs += t_ple.elapsed().as_secs_f64();
                }
                Ok(())
            })?
        };
        let totals = &mut self.lanes.as_mut().unwrap().totals;
        totals.pass_gpu_secs += secs;
        totals.pass_secs += t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// Multi-lane `DecodeAhead` verify+commit (`main_cmd` on Ticket 1 via `submit_runs_gated_async`,
    /// preserving Layer-0 PLE overlap) chained immediately with `tail_cmd` (`draft_prep + DFlash-2 tap
    /// commit + 5 draft layers [+ head]`) on Ticket 2 BEFORE waiting for Ticket 1.
    #[allow(clippy::too_many_arguments)]
    fn pass_for_lanes_da_async(
        &mut self,
        gpu: &Gpu,
        parts: &[Part],
        spec_ins: &[crate::spec_gpu::SpecLaneIn],
        reject_ins: Option<&[crate::qwen4_decode_ahead::Q4RejectLaneIn]>,
        da_cfgs: &[crate::qwen4_decode_ahead::Q4DaLaneCfg],
        any_sampled: bool,
        draft_slot_lanes: &[usize],
        include_head: bool,
    ) -> Result<(Vec<crate::spec_gpu::SpecLaneOut>, Option<Vec<u64>>, vk::GpuCmdTicket)> {
        let t0 = Instant::now();
        let total: usize = parts.iter().map(|p| p.width).sum();
        let pass_width = total.next_multiple_of(4).clamp(4, PASS_ROWS);
        debug_assert!(parts.iter().all(|p| p.first + p.width <= pass_width));
        let short_limit = self.cfg.idx_top_k / self.cfg.idx_kpool.max(1) * 4;
        let (e, hc_dim) = (self.cfg.n_embd as usize, self.cfg.hc_dim() as usize);
        let mut kinds = Vec::with_capacity(parts.len());
        let mut commit_keys = Vec::with_capacity(parts.len());
        let (mut used, mut ple_rows) = (0u32, Vec::new());
        if self.ple_table.is_some() {
            for p in parts {
                let lane = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().expect("a running lane");
                let (pos, n) = (lane.toks.len() as u32, p.tree.tokens.len());
                ple_rows.extend(self.ple_rows_after(&lane.toks, &p.tree.tokens, n, pos, Some(p.tree)));
            }
            self.ple_table.as_mut().unwrap().start_prefetch(&ple_rows);
        }
        self.scratch_res_in.clear();
        self.scratch_res_in.resize(pass_width * hc_dim, 0.0);
        let mut emb_stack = [0.0f32; 2048];
        let mut emb_heap = Vec::new();
        let emb: &mut [f32] = if e <= emb_stack.len() {
            &mut emb_stack[..e]
        } else {
            emb_heap.resize(e, 0.0);
            &mut emb_heap[..]
        };
        for p in parts {
            let lane = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().expect("a running lane");
            let (pos, n) = (lane.toks.len() as u32, p.tree.tokens.len());
            debug_assert!(n <= p.width && pos as usize + p.width <= self.attn_banks[lane.bank].cap);
            for (row, &tok) in (p.first..).zip(&p.tree.tokens) {
                used |= 1 << row;
                self.embed_token(tok, emb);
                self.scratch_res_in[row * hc_dim..][..hc_dim].chunks_exact_mut(e).for_each(|s| s.copy_from_slice(emb));
            }
            let tree = if p.tree.is_linear { 0 } else { Q4_RMODE_TREE };
            let mut frame = [0u32; 24];
            (frame[0], frame[2], frame[6]) = (pos, 1, 0x2000_0000 | tree | n as u32);
            if !p.tree.is_linear {
                p.tree.write_frame_tree(p.width, &mut frame);
            }
            gpu.write_buf(&self.lanes.as_ref().unwrap().bufs[p.lane].frame, bytemuck::cast_slice(&frame))?;
            let bank_idx = self.lanes.as_ref().unwrap().lanes[p.lane].as_ref().expect("a running lane").bank;
            let kind = Kind::Verify { short: pos + p.width as u32 <= short_limit };
            self.ensure_recording(gpu, p.lane, kind, p.width, p.first)?;
            self.ensure_recording(gpu, p.lane, Kind::Commit, p.width, p.first)?;
            kinds.push((bank_idx, kind, p.width, p.first));
            commit_keys.push((bank_idx, Kind::Commit, p.width, p.first));
        }
        gpu.write_buf(&self.keep[self.i_res_hc], bytemuck::cast_slice(&self.scratch_res_in))?;
        {
            let l = self.lanes.as_ref().unwrap();
            gpu.write_buf(&self.keep[l.rows.used], bytemuck::cast_slice(&[used, 0, 0, 0]))?;
            if let Some(i_cfg) = self.i_lm_cfg {
                let cap = kernels::qwen4_lm_head::LM_HEAD_RANKED_MAX_K;
                let mut max_k = 1u32;
                for p in parts {
                    let lane = l.lanes[p.lane].as_ref().unwrap();
                    if let Some((ref sc, _)) = lane.sample {
                        if crate::sample::is_sampled_temp_f32(sc.temp) {
                            max_k = if sc.top_k == 0 || sc.top_k > cap { 0 } else { max_k.max(sc.top_k) };
                            if max_k == 0 {
                                break;
                            }
                        }
                    }
                }
                gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[max_k, used, 0u32, 0u32]))?;
            }
        }

        // Upload `SpecLaneIn` + optional `Q4RejectLaneIn` + `Q4DaLaneCfg` and ensure cached DA recordings exist.
        let use_reject_pipe = reject_ins.is_some();
        let n_lanes = parts.len() as u32;
        let vc_key = (n_lanes, pass_width as u32, used, use_reject_pipe);
        {
            let da = self.decode_ahead.as_ref().unwrap();
            da.write_inputs(gpu, spec_ins, da_cfgs)?;
            if let Some(rejs) = reject_ins {
                da.write_reject_inputs(gpu, rejs)?;
            }
            if !self.da_lanes_vc_cache.contains_key(&vc_key) {
                let rec = da.record_verify_and_commit_prep(
                    gpu,
                    true,
                    n_lanes,
                    pass_width as u32,
                    used,
                    any_sampled || use_reject_pipe,
                    use_reject_pipe,
                )?;
                self.da_lanes_vc_cache.insert(vc_key, rec);
            }
            if !self.da_lanes_dp_cache.contains_key(&n_lanes) {
                let rec = da.record_draft_prep(gpu, true, n_lanes)?;
                self.da_lanes_dp_cache.insert(n_lanes, rec);
            }
        }

        let pass_idx = pass_width / 4 - 1;
        let allow_ple_overlap = self.ple_table.as_ref().is_some_and(|p| p.has_prefetch_in_flight())
            && std::env::var("LUNATIC_NO_ASYNC_PLE").ok().as_deref() != Some("1");
        let (pre_segs, post_segs) = {
            let pass = &self.lanes.as_ref().unwrap().passes[pass_idx];
            pass_segments(&pass.cuts, pass.cmd.n_steps(), if allow_ple_overlap { pass.pre_ple } else { None })
        };
        let dim = self.cfg.ple_emb_dim() as usize;
        let i_ple_emb = self.i_ple_emb;
        let keep = &self.keep;
        let ple_table = &mut self.ple_table;
        let scratch_ple_in = &mut self.scratch_ple_in;
        let ple_io_secs = &mut self.ple_io_secs;

        let main_tk = {
            let l = self.lanes.as_ref().unwrap();
            let pass = &l.passes[pass_idx];
            let recs: Vec<&Recording> = parts.iter().zip(&kinds).map(|(p, key)| &l.recordings[p.lane][key]).collect();
            let commit_recs: Vec<(&RecordedCmd, &[Phase])> = parts
                .iter()
                .zip(&commit_keys)
                .map(|(p, key)| {
                    let r = &l.recordings[p.lane][key];
                    (&r.cmd, &r.cuts[0][..])
                })
                .collect();
            let runs_pre = build_runs_from_segs(pass, &recs, &pre_segs);
            let mut runs_post = build_runs_from_segs(pass, &recs, &post_segs);
            runs_post.push(Run::whole(&self.da_lanes_vc_cache[&vc_key]));
            side_by_side(&commit_recs, &mut runs_post);

            gpu.submit_runs_gated_async(&runs_pre, &runs_post, || -> Result<()> {
                if let Some(ple) = ple_table.as_mut() {
                    let t_ple = Instant::now();
                    let n: usize = parts.iter().map(|p| p.tree.tokens.len()).sum();
                    scratch_ple_in.resize(n * dim, 0.0);
                    ple.gather_into(&ple_rows, scratch_ple_in)?;
                    let mut at = 0;
                    for p in parts {
                        let len = p.tree.tokens.len() * dim;
                        gpu.write_buf_at(
                            &keep[i_ple_emb],
                            (p.first * dim * 4) as u64,
                            bytemuck::cast_slice(&scratch_ple_in[at..at + len]),
                        )?;
                        at += len;
                    }
                    *ple_io_secs += t_ple.elapsed().as_secs_f64();
                }
                Ok(())
            })?
        };

        // Immediately queue `tail_cmd` on Ticket 2 BEFORE waiting for `main_tk`!
        let tap_ranges: Vec<(usize, usize, usize)> = parts.iter().map(|p| (p.lane, p.first, p.width)).collect();
        let tail_tk = {
            let dp_cmd = &self.da_lanes_dp_cache[&n_lanes];
            let df2 = self.dflash2.as_ref().unwrap();
            let mut tail_runs = vec![Run::whole(dp_cmd)];
            tail_runs.extend(df2.lanes_da_tail_runs(&tap_ranges, draft_slot_lanes, include_head)?);
            match gpu.submit_runs_async(&tail_runs) {
                Ok(tk) => tk,
                Err(err) => {
                    let _ = gpu.settle_async();
                    return Err(err);
                }
            }
        };

        let secs = match gpu.wait_cmd(main_tk) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.settle_async();
                return Err(err);
            }
        };
        let outs = match self.decode_ahead.as_ref().unwrap().read_outputs(gpu, parts.len()) {
            Ok(o) => o,
            Err(err) => {
                let _ = gpu.settle_async();
                return Err(err);
            }
        };
        let new_rngs = if use_reject_pipe {
            match self.decode_ahead.as_ref().unwrap().read_rng_states(gpu, parts.len()) {
                Ok(v) => Some(v),
                Err(err) => {
                    let _ = gpu.settle_async();
                    return Err(err);
                }
            }
        } else {
            None
        };
        let totals = &mut self.lanes.as_mut().unwrap().totals;
        totals.pass_gpu_secs += secs;
        totals.pass_secs += t0.elapsed().as_secs_f64();
        Ok((outs, new_rngs, tail_tk))
    }
}

impl Lanes {
    /// Drop every cached lane recording bound to bank `bi` before `bi`'s KV/pool buffers are replaced.
    pub(super) fn drop_bank_recordings(&mut self, bi: usize) {
        for recs in &mut self.recordings {
            recs.retain(|&(b_idx, _, _, _), _| b_idx != bi);
        }
    }

    /// The runs that commit the pending rows of `lanes` to their state, and the same rows for the drafter. The frames and
    /// recordings must be there (`write_commits`).
    fn commit_runs(&self, lanes: &[usize]) -> (Vec<Run<'_>>, Vec<LaneCommit>) {
        let (mut recs, mut commits, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        for &i in lanes {
            let Some(lane) = self.lanes[i].as_ref() else { continue };
            let Some(p) = lane.pending else { continue };
            let rec = &self.recordings[i][&(lane.bank, Kind::Commit, p.width, p.first)];
            recs.push((&rec.cmd, &rec.cuts[0][..]));
            commits.push(LaneCommit { lane: i, taps_row: p.first, count: p.n, start_pos: p.start });
        }
        side_by_side(&recs, &mut runs);
        (runs, commits)
    }
}

/// For tests: a pass with given drafts and any accepted path, and the state it leaves.
#[doc(hidden)]
impl Qwen4Gpu {
    /// Verify `(lane, rows, tree)` in one pass, the lanes' rows in this order; `rows` is `1..=8`. Every node's logits.
    /// Commits what is pending first, as a round does.
    pub fn lanes_verify(&mut self, gpu: &Gpu, trees: &[(usize, usize, &Df2DraftTree)]) -> Result<Vec<Vec<f32>>> {
        self.flush_lanes(gpu)?;
        for &(lane, ..) in trees {
            if let Err(why) = self.room_for_pass(gpu, lane)? {
                bail!("lane {lane} has no room: {why:?}");
            }
        }
        let mut first = 0;
        let parts: Vec<Part> = trees
            .iter()
            .map(|&(lane, width, tree)| {
                first += width;
                Part { lane, first: first - width, width, tree }
            })
            .collect();
        self.pass_for_lanes(gpu, &parts, true)?;
        let vocab = self.cfg.vocab_size as usize;
        let mut out = Vec::new();
        for p in &parts {
            let mut v = vec![0.0f32; p.tree.tokens.len() * vocab];
            gpu.read_buf_at(&self.keep[self.i_logits], (p.first * vocab * 4) as u64, bytemuck::cast_slice_mut(&mut v))?;
            out.push(v);
            let lane = self.lanes.as_mut().unwrap().lanes[p.lane].as_mut().unwrap();
            lane.pending = Some(Pending { first: p.first, width: p.width, n: 0, path: None, start: lane.toks.len() as u32 });
        }
        Ok(out)
    }

    /// What an error in the middle of a round does.
    pub fn lanes_abort(&mut self) {
        self.drop_lanes();
    }

    /// Sync already-running sampled lanes' acceptance models after [`Self::set_spec_reject`] toggles.
    pub(super) fn sync_lane_spec_reject_acceptance(&mut self) {
        let Some(l) = self.lanes.as_mut() else { return };
        let spec_reject = self.spec_reject;
        let verify_budget = &self.verify_budget;
        for lane in l.lanes.iter_mut().flatten() {
            sync_sampled_lane_policy(&mut lane.policy, lane.sample.is_some(), spec_reject, verify_budget);
        }
    }

    /// Recompute already-running lanes' `in_think` state after [`Self::set_relax_think`] changes.
    pub(super) fn sync_lane_relax_think(&mut self) {
        let Some(l) = self.lanes.as_mut() else { return };
        let relax_think = self.relax_think;
        for lane in l.lanes.iter_mut().flatten() {
            lane.in_think = relax_think.is_some_and(|rc| rc.state_after(&lane.toks, lane.next));
        }
    }

    /// Profile a realistic multi-lane `W=16` `pass_for_lanes` on GPU after `warmup_rounds` real rounds:
    /// - Full GPU pass time for `[6,5,5]` and `[8,4,4]` (`most=40` sampled vs `most=1` greedy),
    /// - Exact 40-layer per-layer `mm_moe_gu` / `mm_moe_dn` timing + unique active-expert tile counts,
    /// - Isolated per-category timings for stateless `Pass` steps and 3-lane `side_by_side` state steps,
    /// - Apples-to-apples single-lane `M=16` comparison on the same 16 tokens vs 1-lane tokens.
    pub fn profile_lanes_pass(
        &mut self,
        gpu: &Gpu,
        sc: Option<&Sidecar>,
        prompts: &[Vec<u32>],
        warmup_rounds: usize,
        temp: f32,
    ) -> Result<()> {
        use std::collections::BTreeMap;
        fn median(mut xs: Vec<f64>) -> f64 {
            xs.sort_by(|a, b| a.total_cmp(b));
            xs[xs.len() / 2]
        }

        self.enable_auto_history_banks(gpu, 6)?;
        self.lanes_prepare(gpu)?;
        self.reset_state(gpu)?;
        let res = (|| -> Result<()> {
            let scfg = SampleCfg { temp, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
            for (i, prompt) in prompts.iter().enumerate() {
                let req = LaneRequest {
                    prompt,
                    max_new: 512,
                    n_draft: 7,
                    sample: (temp > 0.0).then_some((&scfg, 7 + i as u64)),
                    prediction: None,
                    shadow_views: &[],
                };
                let a = self.lane_admit(gpu, sc, &req, &mut |_| Ok(true))?;
                anyhow::ensure!(a.outcome == Admission::Lane(i), "lane {i}: {:?}", a.outcome);
            }
            for _ in 0..warmup_rounds {
                if self.running_lanes() < prompts.len() {
                    break;
                }
                self.lanes_round(gpu, sc, &mut |_, _| true)?;
            }
            self.flush_lanes(gpu)?;
            let running = self.lanes.as_ref().unwrap().running();
            anyhow::ensure!(running.len() == 3, "expected 3 running lanes, got {}", running.len());

            // Generate one set of real DFlash-2 draft trees for the 3 active lanes.
            let (base_trees, _, _) = self.draft_for_lanes(gpu, sc, &running)?;
            let short_limit = self.cfg.idx_top_k / self.cfg.idx_kpool.max(1) * 4;
            let (e, hc_dim) = (self.cfg.n_embd as usize, self.cfg.hc_dim() as usize);
            let dim = self.cfg.ple_emb_dim() as usize;

            // Helper to prepare buffers/recordings for a 3-lane W=16 layout (`widths`, e.g. `[6, 5, 5]` or `[8, 4, 4]`).
            let build_layout = |this: &mut Self, widths: [usize; 3]| -> Result<(Vec<Df2DraftTree>, Vec<(usize, Kind, usize, usize)>, Vec<u32>, u32)> {
                let mut trees = Vec::with_capacity(3);
                let mut kinds = Vec::with_capacity(3);
                let mut all_toks = Vec::with_capacity(16);
                let mut ple_rows = Vec::new();
                let mut used = 0u32;
                let mut first = 0usize;
                this.scratch_res_in.clear();
                this.scratch_res_in.resize(16 * hc_dim, 0.0);
                let mut emb = vec![0.0f32; e];
                for j in 0..3 {
                    let lane_id = running[j];
                    let w = widths[j];
                    if let Err(why) = this.room_for_pass(gpu, lane_id)? {
                        anyhow::bail!("lane {lane_id} has no room for pass: {why:?}");
                    }
                    let mut tr = base_trees[j].clone();
                    // Truncate or pad with real tokens from the lane so `tr.tokens.len() == w` and all 16 rows are active.
                    if tr.tokens.len() > w {
                        tr.tokens.truncate(w);
                        tr.parents.truncate(w);
                        tr.depths.truncate(w);
                        tr.anc_masks.truncate(w);
                        tr.cum_probs.truncate(w);
                        tr.raw_probs.truncate(w);
                        tr.node_raw_probs.truncate(w);
                        tr.node_caps.truncate(w);
                        tr.node_lookup_agree.truncate(w);
                        if tr.proposals.len() > w {
                            tr.proposals.truncate(w);
                        }
                        if tr.is_deterministic.len() > w {
                            tr.is_deterministic.truncate(w);
                        }
                    } else {
                        let lane_toks = &this.lanes.as_ref().unwrap().lanes[lane_id].as_ref().unwrap().toks;
                        while tr.tokens.len() < w {
                            let parent = (tr.tokens.len() - 1) as u8;
                            let tok = lane_toks[lane_toks.len().saturating_sub(1 + tr.tokens.len())];
                            tr.push(tok, parent, 0.5, 0.5);
                        }
                    }
                    let (pos, bank_idx) = {
                        let lane = this.lanes.as_ref().unwrap().lanes[lane_id].as_ref().unwrap();
                        (lane.toks.len() as u32, lane.bank)
                    };
                    if this.ple_table.is_some() {
                        let lane_toks = &this.lanes.as_ref().unwrap().lanes[lane_id].as_ref().unwrap().toks;
                        ple_rows.extend(this.ple_rows_after(lane_toks, &tr.tokens, w, pos, Some(&tr)));
                    }
                    for (row, &tok) in (first..first + w).zip(&tr.tokens) {
                        used |= 1 << row;
                        all_toks.push(tok);
                        this.embed_token(tok, &mut emb);
                        this.scratch_res_in[row * hc_dim..][..hc_dim]
                            .chunks_exact_mut(e)
                            .for_each(|s| s.copy_from_slice(&emb));
                    }
                    let tree_flag = if tr.is_linear { 0 } else { Q4_RMODE_TREE };
                    let mut frame = [0u32; 24];
                    (frame[0], frame[2], frame[6]) = (pos, 1, 0x2000_0000 | tree_flag | w as u32);
                    if !tr.is_linear {
                        tr.write_frame_tree(w, &mut frame);
                    }
                    gpu.write_buf(&this.lanes.as_ref().unwrap().bufs[lane_id].frame, bytemuck::cast_slice(&frame))?;
                    let kind = Kind::Verify { short: pos + w as u32 <= short_limit };
                    this.ensure_recording(gpu, lane_id, kind, w, first)?;
                    kinds.push((bank_idx, kind, w, first));
                    trees.push(tr);
                    first += w;
                }
                gpu.write_buf(&this.keep[this.i_res_hc], bytemuck::cast_slice(&this.scratch_res_in))?;
                if let Some(ple) = this.ple_table.as_mut() {
                    this.scratch_ple_in.resize(16 * dim, 0.0);
                    ple.gather_into(&ple_rows, &mut this.scratch_ple_in)?;
                    gpu.write_buf_at(&this.keep[this.i_ple_emb], 0, bytemuck::cast_slice(&this.scratch_ple_in))?;
                }
                let used_buf = this.lanes.as_ref().unwrap().rows.used;
                gpu.write_buf(&this.keep[used_buf], bytemuck::cast_slice(&[used, 0, 0, 0]))?;
                Ok((trees, kinds, all_toks, used))
            };

        let pass_idx = 16 / 4 - 1;
        let mut saved_all_16 = Vec::new();
        for widths in [[6usize, 5, 5], [8, 4, 4]] {
            let (_trees, kinds, all_toks, used) = build_layout(self, widths)?;
            if widths == [6, 5, 5] {
                saved_all_16 = all_toks;
            }
            let l = self.lanes.as_ref().unwrap();
            let pass = &l.passes[pass_idx];
            let recs: Vec<&Recording> = running.iter().zip(&kinds).map(|(&lid, key)| &l.recordings[lid][key]).collect();
            let (_, full_segs) = pass_segments(&pass.cuts, pass.cmd.n_steps(), None);
            let full_runs = build_runs_from_segs(pass, &recs, &full_segs);
            let (pre_segs, post_segs) = pass_segments(&pass.cuts, pass.cmd.n_steps(), pass.pre_ple);
            let runs_pre = build_runs_from_segs(pass, &recs, &pre_segs);
            let runs_post = build_runs_from_segs(pass, &recs, &post_segs);
            let n_barriers = full_runs.iter().filter(|r| r.barrier).count();
            println!(
                "\n=== 3-lane W=16 {widths:?} ({} runs, {} barriers, pre_ple runs={}+{}) ===",
                full_runs.len(),
                n_barriers,
                runs_pre.len(),
                runs_post.len()
            );

            let res_backup = self.scratch_res_in.clone();
            let restore_res = |this: &Self| -> Result<()> {
                gpu.write_buf(&this.keep[this.i_res_hc], bytemuck::cast_slice(&res_backup))
            };
            let mut times: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut gated_times: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut surv_last = [0u32; 3];
            let modes = [("sampled most=40", 40u32), ("greedy most=1", 1u32), ("full most=0", 0u32)];
            // Warmup once cleanly.
            restore_res(self)?;
            let _ = gpu.submit_runs(&full_runs)?;
            // Alternate A/B/C across 5 rounds, restoring `i_res_hc` before EVERY pass!
            for _ in 0..5 {
                for (mi, &(_, most)) in modes.iter().enumerate() {
                    if let Some(i_cfg) = self.i_lm_cfg {
                        gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[most, used, 0u32, 0u32]))?;
                    }
                    restore_res(self)?;
                    times[mi].push(gpu.submit_runs(&full_runs)? * 1e3);
                    if let Some(i_tiles) = self.i_lm_tiles {
                        let mut hdr = [0u32; 1];
                        gpu.read_buf_at(&self.keep[i_tiles], 0, bytemuck::cast_slice_mut(&mut hdr))?;
                        surv_last[mi] = hdr[0];
                    }
                    restore_res(self)?;
                    gated_times[mi].push(gpu.submit_runs_gated(&runs_pre, &runs_post, || -> Result<()> { Ok(()) })? * 1e3);
                }
            }
            let nt = kernels::qwen4_lm_head::n_tiles(self.cfg.vocab_size as u32);
            for (mi, &(label, _)) in modes.iter().enumerate() {
                let surv_str = if self.i_lm_tiles.is_some() {
                    if surv_last[mi] == u32::MAX {
                        " | lm_tiles_surv=FULL".to_string()
                    } else {
                        format!(" | lm_tiles_surv={}/{nt} ({:.1}%)", surv_last[mi], 100.0 * surv_last[mi] as f64 / nt as f64)
                    }
                } else {
                    String::new()
                };
                println!(
                    "  full pass ({label:15}): unsplit={:.2} ms (min={:.2}, max={:.2}) | gated={:.2} ms{surv_str}",
                    median(times[mi].clone()),
                    times[mi].iter().copied().fold(f64::INFINITY, f64::min),
                    times[mi].iter().copied().fold(0.0f64, f64::max),
                    median(gated_times[mi].clone()),
                );
            }

            if widths != [6, 5, 5] {
                continue;
            }

            // Detailed per-category decomposition on `[6, 5, 5]` (`most = 40`):
            if let Some(i_cfg) = self.i_lm_cfg {
                gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[40u32, used, 0u32, 0u32]))?;
            }
            // 1. Collect exact per-layer active unique-expert tile counts across all 40 layers (clean `i_res_hc`!),
            restore_res(self)?;
            let mut tiles_per_layer: Vec<(usize, u32)> = Vec::with_capacity(pass.layer_ends.len());
            let mut prev_cut = 0usize;
            let mut prev_step = 0usize;
            for (layer_idx, &(end_cut, end_step)) in pass.layer_ends.iter().enumerate() {
                let gu_idx = (prev_step..end_step).find(|&s| pass.step_tags[s] == "mm_moe_gu");
                let run_slice = |from_c: usize, to_c: usize, from_s: usize, to_s: usize| -> Result<()> {
                    let mut segs = Vec::new();
                    let mut cur = from_s as u32;
                    for c in from_c..to_c {
                        let cut_s = pass.cuts[c] as u32;
                        if cut_s > cur {
                            segs.push(PassSeg::Stateless(cur, cut_s - cur));
                        }
                        segs.push(PassSeg::Cut(c));
                        cur = cut_s;
                    }
                    if (to_s as u32) > cur {
                        segs.push(PassSeg::Stateless(cur, to_s as u32 - cur));
                    }
                    let rs = build_runs_from_segs(pass, &recs, &segs);
                    if !rs.is_empty() {
                        gpu.submit_runs(&rs)?;
                    }
                    Ok(())
                };
                if let Some(gu) = gu_idx {
                    run_slice(prev_cut, end_cut, prev_step, gu)?;
                    let mut ind = [0u32; 8];
                    gpu.read_buf_at(&self.keep[self.i_moe_indirect], 0, bytemuck::cast_slice_mut(&mut ind))?;
                    tiles_per_layer.push((layer_idx, ind[1]));
                    run_slice(end_cut, end_cut, gu, end_step)?;
                } else {
                    run_slice(prev_cut, end_cut, prev_step, end_step)?;
                }
                prev_cut = end_cut;
                prev_step = end_step;
            }
            let exact_moe = if let Some((rep_layer, rep_tiles, mean_tiles)) = select_rep_layer(&tiles_per_layer) {
                let min_tiles = tiles_per_layer.iter().map(|&(_, t)| t).min().unwrap_or(0);
                let max_tiles = tiles_per_layer.iter().map(|&(_, t)| t).max().unwrap_or(0);
                let n_moe_layers = tiles_per_layer.len().max(1) as f64;
                // Re-run prefix up to the layer closest to `mean_tiles` so `i_ttab`/`i_moe_indirect` hold a representative tile count!
                let (rep_end_cut, rep_end_step) = pass.layer_ends[rep_layer];
                let rep_start_step = if rep_layer == 0 { 0 } else { pass.layer_ends[rep_layer - 1].1 };
                let rep_gu = (rep_start_step..rep_end_step).find(|&s| pass.step_tags[s] == "mm_moe_gu").unwrap_or(rep_end_step);
                {
                    restore_res(self)?;
                    let mut segs = Vec::new();
                    let mut cur = 0u32;
                    for c in 0..rep_end_cut {
                        let cut_s = pass.cuts[c] as u32;
                        if cut_s > cur {
                            segs.push(PassSeg::Stateless(cur, cut_s - cur));
                        }
                        segs.push(PassSeg::Cut(c));
                        cur = cut_s;
                    }
                    if (rep_gu as u32) > cur {
                        segs.push(PassSeg::Stateless(cur, rep_gu as u32 - cur));
                    }
                    let rs = build_runs_from_segs(pass, &recs, &segs);
                    if !rs.is_empty() {
                        gpu.submit_runs(&rs)?;
                    }
                }
                let gu_all_runs: Vec<Run<'_>> = pass
                    .step_tags
                    .iter()
                    .enumerate()
                    .filter(|&(_, &t)| t == "mm_moe_gu")
                    .map(|(si, _)| Run { cmd: &pass.cmd, first: si as u32, count: 1, barrier: true })
                    .collect();
                let dn_all_runs: Vec<Run<'_>> = pass
                    .step_tags
                    .iter()
                    .enumerate()
                    .filter(|&(_, &t)| t == "mm_moe_dn")
                    .map(|(si, _)| Run { cmd: &pass.cmd, first: si as u32, count: 1, barrier: true })
                    .collect();
                let _ = gpu.submit_runs(&gu_all_runs)?;
                let mut ts_gu = Vec::with_capacity(5);
                for _ in 0..5 {
                    ts_gu.push(gpu.submit_runs(&gu_all_runs)? * 1e3);
                }
                let moe_gu_exact_ms = median(ts_gu) * (mean_tiles / rep_tiles.max(1) as f64);
                let _ = gpu.submit_runs(&dn_all_runs)?;
                let mut ts_dn = Vec::with_capacity(5);
                for _ in 0..5 {
                    ts_dn.push(gpu.submit_runs(&dn_all_runs)? * 1e3);
                }
                let moe_dn_exact_ms = median(ts_dn) * (mean_tiles / rep_tiles.max(1) as f64);
                println!(
                    "  3-lane [6,5,5] exact {}L MoE active unique-expert tiles: mean={mean_tiles:.1}, min={min_tiles}, max={max_tiles} (rep_L{rep_layer}={rep_tiles}, last={})",
                    tiles_per_layer.len(),
                    tiles_per_layer.last().map(|&(_, t)| t).unwrap_or(0)
                );
                println!(
                    "  3-lane [6,5,5] {}L MoE (1-CB @ rep_L{rep_layer}, scaled to mean): mm_moe_gu={moe_gu_exact_ms:.2} ms ({:.1} us/L), mm_moe_dn={moe_dn_exact_ms:.2} ms ({:.1} us/L), total={:.2} ms",
                    tiles_per_layer.len(),
                    moe_gu_exact_ms * 1e3 / n_moe_layers,
                    moe_dn_exact_ms * 1e3 / n_moe_layers,
                    moe_gu_exact_ms + moe_dn_exact_ms
                );
                Some((moe_gu_exact_ms, moe_dn_exact_ms))
            } else {
                None
            };

            // Re-run full pass once with clean `i_res_hc` so downstream buffers are initialized from real activations.
            restore_res(self)?;
            gpu.submit_runs(&full_runs)?;

            // 2. Isolated stateless Pass categories (reusing exact `pass.cmd` slices):
            let mut cat_runs: BTreeMap<&'static str, Vec<Run<'_>>> = BTreeMap::new();
            for (si, &tag) in pass.step_tags.iter().enumerate() {
                cat_runs.entry(tag).or_default().push(Run { cmd: &pass.cmd, first: si as u32, count: 1, barrier: true });
            }
            // 3. Isolated 3-lane side_by_side state cut categories:
            for c in 0..pass.cuts.len() {
                let max_ph = recs.iter().map(|r| r.cuts[c].len()).max().unwrap_or(0);
                for ph in 0..max_ph {
                    // Tag by first lane's first step in this phase.
                    let tag = recs
                        .iter()
                        .find_map(|r| r.cuts[c].get(ph).and_then(|&(f, _)| r.step_tags.get(f as usize).copied()))
                        .unwrap_or("lane_state_other");
                    let mut bar = true;
                    for r in &recs {
                        if let Some(&(first, count)) = r.cuts[c].get(ph) {
                            cat_runs.entry(tag).or_default().push(Run { cmd: &r.cmd, first, count, barrier: bar });
                            bar = false;
                        }
                    }
                }
            }

            let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
            for (tag, rs) in &cat_runs {
                if let Some((moe_gu_exact_ms, moe_dn_exact_ms)) = exact_moe {
                    if *tag == "mm_moe_gu" || *tag == "mm_moe_dn" {
                        // Time isolated (last-layer ttab) just for bias comparison, but report exact 40-layer in table!
                        let _ = gpu.submit_runs(rs)?;
                        let mut ts = Vec::with_capacity(5);
                        for _ in 0..5 {
                            ts.push(gpu.submit_runs(rs)? * 1e3);
                        }
                        let exact = if *tag == "mm_moe_gu" { moe_gu_exact_ms } else { moe_dn_exact_ms };
                        println!("  [bias check] {tag:18}: exact={exact:.2} ms vs isolated_last_ttab={:.2} ms", median(ts));
                        rows.push((exact, rs.len(), *tag));
                        continue;
                    }
                }
                // `ranked_lm_head` is data-dependent on `i_cur_q8`/`i_cur_sa`, which earlier `hc_ops`/`hc_up_mix`/`moe_ops`
                // categories overwrite in place; restore real final-layer hidden states right before timing it!
                if *tag == "ranked_lm_head" {
                    restore_res(self)?;
                    gpu.submit_runs(&full_runs)?;
                }
                let _ = gpu.submit_runs(rs)?;
                let mut ts = Vec::with_capacity(5);
                for _ in 0..5 {
                    ts.push(gpu.submit_runs(rs)? * 1e3);
                }
                rows.push((median(ts), rs.len(), *tag));
            }
            // Also time `ranked_lm_head` at `most=1` (greedy) and `most=0` (full 1-pass Q8_0) vs `most=40` on real hidden states!
            if let (Some(i_cfg), Some(lm_runs)) = (self.i_lm_cfg, cat_runs.get("ranked_lm_head")) {
                restore_res(self)?;
                gpu.submit_runs(&full_runs)?;
                for (lbl, most) in [("most=40 sampled", 40u32), ("most=1 greedy", 1u32), ("most=0 full-1pass", 0u32)] {
                    gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[most, used, 0u32, 0u32]))?;
                    let _ = gpu.submit_runs(lm_runs)?;
                    let mut ts = Vec::with_capacity(5);
                    for _ in 0..5 {
                        ts.push(gpu.submit_runs(lm_runs)? * 1e3);
                    }
                    let mut hdr = [0u32; 1];
                    if let Some(i_tiles) = self.i_lm_tiles {
                        gpu.read_buf_at(&self.keep[i_tiles], 0, bytemuck::cast_slice_mut(&mut hdr))?;
                    }
                    println!("  [lm check] ranked_lm_head({lbl:17}): {:.2} ms (surv_tiles={})", median(ts), hdr[0]);
                }
                gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[40u32, used, 0u32, 0u32]))?;
            }

            rows.sort_by(|a, b| b.0.total_cmp(&a.0));
            let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
            let mut full_40 = Vec::with_capacity(5);
            for _ in 0..5 {
                restore_res(self)?;
                full_40.push(gpu.submit_runs(&full_runs)? * 1e3);
            }
            let full_ms = median(full_40);
            println!("=== 3-lane W=16 [6,5,5] per-category GPU breakdown (full={full_ms:.2} ms, sum={sum_ms:.2} ms, residual={:+.2} ms) ===", full_ms - sum_ms);
            for (ms, cnt, name) in &rows {
                println!(
                    "  {:20}: {:6.2} ms ({:4.1}%) | {:4} runs ({:6.1} us/run)",
                    name,
                    ms,
                    100.0 * ms / full_ms,
                    cnt,
                    ms * 1e3 / (*cnt).max(1) as f64
                );
            }
            // Group totals:
            let sum_of = |pred: &dyn Fn(&str) -> bool| -> f64 { rows.iter().filter(|r| pred(r.2)).map(|r| r.0).sum() };
            println!(
                "  --- Group totals: MoE={:.2} ms | Dense={:.2} ms | LaneState={:.2} ms | HC={:.2} ms | LM={:.2} ms | Other={:.2} ms ---",
                sum_of(&|s| s.starts_with("mm_moe") || s == "exps_gate_up" || s == "exps_down" || s == "moe_ops" || s == "router_ops" || s == "mm_dense_router"),
                sum_of(&|s| (s.starts_with("mm_dense_") && s != "mm_dense_router") || s == "kq_dense"),
                sum_of(&|s| s.starts_with("lane_")),
                sum_of(&|s| s.starts_with("hc_")),
                sum_of(&|s| s == "ranked_lm_head" || s == "kq_lm_head" || s == "mm_lm_head"),
                sum_of(&|s| s == "ple_ops" || s == "pack_tap" || s == "misc_ops" || s == "other"),
            );
        }

        // 4. Apples-to-apples single-lane `M=16` comparison on (a) the exact same 16 diverse tokens and (b) 1-lane tokens.
        for i in running {
            self.lane_end(gpu, i)?;
        }
        self.reset_state(gpu)?;
        let _ = self.prefill_fast(gpu, &prompts[0], false)?;
        let pos0 = self.tok_hist.len() as u32;
        if saved_all_16.len() == 16 && self.batch_m >= 16 {
            let one_lane_16: Vec<u32> = (0..16).map(|k| prompts[0][prompts[0].len().saturating_sub(16 - k)]).collect();
            for (lbl, toks) in [("3-conv diverse 16 toks", &saved_all_16), ("1-conv prompt 16 toks", &one_lane_16)] {
                let mut t_g = Vec::with_capacity(5);
                let _ = self.step_verify_impl(gpu, toks, pos0, None, VerifyLogits::Argmax)?;
                for _ in 0..5 {
                    t_g.push(self.step_verify_impl(gpu, toks, pos0, None, VerifyLogits::Argmax)?.1 * 1e3);
                }
                let mut t_s = Vec::with_capacity(5);
                let _ = self.step_verify_impl(gpu, toks, pos0, None, VerifyLogits::Ranked(40))?;
                for _ in 0..5 {
                    t_s.push(self.step_verify_impl(gpu, toks, pos0, None, VerifyLogits::Ranked(40))?.1 * 1e3);
                }
                println!(
                    "=== Single-lane M=16 ({lbl}): greedy={:.2} ms | sampled(most=40)={:.2} ms ===",
                    median(t_g),
                    median(t_s)
                );
            }
        }
        Ok(())
        })();
        if let Some(open) = self.lanes.as_ref().map(|l| l.running()) {
            for i in open {
                let _ = self.lane_end(gpu, i);
            }
        }
        let _ = self.reset_state(gpu);
        res
    }

    /// Accept the nodes `path` (the root, then each a child of the one before) of what `lanes_verify` checked last.
    pub fn lane_keep(&mut self, lane: usize, tree: &Df2DraftTree, path: &[usize]) {
        let lane = self.lanes.as_mut().unwrap().lanes[lane].as_mut().unwrap();
        let p = lane.pending.as_mut().unwrap();
        let pack = pack_pending_path(path, 0);
        (p.n, p.path) = (path.len(), (!tree.is_linear).then_some(pack));
        lane.toks.extend(path.iter().map(|&node| tree.tokens[node]));
    }

    /// The state of a lane, or of the live conversation, after `len` tokens: every part that the next token reads. Commits
    /// what is pending first.
    pub fn conversation_state(&mut self, gpu: &Gpu, lane: Option<usize>, len: usize) -> Result<Vec<(&'static str, Vec<u8>)>> {
        self.flush_lanes(gpu)?;
        let own = lane.map(|i| &self.lanes.as_ref().unwrap().bufs[i]);
        let bank = lane.map(|i| &self.attn_banks[self.lanes.as_ref().unwrap().lanes[i].as_ref().unwrap().bank]);
        let k = |i: usize| &self.keep[i];
        let (kv, pool, cap) = bank.map_or((k(self.i_kv_cache), k(self.i_idx_pool), self.ctx_rows()), |b| (&b.kv, &b.pool, b.cap));
        let key = self.cfg.idx_head_dim as usize * 2;
        let kv_row = self.kv_token_bytes as usize;
        let mut out = Vec::new();
        let mut read = |name, buf: &Buf, spans: Vec<(usize, usize)>| -> Result<()> {
            let mut v = vec![0u8; spans.iter().map(|s| s.1).sum()];
            let mut at = 0;
            for (off, n) in spans {
                gpu.read_buf_at(buf, off as u64, &mut v[at..at + n])?;
                at += n;
            }
            out.push((name, v));
            Ok(())
        };
        read("recurrent", own.map_or(k(self.i_gdn_state), |o| &o.gdn_state), vec![(0, self.gdn_state_bytes)])?;
        read("conv", own.map_or(k(self.i_gdn_conv), |o| &o.gdn_conv), vec![(0, self.gdn_conv_bytes)])?;
        read("ple conv", own.map_or(k(self.i_ple_conv), |o| &o.ple_conv), vec![(0, self.ple_conv_bytes)])?;
        let layers = 0..self.n_qsa_total;
        read("kv", kv, layers.clone().map(|l| (l * cap * kv_row, len * kv_row)).collect())?;
        read("index pool", pool, layers.clone().map(|l| (l * (cap / 4) * key, len / 4 * key)).collect())?;
        let tail = (len & !3) & 4095;
        read("index ring", own.map_or(k(self.i_idx_raw), |o| &o.idx_raw), layers.map(|l| ((l * 4096 + tail) * key, len % 4 * key)).collect())?;
        if let Some(df2) = &self.dflash2 {
            let rings = gpu.alloc_readback(df2.kv_snapshot_bytes())?;
            let mut items = Vec::new();
            match lane {
                Some(i) => df2.append_lane_save(i, &rings, &mut items),
                None => df2.append_save_kv_items(&rings, &mut items),
            }
            gpu.run_items(&items, 1)?;
            read("drafter rings", &rings, vec![(0, rings.size as usize)])?;
            gpu.allocated.fetch_sub(rings.size, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(out)
    }
}

/// Packs accepted tree node indices into 4-bit nibbles (up to 16 slots across `frame[12]` and `frame[15]`).
fn pack_pending_path(nodes: &[usize], start_slot: usize) -> u64 {
    let total = start_slot.checked_add(nodes.len()).expect("Pending::path slot count overflow");
    assert!(total <= 16, "Pending::path supports at most 16 nibbles (got {total})");
    nodes.iter().zip(start_slot..).fold(0u64, |p, (&node, i)| {
        assert!(node < 16, "Pending::path node index {node} exceeds 4-bit nibble");
        p | ((node as u64) << (4 * i))
    })
}

fn write_pending_path_frame(path: Option<u64>, frame: &mut [u32; 24]) {
    let pack = path.unwrap_or(0);
    frame[12] = pack as u32;
    frame[15] = (pack >> 32) as u32;
}

/// Cost bucket index (`0 = greedy argmax`, `1 = ranked/full logits`) for a multi-lane verify pass.
/// Matches `pass_for_lanes` so greedy `<think>`-relaxed passes that request top-64 logits plan and
/// observe against the logits cost bucket without polluting the greedy argmax-only bucket.
fn lanes_pass_cost_idx<'a>(
    relax_think: Option<RelaxThinkCfg>,
    lanes: impl IntoIterator<Item = (bool, bool, &'a [u32])>,
) -> usize {
    let any_logits = lanes.into_iter().any(|(sampled, in_think, tokens)| {
        sampled || relax_think.is_some_and(|rc| rc.needs_logits(in_think, tokens))
    });
    usize::from(any_logits)
}

fn sync_sampled_lane_policy(
    policy: &mut DraftPolicy,
    is_sampled: bool,
    spec_reject: bool,
    verify_budget: &crate::qwen4_spec::VerifyBudget,
) {
    if !is_sampled {
        return;
    }
    let acc = if spec_reject {
        crate::qwen4_spec::Acceptance::LEGACY
    } else {
        verify_budget.acceptance(true)
    };
    policy.set_acceptance(acc);
}

fn gdn_state_step_tag(fused_conv_qk: bool, is_commit: bool, step_idx: usize) -> &'static str {
    if fused_conv_qk {
        match step_idx {
            0 => "lane_gdn_conv_qk",
            1 => "lane_gdn_delta",
            2 if !is_commit => "lane_gdn_norm_gate",
            _ => "lane_gdn_other",
        }
    } else {
        match step_idx {
            0 => "lane_gdn_conv",
            1 => "lane_gdn_qk_norm",
            2 => "lane_gdn_delta",
            3 if !is_commit => "lane_gdn_norm_gate",
            _ => "lane_gdn_other",
        }
    }
}

fn select_rep_layer(tiles_per_layer: &[(usize, u32)]) -> Option<(usize, u32, f64)> {
    if tiles_per_layer.is_empty() {
        return None;
    }
    let mean = tiles_per_layer.iter().map(|&(_, t)| t as f64).sum::<f64>() / tiles_per_layer.len() as f64;
    let &(layer_idx, tiles) = tiles_per_layer
        .iter()
        .min_by(|(_, a), (_, b)| ((*a as f64 - mean).abs()).total_cmp(&((*b as f64 - mean).abs())))?;
    Some((layer_idx, tiles, mean))
}

#[cfg(test)]
mod tests {
    use super::{lane_slot_widths, share_rows_calibrated, LanePassCosts, PASS_ROWS};

    fn share_rows(reach: &[&[f32]], verify_all: bool) -> Vec<usize> {
        share_rows_calibrated(reach, &LanePassCosts::m5_pro_default(), PASS_ROWS, verify_all)
    }

    #[test]
    fn share_rows_packs_8_4_4_inside_16_rows() {
        let l0 = [0.90, 0.75, 0.55, 0.42, 0.32, 0.22, 0.12];
        let l1 = [0.75, 0.50, 0.25, 0.08, 0.04, 0.02, 0.01];
        let l2 = [0.70, 0.45, 0.22, 0.06, 0.03, 0.02, 0.01];
        let rows = share_rows(&[&l0, &l1, &l2], false);
        assert!(rows[0] > 4, "best of 3 lanes should widen into free FRAGS=1 rows, got {rows:?}");
        assert!(rows[1] <= 4 && rows[2] <= 4, "weak lanes should stay <= 4, got {rows:?}");
        let pass_width: usize = lane_slot_widths(&rows).iter().sum();
        assert_eq!(pass_width, 16, "3 lanes should pack inside 16-row FRAGS=1, got {rows:?}");
    }

    #[test]
    fn share_rows_gates_over_16_when_marginal_gain_is_small() {
        let l0 = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50];
        let l1 = [0.85, 0.70, 0.55, 0.20, 0.15, 0.10, 0.05];
        let l2 = [0.60, 0.40, 0.20, 0.08, 0.04, 0.02, 0.01];
        let rows = share_rows(&[&l0, &l1, &l2], false);
        assert!(rows[0] > 4, "first lane should widen to >4, got {rows:?}");
        let pass_width: usize = lane_slot_widths(&rows).iter().sum();
        assert!(pass_width <= 16, "weak extra rows should not cross FRAGS=2 (<=16 slot width), got {rows:?} (w={pass_width})");

        // High-confidence burst on lane 1 justifies crossing 16 rows.
        let l1_burst = [0.99, 0.98, 0.97, 0.95, 0.92, 0.90, 0.88];
        let rows_burst = share_rows(&[&l0, &l1_burst, &l2], false);
        assert!(rows_burst[0] > 4 && rows_burst[1] > 4, "high-gain burst should cross 16, got {rows_burst:?}");
        let burst_w: usize = lane_slot_widths(&rows_burst).iter().sum();
        assert!(burst_w > 16, "burst should cross FRAGS=2, got {rows_burst:?} (w={burst_w})");
        assert!(rows_burst[2] <= 4);
    }

    #[test]
    fn share_rows_two_lanes_pack_8_8_and_four_lanes_gate_at_16() {
        let a = [0.85, 0.65, 0.45, 0.35, 0.25, 0.15, 0.05];
        let b = [0.82, 0.62, 0.42, 0.32, 0.22, 0.12, 0.05];
        let r2 = share_rows(&[&a, &b], false);
        assert!(r2[0] > 4 && r2[1] > 4, "2 lanes should pack 8+8=16, got {r2:?}");

        let c = [0.85, 0.70, 0.55, 0.20, 0.15, 0.10, 0.05];
        let d = [0.50, 0.30, 0.20, 0.05, 0.02, 0.01, 0.01];
        let r4 = share_rows(&[&c, &a, &b, &d], false);
        let pass_width: usize = lane_slot_widths(&r4).iter().sum();
        assert!(pass_width <= 24, "4 lanes with modest gain should stay bounded, got {r4:?} (w={pass_width})");
    }

    #[test]
    fn share_rows_verify_all_widens_all_lanes() {
        let low = [0.01; 7];
        let r3 = share_rows(&[&low, &low, &low], true);
        assert_eq!(r3, vec![8, 8, 8]);
    }

    #[test]
    fn pass_segments_split_before_first_ple_matches_whole_pass() {
        use super::{pass_segments, PassSeg};
        // 3 cuts at steps [5, 14, 22], total 30 steps; layer 0 ends at cut 1, step 10 (before layer 1 PLE).
        let cuts = [5usize, 14, 22];
        let (pre, post) = pass_segments(&cuts, 30, Some((1, 10)));
        assert_eq!(pre, vec![PassSeg::Stateless(0, 5), PassSeg::Cut(0), PassSeg::Stateless(5, 5)]);
        assert_eq!(
            post,
            vec![
                PassSeg::Stateless(10, 4),
                PassSeg::Cut(1),
                PassSeg::Stateless(14, 8),
                PassSeg::Cut(2),
                PassSeg::Stateless(22, 8),
            ]
        );
        // Concatenating pre + post covers every step in 0..30 and every cut 0..3 in order.
        let (whole_pre, whole_post) = pass_segments(&cuts, 30, None);
        assert!(whole_pre.is_empty());
        let step_sum = |segs: &[PassSeg]| -> u32 {
            segs.iter().map(|s| match *s { PassSeg::Stateless(_, c) => c, PassSeg::Cut(_) => 0 }).sum()
        };
        assert_eq!(step_sum(&pre) + step_sum(&post), 30);
        assert_eq!(step_sum(&whole_post), 30);
        // Boundary: pre_step == cuts[pre_cuts - 1] emits no zero-length trailing stateless run.
        let (pre2, post2) = pass_segments(&cuts, 30, Some((1, 5)));
        assert_eq!(pre2, vec![PassSeg::Stateless(0, 5), PassSeg::Cut(0)]);
        assert_eq!(post2[0], PassSeg::Stateless(5, 9));
        // Invalid/empty split (pre_cuts == 0 && pre_step == 0) produces empty pre.
        let (pre3, post3) = pass_segments(&cuts, 30, Some((0, 0)));
        assert!(pre3.is_empty());
        assert_eq!(post3, whole_post);
        // Empty cuts with interior split.
        let (pre4, post4) = pass_segments(&[], 10, Some((0, 4)));
        assert_eq!(pre4, vec![PassSeg::Stateless(0, 4)]);
        assert_eq!(post4, vec![PassSeg::Stateless(4, 6)]);
        // Split after the last cut (`pre_cuts == cuts.len()`) with trailing stateless steps.
        let (pre5, post5) = pass_segments(&cuts, 30, Some((3, 25)));
        assert_eq!(step_sum(&pre5) + step_sum(&post5), 30);
        assert_eq!(post5, vec![PassSeg::Stateless(25, 5)]);
        // Split at the very end (`pre_cuts == cuts.len() && pre_step == n_steps`) falls back to unsplit.
        let (pre6, post6) = pass_segments(&cuts, 30, Some((3, 30)));
        assert!(pre6.is_empty());
        assert_eq!(post6, whole_post);
        // Out-of-order splits (`pre_step < cuts[pre_cuts - 1]` or `pre_step > cuts[pre_cuts]`) fall back to unsplit
        // instead of rewinding `from` and duplicating steps across a cut.
        let (pre7, post7) = pass_segments(&cuts, 30, Some((2, 10)));
        assert!(pre7.is_empty(), "pre_step < cuts[pre_cuts - 1] must fall back, got {pre7:?}");
        assert_eq!(post7, whole_post);
        let (pre8, post8) = pass_segments(&cuts, 30, Some((1, 18)));
        assert!(pre8.is_empty(), "pre_step > cuts[pre_cuts] must fall back, got {pre8:?}");
        assert_eq!(post8, whole_post);
    }

    #[test]
    fn submit_runs_async_wait_before_submit_preserves_timing() {
        let Ok(gpu) = vk::Gpu::new() else { return };
        let a = gpu.alloc(1 << 20).unwrap();
        let b = gpu.alloc(1 << 20).unwrap();
        let rec = gpu
            .record_items(&[
                vk::Item::Fill(&a, 0, 1 << 20, 0x0102_0304, true),
                vk::Item::Copy(&a, 0, &b, 0, 1 << 20),
            ])
            .unwrap();
        let tk_pre = gpu.submit_runs_async(&[vk::Run::whole(&rec)]).unwrap();
        let secs_pre = gpu.wait_cmd(tk_pre).unwrap();
        let secs_post = gpu.submit_runs(&[vk::Run::whole(&rec)]).unwrap();
        assert!(secs_pre > 0.0, "wait_cmd before submit_runs must preserve pre-pass timing");
        assert!(secs_post > 0.0, "submit_runs must report post-pass timing");
    }

    #[test]
    fn pack_pending_path_supports_16_nibbles_and_writes_frame12_and_frame15() {
        use super::{pack_pending_path, write_pending_path_frame};
        let nodes = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let pack = pack_pending_path(&nodes, 1);
        let mut frame = [0u32; 24];
        write_pending_path_frame(Some(pack), &mut frame);
        // Slots 0..8 live in frame[12], slots 8..16 live in frame[15].
        assert_eq!(frame[12] & 15, 0);
        for (i, &node) in nodes.iter().enumerate() {
            let slot = i + 1;
            let got = if slot < 8 { (frame[12] >> (4 * slot)) & 15 } else { (frame[15] >> (4 * (slot - 8))) & 15 };
            assert_eq!(got as usize, node, "slot {slot} mismatch");
        }
    }

    #[test]
    #[should_panic(expected = "Pending::path")]
    fn pack_pending_path_panics_above_16_nibbles() {
        use super::pack_pending_path;
        let nodes = [1usize; 16];
        let _ = pack_pending_path(&nodes, 1);
    }

    #[test]
    fn sync_sampled_lane_policy_updates_running_sampled_lanes_on_spec_reject_toggle() {
        use super::sync_sampled_lane_policy;
        use crate::qwen4_spec::{Acceptance, BudgetLabel, DraftPolicy, StepCosts, VerifyBudget};

        let mut vb = VerifyBudget::new();
        // Train sampled acceptance so it differs distinctly from Acceptance::LEGACY.
        let batch: Vec<BudgetLabel> = (0..64)
            .map(|i| BudgetLabel { position: i % 7, feature: if i % 2 == 0 { 2.2 } else { -1.4 }, accepted: i % 2 == 0, cap: 1.0 })
            .collect();
        vb.observe(&[(true, batch.as_slice()), (false, batch.as_slice())]);
        let online_s = vb.acceptance(true);
        let online_g = vb.acceptance(false);
        assert_ne!(online_s, Acceptance::LEGACY);

        let mut sampled_pol = DraftPolicy::new(StepCosts::untimed(true), true);
        sampled_pol.set_acceptance(online_s);
        let mut greedy_pol = DraftPolicy::new(StepCosts::untimed(true), true);
        greedy_pol.set_acceptance(online_g);

        // Enabling spec_reject switches running sampled lane back to LEGACY, leaving greedy lane untouched.
        sync_sampled_lane_policy(&mut sampled_pol, true, true, &vb);
        sync_sampled_lane_policy(&mut greedy_pol, false, true, &vb);
        assert_eq!(sampled_pol.acceptance(), Some(Acceptance::LEGACY));
        assert_eq!(greedy_pol.acceptance(), Some(online_g));

        // Disabling spec_reject restores running sampled lane to online verify_budget acceptance.
        sync_sampled_lane_policy(&mut sampled_pol, true, false, &vb);
        sync_sampled_lane_policy(&mut greedy_pol, false, false, &vb);
        assert_eq!(sampled_pol.acceptance(), Some(online_s));
        assert_eq!(greedy_pol.acceptance(), Some(online_g));
    }

    #[test]
    fn gdn_state_step_tags_handles_fused_and_unfused_counts() {
        use super::gdn_state_step_tag;
        // Fused verify/commit: [conv_qk, delta, (norm_gate)]
        assert_eq!(gdn_state_step_tag(true, false, 0), "lane_gdn_conv_qk");
        assert_eq!(gdn_state_step_tag(true, false, 1), "lane_gdn_delta");
        assert_eq!(gdn_state_step_tag(true, false, 2), "lane_gdn_norm_gate");
        // Unfused verify: [conv, qk, delta, norm_gate]
        assert_eq!(gdn_state_step_tag(false, false, 0), "lane_gdn_conv");
        assert_eq!(gdn_state_step_tag(false, false, 1), "lane_gdn_qk_norm");
        assert_eq!(gdn_state_step_tag(false, false, 2), "lane_gdn_delta");
        assert_eq!(gdn_state_step_tag(false, false, 3), "lane_gdn_norm_gate");
    }

    #[test]
    fn select_rep_layer_handles_empty_and_sparse_tile_lists() {
        use super::select_rep_layer;
        assert_eq!(select_rep_layer(&[]), None);
        // Sparse layer indices: must return the actual layer index (12), not vec index (1).
        let (layer_idx, tiles, mean) = select_rep_layer(&[(5, 20), (12, 50), (30, 80)]).unwrap();
        assert_eq!(layer_idx, 12);
        assert_eq!(tiles, 50);
        assert!((mean - 50.0).abs() < 1e-6);
    }

    #[test]
    fn lanes_pass_cost_idx_routes_greedy_relax_logits_to_logits_bucket() {
        use super::lanes_pass_cost_idx;
        use crate::sample::RelaxThinkCfg;

        const THINK_O: u32 = 248_068;
        const THINK_C: u32 = 248_069;
        let relax = RelaxThinkCfg { alpha: 0.25, pmax_tau: 0.75, think_open: THINK_O, think_close: THINK_C };

        // Default (relax_think = None): strictly matches sampled vs greedy.
        assert_eq!(lanes_pass_cost_idx(None, [(false, true, &[1u32, 2][..])]), 0);
        assert_eq!(lanes_pass_cost_idx(None, [(true, false, &[1u32, 2][..])]), 1);

        // Greedy inside <think> with drafts requests top-64 ranked logits -> bucket 1 (not greedy argmax bucket 0).
        assert_eq!(lanes_pass_cost_idx(Some(relax), [(false, true, &[1u32, 2][..])]), 1);
        // Greedy outside <think> with no interior <think> -> stays on argmax bucket 0.
        assert_eq!(lanes_pass_cost_idx(Some(relax), [(false, false, &[1u32, 2, 3][..])]), 0);
        // Greedy inside <think> with anchor-only tree (no drafts) -> stays on argmax bucket 0.
        assert_eq!(lanes_pass_cost_idx(Some(relax), [(false, true, &[1u32][..])]), 0);
        // Greedy mid-tree <think> with child -> bucket 1; if truncated so <think> is leaf -> bucket 0.
        assert_eq!(lanes_pass_cost_idx(Some(relax), [(false, false, &[1u32, THINK_O, 2][..])]), 1);
        assert_eq!(lanes_pass_cost_idx(Some(relax), [(false, false, &[1u32, THINK_O][..])]), 0);
    }
}
