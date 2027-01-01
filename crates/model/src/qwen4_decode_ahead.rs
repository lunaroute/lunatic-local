//! Qwen4 Apple Silicon Metal `DecodeAhead` GPU primitives:
//! - `extract_top64`: exact GPU top-64 `(val, id)` extraction from Qwen4 LM-head logits
//!   (both compact surviving-tile mode and full-vocab mode), feeding the shared [`SpecVerifierGpu`].
//! - `commit_prep`: translates GPU [`SpecLaneOut`] directly into Qwen4 `ReplaySSM` /
//!   `Q4_OP_TREE_COMPACT_KV` `frame[0..24]` buffers for single-lane or up to 4 concurrent lanes.
//! - `draft_prep`: translates GPU [`SpecLaneOut`] + zero-copy mmap `token_embd.weight` directly
//!   into DFlash-2 `commit_frames`, `slot.frame`, and `slot.anchor` embeddings so `tail_cmd`
//!   executes immediately behind `main_cmd` with zero CPU–GPU round-trip.

use crate::sample::{self, NodeProposal, Rng};
use crate::spec_gpu::{
    SpecLaneIn, SpecLaneOut, SpecVerifierGpu, TopPair, SPEC_DEFAULT_MAX_LANES, SPEC_MAX_STOPS,
    SPEC_MAX_TREE_NODES, SPEC_TOP_K,
};
use anyhow::{ensure, Result};
use quant::Canonical;
use vk::{Buf, Gpu, Item, Pipe};

const QWEN4_DA_MSL: &str = include_str!("qwen4_decode_ahead.metal");

pub const Q4_REJECT_MAX_NODES: usize = 16;
pub const Q4_REJECT_MAX_Q: usize = 32;
pub const Q4_REJECT_MODE_GREEDY: u32 = 0;
pub const Q4_REJECT_MODE_SPEC_REJECT: u32 = 1;
pub const Q4_REJECT_MODE_SINGLE_DRAW: u32 = 2;

/// Global `LUNATIC_DECODE_AHEAD` opt-out (`true` by default on macOS Metal).
pub fn decode_ahead_enabled() -> bool {
    !matches!(
        std::env::var("LUNATIC_DECODE_AHEAD").ok().as_deref(),
        Some("0" | "false" | "off")
    )
}

/// Map a `token_embd.weight` [`Canonical`] format to the `Q4_EMB_FMT` shader constant, or `None`
/// if unsupported by the GPU embedding dequantizer.
pub fn emb_fmt_code(canon: Canonical) -> Option<u32> {
    use Canonical::*;
    Some(match canon {
        F32 => 0,
        F16 => 1,
        Q4_0 => 2,
        Q4_1 => 3,
        Q5_0 => 6,
        Q5_1 => 7,
        Q8 => 8,
        Q4K => 12,
        Q5K => 13,
        Q6K => 14,
        Iq4Nl => 20,
        Iq4Xs => 23,
        Bf16 => 30,
        Mxfp4 => 39,
        _ => return None,
    })
}

/// Per-lane static metadata uploaded before Target Verify so GPU `commit_prep` and `draft_prep`
/// can construct `ReplaySSM` frames and DFlash-2 draft inputs directly from `SpecLaneOut`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Q4DaLaneCfg {
    pub start_pos: u32,
    pub first_row: u32,
    pub width: u32,
    pub target_lane: u32,
    pub live_slot: u32,
    pub n_state_slots: u32,
    /// Bit 0: `is_tree` (`Q4_RMODE_TREE`), Bit 1: `has_mrope`.
    pub flags: u32,
    pub rpos: u32,
}

pub const Q4_DA_FLAG_TREE: u32 = 1;
pub const Q4_DA_FLAG_MROPE: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ExtractPush {
    vocab: u32,
    n_tiles: u32,
    row_mask: u32,
    has_tiles: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CommitPrepPush {
    n_lanes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DraftPrepPush {
    h: u32,
    vocab: u32,
    row_bytes: u32,
    n_lanes: u32,
    mode: u32,
    pad0: u32,
    pad1: u32,
    emb_scale: f32,
}

/// Per-lane proposal & RNG state uploaded for `Q4_DA_OP == 3` exact GPU multi-child residual
/// rejection sampling (`walk_drafts_reject`) or single-draw sampling.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Q4RejectLaneIn {
    pub rng_state_lo: u32,
    pub rng_state_hi: u32,
    pub mode: u32,
    pub pad0: u32,
    pub is_det: [u32; Q4_REJECT_MAX_NODES],
    pub q_len: [u32; Q4_REJECT_MAX_NODES],
    pub q_ids: [u32; Q4_REJECT_MAX_NODES * Q4_REJECT_MAX_Q],
    pub q_probs: [f32; Q4_REJECT_MAX_NODES * Q4_REJECT_MAX_Q],
}

impl Default for Q4RejectLaneIn {
    fn default() -> Self {
        Self {
            rng_state_lo: 1,
            rng_state_hi: 0,
            mode: Q4_REJECT_MODE_GREEDY,
            pad0: 0,
            is_det: [0; Q4_REJECT_MAX_NODES],
            q_len: [0; Q4_REJECT_MAX_NODES],
            q_ids: [0; Q4_REJECT_MAX_NODES * Q4_REJECT_MAX_Q],
            q_probs: [0.0; Q4_REJECT_MAX_NODES * Q4_REJECT_MAX_Q],
        }
    }
}

impl Q4RejectLaneIn {
    pub fn set_rng(&mut self, rng: &Rng) {
        let st = rng.state();
        self.rng_state_lo = st as u32;
        self.rng_state_hi = (st >> 32) as u32;
    }

    pub fn set_proposals(&mut self, proposals: &[NodeProposal], is_det: &[bool]) {
        self.is_det = [0; Q4_REJECT_MAX_NODES];
        self.q_len = [0; Q4_REJECT_MAX_NODES];
        for (c, &d) in is_det.iter().take(Q4_REJECT_MAX_NODES).enumerate() {
            self.is_det[c] = u32::from(d);
        }
        for (u, prop) in proposals.iter().take(Q4_REJECT_MAX_NODES).enumerate() {
            let n = prop.ids.len().min(prop.probs.len()).min(Q4_REJECT_MAX_Q);
            self.q_len[u] = n as u32;
            let base = u * Q4_REJECT_MAX_Q;
            self.q_ids[base..base + n].copy_from_slice(&prop.ids[..n]);
            self.q_probs[base..base + n].copy_from_slice(&prop.probs[..n]);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Q4RejectPush {
    n_lanes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const _: () = assert!(std::mem::size_of::<Q4DaLaneCfg>() == 32);
const _: () = assert!(std::mem::size_of::<ExtractPush>() == 16);
const _: () = assert!(std::mem::size_of::<CommitPrepPush>() == 16);
const _: () = assert!(std::mem::size_of::<DraftPrepPush>() == 32);
const _: () = assert!(std::mem::size_of::<Q4RejectLaneIn>() == 4240);
const _: () = assert!(std::mem::size_of::<Q4RejectPush>() == 16);

/// CPU bit-exact reference for `Q4_DA_OP == 3` (greedy, exact residual `walk_drafts_reject`, or
/// single-draw sampling in deterministic IEEE-754 `f32`). Returns `(SpecLaneOut, final_rng_state)`.
pub fn verify_lane_reject_cpu(
    top64: &[TopPair],
    winners: &[u32],
    lane: &SpecLaneIn,
    rej: &Q4RejectLaneIn,
) -> (SpecLaneOut, u64) {
    let mut out = SpecLaneOut::default();
    let mut rng_st = (rej.rng_state_lo as u64) | ((rej.rng_state_hi as u64) << 32);
    if rng_st == 0 {
        rng_st = 1;
    }
    let mut rng = Rng::new(1);
    rng.set_state(rng_st);

    let active_len = (lane.active_len as usize).min(Q4_REJECT_MAX_NODES);
    let loop_limit = (lane.max_retained as usize).min(active_len);
    if active_len == 0 || loop_limit == 0 {
        return (out, rng.state());
    }

    let mode = rej.mode;
    let use_winners = mode == Q4_REJECT_MODE_GREEDY && lane.input_mode == 1;
    let temp_normal = lane.temp >= 1.17549435e-38_f32 && lane.temp.is_finite();
    let inv_t = if mode != Q4_REJECT_MODE_GREEDY && temp_normal { 1.0_f32 / lane.temp } else { 0.0_f32 };
    let is_sampled = mode != Q4_REJECT_MODE_GREEDY && temp_normal && inv_t.is_finite() && inv_t >= 1.17549435e-38_f32;
    let k_cap = if lane.top_k == 0 { SPEC_TOP_K } else { (lane.top_k as usize).min(SPEC_TOP_K) };
    let n_stops = (lane.n_stops as usize).min(SPEC_MAX_STOPS);

    let mut cur = 0usize;
    let mut retained = 0usize;
    let mut accepted = 0usize;
    let mut last_tok = 0u32;
    let mut stopped = 0u32;

    for step in 0..loop_limit {
        let row = lane.row_offset as usize + cur;
        out.retained_rows[step] = cur as u32;
        retained = step + 1;

        let mut token = 0u32;
        let mut found_child = Q4_REJECT_MAX_NODES;
        let cur_i = cur as i32;

        if !is_sampled {
            if use_winners {
                token = winners.get(row).copied().unwrap_or(0);
            } else if let Some(p0) = top64.get(row * SPEC_TOP_K) {
                if p0.val.is_finite() && p0.id != u32::MAX {
                    token = p0.id;
                }
            }
            for c in (cur + 1)..active_len {
                if lane.parents[c] == cur_i && lane.tokens[c] == token {
                    found_child = c;
                    break;
                }
            }
        } else {
            let row_slice = &top64[row * SPEC_TOP_K..(row + 1) * SPEC_TOP_K];
            let p0 = row_slice[0];
            let mut tg_valid = [0u32; SPEC_TOP_K];
            let mut tg_id = [0u32; SPEC_TOP_K];
            let mut tg_w = [0.0_f32; SPEC_TOP_K];
            for tid in 0..SPEC_TOP_K {
                let pi = row_slice[tid];
                let ok = tid < k_cap && pi.val.is_finite() && pi.id != u32::MAX;
                tg_valid[tid] = u32::from(ok);
                tg_id[tid] = pi.id;
                if ok && p0.val.is_finite() {
                    tg_w[tid] = sample::exp_neg_f32((pi.val - p0.val) * inv_t);
                }
            }
            let mut n = 0usize;
            while n < k_cap && tg_valid[n] != 0 {
                n += 1;
            }
            if n > 0 {
                if lane.min_p > 0.0_f32 {
                    let floor_w = tg_w[0] * lane.min_p;
                    let mut keep = 1usize;
                    while keep < n && tg_w[keep] >= floor_w {
                        keep += 1;
                    }
                    n = keep;
                }
                let mut sum = 0.0_f32;
                for i in 0..n {
                    sum += tg_w[i];
                }
                if lane.top_p < 1.0_f32 && sum > 0.0_f32 {
                    let thresh = lane.top_p * sum;
                    let mut cum = 0.0_f32;
                    let mut keep = n;
                    for j in 0..n {
                        cum += tg_w[j];
                        if cum >= thresh {
                            keep = j + 1;
                            break;
                        }
                    }
                    n = keep.min(n).max(1);
                }

                let mut p_cur = [0.0_f32; SPEC_TOP_K];
                let mut p_sum = 0.0_f32;
                for i in 0..n {
                    let w = if tg_w[i] > 0.0_f32 && tg_w[i].is_finite() { tg_w[i] } else { 0.0_f32 };
                    p_cur[i] = w;
                    p_sum += w;
                }
                if p_sum > 0.0_f32 {
                    let inv_p = 1.0_f32 / p_sum;
                    for i in 0..n {
                        p_cur[i] *= inv_p;
                    }
                } else {
                    p_cur[0] = 1.0_f32;
                }

                if mode == Q4_REJECT_MODE_SINGLE_DRAW {
                    let u = rng.next_f32();
                    let mut cum = 0.0_f32;
                    let mut last_pos = 0usize;
                    let mut picked = false;
                    for i in 0..n {
                        if p_cur[i] > 0.0_f32 {
                            last_pos = i;
                            cum += p_cur[i];
                            if cum > u {
                                token = tg_id[i];
                                picked = true;
                                break;
                            }
                        }
                    }
                    if !picked {
                        token = tg_id[last_pos];
                    }
                    for c in (cur + 1)..active_len {
                        if lane.parents[c] == cur_i && lane.tokens[c] == token {
                            found_child = c;
                            break;
                        }
                    }
                } else {
                    let q_n = (rej.q_len[cur] as usize).min(Q4_REJECT_MAX_Q);
                    let q_base = cur * Q4_REJECT_MAX_Q;
                    let mut q_ids_loc = [0u32; Q4_REJECT_MAX_Q];
                    let mut q_cur = [0.0_f32; Q4_REJECT_MAX_Q];
                    let mut q_sum = 0.0_f32;
                    for j in 0..q_n {
                        q_ids_loc[j] = rej.q_ids[q_base + j];
                        let qv = rej.q_probs[q_base + j];
                        let clean = if qv > 0.0_f32 && qv.is_finite() { qv } else { 0.0_f32 };
                        q_cur[j] = clean;
                        q_sum += clean;
                    }
                    if q_sum > 0.0_f32 {
                        let inv_q = 1.0_f32 / q_sum;
                        for j in 0..q_n {
                            q_cur[j] *= inv_q;
                        }
                    }

                    for c in (cur + 1)..active_len {
                        if lane.parents[c] != cur_i {
                            continue;
                        }
                        let c_tok = lane.tokens[c];
                        let det = rej.is_det[c] != 0 || q_n == 0;
                        let mut p_c = 0.0_f32;
                        for i in 0..n {
                            if tg_id[i] == c_tok {
                                p_c += p_cur[i];
                            }
                        }

                        if det {
                            if rng.next_f32() < p_c {
                                found_child = c;
                                break;
                            }
                            let mut rem_p = 0.0_f32;
                            for i in 0..n {
                                if tg_id[i] == c_tok {
                                    p_cur[i] = 0.0_f32;
                                } else {
                                    rem_p += p_cur[i];
                                }
                            }
                            if rem_p <= 0.0_f32 {
                                found_child = c;
                                break;
                            }
                            let inv_p = 1.0_f32 / rem_p;
                            for i in 0..n {
                                p_cur[i] *= inv_p;
                            }
                            if q_n > 0 {
                                let mut rem_q = 0.0_f32;
                                for j in 0..q_n {
                                    if q_ids_loc[j] == c_tok {
                                        q_cur[j] = 0.0_f32;
                                    } else {
                                        rem_q += q_cur[j];
                                    }
                                }
                                if rem_q > 0.0_f32 {
                                    let inv_q = 1.0_f32 / rem_q;
                                    for j in 0..q_n {
                                        q_cur[j] *= inv_q;
                                    }
                                }
                            }
                        } else {
                            let mut q_c = 0.0_f32;
                            for j in 0..q_n {
                                if q_ids_loc[j] == c_tok {
                                    q_c += q_cur[j];
                                }
                            }
                            let accept_prob = if q_c > 0.0_f32 { (p_c / q_c).min(1.0_f32) } else { 0.0_f32 };
                            if rng.next_f32() < accept_prob {
                                found_child = c;
                                break;
                            }
                            let mut rem_p = 0.0_f32;
                            for i in 0..n {
                                let id = tg_id[i];
                                let mut qv = 0.0_f32;
                                for j in 0..q_n {
                                    if q_ids_loc[j] == id {
                                        qv += q_cur[j];
                                    }
                                }
                                let diff = (p_cur[i] - qv).max(0.0_f32);
                                p_cur[i] = diff;
                                rem_p += diff;
                            }
                            if rem_p <= 0.0_f32 {
                                found_child = c;
                                break;
                            }
                            let inv_p = 1.0_f32 / rem_p;
                            for i in 0..n {
                                p_cur[i] *= inv_p;
                            }
                            let mut rem_q = 0.0_f32;
                            for j in 0..q_n {
                                if q_ids_loc[j] == c_tok {
                                    q_cur[j] = 0.0_f32;
                                } else {
                                    rem_q += q_cur[j];
                                }
                            }
                            if rem_q > 0.0_f32 {
                                let inv_q = 1.0_f32 / rem_q;
                                for j in 0..q_n {
                                    q_cur[j] *= inv_q;
                                }
                            }
                        }
                    }

                    if found_child < Q4_REJECT_MAX_NODES {
                        token = lane.tokens[found_child];
                    } else {
                        let u = rng.next_f32();
                        let mut cum = 0.0_f32;
                        let mut last_pos = 0usize;
                        let mut picked = false;
                        for i in 0..n {
                            if p_cur[i] > 0.0_f32 {
                                last_pos = i;
                                cum += p_cur[i];
                                if cum > u {
                                    token = tg_id[i];
                                    picked = true;
                                    break;
                                }
                            }
                        }
                        if !picked {
                            token = tg_id[last_pos];
                        }
                    }
                }
            }
        }

        out.output_tokens[step] = token;
        last_tok = token;

        let is_stop_tok = lane.stop_tokens[..n_stops].contains(&token);
        let stop_now = is_stop_tok || (retained as u32 >= lane.max_retained);

        if found_child < Q4_REJECT_MAX_NODES {
            accepted += 1;
            if stop_now {
                stopped = 1;
                break;
            }
            cur = found_child;
        } else {
            stopped = u32::from(stop_now);
            break;
        }
    }

    for i in retained..SPEC_MAX_TREE_NODES {
        out.retained_rows[i] = 0;
        out.output_tokens[i] = 0;
    }
    out.retained_count = retained as u32;
    out.accepted_count = accepted as u32;
    out.next_anchor = last_tok;
    out.stopped = stopped;
    (out, rng.state())
}

fn da_shader_src(op: u32, emb_fmt: u32) -> String {
    // Keep `// @lunatic:math=safe` at byte 0 so `metal_rt.mm` enables `MTLMathModeSafe`.
    format!("// @lunatic:math=safe\n#define Q4_DA_OP {op}u\n#define Q4_EMB_FMT {emb_fmt}u\n{QWEN4_DA_MSL}")
}

/// Number of parallel partitions per row in two-pass `extract_top64` (`Q4_DA_OP == 0` -> `Q4_DA_OP == 4`).
pub const Q4_EXTRACT_PARTS: u32 = 32;

/// GPU state for Qwen4 single-lane and multi-lane `DecodeAhead`.
pub struct Q4DecodeAheadGpu {
    pub verifier: SpecVerifierGpu,
    pub top64_part_buf: Buf,
    pub top64_buf: Buf,
    pub cfgs_buf: Buf,
    pub reject_in_buf: Buf,
    pub rng_out_buf: Buf,
    pub emb_buf: Buf,
    /// Retains the mmap backing `emb_buf` when imported directly from a GGUF shard file.
    _emb_mmap: Option<std::sync::Arc<memmap2::Mmap>>,
    extract_part_pipe: Pipe,
    extract_merge_pipe: Pipe,
    reject_pipe: Pipe,
    single_commit_pipe: Pipe,
    single_draft_pipe: Option<Pipe>,
    lanes_commit_pipe: Option<Pipe>,
    lanes_draft_pipe: Option<Pipe>,
    pub h: u32,
    pub vocab: u32,
    pub n_tiles: u32,
    pub has_tiles: bool,
    pub emb_row_bytes: u32,
    pub emb_scale: f32,
    pub emb_fmt: u32,
    pub max_rows: usize,
}

impl Q4DecodeAheadGpu {
    /// Allocate shared `top64` + `SpecVerifierGpu` + zero-copy `token_embd` import and compile
    /// single-lane `DecodeAhead` pipes. Returns `Ok(None)` cleanly if `emb_canon` is unsupported
    /// or if Metal 4 residency cannot accommodate the zero-copy `token_embd` import.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        gpu: &Gpu,
        g: &gguf::Gguf,
        emb_canon: Canonical,
        emb_row_bytes: usize,
        emb_scale: f32,
        h: usize,
        vocab: usize,
        max_rows: usize,
        logits_buf: &Buf,
        tiles_buf: Option<&Buf>,
        argmax_buf: &Buf,
        single_frame_buf: &Buf,
        dummy_buf: &Buf,
        single_df2_bufs: Option<(&Buf, &Buf, &Buf)>,
    ) -> Result<Option<Self>> {
        let Some(emb_fmt) = emb_fmt_code(emb_canon) else {
            return Ok(None);
        };
        let (shard_idx, file_off, byte_len) = match g.tensor_file_location("token_embd.weight") {
            Ok(loc) => loc,
            Err(_) => return Ok(None),
        };
        let (mmap_arc, sub_off) = if shard_idx == 0 {
            let (m, _) = g.primary_mapping();
            (m, file_off)
        } else {
            let Some(file) = g.shard_files().get(shard_idx) else {
                return Ok(None);
            };
            let mapped = match unsafe { memmap2::MmapOptions::new().map(file) } {
                Ok(m) => std::sync::Arc::new(m),
                Err(_) => return Ok(None),
            };
            (mapped, file_off)
        };
        // `token_embd.weight` can sit near the end of a shard. Import only its page-aligned span:
        // the shared 4 GiB import window maps ~2.4 GiB of unrelated preceding weights into the
        // Metal residency set for this 0.28 GiB tensor.
        let emb_buf = match gpu.import_from_mmap_span(&mmap_arc, sub_off, byte_len) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Qwen4: DecodeAhead disabled (token_embd import failed: {err})");
                return Ok(None);
            }
        };
        if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
            drop(emb_buf);
            let _ = gpu.nonresident_import_bytes();
            eprintln!("Qwen4: DecodeAhead disabled (token_embd import exceeds Metal 4 working set)");
            return Ok(None);
        }

        let top64_part_buf =
            gpu.alloc((max_rows * Q4_EXTRACT_PARTS as usize * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let top64_buf = gpu.alloc((max_rows * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let cfgs_buf = gpu.alloc((SPEC_DEFAULT_MAX_LANES * std::mem::size_of::<Q4DaLaneCfg>()) as u64)?;
        let reject_in_buf = gpu.alloc((SPEC_DEFAULT_MAX_LANES * std::mem::size_of::<Q4RejectLaneIn>()) as u64)?;
        let rng_out_buf = gpu.alloc((SPEC_DEFAULT_MAX_LANES * 2 * std::mem::size_of::<u32>()) as u64)?;
        let verifier = SpecVerifierGpu::new(gpu, &top64_buf, argmax_buf, SPEC_DEFAULT_MAX_LANES)?;

        let tiles_ref = tiles_buf.unwrap_or(dummy_buf);
        let extract_part_pipe = gpu.native_pipe(
            &da_shader_src(0, 0),
            &[logits_buf, tiles_ref, &top64_part_buf],
            std::mem::size_of::<ExtractPush>() as u32,
            256,
        )?;
        let extract_merge_pipe = gpu.native_pipe(
            &da_shader_src(4, 0),
            &[&top64_part_buf, tiles_ref, &top64_buf],
            std::mem::size_of::<ExtractPush>() as u32,
            256,
        )?;
        let reject_pipe = gpu.native_pipe(
            &da_shader_src(3, 0),
            &[
                &top64_buf,
                argmax_buf,
                verifier.lanes_in_buf(),
                &reject_in_buf,
                verifier.lanes_out_buf(),
                &rng_out_buf,
            ],
            std::mem::size_of::<Q4RejectPush>() as u32,
            64,
        )?;
        let single_commit_pipe = gpu.native_pipe(
            &da_shader_src(1, 0),
            &[verifier.lanes_out_buf(), &cfgs_buf, single_frame_buf, dummy_buf, dummy_buf, dummy_buf],
            std::mem::size_of::<CommitPrepPush>() as u32,
            32,
        )?;
        let single_draft_pipe = if let Some((commit_frame, propose_frame, anchor_buf)) = single_df2_bufs {
            Some(gpu.native_pipe(
                &da_shader_src(2, emb_fmt),
                &[
                    &emb_buf,
                    verifier.lanes_out_buf(),
                    &cfgs_buf,
                    commit_frame,
                    propose_frame,
                    dummy_buf,
                    dummy_buf,
                    dummy_buf,
                    anchor_buf,
                    dummy_buf,
                    dummy_buf,
                    dummy_buf,
                ],
                std::mem::size_of::<DraftPrepPush>() as u32,
                256,
            )?)
        } else {
            None
        };

        if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
            let _ = gpu.nonresident_import_bytes();
            eprintln!("Qwen4: DecodeAhead disabled (buffers exceeded Metal 4 working set)");
            return Ok(None);
        }

        Ok(Some(Self {
            verifier,
            top64_part_buf,
            top64_buf,
            cfgs_buf,
            reject_in_buf,
            rng_out_buf,
            emb_buf,
            _emb_mmap: Some(mmap_arc),
            extract_part_pipe,
            extract_merge_pipe,
            reject_pipe,
            single_commit_pipe,
            single_draft_pipe,
            lanes_commit_pipe: None,
            lanes_draft_pipe: None,
            h: h as u32,
            vocab: vocab as u32,
            n_tiles: (vocab as u32).div_ceil(kernels::qwen4_lm_head::LM_HEAD_TILE_COLS),
            has_tiles: tiles_buf.is_some(),
            emb_row_bytes: emb_row_bytes as u32,
            emb_scale,
            emb_fmt,
            max_rows,
        }))
    }

    /// Bind multi-lane target `frame` buffers (`<= 4`) and DFlash-2 lane `commit_frames` /
    /// `slots[0..n].frame` / `slots[0..n].anchor` buffers once `lanes_prepare` initializes them.
    pub fn bind_lanes(
        &mut self,
        gpu: &Gpu,
        lane_frames: &[&Buf],
        commit_frames: &Buf,
        slot_frames: &[&Buf],
        slot_anchors: &[&Buf],
        dummy: &Buf,
    ) -> Result<()> {
        ensure!(
            !lane_frames.is_empty() && lane_frames.len() <= SPEC_DEFAULT_MAX_LANES,
            "Q4DecodeAheadGpu::bind_lanes invalid lane count {}",
            lane_frames.len()
        );
        let lf = |i: usize| lane_frames.get(i).copied().unwrap_or(dummy);
        let sf = |i: usize| slot_frames.get(i).copied().unwrap_or(dummy);
        let sa = |i: usize| slot_anchors.get(i).copied().unwrap_or(dummy);

        self.lanes_commit_pipe = Some(gpu.native_pipe(
            &da_shader_src(1, 0),
            &[self.verifier.lanes_out_buf(), &self.cfgs_buf, lf(0), lf(1), lf(2), lf(3)],
            std::mem::size_of::<CommitPrepPush>() as u32,
            32,
        )?);
        self.lanes_draft_pipe = Some(gpu.native_pipe(
            &da_shader_src(2, self.emb_fmt),
            &[
                &self.emb_buf,
                self.verifier.lanes_out_buf(),
                &self.cfgs_buf,
                commit_frames,
                sf(0),
                sf(1),
                sf(2),
                sf(3),
                sa(0),
                sa(1),
                sa(2),
                sa(3),
            ],
            std::mem::size_of::<DraftPrepPush>() as u32,
            256,
        )?);
        Ok(())
    }

    pub fn has_single_draft(&self) -> bool {
        self.single_draft_pipe.is_some()
    }

    pub fn has_lanes_pipes(&self) -> bool {
        self.lanes_commit_pipe.is_some() && self.lanes_draft_pipe.is_some()
    }

    pub fn write_inputs(&self, gpu: &Gpu, lanes: &[SpecLaneIn], cfgs: &[Q4DaLaneCfg]) -> Result<()> {
        ensure!(lanes.len() == cfgs.len(), "Q4DecodeAheadGpu: lanes/cfgs len mismatch");
        self.verifier.write_lanes(gpu, lanes)?;
        if !cfgs.is_empty() {
            gpu.write_buf(&self.cfgs_buf, bytemuck::cast_slice(cfgs))?;
        }
        Ok(())
    }

    pub fn write_reject_inputs(&self, gpu: &Gpu, rejects: &[Q4RejectLaneIn]) -> Result<()> {
        ensure!(
            rejects.len() <= SPEC_DEFAULT_MAX_LANES,
            "Q4DecodeAheadGpu: rejects len {} exceeds {}",
            rejects.len(),
            SPEC_DEFAULT_MAX_LANES
        );
        if !rejects.is_empty() {
            gpu.write_buf(&self.reject_in_buf, bytemuck::cast_slice(rejects))?;
        }
        Ok(())
    }

    pub fn read_outputs(&self, gpu: &Gpu, n_lanes: usize) -> Result<Vec<SpecLaneOut>> {
        self.verifier.read_outputs(gpu, n_lanes)
    }

    pub fn read_rng_states(&self, gpu: &Gpu, n_lanes: usize) -> Result<Vec<u64>> {
        ensure!(
            n_lanes <= SPEC_DEFAULT_MAX_LANES,
            "Q4DecodeAheadGpu: read_rng_states n_lanes {} exceeds {}",
            n_lanes,
            SPEC_DEFAULT_MAX_LANES
        );
        if n_lanes == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u32; n_lanes * 2];
        gpu.read_buf_at(&self.rng_out_buf, 0, bytemuck::cast_slice_mut(&mut raw))?;
        let mut out = Vec::with_capacity(n_lanes);
        for b in 0..n_lanes {
            out.push((raw[b * 2] as u64) | ((raw[b * 2 + 1] as u64) << 32));
        }
        Ok(out)
    }

    /// Record `[optional extract_top64 -> verifier (SpecVerifierGpu or reject_pipe) -> commit_prep]`
    /// for appending onto `main_cmd`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_verify_and_commit_prep(
        &self,
        gpu: &Gpu,
        is_lanes: bool,
        n_lanes: u32,
        pass_width: u32,
        row_mask: u32,
        need_top64: bool,
        use_reject_pipe: bool,
    ) -> Result<vk::RecordedCmd> {
        let mut items = Vec::with_capacity(4);
        let ext_pc = ExtractPush {
            vocab: self.vocab,
            n_tiles: self.n_tiles,
            row_mask,
            has_tiles: u32::from(self.has_tiles),
        };
        if need_top64 {
            items.push(Item::Dispatch2(
                &self.extract_part_pipe,
                bytemuck::bytes_of(&ext_pc),
                Q4_EXTRACT_PARTS,
                pass_width,
                true,
            ));
            items.push(Item::Dispatch2(
                &self.extract_merge_pipe,
                bytemuck::bytes_of(&ext_pc),
                pass_width,
                1,
                true,
            ));
        }
        let r_pc = Q4RejectPush { n_lanes, pad0: 0, pad1: 0, pad2: 0 };
        let spec_pc = SpecVerifierGpu::push_bytes(n_lanes);
        if use_reject_pipe {
            items.push(Item::Dispatch2(&self.reject_pipe, bytemuck::bytes_of(&r_pc), n_lanes, 1, true));
        } else {
            items.push(self.verifier.item(&spec_pc, n_lanes, true));
        }
        let cp_pc = CommitPrepPush { n_lanes, pad0: 0, pad1: 0, pad2: 0 };
        let cp_pipe = if is_lanes {
            self.lanes_commit_pipe.as_ref().expect("bind_lanes must be called first")
        } else {
            &self.single_commit_pipe
        };
        items.push(Item::Dispatch2(cp_pipe, bytemuck::bytes_of(&cp_pc), n_lanes, 1, true));
        gpu.record_items(&items)
    }

    /// Record `draft_prep` for prepending onto `tail_cmd`.
    pub fn record_draft_prep(&self, gpu: &Gpu, is_lanes: bool, n_lanes: u32) -> Result<vk::RecordedCmd> {
        let dp_pc = DraftPrepPush {
            h: self.h,
            vocab: self.vocab,
            row_bytes: self.emb_row_bytes,
            n_lanes,
            mode: u32::from(is_lanes),
            pad0: 0,
            pad1: 0,
            emb_scale: self.emb_scale,
        };
        let dp_pipe = if is_lanes {
            self.lanes_draft_pipe.as_ref().expect("bind_lanes must be called first")
        } else {
            self.single_draft_pipe.as_ref().expect("single_draft_pipe missing")
        };
        let gx = self.h.div_ceil(256);
        gpu.record_items(&[Item::Dispatch2(dp_pipe, bytemuck::bytes_of(&dp_pc), gx, n_lanes, true)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::Rng;
    use quant::dequant_row;

    fn cpu_top64(row_logits: &[f32], tiles: Option<&[u32]>) -> [TopPair; SPEC_TOP_K] {
        let mut cands: Vec<(f32, u32)> = Vec::new();
        match tiles {
            Some(ts) => {
                for &t in ts {
                    let base = (t as usize) * 32;
                    let end = (base + 32).min(row_logits.len());
                    for col in base..end {
                        let v = row_logits[col];
                        if v.is_finite() {
                            cands.push((v, col as u32));
                        }
                    }
                }
            }
            None => {
                for (col, &v) in row_logits.iter().enumerate() {
                    if v.is_finite() {
                        cands.push((v, col as u32));
                    }
                }
            }
        }
        cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = [TopPair::default(); SPEC_TOP_K];
        for (dst, &(val, id)) in out.iter_mut().zip(cands.iter().take(SPEC_TOP_K)) {
            *dst = TopPair { val, id };
        }
        out
    }

    #[test]
    fn extract_top64_matches_cpu_exact_compact_full_ties_and_adversarial() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipping: no Metal GPU");
            return Ok(());
        };
        let vocab = 4099usize; // intentionally non-multiple of 32
        let n_tiles = vocab.div_ceil(32);
        let rows = 8usize;

        let mut rng = Rng::new(0xA1B2_C3D4_E5F6_0718);
        let mut logits = vec![-20.0f32; rows * vocab];
        for r in 0..rows {
            for c in 0..vocab {
                let u = rng.next_f64() as f32;
                logits[r * vocab + c] = (u - 0.5) * 10.0;
            }
        }
        // Row 0: adversarial — put all 70 highest values in lane 0 of distinct tiles!
        for k in 0..70usize {
            logits[k * 32] = 50.0 + (k as f32) * 0.25;
        }
        // Row 1: exact ties across 20 tokens + NaNs + -inf + +inf.
        for k in 0..20usize {
            logits[vocab + k * 53 + 7] = 42.0;
        }
        logits[vocab + 13] = f32::NAN;
        logits[vocab + 17] = f32::INFINITY;
        logits[vocab + 19] = f32::NEG_INFINITY;
        // Row 2: tail tile (non-multiple of 32) holds top values.
        for c in (vocab - 3)..vocab {
            logits[2 * vocab + c] = 99.0 + (c - (vocab - 3)) as f32;
        }

        let logits_buf = gpu.alloc((logits.len() * 4) as u64)?;
        let tiles_buf = gpu.alloc(((1 + n_tiles) * 4) as u64)?;
        let part_buf = gpu.alloc((rows * Q4_EXTRACT_PARTS as usize * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let top64_buf = gpu.alloc((rows * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        gpu.write_buf(&logits_buf, bytemuck::cast_slice(&logits))?;

        let part_pipe = gpu.native_pipe(
            &da_shader_src(0, 0),
            &[&logits_buf, &tiles_buf, &part_buf],
            std::mem::size_of::<ExtractPush>() as u32,
            256,
        )?;
        let merge_pipe = gpu.native_pipe(
            &da_shader_src(4, 0),
            &[&part_buf, &tiles_buf, &top64_buf],
            std::mem::size_of::<ExtractPush>() as u32,
            256,
        )?;

        let run_extract = |pc: &ExtractPush| -> Result<Vec<TopPair>> {
            gpu.run_items(
                &[
                    Item::Dispatch2(&part_pipe, bytemuck::bytes_of(pc), Q4_EXTRACT_PARTS, rows as u32, true),
                    Item::Dispatch2(&merge_pipe, bytemuck::bytes_of(pc), rows as u32, 1, true),
                ],
                1,
            )?;
            let mut got = vec![TopPair::default(); rows * SPEC_TOP_K];
            gpu.read_buf(&top64_buf, bytemuck::cast_slice_mut(&mut got))?;
            Ok(got)
        };

        // Mode A: compact surviving tiles (including tail tile & adversarial tiles, unsorted order).
        let mut surv: Vec<u32> = (0..75u32).rev().collect();
        surv.push((n_tiles - 1) as u32);
        surv.push(90);
        let mut tiles_data = Vec::with_capacity(1 + surv.len());
        tiles_data.push(surv.len() as u32);
        tiles_data.extend_from_slice(&surv);
        gpu.write_buf(&tiles_buf, bytemuck::cast_slice(&tiles_data))?;

        let row_mask = 0b0101_0111u32; // rows 0,1,2,4,6 active; rows 3,5,7 masked out
        let pc_compact = ExtractPush { vocab: vocab as u32, n_tiles: n_tiles as u32, row_mask, has_tiles: 1 };
        let got = run_extract(&pc_compact)?;

        for r in 0..rows {
            let slice = &got[r * SPEC_TOP_K..(r + 1) * SPEC_TOP_K];
            if ((row_mask >> r) & 1) == 0 {
                assert!(slice.iter().all(|&p| p == TopPair::default()), "masked row {r} not sentinel");
            } else {
                let want = cpu_top64(&logits[r * vocab..(r + 1) * vocab], Some(&surv));
                assert_eq!(slice, &want[..], "compact top64 mismatch on row {r}");
            }
        }

        // Mode A2: tiny compact list (`p_eff == 1`, 3 tiles) & empty list (0 tiles).
        gpu.write_buf(&tiles_buf, bytemuck::cast_slice(&[3u32, 0, 5, (n_tiles - 1) as u32]))?;
        let got_small = run_extract(&ExtractPush { vocab: vocab as u32, n_tiles: n_tiles as u32, row_mask: 0, has_tiles: 1 })?;
        for r in 0..rows {
            let want = cpu_top64(&logits[r * vocab..(r + 1) * vocab], Some(&[0, 5, (n_tiles - 1) as u32]));
            assert_eq!(&got_small[r * SPEC_TOP_K..(r + 1) * SPEC_TOP_K], &want[..], "tiny compact mismatch row {r}");
        }
        gpu.write_buf(&tiles_buf, bytemuck::cast_slice(&[0u32]))?;
        let got_empty = run_extract(&ExtractPush { vocab: vocab as u32, n_tiles: n_tiles as u32, row_mask: 0, has_tiles: 1 })?;
        assert!(got_empty.iter().all(|&p| p == TopPair::default()), "empty tiles must return sentinels");

        // Mode B: full dense mode (`survived_tiles[0] == u32::MAX`).
        gpu.write_buf(&tiles_buf, bytemuck::cast_slice(&[u32::MAX]))?;
        let pc_full = ExtractPush { vocab: vocab as u32, n_tiles: n_tiles as u32, row_mask: 0, has_tiles: 1 };
        let got = run_extract(&pc_full)?;
        for r in 0..rows {
            let want = cpu_top64(&logits[r * vocab..(r + 1) * vocab], None);
            assert_eq!(&got[r * SPEC_TOP_K..(r + 1) * SPEC_TOP_K], &want[..], "full top64 mismatch on row {r}");
        }

        // Mode C: large vocab (`50_000` -> `1563` tiles, `p_eff = 32`, `n_steps = 7` in OP 0, `n_steps = 8` in OP 4)
        // exercising the `batch_cnt == 4 && !last_step && nc < 256` non-flushing `else` branch + step 5 increments!
        {
            let lv = 50_000usize;
            let lnt = lv.div_ceil(32);
            let lrows = 4usize;
            let mut llg = vec![-100.0f32; lrows * lv];
            for r in 0..lrows {
                for t in 0..256usize {
                    for l in 0..32usize {
                        let col = t * 32 + l;
                        llg[r * lv + col] = (l as f32) * 0.01 - 0.1 + (r as f32) * 0.001;
                    }
                }
                for s in 1..=4usize {
                    for p in 0..32usize {
                        for k in 0..2usize {
                            let tile = p * 8 + (k % 8) + s * 256;
                            if tile < lnt {
                                for l in 0..30usize {
                                    let col = tile * 32 + l;
                                    if col < lv {
                                        llg[r * lv + col] = 1.0 + (s as f32) + (p as f32) * 0.01 + (l as f32) * 1e-3;
                                    }
                                }
                            }
                        }
                    }
                }
                for s in 5..=6usize {
                    for p in 0..32usize {
                        let tile = p * 8 + s * 256;
                        if tile < lnt {
                            for l in 0..32usize {
                                let col = tile * 32 + l;
                                if col < lv {
                                    llg[r * lv + col] = 20.0 + (s as f32) + (p as f32) * 0.02 + (l as f32) * 1e-3;
                                }
                            }
                        }
                    }
                }
            }
            let l_lg_buf = gpu.alloc((llg.len() * 4) as u64)?;
            let l_tiles_buf = gpu.alloc(((1 + lnt) * 4) as u64)?;
            let l_part_buf = gpu.alloc((lrows * Q4_EXTRACT_PARTS as usize * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
            let l_top64_buf = gpu.alloc((lrows * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
            gpu.write_buf(&l_lg_buf, bytemuck::cast_slice(&llg))?;
            gpu.write_buf(&l_tiles_buf, bytemuck::cast_slice(&[u32::MAX]))?;
            let lp_pipe = gpu.native_pipe(
                &da_shader_src(0, 0),
                &[&l_lg_buf, &l_tiles_buf, &l_part_buf],
                std::mem::size_of::<ExtractPush>() as u32,
                256,
            )?;
            let lm_pipe = gpu.native_pipe(
                &da_shader_src(4, 0),
                &[&l_part_buf, &l_tiles_buf, &l_top64_buf],
                std::mem::size_of::<ExtractPush>() as u32,
                256,
            )?;
            let lpc = ExtractPush { vocab: lv as u32, n_tiles: lnt as u32, row_mask: 0, has_tiles: 1 };
            for _ in 0..8 {
                gpu.run_items(
                    &[
                        Item::Dispatch2(&lp_pipe, bytemuck::bytes_of(&lpc), Q4_EXTRACT_PARTS, lrows as u32, true),
                        Item::Dispatch2(&lm_pipe, bytemuck::bytes_of(&lpc), lrows as u32, 1, true),
                    ],
                    1,
                )?;
            }
            let mut lgot = vec![TopPair::default(); lrows * SPEC_TOP_K];
            gpu.read_buf(&l_top64_buf, bytemuck::cast_slice_mut(&mut lgot))?;
            for r in 0..lrows {
                let want = cpu_top64(&llg[r * lv..(r + 1) * lv], None);
                assert_eq!(&lgot[r * SPEC_TOP_K..(r + 1) * SPEC_TOP_K], &want[..], "large-vocab multi-step mismatch row {r}");
            }
        }
        Ok(())
    }

    #[test]
    fn commit_prep_and_draft_prep_match_cpu_across_quant_formats() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipping: no Metal GPU");
            return Ok(());
        };
        let n_lanes = 3usize;
        let out_buf = gpu.alloc((4 * std::mem::size_of::<SpecLaneOut>()) as u64)?;
        let cfg_buf = gpu.alloc((4 * std::mem::size_of::<Q4DaLaneCfg>()) as u64)?;
        let frames: Vec<Buf> = (0..4).map(|_| gpu.alloc(24 * 4)).collect::<Result<_>>()?;
        let dummy = gpu.alloc(256)?;

        let mut outs = [SpecLaneOut::default(); 4];
        // Lane 0: 11-token tree path (exercises both frame[12] and frame[15]!)
        outs[0].retained_count = 11;
        outs[0].next_anchor = 5;
        let rows0 = [0u32, 1, 3, 4, 6, 7, 8, 9, 11, 13, 15];
        outs[0].retained_rows[..11].copy_from_slice(&rows0);
        // Lane 1: linear 4-token commit
        outs[1].retained_count = 4;
        outs[1].next_anchor = 2;
        outs[1].retained_rows[..4].copy_from_slice(&[0, 1, 2, 3]);
        // Lane 2: 1-token reject
        outs[2].retained_count = 1;
        outs[2].next_anchor = 7;
        outs[2].retained_rows[0] = 0;

        let cfgs = [
            Q4DaLaneCfg { start_pos: 100, first_row: 0, width: 16, target_lane: 2, live_slot: 0, n_state_slots: 1, flags: Q4_DA_FLAG_TREE | Q4_DA_FLAG_MROPE, rpos: 88 },
            Q4DaLaneCfg { start_pos: 250, first_row: 6, width: 5, target_lane: 0, live_slot: 0, n_state_slots: 1, flags: 0, rpos: 0 },
            Q4DaLaneCfg { start_pos: 512, first_row: 11, width: 5, target_lane: 3, live_slot: 0, n_state_slots: 1, flags: Q4_DA_FLAG_TREE, rpos: 0 },
            Q4DaLaneCfg::default(),
        ];
        gpu.write_buf(&out_buf, bytemuck::cast_slice(&outs))?;
        gpu.write_buf(&cfg_buf, bytemuck::cast_slice(&cfgs))?;

        let commit_pipe = gpu.native_pipe(
            &da_shader_src(1, 0),
            &[&out_buf, &cfg_buf, &frames[0], &frames[1], &frames[2], &frames[3]],
            std::mem::size_of::<CommitPrepPush>() as u32,
            32,
        )?;
        let cp_pc = CommitPrepPush { n_lanes: n_lanes as u32, pad0: 0, pad1: 0, pad2: 0 };
        gpu.run_items(&[Item::Dispatch2(&commit_pipe, bytemuck::bytes_of(&cp_pc), n_lanes as u32, 1, true)], 1)?;

        let mut f2 = [0u32; 24];
        gpu.read_buf(&frames[2], bytemuck::cast_slice_mut(&mut f2))?;
        assert_eq!(f2[0], 100);
        assert_eq!(f2[2], 1);
        assert_eq!(f2[3], 0x8000_0000);
        assert_eq!(f2[4], 1);
        assert_eq!(f2[5], 88);
        assert_eq!(f2[6], 0x5000_0000 | 0x0800_0000 | 11);
        let mut expected_pack = 0u64;
        for (k, &r) in rows0.iter().enumerate().skip(1) {
            expected_pack |= (r as u64) << (4 * k);
        }
        assert_eq!(f2[12], expected_pack as u32);
        assert_eq!(f2[15], (expected_pack >> 32) as u32);

        let mut f0 = [0u32; 24];
        gpu.read_buf(&frames[0], bytemuck::cast_slice_mut(&mut f0))?;
        assert_eq!(f0[0], 250);
        assert_eq!(f0[6], 0x5000_0000 | 4);
        assert_eq!((f0[12], f0[15]), (0, 0));

        // Now verify `draft_prep` across representative quant formats (including Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32, IQ4_XS, MXFP4).
        let h = 256usize;
        let vocab = 10usize;
        let emb_scale = 1.25f32;
        let commit_frames = gpu.alloc(16 * 256)?;
        let sframes: Vec<Buf> = (0..4).map(|_| gpu.alloc(16)).collect::<Result<_>>()?;
        let anchors: Vec<Buf> = (0..4).map(|_| gpu.alloc((h * 4) as u64)).collect::<Result<_>>()?;

        let mut rng = Rng::new(0x1122_3344_5566_7788);
        for canon in [
            Canonical::F32,
            Canonical::F16,
            Canonical::Bf16,
            Canonical::Q8,
            Canonical::Q4_0,
            Canonical::Q4_1,
            Canonical::Q5_0,
            Canonical::Q5_1,
            Canonical::Q4K,
            Canonical::Q5K,
            Canonical::Q6K,
            Canonical::Iq4Nl,
            Canonical::Iq4Xs,
            Canonical::Mxfp4,
        ] {
            let fmt = emb_fmt_code(canon).unwrap();
            let be = canon.block_elems() as usize;
            let bb = canon.block_bytes() as usize;
            let row_bytes = (h / be) * bb;
            let mut raw = vec![0u8; vocab * row_bytes];
            for b in &mut raw {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
            // Sanitize half/f32 scale bytes so random patterns never produce NaN/subnormal infinities.
            for r in 0..vocab {
                for blk in 0..(h / be) {
                    let off = r * row_bytes + blk * bb;
                    let safe_h = half::f16::from_f32(0.0625 * ((blk + r + 1) as f32)).to_le_bytes();
                    let safe_m = half::f16::from_f32(0.015625 * ((r + 1) as f32)).to_le_bytes();
                    match canon {
                        Canonical::F32 => {
                            let v = (((r * 13 + blk) as f32) - 50.0) * 0.05;
                            raw[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        }
                        Canonical::F16 => raw[off..off + 2].copy_from_slice(&safe_h),
                        Canonical::Bf16 => {
                            let v = (((r * 13 + blk) as f32) - 50.0) * 0.05;
                            raw[off..off + 2].copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
                        }
                        Canonical::Q4K | Canonical::Q5K | Canonical::Q4_1 | Canonical::Q5_1 => {
                            raw[off..off + 2].copy_from_slice(&safe_h);
                            raw[off + 2..off + 4].copy_from_slice(&safe_m);
                        }
                        Canonical::Q6K => raw[off + 208..off + 210].copy_from_slice(&safe_h),
                        Canonical::Q8 | Canonical::Q4_0 | Canonical::Q5_0 | Canonical::Iq4Nl | Canonical::Iq4Xs => {
                            raw[off..off + 2].copy_from_slice(&safe_h);
                        }
                        Canonical::Mxfp4 => {
                            raw[off] = 120 + ((r + blk) as u8 % 10);
                        }
                        _ => {}
                    }
                }
            }
            let emb_buf = gpu.alloc(raw.len() as u64)?;
            gpu.write_buf(&emb_buf, &raw)?;
            let draft_pipe = gpu.native_pipe(
                &da_shader_src(2, fmt),
                &[
                    &emb_buf,
                    &out_buf,
                    &cfg_buf,
                    &commit_frames,
                    &sframes[0],
                    &sframes[1],
                    &sframes[2],
                    &sframes[3],
                    &anchors[0],
                    &anchors[1],
                    &anchors[2],
                    &anchors[3],
                ],
                std::mem::size_of::<DraftPrepPush>() as u32,
                256,
            )?;

            // Test multi-lane mode (mode = 1).
            let mut lane_cfgs = cfgs;
            lane_cfgs[0].width = 6;
            gpu.write_buf(&cfg_buf, bytemuck::cast_slice(&lane_cfgs))?;
            let dp_pc = DraftPrepPush {
                h: h as u32,
                vocab: vocab as u32,
                row_bytes: row_bytes as u32,
                n_lanes: n_lanes as u32,
                mode: 1,
                pad0: 0,
                pad1: 0,
                emb_scale,
            };
            gpu.run_items(&[Item::Dispatch2(&draft_pipe, bytemuck::bytes_of(&dp_pc), (h as u32).div_ceil(256), n_lanes as u32, true)], 1)?;

            // Check slot frames, commit_frames, and dequantized anchors against CPU `dequant_row`.
            let mut cf_host = vec![0u32; 16 * 64];
            gpu.read_buf(&commit_frames, bytemuck::cast_slice_mut(&mut cf_host))?;
            for b in 0..n_lanes {
                let mut sf = [0u32; 4];
                gpu.read_buf(&sframes[b], bytemuck::cast_slice_mut(&mut sf))?;
                let eff_n = outs[b].retained_count.min(lane_cfgs[b].width);
                assert_eq!(sf[0], lane_cfgs[b].start_pos + eff_n, "{canon:?} lane {b} next pos");
                assert_eq!(sf[1], outs[b].next_anchor, "{canon:?} lane {b} next anchor");
                for k in 0..lane_cfgs[b].width {
                    let row = (lane_cfgs[b].first_row + k) as usize;
                    let want = if k < eff_n { lane_cfgs[b].start_pos + k } else { u32::MAX };
                    assert_eq!(cf_host[row * 64], want, "{canon:?} lane {b} commit_frame row {row}");
                }
                let mut got_emb = vec![0.0f32; h];
                gpu.read_buf(&anchors[b], bytemuck::cast_slice_mut(&mut got_emb))?;
                let mut want_emb = vec![0.0f32; h];
                let tok = outs[b].next_anchor as usize;
                dequant_row(canon, &raw[tok * row_bytes..(tok + 1) * row_bytes], &mut want_emb);
                for v in &mut want_emb {
                    *v *= emb_scale;
                }
                let max_err = got_emb
                    .iter()
                    .zip(&want_emb)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= 1e-5,
                    "{canon:?} lane {b} draft_prep dequant max_err={max_err}"
                );
            }
            let _ = &dummy;
        }
        Ok(())
    }

    #[test]
    fn reject_pipe_matches_cpu_bit_for_bit_and_is_distribution_exact() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipping: no Metal GPU");
            return Ok(());
        };
        let n_lanes = 4usize;
        let max_rows = 32usize;
        let top64_buf = gpu.alloc((max_rows * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let winners_buf = gpu.alloc((max_rows * 4) as u64)?;
        let lanes_in_buf = gpu.alloc((n_lanes * std::mem::size_of::<SpecLaneIn>()) as u64)?;
        let reject_in_buf = gpu.alloc((n_lanes * std::mem::size_of::<Q4RejectLaneIn>()) as u64)?;
        let lanes_out_buf = gpu.alloc((n_lanes * std::mem::size_of::<SpecLaneOut>()) as u64)?;
        let rng_out_buf = gpu.alloc((n_lanes * 2 * 4) as u64)?;

        let pipe = gpu.native_pipe(
            &da_shader_src(3, 0),
            &[&top64_buf, &winners_buf, &lanes_in_buf, &reject_in_buf, &lanes_out_buf, &rng_out_buf],
            std::mem::size_of::<Q4RejectPush>() as u32,
            64,
        )?;

        let mut rng = Rng::new(0x55AA_1234_9876_FEDC);
        let mut top64 = vec![TopPair::default(); max_rows * SPEC_TOP_K];
        let mut winners = vec![0u32; max_rows];
        for r in 0..max_rows {
            let mut row: Vec<(f32, u32)> = (0..SPEC_TOP_K)
                .map(|i| {
                    let v = 6.0 - (i as f32) * 0.12 + ((rng.next_u64() & 0xFF) as f32) * 0.002;
                    let id = ((r * 17 + i * 3 + 5) % 256) as u32;
                    (v, id)
                })
                .collect();
            row.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            winners[r] = row[0].1;
            for (i, &(val, id)) in row.iter().enumerate() {
                top64[r * SPEC_TOP_K + i] = TopPair { val, id };
            }
        }
        gpu.write_buf(&top64_buf, bytemuck::cast_slice(&top64))?;
        gpu.write_buf(&winners_buf, bytemuck::cast_slice(&winners))?;

        // 1. Mixed 4-lane batch across 40 seeds:
        //    lane 0 = greedy (winners), lane 1 = spec_reject multi-child branching + deterministic ShadowBurst child,
        //    lane 2 = spec_reject with stop token & min_p/top_p, lane 3 = single_draw.
        for trial in 0..40u64 {
            let mut lanes_in = [SpecLaneIn::default(); 4];
            let mut rej_in = [Q4RejectLaneIn::default(); 4];

            // Lane 0: greedy linear chain matching winners[0..4]
            lanes_in[0].row_offset = 0;
            lanes_in[0].max_retained = 6;
            lanes_in[0].input_mode = 1;
            lanes_in[0].set_tree(&[99, winners[0], winners[1], winners[2], 777], &[-1, 0, 1, 2, 3]);
            rej_in[0].mode = Q4_REJECT_MODE_GREEDY;
            rej_in[0].set_rng(&Rng::new(10 + trial));

            // Lane 1: branching tree with stochastic + deterministic children
            let t1_base = 6usize;
            let row6_ids: Vec<u32> = (0..8).map(|i| top64[t1_base * SPEC_TOP_K + i].id).collect();
            let row7_ids: Vec<u32> = (0..8).map(|i| top64[(t1_base + 1) * SPEC_TOP_K + i].id).collect();
            let toks1 = [100, row6_ids[0], row6_ids[1], row6_ids[2], row7_ids[0], row7_ids[1]];
            let pars1 = [-1, 0, 0, 0, 1, 1];
            lanes_in[1].row_offset = t1_base as u32;
            lanes_in[1].max_retained = 5;
            lanes_in[1].input_mode = 0;
            lanes_in[1].temp = 1.0;
            lanes_in[1].top_k = 20;
            lanes_in[1].top_p = 0.95;
            lanes_in[1].min_p = 0.02;
            lanes_in[1].set_tree(&toks1, &pars1);
            rej_in[1].mode = Q4_REJECT_MODE_SPEC_REJECT;
            rej_in[1].set_rng(&Rng::new(1000 + trial * 37));
            let props1 = vec![
                NodeProposal { ids: row6_ids[..6].to_vec(), probs: vec![0.35, 0.25, 0.15, 0.1, 0.1, 0.05] },
                NodeProposal { ids: row7_ids[..4].to_vec(), probs: vec![0.4, 0.3, 0.2, 0.1] },
            ];
            let det1 = vec![false, false, true, false, false, true];
            rej_in[1].set_proposals(&props1, &det1);

            // Lane 2: spec_reject with stop token and tight max_retained = 2
            let t2_base = 14usize;
            let row14_ids: Vec<u32> = (0..6).map(|i| top64[t2_base * SPEC_TOP_K + i].id).collect();
            lanes_in[2].row_offset = t2_base as u32;
            lanes_in[2].max_retained = 2;
            lanes_in[2].temp = 0.7;
            lanes_in[2].top_k = 16;
            lanes_in[2].top_p = 0.9;
            lanes_in[2].min_p = 0.05;
            let _ = lanes_in[2].set_stops(&[row14_ids[0], row14_ids[2]]);
            lanes_in[2].set_tree(&[200, row14_ids[0], row14_ids[1], row14_ids[3]], &[-1, 0, 1, 2]);
            rej_in[2].mode = Q4_REJECT_MODE_SPEC_REJECT;
            rej_in[2].set_rng(&Rng::new(5000 + trial * 91));
            let props2 = vec![NodeProposal { ids: row14_ids[..4].to_vec(), probs: vec![0.5, 0.25, 0.15, 0.1] }];
            rej_in[2].set_proposals(&props2, &[false, false, false, false]);

            // Lane 3: single_draw mode
            let t3_base = 20usize;
            let row20_ids: Vec<u32> = (0..4).map(|i| top64[t3_base * SPEC_TOP_K + i].id).collect();
            lanes_in[3].row_offset = t3_base as u32;
            lanes_in[3].max_retained = 4;
            lanes_in[3].temp = 0.85;
            lanes_in[3].top_k = 32;
            lanes_in[3].top_p = 0.95;
            lanes_in[3].set_tree(&[300, row20_ids[0], row20_ids[1]], &[-1, 0, 1]);
            rej_in[3].mode = Q4_REJECT_MODE_SINGLE_DRAW;
            rej_in[3].set_rng(&Rng::new(9000 + trial * 13));

            gpu.write_buf(&lanes_in_buf, bytemuck::cast_slice(&lanes_in))?;
            gpu.write_buf(&reject_in_buf, bytemuck::cast_slice(&rej_in))?;
            let pc = Q4RejectPush { n_lanes: 4, pad0: 0, pad1: 0, pad2: 0 };
            gpu.run_items(&[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), 4, 1, true)], 1)?;

            let mut got_outs = [SpecLaneOut::default(); 4];
            let mut got_rngs = [0u32; 8];
            gpu.read_buf(&lanes_out_buf, bytemuck::cast_slice_mut(&mut got_outs))?;
            gpu.read_buf(&rng_out_buf, bytemuck::cast_slice_mut(&mut got_rngs))?;

            for b in 0..4 {
                let (want_out, want_rng) = verify_lane_reject_cpu(&top64, &winners, &lanes_in[b], &rej_in[b]);
                let got_rng = (got_rngs[b * 2] as u64) | ((got_rngs[b * 2 + 1] as u64) << 32);
                assert_eq!(got_outs[b], want_out, "trial {trial} lane {b} SpecLaneOut mismatch");
                assert_eq!(got_rng, want_rng, "trial {trial} lane {b} RNG state mismatch");
            }
        }

        // 2. Lossless exact distribution test (120k draws via `verify_lane_reject_cpu`, proven bit-identical to GPU):
        //    (a) Mismatched proposal q != p must preserve exact softmax target p (TVD < 0.008).
        //    (b) Matched 1-child proposal q == p must achieve 100% acceptance (zero Gumbel-Max penalty!).
        let target_logits = [2.2f32, 1.5, 0.9, 0.3, -0.2, -0.8];
        let mut t64_dist = [TopPair::default(); 2 * SPEC_TOP_K];
        for r in 0..2 {
            for (i, &v) in target_logits.iter().enumerate() {
                t64_dist[r * SPEC_TOP_K + i] = TopPair { val: v, id: i as u32 };
            }
        }
        let max_l = target_logits[0];
        let exps: Vec<f64> = target_logits.iter().map(|&v| f64::from(v - max_l).exp()).collect();
        let esum: f64 = exps.iter().sum();
        let target_p: Vec<f64> = exps.iter().map(|&e| e / esum).collect();
        let q_mismatch = vec![0.15f32, 0.35, 0.20, 0.15, 0.10, 0.05];
        let q_exact: Vec<f32> = target_p.iter().map(|&p| p as f32).collect();

        let mut counts = [0usize; 6];
        let n_draws = 120_000usize;
        let mut draw_rng = Rng::new(0x1357_2468_ABCD_EF01);
        let mut ver_rng = Rng::new(0x9988_7766_5544_3322);
        for _ in 0..n_draws {
            // Draw 1st child from q_mismatch, 2nd child without replacement from remaining q_mismatch.
            let u1 = draw_rng.next_f32();
            let mut c1 = 5usize;
            let mut cum = 0.0f32;
            for (i, &q) in q_mismatch.iter().enumerate() {
                cum += q;
                if cum > u1 {
                    c1 = i;
                    break;
                }
            }
            let rem_q = 1.0 - q_mismatch[c1];
            let u2 = draw_rng.next_f32() * rem_q;
            let mut c2 = (c1 + 1) % 6;
            let mut cum2 = 0.0f32;
            for (i, &q) in q_mismatch.iter().enumerate() {
                if i == c1 {
                    continue;
                }
                cum2 += q;
                if cum2 > u2 {
                    c2 = i;
                    break;
                }
            }
            let mut si = SpecLaneIn::default();
            si.max_retained = 1;
            si.temp = 1.0;
            si.top_k = 6;
            si.top_p = 1.0;
            si.set_tree(&[99, c1 as u32, c2 as u32], &[-1, 0, 0]);
            let mut rj = Q4RejectLaneIn::default();
            rj.mode = Q4_REJECT_MODE_SPEC_REJECT;
            rj.set_rng(&ver_rng);
            rj.set_proposals(
                &[NodeProposal { ids: (0..6u32).collect(), probs: q_mismatch.clone() }],
                &[false, false, false],
            );
            let (out, next_st) = verify_lane_reject_cpu(&t64_dist, &[], &si, &rj);
            ver_rng.set_state(next_st);
            counts[out.output_tokens[0] as usize] += 1;
        }
        let tvd: f64 = 0.5
            * counts
                .iter()
                .zip(&target_p)
                .map(|(&c, &p)| (c as f64 / n_draws as f64 - p).abs())
                .sum::<f64>();
        assert!(tvd < 0.008, "spec_reject TVD={tvd:.5} exceeds 0.008");

        // Matched 1-child q == p must achieve 100% acceptance!
        let mut accepted = 0usize;
        for _ in 0..2000 {
            let u = draw_rng.next_f32();
            let mut c1 = 5usize;
            let mut cum = 0.0f32;
            for (i, &q) in q_exact.iter().enumerate() {
                cum += q;
                if cum > u {
                    c1 = i;
                    break;
                }
            }
            let mut si = SpecLaneIn::default();
            si.max_retained = 2;
            si.temp = 1.0;
            si.top_k = 6;
            si.top_p = 1.0;
            si.set_tree(&[99, c1 as u32], &[-1, 0]);
            let mut rj = Q4RejectLaneIn::default();
            rj.mode = Q4_REJECT_MODE_SPEC_REJECT;
            rj.set_rng(&ver_rng);
            rj.set_proposals(
                &[NodeProposal { ids: (0..6u32).collect(), probs: q_exact.clone() }],
                &[false, false],
            );
            let (out, next_st) = verify_lane_reject_cpu(&t64_dist, &[], &si, &rj);
            ver_rng.set_state(next_st);
            if out.accepted_count == 1 {
                accepted += 1;
            }
        }
        assert!(accepted >= 1995, "1-child q==p must accept ~100%, got {accepted}/2000");
        Ok(())
    }

    #[test]
    #[ignore]
    fn bench_extract_top64_and_reject_timing() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            return Ok(());
        };
        let vocab = 248_320usize;
        let n_tiles = kernels::qwen4_lm_head::n_tiles(vocab as u32);
        let max_m = 16usize;
        let logits_buf = gpu.alloc((max_m * vocab * 4) as u64)?;
        let tiles_buf = gpu.alloc(((1 + n_tiles as usize) * 4) as u64)?;
        let part_buf = gpu.alloc((max_m * Q4_EXTRACT_PARTS as usize * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let top64_buf = gpu.alloc((max_m * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let argmax_buf = gpu.alloc((max_m * 4) as u64)?;
        let reject_in_buf = gpu.alloc((4 * std::mem::size_of::<Q4RejectLaneIn>()) as u64)?;
        let rng_out_buf = gpu.alloc((4 * 8) as u64)?;
        let verifier = SpecVerifierGpu::new(&gpu, &top64_buf, &argmax_buf, 4)?;

        let mut lg = vec![0.0f32; max_m * vocab];
        // Adversarial strictly increasing logits so EVERY iteration beats `best_v[63]`!
        for r in 0..max_m {
            for c in 0..vocab {
                lg[r * vocab + c] = (c as f32) * 1e-4 + (r as f32) * 0.01;
            }
        }
        gpu.write_buf(&logits_buf, bytemuck::cast_slice(&lg))?;

        let part_pipe = gpu.native_pipe(
            &da_shader_src(0, 0),
            &[&logits_buf, &tiles_buf, &part_buf],
            std::mem::size_of::<ExtractPush>() as u32,
            256,
        )?;
        let merge_pipe = gpu.native_pipe(
            &da_shader_src(4, 0),
            &[&part_buf, &tiles_buf, &top64_buf],
            std::mem::size_of::<ExtractPush>() as u32,
            256,
        )?;
        let reject_pipe = gpu.native_pipe(
            &da_shader_src(3, 0),
            &[
                &top64_buf,
                &argmax_buf,
                verifier.lanes_in_buf(),
                &reject_in_buf,
                verifier.lanes_out_buf(),
                &rng_out_buf,
            ],
            std::mem::size_of::<Q4RejectPush>() as u32,
            64,
        )?;

        for &(label, tc) in &[("compact_200", 200u32), ("compact_1500", 1500u32), ("compact_4000", 4000u32), ("full_7760", u32::MAX)] {
            let mut tv = vec![0u32; 1 + n_tiles as usize];
            tv[0] = tc;
            if tc != u32::MAX {
                for i in 0..tc {
                    tv[1 + i as usize] = i;
                }
            }
            gpu.write_buf(&tiles_buf, bytemuck::cast_slice(&tv))?;
            for &m in &[4u32, 8u32, 16u32] {
                let pc = ExtractPush {
                    vocab: vocab as u32,
                    n_tiles,
                    row_mask: (1u32 << m) - 1,
                    has_tiles: 1,
                };
                let cmd = gpu.record_items(&[
                    Item::Dispatch2(&part_pipe, bytemuck::bytes_of(&pc), Q4_EXTRACT_PARTS, m, true),
                    Item::Dispatch2(&merge_pipe, bytemuck::bytes_of(&pc), m, 1, true),
                ])?;
                let _ = gpu.submit_recorded(&cmd)?;
                let mut tot = 0.0;
                for _ in 0..20 {
                    tot += gpu.submit_recorded(&cmd)?;
                }
                eprintln!("extract_top64_2pass {label:12} M={m:2}: {:.3} ms", tot * 1e3 / 20.0);
            }
        }

        let rpc = Q4RejectPush { n_lanes: 3, pad0: 0, pad1: 0, pad2: 0 };
        let rcmd = gpu.record_items(&[Item::Dispatch2(&reject_pipe, bytemuck::bytes_of(&rpc), 3, 1, true)])?;
        let _ = gpu.submit_recorded(&rcmd)?;
        let mut tot = 0.0;
        for _ in 0..50 {
            tot += gpu.submit_recorded(&rcmd)?;
        }
        eprintln!("reject_pipe   n_lanes=3  : {:.3} ms", tot * 1e3 / 50.0);
        Ok(())
    }
}
