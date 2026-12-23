//! Glimmer 1.5 DFlash-2 speculative assistant on Apple Silicon Metal:
//! - Ranked Markov-selector L2-norm UMA shortlist (`65,536` rows on `< 64 GiB` Macs with 512-slot dynamic
//!   prompt ring, or full `202,048` zero-copy `output.weight` on `>= 64 GiB` Max/Ultra hosts),
//! - Exact 15-step `16x16` Viterbi DP over the rank-256 bilinear Markov transition selector,
//! - Calibrated M4/M5 cost-line dynamic verify width (`N in {8, 16}` greedy) + timed `DraftPacer`,
//! - Zero-VRAM `ShadowBurstDrafter` (`BurstEdit` / `"prediction"` + 1-token post-edit bridge, `N = 8..64`).
use super::*;
use std::path::Path;
use std::time::{Duration, Instant};

pub(super) const TAPS: [usize; 5] = [2, 14, 26, 38, 50];
const H: u32 = 6656;
const V: u32 = 202048;
const MASK: u32 = 201818;
const RANK: usize = 256;
const TOP_K: usize = 16;
const MAX_STEPS: usize = 15;
#[cfg(test)]
const PAIRS_PER_ROW_FULL: usize = V.div_ceil(512) as usize * 16;
const EPS: f32 = 1e-5;

struct DraftShortlist {
    buf_idx: usize,
    row_bytes: u64,
    static_len: usize,
    dyn_cap: usize,
    dyn_cursor: usize,
    s2t: Vec<u32>,
    t2s: Vec<u32>,
    init_dyn_ids: Vec<u32>,
    dirty_slots: Vec<bool>,
    needs_reset: bool,
}

pub(super) struct Draft {
    encode: Vec<Step>,
    layers: Vec<Vec<Step>>,
    output: Vec<Step>,
    propose_head: Step,
    verify: Vec<Step>,
    gate: usize,
    shortlist_step: Step,
    shortlist_vocab: Option<DraftShortlist>,
    pairs_per_row: usize,
    pairs: usize,
    winners: usize,
    kv_specs: Vec<(usize, usize)>,
    propose_cmds: Option<[RecordedCmd; 2]>,
    mapping: Arc<memmap2::Mmap>,
    prev: usize,
    next: usize,
    width: usize,
    rounds: usize,
    accepted: usize,
    proposed: usize,
}

fn execute(gpu: &Gpu, steps: &[Step], n: u32) -> Result<()> {
    let items: Vec<_> = steps.iter().map(|s| s.item(n)).collect();
    gpu.run_items(&items, 1)?;
    Ok(())
}

fn bf16_row_l2_sq(bytes: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for b in bytes.chunks_exact(2) {
        let v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        sum = v.mul_add(v, sum);
    }
    sum
}

/// Rank all `202,048` vocabulary tokens by trained Markov selector L2 energy (`||pred||^2 + ||succ||^2`),
/// pinning trailing control/recipient tokens `[201800..202048)` and lowest-rank `4,096` byte/ASCII merges.
fn build_markov_shortlist(
    gpu: &Gpu,
    buffers: &mut Vec<Buf>,
    tgt_g: &Gguf,
    head_offset: usize,
    head_ty: u32,
    dft_map: &[u8],
    prev_off: usize,
    next_off: usize,
    short_cap: usize,
) -> Result<Option<DraftShortlist>> {
    let fmt = gguf::GgufType::from_u32(head_ty).context("unknown Glimmer head type")?;
    let row_bytes = (H as usize / fmt.block_elems() as usize) * fmt.block_bytes() as usize;
    let total_bytes = (short_cap * row_bytes) as u64;

    let short_buf = match gpu.alloc(total_bytes) {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };
    if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
        drop(short_buf);
        let _ = gpu.nonresident_import_bytes();
        return Ok(None);
    }

    let v = V as usize;
    let sel_row_b = RANK * 2;
    let mut scores = vec![0.0f32; v];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let chunk_v = v.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (ti, dst) in scores.chunks_mut(chunk_v).enumerate() {
            let id0 = ti * chunk_v;
            s.spawn(move || {
                for (local, sc_out) in dst.iter_mut().enumerate() {
                    let id = id0 + local;
                    if id < 4096 || id >= 201_800 {
                        *sc_out = f32::INFINITY;
                    } else {
                        let po = prev_off + id * sel_row_b;
                        let no = next_off + id * sel_row_b;
                        *sc_out = bf16_row_l2_sq(&dft_map[po..po + sel_row_b])
                            + bf16_row_l2_sq(&dft_map[no..no + sel_row_b]);
                    }
                }
            });
        }
    });

    let mut ranked: Vec<u32> = (0..V).collect();
    ranked.select_nth_unstable_by(short_cap - 1, |&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then_with(|| a.cmp(&b))
    });
    let mut s2t: Vec<u32> = ranked[..short_cap].to_vec();
    // Keep the top `static_len` sorted by score so the trailing `dyn_cap = 512` slots hold the lowest-ranked initial rows!
    s2t.sort_unstable_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then_with(|| a.cmp(&b))
    });

    let dyn_cap = 512usize.min(short_cap / 16);
    let static_len = short_cap - dyn_cap;
    let init_dyn_ids = s2t[static_len..].to_vec();
    let mut t2s = vec![u32::MAX; v];
    for (slot, &tid) in s2t.iter().enumerate() {
        t2s[tid as usize] = slot as u32;
    }

    let (tgt_map, _) = tgt_g.primary_mapping();
    let mut packed = vec![0u8; short_cap * row_bytes];
    std::thread::scope(|s| {
        let rows_per_t = short_cap.div_ceil(n_threads);
        let s2t_ref = s2t.as_slice();
        let tgt_ref: &[u8] = &tgt_map;
        for (ti, dst_chunk) in packed.chunks_mut(rows_per_t * row_bytes).enumerate() {
            let slot0 = ti * rows_per_t;
            let cnt = dst_chunk.len() / row_bytes;
            s.spawn(move || {
                for r in 0..cnt {
                    let tid = s2t_ref[slot0 + r] as usize;
                    let src_off = head_offset + tid * row_bytes;
                    dst_chunk[r * row_bytes..(r + 1) * row_bytes]
                        .copy_from_slice(&tgt_ref[src_off..src_off + row_bytes]);
                }
            });
        }
    });
    gpu.write_buf(&short_buf, &packed)?;
    buffers.push(short_buf);
    let buf_idx = buffers.len() - 1;

    Ok(Some(DraftShortlist {
        buf_idx,
        row_bytes: row_bytes as u64,
        static_len,
        dyn_cap,
        dyn_cursor: 0,
        s2t,
        t2s,
        init_dyn_ids,
        dirty_slots: vec![false; dyn_cap],
        needs_reset: false,
    }))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VerifyMode {
    None,
    Greedy,
    Sampled,
    SampledDecode,
}

impl VerifyMode {
    pub(super) fn sampled(kv_q8: bool) -> Self {
        if kv_q8 { Self::SampledDecode } else { Self::Sampled }
    }

    pub(super) fn uses_verify_head(self) -> bool {
        matches!(self, Self::Greedy | Self::Sampled)
    }

    pub(super) fn push_target_items<'a>(
        self,
        step: &'a Step,
        n: u32,
        projection: Projection,
        items: &mut Vec<Item<'a>>,
    ) {
        if self != Self::SampledDecode {
            step.push_items(n, Some(projection), false, false, items);
            return;
        }
        // A tiled reduction can change a Q8 rounding decision, then alter
        // every subsequent draw. Keep the causal batch, but compute each
        // target row like plain decode, including the Metal soft-capped head.
        if step.op == 0 && step.tiled.is_none() {
            items.push(Item::Dispatch2(
                &step.pipe,
                bytemuck::cast_slice(&step.params),
                step.params[1].div_ceil(8),
                n,
                step.barrier,
            ));
        } else {
            items.push(step.item_with_projection(n, Projection::Decode));
        }
    }
}

impl Draft {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        p: &mut Plan<'_>,
        tgt_g: &Gguf,
        head_offset: usize,
        ctx: u32,
        chunk: u32,
        width: usize,
        taps: usize,
        norm: usize,
        head: usize,
        head_params: [u32; 8],
    ) -> Result<Self> {
        let g = p.g;
        let m = &g.meta;
        ensure!(
            m.get_str("general.architecture") == Some("dflash")
                && m.get_u32_array("dflash.target_layers").as_deref() == Some(&[2, 14, 26, 38, 50])
                && m.get_u32("tokenizer.ggml.mask_token_id") == Some(MASK)
                && m.get_bool("dflash.attention.causal") == Some(false),
            "expected the Glimmer 1.5 DFlash-2 assistant"
        );
        for (name, expected) in [
            ("block_count", 5),
            ("embedding_length", H),
            ("feed_forward_length", 19968),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 8),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("block_size", 16),
            ("conv_kernel_size", 2),
            ("conv_group_size", 16),
            ("selector_rank", 256),
            ("selector_top_k", 16),
            ("attention.sliding_window", WINDOW),
        ] {
            ensure!(
                m.get_u32(&format!("dflash.{name}")) == Some(expected),
                "incompatible DFlash {name}"
            );
        }
        let (prev, _) = check_tensor(g, "selector_predecessor.weight", &[256, V as u64])?;
        let (next, _) = check_tensor(g, "selector_successor.weight", &[256, V as u64])?;
        let ring = ctx.min(WINDOW + chunk);
        let x = 1;
        let mixed = p.alloc(H * 16)?;
        let dynbuf = p.alloc(1664 * 16)?;
        let proj = p.alloc(H * chunk)?;
        let q = p.alloc(4096 * 16)?;
        let k = p.alloc(1024 * chunk)?;
        let v = p.alloc(1024 * chunk)?;
        let att = p.alloc(4096 * 16)?;
        let a = p.alloc(19968 * 16)?;
        let b = p.alloc(19968 * 16)?;
        let gate = p.alloc(256 * 16)?;
        let rope_inv = p.inv_freq(500000.)?;
        p.linear("fc.weight", taps, proj, H * 5, H, true)?;
        p.norm("enc.output_norm.weight", proj, norm, H, EPS, false)?;
        let mut encode = std::mem::take(&mut p.steps);
        let mut layers = Vec::new();
        let mut kv_specs = Vec::with_capacity(5);
        for i in 0..5 {
            let name = |s: &str| format!("blk.{i}.{s}.weight");
            let cache = p.alloc(ring * 1024)?;
            kv_specs.push((cache, 1024 * 4));
            let (qw, _) = p.weight(&name("attn_q_norm"), &[128])?;
            let (kw, _) = p.weight(&name("attn_k_norm"), &[128])?;
            let params = [
                32,
                8,
                ring,
                WINDOW,
                EPS.to_bits(),
                500000f32.to_bits(),
                1f32.to_bits(),
                0,
            ];
            let mut inject = params;
            inject[0] = 0;
            // The same K/V matrices project both committed features and noise.
            let (wk, t) = p.weight(&name("attn_k"), &[H as u64, 1024])?;
            let (wv, _) = p.weight(&name("attn_v"), &[H as u64, 1024])?;
            let kv = |p: &mut Plan<'_>, input, params| -> Result<()> {
                p.add(0, &[wk, input, k], [H, 1024, 0, t, 0, 0, 0, 0], true)?;
                p.add(0, &[wv, input, v], [H, 1024, 0, t, 0, 0, 0, 0], false)?;
                p.add(9, &[q, k, v, qw, kw, cache, rope_inv], params, true)
            };
            kv(p, norm, inject)?;
            encode.append(&mut p.steps);
            for side in ["attn", "ffn"] {
                p.norm(&name(&format!("{side}_norm")), x, norm, H, EPS, false)?;
                p.linear(
                    &name(&format!("{side}_conv_proj")),
                    norm,
                    dynbuf,
                    H,
                    1664,
                    true,
                )?;
                let (base, _) =
                    p.weight(&format!("blk.{i}.{side}_conv_base"), &[H as u64, 2, 2])?;
                p.add(
                    8,
                    &[norm, dynbuf, base, mixed],
                    [H, 0, 0, 0, 0, 0, 0, 0],
                    true,
                )?;
                if side == "attn" {
                    p.linear(&name("attn_q"), mixed, q, H, 4096, true)?;
                    kv(p, mixed, params)?;
                    p.add(3, &[q, cache, q, att], params, true)?;
                    p.linear(&name("attn_output"), att, proj, 4096, H, true)?;
                } else {
                    p.linear(&name("ffn_gate"), mixed, a, H, 19968, true)?;
                    p.linear(&name("ffn_up"), mixed, b, H, 19968, false)?;
                    p.add(4, &[a, b], [19968, 0, 0, 0, 0, 0, 0, 0], true)?;
                    p.linear(&name("ffn_down"), a, proj, 19968, H, true)?;
                }
                p.add(8, &[proj, dynbuf, base, x], [H, 1, 0, 0, 0, 0, 0, 0], true)?;
            }
            layers.push(std::mem::take(&mut p.steps));
        }
        p.norm("output_norm.weight", x, norm, H, EPS, false)?;
        p.linear("selector_hidden.weight", norm, gate, H, 256, true)?;
        let logits = 2;
        let output = std::mem::take(&mut p.steps);

        // Build ranked Markov-selector L2-norm shortlist on `< 64 GiB` UMA hosts (`LUNATIC_DFLASH_VOCAB=0` forces full 202,048).
        let default_short = if p.gpu.device_local_heap_bytes() >= (48u64 << 30) {
            0usize
        } else if p.gpu.device_local_heap_bytes() >= (22u64 << 30) {
            98_304usize
        } else {
            65_536usize
        };
        let req_short: usize = std::env::var("LUNATIC_DFLASH_VOCAB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_short);
        let short_cap = (req_short & !63usize).min(V as usize);
        let shortlist_vocab = if short_cap >= 4096 && short_cap + 1024 < V as usize {
            build_markov_shortlist(
                p.gpu,
                &mut p.buffers,
                tgt_g,
                head_offset,
                head_params[3],
                &g.primary_mapping().0,
                prev,
                next,
                short_cap,
            )?
        } else {
            None
        };

        let (prop_head_buf, prop_vocab) = match &shortlist_vocab {
            Some(sl) => (sl.buf_idx, sl.s2t.len() as u32),
            None => (head, V),
        };
        let pairs_per_row = prop_vocab.div_ceil(512) as usize * 16;

        // Multi-row tiled projection with ring=1 skips anchor row 0 and scores mask rows 1..n.
        p.add(
            0,
            &[prop_head_buf, norm, logits],
            [H, prop_vocab, 1, head_params[3], 0, 0, 0, 0],
            true,
        )?;
        let propose_head = p.steps.pop().unwrap();
        p.add(
            0,
            &[head, norm, logits],
            [H, V, 0, head_params[3], 0, 0, 0, 0],
            true,
        )?;
        let winners = p.alloc(CHUNK)?;
        p.add(
            11,
            &[logits, winners],
            [V, 0, 0, 0, 0, 0, head_params[6], head_params[7]],
            true,
        )?;
        let verify = std::mem::take(&mut p.steps);
        // At most 15 mask rows, each with 16 (score, id) pairs per partition.
        let pairs = p.alloc(15 * pairs_per_row as u32 * 2)?;
        p.add(13, &[logits, pairs], [prop_vocab, 0, 1, 0, 0, 0, 0, 0], true)?;
        let shortlist_step = p.steps.pop().unwrap();
        Ok(Self {
            encode,
            layers,
            output,
            propose_head,
            verify,
            gate,
            shortlist_step,
            shortlist_vocab,
            pairs_per_row,
            pairs,
            winners,
            kv_specs,
            propose_cmds: None,
            mapping: g.primary_mapping().0,
            prev,
            next,
            width,
            rounds: 0,
            accepted: 0,
            proposed: 0,
        })
    }

    pub(super) fn kv_specs(&self) -> &[(usize, usize)] {
        &self.kv_specs
    }

    pub(super) fn mark_reset_shortlist(&mut self) {
        if let Some(ref mut sl) = self.shortlist_vocab {
            sl.needs_reset = true;
        }
    }

    fn flush_shortlist_reset(&mut self, gpu: &Gpu, buffers: &[Buf], head_buf: usize) -> Result<()> {
        let Some(ref mut sl) = self.shortlist_vocab else {
            return Ok(());
        };
        if !sl.needs_reset {
            return Ok(());
        }
        sl.needs_reset = false;
        sl.dyn_cursor = 0;
        let mut copies = Vec::new();
        for rel in 0..sl.dyn_cap {
            if !sl.dirty_slots[rel] {
                continue;
            }
            sl.dirty_slots[rel] = false;
            let slot = sl.static_len + rel;
            let cur_tok = sl.s2t[slot];
            let init_tok = sl.init_dyn_ids[rel];
            if cur_tok != init_tok {
                sl.t2s[cur_tok as usize] = u32::MAX;
                sl.s2t[slot] = init_tok;
                sl.t2s[init_tok as usize] = slot as u32;
                copies.push(Item::Copy(
                    &buffers[head_buf],
                    (init_tok as u64) * sl.row_bytes,
                    &buffers[sl.buf_idx],
                    (slot as u64) * sl.row_bytes,
                    sl.row_bytes,
                ));
            }
        }
        if !copies.is_empty() {
            gpu.run_items(&copies, 1)?;
        }
        Ok(())
    }

    pub(super) fn observe_tokens(
        &mut self,
        gpu: &Gpu,
        buffers: &[Buf],
        head_buf: usize,
        tokens: &[u32],
    ) -> Result<()> {
        self.flush_shortlist_reset(gpu, buffers, head_buf)?;
        let Some(ref mut sl) = self.shortlist_vocab else {
            return Ok(());
        };
        if sl.dyn_cap == 0 {
            return Ok(());
        }
        let mut copies = Vec::new();
        for &tok in tokens {
            let t = tok as usize;
            if t < sl.t2s.len() && sl.t2s[t] == u32::MAX {
                let rel = sl.dyn_cursor;
                sl.dyn_cursor = (sl.dyn_cursor + 1) % sl.dyn_cap;
                let slot = sl.static_len + rel;
                let old = sl.s2t[slot] as usize;
                if old < sl.t2s.len() {
                    sl.t2s[old] = u32::MAX;
                }
                sl.s2t[slot] = tok;
                sl.t2s[t] = slot as u32;
                sl.dirty_slots[rel] = true;
                copies.push(Item::Copy(
                    &buffers[head_buf],
                    (tok as u64) * sl.row_bytes,
                    &buffers[sl.buf_idx],
                    (slot as u64) * sl.row_bytes,
                    sl.row_bytes,
                ));
            }
        }
        if !copies.is_empty() {
            gpu.run_items(&copies, 1)?;
        }
        Ok(())
    }

    pub(super) fn encode_iter(&self) -> impl Iterator<Item = &Step> {
        self.encode.iter()
    }

    pub(super) fn record_propose(&mut self, gpu: &Gpu) -> Result<()> {
        let rec = |n: u32| -> Result<RecordedCmd> {
            let items: Vec<_> = self
                .layers
                .iter()
                .flatten()
                .chain(&self.output)
                .chain(std::iter::once(&self.propose_head))
                .chain(std::iter::once(&self.shortlist_step))
                .map(|s| s.item(n))
                .collect();
            gpu.record_items(&items)
        };
        self.propose_cmds = Some([rec(8)?, rec(16)?]);
        Ok(())
    }

    pub(super) fn tail(&self, mode: VerifyMode) -> impl Iterator<Item = &Step> {
        // Greedy needs both [verify_head, op 11 argmax]; Sampled reads raw logits directly and skips op 11.
        let count = match mode {
            VerifyMode::None | VerifyMode::SampledDecode => 0,
            VerifyMode::Sampled => 1,
            VerifyMode::Greedy => self.verify.len(),
        };
        self.verify[..count].iter().chain(&self.encode)
    }

    pub(super) fn inject_streaming(&self, gpu: &Gpu, n: u32, mode: VerifyMode) -> Result<()> {
        match mode {
            VerifyMode::None | VerifyMode::SampledDecode => {}
            VerifyMode::Sampled => execute(gpu, &self.verify[..1], n)?,
            VerifyMode::Greedy => execute(gpu, &self.verify, n)?,
        }
        execute(gpu, &self.encode, n)
    }

    #[inline]
    fn decode_sel_row(&self, base: usize, id: u32, dst: &mut [f32; RANK]) {
        let off = base + id as usize * RANK * 2;
        let src = &self.mapping[off..off + RANK * 2];
        for (o, b) in dst.iter_mut().zip(src.chunks_exact(2)) {
            *o = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
        }
    }

    #[inline]
    fn map_shortlist_id(&self, raw_id: u32) -> u32 {
        match &self.shortlist_vocab {
            Some(sl) => sl.s2t.get(raw_id as usize).copied().unwrap_or(0),
            None => raw_id,
        }
    }

    /// Exact multi-step `16x16` Viterbi DP over the rank-256 bilinear Markov transition lattice,
    /// returning the globally optimal `n - 1` proposal chain + optional per-step conditional softmax probabilities.
    fn viterbi_select(
        &self,
        anchor: u32,
        n: usize,
        gates: &[f32],
        pairs: &[[f32; 2]],
        mut out_probs: Option<&mut Vec<f32>>,
    ) -> Vec<u32> {
        let eff_steps = (n - 1).min(MAX_STEPS);
        let mut out_block = Vec::with_capacity(1 + eff_steps);
        out_block.push(anchor);
        if let Some(ref mut op) = out_probs {
            op.clear();
        }
        if eff_steps == 0 {
            return out_block;
        }

        let mut cand_ids = [[0u32; TOP_K]; MAX_STEPS];
        let mut cand_vals = [[f32::NEG_INFINITY; TOP_K]; MAX_STEPS];
        for (step, row) in pairs.chunks_exact(self.pairs_per_row).take(eff_steps).enumerate() {
            let top = top16(row);
            for (k, &idx) in top.iter().enumerate() {
                let [val, raw_tok] = row[idx];
                cand_vals[step][k] = val;
                cand_ids[step][k] = self.map_shortlist_id(raw_tok as u32);
            }
        }

        let mut dp = [[f32::NEG_INFINITY; TOP_K]; MAX_STEPS];
        let mut back = [[0u8; TOP_K]; MAX_STEPS];
        let mut pred_vec = [0.0f32; RANK];
        let mut succ_vec = [0.0f32; RANK];
        let mut q_mat = [[0.0f32; RANK]; TOP_K];

        // Step 0: transition from committed `anchor` -> `cand[0, k]`
        self.decode_sel_row(self.prev, anchor, &mut pred_vec);
        let g0 = &gates[RANK..2 * RANK];
        for r in 0..RANK {
            q_mat[0][r] = pred_vec[r] * g0[r];
        }
        for k in 0..TOP_K {
            self.decode_sel_row(self.next, cand_ids[0][k], &mut succ_vec);
            let mut dot = 0.0f32;
            for r in 0..RANK {
                dot = q_mat[0][r].mul_add(succ_vec[r], dot);
            }
            dp[0][k] = cand_vals[0][k] + dot;
        }

        // Steps 1..eff_steps: exact `16 x 16` Viterbi DP!
        for step in 1..eff_steps {
            let g_row = &gates[(1 + step) * RANK..(2 + step) * RANK];
            for p in 0..TOP_K {
                self.decode_sel_row(self.prev, cand_ids[step - 1][p], &mut pred_vec);
                for r in 0..RANK {
                    q_mat[p][r] = pred_vec[r] * g_row[r];
                }
            }
            for k in 0..TOP_K {
                self.decode_sel_row(self.next, cand_ids[step][k], &mut succ_vec);
                let unary = cand_vals[step][k];
                let mut best_tot = f32::NEG_INFINITY;
                let mut best_p = 0u8;
                for p in 0..TOP_K {
                    let mut dot = 0.0f32;
                    for r in 0..RANK {
                        dot = q_mat[p][r].mul_add(succ_vec[r], dot);
                    }
                    let tot = dp[step - 1][p] + unary + dot;
                    if tot > best_tot {
                        best_tot = tot;
                        best_p = p as u8;
                    }
                }
                dp[step][k] = best_tot;
                back[step][k] = best_p;
            }
        }

        let mut chosen = [0usize; MAX_STEPS];
        let last_s = eff_steps - 1;
        let mut best_final = f32::NEG_INFINITY;
        for k in 0..TOP_K {
            if dp[last_s][k] > best_final {
                best_final = dp[last_s][k];
                chosen[last_s] = k;
            }
        }
        for step in (1..eff_steps).rev() {
            chosen[step - 1] = back[step][chosen[step]] as usize;
        }

        let mut prev_tok = anchor;
        for step in 0..eff_steps {
            let win_k = chosen[step];
            let win_tok = cand_ids[step][win_k];
            out_block.push(win_tok);

            if let Some(ref mut op) = out_probs {
                self.decode_sel_row(self.prev, prev_tok, &mut pred_vec);
                let g_row = &gates[(1 + step) * RANK..(2 + step) * RANK];
                for r in 0..RANK {
                    q_mat[0][r] = pred_vec[r] * g_row[r];
                }
                let mut step_scores = [0.0f32; TOP_K];
                let mut s_best = f32::NEG_INFINITY;
                for k in 0..TOP_K {
                    self.decode_sel_row(self.next, cand_ids[step][k], &mut succ_vec);
                    let mut dot = 0.0f32;
                    for r in 0..RANK {
                        dot = q_mat[0][r].mul_add(succ_vec[r], dot);
                    }
                    let sc = cand_vals[step][k] + dot;
                    step_scores[k] = sc;
                    if sc > s_best {
                        s_best = sc;
                    }
                }
                let p_win = if s_best.is_finite() {
                    let mut sum_exp = 0.0f32;
                    for &sc in &step_scores {
                        sum_exp += ((sc - s_best) * 1.25).max(-40.0).exp();
                    }
                    let num = ((step_scores[win_k] - s_best) * 1.25).max(-40.0).exp();
                    if sum_exp > 0.0 { (num / sum_exp).clamp(0.0, 1.0) } else { 0.0 }
                } else {
                    0.0
                };
                op.push(p_win);
            }
            prev_tok = win_tok;
        }

        out_block
    }
}

// Merge the sorted partition winners, keeping earlier IDs on ties.
fn top16(pairs: &[[f32; 2]]) -> [usize; 16] {
    let mut ids = [0; 16];
    let mut values = [f32::NEG_INFINITY; 16];
    for (id, &[score, _]) in pairs.iter().enumerate() {
        if !score.is_finite() || score <= values[15] {
            continue;
        }
        let mut j = 15;
        while j > 0 && score > values[j - 1] {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
            j -= 1;
        }
        values[j] = score;
        ids[j] = id;
    }
    ids
}

#[test]
fn shortlist_matches_stable_sort() -> Result<()> {
    let Some(gpu) = super::tests::hardware_gpu(Gpu::new())? else {
        return Ok(());
    };
    let v = V as usize;
    let mut scores = vec![0f32; v * 4];
    for (i, x) in scores[v..2 * v].iter_mut().enumerate() {
        *x = ((i * 73) % 997) as f32;
    }
    scores[2 * v - 1] = 999.; // last, partial partition
    scores[2 * v + 123] = f32::INFINITY;
    scores[2 * v + 124] = f32::NAN;
    scores[3 * v..].fill(-1.);
    for i in 0..16 {
        scores[3 * v + i * 32] = 1.; // all winners in one lane
    }
    let logits = super::tests::upload(&gpu, &scores)?;
    let frame = super::tests::upload(&gpu, &[0u32, 4, 0, 0])?;
    let mut pairs = vec![[0f32; 2]; 3 * PAIRS_PER_ROW_FULL];
    let out = gpu.alloc((pairs.len() * 8) as u64)?;
    let step = Step {
        pipe: pipeline(&gpu, 13, 0, &[&logits, &out, &frame])?,
        tiled: None,
        attn_fast: None,
        params: [V, 0, 0, 0, 0, 0, 0, 0],
        op: 13,
        barrier: true,
    };
    gpu.run_items(&[step.item(4)], 1)?;
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut pairs))?;
    for (row, shortlist) in scores[v..]
        .chunks_exact(v)
        .zip(pairs.chunks_exact(PAIRS_PER_ROW_FULL))
    {
        let mut ids: Vec<_> = (0..v).filter(|&i| row[i].is_finite()).collect();
        ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        let expected: Vec<_> = ids[..16].iter().map(|&i| [row[i], i as f32]).collect();
        assert_eq!(top16(shortlist).map(|i| shortlist[i]).as_slice(), expected);
    }
    Ok(())
}

pub(super) fn verify_prefix_sampled_pub(
    block: &[u32],
    logits_buf: &mut [f32],
    vocab: usize,
    scale: f32,
    cap: f32,
    cfg: &SampleCfg,
    rng: &mut Rng,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(usize, usize, u32, bool)> {
    verify_prefix_sampled(block, logits_buf, vocab, scale, cap, cfg, rng, sink)
}

pub(super) fn verify_prefix_pub(
    block: &[u32],
    target: impl FnMut(usize) -> Result<u32>,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(usize, usize, u32, bool)> {
    verify_prefix(block, target, sink)
}

fn verify_prefix_sampled(
    block: &[u32],
    logits_buf: &mut [f32],
    vocab: usize,
    scale: f32,
    cap: f32,
    cfg: &SampleCfg,
    rng: &mut Rng,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(usize, usize, u32, bool)> {
    anyhow::ensure!(!block.is_empty(), "empty verification block");
    for i in 0..block.len() {
        let row = &mut logits_buf[i * vocab..(i + 1) * vocab];
        if scale != 1.0 || cap > 0.0 {
            for x in row.iter_mut() {
                let mut v = *x * scale;
                if cap > 0.0 {
                    v = cap * (v / cap).clamp(-10.0, 10.0).tanh();
                }
                *x = v;
            }
        }
        // Consume exactly one target draw per emitted token, including rejections.
        let token = sample::sample(row, cfg, rng);
        let matched = block.get(i + 1) == Some(&token);
        let stop = !sink(token);
        if !matched || stop {
            return Ok((i + 1, i + usize::from(matched), token, stop));
        }
    }
    unreachable!()
}

#[test]
fn dflash_sampled_rejection_matches_target_distribution() -> Result<()> {
    let vocab = 12usize;
    let base_logits = [3.1f32, 2.7, 2.2, 1.5, 0.9, 0.1, -0.4, -1.2, -2.0, -3.5, 1.9, 0.5];
    let cfgs = [
        SampleCfg { temp: 0.3, top_k: 40, top_p: 0.95, min_p: 0.0 },
        SampleCfg { temp: 0.8, top_k: 6, top_p: 0.90, min_p: 0.05 },
        SampleCfg { temp: 1.2, top_k: 0, top_p: 1.0, min_p: 0.0 },
    ];
    let trials = 50_000usize;
    for (ci, cfg) in cfgs.iter().enumerate() {
        let mut scaled = base_logits;
        let (scale, cap) = (0.7f32, 20.0f32);
        for x in &mut scaled {
            let v = *x * scale;
            *x = cap * (v / cap).clamp(-10.0, 10.0).tanh();
        }
        let mut exact_counts = [0usize; 12];
        let mut rng_ref = Rng::new(100 + ci as u64);
        for _ in 0..trials {
            exact_counts[sample::sample(&scaled, cfg, &mut rng_ref) as usize] += 1;
        }
        // Single-draw coupling must match exact sample() token-for-token and RNG-for-RNG at any draft_tok.
        let mut rng_plain = Rng::new(4242 + ci as u64);
        let mut rng_spec_seq = Rng::new(4242 + ci as u64);
        for draft_tok in [0u32, 2u32, 9u32] {
            let mut seq_buf = Vec::from(base_logits.as_slice());
            seq_buf.extend_from_slice(&base_logits);
            let mut got = Vec::new();
            let _ = verify_prefix_sampled(
                &[1, draft_tok],
                &mut seq_buf,
                vocab,
                scale,
                cap,
                cfg,
                &mut rng_spec_seq,
                &mut |id| {
                    got.push(id);
                    false
                },
            )?;
            let plain_tok = sample::sample(&scaled, cfg, &mut rng_plain);
            assert_eq!(got[0], plain_tok, "T={} draft={draft_tok} broke exact seed parity", cfg.temp);
            assert_eq!(rng_spec_seq.next_f64().to_bits(), rng_plain.next_f64().to_bits());
            let mut spec_counts = [0usize; 12];
            let mut rng_spec = Rng::new(900 + ci as u64 * 10 + draft_tok as u64);
            let mut buf = Vec::with_capacity(2 * vocab);
            for _ in 0..trials {
                buf.clear();
                buf.extend_from_slice(&base_logits);
                buf.extend_from_slice(&base_logits);
                let mut emitted = Vec::new();
                verify_prefix_sampled(
                    &[1, draft_tok],
                    &mut buf,
                    vocab,
                    scale,
                    cap,
                    cfg,
                    &mut rng_spec,
                    &mut |id| {
                        emitted.push(id);
                        false
                    },
                )?;
                spec_counts[emitted[0] as usize] += 1;
            }
            for id in 0..vocab {
                let p_ref = exact_counts[id] as f64 / trials as f64;
                let p_got = spec_counts[id] as f64 / trials as f64;
                assert!(
                    (p_ref - p_got).abs() < 0.012,
                    "cfg[{ci}] draft={draft_tok} tok={id}: ref={p_ref:.4} vs spec={p_got:.4}"
                );
            }
        }
        let mut rng_a = Rng::new(777);
        let mut rng_b = Rng::new(777);
        let top1_id = scaled
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        let mut two_rows = Vec::from(base_logits.as_slice());
        two_rows.extend_from_slice(&base_logits);
        let mut top1_out = Vec::new();
        let greedy_like = SampleCfg { temp: 1e-4, top_k: 1, top_p: 1.0, min_p: 0.0 };
        let top1_res = verify_prefix_sampled(
            &[0, top1_id],
            &mut two_rows,
            vocab,
            scale,
            cap,
            &greedy_like,
            &mut rng_a,
            &mut |id| {
                top1_out.push(id);
                true
            },
        )?;
        assert_eq!(top1_res, (2, 1, top1_id, false));
        assert_eq!(top1_out, vec![top1_id, top1_id]);
        let _ = rng_b.next_f64();
        let _ = rng_b.next_f64();
        assert_eq!(rng_a.next_f64().to_bits(), rng_b.next_f64().to_bits());
    }
    Ok(())
}

// The target's row i predicts the token *after* block[i]. A mismatch emits
// the target correction; a completely accepted block emits one bonus token.
fn verify_prefix(
    block: &[u32],
    mut target: impl FnMut(usize) -> Result<u32>,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(usize, usize, u32, bool)> {
    for i in 0..block.len() {
        let token = target(i)?;
        let matched = block.get(i + 1) == Some(&token);
        let stop = !sink(token);
        if !matched || stop {
            return Ok((i + 1, i + usize::from(matched), token, stop));
        }
    }
    anyhow::bail!("empty verification block")
}

#[test]
fn verifies_only_the_matching_prefix() -> Result<()> {
    for (target, limit, expected, accepted) in [
        (vec![9], 3, vec![9], 0),
        (vec![2, 9], 3, vec![2, 9], 1),
        (vec![2, 3, 4], 3, vec![2, 3, 4], 2),
        (vec![2], 1, vec![2], 1),
    ] {
        let mut seen = Vec::new();
        let result = verify_prefix(&[1, 2, 3], |i| Ok(target[i]), &mut |id| {
            seen.push(id);
            seen.len() < limit
        })?;
        assert_eq!(
            result,
            (
                expected.len(),
                accepted,
                *expected.last().unwrap(),
                limit == expected.len()
            )
        );
        assert_eq!(seen, expected);
    }
    Ok(())
}

fn repetitive(output: &[u32]) -> bool {
    (2..=12.min(output.len() / 3)).any(|period| {
        let rows = &output[output.len() - 3 * period..];
        (0..period)
            .filter(|&i| rows[i] != rows[i + period] || rows[i] != rows[i + 2 * period])
            .take(2)
            .count()
            <= 1
    })
}

#[test]
fn draft_trigger_requires_repeated_structure() {
    assert!(!repetitive(&[]));
    assert!(!repetitive(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
    assert!(!repetitive(&[1, 2, 3, 4, 2, 3]));
    assert!(repetitive(&[99, 1, 2, 3, 4, 2, 3, 5, 2, 3]));
    assert!(repetitive(&[1, 9, 2, 9, 3, 9]));
}

// Break-even check: an N=8 verify (~2.38x plain) needs >= 2.0 accepted/round;
// an N=16 verify (~4.06x plain) needs >= 3.5 accepted/round.
fn low_acceptance(previous: Option<(usize, usize)>, accepted: usize, proposed: usize) -> bool {
    previous.is_some_and(|(hits, total)| 4 * (hits + accepted) < total + proposed)
}

#[test]
fn fallback_requires_two_low_yield_rounds() {
    assert!(!low_acceptance(None, 0, 7));
    assert!(!low_acceptance(Some((7, 7)), 0, 7));
    assert!(!low_acceptance(Some((2, 6)), 2, 6));
    assert!(low_acceptance(Some((0, 7)), 2, 7));
    assert!(low_acceptance(Some((0, 5)), 1, 4));
}

// Time the whole draft + target pass, not just the fraction accepted. A
// 2/7 round can win on one GPU and lose on another. Exclude sink/HTTP time.
#[derive(Default)]
struct DraftPacer {
    plain: Option<Duration>,
    samples: usize,
    previous: Option<(Duration, usize)>,
    pause: usize,
    misses: u32,
}

impl DraftPacer {
    fn ready(&self, left: usize) -> bool {
        self.samples >= 3 && self.pause == 0 && (left >= 16 || self.previous.is_some())
    }

    /// Repeated output verifies cheaply, so it may skip the pacing wait — but
    /// only once a greedy baseline exists. Before the first plain step (or
    /// after a budget miss clears it) the wait is what times those steps, and
    /// `observe_round` has no budget to compare against without it.
    fn wait(&self, is_rep: bool, left: usize) -> bool {
        !(is_rep && self.plain.is_some()) && !self.ready(left)
    }

    fn observe_plain(&mut self, elapsed: Duration) {
        self.samples += 1;
        self.pause = self.pause.saturating_sub(1);
        // Use the fastest recent greedy step so page faults do not bias the probe.
        self.plain = Some(self.plain.map_or(elapsed, |best| best.min(elapsed)));
    }

    fn observe_round(&mut self, elapsed: Duration, emitted: usize) -> usize {
        let Some((last, count)) = self.previous.replace((elapsed, emitted)) else {
            return 7;
        };
        // A forced repetitive round can run without a baseline; keep the width
        // rather than comparing against a plain step that was never timed.
        let Some(plain) = self.plain else {
            return 7;
        };
        let budget = plain * (count + emitted) as u32;
        if elapsed + last >= budget {
            self.pause = 48 << self.misses.min(2);
            self.misses += 1;
            self.previous = None;
            self.plain = None;
            self.samples = 0;
            7
        } else {
            self.misses = 0;
            if emitted >= 6 && count >= 6 { 15 } else { 7 }
        }
    }
}

#[test]
fn pacing_uses_cost_per_emitted_token_and_retries() {
    let mut p = DraftPacer::default();
    let ms = Duration::from_millis;
    for t in [120, 30, 32] {
        assert!(!p.ready(100));
        p.observe_plain(ms(t));
    }
    assert!(!p.ready(15));
    assert!(p.ready(16));
    assert_eq!(p.observe_round(ms(60), 3), 7);
    assert_eq!(p.observe_round(ms(70), 3), 7);
    assert!(p.ready(100));
    assert_eq!(p.observe_round(ms(150), 3), 7);
    for _ in 0..48 {
        assert!(!p.ready(100));
        p.observe_plain(ms(30));
    }
    assert!(p.ready(100));
    assert_eq!(p.observe_round(ms(60), 8), 7);
    assert_eq!(p.observe_round(ms(80), 8), 15);
    assert_eq!(p.observe_round(ms(100), 2), 7);
}

#[test]
fn paced_rounds_defer_without_greedy_baseline() {
    let ms = Duration::from_millis;
    // Two rounds with no plain step at all (issue #167: periodic bench output)
    // must not panic: there is no budget to compare against yet.
    let mut q = DraftPacer::default();
    assert_eq!(q.observe_round(ms(60), 3), 7);
    assert_eq!(q.observe_round(ms(70), 3), 7);
    // A budget miss clears the baseline; the following rounds must also defer.
    let mut p = DraftPacer::default();
    for t in [120, 30, 32] {
        p.observe_plain(ms(t));
    }
    assert_eq!(p.observe_round(ms(60), 3), 7);
    assert_eq!(p.observe_round(ms(500), 3), 7);
    assert_eq!(p.observe_round(ms(60), 3), 7);
    assert_eq!(p.observe_round(ms(70), 3), 7);
}

#[test]
fn repetitive_output_only_skips_wait_when_calibrated() {
    let ms = Duration::from_millis;
    let mut p = DraftPacer::default();
    assert!(p.wait(true, 100));
    assert!(p.wait(false, 100));
    for _ in 0..3 {
        p.observe_plain(ms(30));
    }
    assert!(!p.wait(false, 100));
    assert!(!p.wait(true, 100));
    // Budget miss drops calibration: repeated output must time plain steps again.
    assert_eq!(p.observe_round(ms(60), 3), 7);
    assert_eq!(p.observe_round(ms(500), 3), 7);
    assert!(p.wait(true, 100));
}

impl Glimmer {
    pub fn open(g: &Gguf, ctx: u32, path: Option<&Path>, n: usize) -> Result<(Gpu, Self)> {
        Self::open_opts(g, ctx, path, n, false)
    }

    pub fn open_opts(
        g: &Gguf,
        ctx: u32,
        path: Option<&Path>,
        n: usize,
        auto_discovered: bool,
    ) -> Result<(Gpu, Self)> {
        let Some(path) = path.filter(|_| n != 0) else {
            ensure!(
                n == 0 || n == usize::MAX,
                "Glimmer --n-draft requires --draft <assistant.gguf>"
            );
            let gpu = device(g, ctx)?;
            let model = Self::new(g, &gpu, ctx)?;
            return Ok((gpu, model));
        };
        let auto = n == usize::MAX;
        ensure!(
            auto || (1..=15).contains(&n),
            "Glimmer --n-draft must be 1..15"
        );
        let dg = Gguf::open(path)?;
        let bytes = dg.primary_mapping().0.len() as u64;
        let scratch_mib = if auto { 136 } else { 96 };
        let gpu = device_for(g, ctx, bytes + (scratch_mib << 20))?;
        if g.primary_mapping().0.len() as u64 + bytes > gpu.device_local_heap_bytes() {
            if auto_discovered {
                anyhow::bail!(
                    "Glimmer + auto-discovered DFlash-2 exceed Metal working set ({:.2} GiB)",
                    gpu.device_local_heap_bytes() as f64 / (1u64 << 30) as f64
                );
            }
            eprintln!(
                "warning: Glimmer + DFlash exceed Metal working set; paging may make --no-draft faster"
            );
        }
        let model = Self::build(g, &gpu, ctx, Some((&dg, n)))?;
        let width = if auto {
            "adaptive 7/15".to_owned()
        } else {
            n.to_string()
        };
        let sl_note = match model.draft.as_ref().and_then(|d| d.shortlist_vocab.as_ref()) {
            Some(sl) => format!("shortlist={}", sl.s2t.len()),
            None => format!("vocab={V}"),
        };
        eprintln!(
            "Glimmer DFlash-2: {width} proposals ({sl_note}, Viterbi DP), {} MiB assistant, greedy & sampled",
            bytes >> 20
        );
        Ok((gpu, model))
    }

    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    pub fn draft_stats(&self) -> Option<(usize, usize, usize)> {
        self.draft
            .as_ref()
            .map(|d| (d.rounds, d.accepted, d.proposed))
    }

    pub(super) fn observe_draft_tokens(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<()> {
        if let Some(ref mut d) = self.draft {
            d.observe_tokens(gpu, &self.buffers, self.head_buf, ids)?;
        }
        Ok(())
    }

    fn propose_viterbi(
        &mut self,
        gpu: &Gpu,
        anchor: u32,
        n: usize,
        out_probs: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>> {
        if let Some(ref mut d) = self.draft {
            d.flush_shortlist_reset(gpu, &self.buffers, self.head_buf)?;
        }
        let d = self.draft.as_ref().unwrap();
        let mut block = vec![MASK; n];
        block[0] = anchor;
        let mut inputs = vec![0.; self.hidden * n];
        let bytes = self.hidden / self.emb_type.block_elems() as usize
            * self.emb_type.block_bytes() as usize;
        for (&id, row) in block
            .iter()
            .take(2)
            .zip(inputs.chunks_exact_mut(self.hidden))
        {
            let start = self.emb + id as usize * bytes;
            quant::dequant_row(self.emb_type, &self.mapping[start..start + bytes], row);
        }
        for i in 2..n {
            inputs.copy_within(self.hidden..2 * self.hidden, i * self.hidden);
        }
        gpu.write_buf(
            &self.buffers[0],
            bytemuck::cast_slice(&[self.history.len() as u32, n as u32, 0, 0]),
        )?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
        let resident = self.decode.len() == 1;
        if let (true, true) = (resident, n == 8 || n == 16) {
            if let Some(cmds) = d.propose_cmds.as_ref() {
                gpu.submit_recorded(&cmds[usize::from(n == 16)])?;
            } else {
                let items: Vec<_> = d
                    .layers
                    .iter()
                    .flatten()
                    .chain(&d.output)
                    .chain(std::iter::once(&d.propose_head))
                    .chain(std::iter::once(&d.shortlist_step))
                    .map(|s| s.item(n as u32))
                    .collect();
                gpu.run_items(&items, 1)?;
            }
        } else {
            let mut layers = d.layers.as_slice();
            if self.decode.len() > 1 {
                for layer in layers {
                    execute(gpu, layer, n as u32)?;
                }
                layers = &[];
            }
            let items: Vec<_> = layers
                .iter()
                .flatten()
                .chain(&d.output)
                .chain(std::iter::once(&d.propose_head))
                .chain(std::iter::once(&d.shortlist_step))
                .map(|s| s.item(n as u32))
                .collect();
            gpu.run_items(&items, 1)?;
        }
        let ppr = d.pairs_per_row;
        let mut gates = vec![0f32; n * RANK];
        gpu.read_buf(&self.buffers[d.gate], bytemuck::cast_slice_mut(&mut gates))?;
        let mut pairs = vec![[0f32; 2]; (n - 1) * ppr];
        gpu.read_buf(&self.buffers[d.pairs], bytemuck::cast_slice_mut(&mut pairs))?;
        Ok(d.viterbi_select(anchor, n, &gates, &pairs, out_probs))
    }

    pub(super) fn speculate(
        &mut self,
        gpu: &Gpu,
        count: usize,
        sampling: Option<(&SampleCfg, u64)>,
        prediction: Option<&[u32]>,
        views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<()> {
        let sampled_cfg = sampling.and_then(|(cfg, _)| (cfg.temp > 0.).then_some(cfg));
        let mut rng = Rng::new(sampling.map_or(1, |s| s.1));
        let mut anchor = if let Some(cfg) = sampled_cfg {
            sample::sample(&self.logits, cfg, &mut rng)
        } else {
            sample::argmax(&self.logits)
        };
        let mut left = count - 1;
        if !sink(anchor) {
            return Ok(());
        }
        let mut previous = None;
        let mut draft_pause: usize = 0;
        let limit = self.draft.as_ref().unwrap().width;
        let adaptive = limit == usize::MAX;
        let output_start = self.history.len();
        let mut width = if adaptive { 7 } else { limit };
        let profile = std::env::var_os("LUNATIC_DFLASH_PROFILE").is_some();
        // Default timed prose/code trial in adaptive mode (`LUNATIC_GLIMMER_PROSE=0` opts out to repetitive-only).
        let prose_disabled = std::env::var("LUNATIC_GLIMMER_PROSE").as_deref() == Ok("0");
        let probe = adaptive && count >= 24 && !prose_disabled;
        let mut pacer = probe.then(DraftPacer::default);

        let max_ver_rows = ((self.buffers[2].size as usize) / ((V as usize) * 4)).min(self.chunk as usize);
        let mut burst = (left >= 4 && max_ver_rows >= 8)
            .then(|| ShadowBurstDrafter::new(&self.history, prediction, views));
        let mut copy_width = 16usize.min(max_ver_rows);
        let mut copy_cooldown: usize = 0;
        let mut raw_logits = Vec::new();
        let mut step_probs = Vec::with_capacity(MAX_STEPS);
        let mut ewma_emp_acc = 4.0f32;
        let mut ewma_pred_acc = 4.0f32;
        let dyn_verify = std::env::var("LUNATIC_GLIMMER_DYN_VERIFY").as_deref() != Ok("0");

        while left > 0 {
            let start = self.history.len();
            let begin = Instant::now();
            let copy_prop = burst.as_mut().filter(|_| copy_cooldown == 0).and_then(|bd| {
                let cap = if (33..=48).contains(&left) { 32 } else { left };
                let max_d = cap.min(copy_width).saturating_sub(1);
                if max_d < 3 {
                    return None;
                }
                bd.propose(anchor, max_d).filter(|bp| {
                    bp.from_prediction
                        || bp.locked_cursor
                        || (bp.from_prompt && bp.match_len >= 6 && bp.tokens.len() >= 4)
                        || (sampled_cfg.is_none() && bp.match_len >= 10 && bp.consistency >= 0.8)
                })
            });
            let copying = copy_prop.is_some();

            let is_rep = repetitive(&self.history[output_start..]);
            let wait = match &pacer {
                Some(p) => p.wait(is_rep, left),
                None => !is_rep && (draft_pause > 0 || (adaptive && previous.is_none())),
            };

            if !copying && (wait || left == 1) {
                if let Some(bd) = &mut burst {
                    bd.push_committed(&[anchor]);
                }
                copy_cooldown = copy_cooldown.saturating_sub(1);
                draft_pause = draft_pause.saturating_sub(1);
                self.run_token(gpu, anchor, sampled_cfg.is_some())?;
                anchor = if let Some(cfg) = sampled_cfg {
                    sample::sample(&self.logits, cfg, &mut rng)
                } else {
                    sample::argmax(&self.logits)
                };
                if let Some(p) = &mut pacer {
                    p.observe_plain(begin.elapsed());
                }
                left -= 1;
                if !sink(anchor) {
                    break;
                }
                continue;
            }

            let mut pred_acc_this_round = 0.0f32;
            let (block, used_bp) = match copy_prop {
                Some(bp) => {
                    let cap = if (33..=48).contains(&left) { 32 } else { left };
                    let d = bp.tokens.len().min(cap.min(copy_width).saturating_sub(1));
                    let mut b = Vec::with_capacity(1 + d);
                    b.push(anchor);
                    b.extend_from_slice(&bp.tokens[..d]);
                    (b, Some(bp))
                }
                None => {
                    let req_n = left.min(width + 1);
                    let mut b = self.propose_viterbi(
                        gpu,
                        anchor,
                        req_n,
                        if sampled_cfg.is_none() && dyn_verify {
                            Some(&mut step_probs)
                        } else {
                            None
                        },
                    )?;
                    // Calibrated M4/M5 post-draft cost-line gating (`N = 16 -> N = 8` pre-recorded verify!):
                    // Verifying 16 rows costs `458 ms` (`4.06x` M=1) vs `269 ms` (`2.38x` M=1) for 8 rows (`+189 ms`!).
                    // Truncate to `N = 8` whenever expected tokens/cost at `k = 7` beats `k = 15`.
                    if sampled_cfg.is_none() && dyn_verify && b.len() == 16 && step_probs.len() == 15 {
                        let alpha = (ewma_emp_acc / ewma_pred_acc.max(0.35)).clamp(0.65, 2.0);
                        let mut surv = 1.0f32;
                        let mut exp7 = 0.0f32;
                        let mut exp15 = 0.0f32;
                        for (s, &p) in step_probs.iter().enumerate() {
                            surv *= (p * alpha).clamp(0.02, 0.995);
                            if s < 7 {
                                exp7 += surv;
                            }
                            exp15 += surv;
                        }
                        if (1.0 + exp7) / 2.38 >= (1.0 + exp15) / 4.06 {
                            b.truncate(8);
                            pred_acc_this_round = exp7 / alpha.max(0.25);
                        } else {
                            pred_acc_this_round = exp15 / alpha.max(0.25);
                        }
                    } else if !step_probs.is_empty() {
                        let mut surv = 1.0f32;
                        for &p in &step_probs[..b.len().saturating_sub(1).min(step_probs.len())] {
                            surv *= p.clamp(0.02, 0.995);
                            pred_acc_this_round += surv;
                        }
                    }
                    (b, None)
                }
            };

            let n = block.len();
            let draft_time = begin.elapsed();
            let mode = if sampled_cfg.is_some() {
                VerifyMode::sampled(self.kv_q8)
            } else {
                VerifyMode::Greedy
            };
            self.run_inner(gpu, &block, true, mode)?;
            let (winners_buf, scale, cap) = {
                let d = self.draft.as_mut().unwrap();
                if !copying {
                    d.rounds += 1;
                    d.proposed += n - 1;
                }
                if mode == VerifyMode::SampledDecode {
                    (d.winners, 1.0, 0.0)
                } else {
                    let hp = d.verify[1].params;
                    (d.winners, f32::from_bits(hp[6]), f32::from_bits(hp[7]))
                }
            };
            let (emitted, accepted, last, stop) = if let Some(cfg) = sampled_cfg {
                raw_logits.resize(n * V as usize, 0.0);
                gpu.read_buf(&self.buffers[2], bytemuck::cast_slice_mut(&mut raw_logits))?;
                verify_prefix_sampled(
                    &block,
                    &mut raw_logits,
                    V as usize,
                    scale,
                    cap,
                    cfg,
                    &mut rng,
                    sink,
                )?
            } else {
                let mut winners = [0u32; MAX_CHUNK as usize];
                gpu.read_buf(
                    &self.buffers[winners_buf],
                    bytemuck::cast_slice_mut(&mut winners[..n]),
                )?;
                verify_prefix(&block, |i| Ok(winners[i]), sink)?
            };
            let round_time = begin.elapsed();
            self.history.truncate(start + emitted);
            if !copying {
                self.draft.as_mut().unwrap().accepted += accepted;
                if pred_acc_this_round > 0.0 {
                    ewma_emp_acc = 0.75 * ewma_emp_acc + 0.25 * (accepted as f32);
                    ewma_pred_acc = 0.75 * ewma_pred_acc + 0.25 * pred_acc_this_round;
                }
            }
            if let Some(bd) = &mut burst {
                if let Some(ref bp) = used_bp {
                    bd.record_outcome(bp, accepted, last);
                }
                bd.push_committed(&block[..emitted]);
            }
            // Keep novel emitted tokens in the dynamic shortlist ring too!
            if !stop {
                self.observe_draft_tokens(gpu, &[last])?;
            }

            copy_cooldown = copy_cooldown.saturating_sub(emitted);
            if copying {
                copy_width = if accepted == n - 1 {
                    max_ver_rows
                } else {
                    16usize.min(max_ver_rows)
                };
                if accepted < 4 {
                    copy_cooldown = 16;
                }
            } else if let Some(p) = &mut pacer {
                width = p.observe_round(round_time, emitted);
                if profile && p.pause != 0 {
                    eprintln!(
                        "Glimmer: draft slower than greedy, pausing for {} tokens",
                        p.pause
                    );
                }
            } else {
                if low_acceptance(previous, accepted, n - 1) {
                    // Pause for 16 tokens and retry at N=8 rather than disabling DFlash permanently!
                    draft_pause = 16;
                    previous = None;
                    width = 7.min(limit);
                } else {
                    previous = Some((accepted, n - 1));
                    if adaptive {
                        width = if accepted >= (n - 1).saturating_sub(1) { 15 } else { 7 };
                    } else if accepted < 3 && limit > 7 {
                        width = 7;
                    } else {
                        width = limit;
                    }
                }
            }
            left -= emitted;
            anchor = last;
            if profile {
                eprintln!(
                    "{}: draft {:.3}s verify {:.3}s accepted {accepted}/{}",
                    if copying {
                        "Glimmer ShadowBurst"
                    } else {
                        "DFlash-2 Viterbi"
                    },
                    draft_time.as_secs_f64(),
                    (round_time - draft_time).as_secs_f64(),
                    n - 1
                );
            }
            if stop {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl Draft {
    pub(super) fn profile_propose(
        &self,
        gpu: &Gpu,
        buffers: &[Buf],
        hidden: usize,
        emb: usize,
        emb_type: quant::Canonical,
        mapping: &[u8],
        pos: u32,
        n: usize,
    ) -> Result<()> {
        let mut block = vec![MASK; n];
        block[0] = 100;
        let mut inputs = vec![0f32; hidden * n];
        let bytes = hidden / emb_type.block_elems() as usize * emb_type.block_bytes() as usize;
        for (&id, row) in block.iter().take(2).zip(inputs.chunks_exact_mut(hidden)) {
            let start = emb + id as usize * bytes;
            quant::dequant_row(emb_type, &mapping[start..start + bytes], row);
        }
        for i in 2..n {
            inputs.copy_within(hidden..2 * hidden, i * hidden);
        }
        gpu.write_buf(&buffers[0], bytemuck::cast_slice(&[pos, n as u32, 0, 0]))?;
        gpu.write_buf(&buffers[1], bytemuck::cast_slice(&inputs))?;
        let bench = |name: &str, items: &[Item<'_>]| -> Result<f64> {
            let rec = gpu.record_items(items)?;
            for _ in 0..2 {
                gpu.submit_recorded(&rec)?;
            }
            let mut ts = [0f64; 7];
            for t in &mut ts {
                let t0 = Instant::now();
                gpu.submit_recorded(&rec)?;
                *t = t0.elapsed().as_secs_f64() * 1e3;
            }
            ts.sort_by(f64::total_cmp);
            eprintln!("  draft N={n:2} {name:<18}: {:7.3} ms", ts[3]);
            Ok(ts[3])
        };
        let l_items: Vec<_> = self.layers.iter().flatten().map(|s| s.item(n as u32)).collect();
        let o_items: Vec<_> = self.output.iter().map(|s| s.item(n as u32)).collect();
        let h_items = [self.propose_head.item(n as u32)];
        let s_items = [self.shortlist_step.item(n as u32)];
        let all: Vec<_> = self
            .layers
            .iter()
            .flatten()
            .chain(&self.output)
            .chain(std::iter::once(&self.propose_head))
            .chain(std::iter::once(&self.shortlist_step))
            .map(|s| s.item(n as u32))
            .collect();
        let head_lbl = match &self.shortlist_vocab {
            Some(sl) => format!("propose_head_{}k", sl.s2t.len() / 1024),
            None => "propose_head_202k".to_owned(),
        };
        let t_l = bench("5_layers", &l_items)?;
        let t_o = bench("out_norm+sel_h", &o_items)?;
        let t_h = bench(&head_lbl, &h_items)?;
        let t_s = bench("shortlist_op13", &s_items)?;
        let t_all = bench("FULL_GPU", &all)?;
        let mut gates = vec![0f32; n * RANK];
        let mut pairs = vec![[0f32; 2]; (n - 1) * self.pairs_per_row];
        let mut rts = [0f64; 7];
        for t in &mut rts {
            let t0 = Instant::now();
            gpu.read_buf(&buffers[self.gate], bytemuck::cast_slice_mut(&mut gates))?;
            gpu.read_buf(&buffers[self.pairs], bytemuck::cast_slice_mut(&mut pairs))?;
            *t = t0.elapsed().as_secs_f64() * 1e3;
        }
        rts.sort_by(f64::total_cmp);
        let mut cts = [0f64; 7];
        let mut probs = Vec::with_capacity(MAX_STEPS);
        for t in &mut cts {
            let t0 = Instant::now();
            let out = self.viterbi_select(block[0], n, &gates, &pairs, Some(&mut probs));
            std::hint::black_box(out);
            *t = t0.elapsed().as_secs_f64() * 1e3;
        }
        cts.sort_by(f64::total_cmp);
        eprintln!(
            "  draft N={n:2} readback={:.3}ms viterbi_dp={:.3}ms sum_parts={:.3}ms full_gpu={:.3}ms",
            rts[3],
            cts[3],
            t_l + t_o + t_h + t_s,
            t_all
        );
        Ok(())
    }
}
