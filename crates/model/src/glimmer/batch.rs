//! Multi-slot continuous batching & batched DFlash-2 speculative decoding (`--slots 1..=4`)
//! for Muse Glimmer 1.5 on Apple10 Metal 4.

use anyhow::{ensure, Context, Result};
use crate::sample::{self, Rng, SampleCfg};
use vk::{Gpu, Item};

use super::dflash::{
    coupled_gumbel_enabled, verify_tree_greedy, verify_tree_gumbel_top64,
    verify_tree_sampled_top64, DraftTree, LookupBranch, LookupIndex, TopPair, TreeConfig,
    VerifyMode, MASK, MAX_STEPS, RANK, TOP64,
};
use crate::qwen4_spec::{BudgetLabel, LookupAcceptance, LookupOutcome, VerifyBudget};
use super::{Glimmer, Projection, Step, WINDOW};

pub(super) const MAX_METAL_SLOTS: usize = 4;
pub(super) const BATCH_META_WORDS: u32 = 13_312; // 4096 (rows) + 1024 (anc) + 8192 (tiles)
const BATCH_ROWS_OFF: usize = 0;
const BATCH_ANC_OFF: usize = 4096;
const BATCH_TILES_OFF: usize = 5120;

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BatchRow {
    pub(super) pos: u32,
    pub(super) phys_rel: u32,
    pub(super) swa_base: u32,
    pub(super) glob_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct BatchTile {
    pub(super) row0: u32,
    pub(super) tile_n: u32,
    pub(super) slot_pos: u32,
    pub(super) slot_row0: u32,
    pub(super) slot_n: u32,
    pub(super) swa_base: u32,
    pub(super) glob_base: u32,
    pub(super) flags: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchAttnKind {
    Decode,
    Verify,
    Prefill,
}

/// Pure budget-based sizing for extra-slot Global KV capacity (`batch_ctx`) for slots `1..slots`
/// while slot `0` retains full `ctx`.
///
/// Reserves explicit headroom for `bank_cache` (Global + SWA + `prompt_anchor` rings) before
/// lifting the ceiling from 64K (`65_536`) up to 128K (`131_072`) for Q8 KV. FP16 KV and tighter
/// working-set budgets gracefully stay `<= 64K`.
#[allow(clippy::too_many_arguments)]
pub(super) fn choose_batch_ctx_for_budget(
    budget: u64,
    model_bytes: u64,
    ctx: u32,
    chunk: u32,
    draft_bytes: u64,
    kv_q8: bool,
    paged: bool,
    q4ku: bool,
    slots: usize,
) -> Result<u32> {
    if slots <= 1 {
        return Ok(ctx);
    }
    let weights = if q4ku {
        (model_bytes * 132) / 144 + (draft_bytes * 132) / 144
    } else {
        model_bytes + draft_bytes
    };
    let swa_ring_u32 = ctx.min(WINDOW + chunk);
    let row_b = super::kv_row_bytes(kv_q8, paged);
    let swa_ring = u64::from(swa_ring_u32);
    let slot0_glob = 13u64 * u64::from(ctx) * row_b;
    let all_swa = (slots as u64) * 39u64 * swa_ring * row_b;
    let all_draft_swa = if draft_bytes > 0 {
        (slots as u64) * 5u64 * swa_ring * 1024 * 4
    } else {
        0
    };
    let scratch = (1050u64 + u64::from(chunk) / 2) << 20;
    let fixed = weights + slot0_glob + all_swa + all_draft_swa + scratch;
    let margin = 2048u64 << 20;
    let avail = budget.saturating_sub(fixed + margin);
    let per_extra_tok = (slots as u64 - 1) * 13u64 * row_b;

    // Reserve explicit headroom for `bank_cache` (`max_banks = 6` on >=24 GiB heaps, `4` otherwise):
    // tip SWA + `prompt_anchor` SWA (when `ctx > swa_ring`) + Global KV per bank.
    let reserve_banks: u64 = if budget >= (24u64 << 30) { 6 } else { 4 };
    let swa_copies_per_bank: u64 = if ctx > swa_ring_u32 { 2 } else { 1 };
    let bank_swa_per_copy =
        39u64 * swa_ring * row_b + if draft_bytes > 0 { 5u64 * swa_ring * 1024 * 4 } else { 0 };
    let bank_swa_fixed = reserve_banks * swa_copies_per_bank * bank_swa_per_copy;
    let bank_glob_per_tok = reserve_banks * 13u64 * row_b;
    let max_cap: u64 = if kv_q8 { 131_072 } else { 65_536 };

    let min_fit = u64::from(ctx.min(256));
    let bank_swa_reserve = bank_swa_fixed.min(avail / 2);
    let fit_with_banks =
        avail.saturating_sub(bank_swa_reserve) / (per_extra_tok + bank_glob_per_tok).max(1);
    let fit_raw = if fit_with_banks >= min_fit {
        fit_with_banks
    } else {
        // On extremely tight hosts where even half-avail bank reservation wouldn't leave 256 tokens,
        // cap the fallback at `min_fit` so `batch_ctx` stays monotonic and never jumps upward to
        // starve `bank_cache` when available memory drops.
        (avail / per_extra_tok.max(1)).min(min_fit)
    };
    let fit = fit_raw.min(u64::from(ctx)).min(max_cap) as u32;
    let aligned = if ctx < 256 { fit } else { (fit / 256) * 256 };
    ensure!(
        aligned >= ctx.min(256),
        "Metal Glimmer --slots {slots} does not fit in Metal working set (avail {:.2} GiB after weights + slot 0 ctx={ctx} + SWA rings)",
        avail as f64 / (1u64 << 30) as f64
    );
    Ok(aligned)
}

/// Choose per-extra-slot Global KV capacity (`batch_ctx`) for slots `1..slots` while slot `0`
/// retains full `ctx`. Reserves `bank_cache` headroom and lifts ceiling to 128K (Q8 KV) when
/// Metal working set allows.
pub(super) fn choose_batch_ctx(
    g: &gguf::Gguf,
    gpu: &Gpu,
    ctx: u32,
    chunk: u32,
    draft_bytes: u64,
    kv_q8: bool,
    q4ku: bool,
    slots: usize,
) -> Result<u32> {
    if slots <= 1 {
        return Ok(ctx);
    }
    let swa_ring_u32 = ctx.min(WINDOW + chunk);
    let paged = (!kv_q8 || super::attn_nax::attn_nax_enabled(gpu))
        && ctx.is_multiple_of(32)
        && swa_ring_u32.is_multiple_of(32);
    choose_batch_ctx_for_budget(
        gpu.device_local_heap_bytes(),
        g.primary_mapping().0.len() as u64,
        ctx,
        chunk,
        draft_bytes,
        kv_q8,
        paged,
        q4ku,
        slots,
    )
}

/// Incremental prefill state for one Metal Glimmer multi-slot sequence.
#[derive(Clone, Debug)]
pub struct GlimmerPrefillSlot {
    pub slot: usize,
    pub prompt_len: usize,
    pub cached_hit: usize,
    pub offset: usize,
    pub oldest: usize,
    /// Exclusive end position of the latest wave whose `d.encode_slice()` was skipped.
    /// Draft SWA KV across `[offset.saturating_sub(swa_ring)..offset)` is complete only once
    /// `draft_invalid_end <= offset.saturating_sub(swa_ring)`.
    pub draft_invalid_end: usize,
    pub bank_hint: Option<usize>,
}

impl GlimmerPrefillSlot {
    /// True when the slot's live Draft SWA window has no unencoded rows left behind by an earlier
    /// draft-skipped prefill wave (safe to snapshot into `bank_cache` on mid-prefill cancel).
    #[inline]
    pub fn draft_kv_valid(&self, swa_ring: usize) -> bool {
        self.draft_invalid_end <= self.offset.saturating_sub(swa_ring)
    }
}

/// Outcome of advancing one bounded ragged prefill wave across pending slots.
#[derive(Debug)]
pub struct GlimmerPrefillWaveResult {
    /// Total prompt tokens processed in this GPU wave.
    pub rows_processed: usize,
    /// True when every participating slot in this wave still had `remaining_after >= swa_ring`,
    /// allowing `d.encode_slice()` to be skipped safely.
    pub draft_skipped: bool,
    /// True when `d.encode_slice()` was actually dispatched on GPU for this wave.
    pub draft_encoded: bool,
    /// Slots that reached `prompt_len` in this wave: `(index_in_pending_slice, first_token)`.
    pub finished: Vec<(usize, u32)>,
}

/// Whether `d.encode_slice()` can be skipped for a prefill wave: the draft model only has 5 SWA
/// layers (`ring = swa_ring`) and zero global state, so if every participating slot still has at
/// least `swa_ring` prompt tokens left after this wave, all draft rows written here would be
/// completely overwritten before prefill finishes.
#[inline]
pub(super) fn should_skip_draft_for_wave(remaining_after: &[usize], swa_ring: usize) -> bool {
    !remaining_after.is_empty() && remaining_after.iter().all(|&rem| rem >= swa_ring)
}

fn apply_softcap_inplace(logits: &mut [f32], scale: f32, cap: f32) {
    if scale == 1.0 && cap <= 0.0 {
        return;
    }
    for v in logits.iter_mut() {
        let mut x = *v * scale;
        if cap > 0.0 {
            x = cap * (x / cap).clamp(-10.0, 10.0).tanh();
        }
        *v = x;
    }
}

fn pack_batch_meta(
    rows: &[BatchRow],
    ancs: &[u32],
    tiles: &[BatchTile],
) -> Vec<u32> {
    let mut words = vec![0u32; BATCH_META_WORDS as usize];
    debug_assert!(rows.len() <= 1024 && ancs.len() <= 1024 && tiles.len() <= 1024);
    let row_u32: &[u32] = bytemuck::cast_slice(rows);
    words[BATCH_ROWS_OFF..BATCH_ROWS_OFF + row_u32.len()].copy_from_slice(row_u32);
    words[BATCH_ANC_OFF..BATCH_ANC_OFF + ancs.len()].copy_from_slice(ancs);
    let tile_u32: &[u32] = bytemuck::cast_slice(tiles);
    words[BATCH_TILES_OFF..BATCH_TILES_OFF + tile_u32.len()].copy_from_slice(tile_u32);
    words
}

fn push_batch_steps<'a>(
    steps: &'a [Step],
    total_rows: u32,
    num_tiles: u32,
    kind: BatchAttnKind,
    projection: Projection,
    out: &mut Vec<Item<'a>>,
) {
    for s in steps {
        s.push_batch_items(total_rows, num_tiles, kind, projection, out);
    }
}

pub(super) fn parse_batch_lookup_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|s| {
        let t = s.trim();
        t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off")
    })
}

/// Enable per-slot `LookupIndex` + `LookupAcceptance` tree merging in multi-slot batched
/// speculative decoding (enabled by default; set `LUNATIC_GLIMMER_BATCH_LOOKUP=0|false|off` to opt out).
pub(super) fn batch_lookup_enabled() -> bool {
    parse_batch_lookup_enabled(std::env::var("LUNATIC_GLIMMER_BATCH_LOOKUP").ok().as_deref())
}

/// Synchronize `slot_lookup` to match `ids` in `O(delta)` when either `slot_lookup` or a matching
/// `bank_lookup` holds a strict/exact prefix of `ids`, or rebuild cleanly on divergence/truncation/miss.
///
/// Always clones from `bank_lookup` rather than moving it out of the bank so concurrent sibling
/// slot admissions, mid-prefill cancellation syncs, and end-of-prefill `sync_slot_to_bank` delta
/// extensions keep the bank's cached trie intact without `O(ctx)` rebuilds or full post-prefill
/// re-clones.
///
/// When `!enabled` (`LUNATIC_GLIMMER_BATCH_LOOKUP=0|false|off`), clears `slot_lookup` without
/// indexing or cloning and returns `false`.
///
/// Returns `true` when an existing prefix trie was reused incrementally (`O(delta)`), or `false`
/// when rebuilt from scratch (or disabled).
pub(super) fn sync_slot_lookup_on_prefill(
    slot_lookup: &mut LookupIndex,
    bank_lookup: Option<&LookupIndex>,
    ids: &[u32],
    enabled: bool,
) -> bool {
    if !enabled {
        if !slot_lookup.is_empty() {
            slot_lookup.clear();
        }
        return false;
    }
    let slot_compat = !slot_lookup.is_empty() && ids.starts_with(slot_lookup.tokens());
    let bank_compat_len = bank_lookup
        .filter(|b| !b.is_empty() && ids.starts_with(b.tokens()))
        .map_or(0, |b| b.len());

    if slot_compat && slot_lookup.len() >= bank_compat_len {
        let existing = slot_lookup.len();
        if ids.len() > existing {
            slot_lookup.append(&ids[existing..]);
        }
        return true;
    }

    if bank_compat_len > 0 {
        let mut idx = bank_lookup.unwrap().clone();
        if ids.len() > bank_compat_len {
            idx.append(&ids[bank_compat_len..]);
        }
        *slot_lookup = idx;
        return true;
    }

    slot_lookup.clear();
    slot_lookup.append(ids);
    false
}

/// Keep a `GlimmerKvBank`'s cached `LookupIndex` strictly synchronized with `bank_tokens`
/// (`bank_tokens.starts_with(bank_lookup.tokens())` or `None`) in `O(delta)`.
///
/// When `pin_to_anchor` is `true` (post-decode sync on a bank that holds a `prompt_anchor` for
/// long prompts `> swa_ring`), an existing compatible `bank_lookup` is left pinned at `prompt_end`
/// instead of appending generated `<think>...</think>` tokens. That avoids `O(ctx)` full rebuilds
/// on reasoning-mode follow-up turns where `<think>` is stripped and `begin_prefill_slot` hits
/// `prompt_anchor`, with zero extra memory overhead, while still clearing stale tries if
/// `bank_tokens` ever diverges or truncates below `bank_lookup.len()`.
///
/// When `!enabled` (`LUNATIC_GLIMMER_BATCH_LOOKUP=0|false|off`), clears `bank_lookup` so
/// disabled runs neither allocate nor retain stale tries.
pub(super) fn sync_bank_lookup_with_tokens(
    bank_lookup: &mut Option<LookupIndex>,
    bank_tokens: &[u32],
    slot_lookup: Option<&LookupIndex>,
    enabled: bool,
    pin_to_anchor: bool,
) {
    if !enabled || bank_tokens.is_empty() {
        *bank_lookup = None;
        return;
    }
    if let Some(lidx) = bank_lookup.as_mut() {
        if !lidx.is_empty() && bank_tokens.starts_with(lidx.tokens()) {
            if !pin_to_anchor {
                let existing = lidx.len();
                if bank_tokens.len() > existing {
                    lidx.append(&bank_tokens[existing..]);
                }
            }
            return;
        }
        *bank_lookup = None;
    }
    if !pin_to_anchor {
        if let Some(sl) = slot_lookup {
            if sl.tokens() == bank_tokens {
                *bank_lookup = Some(sl.clone());
            }
        }
    }
}

/// Extract a lookup proposal chain for an active batched slot if batched lookup is enabled,
/// `idx` ends with `anchor`, and its latest suffix match meets `LookupIndex::MIN_MATCH`.
pub(super) fn extract_slot_lookup_chain(
    idx: &LookupIndex,
    anchor: u32,
    tree_size: usize,
    enabled: bool,
) -> Option<(Vec<u32>, usize)> {
    if !enabled || idx.tokens().last() != Some(&anchor) {
        return None;
    }
    let mlen = idx.match_len();
    let max_prop = tree_size.saturating_sub(1).min(MAX_STEPS);
    if mlen < LookupIndex::MIN_MATCH || max_prop == 0 {
        return None;
    }
    let prop = idx.proposals(max_prop);
    if prop.is_empty() {
        return None;
    }
    Some((prop.to_vec(), mlen))
}

/// Evaluate and record a verified batched tree's lookup outcome into `lookup_acc`
/// (mirroring `dflash.rs:4596-4620`).
pub(super) fn observe_batch_lookup_outcome(
    lookup_acc: &mut LookupAcceptance,
    sampled: bool,
    match_len: usize,
    chain: &[u32],
    tree: &DraftTree,
    accepted_path: &[usize],
    bonus_tok: u32,
) -> LookupOutcome {
    let (active, p8) = tree.active_len_and_parents_u8();
    let out = LookupAcceptance::tree_outcome(
        chain,
        &tree.tokens[..active],
        &p8[..active],
        &tree.agreements[..active],
        accepted_path,
        bonus_tok,
    );
    if !out.verified.is_empty() {
        lookup_acc.observe(sampled, match_len, &out.verified, out.accepted);
    }
    out
}

fn select_batch_spec_shape(b: usize) -> (usize, usize) {
    let env_draft: Option<usize> = std::env::var("LUNATIC_GLIMMER_BATCH_DRAFT")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&v| (2..=16).contains(&v));
    let env_tree: Option<usize> = std::env::var("LUNATIC_GLIMMER_BATCH_TREE")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&v| (2..=16).contains(&v));
    match b {
        1 | 2 => (env_draft.unwrap_or(16), env_tree.unwrap_or(16)),
        3 => (env_draft.unwrap_or(10), env_tree.unwrap_or(10)),
        _ => (env_draft.unwrap_or(8).min(12), env_tree.unwrap_or(8).min(12)),
    }
}

impl Glimmer {
    pub fn num_slots(&self) -> usize {
        self.n_slots
    }

    pub fn slot_ctx_cap(&self) -> usize {
        if self.n_slots <= 1 {
            self.ctx
        } else {
            self.batch_ctx as usize
        }
    }

    pub fn swa_ring_len(&self) -> usize {
        self.swa_ring as usize
    }

    pub fn max_prefill_wave_rows(&self) -> usize {
        (self.chunk as usize).min(1024)
    }

    /// Maximum SWA ring rows written per slot in a batched speculative step (`draft_w.max(tree_size)`),
    /// used to advance `kv_oldest` across both Draft propose (`draft_w`) and Target verify (`tree_size`).
    pub fn batch_spec_tree_size(&self, batch_len: usize) -> usize {
        let (draft_w, tree_size) = select_batch_spec_shape(batch_len);
        draft_w.max(tree_size)
    }

    #[inline]
    pub(super) fn slot_swa_base(&self, slot: usize) -> u32 {
        (slot as u32) * self.swa_ring
    }

    #[inline]
    pub(super) fn slot_glob_base(&self, slot: usize) -> u32 {
        if slot == 0 {
            0
        } else {
            (self.ctx as u32) + (slot as u32 - 1) * self.batch_ctx
        }
    }

    #[inline]
    pub(super) fn slot_glob_ring(&self, slot: usize) -> u32 {
        if slot == 0 {
            self.ctx as u32
        } else {
            self.batch_ctx
        }
    }

    fn invalidate_live_c1(&mut self) {
        self.history.clear();
        self.oldest = 0;
        self.active_bank = None;
        self.live_saved_logits = None;
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        ensure!(slot < self.n_slots, "invalid Glimmer slot {slot} >= {}", self.n_slots);
        self.batch_ahead_invalidated = true;
        self.slot_banks[slot] = None;
        self.slot_lookups[slot].clear();
        if slot == 0 {
            self.invalidate_live_c1();
        }
        Ok(())
    }

    /// Delta-sync a multi-slot sequence's committed KV (`tokens[0..len]` and SWA `oldest`
    /// watermark) into `bank_cache` using per-slot bank affinity.
    pub fn sync_slot_to_bank(
        &mut self,
        gpu: &Gpu,
        slot: usize,
        tokens: &[u32],
        oldest: usize,
        save_prompt_anchor: bool,
    ) -> Result<Option<usize>> {
        self.drop_batch_decode_ahead(gpu)?;
        ensure!(slot < self.n_slots, "invalid Glimmer slot {slot} >= {}", self.n_slots);
        let affinity = self.slot_banks[slot];
        let bi = self.sync_kv_region_to_bank(
            gpu,
            slot,
            tokens,
            oldest,
            affinity,
            save_prompt_anchor,
            false,
        )?;
        if bi.is_some() {
            self.slot_banks[slot] = bi;
        }
        Ok(bi)
    }

    /// Best full-context prefix hit in `bank_cache` across both bank tips and `prompt_anchor`s
    /// (up to `ids.len() - 1 < slot_ctx_cap`), returning `(bank_idx, hit_len, use_anchor, snap_pos, snap_oldest)`.
    fn find_best_bank_for_slot(&self, ids: &[u32]) -> Option<(usize, usize, bool, usize, usize)> {
        let max_h = ids.len().saturating_sub(1);
        if max_h == 0 {
            return None;
        }
        let swa_cap_max = self.swa_ring as usize;
        let draft_len = self.draft.as_ref().map_or(0, |d| d.kv_specs().len());
        let n_local = self.target_kv_specs.iter().filter(|&&(_, loc, _)| loc).count();
        // (bi, hit_len, use_anchor, snap_pos, snap_oldest, tick)
        let mut best: Option<(usize, usize, bool, usize, usize, u64)> = None;
        let mut consider = |bi: usize, h: usize, use_anchor: bool, snap_pos: usize, snap_oldest: usize, tick: u64| {
            // Skip tiny trivial overlaps (e.g. shared BOS) unless it's a complete prefix match
            // leaving only 1 token (e.g. short-prompt continuation after step-aside).
            if h == 0 || (h < 16 && h < max_h) {
                return;
            }
            let better = best.is_none_or(|(_, bh, ba, _, _, bt)| {
                h > bh || (h == bh && ((!use_anchor && ba) || (use_anchor == ba && tick > bt)))
            });
            if better {
                best = Some((bi, h, use_anchor, snap_pos, snap_oldest, tick));
            }
        };

        for (bi, b) in self.bank_cache.banks.iter().enumerate() {
            if b.tokens.is_empty()
                || b.target_bufs.len() != self.target_kv_specs.len()
                || b.draft_bufs.len() != draft_len
            {
                continue;
            }
            let tip_pos = b.tokens.len();
            let tip_full_swa = tip_pos > swa_cap_max || b.oldest > 0;
            let h_tip = super::snapshot_reusable(&b.tokens, tip_pos, b.oldest, swa_cap_max, ids, true);
            if h_tip > 0
                && h_tip <= b.cap_global_rows
                && (if tip_full_swa {
                    swa_cap_max <= b.cap_swa_rows
                } else {
                    h_tip <= b.cap_swa_rows
                })
            {
                consider(bi, h_tip, false, tip_pos, b.oldest, b.last_used_tick);
            }
            if let Some(a) = &b.prompt_anchor {
                if a.swa_bufs.len() == n_local && a.draft_bufs.len() == draft_len {
                    let h_anc = super::snapshot_reusable(&b.tokens, a.pos, a.oldest, swa_cap_max, ids, true);
                    if h_anc > 0 && h_anc <= b.cap_global_rows {
                        consider(bi, h_anc, true, a.pos, a.oldest, b.last_used_tick);
                    }
                }
            }
        }
        best.map(|(bi, h, use_anchor, snap_pos, snap_oldest, _)| (bi, h, use_anchor, snap_pos, snap_oldest))
    }

    /// Copy Global KV (`0..h`, 32-aligned when paged) plus Target SWA and Draft SWA rings from
    /// `bank_cache.banks[bi]` (either tip or `prompt_anchor`) into `slot`'s KV region.
    fn seed_slot_from_bank(
        &self,
        gpu: &Gpu,
        slot: usize,
        bi: usize,
        h: usize,
        use_anchor: bool,
    ) -> Result<()> {
        let b = &self.bank_cache.banks[bi];
        let swa_cap_max = self.swa_ring as usize;
        let swa_base = self.slot_swa_base(slot) as u64;
        let glob_base = self.slot_glob_base(slot) as u64;
        let draft_specs = self.draft.as_ref().map_or(&[][..], |d| d.kv_specs());
        let full_swa = use_anchor || b.tokens.len() > swa_cap_max || b.oldest > 0;
        let mut items = Vec::with_capacity(self.target_kv_specs.len() + draft_specs.len());
        let mut li = 0usize;
        for (&(buf_idx, is_local, row_b), src) in self.target_kv_specs.iter().zip(&b.target_bufs) {
            if !is_local {
                let rows = if self.kv_paged {
                    h.next_multiple_of(32).min(b.cap_global_rows)
                } else {
                    h
                };
                items.push(Item::Copy(
                    src,
                    0,
                    &self.buffers[buf_idx],
                    glob_base * row_b as u64,
                    (rows * row_b) as u64,
                ));
            } else if use_anchor {
                let a_src = &b.prompt_anchor.as_ref().unwrap().swa_bufs[li];
                items.push(Item::Copy(
                    a_src,
                    0,
                    &self.buffers[buf_idx],
                    swa_base * row_b as u64,
                    (swa_cap_max * row_b) as u64,
                ));
                li += 1;
            } else {
                let rows = if full_swa {
                    swa_cap_max
                } else if self.kv_paged {
                    h.next_multiple_of(32).min(b.cap_swa_rows)
                } else {
                    h
                };
                items.push(Item::Copy(
                    src,
                    0,
                    &self.buffers[buf_idx],
                    swa_base * row_b as u64,
                    (rows * row_b) as u64,
                ));
                li += 1;
            }
        }
        if use_anchor {
            let a = b.prompt_anchor.as_ref().unwrap();
            for (&(buf_idx, row_b), src) in draft_specs.iter().zip(&a.draft_bufs) {
                items.push(Item::Copy(
                    src,
                    0,
                    &self.buffers[buf_idx],
                    swa_base * row_b as u64,
                    (swa_cap_max * row_b) as u64,
                ));
            }
        } else {
            let rows = if full_swa { swa_cap_max } else { h };
            for (&(buf_idx, row_b), src) in draft_specs.iter().zip(&b.draft_bufs) {
                items.push(Item::Copy(
                    src,
                    0,
                    &self.buffers[buf_idx],
                    swa_base * row_b as u64,
                    (rows * row_b) as u64,
                ));
            }
        }
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    /// Compact all slots whose accepted tree path was non-contiguous in ONE single recorded GPU pass
    /// across all 57 Target+Draft SWA+Global KV rings.
    fn compact_tree_kv_batch(
        &mut self,
        gpu: &Gpu,
        jobs: &[(usize, usize, Vec<usize>, usize)],
    ) -> Result<()> {
        self.drop_batch_decode_ahead(gpu)?;
        let mut active_jobs: Vec<&(usize, usize, Vec<usize>, usize)> = Vec::with_capacity(jobs.len());
        for job in jobs {
            let (_, _, ref path, emitted) = *job;
            if emitted > 1 && !path[..emitted].iter().enumerate().all(|(r, &s)| r == s) {
                active_jobs.push(job);
            }
        }
        if active_jobs.is_empty() {
            return Ok(());
        }
        let n_jobs = active_jobs.len();
        ensure!(n_jobs <= MAX_METAL_SLOTS, "too many compact jobs {n_jobs}");
        let mut frame = vec![0u32; 8 + n_jobs * 24];
        frame[0] = 0xFFFF_FFFFu32;
        frame[1] = n_jobs as u32;
        for (ji, &&(slot, start, ref path, emitted)) in active_jobs.iter().enumerate() {
            ensure!(emitted <= 18, "batch compact emitted {emitted} exceeds 18");
            let base = 8 + ji * 24;
            frame[base] = start as u32;
            frame[base + 1] = emitted as u32;
            frame[base + 2] = self.slot_swa_base(slot);
            frame[base + 3] = self.swa_ring;
            frame[base + 4] = self.slot_glob_base(slot);
            frame[base + 5] = self.slot_glob_ring(slot);
            for (r, &src) in path[..emitted].iter().enumerate() {
                frame[base + 6 + r] = src as u32;
            }
        }
        let cfb = self
            .compact_frame_buf
            .as_ref()
            .context("compact_tree_kv_batch requires compact_frame_buf")?;
        gpu.write_buf(cfb, bytemuck::cast_slice(&frame))?;
        let idx = n_jobs - 1;
        if self.batch_compact_cmds[idx].is_none() {
            let mut items = Vec::with_capacity(self.compact_kv_pipes.len());
            for (pipe, params, gx, _) in &self.compact_kv_pipes {
                items.push(Item::Dispatch2(
                    pipe,
                    bytemuck::cast_slice(params),
                    *gx,
                    n_jobs as u32,
                    false,
                ));
            }
            self.batch_compact_cmds[idx] = Some(gpu.record_items(&items)?);
        }
        gpu.submit_recorded(self.batch_compact_cmds[idx].as_ref().unwrap())?;
        Ok(())
    }

    /// Run `batch_lm_head` on `n_rows` (`<= CHUNK`) packed rows in `norm_buf`, writing softcapped
    /// logits into `buffers[2]` (`logits`) and sampling one token per row (advancing each `&mut Rng`).
    fn eval_and_sample_batch_head(
        &self,
        gpu: &Gpu,
        n_rows: usize,
        samples: &mut [Option<(&SampleCfg, &mut Rng)>],
    ) -> Result<Vec<u32>> {
        let vocab = self.logits.len();
        let head_steps = self
            .batch_lm_head
            .as_ref()
            .context("multi-slot batch_lm_head missing")?;
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[0u32, n_rows as u32, 0, 0]))?;
        let proj = Projection::for_rows(n_rows as u32);
        let mut items = Vec::with_capacity(head_steps.len());
        for s in head_steps {
            items.push(s.item_with_projection(n_rows as u32, proj));
        }
        gpu.run_items(&items, 1)?;
        let mut flat = vec![0f32; n_rows * vocab];
        gpu.read_buf(&self.buffers[2], bytemuck::cast_slice_mut(&mut flat))?;
        let scale = f32::from_bits(self.head_params[6]);
        let cap = f32::from_bits(self.head_params[7]);
        let mut out = Vec::with_capacity(n_rows);
        for (i, samp) in samples.iter_mut().enumerate() {
            let row = &mut flat[i * vocab..(i + 1) * vocab];
            if !self.head_is_q4ku {
                apply_softcap_inplace(row, scale, cap);
            }
            let tok = match samp {
                Some((cfg, rng)) if cfg.temp > 0.0 => {
                    if coupled_gumbel_enabled() {
                        sample::sample_gumbel(row, cfg, rng)
                    } else {
                        sample::sample(row, cfg, rng)
                    }
                }
                _ => sample::argmax(row),
            };
            out.push(tok);
        }
        Ok(out)
    }

    /// Validate a multi-slot prompt, restore any full-context `bank_cache` prefix hit (tip or
    /// `prompt_anchor`) into `slot`, bind per-slot bank affinity, and return incremental prefill
    /// state ready for `advance_prefill_wave`.
    pub fn begin_prefill_slot(
        &mut self,
        gpu: &Gpu,
        slot: usize,
        ids: &[u32],
    ) -> Result<GlimmerPrefillSlot> {
        self.drop_batch_decode_ahead(gpu)?;
        ensure!(self.n_slots > 1, "begin_prefill_slot requires --slots > 1");
        ensure!(slot < self.n_slots, "invalid Glimmer slot {slot} >= {}", self.n_slots);
        let cap = self.slot_ctx_cap();
        let vocab = self.logits.len();
        ensure!(
            !ids.is_empty() && ids.len() < cap,
            "prompt len {} exceeds slot_ctx_cap {cap}",
            ids.len()
        );
        ensure!(
            ids.iter().all(|&t| (t as usize) < vocab),
            "invalid Glimmer token in prompt"
        );

        let seed = self.find_best_bank_for_slot(ids);
        self.invalidate_live_c1();
        self.slot_banks[slot] = None;

        if let Some((bi, h, use_anchor, snap_pos, snap_oldest)) = seed {
            self.seed_slot_from_bank(gpu, slot, bi, h, use_anchor)?;
            self.bank_cache.tick += 1;
            self.bank_cache.banks[bi].last_used_tick = self.bank_cache.tick;

            let claimed_by_other = self
                .slot_banks
                .iter()
                .enumerate()
                .any(|(s, &b)| s != slot && b == Some(bi));
            if !claimed_by_other {
                let b = &self.bank_cache.banks[bi];
                let exact_tip = !use_anchor && h == b.tokens.len();
                let followup_anchor = use_anchor
                    && b.prompt_anchor.as_ref().is_some_and(|a| {
                        b.tokens.len() > a.pos && h >= a.pos.saturating_sub(32)
                    });
                if exact_tip || followup_anchor {
                    self.slot_banks[slot] = Some(bi);
                }
            }
            sync_slot_lookup_on_prefill(
                &mut self.slot_lookups[slot],
                self.bank_cache.banks[bi].lookup_idx.as_ref(),
                ids,
                batch_lookup_enabled(),
            );
            let oldest = snap_oldest.max(snap_pos.saturating_sub(self.swa_ring as usize));
            Ok(GlimmerPrefillSlot {
                slot,
                prompt_len: ids.len(),
                cached_hit: h,
                offset: h,
                oldest,
                draft_invalid_end: 0,
                bank_hint: self.slot_banks[slot],
            })
        } else {
            sync_slot_lookup_on_prefill(
                &mut self.slot_lookups[slot],
                None,
                ids,
                batch_lookup_enabled(),
            );
            Ok(GlimmerPrefillSlot {
                slot,
                prompt_len: ids.len(),
                cached_hit: 0,
                offset: 0,
                oldest: 0,
                draft_invalid_end: 0,
                bank_hint: None,
            })
        }
    }

    /// Advance one bounded ragged prefill wave (`<= max_rows`, clamped to `max_prefill_wave_rows`)
    /// across `pending` slots in caller-provided priority order.
    ///
    /// - Skips `d.encode_slice()` when every participating slot still has `remaining_after >= swa_ring`.
    /// - Runs `batch_lm_head` only for slots that complete their prompt in this wave.
    /// - Syncs each completing slot into `bank_cache` (capturing `prompt_anchor` when `prompt_len > swa_ring`).
    pub fn advance_prefill_wave(
        &mut self,
        gpu: &Gpu,
        pending: &mut [(&mut GlimmerPrefillSlot, &[u32], Option<(&SampleCfg, &mut Rng)>)],
        max_rows: usize,
    ) -> Result<GlimmerPrefillWaveResult> {
        self.drop_batch_decode_ahead(gpu)?;
        ensure!(self.n_slots > 1, "advance_prefill_wave requires --slots > 1");
        ensure!(max_rows > 0, "advance_prefill_wave requires max_rows > 0");
        let meta_buf = self.batch_meta_buf.context("batch_meta_buf missing")?;
        let mut seen = [false; MAX_METAL_SLOTS];
        for (st, ids, _) in pending.iter() {
            ensure!(
                st.slot < self.n_slots && !seen[st.slot],
                "invalid or duplicate slot {}",
                st.slot
            );
            seen[st.slot] = true;
            ensure!(
                st.prompt_len == ids.len() && st.offset <= st.prompt_len,
                "inconsistent GlimmerPrefillSlot state for slot {}",
                st.slot
            );
        }

        let mut budget = max_rows.min(self.max_prefill_wave_rows());
        let mut packed_ids: Vec<u32> = Vec::new();
        let mut rows: Vec<BatchRow> = Vec::new();
        let mut tiles: Vec<BatchTile> = Vec::new();
        let mut participants: Vec<(usize, usize)> = Vec::new(); // (pending_idx, take)
        let mut wave_rem_after: Vec<usize> = Vec::new();
        let mut finished_in_wave: Vec<(usize, usize)> = Vec::new(); // (pending_idx, packed_row)

        for (ri, (st, ids, _)) in pending.iter().enumerate() {
            if st.offset >= ids.len() || budget == 0 {
                continue;
            }
            let take = (ids.len() - st.offset).min(budget);
            let slot_row0 = packed_ids.len() as u32;
            let slot_pos = st.offset as u32;
            let swa_base = self.slot_swa_base(st.slot);
            let glob_base = self.slot_glob_base(st.slot);
            for k in 0..take {
                packed_ids.push(ids[st.offset + k]);
                let p = slot_pos + k as u32;
                rows.push(BatchRow {
                    pos: p,
                    phys_rel: p,
                    swa_base,
                    glob_base,
                });
            }
            // Prefill uses M=32 (2 tokens/TG).
            let mut local = 0usize;
            while local < take {
                let tn = (take - local).min(2) as u32;
                tiles.push(BatchTile {
                    row0: slot_row0 + local as u32,
                    tile_n: tn,
                    slot_pos,
                    slot_row0,
                    slot_n: take as u32,
                    swa_base,
                    glob_base,
                    flags: 0,
                });
                local += tn as usize;
            }
            let new_off = st.offset + take;
            let rem_after = ids.len() - new_off;
            participants.push((ri, take));
            wave_rem_after.push(rem_after);
            budget -= take;
            if rem_after == 0 {
                finished_in_wave.push((ri, packed_ids.len() - 1));
            }
        }

        if packed_ids.is_empty() {
            return Ok(GlimmerPrefillWaveResult {
                rows_processed: 0,
                draft_skipped: false,
                draft_encoded: false,
                finished: Vec::new(),
            });
        }

        self.invalidate_live_c1();

        let swa_ring = self.swa_ring as usize;
        let draft_skipped = should_skip_draft_for_wave(&wave_rem_after, swa_ring);
        let draft_encoded = self.draft.is_some() && !draft_skipped;

        let total_rows = packed_ids.len() as u32;
        let num_tiles = tiles.len() as u32;
        let inputs = self.embed_tokens(&packed_ids)?;
        let meta_words = pack_batch_meta(&rows, &[], &tiles);
        gpu.write_buf(&self.buffers[meta_buf], bytemuck::cast_slice(&meta_words))?;
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[0u32, total_rows, 0, 0]))?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;

        let trunk_end = self.steps.len() - self.head_steps;
        let h_bytes = (self.hidden * 4) as u64;
        let proj = Projection::for_rows(total_rows);
        let mut items = Vec::with_capacity(trunk_end + 64);
        push_batch_steps(
            &self.steps[..trunk_end],
            total_rows,
            num_tiles,
            BatchAttnKind::Prefill,
            proj,
            &mut items,
        );
        // Save finished rows from `norm_buf` into `x` (`buffers[1]`) BEFORE `d.encode` overwrites `norm_buf`.
        for (fi, &(_, packed_row)) in finished_in_wave.iter().enumerate() {
            items.push(Item::Copy(
                &self.buffers[self.norm_buf],
                packed_row as u64 * h_bytes,
                &self.buffers[1],
                fi as u64 * h_bytes,
                h_bytes,
            ));
        }
        if draft_encoded {
            if let Some(d) = self.draft.as_ref() {
                push_batch_steps(
                    d.encode_slice(),
                    total_rows,
                    num_tiles,
                    BatchAttnKind::Prefill,
                    proj,
                    &mut items,
                );
            }
        }
        // Pack saved finishing rows straight back into `norm_buf[0..finished_in_wave.len()]` for `batch_lm_head`.
        if !finished_in_wave.is_empty() {
            items.push(Item::Copy(
                &self.buffers[1],
                0,
                &self.buffers[self.norm_buf],
                0,
                finished_in_wave.len() as u64 * h_bytes,
            ));
        }
        gpu.run_items(&items, 1)?;

        for &(ri, take) in &participants {
            let st = &mut pending[ri].0;
            st.offset += take;
            st.oldest = st.oldest.max(st.offset.saturating_sub(swa_ring));
            if draft_skipped {
                st.draft_invalid_end = st.draft_invalid_end.max(st.offset);
            }
        }

        if self.draft.is_some() {
            self.observe_draft_tokens(gpu, &packed_ids)?;
        }

        let mut finished = Vec::with_capacity(finished_in_wave.len());
        if !finished_in_wave.is_empty() {
            let mut fin_samples: Vec<Option<(&SampleCfg, &mut Rng)>> =
                Vec::with_capacity(finished_in_wave.len());
            // Split borrows safely by iterating `pending` in order and mapping finished slots.
            let mut fin_pos_map = vec![usize::MAX; pending.len()];
            for (fi, &(ri, _)) in finished_in_wave.iter().enumerate() {
                fin_pos_map[ri] = fi;
            }
            let mut slot_samples: Vec<Option<Option<(&SampleCfg, &mut Rng)>>> =
                (0..finished_in_wave.len()).map(|_| None).collect();
            for (ri, (_, _, samp)) in pending.iter_mut().enumerate() {
                let fi = fin_pos_map[ri];
                if fi != usize::MAX {
                    slot_samples[fi] = Some(samp.as_mut().map(|(c, rng)| (*c, &mut **rng)));
                }
            }
            for s in slot_samples {
                fin_samples.push(s.unwrap());
            }
            let lookup_on = batch_lookup_enabled();
            let toks = self.eval_and_sample_batch_head(gpu, finished_in_wave.len(), &mut fin_samples)?;
            for (&(ri, _), tok) in finished_in_wave.iter().zip(toks) {
                let slot = pending[ri].0.slot;
                let oldest = pending[ri].0.oldest;
                let ids = pending[ri].1;
                if let Ok(bi) = self.sync_slot_to_bank(gpu, slot, ids, oldest, true) {
                    if bi.is_some() {
                        pending[ri].0.bank_hint = bi;
                    }
                }
                if lookup_on {
                    self.slot_lookups[slot].append(&[tok]);
                }
                finished.push((ri, tok));
            }
        }

        Ok(GlimmerPrefillWaveResult {
            rows_processed: packed_ids.len(),
            draft_skipped,
            draft_encoded,
            finished,
        })
    }

    /// Ragged multi-slot prefill across `1..=n_slots` concurrent requests.
    /// Seeds each slot from any matching full-context `bank_cache` entry (tip or `prompt_anchor`),
    /// packs remaining tokens in bounded waves via `advance_prefill_wave`, and returns
    /// `(first_tokens, cached_prefix_lens)` while advancing each slot's `&mut Rng`.
    pub fn prefill_ragged_slots(
        &mut self,
        gpu: &Gpu,
        reqs: &mut [(usize, &[u32], Option<(&SampleCfg, &mut Rng)>)],
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        self.drop_batch_decode_ahead(gpu)?;
        if reqs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        ensure!(self.n_slots > 1, "prefill_ragged_slots requires --slots > 1");
        let cap = self.slot_ctx_cap();
        let vocab = self.logits.len();
        let mut seen = [false; MAX_METAL_SLOTS];

        // Pass 1 (read-only): validate every request BEFORE mutating any GPU KV buffer or live slot-0 state.
        for &(slot, ids, _) in reqs.iter() {
            ensure!(slot < self.n_slots && !seen[slot], "invalid or duplicate slot {slot}");
            seen[slot] = true;
            ensure!(
                !ids.is_empty() && ids.len() < cap,
                "prompt len {} exceeds slot_ctx_cap {cap}",
                ids.len()
            );
            ensure!(
                ids.iter().all(|&t| (t as usize) < vocab),
                "invalid Glimmer token in prompt"
            );
        }

        let mut states = Vec::with_capacity(reqs.len());
        let mut cached_hits = Vec::with_capacity(reqs.len());
        for &(slot, ids, _) in reqs.iter() {
            let st = self.begin_prefill_slot(gpu, slot, ids)?;
            cached_hits.push(st.cached_hit);
            states.push(st);
        }

        let wave_max = self.max_prefill_wave_rows();
        let mut first_toks: Vec<Option<u32>> = vec![None; reqs.len()];
        while first_toks.iter().any(Option::is_none) {
            let mut pending: Vec<(&mut GlimmerPrefillSlot, &[u32], Option<(&SampleCfg, &mut Rng)>)> =
                states
                    .iter_mut()
                    .zip(reqs.iter_mut())
                    .map(|(st, (_, ids, samp))| {
                        (st, *ids, samp.as_mut().map(|(c, rng)| (*c, &mut **rng)))
                    })
                    .collect();
            let wave = self.advance_prefill_wave(gpu, &mut pending, wave_max)?;
            ensure!(wave.rows_processed > 0, "incremental prefill wave made no progress");
            for (ri, tok) in wave.finished {
                first_toks[ri] = Some(tok);
            }
        }

        let toks = first_toks
            .into_iter()
            .enumerate()
            .map(|(ri, opt)| opt.with_context(|| format!("missing first token for req {ri}")))
            .collect::<Result<Vec<u32>>>()?;
        Ok((toks, cached_hits))
    }

    /// Plain batched 1-token-per-slot decode step across `1..=n_slots` active slots (target + draft encode).
    pub fn step_batched_slots(
        &mut self,
        gpu: &Gpu,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &mut [Option<(&SampleCfg, &mut Rng)>],
    ) -> Result<Vec<u32>> {
        self.drop_batch_decode_ahead(gpu)?;
        let b = slot_ids.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        ensure!(self.n_slots > 1, "step_batched_slots requires --slots > 1");
        ensure!(
            toks.len() == b && positions.len() == b && samples.len() == b && b <= self.n_slots,
            "step_batched_slots length mismatch"
        );
        let meta_buf = self.batch_meta_buf.context("batch_meta_buf missing")?;
        let cap = self.slot_ctx_cap();
        let mut seen = [false; MAX_METAL_SLOTS];
        let mut rows = Vec::with_capacity(b);
        let mut tiles = Vec::with_capacity(b);
        for i in 0..b {
            let slot = slot_ids[i];
            let pos = positions[i];
            ensure!(slot < self.n_slots && !seen[slot], "invalid or duplicate slot {slot}");
            seen[slot] = true;
            ensure!(pos < cap, "slot {slot} pos {pos} >= slot_ctx_cap {cap}");
            let swa_base = self.slot_swa_base(slot);
            let glob_base = self.slot_glob_base(slot);
            rows.push(BatchRow {
                pos: pos as u32,
                phys_rel: pos as u32,
                swa_base,
                glob_base,
            });
            tiles.push(BatchTile {
                row0: i as u32,
                tile_n: 1,
                slot_pos: pos as u32,
                slot_row0: i as u32,
                slot_n: 1,
                swa_base,
                glob_base,
                flags: 0,
            });
        }
        self.invalidate_live_c1();

        let inputs = self.embed_tokens(toks)?;
        let meta_words = pack_batch_meta(&rows, &[], &tiles);
        gpu.write_buf(&self.buffers[meta_buf], bytemuck::cast_slice(&meta_words))?;
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[0u32, b as u32, 0, 0]))?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;

        let trunk_end = self.steps.len() - self.head_steps;
        let proj = Projection::for_rows(b as u32);
        let mut items = Vec::with_capacity(trunk_end + 64);
        push_batch_steps(
            &self.steps[..trunk_end],
            b as u32,
            b as u32,
            BatchAttnKind::Decode,
            proj,
            &mut items,
        );
        // Save `b` rows of `norm_buf` into `x` (`buffers[1]`) before `d.encode` overwrites `norm_buf`.
        let h_bytes = (self.hidden * 4) as u64;
        items.push(Item::Copy(
            &self.buffers[self.norm_buf],
            0,
            &self.buffers[1],
            0,
            b as u64 * h_bytes,
        ));
        if let Some(d) = self.draft.as_ref() {
            push_batch_steps(
                d.encode_slice(),
                b as u32,
                b as u32,
                BatchAttnKind::Decode,
                proj,
                &mut items,
            );
        }
        // Copy `b` saved `norm` rows back to `norm_buf` for `batch_lm_head`.
        items.push(Item::Copy(
            &self.buffers[1],
            0,
            &self.buffers[self.norm_buf],
            0,
            b as u64 * h_bytes,
        ));
        gpu.run_items(&items, 1)?;

        let out = self.eval_and_sample_batch_head(gpu, b, samples)?;
        if batch_lookup_enabled() {
            for (&slot, &tok) in slot_ids.iter().zip(&out) {
                self.slot_lookups[slot].append(&[tok]);
            }
        }
        if self.draft.is_some() {
            self.observe_draft_tokens(gpu, &out)?;
        }
        Ok(out)
    }

    pub fn can_batched_spec_with_samples(
        &self,
        slot_ids: &[usize],
        positions: &[usize],
        samples_len: usize,
    ) -> bool {
        if self.n_slots <= 1 || self.draft.is_none() || self.batch_meta_buf.is_none() {
            return false;
        }
        let b = slot_ids.len();
        if b == 0 || b > self.n_slots || positions.len() != b || samples_len != b {
            return false;
        }
        let (draft_w, tree_size) = select_batch_spec_shape(b);
        if b * draft_w > 48 || b * tree_size > 48 {
            return false;
        }
        let cap = self.slot_ctx_cap();
        let swa_ring = self.swa_ring as usize;
        let max_span = if self.ctx > WINDOW as usize {
            swa_ring.saturating_sub(WINDOW as usize - 1)
        } else {
            swa_ring
        };
        if draft_w.max(tree_size) > max_span {
            return false;
        }
        let mut seen = [false; MAX_METAL_SLOTS];
        for (&sl, &pos) in slot_ids.iter().zip(positions.iter()) {
            if sl >= self.n_slots || seen[sl] || pos + tree_size > cap {
                return false;
            }
            seen[sl] = true;
        }
        true
    }

    /// Single-wave batched DFlash-2 speculative decoding across `1..=4` concurrent slots:
    /// - 1 batched Draft propose (`B * draft_w <= 48` rows)
    /// - `B` parallel CPU calibrated trees (`B * tree_size <= 48` rows)
    /// - 1 batched Target tree verify + GPU greedy/top-64 head + batched Draft KV encode
    /// - Per-slot exact greedy or sampled verification + single-submission `OP 19` KV compaction
    pub fn step_batched_spec_slots_with_samples(
        &mut self,
        gpu: &Gpu,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &mut [Option<(&SampleCfg, &mut Rng)>],
    ) -> Result<Vec<Vec<u32>>> {
        let b = slot_ids.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        ensure!(
            toks.len() == b && self.can_batched_spec_with_samples(slot_ids, positions, samples.len()),
            "batched DFlash-2 unavailable or mismatched for b={b}"
        );
        let vocab = self.logits.len();
        ensure!(
            toks.iter().all(|&t| (t as usize) < vocab),
            "invalid Glimmer token in batched speculative step"
        );
        let meta_buf = self.batch_meta_buf.context("batch_meta_buf missing")?;
        let (draft_w, tree_size) = select_batch_spec_shape(b);
        let total_draft_rows = b * draft_w;
        let total_ver_rows = b * tree_size;

        let pending_ahead = self.pending_batch_ahead.take();
        let was_invalidated = std::mem::replace(&mut self.batch_ahead_invalidated, false);
        let ahead_hit = !was_invalidated
            && pending_ahead.as_ref().is_some_and(|p| {
                p.slot_ids == slot_ids
                    && p.positions == positions
                    && p.anchors == toks
                    && p.draft_w == draft_w
                    && !self.draft.as_ref().unwrap().shortlist_needs_reset()
            });
        self.invalidate_live_c1();

        // 1. Batched Draft propose (`B * draft_w <= 48` rows) — skip entirely on `DecodeAhead` hit!
        let (ppr, gate_buf, pairs_buf) = if ahead_hit {
            let p = pending_ahead.unwrap();
            if p.includes_head {
                gpu.wait_cmd(p.ticket)?;
            } else {
                let d_rows_u32 = total_draft_rows as u32;
                let need_obs = !p.deferred_observed.is_empty()
                    || !toks
                        .iter()
                        .all(|&t| self.draft.as_ref().unwrap().has_shortlist_token(t));
                // Ensure `batch_head_cmds[d_rows_u32]` is recorded.
                if let Some(da) = self.decode_ahead.as_mut() {
                    if !da.batch_head_cmds.contains_key(&d_rows_u32) {
                        let d = self.draft.as_ref().unwrap();
                        let d_proj = Projection::for_rows(d_rows_u32);
                        let mut items = Vec::with_capacity(8);
                        for s in d.propose_head_batch_slice() {
                            items.push(s.item_with_projection(d_rows_u32, d_proj));
                        }
                        items.push(
                            d.shortlist_step_batch_ref()
                                .item_with_projection(d_rows_u32, d_proj),
                        );
                        da.batch_head_cmds.insert(d_rows_u32, gpu.record_items(&items)?);
                    }
                }
                if !need_obs {
                    let head_tk = {
                        let head_cmd = self
                            .decode_ahead
                            .as_ref()
                            .unwrap()
                            .batch_head_cmds
                            .get(&d_rows_u32)
                            .unwrap();
                        gpu.submit_recorded_async(head_cmd)?
                    };
                    if let Err(err) = gpu.wait_cmd(p.ticket) {
                        let _ = gpu.settle_async();
                        return Err(err);
                    }
                    gpu.wait_cmd(head_tk)?;
                } else {
                    gpu.wait_cmd(p.ticket)?;
                    if !p.deferred_observed.is_empty() {
                        self.observe_draft_tokens(gpu, &p.deferred_observed)?;
                    }
                    self.observe_draft_tokens(gpu, toks)?;
                    let head_cmd = self
                        .decode_ahead
                        .as_ref()
                        .unwrap()
                        .batch_head_cmds
                        .get(&d_rows_u32)
                        .unwrap();
                    gpu.submit_recorded(head_cmd)?;
                }
            }
            let d = self.draft.as_ref().unwrap();
            (d.pairs_per_row(), d.gate_buf(), d.pairs_buf())
        } else {
            if let Some(p) = pending_ahead {
                gpu.wait_cmd(p.ticket)?;
                if !p.deferred_observed.is_empty()
                    && !self.draft.as_ref().is_some_and(|d| d.shortlist_needs_reset())
                {
                    self.observe_draft_tokens(gpu, &p.deferred_observed)?;
                }
            }
            if let Some(ref mut d) = self.draft {
                d.flush_shortlist_reset(gpu, &self.buffers, self.head_buf)?;
            }
            let bytes = self.hidden / self.emb_type.block_elems() as usize
                * self.emb_type.block_bytes() as usize;
            let emb_data = self.emb_slice();
            let mut mask_row = vec![0f32; self.hidden];
            {
                let m_start = (MASK as usize) * bytes;
                quant::dequant_row(self.emb_type, &emb_data[m_start..m_start + bytes], &mut mask_row);
            }
            let mut draft_inputs = vec![0f32; total_draft_rows * self.hidden];
            let mut d_rows = Vec::with_capacity(total_draft_rows);
            let mut d_tiles = Vec::with_capacity(b * 2);
            for i in 0..b {
                let slot = slot_ids[i];
                let pos = positions[i] as u32;
                let row0 = (i * draft_w) as u32;
                let swa_base = self.slot_swa_base(slot);
                let a_start = (toks[i] as usize) * bytes;
                let dst0 = (i * draft_w) * self.hidden;
                quant::dequant_row(
                    self.emb_type,
                    &emb_data[a_start..a_start + bytes],
                    &mut draft_inputs[dst0..dst0 + self.hidden],
                );
                for k in 1..draft_w {
                    let dst = (i * draft_w + k) * self.hidden;
                    draft_inputs[dst..dst + self.hidden].copy_from_slice(&mask_row);
                }
                for k in 0..draft_w {
                    let p = pos + k as u32;
                    d_rows.push(BatchRow {
                        pos: p,
                        phys_rel: p,
                        swa_base,
                        glob_base: 0,
                    });
                }
                // DraftAttnNaxBatch uses M=32, GQA=4 -> 8 tokens/TG.
                let mut local = 0usize;
                while local < draft_w {
                    let tn = (draft_w - local).min(8) as u32;
                    d_tiles.push(BatchTile {
                        row0: row0 + local as u32,
                        tile_n: tn,
                        slot_pos: pos,
                        slot_row0: row0,
                        slot_n: draft_w as u32,
                        swa_base,
                        glob_base: 0,
                        flags: 0,
                    });
                    local += tn as usize;
                }
            }

            let d_meta = pack_batch_meta(&d_rows, &[], &d_tiles);
            gpu.write_buf(&self.buffers[meta_buf], bytemuck::cast_slice(&d_meta))?;
            // f.flags = 3, f.n_segs = draft_w tells OP 8 dynamic conv not to cross slot boundaries!
            gpu.write_buf(
                &self.buffers[0],
                bytemuck::cast_slice(&[0u32, total_draft_rows as u32, 3u32, draft_w as u32]),
            )?;
            gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&draft_inputs))?;

            let d_num_tiles = d_tiles.len() as u32;
            let d_key = (total_draft_rows as u32, d_num_tiles);
            if !self.batch_draft_cmds.contains_key(&d_key) {
                let d = self.draft.as_ref().unwrap();
                let d_proj = Projection::for_rows(total_draft_rows as u32);
                let mut items = Vec::with_capacity(128);
                for layer in d.layers_slice() {
                    push_batch_steps(
                        layer,
                        total_draft_rows as u32,
                        d_num_tiles,
                        BatchAttnKind::Verify,
                        d_proj,
                        &mut items,
                    );
                }
                for s in d.output_slice() {
                    items.push(s.item_with_projection(total_draft_rows as u32, d_proj));
                }
                for s in d.propose_head_batch_slice() {
                    items.push(s.item_with_projection(total_draft_rows as u32, d_proj));
                }
                items.push(
                    d.shortlist_step_batch_ref()
                        .item_with_projection(total_draft_rows as u32, d_proj),
                );
                let rec = gpu.record_items(&items)?;
                self.batch_draft_cmds.insert(d_key, rec);
            }
            gpu.submit_recorded(self.batch_draft_cmds.get(&d_key).unwrap())?;
            let d = self.draft.as_ref().unwrap();
            (d.pairs_per_row(), d.gate_buf(), d.pairs_buf())
        };

        let mut all_gates = vec![0f32; total_draft_rows * RANK];
        gpu.read_buf(&self.buffers[gate_buf], bytemuck::cast_slice_mut(&mut all_gates))?;
        let mut all_pairs = vec![[0f32; 2]; total_draft_rows * ppr];
        gpu.read_buf(&self.buffers[pairs_buf], bytemuck::cast_slice_mut(&mut all_pairs))?;

        // 2. Build one calibrated tree per active slot (in parallel across CPU cores when b >= 2).
        let coupled = coupled_gumbel_enabled();
        let lookup_on = batch_lookup_enabled();
        let batch_lookup = coupled && lookup_on;
        let tree_cfg = TreeConfig::from_env();
        let d = self.draft.as_ref().unwrap();
        let slot_gumbels: Vec<Option<(f32, [u64; MAX_STEPS])>> = samples
            .iter()
            .map(|s| {
                if !coupled {
                    return None;
                }
                match s {
                    Some((cfg, rng)) if cfg.temp > 0.0 => {
                        let mut tr = (*rng).clone();
                        let keys: [u64; MAX_STEPS] = std::array::from_fn(|_| tr.next_u64());
                        Some((cfg.temp, keys))
                    }
                    _ => None,
                }
            })
            .collect();
        let slot_lookup_chains: Vec<Option<(Vec<u32>, usize)>> = slot_ids
            .iter()
            .zip(toks.iter())
            .map(|(&slot, &anchor)| {
                extract_slot_lookup_chain(&self.slot_lookups[slot], anchor, tree_size, batch_lookup)
            })
            .collect();
        let acc_greedy = self.verify_budget.acceptance(false);
        let acc_sampled = self.verify_budget.acceptance(true);
        let lookup_acc = &self.lookup_acceptance;
        let trees: Vec<_> = if b >= 2 {
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..b)
                    .map(|i| {
                        let tok = toks[i];
                        let g_slice = &all_gates[i * draft_w * RANK..(i + 1) * draft_w * RANK];
                        let p_slice = &all_pairs[(i * draft_w + 1) * ppr..(i + 1) * draft_w * ppr];
                        let cfg_ref = &tree_cfg;
                        let gk = slot_gumbels[i].as_ref();
                        let is_sampled = gk.is_some();
                        let acc_ref = if is_sampled { &acc_sampled } else { &acc_greedy };
                        let lchain = slot_lookup_chains[i].as_ref();
                        s.spawn(move || {
                            if coupled {
                                let lb = lchain.map(|(ch, mlen)| LookupBranch {
                                    chain: ch.as_slice(),
                                    match_len: *mlen,
                                    acc: lookup_acc,
                                    sampled: is_sampled,
                                });
                                d.tree_select_coupled(
                                    tok,
                                    draft_w,
                                    tree_size,
                                    ppr,
                                    g_slice,
                                    p_slice,
                                    cfg_ref,
                                    acc_ref,
                                    gk.map(|(t, k)| (*t, k)),
                                    lb.as_ref(),
                                )
                            } else {
                                d.tree_select(tok, draft_w, tree_size, ppr, g_slice, p_slice, cfg_ref)
                            }
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("tree_select thread")).collect()
            })
        } else {
            let g_slice = &all_gates[..draft_w * RANK];
            let p_slice = &all_pairs[ppr..draft_w * ppr];
            let gk = slot_gumbels[0].as_ref();
            let is_sampled = gk.is_some();
            let acc_ref = if is_sampled { &acc_sampled } else { &acc_greedy };
            let t = if coupled {
                let lb = slot_lookup_chains[0].as_ref().map(|(ch, mlen)| LookupBranch {
                    chain: ch.as_slice(),
                    match_len: *mlen,
                    acc: lookup_acc,
                    sampled: is_sampled,
                });
                d.tree_select_coupled(
                    toks[0],
                    draft_w,
                    tree_size,
                    ppr,
                    g_slice,
                    p_slice,
                    &tree_cfg,
                    acc_ref,
                    gk.map(|(t, k)| (*t, k)),
                    lb.as_ref(),
                )
            } else {
                d.tree_select(toks[0], draft_w, tree_size, ppr, g_slice, p_slice, &tree_cfg)
            };
            vec![t]
        };
        for tr in &trees {
            ensure!(tr.tokens.len() == tree_size, "unexpected batch tree size {}", tr.tokens.len());
        }

        // 3. Single batched Target tree verify + verify head + batched Draft KV encode (`B * tree_size <= 48`).
        let mut all_ver_toks = Vec::with_capacity(total_ver_rows);
        let mut v_rows = Vec::with_capacity(total_ver_rows);
        let mut v_ancs = Vec::with_capacity(total_ver_rows);
        let mut v_tiles = Vec::with_capacity(b * 8);
        for i in 0..b {
            let slot = slot_ids[i];
            let pos = positions[i] as u32;
            let row0 = (i * tree_size) as u32;
            let swa_base = self.slot_swa_base(slot);
            let glob_base = self.slot_glob_base(slot);
            let tr = &trees[i];
            for k in 0..tree_size {
                all_ver_toks.push(tr.tokens[k]);
                v_rows.push(BatchRow {
                    pos: pos + tr.depths[k],
                    phys_rel: pos + k as u32,
                    swa_base,
                    glob_base,
                });
                v_ancs.push(tr.anc_masks[k]);
            }
            // TargetAttnNaxBatch verify uses M=32, GQA=16 -> 2 tokens/TG.
            let mut local = 0usize;
            while local < tree_size {
                let tn = (tree_size - local).min(2) as u32;
                v_tiles.push(BatchTile {
                    row0: row0 + local as u32,
                    tile_n: tn,
                    slot_pos: pos,
                    slot_row0: row0,
                    slot_n: tree_size as u32,
                    swa_base,
                    glob_base,
                    flags: 2,
                });
                local += tn as usize;
            }
        }

        let all_greedy = samples.iter().all(|s| s.as_ref().is_none_or(|(c, _)| c.temp <= 0.0));
        let mode = if all_greedy {
            VerifyMode::Greedy
        } else {
            VerifyMode::Sampled
        };

        let ver_inputs = self.embed_tokens(&all_ver_toks)?;
        let v_meta = pack_batch_meta(&v_rows, &v_ancs, &v_tiles);
        gpu.write_buf(&self.buffers[meta_buf], bytemuck::cast_slice(&v_meta))?;
        gpu.write_buf(
            &self.buffers[0],
            bytemuck::cast_slice(&[0u32, total_ver_rows as u32, 0, 0]),
        )?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&ver_inputs))?;

        let trunk_end = self.steps.len() - self.head_steps;
        let v_num_tiles = v_tiles.len() as u32;
        let mode_id: u8 = if mode == VerifyMode::Greedy { 0 } else { 1 };
        let any_pp = samples
            .iter()
            .any(|s| s.as_ref().is_some_and(|(c, _)| c.has_presence_penalty()));
        let can_gpu_vc = self.use_decode_ahead() && (all_greedy || coupled) && !any_pp;

        if can_gpu_vc {
            let mut lanes_in = Vec::with_capacity(b);
            let mut cfgs = Vec::with_capacity(b);
            for i in 0..b {
                let slot = slot_ids[i];
                let mut lane = crate::spec_gpu::SpecLaneIn::default();
                lane.row_offset = (i * tree_size) as u32;
                lane.set_tree(&trees[i].tokens, &trees[i].parents);
                lane.max_retained = tree_size as u32;
                if all_greedy {
                    lane.input_mode = crate::spec_gpu::SPEC_INPUT_WINNERS;
                } else {
                    lane.input_mode = crate::spec_gpu::SPEC_INPUT_TOP64;
                    if let Some((cfg, rng)) = samples[i].as_ref() {
                        if cfg.temp > 0.0 {
                            lane.set_sample_cfg(cfg);
                            lane.fill_rng_keys(rng);
                        } else {
                            lane.set_sample_cfg(&SampleCfg::greedy());
                        }
                    } else {
                        lane.set_sample_cfg(&SampleCfg::greedy());
                    }
                }
                lanes_in.push(lane);
                cfgs.push(super::DecodeAheadLaneCfg {
                    start_pos: positions[i] as u32,
                    swa_base: self.slot_swa_base(slot),
                    swa_ring: self.swa_ring,
                    glob_base: self.slot_glob_base(slot),
                    glob_ring: self.slot_glob_ring(slot),
                    draft_w: draft_w as u32,
                    max_ver_n: tree_size as u32,
                    pad0: 0,
                });
            }

            let cap = self.slot_ctx_cap();
            let swa_ring_us = self.swa_ring as usize;
            let max_span = if self.ctx > WINDOW as usize {
                swa_ring_us.saturating_sub(WINDOW as usize - 1)
            } else {
                swa_ring_us
            };
            let draft_ahead_env = !matches!(
                std::env::var("LUNATIC_GLIMMER_DRAFT_AHEAD").ok().as_deref(),
                Some("0" | "false" | "off")
            );
            let can_queue_tail = draft_ahead_env
                && (tree_size + draft_w <= max_span)
                && positions.iter().all(|&pos| pos + tree_size + draft_w <= cap)
                && !self.draft.as_ref().unwrap().shortlist_needs_reset();

            let vc_key = (total_ver_rows as u32, v_num_tiles, mode_id, b as u32);
            let d_num_tiles = (b * draft_w.div_ceil(8)) as u32;
            let tail_key = (b as u32, draft_w as u32, d_num_tiles);
            let hidden_u32 = self.hidden as u32;
            let vocab_u32 = vocab as u32;
            {
                let da = self.decode_ahead.as_mut().unwrap();
                if !da.batch_verify_commit.contains_key(&vc_key) {
                    let d = self.draft.as_ref().unwrap();
                    let v_proj = Projection::for_rows(total_ver_rows as u32);
                    let spec_push = crate::spec_gpu::SpecVerifierGpu::push_bytes(b as u32);
                    let op25_push: [u32; 8] = [b as u32, 1, 0, 0, 0, 0, 0, 0];
                    let mut items = Vec::with_capacity(trunk_end + self.compact_kv_pipes.len() + 68);
                    push_batch_steps(
                        &self.steps[..trunk_end],
                        total_ver_rows as u32,
                        v_num_tiles,
                        BatchAttnKind::Verify,
                        v_proj,
                        &mut items,
                    );
                    for s in d.verify_head_slice(mode) {
                        items.push(s.item_with_projection(total_ver_rows as u32, v_proj));
                    }
                    push_batch_steps(
                        d.encode_slice(),
                        total_ver_rows as u32,
                        v_num_tiles,
                        BatchAttnKind::Verify,
                        v_proj,
                        &mut items,
                    );
                    items.push(da.verifier.item(&spec_push, b as u32, true));
                    items.push(Item::Dispatch2(
                        &da.commit_prep_pipe,
                        bytemuck::cast_slice(&op25_push),
                        1,
                        1,
                        true,
                    ));
                    for (ci, (pipe, params, gx, _)) in self.compact_kv_pipes.iter().enumerate() {
                        items.push(Item::Dispatch2(
                            pipe,
                            bytemuck::cast_slice(params),
                            *gx,
                            b as u32,
                            ci == 0,
                        ));
                    }
                    da.batch_verify_commit.insert(vc_key, gpu.record_items(&items)?);
                }
                if can_queue_tail && !da.batch_tail_cmds.contains_key(&tail_key) {
                    let d = self.draft.as_ref().unwrap();
                    let d_proj = Projection::for_rows(total_draft_rows as u32);
                    let gx_prep = (hidden_u32 / 4).div_ceil(256);
                    let op26_push: [u32; 8] = [
                        hidden_u32,
                        vocab_u32,
                        b as u32,
                        1,
                        da.emb_row_bytes,
                        draft_w as u32,
                        0,
                        0,
                    ];
                    let mut items = Vec::with_capacity(132);
                    items.push(Item::Dispatch2(
                        &da.draft_prep_pipe,
                        bytemuck::cast_slice(&op26_push),
                        gx_prep,
                        total_draft_rows as u32,
                        true,
                    ));
                    let after_prep = items.len();
                    for layer in d.layers_slice() {
                        push_batch_steps(
                            layer,
                            total_draft_rows as u32,
                            d_num_tiles,
                            BatchAttnKind::Verify,
                            d_proj,
                            &mut items,
                        );
                    }
                    if let Some(first_layer_item) = items.get_mut(after_prep) {
                        super::force_item_barrier(first_layer_item);
                    }
                    for s in d.output_slice() {
                        items.push(s.item_with_projection(total_draft_rows as u32, d_proj));
                    }
                    if da.tail_includes_head {
                        for s in d.propose_head_batch_slice() {
                            items.push(s.item_with_projection(total_draft_rows as u32, d_proj));
                        }
                        items.push(
                            d.shortlist_step_batch_ref()
                                .item_with_projection(total_draft_rows as u32, d_proj),
                        );
                    }
                    da.batch_tail_cmds.insert(tail_key, gpu.record_items(&items)?);
                }
            }

            let (main_tk, tail_tk, tail_inc_head) = {
                let da = self.decode_ahead.as_ref().unwrap();
                da.verifier.write_lanes(gpu, &lanes_in)?;
                gpu.write_buf_at(&da.cfg_buf, 0, bytemuck::cast_slice(&cfgs))?;
                let vc_cmd = da.batch_verify_commit.get(&vc_key).unwrap();
                let main_tk = gpu.submit_recorded_async(vc_cmd)?;
                let tail_tk = if can_queue_tail {
                    let tail_cmd = da.batch_tail_cmds.get(&tail_key).unwrap();
                    match gpu.submit_recorded_async(tail_cmd) {
                        Ok(tk) => Some(tk),
                        Err(err) => {
                            let _ = gpu.settle_async();
                            return Err(err);
                        }
                    }
                } else {
                    None
                };
                (main_tk, tail_tk, da.tail_includes_head)
            };

            if let Err(err) = gpu.wait_cmd(main_tk) {
                let _ = gpu.settle_async();
                return Err(err);
            }
            let outs = match self.decode_ahead.as_ref().unwrap().verifier.read_outputs(gpu, b) {
                Ok(v) => v,
                Err(err) => {
                    let _ = gpu.settle_async();
                    return Err(err);
                }
            };

            let mut out_tokens: Vec<Vec<u32>> = Vec::with_capacity(b);
            let mut observed: Vec<u32> = Vec::with_capacity(total_ver_rows);
            let mut total_acc = 0usize;
            let mut budget_lanes: Vec<(bool, Vec<BudgetLabel>)> = Vec::with_capacity(b);
            let mut next_positions = Vec::with_capacity(b);
            let mut next_anchors = Vec::with_capacity(b);

            for (i, (out, samp)) in outs.iter().zip(samples.iter_mut()).enumerate() {
                let emitted = out.retained_count as usize;
                let accepted = out.accepted_count as usize;
                let last = out.next_anchor;
                let lane_sampled = matches!(samp, Some((cfg, _)) if sample::is_sampled_temp_f32(cfg.temp));
                if let Some((cfg, rng)) = samp.as_mut() {
                    if sample::is_sampled_temp_f32(cfg.temp) {
                        for _ in 0..emitted {
                            rng.next_u64();
                        }
                    }
                }
                let produced = out.output_tokens[..emitted].to_vec();
                let path_us: Vec<usize> = out.retained_rows[..emitted]
                    .iter()
                    .map(|&r| r as usize)
                    .collect();
                if coupled {
                    let (active, p8) = trees[i].active_len_and_parents_u8();
                    let labels = VerifyBudget::tree_labels(
                        &trees[i].tokens[..active],
                        &p8[..active],
                        &trees[i].raw_probs[..active],
                        &trees[i].caps[..active],
                        &path_us[1..emitted],
                        last,
                    );
                    budget_lanes.push((lane_sampled, labels));
                    if let Some((ref ch, mlen)) = slot_lookup_chains[i] {
                        let _ = observe_batch_lookup_outcome(
                            &mut self.lookup_acceptance,
                            lane_sampled,
                            mlen,
                            ch,
                            &trees[i],
                            &path_us[1..emitted],
                            last,
                        );
                    }
                }
                if lookup_on {
                    self.slot_lookups[slot_ids[i]].append(&produced);
                }
                total_acc += accepted;
                observed.extend_from_slice(&produced);
                next_positions.push(positions[i] + emitted);
                next_anchors.push(last);
                out_tokens.push(produced);
            }
            if !budget_lanes.is_empty() {
                let refs: Vec<(bool, &[BudgetLabel])> = budget_lanes
                    .iter()
                    .map(|(s, v)| (*s, v.as_slice()))
                    .collect();
                self.verify_budget.observe(&refs);
            }
            let has_dyn_sl = if let Some(ref mut d) = self.draft {
                d.add_batch_stats(b, total_acc, b * (tree_size - 1));
                d.has_dynamic_shortlist()
            } else {
                false
            };
            if let Some(t_tk) = tail_tk {
                self.pending_batch_ahead = Some(super::PendingBatchAhead {
                    ticket: t_tk,
                    slot_ids: slot_ids.to_vec(),
                    positions: next_positions,
                    anchors: next_anchors,
                    draft_w,
                    includes_head: tail_inc_head,
                    deferred_observed: if has_dyn_sl { observed } else { Vec::new() },
                });
            } else {
                self.observe_draft_tokens(gpu, &observed)?;
            }
            return Ok(out_tokens);
        }

        let v_key = (total_ver_rows as u32, v_num_tiles, mode_id);
        let (winners_buf, top64_buf_idx) = {
            if !self.batch_verify_cmds.contains_key(&v_key) {
                let d = self.draft.as_ref().unwrap();
                let v_proj = Projection::for_rows(total_ver_rows as u32);
                let mut items = Vec::with_capacity(trunk_end + 64);
                push_batch_steps(
                    &self.steps[..trunk_end],
                    total_ver_rows as u32,
                    v_num_tiles,
                    BatchAttnKind::Verify,
                    v_proj,
                    &mut items,
                );
                // Verify head runs BEFORE d.encode (which overwrites norm_buf).
                for s in d.verify_head_slice(mode) {
                    items.push(s.item_with_projection(total_ver_rows as u32, v_proj));
                }
                push_batch_steps(
                    d.encode_slice(),
                    total_ver_rows as u32,
                    v_num_tiles,
                    BatchAttnKind::Verify,
                    v_proj,
                    &mut items,
                );
                let rec = gpu.record_items(&items)?;
                self.batch_verify_cmds.insert(v_key, rec);
            }
            gpu.submit_recorded(self.batch_verify_cmds.get(&v_key).unwrap())?;
            let d = self.draft.as_ref().unwrap();
            (d.winners_buf(), d.top64_buf())
        };

        // 4. Verify each slot's tree and compact any non-contiguous accepted KV paths.
        let mut out_tokens: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut observed: Vec<u32> = Vec::with_capacity(total_ver_rows);
        let mut compact_jobs: Vec<(usize, usize, Vec<usize>, usize)> = Vec::new();
        let mut total_acc = 0usize;

        let mut budget_lanes: Vec<(bool, Vec<BudgetLabel>)> = Vec::with_capacity(b);

        if all_greedy {
            let mut winners = vec![0u32; total_ver_rows];
            gpu.read_buf(&self.buffers[winners_buf], bytemuck::cast_slice_mut(&mut winners))?;
            for i in 0..b {
                let row0 = i * tree_size;
                let mut produced = Vec::with_capacity(tree_size);
                let (path, emitted, accepted, last, _stop) = verify_tree_greedy(
                    &trees[i],
                    |k| Ok(winners[row0 + k]),
                    &mut |tok| {
                        produced.push(tok);
                        true
                    },
                )?;
                if coupled {
                    let (active, p8) = trees[i].active_len_and_parents_u8();
                    let labels = VerifyBudget::tree_labels(
                        &trees[i].tokens[..active],
                        &p8[..active],
                        &trees[i].raw_probs[..active],
                        &trees[i].caps[..active],
                        &path[1..emitted],
                        last,
                    );
                    budget_lanes.push((false, labels));
                    if let Some((ref ch, mlen)) = slot_lookup_chains[i] {
                        let _ = observe_batch_lookup_outcome(
                            &mut self.lookup_acceptance,
                            false,
                            mlen,
                            ch,
                            &trees[i],
                            &path[1..emitted],
                            last,
                        );
                    }
                }
                if lookup_on {
                    self.slot_lookups[slot_ids[i]].append(&produced);
                }
                total_acc += accepted;
                observed.extend_from_slice(&produced);
                compact_jobs.push((slot_ids[i], positions[i], path[..emitted].to_vec(), emitted));
                out_tokens.push(produced);
            }
        } else {
            // `sample::sample` unconditionally caps `top_k` at `MAX_K = 64` (matching c=1),
            // so GPU `OP 22`/`OP 23` exact top-64 handles all sampled and mixed greedy+sampled waves.
            let mut top64 = vec![TopPair::default(); total_ver_rows * TOP64];
            gpu.read_buf(&self.buffers[top64_buf_idx], bytemuck::cast_slice_mut(&mut top64))?;
            for (i, samp) in samples.iter_mut().enumerate() {
                let row0 = i * tree_size;
                let slice = &top64[row0 * TOP64..(row0 + tree_size) * TOP64];
                let mut produced = Vec::with_capacity(tree_size);
                let lane_sampled = matches!(samp, Some((cfg, _)) if cfg.temp > 0.0);
                let (path, emitted, accepted, last, _stop) = match samp {
                    Some((cfg, rng)) if cfg.temp > 0.0 => {
                        if coupled {
                            verify_tree_gumbel_top64(&trees[i], slice, cfg, rng, &mut |tok| {
                                produced.push(tok);
                                true
                            })?
                        } else {
                            verify_tree_sampled_top64(&trees[i], slice, cfg, rng, &mut |tok| {
                                produced.push(tok);
                                true
                            })?
                        }
                    }
                    _ => verify_tree_greedy(
                        &trees[i],
                        |k| {
                            let p = slice[k * TOP64];
                            Ok(if p.val.is_finite() && (p.id as usize) < vocab { p.id } else { 0 })
                        },
                        &mut |tok| {
                            produced.push(tok);
                            true
                        },
                    )?,
                };
                if coupled {
                    let (active, p8) = trees[i].active_len_and_parents_u8();
                    let labels = VerifyBudget::tree_labels(
                        &trees[i].tokens[..active],
                        &p8[..active],
                        &trees[i].raw_probs[..active],
                        &trees[i].caps[..active],
                        &path[1..emitted],
                        last,
                    );
                    budget_lanes.push((lane_sampled, labels));
                    if let Some((ref ch, mlen)) = slot_lookup_chains[i] {
                        let _ = observe_batch_lookup_outcome(
                            &mut self.lookup_acceptance,
                            lane_sampled,
                            mlen,
                            ch,
                            &trees[i],
                            &path[1..emitted],
                            last,
                        );
                    }
                }
                if lookup_on {
                    self.slot_lookups[slot_ids[i]].append(&produced);
                }
                total_acc += accepted;
                observed.extend_from_slice(&produced);
                compact_jobs.push((slot_ids[i], positions[i], path[..emitted].to_vec(), emitted));
                out_tokens.push(produced);
            }
        }
        if !budget_lanes.is_empty() {
            let refs: Vec<(bool, &[BudgetLabel])> = budget_lanes
                .iter()
                .map(|(s, v)| (*s, v.as_slice()))
                .collect();
            self.verify_budget.observe(&refs);
        }

        self.compact_tree_kv_batch(gpu, &compact_jobs)?;

        if let Some(ref mut d) = self.draft {
            d.add_batch_stats(b, total_acc, b * (tree_size - 1));
        }
        self.observe_draft_tokens(gpu, &observed)?;
        Ok(out_tokens)
    }
}
