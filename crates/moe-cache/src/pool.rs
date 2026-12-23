//! Shared format-class `ExpertSlotPool`: `W-TinyLFU` 4-bit Count-Min Sketch admission,
//! `20%/80%` Window/Protected segmentation, cost-weighted `GDSF` victim selection,
//! and pin-generation lock safety across active & lookahead layers.

use anyhow::{bail, Result};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PoolClassKey {
    pub bundle_stride: u64,
    pub sub_offs: [u32; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub phys_layer: u32,
    pub eid: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Segment {
    Free,
    Window,
    Protected,
}

#[derive(Clone, Copy, Debug)]
struct SlotMeta {
    owner: Option<ExpertKey>,
    seg: Segment,
    last_touch_tick: u64,
    pinned_gen: u64,
    reservation: u64,
    prior_score: f32,
    mass_ema: f32,
    bundle_kib: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotMiss {
    pub phys_layer: u32,
    pub eid: u16,
    pub slot_id: u32,
    pub file_off: u64,
    pub evicted: Option<ExpertKey>,
}

#[derive(Clone, Debug)]
pub struct ResolvedLayer {
    /// Physical `slot_id` (`0..total_slots`) corresponding 1:1 with the input `req_eids` slice.
    pub slot_ids: Vec<u32>,
    /// Uncached experts assigned to freshly-allocated/evicted slots, sorted by ascending `file_off` (LBA).
    pub misses: Vec<SlotMiss>,
    pub hits: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PoolStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetch_hits: u64,
    pub bytes_read: u64,
}

impl PoolStats {
    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            1.0
        } else {
            self.hits as f64 / tot as f64
        }
    }
}

/// 4-row x `width` 4-bit saturating Count-Min Sketch with periodic halving (`W-TinyLFU` frequency oracle).
struct TinyLfuSketch {
    width_mask: usize,
    /// Packed 2 nibbles/byte across 4 rows: `4 * (width / 2)` bytes.
    rows: [Vec<u8>; 4],
    additions: u32,
    reset_threshold: u32,
}

impl TinyLfuSketch {
    fn new(capacity_slots: usize) -> Self {
        let w = (capacity_slots.max(256) * 4).next_power_of_two().min(65_536);
        let half = w / 2;
        Self {
            width_mask: w - 1,
            rows: [vec![0; half], vec![0; half], vec![0; half], vec![0; half]],
            additions: 0,
            reset_threshold: (capacity_slots.max(256) as u32).saturating_mul(10),
        }
    }

    #[inline]
    fn hash_key(k: ExpertKey, seed: u64) -> usize {
        let mut x = ((k.phys_layer as u64) << 16) | (k.eid as u64);
        x ^= seed;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x as usize
    }

    fn get_nibble(&self, row: usize, idx: usize) -> u8 {
        let b = self.rows[row][idx >> 1];
        if (idx & 1) == 0 { b & 0x0F } else { b >> 4 }
    }

    fn inc_nibble(&mut self, row: usize, idx: usize) -> u8 {
        let cell = &mut self.rows[row][idx >> 1];
        let cur = if (idx & 1) == 0 { *cell & 0x0F } else { *cell >> 4 };
        if cur < 15 {
            let next = cur + 1;
            if (idx & 1) == 0 {
                *cell = (*cell & 0xF0) | next;
            } else {
                *cell = (*cell & 0x0F) | (next << 4);
            }
            next
        } else {
            15
        }
    }

    fn record(&mut self, k: ExpertKey) {
        const SEEDS: [u64; 4] = [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344];
        let mut added = false;
        for (r, &s) in SEEDS.iter().enumerate() {
            let idx = Self::hash_key(k, s) & self.width_mask;
            if self.inc_nibble(r, idx) < 15 {
                added = true;
            }
        }
        if added {
            self.additions += 1;
            if self.additions >= self.reset_threshold {
                self.halve();
            }
        }
    }

    fn estimate(&self, k: ExpertKey) -> u8 {
        const SEEDS: [u64; 4] = [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344];
        let mut min_c = 15u8;
        for (r, &s) in SEEDS.iter().enumerate() {
            let idx = Self::hash_key(k, s) & self.width_mask;
            min_c = min_c.min(self.get_nibble(r, idx));
        }
        min_c
    }

    fn halve(&mut self) {
        for r in &mut self.rows {
            for b in r.iter_mut() {
                *b = (*b >> 1) & 0x77;
            }
        }
        self.additions >>= 1;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PoolConfig {
    pub total_slots: u32,
    pub bundle_stride: u64,
}

pub struct ExpertSlotPool {
    total_slots: u32,
    bundle_stride: u64,
    protected_cap: usize,
    protected_count: usize,
    slots: Vec<SlotMeta>,
    free_list: Vec<u32>,
    map: HashMap<ExpertKey, u32>,
    sketch: TinyLfuSketch,
    tick: u64,
    cur_gen: u64,
    pub stats: PoolStats,
}

impl ExpertSlotPool {
    pub fn new(cfg: PoolConfig) -> Self {
        assert!(cfg.total_slots > 0 && cfg.total_slots <= 65_535, "slot pool count must fit u16 (1..=65535)");
        let n = cfg.total_slots as usize;
        let protected_cap = ((n * 4) / 5).max(1).min(n.saturating_sub(1).max(1));
        let mut free_list: Vec<u32> = (0..cfg.total_slots).rev().collect();
        free_list.shrink_to_fit();
        Self {
            total_slots: cfg.total_slots,
            bundle_stride: cfg.bundle_stride,
            protected_cap,
            protected_count: 0,
            slots: vec![
                SlotMeta {
                    owner: None,
                    seg: Segment::Free,
                    last_touch_tick: 0,
                    pinned_gen: 0,
                    reservation: 0,
                    prior_score: 0.0,
                    mass_ema: 0.125,
                    bundle_kib: ((cfg.bundle_stride >> 10) as u32).max(1),
                };
                n
            ],
            free_list,
            map: HashMap::with_capacity(n * 2),
            sketch: TinyLfuSketch::new(n),
            tick: 1,
            cur_gen: 1,
            stats: PoolStats::default(),
        }
    }

    pub fn total_slots(&self) -> u32 {
        self.total_slots
    }

    pub fn bundle_stride(&self) -> u64 {
        self.bundle_stride
    }

    pub fn resident_count(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn lookup_only(&self, phys_layer: u32, eid: u16) -> Option<u32> {
        self.map.get(&ExpertKey { phys_layer, eid }).copied()
    }

    /// Advance the pin generation before resolving a new layer (slots pinned at `>= cur_gen` cannot be evicted).
    pub fn advance_generation(&mut self) -> u64 {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        self.cur_gen
    }

    pub fn reservation(&self, slot: u32) -> u64 {
        self.slots[slot as usize].reservation
    }

    pub fn current_generation(&self) -> u64 {
        self.cur_gen
    }

    /// Seed warm-start slots directly into the Protected segment (up to `protected_cap`), returning
    /// `(slot_id, phys_layer, eid)` assignments ready for LBA-sorted sequential prewarming.
    pub fn seed_warm_experts(&mut self, warm: &[(u32, u16, f32, u32)]) -> Vec<(u32, u32, u16)> {
        let mut out = Vec::with_capacity(warm.len().min(self.total_slots as usize));
        for &(phys_layer, eid, prior_score, bundle_kib) in warm {
            let key = ExpertKey { phys_layer, eid };
            if self.map.contains_key(&key) {
                continue;
            }
            let Some(slot_id) = self.free_list.pop() else {
                break;
            };
            self.tick += 1;
            let seg = if self.protected_count < self.protected_cap {
                self.protected_count += 1;
                Segment::Protected
            } else {
                Segment::Window
            };
            self.slots[slot_id as usize] = SlotMeta {
                owner: Some(key),
                seg,
                last_touch_tick: self.tick,
                pinned_gen: 0,
                reservation: self.tick,
                prior_score: prior_score.max(0.0),
                mass_ema: 0.25,
                bundle_kib: bundle_kib.max(1),
            };
            self.map.insert(key, slot_id);
            self.sketch.record(key);
            out.push((slot_id, phys_layer, eid));
        }
        out
    }

    #[inline]
    fn gdsf_keep_score(&self, slot_idx: usize) -> f32 {
        let m = &self.slots[slot_idx];
        let Some(k) = m.owner else {
            return -1.0;
        };
        let freq = self.sketch.estimate(k) as f32;
        // `self.tick` advances once per expert touch (~320 touches/token on a 40-layer top-8 MoE),
        // so `0.0001 * age` gives a ~30-token recency window and decays unused startup priors cleanly!
        let age = (self.tick.saturating_sub(m.last_touch_tick)) as f32;
        let recency_bonus = 4.0 / (1.0 + 0.0001 * age);
        let prior_decay = 0.15 * m.prior_score.sqrt() / (1.0 + 0.00005 * age);
        let seg_mult = if m.seg == Segment::Protected { 1.20 } else { 1.0 };
        (freq + recency_bonus + prior_decay)
            * (0.5 + m.mass_ema)
            * (m.bundle_kib as f32)
            * seg_mult
    }

    fn demote_coldest_protected(&mut self) {
        let mut worst: Option<(usize, f32)> = None;
        for (idx, m) in self.slots.iter().enumerate() {
            if m.seg == Segment::Protected && m.pinned_gen < self.cur_gen {
                let sc = self.gdsf_keep_score(idx);
                if worst.map_or(true, |(_, w)| sc < w) {
                    worst = Some((idx, sc));
                }
            }
        }
        if let Some((idx, _)) = worst {
            self.slots[idx].seg = Segment::Window;
            self.protected_count = self.protected_count.saturating_sub(1);
        }
    }

    fn alloc_slot_for<G>(
        &mut self,
        incoming: ExpertKey,
        allow_protected_evict: bool,
        is_slot_evictable: &G,
    ) -> Result<(u32, Option<ExpertKey>)>
    where
        G: Fn(u32) -> bool,
    {
        if let Some(s) = self.free_list.pop() {
            return Ok((s, None));
        }
        // Prefer evicting the lowest-GDSF unpinned Window entry; if Window has no unpinned entry
        // (or incoming's TinyLFU estimate beats the coldest Protected victim), consider Protected.
        let mut worst_win: Option<(usize, f32)> = None;
        let mut worst_prot: Option<(usize, f32)> = None;
        for (idx, m) in self.slots.iter().enumerate() {
            if m.pinned_gen >= self.cur_gen || !is_slot_evictable(idx as u32) {
                continue;
            }
            let sc = self.gdsf_keep_score(idx);
            match m.seg {
                Segment::Free => return Ok((idx as u32, None)),
                Segment::Window => {
                    if worst_win.map_or(true, |(_, w)| sc < w) {
                        worst_win = Some((idx, sc));
                    }
                }
                Segment::Protected if allow_protected_evict => {
                    if worst_prot.map_or(true, |(_, w)| sc < w) {
                        worst_prot = Some((idx, sc));
                    }
                }
                Segment::Protected => {}
            }
        }

        let victim_idx = match (worst_win, worst_prot) {
            (Some((_wi, w_sc)), Some((pi, p_sc))) if allow_protected_evict && p_sc < w_sc => pi,
            (Some((wi, _)), _) => wi,
            (None, Some((pi, _))) => pi,
            (None, None) => {
                let _ = incoming;
                bail!(
                    "ExpertSlotPool exhausted: all {} slots are pinned or in-flight at generation >= {}",
                    self.total_slots,
                    self.cur_gen
                );
            }
        };

        let evicted = self.slots[victim_idx].owner.take();
        if let Some(old_key) = evicted {
            self.map.remove(&old_key);
        }
        if self.slots[victim_idx].seg == Segment::Protected {
            self.protected_count = self.protected_count.saturating_sub(1);
        }
        self.slots[victim_idx].seg = Segment::Free;
        Ok((victim_idx as u32, evicted))
    }

    /// Resolve a decode / speculative-verify layer's active experts `(logical_eid, router_weight)`
    /// into physical `slot_id`s, pinning all touched slots at `pin_gen` (`>= cur_gen`) and returning
    /// LBA-sorted `SlotMiss` transfers for any non-resident experts.
    pub fn resolve_layer<F>(
        &mut self,
        phys_layer: u32,
        req_eids: &[(u16, f32)],
        bundle_kib: u32,
        pin_gen: u64,
        is_bulk_prefill: bool,
        file_off_of: F,
    ) -> Result<ResolvedLayer>
    where
        F: Fn(u16) -> u64,
    {
        self.resolve_layer_guarded(
            phys_layer,
            req_eids,
            bundle_kib,
            pin_gen,
            is_bulk_prefill,
            file_off_of,
            |_| true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_layer_guarded<F, G>(
        &mut self,
        phys_layer: u32,
        req_eids: &[(u16, f32)],
        bundle_kib: u32,
        pin_gen: u64,
        is_bulk_prefill: bool,
        file_off_of: F,
        is_slot_evictable: G,
    ) -> Result<ResolvedLayer>
    where
        F: Fn(u16) -> u64,
        G: Fn(u32) -> bool,
    {
        let eff_pin = pin_gen.max(self.cur_gen);
        let mut slot_ids = Vec::with_capacity(req_eids.len());
        let mut misses = Vec::new();
        let mut hits = 0u32;

        // Reject an unsatisfiable batch before changing ownership, pins or statistics.
        if self.free_list.len() < req_eids.len() {
            let mut missing = Vec::new();
            for &(eid, _) in req_eids {
                if self.lookup_only(phys_layer, eid).is_none() && !missing.contains(&eid) {
                    missing.push(eid);
                }
            }
            let needed = missing.len().saturating_sub(self.free_list.len());
            if needed > 0 {
                let victims = self.slots.iter().enumerate().filter(|(i, m)| {
                    m.pinned_gen < self.cur_gen && m.owner.is_some_and(|k| {
                        k.phys_layer != phys_layer || !req_eids.iter().any(|&(id, _)| id == k.eid)
                    }) && is_slot_evictable(*i as u32)
                }).take(needed).count();
                if victims < needed {
                    bail!("ExpertSlotPool exhausted: need {needed} eligible victims, found {victims}");
                }
            }
        }

        // First pass: pin ALL already-resident hits BEFORE choosing any eviction victims
        // so an expert requested at index `j > i` in the same batch is NEVER evicted by a miss at `i`!
        let mut hit_slots: Vec<Option<u32>> = Vec::with_capacity(req_eids.len());
        for &(eid, rw) in req_eids {
            let key = ExpertKey { phys_layer, eid };
            if let Some(&sid) = self.map.get(&key) {
                self.tick += 1;
                let sm = &mut self.slots[sid as usize];
                sm.last_touch_tick = self.tick;
                sm.pinned_gen = sm.pinned_gen.max(eff_pin);
                sm.mass_ema = 0.9 * sm.mass_ema + 0.1 * rw.clamp(0.0, 1.0);
                if !is_bulk_prefill {
                    self.sketch.record(key);
                    if sm.seg == Segment::Window {
                        if self.protected_count >= self.protected_cap {
                            self.demote_coldest_protected();
                        }
                        if self.protected_count < self.protected_cap {
                            self.slots[sid as usize].seg = Segment::Protected;
                            self.protected_count += 1;
                        }
                    }
                }
                hit_slots.push(Some(sid));
            } else {
                hit_slots.push(None);
            }
        }

        // Second pass: allocate slots for unique misses (deduplicating repeated `eid`s within `req_eids`).
        for (idx, &(eid, rw)) in req_eids.iter().enumerate() {
            if let Some(sid) = hit_slots[idx] {
                slot_ids.push(sid);
                hits += 1;
                self.stats.hits += 1;
                continue;
            }
            let key = ExpertKey { phys_layer, eid };
            // Check if an earlier index in this very batch already allocated a slot for `key`!
            if let Some(&sid) = self.map.get(&key) {
                slot_ids.push(sid);
                hits += 1;
                self.stats.hits += 1;
                continue;
            }
            if !is_bulk_prefill {
                self.sketch.record(key);
            }
            // Scan resistance: bulk prefill attempts Window-only eviction first, falling back to Protected only if needed.
            let (sid, evicted) = match self.alloc_slot_for(key, !is_bulk_prefill, &is_slot_evictable) {
                Ok(s) => s,
                Err(_) if is_bulk_prefill => self.alloc_slot_for(key, true, &is_slot_evictable)?,
                Err(e) => return Err(e),
            };
            self.tick += 1;
            self.slots[sid as usize] = SlotMeta {
                owner: Some(key),
                seg: Segment::Window,
                last_touch_tick: self.tick,
                pinned_gen: eff_pin,
                reservation: self.tick,
                prior_score: 0.0,
                mass_ema: rw.clamp(0.01, 1.0),
                bundle_kib: bundle_kib.max(1),
            };
            self.map.insert(key, sid);
            slot_ids.push(sid);
            self.stats.misses += 1;
            self.stats.bytes_read += self.bundle_stride;
            misses.push(SlotMiss {
                phys_layer,
                eid,
                slot_id: sid,
                file_off: file_off_of(eid),
                evicted,
            });
        }

        misses.sort_unstable_by_key(|m| m.file_off);
        Ok(ResolvedLayer { slot_ids, misses, hits })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_pending_demand_joins_prediction_without_recycling_its_writer() {
        let mut pool = ExpertSlotPool::new(PoolConfig { total_slots: 5, bundle_stride: 16384 });
        let prediction = pool.resolve_layer(1, &[(7, 1.)], 16, 1, true, |_| 0).unwrap();
        let slot = prediction.slot_ids[0];
        let epoch = pool.reservation(slot);
        let generation = pool.advance_generation();
        let full = [(1, 1.), (2, 1.), (3, 1.), (4, 1.)];
        let demand = pool.resolve_layer_guarded(0, &full, 16, generation, false, |_| 0, |id| id != slot).unwrap();
        assert_eq!(demand.misses.len(), 4);
        assert!(!demand.slot_ids.contains(&slot));
        let generation = pool.advance_generation();
        let joined = pool.resolve_layer_guarded(1, &[(7, 1.)], 16, generation, false, |_| 0, |id| id != slot).unwrap();
        assert!(joined.misses.is_empty());
        assert_eq!(joined.slot_ids, [slot]);
        assert_eq!(pool.reservation(slot), epoch);
        let generation = pool.advance_generation();
        pool.resolve_layer_guarded(2, &[(5, 1.)], 16, generation, false, |_| 0, |id| id == slot).unwrap();
        assert_ne!(pool.reservation(slot), epoch, "a stale completion could publish after reuse");
    }

    #[test]
    fn guarded_batch_is_atomic() {
        let mut pool = ExpertSlotPool::new(PoolConfig { total_slots: 2, bundle_stride: 16384 });
        let first = pool.resolve_layer(0, &[(0, 1.), (1, 1.)], 16, 1, false, |_| 0).unwrap();
        let generation = pool.advance_generation();
        let result = pool.resolve_layer_guarded(1, &[(2, 1.), (3, 1.)], 16, generation, false, |_| 0, |sid| sid == first.slot_ids[0]);
        assert!(result.is_err());
        assert_eq!(pool.lookup_only(1, 2), None);
        assert_eq!(pool.lookup_only(0, 0), Some(first.slot_ids[0]));
        assert_eq!(pool.lookup_only(0, 1), Some(first.slot_ids[1]));
        assert_eq!(pool.stats.misses, 2);
        let repeated = pool.resolve_layer_guarded(1, &[(2, 1.), (2, 1.)], 16, generation, false, |_| 0, |sid| sid == first.slot_ids[0]).unwrap();
        assert_eq!(repeated.misses.len(), 1);
        assert_eq!(repeated.slot_ids, [first.slot_ids[0]; 2]);
    }

    #[test]
    fn wtiny_lfu_protects_hot_decode_experts_from_one_hit_prefill_scans_and_never_evicts_batch_siblings() {
        let mut pool = ExpertSlotPool::new(PoolConfig {
            total_slots: 8,
            bundle_stride: 16_384,
        });

        // Warm 4 hot decode experts across 12 decode steps -> promoted into Protected!
        for _ in 0..12 {
            let g = pool.advance_generation();
            let res = pool
                .resolve_layer(
                    0,
                    &[(1, 0.4), (2, 0.3), (3, 0.2), (4, 0.1)],
                    16,
                    g,
                    false,
                    |e| (e as u64) * 16_384,
                )
                .unwrap();
            assert_eq!(res.slot_ids.len(), 4);
        }
        assert_eq!(pool.lookup_only(0, 1).is_some(), true);
        assert_eq!(pool.lookup_only(0, 4).is_some(), true);

        // Now sweep 20 cold one-hit prefill experts (4 at a time, `is_bulk_prefill = true`) through the 8-slot pool:
        for batch_start in (10u16..30).step_by(4) {
            let g = pool.advance_generation();
            let req = [
                (batch_start, 0.25),
                (batch_start + 1, 0.25),
                (batch_start + 2, 0.25),
                (batch_start + 3, 0.25),
            ];
            let res = pool
                .resolve_layer(0, &req, 16, g, true, |e| (e as u64) * 16_384)
                .unwrap();
            // Misses must always be sorted by ascending disk LBA!
            for w in res.misses.windows(2) {
                assert!(w[0].file_off <= w[1].file_off);
            }
        }

        // All 4 Protected hot decode experts survived the 20-expert prefill scan untouched!
        for hot in 1u16..=4 {
            assert!(
                pool.lookup_only(0, hot).is_some(),
                "hot decode expert {hot} should survive bulk prefill scan"
            );
        }
    }

    #[test]
    fn gdsf_prefers_retaining_larger_byte_cost_experts_at_equal_frequency() {
        let mut pool = ExpertSlotPool::new(PoolConfig {
            total_slots: 2,
            bundle_stride: 16_384,
        });
        // Seed layer 0 (heavy 2048 KiB expert) and layer 1 (light 512 KiB expert) into Window
        let g1 = pool.advance_generation();
        pool.resolve_layer(0, &[(0, 0.5)], 2048, g1, false, |_| 0).unwrap();
        pool.resolve_layer(1, &[(0, 0.5)], 512, g1, false, |_| 16_384).unwrap();

        // Advance generation and fault a 3rd expert -> smaller 512 KiB expert must be evicted first!
        let g2 = pool.advance_generation();
        pool.resolve_layer(2, &[(0, 0.5)], 1024, g2, false, |_| 32_768).unwrap();
        assert!(pool.lookup_only(0, 0).is_some(), "heavy 2048 KiB expert must be retained");
        assert!(pool.lookup_only(1, 0).is_none(), "lighter 512 KiB expert should be evicted");
    }
}
