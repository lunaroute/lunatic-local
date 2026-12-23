//! GPU-resident `NemoPrefixRing` (16-slot GDP/conv snapshot ring with lineage-tracked DSA KV reuse)
//! and compact 2-way associative `NemoSuffixTable` (exact collision-verified 5/4/3-gram table).

use crate::nemochonk_config::NemoChonkConfig;
use anyhow::Result;
use vk::{Buf, Gpu};

pub struct GdpStateSlot {
    pub state: Buf,       // F32 [H, 8, 32, 32]
    pub conv_state: Buf,  // BF16 [conv_dim, 3]
    /// Post-token checkpoints `[MAX_SPEC_W - 1, H, 8, 32, 32]` written during `M in 2..=4` verify.
    pub state_ckpts: Buf,
    /// Post-token conv checkpoints `[MAX_SPEC_W - 1, conv_dim, 3]` written during `M in 2..=4` verify.
    pub conv_ckpts: Buf,
    pub state_len: u64,
    pub conv_len: u64,
}

pub struct NemoGpuPrefixSlot {
    pub tokens: Vec<u32>,
    pub mtp_ready_pos: usize,
    pub pinned: bool,
    pub stamp: u64,
    pub gdp_states: Vec<Buf>,
    pub gdp_convs: Vec<Buf>,
    pub last_normed_h: Buf, // BF16 [dim]
}

pub struct NemoPrefixRing {
    pub slots: Vec<NemoGpuPrefixSlot>,
    pub clock: u64,
    /// Exact token sequence currently occupying `dsa_slots[0..dsa_lineage.len()]` in GPU memory.
    pub dsa_lineage: Vec<u32>,
}

pub fn alloc_zeroed(gpu: &Gpu, size: u64) -> Result<Buf> {
    let sz = size.max(16);
    let b = gpu.alloc(sz)?;
    // `lmtl_buf_alloc` only zeroes buffers <= 1 MiB; explicitly zero larger buffers!
    if sz > (1u64 << 20) {
        let aligned = (sz + 3) & !3;
        gpu.run_items(&[vk::Item::Fill(&b, 0, aligned, 0, false)], 1)?;
    }
    Ok(b)
}

impl NemoPrefixRing {
    pub fn alloc(
        gpu: &Gpu,
        cfg: &NemoChonkConfig,
        gdp_slots: &[GdpStateSlot],
        num_slots: usize,
    ) -> Result<Self> {
        let mut slots = Vec::with_capacity(num_slots);
        let dim_bytes = (cfg.dim * 2).max(16) as u64;
        for _ in 0..num_slots {
            let mut gs = Vec::with_capacity(gdp_slots.len());
            let mut gc = Vec::with_capacity(gdp_slots.len());
            for g in gdp_slots {
                gs.push(alloc_zeroed(gpu, g.state_len)?);
                gc.push(alloc_zeroed(gpu, g.conv_len)?);
            }
            slots.push(NemoGpuPrefixSlot {
                tokens: Vec::new(),
                mtp_ready_pos: 0,
                pinned: false,
                stamp: 0,
                gdp_states: gs,
                gdp_convs: gc,
                last_normed_h: alloc_zeroed(gpu, dim_bytes)?,
            });
        }
        Ok(Self {
            slots,
            clock: 0,
            dsa_lineage: Vec::new(),
        })
    }

    pub fn clear(&mut self) {
        self.dsa_lineage.clear();
        for s in &mut self.slots {
            s.tokens.clear();
            s.mtp_ready_pos = 0;
            s.pinned = false;
            s.stamp = 0;
        }
    }

    pub fn unpin_all(&mut self) {
        for s in &mut self.slots {
            s.pinned = false;
        }
    }

    /// Truncate `dsa_lineage` before writing new tokens at `start..` and invalidate any slot
    /// whose positional `DSA` KV rows `>= start` are about to be overwritten.
    pub fn will_overwrite_from(&mut self, start: usize, new_tail: &[u32]) {
        let common = self
            .dsa_lineage
            .get(start..)
            .map_or(0, |old| old.iter().zip(new_tail.iter()).take_while(|(a, b)| a == b).count());
        let valid_until = start + common;
        if valid_until < self.dsa_lineage.len() {
            self.dsa_lineage.truncate(valid_until);
            for s in &mut self.slots {
                if s.tokens.len() > valid_until {
                    s.tokens.clear();
                    s.pinned = false;
                }
            }
        }
        if self.dsa_lineage.len() < start + new_tail.len() {
            let have = self.dsa_lineage.len().saturating_sub(start);
            if have < new_tail.len() {
                self.dsa_lineage.extend_from_slice(&new_tail[have..]);
            }
        }
    }

    /// Peek the longest valid GPU ring slot that is a prefix of `prompt` without mutating LRU stamps.
    pub fn peek_best_match(&self, prompt: &[u32]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            let slen = s.tokens.len();
            if slen == 0 || slen > prompt.len() || slen > self.dsa_lineage.len() {
                continue;
            }
            if prompt[..slen] == s.tokens[..] && self.dsa_lineage[..slen] == s.tokens[..] {
                if best.is_none_or(|(bl, _)| slen > bl) {
                    best = Some((slen, i));
                }
            }
        }
        best.map(|(_, idx)| idx)
    }

    /// Find the longest valid GPU ring slot that is a prefix of `prompt`.
    pub fn best_match(&mut self, prompt: &[u32]) -> Option<usize> {
        if let Some(idx) = self.peek_best_match(prompt) {
            self.clock += 1;
            self.slots[idx].stamp = self.clock;
            Some(idx)
        } else {
            None
        }
    }

    pub fn pick_victim(&mut self, exact_tokens: &[u32]) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        if let Some(i) = self.slots.iter().position(|s| s.tokens == exact_tokens) {
            return Some(i);
        }
        if let Some(i) = self.slots.iter().position(|s| s.tokens.is_empty()) {
            return Some(i);
        }
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.pinned)
            .min_by_key(|(_, s)| s.stamp)
            .map(|(i, _)| i)
    }
}

/// Compact 2-way associative n-gram (`5`-gram + `4`-gram + `3`-gram) suffix table
/// with exact token-span verification for zero-collision `"prediction"` / context bursts.
pub struct NemoSuffixTable {
    buckets: Vec<[(u64, u32); 2]>,
    hist: Vec<u32>,
}

impl NemoSuffixTable {
    const MASK: usize = 16383;

    pub fn new() -> Self {
        Self {
            buckets: vec![[(0, 0); 2]; Self::MASK + 1],
            hist: Vec::with_capacity(16384),
        }
    }

    pub fn clear(&mut self) {
        self.hist.clear();
        for b in &mut self.buckets {
            *b = [(0, 0); 2];
        }
    }

    #[inline]
    fn h5(a: u32, b: u32, c: u32, d: u32, e: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(19).wrapping_add((c as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
        h ^= (d as u64).rotate_left(31);
        h = h.wrapping_mul(0xD6E8_FEB8_6659_FD93).wrapping_add(e as u64);
        (h ^ (h >> 32)) | 1
    }

    #[inline]
    fn h4(a: u32, b: u32, c: u32, d: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_add(c as u64);
        h ^= (d as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 31)) | 1
    }

    #[inline]
    fn h3(a: u32, b: u32, c: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (b as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h = h.rotate_left(23).wrapping_add(c as u64);
        (h ^ (h >> 29)) | 1
    }

    #[inline]
    fn put(&mut self, key: u64, next_idx: u32) {
        let slot = &mut self.buckets[(key as usize) & Self::MASK];
        if slot[0].0 == key {
            slot[0].1 = next_idx;
        } else {
            slot[1] = slot[0];
            slot[0] = (key, next_idx);
        }
    }

    #[inline]
    fn get_verified(&self, key: u64, pat: &[u32]) -> Option<usize> {
        let slot = &self.buckets[(key as usize) & Self::MASK];
        for &(k, idx_u32) in slot {
            if k == key {
                let idx = idx_u32 as usize;
                let plen = pat.len();
                if idx >= plen && idx < self.hist.len() && self.hist[idx - plen..idx] == *pat {
                    return Some(idx);
                }
            }
        }
        None
    }

    pub fn ingest(&mut self, toks: &[u32]) {
        const MAX_HIST: usize = 131_072;
        if self.hist.len() + toks.len() > MAX_HIST {
            self.clear();
        }
        let start = toks.len().saturating_sub(MAX_HIST);
        for &t in &toks[start..] {
            let idx = self.hist.len() as u32;
            let n = self.hist.len();
            if n >= 5 {
                self.put(
                    Self::h5(
                        self.hist[n - 5],
                        self.hist[n - 4],
                        self.hist[n - 3],
                        self.hist[n - 2],
                        self.hist[n - 1],
                    ),
                    idx,
                );
            }
            if n >= 4 {
                self.put(
                    Self::h4(self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]),
                    idx,
                );
            }
            if n >= 3 {
                self.put(Self::h3(self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]), idx);
            }
            self.hist.push(t);
        }
    }

    pub fn propose_5gram(&self, cur_tok: u32, max_draft: usize) -> Vec<u32> {
        let Some(start) = self.propose_5gram_idx(cur_tok) else {
            return Vec::new();
        };
        let end = (start + max_draft).min(self.hist.len());
        self.hist[start..end].to_vec()
    }

    pub fn propose(&self, cur_tok: u32, max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || self.hist.len() < 2 {
            return Vec::new();
        }
        let n = self.hist.len();
        let hit = self
            .propose_5gram_idx(cur_tok)
            .or_else(|| {
                (n >= 3).then(|| {
                    let p4 = [self.hist[n - 3], self.hist[n - 2], self.hist[n - 1], cur_tok];
                    self.get_verified(Self::h4(p4[0], p4[1], p4[2], p4[3]), &p4)
                })?
            })
            .or_else(|| {
                let p3 = [self.hist[n - 2], self.hist[n - 1], cur_tok];
                self.get_verified(Self::h3(p3[0], p3[1], p3[2]), &p3)
            });
        let Some(start) = hit else {
            return Vec::new();
        };
        let end = (start + max_draft).min(self.hist.len());
        self.hist[start..end].to_vec()
    }

    #[inline]
    fn propose_5gram_idx(&self, cur_tok: u32) -> Option<usize> {
        if self.hist.len() < 4 {
            return None;
        }
        let n = self.hist.len();
        let pat = [self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1], cur_tok];
        self.get_verified(Self::h5(pat[0], pat[1], pat[2], pat[3], pat[4]), &pat)
    }
}

impl Default for NemoSuffixTable {
    fn default() -> Self {
        Self::new()
    }
}
