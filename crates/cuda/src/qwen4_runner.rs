//! Native `sm_120a` Blackwell CUDA runner for Qwen4 (`Qwen4-35B-A3B`) with:
//!   - Single-slot (`ctx` up to 1M with FP8 KV + QSA Lightning k-pool Indexer)
//!   - 1-sync CUDA-Graphed `w = 8` DFlash 2 speculative decode (`verify(8) -> accept -> commit_all -> draft`)
//!   - CUDA-Graphed `m = 1` plain greedy decode (`--no-draft`)
//!   - Multi-slot continuous batching (`--slots 2..64`) with on-GPU nucleus sampling

use crate::params::*;
use crate::qwen4_config::{DFlash2Config, Qwen4HfConfig};
use crate::qwen4_dflash2::Qwen4DFlash2;
use crate::qwen4_weights::{Qwen4LayerWeights, Qwen4MixerWeights, Qwen4Weights};
use crate::runner::{align256, env_flag, CudaOpts, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    Context, Device, DeviceBuffer, Graph, GraphExec, HostMappedBuffer, Kernels, LaunchConfig, Sm, Stream,
};
use crate::tp::{Tp2Comm, TpRankEndpoints, TP2_DEFAULT_SYNCS_PER_STEP};
use crate::weights::DevExperts;
use anyhow::{bail, ensure, Result};
use std::path::Path;
use std::sync::Arc;

const MAX_VERIFY_W: usize = 32;
const SAMPLE_STEP: u64 = 0x9E37_79B9_7F4A_7C15;
const BATCH_BUCKETS: [usize; 6] = [2, 4, 8, 16, 32, 64];
const MAX_BATCH_SLOTS: usize = 64;
// The batched history extension can double the eight-row draft.
const MAX_BATCH_VERIFY_W: usize = 16;

fn verification_rows(slots: usize, has_draft: bool) -> usize {
    let batch = if has_draft { slots * MAX_BATCH_VERIFY_W } else { slots };
    // Single-sequence taps use a fixed layer stride. Ordinary sampling
    // shares the output and position buffers with batched verification.
    batch.max(MAX_VERIFY_W).max(MAX_BATCH_SLOTS)
}

// Four-way HC split-K was selected through 512 rows at the usual GB10
// prefill chunk (2048). Multi-slot requests prefill their lead slot
// before verification. Use that reduction for both phases.
const HC_FOUR_WAY_ROWS: usize = 512;

fn hc_split_limit(chunk: usize, verify_rows: usize, spark: bool) -> usize {
    if spark { 4 * chunk.max(verify_rows).min(HC_FOUR_WAY_ROWS) } else { chunk }
}

fn hc_down_splits(m: usize, partial_rows: usize) -> u32 {
    if m <= 16 || 4 * m > partial_rows {
        1
    } else if m <= HC_FOUR_WAY_ROWS {
        4
    } else {
        2
    }
}

#[test]
fn native_qwen4_batch_hc_preserves_default_reduction() {
    for slots in 2..=MAX_BATCH_SLOTS {
        for draft in [false, true] {
            let rows = verification_rows(slots, draft);
            let widths: &[usize] = if draft { &[1, 8, 16] } else { &[1] };
            // The first prefill beyond the minimum verifier capacity
            // needs partial storage for 65 rows even with only two slots.
            for chunk in [64, 65, 2048, 4096] {
                assert_eq!(hc_split_limit(chunk, rows, false), chunk);
                let limit = hc_split_limit(chunk, rows, true);
                for m in 1..=chunk {
                    let splits = hc_down_splits(m, limit);
                    assert_eq!(splits, hc_down_splits(m, 2048), "prefill m={m}, chunk={chunk}");
                    assert!(m * splits as usize <= chunk.max(rows).max(limit));
                }
                for active in 1..=slots {
                    for &width in widths {
                        let m = active * width;
                        let splits = hc_down_splits(m, limit);
                        assert_eq!(splits, hc_down_splits(m, 2048), "m={m}, chunk={chunk}");
                        assert!(m * splits as usize <= chunk.max(rows).max(limit));
                    }
                }
            }
        }
    }
}

#[test]
fn native_qwen4_verification_covers_active_slots() {
    for slots in 1..=MAX_BATCH_SLOTS {
        assert_eq!(verification_rows(slots, false), MAX_BATCH_SLOTS);
        let capacity = verification_rows(slots, true);
        assert_eq!(capacity, MAX_BATCH_SLOTS.max(slots * 16));
        for active in 1..=slots {
            for width in [8, 16] {
                assert!(active * width <= capacity);
            }
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum VerifyHead {
    Greedy,
    Sample,
    SampleWithPresence,
}

// The prompt is excluded. Previously committed IDs are visible from the first
// row. A candidate becomes visible only when that row consumes it as input.
fn stage_presence(first: &mut [u8], inputs: &[u32]) {
    for (i, &id) in inputs.iter().enumerate() {
        let row = &mut first[id as usize];
        if *row == 0 {
            *row = (i + 1) as u8;
        }
    }
}

fn commit_presence(first: &mut [u8], inputs: &[u32], consumed: usize) {
    for &id in inputs {
        let row = &mut first[id as usize];
        *row = u8::from(*row != 0 && *row as usize <= consumed);
    }
}

// QSA uses different split counts on the two sides of the indexer budget.
// Keep the same reduction as ordinary decode for every row of a round.
fn verify_span(pos: usize, width: usize, budget: usize) -> (usize, bool) {
    if pos < budget {
        (width.min(budget - pos), true)
    } else {
        (width, false)
    }
}

#[test]
fn verification_never_crosses_the_dense_attention_boundary() {
    let budget = 2048;
    for width in [4, 8, 12, 16] {
        for left in 0..=width {
            let pos = budget - left;
            let (w, dense) = verify_span(pos, width, budget);
            assert!((1..=width).contains(&w));
            assert!((pos..pos + w).all(|row| (row < budget) == dense));
            assert!(w == width || pos + w == budget);
        }
    }
}

fn sample_seed(seed: u64, position: usize) -> u64 {
    seed.wrapping_add(SAMPLE_STEP.wrapping_mul(position as u64))
}

#[test]
fn presence_keeps_only_first_occurrences_in_the_consumed_prefix() {
    // ID 0 was present, 1 is the anchor, 2 occurs in both prefixes, 3 is rejected.
    let mut first = [1, 0, 0, 0];
    let block = [1, 2, 3, 2, 0, 3];
    stage_presence(&mut first, &block);
    assert_eq!(first, [1, 1, 2, 3]);
    commit_presence(&mut first, &block, 2);
    assert_eq!(first, [1, 1, 1, 0]);
}

fn sampling_row(cfg: &CudaSampleCfg) -> [f32; 4] {
    [cfg.temp, cfg.top_p, cfg.min_p, cfg.top_k as f32]
}

/// 64 KiB O(1) 2-way associative multi-order (`4`-gram + `3`-gram) suffix table for lossless
/// `w <= 16` speculative continuation on structured JSON, code, unit tests, and edits.
#[derive(Clone)]
struct SuffixHashTable {
    buckets: Vec<[(u64, u32); 2]>, // (hash_key, next_pos_in_hist)
    hist: Vec<u32>,
}

impl SuffixHashTable {
    const MASK: usize = 4095; // 4096 buckets * 2 ways * 16B = 128 KiB (L2-resident)

    fn new() -> Self {
        Self {
            buckets: vec![[(0, 0); 2]; Self::MASK + 1],
            hist: Vec::with_capacity(8192),
        }
    }

    fn clear(&mut self) {
        self.hist.clear();
        for b in &mut self.buckets {
            *b = [(0, 0); 2];
        }
    }

    #[inline]
    fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_add(c as u64);
        h ^= (d as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 31)) | 1
    }

    #[inline]
    fn hash3(a: u32, b: u32, c: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (b as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h = h.rotate_left(23).wrapping_add(c as u64);
        (h ^ (h >> 29)) | 1
    }

    #[inline]
    fn insert(&mut self, key: u64, next_pos: u32) {
        let bi = (key as usize) & Self::MASK;
        let b = &mut self.buckets[bi];
        if b[0].0 == key {
            b[0].1 = next_pos;
        } else {
            b[1] = b[0];
            b[0] = (key, next_pos);
        }
    }

    fn push_tokens(&mut self, toks: &[u32]) {
        for &t in toks {
            let n = self.hist.len();
            self.hist.push(t);
            if n >= 3 {
                let k3 = Self::hash3(self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]);
                self.insert(k3, n as u32);
            }
            if n >= 4 {
                let k4 = Self::hash4(self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]);
                self.insert(k4, n as u32);
            }
        }
    }

    /// Find a repeated span with changing fields. The last committed token is
    /// the anchor. All guesses are still checked by the ordinary target.
    fn propose_periodic(&self, block: &mut [u32; MAX_VERIFY_W], vocab: usize) -> bool {
        const WIDTH: usize = 16;
        const TAIL: usize = 2 * WIDTH;
        let h = &self.hist;
        let n = h.len();
        if n < WIDTH * 3 {
            return false;
        }
        // GB10-030: matching 24 of 32 tokens retained the gains of a looser
        // one-block match. Bound the search as in model::suffix's recent scan.
        let tail = &h[n - TAIL..];
        let Some(period) = (WIDTH..=(n / 3).min(2048)).find(|&p| {
            let prev = &h[n - p - TAIL..n - p];
            tail.iter().zip(prev).filter(|(a, b)| a == b).count() >= 24
        }) else {
            return false;
        };

        for i in 1..WIDTH {
            let j = n + i - 1;
            let (a, b, c) = (h[j - period], h[j - 2 * period], h[j - 3 * period]);
            if i < 8 {
                // Keep learned proposals for changing fields in the first block.
                if a == b && b == c {
                    block[i] = a;
                }
            } else {
                // Alternate a two-cycle, extend a constant step in ID space
                // (e.g. consecutive digit tokens), or copy the latest value.
                let next = 2 * i64::from(a) - i64::from(b);
                block[i] = if a == c {
                    b
                } else if i64::from(a) + i64::from(c) == 2 * i64::from(b)
                    && (0..vocab as i64).contains(&next)
                {
                    next as u32
                } else {
                    a
                };
            }
        }
        true
    }

    /// Try extending `block[0..8]` up to `MAX_VERIFY_W` (`16`) using an exact 4-gram (or 3-gram) match.
    /// Returns the total extended width (`8`, `12`, or `16`).
    fn try_extend(&self, block: &mut [u32; MAX_VERIFY_W], cur_len: usize) -> usize {
        if cur_len < 4 || self.hist.len() < 8 {
            return cur_len;
        }
        let mut out_len = cur_len;
        // Prefer 4-gram match at the tail of DFlash2's 8-token block
        let k4 = Self::hash4(block[cur_len - 4], block[cur_len - 3], block[cur_len - 2], block[cur_len - 1]);
        let bi4 = (k4 as usize) & Self::MASK;
        let mut matched_pos: Option<usize> = None;
        for &(key, pos) in &self.buckets[bi4] {
            let p = pos as usize;
            if key == k4
                && p >= 4
                && p + 4 <= self.hist.len()
                && self.hist[p - 4] == block[cur_len - 4]
                && self.hist[p - 3] == block[cur_len - 3]
                && self.hist[p - 2] == block[cur_len - 2]
                && self.hist[p - 1] == block[cur_len - 1]
            {
                matched_pos = Some(p);
                break;
            }
        }
        if matched_pos.is_none() {
            let k3 = Self::hash3(block[cur_len - 3], block[cur_len - 2], block[cur_len - 1]);
            let bi3 = (k3 as usize) & Self::MASK;
            for &(key, pos) in &self.buckets[bi3] {
                let p = pos as usize;
                if key == k3
                    && p >= 3
                    && p + 4 <= self.hist.len()
                    && self.hist[p - 3] == block[cur_len - 3]
                    && self.hist[p - 2] == block[cur_len - 2]
                    && self.hist[p - 1] == block[cur_len - 1]
                {
                    matched_pos = Some(p);
                    break;
                }
            }
        }
        if let Some(p) = matched_pos {
            let avail = (self.hist.len() - p).min(MAX_VERIFY_W - cur_len);
            if avail >= 8 {
                for j in 0..8 {
                    block[cur_len + j] = self.hist[p + j];
                }
                out_len = cur_len + 8;
            } else if avail >= 4 {
                for j in 0..4 {
                    block[cur_len + j] = self.hist[p + j];
                }
                out_len = cur_len + 4;
            }
        }
        out_len
    }
}

#[test]
fn qwen4_periodic_proposals_keep_the_anchor_and_learned_variable_fields() {
    let mut suffix = SuffixHashTable::new();
    let mut block = [99u32; MAX_VERIFY_W];
    for n in 0..3 {
        let mut record = std::array::from_fn::<_, 16, _>(|i| i as u32);
        record[1] = 40 + n;        // The learned guess must stay.
        record[7] = 50 + n % 2;    // Alternating field.
        record[8] = 60 + 2 * n;    // Increasing by two.
        record[9] = 70 - 3 * n;    // Decreasing by three.
        suffix.push_tokens(&record);
        if n < 2 {
            assert!(!suffix.propose_periodic(&mut block, 100));
        }
    }
    block[0] = 15;
    assert!(suffix.propose_periodic(&mut block, 100));
    assert_eq!(&block[..16], &[15, 0, 99, 2, 3, 4, 5, 6, 51, 66, 61, 10, 11, 12, 13, 14]);
    assert!(block[16..].iter().all(|&v| v == 99));
    suffix.clear();
    suffix.push_tokens(&(0..96).collect::<Vec<_>>());
    let before = block;
    assert!(!suffix.propose_periodic(&mut block, 100));
    assert_eq!(block, before);
}

#[test]
fn qwen4_periodic_proposals_stay_in_vocabulary() {
    let mut suffix = SuffixHashTable::new();
    for n in 0..3 {
        let mut record = [1u32; 16];
        record[7] = 2 - n;
        record[8] = 13 + n;
        suffix.push_tokens(&record);
    }
    let mut block = [1u32; MAX_VERIFY_W];
    assert!(suffix.propose_periodic(&mut block, 16));
    assert_eq!(&block[8..10], &[0, 15]);
}

struct QsaSlotBufs {
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
    kv_scales: DeviceBuffer,
    idx_k_tail: DeviceBuffer,
    idx_k_pool_and_sc: DeviceBuffer, // [max_pools * idx_hd (u8) | max_pools * 2 (f16)]
}

struct GdnSlotBufs {
    ssm_state: DeviceBuffer,
    conv_state: DeviceBuffer,
}

// KV rows and completed index pools stay in slot 0. Only the rolling
// state and the final hidden row can be overwritten by later decoding.
#[derive(Default)]
struct PromptCheckpoint {
    ids: Vec<u32>,
    previous: [Option<u32>; 2],
    state: Option<DeviceBuffer>,
}

#[derive(Default)]
struct PromptCache {
    boundary: PromptCheckpoint,
    end: PromptCheckpoint,
    scoring: bool,
    draft: bool,
    hit: usize,
}

impl PromptCache {
    fn invalidate(&mut self) {
        self.boundary.ids.clear();
        self.end.ids.clear();
        self.hit = 0;
    }

    fn lookup(&mut self, ids: &[u32], scoring: bool, draft: bool) -> Option<&PromptCheckpoint> {
        if self.scoring != scoring || self.draft != draft {
            self.invalidate();
        }
        self.scoring = scoring;
        self.draft = draft;
        // The end can be an incomplete chunk. Replaying from there after
        // an append would change the grouping of the prefill GEMMs.
        if !ids.starts_with(&self.boundary.ids) {
            self.boundary.ids.clear();
        }
        if self.end.ids != ids {
            self.end.ids.clear();
        }
        let saved = if self.end.ids.is_empty() { &self.boundary } else { &self.end };
        self.hit = saved.ids.len();
        (self.hit != 0).then_some(saved)
    }
}

#[test]
fn native_qwen4_prefix_tracks_only_live_tokens() {
    let mut cache = PromptCache::default();
    let ids = [1, 2, 3, 4];
    assert!(cache.lookup(&ids, false, true).is_none());
    cache.boundary.ids.extend_from_slice(&ids[..3]);
    cache.end.ids.extend_from_slice(&ids);
    assert_eq!(cache.lookup(&ids, false, true).unwrap().ids.len(), 4);
    assert_eq!(cache.lookup(&[1,2,3,4,5], false, true).unwrap().ids.len(), 3);
    assert_eq!(cache.lookup(&ids, false, true).unwrap().ids.len(), 3);
    assert!(cache.lookup(&[1,2,9], false, true).is_none());
    assert!(cache.lookup(&ids, false, true).is_none());
    cache.boundary.ids.extend_from_slice(&ids);
    assert!(cache.lookup(&ids, true, false).is_none());
    cache.boundary.ids.extend_from_slice(&ids);
    assert!(cache.lookup(&ids, true, true).is_none());
}

struct SeqSlot {
    ple_hist: DeviceBuffer,
    gdn: Vec<GdnSlotBufs>,
    qsa: Vec<QsaSlotBufs>,
    ple_prev: [Option<u32>; 2],
    pos: usize,
    suffix: SuffixHashTable,
}

struct Qwen4Scratch {
    tok_ids: DeviceBuffer,         // i32 [max_m]
    res_hc: DeviceBuffer,          // bf16 [max_m, hc * H]
    xn_hc: DeviceBuffer,           // bf16 [max_m, hc * H]
    hc_lo_inj: DeviceBuffer,       // f32 [split_k, m, lr + hc]
    hc_lo_bf16: DeviceBuffer,      // bf16 [max_m, lr]
    hc_gate_bf16: DeviceBuffer,    // bf16 [max_m, hc * H] (used for prefill M > 16)
    hc_inject: DeviceBuffer,       // f32 [max_m, hc]
    mixed_bf16: DeviceBuffer,      // bf16 [max_m, H]
    blk_out: DeviceBuffer,         // bf16 [max_m, H]
    // PLE
    ple_emb_host: HostMappedBuffer,// bf16 [max_m, ple_embed_dim] (pinned host staging)
    ple_emb_dev: DeviceBuffer,     // bf16 [max_m, ple_embed_dim] (fast VRAM copy: 2us vs 2.3ms PCIe!)
    ple_kv_out: DeviceBuffer,      // bf16 [max_m, (hc + 1) * H]
    ple_gated: DeviceBuffer,       // bf16 [max_m, hc * H]
    ple_normed: DeviceBuffer,      // bf16 [max_m, hc * H]
    // GDN
    gdn_qkvz: DeviceBuffer,        // bf16 [max_m, conv_dim + val_dim + 2 * n_v_heads]
    gdn_q: DeviceBuffer,           // f32 [max_m, key_dim]
    gdn_k: DeviceBuffer,           // f32 [max_m, key_dim]
    gdn_v: DeviceBuffer,           // f32 [max_m, val_dim]
    gdn_beta: DeviceBuffer,        // f32 [max_m, n_v_heads]
    gdn_decay: DeviceBuffer,       // f32 [max_m, n_v_heads]
    gdn_attn_raw: DeviceBuffer,    // f32 [max_m, val_dim]
    gdn_gated: DeviceBuffer,       // bf16 [max_m, val_dim]
    gdn_wy_w: DeviceBuffer,        // bf16 [max_m, val_dim]
    gdn_wy_u: DeviceBuffer,        // bf16 [max_m, val_dim]
    gdn_wy_ksc: DeviceBuffer,      // bf16 [max_m, val_dim]
    gdn_wy_qk: DeviceBuffer,       // bf16 [n_v_heads, max_m/32, 1024]
    gdn_wy_g: DeviceBuffer,        // f32 [n_v_heads, max_m]
    // GDN speculative taps (`[n_gdn, MAX_VERIFY_W, ...]`)
    gdn_tap_k: DeviceBuffer,
    gdn_tap_v: DeviceBuffer,
    gdn_tap_beta: DeviceBuffer,
    gdn_tap_decay: DeviceBuffer,
    gdn_tap_qkv: DeviceBuffer,
    gdn_ssm_ptrs: DeviceBuffer,    // u64 [n_gdn] (slot 0)
    gdn_conv_ptrs: DeviceBuffer,   // u64 [n_gdn] (slot 0)
    // QSA
    qsa_pack: DeviceBuffer,        // bf16 [max_m, qsa_pack_cols]
    qsa_q: DeviceBuffer,           // bf16 [max_m, nh * hd]
    qsa_gate: DeviceBuffer,        // bf16 [max_m, nh * hd]
    qsa_idx_q: DeviceBuffer,       // bf16 [max_m, idx_nh * idx_hd]
    qsa_attn_out: DeviceBuffer,    // bf16 [max_m, nh * hd]
    qsa_pool_scores: DeviceBuffer, // f32 [max_m_qsa, max_pools]
    qsa_sel_indices: DeviceBuffer, // i32 [max_m_qsa, top_k + kpool]
    qsa_sel_counts: DeviceBuffer,  // i32 [max_m]
    qsa_split_lse: DeviceBuffer,   // f32 [max_m_qsa, nh, max_splits, 2]
    qsa_split_acc: DeviceBuffer,   // f32 [max_m_qsa, nh, max_splits, hd]
    // MoE + Shared Expert
    moe_logits: DeviceBuffer,      // f32 [max_m, n_experts]
    moe_ids: DeviceBuffer,         // i32 [max_m * top_k]
    moe_weights: DeviceBuffer,     // f32 [max_m * top_k]
    moe_dst2src: DeviceBuffer,     // i32 [max_m * top_k]
    moe_offsets: DeviceBuffer,     // i32 [n_experts + 640]
    moe_xq: DeviceBuffer,          // u8 [max_m, H / 2]
    moe_xs: DeviceBuffer,          // u8 [max_m, H / 16]
    moe_xamax: DeviceBuffer,       // f32 [max_m]
    moe_mid_bf16: DeviceBuffer,    // bf16 [max_m * top_k, inter]
    moe_mid_q: DeviceBuffer,       // u8 [max_m * top_k, inter / 2]
    moe_mid_s: DeviceBuffer,       // u8 [max_m * top_k, inter / 16]
    moe_mid_amax: DeviceBuffer,    // f32 [max_m * top_k]
    moe_partials: DeviceBuffer,    // f32 [max_m * top_k, H]
    shexp_w13: DeviceBuffer,       // bf16 [max_m, 2 * inter_sh]
    shexp_mid: DeviceBuffer,       // bf16 [max_m, inter_sh]
    shexp_out: DeviceBuffer,       // bf16 [max_m, H]
    // Prefill MXFP8 GEMM activation scratch
    mxfp8_xq: DeviceBuffer,        // u8 [max_m, max_k]
    mxfp8_xs: DeviceBuffer,        // u8 [max_m, max_k / 32]
    // LM head + sampling
    argmax_scratch: DeviceBuffer,  // vals + idxs for `launch_greedy_argmax`
    out_toks: DeviceBuffer,        // i32 [max_spec_m]
    logits_f32: DeviceBuffer,      // f32 [logits_cap, vocab] for sampling or tiled greedy
    sample_temps: DeviceBuffer,    // f32 [MAX_BATCH_SLOTS * 4]
    sample_seeds: DeviceBuffer,    // u64 [MAX_BATCH_SLOTS]
    presence_first: HostMappedBuffer, // u8 [slots, vocabulary]
    presence_penalty: HostMappedBuffer, // f32 [slots]
    // DFlash2 taps + graphed round state
    df2_taps: DeviceBuffer,        // bf16 [max_m, 5 * H]
    d_pos: DeviceBuffer,           // i32 [1]
    d_anchor: DeviceBuffer,        // i32 [1]
    d_accepted: DeviceBuffer,      // i32 [1]
    verify_toks_host: HostMappedBuffer, // i32 [max_spec_m], including batched history extensions
    round_out_host: HostMappedBuffer,   // i32 [MAX_BATCH_SLOTS, 64]
    // Multi-slot batched step buffers
    b_slot_ids: DeviceBuffer,      // i32 [MAX_BATCH_SLOTS]
    b_slot_pos: DeviceBuffer,      // i32 [max_spec_m]
    b_table_ple: DeviceBuffer,     // u64 [max_slots]
    b_table_gdn_s: DeviceBuffer,   // u64 [n_gdn * max_slots]
    b_table_gdn_c: DeviceBuffer,   // u64 [n_gdn * max_slots]
    b_table_qsa: DeviceBuffer,     // u64 [n_qsa * max_slots * 5]
    b_out_ple: DeviceBuffer,       // u64 [MAX_BATCH_SLOTS]
    b_out_gdn_s: DeviceBuffer,     // u64 [n_gdn * MAX_BATCH_SLOTS]
    b_out_gdn_c: DeviceBuffer,     // u64 [n_gdn * MAX_BATCH_SLOTS]
    b_out_qsa: DeviceBuffer,       // u64 [n_qsa * max_spec_m * 5]
    max_pools: usize,
    qsa_scores_rows: usize,
    logits_cap: usize,
}

pub struct Qwen4Cuda {
    vision: crate::vision::VisionState,
    pub full_cfg: Qwen4HfConfig,
    pub cfg: Qwen4HfConfig,
    pub opts: CudaOpts,
    pub ctx_cap: usize,
    pub chunk: usize,
    hc_split_limit: usize,
    pub n_slots: usize,
    pub slot_ctx_cap: usize,
    device_name: String,
    sm: Sm,
    ctx: Context,
    stream: Stream,
    kernels: Kernels,
    weights: Qwen4Weights,
    dflash2: Option<Qwen4DFlash2>,
    slots: Vec<SeqSlot>,
    prefix: PromptCache,
    scratch: Qwen4Scratch,
    tp_ep: Option<TpRankEndpoints>,
    persistent_grid: u32,
    graph_m1_short: Option<GraphExec>,
    graph_m1_long: Option<GraphExec>,
    graph_df2: std::collections::HashMap<(usize, bool, VerifyHead), GraphExec>, // (width, short_ctx, target head)
    graph_batch_short: [Option<GraphExec>; 6], // B in [2, 4, 8, 16, 32, 64]
    graph_batch_spec: std::collections::HashMap<(usize, usize, bool), GraphExec>, // (B, W, short_ctx)
    graph_batch_df2: std::collections::HashMap<usize, GraphExec>, // B in {8, 16, 32, 64}
    suffix: SuffixHashTable,
    cur_batch_spec_w: usize,
    max_m: usize,     // row capacity of every `max_m`-sized scratch buffer
    vram_used: usize,
}

impl Qwen4Cuda {
    pub fn open(
        dir: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
    ) -> Result<Self> {
        Self::open_with_device(dir, draft_path, ctx_len, chunk, opts, None)
    }

    pub fn open_with_device(
        dir: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        let full_cfg = Qwen4HfConfig::load(dir)?;
        let dev = if let Some(spec) = devices_spec.filter(|s| !s.trim().is_empty()) {
            let first = spec
                .split(',')
                .next()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .ok_or_else(|| anyhow::anyhow!("invalid --devices spec {spec:?}"))?;
            Device::get(first)?
        } else {
            Device::get(0)?
        };
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let weights = Qwen4Weights::load(
            &ctx,
            &stream,
            &kernels,
            dir,
            &full_cfg,
            opts.fp8_dense_in,
            opts.fp8_unembed,
        )?;
        Self::finish_open(
            dir,
            draft_path,
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg.clone(),
            full_cfg,
            weights,
            ctx_len,
            chunk,
            opts,
            None,
        )
    }

    /// Open a 2-GPU PCIe `TP=2` pair of native HF `Qwen4` (`NVFP4` / `FP8` / `BF16` + optional `DFlash2`) runners!
    pub fn open_tp2(
        dir: &Path,
        draft_path: Option<&Path>,
        devices: [Device; 2],
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        let full_cfg = Qwen4HfConfig::load(dir)?;
        let local_cfg = full_cfg.sharded(2)?;
        let sm0 = Sm::from_cc(devices[0].compute_capability()?);
        let sm1 = Sm::from_cc(devices[1].compute_capability()?);
        let ctx0 = Context::primary(&devices[0])?;
        let ctx1 = Context::primary(&devices[1])?;
        let (_, total0) = ctx0.mem_info().unwrap_or((0, 0));
        let (_, total1) = ctx1.mem_info().unwrap_or((0, 0));
        let s0 = Stream::new(&ctx0, 0)?;
        let s1 = Stream::new(&ctx1, 0)?;
        let k0 = Kernels::load_auto(&ctx0, sm0)?;
        let k1 = Kernels::load_auto(&ctx1, sm1)?;

        let min_vram = total0.min(total1);
        let max_ch = if min_vram > 0 && min_vram < 20 * (1usize << 30) { 1024 } else { 2048 };
        let eff_chunk = chunk.clamp(64, max_ch);
        let max_rows = eff_chunk.max(MAX_BATCH_SLOTS);
        let syncs_per_step = (2 * full_cfg.num_hidden_layers + 16) as i32;
        let comm = Arc::new(Tp2Comm::open_auto(
            &ctx0,
            &ctx1,
            &k0,
            &k1,
            max_rows,
            full_cfg.hidden_size,
            syncs_per_step.max(TP2_DEFAULT_SYNCS_PER_STEP),
        )?);

        let w0 = Qwen4Weights::load_sharded(
            &ctx0,
            &s0,
            &k0,
            dir,
            &full_cfg,
            &local_cfg,
            opts.fp8_dense_in,
            opts.fp8_unembed,
            0,
            2,
            None,
        )?;
        let w1 = Qwen4Weights::load_sharded(
            &ctx1,
            &s1,
            &k1,
            dir,
            &full_cfg,
            &local_cfg,
            opts.fp8_dense_in,
            opts.fp8_unembed,
            1,
            2,
            Some(&w0.embed_w),
        )?;

        let r0 = Self::finish_open(
            dir,
            draft_path,
            devices[0],
            sm0,
            ctx0,
            s0,
            k0,
            full_cfg.clone(),
            local_cfg.clone(),
            w0,
            ctx_len,
            eff_chunk,
            opts,
            Some(comm.endpoints[0].clone()),
        )?;
        let r1 = Self::finish_open(
            dir,
            draft_path,
            devices[1],
            sm1,
            ctx1,
            s1,
            k1,
            full_cfg,
            local_cfg,
            w1,
            ctx_len,
            eff_chunk,
            opts,
            Some(comm.endpoints[1].clone()),
        )?;
        Ok((r0, r1, comm))
    }

    pub fn open_tp2_simulated_on_single_gpu(
        dir: &Path,
        draft_path: Option<&Path>,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        Self::open_tp2(dir, draft_path, [dev, dev], ctx_len, chunk, opts)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_open(
        dir: &Path,
        draft_path: Option<&Path>,
        dev: Device,
        sm: Sm,
        ctx: Context,
        stream: Stream,
        kernels: Kernels,
        full_cfg: Qwen4HfConfig,
        cfg: Qwen4HfConfig,
        weights: Qwen4Weights,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        tp_ep: Option<TpRankEndpoints>,
    ) -> Result<Self> {
        ctx.bind()?;
        let device_name = dev.name()?;
        let (free_before, total_vram) = ctx.mem_info()?;

        let n_slots = std::env::var("LUNATIC_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, MAX_BATCH_SLOTS);
        let vram_ch_cap = if total_vram > 0 && total_vram < 20 * (1usize << 30) {
            1024
        } else if n_slots > 16 {
            2048
        } else {
            4096
        };
        let eff_chunk = chunk.clamp(64, vram_ch_cap);

        // Auto-load DFlash2 if enabled and found (bundled `dflash2/` or `--draft` or sibling `Qwen4-35B-A3B-Dflash2`)
        let mut dflash2 = if opts.load_mtp {
            if let Some(df_dir) = DFlash2Config::resolve_dir(dir, draft_path) {
                let st_main = crate::safetensors::Safetensors::open_dir(dir)?;
                let emb_name = if st_main.has("model.language_model.embed_tokens.weight") {
                    "model.language_model.embed_tokens.weight"
                } else {
                    "model.embed_tokens.weight"
                };
                let emb_bytes = st_main.get(emb_name, crate::safetensors::Dtype::Bf16, &[full_cfg.vocab_size, full_cfg.hidden_size])?;
                Some(Qwen4DFlash2::load_ex(
                    &ctx,
                    &stream,
                    &kernels,
                    dir,
                    &df_dir,
                    DFlash2Config::load(&df_dir)?,
                    emb_bytes,
                    &weights.lm_head,
                    full_cfg.vocab_size,
                    eff_chunk.max(verification_rows(n_slots, true)),
                    n_slots,
                    opts.fp8_mtp,
                    None,
                    tp_ep.is_some(),
                )?)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(df) = &mut dflash2 {
            df.rtx_single = crate::runtime::rtx_workstation(sm, &device_name, n_slots, tp_ep.is_some());
        }

        // Compute per-slot context capacity that safely fits remaining VRAM
        let free_after_w = ctx.memory_for_slots()?;
        let n_gdn = cfg.num_gdn_layers();
        let n_qsa = cfg.num_qsa_layers();
        let state_is_bf16 = n_slots > 1 || env_flag("Q4_SSM_BF16");
        let kv_fp8 = opts.kv_fp8;
        let gdn_state_bytes_per_slot = n_gdn
            * (cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_value_head_dim * if state_is_bf16 { 2 } else { 4 }
                + (cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim() * 2);
        let ple_hist_bytes_per_slot = cfg.ple_hist_len() * cfg.hc_dim() * 2;
        let kv_bytes_per_tok = n_qsa
            * (2 * cfg.qsa_kv_dim() * if kv_fp8 { 1 } else { 2 }
                + if kv_fp8 { 2 * cfg.num_key_value_heads * 2 } else { 0 }
                + cfg.indexer_head_dim / cfg.indexer_compress_ratio
                + 2);

        // Reserve ~1.4 GiB for scratch + driver headroom
        let scratch_reserve = 1_500_000_000usize;
        let avail_for_slots = free_after_w.saturating_sub(scratch_reserve);
        // Pooling follows the entire append launch. Up to k - 1 previous
        // keys can still be live when the next chunk writes all its rows.
        let tail_cap = eff_chunk.max(MAX_VERIFY_W) + cfg.indexer_compress_ratio - 1;
        let tail_bytes = tail_cap * cfg.indexer_head_dim * size_of::<f32>();
        let fixed_per_slot = gdn_state_bytes_per_slot + ple_hist_bytes_per_slot
            + n_qsa * tail_bytes + cfg.vocab_size + size_of::<f32>();
        let max_ctx_fit = if avail_for_slots > n_slots * fixed_per_slot {
            ((avail_for_slots - n_slots * fixed_per_slot) / (n_slots * kv_bytes_per_tok.max(1))) & !63
        } else {
            2048
        };
        let slot_ctx_cap = ctx_len.min(max_ctx_fit.max(1024)).min(cfg.max_position_embeddings);
        let max_pools = slot_ctx_cap.div_ceil(cfg.indexer_compress_ratio).max(64);

        let mut slots = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            let ple_hist = DeviceBuffer::alloc(&ctx, ple_hist_bytes_per_slot.max(16))?;
            ple_hist.zero()?;
            let mut gdn = Vec::with_capacity(n_gdn);
            for _ in 0..n_gdn {
                let ssm_b = DeviceBuffer::alloc(
                    &ctx,
                    cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_value_head_dim * if state_is_bf16 { 2 } else { 4 },
                )?;
                let conv_b = DeviceBuffer::alloc(&ctx, (cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim() * 2)?;
                ssm_b.zero()?;
                conv_b.zero()?;
                gdn.push(GdnSlotBufs { ssm_state: ssm_b, conv_state: conv_b });
            }
            let mut qsa = Vec::with_capacity(n_qsa);
            for _ in 0..n_qsa {
                let kv_elem = if kv_fp8 { 1 } else { 2 };
                let k_cache = DeviceBuffer::alloc(&ctx, slot_ctx_cap * cfg.qsa_kv_dim() * kv_elem)?;
                let v_cache = DeviceBuffer::alloc(&ctx, slot_ctx_cap * cfg.qsa_kv_dim() * kv_elem)?;
                let kv_scales = DeviceBuffer::alloc(&ctx, if kv_fp8 { slot_ctx_cap * 2 * cfg.num_key_value_heads * 2 } else { 16 })?;
                let idx_k_tail = DeviceBuffer::alloc(&ctx, tail_bytes)?;
                let idx_k_pool_and_sc = DeviceBuffer::alloc(&ctx, max_pools * cfg.indexer_head_dim + max_pools * 2 + 64)?;
                idx_k_tail.zero()?;
                qsa.push(QsaSlotBufs {
                    k_cache,
                    v_cache,
                    kv_scales,
                    idx_k_tail,
                    idx_k_pool_and_sc,
                });
            }
            slots.push(SeqSlot {
                ple_hist,
                gdn,
                qsa,
                ple_prev: [None, None],
                pos: 0,
                suffix: SuffixHashTable::new(),
            });
        }

        // Build slot pointer tables on device
        let mut h_ple = Vec::with_capacity(n_slots);
        let mut h_gdn_s = Vec::with_capacity(n_gdn * n_slots);
        let mut h_gdn_c = Vec::with_capacity(n_gdn * n_slots);
        let mut h_qsa = Vec::with_capacity(n_qsa * n_slots * 5);
        for s in &slots {
            h_ple.push(s.ple_hist.ptr());
        }
        for l in 0..n_gdn {
            for s in &slots {
                h_gdn_s.push(s.gdn[l].ssm_state.ptr());
                h_gdn_c.push(s.gdn[l].conv_state.ptr());
            }
        }
        for l in 0..n_qsa {
            for s in &slots {
                h_qsa.push(s.qsa[l].k_cache.ptr());
                h_qsa.push(s.qsa[l].v_cache.ptr());
                h_qsa.push(s.qsa[l].kv_scales.ptr());
                h_qsa.push(s.qsa[l].idx_k_tail.ptr());
                h_qsa.push(s.qsa[l].idx_k_pool_and_sc.ptr());
            }
        }
        let s0_gdn_s: Vec<u64> = (0..n_gdn).map(|l| slots[0].gdn[l].ssm_state.ptr()).collect();
        let s0_gdn_c: Vec<u64> = (0..n_gdn).map(|l| slots[0].gdn[l].conv_state.ptr()).collect();

        // B * W can exceed the prefill chunk. The target trunk and the
        // DFlash2 commit both consume all verified rows before rejection.
        let max_spec_m = verification_rows(n_slots, dflash2.is_some());
        let max_m = eff_chunk.max(max_spec_m);
        let spark_batch = sm == Sm::Sm121a && tp_ep.is_none() && n_slots > 1;
        let hc_split_limit = hc_split_limit(eff_chunk, max_spec_m, spark_batch);
        let hc_partial_rows = max_m.max(16 * 8).max(MAX_VERIFY_W * 2).max(hc_split_limit);
        // Keep the existing 256-row greedy tile limit when the batch can reach it.
        let logits_cap = max_spec_m.min(256);
        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let cd = cfg.gdn_conv_dim();
        let vd = cfg.gdn_val_dim();
        let kd = cfg.gdn_key_dim();
        let nv = cfg.linear_num_value_heads;
        let qsa_pack_cols = cfg.qsa_q_dim() * 2 + 2 * cfg.qsa_kv_dim() + (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim;
        let top_k = cfg.num_experts_per_tok;
        let inter = cfg.moe_intermediate_size;
        let inter_sh = cfg.shared_expert_intermediate_size;
        let max_splits = 16usize;
        let qsa_scores_rows = MAX_BATCH_SLOTS.max(256); // sub-batch QSA indexer/attn in tiles of 256 during prefill!
        let split_rows = MAX_BATCH_SLOTS.max(64); // split-K buffers only used when m < 128 (num_splits > 1)

        let num_vocab_tiles = weights.local_vocab.div_ceil(16);
        let argmax_vals_b = align256((max_spec_m * num_vocab_tiles).max(2048) * 4);
        let argmax_idxs_b = align256((max_spec_m * num_vocab_tiles).max(2048) * 4);

        let scratch = Qwen4Scratch {
            tok_ids: DeviceBuffer::alloc(&ctx, max_m * 4)?,
            res_hc: DeviceBuffer::alloc(&ctx, max_m * hc_dim * 2)?,
            xn_hc: DeviceBuffer::alloc(&ctx, max_m * hc_dim * 2)?,
            // Up to 16 rows with 8 partials each, or MAX_VERIFY_W rows with 2 partials.
            hc_lo_inj: DeviceBuffer::alloc(&ctx, hc_partial_rows * (lr + hc) * 4)?,
            hc_lo_bf16: DeviceBuffer::alloc(&ctx, max_m * lr * 2)?,
            hc_gate_bf16: DeviceBuffer::alloc(&ctx, max_m * hc_dim * 2)?,
            hc_inject: DeviceBuffer::alloc(&ctx, max_m * hc * 4)?,
            mixed_bf16: DeviceBuffer::alloc(&ctx, max_m * h * 2)?,
            blk_out: DeviceBuffer::alloc(&ctx, max_m * h * 2)?,
            ple_emb_host: HostMappedBuffer::alloc_zeroed(&ctx, max_m * cfg.ple_embed_dim.max(16) * 2)?,
            ple_emb_dev: DeviceBuffer::alloc(&ctx, max_m * cfg.ple_embed_dim.max(16) * 2)?,
            ple_kv_out: DeviceBuffer::alloc(&ctx, max_m * (hc + 1) * h * 2)?,
            ple_gated: DeviceBuffer::alloc(&ctx, max_m * hc_dim * 2)?,
            ple_normed: DeviceBuffer::alloc(&ctx, max_m * hc_dim * 2)?,
            gdn_qkvz: DeviceBuffer::alloc(&ctx, max_m * (cd + vd + 2 * nv) * 2)?,
            gdn_q: DeviceBuffer::alloc(&ctx, max_m * kd * 4)?,
            gdn_k: DeviceBuffer::alloc(&ctx, max_m * kd * 4)?,
            gdn_v: DeviceBuffer::alloc(&ctx, max_m * vd * 4)?,
            gdn_beta: DeviceBuffer::alloc(&ctx, max_m * nv * 4)?,
            gdn_decay: DeviceBuffer::alloc(&ctx, max_m * nv * 4)?,
            gdn_attn_raw: DeviceBuffer::alloc(&ctx, max_m * vd * 4)?,
            gdn_gated: DeviceBuffer::alloc(&ctx, max_m * vd * 2)?,
            gdn_wy_w: DeviceBuffer::alloc(&ctx, max_m * vd * 2)?,
            gdn_wy_u: DeviceBuffer::alloc(&ctx, max_m * vd * 2)?,
            gdn_wy_ksc: DeviceBuffer::alloc(&ctx, max_m * vd * 2)?,
            gdn_wy_qk: DeviceBuffer::alloc(&ctx, nv * max_m.div_ceil(32) * 1024 * 2)?,
            gdn_wy_g: DeviceBuffer::alloc(&ctx, nv * max_m * 4)?,
            gdn_tap_k: DeviceBuffer::alloc(&ctx, n_gdn * max_spec_m * kd * 4)?,
            gdn_tap_v: DeviceBuffer::alloc(&ctx, n_gdn * max_spec_m * vd * 4)?,
            gdn_tap_beta: DeviceBuffer::alloc(&ctx, n_gdn * max_spec_m * nv * 4)?,
            gdn_tap_decay: DeviceBuffer::alloc(&ctx, n_gdn * max_spec_m * nv * 4)?,
            gdn_tap_qkv: DeviceBuffer::alloc(&ctx, n_gdn * max_spec_m * (cd + vd + 2 * nv) * 2)?,
            gdn_ssm_ptrs: crate::weights::upload_bytes(&ctx, bytemuck::cast_slice(&s0_gdn_s))?,
            gdn_conv_ptrs: crate::weights::upload_bytes(&ctx, bytemuck::cast_slice(&s0_gdn_c))?,
            qsa_pack: DeviceBuffer::alloc(&ctx, max_m * qsa_pack_cols * 2)?,
            qsa_q: DeviceBuffer::alloc(&ctx, max_m * cfg.qsa_q_dim() * 2)?,
            qsa_gate: DeviceBuffer::alloc(&ctx, max_m * cfg.qsa_q_dim() * 2)?,
            qsa_idx_q: DeviceBuffer::alloc(&ctx, max_m * cfg.indexer_n_heads * cfg.indexer_head_dim * 2)?,
            qsa_attn_out: DeviceBuffer::alloc(&ctx, max_m * cfg.qsa_q_dim() * 2)?,
            qsa_pool_scores: DeviceBuffer::alloc(&ctx, qsa_scores_rows * max_pools * 4)?,
            qsa_sel_indices: DeviceBuffer::alloc(&ctx, qsa_scores_rows * (cfg.indexer_budget + cfg.indexer_compress_ratio) * 4)?,
            qsa_sel_counts: DeviceBuffer::alloc(&ctx, max_m * 4)?,
            qsa_split_lse: DeviceBuffer::alloc(&ctx, split_rows * cfg.num_attention_heads * max_splits * 2 * 4)?,
            qsa_split_acc: DeviceBuffer::alloc(&ctx, split_rows * cfg.num_attention_heads * max_splits * cfg.head_dim * 4)?,
            moe_logits: DeviceBuffer::alloc(&ctx, max_m * cfg.num_experts * 4)?,
            moe_ids: DeviceBuffer::alloc(&ctx, max_m * top_k * 4)?,
            moe_weights: DeviceBuffer::alloc(&ctx, max_m * top_k * 4)?,
            moe_dst2src: DeviceBuffer::alloc(&ctx, max_m * top_k * 4)?,
            moe_offsets: {
                let b = DeviceBuffer::alloc(&ctx, (cfg.num_experts + 640) * 4)?;
                b.zero()?;
                b
            },
            moe_xq: DeviceBuffer::alloc(&ctx, max_m * (h / 2))?,
            moe_xs: DeviceBuffer::alloc(&ctx, max_m * (h / 16))?,
            moe_xamax: DeviceBuffer::alloc(&ctx, max_m * 4)?,
            moe_mid_bf16: DeviceBuffer::alloc(&ctx, max_m * top_k * inter * 2)?,
            moe_mid_q: DeviceBuffer::alloc(&ctx, max_m * top_k * (inter / 2))?,
            moe_mid_s: DeviceBuffer::alloc(&ctx, max_m * top_k * (inter / 16))?,
            moe_mid_amax: DeviceBuffer::alloc(&ctx, max_m * top_k * 4)?,
            moe_partials: DeviceBuffer::alloc(&ctx, max_m * top_k * h * 4)?,
            shexp_w13: DeviceBuffer::alloc(&ctx, max_m * 2 * inter_sh * 2)?,
            shexp_mid: DeviceBuffer::alloc(&ctx, max_m * inter_sh * 2)?,
            shexp_out: DeviceBuffer::alloc(&ctx, max_m * h * 2)?,
            mxfp8_xq: DeviceBuffer::alloc(&ctx, max_m * hc_dim.max(5 * h).max(cfg.qsa_q_dim()).max(vd))?,
            mxfp8_xs: DeviceBuffer::alloc(&ctx, max_m * (hc_dim.max(5 * h).max(cfg.qsa_q_dim()).max(vd) / 32))?,
            argmax_scratch: DeviceBuffer::alloc(&ctx, argmax_vals_b + argmax_idxs_b)?,
            out_toks: DeviceBuffer::alloc(&ctx, max_spec_m * 4)?,
            logits_f32: DeviceBuffer::alloc(&ctx, logits_cap * weights.local_vocab * 4)?,
            sample_temps: DeviceBuffer::alloc(&ctx, MAX_BATCH_SLOTS * 4 * 4)?,
            sample_seeds: DeviceBuffer::alloc(&ctx, MAX_BATCH_SLOTS * 8)?,
            presence_first: HostMappedBuffer::alloc_zeroed(&ctx, n_slots * cfg.vocab_size)?,
            presence_penalty: HostMappedBuffer::alloc_zeroed(&ctx, n_slots * size_of::<f32>())?,
            df2_taps: DeviceBuffer::alloc(&ctx, max_m * 5 * h * 2)?,
            d_pos: DeviceBuffer::alloc(&ctx, MAX_BATCH_SLOTS * 4)?,
            d_anchor: DeviceBuffer::alloc(&ctx, MAX_BATCH_SLOTS * 4)?,
            d_accepted: DeviceBuffer::alloc(&ctx, MAX_BATCH_SLOTS * 4)?,
            verify_toks_host: HostMappedBuffer::alloc_zeroed(&ctx, max_spec_m * 4)?,
            round_out_host: HostMappedBuffer::alloc_zeroed(&ctx, (MAX_BATCH_SLOTS * 64).max(64) * 4)?,
            b_slot_ids: DeviceBuffer::alloc(&ctx, MAX_BATCH_SLOTS * 4)?,
            b_slot_pos: DeviceBuffer::alloc(&ctx, max_spec_m * 4)?,
            b_table_ple: crate::weights::upload_bytes(&ctx, bytemuck::cast_slice(&h_ple))?,
            b_table_gdn_s: crate::weights::upload_bytes(&ctx, bytemuck::cast_slice(&h_gdn_s))?,
            b_table_gdn_c: crate::weights::upload_bytes(&ctx, bytemuck::cast_slice(&h_gdn_c))?,
            b_table_qsa: crate::weights::upload_bytes(&ctx, bytemuck::cast_slice(&h_qsa))?,
            b_out_ple: DeviceBuffer::alloc(&ctx, MAX_BATCH_SLOTS * 8)?,
            b_out_gdn_s: DeviceBuffer::alloc(&ctx, n_gdn * MAX_BATCH_SLOTS * 8)?,
            b_out_gdn_c: DeviceBuffer::alloc(&ctx, n_gdn * MAX_BATCH_SLOTS * 8)?,
            b_out_qsa: DeviceBuffer::alloc(&ctx, n_qsa * max_spec_m * 5 * 8)?,
            max_pools,
            qsa_scores_rows,
            logits_cap,
        };

        let persistent_grid = kernels.persistent_cta_grid("ink2_nvfp4_mlp_persistent", 128, 2).unwrap_or(kernels.sm_count);
        let (free_end, _) = ctx.mem_info()?;
        let vram_used = total_vram.saturating_sub(free_end);
        let _ = free_before;

        Ok(Self {
            full_cfg,
            cfg,
            opts,
            ctx_cap: slot_ctx_cap,
            chunk: eff_chunk,
            hc_split_limit,
            n_slots,
            slot_ctx_cap,
            device_name,
            sm,
            ctx,
            stream,
            kernels,
            weights,
            dflash2,
            slots,
            prefix: PromptCache::default(),
            scratch,
            tp_ep,
            persistent_grid,
            vision: Default::default(),
            graph_m1_short: None,
            graph_m1_long: None,
            graph_df2: std::collections::HashMap::new(),
            graph_batch_short: [None, None, None, None, None, None],
            graph_batch_spec: std::collections::HashMap::new(),
            graph_batch_df2: std::collections::HashMap::new(),
            suffix: SuffixHashTable::new(),
            cur_batch_spec_w: 8,
            max_m,
            vram_used,
        })
    }

    pub fn device_name(&self) -> &str { &self.device_name }
    pub fn sm(&self) -> Sm { self.sm }
    pub fn has_draft(&self) -> bool { self.dflash2.is_some() }
    pub fn kv_fp8(&self) -> bool { self.opts.kv_fp8 }
    pub fn num_slots(&self) -> usize { self.n_slots }
    pub fn slot_ctx_cap(&self) -> usize { self.slot_ctx_cap }
    pub fn vram_used_bytes(&self) -> usize { self.vram_used }

    pub fn reset(&mut self) -> Result<()> {
        self.ctx.bind()?;
        self.reset_seq_slot(0)?;
        self.suffix.clear();
        if let Some(df2) = &mut self.dflash2 {
            df2.reset(&self.stream)?;
        }
        self.stream.synchronize()
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        self.ctx.bind()?;
        ensure!(slot < self.n_slots, "slot {slot} >= n_slots {}", self.n_slots);
        if slot == 0 { self.prefix.invalidate(); }
        let s = &mut self.slots[slot];
        s.ple_hist.zero_async(&self.stream)?;
        for g in &s.gdn {
            g.ssm_state.zero_async(&self.stream)?;
            g.conv_state.zero_async(&self.stream)?;
        }
        for q in &s.qsa {
            q.idx_k_tail.zero_async(&self.stream)?;
        }
        s.ple_prev = [None, None];
        s.pos = 0;
        s.suffix.clear();
        let v = self.cfg.vocab_size;
        self.scratch.presence_first.host_slice_mut()[slot * v..(slot + 1) * v].fill(0);
        Ok(())
    }

    fn fill_ple_host_seq(&mut self, slot: usize, toks: &[u32], advance_prev: bool) {
        let Some(ple) = &self.weights.ple_table else {
            return;
        };
        let mut prev = self.slots[slot].ple_prev;
        let dst_bytes = self.scratch.ple_emb_host.host_slice_mut();
        let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_bytes);
        let ed = self.cfg.ple_embed_dim;
        for (i, &tok) in toks.iter().enumerate() {
            ple.gather_token_bf16(tok, &prev, &mut dst_u16[i * ed..(i + 1) * ed]);
            prev = [Some(tok), prev[0]];
        }
        if advance_prev {
            self.slots[slot].ple_prev = prev;
        }
    }

    fn fill_ple_host_batched(&mut self, slot_ids: &[usize], toks: &[u32]) {
        let Some(ple) = &self.weights.ple_table else {
            return;
        };
        let dst_bytes = self.scratch.ple_emb_host.host_slice_mut();
        let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_bytes);
        let ed = self.cfg.ple_embed_dim;
        for (b, (&sl, &tok)) in slot_ids.iter().zip(toks.iter()).enumerate() {
            let prev = self.slots[sl].ple_prev;
            ple.gather_token_bf16(tok, &prev, &mut dst_u16[b * ed..(b + 1) * ed]);
            self.slots[sl].ple_prev = [Some(tok), prev[0]];
        }
    }

    /// Launch Hyper-Connection mix (`hc_down_inject -> silu_split -> hc_up_mix_fused` or prefill GEMM).
    #[allow(clippy::too_many_arguments)]
    fn launch_hc_mix(
        &self,
        hc_w: &crate::qwen4_weights::Qwen4HcWeights,
        m: usize,
        verify_rows: bool,
        down_splits: u32,
        tap_col_off: Option<usize>,
        mxfp8_sc: Option<(u64, u64)>,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_dim();
        let lr = self.cfg.hc_lowrank;
        let down_rows = if hc_w.has_inject { lr + hc } else { lr };
        let use_pdl = !env_flag("INK_NO_PDL");

        // 1. `lo_inj_f32 = W_down_inject @ xn_hc`
        // Single-slot verification must reduce each token like ordinary decode. The
        // eight-way tensor-core sum rounds differently from the two-way warp sum.
        let rowwise = (m == 1 || verify_rows) && !env_flag("Q4_NO_HC_DOWN_M1");
        let split_enabled = hc_dim == 8192 && !env_flag("Q4_NO_HC_DOWN_SK");
        let split_small = m <= 16 && self.kernels.sm_count >= 128;
        let down_fp8 = hc_w.down_inject.fp8_ptrs().filter(|_| split_enabled && (rowwise || split_small));
        let split_k = if let Some((wd_codes, wd_scales)) = down_fp8 {
            let mut da = Q4HcMixArgs {
                xn_bf16: self.scratch.xn_hc.ptr(),
                w_down_codes: wd_codes,
                w_down_scales: wd_scales,
                part_buf: self.scratch.hc_lo_inj.ptr(),
                m: m as i32,
                hidden: h as i32,
                hc: hc as i32,
                lr: lr as i32,
                has_inject: i32::from(hc_w.has_inject),
                ..Default::default()
            };
            // On GB10 the 4-token x 2-output tile amortizes FP8 loads for
            // widths 8 and 16. Width 4 has too few warps with streaming weights.
            let tiled = rowwise && self.sm == Sm::Sm121a && matches!(m, 8 | 16)
                && matches!(down_rows, 256 | 260);
            // RTX6-005: the smaller tile wins only on 16-row verification.
            let rtx_tile = verify_rows && rowwise && m == 16 && matches!(down_rows, 256 | 260)
                && self.dflash2.as_ref().is_some_and(|df| df.rtx_single);
            let (kernel, grid) = if rtx_tile {
                ("q4_hc_down_2x2_fp8", [(down_rows as u32).div_ceil(8), 2, (m / 2) as u32])
            } else if tiled {
                ("q4_hc_down_4x2_fp8", [(down_rows as u32).div_ceil(8), 2, (m / 4) as u32])
            } else if rowwise {
                ("q4_hc_down_m1_fp8", [(down_rows as u32).div_ceil(4), 2, m as u32])
            } else {
                ("q4_hc_down_splitk_fp8", [(down_rows as u32).div_ceil(16), 8, 1])
            };
            let mut lcfg_d = LaunchConfig::new(grid, [128, 1, 1], &self.stream);
            lcfg_d.pdl = use_pdl;
            unsafe { self.kernels.launch(kernel, &lcfg_d, &mut da)? };
            grid[1] as i32
        } else if down_splits > 1 && split_enabled {
            if hc_w.down_inject.as_ref().gemm_f32_splitk_ex(
                &self.kernels,
                &self.stream,
                self.scratch.xn_hc.ptr(),
                self.scratch.hc_lo_inj.ptr(),
                m,
                down_rows,
                hc_dim,
                down_splits,
                mxfp8_sc,
            )? {
                down_splits as i32
            } else {
                hc_w.down_inject.as_ref().gemm_f32_ex(
                    &self.kernels,
                    &self.stream,
                    self.scratch.xn_hc.ptr(),
                    self.scratch.hc_lo_inj.ptr(),
                    m,
                    down_rows,
                    hc_dim,
                    mxfp8_sc,
                )?;
                1
            }
        } else {
            hc_w.down_inject.as_ref().gemm_f32_ex(
                &self.kernels,
                &self.stream,
                self.scratch.xn_hc.ptr(),
                self.scratch.hc_lo_inj.ptr(),
                m,
                down_rows,
                hc_dim,
                mxfp8_sc,
            )?;
            1
        };

        // 2. `lo_bf16 = silu(lo / hc)`, `inject = inj / hc`
        let mut sa = Q4HcMixArgs {
            part_buf: self.scratch.hc_lo_inj.ptr(),
            lo_bf16: self.scratch.hc_lo_bf16.ptr(),
            inject_out: if hc_w.has_inject { self.scratch.hc_inject.ptr() } else { 0 },
            m: m as i32,
            hidden: h as i32,
            hc: hc as i32,
            lr: lr as i32,
            has_inject: i32::from(hc_w.has_inject),
            is_mxfp8: split_k,
            ..Default::default()
        };
        let mut lcfg_s = LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream);
        lcfg_s.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_hc_silu_split", &lcfg_s, &mut sa)? };

        let (tap_out, tap_stride, tap_off) = match tap_col_off {
            Some(off) => (self.scratch.df2_taps.ptr(), (5 * h) as i32, off as i32),
            None => (0, 0, 0),
        };

        // 3. `mixed = mean_c(xn_hc[c] * sigmoid(W_up @ lo_bf16))`
        // Fused hardware FP8->F16 Tensor-Core `q4_hc_up_mix_tc` for `1 <= m <= 16` (100% row-invariant bit-exact,
        // eliminates 81 `[M, 8192]` DRAM round-trips and 81 `q4_hc_gate_mix` launches per step!).
        if m <= 16 && lr == 256 && hc == 4 {
            if let Some((wu_codes, wu_scales)) = hc_w.up.fp8_ptrs() {
                let mut ua = Q4HcMixArgs {
                    xn_bf16: self.scratch.xn_hc.ptr(),
                    w_up_codes: wu_codes,
                    w_up_scales: wu_scales,
                    lo_bf16: self.scratch.hc_lo_bf16.ptr(),
                    mixed_out: self.scratch.mixed_bf16.ptr(),
                    tap_out,
                    m: m as i32,
                    hidden: h as i32,
                    hc: hc as i32,
                    lr: lr as i32,
                    is_mxfp8: 0,
                    tap_stride,
                    tap_col_off: tap_off,
                    ..Default::default()
                };
                let mut lcfg_u = LaunchConfig::new([(h as u32).div_ceil(16), 1, 1], [128, 1, 1], &self.stream);
                lcfg_u.pdl = use_pdl;
                return unsafe { self.kernels.launch("q4_hc_up_mix_tc", &lcfg_u, &mut ua) };
            }
        }
        {
            hc_w.up.as_ref().gemm_bf16_ex(
                &self.kernels,
                &self.stream,
                self.scratch.hc_lo_bf16.ptr(),
                self.scratch.hc_gate_bf16.ptr(),
                m,
                hc_dim,
                lr,
                mxfp8_sc,
            )?;
            let mut ga = Q4HcMixArgs {
                xn_bf16: self.scratch.xn_hc.ptr(),
                gate_f32: self.scratch.hc_gate_bf16.ptr(),
                mixed_out: self.scratch.mixed_bf16.ptr(),
                tap_out,
                m: m as i32,
                hidden: h as i32,
                hc: hc as i32,
                lr: lr as i32,
                tap_stride,
                tap_col_off: tap_off,
                ..Default::default()
            };
            let mut lcfg_g = LaunchConfig::new([(h as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream);
            lcfg_g.pdl = use_pdl;
            unsafe { self.kernels.launch("q4_hc_gate_mix", &lcfg_g, &mut ga)? };
        }
        Ok(())
    }

    /// Launch MoE (256 experts, top-8 softmax) + Shared Expert for `m` tokens (`mixed_bf16 -> blk_out`).
    fn launch_moe_and_shexp(
        &self,
        lw: &Qwen4LayerWeights,
        m: usize,
        mxfp8_sc: Option<(u64, u64)>,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let e = self.cfg.num_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let inter = self.cfg.moe_intermediate_size;
        let inter_sh = self.cfg.shared_expert_intermediate_size;
        let use_pdl = !env_flag("INK_NO_PDL");

        // 1. Shared Expert (`w13 -> swiglu_gated -> down`)
        lw.shexp_w13.as_ref().gemm_bf16_ex(
            &self.kernels,
            &self.stream,
            self.scratch.mixed_bf16.ptr(),
            self.scratch.shexp_w13.ptr(),
            m,
            2 * inter_sh,
            h,
            mxfp8_sc,
        )?;
        let mut sh_a = Q4ShexpArgs {
            w13_out: self.scratch.shexp_w13.ptr(),
            gate_inp_w: lw.shexp_gate_inp.ptr(),
            x_in: self.scratch.mixed_bf16.ptr(),
            mid_out: self.scratch.shexp_mid.ptr(),
            m: m as i32,
            hidden: h as i32,
            inter: inter_sh as i32,
            top_k: top_k as i32,
            ..Default::default()
        };
        let mut lcfg_sh = LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream);
        lcfg_sh.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_shexp_swiglu_gated", &lcfg_sh, &mut sh_a)? };
        lw.shexp_down.as_ref().gemm_bf16_ex(
            &self.kernels,
            &self.stream,
            self.scratch.shexp_mid.ptr(),
            self.scratch.shexp_out.ptr(),
            m,
            h,
            inter_sh,
            mxfp8_sc,
        )?;

        // 2. Routed MoE (`ink2_moe_prep_fused` for `m <= 64`, or `launch_bf16_linear_f32` + `route_topk8` + `build_offsets` + `quant_x` for prefill)
        let DevExperts::Nvfp4 {
            w13,
            w13_scale,
            w13_amax,
            w13_denom,
            w2,
            w2_scale,
            w2_amax,
            w2_denom,
            repacked,
        } = &lw.experts
        else {
            bail!("Qwen4Cuda requires NVFP4 experts");
        };

        let use_m8 = m <= 64 && *repacked && !env_flag("Q4_NO_MOE_M8");
        if m <= 64 {
            let mut pf = Ink2MoePrepFusedArgs {
                x: self.scratch.mixed_bf16.ptr(),
                gate_w: lw.gate_w.ptr(),
                bias: 0,
                logits_scratch: self.scratch.moe_logits.ptr(),
                out_ids: self.scratch.moe_ids.ptr(),
                out_weights: self.scratch.moe_weights.ptr(),
                dst2src: self.scratch.moe_dst2src.ptr(),
                expert_offsets: self.scratch.moe_offsets.ptr(),
                x_q: self.scratch.moe_xq.ptr(),
                x_scale: self.scratch.moe_xs.ptr(),
                x_amax: self.scratch.moe_xamax.ptr(),
                tokens: m as i32,
                hidden: h as i32,
                n_experts: e as i32,
                top_k: top_k as i32,
                route_scale: 1.0,
                is_mxfp8: (if use_m8 { 4 } else { 0 }) | 8, // bit 2 = want_bdesc, bit 3 = softmax_route!
            };
            let rtr_ctas = if e == 256 && h == 2048 {
                64u32 // split2_q4_rtr: 64 CTAs saturating Blackwell SMs (-0.47ms/round!)
            } else {
                (e as u32).div_ceil(8)
            };
            let mut lcfg_pf = LaunchConfig::new([m as u32 + rtr_ctas, 1, 1], [256, 1, 1], &self.stream);
            lcfg_pf.pdl = use_pdl;
            unsafe { self.kernels.launch("ink2_moe_prep_fused", &lcfg_pf, &mut pf)? };
        } else {
            crate::weights::launch_bf16_linear_f32(
                &self.kernels,
                &self.stream,
                self.scratch.mixed_bf16.ptr(),
                lw.gate_w.ptr(),
                self.scratch.moe_logits.ptr(),
                m,
                e,
                h,
            )?;
            let mut ra = Ink2RouteArgs {
                logits: self.scratch.moe_logits.ptr(),
                bias: 0,
                out_ids: self.scratch.moe_ids.ptr(),
                out_weights: self.scratch.moe_weights.ptr(),
                tokens: m as i32,
                n_experts: e as i32,
                top_k: top_k as i32,
                logits_is_bf16: 2, // softmax routing!
                route_scale: 1.0,
                _pad: 0,
            };
            unsafe { self.kernels.launch("ink2_route_topk8", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut ra)? };
            let mut ba = Ink2MoeBuildOffsetsArgs {
                ids: self.scratch.moe_ids.ptr(),
                dst2src: self.scratch.moe_dst2src.ptr(),
                expert_offsets: self.scratch.moe_offsets.ptr(),
                total_pairs: (m * top_k) as i32,
                n_experts: e as i32,
            };
            unsafe { self.kernels.launch("ink2_moe_build_offsets", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut ba)? };
            let mut qa = Ink2MoeNvfp4Args {
                x: self.scratch.mixed_bf16.ptr(),
                x_q: self.scratch.moe_xq.ptr(),
                x_scale: self.scratch.moe_xs.ptr(),
                x_amax: self.scratch.moe_xamax.ptr(),
                tokens: m as i32,
                hidden: h as i32,
                ..Default::default()
            };
            unsafe { self.kernels.launch("ink2_nvfp4_quant_x", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut qa)? };
        }

        // 3. NVFP4 MoE W13 + SwiGLU + quant_mid + W2 (`_pad = repacked | 4` enables Qwen4 dual-amax + post-W2 router weight!)
        let mut ma = Ink2MoeNvfp4Args {
            x: self.scratch.mixed_bf16.ptr(),
            ids: self.scratch.moe_ids.ptr(),
            weights: self.scratch.moe_weights.ptr(),
            dst2src: self.scratch.moe_dst2src.ptr(),
            expert_offsets: self.scratch.moe_offsets.ptr(),
            w13: w13.ptr(),
            w13_scale: w13_scale.ptr(),
            w13_amax: w13_amax.ptr(),
            w13_denom: w13_denom.ptr(),
            w2: w2.ptr(),
            w2_scale: w2_scale.ptr(),
            w2_amax: w2_amax.ptr(),
            w2_denom: w2_denom.ptr(),
            x_q: self.scratch.moe_xq.ptr(),
            x_scale: self.scratch.moe_xs.ptr(),
            x_amax: self.scratch.moe_xamax.ptr(),
            mid_bf16: self.scratch.moe_mid_bf16.ptr(),
            mid_q: self.scratch.moe_mid_q.ptr(),
            mid_scale: self.scratch.moe_mid_s.ptr(),
            mid_amax: self.scratch.moe_mid_amax.ptr(),
            partials: self.scratch.moe_partials.ptr(),
            out: self.scratch.blk_out.ptr(),
            tokens: m as i32,
            hidden: h as i32,
            inter: inter as i32,
            n_experts: e as i32,
            top_k: top_k as i32,
            gate_cap: 0.0,
            up_cap: 0.0,
            _pad: i32::from(*repacked) | 4, // bit 2 = qwen4_moe!
        };

        let split_m64 = use_m8 && m == 1;
        ma._pad = i32::from(*repacked) | 4 | if split_m64 { 8 } else { 0 }; // bit 2 = qwen4_moe, bit 3 = 64 rows/CTA on m=1

        if use_m8 {
            let max_batches = (m * top_k).min(512) as u32;
            let tile_rows = if split_m64 { 64 } else { 128 };
            let groups_w13 = (2 * inter).div_ceil(tile_rows) as u32;
            let mut lcfg_w13 = LaunchConfig::new([max_batches, groups_w13, 1], [128, 1, 1], &self.stream);
            lcfg_w13.pdl = use_pdl;
            unsafe { self.kernels.launch("ink2_nvfp4_w13_m8", &lcfg_w13, &mut ma)? };

            let mut lcfg_qm = LaunchConfig::new([(m * top_k) as u32, 1, 1], [128, 1, 1], &self.stream);
            lcfg_qm.pdl = use_pdl;
            unsafe { self.kernels.launch("ink2_nvfp4_quant_mid", &lcfg_qm, &mut ma)? };

            let groups_w2 = h.div_ceil(tile_rows) as u32;
            let mut lcfg_w2 = LaunchConfig::new([max_batches, groups_w2, 1], [128, 1, 1], &self.stream);
            lcfg_w2.pdl = use_pdl;
            unsafe { self.kernels.launch("ink2_nvfp4_w2_m8", &lcfg_w2, &mut ma)? };
        } else {
            let grid_pool = self.persistent_grid.max(self.kernels.sm_count);
            let mut lcfg_w13 = LaunchConfig::new([grid_pool, 1, 1], [128, 1, 1], &self.stream);
            lcfg_w13.pdl = use_pdl;
            unsafe { self.kernels.launch("ink2_nvfp4_w13_swiglu", &lcfg_w13, &mut ma)? };

            let mut lcfg_qm = LaunchConfig::new([(m * top_k) as u32, 1, 1], [128, 1, 1], &self.stream);
            lcfg_qm.pdl = use_pdl;
            unsafe { self.kernels.launch("ink2_nvfp4_quant_mid", &lcfg_qm, &mut ma)? };

            unsafe { self.kernels.launch("ink2_nvfp4_w2", &lcfg_w13, &mut ma)? };
        }
        Ok(())
    }

    /// Core 40-layer forward pass (`tok_ids_ptr [m]` -> `mixed_bf16 [m, H]` ready for LM head).
    /// - `batched == false`: single-slot `slot` (`m = 1`, `m = 8` verify, or `m = prefill chunk`).
    ///   If `d_pos != 0`, uses device `*d_pos` (CUDA-Graph safe!).
    ///   If `spec_verify`, leaves GDN/PLE state untouched and records GDN taps for `q4_gdn_commit_all`!
    /// - `batched == true`: `m = B` for decode, `m = B * W` for speculative verification.
    #[allow(clippy::too_many_arguments)]
    fn forward_body(
        &self,
        slot: usize,
        tok_ids_ptr: u64,
        m: usize,
        start_pos: usize,
        d_pos: u64,
        spec_verify: bool,
        batched: bool,
        capture_df2_taps: bool,
        force_dense_qsa: bool,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let hc_dim = self.cfg.hc_dim();
        ensure!(
            m <= self.max_m,
            "Qwen4 forward_body m={m} exceeds max_m={} (chunk={})",
            self.max_m,
            self.chunk
        );
        let use_pdl = !env_flag("INK_NO_PDL");
        let mxfp8_sc = if m > 16 {
            Some((self.scratch.mxfp8_xq.ptr(), self.scratch.mxfp8_xs.ptr()))
        } else {
            None
        };
        let state_is_bf16 = self.n_slots > 1 || env_flag("Q4_SSM_BF16");

        let hc_splits = hc_down_splits(m, self.hc_split_limit);

        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }

        // 1. Token embedding + 4-stream HC init
        let mut ea = Q4EmbedHcArgs {
            tokens: tok_ids_ptr,
            embed_w: self.weights.embed_w.ptr(),
            res_hc: self.scratch.res_hc.ptr(),
            m: m as i32,
            hidden: h as i32,
            hc: hc as i32,
            _pad: 0,
        };
        let mut lcfg_e = LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream);
        lcfg_e.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_embed_hc", &lcfg_e, &mut ea)? };

        if let Some(prompt) = self.vision.prompt.as_ref() {
            prompt.inject(&self.kernels, &self.stream, start_pos, m, hc, self.scratch.res_hc.ptr(), true)?;
        }
        let df2_taps = self.dflash2.as_ref().map(|d| d.cfg.target_layer_ids.as_slice());

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for (l, lw) in self.weights.layers.iter().enumerate() {
            // Optional PLE at Layer 1 (before attn_hc!)
            if let Some(ple_w) = &lw.ple {
                // Fast 1-shot async UVA copy `ple_emb_host -> ple_emb_dev` (`2us` vs `2.32ms` repeated PCIe reads!)
                crate::runtime::copy_uva_async(
                    self.scratch.ple_emb_dev.ptr(),
                    self.scratch.ple_emb_host.ptr(),
                    m * self.cfg.ple_embed_dim * 2,
                    &self.stream,
                )?;
                // Project `ple_emb_dev [m, ple_embed_dim]` -> `ple_kv_out [m, (hc+1)*H]`
                ple_w.kv_proj.as_ref().gemm_bf16_ex(
                    &self.kernels,
                    &self.stream,
                    self.scratch.ple_emb_dev.ptr(),
                    self.scratch.ple_kv_out.ptr(),
                    m,
                    (hc + 1) * h,
                    self.cfg.ple_embed_dim,
                    mxfp8_sc,
                )?;
                let mut pa = Q4PleArgs {
                    res_hc: self.scratch.res_hc.ptr(),
                    ple_kv: self.scratch.ple_kv_out.ptr(),
                    norm_key: ple_w.norm_key.ptr(),
                    norm_query: ple_w.norm_query.ptr(),
                    norm_conv: ple_w.norm_conv.ptr(),
                    conv1d_w: ple_w.conv1d.ptr(),
                    conv_hist: if batched { 0 } else { self.slots[slot].ple_hist.ptr() },
                    gated_buf: self.scratch.ple_gated.ptr(),
                    normed_buf: self.scratch.ple_normed.ptr(),
                    d_accepted: 0,
                    slot_hist_ptrs: if batched { self.scratch.b_out_ple.ptr() } else { 0 },
                    m: m as i32,
                    hidden: h as i32,
                    hc: hc as i32,
                    kern: self.cfg.ple_conv_kernel_size as i32,
                    dil: self.cfg.ngram_size as i32,
                    accepted: if batched && spec_verify { self.cur_batch_spec_w as i32 } else { 0 },
                    update_hist: i32::from(!spec_verify),
                    eps: self.cfg.rms_norm_eps,
                };
                let mut lcfg_pg = LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream);
                lcfg_pg.pdl = use_pdl;
                unsafe { self.kernels.launch("q4_ple_gate_norm", &lcfg_pg, &mut pa)? };

                let mut lcfg_pc = LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream);
                lcfg_pc.pdl = use_pdl;
                unsafe { self.kernels.launch("q4_ple_conv_add", &lcfg_pc, &mut pa)? };
            }

            // Attn HC norm (for l == 0 or PLE layer; for l > 0 non-PLE, fused with previous layer's MLP combine!)
            if l == 0 || lw.ple.is_some() {
                let mut na = Q4HcNormArgs {
                    res_hc: self.scratch.res_hc.ptr(),
                    blk_out: 0,
                    shexp_out: 0,
                    inject: 0,
                    w_norm: lw.attn_hc.norm.ptr(),
                    xn_out: self.scratch.xn_hc.ptr(),
                    m: m as i32,
                    hidden: h as i32,
                    hc: hc as i32,
                    eps: self.cfg.rms_norm_eps,
                };
                let mut lcfg_n = LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream);
                lcfg_n.pdl = use_pdl;
                unsafe { self.kernels.launch("q4_hc_combine_norm", &lcfg_n, &mut na)? };
            }

            // DFlash2 taps: layer `tid + 1`'s `attn_hc` mixed output (e.g. `l in [20, 24, 28, 32, 36]`)!
            let tap_col_off = if capture_df2_taps && l > 0 {
                df2_taps.and_then(|ids| ids.iter().position(|&tid| tid + 1 == l)).map(|ti| ti * h)
            } else {
                None
            };
            self.launch_hc_mix(&lw.attn_hc, m, spec_verify && !batched, hc_splits, tap_col_off, mxfp8_sc)?;

            // Token Mixer: GDN or QSA
            match &lw.mixer {
                Qwen4MixerWeights::Gdn(gw) => {
                    let cd = self.cfg.gdn_conv_dim();
                    let vd = self.cfg.gdn_val_dim();
                    let kd = self.cfg.gdn_key_dim();
                    let nv = self.cfg.linear_num_value_heads;
                    let nk = self.cfg.linear_num_key_heads;
                    let ds = self.cfg.linear_value_head_dim;

                    let seq_w = if batched && spec_verify { self.cur_batch_spec_w } else if batched { 1usize } else { m };
                    let batch_b = if batched { m / seq_w } else { 1usize };
                    let tap_layer_stride = if batched { m } else { MAX_VERIFY_W };
                    let qkvz_stride = cd + vd + 2 * nv;
                    let qkvz_dst = if spec_verify {
                        self.scratch.gdn_tap_qkv.ptr() + (gdn_idx * tap_layer_stride * qkvz_stride * 2) as u64
                    } else {
                        self.scratch.gdn_qkvz.ptr()
                    };
                    gw.qkvz_ba.as_ref().gemm_bf16_ex(&self.kernels, &self.stream, self.scratch.mixed_bf16.ptr(), qkvz_dst, m, qkvz_stride, h, mxfp8_sc)?;

                    let (k_dst, v_dst, b_dst, d_dst) = if spec_verify {
                        (
                            self.scratch.gdn_tap_k.ptr() + (gdn_idx * tap_layer_stride * kd * 4) as u64,
                            self.scratch.gdn_tap_v.ptr() + (gdn_idx * tap_layer_stride * vd * 4) as u64,
                            self.scratch.gdn_tap_beta.ptr() + (gdn_idx * tap_layer_stride * nv * 4) as u64,
                            self.scratch.gdn_tap_decay.ptr() + (gdn_idx * tap_layer_stride * nv * 4) as u64,
                        )
                    } else {
                        (
                            self.scratch.gdn_k.ptr(),
                            self.scratch.gdn_v.ptr(),
                            self.scratch.gdn_beta.ptr(),
                            self.scratch.gdn_decay.ptr(),
                        )
                    };

                    let mut gp = Q4GdnPrepArgs {
                        qkvz: qkvz_dst,
                        ba: 0, // packed at offset `cd + vd` inside `qkvz`!
                        conv1d_w: gw.conv1d.ptr(),
                        dt_bias: gw.dt_bias.ptr(),
                        ssm_a: gw.ssm_a.ptr(),
                        conv_state: if batched { 0 } else { self.slots[slot].gdn[gdn_idx].conv_state.ptr() },
                        slot_conv_ptrs: if batched {
                            self.scratch.b_out_gdn_c.ptr() + (gdn_idx * batch_b * 8) as u64
                        } else {
                            0
                        },
                        q_out: self.scratch.gdn_q.ptr(),
                        k_out: k_dst,
                        v_out: v_dst,
                        beta_out: b_dst,
                        decay_out: d_dst,
                        m: m as i32,
                        n_k_heads: nk as i32,
                        n_v_heads: nv as i32,
                        d_state: ds as i32,
                        kern: self.cfg.linear_conv_kernel_dim as i32,
                        update_conv: i32::from(!spec_verify),
                        eps: self.cfg.rms_norm_eps,
                        _pad: if batched && spec_verify { seq_w as i32 } else { 0 },
                    };
                    if !batched && m > 16 {
                        let mut lcfg_gp = LaunchConfig::new([(2 * nk + nv + 1) as u32, (m as u32).div_ceil(16), 1], [128, 1, 1], &self.stream);
                        lcfg_gp.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_prep_prefill", &lcfg_gp, &mut gp)? };
                        if !spec_verify {
                            let mut lcfg_ct = LaunchConfig::new([(cd as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream);
                            lcfg_ct.pdl = use_pdl;
                            unsafe { self.kernels.launch("q4_gdn_conv_tail", &lcfg_ct, &mut gp)? };
                        }
                    } else {
                        let mut lcfg_gp = LaunchConfig::new([(2 * nk + nv + 1) as u32, if batched { batch_b as u32 } else { 1 }, 1], [128, 1, 1], &self.stream);
                        lcfg_gp.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_prep", &lcfg_gp, &mut gp)? };
                    }

                    let mut gd = Q4GdnDeltaArgs {
                        q_in: self.scratch.gdn_q.ptr(),
                        k_in: k_dst,
                        v_in: v_dst,
                        beta_in: b_dst,
                        decay_in: d_dst,
                        qkvz: qkvz_dst,
                        ssm_norm: gw.ssm_norm.ptr(),
                        ssm_state: if batched { 0 } else { self.slots[slot].gdn[gdn_idx].ssm_state.ptr() },
                        slot_ssm_ptrs: if batched {
                            self.scratch.b_out_gdn_s.ptr() + (gdn_idx * batch_b * 8) as u64
                        } else {
                            0
                        },
                        attn_raw: self.scratch.gdn_attn_raw.ptr(),
                        gated_out: self.scratch.gdn_gated.ptr(),
                        seq_tokens: seq_w as i32,
                        batch_b: batch_b as i32,
                        n_k_heads: nk as i32,
                        n_v_heads: nv as i32,
                        d_state: ds as i32,
                        state_is_bf16: i32::from(state_is_bf16),
                        update_state: i32::from(!spec_verify),
                        sigmoid_gate: i32::from(self.cfg.gdn_sigmoid_gate),
                        eps: self.cfg.rms_norm_eps,
                        _pad: (2 * nv) as i32,
                    };
                    if !batched && m >= 32 && !env_flag("Q4_NO_GDN_CHUNK32") {
                        let n_chunks = m.div_ceil(32) as u32;
                        let mut wy_p = Q4GdnDeltaArgs {
                            q_in: self.scratch.gdn_q.ptr(),
                            k_in: k_dst,
                            v_in: v_dst,
                            beta_in: b_dst,
                            decay_in: d_dst,
                            qkvz: self.scratch.gdn_wy_ksc.ptr(),
                            ssm_norm: 0,
                            ssm_state: self.scratch.gdn_wy_w.ptr(),
                            slot_ssm_ptrs: self.scratch.gdn_wy_qk.ptr(),
                            attn_raw: self.scratch.gdn_wy_g.ptr(),
                            gated_out: self.scratch.gdn_wy_u.ptr(),
                            seq_tokens: m as i32,
                            batch_b: 1,
                            n_k_heads: nk as i32,
                            n_v_heads: nv as i32,
                            d_state: ds as i32,
                            state_is_bf16: i32::from(state_is_bf16),
                            update_state: i32::from(!spec_verify),
                            sigmoid_gate: i32::from(self.cfg.gdn_sigmoid_gate),
                            eps: self.cfg.rms_norm_eps,
                            _pad: (2 * nv) as i32,
                        };
                        let mut lcfg_wyp = LaunchConfig::new([nv as u32, n_chunks, 1], [256, 1, 1], &self.stream);
                        lcfg_wyp.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_wy_prep_chunk32", &lcfg_wyp, &mut wy_p)? };

                        let mut wy_r = gd;
                        wy_r.k_in = self.scratch.gdn_wy_w.ptr();
                        wy_r.v_in = self.scratch.gdn_wy_u.ptr();
                        wy_r.beta_in = self.scratch.gdn_wy_g.ptr();
                        wy_r.decay_in = self.scratch.gdn_wy_qk.ptr();
                        wy_r.qkvz = self.scratch.gdn_wy_ksc.ptr();
                        let mut lcfg_gd = LaunchConfig::new([nv as u32, 8, 1], [64, 1, 1], &self.stream);
                        lcfg_gd.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_prefill_chunk32", &lcfg_gd, &mut wy_r)? };

                        let mut lcfg_ng = LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream);
                        lcfg_ng.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_norm_gate", &lcfg_ng, &mut gd)? };
                    } else if seq_w >= 4 {
                        let mut lcfg_gd = LaunchConfig::new([nv as u32, batch_b as u32, 1], [512, 1, 1], &self.stream);
                        lcfg_gd.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_deltarule_fast", &lcfg_gd, &mut gd)? };
                        let mut lcfg_ng = LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream);
                        lcfg_ng.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_norm_gate", &lcfg_ng, &mut gd)? };
                    } else {
                        let mut lcfg_gd = LaunchConfig::new([nv as u32, if batched { m as u32 } else { 1 }, 1], [512, 1, 1], &self.stream);
                        lcfg_gd.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_gdn_deltarule", &lcfg_gd, &mut gd)? };
                    }

                    gw.out_proj.as_ref().gemm_bf16_ex(
                        &self.kernels,
                        &self.stream,
                        self.scratch.gdn_gated.ptr(),
                        self.scratch.blk_out.ptr(),
                        m,
                        h,
                        vd,
                        mxfp8_sc,
                    )?;
                    gdn_idx += 1;
                }
                Qwen4MixerWeights::Qsa(qw) => {
                    let nh = self.cfg.num_attention_heads;
                    let nkv = self.cfg.num_key_value_heads;
                    let hd = self.cfg.head_dim;
                    let inh = self.cfg.indexer_n_heads;
                    let ihd = self.cfg.indexer_head_dim;
                    let kp = self.cfg.indexer_compress_ratio;
                    let qsa_pack_cols = nh * 2 * hd + 2 * nkv * hd + (inh + 1) * ihd;

                    qw.qkv_idx.as_ref().gemm_bf16_ex(
                        &self.kernels,
                        &self.stream,
                        self.scratch.mixed_bf16.ptr(),
                        self.scratch.qsa_pack.ptr(),
                        m,
                        qsa_pack_cols,
                        h,
                        mxfp8_sc,
                    )?;

                    let qs = &self.slots[slot].qsa[qsa_idx];
                    let pool_ptr = qs.idx_k_pool_and_sc.ptr();
                    let pscale_ptr = pool_ptr + (self.scratch.max_pools * ihd) as u64;
                    let tail_cap = qs.idx_k_tail.len() / (ihd * size_of::<f32>());

                    let mut qp = Q4QsaPrepArgs {
                        mrope: self.vision.prompt.as_ref().map_or(0, |p| p.positions.ptr()),
                        qkv_idx: self.scratch.qsa_pack.ptr(),
                        q_norm: qw.q_norm.ptr(),
                        k_norm: qw.k_norm.ptr(),
                        idx_q_norm: qw.idx_q_norm.ptr(),
                        idx_k_norm: qw.idx_k_norm.ptr(),
                        k_cache: qs.k_cache.ptr(),
                        v_cache: qs.v_cache.ptr(),
                        kv_scales: qs.kv_scales.ptr(),
                        idx_k_tail: qs.idx_k_tail.ptr(),
                        idx_k_pool: pool_ptr,
                        idx_k_pscale: pscale_ptr,
                        q_out: self.scratch.qsa_q.ptr(),
                        gate_out: self.scratch.qsa_gate.ptr(),
                        idx_q_out: self.scratch.qsa_idx_q.ptr(),
                        d_pos: if batched { self.scratch.b_slot_pos.ptr() } else { d_pos },
                        slot_kv_base: if batched {
                            self.scratch.b_out_qsa.ptr() + (qsa_idx * m * 5 * 8) as u64
                        } else {
                            0
                        },
                        m: m as i32,
                        start_pos: start_pos as i32,
                        nh: nh as i32,
                        nkv: nkv as i32,
                        hd: hd as i32,
                        idx_nh: inh as i32,
                        idx_hd: ihd as i32,
                        rotary_dim: self.cfg.rotary_dim as i32,
                        kpool: kp as i32,
                        tail_cap: tail_cap as i32,
                        kv_fp8: i32::from(self.opts.kv_fp8),
                        batched: i32::from(batched),
                        rope_theta: self.cfg.rope_theta,
                        eps: self.cfg.rms_norm_eps,
                    };
                    let mut lcfg_qp = LaunchConfig::new([(nh + nkv + inh + 1) as u32, m as u32, 1], [256, 1, 1], &self.stream);
                    lcfg_qp.pdl = use_pdl;
                    unsafe { self.kernels.launch("q4_qsa_prep_append", &lcfg_qp, &mut qp)? };

                    let mut lcfg_pu = LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &self.stream);
                    lcfg_pu.pdl = use_pdl;
                    unsafe { self.kernels.launch("q4_qsa_pool_update", &lcfg_pu, &mut qp)? };

                    // Fast Tensor-Core FlashAttention-2 prefill for dense causal prefix (`pos < indexer_budget`)!
                    let dense_m = if !batched && d_pos == 0 && hd == 256 && start_pos < self.cfg.indexer_budget {
                        let avail = (self.cfg.indexer_budget - start_pos).min(m);
                        if avail > 16 { avail } else { 0 }
                    } else {
                        0
                    };
                    if dense_m > 0 {
                        let mut fa = Q4QsaAttendArgs {
                            q_in: self.scratch.qsa_q.ptr(),
                            gate_in: self.scratch.qsa_gate.ptr(),
                            idx_q_in: 0,
                            k_cache: qs.k_cache.ptr(),
                            v_cache: qs.v_cache.ptr(),
                            kv_scales: qs.kv_scales.ptr(),
                            idx_k_pool: 0,
                            idx_k_pscale: 0,
                            pool_scores: 0,
                            sel_indices: 0,
                            sel_counts: 0,
                            split_lse: 0,
                            split_acc: 0,
                            d_pos: 0,
                            slot_kv_base: 0,
                            out_bf16: self.scratch.qsa_attn_out.ptr(),
                            m: dense_m as i32,
                            start_pos: start_pos as i32,
                            nh: nh as i32,
                            nkv: nkv as i32,
                            hd: hd as i32,
                            idx_nh: inh as i32,
                            idx_hd: ihd as i32,
                            kpool: kp as i32,
                            top_pools: (self.cfg.indexer_budget / kp) as i32,
                            scores_stride: 0,
                            sel_stride: 0,
                            num_splits: 1,
                            kv_fp8: i32::from(self.opts.kv_fp8),
                            batched: 0,
                        };
                        let mut lcfg_fa = LaunchConfig::new([nh as u32, (dense_m as u32).div_ceil(64), 1], [128, 1, 1], &self.stream);
                        lcfg_fa.pdl = use_pdl;
                        unsafe { self.kernels.launch("q4_qsa_prefill_fa2", &lcfg_fa, &mut fa)? };
                    }
                    if dense_m < m {
                    // Sub-batch QSA indexer + attention in tiles of `qsa_scores_rows` (`256`) so prefill VRAM stays tiny!
                    let top_pools = self.cfg.indexer_budget / kp;
                    let sel_stride = self.cfg.indexer_budget + kp;
                    let max_pools_vis = if force_dense_qsa {
                        0
                    } else if d_pos != 0 || batched {
                        self.scratch.max_pools
                    } else {
                        ((start_pos + m) / kp).min(self.scratch.max_pools)
                    };
                    let rem_m = m - dense_m;
                    let max_decode_splits = if self.kernels.sm_count >= 128 { 8 } else { 4 };
                    let num_splits = if rem_m <= 16 {
                        if force_dense_qsa { 4 } else { max_decode_splits }
                    } else if rem_m < 128 && !force_dense_qsa {
                        4
                    } else {
                        1 // >= 128 tokens -> 512 CTAs, direct out_bf16 epilogue, zero splitk_reduce!
                    };

                    for sub0 in (dense_m..m).step_by(self.scratch.qsa_scores_rows) {
                        let sub_m = (m - sub0).min(self.scratch.qsa_scores_rows);
                        let mut qa = Q4QsaAttendArgs {
                            q_in: self.scratch.qsa_q.ptr() + (sub0 * nh * hd * 2) as u64,
                            gate_in: self.scratch.qsa_gate.ptr() + (sub0 * nh * hd * 2) as u64,
                            idx_q_in: self.scratch.qsa_idx_q.ptr() + (sub0 * inh * ihd * 2) as u64,
                            k_cache: qs.k_cache.ptr(),
                            v_cache: qs.v_cache.ptr(),
                            kv_scales: qs.kv_scales.ptr(),
                            idx_k_pool: pool_ptr,
                            idx_k_pscale: pscale_ptr,
                            pool_scores: self.scratch.qsa_pool_scores.ptr(),
                            sel_indices: self.scratch.qsa_sel_indices.ptr(),
                            sel_counts: self.scratch.qsa_sel_counts.ptr() + (sub0 * 4) as u64,
                            split_lse: self.scratch.qsa_split_lse.ptr(),
                            split_acc: self.scratch.qsa_split_acc.ptr(),
                            d_pos: if batched {
                                self.scratch.b_slot_pos.ptr() + (sub0 * 4) as u64
                            } else {
                                d_pos
                            },
                            slot_kv_base: if batched {
                                self.scratch.b_out_qsa.ptr() + ((qsa_idx * m + sub0) * 5 * 8) as u64
                            } else {
                                0
                            },
                            out_bf16: self.scratch.qsa_attn_out.ptr() + (sub0 * nh * hd * 2) as u64,
                            m: sub_m as i32,
                            start_pos: (start_pos + sub0) as i32,
                            nh: nh as i32,
                            nkv: nkv as i32,
                            hd: hd as i32,
                            idx_nh: inh as i32,
                            idx_hd: ihd as i32,
                            kpool: kp as i32,
                            top_pools: top_pools as i32,
                            scores_stride: self.scratch.max_pools as i32,
                            sel_stride: sel_stride as i32,
                            num_splits: num_splits as i32,
                            kv_fp8: i32::from(self.opts.kv_fp8),
                            batched: i32::from(batched),
                        };

                        if !force_dense_qsa && (max_pools_vis > top_pools || d_pos != 0 || batched) {
                            let grid_p = (max_pools_vis.max(1) as u32).div_ceil(8);
                            let small = self.sm == Sm::Sm121a && !batched && self.tp_ep.is_none() && sub_m <= 16
                                && (inh, ihd, kp, self.cfg.indexer_budget) == (4, 128, 4, 2048);
                            // A captured graph otherwise launches for the full context. Six
                            // blocks per SM across all rows won the GB10 grid sweep.
                            let (score, select, grid_p) = if small {
                                let cap = (self.kernels.sm_count * 6).div_ceil(sub_m as u32);
                                ("q4_qsa_indexer_score_decode", "q4_qsa_indexer_topk_decode", grid_p.min(cap))
                            } else {
                                ("q4_qsa_indexer_score", "q4_qsa_indexer_topk", grid_p)
                            };
                            let mut lcfg_sc = LaunchConfig::new([grid_p, sub_m as u32, 1], [256, 1, 1], &self.stream);
                            lcfg_sc.pdl = use_pdl;
                            unsafe { self.kernels.launch(score, &lcfg_sc, &mut qa)? };

                            let mut lcfg_tk = LaunchConfig::new([sub_m as u32, 1, 1], [256, 1, 1], &self.stream);
                            lcfg_tk.pdl = use_pdl;
                            unsafe { self.kernels.launch(select, &lcfg_tk, &mut qa)? };
                        } else {
                            // Dense causal fast path (`sel_counts = NULL` inside kernel!)
                            qa.sel_counts = 0;
                        }

                        if self.opts.kv_fp8 && hd == 256 && nh / nkv == 8 && !env_flag("Q4_NO_QSA_TC") {
                            let mut lcfg_at = LaunchConfig::new([(nkv * num_splits) as u32, sub_m as u32, 1], [128, 1, 1], &self.stream);
                            lcfg_at.pdl = use_pdl;
                            unsafe { self.kernels.launch("q4_qsa_attend_tc_splitk", &lcfg_at, &mut qa)? };
                        } else {
                            let mut lcfg_at = LaunchConfig::new([(nkv * num_splits) as u32, sub_m as u32, 1], [256, 1, 1], &self.stream);
                            lcfg_at.pdl = use_pdl;
                            unsafe { self.kernels.launch("q4_qsa_attend_splitk", &lcfg_at, &mut qa)? };
                        }

                        if num_splits > 1 {
                            let mut lcfg_rd = LaunchConfig::new([nh as u32, sub_m as u32, 1], [256, 1, 1], &self.stream);
                            lcfg_rd.pdl = use_pdl;
                            unsafe { self.kernels.launch("q4_qsa_splitk_reduce", &lcfg_rd, &mut qa)? };
                        }
                    }
                    }

                    qw.o_proj.as_ref().gemm_bf16_ex(
                        &self.kernels,
                        &self.stream,
                        self.scratch.qsa_attn_out.ptr(),
                        self.scratch.blk_out.ptr(),
                        m,
                        h,
                        nh * hd,
                        mxfp8_sc,
                    )?;
                    qsa_idx += 1;
                }
            }

            if let Some(ep) = &self.tp_ep {
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    (2 * l) as i32,
                    self.scratch.blk_out.ptr(),
                    0,
                    0,
                    self.scratch.blk_out.ptr(),
                    0,
                    0,
                    0,
                    m,
                    h,
                    0.0,
                )?;
            }

            // Fused Attn Combine + MLP HC Norm!
            let mut mna = Q4HcNormArgs {
                res_hc: self.scratch.res_hc.ptr(),
                blk_out: self.scratch.blk_out.ptr(),
                shexp_out: 0,
                inject: self.scratch.hc_inject.ptr(),
                w_norm: lw.mlp_hc.norm.ptr(),
                xn_out: self.scratch.xn_hc.ptr(),
                m: m as i32,
                hidden: h as i32,
                hc: hc as i32,
                eps: self.cfg.rms_norm_eps,
            };
            let mut lcfg_mn = LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream);
            lcfg_mn.pdl = use_pdl;
            unsafe { self.kernels.launch("q4_hc_combine_norm", &lcfg_mn, &mut mna)? };

            self.launch_hc_mix(&lw.mlp_hc, m, spec_verify && !batched, hc_splits, None, mxfp8_sc)?;
            self.launch_moe_and_shexp(lw, m, mxfp8_sc)?;

            // Fused MoE Partials + Shared Expert + MLP Combine + next layer's Attn HC Norm (or final `head_hc.norm`)!
            let next_norm_ptr = if l + 1 < self.weights.layers.len() {
                if self.weights.layers[l + 1].ple.is_some() {
                    0 // PLE runs before next layer's attn_hc.norm!
                } else {
                    self.weights.layers[l + 1].attn_hc.norm.ptr()
                }
            } else {
                self.weights.head_hc.norm.ptr()
            };
            if let Some(ep) = &self.tp_ep {
                let mut sm = Q4ShexpArgs {
                    moe_partials: self.scratch.moe_partials.ptr(),
                    shexp_out: self.scratch.shexp_out.ptr(),
                    ffn_out: self.scratch.blk_out.ptr(),
                    m: m as i32,
                    hidden: h as i32,
                    top_k: self.cfg.num_experts_per_tok as i32,
                    ..Default::default()
                };
                let mut lcfg_sm = LaunchConfig::new([(h as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream);
                lcfg_sm.pdl = use_pdl;
                unsafe { self.kernels.launch("q4_moe_shexp_merge", &lcfg_sm, &mut sm)? };

                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    (2 * l + 1) as i32,
                    self.scratch.blk_out.ptr(),
                    0,
                    0,
                    self.scratch.blk_out.ptr(),
                    0,
                    0,
                    0,
                    m,
                    h,
                    0.0,
                )?;
                let mut fna = Q4HcNormArgs {
                    res_hc: self.scratch.res_hc.ptr(),
                    blk_out: self.scratch.blk_out.ptr(),
                    shexp_out: 0,
                    inject: self.scratch.hc_inject.ptr(),
                    w_norm: next_norm_ptr,
                    xn_out: if next_norm_ptr != 0 { self.scratch.xn_hc.ptr() } else { 0 },
                    m: m as i32,
                    hidden: h as i32,
                    hc: hc as i32,
                    eps: self.cfg.rms_norm_eps,
                };
                unsafe { self.kernels.launch("q4_hc_combine_norm", &lcfg_mn, &mut fna)? };
            } else {
                let mut fna = Q4HcNormArgs {
                    res_hc: self.scratch.res_hc.ptr(),
                    blk_out: self.scratch.moe_partials.ptr(),
                    shexp_out: self.scratch.shexp_out.ptr(),
                    inject: self.scratch.hc_inject.ptr(),
                    w_norm: next_norm_ptr,
                    xn_out: if next_norm_ptr != 0 { self.scratch.xn_hc.ptr() } else { 0 },
                    m: m as i32,
                    hidden: h as i32,
                    hc: hc as i32,
                    eps: self.cfg.rms_norm_eps,
                };
                unsafe { self.kernels.launch("q4_moe_hc_combine_norm", &lcfg_mn, &mut fna)? };
            }
        }

        // Final HC head mixer (`has_inject = false`) -> `mixed_bf16 [m, H]`
        self.launch_hc_mix(&self.weights.head_hc, m, spec_verify && !batched, hc_splits, None, mxfp8_sc)?;
        Ok(())
    }

    fn launch_lm_head_greedy(&self, x_ptr: u64, m: usize, out_tok_ptr: u64) -> Result<()> {
        if let Some(ep) = &self.tp_ep {
            let h = self.full_cfg.hidden_size;
            let lv = self.weights.local_vocab;
            let v_off = self.weights.vocab_off;
            let v_full = self.full_cfg.vocab_size;
            let step_rows = self.scratch.logits_cap;
            let base_sync = (2 * self.weights.layers.len()) as i32;
            let mxfp8_sc = if m > 16 {
                Some((self.scratch.mxfp8_xq.ptr(), self.scratch.mxfp8_xs.ptr()))
            } else {
                None
            };
            for (ti, row0) in (0..m).step_by(step_rows).enumerate() {
                let sub_m = (m - row0).min(step_rows);
                self.weights.lm_head.as_ref().gemm_f32_ex(
                    &self.kernels,
                    &self.stream,
                    x_ptr + (row0 * h * 2) as u64,
                    self.scratch.logits_f32.ptr(),
                    sub_m,
                    lv,
                    h,
                    mxfp8_sc,
                )?;
                ep.launch_vocab_argmax(
                    &self.kernels,
                    &self.stream,
                    base_sync + ti as i32,
                    self.scratch.logits_f32.ptr(),
                    0,
                    out_tok_ptr + (row0 * 4) as u64,
                    sub_m,
                    lv,
                    v_off,
                    v_full,
                    0.0,
                )?;
            }
            return Ok(());
        }
        let spec_margin: f32 = std::env::var("INK_SPEC_MARGIN")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0)
            .max(0.0);
        if m > 16 && spec_margin <= 0.0 {
            let mxfp8_sc = Some((self.scratch.mxfp8_xq.ptr(), self.scratch.mxfp8_xs.ptr()));
            let h = self.full_cfg.hidden_size;
            let step_rows = self.scratch.logits_cap;
            for row0 in (0..m).step_by(step_rows) {
                let sub_m = (m - row0).min(step_rows);
                self.weights.lm_head.as_ref().gemm_f32_ex(
                    &self.kernels,
                    &self.stream,
                    x_ptr + (row0 * h * 2) as u64,
                    self.scratch.logits_f32.ptr(),
                    sub_m,
                    self.weights.local_vocab,
                    h,
                    mxfp8_sc,
                )?;
                let mut sa = Ink2VocabRedArgs {
                    logits: self.scratch.logits_f32.ptr(),
                    draft_logits: 0,
                    anchor_tok: 0,
                    part_vals: 0,
                    part_idxs: 0,
                    out_tok: out_tok_ptr + (row0 * 4) as u64,
                    temp_ptr: 0,
                    rng_ptr: 0,
                    rows: sub_m as i32,
                    vocab_size: self.weights.local_vocab as i32,
                    unpadded_vocab: self.weights.local_vocab as i32,
                    num_parts: 0,
                };
                unsafe {
                    self.kernels.launch(
                        "ink2_sample_rows_f32",
                        &LaunchConfig::new([sub_m as u32, 1, 1], [256, 1, 1], &self.stream),
                        &mut sa,
                    )?;
                }
            }
            return Ok(());
        }
        if spec_margin > 0.0 && m > 1 {
            // `launch_greedy_argmax_with_margin` contracts on `m <= 16`: its `mode == 3` rows-GEMM
            // caps token rows at 16 (32 on the `fast_256` path) and the BF16 fallback returns
            // without writing any row once `M > 16`. Rows are independent, so chunk by 16 rows and
            // rebase the row-linear pointers. The kernel reads each row's draft token at
            // `draft_toks[row + 1]` only while `row + 1 < rows`, so the last row of every chunk
            // (never the last row of `m`) takes the plain argmax instead of the margin accept.
            let h = self.full_cfg.hidden_size;
            let mut row0 = 0usize;
            while row0 < m {
                let sub_m = (m - row0).min(16);
                let sub_x = x_ptr + (row0 * h * 2) as u64;
                self.weights.lm_head.as_ref().launch_greedy_argmax_with_margin(
                    &self.kernels,
                    &self.stream,
                    sub_x,
                    self.scratch.argmax_scratch.ptr(),
                    out_tok_ptr + (row0 * 4) as u64,
                    self.scratch.verify_toks_host.ptr() + (row0 * 4) as u64,
                    spec_margin,
                    sub_m,
                    self.weights.local_vocab,
                    self.full_cfg.hidden_size,
                    0.0,
                    self.weights.local_vocab,
                )?;
                row0 += sub_m;
            }
            Ok(())
        } else {
            self.weights.lm_head.as_ref().launch_greedy_argmax(
                &self.kernels,
                &self.stream,
                x_ptr,
                self.scratch.argmax_scratch.ptr(),
                out_tok_ptr,
                m,
                self.weights.local_vocab,
                self.full_cfg.hidden_size,
                0.0,
                self.weights.local_vocab,
            )
        }
    }

    // Both ordinary sampling and DFlash2 use the same target projection and RNG.
    // Parameters and seeds live in the existing buffers and can change between graph launches.
    fn launch_sampled_head(&self, x_ptr: u64, m: usize, presence_slots: Option<u64>) -> Result<()> {
        self.weights.lm_head.as_ref().gemm_f32(
            &self.kernels,
            &self.stream,
            x_ptr,
            self.scratch.logits_f32.ptr(),
            m,
            self.weights.local_vocab,
            self.full_cfg.hidden_size,
        )?;
        if let Some(slot_ids) = presence_slots {
            let mut args = Q4PresenceArgs {
                logits: self.scratch.logits_f32.ptr(),
                first: self.scratch.presence_first.ptr(),
                penalties: self.scratch.presence_penalty.ptr(),
                slot_ids,
                vocab: self.cfg.vocab_size as i32,
                _pad: 0,
            };
            let grid = [(self.cfg.vocab_size as u32).div_ceil(256), m as u32, 1];
            unsafe {
                self.kernels.launch("q4_apply_presence", &LaunchConfig::new(grid, [256, 1, 1], &self.stream), &mut args)?;
            }
        }
        let mut sa = Ink2VocabRedArgs {
            logits: self.scratch.logits_f32.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.out_toks.ptr(),
            temp_ptr: self.scratch.sample_temps.ptr(),
            rng_ptr: self.scratch.sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: self.weights.local_vocab as i32,
            unpadded_vocab: self.weights.local_vocab as i32,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch("ink2_sample_rows_f32", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut sa)?;
        }
        Ok(())
    }

    fn sample_logits_gpu(
        &self,
        x_ptr: u64,
        m: usize,
        cfgs: &[Option<(CudaSampleCfg, u64)>],
        presence_slots: Option<u64>,
    ) -> Result<Vec<u32>> {
        let mut params = [[0.0f32; 4]; MAX_BATCH_SLOTS];
        let mut seeds = [0u64; MAX_BATCH_SLOTS];
        if cfgs.iter().any(|c| c.is_some_and(|(s, _)| s.temp > 0.0)) {
            if let Some(ep) = &self.tp_ep {
                ensure!(m == 1, "TP=2 HF Qwen4 stochastic sampling currently supports m=1, got {m}");
                // This branch has exactly one sampled row.
                let (sc, sd) = cfgs[0].expect("sampled TP=2 row");
                self.weights.lm_head.as_ref().gemm_f32(
                    &self.kernels,
                    &self.stream,
                    x_ptr,
                    self.scratch.logits_f32.ptr(),
                    1,
                    self.weights.local_vocab,
                    self.full_cfg.hidden_size,
                )?;
                let mut buf = [0u8; 24];
                buf[0..4].copy_from_slice(&(1.0f32 / sc.temp.max(1e-6)).to_le_bytes());
                buf[4..8].copy_from_slice(&sc.top_p.to_le_bytes());
                buf[8..12].copy_from_slice(&sc.min_p.to_le_bytes());
                buf[12..16].copy_from_slice(&(sc.top_k as i32).to_le_bytes());
                buf[16..24].copy_from_slice(&sd.to_le_bytes());
                self.scratch.sample_temps.write_async(0, &buf, &self.stream)?;
                ep.launch_vocab_sample(
                    &self.kernels,
                    &self.stream,
                    (2 * self.weights.layers.len()) as i32,
                    self.scratch.logits_f32.ptr(),
                    self.scratch.argmax_scratch.ptr(),
                    self.scratch.sample_temps.ptr(),
                    self.scratch.out_toks.ptr(),
                    self.weights.local_vocab,
                    self.weights.vocab_off,
                    self.full_cfg.vocab_size,
                )?;
                self.stream.synchronize()?;
                let mut raw = [0i32; 1];
                self.scratch.out_toks.read(0, bytemuck::cast_slice_mut(&mut raw))?;
                return Ok(vec![raw[0] as u32]);
            }
            for (i, c) in cfgs.iter().enumerate() {
                if let Some((sc, sd)) = c {
                    params[i] = sampling_row(sc);
                    seeds[i] = *sd;
                }
            }
            self.scratch.sample_temps.write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream)?;
            self.scratch.sample_seeds.write_async(0, bytemuck::cast_slice(&seeds[..m]), &self.stream)?;
            self.launch_sampled_head(x_ptr, m, presence_slots)?;
        } else {
            self.launch_lm_head_greedy(x_ptr, m, self.scratch.out_toks.ptr())?;
        }
        self.stream.synchronize()?;
        let mut raw = vec![0i32; m];
        self.scratch.out_toks.read(0, bytemuck::cast_slice_mut(&mut raw))?;
        Ok(raw.into_iter().map(|v| v as u32).collect())
    }

    fn checkpoint_regions(&self, hidden: u64, draft: bool) -> Vec<(u64, usize)> {
        let slot = &self.slots[0];
        let mut regions = vec![(hidden, self.cfg.hidden_size * 2)];
        let mut add = |b: &DeviceBuffer| regions.push((b.ptr(), b.len()));
        add(&slot.ple_hist);
        for layer in &slot.gdn {
            add(&layer.ssm_state);
            add(&layer.conv_state);
        }
        for layer in &slot.qsa {
            add(&layer.idx_k_tail);
        }
        if let Some(d) = self.dflash2.as_ref().filter(|_| draft) {
            for ring in d.k_rings.iter().chain(&d.v_rings) {
                add(ring);
            }
        }
        regions
    }

    fn copy_checkpoint(stream: &Stream, regions: &[(u64, usize)], state: &DeviceBuffer, restore: bool) -> Result<()> {
        let mut offset = 0;
        for &(live, len) in regions {
            ensure!(offset + len <= state.len(), "Qwen4 prefix storage too small");
            let saved = state.ptr() + offset as u64;
            let (dst, src) = if restore { (live, saved) } else { (saved, live) };
            crate::runtime::copy_dtod_async(dst, src, len, stream)?;
            offset += len;
        }
        Ok(())
    }

    fn save_prompt(&mut self, ids: &[u32], hidden: u64, boundary: bool) -> Result<()> {
        let regions = self.checkpoint_regions(hidden, self.prefix.draft);
        // Reserve room for the draft rings even if scoring runs first.
        let capacity = if self.has_draft() && !self.prefix.draft {
            self.checkpoint_regions(hidden, true).iter().map(|r| r.1).sum()
        } else {
            regions.iter().map(|r| r.1).sum()
        };
        let saved = if boundary { &mut self.prefix.boundary } else { &mut self.prefix.end };
        saved.ids.clear();
        if saved.state.is_none() {
            let Ok(buffer) = DeviceBuffer::alloc(&self.ctx, capacity) else { return Ok(()) };
            self.vram_used += capacity;
            saved.state = Some(buffer);
        }
        Self::copy_checkpoint(&self.stream, &regions, saved.state.as_ref().unwrap(), false)?;
        saved.previous = self.slots[0].ple_prev;
        saved.ids.extend_from_slice(ids);
        Ok(())
    }

    fn begin_prompt(&mut self, ids: &[u32], scoring: bool, draft: bool) -> Result<usize> {
        ensure!(!ids.is_empty() && ids.len() < self.slot_ctx_cap, "invalid prompt length {}", ids.len());
        self.ctx.bind()?;
        let regions = self.checkpoint_regions(self.scratch.mixed_bf16.ptr(), draft);
        if let Some(saved) = self.prefix.lookup(ids, scoring, draft) {
            Self::copy_checkpoint(&self.stream, &regions, saved.state.as_ref().unwrap(), true)?;
            let slot = &mut self.slots[0];
            slot.ple_prev = saved.previous;
            slot.pos = saved.ids.len();
            slot.suffix.clear();
            self.suffix.clear();
            self.scratch.presence_first.host_slice_mut()[..self.cfg.vocab_size].fill(0);
        } else {
            self.reset()?;
        }
        Ok(self.prefix.hit)
    }

    pub fn last_prefix_hit(&self) -> usize { self.prefix.hit }

    pub fn prime_prefix(&mut self, ids: &[u32]) -> Result<usize> {
        if self.n_slots != 1 || self.tp_ep.is_some() || ids.is_empty() { return Ok(0); }
        // Splitting a partial chunk changes GEMM shapes and decision scores.
        let ids = &ids[..ids.len() / self.chunk * self.chunk];
        if ids.is_empty() { return Ok(0); }
        let hit = self.begin_prompt(ids, true, false)?;
        if hit != ids.len() {
            let hidden = self.prefill_body(0, &ids[hit..], false, None)?;
            self.save_prompt(ids, hidden, true)?;
            self.stream.synchronize()?;
        }
        Ok(hit)
    }

    fn prefill_body(&mut self, slot: usize, prompt: &[u32], feed_df2: bool, cache_prompt: Option<&[u32]>) -> Result<u64> {
        let mut pos = self.slots[slot].pos;
        let mut hidden = self.scratch.mixed_bf16.ptr();
        for (i, ch) in prompt.chunks(self.chunk).enumerate() {
            // The previous UVA transfer still owns the mapped PLE staging rows.
            if i != 0 && self.weights.ple_table.is_some() {
                self.stream.synchronize()?;
            }
            let m = ch.len();
            self.fill_ple_host_seq(slot, ch, true);
            let ch_i32: Vec<i32> = ch.iter().map(|&t| t as i32).collect();
            self.scratch.tok_ids.write_async(0, bytemuck::cast_slice(&ch_i32), &self.stream)?;
            self.forward_body(slot, self.scratch.tok_ids.ptr(), m, pos, 0, false, false, feed_df2, pos + m <= self.cfg.indexer_budget)?;
            if feed_df2 {
                if let Some(df2) = &self.dflash2 {
                    let mxfp8_sc = if m > 16 {
                        Some((self.scratch.mxfp8_xq.ptr(), self.scratch.mxfp8_xs.ptr()))
                    } else {
                        None
                    };
                    df2.commit_context_batch(&self.stream, &self.kernels, self.scratch.df2_taps.ptr(), m, 1, slot, pos, 0, 0, 0, mxfp8_sc)?;
                }
            }
            pos += m;
            hidden = self.scratch.mixed_bf16.ptr() + ((m - 1) * self.cfg.hidden_size * 2) as u64;
            if let Some(ids) = cache_prompt {
                // Keep the last complete chunk and the terminal hidden row.
                if ids.len() - pos < self.chunk {
                    self.save_prompt(&ids[..pos], hidden, pos % self.chunk == 0)?;
                }
            }
        }
        self.slots[slot].pos = pos;
        Ok(hidden)
    }

    /// Return this rank's local last-token F32 logits.
    pub fn eval_logits(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        let cache = self.vision.prompt.is_none() && self.n_slots == 1 && self.tp_ep.is_none();
        let hit = if cache {
            self.begin_prompt(prompt, true, false)?
        } else {
            self.reset()?;
            0
        };
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(prompt.len() < self.slot_ctx_cap, "prompt {} >= ctx {}", prompt.len(), self.slot_ctx_cap);
        let last_h_ptr = self.prefill_body(0, &prompt[hit..], false, cache.then_some(prompt))?;
        self.weights.lm_head.as_ref().gemm_f32(
            &self.kernels,
            &self.stream,
            last_h_ptr,
            self.scratch.logits_f32.ptr(),
            1,
            self.weights.local_vocab,
            self.full_cfg.hidden_size,
        )?;
        self.stream.synchronize()?;
        let mut out = vec![0.0f32; self.weights.local_vocab];
        self.scratch.logits_f32.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Prefill a prompt into `slot` (chunked), optionally feeding DFlash2 context rings, and return first token.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        prompt: &[u32],
        sample: Option<(&CudaSampleCfg, u64)>,
        feed_df2: bool,
    ) -> Result<u32> {
        self.prefill_first(slot, prompt, sample, feed_df2, false)
    }

    fn prefill_first(
        &mut self, slot: usize, prompt: &[u32], sample: Option<(&CudaSampleCfg, u64)>,
        feed_df2: bool, cache: bool,
    ) -> Result<u32> {
        self.ctx.bind()?;
        if !cache && slot == 0 { self.prefix.invalidate(); }
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(prompt.len() < self.slot_ctx_cap, "prompt {} >= ctx {}", prompt.len(), self.slot_ctx_cap);
        if feed_df2 {
            if let Some(df2) = &mut self.dflash2 {
                df2.note_tokens_async(&self.stream, &self.kernels, &self.weights.lm_head, prompt)?;
            }
        }
        let hit = if cache { self.begin_prompt(prompt, false, feed_df2)? } else { 0 };
        let last_h_ptr = self.prefill_body(slot, &prompt[hit..], feed_df2, cache.then_some(prompt))?;
        self.slots[slot].suffix.push_tokens(prompt);
        let tok0 = self.sample_logits_gpu(last_h_ptr, 1, &[sample.map(|(c, s)| (*c, s))], None)?[0];
        Ok(tok0)
    }

    fn ensure_graph_m1(&mut self, short_ctx: bool) -> Result<()> {
        if env_flag("Q4_NO_GRAPH") {
            return Ok(());
        }
        if (short_ctx && self.graph_m1_short.is_some()) || (!short_ctx && self.graph_m1_long.is_some()) {
            return Ok(());
        }
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        self.forward_body(0, self.scratch.verify_toks_host.ptr(), 1, 0, self.scratch.d_pos.ptr(), false, false, false, short_ctx)?;
        self.launch_lm_head_greedy(self.scratch.mixed_bf16.ptr(), 1, self.scratch.out_toks.ptr())?;
        let g = cap.end()?;
        let exec = g.instantiate(0)?;
        exec.upload(&self.stream)?;
        self.stream.synchronize()?;
        if short_ctx {
            self.graph_m1_short = Some(exec);
        } else {
            self.graph_m1_long = Some(exec);
        }
        Ok(())
    }

    fn run_df2_round(&mut self, w: usize, short_ctx: bool, head: VerifyHead) -> Result<()> {
        // An irregular width occurs only at the transition. Avoid capturing a
        // separate graph for every possible remainder.
        if !matches!(w, 4 | 8 | 12 | 16) || env_flag("Q4_NO_GRAPH") {
            return self.launch_df2_round(w, short_ctx, head);
        }
        let key = (w, short_ctx, head);
        if !self.graph_df2.contains_key(&key) {
            let cap = Graph::begin_capture_relaxed(&self.stream)?;
            self.launch_df2_round(w, short_ctx, head)?;
            let exec = cap.end()?.instantiate(0)?;
            exec.upload(&self.stream)?;
            self.stream.synchronize()?;
            self.graph_df2.insert(key, exec);
        }
        self.graph_df2[&key].launch(&self.stream)
    }

    fn launch_df2_round(&self, w: usize, short_ctx: bool, head: VerifyHead) -> Result<()> {
        let use_pdl = !env_flag("INK_NO_PDL");
        let n_gdn = self.cfg.num_gdn_layers();
        // 1. Target verify(w) without mutating GDN/PLE state, recording GDN & DFlash2 taps!
        self.forward_body(0, self.scratch.verify_toks_host.ptr(), w, 0, self.scratch.d_pos.ptr(), true, false, true, short_ctx)?;
        let h = self.scratch.mixed_bf16.ptr();
        match head {
            VerifyHead::Greedy => self.launch_lm_head_greedy(h, w, self.scratch.out_toks.ptr())?,
            VerifyHead::Sample => self.launch_sampled_head(h, w, None)?,
            VerifyHead::SampleWithPresence => self.launch_sampled_head(h, w, Some(0))?,
        }

        // 2. Compare target choices against deterministic drafts -> update d_accepted, d_anchor, d_pos, round_out_host!
        let mut acc_a = Q4Df2SelectArgs {
            top_ids: self.scratch.out_toks.ptr(),
            d_anchor: self.scratch.d_anchor.ptr(),
            d_accepted: self.scratch.d_accepted.ptr(),
            d_pos: self.scratch.d_pos.ptr(),
            d_verify_toks: self.scratch.verify_toks_host.ptr(),
            round_out_host: self.scratch.round_out_host.ptr(),
            steps: w as i32,
            ..Default::default()
        };
        let mut lcfg_acc = LaunchConfig::new([1, 1, 1], [1, 1, 1], &self.stream);
        lcfg_acc.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_df2_accept_advance", &lcfg_acc, &mut acc_a)? };

        // 3. Single-launch commit across all 30 GDN layers!
        let state_is_bf16 = self.n_slots > 1 || env_flag("Q4_SSM_BF16");
        let mut gca = Q4GdnCommitAllArgs {
            k_taps: self.scratch.gdn_tap_k.ptr(),
            v_taps: self.scratch.gdn_tap_v.ptr(),
            beta_taps: self.scratch.gdn_tap_beta.ptr(),
            decay_taps: self.scratch.gdn_tap_decay.ptr(),
            qkv_taps: self.scratch.gdn_tap_qkv.ptr(),
            ssm_ptrs: self.scratch.gdn_ssm_ptrs.ptr(),
            conv_ptrs: self.scratch.gdn_conv_ptrs.ptr(),
            d_accepted: self.scratch.d_accepted.ptr(),
            max_w: MAX_VERIFY_W as i32,
            qkvz_stride: (self.cfg.gdn_conv_dim() + self.cfg.gdn_val_dim() + 2 * self.cfg.linear_num_value_heads) as i32,
            n_k_heads: self.cfg.linear_num_key_heads as i32,
            n_v_heads: self.cfg.linear_num_value_heads as i32,
            d_state: self.cfg.linear_value_head_dim as i32,
            kern: self.cfg.linear_conv_kernel_dim as i32,
            state_is_bf16: i32::from(state_is_bf16),
            _pad: 0,
        };
        let mut lcfg_gc = LaunchConfig::new([(self.cfg.linear_num_value_heads + 1) as u32, n_gdn as u32, 1], [512, 1, 1], &self.stream);
        lcfg_gc.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_gdn_commit_all", &lcfg_gc, &mut gca)? };

        // 4. Commit PLE conv history by `*d_accepted`
        if self.cfg.ple_layer.is_some() {
            let mut pca = Q4PleArgs {
                conv_hist: self.slots[0].ple_hist.ptr(),
                normed_buf: self.scratch.ple_normed.ptr(),
                d_accepted: self.scratch.d_accepted.ptr(),
                hidden: self.cfg.hidden_size as i32,
                hc: self.cfg.hc_count as i32,
                kern: self.cfg.ple_conv_kernel_size as i32,
                dil: self.cfg.ngram_size as i32,
                ..Default::default()
            };
            let mut lcfg_pc = LaunchConfig::new([(self.cfg.hc_dim() as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream);
            lcfg_pc.pdl = use_pdl;
            unsafe { self.kernels.launch("q4_ple_commit_hist", &lcfg_pc, &mut pca)? };
        }

        // 5. Commit accepted DFlash2 context K/V + propose next block of 8 (`[new_anchor, d1..d7]`)!
        if let Some(df2) = &self.dflash2 {
            df2.commit_ctx_async(
                &self.stream,
                &self.kernels,
                self.scratch.df2_taps.ptr(),
                w,
                0,
                self.scratch.d_pos.ptr(),
                self.scratch.d_accepted.ptr(),
                None,
            )?;
            df2.propose_block8_async(
                &self.stream,
                &self.kernels,
                self.weights.embed_w.ptr(),
                &self.weights.lm_head,
                self.scratch.d_pos.ptr(),
                self.scratch.d_anchor.ptr(),
                self.scratch.verify_toks_host.ptr(),
            )?;
        }
        Ok(())
    }

    /// Single-stream generation. DFlash2 verifies greedy choices, or seeded
    /// target draws on qualified single-slot GB10 and RTX workstations.
    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_inner(prompt, max_new, sample, sink, false)
    }

    pub fn chat_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let cache = self.vision.prompt.is_none() && self.n_slots == 1 && self.tp_ep.is_none();
        if !cache { self.reset()?; }
        self.generate_inner(prompt, max_new, sample, sink, cache)
    }

    fn generate_inner(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
        cache: bool,
    ) -> Result<CudaSpecStats> {
        self.ctx.bind()?;
        let mut stats = CudaSpecStats::default();
        if max_new == 0 {
            return Ok(stats);
        }
        let greedy = sample.is_none_or(|(c, _)| c.temp <= 0.0);
        let single_spark = self.sm == Sm::Sm121a && self.n_slots == 1 && self.tp_ep.is_none();
        let single_rtx = self.dflash2.as_ref().is_some_and(|df| df.rtx_single);
        let use_df2 = self.vision.prompt.is_none() && self.dflash2.is_some() && (greedy || single_spark || single_rtx);

        let t_pf = std::time::Instant::now();
        let tok0 = self.prefill_first(0, prompt, sample, use_df2, cache)?;
        if cache { stats.cached_tokens = self.prefix.hit; }
        stats.prefill_secs = t_pf.elapsed().as_secs_f64();

        if !sink(tok0) || max_new <= 1 {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut cur_tok = tok0;
        let sampling = sample.filter(|(cfg, _)| cfg.temp > 0.0);
        let head = match sampling {
            None => VerifyHead::Greedy,
            Some((cfg, _)) if cfg.presence_penalty != 0.0 => {
                bytemuck::cast_slice_mut::<_, f32>(self.scratch.presence_penalty.host_slice_mut())[0] = cfg.presence_penalty;
                VerifyHead::SampleWithPresence
            }
            Some(_) => VerifyHead::Sample,
        };
        let room_for_round = |pos: usize, cap: usize| pos + MAX_VERIFY_W + 2 < cap;

        if use_df2 && room_for_round(self.slots[0].pos, self.slot_ctx_cap) {
            self.suffix.push_tokens(prompt);
            self.suffix.push_tokens(&[tok0]);
            let update_prior = single_spark;
            if let Some(df2) = self.dflash2.as_mut().filter(|_| update_prior) {
                df2.note_tokens_async(&self.stream, &self.kernels, &self.weights.lm_head, &[tok0])?;
            }
            let allow_w16 = !env_flag("Q4_NO_W16");

            // Seed `d_pos = slots[0].pos`, `d_anchor = tok0`, and run initial DFlash2 propose!
            let init_pos = [self.slots[0].pos as i32];
            let init_anc = [tok0 as i32];
            self.scratch.d_pos.write_async(0, bytemuck::cast_slice(&init_pos), &self.stream)?;
            self.scratch.d_anchor.write_async(0, bytemuck::cast_slice(&init_anc), &self.stream)?;
            if let Some(df2) = &self.dflash2 {
                df2.propose_block8_async(
                    &self.stream,
                    &self.kernels,
                    self.weights.embed_w.ptr(),
                    &self.weights.lm_head,
                    self.scratch.d_pos.ptr(),
                    self.scratch.d_anchor.ptr(),
                    self.scratch.verify_toks_host.ptr(),
                )?;
            }
            self.stream.synchronize()?;

            let mut params = [[0.0f32; 4]; MAX_VERIFY_W];
            if let Some((cfg, _)) = sampling {
                params.fill(sampling_row(cfg));
                self.scratch.sample_temps.write_async(0, bytemuck::cast_slice(&params), &self.stream)?;
            }
            let mut ema_acc = 3.5f32;
            let mut widths = [0usize; MAX_VERIFY_W];
            let mut finished = false;
            let t_dec = std::time::Instant::now();
            'verify: while emitted < max_new && room_for_round(self.slots[0].pos, self.slot_ctx_cap) {
                // Read `[anchor, d1..d7]` from pinned `verify_toks_host`
                let mut block = [0u32; MAX_VERIFY_W];
                {
                    let hs: &[i32] = bytemuck::cast_slice(self.scratch.verify_toks_host.host_slice());
                    for i in 0..8 {
                        block[i] = hs[i] as u32;
                    }
                }
                let extend = allow_w16 && ema_acc >= 2.0;
                let periodic = extend && self.sm == Sm::Sm121a
                    && self.suffix.propose_periodic(&mut block, self.cfg.vocab_size);
                let ext_w = if periodic {
                    16
                } else if extend {
                    self.suffix.try_extend(&mut block, 8)
                } else {
                    8
                };
                let w = if ext_w >= 16 {
                    16
                } else if ext_w >= 12 {
                    12
                } else if ema_acc < 2.15 {
                    4
                } else {
                    8
                };
                let (w, short_ctx) = verify_span(self.slots[0].pos, w, self.cfg.indexer_budget);
                if periodic || w > 8 {
                    let hs: &mut [u32] = bytemuck::cast_slice_mut(self.scratch.verify_toks_host.host_slice_mut());
                    hs[..w].copy_from_slice(&block[..w]);
                }

                self.fill_ple_host_seq(0, &block[..w], false);
                // Only matching proposals survive. A rejected row must not consume
                // random draws for the uncommitted suffix. Position zero was prefill.
                let mut seeds = [0u64; MAX_VERIFY_W];
                if let Some((_, seed)) = sampling {
                    for (i, s) in seeds[..w].iter_mut().enumerate() {
                        *s = sample_seed(seed, emitted + i);
                    }
                    self.scratch.sample_seeds.write_async(0, bytemuck::cast_slice(&seeds[..w]), &self.stream)?;
                }
                if head == VerifyHead::SampleWithPresence {
                    stage_presence(self.scratch.presence_first.host_slice_mut(), &block[..w]);
                }
                self.run_df2_round(w, short_ctx, head)?;
                self.stream.synchronize()?;

                let (produced, out_toks, new_pos) = {
                    let rh: &[i32] = bytemuck::cast_slice(self.scratch.round_out_host.host_slice());
                    let prod = (rh[0] as usize).clamp(1, w);
                    let mut toks = [0u32; MAX_VERIFY_W];
                    for i in 0..prod {
                        toks[i] = rh[1 + i] as u32;
                    }
                    (prod, toks, rh[63] as usize)
                };

                if head == VerifyHead::SampleWithPresence {
                    commit_presence(self.scratch.presence_first.host_slice_mut(), &block[..w], produced);
                }

                // Advance CPU `ple_prev` & `SuffixHashTable`!
                for &t in &block[..produced] {
                    self.slots[0].ple_prev = [Some(t), self.slots[0].ple_prev[0]];
                }
                self.suffix.push_tokens(&out_toks[..produced]);
                self.slots[0].pos = new_pos;

                let n_acc = produced.saturating_sub(1);
                ema_acc = 0.7 * ema_acc + 0.3 * (n_acc as f32);
                stats.rounds += 1;
                stats.drafted += w - 1;
                stats.accepted += n_acc;
                widths[w - 1] += 1;

                for &t in &out_toks[..produced] {
                    emitted += 1;
                    if !sink(t) || emitted == max_new {
                        finished = true;
                        break 'verify;
                    }
                    cur_tok = t;
                }
                // The graph already proposed the next block. Make delivered IDs
                // available to the following proposal on the same stream.
                if let Some(df2) = self.dflash2.as_mut().filter(|_| update_prior) {
                    df2.note_tokens_async(&self.stream, &self.kernels, &self.weights.lm_head, &out_toks[..produced])?;
                }
            }
            stats.verify_secs = t_dec.elapsed().as_secs_f64();
            if env_flag("INK_LOG_SPEC") {
                // Match Inkling's counters. The final graph can produce more
                // tokens than the sink consumes. Exclude the ordinary tail.
                eprintln!(
                    "[spec] out={} rounds={} drafted={} accepted={} ({:.2} tok/rnd) v_ms={:.1} w_hist={:?} pf_ms={:.1}",
                    emitted,
                    stats.rounds,
                    stats.drafted,
                    stats.accepted,
                    (emitted - 1) as f64 / stats.rounds.max(1) as f64,
                    stats.verify_secs * 1000.0,
                    widths,
                    stats.prefill_secs * 1000.0,
                );
            }
            if finished {
                return Ok(stats);
            }
        }

        // Plain decode also completes the tail when a full round no longer fits.
        // The last output is the next input. Its KV state has not been committed yet.
        let t_dec = std::time::Instant::now();
        while emitted < max_new && self.slots[0].pos + 2 < self.slot_ctx_cap {
            let short_ctx = self.slots[0].pos + 1 <= self.cfg.indexer_budget;
            if greedy && self.vision.prompt.is_none() {
                self.ensure_graph_m1(short_ctx)?;
            }
            self.fill_ple_host_seq(0, &[cur_tok], true);
            {
                let hs: &mut [i32] = bytemuck::cast_slice_mut(self.scratch.verify_toks_host.host_slice_mut());
                hs[0] = cur_tok as i32;
            }
            let pos_arr = [self.slots[0].pos as i32];
            self.scratch.d_pos.write_async(0, bytemuck::cast_slice(&pos_arr), &self.stream)?;

            let next_tok = if greedy {
                let g_opt = if self.vision.prompt.is_some() { None } else if short_ctx { self.graph_m1_short.as_ref() } else { self.graph_m1_long.as_ref() };
                if let Some(g) = g_opt {
                    g.launch(&self.stream)?;
                } else {
                    self.forward_body(0, self.scratch.verify_toks_host.ptr(), 1, self.slots[0].pos, 0, false, false, false, short_ctx)?;
                    self.launch_lm_head_greedy(self.scratch.mixed_bf16.ptr(), 1, self.scratch.out_toks.ptr())?;
                }
                self.stream.synchronize()?;
                let mut raw = [0i32; 1];
                self.scratch.out_toks.read(0, bytemuck::cast_slice_mut(&mut raw))?;
                raw[0] as u32
            } else {
                self.forward_body(0, self.scratch.verify_toks_host.ptr(), 1, self.slots[0].pos, 0, false, false, false, short_ctx)?;
                let sc = sample.map(|(c, seed)| (*c, sample_seed(seed, emitted)));
                let presence = (head == VerifyHead::SampleWithPresence).then(|| {
                    self.scratch.presence_first.host_slice_mut()[cur_tok as usize] = 1;
                    0
                });
                self.sample_logits_gpu(self.scratch.mixed_bf16.ptr(), 1, &[sc], presence)?[0]
            };

            self.slots[0].pos += 1;
            if !sink(next_tok) {
                break;
            }
            cur_tok = next_tok;
            emitted += 1;
        }
        stats.verify_secs += t_dec.elapsed().as_secs_f64();
        Ok(stats)
    }

    /// Sub-millisecond `DtoD` clone of a prefilled sequence slot (GDN + PLE + QSA KV/indexer)
    /// so duplicate prompts in a 64-slot burst prefill ONCE instead of 64 times!
    fn clone_seq_slot(&mut self, dst: usize, src: usize) -> Result<()> {
        if dst == src {
            return Ok(());
        }
        let pos = self.slots[src].pos;
        let kv_elem = if self.opts.kv_fp8 { 1 } else { 2 };
        let kv_bytes = pos * self.cfg.qsa_kv_dim() * kv_elem;
        let sc_bytes = if self.opts.kv_fp8 { pos * 2 * self.cfg.num_key_value_heads * 2 } else { 0 };
        let n_pools = pos / self.cfg.indexer_compress_ratio;
        let ihd = self.cfg.indexer_head_dim;

        crate::runtime::copy_dtod_async(
            self.slots[dst].ple_hist.ptr(),
            self.slots[src].ple_hist.ptr(),
            self.slots[src].ple_hist.len(),
            &self.stream,
        )?;
        for l in 0..self.slots[src].gdn.len() {
            crate::runtime::copy_dtod_async(
                self.slots[dst].gdn[l].ssm_state.ptr(),
                self.slots[src].gdn[l].ssm_state.ptr(),
                self.slots[src].gdn[l].ssm_state.len(),
                &self.stream,
            )?;
            crate::runtime::copy_dtod_async(
                self.slots[dst].gdn[l].conv_state.ptr(),
                self.slots[src].gdn[l].conv_state.ptr(),
                self.slots[src].gdn[l].conv_state.len(),
                &self.stream,
            )?;
        }
        for l in 0..self.slots[src].qsa.len() {
            crate::runtime::copy_dtod_async(
                self.slots[dst].qsa[l].k_cache.ptr(),
                self.slots[src].qsa[l].k_cache.ptr(),
                kv_bytes,
                &self.stream,
            )?;
            crate::runtime::copy_dtod_async(
                self.slots[dst].qsa[l].v_cache.ptr(),
                self.slots[src].qsa[l].v_cache.ptr(),
                kv_bytes,
                &self.stream,
            )?;
            if sc_bytes > 0 {
                crate::runtime::copy_dtod_async(
                    self.slots[dst].qsa[l].kv_scales.ptr(),
                    self.slots[src].qsa[l].kv_scales.ptr(),
                    sc_bytes,
                    &self.stream,
                )?;
            }
            crate::runtime::copy_dtod_async(
                self.slots[dst].qsa[l].idx_k_tail.ptr(),
                self.slots[src].qsa[l].idx_k_tail.ptr(),
                self.slots[src].qsa[l].idx_k_tail.len(),
                &self.stream,
            )?;
            if n_pools > 0 {
                crate::runtime::copy_dtod_async(
                    self.slots[dst].qsa[l].idx_k_pool_and_sc.ptr(),
                    self.slots[src].qsa[l].idx_k_pool_and_sc.ptr(),
                    n_pools * ihd,
                    &self.stream,
                )?;
                let sc_off = (self.scratch.max_pools * ihd) as u64;
                crate::runtime::copy_dtod_async(
                    self.slots[dst].qsa[l].idx_k_pool_and_sc.ptr() + sc_off,
                    self.slots[src].qsa[l].idx_k_pool_and_sc.ptr() + sc_off,
                    n_pools * 2,
                    &self.stream,
                )?;
            }
        }
        if let Some(df2) = &self.dflash2 {
            if src < df2.max_slots && dst < df2.max_slots {
                let ring_bytes = df2.cfg.sliding_window * df2.cfg.num_key_value_heads * df2.cfg.head_dim * 2;
                let src_off = (src * ring_bytes) as u64;
                let dst_off = (dst * ring_bytes) as u64;
                for l in 0..df2.k_rings.len() {
                    crate::runtime::copy_dtod_async(df2.k_rings[l].ptr() + dst_off, df2.k_rings[l].ptr() + src_off, ring_bytes, &self.stream)?;
                    crate::runtime::copy_dtod_async(df2.v_rings[l].ptr() + dst_off, df2.v_rings[l].ptr() + src_off, ring_bytes, &self.stream)?;
                }
            }
        }
        self.slots[dst].ple_prev = self.slots[src].ple_prev;
        self.slots[dst].pos = pos;
        self.slots[dst].suffix = self.slots[src].suffix.clone();
        Ok(())
    }

    /// Multi-slot prefill with automatic sub-millisecond `DtoD` duplicate-prefix slot cloning!
    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)],
    ) -> Result<Vec<u32>> {
        let mut first_toks = vec![0u32; reqs.len()];
        let mut groups: Vec<(&[u32], Vec<usize>)> = Vec::new();
        for (idx, &(_, ids, _)) in reqs.iter().enumerate() {
            if let Some(g) = groups.iter_mut().find(|(p, _)| *p == ids) {
                g.1.push(idx);
            } else {
                groups.push((ids, vec![idx]));
            }
        }
        let max_df_slots = self.dflash2.as_ref().map_or(0, |d| d.max_slots);
        for (ids, idxs) in groups {
            let lead_i = idxs[0];
            let lead_sl = reqs[lead_i].0;
            let lead_samp = reqs[lead_i].2;
            let prime_df2 = lead_sl < max_df_slots;
            let t0 = self.prefill_slot(lead_sl, ids, lead_samp.as_ref().map(|(c, s)| (c, *s)), prime_df2)?;
            first_toks[lead_i] = t0;
            if idxs.len() > 1 {
                let last_m = ((ids.len() - 1) % self.chunk) + 1;
                let last_h_ptr = self.scratch.mixed_bf16.ptr() + ((last_m - 1) * self.cfg.hidden_size * 2) as u64;
                for &dup_i in &idxs[1..] {
                    let dup_sl = reqs[dup_i].0;
                    self.clone_seq_slot(dup_sl, lead_sl)?;
                    let dup_samp = reqs[dup_i].2;
                    first_toks[dup_i] = if dup_samp.is_none_or(|(c, _)| c.temp <= 0.0) && lead_samp.is_none_or(|(c, _)| c.temp <= 0.0) {
                        t0
                    } else {
                        self.sample_logits_gpu(last_h_ptr, 1, &[dup_samp], None)?[0]
                    };
                }
            }
        }
        Ok(first_toks)
    }

    fn ensure_graph_batch_short(&mut self, b_idx: usize) -> Result<()> {
        if self.graph_batch_short[b_idx].is_some() {
            return Ok(());
        }
        let b = BATCH_BUCKETS[b_idx];
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        let mut bind_a = Q4MslotBindArgs {
            slot_ids: self.scratch.b_slot_ids.ptr(),
            table_ple: self.scratch.b_table_ple.ptr(),
            table_gdn_s: self.scratch.b_table_gdn_s.ptr(),
            table_gdn_c: self.scratch.b_table_gdn_c.ptr(),
            table_qsa: self.scratch.b_table_qsa.ptr(),
            out_ple: self.scratch.b_out_ple.ptr(),
            out_gdn_s: self.scratch.b_out_gdn_s.ptr(),
            out_gdn_c: self.scratch.b_out_gdn_c.ptr(),
            out_qsa: self.scratch.b_out_qsa.ptr(),
            batch_b: b as i32,
            max_slots: self.n_slots as i32,
            n_gdn: self.cfg.num_gdn_layers() as i32,
            n_qsa: self.cfg.num_qsa_layers() as i32,
        };
        unsafe {
            self.kernels.launch("q4_mslot_bind", &LaunchConfig::new([1, 1, 1], [128, 1, 1], &self.stream), &mut bind_a)?;
        }
        self.forward_body(0, self.scratch.tok_ids.ptr(), b, 0, 0, false, true, false, true)?;
        let g = cap.end()?;
        let exec = g.instantiate(0)?;
        exec.upload(&self.stream)?;
        self.stream.synchronize()?;
        self.graph_batch_short[b_idx] = Some(exec);
        Ok(())
    }

    /// Lockstep batched decode across `B` (`1..=64`) concurrent sequence slots with CUDA Graphs!
    pub fn step_batched_slots(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        let b = slot_ids.len();
        ensure!(b > 0 && b <= self.n_slots, "invalid batch size {b} (n_slots={})", self.n_slots);
        self.fill_ple_host_batched(slot_ids, toks);

        let sl_i32: Vec<i32> = slot_ids.iter().map(|&s| s as i32).collect();
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let tok_i32: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        self.scratch.b_slot_ids.write_async(0, bytemuck::cast_slice(&sl_i32), &self.stream)?;
        self.scratch.b_slot_pos.write_async(0, bytemuck::cast_slice(&pos_i32), &self.stream)?;
        self.scratch.tok_ids.write_async(0, bytemuck::cast_slice(&tok_i32), &self.stream)?;

        let max_p = positions.iter().copied().max().unwrap_or(0);
        let short_ctx = max_p < self.cfg.indexer_budget;
        // Disabling capture must still run the eager forward pass for a bucket-sized batch.
        let bucket_idx = if short_ctx && !env_flag("Q4_NO_GRAPH") {
            BATCH_BUCKETS.iter().position(|&bk| bk == b)
        } else {
            None
        };

        if let Some(bi) = bucket_idx {
            self.ensure_graph_batch_short(bi)?;
            if let Some(g) = &self.graph_batch_short[bi] {
                g.launch(&self.stream)?;
            }
        } else {
            let mut bind_a = Q4MslotBindArgs {
                slot_ids: self.scratch.b_slot_ids.ptr(),
                table_ple: self.scratch.b_table_ple.ptr(),
                table_gdn_s: self.scratch.b_table_gdn_s.ptr(),
                table_gdn_c: self.scratch.b_table_gdn_c.ptr(),
                table_qsa: self.scratch.b_table_qsa.ptr(),
                out_ple: self.scratch.b_out_ple.ptr(),
                out_gdn_s: self.scratch.b_out_gdn_s.ptr(),
                out_gdn_c: self.scratch.b_out_gdn_c.ptr(),
                out_qsa: self.scratch.b_out_qsa.ptr(),
                batch_b: b as i32,
                max_slots: self.n_slots as i32,
                n_gdn: self.cfg.num_gdn_layers() as i32,
                n_qsa: self.cfg.num_qsa_layers() as i32,
            };
            unsafe {
                self.kernels.launch("q4_mslot_bind", &LaunchConfig::new([1, 1, 1], [128, 1, 1], &self.stream), &mut bind_a)?;
            }
            self.forward_body(0, self.scratch.tok_ids.ptr(), b, 0, 0, false, true, false, short_ctx)?;
        }

        for (&sl, &p) in slot_ids.iter().zip(positions.iter()) {
            self.slots[sl].pos = p + 1;
        }
        let mut presence = None;
        let penalties: &mut [f32] = bytemuck::cast_slice_mut(self.scratch.presence_penalty.host_slice_mut());
        for ((&slot, &id), cfg) in slot_ids.iter().zip(toks).zip(samples) {
            penalties[slot] = cfg.map_or(0.0, |(c, _)| c.presence_penalty);
            if penalties[slot] != 0.0 {
                self.scratch.presence_first.host_slice_mut()[slot * self.cfg.vocab_size + id as usize] = 1;
                presence = Some(self.scratch.b_slot_ids.ptr());
            }
        }
        self.sample_logits_gpu(self.scratch.mixed_bf16.ptr(), b, samples, presence)
    }

    /// Returns true if all active slots can run lossless batched DFlash2 speculation (`W = 8`, `B <= 32`).
    pub fn can_batched_spec(&self, slot_ids: &[usize], positions: &[usize]) -> bool {
        if env_flag("Q4_NO_BATCH_SPEC") {
            return false;
        }
        let Some(df2) = &self.dflash2 else {
            return false;
        };
        let b = slot_ids.len();
        let max_p = self.slot_ctx_cap.min(self.cfg.indexer_budget);
        b >= 2
            && b <= df2.max_slots
            && slot_ids.iter().all(|&s| s < df2.max_slots)
            && positions.iter().all(|&p| p + MAX_BATCH_VERIFY_W + 2 <= max_p)
            // Verify rows are `b * w` (w >= 8) and every `max_m`-sized scratch holds only `max_m`.
            && b.saturating_mul(8) <= self.max_m
    }

    fn launch_batch_spec_verify_commit(&self, b: usize, w: usize, short_ctx: bool) -> Result<()> {
        let m = b * w;
        ensure!(
            m <= self.max_m,
            "batched spec verify b={b} w={w} (m={m}) exceeds max_m={}",
            self.max_m
        );
        let use_pdl = !env_flag("INK_NO_PDL");
        let mxfp8_sc = if m > 16 {
            Some((self.scratch.mxfp8_xq.ptr(), self.scratch.mxfp8_xs.ptr()))
        } else {
            None
        };

        // 1. GPU-side pointer bind (`b_out_ple`, `b_out_gdn_*`, `b_out_qsa [n_qsa * B * W * 5]`) + position expand (`b_slot_pos [B * W]`)!
        let mut bind_a = Q4MslotBindArgs {
            slot_ids: self.scratch.b_slot_ids.ptr(),
            table_ple: self.scratch.b_table_ple.ptr(),
            table_gdn_s: self.scratch.b_table_gdn_s.ptr(),
            table_gdn_c: self.scratch.b_table_gdn_c.ptr(),
            table_qsa: self.scratch.b_table_qsa.ptr(),
            out_ple: self.scratch.b_out_ple.ptr(),
            out_gdn_s: self.scratch.b_out_gdn_s.ptr(),
            out_gdn_c: self.scratch.b_out_gdn_c.ptr(),
            out_qsa: self.scratch.b_out_qsa.ptr(),
            batch_b: b as i32,
            max_slots: self.n_slots as i32,
            n_gdn: self.cfg.num_gdn_layers() as i32,
            n_qsa: self.cfg.num_qsa_layers() as i32,
        };
        let mut lcfg_b = LaunchConfig::new([1, w as u32, 1], [256, 1, 1], &self.stream);
        lcfg_b.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_mslot_bind_spec", &lcfg_b, &mut bind_a)? };

        let mut pe_a = Q4Df2SelectArgs {
            d_pos: self.scratch.d_pos.ptr(),
            d_verify_toks: self.scratch.b_slot_pos.ptr(),
            steps: w as i32,
            top_k: b as i32,
            ..Default::default()
        };
        let mut lcfg_pe = LaunchConfig::new([(m as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream);
        lcfg_pe.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_mslot_pos_expand", &lcfg_pe, &mut pe_a)? };

        // 2. Verify ALL `M = B * W` tokens in ONE Blackwell Tensor-Core target forward pass!
        self.forward_body(0, self.scratch.verify_toks_host.ptr(), m, 0, 0, true, true, true, short_ctx)?;
        self.launch_lm_head_greedy(self.scratch.mixed_bf16.ptr(), m, self.scratch.out_toks.ptr())?;

        // 3. Accept + Commit ALL `B` slots in parallel on GPU!
        let mut acc_a = Q4Df2SelectArgs {
            top_ids: self.scratch.out_toks.ptr(),
            d_accepted: self.scratch.d_accepted.ptr(),
            d_anchor: self.scratch.d_anchor.ptr(),
            d_pos: self.scratch.d_pos.ptr(),
            d_verify_toks: self.scratch.verify_toks_host.ptr(),
            round_out_host: self.scratch.round_out_host.ptr(),
            steps: w as i32,
            ..Default::default()
        };
        let mut lcfg_acc = LaunchConfig::new([b as u32, 1, 1], [32, 1, 1], &self.stream);
        lcfg_acc.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_df2_accept_advance", &lcfg_acc, &mut acc_a)? };

        let state_is_bf16 = self.n_slots > 1 || env_flag("Q4_SSM_BF16");
        let n_gdn = self.cfg.num_gdn_layers();
        let nv = self.cfg.linear_num_value_heads;
        let nk = self.cfg.linear_num_key_heads;
        let ds = self.cfg.linear_value_head_dim;
        let qkvz_stride = self.cfg.gdn_conv_dim() + self.cfg.gdn_val_dim() + 2 * nv;
        let mut gca = Q4GdnCommitAllArgs {
            ssm_ptrs: self.scratch.b_out_gdn_s.ptr(),
            conv_ptrs: self.scratch.b_out_gdn_c.ptr(),
            k_taps: self.scratch.gdn_tap_k.ptr(),
            v_taps: self.scratch.gdn_tap_v.ptr(),
            beta_taps: self.scratch.gdn_tap_beta.ptr(),
            decay_taps: self.scratch.gdn_tap_decay.ptr(),
            qkv_taps: self.scratch.gdn_tap_qkv.ptr(),
            d_accepted: self.scratch.d_accepted.ptr(),
            max_w: w as i32,
            n_k_heads: nk as i32,
            n_v_heads: nv as i32,
            d_state: ds as i32,
            kern: self.cfg.linear_conv_kernel_dim as i32,
            qkvz_stride: qkvz_stride as i32,
            state_is_bf16: i32::from(state_is_bf16),
            _pad: 0,
        };
        let mut lcfg_gc = LaunchConfig::new([(nv + 1) as u32, n_gdn as u32, b as u32], [512, 1, 1], &self.stream);
        lcfg_gc.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_gdn_commit_all", &lcfg_gc, &mut gca)? };

        let mut pca = Q4PleArgs {
            conv_hist: 0,
            normed_buf: self.scratch.ple_normed.ptr(),
            d_accepted: self.scratch.d_accepted.ptr(),
            slot_hist_ptrs: self.scratch.b_out_ple.ptr(),
            m: w as i32,
            hidden: self.cfg.hidden_size as i32,
            hc: self.cfg.hc_count as i32,
            kern: self.cfg.ple_conv_kernel_size as i32,
            dil: self.cfg.ngram_size as i32,
            ..Default::default()
        };
        let mut lcfg_pc = LaunchConfig::new([(self.cfg.hc_dim() as u32).div_ceil(256), b as u32, 1], [256, 1, 1], &self.stream);
        lcfg_pc.pdl = use_pdl;
        unsafe { self.kernels.launch("q4_ple_commit_hist", &lcfg_pc, &mut pca)? };

        if let Some(df2) = &self.dflash2 {
            df2.commit_context_batch(
                &self.stream,
                &self.kernels,
                self.scratch.df2_taps.ptr(),
                w,
                b,
                0,
                0,
                self.scratch.d_pos.ptr(),
                self.scratch.d_accepted.ptr(),
                self.scratch.b_slot_ids.ptr(),
                mxfp8_sc,
            )?;
        }
        Ok(())
    }

    fn ensure_graph_batch_df2(&mut self, b: usize) -> Result<()> {
        if env_flag("Q4_NO_GRAPH") || self.graph_batch_df2.contains_key(&b) {
            return Ok(());
        }
        let df_mxfp8_sc = if b * 8 > 16 {
            Some((self.scratch.mxfp8_xq.ptr(), self.scratch.mxfp8_xs.ptr()))
        } else {
            None
        };
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        if let Some(df2) = &self.dflash2 {
            df2.propose_block8_batch_async(
                &self.stream,
                &self.kernels,
                self.weights.embed_w.ptr(),
                &self.weights.lm_head,
                b,
                self.scratch.d_pos.ptr(),
                self.scratch.d_anchor.ptr(),
                self.scratch.b_slot_ids.ptr(),
                self.scratch.verify_toks_host.ptr(),
                0,
                None,
                df_mxfp8_sc,
            )?;
        }
        let g = cap.end()?;
        let exec = g.instantiate(0)?;
        exec.upload(&self.stream)?;
        self.stream.synchronize()?;
        self.graph_batch_df2.insert(b, exec);
        Ok(())
    }

    fn ensure_graph_batch_spec(&mut self, b: usize, w: usize, short_ctx: bool) -> Result<()> {
        if env_flag("Q4_NO_GRAPH") || self.graph_batch_spec.contains_key(&(b, w, short_ctx)) {
            return Ok(());
        }
        let cap = Graph::begin_capture_relaxed(&self.stream)?;
        self.launch_batch_spec_verify_commit(b, w, short_ctx)?;
        let g = cap.end()?;
        let exec = g.instantiate(0)?;
        exec.upload(&self.stream)?;
        self.stream.synchronize()?;
        self.graph_batch_spec.insert((b, w, short_ctx), exec);
        Ok(())
    }

    /// Batched lossless speculative decode (`B <= 64` slots x `W = 8` or `W = 16` via SuffixHashTable = up to `1024` tokens verified in ONE CUDA-Graphed Blackwell Tensor-Core pass!).
    pub fn step_batched_spec_slots(
        &mut self,
        slot_ids: &[usize],
        cur_toks: &[u32],
        positions: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        let b = slot_ids.len();
        let df_mxfp8_sc = if b * 8 > 16 {
            Some((self.scratch.mxfp8_xq.ptr(), self.scratch.mxfp8_xs.ptr()))
        } else {
            None
        };

        // 1. Upload slot_ids, positions, anchor tokens -> run ONE batched DFlash2 draft (`[B, 8]`) for ALL `B` slots!
        let sl_i32: Vec<i32> = slot_ids.iter().map(|&s| s as i32).collect();
        let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
        let anc_i32: Vec<i32> = cur_toks.iter().map(|&t| t as i32).collect();
        self.scratch.b_slot_ids.write_async(0, bytemuck::cast_slice(&sl_i32), &self.stream)?;
        self.scratch.d_pos.write_async(0, bytemuck::cast_slice(&pos_i32), &self.stream)?;
        self.scratch.d_anchor.write_async(0, bytemuck::cast_slice(&anc_i32), &self.stream)?;

        let use_graph_b = matches!(b, 8 | 16 | 32 | 64) && !env_flag("Q4_NO_GRAPH");
        if use_graph_b {
            self.ensure_graph_batch_df2(b)?;
            if let Some(g) = self.graph_batch_df2.get(&b) {
                g.launch(&self.stream)?;
            }
        } else if let Some(df2) = &self.dflash2 {
            df2.propose_block8_batch_async(
                &self.stream,
                &self.kernels,
                self.weights.embed_w.ptr(),
                &self.weights.lm_head,
                b,
                self.scratch.d_pos.ptr(),
                self.scratch.d_anchor.ptr(),
                self.scratch.b_slot_ids.ptr(),
                self.scratch.verify_toks_host.ptr(),
                0,
                None,
                df_mxfp8_sc,
            )?;
        }
        self.stream.synchronize()?;

        // 2. Read `[B, 8]` drafted tokens, try per-slot SuffixHashTable extension to `W = 16`!
        let mut blocks = vec![[0u32; MAX_VERIFY_W]; b];
        {
            let hs: &[i32] = bytemuck::cast_slice(self.scratch.verify_toks_host.host_slice());
            for bi in 0..b {
                for t in 0..8 {
                    blocks[bi][t] = hs[bi * 8 + t] as u32;
                }
            }
        }
        let max_p = positions.iter().copied().max().unwrap_or(0);
        let mut ext16_hits = 0usize;
        if b <= MAX_BATCH_SLOTS && max_p + MAX_BATCH_VERIFY_W <= self.cfg.indexer_budget && !env_flag("Q4_NO_W16") {
            for bi in 0..b {
                let ext = self.slots[slot_ids[bi]].suffix.try_extend(&mut blocks[bi], 8);
                if ext >= MAX_BATCH_VERIFY_W {
                    ext16_hits += 1;
                }
            }
        }
        let w = {
            let w16 = b <= MAX_BATCH_SLOTS && ext16_hits * 4 >= b * 3;
            // `forward_body` writes `max_m`-row scratch buffers, so `b * w` must fit; this can only
            // bite when `--chunk` is below `b * 16` (`can_batched_spec` already requires `b * 8 <= max_m`).
            if w16 && b * MAX_BATCH_VERIFY_W <= self.max_m {
                MAX_BATCH_VERIFY_W
            } else {
                8usize
            }
        };
        let m = b * w;
        ensure!(
            m <= self.max_m,
            "batched spec verify b={b} w={w} (m={m}) exceeds max_m={}",
            self.max_m
        );
        self.cur_batch_spec_w = w;

        let mut all_toks = vec![0u32; m];
        for bi in 0..b {
            for t in 0..w {
                all_toks[bi * w + t] = blocks[bi][t];
            }
        }
        if w > 8 {
            let hs_mut: &mut [i32] = bytemuck::cast_slice_mut(self.scratch.verify_toks_host.host_slice_mut());
            for i in 0..m {
                hs_mut[i] = all_toks[i] as i32;
            }
        }
        // Fill `ple_emb_host` for all `B * W` tokens without mutating `ple_prev` yet
        if let Some(ple) = &self.weights.ple_table {
            let ple_dim = self.cfg.ple_embed_dim;
            let dst_all: &mut [u16] = bytemuck::cast_slice_mut(self.scratch.ple_emb_host.host_slice_mut());
            for bi in 0..b {
                let sl = slot_ids[bi];
                let mut prev = self.slots[sl].ple_prev;
                for t in 0..w {
                    let row = bi * w + t;
                    let tok = all_toks[row];
                    ple.gather_token_bf16(tok, &prev, &mut dst_all[row * ple_dim..(row + 1) * ple_dim]);
                    prev = [Some(tok), prev[0]];
                }
            }
        }

        // 3. Launch ONE CUDA Graph (for B in {8, 16, 32, 64}) or direct GPU-bound verify + commit!
        let short_ctx = max_p + w <= self.cfg.indexer_budget;
        let use_graph = matches!(b, 8 | 16 | 32 | 64) && !env_flag("Q4_NO_GRAPH");
        if use_graph {
            self.ensure_graph_batch_spec(b, w, short_ctx)?;
            if let Some(g) = self.graph_batch_spec.get(&(b, w, short_ctx)) {
                g.launch(&self.stream)?;
            }
        } else {
            self.launch_batch_spec_verify_commit(b, w, short_ctx)?;
        }
        self.stream.synchronize()?;

        // 4. Read per-slot accepted tokens & update CPU `ple_prev` / `pos` / `suffix`
        let rh: &[i32] = bytemuck::cast_slice(self.scratch.round_out_host.host_slice());
        let mut out = Vec::with_capacity(b);
        for bi in 0..b {
            let sl = slot_ids[bi];
            let base = bi * 64;
            let prod = (rh[base] as usize).clamp(1, w);
            let new_pos = rh[base + 63] as usize;
            let mut toks = Vec::with_capacity(prod);
            for k in 0..prod {
                toks.push(rh[base + 1 + k] as u32);
            }
            for t in 0..prod {
                let tok = all_toks[bi * w + t];
                self.slots[sl].ple_prev = [Some(tok), self.slots[sl].ple_prev[0]];
            }
            self.slots[sl].suffix.push_tokens(&toks);
            self.slots[sl].pos = new_pos;
            out.push(toks);
        }
        Ok(out)
    }
}

impl crate::vision::VisionRunner for Qwen4Cuda {
    fn resources(&self) -> (&crate::vision::VisionState, &Kernels, &Stream) {
        (&self.vision, &self.kernels, &self.stream)
    }
    fn vision_mut(&mut self) -> &mut crate::vision::VisionState { &mut self.vision }
    fn dimensions(&self) -> (usize, u32, usize) {
        (self.full_cfg.hidden_size, self.full_cfg.image_token_id, self.slot_ctx_cap)
    }
    fn clear_sequence(&mut self) -> Result<()> { self.reset() }
    fn score(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.eval_logits(ids)
    }
    fn stream_visual(&mut self, ids: &[u32], max_new: usize, sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool) -> Result<()> {
        self.generate_stream(ids, max_new, sample, sink)?;
        Ok(())
    }
}
