//! Unified Apple Silicon Metal 4 engine for `qwen35` (`Qwen35MetalEngine`), combining:
//! - 436-dispatch fused `RecordedCmd` `M=1` decode (`GpuDecode` + FP16 GDN state + 2-row `KQ_TWO`/`IQ` GEMVs),
//! - Hardware `simdgroup_matrix` / M5+ `matmul2d` NAX chunked prefill (`GpuPrefill`),
//! - 3-tier `ReplaySSM` zero-snapshot speculative verifier (`[n<=4, n<=8, n<=16]`) + wide `M=32..192` prefill burst verifier,
//! - Optional `DFlash + Weaver` 2-branch block-diffusion drafter (`DFlashGpu`),
//! - Zero-VRAM `ShadowBurstDrafter` (warm forward cursor + 1-token post-edit bridge + JSON/diff shadow views + OpenAI `prediction`)
//!   with HyperQwen `NSTRONG/AGREE` hybrid fusion and Ratio-of-Sums `SpecGovernor`,
//! - Exact Leviathan/Chen speculative rejection sampling (`temperature > 0`) over zero-copy UMA FP16 verify logits,
//! - Zero-host-copy GPU-resident Grow-on-Demand Multi-Bank History Cache (up to 6 compact 512-row-grown KV banks +
//!   12 GPU recurrent anchors + in-place live KV/recurrent prefix reuse).

use anyhow::{ensure, Result};
use gguf::Gguf;
use sidecar::Sidecar;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;
use vk::{Buf, Gpu, Item};

const Q35M_KV_SNAPSHOT_MAGIC: u32 = 0x534D_3351; // "Q3MS"
const Q35M_KV_SNAPSHOT_VERSION: u32 = 1;
const Q35M_KV_SNAPSHOT_MAX_ANCHORS: usize = 4;

fn q35m_kv_ident(path: &Path) -> [u64; 3] {
    let mut name_hash = 0xcbf2_9ce4_8422_2325u64;
    if let Some(n) = path.file_name().and_then(|s| s.to_str()) {
        for &b in n.as_bytes() {
            name_hash ^= b as u64;
            name_hash = name_hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    let meta = std::fs::metadata(path).ok();
    let size = meta.as_ref().map_or(0, |m| m.len());
    let mtime = meta
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64);
    [name_hash, size, mtime]
}

use crate::burst_draft::{BurstProposal, ShadowBurstDrafter, SpecGovernor};
use crate::dflash_gpu::DFlashGpu;
use crate::gpu::GpuDecode;
use crate::gpu_prefill::{GpuPrefill, PfCmd};
use crate::sample::{self, Rng, SampleCfg};
use crate::vision::InputSegment;
use crate::Config;

const ANCHOR_STRIDE: usize = 512;
const BANK_GROW_STRIDE: usize = 512;
const PF_CHUNK: usize = 512;
const DEFAULT_MAX_BANKS: usize = 8;
const MAX_TOTAL_ANCHORS: usize = 16;
/// Upper bound on the GPU memory held by saved conversations, whatever the working set leaves free.
const HISTORY_BANK_BUDGET_MAX: usize = 8 << 30;

/// GPU memory the saved-conversation banks may hold: one third of the working set the model
/// leaves free, capped at `HISTORY_BANK_BUDGET_MAX`. A bank holds the conversation's attention
/// KV (32 KB per token for Qwen3.5-4B), so the earlier 1 GiB ceiling stopped saving conversations
/// past about 32K tokens on a 24 GiB Mac and every later turn re-prefilled the whole conversation.
/// The budget never exceeds the one-third share: on a tight heap it can fall below four
/// recurrent states, and `GpuHistoryCache::make_room` then keeps the anchors that fit.
fn history_bank_budget(free_est: usize) -> usize {
    (free_est / 3).min(HISTORY_BANK_BUDGET_MAX)
}

/// The engine's bank budget: `LUNATIC_BANK_BUDGET_MB` sets it in MiB (for A/B runs; a value that
/// does not fit is ignored), otherwise [history_bank_budget] of the free working set. The budget
/// is soft, as before: `sync_bank_anchor` checks a growth plus its anchors against it, so a bank
/// grown in steps, or the pinned bank that `make_room` keeps, can end above it. A budget of 0
/// leaves every request working and saves nothing.
fn bank_budget(free_est: usize) -> usize {
    bank_budget_of(free_est, std::env::var("LUNATIC_BANK_BUDGET_MB").ok().as_deref())
}

fn bank_budget_of(free_est: usize, override_mb: Option<&str>) -> usize {
    override_mb
        .and_then(|v| v.parse::<usize>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .unwrap_or_else(|| history_bank_budget(free_est))
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// A presence penalty disables draft injection during decode. Only the saved
/// prompt is reusable when the next request includes the 17 emitted tokens.
#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal, QWEN35_GGUF, QWEN35_DRAFT"]
fn dflash_penalty_keeps_only_the_injected_prefix() -> Result<()> {
    let target = std::env::var("QWEN35_GGUF")?;
    let draft = std::env::var("QWEN35_DRAFT")?;
    let g = Gguf::open(Path::new(&target))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, Some(Path::new(&draft)), true)?;
    ensure!(e.has_dflash() && e.cache.max_banks >= 2, "need DFlash and multiple banks");
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let text = tok.tokenize_protocol_segment(include_str!("../../../LICENSE"))?;
    let prompt = text[..128].repeat(5);
    let a = prompt.as_slice();
    let b = &text[256..416];
    const N: usize = 17;
    let penalty = SampleCfg { temp: 0.6, presence_penalty: 0.75, ..Default::default() };
    let mut turn = a.to_vec();
    let result = e.generate_stream(&gpu, &g, a, N, Some((&penalty, 947)), None, &[], &mut |t| {
        turn.push(t);
        true
    })?;
    assert_eq!(result, (N, 0));
    assert_eq!(turn.len(), a.len() + N);
    assert_eq!(e.reusable_prefix_len(&turn), a.len(), "draft KV ends at the prompt");
    assert_eq!(e.eval_logits(&gpu, &g, b)?.1, 0);
    assert_eq!(e.reusable_prefix_len(&turn), a.len());
    let (_, hit) = e.eval_logits(&gpu, &g, &turn)?;
    assert_eq!(hit, a.len());
    assert_eq!(e.last_prefix_report().restored_tokens, hit);
    assert_eq!(e.reusable_prefix_len(&turn), turn.len());
    Ok(())
}

struct GpuRecAnchor {
    len: usize,
    ssm: Buf,
    conv: Buf,
    last_logits: Option<Vec<f32>>,
    approx_bytes: usize,
    last_used_tick: u64,
}

struct GpuHistoryBank {
    tokens: Vec<u32>,
    cap_rows: usize,
    kv_pages: Vec<Buf>,
    anchors: Vec<GpuRecAnchor>,
    kv_bytes: usize,
    last_used_tick: u64,
}

#[derive(Clone, Copy)]
struct HistoryKvLayout {
    trunk_planes: usize,
    trunk_row: usize,
    draft_planes: usize,
    draft_row: usize,
}

impl HistoryKvLayout {
    fn planes(self) -> impl Iterator<Item = HistoryKvPlane> {
        (0..self.trunk_planes + self.draft_planes).map(move |i| {
            if i < self.trunk_planes {
                HistoryKvPlane { offset_per_row: i * self.trunk_row, row_bytes: self.trunk_row }
            } else {
                HistoryKvPlane {
                    offset_per_row: self.trunk_planes * self.trunk_row
                        + (i - self.trunk_planes) * self.draft_row,
                    row_bytes: self.draft_row,
                }
            }
        })
    }

    fn bytes_per_row(self) -> usize {
        self.trunk_planes * self.trunk_row + self.draft_planes * self.draft_row
    }
}

struct HistoryKvPlane {
    offset_per_row: usize,
    row_bytes: usize,
}

impl GpuHistoryBank {
    fn grow_kv(&mut self, gpu: &Gpu, need_cap: usize, bytes_per_row: usize) -> Result<()> {
        let old_pages = self.kv_pages.len();
        for row0 in (self.cap_rows..need_cap).step_by(BANK_GROW_STRIDE) {
            let rows = (need_cap - row0).min(BANK_GROW_STRIDE);
            match gpu.alloc((rows * bytes_per_row).max(16) as u64) {
                Ok(buf) => self.kv_pages.push(buf),
                Err(err) => {
                    self.kv_pages.truncate(old_pages);
                    return Err(err);
                }
            }
        }
        self.cap_rows = need_cap;
        self.kv_bytes = need_cap * bytes_per_row;
        Ok(())
    }

    /// Backup pages store one contiguous run per K/V plane. Only the backup is
    /// paged; attention still reads the original flat live buffers.
    fn kv_copies<'a>(
        &'a self,
        plane: HistoryKvPlane,
        rows: std::ops::Range<usize>,
        flat: &'a Buf,
        store: bool,
        items: &mut Vec<Item<'a>>,
    ) {
        if rows.is_empty() {
            return;
        }
        let first = rows.start / BANK_GROW_STRIDE;
        let last = (rows.end - 1) / BANK_GROW_STRIDE;
        for (i, page) in self.kv_pages[first..=last].iter().enumerate() {
            let base = (first + i) * BANK_GROW_STRIDE;
            let page_rows = (self.cap_rows - base).min(BANK_GROW_STRIDE);
            let start = rows.start.max(base);
            let end = rows.end.min(base + page_rows);
            let page_off = (plane.offset_per_row * page_rows + (start - base) * plane.row_bytes) as u64;
            let flat_off = (start * plane.row_bytes) as u64;
            let bytes = ((end - start) * plane.row_bytes) as u64;
            items.push(if store {
                Item::Copy(flat, flat_off, page, page_off, bytes)
            } else {
                Item::Copy(page, page_off, flat, flat_off, bytes)
            });
        }
    }
}

struct GpuHistoryCache {
    banks: Vec<GpuHistoryBank>,
    max_banks: usize,
    max_anchors: usize,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
}

impl GpuHistoryCache {
    fn new(max_banks: usize, max_anchors: usize, max_bytes: usize) -> Self {
        Self {
            banks: Vec::with_capacity(max_banks),
            max_banks: max_banks.max(1),
            max_anchors: max_anchors.max(2),
            max_bytes,
            total_bytes: 0,
            tick: 0,
        }
    }

    fn total_anchors(&self) -> usize {
        self.banks.iter().map(|b| b.anchors.len()).sum()
    }

    fn recompute_bytes(&mut self) {
        self.total_bytes = self
            .banks
            .iter()
            .map(|b| b.kv_bytes + b.anchors.iter().map(|a| a.approx_bytes).sum::<usize>())
            .sum();
    }

    /// Find `(bank_idx, anchor_idx, anchor_len)` maximizing `anchor_len` across all banks.
    fn find_best(&self, ids: &[u32], allow_full_match: bool) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize, u64)> = None;
        for (bi, bank) in self.banks.iter().enumerate() {
            if bank.tokens.is_empty() || bank.anchors.is_empty() {
                continue;
            }
            let common = common_prefix_len(&bank.tokens, ids);
            if common == 0 {
                continue;
            }
            for (ai, a) in bank.anchors.iter().enumerate() {
                if a.len == 0 || a.len > common {
                    continue;
                }
                if a.len == ids.len() && !allow_full_match && a.last_logits.is_none() {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, _, bl, bt)) => a.len > bl || (a.len == bl && a.last_used_tick > bt),
                };
                if better {
                    best = Some((bi, ai, a.len, a.last_used_tick));
                }
            }
        }
        best.map(|(bi, ai, len, _)| (bi, ai, len))
    }

    fn touch_bank_anchor(&mut self, bi: usize, ai: Option<usize>) {
        self.tick += 1;
        let t = self.tick;
        if let Some(bank) = self.banks.get_mut(bi) {
            bank.last_used_tick = t;
            if let Some(a_idx) = ai {
                if let Some(a) = bank.anchors.get_mut(a_idx) {
                    a.last_used_tick = t;
                }
            }
        }
    }

    /// Evict cold interior anchors / LRU banks until `total_bytes + needed <= max_bytes` and `total_anchors < max_anchors`.
    /// Return the pinned bank's index after eviction.
    fn make_room(&mut self, needed_bytes: usize, need_anchor_slot: bool, mut pin_bank: usize) -> usize {
        // 1. Evict oldest non-sole anchors first (preserving every bank's latest anchor when possible).
        while (need_anchor_slot && self.total_anchors() >= self.max_anchors)
            || (self.total_bytes + needed_bytes > self.max_bytes && self.total_anchors() > self.banks.len())
        {
            let mut victim: Option<(usize, usize, u64)> = None;
            for (bi, b) in self.banks.iter().enumerate() {
                if b.anchors.len() <= 1 {
                    continue;
                }
                for (ai, a) in b.anchors.iter().enumerate() {
                    if victim.map_or(true, |(_, _, vt)| a.last_used_tick < vt) {
                        victim = Some((bi, ai, a.last_used_tick));
                    }
                }
            }
            if let Some((bi, ai, _)) = victim {
                self.banks[bi].anchors.remove(ai);
                self.recompute_bytes();
            } else {
                break;
            }
        }

        // 2. If still over byte budget, evict cold unpinned banks.
        while self.total_bytes + needed_bytes > self.max_bytes && self.banks.len() > 1 {
            let victim = self
                .banks
                .iter()
                .enumerate()
                .filter(|(bi, _)| *bi != pin_bank)
                .min_by_key(|(_, b)| b.last_used_tick)
                .map(|(bi, _)| bi);
            if let Some(v) = victim {
                self.banks.remove(v);
                pin_bank -= usize::from(v < pin_bank);
                self.recompute_bytes();
            } else {
                break;
            }
        }
        pin_bank
    }
}

struct LoadedDFlash {
    _g_dft: Gguf,
    _sc_dft: Sidecar,
    runner: DFlashGpu,
}

pub struct Qwen35MetalEngine {
    pub cfg: Config,
    pub dec: GpuDecode,
    pub pf: GpuPrefill,
    dflash: Option<LoadedDFlash>,
    cache: GpuHistoryCache,
    active_bank: Option<usize>,
    // Only these rows have been restored from or copied to the active bank.
    // Recomputing identical IDs with different prefill cuts can change KV.
    synced_rows: usize,
    live_tokens: Vec<u32>,
    live_logits: Option<Vec<f32>>,
    // Dense causal attention can reuse any prefix still resident in the live KV buffers.
    live_prompt: Option<(Vec<u32>, Vec<f32>)>,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
    governor: SpecGovernor,
    think_tok_id: Option<u32>,
    pub p_min: f32,
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal and QWEN35_GGUF pointing to Qwen3.5-0.8B Q4_K_M"]
fn replayed_prime_restores_the_recomputed_kv() -> Result<()> {
    let path = std::env::var("QWEN35_GGUF")?;
    let g = Gguf::open(Path::new(&path))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let open = || Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, None, false);
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let fact = "The steam train departs each morning at sunrise and passes through the valley. ";
    let ids = tok.encode(&format!(
        "<|im_start|>user\n{}Summarize the trip in one sentence.<|im_end|>\n<|im_start|>assistant\n\
         The trip begins in the morning.<|im_end|>\n<|im_start|>user\n\
         List five landmarks that might be seen along the way.<|im_end|>\n<|im_start|>assistant\n\
         <think>\n\n</think>\n\n",
        fact.repeat(12)
    ))?;
    assert_eq!(ids.len(), 229);
    let (prompt, tail) = ids.split_at(225);
    let continue_from_prompt = |e: &Qwen35MetalEngine| -> Result<Vec<f32>> {
        e.pf.run(&e.dec, &gpu, &g, tail, prompt.len() as u32)?;
        e.dec.read_role(&gpu, "logits")
    };

    // Control with identical prefill cuts (225 + 4), bypassing the cache.
    let (score, expected) = {
        let control = open()?;
        control.dec.reset_state(&gpu)?;
        control.pf.run(&control.dec, &gpu, &g, prompt, 0)?;
        (control.dec.read_role(&gpu, "logits")?, continue_from_prompt(&control)?)
    };

    // Prime in two pieces. A second conversation evicts the 197-row anchor,
    // leaving only the exact prime, which has no logits and must be replayed.
    let mut e = open()?;
    e.cache = GpuHistoryCache::new(2, 2, e.cache.max_bytes);
    assert_eq!(e.prime_prefix(&gpu, &g, &prompt[..197])?, 0);
    assert_eq!(e.prime_prefix(&gpu, &g, prompt)?, 197);
    let peer: Vec<u32> = (0..128).map(|i| 15 + i % 10).collect();
    assert_eq!(e.eval_logits(&gpu, &g, &peer)?.1, 0);
    assert_eq!(e.cache.find_best(prompt, true).map(|(_, _, n)| n), Some(225));
    assert!(e.cache.find_best(prompt, false).is_none());

    e.invalidate_live();
    let (replayed, hit) = e.eval_logits(&gpu, &g, prompt)?;
    assert_eq!(hit, 0);
    assert_eq!(replayed, score);
    let reported = e.last_prefix_report().restored_tokens;
    e.invalidate_live();
    let (restored, hit) = e.eval_logits(&gpu, &g, prompt)?;
    assert_eq!(hit, 225);
    assert_eq!(restored, score);
    // The cached score itself can be correct while the next row reads stale KV.
    let got = continue_from_prompt(&e)?;
    assert_eq!(got.len(), e.dec.vocab as usize);
    assert_eq!(got.len(), expected.len());
    for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
        assert!(a.is_finite() && a.to_bits() == b.to_bits(), "logit {i}: {a} vs {b}");
    }
    assert_eq!(reported, 0, "replaying the entire prompt skipped no rows");
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal and QWEN35_GGUF pointing to Qwen3.5-0.8B Q4_K_M"]
fn scoring_an_interior_prime_keeps_both_endpoints() -> Result<()> {
    let path = std::env::var("QWEN35_GGUF")?;
    let g = Gguf::open(Path::new(&path))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, None, false)?;
    e.cache = GpuHistoryCache::new(4, 16, 1 << 30);
    let ids = vec![15; 1554];
    let shorter = &ids[..1553];

    // Starting at 17 keeps all three 512-row chunks off stride boundaries.
    assert_eq!(e.prime_prefix(&gpu, &g, &ids[..17])?, 0);
    assert_eq!(e.prime_prefix(&gpu, &g, shorter)?, 17);
    let (long, hit) = e.eval_logits(&gpu, &g, &ids)?;
    assert_eq!(hit, 1553);
    let (short, hit) = e.eval_logits(&gpu, &g, shorter)?;
    assert_eq!(hit, 17);
    assert_eq!(e.last_prefix_report().restored_tokens, hit);
    assert_eq!(e.last_prefix_report().prompt_tokens, shorter.len());
    assert_eq!(e.eval_logits(&gpu, &g, &[16; 128])?.1, 0);
    for (n, expected) in [(1553, short), (1554, long)] {
        e.invalidate_live();
        let (out, hit) = e.eval_logits(&gpu, &g, &ids[..n])?;
        assert_eq!(hit, n);
        assert_eq!(out.len(), expected.len());
        assert!(out.iter().zip(&expected).all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal and QWEN35_GGUF"]
fn segmented_questions_then_chat_restore_the_saved_kv_tail() -> Result<()> {
    let path = std::env::var("QWEN35_GGUF")?;
    let g = Gguf::open(Path::new(&path))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, None, false)?;
    e.cache = GpuHistoryCache::new(2, 16, 1 << 30);
    let ids: Vec<u32> = (0..1100).map(|i| 15 + i % 31).collect();
    let prefix = &ids[..755];
    let tail = [72, 81, 23, 95];
    let continue_chat = |e: &Qwen35MetalEngine| -> Result<Vec<f32>> {
        e.pf.run(&e.dec, &gpu, &g, &tail, ids.len() as u32)?;
        e.dec.read_role(&gpu, "logits")
    };

    assert_eq!(e.prime_prefix(&gpu, &g, prefix)?, 0);
    assert_eq!(e.eval_logits(&gpu, &g, &ids)?.1, prefix.len());
    let expected = continue_chat(&e)?;

    // Force a full restore first; the direct control continuation did not update the cursor.
    e.invalidate_live();
    assert_eq!(e.prime_prefix(&gpu, &g, &ids)?, ids.len());
    let bank = e.active_bank;
    // Packed decisions overwrite the chat's live tail on both sides of a KV page boundary.
    let qa = [91; 171];
    let qb = [117; 174];
    assert_eq!(e.eval_logits_batch(&gpu, &g, prefix, &[&qa, &qb])?.1, 2 * prefix.len());
    assert_eq!(e.active_bank, bank);
    assert_eq!(e.synced_rows, prefix.len());
    assert_eq!(e.eval_logits(&gpu, &g, &ids)?.1, ids.len());
    // The anchor itself holds cached logits; continuation checks the restored GPU state.
    assert_eq!(continue_chat(&e)?, expected);
    Ok(())
}

impl Qwen35MetalEngine {
    pub fn open(
        g: &Gguf,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        draft_path: Option<&Path>,
        enable_spec: bool,
    ) -> Result<Self> {
        let cfg = if g.meta.get_str("general.architecture") == Some("hunyuan-dense") {
            ensure!(cfg!(target_os = "macos") && draft_path.is_none(), "Hy-MT3 requires Metal without a drafter");
            let cfg = Config::hy_mt3(g)?;
            ensure!(ctx <= cfg.ctx_len, "Hy-MT3 context exceeds {} tokens", cfg.ctx_len);
            cfg
        } else {
            Config::from_gguf(g)?
        };
        let dec = GpuDecode::new(g, &cfg, sc, gpu, ctx)?;
        let mut pf = GpuPrefill::new(&dec, g, sc, gpu, PF_CHUNK)?;

        let dflash = if let Some(dp) = draft_path.filter(|_| enable_spec) {
            let g_dft = Gguf::open(dp)?;
            if g_dft.meta.get_str("general.architecture") == Some("dflash") {
                let dcfg = crate::dflash_gpu::DFlashConfig::from_gguf(&g_dft)?;
                let req_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
                let sc_dft = crate::weight_image::open(&g_dft, gpu, req_align, sc.working_set())?;
                pf.init_dflash_taps(gpu, cfg.n_embd as usize, &dcfg.target_layers, PF_CHUNK)?;
                let runner = DFlashGpu::new(
                    &dec,
                    pf.taps_buf().unwrap(),
                    g,
                    sc,
                    &g_dft,
                    &sc_dft,
                    gpu,
                    PF_CHUNK,
                )?;
                eprintln!(
                    "lunatic-local: loaded Metal 4 DFlash+Weaver drafter {} (B={}, draft_vocab={})",
                    dp.display(),
                    runner.cfg.block_size,
                    runner.draft_vocab
                );
                Some(LoadedDFlash {
                    _g_dft: g_dft,
                    _sc_dft: sc_dft,
                    runner,
                })
            } else {
                None
            }
        } else {
            None
        };

        let think_tok_id = g
            .vocab
            .tokens
            .iter()
            .position(|t| t == "<think>")
            .map(|i| i as u32);

        let single_bank = matches!(
            std::env::var("LUNATIC_SINGLE_BANK").ok().as_deref(),
            Some("1" | "true")
        );
        let max_banks = if single_bank { 1 } else { DEFAULT_MAX_BANKS };
        let max_anchors = if single_bank { 4 } else { MAX_TOTAL_ANCHORS };
        let heap = gpu.device_local_heap_bytes() as usize;
        let model_est = sc.raw_bytes().len();
        let free_est = heap.saturating_sub(model_est);
        let max_budget = bank_budget(free_est);

        let this = Self {
            cfg,
            dec,
            pf,
            dflash,
            cache: GpuHistoryCache::new(max_banks, max_anchors, max_budget),
            active_bank: None,
            synced_rows: 0,
            live_tokens: Vec::new(),
            live_logits: None,
            live_prompt: None,
            kv_snapshot: prefix_cache::kv_snapshot_env_path()
                .map(|p| (p, q35m_kv_ident(&g.path))),
            prompt_hints: prefix_cache::PromptHints::default(),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            governor: SpecGovernor::new(),
            think_tok_id,
            p_min: 0.26,
        };

        // Warm Metal 4 PSOs and `.qsc` pages once at startup so the first HTTP request pays zero JIT/fault latency.
        if !this.cfg.hunyuan
            && !matches!(
                std::env::var("LUNATIC_NO_WARMUP").ok().as_deref(),
                Some("1" | "true")
            )
        {
            let warm_toks = [1u32; 8];
            let _ = this.pf.run_no_head(&this.dec, gpu, g, &warm_toks, 0);
            if let Some(ref df) = this.dflash {
                let _ = df.runner.inject(gpu, 0, warm_toks.len());
                let _ = df.runner.draft_block(&this.dec, gpu, g, 1, warm_toks.len() as u32, 8);
            }
            let _ = this.dec.step(gpu, g, 1, 0);
            let _ = this.dec.reset_state(gpu);
        }

        Ok(this)
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, q35m_kv_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        let (n_df, df_row_b) = match &self.dflash {
            Some(df) => (df.runner.cfg.n_layer, df.runner.kv_row_bytes()),
            None => (0, 0),
        };
        let mut w = Vec::with_capacity(8 * 12);
        for v in [
            Q35M_KV_SNAPSHOT_MAGIC as u64 | ((Q35M_KV_SNAPSHOT_VERSION as u64) << 32),
            ident[0],
            ident[1],
            ident[2],
            self.dec.ctx as u64,
            self.cfg.hunyuan as u64,
            self.dec.kv_idx.len() as u64,
            self.kv_row_bytes() as u64,
            n_df as u64,
            df_row_b as u64,
            self.ssm_byte_len() as u64,
            self.conv_byte_len() as u64,
        ] {
            w.extend_from_slice(&v.to_le_bytes());
        }
        w
    }

    /// Dump the active conversation KV (and recurrent anchors for dense Qwen3.5) to `<path>.tmp`,
    /// then atomically rename onto `<path>` so the next `serve` / proxy start skips cold re-prefill.
    pub fn save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = Instant::now();
        let row_b = self.kv_row_bytes();

        if self.cfg.hunyuan {
            let src_tokens = self
                .live_prompt
                .as_ref()
                .map(|(t, _)| t.as_slice())
                .filter(|t| !t.is_empty())
                .unwrap_or(&self.live_tokens);
            let len = src_tokens.len().min(self.dec.ctx as usize);
            if len == 0 {
                return Ok(false);
            }
            let layer_bytes = (len * row_b) as u64;
            let stage = gpu.alloc_readback(layer_bytes.max(16))?;
            let mut buf = vec![0u8; stage.size as usize];
            let (_, written) = crate::write_file_atomic_streaming(&path, |out| {
                out.write_all(&self.kv_snapshot_header(ident))?;
                out.write_all(&(len as u64).to_le_bytes())?;
                out.write_all(bytemuck::cast_slice(&src_tokens[..len]))?;
                for &(ik, iv) in &self.dec.kv_idx {
                    for idx in [ik, iv] {
                        gpu.run_items(&[Item::Copy(&self.dec.keep[idx], 0, &stage, 0, layer_bytes)], 1)?;
                        gpu.read_buf_at(&stage, 0, &mut buf[..layer_bytes as usize])?;
                        out.write_all(&buf[..layer_bytes as usize])?;
                    }
                }
                Ok(())
            })?;
            eprintln!(
                "Qwen35Metal(Hy-MT3): wrote kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
                path.display(),
                written as f64 / (1u64 << 20) as f64,
                t0.elapsed().as_secs_f64() * 1e3
            );
            return Ok(true);
        }

        let Some(bi) = self
            .cache
            .banks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.tokens.len() >= prefix_cache::MIN_ANCHOR_LEN
                    && !b.kv_pages.is_empty()
                    && !b.anchors.is_empty()
            })
            .max_by_key(|(_, b)| (b.last_used_tick, b.tokens.len()))
            .map(|(bi, _)| bi)
        else {
            eprintln!("Qwen35Metal: kv snapshot skipped: no conversation bank is populated");
            return Ok(false);
        };
        let bank = &self.cache.banks[bi];
        let len = bank.tokens.len().min(bank.cap_rows);
        let layout = self.history_kv_layout();
        let mut by_len: Vec<usize> = bank
            .anchors
            .iter()
            .enumerate()
            .filter(|(_, a)| a.len > 0 && a.len <= len)
            .map(|(i, _)| i)
            .collect();
        by_len.sort_by(|&a, &b| {
            bank.anchors[b]
                .len
                .cmp(&bank.anchors[a].len)
                .then(bank.anchors[b].last_used_tick.cmp(&bank.anchors[a].last_used_tick))
        });
        let mut picked: Vec<usize> = Vec::with_capacity(Q35M_KV_SNAPSHOT_MAX_ANCHORS);
        for &ai in by_len.iter().take(Q35M_KV_SNAPSHOT_MAX_ANCHORS - 1) {
            if !picked.iter().any(|&p| bank.anchors[p].len == bank.anchors[ai].len) {
                picked.push(ai);
            }
        }
        if let Some(&base_ai) = by_len.last() {
            if picked.len() < Q35M_KV_SNAPSHOT_MAX_ANCHORS
                && !picked.iter().any(|&p| bank.anchors[p].len == bank.anchors[base_ai].len)
            {
                picked.push(base_ai);
            }
        }
        if picked.is_empty() {
            return Ok(false);
        }

        let ssm_b = self.ssm_byte_len();
        let conv_b = self.conv_byte_len();
        let kv_layer_b = len * row_b;
        let df_layer_b = len * layout.draft_row;
        let stage_b = kv_layer_b.max(df_layer_b).max(ssm_b).max(conv_b).max(16) as u64;
        let stage = gpu.alloc_readback(stage_b)?;
        let mut buf = vec![0u8; stage.size as usize];

        let (_, written) = crate::write_file_atomic_streaming(&path, |out| {
            out.write_all(&self.kv_snapshot_header(ident))?;
            out.write_all(&(len as u64).to_le_bytes())?;
            out.write_all(&(picked.len() as u64).to_le_bytes())?;
            out.write_all(bytemuck::cast_slice(&bank.tokens[..len]))?;
            let mut copies = Vec::with_capacity(bank.kv_pages.len());
            for plane in layout.planes() {
                let bytes = len * plane.row_bytes;
                bank.kv_copies(plane, 0..len, &stage, false, &mut copies);
                gpu.run_items(&copies, 1)?;
                copies.clear();
                gpu.read_buf_at(&stage, 0, &mut buf[..bytes])?;
                out.write_all(&buf[..bytes])?;
            }
            for &ai in &picked {
                let a = &bank.anchors[ai];
                out.write_all(&(a.len as u64).to_le_bytes())?;
                gpu.run_items(&[Item::Copy(&a.ssm, 0, &stage, 0, ssm_b as u64)], 1)?;
                gpu.read_buf_at(&stage, 0, &mut buf[..ssm_b])?;
                out.write_all(&buf[..ssm_b])?;
                gpu.run_items(&[Item::Copy(&a.conv, 0, &stage, 0, conv_b as u64)], 1)?;
                gpu.read_buf_at(&stage, 0, &mut buf[..conv_b])?;
                out.write_all(&buf[..conv_b])?;
            }
            Ok(())
        })?;
        eprintln!(
            "Qwen35Metal: wrote kv snapshot {} ({len} tokens, {} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            picked.len(),
            written as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a `--kv-snapshot` written by the previous process. Missing, mismatched, or corrupt
    /// files log a warning and start cold.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("Qwen35Metal: kv snapshot {} unreadable ({e}); starting cold", path.display());
                return Ok(false);
            }
        };
        let t0 = Instant::now();
        let header = self.kv_snapshot_header(ident);
        if bytes.len() < header.len() + 8 || bytes[..header.len()] != header[..] {
            eprintln!(
                "Qwen35Metal: kv snapshot {} ignored: written for a different model, context, or KV geometry",
                path.display()
            );
            return Ok(false);
        }
        let mut off = header.len();
        let read_u64 = |b: &[u8], o: &mut usize| -> Option<u64> {
            let sl = b.get(*o..*o + 8)?;
            *o += 8;
            Some(u64::from_le_bytes(sl.try_into().ok()?))
        };
        let row_b = self.kv_row_bytes();
        let n_attn = self.dec.kv_idx.len();

        if self.cfg.hunyuan {
            let Some(len_u64) = read_u64(&bytes, &mut off) else { return Ok(false); };
            let len = len_u64 as usize;
            if len == 0 || len > self.dec.ctx as usize {
                return Ok(false);
            }
            let tok_b = len * 4;
            let layer_b = len * row_b;
            let expected = off + tok_b + n_attn * 2 * layer_b;
            if bytes.len() != expected {
                eprintln!("Qwen35Metal(Hy-MT3): kv snapshot {} size mismatch; starting cold", path.display());
                return Ok(false);
            }
            let mut tokens = vec![0u32; len];
            bytemuck::cast_slice_mut(&mut tokens).copy_from_slice(&bytes[off..off + tok_b]);
            off += tok_b;
            let stage = gpu.alloc_readback((layer_b as u64).max(16))?;
            for &(ik, iv) in &self.dec.kv_idx {
                for idx in [ik, iv] {
                    gpu.write_buf_at(&stage, 0, &bytes[off..off + layer_b])?;
                    gpu.run_items(&[Item::Copy(&stage, 0, &self.dec.keep[idx], 0, layer_b as u64)], 1)?;
                    off += layer_b;
                }
            }
            self.live_tokens = tokens.clone();
            self.live_logits = None;
            self.live_prompt = Some((tokens, Vec::new()));
            eprintln!(
                "Qwen35Metal(Hy-MT3): restored kv snapshot {} ({len} tokens, {:.1} MiB) in {:.1} ms",
                path.display(),
                bytes.len() as f64 / (1u64 << 20) as f64,
                t0.elapsed().as_secs_f64() * 1e3
            );
            return Ok(true);
        }

        let Some(len_u64) = read_u64(&bytes, &mut off) else { return Ok(false); };
        let Some(n_anc_u64) = read_u64(&bytes, &mut off) else { return Ok(false); };
        let len = len_u64 as usize;
        let n_anc = n_anc_u64 as usize;
        if len < prefix_cache::MIN_ANCHOR_LEN
            || len > self.dec.ctx as usize
            || n_anc == 0
            || n_anc > Q35M_KV_SNAPSHOT_MAX_ANCHORS
        {
            eprintln!("Qwen35Metal: kv snapshot {} invalid bounds; starting cold", path.display());
            return Ok(false);
        }
        let (n_df, df_row_b) = match &self.dflash {
            Some(df) => (df.runner.cfg.n_layer, df.runner.kv_row_bytes()),
            None => (0, 0),
        };
        let ssm_b = self.ssm_byte_len();
        let conv_b = self.conv_byte_len();
        let tok_b = len * 4;
        let kv_layer_b = len * row_b;
        let df_layer_b = len * df_row_b;
        let expected = off + tok_b + n_attn * 2 * kv_layer_b + n_df * 2 * df_layer_b + n_anc * (8 + ssm_b + conv_b);
        if bytes.len() != expected {
            eprintln!("Qwen35Metal: kv snapshot {} size mismatch; starting cold", path.display());
            return Ok(false);
        }
        let mut tokens = vec![0u32; len];
        bytemuck::cast_slice_mut(&mut tokens).copy_from_slice(&bytes[off..off + tok_b]);
        off += tok_b;

        let cap_rows = len
            .max(BANK_GROW_STRIDE)
            .div_ceil(BANK_GROW_STRIDE)
            .saturating_mul(BANK_GROW_STRIDE)
            .min(self.dec.ctx as usize);
        let stage_b = kv_layer_b.max(df_layer_b).max(ssm_b).max(conv_b).max(16) as u64;
        let stage = gpu.alloc_readback(stage_b)?;

        self.cache.tick += 1;
        let tick = self.cache.tick;
        let mut bank = GpuHistoryBank {
            tokens,
            cap_rows: 0,
            kv_pages: Vec::new(),
            anchors: Vec::with_capacity(n_anc),
            kv_bytes: 0,
            last_used_tick: tick,
        };
        let layout = self.history_kv_layout();
        bank.grow_kv(gpu, cap_rows, layout.bytes_per_row())?;
        {
            let mut copies = Vec::with_capacity(bank.kv_pages.len());
            for plane in layout.planes() {
                let plane_bytes = len * plane.row_bytes;
                gpu.write_buf_at(&stage, 0, &bytes[off..off + plane_bytes])?;
                bank.kv_copies(plane, 0..len, &stage, true, &mut copies);
                gpu.run_items(&copies, 1)?;
                copies.clear();
                off += plane_bytes;
            }
        }
        for _ in 0..n_anc {
            let alen = read_u64(&bytes, &mut off).unwrap_or(0) as usize;
            if alen == 0 || alen > len {
                eprintln!("Qwen35Metal: kv snapshot {} invalid anchor len {alen}; starting cold", path.display());
                return Ok(false);
            }
            let ssm = gpu.alloc(ssm_b as u64)?;
            gpu.write_buf_at(&stage, 0, &bytes[off..off + ssm_b])?;
            gpu.run_items(&[Item::Copy(&stage, 0, &ssm, 0, ssm_b as u64)], 1)?;
            off += ssm_b;
            let conv = gpu.alloc(conv_b as u64)?;
            gpu.write_buf_at(&stage, 0, &bytes[off..off + conv_b])?;
            gpu.run_items(&[Item::Copy(&stage, 0, &conv, 0, conv_b as u64)], 1)?;
            off += conv_b;
            bank.anchors.push(GpuRecAnchor {
                len: alen,
                ssm,
                conv,
                last_logits: None,
                approx_bytes: ssm_b + conv_b,
                last_used_tick: tick,
            });
        }
        if let Some(df) = &mut self.dflash {
            let sl_copies = df.runner.stage_shortlist_tokens(&bank.tokens);
            if !sl_copies.is_empty() {
                let mut pcmds = Vec::with_capacity(sl_copies.len() * 2);
                df.runner.append_shortlist_copies(&self.dec, &sl_copies, &mut pcmds);
                let items: Vec<Item> = pcmds
                    .iter()
                    .filter_map(|c| match *c {
                        PfCmd::Copy(src, so, dst, doff, len) => Some(Item::Copy(src, so, dst, doff, len)),
                        PfCmd::Dispatch(..) => None,
                    })
                    .collect();
                if !items.is_empty() {
                    let _ = gpu.run_items(&items, 1)?;
                }
            }
        }
        self.cache.banks = vec![bank];
        self.cache.recompute_bytes();
        self.active_bank = None;
        self.live_tokens.clear();
        self.live_logits = None;
        self.live_prompt = None;
        eprintln!(
            "Qwen35Metal: restored kv snapshot {} ({len} tokens, {n_anc} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        if self.cfg.hunyuan {
            return self
                .live_prompt
                .as_ref()
                .map_or(0, |(t, _)| common_prefix_len(t, ids));
        }
        let common_live = common_prefix_len(&self.live_tokens, ids);
        let live_ok = !self.live_tokens.is_empty()
            && self.live_tokens.len() == common_live
            && (self.live_tokens.len() < ids.len() || self.live_logits.is_some());
        let live_len = if live_ok { self.live_tokens.len() } else { 0 };
        let bank_len = self.cache.find_best(ids, false).map_or(0, |(_, _, l)| l);
        live_len.max(bank_len)
    }

    pub fn mode_summary(&self) -> &'static str {
        if self.dflash.is_some() {
            "dflash+weaver+burst"
        } else {
            "burst-lookup"
        }
    }

    pub fn invalidate_live(&mut self) {
        self.live_tokens.clear();
        self.live_logits = None;
        self.live_prompt = None;
        self.active_bank = None;
        self.synced_rows = 0;
    }

    pub fn eval_logits_mm(&mut self, gpu: &Gpu, g: &Gguf, segs: &[InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        self.invalidate_live();
        self.dec.eval_logits_mm(gpu, g, segs)
    }

    pub fn generate_stream_mm(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        segs: &[InputSegment<'_>],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.invalidate_live();
        self.dec
            .generate_stream_mm(gpu, g, segs, max_new, sample, sink)
            .map(|v| v.len())
    }

    fn ssm_byte_len(&self) -> usize {
        self.dec.keep[self.dec.i_ssm].size as usize
    }

    fn conv_byte_len(&self) -> usize {
        self.dec.keep[self.dec.i_conv_state].size as usize
    }

    fn kv_row_bytes(&self) -> usize {
        (self.cfg.head_count_kv as usize) * (self.cfg.head_dim as usize) * 2
    }

    fn history_kv_layout(&self) -> HistoryKvLayout {
        let (draft_planes, draft_row) = self.dflash.as_ref().map_or((0, 0), |df| {
            (df.runner.cfg.n_layer * 2, df.runner.kv_row_bytes())
        });
        HistoryKvLayout {
            trunk_planes: self.dec.kv_idx.len() * 2,
            trunk_row: self.kv_row_bytes(),
            draft_planes,
            draft_row,
        }
    }

    fn history_kv_copies<'a>(
        &'a self,
        bank: &'a GpuHistoryBank,
        rows: std::ops::Range<usize>,
        store: bool,
        items: &mut Vec<Item<'a>>,
    ) {
        let trunk = self.dec.kv_idx.iter().flat_map(|&(k, v)| [&self.dec.keep[k], &self.dec.keep[v]]);
        let draft = self.dflash.iter().flat_map(|df| df.runner.kv_bufs()).flat_map(|(k, v)| [k, v]);
        for (buf, plane) in trunk.chain(draft).zip(self.history_kv_layout().planes()) {
            bank.kv_copies(plane, rows.clone(), buf, store, items);
        }
    }

    /// Ensure an active `GpuHistoryBank` is selected for a fresh cold sequence starting from position 0.
    fn select_or_create_cold_bank(&mut self) -> usize {
        self.synced_rows = 0;
        self.cache.tick += 1;
        let t = self.cache.tick;
        if self.cache.banks.len() < self.cache.max_banks {
            self.cache.banks.push(GpuHistoryBank {
                tokens: Vec::new(),
                cap_rows: 0,
                kv_pages: Vec::new(),
                anchors: Vec::new(),
                kv_bytes: 0,
                last_used_tick: t,
            });
            let bi = self.cache.banks.len() - 1;
            self.active_bank = Some(bi);
            bi
        } else {
            let victim = self
                .cache
                .banks
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.last_used_tick)
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.cache.banks[victim].tokens.clear();
            self.cache.banks[victim].anchors.clear();
            self.cache.banks[victim].last_used_tick = t;
            self.cache.recompute_bytes();
            self.active_bank = Some(victim);
            victim
        }
    }

    /// Delta-sync `tokens[synced..tokens.len()]` KV rows on-GPU (`Item::Copy`) and save/update a GPU recurrent anchor at `tokens.len()`.
    fn sync_bank_anchor(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        last_logits: Option<Vec<f32>>,
    ) -> Result<()> {
        if tokens.is_empty() || self.cfg.hunyuan {
            return Ok(());
        }
        let ctx_cap = self.dec.ctx as usize;
        if tokens.len() > ctx_cap {
            return Ok(());
        }
        let ssm_b = self.ssm_byte_len();
        let conv_b = self.conv_byte_len();
        let per_row_total = self.history_kv_layout().bytes_per_row();

        let rows = tokens.len().div_ceil(BANK_GROW_STRIDE).saturating_mul(BANK_GROW_STRIDE).min(ctx_cap);
        // Replayed rows can differ from the interior of a longer bank. Skip
        // intermediate saves there. Fork the endpoint when it fits without
        // evicting anything, otherwise use the usual branch replacement.
        if self.synced_rows < tokens.len() && self.active_bank.is_some_and(|bi| {
            let bank = &self.cache.banks[bi];
            bank.tokens.len() > tokens.len() && bank.tokens.starts_with(tokens)
        }) {
            if self.live_tokens.is_empty() {
                return Ok(());
            }
            let bytes = rows * per_row_total + ssm_b + conv_b + last_logits.as_ref().map_or(0, |v| v.len() * 4);
            if self.cache.banks.len() < self.cache.max_banks
                && self.cache.total_anchors() < self.cache.max_anchors
                && self.cache.total_bytes.saturating_add(bytes) <= self.cache.max_bytes
            {
                self.active_bank = None;
            }
        }
        let mut bi = match self.active_bank {
            Some(idx) if idx < self.cache.banks.len() => idx,
            _ => self.select_or_create_cold_bank(),
        };
        let cur_cap = self.cache.banks[bi].cap_rows;
        let need_cap = cur_cap.max(rows);
        let grow_bytes = need_cap.saturating_sub(cur_cap) * per_row_total;
        let existing_ai = self.cache.banks[bi]
            .anchors
            .iter()
            .position(|a| a.len == tokens.len() && common_prefix_len(&self.cache.banks[bi].tokens, tokens) >= tokens.len());
        let anchor_bytes = if existing_ai.is_some() {
            0
        } else {
            ssm_b + conv_b + last_logits.as_ref().map_or(0, |v| v.len() * 4)
        };

        if grow_bytes + anchor_bytes > self.cache.max_bytes {
            return Ok(());
        }
        bi = self.cache.make_room(grow_bytes + anchor_bytes, existing_ai.is_none(), bi);
        self.active_bank = Some(bi);

        let common = self.synced_rows.min(common_prefix_len(&self.cache.banks[bi].tokens, tokens));
        self.synced_rows = common;
        if common < self.cache.banks[bi].tokens.len() {
            self.cache.banks[bi].tokens.truncate(common);
            self.cache.banks[bi].anchors.retain(|a| a.len <= common || a.len == tokens.len());
            self.cache.recompute_bytes();
        }

        // Grow the backup without reallocating or copying already saved rows.
        if need_cap > self.cache.banks[bi].cap_rows {
            self.cache.banks[bi].grow_kv(gpu, need_cap, per_row_total)?;
            self.cache.recompute_bytes();
        }

        self.cache.tick += 1;
        let tick = self.cache.tick;

        let ai = if let Some(idx) = self.cache.banks[bi].anchors.iter().position(|a| a.len == tokens.len()) {
            idx
        } else {
            let ssm = gpu.alloc(ssm_b.max(16) as u64)?;
            let conv = gpu.alloc(conv_b.max(16) as u64)?;
            self.cache.banks[bi].anchors.push(GpuRecAnchor {
                len: tokens.len(),
                ssm,
                conv,
                last_logits: None,
                approx_bytes: ssm_b + conv_b,
                last_used_tick: tick,
            });
            self.cache.banks[bi].anchors.len() - 1
        };

        // Single GPU-to-GPU blit submission: delta KV `[common .. tokens.len())` + recurrent `(ssm, conv)`!
        let delta_rows = tokens.len().saturating_sub(common);
        let layout = self.history_kv_layout();
        let delta_pages = if delta_rows == 0 {
            0
        } else {
            tokens.len().div_ceil(BANK_GROW_STRIDE) - common / BANK_GROW_STRIDE
        };
        let mut items = Vec::with_capacity(2 + delta_pages * (layout.trunk_planes + layout.draft_planes));
        {
            let bank = &self.cache.banks[bi];
            let anchor = &bank.anchors[ai];
            items.push(Item::Copy(
                &self.dec.keep[self.dec.i_ssm],
                0,
                &anchor.ssm,
                0,
                ssm_b as u64,
            ));
            items.push(Item::Copy(
                &self.dec.keep[self.dec.i_conv_state],
                0,
                &anchor.conv,
                0,
                conv_b as u64,
            ));
            if delta_rows > 0 {
                self.history_kv_copies(bank, common..tokens.len(), true, &mut items);
            }
        }
        if let Err(err) = gpu.run_items(&items, 1) {
            // Neither a partial anchor nor a partially overwritten KV tail can be restored.
            self.cache.banks[bi].anchors.remove(ai);
            self.cache.recompute_bytes();
            return Err(err);
        }
        self.synced_rows = tokens.len();

        {
            let bank = &mut self.cache.banks[bi];
            bank.last_used_tick = tick;
            if tokens.len() > bank.tokens.len() {
                bank.tokens.extend_from_slice(&tokens[common..]);
            }
            let a = &mut bank.anchors[ai];
            a.last_used_tick = tick;
            if delta_rows != 0 || last_logits.is_some() {
                a.last_logits = last_logits;
            }
            a.approx_bytes = ssm_b + conv_b + a.last_logits.as_ref().map_or(0, |v| v.len() * 4);
        }
        self.cache.recompute_bytes();
        Ok(())
    }

    /// Restore the longest valid cached prefix of `ids` into `self.dec` (and `self.dflash`),
    /// reusing live GPU KV/recurrent buffers in-place whenever possible (`0` bytes copied on exact or append hits!).
    fn restore_best_prefix(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        allow_full_match: bool,
    ) -> Result<usize> {
        let common_live = common_prefix_len(&self.live_tokens, ids);
        let live_exact_usable = !self.live_tokens.is_empty()
            && self.live_tokens.len() == common_live
            && (self.live_tokens.len() < ids.len() || allow_full_match || self.live_logits.is_some());
        let live_cand_len = if live_exact_usable { self.live_tokens.len() } else { 0 };

        let bank_cand = self.cache.find_best(ids, allow_full_match);
        let bank_cand_len = bank_cand.map_or(0, |(_, _, l)| l);

        // 1. Live GPU state itself is at least as long as any cached bank anchor -> ZERO GPU copies!
        if live_cand_len > 0 && live_cand_len >= bank_cand_len {
            if let Some(bi) = self.active_bank {
                self.cache.touch_bank_anchor(bi, None);
            }
            self.last_prefix_report = prefix_cache::build_simple_report(
                ids,
                live_cand_len,
                self.cache.banks.iter().map(|b| b.tokens.as_slice()),
                false,
                false,
                false,
            );
            return Ok(live_cand_len);
        }

        // 2. Restore from best `GpuHistoryBank` anchor `(bi, ai, a_len)`.
        if let Some((bi, ai, a_len)) = bank_cand {
            // Only synchronized rows of the same bank have proven matching KV;
            // equal token IDs alone do not establish equal values after replay.
            let kv_start = if self.active_bank == Some(bi) {
                a_len.min(self.synced_rows).min(common_live)
            } else {
                0
            };
            let ssm_b = self.ssm_byte_len() as u64;
            let conv_b = self.conv_byte_len() as u64;

            let saved_logits = {
                let bank = &self.cache.banks[bi];
                let anchor = &bank.anchors[ai];
                let layout = self.history_kv_layout();
                let pages = if kv_start < a_len {
                    a_len.div_ceil(BANK_GROW_STRIDE) - kv_start / BANK_GROW_STRIDE
                } else {
                    0
                };
                let mut items: Vec<Item> = Vec::with_capacity(
                    2 + pages * (layout.trunk_planes + layout.draft_planes),
                );
                items.push(Item::Copy(
                    &anchor.ssm,
                    0,
                    &self.dec.keep[self.dec.i_ssm],
                    0,
                    ssm_b,
                ));
                items.push(Item::Copy(
                    &anchor.conv,
                    0,
                    &self.dec.keep[self.dec.i_conv_state],
                    0,
                    conv_b,
                ));
                if pages != 0 {
                    self.history_kv_copies(bank, kv_start..a_len, false, &mut items);
                }
                if let Err(err) = gpu.run_items(&items, 1) {
                    self.invalidate_live();
                    return Err(err);
                }
                if a_len == ids.len() { anchor.last_logits.clone() } else { None }
            };

            self.cache.touch_bank_anchor(bi, Some(ai));
            self.active_bank = Some(bi);
            self.live_tokens.clear();
            self.live_tokens.extend_from_slice(&ids[..a_len]);
            self.synced_rows = a_len;
            self.live_logits = saved_logits;
            self.last_prefix_report = prefix_cache::build_simple_report(
                ids,
                a_len,
                self.cache.banks.iter().map(|b| b.tokens.as_slice()),
                false,
                false,
                false,
            );
            return Ok(a_len);
        }

        // An exact logits-free prime must be replayed. Reuse its storage, not its KV.
        let replace = if !allow_full_match {
            self.cache.find_best(ids, true).filter(|&(_, _, n)| n == ids.len()).map(|(bi, _, _)| bi)
        } else {
            None
        };
        self.last_prefix_report = prefix_cache::build_simple_report(
            ids,
            0,
            self.cache.banks.iter().map(|b| b.tokens.as_slice()),
            false,
            false,
            false,
        );
        self.invalidate_live();
        self.dec.reset_state(gpu)?;
        self.active_bank = replace;
        Ok(0)
    }

    /// Prefill `ids[start_pos..]` in `PF_CHUNK`-token hardware-matrix chunks, injecting into `DFlash`
    /// when active and saving periodic `ANCHOR_STRIDE` + pre-`<think>` + final GPU anchors!
    fn prefill_suffix_and_cache(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        ids: &[u32],
        start_pos: usize,
        need_final_logits: bool,
    ) -> Result<Vec<f32>> {
        // Clear live cursor before mutating GPU buffers so an interrupted prefill never leaves stale state.
        self.live_tokens.clear();
        self.live_logits = None;

        // Detect trailing `<think>\n</think>\n\n` boundary so multi-turn chats with `reasoning_effort="none"`
        // save a recurrent anchor right at `<|im_start|>assistant\n` (before `<think>`), ensuring 100% prefix match on Turn 2+!
        let think_split = self.think_tok_id.and_then(|tid| {
            let tail_lo = ids.len().saturating_sub(8);
            ids[tail_lo..]
                .iter()
                .position(|&t| t == tid)
                .map(|rel| tail_lo + rel)
                .filter(|&sp| sp > 0 && sp < ids.len())
        });

        let mut targets = self
            .prompt_hints
            .plan_prefill_anchors(ids.len(), start_pos, 1, ANCHOR_STRIDE, 0);
        if let Some(sp) = self.prompt_hints.pre_gen_end.or(think_split) {
            if sp > start_pos && sp < ids.len() && !targets.iter().any(|&(p, _)| p == sp) {
                targets.push((sp, prefix_cache::AnchorKind::PromptEnd));
                targets.sort_unstable_by_key(|&(p, _)| p);
            }
        }
        let mut next_target_idx = 0usize;

        let mut cur = start_pos;
        while cur < ids.len() {
            cancel::check()?;
            let mut chunk_end = (cur + PF_CHUNK).min(ids.len());
            if let Some(&(tp, _)) = targets.get(next_target_idx) {
                if cur < tp && chunk_end > tp {
                    chunk_end = tp;
                }
            }
            let is_final = chunk_end == ids.len();
            let slice = &ids[cur..chunk_end];
            if is_final && need_final_logits {
                let _ = self.pf.run(&self.dec, gpu, g, slice, cur as u32)?;
            } else {
                let _ = self.pf.run_no_head(&self.dec, gpu, g, slice, cur as u32)?;
            }

            if let Some(df) = &mut self.dflash {
                let sl_copies = df.runner.stage_shortlist_tokens(slice);
                let mut pushes = Vec::with_capacity(32);
                let mut pcmds = Vec::with_capacity(32 + sl_copies.len() * 2);
                df.runner.append_shortlist_copies(&self.dec, &sl_copies, &mut pcmds);
                df.runner.append_inject(&mut pushes, &mut pcmds, cur as u32, slice.len(), !sl_copies.is_empty())?;
                let items: Vec<Item> = pcmds
                    .iter()
                    .map(|c| match *c {
                        PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                        PfCmd::Dispatch(pipe, pi, gx, gy, bar) => Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
                    })
                    .collect();
                let _ = gpu.run_items(&items, 1)?;
            }

            cur = chunk_end;
            let mut hit_target = false;
            while let Some(&(tp, _)) = targets.get(next_target_idx) {
                if cur >= tp {
                    if cur < ids.len() && cur == tp {
                        hit_target = true;
                    }
                    next_target_idx += 1;
                } else {
                    break;
                }
            }
            if cur < ids.len() && (hit_target || cur % ANCHOR_STRIDE == 0 || Some(cur) == think_split) {
                let _ = self.sync_bank_anchor(gpu, &ids[..cur], None);
            }
        }

        let logits = if need_final_logits {
            self.dec.read_role(gpu, "logits")?
        } else {
            Vec::new()
        };
        self.live_tokens = ids.to_vec();
        self.live_logits = if need_final_logits { Some(logits.clone()) } else { None };
        let _ = self.sync_bank_anchor(
            gpu,
            ids,
            if need_final_logits { Some(logits.clone()) } else { None },
        );
        Ok(logits)
    }

    pub fn prime_prefix(&mut self, gpu: &Gpu, g: &Gguf, prefix: &[u32]) -> Result<usize> {
        self.live_prompt = None;
        if prefix.is_empty() {
            return Ok(0);
        }
        ensure!(
            prefix.len() <= self.dec.ctx as usize,
            "prefix length {} exceeds ctx {}",
            prefix.len(),
            self.dec.ctx
        );
        let restored_len = self.restore_best_prefix(gpu, prefix, true)?;
        if restored_len < prefix.len() {
            let _ = self.prefill_suffix_and_cache(gpu, g, prefix, restored_len, false)?;
        }
        Ok(restored_len)
    }

    /// Single-pass hardware-matrix evaluation of `ids` returning `(final_logits, cached_prefix_tokens)`.
    pub fn eval_logits(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.live_prompt = None;
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(
            ids.len() <= self.dec.ctx as usize,
            "prompt length {} exceeds ctx {}",
            ids.len(),
            self.dec.ctx
        );
        // Skip exact logits-free primes before restoring any state. Report the
        // rows actually skipped against the original prompt, including on replay.
        let hit = self.restore_best_prefix(gpu, ids, false)?;
        let logits = if hit == ids.len() {
            self.live_logits.clone().expect("exact score hit requires logits")
        } else {
            self.prefill_suffix_and_cache(gpu, g, ids, hit, true)?
        };
        Ok((logits, hit))
    }

    /// Evaluate all `suffixes` sharing `prefix` in packed read-only segmented `GpuPrefill` sub-batches.
    /// Leaves prefix GDN/conv state and full KV `[0..prefix.len())` intact across sub-batches.
    pub fn eval_logits_batch(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        self.live_prompt = None;
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        ensure!(!suffixes.iter().any(|s| s.is_empty()), "empty suffix in eval_logits_batch");
        let pos0 = prefix.len();
        ensure!(
            pos0 < self.dec.ctx as usize && suffixes.iter().all(|s| pos0 + s.len() <= self.dec.ctx as usize),
            "prompt exceeds ctx {}",
            self.dec.ctx
        );
        if prefix.is_empty() {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_hit = 0usize;
            for suf in suffixes {
                let (logits, h) = self.eval_logits(gpu, g, suf)?;
                total_hit += h;
                out.push(logits);
            }
            return Ok((out, total_hit));
        }

        let eff_cap = self.pf.max_batch.min((self.dec.ctx as usize).saturating_sub(pos0));
        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut cur_sub: Vec<usize> = Vec::new();
        let mut cur_toks = 0usize;
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let mut seq_indices: Vec<usize> = Vec::new();
        for (i, suf) in suffixes.iter().enumerate() {
            if eff_cap == 0 || suf.len() > eff_cap {
                seq_indices.push(i);
                continue;
            }
            if !cur_sub.is_empty() && (cur_toks + suf.len() > eff_cap || cur_sub.len() >= 256) {
                batches.push(std::mem::take(&mut cur_sub));
                cur_toks = 0;
            }
            cur_toks += suf.len();
            cur_sub.push(i);
        }
        if !cur_sub.is_empty() {
            batches.push(cur_sub);
        }

        let multi_batches: Vec<Vec<usize>> = batches
            .into_iter()
            .filter_map(|b| {
                if b.len() == 1 {
                    seq_indices.push(b[0]);
                    None
                } else {
                    Some(b)
                }
            })
            .collect();

        let mut total_cached = 0usize;
        if !multi_batches.is_empty() {
            let hit = self.restore_best_prefix(gpu, prefix, true)?;
            if hit < pos0 {
                let _ = self.prefill_suffix_and_cache(gpu, g, prefix, hit, false)?;
            } else {
                // `run_segmented` overwrites physical KV rows `>= pos0`; keep `live_tokens` exact at `prefix`.
                self.live_tokens.truncate(pos0);
            }

            for batch in multi_batches {
                let seg_slices: Vec<&[u32]> = batch.iter().map(|&qi| suffixes[qi]).collect();
                let res = self.pf.run_segmented(&self.dec, gpu, g, &seg_slices, pos0 as u32);
                match res {
                    Ok((logits_vec, _)) => {
                        for (qi, logits) in batch.into_iter().zip(logits_vec) {
                            results[qi] = Some(logits);
                            total_cached += pos0;
                        }
                    }
                    Err(e) => {
                        self.invalidate_live();
                        return Err(e);
                    }
                }
            }
        }

        for qi in seq_indices {
            let suf = suffixes[qi];
            let mut ids = Vec::with_capacity(prefix.len() + suf.len());
            ids.extend_from_slice(prefix);
            ids.extend_from_slice(suf);
            let (logits, h) = self.eval_logits(gpu, g, &ids)?;
            total_cached += h;
            results[qi] = Some(logits);
        }

        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_cached))
    }

    fn read_m1_logits_slice(&self) -> &[f32] {
        let (i, n) = self.dec.role_idx["logits"];
        let ptr = self.dec.keep[i].ptr as *const f32;
        unsafe { std::slice::from_raw_parts(ptr, n) }
    }

    /// Greedy Hy-MT3 throughput mode. Each prompt reserves a disjoint KV range;
    /// compact only the active row indices, never the cache, as sequences finish.
    pub fn translate_batch(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        requests: &[(&[u32], usize)],
        mut emit: impl FnMut(usize, u32) -> bool,
    ) -> Result<()> {
        ensure!(self.cfg.hunyuan && (1..=self.pf.max_spec).contains(&requests.len()), "invalid translation batch");
        let mut used = 0usize;
        let mut bases = Vec::with_capacity(requests.len());
        for &(prompt, limit) in requests {
            ensure!(
                !prompt.is_empty() && limit > 0 && prompt.iter().all(|&t| t < self.dec.vocab),
                "invalid translation prompt or limit"
            );
            bases.push(used as u32);
            used = used.saturating_add(prompt.len()).saturating_add(limit);
            ensure!(used <= self.dec.ctx as usize, "translation batch exceeds context");
        }
        self.invalidate_live();
        let mut active = Vec::new();
        let mut tokens = Vec::new();
        let mut slots = Vec::new();
        let reference = requests[0].0;
        let mut shared = reference.len() - 1;
        for &(prompt, _) in &requests[1..] {
            shared = shared.min(prompt.len() - 1);
            shared = reference[..shared].iter().zip(prompt).take_while(|(a, b)| a == b).count();
        }
        if shared < 16 || requests.len() < 3 || requests.iter().any(|(p, _)| p.len() - shared > self.pf.max_batch) {
            shared = 0;
        }
        if shared > 0 {
            self.pf.run_translation(&self.dec, gpu, g, &reference[..shared], 0)?;
        }
        let prompts: Vec<_> = requests.iter().map(|&(prompt, _)| &prompt[shared..]).collect();
        let mut start = 0;
        while start < prompts.len() {
            let mut end = start + 1;
            let mut total = prompts[start].len();
            while end < prompts.len() && total + prompts[end].len() <= self.pf.max_batch {
                total += prompts[end].len();
                end += 1;
            }
            let first = if shared == 0 && end == start + 1 {
                vec![self.pf.translation_prompt(&self.dec, gpu, g, prompts[start], bases[start])?]
            } else {
                self.pf.translation_prompts(&self.dec, gpu, g, &prompts[start..end], &bases[start..end], shared as u32)?
            };
            for (i, token) in (start..end).zip(first) {
                if emit(i, token) && requests[i].1 > 1 {
                    active.push(i);
                    tokens.push(token);
                    slots.push([bases[i], requests[i].0.len() as u32]);
                }
            }
            start = end;
        }
        let mut generated = 1;
        while !active.is_empty() {
            let (next, _) = self.pf.run_rows(&self.dec, gpu, g, &tokens, shared as u32, None, true, &slots)?;
            generated += 1;
            let mut keep = 0;
            for (row, token) in next.into_iter().enumerate() {
                let i = active[row];
                if emit(i, token) && generated < requests[i].1 {
                    active[keep] = i;
                    tokens[keep] = token;
                    slots[keep] = [bases[i], slots[row][1] + 1];
                    keep += 1;
                }
            }
            active.truncate(keep);
            tokens.truncate(keep);
            slots.truncate(keep);
        }
        Ok(())
    }

    /// Execute a wide (`17 <= req.len() <= pf.max_batch`) hardware-matrix prefill burst verification pass,
    /// scoring 16-row slices lazily so early rejections skip remaining vocabulary projections, and committing
    /// 100%-accepted bursts in `0.00 ms` with zero rollback!
    #[allow(clippy::too_many_arguments)]
    fn verify_wide_burst_step(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        req: &[u32],
        pos: u32,
        greedy: bool,
        scfg: &SampleCfg,
        rng: &mut Rng,
        max_new: usize,
        emitted: &mut usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, usize, u32, bool)> {
        // Precondition: `req[0]` (`pending`) has ALREADY been emitted via `sink` and counted in `*emitted`.
        let ver_len = req.len();
        let d_main = ver_len - 1;
        let vocab = self.dec.vocab as usize;
        let _ = self.pf.run_wide_burst_trunk(&self.dec, gpu, g, req, pos)?;

        let mut step_tokens = Vec::with_capacity(ver_len);
        step_tokens.push(req[0]);
        let mut stopped = false;
        let mut kept = 0usize;
        let mut next_pending = 0u32;
        let mut got_next = false;
        let mut s_off = 0usize;

        while s_off < ver_len && !got_next {
            let slen = (ver_len - s_off).min(64);
            let (preds, _) = self.pf.score_wide_burst_64(&self.dec, gpu, s_off, slen, greedy)?;
            for local_j in 0..slen {
                let j = s_off + local_j;
                if j == d_main {
                    next_pending = if greedy {
                        preds[local_j]
                    } else {
                        let row_f16 = self.pf.logits_wide64_f16_row(local_j, vocab);
                        sample::sample_f16(row_f16, scfg, rng)
                    };
                    got_next = true;
                    break;
                }
                let dt = req[1 + j];
                if greedy {
                    if dt == preds[local_j] {
                        step_tokens.push(dt);
                        kept += 1;
                        *emitted += 1;
                        if !sink(dt) || *emitted >= max_new {
                            stopped = true;
                            got_next = true;
                            break;
                        }
                    } else {
                        next_pending = preds[local_j];
                        got_next = true;
                        break;
                    }
                } else {
                    let row_f16 = self.pf.logits_wide64_f16_row(local_j, vocab);
                    let (acc_ok, sampled_tok) = sample::accept_or_resample_f16(row_f16, dt, scfg, rng);
                    if acc_ok {
                        step_tokens.push(dt);
                        kept += 1;
                        *emitted += 1;
                        if !sink(dt) || *emitted >= max_new {
                            stopped = true;
                            got_next = true;
                            break;
                        }
                    } else {
                        next_pending = sampled_tok;
                        got_next = true;
                        break;
                    }
                }
            }
            s_off += slen;
        }

        if !stopped {
            *emitted += 1;
            if !sink(next_pending) || *emitted >= max_new {
                stopped = true;
            }
        }

        let produced = step_tokens.len();
        let _ = self.pf.finish_wide_burst(&self.dec, gpu, g, req, produced, pos)?;
        if let Some(df) = &mut self.dflash {
            let sl_copies = df.runner.stage_shortlist_tokens(&step_tokens);
            let mut pushes = Vec::with_capacity(32);
            let mut pcmds = Vec::with_capacity(32 + sl_copies.len() * 2);
            df.runner.append_shortlist_copies(&self.dec, &sl_copies, &mut pcmds);
            df.runner
                .append_inject(&mut pushes, &mut pcmds, pos, produced, !sl_copies.is_empty())?;
            let items: Vec<Item> = pcmds
                .iter()
                .map(|c| match *c {
                    PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                    PfCmd::Dispatch(pipe, pi, gx, gy, bar) => Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
                })
                .collect();
            let _ = gpu.run_items(&items, 1)?;
        }

        Ok((step_tokens, kept, next_pending, stopped))
    }

    /// Generate up to `max_new` tokens with automatic GPU history-bank restore, `DFlash + Weaver` (if loaded),
    /// `ShadowBurstDrafter` (warm forward cursor + 1-token post-edit bridge + wide `M=32..192` burst verification),
    /// Ratio-of-Sums `SpecGovernor`, and exact `T >= 0` speculative rejection sampling.
    /// Returns `(generated_count, cached_prefix_tokens)`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(usize, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        if max_new == 0 {
            return Ok((0, 0));
        }
        let ctx_cap = self.dec.ctx as usize;
        ensure!(ids.len() < ctx_cap, "prompt length {} exceeds context capacity {ctx_cap}", ids.len());

        let (scfg, seed) = match sample {
            Some((c, s)) => (c.clone(), s),
            None => (SampleCfg::greedy(), 1),
        };
        let greedy = scfg.is_greedy_plain();
        let has_pp = scfg.has_presence_penalty();
        // The prompt-lookup drafter of the plain-decode path runs unless the request carries a
        // presence penalty, which it cannot apply exactly, or `LUNATIC_NO_BURST=1` turns it off.
        let no_burst = std::env::var("LUNATIC_NO_BURST").ok().as_deref() == Some("1");
        // `LUNATIC_SPEC_GOVERNOR=1` keeps the time-based governor of the prompt-lookup drafter.
        let use_governor = std::env::var("LUNATIC_SPEC_GOVERNOR").ok().as_deref() == Some("1");
        let mut rng = Rng::new(seed);
        let mut presence = sample::PresencePenalty::new(scfg.presence_penalty, self.dec.vocab as usize);
        self.governor.reset_for_request();

        // 1. Restore longest GPU history-bank / live checkpoint or cold prefill via `GpuPrefill`.
        let (logits0, cached_tokens) = if self.cfg.hunyuan {
            self.live_tokens.clear();
            self.live_logits = None;
            self.active_bank = None;
            self.synced_rows = 0;
            let (prev, logits) = self.live_prompt.take().unwrap_or_default();
            if prev == ids && !logits.is_empty() {
                (logits, ids.len())
            } else {
                let shared = prev.iter().zip(ids).take_while(|(a, b)| a == b).count();
                let start = shared.min(ids.len() - 1);
                self.pf.run_translation(&self.dec, gpu, g, &ids[start..], start as u32)?;
                (self.dec.read_role(gpu, "logits")?, start)
            }
        } else {
            self.eval_logits(gpu, g, ids)?
        };

        let mut pending = sample::sample_penalized(&logits0, &scfg, &mut rng, &presence);
        presence.record(pending);
        if self.cfg.hunyuan {
            self.live_prompt = Some((ids.to_vec(), logits0));
        }
        // Flush first token immediately before drafting/verifying so warm cache hits achieve `< 3 ms` TTFT!
        let keep_first = sink(pending);
        let mut emitted = 1usize;
        if !keep_first || emitted >= max_new || (ids.len() + 1) >= ctx_cap {
            return Ok((emitted, cached_tokens));
        }

        // Clear `live_tokens` while decoding mutates `dec`; restored to exact `committed_tokens` upon exit!
        self.live_tokens.clear();
        self.live_logits = None;

        let mut pos = ids.len() as u32;
        let mut committed_tokens: Vec<u32> = Vec::with_capacity(ids.len() + max_new);
        committed_tokens.extend_from_slice(ids);

        let mut burst = ShadowBurstDrafter::new(ids, prediction_tokens, shadow_views);
        let vocab = self.dec.vocab as usize;
        let wide_disabled = match std::env::var("LUNATIC_WIDE_BURST").ok().as_deref() {
            Some("1" | "true") => false,
            Some("0" | "false") => true,
            _ => !gpu.has_nax(),
        } || matches!(
            std::env::var("LUNATIC_NO_WIDE_BURST").ok().as_deref(),
            Some("1" | "true")
        ) || self.cfg.hunyuan;
        let mut burst_full_streak = 0usize;
        let mut wide_strikes = 0usize;

        if self.dflash.is_some() && !has_pp {
            // ---- Path A: Hybrid `DFlash + Weaver + ShadowBurst (M <= 16 & Wide M = 64/128)` ----
            let blk_sz = self.dflash.as_ref().unwrap().runner.cfg.block_size.clamp(2, 16);
            if let Some(df) = &mut self.dflash {
                let sl_init = df.runner.stage_shortlist_tokens(&[pending]);
                if !sl_init.is_empty() {
                    let mut pcmds = Vec::with_capacity(sl_init.len() * 2);
                    df.runner.append_shortlist_copies(&self.dec, &sl_init, &mut pcmds);
                    let items: Vec<Item> = pcmds
                        .iter()
                        .map(|c| match *c {
                            PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                            PfCmd::Dispatch(_, _, _, _, _) => unreachable!(),
                        })
                        .collect();
                    let _ = gpu.run_items(&items, 1)?;
                }
            }

            let mut prev_acc = blk_sz;
            let mut cur_db: Option<crate::dflash_gpu::DraftBlockOut> = None;

            while emitted < max_new && (pos as usize) + 1 < ctx_cap {
                // Loop invariant: `pending` has ALREADY been emitted to `sink` and counted in `emitted`.
                let rem_new = max_new - emitted;
                let rem_ctx = ctx_cap - (pos as usize);
                if rem_new == 1 {
                    let (preds, _) = self
                        .pf
                        .verify_batch_tree_opts(&self.dec, gpu, g, &[pending], pos, None, greedy)?;
                    let nxt = if greedy {
                        preds[0]
                    } else {
                        sample::sample_f16(self.pf.logits_spec_f16_row(0, vocab), &scfg, &mut rng)
                    };
                    self.pf.restore_accepted_tree(&self.dec, gpu, 1, 1, pos, None)?;
                    if let Some(df) = &self.dflash {
                        let _ = df.runner.inject(gpu, pos, 1)?;
                    }
                    committed_tokens.push(pending);
                    let _ = sink(nxt);
                    emitted += 1;
                    break;
                }

                // Cap draft depth `d <= min(rem_new - 1, rem_ctx - 1)` so `d` accepted + 1 bonus `<= rem_new`.
                let max_d_cap = (rem_new - 1).min(rem_ctx - 1);
                let narrow_max_d = max_d_cap.min(15);
                let can_wide = !wide_disabled
                    && wide_strikes < 3
                    && burst_full_streak >= 2
                    && max_d_cap >= 63;
                let wide_max_d = if can_wide {
                    if burst_full_streak >= 3 && max_d_cap >= 127 && self.pf.max_batch >= 128 {
                        127usize
                    } else {
                        63usize
                    }
                } else {
                    narrow_max_d
                };

                // 1. Check high-confidence `ShadowBurstDrafter` BEFORE running `DFlash` so locked `BurstEdit`
                //    copies pay `0.00 ms` of neural draft overhead and escalate to exact `M = 64 -> 128` tiles!
                let burst_prop = burst.propose(pending, wide_max_d);
                let strong_burst = burst_prop.as_ref().is_some_and(|bp| {
                    bp.locked_cursor
                        || (bp.from_prediction && bp.match_len >= 5)
                        || (bp.from_prompt && bp.match_len >= 6 && bp.tokens.len() >= 4)
                        || (bp.match_len >= 8 && bp.consistency >= 0.75)
                });

                if strong_burst && can_wide {
                    let wide_d = {
                        let bp = burst_prop.as_ref().unwrap();
                        if (bp.locked_cursor || bp.from_prediction) && bp.tokens.len() >= 127 && wide_max_d >= 127 {
                            Some(127usize)
                        } else if (bp.locked_cursor || bp.from_prediction) && bp.tokens.len() >= 63 {
                            Some(63usize)
                        } else {
                            None
                        }
                    };
                    if let Some(d) = wide_d {
                        let bp = burst_prop.unwrap();
                        let _ = cur_db.take();
                        let mut req = Vec::with_capacity(1 + d);
                        req.push(pending);
                        req.extend_from_slice(&bp.tokens[..d]);
                        let (step_tokens, step_acc, next_pending, stopped) = self.verify_wide_burst_step(
                            gpu,
                            g,
                            &req,
                            pos,
                            greedy,
                            &scfg,
                            &mut rng,
                            max_new,
                            &mut emitted,
                            sink,
                        )?;
                        let produced = step_tokens.len();
                        if step_acc == d {
                            burst_full_streak = burst_full_streak.saturating_add(1);
                        } else {
                            burst_full_streak = 0;
                            wide_strikes += 1;
                        }
                        burst.record_outcome(&bp, step_acc, next_pending);
                        burst.push_committed(&step_tokens);
                        committed_tokens.extend_from_slice(&step_tokens);
                        pos += produced as u32;
                        prev_acc = step_acc.min(blk_sz);
                        pending = next_pending;
                        if stopped {
                            break;
                        }
                        continue;
                    }
                }

                let db = if strong_burst {
                    let _ = cur_db.take();
                    None
                } else if let Some(ready) = cur_db.take() {
                    Some(ready)
                } else {
                    let adapt_b = if prev_acc >= 4 { blk_sz } else { 8.min(blk_sz) };
                    let b_cur = adapt_b.min(1 + max_d_cap).max(2);
                    let df = &self.dflash.as_ref().unwrap().runner;
                    Some(df.draft_block(&self.dec, gpu, g, pending, pos, b_cur)?.0)
                };

                let use_burst = strong_burst
                    || burst_prop.as_ref().is_some_and(|bp| {
                        bp.match_len >= 4
                            && db.as_ref().is_some_and(|d| !d.top1.is_empty() && !bp.tokens.is_empty() && d.top1[0] == bp.tokens[0])
                    });

                let (req, d_main, branch, used_prop): (
                    Vec<u32>,
                    usize,
                    Option<(usize, usize)>,
                    Option<BurstProposal>,
                ) = if use_burst {
                    let bp = burst_prop.unwrap();
                    let d = bp.tokens.len().min(narrow_max_d);
                    let mut r = Vec::with_capacity(1 + d);
                    r.push(pending);
                    r.extend_from_slice(&bp.tokens[..d]);
                    (r, d, None, Some(bp))
                } else {
                    let (mut r, mut dm, mut br) = db
                        .as_ref()
                        .unwrap()
                        .plan_weaver_tree(pending, self.p_min, greedy && cfg!(target_os = "macos"));
                    if r.len() > 1 + max_d_cap {
                        r.truncate(1 + max_d_cap);
                        dm = dm.min(r.len() - 1);
                        br = None;
                    }
                    (r, dm, br, None)
                };

                let ver_len = req.len();
                let (preds, _) = self
                    .pf
                    .verify_batch_tree_opts(&self.dec, gpu, g, &req, pos, branch, greedy)?;

                let mut step_tokens: Vec<u32> = Vec::with_capacity(ver_len);
                step_tokens.push(pending);
                let mut stopped = false;
                let mut alt_commit: Option<(usize, usize, usize)> = None;
                let next_pending: u32;
                let step_acc: usize;

                if greedy {
                    let mut k_acc = 0usize;
                    for j in 0..d_main {
                        if req[1 + j] == preds[j] {
                            k_acc += 1;
                        } else {
                            break;
                        }
                    }
                    if let Some((lm, pb)) = branch {
                        if k_acc == pb && preds[pb] == req[lm] {
                            let l_alt = ver_len - lm;
                            let mut k_alt = 1usize;
                            for aj in 0..l_alt.saturating_sub(1) {
                                if req[lm + 1 + aj] == preds[lm + aj] {
                                    k_alt += 1;
                                } else {
                                    break;
                                }
                            }
                            let mut emitted_pb = 0usize;
                            for &dt in &req[1..1 + pb] {
                                step_tokens.push(dt);
                                emitted_pb += 1;
                                emitted += 1;
                                if !sink(dt) || emitted >= max_new {
                                    stopped = true;
                                    break;
                                }
                            }
                            let mut emitted_alt = 0usize;
                            if !stopped {
                                for &dt in &req[lm..lm + k_alt] {
                                    step_tokens.push(dt);
                                    emitted_alt += 1;
                                    emitted += 1;
                                    if !sink(dt) || emitted >= max_new {
                                        stopped = true;
                                        break;
                                    }
                                }
                            }
                            if emitted_alt > 0 {
                                alt_commit = Some((lm, pb, emitted_alt));
                                step_acc = pb + emitted_alt;
                                next_pending = preds[lm + emitted_alt - 1];
                            } else {
                                step_acc = emitted_pb;
                                next_pending = preds[emitted_pb];
                            }
                        } else {
                            let mut kept = 0usize;
                            for &dt in &req[1..1 + k_acc] {
                                step_tokens.push(dt);
                                kept += 1;
                                emitted += 1;
                                if !sink(dt) || emitted >= max_new {
                                    stopped = true;
                                    break;
                                }
                            }
                            step_acc = kept;
                            next_pending = preds[kept];
                        }
                    } else {
                        let mut kept = 0usize;
                        for &dt in &req[1..1 + k_acc] {
                            step_tokens.push(dt);
                            kept += 1;
                            emitted += 1;
                            if !sink(dt) || emitted >= max_new {
                                stopped = true;
                                break;
                            }
                        }
                        step_acc = kept;
                        next_pending = preds[kept];
                    }
                } else {
                    let mut kept = 0usize;
                    let mut bonus_or_rep: Option<u32> = None;
                    for j in 0..d_main {
                        let row_f16 = self.pf.logits_spec_f16_row(j, vocab);
                        let d_tok = req[1 + j];
                        let (acc_ok, sampled_tok) =
                            sample::accept_or_resample_f16(row_f16, d_tok, &scfg, &mut rng);
                        if acc_ok {
                            step_tokens.push(d_tok);
                            kept += 1;
                            emitted += 1;
                            if !sink(d_tok) || emitted >= max_new {
                                stopped = true;
                                bonus_or_rep = Some(0);
                                break;
                            }
                        } else {
                            bonus_or_rep = Some(sampled_tok);
                            break;
                        }
                    }
                    let nxt = match bonus_or_rep {
                        Some(t) => t,
                        None => {
                            let row_f16 = self.pf.logits_spec_f16_row(d_main, vocab);
                            sample::sample_f16(row_f16, &scfg, &mut rng)
                        }
                    };
                    step_acc = kept;
                    next_pending = nxt;
                }

                if !stopped {
                    emitted += 1;
                    if !sink(next_pending) || emitted >= max_new {
                        stopped = true;
                    }
                }

                let produced = step_tokens.len();
                if let Some(ref bp) = used_prop {
                    if step_acc == d_main && d_main >= 6 {
                        burst_full_streak = burst_full_streak.saturating_add(1);
                    } else {
                        burst_full_streak = 0;
                    }
                    burst.record_outcome(bp, step_acc, next_pending);
                } else {
                    burst_full_streak = 0;
                }
                burst.push_committed(&step_tokens);
                committed_tokens.extend_from_slice(&step_tokens);

                let old_pos = pos;
                pos += produced as u32;
                prev_acc = step_acc;
                pending = next_pending;

                let next_rem_new = max_new.saturating_sub(emitted);
                let next_rem_ctx = ctx_cap.saturating_sub(pos as usize);
                if stopped || next_rem_new == 0 || next_rem_ctx <= 1 {
                    self.pf.restore_accepted_tree(&self.dec, gpu, produced, ver_len, old_pos, alt_commit)?;
                    if let Some(df) = &self.dflash {
                        let _ = df.runner.inject(gpu, old_pos, produced)?;
                    }
                    break;
                } else if used_prop.is_some() || next_rem_new == 1 {
                    // `ShadowBurstDrafter` active (or only 1 token left) — commit & inject without wasting 12 ms on `DFlash` draft!
                    let df = &mut self.dflash.as_mut().unwrap().runner;
                    let sl_copies = df.stage_shortlist_tokens(&[pending]);
                    let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(64);
                    let mut pcmds: Vec<PfCmd> = Vec::with_capacity(128);
                    df.append_shortlist_copies(&self.dec, &sl_copies, &mut pcmds);
                    let need_bar = self.pf.append_restore_tree(
                        &self.dec,
                        &mut pushes,
                        &mut pcmds,
                        produced,
                        ver_len,
                        old_pos,
                        alt_commit,
                    );
                    df.append_inject(&mut pushes, &mut pcmds, old_pos, produced, need_bar)?;
                    let items: Vec<Item> = pcmds
                        .iter()
                        .map(|c| match *c {
                            PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                            PfCmd::Dispatch(pipe, pi, gx, gy, bar) => Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar),
                        })
                        .collect();
                    let _ = gpu.run_items(&items, 1)?;
                    cur_db = None;
                } else {
                    // Single fused Metal 4 command buffer: `[ReplaySSM commit || shortlist_sync || dflash.inject] -> dflash.draft_block`!
                    let next_max_d = (next_rem_new - 1).min(next_rem_ctx - 1);
                    let next_adapt = if prev_acc >= 4 { blk_sz } else { 8.min(blk_sz) };
                    let next_b = next_adapt.min(1 + next_max_d).max(2);
                    let df = &mut self.dflash.as_mut().unwrap().runner;
                    let sl_copies = df.stage_shortlist_tokens(&[pending]);
                    df.prepare_draft_input(gpu, g, pending, next_b)?;

                    let mut pushes: Vec<Vec<u8>> = Vec::with_capacity(160);
                    let mut pcmds: Vec<PfCmd> = Vec::with_capacity(224);
                    df.append_shortlist_copies(&self.dec, &sl_copies, &mut pcmds);
                    let need_bar = self.pf.append_restore_tree(
                        &self.dec,
                        &mut pushes,
                        &mut pcmds,
                        produced,
                        ver_len,
                        old_pos,
                        alt_commit,
                    );
                    df.append_inject(&mut pushes, &mut pcmds, old_pos, produced, need_bar)?;
                    df.append_draft(&mut pushes, &mut pcmds, pos, next_b, true)?;

                    let items: Vec<Item> = pcmds
                        .iter()
                        .map(|c| match *c {
                            PfCmd::Copy(src, so, dst, doff, len) => Item::Copy(src, so, dst, doff, len),
                            PfCmd::Dispatch(pipe, pi, gx, gy, bar) => {
                                Item::Dispatch2(pipe, &pushes[pi], gx, gy, bar)
                            }
                        })
                        .collect();
                    let _ = gpu.run_items(&items, 1)?;
                    cur_db = Some(df.read_draft_out(gpu, next_b)?);
                }
            }
        } else {
            // ---- Path B: Zero-VRAM `ShadowBurstDrafter` (M <= 16 & Wide M = 64/128) + `SpecGovernor` + `RecordedCmd` `M=1` ----
            while emitted < max_new && (pos as usize) + 1 < ctx_cap {
                let rem_new = max_new - emitted;
                let rem_ctx = ctx_cap - (pos as usize);
                let max_d_cap = rem_new.saturating_sub(1).min(rem_ctx.saturating_sub(1));
                let narrow_max_d = max_d_cap.min(15);
                let can_wide = !wide_disabled
                    && wide_strikes < 3
                    && burst_full_streak >= 2
                    && max_d_cap >= 63;
                let wide_max_d = if can_wide {
                    if burst_full_streak >= 3 && max_d_cap >= 127 && self.pf.max_batch >= 128 {
                        127usize
                    } else {
                        63usize
                    }
                } else {
                    narrow_max_d
                };

                let prop = if !has_pp && !no_burst && wide_max_d >= 2 {
                    let proposed = burst.propose(pending, wide_max_d);
                    if use_governor {
                        // The governor pauses speculation that loses time and probes again later.
                        proposed.filter(|p| self.governor.allow_spec(p))
                    } else {
                        // Every proposal is admitted, so which way a token takes depends only on
                        // the tokens. The governor decides from measured step times, and a
                        // speculative step takes its token from the half-precision rows of the
                        // verification where a plain step takes it from the full logits, so a
                        // token would otherwise depend on how fast the earlier steps ran, and the
                        // same request would not give the same reply.
                        proposed
                    }
                } else {
                    None
                };

                if let Some(bp) = prop {
                    let t_step = Instant::now();
                    let wide_d = if can_wide && (bp.locked_cursor || bp.from_prediction) && bp.tokens.len() >= 127 && wide_max_d >= 127 {
                        Some(127usize)
                    } else if can_wide && (bp.locked_cursor || bp.from_prediction) && bp.tokens.len() >= 63 {
                        Some(63usize)
                    } else {
                        None
                    };

                    if let Some(d) = wide_d {
                        let mut req = Vec::with_capacity(1 + d);
                        req.push(pending);
                        req.extend_from_slice(&bp.tokens[..d]);
                        let (step_tokens, step_acc, next_pending, stopped) = self.verify_wide_burst_step(
                            gpu,
                            g,
                            &req,
                            pos,
                            greedy,
                            &scfg,
                            &mut rng,
                            max_new,
                            &mut emitted,
                            sink,
                        )?;
                        let produced = step_tokens.len();
                        let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
                        self.governor.record_spec_step(step_ms, produced);
                        if step_acc == d {
                            burst_full_streak = burst_full_streak.saturating_add(1);
                        } else {
                            burst_full_streak = 0;
                            wide_strikes += 1;
                        }
                        burst.record_outcome(&bp, step_acc, next_pending);
                        burst.push_committed(&step_tokens);
                        committed_tokens.extend_from_slice(&step_tokens);
                        pos += produced as u32;
                        pending = next_pending;
                        if stopped {
                            break;
                        }
                        continue;
                    }

                    let d_main = bp.tokens.len().min(narrow_max_d);
                    let mut req = Vec::with_capacity(1 + d_main);
                    req.push(pending);
                    req.extend_from_slice(&bp.tokens[..d_main]);
                    let ver_len = req.len();
                    let (preds, _) = self
                        .pf
                        .verify_batch_tree_opts(&self.dec, gpu, g, &req, pos, None, greedy)?;

                    let mut step_tokens = Vec::with_capacity(ver_len);
                    step_tokens.push(pending);
                    let mut stopped = false;

                    let (step_acc, next_pending) = if greedy {
                        let mut kept = 0usize;
                        for j in 0..d_main {
                            if req[1 + j] == preds[j] {
                                let dt = req[1 + j];
                                step_tokens.push(dt);
                                kept += 1;
                                emitted += 1;
                                if !sink(dt) || emitted >= max_new {
                                    stopped = true;
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                        (kept, preds[kept])
                    } else {
                        let mut kept = 0usize;
                        let mut bonus_or_rep: Option<u32> = None;
                        for j in 0..d_main {
                            let row_f16 = self.pf.logits_spec_f16_row(j, vocab);
                            let d_tok = req[1 + j];
                            let (acc_ok, sampled_tok) =
                                sample::accept_or_resample_f16(row_f16, d_tok, &scfg, &mut rng);
                            if acc_ok {
                                step_tokens.push(d_tok);
                                kept += 1;
                                emitted += 1;
                                if !sink(d_tok) || emitted >= max_new {
                                    stopped = true;
                                    bonus_or_rep = Some(0);
                                    break;
                                }
                            } else {
                                bonus_or_rep = Some(sampled_tok);
                                break;
                            }
                        }
                        let nxt = match bonus_or_rep {
                            Some(t) => t,
                            None => sample::sample_f16(
                                self.pf.logits_spec_f16_row(d_main, vocab),
                                &scfg,
                                &mut rng,
                            ),
                        };
                        (kept, nxt)
                    };

                    if !stopped {
                        emitted += 1;
                        if !sink(next_pending) || emitted >= max_new {
                            stopped = true;
                        }
                    }

                    let produced = step_tokens.len();
                    self.pf.restore_accepted_tree(&self.dec, gpu, produced, ver_len, pos, None)?;
                    let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
                    self.governor.record_spec_step(step_ms, produced);
                    if step_acc == d_main && d_main >= 6 {
                        burst_full_streak = burst_full_streak.saturating_add(1);
                    } else {
                        burst_full_streak = 0;
                    }

                    burst.record_outcome(&bp, step_acc, next_pending);
                    burst.push_committed(&step_tokens);
                    committed_tokens.extend_from_slice(&step_tokens);
                    pos += produced as u32;
                    pending = next_pending;

                    if stopped {
                        break;
                    }
                } else {
                    burst_full_streak = 0;
                    // Ultra-fast 436-dispatch pre-recorded Metal 4 `RecordedCmd` `M=1` step (`99.8%` M4 ceiling!)
                    let cur_tok = pending;
                    let t_m1 = Instant::now();
                    let (am, _) = self.dec.step(gpu, g, cur_tok, pos)?;
                    let m1_ms = t_m1.elapsed().as_secs_f64() * 1e3;
                    self.governor.record_plain_step(m1_ms);

                    pending = if greedy {
                        am
                    } else {
                        sample::sample_penalized(self.read_m1_logits_slice(), &scfg, &mut rng, &presence)
                    };
                    presence.record(pending);
                    burst.push_committed(&[cur_tok]);
                    committed_tokens.push(cur_tok);
                    pos += 1;

                    emitted += 1;
                    if !sink(pending) || emitted >= max_new {
                        break;
                    }
                }
            }
        }

        // Presence penalties take the target-only path. Reusing its generated
        // rows would also restore draft KV that was never written. The prompt
        // checkpoint saved before decoding remains valid for both models.
        if self.dflash.is_some() && has_pp {
            self.invalidate_live();
            return Ok((emitted, cached_tokens));
        }

        // Record exact live GPU state (`committed_tokens` matches live KV + GDN + DFlash state at `pos`!)
        // and delta-sync into the active GPU history bank (`~0.2 ms` GPU blit, zero CPU `read_buf`!).
        if !self.cfg.hunyuan && committed_tokens.len() <= ctx_cap {
            self.live_tokens = committed_tokens.clone();
            self.live_logits = None;
            if committed_tokens.len() > ids.len() {
                let _ = self.sync_bank_anchor(gpu, &committed_tokens, None);
            }
        }

        Ok((emitted, cached_tokens))
    }
}

#[cfg(test)]
mod history_cache_tests {
    use super::{bank_budget_of, history_bank_budget, GpuHistoryBank, GpuHistoryCache};

    #[test]
    fn bank_budget_follows_the_free_working_set() {
        let mib = 1usize << 20;
        // One row of a Qwen3.5-4B conversation bank: 8 attention layers, 4 KV heads of 256, K and V, FP16.
        let kv_row = 8 * 4 * 256 * 2 * 2;
        let old_ceiling = 1024 * mib;
        // A 24 GiB Mac with a 2.5 GiB model leaves about 15.2 GiB free: a third is about 5 GiB.
        let budget = history_bank_budget((15 * 1024 + 200) * mib);
        assert_eq!(budget, (15 * 1024 + 200) * mib / 3);
        // 32K rows fit under the old ceiling; 38K and 131K rows did not, so those conversations
        // were never saved and the next turn re-prefilled them.
        assert!(32 * 1024 * kv_row <= old_ceiling);
        assert!(38 * 1024 * kv_row > old_ceiling);
        assert!(131 * 1024 * kv_row > old_ceiling);
        assert!(38 * 1024 * kv_row <= budget);
        assert!(131 * 1024 * kv_row <= budget);
        // A machine that leaves a lot free is capped.
        assert_eq!(history_bank_budget(300 << 30), 8 << 30);
        // A tight heap never gives more than its one-third share, even below four recurrent states.
        assert_eq!(history_bank_budget(450 * mib), 150 * mib);
        assert_eq!(history_bank_budget(0), 0);
    }

    #[test]
    fn zero_budget_evicts_down_to_the_pinned_bank_and_never_panics() {
        let mut cache = GpuHistoryCache::new(4, 4, 0);
        for id in 1..=3u32 {
            cache.banks.push(GpuHistoryBank {
                tokens: vec![id],
                cap_rows: 1,
                kv_pages: Vec::new(),
                anchors: Vec::new(),
                kv_bytes: 1,
                last_used_tick: u64::from(id),
            });
        }
        cache.recompute_bytes();
        // Growth that no budget can pay for: the other banks go, the pinned one stays.
        assert_eq!(cache.make_room(1, false, 2), 0);
        assert_eq!(cache.banks.len(), 1);
        assert_eq!(cache.banks[0].tokens, [3]);
        assert_eq!(cache.make_room(1, false, 0), 0);
        assert_eq!(cache.banks.len(), 1);
        assert_eq!(cache.make_room(0, true, 0), 0);
        assert_eq!(cache.banks.len(), 1);
        assert_eq!(bank_budget_of(0, Some("0")), 0);
        assert_eq!(bank_budget_of((15 * 1024 + 200) * 1024 * 1024, Some("1024")), 1024 << 20);
        // A value that does not fit, or is not a number, leaves the formula in charge.
        assert_eq!(bank_budget_of(3 << 30, Some("18446744073709551616")), history_bank_budget(3 << 30));
        assert_eq!(bank_budget_of(3 << 30, Some("huge")), history_bank_budget(3 << 30));
        assert_eq!(bank_budget_of(3 << 30, Some("99999999999999999999")), history_bank_budget(3 << 30));
        assert_eq!(bank_budget_of(3 << 30, Some("17592186044416")), history_bank_budget(3 << 30)); // 2^44 MiB overflows
    }

    #[test]
    fn bank_eviction_tracks_the_pinned_conversation() {
        // Token IDs double as LRU ticks. Pin 2. After removing 1 in the
        // second case, a stale index would protect 4 and evict 2 next.
        for (ticks, pin, expected) in [
            (&[1, 2, 3][..], 1, 0),
            (&[1, 3, 2, 4][..], 2, 0),
            (&[3, 2, 1][..], 1, 1),
        ] {
            let mut cache = GpuHistoryCache::new(ticks.len(), 2, ticks.len());
            for &id in ticks {
                cache.banks.push(GpuHistoryBank {
                    tokens: vec![id],
                    cap_rows: 1,
                    kv_pages: Vec::new(),
                    anchors: Vec::new(),
                    kv_bytes: 1,
                    last_used_tick: u64::from(id),
                });
            }
            cache.recompute_bytes();
            let moved = cache.make_room(ticks.len() - 2, false, pin);
            assert_eq!(moved, expected);
            assert_eq!(cache.banks[moved].tokens, [2]);
            assert_eq!(cache.total_bytes, 2);
        }
    }
}
