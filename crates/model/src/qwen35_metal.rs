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
use std::path::Path;
use std::time::Instant;
use vk::{Buf, Gpu, Item};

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

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Plain decode advances only target KV and recurrent state. If a loaded
/// drafter stayed at the prompt, recover from a saved prompt on the next turn.
/// Even a live prompt tag would be wrong after the recurrent state advanced.
fn decode_checkpoint(
    committed: Vec<u32>,
    active_bank: &mut Option<(usize, usize)>,
    draft_loaded: bool,
    draft_injected: bool,
) -> Option<Vec<u32>> {
    if draft_loaded && !draft_injected {
        *active_bank = None;
        return None;
    }
    Some(committed)
}

struct GpuRecAnchor<B = Buf> {
    len: usize,
    ssm: B,
    conv: B,
    last_logits: Option<Vec<f32>>,
    approx_bytes: usize,
    last_used_tick: u64,
}

struct GpuHistoryBank<B = Buf> {
    tokens: Vec<u32>,
    cap_rows: usize,
    kv_bufs: Vec<(B, B)>,
    df_kv_bufs: Vec<(B, B)>,
    anchors: Vec<GpuRecAnchor<B>>,
    kv_bytes: usize,
    last_used_tick: u64,
}

// Every published boundary covers the same committed rows in target KV,
// SSM, convolution and (when loaded) draft KV. Unpublished storage may be
// dropped on allocation failure without invalidating any such boundary.
struct HistorySave<B> {
    bank: usize,
    replacement: Option<usize>,
    kv: Vec<(B, B)>,
    draft_kv: Vec<(B, B)>,
    kv_bytes: usize,
    anchor: GpuRecAnchor<B>,
}

struct GpuHistoryCache<B = Buf> {
    banks: Vec<GpuHistoryBank<B>>,
    max_banks: usize,
    max_anchors: usize,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
}

impl<B> GpuHistoryCache<B> {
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

    fn bank_for_save(&self, active: Option<usize>) -> usize {
        if let Some(bi) = active.filter(|&bi| bi < self.banks.len()) {
            bi
        } else if self.banks.len() < self.max_banks {
            self.banks.len()
        } else {
            self.banks
                .iter()
                .enumerate()
                .min_by_key(|(_, bank)| bank.last_used_tick)
                .map_or(0, |(bi, _)| bi)
        }
    }

    /// Return the destination and the number of rows that can skip the blit.
    fn save_target(&self, active: Option<(usize, usize)>, tokens: &[u32]) -> Option<(usize, usize)> {
        let synced = active.map_or(0, |(_, n)| n.min(tokens.len()));
        // An interior recompute has fresh recurrent state but different KV
        // provenance. Preserve the longer conversation and keep this one live.
        if synced < tokens.len() && self.banks.iter().any(|bank| {
            bank.tokens.len() > tokens.len() && bank.tokens.starts_with(tokens)
        }) {
            return None;
        }
        let target = self.bank_for_save(active.map(|(bi, _)| bi));
        let common = self.banks.get(target).map_or(0, |bank| {
            synced.min(common_prefix_len(&bank.tokens, tokens))
        });
        Some((target, common))
    }

    /// Acquire every fallible buffer before changing a token, anchor or bank.
    /// Count the old cache and the detached allocations together at their peak.
    #[allow(clippy::too_many_arguments)]
    fn reserve_save(
        &mut self,
        pin: usize,
        common: usize,
        len: usize,
        kv: (usize, usize),
        draft_kv: (usize, usize),
        recurrent: (usize, usize),
        logits_bytes: Option<usize>,
        mut alloc: impl FnMut(usize) -> Option<B>,
    ) -> Option<HistorySave<B>> {
        let bank = self.banks.get(pin);
        let kv_bytes = 2 * (kv.0 * kv.1 + draft_kv.0 * draft_kv.1);
        let recurrent_bytes = recurrent.0 + recurrent.1;
        let grow = bank.is_none_or(|b| kv_bytes > b.kv_bytes);
        let replacement = common == len && bank.is_some_and(|b| b.anchors.iter().any(|a| a.len == len));
        let spare = self
            .max_bytes
            .checked_sub(self.total_bytes)?
            .checked_sub(if grow { kv_bytes } else { 0 })?;
        if kv_bytes
            .checked_add(recurrent_bytes)?
            .checked_add(logits_bytes.unwrap_or(0))?
            > self.max_bytes
        {
            return None;
        }

        let mut pairs =
            |(count, size)| -> Option<Vec<(B, B)>> { (0..count).map(|_| Some((alloc(size)?, alloc(size)?))).collect() };
        let (kv, draft_kv) = if grow {
            (pairs(kv)?, pairs(draft_kv)?)
        } else {
            (Vec::new(), Vec::new())
        };
        // At capacity, use the recurrent buffers of an evicted checkpoint.
        // Never inherit its logits, even on a branch with the same length.
        let mut fresh = if !replacement && recurrent_bytes <= spare {
            Some((alloc(recurrent.0)?, alloc(recurrent.1)?))
        } else {
            None
        };
        let (bi, ai) = self.make_room(pin, common, len, kv_bytes, recurrent_bytes, logits_bytes, &mut fresh)?;
        let anchor = if let Some(ai) = ai {
            let old = self.banks[bi].anchors.remove(ai);
            self.recompute_bytes();
            old
        } else {
            let (ssm, conv) = fresh.expect("room reserved for a new checkpoint");
            GpuRecAnchor {
                len,
                ssm,
                conv,
                last_logits: None,
                approx_bytes: recurrent_bytes,
                last_used_tick: 0,
            }
        };
        Some(HistorySave {
            bank: bi,
            replacement: ai,
            kv,
            draft_kv,
            kv_bytes,
            anchor,
        })
    }

    /// Resolve the pinned checkpoint by token boundary after eviction.
    #[allow(clippy::too_many_arguments)]
    fn make_room(
        &mut self,
        mut pin: usize,
        common: usize,
        len: usize,
        kv_bytes: usize,
        recurrent_bytes: usize,
        logits_bytes: Option<usize>,
        fresh: &mut Option<(B, B)>,
    ) -> Option<(usize, Option<usize>)> {
        let bank = self.banks.get(pin);
        // A read-only decision or shorter prompt can add an interior
        // checkpoint without changing a single KV row. Only a divergent
        // write invalidates the old tail.
        let keep = if common == len { bank.map_or(0, |b| b.tokens.len()) } else { common };
        let retained = bank
            .into_iter()
            .flat_map(|b| &b.anchors)
            .filter(|a| a.len <= keep);
        let replacement = retained.clone().find(|a| a.len == len);
        // With no replacement, eviction keeps the most recently used retained anchor.
        // Ties keep the last entry, since eviction removes the first oldest entry.
        let protected = replacement.or_else(|| retained.max_by_key(|a| a.last_used_tick));
        let old_kv_bytes = bank.map_or(0, |b| b.kv_bytes);
        let old_anchor_bytes = replacement.map_or(0, |a| a.approx_bytes);
        let protected_len = protected.map(|a| a.len);
        let additional_anchor_bytes = if replacement.is_none() {
            protected.map_or(0, |a| a.approx_bytes)
        } else {
            0
        };
        let anchor_bytes = recurrent_bytes
            + logits_bytes.unwrap_or_else(|| {
                replacement
                    .and_then(|a| a.last_logits.as_deref())
                    .map_or(0, std::mem::size_of_val)
            });
        // The old and new KV buffers coexist through the growth blit.
        let grow_peak = if kv_bytes > old_kv_bytes { old_kv_bytes } else { 0 };
        let reserved_bytes = kv_bytes + anchor_bytes.max(grow_peak);
        let new_anchor = replacement.is_none();
        let retained_anchors = usize::from(new_anchor && protected.is_some());

        // Even evicting every eligible entry cannot make this save fit. Leave the
        // cache untouched, including anchors beyond `common` and a cold LRU candidate.
        if reserved_bytes + additional_anchor_bytes > self.max_bytes
            || 1 + retained_anchors > self.max_anchors
            || (new_anchor && fresh.is_none() && self.total_anchors() <= retained_anchors)
        {
            return None;
        }

        if pin == self.banks.len() {
            self.banks.push(GpuHistoryBank {
                tokens: Vec::new(),
                cap_rows: 0,
                kv_bufs: Vec::new(),
                df_kv_bufs: Vec::new(),
                anchors: Vec::new(),
                kv_bytes: 0,
                last_used_tick: 0,
            });
        }
        self.banks[pin].tokens.truncate(keep);
        if new_anchor && fresh.is_none()
            && let Some(i) = self.banks[pin].anchors.iter().position(|a| a.len > keep)
        {
            let old = self.banks[pin].anchors.remove(i);
            *fresh = Some((old.ssm, old.conv));
        }
        self.banks[pin].anchors.retain(|a| a.len <= keep);
        self.recompute_bytes();

        let full = |cache: &Self| {
            cache.total_bytes - old_kv_bytes - old_anchor_bytes + reserved_bytes > cache.max_bytes
                || cache.total_anchors() + usize::from(new_anchor) > cache.max_anchors
        };
        while full(self) || (new_anchor && fresh.is_none()) {
            let mut victim = None;
            for (bi, bank) in self.banks.iter().enumerate() {
                if bi != pin && bank.anchors.len() <= 1 {
                    continue;
                }
                for (ai, anchor) in bank.anchors.iter().enumerate() {
                    if bi == pin && Some(anchor.len) == protected_len {
                        continue;
                    }
                    if victim.is_none_or(|(_, _, tick)| anchor.last_used_tick < tick) {
                        victim = Some((bi, ai, anchor.last_used_tick));
                    }
                }
            }
            let evicted = if let Some((bi, ai, _)) = victim {
                Some(self.banks[bi].anchors.remove(ai))
            } else {
                // Preflight proved that the protected part of the pinned bank fits.
                let bi = self
                    .banks
                    .iter()
                    .enumerate()
                    .filter(|(bi, _)| *bi != pin)
                    .min_by_key(|(_, bank)| bank.last_used_tick)
                    .expect("save fits without unpinned banks")
                    .0;
                pin -= usize::from(bi < pin);
                self.banks.remove(bi).anchors.pop()
            };
            if new_anchor && fresh.is_none() {
                *fresh = evicted.map(|a| (a.ssm, a.conv));
            }
            self.recompute_bytes();
        }

        let ai = self.banks[pin].anchors.iter().position(|a| a.len == len);
        Some((pin, ai))
    }

    fn publish_anchor(
        &mut self,
        bi: usize,
        ai: Option<usize>,
        suffix: &[u32],
        mut anchor: GpuRecAnchor<B>,
        recurrent_bytes: usize,
        logits: Option<Vec<f32>>,
    ) {
        self.tick += 1;
        let bank = &mut self.banks[bi];
        bank.last_used_tick = self.tick;
        bank.tokens.extend_from_slice(suffix);
        anchor.last_used_tick = self.tick;
        if logits.is_some() {
            anchor.last_logits = logits;
        }
        anchor.approx_bytes = recurrent_bytes
            + anchor
                .last_logits
                .as_deref()
                .map_or(0, std::mem::size_of_val);
        bank.anchors
            .insert(ai.unwrap_or(bank.anchors.len()), anchor);
        self.recompute_bytes();
        debug_assert!(self.total_bytes <= self.max_bytes);
        debug_assert!(self.total_anchors() <= self.max_anchors);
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
    /// (bank index, rows known identical to live KV). Equal token IDs after
    /// a different prefill split do not establish byte identity.
    active_bank: Option<(usize, usize)>,
    live_tokens: Vec<u32>,
    live_logits: Option<Vec<f32>>,
    // Dense causal attention can reuse any prefix still resident in the live KV buffers.
    live_prompt: Option<(Vec<u32>, Vec<f32>)>,
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
    governor: SpecGovernor,
    think_tok_id: Option<u32>,
    pub p_min: f32,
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
        let ssm_b = dec.keep[dec.i_ssm].size as usize;
        let heap = gpu.device_local_heap_bytes() as usize;
        let model_est = sc.raw_bytes().len();
        let free_est = heap.saturating_sub(model_est);
        // Scale GPU history bank budget automatically across 16 GiB .. 512+ GiB UMA (`>= 3` recurrent anchors guaranteed).
        let min_budget = (ssm_b * 4).max(128 << 20);
        let max_budget = (free_est / 3).clamp(min_budget, 1024 << 20);

        let this = Self {
            cfg,
            dec,
            pf,
            dflash,
            cache: GpuHistoryCache::new(max_banks, max_anchors, max_budget),
            active_bank: None,
            live_tokens: Vec::new(),
            live_logits: None,
            live_prompt: None,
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
        let Some((candidate, common)) = self.cache.save_target(self.active_bank, tokens) else {
            // Keep the destination and previously proven length for the next
            // save. No newly computed row is associated with this bank.
            return Ok(());
        };

        let ssm_b = self.ssm_byte_len();
        let conv_b = self.conv_byte_len();
        let row_b = self.kv_row_bytes();
        let n_attn = self.dec.kv_idx.len();
        let (n_df, df_row_b) = match &self.dflash {
            Some(df) => (df.runner.cfg.n_layer, df.runner.kv_row_bytes()),
            None => (0, 0),
        };
        let cur_cap = self.cache.banks.get(candidate).map_or(0, |b| b.cap_rows);
        let need_cap = if tokens.len() > cur_cap {
            tokens
                .len()
                .max(BANK_GROW_STRIDE)
                .div_ceil(BANK_GROW_STRIDE)
                .saturating_mul(BANK_GROW_STRIDE)
                .min(ctx_cap)
        } else {
            cur_cap
        };
        let Some(HistorySave {
            bank: bi,
            replacement: existing_ai,
            kv: new_kv,
            draft_kv: new_df_kv,
            kv_bytes,
            anchor,
        }) = self.cache.reserve_save(
            candidate,
            common,
            tokens.len(),
            (n_attn, (need_cap * row_b).max(16)),
            (n_df, (need_cap * df_row_b).max(16)),
            (ssm_b.max(16), conv_b.max(16)),
            last_logits.as_deref().map(std::mem::size_of_val),
            |bytes| gpu.alloc(bytes as u64).ok(),
        )
        else {
            return Ok(());
        };
        self.active_bank = Some((bi, common));

        if need_cap > self.cache.banks[bi].cap_rows {
            let keep_rows = common;
            if keep_rows > 0 {
                let cp_b = (keep_rows * row_b) as u64;
                let df_cp_b = (keep_rows * df_row_b) as u64;
                let mut grow_items = Vec::with_capacity((n_attn + n_df) * 2);
                for ((old_k, old_v), (nk, nv)) in self.cache.banks[bi].kv_bufs.iter().zip(&new_kv) {
                    grow_items.push(Item::Copy(old_k, 0, nk, 0, cp_b));
                    grow_items.push(Item::Copy(old_v, 0, nv, 0, cp_b));
                }
                if df_cp_b > 0 {
                    for ((old_k, old_v), (nk, nv)) in self.cache.banks[bi].df_kv_bufs.iter().zip(&new_df_kv) {
                        grow_items.push(Item::Copy(old_k, 0, nk, 0, df_cp_b));
                        grow_items.push(Item::Copy(old_v, 0, nv, 0, df_cp_b));
                    }
                }
                let _ = gpu.run_items(&grow_items, 1)?;
            }
            self.cache.banks[bi].kv_bufs = new_kv;
            self.cache.banks[bi].df_kv_bufs = new_df_kv;
            self.cache.banks[bi].cap_rows = need_cap;
            self.cache.banks[bi].kv_bytes = kv_bytes;
            self.cache.recompute_bytes();
        }

        // Single GPU-to-GPU blit submission: delta KV `[common .. tokens.len())` + recurrent `(ssm, conv)`!
        let delta_rows = tokens.len().saturating_sub(common);
        let mut items: Vec<Item> = Vec::with_capacity(2 + if delta_rows > 0 { (n_attn + n_df) * 2 } else { 0 });
        {
            let bank = &self.cache.banks[bi];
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
                let off = (common * row_b) as u64;
                let len = (delta_rows * row_b) as u64;
                for (&(ik, iv), (bk, bv)) in self.dec.kv_idx.iter().zip(&bank.kv_bufs) {
                    items.push(Item::Copy(&self.dec.keep[ik], off, bk, off, len));
                    items.push(Item::Copy(&self.dec.keep[iv], off, bv, off, len));
                }
                if let Some(df) = &self.dflash {
                    let df_off = (common * df_row_b) as u64;
                    let df_len = (delta_rows * df_row_b) as u64;
                    for ((sk, sv), (bk, bv)) in df.runner.kv_bufs().into_iter().zip(&bank.df_kv_bufs) {
                        items.push(Item::Copy(sk, df_off, bk, df_off, df_len));
                        items.push(Item::Copy(sv, df_off, bv, df_off, df_len));
                    }
                }
            }
        }
        let _ = gpu.run_items(&items, 1)?;

        self.cache.publish_anchor(
            bi,
            existing_ai,
            &tokens[common..],
            anchor,
            ssm_b.max(16) + conv_b.max(16),
            last_logits,
        );
        self.active_bank = Some((bi, tokens.len()));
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
            if let Some((bi, _)) = self.active_bank {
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
            let skip_kv = self.active_bank.is_some_and(|(active, synced)| {
                active == bi && a_len <= synced && a_len <= common_live
            });
            let ssm_b = self.ssm_byte_len() as u64;
            let conv_b = self.conv_byte_len() as u64;
            let row_b = self.kv_row_bytes();
            let df_row_b = self.dflash.as_ref().map_or(0, |d| d.runner.kv_row_bytes());

            // A failed blit may already have overwritten live state.
            self.invalidate_live();
            let saved_logits = {
                let bank = &self.cache.banks[bi];
                let anchor = &bank.anchors[ai];
                let mut items: Vec<Item> = Vec::with_capacity(
                    2 + if skip_kv {
                        0
                    } else {
                        (self.dec.kv_idx.len() + bank.df_kv_bufs.len()) * 2
                    },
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
                if !skip_kv && a_len > 0 {
                    let kv_len = (a_len * row_b) as u64;
                    for (&(ik, iv), (bk, bv)) in self.dec.kv_idx.iter().zip(&bank.kv_bufs) {
                        items.push(Item::Copy(bk, 0, &self.dec.keep[ik], 0, kv_len));
                        items.push(Item::Copy(bv, 0, &self.dec.keep[iv], 0, kv_len));
                    }
                    if let Some(df) = &self.dflash {
                        let df_len = (a_len * df_row_b) as u64;
                        for ((dk, dv), (bk, bv)) in df.runner.kv_bufs().into_iter().zip(&bank.df_kv_bufs) {
                            items.push(Item::Copy(bk, 0, dk, 0, df_len));
                            items.push(Item::Copy(bv, 0, dv, 0, df_len));
                        }
                    }
                }
                let _ = gpu.run_items(&items, 1)?;
                if a_len == ids.len() { anchor.last_logits.clone() } else { None }
            };

            self.cache.touch_bank_anchor(bi, Some(ai));
            self.active_bank = Some((bi, a_len));
            self.live_tokens.extend_from_slice(&ids[..a_len]);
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

        // 3. Cold miss -> reset GPU recurrent state. Select a bank when a save fits.
        self.last_prefix_report = prefix_cache::build_simple_report(
            ids,
            0,
            self.cache.banks.iter().map(|b| b.tokens.as_slice()),
            false,
            false,
            false,
        );
        // Recompute a primed prompt in its own bank. A miss on its final logits
        // must not evict another conversation or create a second copy of this one.
        let replace = (!allow_full_match).then(|| {
            self.cache.banks.iter().position(|bank| bank.tokens == ids)
        }).flatten();
        self.invalidate_live();
        self.dec.reset_state(gpu)?;
        self.active_bank = replace.map(|bi| (bi, 0));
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
                self.sync_bank_anchor(gpu, &ids[..cur], None)?;
            }
        }

        let logits = if need_final_logits {
            self.dec.read_role(gpu, "logits")?
        } else {
            Vec::new()
        };
        self.live_tokens = ids.to_vec();
        self.live_logits = if need_final_logits { Some(logits.clone()) } else { None };
        self.sync_bank_anchor(gpu, ids, self.live_logits.clone())?;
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
        // An exact checkpoint without logits cannot answer a scoring or generation
        // request. Select a usable boundary once, before touching live state, so
        // the report describes the original prompt and the actual prefill offset.
        let hit = self.restore_best_prefix(gpu, ids, false)?;
        let logits = if hit == ids.len() {
            self.live_logits.clone().expect("exact evaluation hits require cached logits")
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
        let mut rng = Rng::new(seed);
        let mut presence = sample::PresencePenalty::new(scfg.presence_penalty, self.dec.vocab as usize);
        self.governor.reset_for_request();

        // 1. Restore longest GPU history-bank / live checkpoint or cold prefill via `GpuPrefill`.
        let (logits0, cached_tokens) = if self.cfg.hunyuan {
            self.live_tokens.clear();
            self.live_logits = None;
            self.active_bank = None;
            let (prev, logits) = self.live_prompt.take().unwrap_or_default();
            if prev == ids {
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

        // Unpublish before decode mutates the live recurrent state.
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

        let use_dflash = self.dflash.is_some() && !has_pp;
        if use_dflash {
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

                let prop = if !has_pp && wide_max_d >= 2 {
                    burst.propose(pending, wide_max_d).filter(|p| self.governor.allow_spec(p))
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

        if !self.cfg.hunyuan
            && committed_tokens.len() <= ctx_cap
            && let Some(tokens) = decode_checkpoint(
                committed_tokens,
                &mut self.active_bank,
                self.dflash.is_some(),
                use_dflash,
            )
        {
            if tokens.len() > ids.len() {
                self.sync_bank_anchor(gpu, &tokens, None)?;
            }
            self.live_tokens = tokens;
        }

        Ok((emitted, cached_tokens))
    }
}

#[cfg(test)]
mod history_cache_tests {
    use super::{common_prefix_len, decode_checkpoint, GpuHistoryBank, GpuHistoryCache, GpuRecAnchor};

    const KV_BYTES: usize = 128;
    const RECURRENT_BYTES: usize = 64;

    fn anchor(len: usize, id: u32, tick: u64, logits: Option<Vec<f32>>) -> GpuRecAnchor<u32> {
        GpuRecAnchor {
            len,
            ssm: id,
            conv: id + 100,
            approx_bytes: RECURRENT_BYTES + logits.as_deref().map_or(0, std::mem::size_of_val),
            last_logits: logits,
            last_used_tick: tick,
        }
    }

    fn bank(tokens: &[u32], tick: u64, anchors: Vec<GpuRecAnchor<u32>>) -> GpuHistoryBank<u32> {
        GpuHistoryBank {
            tokens: tokens.to_vec(),
            cap_rows: 16,
            kv_bufs: vec![(tokens[0], tokens[0] + 100)],
            df_kv_bufs: Vec::new(),
            anchors,
            kv_bytes: KV_BYTES,
            last_used_tick: tick,
        }
    }

    fn cache_with(
        banks: Vec<GpuHistoryBank<u32>>,
        max_anchors: usize,
        max_bytes: usize,
    ) -> GpuHistoryCache<u32> {
        let mut cache = GpuHistoryCache::new(banks.len(), max_anchors, max_bytes);
        cache.tick = 100;
        cache.banks = banks;
        cache.recompute_bytes();
        cache
    }

    #[test]
    fn failed_allocations_leave_the_only_conversation_restorable() {
        // A fills the only bank. B would grow both KV arrays and replace A's
        // recurrent state. Fail each K, V, draft K, draft V, SSM and conv in turn.
        for fail in 0..6 {
            let mut a = bank(&[1, 2], 7, vec![anchor(2, 2, 7, Some(vec![2.0]))]);
            a.df_kv_bufs = vec![(3, 4)];
            let mut cache = cache_with(vec![a], 2, 1024);
            let (pin, common) = cache.save_target(None, &[9; 17]).unwrap();
            let mut attempts = 0;
            let save = cache.reserve_save(pin, common, 17, (1, 64), (1, 64), (48, 16), Some(4), |_| {
                let n = attempts;
                attempts += 1;
                (n != fail).then_some(99)
            });
            assert!(save.is_none());
            assert_eq!(attempts, fail + 1);
            assert_eq!(cache.find_best(&[1, 2], false), Some((0, 0, 2)));
            assert_eq!(cache.find_best(&[9; 18], false), None);
            let a = &cache.banks[0];
            assert_eq!(a.tokens, [1, 2]);
            assert_eq!(a.kv_bufs, [(1, 101)]);
            assert_eq!(a.df_kv_bufs, [(3, 4)]);
            assert_eq!((a.cap_rows, a.last_used_tick), (16, 7));
            assert_eq!((a.anchors[0].ssm, a.anchors[0].conv), (2, 102));
            assert_eq!(cache.total_bytes, KV_BYTES + RECURRENT_BYTES + 4);
        }
    }

    #[test]
    fn growth_counts_resident_banks_and_reuses_evicted_recurrent_storage() {
        let mut cache = cache_with(
            vec![
                bank(&[1], 1, vec![anchor(1, 1, 1, Some(vec![1.0]))]),
                bank(&[2], 2, vec![anchor(1, 2, 2, None)]),
            ],
            2,
            2 * (KV_BYTES + RECURRENT_BYTES) + 4 + 2 * KV_BYTES - 1,
        );
        // Discarding A before the fallible allocation would appear to fit.
        let save = cache.reserve_save(1, 1, 17, (1, KV_BYTES), (0, 0), (48, 16), None, |_| {
            panic!("over budget")
        });
        assert!(save.is_none());
        assert_eq!(cache.find_best(&[1], false), Some((0, 0, 1)));
        assert_eq!(cache.find_best(&[2, 3], false), Some((1, 0, 1)));
        cache.max_bytes += 1;
        let mut allocated = 0;
        let save = cache
            .reserve_save(1, 1, 17, (1, KV_BYTES), (0, 0), (48, 16), None, |size| {
                allocated += size;
                Some(9)
            })
            .unwrap();
        assert_eq!(allocated, 2 * KV_BYTES);
        assert_eq!(save.bank, 0);
        assert_eq!(cache.banks[0].tokens, [2]);
        assert_eq!((save.anchor.ssm, save.anchor.conv), (1, 101));
        assert_eq!(save.anchor.last_logits, None);
        assert_eq!(save.anchor.len, 17);
    }

    #[test]
    fn presence_penalty_with_dflash_recovers_only_the_injected_prompt() {
        let mut prompt = bank(&[1, 2], 1, vec![anchor(2, 2, 1, Some(vec![1.0]))]);
        prompt.df_kv_bufs = vec![(3, 4)];
        let cache = cache_with(vec![prompt], 2, 1024);
        let extension = [1, 2, 3, 4, 5];
        for (loaded, penalty) in [(true, true), (true, false), (false, true), (false, false)] {
            let mut active = Some((0, 2));
            let live = decode_checkpoint(extension[..4].to_vec(), &mut active, loaded, loaded && !penalty);
            if loaded && penalty {
                assert_eq!(live, None);
                assert_eq!(active, None);
                assert_eq!(cache.find_best(&extension, false), Some((0, 0, 2)));
                assert_eq!(cache.find_best(&extension[..2], false), Some((0, 0, 2)));
            } else {
                assert_eq!(live.as_deref(), Some(&extension[..4]));
                assert_eq!(active, Some((0, 2)));
            }
        }
    }

    #[test]
    fn pinned_bank_survives_one_and_multiple_earlier_evictions() {
        for predecessors in [1, 2] {
            let mut banks: Vec<_> = (0..predecessors)
                .map(|i| {
                    bank(
                        &[i as u32],
                        i as u64 + 1,
                        vec![anchor(1, i as u32, 1, None)],
                    )
                })
                .collect();
            banks.push(bank(&[10], 0, vec![anchor(1, 10, 0, None)]));
            banks.push(bank(&[20], 10, vec![anchor(1, 20, 10, None)]));
            let mut cache = cache_with(banks, 4, (2 + predecessors) * (KV_BYTES + RECURRENT_BYTES));
            let kv_bytes = predecessors * (KV_BYTES + RECURRENT_BYTES);
            let (bi, ai) = cache
                .make_room(predecessors, 1, 2, kv_bytes, RECURRENT_BYTES, None, &mut Some((0, 0)))
                .unwrap();
            assert_eq!((bi, ai), (0, None));
            assert_eq!(cache.banks.len(), 2);
            assert_eq!(cache.banks[bi].kv_bufs[0].0, 10);
            cache.banks[bi].kv_bytes = kv_bytes;
            cache.publish_anchor(bi, ai, &[11], anchor(2, 11, 0, None), RECURRENT_BYTES, None);
            assert_eq!(cache.find_best(&[10, 11], true), Some((0, 1, 2)));
            assert_eq!(cache.banks[1].anchors[0].ssm, 20);
            assert_eq!(cache.find_best(&[20, 21], false), Some((1, 0, 1)));
            assert_eq!(cache.total_bytes + KV_BYTES - RECURRENT_BYTES, cache.max_bytes);
        }
    }

    #[test]
    fn replacement_survives_other_anchor_evictions() {
        let mut cache = cache_with(
            vec![
                bank(&[1], 10, vec![anchor(1, 1, 10, None)]),
                bank(
                    &[2, 3, 4],
                    2,
                    vec![
                        anchor(1, 2, 1, None),
                        anchor(2, 3, 0, None),
                        anchor(3, 4, 2, Some(vec![4.0; 8])),
                    ],
                ),
            ],
            4,
            544,
        );
        // Removing the older anchors pays for the logits without changing KV.
        let (bi, ai) = cache
            .make_room(1, 2, 2, KV_BYTES, RECURRENT_BYTES, Some(160), &mut Some((0, 0)))
            .unwrap();
        assert_eq!((bi, ai), (1, Some(0)));
        assert_eq!(cache.banks[bi].tokens, [2, 3, 4]);
        let saved = cache.banks[bi].anchors.remove(ai.unwrap());
        assert_eq!((saved.ssm, saved.conv), (3, 103));
        cache.publish_anchor(bi, ai, &[], saved, RECURRENT_BYTES, Some(vec![3.0; 40]));
        assert_eq!(cache.find_best(&[2, 3, 4], true), Some((1, 0, 2)));
        assert_eq!(cache.total_bytes, 544);

        // Shrinking logits frees bytes even when the cache is at its byte limit.
        let (_, ai) = cache
            .make_room(bi, 2, 2, KV_BYTES, RECURRENT_BYTES, Some(4), &mut Some((0, 0)))
            .unwrap();
        let saved = cache.banks[bi].anchors.remove(ai.unwrap());
        cache.publish_anchor(bi, ai, &[], saved, RECURRENT_BYTES, Some(vec![5.0]));
        assert_eq!(cache.total_bytes, 388);
        let (_, ai) = cache
            .make_room(bi, 2, 2, KV_BYTES, RECURRENT_BYTES, None, &mut Some((0, 0)))
            .unwrap();
        let saved = cache.banks[bi].anchors.remove(ai.unwrap());
        cache.publish_anchor(bi, ai, &[], saved, RECURRENT_BYTES, None);
        assert_eq!(
            cache.banks[bi].anchors[0].last_logits.as_deref(),
            Some(&[5.0][..])
        );
        assert_eq!(cache.total_bytes, 388);
    }

    #[test]
    fn recomputed_rows_are_not_identical_just_because_the_tokens_match() {
        let cache = cache_with(
            vec![bank(&[1, 2, 3, 4], 1, vec![anchor(4, 4, 1, Some(vec![1.0]))])],
            1,
            512,
        );
        // Cold or partial interior recomputes leave the only tail anchor alone.
        assert_eq!(cache.save_target(None, &[1, 2]), None);
        assert_eq!(cache.save_target(Some((0, 1)), &[1, 2]), None);
        // A cold exact replay needs all rows. A branch shares at most the
        // restored boundary, even when the token LCP is longer.
        assert_eq!(cache.save_target(Some((0, 0)), &[1, 2, 3, 4]), Some((0, 0)));
        assert_eq!(cache.save_target(Some((0, 1)), &[1, 2, 3, 5]), Some((0, 1)));
        assert_eq!(cache.find_best(&[1, 2, 3, 4, 5], false), Some((0, 0, 4)));
    }

    #[test]
    fn interior_anchor_preserves_longer_continuation() {
        let mut cache = cache_with(
            vec![bank(&[1, 2, 3], 3, vec![anchor(1, 1, 1, None), anchor(3, 3, 3, Some(vec![1.0]))])],
            3,
            512,
        );
        let (bi, ai) = cache.make_room(0, 2, 2, KV_BYTES, RECURRENT_BYTES, None, &mut Some((0, 0))).unwrap();
        cache.publish_anchor(bi, ai, &[], anchor(2, 2, 0, None), RECURRENT_BYTES, None);
        assert_eq!(cache.find_best(&[1, 2, 3], false), Some((0, 1, 3)));
        assert_eq!(cache.find_best(&[1, 2, 4], false), Some((0, 2, 2)));
        assert_eq!(cache.banks[0].tokens, [1, 2, 3]);
    }

    #[test]
    fn growth_must_fit_while_both_kv_buffers_are_live() {
        let mut cache = cache_with(
            vec![bank(&[1], 1, vec![anchor(1, 1, 1, None)])],
            2,
            2 * KV_BYTES + 2 * RECURRENT_BYTES,
        );
        assert_eq!(cache.make_room(0, 1, 2, 2 * KV_BYTES, RECURRENT_BYTES, None, &mut Some((0, 0))), None);
        assert_eq!(cache.find_best(&[1, 2], false), Some((0, 0, 1)));
        assert_eq!(cache.total_bytes, KV_BYTES + RECURRENT_BYTES);
    }

    #[test]
    fn equal_length_on_a_divergent_branch_is_a_new_anchor() {
        let mut cache = cache_with(
            vec![bank(
                &[1, 2],
                1,
                vec![anchor(1, 1, 1, None), anchor(2, 2, 2, Some(vec![2.0]))],
            )],
            2,
            2 * RECURRENT_BYTES + KV_BYTES + 4,
        );
        let tokens = [1, 3];
        let common = common_prefix_len(&cache.banks[0].tokens, &tokens);
        let (bi, ai) = cache
            .make_room(0, common, tokens.len(), KV_BYTES, RECURRENT_BYTES, None, &mut Some((0, 0)))
            .unwrap();
        assert_eq!((bi, ai), (0, None));
        assert_eq!(cache.banks[0].anchors.len(), 1);
        cache.publish_anchor(
            bi,
            ai,
            &tokens[common..],
            anchor(2, 3, 0, None),
            RECURRENT_BYTES,
            None,
        );
        assert_eq!(cache.find_best(&[1, 2], true), Some((0, 0, 1)));
        assert_eq!(cache.find_best(&tokens, false), Some((0, 0, 1)));
        assert_eq!(cache.banks[0].anchors[1].ssm, 3);
        assert_eq!(cache.total_anchors(), 2);
        assert_eq!(cache.total_bytes, 256);
    }

    #[test]
    fn impossible_saves_leave_every_bank_and_anchor_untouched() {
        let mut cache = cache_with(
            vec![
                bank(&[1], 1, vec![anchor(1, 1, 1, None)]),
                bank(
                    &[2, 3],
                    2,
                    vec![anchor(1, 2, 2, None), anchor(2, 3, 3, Some(vec![3.0]))],
                ),
                bank(&[4], 3, vec![anchor(1, 4, 3, None)]),
            ],
            4,
            700,
        );
        let bytes = cache.total_bytes;
        let cold = cache.bank_for_save(None);
        assert_eq!(cold, 0);
        assert_eq!(
            cache.make_room(cold, 0, 1, 640, RECURRENT_BYTES, None, &mut Some((0, 0))),
            None
        );
        assert_eq!(cache.make_room(1, 1, 2, 600, RECURRENT_BYTES, None, &mut Some((0, 0))), None);
        assert_eq!(
            cache.make_room(1, 2, 2, KV_BYTES, RECURRENT_BYTES, Some(512 + 4), &mut Some((0, 0))),
            None
        );
        assert_eq!(cache.banks.len(), 3);
        assert_eq!(cache.total_bytes, bytes);
        assert_eq!(cache.total_anchors(), 4);
        assert_eq!(cache.find_best(&[1, 8], false), Some((0, 0, 1)));
        assert_eq!(cache.find_best(&[2, 3], false), Some((1, 1, 2)));
        assert_eq!(
            cache.banks[1].anchors[1].last_logits.as_deref(),
            Some(&[3.0][..])
        );
        assert_eq!(cache.find_best(&[4, 8], false), Some((2, 0, 1)));
    }

    #[test]
    fn anchor_limit_can_evict_a_bank_with_only_one_anchor() {
        let mut cache = cache_with(
            vec![
                bank(&[1], 1, vec![anchor(1, 1, 1, None)]),
                bank(&[2], 2, vec![anchor(1, 2, 2, None)]),
            ],
            2,
            1024,
        );
        let (bi, ai) = cache
            .make_room(1, 1, 2, KV_BYTES, RECURRENT_BYTES, None, &mut Some((0, 0)))
            .unwrap();
        assert_eq!((bi, ai), (0, None));
        cache.publish_anchor(bi, ai, &[3], anchor(2, 3, 0, None), RECURRENT_BYTES, None);
        assert_eq!(cache.find_best(&[2, 3], true), Some((0, 1, 2)));
        assert_eq!(cache.find_best(&[1, 3], true), None);
        assert_eq!(cache.total_anchors(), 2);
    }
}

/// Run on Apple Silicon with QWEN35_GGUF and --ignored --exact. Keep the same
/// chunk boundaries on both paths so this isolates recovery from GEMM shape.
#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal and QWEN35_GGUF"]
fn metal_return_turn_matches_cold_state() -> Result<()> {
    let path = std::env::var("QWEN35_GGUF")?;
    let g = Gguf::open(Path::new(&path))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut engine = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, None, false)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let text = tok.tokenize_protocol_segment(include_str!("../../../LICENSE"))?;
    let b = &text[..128];
    let c = &text[256..384];
    let mut extension = b.to_vec();
    extension.extend_from_slice(&text[128..145]);

    // Start cold and advance the live state. Keep every row, not just the argmax.
    let mut expected = Vec::new();
    for end in b.len()..=extension.len() {
        let (row, hit) = engine.eval_logits(&gpu, &g, &extension[..end])?;
        assert_eq!(hit, if end == b.len() { 0 } else { end - 1 });
        assert!(!row.is_empty() && row.iter().all(|x| x.is_finite()));
        expected.push(row);
    }
    let cold_c = engine.eval_logits(&gpu, &g, c)?.0;
    let check = |actual: &[f32], reference: &[f32], index: usize| {
        assert_eq!(actual.len(), reference.len());
        let changed = actual.iter().zip(reference).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(changed, 0, "different logits at continuation step {index}");
    };
    for predecessors in [1, 2] {
        engine.invalidate_live();
        engine.cache = GpuHistoryCache::new(8, 16, 1 << 30);
        for i in 0..predecessors {
            let mut a = b.to_vec();
            a[0] = 100 + i as u32;
            assert_ne!(a[0], b[0]);
            assert_eq!(engine.eval_logits(&gpu, &g, &a)?.1, 0);
        }
        assert_eq!(engine.eval_logits(&gpu, &g, b)?.1, 0);
        assert_eq!(engine.eval_logits(&gpu, &g, c)?.1, 0);
        assert_eq!(engine.cache.banks.len(), predecessors + 2);
        // Interrupt after selecting B and before running its suffix.
        {
            let _cancel = cancel::scope(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)));
            let err = engine.eval_logits(&gpu, &g, &extension[..129]).unwrap_err();
            assert!(err.to_string().contains("cancelled"));
        }
        engine.invalidate_live();
        // Force removal of all predecessors by limiting anchors to B, C and B'.
        let prev_bytes = engine.cache.total_bytes;
        engine.cache.max_anchors = 3;
        let (first, hit) = engine.eval_logits(&gpu, &g, &extension[..129])?;
        assert_eq!(hit, b.len());
        assert_eq!(engine.active_bank, Some((0, 129)));
        assert_eq!(engine.cache.banks[0].tokens, extension[..129]);
        assert_eq!(engine.cache.banks[1].tokens, c);
        assert!(engine.cache.total_bytes <= prev_bytes);
        assert_eq!(engine.cache.total_anchors(), 3);
        check(&first, &expected[1], 1);
        engine.cache.max_anchors = 16;
        engine.invalidate_live();
        check(&engine.eval_logits(&gpu, &g, c)?.0, &cold_c, 0);
        for end in 130..=extension.len() {
            let (row, hit) = engine.eval_logits(&gpu, &g, &extension[..end])?;
            assert_eq!(hit, end - 1);
            assert_eq!(engine.last_prefix_report().restored_tokens, hit);
            assert_eq!(engine.last_prefix_report().prompt_tokens, end);
            check(&row, &expected[end - b.len()], end - b.len());
        }
    }
    engine.invalidate_live();
    engine.cache = GpuHistoryCache::new(1, 2, 1 << 30);
    check(&engine.eval_logits(&gpu, &g, b)?.0, &expected[0], 0);
    assert_eq!(engine.prime_prefix(&gpu, &g, &b[..64])?, 0);
    assert!(engine.active_bank.is_none());
    assert_eq!(engine.cache.banks[0].tokens, b);
    let (row, hit) = engine.eval_logits(&gpu, &g, &extension[..129])?;
    assert_eq!(hit, b.len());
    check(&row, &expected[1], 1);

    // A primed state has no final logits. Evaluation may only credit a
    // checkpoint it can use, even on an exact retry.
    engine.invalidate_live();
    engine.cache = GpuHistoryCache::new(8, 16, 1 << 30);
    assert_eq!(engine.prime_prefix(&gpu, &g, b)?, 0);
    let (row, hit) = engine.eval_logits(&gpu, &g, b)?;
    assert_eq!(hit, 0);
    assert_eq!(engine.last_prefix_report().restored_tokens, hit);
    check(&row, &expected[0], 0);
    assert_eq!(engine.cache.banks.len(), 1);
    assert_eq!(engine.eval_logits(&gpu, &g, b)?.1, b.len());

    // An interior checkpoint during a cold logits replay must not redirect
    // the final save into an unrelated bank.
    engine.invalidate_live();
    engine.cache = GpuHistoryCache::new(2, 4, 1 << 30);
    engine.set_prompt_hints(Default::default());
    engine.eval_logits(&gpu, &g, c)?;
    engine.prime_prefix(&gpu, &g, b)?;
    engine.set_prompt_hints(prefix_cache::PromptHints { pre_gen_end: Some(64), ..Default::default() });
    assert_eq!(engine.eval_logits(&gpu, &g, b)?.1, 0);
    assert_eq!(engine.cache.banks[0].tokens, c);
    assert_eq!(engine.cache.banks[1].tokens, b);
    assert_eq!(engine.active_bank, Some((1, b.len())));
    engine.invalidate_live();
    check(&engine.eval_logits(&gpu, &g, c)?.0, &cold_c, 0);
    Ok(())
}

/// Qwen3.5-0.8B return turn. Isolate restoring a bank from changing the
/// prefill partition at the first turn's pre-scaffold checkpoint.
#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal and the Qwen3.5-0.8B Q4_K_M QWEN35_GGUF"]
fn metal_history_matches_split_prefill() -> Result<()> {
    let path = std::env::var("QWEN35_GGUF")?;
    let g = Gguf::open(Path::new(&path))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, None, false)?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let fact = "The steam train departs each morning at sunrise and passes through the valley. ";
    let first = format!(
        "<|im_start|>user\n{}Summarize the trip in one sentence.<|im_end|>\n<|im_start|>assistant\n",
        fact.repeat(12)
    );
    let turn = "The trip begins in the morning.<|im_end|>\n<|im_start|>user\n\
                List five landmarks that might be seen along the way.<|im_end|>\n<|im_start|>assistant\n";
    let scaffold = "<think>\n\n</think>\n\n";
    let base = tok.encode(&format!("{first}{scaffold}"))?;
    let ids = tok.encode(&format!("{first}{turn}{scaffold}"))?;
    assert_eq!((base.len(), ids.len(), common_prefix_len(&base, &ids)), (201, 229, 197));
    assert_eq!(ids[225..], base[197..]);

    // Only populated rows are defined after a restore. Preserve FP16 state as bytes.
    type State = [Vec<u8>; 4];
    let snapshot = |e: &Qwen35MetalEngine, pos: usize| -> Result<State> {
        let d = &e.dec;
        let span = pos * e.kv_row_bytes();
        let mut s = [
            vec![0; e.ssm_byte_len()], vec![0; e.conv_byte_len()],
            vec![0; span * d.kv_idx.len()], vec![0; span * d.kv_idx.len()],
        ];
        gpu.read_buf(&d.keep[d.i_ssm], &mut s[0])?;
        gpu.read_buf(&d.keep[d.i_conv_state], &mut s[1])?;
        for (layer, &(k, v)) in d.kv_idx.iter().enumerate() {
            let rows = layer * span..(layer + 1) * span;
            gpu.read_buf(&d.keep[k], &mut s[2][rows.clone()])?;
            gpu.read_buf(&d.keep[v], &mut s[3][rows])?;
        }
        Ok(s)
    };
    let changed = |a: &State, b: &State| -> [usize; 4] {
        std::array::from_fn(|i| {
            assert_eq!(a[i].len(), b[i].len());
            a[i].iter().zip(&b[i]).filter(|(x, y)| x != y).count()
        })
    };

    // Probe the same draw on each row, but always feed the reference token
    // to the next M=1 step. No lookup proposal can consume extra RNG draws.
    const STEPS: usize = 17;
    let cfg = SampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let walk = |e: &Qwen35MetalEngine, forced: &[u32]| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        let mut rng = Rng::new(947);
        let mut rows = Vec::new();
        let mut draws = Vec::new();
        for i in 0..=STEPS {
            let logits = e.dec.read_role(&gpu, "logits")?;
            assert_eq!(logits.len(), e.dec.vocab as usize);
            assert!(logits.iter().all(|x| x.is_finite()), "nonfinite logits at {i}");
            let draw = sample::sample(&logits, &cfg, &mut rng);
            rows.push(logits);
            draws.push(draw);
            if i < STEPS {
                let input = forced.get(i).copied().unwrap_or(draw);
                e.dec.step(&gpu, &g, input, (ids.len() + i) as u32)?;
            }
        }
        Ok((rows, draws))
    };

    // Reference uses the same [197, 28, 4] dispatches without any cache code.
    e.dec.reset_state(&gpu)?;
    e.pf.run_no_head(&e.dec, &gpu, &g, &ids[..197], 0)?;
    let prefix = snapshot(&e, 197)?;
    e.pf.run_no_head(&e.dec, &gpu, &g, &ids[197..225], 197)?;
    let intermediate = snapshot(&e, 225)?;
    e.pf.run(&e.dec, &gpu, &g, &ids[225..], 225)?;
    let prompt = snapshot(&e, ids.len())?;
    let (reference, forced) = walk(&e, &[])?;
    let end = snapshot(&e, ids.len() + STEPS)?;

    for mode in ["live", "branch", "bank", "cold-225"] {
        e.invalidate_live();
        e.cache = GpuHistoryCache::new(8, 16, 1 << 30);
        if mode == "cold-225" {
            e.dec.reset_state(&gpu)?;
            e.pf.run_no_head(&e.dec, &gpu, &g, &ids[..225], 0)?;
            eprintln!("cold-225 changed bytes at 225 {:?}", changed(&intermediate, &snapshot(&e, 225)?));
            e.pf.run(&e.dec, &gpu, &g, &ids[225..], 225)?;
        } else {
            if mode == "live" {
                assert_eq!(e.eval_logits(&gpu, &g, &ids[..197])?.1, 0);
            } else {
                assert_eq!(e.eval_logits(&gpu, &g, &base)?.1, 0);
                if mode == "bank" {
                    let other = tok.encode("Different session. Next integer after 122 is")?;
                    assert_eq!(e.eval_logits(&gpu, &g, &other)?.1, 0);
                    assert_eq!(common_prefix_len(&e.live_tokens, &ids), 0);
                } else {
                    // Same-bank branch restores recurrent state but can skip KV.
                    assert_eq!(e.active_bank, Some((0, base.len())));
                    assert_eq!(common_prefix_len(&e.live_tokens, &ids), 197);
                }
            }
            let hit = e.restore_best_prefix(&gpu, &ids, false)?;
            assert_eq!(hit, 197);
            assert_eq!(e.last_prefix_report().restored_tokens, hit);
            assert_eq!(changed(&prefix, &snapshot(&e, hit)?), [0; 4], "{mode} restore");
            e.prefill_suffix_and_cache(&gpu, &g, &ids, hit, true)?;
        }
        let before = changed(&prompt, &snapshot(&e, ids.len())?);
        let (rows, draws) = walk(&e, &forced)?;
        let after = changed(&end, &snapshot(&e, ids.len() + STEPS)?);
        let mut max_abs = 0.0f32;
        let mut counts = Vec::new();
        for (a, b) in reference.iter().zip(&rows) {
            let mut count = 0;
            for (x, y) in a.iter().zip(b) {
                count += usize::from(x.to_bits() != y.to_bits());
                max_abs = max_abs.max((x - y).abs());
            }
            counts.push(count);
        }
        let first = draws.iter().zip(&forced).position(|(a, b)| a != b).map(|i| i + 1);
        eprintln!("{mode} changed bytes [SSM,conv,K,V] prompt={before:?} end={after:?} \
                   logits_changed={counts:?} max_abs={max_abs} first_changed_draw_1based={first:?}");
        // Different prefill chunking is diagnostic. The same schedule is exact.
        if mode != "cold-225" {
            assert_eq!(before, [0; 4]);
            assert_eq!(after, [0; 4]);
            assert_eq!(counts, vec![0; STEPS + 1]);
            assert_eq!(first, None);
            // The pre-think checkpoint has no output head. Force a full
            // restore to compare all its valid rows with the raw trunk.
            e.invalidate_live();
            assert_eq!(e.restore_best_prefix(&gpu, &ids[..225], true)?, 225);
            assert_eq!(changed(&intermediate, &snapshot(&e, 225)?), [0; 4], "{mode} at 225");
        }
    }
    Ok(())
}

/// A presence penalty disables draft injection during decode. Only the saved
/// prompt is reusable when the next request includes the 17 emitted tokens.
#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires Metal, QWEN35_GGUF, QWEN35_DRAFT, LUNATIC_DFLASH_VOCAB=0"]
fn metal_dflash_penalty_switch_restores_only_injected_rows() -> Result<()> {
    let target = std::env::var("QWEN35_GGUF")?;
    let draft = std::env::var("QWEN35_DRAFT")?;
    let g = Gguf::open(Path::new(&target))?;
    let gpu = Gpu::new()?;
    let sc = crate::weight_image::open(&g, &gpu, 16384, 0)?;
    let mut e = Qwen35MetalEngine::open(&g, &sc, &gpu, 2048, Some(Path::new(&draft)), true)?;
    ensure!(e.has_dflash() && e.cache.max_banks >= 2, "need DFlash and multiple banks");
    let df = &e.dflash.as_ref().unwrap().runner;
    ensure!(df.draft_vocab as usize == e.dec.vocab as usize, "set LUNATIC_DFLASH_VOCAB=0");
    let layers = df.cfg.n_layer;
    let row = df.kv_row_bytes();
    ensure!(layers > 0 && row > 0);
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let text = tok.tokenize_protocol_segment(include_str!("../../../LICENSE"))?;
    let a = &text[..128];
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
    assert!(e.live_tokens.is_empty() && e.live_logits.is_none() && e.active_bank.is_none());
    assert_eq!(e.cache.banks.len(), 1);
    assert_eq!(e.cache.banks[0].tokens.as_slice(), a);
    assert!(e.cache.banks[0].anchors.iter().all(|x| x.len <= a.len()));
    assert_eq!(e.reusable_prefix_len(&turn), a.len());

    // B overwrites both the prompt and the future suffix in live draft KV.
    let draft_rows = |e: &Qwen35MetalEngine, n| {
        e.dflash.as_ref().unwrap().runner.snapshot_kv(&gpu, n)
    };
    let saved = draft_rows(&e, a.len())?;
    assert_eq!(saved.len(), layers);
    assert_eq!(e.eval_logits(&gpu, &g, b)?.1, 0);
    let overwritten = draft_rows(&e, turn.len())?;
    assert_eq!(overwritten.len(), layers);
    for ((ak, av), (bk, bv)) in saved.iter().zip(&overwritten) {
        assert_eq!((ak.len(), av.len()), (a.len() * row, a.len() * row));
        assert_eq!((bk.len(), bv.len()), (turn.len() * row, turn.len() * row));
        assert!(ak[..] != bk[..ak.len()] && av[..] != bv[..av.len()]);
    }
    assert_eq!(e.reusable_prefix_len(&turn), a.len());

    // Compare every valid draft and target KV byte, recurrent state, logits
    // and an actual unpenalized DFlash continuation at identical prefill cuts.
    let resume = |e: &mut Qwen35MetalEngine| -> Result<_> {
        let (logits, hit) = e.eval_logits(&gpu, &g, &turn)?;
        assert_eq!(hit, a.len());
        assert_eq!(e.last_prefix_report().restored_tokens, hit);
        assert_eq!(logits.len(), e.dec.vocab as usize);
        assert!(logits.iter().all(|x| x.is_finite()));
        let dk = draft_rows(e, turn.len())?;
        assert_eq!(dk.len(), layers);
        for (((k, v), (ak, av)), (bk, bv)) in dk.iter().zip(&saved).zip(&overwritten) {
            assert_eq!((k.len(), v.len()), (turn.len() * row, turn.len() * row));
            assert!(k[..ak.len()] == ak[..] && v[..av.len()] == av[..]);
            assert!(k[ak.len()..] != bk[ak.len()..] && v[av.len()..] != bv[av.len()..]);
        }
        let mut state = Vec::new();
        let mut read = |index: usize, size: usize| -> Result<()> {
            let start = state.len();
            state.resize(start + size, 0u8);
            gpu.read_buf(&e.dec.keep[index], &mut state[start..])?;
            Ok(())
        };
        read(e.dec.i_ssm, e.ssm_byte_len())?;
        read(e.dec.i_conv_state, e.conv_byte_len())?;
        for &(k, v) in &e.dec.kv_idx {
            read(k, e.kv_row_bytes() * turn.len())?;
            read(v, e.kv_row_bytes() * turn.len())?;
        }
        let mut emitted = Vec::new();
        let r = e.generate_stream(&gpu, &g, &turn, N, None, None, &[], &mut |t| {
            emitted.push(t);
            true
        })?;
        assert_eq!(r, (N, turn.len()));
        assert_eq!(emitted.len(), N);
        assert!(e.live_tokens.len() > turn.len());
        Ok((dk, state, logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(), emitted))
    };
    let restored = resume(&mut e)?;
    assert!(e.active_bank.is_some());
    e.invalidate_live();
    e.cache = GpuHistoryCache::new(1, 2, 0);
    assert_eq!(e.eval_logits(&gpu, &g, b)?.1, 0);
    assert_eq!(e.eval_logits(&gpu, &g, a)?.1, 0);
    let live = resume(&mut e)?;
    assert!(e.cache.banks.is_empty() && e.active_bank.is_none());
    assert!(restored.0 == live.0, "draft KV changed");
    assert!(restored.1 == live.1, "target KV or recurrent state changed");
    assert!(restored.2 == live.2, "target logits changed");
    assert_eq!(restored.3, live.3);
    eprintln!("DFlash penalty emitted={N} switched=160 restored=128/145 replayed=17 layers={layers} draft_kv_bytes={} target_state_bytes={} logits={} continuation={N} bitwise_equal=true", 2 * layers * row * turn.len(), live.1.len(), live.2.len());
    Ok(())
}
