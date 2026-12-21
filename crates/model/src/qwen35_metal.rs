//! Unified Apple Silicon Metal 4 engine for `qwen35` (`Qwen35MetalEngine`), combining:
//! - 436-dispatch fused `RecordedCmd` `M=1` decode (`GpuDecode` + FP16 GDN state, `99.8%` M4 DRAM ceiling),
//! - Hardware `simdgroup_matrix` chunked prefill (`GpuPrefill`, `431 tok/s` `pp512`),
//! - 3-tier `ReplaySSM` zero-snapshot speculative verifier (`[n<=4, n<=8, n<=16]`),
//! - Optional `DFlash + Weaver` 2-branch block-diffusion drafter (`DFlashGpu`),
//! - Zero-VRAM `ShadowBurstDrafter` (warm forward cursor + JSON-escaped/diff shadow views + OpenAI `prediction`)
//!   with HyperQwen `NSTRONG/AGREE` hybrid fusion and Ratio-of-Sums `SpecGovernor`,
//! - Exact Leviathan/Chen speculative rejection sampling (`temperature > 0`) over zero-copy UMA FP16 verify logits,
//! - Multi-entry Hybrid Periodic-Anchor & Turn-Boundary Prefix Cache (`HybridPrefixCache`, `<= 256 MiB` LRU).

use anyhow::{ensure, Result};
use gguf::Gguf;
use sidecar::Sidecar;
use std::path::Path;
use std::time::Instant;
use vk::{Gpu, Item};

use crate::burst_draft::{BurstProposal, ShadowBurstDrafter, SpecGovernor};
use crate::dflash_gpu::DFlashGpu;
use crate::gpu::GpuDecode;
use crate::gpu_prefill::{GpuPrefill, PfCmd};
use crate::sample::{self, Rng, SampleCfg};
use crate::Config;

const ANCHOR_STRIDE: usize = 512;
const PF_CHUNK: usize = 512;
const MAX_CACHE_ENTRIES: usize = 8;
const MAX_CACHE_BYTES: usize = 256 * 1024 * 1024; // 256 MiB cap

struct HybridPrefixEntry {
    tokens: Vec<u32>,
    ssm_bytes: Vec<u8>,
    conv_bytes: Vec<u8>,
    kv_rows: Vec<(Vec<u8>, Vec<u8>)>,
    dflash_kv_rows: Option<Vec<(Vec<u8>, Vec<u8>)>>,
    last_logits: Option<Vec<f32>>,
    kind: prefix_cache::AnchorKind,
    approx_bytes: usize,
    last_used_tick: u64,
}

struct HybridPrefixCache {
    entries: Vec<HybridPrefixEntry>,
    total_bytes: usize,
    tick: u64,
}

impl HybridPrefixCache {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
            tick: 0,
        }
    }

    /// Find the longest cached checkpoint matching a prefix of `ids`.
    /// An exact-length, logits-less entry is a usable state anchor for callers that continue with a
    /// suffix (`prime_prefix`, `eval_logits_batch`); consumers that must sample from the restored
    /// state check `last_logits` and fall back explicitly. `reusable_len` still does not count an
    /// exact logits-less entry as reusable chat prefix.
    fn find_best(&mut self, ids: &[u32], allow_full_match: bool) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None; // (idx, len)
        for (i, e) in self.entries.iter().enumerate() {
            let l = e.tokens.len();
            if l == 0 || l > ids.len() {
                continue;
            }
            if l == ids.len() && !allow_full_match && e.last_logits.is_none() {
                continue;
            }
            if ids[..l] == e.tokens[..] && best.map_or(true, |(_, bl)| l > bl) {
                best = Some((i, l));
            }
        }
        if let Some((idx, _)) = best {
            self.tick += 1;
            self.entries[idx].last_used_tick = self.tick;
            Some(idx)
        } else {
            None
        }
    }

    fn reusable_len(&self, ids: &[u32], allow_full_match: bool) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                let l = e.tokens.len();
                l > 0
                    && l <= ids.len()
                    && (l < ids.len() || (allow_full_match && e.last_logits.is_some()))
                    && ids[..l] == e.tokens[..]
            })
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Attributed report for a restore of `restored` tokens, so a caller whose restore fell back
    /// to a shorter anchor can republish a report that matches the state it actually got.
    fn report_for_restored(&self, ids: &[u32], restored: usize) -> prefix_cache::PrefixReport {
        prefix_cache::build_simple_report(
            ids,
            restored,
            self.entries.iter().map(|e| e.tokens.as_slice()),
            false,
            false,
            false,
        )
    }

    fn insert(&mut self, mut entry: HybridPrefixEntry) {
        if entry.tokens.is_empty() || entry.approx_bytes > MAX_CACHE_BYTES {
            return;
        }
        self.tick += 1;
        entry.last_used_tick = self.tick;

        // Replace existing exact-length + exact-prefix entry if present
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.tokens.len() == entry.tokens.len() && e.tokens == entry.tokens)
        {
            entry.kind = entry.kind.max(self.entries[pos].kind);
            self.total_bytes = self.total_bytes.saturating_sub(self.entries[pos].approx_bytes);
            self.total_bytes += entry.approx_bytes;
            self.entries[pos] = entry;
        } else {
            while !self.entries.is_empty()
                && (self.entries.len() >= MAX_CACHE_ENTRIES
                    || self.total_bytes + entry.approx_bytes > MAX_CACHE_BYTES)
            {
                let victim = self
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        // PinnedBase stays protected from non-PinnedBase saves.
                        if e.kind == prefix_cache::AnchorKind::PinnedBase
                            && entry.kind != prefix_cache::AnchorKind::PinnedBase
                        {
                            return false;
                        }
                        if entry.kind == prefix_cache::AnchorKind::GenEnd
                            && e.kind > prefix_cache::AnchorKind::Periodic
                        {
                            return false;
                        }
                        true
                    })
                    .min_by_key(|(_, e)| {
                        // Evict interior periodic/structural anchors before turn boundaries
                        // (PromptEnd and GenEnd share the boundary tier); PinnedBase is last.
                        let tier = match e.kind {
                            prefix_cache::AnchorKind::Periodic => 0u8,
                            prefix_cache::AnchorKind::Structural => 1u8,
                            prefix_cache::AnchorKind::PromptEnd | prefix_cache::AnchorKind::GenEnd => 2u8,
                            prefix_cache::AnchorKind::PinnedBase => 3u8,
                        };
                        (tier, e.last_used_tick)
                    })
                    .map(|(i, _)| i);
                let Some(victim) = victim else {
                    return;
                };
                let removed = self.entries.swap_remove(victim);
                self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
            }
            self.total_bytes += entry.approx_bytes;
            self.entries.push(entry);
        }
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
    cache: HybridPrefixCache,
    // Dense causal attention can reuse any prefix still resident in the live KV buffers.
    // Unlike GDN, it does not need a snapshot at the exact point of divergence.
    live_prompt: Option<(Vec<u32>, Vec<f32>)>,
    governor: SpecGovernor,
    think_tok_id: Option<u32>,
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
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
                let qsc_dft = dp.with_extension("qsc");
                let req_align: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };
                let need_build = match Sidecar::open(&qsc_dft) {
                    Ok(s) => s.needs_rebuild(&g_dft) || s.header().align < req_align,
                    Err(_) => true,
                };
                if need_build {
                    eprintln!("building DFlash sidecar {} (align={req_align})...", qsc_dft.display());
                    sidecar::build(&g_dft, &qsc_dft, req_align)?;
                }
                let sc_dft = Sidecar::open(&qsc_dft)?;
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

        Ok(Self {
            cfg,
            dec,
            pf,
            dflash,
            cache: HybridPrefixCache::new(),
            live_prompt: None,
            governor: SpecGovernor::new(),
            think_tok_id,
            prompt_hints: prefix_cache::PromptHints::default(),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            p_min: 0.26,
        })
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        self.cache.reusable_len(ids, true)
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn mode_summary(&self) -> &'static str {
        if self.dflash.is_some() {
            "dflash+weaver+burst"
        } else {
            "burst-lookup"
        }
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

    fn snapshot_state(
        &self,
        gpu: &Gpu,
        tokens: &[u32],
        last_logits: Option<Vec<f32>>,
        kind: prefix_cache::AnchorKind,
    ) -> Result<HybridPrefixEntry> {
        let mut ssm_bytes = vec![0u8; self.ssm_byte_len()];
        let mut conv_bytes = vec![0u8; self.conv_byte_len()];
        gpu.read_buf(&self.dec.keep[self.dec.i_ssm], &mut ssm_bytes)?;
        gpu.read_buf(&self.dec.keep[self.dec.i_conv_state], &mut conv_bytes)?;

        let row_b = self.kv_row_bytes();
        let n_kv_bytes = tokens.len() * row_b;
        let mut kv_rows = Vec::with_capacity(self.dec.kv_idx.len());
        let mut kv_sum = 0usize;
        for &(ik, iv) in &self.dec.kv_idx {
            let mut kb = vec![0u8; n_kv_bytes];
            let mut vb = vec![0u8; n_kv_bytes];
            if n_kv_bytes > 0 {
                gpu.read_buf(&self.dec.keep[ik], &mut kb)?;
                gpu.read_buf(&self.dec.keep[iv], &mut vb)?;
            }
            kv_sum += kb.len() + vb.len();
            kv_rows.push((kb, vb));
        }

        let mut df_sum = 0usize;
        let dflash_kv_rows = if let Some(df) = &self.dflash {
            let rows = df.runner.snapshot_kv(gpu, tokens.len())?;
            for (kb, vb) in &rows {
                df_sum += kb.len() + vb.len();
            }
            Some(rows)
        } else {
            None
        };

        let logits_bytes = last_logits.as_ref().map_or(0, |l| l.len() * 4);
        let approx_bytes = tokens.len() * 4 + ssm_bytes.len() + conv_bytes.len() + kv_sum + df_sum + logits_bytes;
        Ok(HybridPrefixEntry {
            tokens: tokens.to_vec(),
            ssm_bytes,
            conv_bytes,
            kv_rows,
            dflash_kv_rows,
            last_logits,
            kind,
            approx_bytes,
            last_used_tick: 0,
        })
    }

    fn restore_entry_by_idx(&mut self, gpu: &Gpu, idx: usize) -> Result<(usize, Option<Vec<f32>>)> {
        let e = &self.cache.entries[idx];
        gpu.write_buf(&self.dec.keep[self.dec.i_ssm], &e.ssm_bytes)?;
        gpu.write_buf(&self.dec.keep[self.dec.i_conv_state], &e.conv_bytes)?;
        for (&(ik, iv), (kb, vb)) in self.dec.kv_idx.iter().zip(&e.kv_rows) {
            if !kb.is_empty() {
                gpu.write_buf(&self.dec.keep[ik], kb)?;
                gpu.write_buf(&self.dec.keep[iv], vb)?;
            }
        }
        if let (Some(df), Some(df_rows)) = (&self.dflash, &e.dflash_kv_rows) {
            df.runner.restore_kv(gpu, df_rows)?;
        }
        Ok((e.tokens.len(), e.last_logits.clone()))
    }

    /// Prefill `ids[start_pos..]` in `PF_CHUNK`-token hardware-matrix chunks, injecting into `DFlash`
    /// when active and saving periodic `ANCHOR_STRIDE` checkpoints + a final boundary checkpoint!
    fn prefill_suffix_and_cache(
        &mut self,
        gpu: &Gpu,
        g: &Gguf,
        ids: &[u32],
        start_pos: usize,
        save_final_logits: bool,
    ) -> Result<Vec<f32>> {
        // A zero-length suffix means no forward pass runs over `ids`, so the logits role buffer
        // still holds an earlier request's residual; never snapshot that as `PromptEnd`.
        ensure!(
            start_pos < ids.len(),
            "prefill_suffix_and_cache requires a non-empty suffix (start_pos {start_pos} >= len {})",
            ids.len()
        );
        // Detect trailing `<think>\n</think>\n\n` boundary so multi-turn chats with `reasoning_effort="none"`
        // save a prefix checkpoint right at `<|im_start|>assistant\n` (before `<think>`), ensuring 100% prefix match on Turn 2+!
        let think_split = self.think_tok_id.and_then(|tid| {
            let tail_lo = ids.len().saturating_sub(8);
            ids[tail_lo..]
                .iter()
                .position(|&t| t == tid)
                .map(|rel| tail_lo + rel)
                .filter(|&sp| sp > 0 && sp < ids.len())
        });

        let targets = plan_metal_prefill_targets(&self.prompt_hints, ids.len(), start_pos, think_split);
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
            let slice = &ids[cur..chunk_end];
            let _ = self.pf.run(&self.dec, gpu, g, slice, cur as u32)?;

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
            let mut saved_here = false;
            while let Some(&(tp, kind)) = targets.get(next_target_idx) {
                if cur >= tp {
                    if cur < ids.len() && cur == tp {
                        if let Ok(snap) = self.snapshot_state(gpu, &ids[..cur], None, kind) {
                            self.cache.insert(snap);
                            saved_here = true;
                        }
                    }
                    next_target_idx += 1;
                } else {
                    break;
                }
            }
            if !saved_here && cur < ids.len() && cur % ANCHOR_STRIDE == 0 {
                if let Ok(snap) = self.snapshot_state(
                    gpu,
                    &ids[..cur],
                    None,
                    prefix_cache::AnchorKind::Periodic,
                ) {
                    self.cache.insert(snap);
                }
            }
        }

        let logits = if save_final_logits {
            self.dec.read_role(gpu, "logits")?
        } else {
            Vec::new()
        };
        if let Ok(snap) = self.snapshot_state(
            gpu,
            ids,
            if save_final_logits { Some(logits.clone()) } else { None },
            prefix_cache::AnchorKind::PromptEnd,
        ) {
            self.cache.insert(snap);
        }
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
        if let Some(idx) = self.cache.find_best(prefix, true) {
            let (restored_len, _) = self.restore_entry_by_idx(gpu, idx)?;
            if restored_len < prefix.len() {
                // Only a strict-prefix anchor reaches here: an exact-length anchor restores and
                // stops, so `prefill_suffix_and_cache` never runs over an empty suffix (which
                // would republish an earlier request's logits residual as this entry's
                // `PromptEnd` logits).
                let _ = self.prefill_suffix_and_cache(gpu, g, prefix, restored_len, false)?;
            }
            return Ok(restored_len);
        }
        self.dec.reset_state(gpu)?;
        let _ = self.prefill_suffix_and_cache(gpu, g, prefix, 0, false)?;
        Ok(0)
    }

    /// Single-pass hardware-matrix evaluation of `ids` returning `(final_logits, cached_prefix_tokens)`.
    /// Accelerates `/v1/systemone` and `/v1/decisions` by 5-15x via `GpuPrefill` + `HybridPrefixCache`!
    pub fn eval_logits(&mut self, gpu: &Gpu, g: &Gguf, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.live_prompt = None;
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(
            ids.len() <= self.dec.ctx as usize,
            "prompt length {} exceeds ctx {}",
            ids.len(),
            self.dec.ctx
        );
        if let Some(idx) = self.cache.find_best(ids, true) {
            let (restored_len, saved_logits) = self.restore_entry_by_idx(gpu, idx)?;
            if restored_len == ids.len() {
                if let Some(l) = saved_logits {
                    return Ok((l, restored_len));
                }
                if ids.len() > 1 {
                    if let Some(idx2) = self.cache.find_best(&ids[..ids.len() - 1], true) {
                        let (r2, _) = self.restore_entry_by_idx(gpu, idx2)?;
                        let logits = self.prefill_suffix_and_cache(gpu, g, ids, r2, true)?;
                        return Ok((logits, r2));
                    }
                }
            } else {
                let logits = self.prefill_suffix_and_cache(gpu, g, ids, restored_len, true)?;
                return Ok((logits, restored_len));
            }
        }
        self.dec.reset_state(gpu)?;
        let logits = self.prefill_suffix_and_cache(gpu, g, ids, 0, true)?;
        Ok((logits, 0))
    }

    /// Evaluate all `suffixes` sharing `prefix` in packed read-only segmented `GpuPrefill` sub-batches.
    /// Leaves prefix GDN/conv state and full KV `[0..prefix.len())` intact across sub-batches.
    pub fn eval_logits_batch(&mut self, gpu: &Gpu, g: &Gguf, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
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
            let hit = if let Some(idx) = self.cache.find_best(prefix, true) {
                self.restore_entry_by_idx(gpu, idx)?.0
            } else {
                self.dec.reset_state(gpu)?;
                0
            };
            if hit < pos0 {
                let _ = self.prefill_suffix_and_cache(gpu, g, prefix, hit, false)?;
            }

            for batch in multi_batches {
                let seg_slices: Vec<&[u32]> = batch.iter().map(|&qi| suffixes[qi]).collect();
                let (logits_vec, _) = self.pf.run_segmented(&self.dec, gpu, g, &seg_slices, pos0 as u32)?;
                for (qi, logits) in batch.into_iter().zip(logits_vec) {
                    results[qi] = Some(logits);
                    total_cached += pos0;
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
        &mut self, gpu: &Gpu, g: &Gguf, requests: &[(&[u32], usize)],
        mut emit: impl FnMut(usize, u32) -> bool,
    ) -> Result<()> {
        ensure!(self.cfg.hunyuan && (1..=self.pf.max_spec).contains(&requests.len()), "invalid translation batch");
        let mut used = 0usize;
        let mut bases = Vec::with_capacity(requests.len());
        for &(prompt, limit) in requests {
            ensure!(!prompt.is_empty() && limit > 0 && prompt.iter().all(|&t| t < self.dec.vocab), "invalid translation prompt or limit");
            bases.push(used as u32);
            used = used.saturating_add(prompt.len()).saturating_add(limit);
            ensure!(used <= self.dec.ctx as usize, "translation batch exceeds context");
        }
        self.live_prompt = None;
        let mut active = Vec::new();
        let mut tokens = Vec::new();
        let mut slots = Vec::new();
        // Repeated instructions/glossaries need only one prefill. Keep at least
        // one suffix token per row to produce the first logits independently.
        let reference = requests[0].0;
        let mut shared = reference.len() - 1;
        for &(prompt, _) in &requests[1..] {
            shared = shared.min(prompt.len() - 1);
            shared = reference[..shared].iter().zip(prompt).take_while(|(a, b)| a == b).count();
        }
        // Tiny prefixes do not amortize the extra dispatch. Chunked long prompts
        // need a private contiguous history and use the ordinary prefill path.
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
                // Also covers prompts longer than the prefill buffer (chunked).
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

    /// Generate up to `max_new` tokens with automatic prefix-cache restore, `DFlash + Weaver` (if loaded),
    /// `ShadowBurstDrafter` (warm forward cursor + shadow views + optional `prediction_tokens`),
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
        let greedy = scfg.temp <= 0.0;
        let mut rng = Rng::new(seed);
        self.governor.reset_for_request();

        // 1. Restore longest prefix checkpoint or cold prefill via `GpuPrefill`
        let (logits0, cached_tokens) = if self.cfg.hunyuan {
            // Decode only appends KV past the prompt. Invalidate before overwriting
            // any rows so a failed prefill cannot leave a stale cache hit.
            let (prev, logits) = self.live_prompt.take().unwrap_or_default();
            if prev == ids {
                (logits, ids.len())
            } else {
                let shared = prev.iter().zip(ids).take_while(|(a, b)| a == b).count();
                let start = shared.min(ids.len() - 1);
                self.pf.run_translation(&self.dec, gpu, g, &ids[start..], start as u32)?;
                (self.dec.read_role(gpu, "logits")?, start)
            }
        } else if let Some(idx) = self.cache.find_best(ids, true) {
            let (restored_len, saved_logits) = self.restore_entry_by_idx(gpu, idx)?;
            if restored_len == ids.len() {
                if let Some(l) = saved_logits {
                    (l, restored_len)
                } else {
                    // Exact match without saved logits: re-prefill final token from previous state is unavailable,
                    // so check for a strict prefix `< ids.len()` instead.
                    if let Some(idx2) = self.cache.find_best(&ids[..ids.len() - 1], true) {
                        let (r2, _) = self.restore_entry_by_idx(gpu, idx2)?;
                        let l = self.prefill_suffix_and_cache(gpu, g, ids, r2, true)?;
                        (l, r2)
                    } else {
                        self.dec.reset_state(gpu)?;
                        let l = self.prefill_suffix_and_cache(gpu, g, ids, 0, true)?;
                        (l, 0)
                    }
                }
            } else {
                let l = self.prefill_suffix_and_cache(gpu, g, ids, restored_len, true)?;
                (l, restored_len)
            }
        } else {
            self.dec.reset_state(gpu)?;
            let l = self.prefill_suffix_and_cache(gpu, g, ids, 0, true)?;
            (l, 0)
        };
        // Publish the report only once the restore has settled: the `[prefix]` log line and the
        // `x-lunatic-prefix-*` headers must carry the length this request actually restored.
        self.last_prefix_report = self.cache.report_for_restored(ids, cached_tokens);

        let mut pending = sample::sample(&logits0, &scfg, &mut rng);
        if self.cfg.hunyuan {
            self.live_prompt = Some((ids.to_vec(), logits0));
        }
        let mut pos = ids.len() as u32;
        let mut emitted = 0usize;
        let mut committed_tokens: Vec<u32> = Vec::with_capacity(ids.len() + max_new);
        committed_tokens.extend_from_slice(ids);

        let mut burst = ShadowBurstDrafter::new(ids, prediction_tokens, shadow_views);
        let vocab = self.dec.vocab as usize;

        if self.dflash.is_some() {
            // ---- Path A: Hybrid `DFlash + Weaver + ShadowBurst` (`T == 0` greedy & `T > 0` exact rejection sampling) ----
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

            while emitted < max_new && (pos as usize) < ctx_cap {
                let rem_new = max_new - emitted;
                let rem_ctx = ctx_cap - (pos as usize);
                let budget = rem_new.min(rem_ctx);
                if budget <= 1 {
                    let _ = sink(pending);
                    emitted += 1;
                    break;
                }

                let db = if let Some(ready) = cur_db.take() {
                    ready
                } else {
                    let adapt_b = if prev_acc >= 4 { blk_sz } else { 8.min(blk_sz) };
                    let b_cur = adapt_b.min(budget).max(2);
                    let df = &self.dflash.as_ref().unwrap().runner;
                    df.draft_block(&self.dec, gpu, g, pending, pos, b_cur)?.0
                };

                // HyperQwen `NSTRONG / AGREE` fusion between `ShadowBurstDrafter` and `DFlash`:
                let max_d = (budget - 1).min(15);
                let burst_prop = burst.propose(pending, max_d);
                let use_burst = burst_prop.as_ref().is_some_and(|bp| {
                    bp.locked_cursor
                        || (bp.from_prediction && bp.match_len >= 5)
                        || (bp.match_len >= 8 && bp.consistency >= 0.75)
                        || (bp.match_len >= 4
                            && !db.top1.is_empty()
                            && !bp.tokens.is_empty()
                            && db.top1[0] == bp.tokens[0])
                });

                // Never attach a Weaver side-branch on a deterministic lookup step or at `T > 0`
                let (req, d_main, branch, used_prop): (
                    Vec<u32>,
                    usize,
                    Option<(usize, usize)>,
                    Option<BurstProposal>,
                ) = if use_burst {
                    let bp = burst_prop.unwrap();
                    let d = bp.tokens.len().min(max_d);
                    let mut r = Vec::with_capacity(1 + d);
                    r.push(pending);
                    r.extend_from_slice(&bp.tokens[..d]);
                    (r, d, None, Some(bp))
                } else {
                    let (mut r, mut dm, mut br) =
                        db.plan_weaver_tree(pending, self.p_min, greedy && cfg!(target_os = "macos"));
                    if r.len() > budget {
                        r.truncate(budget);
                        dm = dm.min(r.len() - 1);
                        br = None;
                    }
                    (r, dm, br, None)
                };

                let ver_len = req.len();
                let (preds, _) = self
                    .pf
                    .verify_batch_tree_opts(&self.dec, gpu, g, &req, pos, branch, greedy)?;

                // Evaluate acceptance + stopping (`sink(tok) == false` halts cleanly at exact boundary!)
                let mut step_tokens: Vec<u32> = Vec::with_capacity(ver_len);
                step_tokens.push(pending);
                let mut stopped = !sink(pending);
                emitted += 1;

                let mut alt_commit: Option<(usize, usize, usize)> = None;
                let next_pending: u32;
                let step_acc: usize;

                if stopped || emitted >= max_new {
                    // Halted on `pending`: commit just `1` token (`pending`) into state so prefix cache stays exact!
                    let produced = 1usize;
                    self.pf.restore_accepted_tree(&self.dec, gpu, produced, ver_len, pos, None)?;
                    if let Some(df) = &self.dflash {
                        let _ = df.runner.inject(gpu, pos, produced)?;
                    }
                    committed_tokens.push(pending);
                    break;
                } else if greedy {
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
                    // Exact Leviathan/Chen rejection sampling at `T > 0` over zero-copy UMA FP16 verify logits!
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

                let produced = step_tokens.len();
                if let Some(ref bp) = used_prop {
                    burst.record_outcome(bp, step_acc, next_pending);
                }
                burst.push_committed(&step_tokens);
                committed_tokens.extend_from_slice(&step_tokens);

                let old_pos = pos;
                pos += produced as u32;
                prev_acc = step_acc;
                pending = next_pending;

                let next_rem = max_new.saturating_sub(emitted).min(ctx_cap.saturating_sub(pos as usize));
                if stopped || next_rem <= 1 {
                    self.pf.restore_accepted_tree(&self.dec, gpu, produced, ver_len, old_pos, alt_commit)?;
                    if let Some(df) = &self.dflash {
                        let _ = df.runner.inject(gpu, old_pos, produced)?;
                    }
                    if !stopped && next_rem == 1 {
                        let _ = sink(pending);
                        emitted += 1;
                    }
                    break;
                } else {
                    // Single fused Metal 4 command buffer: `[ReplaySSM commit || shortlist_sync || dflash.inject] -> dflash.draft_block`!
                    let next_adapt = if prev_acc >= 4 { blk_sz } else { 8.min(blk_sz) };
                    let next_b = next_adapt.min(next_rem).max(2);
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
            // ---- Path B: Zero-VRAM `ShadowBurstDrafter` + Ratio-of-Sums `SpecGovernor` + `RecordedCmd` `M=1` ----
            while emitted < max_new && (pos as usize) < ctx_cap {
                let rem_new = max_new - emitted;
                let rem_ctx = ctx_cap - (pos as usize);
                let budget = rem_new.min(rem_ctx);

                let max_d = budget.saturating_sub(1).min(15);
                let prop = if max_d >= 2 {
                    burst.propose(pending, max_d).filter(|p| self.governor.allow_spec(p))
                } else {
                    None
                };

                if let Some(bp) = prop {
                    let t_step = Instant::now();
                    let d_main = bp.tokens.len().min(max_d);
                    let mut req = Vec::with_capacity(1 + d_main);
                    req.push(pending);
                    req.extend_from_slice(&bp.tokens[..d_main]);
                    let ver_len = req.len();

                    let (preds, _) = self
                        .pf
                        .verify_batch_tree_opts(&self.dec, gpu, g, &req, pos, None, greedy)?;

                    let mut step_tokens = Vec::with_capacity(ver_len);
                    step_tokens.push(pending);
                    let mut stopped = !sink(pending);
                    emitted += 1;

                    let (step_acc, next_pending) = if stopped || emitted >= max_new {
                        (0usize, 0u32)
                    } else if greedy {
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

                    let produced = step_tokens.len();
                    self.pf.restore_accepted_tree(&self.dec, gpu, produced, ver_len, pos, None)?;
                    let step_ms = t_step.elapsed().as_secs_f64() * 1e3;
                    self.governor.record_spec_step(step_ms, produced);

                    burst.record_outcome(&bp, step_acc, next_pending);
                    burst.push_committed(&step_tokens);
                    committed_tokens.extend_from_slice(&step_tokens);
                    pos += produced as u32;
                    pending = next_pending;

                    if stopped {
                        break;
                    }
                } else {
                    // Ultra-fast 436-dispatch pre-recorded Metal 4 `RecordedCmd` `M=1` step (`99.8%` M4 ceiling!)
                    let cur_tok = pending;
                    if !sink(cur_tok) {
                        emitted += 1;
                        break;
                    }
                    emitted += 1;
                    if emitted >= max_new || (pos as usize) + 1 >= ctx_cap {
                        break;
                    }
                    let t_m1 = Instant::now();
                    let (am, _) = self.dec.step(gpu, g, cur_tok, pos)?;
                    let m1_ms = t_m1.elapsed().as_secs_f64() * 1e3;
                    self.governor.record_plain_step(m1_ms);

                    pending = if greedy {
                        am
                    } else {
                        sample::sample(self.read_m1_logits_slice(), &scfg, &mut rng)
                    };
                    burst.push_committed(&[cur_tok]);
                    committed_tokens.push(cur_tok);
                    pos += 1;
                }
            }
        }

        // Save post-turn checkpoint (`committed_tokens` matches the exact KV + GDN + DFlash state at `pos`!)
        // so the next multi-turn agent request skips prefill of BOTH the prompt AND this assistant reply!
        if !self.cfg.hunyuan && committed_tokens.len() > ids.len() && committed_tokens.len() <= ctx_cap {
            if let Ok(snap) = self.snapshot_state(
                gpu,
                &committed_tokens,
                None,
                prefix_cache::AnchorKind::GenEnd,
            ) {
                self.cache.insert(snap);
            }
        }

        Ok((emitted, cached_tokens))
    }
}

fn plan_metal_prefill_targets(
    hints: &prefix_cache::PromptHints,
    ids_len: usize,
    start_pos: usize,
    think_split: Option<usize>,
) -> Vec<(usize, prefix_cache::AnchorKind)> {
    let mut targets = hints.plan_prefill_anchors(ids_len, start_pos, 1, ANCHOR_STRIDE, 0);
    if let Some(sp) = hints.pre_gen_end.or(think_split) {
        if sp > start_pos && sp < ids_len {
            if let Some(existing) = targets.iter_mut().find(|(p, _)| *p == sp) {
                existing.1 = existing.1.max(prefix_cache::AnchorKind::PromptEnd);
            } else {
                targets.push((sp, prefix_cache::AnchorKind::PromptEnd));
                targets.sort_unstable_by_key(|&(p, _)| p);
            }
        }
    }
    targets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_prefill_targets_keep_sub_512_pinned_base_and_prompt_end_hint() {
        let hints = prefix_cache::PromptHints {
            base_end: Some(120),
            pre_gen_end: Some(300),
            breakpoints: vec![220],
            session_key: None,
        };
        let targets = plan_metal_prefill_targets(&hints, 304, 0, Some(299));
        assert_eq!(
            targets,
            vec![
                (120, prefix_cache::AnchorKind::PinnedBase),
                (220, prefix_cache::AnchorKind::Structural),
                (300, prefix_cache::AnchorKind::PromptEnd),
            ]
        );

        let fallback = plan_metal_prefill_targets(&prefix_cache::PromptHints::default(), 200, 0, Some(196));
        assert_eq!(fallback, vec![(196, prefix_cache::AnchorKind::PromptEnd)]);
    }
}
