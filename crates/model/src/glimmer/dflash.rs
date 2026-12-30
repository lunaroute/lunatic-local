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
pub(super) const MASK: u32 = 201818;
pub(super) const RANK: usize = 256;
const TOP_K: usize = 16;
const MAX_STEPS: usize = 15;
pub(super) const MAX_TREE_NODES: usize = 32;
pub(super) const UNUSED_TREE_PARENT: i32 = -2;
#[cfg(test)]
const PAIRS_PER_ROW_FULL: usize = V.div_ceil(512) as usize * 16;
const EPS: f32 = 1e-5;

#[derive(Clone, Copy, Debug)]
pub(super) struct TreeConfig {
    pub(super) enabled: bool,
    pub(super) fixed_size: Option<usize>,
    pub(super) inv_temp: f32,
    pub(super) beta0: f32,
    pub(super) beta_deep: f32,
    pub(super) gamma: f32,
}

impl TreeConfig {
    pub(super) fn from_env() -> Self {
        Self::parse(
            std::env::var("LUNATIC_GLIMMER_TREE").ok().as_deref(),
            std::env::var("LUNATIC_GLIMMER_TREE_TEMP").ok().as_deref(),
            std::env::var("LUNATIC_GLIMMER_TREE_TAU").ok().as_deref(),
            std::env::var("LUNATIC_GLIMMER_TREE_BETA0").ok().as_deref(),
            std::env::var("LUNATIC_GLIMMER_TREE_BETA_DEEP").ok().as_deref(),
            std::env::var("LUNATIC_GLIMMER_TREE_GAMMA").ok().as_deref(),
        )
    }

    fn parse(
        tree: Option<&str>,
        temp: Option<&str>,
        tau: Option<&str>,
        beta0: Option<&str>,
        beta_deep: Option<&str>,
        gamma: Option<&str>,
    ) -> Self {
        let mut enabled = true;
        let mut fixed_size = None;
        if let Some(raw) = tree {
            let s = raw.trim();
            if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off") {
                enabled = false;
            } else if let Ok(v) = s.parse::<usize>() {
                if matches!(v, 8 | 16 | 32) {
                    fixed_size = Some(v);
                }
            }
        }
        let parse_f = |o: Option<&str>| {
            o.and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
        };
        let inv_temp = parse_f(temp)
            .or_else(|| parse_f(tau).map(|t| 1.0 / t.clamp(0.1, 10.0)))
            .unwrap_or(0.65)
            .clamp(0.1, 10.0);
        let beta0 = parse_f(beta0).unwrap_or(1.0).clamp(0.0, 10.0);
        let beta_deep = parse_f(beta_deep).unwrap_or(1.0).clamp(0.0, 10.0);
        let gamma = parse_f(gamma).unwrap_or(1.0).clamp(0.1, 1.0);
        Self {
            enabled,
            fixed_size,
            inv_temp,
            beta0,
            beta_deep,
            gamma,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct DraftTree {
    pub(super) tokens: Vec<u32>,
    pub(super) parents: Vec<i32>,
    pub(super) depths: Vec<u32>,
    pub(super) anc_masks: Vec<u32>,
    pub(super) node_probs: Vec<f32>,
}

impl DraftTree {
    pub(super) fn truncate(&mut self, new_len: usize) {
        self.tokens.truncate(new_len);
        self.parents.truncate(new_len);
        self.depths.truncate(new_len);
        self.anc_masks.truncate(new_len);
        self.node_probs.truncate(new_len);
    }
}

#[cfg(test)]
pub(super) fn build_calibrated_tree_pub(
    anchor: u32,
    tree_size: usize,
    vocab: u32,
    cand_ids: &[[u32; TOP_K]],
    unary_vals: &[[f32; TOP_K]],
    trans_edges: &[[[f32; TOP_K]; TOP_K]],
    cfg: &TreeConfig,
) -> DraftTree {
    build_calibrated_tree(anchor, tree_size, vocab, cand_ids, unary_vals, trans_edges, cfg)
}

/// Calibrated best-first draft tree expansion (matching vLLM PR #78331 `build_calibrated_tree_cpu`).
/// Builds up to 32 nodes using `u32` ancestor bitmasks and calibrated FP32 transition scoring.
fn build_calibrated_tree(
    anchor: u32,
    tree_size: usize,
    vocab: u32,
    cand_ids: &[[u32; TOP_K]],
    unary_vals: &[[f32; TOP_K]],
    trans_edges: &[[[f32; TOP_K]; TOP_K]],
    cfg: &TreeConfig,
) -> DraftTree {
    let n = tree_size.clamp(1, MAX_TREE_NODES);
    let eff_steps = cand_ids.len().min(MAX_STEPS);
    let safe_anchor = if anchor < vocab { anchor } else { 0 };
    let inv_temp = cfg.inv_temp.clamp(0.1, 10.0);
    let gamma = cfg.gamma.clamp(0.1, 1.0);

    let mut probs = [[[ -1.0f32; TOP_K]; TOP_K]; MAX_STEPS];
    for step in 0..eff_steps {
        let num_preds = if step == 0 { 1 } else { TOP_K };
        let beta = if step == 0 { cfg.beta0 } else { cfg.beta_deep };
        for p in 0..num_preds {
            let mut raw = [f32::NEG_INFINITY; TOP_K];
            let mut valid = [false; TOP_K];
            let mut mx = f32::NEG_INFINITY;
            for c in 0..TOP_K {
                let cid = cand_ids[step][c];
                let sc = if beta == 0.0 {
                    unary_vals[step][c]
                } else {
                    unary_vals[step][c] + beta * trans_edges[step][p][c]
                };
                if cid < vocab && sc.is_finite() {
                    valid[c] = true;
                    let z = sc * inv_temp;
                    raw[c] = z;
                    if z > mx {
                        mx = z;
                    }
                }
            }
            if !mx.is_finite() {
                continue;
            }
            let mut exps = [0.0f32; TOP_K];
            let mut sum = 0.0f32;
            for c in 0..TOP_K {
                if valid[c] {
                    let e = (raw[c] - mx).exp();
                    exps[c] = e;
                    sum += e;
                }
            }
            let inv_s = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for c in 0..TOP_K {
                if valid[c] {
                    probs[step][p][c] = exps[c] * inv_s;
                }
            }
        }
    }

    let mut tokens = vec![safe_anchor; n];
    let mut parents = vec![UNUSED_TREE_PARENT; n];
    let mut depths = vec![1u32; n];
    let mut anc_masks = Vec::with_capacity(n);
    for s in 0..n {
        anc_masks.push(1u32 | (1u32 << s));
    }
    let mut node_probs = vec![0.0f32; n];
    let mut cand_idx = [-1i32; MAX_TREE_NODES];
    let mut expanded = [0u32; MAX_TREE_NODES];

    parents[0] = -1;
    depths[0] = 0;
    anc_masks[0] = 1;
    node_probs[0] = 1.0;

    for slot in 1..n {
        let mut best_found = false;
        let mut best_score = -1.0f32;
        let mut best_u = 0usize;
        let mut best_c = 0usize;
        let mut best_id = 0u32;
        for u in 0..slot {
            if parents[u] == UNUSED_TREE_PARENT || depths[u] as usize >= eff_steps {
                continue;
            }
            let d = depths[u] as usize;
            let pred_row = if d == 0 { 0 } else { cand_idx[u] as usize };
            for c in 0..TOP_K {
                if (expanded[u] >> c) & 1 != 0 {
                    continue;
                }
                let tr = probs[d][pred_row][c];
                let cid = cand_ids[d][c];
                if tr < 0.0 || cid >= vocab {
                    continue;
                }
                let sc = node_probs[u] * tr * gamma;
                if !best_found
                    || sc > best_score
                    || (sc == best_score
                        && (u < best_u || (u == best_u && cid < best_id)))
                {
                    best_found = true;
                    best_score = sc;
                    best_u = u;
                    best_c = c;
                    best_id = cid;
                }
            }
        }
        if !best_found {
            break;
        }
        tokens[slot] = best_id;
        parents[slot] = best_u as i32;
        depths[slot] = depths[best_u] + 1;
        anc_masks[slot] = anc_masks[best_u] | (1u32 << slot);
        node_probs[slot] = best_score;
        cand_idx[slot] = best_c as i32;
        expanded[best_u] |= 1u32 << best_c;
    }

    DraftTree {
        tokens,
        parents,
        depths,
        anc_masks,
        node_probs,
    }
}

struct DraftShortlist {
    buf_idx: usize,
    row_bytes: u64,
    is_q4ku: bool,
    copy_pipe: Option<Pipe>,
    dyn_base: usize,
    dyn_cap: usize,
    dyn_cursor: usize,
    s2t: Vec<u32>,
    t2s: Vec<u32>,
    init_dyn_ids: Vec<u32>,
    dirty_slots: Vec<bool>,
    needs_reset: bool,
    // Resident BF16 Markov selector cache for shortlist slots `0..sel_cache_cap` (64–96 MiB anonymous RAM),
    // immune to macOS file-cache eviction of the 207 MiB mmap under 36K UMA pressure.
    sel_cache_cap: usize,
    sel_prev: Vec<u16>,
    sel_next: Vec<u16>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct TopPair {
    pub(super) val: f32,
    pub(super) id: u32,
}

pub(super) const TOP64: usize = 64;

pub(super) struct Draft {
    encode: Vec<Step>,
    layers: Vec<Vec<Step>>,
    output: Vec<Step>,
    propose_head: Vec<Step>,
    propose_head_batch: Vec<Step>,
    verify: Vec<Step>,
    verify_sampled: Vec<Step>,
    verify_sampled_decode: Vec<Step>,
    gate: usize,
    shortlist_step: Step,
    shortlist_step_batch: Option<Step>,
    shortlist_vocab: Option<DraftShortlist>,
    pairs_per_row: usize,
    pairs: usize,
    winners: usize,
    top64: usize,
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

fn push_draft_steps<'a>(steps: &'a [Step], n: u32, out: &mut Vec<Item<'a>>) {
    for s in steps {
        s.push_items(n, None, AttnMode::Causal, false, out);
    }
}

fn execute(gpu: &Gpu, steps: &[Step], n: u32) -> Result<()> {
    let mut items = Vec::with_capacity(steps.len() + 8);
    push_draft_steps(steps, n, &mut items);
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
    head_buf: usize,
    head_is_q4ku: bool,
    q4ku_stage: Option<&Buf>,
    dft_map: &[u8],
    prev_off: usize,
    next_off: usize,
    short_cap: usize,
) -> Result<Option<DraftShortlist>> {
    let fmt = gguf::GgufType::from_u32(head_ty).context("unknown Glimmer head type")?;
    let row_bytes = (H as usize / fmt.block_elems() as usize) * fmt.block_bytes() as usize;
    let total_bytes = (short_cap * row_bytes) as u64;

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
    let dyn_base = short_cap - dyn_cap;
    let init_dyn_ids = s2t[dyn_base..dyn_base + dyn_cap].to_vec();
    let mut t2s = vec![u32::MAX; v];
    for (slot, &tid) in s2t.iter().enumerate() {
        t2s[tid as usize] = slot as u32;
    }

    // Keep all shortlist Markov selector rows resident in anonymous RAM (64-96 MiB) so
    // macOS clean file-cache eviction during 36K+ prefill never causes page faults in `tree_select`.
    let sel_cache_cap = short_cap;
    let mut sel_prev = vec![0u16; sel_cache_cap * RANK];
    let mut sel_next = vec![0u16; sel_cache_cap * RANK];
    for slot in 0..sel_cache_cap {
        let tid = s2t[slot] as usize;
        let po = prev_off + tid * sel_row_b;
        let no = next_off + tid * sel_row_b;
        let dp = &mut sel_prev[slot * RANK..(slot + 1) * RANK];
        let dn = &mut sel_next[slot * RANK..(slot + 1) * RANK];
        for (o, b) in dp.iter_mut().zip(dft_map[po..po + sel_row_b].chunks_exact(2)) {
            *o = u16::from_le_bytes([b[0], b[1]]);
        }
        for (o, b) in dn.iter_mut().zip(dft_map[no..no + sel_row_b].chunks_exact(2)) {
            *o = u16::from_le_bytes([b[0], b[1]]);
        }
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
    let (short_buf, is_q4ku) = if head_is_q4ku {
        match q4ku::try_repack_slice(gpu, &packed, H, short_cap as u32, q4ku_stage) {
            Ok(Some(b)) => (b, true),
            _ => return Ok(None),
        }
    } else {
        let b = match gpu.alloc(total_bytes) {
            Ok(b) => b,
            Err(_) => return Ok(None),
        };
        gpu.write_buf(&b, &packed)?;
        (b, false)
    };
    if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
        drop(short_buf);
        let _ = gpu.nonresident_import_bytes();
        return Ok(None);
    }
    let copy_pipe = if is_q4ku {
        Some(q4ku::bind_copy_row(gpu, &buffers[head_buf], &short_buf)?)
    } else {
        None
    };
    buffers.push(short_buf);
    let buf_idx = buffers.len() - 1;

    Ok(Some(DraftShortlist {
        buf_idx,
        row_bytes: row_bytes as u64,
        is_q4ku,
        copy_pipe,
        dyn_base,
        dyn_cap,
        dyn_cursor: 0,
        s2t,
        t2s,
        init_dyn_ids,
        dirty_slots: vec![false; dyn_cap],
        needs_reset: false,
        sel_cache_cap,
        sel_prev,
        sel_next,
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

    pub(super) fn uses_verify_head(self, head_is_q4ku: bool) -> bool {
        matches!(self, Self::Greedy | Self::Sampled) || (self == Self::SampledDecode && head_is_q4ku)
    }

    pub(super) fn push_target_items<'a>(
        self,
        step: &'a Step,
        n: u32,
        projection: Projection,
        attn_mode: AttnMode,
        items: &mut Vec<Item<'a>>,
    ) {
        if self != Self::SampledDecode {
            step.push_items(n, Some(projection), attn_mode, false, items);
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
        head_is_q4ku: bool,
        slots: usize,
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
        let draft_cap: u32 = if slots > 1 { 48 } else { 16 };
        let x = 1;
        let mixed = p.alloc(H * draft_cap)?;
        let dynbuf = p.alloc(1664 * draft_cap)?;
        let proj = p.alloc(H * chunk)?;
        let q = p.alloc(4096 * draft_cap)?;
        let k = p.alloc(1024 * chunk)?;
        let v = p.alloc(1024 * chunk)?;
        let att = p.alloc(4096 * draft_cap)?;
        let mut a: Option<usize> = None;
        let mut b: Option<usize> = None;
        let gate = p.alloc(256 * draft_cap)?;
        let draft_kv_split = if attn_nax::attn_nax_enabled(p.gpu) {
            let dp_out = p.alloc(attn_nax::DRAFT_SPLITS * draft_cap * 4096)?;
            let dp_stats = p.alloc(attn_nax::DRAFT_SPLITS * draft_cap * 32 * 2)?;
            Some((dp_out, dp_stats))
        } else {
            None
        };
        let rope_inv = p.inv_freq(500000.)?;
        p.linear("fc.weight", taps, proj, H * 5, H, true)?;
        p.norm("enc.output_norm.weight", proj, norm, H, EPS, false)?;
        let mut encode = std::mem::take(&mut p.steps);
        let mut layers = Vec::new();
        let mut kv_specs = Vec::with_capacity(5);
        for i in 0..5 {
            let name = |s: &str| format!("blk.{i}.{s}.weight");
            let cache = p.alloc(ring * 1024 * slots as u32)?;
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
            let (wk, tk) = p.weight(&name("attn_k"), &[H as u64, 1024])?;
            let (wv, tv) = p.weight(&name("attn_v"), &[H as u64, 1024])?;
            let kv = |p: &mut Plan<'_>, input, params, already_quantized: bool| -> Result<()> {
                let any_q4 = p.is_q4ku(wk) || p.is_q4ku(wv);
                if any_q4 && !already_quantized {
                    p.add_quant_act(input, H, 0, 0, true)?;
                }
                p.linear_from_id(wk, tk, input, k, H, 1024, false, !already_quantized)?;
                p.linear_from_id(wv, tv, input, v, H, 1024, false, false)?;
                p.add(9, &[q, k, v, qw, kw, cache, rope_inv], params, true)
            };
            kv(p, norm, inject, false)?;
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
                    let (wq, tq) = p.weight(&name("attn_q"), &[H as u64, 4096])?;
                    let any_qkv = p.is_q4ku(wq) || p.is_q4ku(wk) || p.is_q4ku(wv);
                    if any_qkv {
                        p.add_quant_act(mixed, H, 0, 0, true)?;
                    }
                    p.linear_from_id(wq, tq, mixed, q, H, 4096, false, true)?;
                    kv(p, mixed, params, any_qkv)?;
                    p.add_draft_attn(q, cache, att, draft_kv_split, params, true)?;
                    p.linear(&name("attn_output"), att, proj, 4096, H, true)?;
                } else {
                    let (wg, tg) = p.weight(&name("ffn_gate"), &[H as u64, 19968])?;
                    let (wu, tu) = p.weight(&name("ffn_up"), &[H as u64, 19968])?;
                    let (wd, td) = p.weight(&name("ffn_down"), &[19968, H as u64])?;
                    if p.is_q4ku(wg)
                        && p.is_q4ku(wu)
                        && p.is_q4ku(wd)
                        && p.ffn_q8_codes.is_some()
                        && p.ffn_q8_scales.is_some()
                    {
                        p.add_quant_act(mixed, H, 0, 0, true)?;
                        p.add_fused_ffn_gate_up_quant(wg, wu, H, 19968, true)?;
                        let ffn_codes = p.ffn_q8_codes.unwrap();
                        let ffn_scales = p.ffn_q8_scales.unwrap();
                        p.add_q4ku_matmul_from(
                            wd,
                            ffn_codes,
                            ffn_scales,
                            proj,
                            proj,
                            19968,
                            H,
                            0,
                            0,
                            q4ku::Epilogue::None,
                            true,
                        )?;
                    } else {
                        let a_buf = match a {
                            Some(id) => id,
                            None => {
                                let id = p.alloc(19968 * draft_cap)?;
                                a = Some(id);
                                id
                            }
                        };
                        if p.is_q4ku(wg) && p.is_q4ku(wu) {
                            p.add_quant_act(mixed, H, 0, 0, true)?;
                            p.add_q4ku_matmul(wg, a_buf, a_buf, H, 19968, 0, 0, q4ku::Epilogue::None, true)?;
                            p.add_q4ku_matmul(wu, a_buf, a_buf, H, 19968, 0, 0, q4ku::Epilogue::SwiGluInPlace, true)?;
                        } else {
                            let b_buf = match b {
                                Some(id) => id,
                                None => {
                                    let id = p.alloc(19968 * draft_cap)?;
                                    b = Some(id);
                                    id
                                }
                            };
                            p.linear_from_id(wg, tg, mixed, a_buf, H, 19968, true, true)?;
                            p.linear_from_id(wu, tu, mixed, b_buf, H, 19968, !p.is_q4ku(wg), false)?;
                            p.add(4, &[a_buf, b_buf], [19968, 0, 0, 0, 0, 0, 0, 0], true)?;
                        }
                        p.linear_from_id(wd, td, a_buf, proj, 19968, H, true, true)?;
                    }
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
                head,
                head_is_q4ku,
                p.q4ku_stage.as_ref(),
                &g.primary_mapping().0,
                prev,
                next,
                short_cap,
            )?
        } else {
            None
        };

        let (prop_head_buf, prop_vocab, prop_is_q4ku) = match &shortlist_vocab {
            Some(sl) => (sl.buf_idx, sl.s2t.len() as u32, sl.is_q4ku),
            None => (head, V, head_is_q4ku),
        };
        let pairs_per_row = prop_vocab.div_ceil(512) as usize * 16;

        // Multi-row tiled projection with ring=1 skips anchor row 0 and scores mask rows 1..n.
        if prop_is_q4ku {
            p.add_quant_act(norm, H, 1, 0, true)?;
            p.add_q4ku_matmul(
                prop_head_buf,
                logits,
                logits,
                H,
                prop_vocab,
                1,
                0,
                q4ku::Epilogue::None,
                true,
            )?;
        } else {
            p.add(
                0,
                &[prop_head_buf, norm, logits],
                [H, prop_vocab, 1, head_params[3], 0, 0, 0, 0],
                true,
            )?;
        }
        let propose_head = std::mem::take(&mut p.steps);
        let propose_head_batch = if slots > 1 {
            if prop_is_q4ku {
                p.add_quant_act(norm, H, 0, 0, true)?;
                p.add_q4ku_matmul(
                    prop_head_buf,
                    logits,
                    logits,
                    H,
                    prop_vocab,
                    0,
                    0,
                    q4ku::Epilogue::None,
                    true,
                )?;
            } else {
                p.add(
                    0,
                    &[prop_head_buf, norm, logits],
                    [H, prop_vocab, 0, head_params[3], 0, 0, 0, 0],
                    true,
                )?;
            }
            std::mem::take(&mut p.steps)
        } else {
            Vec::new()
        };
        if head_is_q4ku {
            p.add_quant_act(norm, H, 0, 0, true)?;
            p.add_q4ku_matmul(head, logits, logits, H, V, 0, 0, q4ku::Epilogue::None, true)?;
        } else {
            p.add(
                0,
                &[head, norm, logits],
                [H, V, 0, head_params[3], 0, 0, 0, 0],
                true,
            )?;
        }
        let winners = p.alloc(CHUNK)?;
        p.add(
            11,
            &[logits, winners],
            [V, 0, 0, 0, 0, 0, head_params[6], head_params[7]],
            true,
        )?;
        let verify = std::mem::take(&mut p.steps);
        let top64_shards = V.div_ceil(4096);
        ensure!(top64_shards <= 64, "OP 23 supports at most 64 shards (vocab <= 262144)");
        let top64_partials = p.alloc(CHUNK * top64_shards * TOP64 as u32 * 2)?;
        let top64 = p.alloc(CHUNK * TOP64 as u32 * 2)?;
        let one_bits = 1.0f32.to_bits();
        let zero_bits = 0.0f32.to_bits();
        let verify_sampled = if head_is_q4ku {
            let scale = f32::from_bits(head_params[6]);
            let cap = f32::from_bits(head_params[7]);
            p.add_quant_act(norm, H, 0, 0, true)?;
            p.add_q4ku_matmul(
                head,
                logits,
                logits,
                H,
                V,
                0,
                0,
                q4ku::Epilogue::HeadSoftcap { scale, cap },
                true,
            )?;
            p.add(22, &[logits, top64_partials], [V, 0, 0, 0, 0, 0, one_bits, zero_bits], true)?;
            p.add(23, &[top64_partials, top64], [top64_shards, 0, 0, 0, 0, 0, 0, 0], true)?;
            std::mem::take(&mut p.steps)
        } else {
            p.add(
                0,
                &[head, norm, logits],
                [H, V, 0, head_params[3], 0, 0, 0, 0],
                true,
            )?;
            p.add(
                22,
                &[logits, top64_partials],
                [V, 0, 0, 0, 0, 0, head_params[6], head_params[7]],
                true,
            )?;
            p.add(23, &[top64_partials, top64], [top64_shards, 0, 0, 0, 0, 0, 0, 0], true)?;
            std::mem::take(&mut p.steps)
        };
        let verify_sampled_decode = if head_is_q4ku {
            Vec::new()
        } else {
            p.add(22, &[logits, top64_partials], [V, 0, 0, 0, 0, 0, one_bits, zero_bits], true)?;
            p.add(23, &[top64_partials, top64], [top64_shards, 0, 0, 0, 0, 0, 0, 0], true)?;
            std::mem::take(&mut p.steps)
        };
        // At most 15 mask rows (c=1) or draft_cap rows (multi-slot batched), each with 16 (score, id) pairs per partition.
        let pairs_rows = if slots > 1 { draft_cap } else { 15 };
        let pairs = p.alloc(pairs_rows * pairs_per_row as u32 * 2)?;
        p.add(13, &[logits, pairs], [prop_vocab, 0, 1, 0, 0, 0, 0, 0], true)?;
        let shortlist_step = p.steps.pop().unwrap();
        let shortlist_step_batch = if slots > 1 {
            p.add(13, &[logits, pairs], [prop_vocab, 0, 1, 1, 0, 0, 0, 0], true)?;
            Some(p.steps.pop().unwrap())
        } else {
            None
        };
        Ok(Self {
            encode,
            layers,
            output,
            propose_head,
            propose_head_batch,
            verify,
            verify_sampled,
            verify_sampled_decode,
            gate,
            shortlist_step,
            shortlist_step_batch,
            shortlist_vocab,
            pairs_per_row,
            pairs,
            winners,
            top64,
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

    pub(super) fn encode_slice(&self) -> &[Step] {
        &self.encode
    }
    pub(super) fn layers_slice(&self) -> &[Vec<Step>] {
        &self.layers
    }
    pub(super) fn output_slice(&self) -> &[Step] {
        &self.output
    }
    pub(super) fn propose_head_batch_slice(&self) -> &[Step] {
        &self.propose_head_batch
    }
    pub(super) fn shortlist_step_batch_ref(&self) -> &Step {
        self.shortlist_step_batch.as_ref().expect("multi-slot shortlist_step_batch")
    }
    pub(super) fn pairs_per_row(&self) -> usize {
        self.pairs_per_row
    }
    pub(super) fn verify_head_slice(&self, mode: VerifyMode) -> &[Step] {
        match mode {
            VerifyMode::None => &[],
            VerifyMode::Sampled => &self.verify_sampled,
            VerifyMode::SampledDecode => {
                if self.verify_sampled_decode.is_empty() {
                    &self.verify_sampled
                } else {
                    &self.verify_sampled_decode
                }
            }
            VerifyMode::Greedy => &self.verify,
        }
    }
    pub(super) fn gate_buf(&self) -> usize {
        self.gate
    }
    pub(super) fn pairs_buf(&self) -> usize {
        self.pairs
    }
    pub(super) fn winners_buf(&self) -> usize {
        self.winners
    }
    pub(super) fn top64_buf(&self) -> usize {
        self.top64
    }
    pub(super) fn add_batch_stats(&mut self, rounds: usize, accepted: usize, proposed: usize) {
        self.rounds += rounds;
        self.accepted += accepted;
        self.proposed += proposed;
    }

    pub(super) fn kv_specs(&self) -> &[(usize, usize)] {
        &self.kv_specs
    }

    pub(super) fn mark_reset_shortlist(&mut self) {
        if let Some(ref mut sl) = self.shortlist_vocab {
            sl.needs_reset = true;
        }
    }

    pub(super) fn flush_shortlist_reset(&mut self, gpu: &Gpu, buffers: &[Buf], head_buf: usize) -> Result<()> {
        let Some(ref mut sl) = self.shortlist_vocab else {
            return Ok(());
        };
        if !sl.needs_reset {
            return Ok(());
        }
        sl.needs_reset = false;
        sl.dyn_cursor = 0;
        let mut copies = Vec::new();
        let mut q4ku_params: Vec<[u32; 8]> = Vec::new();
        let sel_row_b = RANK * 2;
        for rel in 0..sl.dyn_cap {
            if !sl.dirty_slots[rel] {
                continue;
            }
            sl.dirty_slots[rel] = false;
            let slot = sl.dyn_base + rel;
            let cur_tok = sl.s2t[slot];
            let init_tok = sl.init_dyn_ids[rel];
            if cur_tok != init_tok {
                if sl.t2s[cur_tok as usize] == slot as u32 {
                    sl.t2s[cur_tok as usize] = u32::MAX;
                }
                sl.s2t[slot] = init_tok;
                sl.t2s[init_tok as usize] = slot as u32;
                if slot < sl.sel_cache_cap {
                    let po = self.prev + init_tok as usize * sel_row_b;
                    let no = self.next + init_tok as usize * sel_row_b;
                    let dp = &mut sl.sel_prev[slot * RANK..(slot + 1) * RANK];
                    let dn = &mut sl.sel_next[slot * RANK..(slot + 1) * RANK];
                    for (o, b) in dp.iter_mut().zip(self.mapping[po..po + sel_row_b].chunks_exact(2)) {
                        *o = u16::from_le_bytes([b[0], b[1]]);
                    }
                    for (o, b) in dn.iter_mut().zip(self.mapping[no..no + sel_row_b].chunks_exact(2)) {
                        *o = u16::from_le_bytes([b[0], b[1]]);
                    }
                }
                if sl.is_q4ku {
                    q4ku_params.push(q4ku::copy_row_params(
                        H,
                        sl.s2t.len() as u32,
                        V,
                        init_tok,
                        slot as u32,
                    ));
                } else {
                    copies.push(Item::Copy(
                        &buffers[head_buf],
                        (init_tok as u64) * sl.row_bytes,
                        &buffers[sl.buf_idx],
                        (slot as u64) * sl.row_bytes,
                        sl.row_bytes,
                    ));
                }
            }
        }
        if !q4ku_params.is_empty() {
            let pipe = sl.copy_pipe.as_ref().unwrap();
            let items: Vec<_> = q4ku_params
                .iter()
                .map(|p| q4ku::copy_row_item(pipe, p, H, false))
                .collect();
            gpu.run_items(&items, 1)?;
        } else if !copies.is_empty() {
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
        // Coalesce overwrites to the same dynamic slot so `OP 4` (`barrier = false`) has zero WAW races.
        let mut updated_slots = vec![false; sl.dyn_cap];
        let mut any_updated = false;
        let sel_row_b = RANK * 2;
        for &tok in tokens {
            let t = tok as usize;
            if t < sl.t2s.len() && sl.t2s[t] == u32::MAX {
                let rel = sl.dyn_cursor;
                sl.dyn_cursor = (sl.dyn_cursor + 1) % sl.dyn_cap;
                let slot = sl.dyn_base + rel;
                let old = sl.s2t[slot] as usize;
                if old < sl.t2s.len() {
                    sl.t2s[old] = u32::MAX;
                }
                sl.s2t[slot] = tok;
                sl.t2s[t] = slot as u32;
                sl.dirty_slots[rel] = true;
                updated_slots[rel] = true;
                any_updated = true;
                if slot < sl.sel_cache_cap {
                    let po = self.prev + t * sel_row_b;
                    let no = self.next + t * sel_row_b;
                    let dp = &mut sl.sel_prev[slot * RANK..(slot + 1) * RANK];
                    let dn = &mut sl.sel_next[slot * RANK..(slot + 1) * RANK];
                    for (o, b) in dp.iter_mut().zip(self.mapping[po..po + sel_row_b].chunks_exact(2)) {
                        *o = u16::from_le_bytes([b[0], b[1]]);
                    }
                    for (o, b) in dn.iter_mut().zip(self.mapping[no..no + sel_row_b].chunks_exact(2)) {
                        *o = u16::from_le_bytes([b[0], b[1]]);
                    }
                }
            }
        }
        if !any_updated {
            return Ok(());
        }
        if sl.is_q4ku {
            let q4ku_params: Vec<[u32; 8]> = updated_slots
                .iter()
                .enumerate()
                .filter(|(_, u)| **u)
                .map(|(rel, _)| {
                    let slot = sl.dyn_base + rel;
                    q4ku::copy_row_params(H, sl.s2t.len() as u32, V, sl.s2t[slot], slot as u32)
                })
                .collect();
            let pipe = sl.copy_pipe.as_ref().unwrap();
            let items: Vec<_> = q4ku_params
                .iter()
                .map(|p| q4ku::copy_row_item(pipe, p, H, false))
                .collect();
            gpu.run_items(&items, 1)?;
        } else {
            let copies: Vec<_> = updated_slots
                .iter()
                .enumerate()
                .filter(|(_, u)| **u)
                .map(|(rel, _)| {
                    let slot = sl.dyn_base + rel;
                    Item::Copy(
                        &buffers[head_buf],
                        (sl.s2t[slot] as u64) * sl.row_bytes,
                        &buffers[sl.buf_idx],
                        (slot as u64) * sl.row_bytes,
                        sl.row_bytes,
                    )
                })
                .collect();
            gpu.run_items(&copies, 1)?;
        }
        Ok(())
    }

    pub(super) fn encode_iter(&self) -> impl Iterator<Item = &Step> {
        self.encode.iter()
    }

    pub(super) fn record_propose(&mut self, gpu: &Gpu) -> Result<()> {
        let rec = |n: u32| -> Result<RecordedCmd> {
            let mut items = Vec::with_capacity(128);
            for layer in &self.layers {
                push_draft_steps(layer, n, &mut items);
            }
            push_draft_steps(&self.output, n, &mut items);
            push_draft_steps(&self.propose_head, n, &mut items);
            items.push(self.shortlist_step.item(n));
            gpu.record_items(&items)
        };
        self.propose_cmds = Some([rec(8)?, rec(16)?]);
        Ok(())
    }

    pub(super) fn tail(&self, mode: VerifyMode) -> impl Iterator<Item = &Step> {
        let head_slice: &[Step] = match mode {
            VerifyMode::None => &[],
            VerifyMode::Sampled => &self.verify_sampled,
            VerifyMode::SampledDecode => {
                if self.verify_sampled_decode.is_empty() {
                    &self.verify_sampled
                } else {
                    &self.verify_sampled_decode
                }
            }
            VerifyMode::Greedy => &self.verify,
        };
        head_slice.iter().chain(&self.encode)
    }

    pub(super) fn inject_streaming(&self, gpu: &Gpu, n: u32, mode: VerifyMode) -> Result<()> {
        match mode {
            VerifyMode::None => {}
            VerifyMode::Sampled => execute(gpu, &self.verify_sampled, n)?,
            VerifyMode::SampledDecode => {
                let s = if self.verify_sampled_decode.is_empty() {
                    &self.verify_sampled
                } else {
                    &self.verify_sampled_decode
                };
                execute(gpu, s, n)?;
            }
            VerifyMode::Greedy => execute(gpu, &self.verify, n)?,
        }
        execute(gpu, &self.encode, n)
    }

    #[inline]
    fn decode_sel_row(&self, is_next: bool, id: u32, dst: &mut [f32; RANK]) {
        if let Some(ref sl) = self.shortlist_vocab {
            let t = id as usize;
            if t < sl.t2s.len() {
                let slot = sl.t2s[t] as usize;
                if slot < sl.sel_cache_cap {
                    let src = if is_next { &sl.sel_next } else { &sl.sel_prev };
                    let row = &src[slot * RANK..(slot + 1) * RANK];
                    for (o, &h) in dst.iter_mut().zip(row) {
                        *o = f32::from_bits((h as u32) << 16);
                    }
                    return;
                }
            }
        }
        let base = if is_next { self.next } else { self.prev };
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
        ppr: usize,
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
        for (step, row) in pairs.chunks_exact(ppr).take(eff_steps).enumerate() {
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
        self.decode_sel_row(false, anchor, &mut pred_vec);
        let g0 = &gates[RANK..2 * RANK];
        for r in 0..RANK {
            q_mat[0][r] = pred_vec[r] * g0[r];
        }
        for k in 0..TOP_K {
            self.decode_sel_row(true, cand_ids[0][k], &mut succ_vec);
            dp[0][k] = cand_vals[0][k] + dot256(&q_mat[0], &succ_vec);
        }

        // Steps 1..eff_steps: exact `16 x 16` Viterbi DP!
        for step in 1..eff_steps {
            let g_row = &gates[(1 + step) * RANK..(2 + step) * RANK];
            for p in 0..TOP_K {
                self.decode_sel_row(false, cand_ids[step - 1][p], &mut pred_vec);
                for r in 0..RANK {
                    q_mat[p][r] = pred_vec[r] * g_row[r];
                }
            }
            for k in 0..TOP_K {
                self.decode_sel_row(true, cand_ids[step][k], &mut succ_vec);
                let unary = cand_vals[step][k];
                let mut best_tot = f32::NEG_INFINITY;
                let mut best_p = 0u8;
                for p in 0..TOP_K {
                    let dot = dot256(&q_mat[p], &succ_vec);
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
                self.decode_sel_row(false, prev_tok, &mut pred_vec);
                let g_row = &gates[(1 + step) * RANK..(2 + step) * RANK];
                for r in 0..RANK {
                    q_mat[0][r] = pred_vec[r] * g_row[r];
                }
                let mut step_scores = [0.0f32; TOP_K];
                let mut s_best = f32::NEG_INFINITY;
                for k in 0..TOP_K {
                    self.decode_sel_row(true, cand_ids[step][k], &mut succ_vec);
                    let sc = cand_vals[step][k] + dot256(&q_mat[0], &succ_vec);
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tree_select(
        &self,
        anchor: u32,
        draft_n: usize,
        tree_size: usize,
        ppr: usize,
        gates: &[f32],
        pairs: &[[f32; 2]],
        cfg: &TreeConfig,
    ) -> DraftTree {
        let eff_steps = draft_n.saturating_sub(1).min(MAX_STEPS);
        let mut cand_ids = [[u32::MAX; TOP_K]; MAX_STEPS];
        let mut unary_vals = [[f32::NEG_INFINITY; TOP_K]; MAX_STEPS];
        for (step, row) in pairs.chunks_exact(ppr).take(eff_steps).enumerate() {
            let top = top16_checked(row);
            for (k, slot) in top.iter().enumerate() {
                let Some(idx) = *slot else {
                    continue;
                };
                let [val, raw_tok] = row[idx];
                unary_vals[step][k] = val;
                cand_ids[step][k] = self.map_shortlist_id(raw_tok as u32);
            }
        }

        let mut trans_edges = [[[0.0f32; TOP_K]; TOP_K]; MAX_STEPS];
        let mut pred_vec = [0.0f32; RANK];
        let mut succ_vec = [0.0f32; RANK];
        let mut q_mat = [[0.0f32; RANK]; TOP_K];

        if eff_steps > 0 {
            self.decode_sel_row(false, anchor.min(V - 1), &mut pred_vec);
            let g0 = &gates[RANK..2 * RANK];
            for r in 0..RANK {
                q_mat[0][r] = pred_vec[r] * g0[r];
            }
            for k in 0..TOP_K {
                let cid = cand_ids[0][k];
                if cid >= V {
                    continue;
                }
                self.decode_sel_row(true, cid, &mut succ_vec);
                trans_edges[0][0][k] = dot256(&q_mat[0], &succ_vec);
            }
        }

        for step in 1..eff_steps {
            let g_row = &gates[(1 + step) * RANK..(2 + step) * RANK];
            for p in 0..TOP_K {
                let pid = cand_ids[step - 1][p];
                if pid >= V {
                    q_mat[p].fill(0.0);
                    continue;
                }
                self.decode_sel_row(false, pid, &mut pred_vec);
                for r in 0..RANK {
                    q_mat[p][r] = pred_vec[r] * g_row[r];
                }
            }
            for k in 0..TOP_K {
                let cid = cand_ids[step][k];
                if cid >= V {
                    continue;
                }
                self.decode_sel_row(true, cid, &mut succ_vec);
                for p in 0..TOP_K {
                    if cand_ids[step - 1][p] >= V {
                        continue;
                    }
                    trans_edges[step][p][k] = dot256(&q_mat[p], &succ_vec);
                }
            }
        }

        build_calibrated_tree(
            anchor,
            tree_size,
            V,
            &cand_ids[..eff_steps],
            &unary_vals[..eff_steps],
            &trans_edges[..eff_steps],
            cfg,
        )
    }
}

#[inline]
fn dot256(a: &[f32; RANK], b: &[f32; RANK]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i < RANK {
        s0 = a[i].mul_add(b[i], s0);
        s1 = a[i + 1].mul_add(b[i + 1], s1);
        s2 = a[i + 2].mul_add(b[i + 2], s2);
        s3 = a[i + 3].mul_add(b[i + 3], s3);
        i += 4;
    }
    (s0 + s1) + (s2 + s3)
}

// Merge the sorted partition winners, keeping earlier IDs on ties.
fn top16(pairs: &[[f32; 2]]) -> [usize; 16] {
    let mut ids = [0; 16];
    for (dst, src) in ids.iter_mut().zip(top16_checked(pairs)) {
        if let Some(i) = src {
            *dst = i;
        }
    }
    ids
}

fn top16_checked(pairs: &[[f32; 2]]) -> [Option<usize>; TOP_K] {
    let mut ids = [None; TOP_K];
    let mut values = [f32::NEG_INFINITY; TOP_K];
    for (id, &[score, _]) in pairs.iter().enumerate() {
        if !score.is_finite() || score <= values[TOP_K - 1] {
            continue;
        }
        let mut j = TOP_K - 1;
        while j > 0 && score > values[j - 1] {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
            j -= 1;
        }
        values[j] = score;
        ids[j] = Some(id);
    }
    ids
}

fn tree_round_sizes(
    fixed_size: Option<usize>,
    width: usize,
    left: usize,
    max_ver_rows: usize,
    max_ctx_n: usize,
) -> (usize, usize) {
    // Cap req_tree to `left` (not `left + 1`) because a depth-(n-1) chain emits up to `n` tokens.
    let req_tree = fixed_size
        .unwrap_or(width + 1)
        .min(left)
        .min(max_ver_rows)
        .min(MAX_TREE_NODES)
        .min(max_ctx_n)
        .max(2);
    // Cap draft_n to `max_ctx_n` so OP 9 never wraps the draft KV ring onto live prefix slot 0.
    let draft_n = if req_tree <= 8 { 8 } else { 16 }.min(max_ctx_n).max(2);
    (req_tree, draft_n)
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
        batch_pipe: None,
        tiled: None,
        q4ku: None,
        bf16_nax: None,
        fused_ffn_prefill: None,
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
        SampleCfg { temp: 0.3, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 },
        SampleCfg { temp: 0.8, top_k: 6, top_p: 0.90, min_p: 0.05, presence_penalty: 0.0 },
        SampleCfg { temp: 1.2, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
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
        let greedy_like = SampleCfg { temp: 1e-4, top_k: 1, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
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

pub(super) fn verify_tree_greedy(
    tree: &DraftTree,
    mut target: impl FnMut(usize) -> Result<u32>,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<usize>, usize, usize, u32, bool)> {
    anyhow::ensure!(!tree.tokens.is_empty(), "empty verification tree");
    let mut cur = 0usize;
    let mut path = Vec::with_capacity(tree.tokens.len());
    path.push(0);
    let mut accepted = 0usize;
    loop {
        let token = target(cur)?;
        let next_child = (1..tree.tokens.len())
            .find(|&c| tree.parents[c] == cur as i32 && tree.tokens[c] == token);
        let stop = !sink(token);
        if let Some(child) = next_child {
            accepted += 1;
            if stop {
                let emitted = path.len();
                return Ok((path, emitted, accepted, token, true));
            }
            path.push(child);
            cur = child;
        } else {
            let emitted = path.len();
            return Ok((path, emitted, accepted, token, stop));
        }
    }
}

fn verify_prefix_sampled_top64(
    block: &[u32],
    top64: &[TopPair],
    cfg: &SampleCfg,
    rng: &mut Rng,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(usize, usize, u32, bool)> {
    anyhow::ensure!(
        !block.is_empty() && top64.len() >= block.len() * TOP64,
        "empty or undersized top64 verification block"
    );
    let mut row_pairs = [(0.0f32, 0u32); TOP64];
    for i in 0..block.len() {
        for (dst, src) in row_pairs.iter_mut().zip(&top64[i * TOP64..(i + 1) * TOP64]) {
            *dst = (src.val, src.id);
        }
        let token = sample::sample_from_top_k(&row_pairs, cfg, rng);
        let matched = block.get(i + 1) == Some(&token);
        let stop = !sink(token);
        if !matched || stop {
            return Ok((i + 1, i + usize::from(matched), token, stop));
        }
    }
    unreachable!()
}

pub(super) fn verify_tree_sampled_top64(
    tree: &DraftTree,
    top64: &[TopPair],
    cfg: &SampleCfg,
    rng: &mut Rng,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<usize>, usize, usize, u32, bool)> {
    anyhow::ensure!(
        !tree.tokens.is_empty() && top64.len() >= tree.tokens.len() * TOP64,
        "empty or undersized top64 verification tree"
    );
    let mut cur = 0usize;
    let mut path = Vec::with_capacity(tree.tokens.len());
    path.push(0);
    let mut accepted = 0usize;
    let mut row_pairs = [(0.0f32, 0u32); TOP64];
    loop {
        for (dst, src) in row_pairs.iter_mut().zip(&top64[cur * TOP64..(cur + 1) * TOP64]) {
            *dst = (src.val, src.id);
        }
        let token = sample::sample_from_top_k(&row_pairs, cfg, rng);
        let next_child = (1..tree.tokens.len())
            .find(|&c| tree.parents[c] == cur as i32 && tree.tokens[c] == token);
        let stop = !sink(token);
        if let Some(child) = next_child {
            accepted += 1;
            if stop {
                let emitted = path.len();
                return Ok((path, emitted, accepted, token, true));
            }
            path.push(child);
            cur = child;
        } else {
            let emitted = path.len();
            return Ok((path, emitted, accepted, token, stop));
        }
    }
}

#[cfg(test)]
pub(super) fn verify_tree_sampled(
    tree: &DraftTree,
    logits_buf: &mut [f32],
    vocab: usize,
    scale: f32,
    cap: f32,
    cfg: &SampleCfg,
    rng: &mut Rng,
    sink: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<usize>, usize, usize, u32, bool)> {
    anyhow::ensure!(!tree.tokens.is_empty(), "empty verification tree");
    let mut cur = 0usize;
    let mut path = Vec::with_capacity(tree.tokens.len());
    path.push(0);
    let mut accepted = 0usize;
    loop {
        let row = &mut logits_buf[cur * vocab..(cur + 1) * vocab];
        if scale != 1.0 || cap > 0.0 {
            for x in row.iter_mut() {
                let mut v = *x * scale;
                if cap > 0.0 {
                    v = cap * (v / cap).clamp(-10.0, 10.0).tanh();
                }
                *x = v;
            }
        }
        // Sample only along the accepted path for exact RNG-for-RNG parity with plain decode.
        let token = sample::sample(row, cfg, rng);
        let next_child = (1..tree.tokens.len())
            .find(|&c| tree.parents[c] == cur as i32 && tree.tokens[c] == token);
        let stop = !sink(token);
        if let Some(child) = next_child {
            accepted += 1;
            if stop {
                let emitted = path.len();
                return Ok((path, emitted, accepted, token, true));
            }
            path.push(child);
            cur = child;
        } else {
            let emitted = path.len();
            return Ok((path, emitted, accepted, token, stop));
        }
    }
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

#[test]
fn tree_config_parses_gb10_and_pr78331_knobs() {
    let def = TreeConfig::parse(None, None, None, None, None, None);
    assert!(def.enabled && def.fixed_size.is_none());
    assert!((def.inv_temp - 0.65).abs() < 1e-6);
    assert_eq!((def.beta0, def.beta_deep, def.gamma), (1.0, 1.0, 1.0));

    let off = TreeConfig::parse(Some("0"), None, None, None, None, None);
    assert!(!off.enabled);

    let pr = TreeConfig::parse(Some("32"), None, Some("1.5"), Some("0.0"), Some("0.5"), Some("0.9"));
    assert!(pr.enabled && pr.fixed_size == Some(32));
    assert!((pr.inv_temp - 1.0 / 1.5).abs() < 1e-6);
    assert_eq!((pr.beta0, pr.beta_deep, pr.gamma), (0.0, 0.5, 0.9));

    // TREE_TEMP takes precedence over TREE_TAU when both are set.
    let both = TreeConfig::parse(Some("16"), Some("0.5"), Some("1.5"), None, None, None);
    assert!((both.inv_temp - 0.5).abs() < 1e-6);
}

#[test]
fn tree_round_sizes_never_exceed_left_or_remaining_ctx() {
    // Finding 1: fixed_size=16 with left=2 must cap req_tree to left (2), never left+1 (3),
    // otherwise a full chain match emits 3 tokens and underflows `left -= emitted`.
    let (req_tree, draft_n) = tree_round_sizes(Some(16), 15, 2, 64, 100);
    assert_eq!(req_tree, 2);
    assert_eq!(draft_n, 8);

    // Finding 2: near ctx boundary (max_ctx_n=4), draft_n must ALSO be <= max_ctx_n
    // so OP 9 never wraps the draft KV ring onto live prefix slot 0.
    let (req_tree2, draft_n2) = tree_round_sizes(Some(16), 15, 20, 64, 4);
    assert_eq!(req_tree2, 4);
    assert_eq!(draft_n2, 4);

    // Normal Tree-32 room uses draft_n=16, req_tree=32.
    let (req_tree3, draft_n3) = tree_round_sizes(Some(32), 7, 100, 64, 500);
    assert_eq!(req_tree3, 32);
    assert_eq!(draft_n3, 16);
}

#[test]
fn top16_checked_does_not_duplicate_slot_zero_when_sparse() {
    let mut row = [[f32::NEG_INFINITY, 0.0]; 32];
    row[0] = [5.0, 42.0];
    row[1] = [4.0, 43.0];
    row[2] = [3.0, 44.0];
    let top = top16_checked(&row);
    assert_eq!(top[0], Some(0));
    assert_eq!(top[1], Some(1));
    assert_eq!(top[2], Some(2));
    for slot in &top[3..] {
        assert_eq!(*slot, None, "unfilled top16 slot must be None, not duplicate slot 0");
    }
}

#[test]
fn beta_zero_ignores_nonfinite_transition_edges() {
    let mut cand_ids = vec![[u32::MAX; TOP_K]; 1];
    let mut unary = vec![[f32::NEG_INFINITY; TOP_K]; 1];
    let mut trans = vec![[[f32::INFINITY; TOP_K]; TOP_K]; 1];
    cand_ids[0][0] = 10;
    cand_ids[0][1] = 11;
    unary[0][0] = 3.0;
    unary[0][1] = 2.0;
    trans[0][0][1] = f32::NAN;
    let cfg = TreeConfig {
        enabled: true,
        fixed_size: None,
        inv_temp: 1.0,
        beta0: 0.0,
        beta_deep: 0.0,
        gamma: 1.0,
    };
    let tree = build_calibrated_tree(7, 3, 100, &cand_ids, &unary, &trans, &cfg);
    assert_eq!(tree.tokens[1], 10);
    assert_eq!(tree.tokens[2], 11);
    assert_eq!(tree.parents[1], 0);
    assert_eq!(tree.parents[2], 0);
}

#[test]
fn calibrated_tree_matches_pr78331_and_respects_beta_zero() {
    let mut cand_ids = vec![[0u32; TOP_K]; 4];
    let mut unary = vec![[f32::NEG_INFINITY; TOP_K]; 4];
    let mut trans = vec![[[0.0f32; TOP_K]; TOP_K]; 4];
    for step in 0..4 {
        for c in 0..TOP_K {
            cand_ids[step][c] = (100 + step * 32 + c) as u32;
            unary[step][c] = -10.0 - c as f32;
        }
    }
    // Step 0: two nearly tied candidates (0 and 1) so tree branches at root.
    unary[0][0] = 4.0;
    unary[0][1] = 3.9;
    // Strong negative transition on cand 0 and strong positive on cand 2 to test beta0=0 vs beta0=1.
    trans[0][0][0] = -8.0;
    trans[0][0][2] = 20.0;
    // Step 1: high-confidence continuations from p=0 and p=1.
    unary[1][0] = 5.0;
    unary[1][1] = 4.5;
    trans[1][0][0] = 2.0;
    trans[1][1][1] = 2.0;
    // Exact tie at step 0 with beta0 = 0.0 -> lower cand_id wins!
    unary[0][0] = 4.0;
    unary[0][1] = 4.0;
    cand_ids[0][0] = 50;
    cand_ids[0][1] = 40; // smaller token ID must win exact score tie

    let cfg_beta0_zero = TreeConfig {
        enabled: true,
        fixed_size: None,
        inv_temp: 1.0 / 1.5,
        beta0: 0.0,
        beta_deep: 0.5,
        gamma: 1.0,
    };
    let t16 = build_calibrated_tree(7, 16, 1000, &cand_ids, &unary, &trans, &cfg_beta0_zero);
    assert_eq!(t16.tokens.len(), 16);
    assert_eq!(t16.tokens[0], 7);
    assert_eq!(t16.parents[0], -1);
    assert_eq!(t16.depths[0], 0);
    assert_eq!(t16.anc_masks[0], 1);
    // With beta0 = 0.0, trans[0][0][2]=+8 is ignored, and exact tie between 50 and 40 picks 40 first!
    assert_eq!(t16.tokens[1], 40);
    assert_eq!(t16.parents[1], 0);
    // Both root children (40 and 50) appear at depth 1 before low-prob deeper nodes.
    assert!(t16.tokens[1..=3].contains(&50));
    assert_eq!(t16.parents[t16.tokens.iter().position(|&x| x == 50).unwrap()], 0);

    // With beta0 = 1.0, trans[0][0][2]=+8 makes cand_ids[0][2]=102 win step 1!
    let cfg_beta0_one = TreeConfig { beta0: 1.0, ..cfg_beta0_zero };
    let t_b1 = build_calibrated_tree(7, 8, 1000, &cand_ids, &unary, &trans, &cfg_beta0_one);
    assert_eq!(t_b1.tokens[1], cand_ids[0][2]);

    // Prefix optimality: truncating Tree-16 to 8 nodes matches building Tree-8 directly!
    let mut t16_trunc = t16.clone();
    t16_trunc.truncate(8);
    let t8 = build_calibrated_tree(7, 8, 1000, &cand_ids, &unary, &trans, &cfg_beta0_zero);
    assert_eq!(t16_trunc.tokens, t8.tokens);
    assert_eq!(t16_trunc.parents, t8.parents);
    assert_eq!(t16_trunc.depths, t8.depths);
    assert_eq!(t16_trunc.anc_masks, t8.anc_masks);

    // Gamma < 1.0 favors shallower depth-1 expansion over deeper chain.
    let mut u_chain = vec![[-100.0f32; TOP_K]; 3];
    u_chain[0][0] = 2.0;
    u_chain[0][1] = 1.2;
    u_chain[1][0] = 10.0; // almost 1.0 transition prob from child 0
    let zero_tr = vec![[[0.0f32; TOP_K]; TOP_K]; 3];
    let cfg_deep = TreeConfig { inv_temp: 1.0, gamma: 1.0, ..cfg_beta0_zero };
    let cfg_wide = TreeConfig { inv_temp: 1.0, gamma: 0.4, ..cfg_beta0_zero };
    let t_deep = build_calibrated_tree(7, 3, 1000, &cand_ids[..3], &u_chain, &zero_tr, &cfg_deep);
    let t_wide = build_calibrated_tree(7, 3, 1000, &cand_ids[..3], &u_chain, &zero_tr, &cfg_wide);
    assert_eq!(t_deep.parents[2], 1, "gamma=1 expands depth 2 first");
    assert_eq!(t_wide.parents[2], 0, "gamma=0.4 favors depth-1 sibling");

    // Tree-32 sets bit 31 cleanly in u32 anc_masks.
    let t32 = build_calibrated_tree(7, 32, 1000, &cand_ids, &unary, &trans, &cfg_beta0_zero);
    assert_eq!(t32.tokens.len(), 32);
    assert_ne!(t32.anc_masks[31] & (1u32 << 31), 0);
    assert_ne!(t32.anc_masks[31] & 1u32, 0);
}

#[test]
fn calibrated_tree_handles_unused_slots_safely() -> Result<()> {
    let mut cand_ids = vec![[u32::MAX; TOP_K]; 2];
    let mut unary = vec![[f32::NAN; TOP_K]; 2];
    let trans = vec![[[0.0f32; TOP_K]; TOP_K]; 2];
    // Only 2 valid candidates at step 0, 1 valid candidate at step 1 -> at most 3 edges.
    cand_ids[0][0] = 10;
    cand_ids[0][1] = 11;
    unary[0][0] = 2.0;
    unary[0][1] = 1.0;
    cand_ids[1][0] = 12;
    unary[1][0] = 3.0;
    let cfg = TreeConfig {
        enabled: true,
        fixed_size: None,
        inv_temp: 0.65,
        beta0: 1.0,
        beta_deep: 1.0,
        gamma: 1.0,
    };
    let anchor = 7u32;
    let tree = build_calibrated_tree(anchor, 8, 100, &cand_ids, &unary, &trans, &cfg);
    assert_eq!(tree.tokens.len(), 8);
    // Slots 5..8 (only 4 valid edges: 2 at depth 1 + 2 at depth 2) must be unused sentinels.
    for s in 5..8 {
        assert_eq!(tree.parents[s], UNUSED_TREE_PARENT);
        assert_eq!(tree.depths[s], 1);
        assert_eq!(tree.tokens[s], anchor);
        assert_eq!(tree.anc_masks[s], 1u32 | (1u32 << s));
        assert_eq!(tree.node_probs[s], 0.0);
    }
    // Even if target predicts `anchor`, unused slots must NEVER be accepted as children of root.
    let mut seen = Vec::new();
    let (path, emitted, accepted, last, stop) =
        verify_tree_greedy(&tree, |_| Ok(anchor), &mut |tok| {
            seen.push(tok);
            true
        })?;
    assert_eq!(path, vec![0]);
    assert_eq!((emitted, accepted, last, stop), (1, 0, anchor, false));
    assert_eq!(seen, vec![anchor]);
    Ok(())
}

#[test]
fn verify_tree_greedy_walks_branch_and_stops_cleanly() -> Result<()> {
    let tree = DraftTree {
        tokens: vec![1, 10, 20, 11, 21],
        parents: vec![-1, 0, 0, 1, 2],
        depths: vec![0, 1, 1, 2, 2],
        anc_masks: vec![1, 3, 5, 11, 21],
        node_probs: vec![1.0, 0.5, 0.4, 0.3, 0.2],
    };
    // Target predicts 20 at root 0 -> follows child 2; predicts 21 at node 2 -> follows child 4; predicts 99 at node 4.
    let targets = [20u32, 999, 21, 999, 99];
    let mut seen = Vec::new();
    let (path, emitted, accepted, last, stop) =
        verify_tree_greedy(&tree, |row| Ok(targets[row]), &mut |tok| {
            seen.push(tok);
            true
        })?;
    assert_eq!(path, vec![0, 2, 4]);
    assert_eq!((emitted, accepted, last, stop), (3, 2, 99, false));
    assert_eq!(seen, vec![20, 21, 99]);

    // Early stop after 2 emitted tokens keeps path [0, 2] and stop = true.
    let mut seen2 = Vec::new();
    let (path2, emitted2, accepted2, last2, stop2) =
        verify_tree_greedy(&tree, |row| Ok(targets[row]), &mut |tok| {
            seen2.push(tok);
            seen2.len() < 2
        })?;
    assert_eq!(path2, vec![0, 2]);
    assert_eq!((emitted2, accepted2, last2, stop2), (2, 2, 21, true));
    assert_eq!(seen2, vec![20, 21]);
    Ok(())
}

#[test]
fn verify_tree_sampled_matches_plain_rng_for_rng() -> Result<()> {
    let vocab = 8usize;
    let cfg = SampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
    let (scale, cap) = (0.8f32, 20.0f32);
    let rows = [
        [2.5f32, 2.3, 1.9, 1.2, 0.4, -0.5, -1.0, -2.0], // root 0
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],       // child 1 (unvisited)
        [1.1, 2.6, 2.2, 1.4, 0.3, -0.2, -1.1, -1.8],    // child 2
        [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],       // child 3 (unvisited)
        [-0.5, 1.5, 2.1, 2.4, 0.7, 0.1, -0.8, -1.5],    // child 4 (child of 2)
    ];
    let scale_row = |r: &[f32; 8]| -> [f32; 8] {
        r.map(|x| {
            let v = x * scale;
            cap * (v / cap).clamp(-10.0, 10.0).tanh()
        })
    };
    for seed in [42u64, 1337, 9999] {
        // Compute what plain sequential sampling would draw along path 0 -> child 2 -> child 4.
        let mut rng_ref = Rng::new(seed);
        let t0 = sample::sample(&scale_row(&rows[0]), &cfg, &mut rng_ref);
        let t1 = sample::sample(&scale_row(&rows[2]), &cfg, &mut rng_ref);
        let t2 = sample::sample(&scale_row(&rows[4]), &cfg, &mut rng_ref);
        let tree = DraftTree {
            tokens: vec![0, (t0 + 1) % vocab as u32, t0, (t1 + 1) % vocab as u32, t1],
            parents: vec![-1, 0, 0, 1, 2],
            depths: vec![0, 1, 1, 2, 2],
            anc_masks: vec![1, 3, 5, 11, 21],
            node_probs: vec![1.0, 0.5, 0.4, 0.3, 0.2],
        };
        let mut flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        let mut rng_tree = Rng::new(seed);
        let mut got = Vec::new();
        let (path, emitted, accepted, last, stop) = verify_tree_sampled(
            &tree,
            &mut flat,
            vocab,
            scale,
            cap,
            &cfg,
            &mut rng_tree,
            &mut |tok| {
                got.push(tok);
                true
            },
        )?;
        assert_eq!(path, vec![0, 2, 4]);
        assert_eq!((emitted, accepted, last, stop), (3, 2, t2, false));
        assert_eq!(got, vec![t0, t1, t2]);
        assert_eq!(rng_tree.next_f64().to_bits(), rng_ref.next_f64().to_bits());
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
    window: std::collections::VecDeque<(Duration, usize)>,
    pause: usize,
    misses: u32,
    fast_verify: bool,
    seeded: bool,
}

impl DraftPacer {
    const FAST_WINDOW: usize = 8;

    fn for_engine(fast_verify: bool, seeded_plain: Option<Duration>) -> Self {
        let mut p = Self {
            fast_verify,
            ..Self::default()
        };
        if fast_verify {
            if let Some(plain) = seeded_plain {
                p.plain = Some(plain);
                p.samples = 3;
                p.seeded = true;
            }
        }
        p
    }

    fn default_width(&self) -> usize {
        if self.fast_verify { 15 } else { 7 }
    }

    fn ready(&self, left: usize) -> bool {
        self.samples >= 3
            && self.pause == 0
            && (left >= 16 || self.previous.is_some() || !self.window.is_empty())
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
        if self.fast_verify {
            let Some(plain) = self.plain else {
                return self.default_width();
            };
            if self.window.len() == Self::FAST_WINDOW {
                self.window.pop_front();
            }
            self.window.push_back((elapsed, emitted));
            if self.window.len() < Self::FAST_WINDOW {
                return 15;
            }
            let win_time: Duration = self.window.iter().map(|(d, _)| *d).sum();
            let win_emitted: usize = self.window.iter().map(|(_, c)| *c).sum();
            let budget = plain.saturating_mul(win_emitted as u32);
            if win_time >= budget {
                self.pause = 24 << self.misses.min(1);
                self.misses = self.misses.saturating_add(1);
                self.window.clear();
                self.plain = None;
                self.samples = 0;
                self.seeded = false;
            } else {
                self.misses = 0;
            }
            return 15;
        }
        let Some((last, count)) = self.previous.replace((elapsed, emitted)) else {
            return self.default_width();
        };
        // A forced repetitive round can run without a baseline; keep the width
        // rather than comparing against a plain step that was never timed.
        let Some(plain) = self.plain else {
            return self.default_width();
        };
        let budget = plain * (count + emitted) as u32;
        if elapsed + last >= budget {
            self.pause = 48 << self.misses.min(2);
            self.misses += 1;
            self.previous = None;
            self.plain = None;
            self.samples = 0;
            self.default_width()
        } else {
            self.misses = 0;
            if emitted >= 6 && count >= 6 {
                15
            } else {
                7
            }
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

#[test]
fn fast_verify_pacer_tolerates_two_zero_rounds_and_pauses_on_sustained_miss() {
    let ms = Duration::from_millis;
    // Seeded fast_verify pacer starts ready immediately without 3 warmup plain steps.
    let mut p = DraftPacer::for_engine(true, Some(ms(52)));
    assert!(p.ready(100));
    assert!(!p.wait(false, 100));

    // Six normal rounds (3 emitted in 70ms) followed by TWO 0/15 rounds (1 emitted in 70ms):
    // 8-round total = 560ms vs budget 52ms * (6*3 + 2*1 = 20) = 1040ms -> must NOT pause!
    for _ in 0..6 {
        assert_eq!(p.observe_round(ms(70), 3), 15);
    }
    for _ in 0..2 {
        assert_eq!(p.observe_round(ms(70), 1), 15);
        assert_eq!(p.pause, 0, "two 0/15 rounds in a healthy stream must not pause fast_verify");
    }

    // Sustained 8 consecutive losing rounds (1 emitted in 70ms vs plain 52ms) MUST pause for 24 tokens.
    let mut q = DraftPacer::for_engine(true, Some(ms(52)));
    for r in 0..7 {
        assert_eq!(q.observe_round(ms(70), 1), 15);
        assert_eq!(q.pause, 0, "should not pause before 8-round window fills (round {r})");
    }
    assert_eq!(q.observe_round(ms(70), 1), 15);
    assert_eq!(q.pause, 24);
    assert!(!q.ready(100));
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
        Self::open_opts_slots(g, ctx, path, n, auto_discovered, 1)
    }

    pub fn open_opts_slots(
        g: &Gguf,
        ctx: u32,
        path: Option<&Path>,
        n: usize,
        auto_discovered: bool,
        slots: usize,
    ) -> Result<(Gpu, Self)> {
        let extra_slots_bytes = if slots > 1 {
            let extra = (slots - 1) as u64;
            let swa_ring = u64::from(ctx.min(WINDOW + CHUNK));
            let row_b: u64 = if kv_q8_enabled() { 2 * 68 * 4 } else { 2 * 128 * 4 };
            extra * (39 * swa_ring + 13 * u64::from(ctx.min(4096))) * row_b
                + if path.is_some() && n != 0 { extra * 5 * swa_ring * 1024 * 4 } else { 0 }
        } else {
            0
        };
        let Some(path) = path.filter(|_| n != 0) else {
            ensure!(
                n == 0 || n == usize::MAX,
                "Glimmer --n-draft requires --draft <assistant.gguf>"
            );
            let gpu = device_for(g, ctx, extra_slots_bytes)?;
            let model = Self::build_with_slots(g, &gpu, ctx, None, slots)?;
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
        let gpu = device_for(g, ctx, bytes + (scratch_mib << 20) + extra_slots_bytes)?;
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
        let model = Self::build_with_slots(g, &gpu, ctx, Some((&dg, n)), slots)?;
        let width = if auto {
            "adaptive 7/15".to_owned()
        } else {
            n.to_string()
        };
        let sl_note = match model.draft.as_ref().and_then(|d| d.shortlist_vocab.as_ref()) {
            Some(sl) => format!("shortlist={}", sl.s2t.len()),
            None => format!("vocab={V}"),
        };
        let tree_cfg = TreeConfig::from_env();
        let mode_note = if tree_cfg.enabled {
            match tree_cfg.fixed_size {
                Some(sz) => format!("calibrated Tree-{sz}"),
                None => "calibrated tree".to_owned(),
            }
        } else {
            "Viterbi DP".to_owned()
        };
        eprintln!(
            "Glimmer DFlash-2: {width} proposals ({sl_note}, {mode_note}), {} MiB assistant, greedy & sampled",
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

    fn run_draft_propose_gpu(
        &mut self,
        gpu: &Gpu,
        anchor: u32,
        n: usize,
    ) -> Result<(Vec<f32>, Vec<[f32; 2]>, usize)> {
        if let Some(ref mut d) = self.draft {
            d.flush_shortlist_reset(gpu, &self.buffers, self.head_buf)?;
        }
        let d = self.draft.as_ref().unwrap();
        let mut block = vec![MASK; n];
        block[0] = anchor;
        let mut inputs = vec![0.; self.hidden * n];
        let bytes = self.hidden / self.emb_type.block_elems() as usize
            * self.emb_type.block_bytes() as usize;
        let emb_data = self.emb_slice();
        for (&id, row) in block
            .iter()
            .take(2)
            .zip(inputs.chunks_exact_mut(self.hidden))
        {
            let start = id as usize * bytes;
            quant::dequant_row(self.emb_type, &emb_data[start..start + bytes], row);
        }
        for i in 2..n {
            inputs.copy_within(self.hidden..2 * self.hidden, i * self.hidden);
        }
        let pos = self.history.len();
        gpu.write_buf(
            &self.buffers[0],
            bytemuck::cast_slice(&[pos as u32, n as u32, 0, 0]),
        )?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
        let resident = self.decode.len() == 1;
        if let (true, true) = (resident, n == 8 || n == 16) {
            if let Some(cmds) = d.propose_cmds.as_ref() {
                gpu.submit_recorded(&cmds[usize::from(n == 16)])?;
            } else {
                let mut items = Vec::with_capacity(128);
                for layer in &d.layers {
                    push_draft_steps(layer, n as u32, &mut items);
                }
                push_draft_steps(&d.output, n as u32, &mut items);
                push_draft_steps(&d.propose_head, n as u32, &mut items);
                items.push(d.shortlist_step.item(n as u32));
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
            let mut items = Vec::with_capacity(128);
            for layer in layers {
                push_draft_steps(layer, n as u32, &mut items);
            }
            push_draft_steps(&d.output, n as u32, &mut items);
            push_draft_steps(&d.propose_head, n as u32, &mut items);
            items.push(d.shortlist_step.item(n as u32));
            gpu.run_items(&items, 1)?;
        }
        // Draft layers write `n` noise KV rows into Draft SWA rings at [pos..pos+n);
        // advance `oldest` so a later rewind cannot read overwritten Draft SWA slots.
        self.oldest = self
            .oldest
            .max((pos + n).saturating_sub(self.swa_ring as usize));
        let ppr = d.pairs_per_row;
        let mut gates = vec![0f32; n * RANK];
        gpu.read_buf(&self.buffers[d.gate], bytemuck::cast_slice_mut(&mut gates))?;
        let mut pairs = vec![[0f32; 2]; (n - 1) * ppr];
        gpu.read_buf(&self.buffers[d.pairs], bytemuck::cast_slice_mut(&mut pairs))?;
        Ok((gates, pairs, ppr))
    }

    fn propose_viterbi(
        &mut self,
        gpu: &Gpu,
        anchor: u32,
        n: usize,
        out_probs: Option<&mut Vec<f32>>,
    ) -> Result<Vec<u32>> {
        let (gates, pairs, ppr) = self.run_draft_propose_gpu(gpu, anchor, n)?;
        let d = self.draft.as_ref().unwrap();
        Ok(d.viterbi_select(anchor, n, ppr, &gates, &pairs, out_probs))
    }

    fn propose_tree(
        &mut self,
        gpu: &Gpu,
        anchor: u32,
        draft_n: usize,
        tree_size: usize,
        cfg: &TreeConfig,
    ) -> Result<DraftTree> {
        let (gates, pairs, ppr) = self.run_draft_propose_gpu(gpu, anchor, draft_n)?;
        let d = self.draft.as_ref().unwrap();
        Ok(d.tree_select(anchor, draft_n, tree_size, ppr, &gates, &pairs, cfg))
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
        let mut width = if adaptive {
            if self.q4ku_active { 15 } else { 7 }
        } else {
            limit
        };
        let profile = std::env::var_os("LUNATIC_DFLASH_PROFILE").is_some();
        // Default timed prose/code trial in adaptive mode (`LUNATIC_GLIMMER_PROSE=0` opts out to repetitive-only).
        let prose_disabled = std::env::var("LUNATIC_GLIMMER_PROSE").as_deref() == Ok("0");
        let probe = adaptive && count >= 24 && !prose_disabled;
        let is_sampled = sampled_cfg.is_some();
        let is_long_split = output_start >= 256 && !(is_sampled && self.kv_q8);
        let seeded_plain = self.cached_plain.and_then(|(cpos, csamp, csplit, cdur)| {
            (csamp == is_sampled && csplit == is_long_split && cpos.abs_diff(output_start) < 2048)
                .then_some(cdur)
        });
        let mut pacer = probe.then(|| DraftPacer::for_engine(self.q4ku_active, seeded_plain));
        let (cost8_ratio, cost16_ratio) = if self.q4ku_active { (1.05f32, 1.12f32) } else { (2.38f32, 4.06f32) };

        let max_ver_rows = ((self.buffers[2].size as usize) / ((V as usize) * 4)).min(self.chunk as usize);
        let mut burst = (left >= 4 && max_ver_rows >= 8)
            .then(|| ShadowBurstDrafter::new(&self.history, prediction, views));
        let mut copy_width = 16usize.min(max_ver_rows);
        let mut copy_cooldown: usize = 0;
        let mut top64_buf = vec![TopPair::default(); (CHUNK as usize) * TOP64];
        let mut step_probs = Vec::with_capacity(MAX_STEPS);
        let mut ewma_emp_acc = 4.0f32;
        let mut ewma_pred_acc = 4.0f32;
        let dyn_verify = std::env::var("LUNATIC_GLIMMER_DYN_VERIFY").as_deref() != Ok("0");
        let tree_cfg = TreeConfig::from_env();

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

            let max_ctx_n = self.ctx.saturating_sub(start);
            if !copying && (wait || left == 1 || max_ctx_n < 2) {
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
                    if !p.seeded && p.samples >= 3 {
                        if let Some(plain_d) = p.plain {
                            let cur_pos = self.history.len();
                            let cur_split = cur_pos >= 256 && !(is_sampled && self.kv_q8);
                            self.cached_plain = Some((cur_pos, is_sampled, cur_split, plain_d));
                        }
                    }
                }
                left -= 1;
                if !sink(anchor) {
                    break;
                }
                continue;
            }

            let mut pred_acc_this_round = 0.0f32;
            let mode = if sampled_cfg.is_some() {
                VerifyMode::sampled(self.kv_q8)
            } else {
                VerifyMode::Greedy
            };

            let (n, draft_time, emitted, accepted, last, stop, used_bp, tree_round) =
                if !copying && tree_cfg.enabled {
                    let (req_tree, draft_n) = tree_round_sizes(
                        tree_cfg.fixed_size,
                        width,
                        left,
                        max_ver_rows,
                        max_ctx_n,
                    );
                    let mut tree = self.propose_tree(gpu, anchor, draft_n, req_tree, &tree_cfg)?;
                    // Best-first prefix optimality: truncating Tree-16 to 8 yields the exact Tree-8.
                    if sampled_cfg.is_none()
                        && dyn_verify
                        && tree_cfg.fixed_size.is_none()
                        && tree.tokens.len() == 16
                    {
                        let alpha = (ewma_emp_acc / ewma_pred_acc.max(0.35)).clamp(0.65, 2.0);
                        let exp7: f32 = tree.node_probs[1..8].iter().sum();
                        let exp15: f32 = tree.node_probs[1..16].iter().sum();
                        if (1.0 + exp7 * alpha) / cost8_ratio >= (1.0 + exp15 * alpha) / cost16_ratio {
                            tree.truncate(8);
                            pred_acc_this_round = exp7;
                        } else {
                            pred_acc_this_round = exp15;
                        }
                    } else if tree.tokens.len() > 1 {
                        pred_acc_this_round = tree.node_probs[1..].iter().sum();
                    }
                    let n = tree.tokens.len();
                    let draft_time = begin.elapsed();
                    self.run_tree_verify(gpu, &tree, mode)?;
                    let (winners_buf, top64_buf_idx) = {
                        let d = self.draft.as_mut().unwrap();
                        d.rounds += 1;
                        d.proposed += n - 1;
                        (d.winners, d.top64)
                    };
                    let (path, emitted, accepted, last, stop) = if let Some(cfg) = sampled_cfg {
                        ensure!(n <= CHUNK as usize, "tree verify rows {n} exceed top64 cap {CHUNK}");
                        gpu.read_buf(
                            &self.buffers[top64_buf_idx],
                            bytemuck::cast_slice_mut(&mut top64_buf[..n * TOP64]),
                        )?;
                        verify_tree_sampled_top64(&tree, &top64_buf[..n * TOP64], cfg, &mut rng, sink)?
                    } else {
                        let mut winners = [0u32; MAX_TREE_NODES];
                        gpu.read_buf(
                            &self.buffers[winners_buf],
                            bytemuck::cast_slice_mut(&mut winners[..n]),
                        )?;
                        verify_tree_greedy(&tree, |i| Ok(winners[i]), sink)?
                    };
                    self.compact_tree_kv(gpu, start, &path, emitted)?;
                    for &p in &path[..emitted] {
                        self.history.push(tree.tokens[p]);
                    }
                    if let Some(bd) = &mut burst {
                        let acc_toks: Vec<u32> =
                            path[..emitted].iter().map(|&p| tree.tokens[p]).collect();
                        bd.push_committed(&acc_toks);
                    }
                    (n, draft_time, emitted, accepted, last, stop, None, true)
                } else {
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
                            let req_n = left.min(width + 1).min(max_ctx_n);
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
                            if sampled_cfg.is_none()
                                && dyn_verify
                                && b.len() == 16
                                && step_probs.len() == 15
                            {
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
                                if (1.0 + exp7) / cost8_ratio >= (1.0 + exp15) / cost16_ratio {
                                    b.truncate(8);
                                    pred_acc_this_round = exp7 / alpha.max(0.25);
                                } else {
                                    pred_acc_this_round = exp15 / alpha.max(0.25);
                                }
                            } else if !step_probs.is_empty() {
                                let mut surv = 1.0f32;
                                for &p in
                                    &step_probs[..b.len().saturating_sub(1).min(step_probs.len())]
                                {
                                    surv *= p.clamp(0.02, 0.995);
                                    pred_acc_this_round += surv;
                                }
                            }
                            (b, None)
                        }
                    };
                    let n = block.len();
                    let draft_time = begin.elapsed();
                    self.run_inner(gpu, &block, true, mode)?;
                    let (winners_buf, top64_buf_idx) = {
                        let d = self.draft.as_mut().unwrap();
                        if !copying {
                            d.rounds += 1;
                            d.proposed += n - 1;
                        }
                        (d.winners, d.top64)
                    };
                    let (emitted, accepted, last, stop) = if let Some(cfg) = sampled_cfg {
                        ensure!(n <= CHUNK as usize, "verify rows {n} exceed top64 cap {CHUNK}");
                        gpu.read_buf(
                            &self.buffers[top64_buf_idx],
                            bytemuck::cast_slice_mut(&mut top64_buf[..n * TOP64]),
                        )?;
                        verify_prefix_sampled_top64(&block, &top64_buf[..n * TOP64], cfg, &mut rng, sink)?
                    } else {
                        let mut winners = [0u32; MAX_CHUNK as usize];
                        gpu.read_buf(
                            &self.buffers[winners_buf],
                            bytemuck::cast_slice_mut(&mut winners[..n]),
                        )?;
                        verify_prefix(&block, |i| Ok(winners[i]), sink)?
                    };
                    self.history.truncate(start + emitted);
                    if let Some(bd) = &mut burst {
                        if let Some(ref bp) = used_bp {
                            bd.record_outcome(bp, accepted, last);
                        }
                        bd.push_committed(&block[..emitted]);
                    }
                    (n, draft_time, emitted, accepted, last, stop, used_bp, false)
                };
            let _ = used_bp;
            let round_time = begin.elapsed();
            if !copying {
                self.draft.as_mut().unwrap().accepted += accepted;
                if pred_acc_this_round > 0.0 {
                    ewma_emp_acc = 0.75 * ewma_emp_acc + 0.25 * (accepted as f32);
                    ewma_pred_acc = 0.75 * ewma_pred_acc + 0.25 * pred_acc_this_round;
                }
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
                if p.pause != 0 {
                    self.cached_plain = None;
                    if profile {
                        eprintln!(
                            "Glimmer: draft slower than greedy, pausing for {} tokens",
                            p.pause
                        );
                    }
                }
            } else {
                let eff_prop = if tree_round {
                    (n - 1).min(MAX_STEPS)
                } else {
                    n - 1
                };
                if low_acceptance(previous, accepted, eff_prop) {
                    // Pause for 16 tokens and retry at N=8 rather than disabling DFlash permanently!
                    draft_pause = 16;
                    previous = None;
                    width = 7.min(limit);
                } else {
                    previous = Some((accepted, eff_prop));
                    if adaptive {
                        width = if accepted >= eff_prop.saturating_sub(1) { 15 } else { 7 };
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
                    } else if tree_round {
                        "DFlash-2 Tree"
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
        let mut l_items = Vec::with_capacity(128);
        for layer in &self.layers {
            push_draft_steps(layer, n as u32, &mut l_items);
        }
        let mut o_items = Vec::new();
        push_draft_steps(&self.output, n as u32, &mut o_items);
        let mut h_items = Vec::new();
        push_draft_steps(&self.propose_head, n as u32, &mut h_items);
        let s_items = [self.shortlist_step.item(n as u32)];
        let mut all = Vec::with_capacity(160);
        for layer in &self.layers {
            push_draft_steps(layer, n as u32, &mut all);
        }
        push_draft_steps(&self.output, n as u32, &mut all);
        push_draft_steps(&self.propose_head, n as u32, &mut all);
        all.push(self.shortlist_step.item(n as u32));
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
            let out = self.viterbi_select(block[0], n, self.pairs_per_row, &gates, &pairs, Some(&mut probs));
            std::hint::black_box(out);
            *t = t0.elapsed().as_secs_f64() * 1e3;
        }
        cts.sort_by(f64::total_cmp);
        let tcfg = TreeConfig::from_env();
        let mut tts = [0f64; 7];
        for t in &mut tts {
            let t0 = Instant::now();
            let tr = self.tree_select(block[0], n, n, self.pairs_per_row, &gates, &pairs, &tcfg);
            std::hint::black_box(tr);
            *t = t0.elapsed().as_secs_f64() * 1e3;
        }
        tts.sort_by(f64::total_cmp);
        eprintln!(
            "  draft N={n:2} readback={:.3}ms viterbi_dp={:.3}ms tree_select={:.3}ms sum_parts={:.3}ms full_gpu={:.3}ms",
            rts[3],
            cts[3],
            tts[3],
            t_l + t_o + t_h + t_s,
            t_all
        );
        Ok(())
    }
}
