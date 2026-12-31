//! Shared Apple Silicon Metal GPU Gumbel-Max / greedy speculative tree verifier and path-commit
//! kernel used by both Muse Glimmer and Qwen4 DFlash-2 `DecodeAhead` pipelines.
//!
//! Consumes each engine's existing GPU `top64` `(val, id)` rows (or greedy `winners` `u32` rows),
//! runs deterministic IEEE-754 `f32` Gumbel-Max sampling (`sample::sample_gumbel_with_key`) or
//! greedy argmax along each lane's speculative tree (`1..=32` nodes), and writes compact device-side
//! commit outputs (`retained_count`, `accepted_count`, `retained_rows`, `output_tokens`,
//! `next_anchor`, `stopped`) directly into GPU memory so KV compaction, tap commit, and `DecodeAhead`
//! chain without a CPU round-trip.

use crate::sample::{self, Rng, SampleCfg};
use anyhow::{ensure, Result};
use vk::{Buf, Gpu, Item, Pipe};

pub const SPEC_MAX_TREE_NODES: usize = 32;
pub const SPEC_TOP_K: usize = 64;
pub const SPEC_MAX_STOPS: usize = 8;
pub const SPEC_DEFAULT_MAX_LANES: usize = 4;

/// Read sorted `top64` `(val: f32, id: u32)` rows (greedy if `temp <= 0`, Gumbel-Max if `temp > 0`).
pub const SPEC_INPUT_TOP64: u32 = 0;
/// Read greedy `winners` `u32` argmax rows directly (`temp`, `top_k`, `top_p`, `min_p` ignored).
pub const SPEC_INPUT_WINNERS: u32 = 1;

const SPEC_GPU_MSL: &str = include_str!("spec_gpu.metal");

/// Single sorted candidate entry produced by GPU top-64 extraction (`8 B`, matching `glimmer::dflash::TopPair`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TopPair {
    pub val: f32,
    pub id: u32,
}

impl Default for TopPair {
    fn default() -> Self {
        Self { val: f32::NEG_INFINITY, id: u32::MAX }
    }
}

/// Per-lane verification input uploaded to GPU before Target Verify / Spec Verify.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpecLaneIn {
    pub row_offset: u32,
    pub active_len: u32,
    pub max_retained: u32,
    pub input_mode: u32,

    pub temp: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,

    pub n_stops: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,

    pub stop_tokens: [u32; SPEC_MAX_STOPS],
    pub tokens: [u32; SPEC_MAX_TREE_NODES],
    pub parents: [i32; SPEC_MAX_TREE_NODES],
    pub rng_keys_lo: [u32; SPEC_MAX_TREE_NODES],
    pub rng_keys_hi: [u32; SPEC_MAX_TREE_NODES],
}

impl Default for SpecLaneIn {
    fn default() -> Self {
        Self {
            row_offset: 0,
            active_len: 0,
            max_retained: 0,
            input_mode: SPEC_INPUT_TOP64,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            n_stops: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            stop_tokens: [0; SPEC_MAX_STOPS],
            tokens: [0; SPEC_MAX_TREE_NODES],
            parents: [-1; SPEC_MAX_TREE_NODES],
            rng_keys_lo: [0; SPEC_MAX_TREE_NODES],
            rng_keys_hi: [0; SPEC_MAX_TREE_NODES],
        }
    }
}

impl SpecLaneIn {
    /// Populate all `SPEC_MAX_TREE_NODES` per-step Gumbel RNG keys from `rng` without advancing
    /// the caller's `rng` (safe to call before or after `set_tree`). After GPU verification completes
    /// with `retained_count` tokens, advance `rng` by `retained_count` calls to `next_u64()` when
    /// sampling is active.
    pub fn fill_rng_keys(&mut self, rng: &Rng) {
        let mut copy = rng.clone();
        for s in 0..SPEC_MAX_TREE_NODES {
            let k = copy.next_u64();
            self.rng_keys_lo[s] = k as u32;
            self.rng_keys_hi[s] = (k >> 32) as u32;
        }
    }

    /// Copy up to `SPEC_MAX_STOPS` stop token IDs; returns `false` if `stops` had more than
    /// `SPEC_MAX_STOPS` entries (callers should fall back to CPU when `stops.len() > SPEC_MAX_STOPS`).
    pub fn set_stops(&mut self, stops: &[u32]) -> bool {
        let fits = stops.len() <= SPEC_MAX_STOPS;
        let n = stops.len().min(SPEC_MAX_STOPS);
        self.n_stops = n as u32;
        self.stop_tokens = [0; SPEC_MAX_STOPS];
        self.stop_tokens[..n].copy_from_slice(&stops[..n]);
        fits
    }

    pub fn set_tree(&mut self, tokens: &[u32], parents: &[i32]) {
        let n = tokens.len().min(parents.len()).min(SPEC_MAX_TREE_NODES);
        self.active_len = n as u32;
        self.tokens = [0; SPEC_MAX_TREE_NODES];
        self.parents = [-1; SPEC_MAX_TREE_NODES];
        self.tokens[..n].copy_from_slice(&tokens[..n]);
        self.parents[..n].copy_from_slice(&parents[..n]);
    }

    pub fn set_sample_cfg(&mut self, cfg: &SampleCfg) {
        self.temp = cfg.temp;
        self.top_k = cfg.top_k;
        self.top_p = cfg.top_p;
        self.min_p = cfg.min_p;
    }

    #[inline]
    pub fn rng_key(&self, step: usize) -> u64 {
        u64::from(self.rng_keys_lo[step]) | (u64::from(self.rng_keys_hi[step]) << 32)
    }
}

/// Compact per-lane verification result written directly by the GPU kernel (`272 B` = `68 u32`s).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpecLaneOut {
    pub retained_count: u32,
    pub accepted_count: u32,
    pub next_anchor: u32,
    pub stopped: u32,
    pub retained_rows: [u32; SPEC_MAX_TREE_NODES],
    pub output_tokens: [u32; SPEC_MAX_TREE_NODES],
}

impl Default for SpecLaneOut {
    fn default() -> Self {
        Self {
            retained_count: 0,
            accepted_count: 0,
            next_anchor: 0,
            stopped: 0,
            retained_rows: [0; SPEC_MAX_TREE_NODES],
            output_tokens: [0; SPEC_MAX_TREE_NODES],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SpecPush {
    n_lanes: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const _: () = assert!(std::mem::size_of::<TopPair>() == 8);
const _: () = assert!(std::mem::size_of::<SpecLaneIn>() == 592);
const _: () = assert!(std::mem::size_of::<SpecLaneOut>() == 272);
const _: () = assert!(std::mem::size_of::<SpecPush>() == 16);

/// CPU reference implementation matching `spec_gpu.metal` bit-for-bit across greedy (`winners` or
/// `top64`), Gumbel-Max sampled (`top64`), stop tokens, and `max_retained` caps.
pub fn verify_lane_cpu(lane: &SpecLaneIn, top64: &[TopPair], winners: &[u32]) -> SpecLaneOut {
    let mut out = SpecLaneOut::default();
    let active_len = (lane.active_len as usize).min(SPEC_MAX_TREE_NODES);
    let max_retained_budget = lane.max_retained as usize;
    let loop_limit = max_retained_budget.min(active_len);
    if active_len == 0 || loop_limit == 0 {
        return out;
    }
    let cfg = SampleCfg {
        temp: lane.temp,
        top_k: lane.top_k,
        top_p: lane.top_p,
        min_p: lane.min_p,
        presence_penalty: 0.0,
    };
    let n_stops = (lane.n_stops as usize).min(SPEC_MAX_STOPS);
    let row_off = lane.row_offset as usize;

    let mut cur = 0usize;
    let mut retained = 0usize;
    let mut accepted = 0usize;
    let mut last_tok = 0u32;
    let mut stopped = false;

    for step in 0..loop_limit {
        out.retained_rows[step] = cur as u32;
        retained = step + 1;

        let row = row_off + cur;
        let token = if lane.input_mode == SPEC_INPUT_WINNERS {
            winners[row]
        } else {
            let mut pairs = [(f32::NEG_INFINITY, u32::MAX); SPEC_TOP_K];
            for (dst, src) in pairs.iter_mut().zip(&top64[row * SPEC_TOP_K..(row + 1) * SPEC_TOP_K]) {
                *dst = (src.val, src.id);
            }
            sample::sample_gumbel_with_key(&pairs, &cfg, lane.rng_key(step))
        };
        out.output_tokens[step] = token;
        last_tok = token;

        let next_child = (1..active_len)
            .find(|&c| lane.parents[c] == cur as i32 && lane.tokens[c] == token);
        let is_stop_tok = lane.stop_tokens[..n_stops].contains(&token);
        let hit_cap = retained >= max_retained_budget;
        let stop_now = is_stop_tok || hit_cap;

        if let Some(child) = next_child {
            accepted += 1;
            if stop_now {
                stopped = true;
                break;
            }
            cur = child;
        } else {
            stopped = stop_now;
            break;
        }
    }

    out.retained_count = retained as u32;
    out.accepted_count = accepted as u32;
    out.next_anchor = last_tok;
    out.stopped = u32::from(stopped);
    out
}

/// Metal compute wrapper around `spec_gpu.metal` (1 threadgroup of 64 threads per lane).
pub struct SpecVerifierGpu {
    pipe: Pipe,
    lanes_in: Buf,
    lanes_out: Buf,
    max_lanes: usize,
}

impl SpecVerifierGpu {
    /// Compile the shared Metal verifier bound to caller-owned `top64_buf` and `winners_buf`
    /// with device-shared input/output buffers sized for `max_lanes` concurrent lanes.
    pub fn new(gpu: &Gpu, top64_buf: &Buf, winners_buf: &Buf, max_lanes: usize) -> Result<Self> {
        ensure!(max_lanes >= 1, "SpecVerifierGpu requires max_lanes >= 1");
        let in_bytes = (max_lanes * std::mem::size_of::<SpecLaneIn>()) as u64;
        let out_bytes = (max_lanes * std::mem::size_of::<SpecLaneOut>()) as u64;
        let lanes_in = gpu.alloc(in_bytes)?;
        let lanes_out = gpu.alloc(out_bytes)?;
        let pipe = gpu.native_pipe(
            SPEC_GPU_MSL,
            &[top64_buf, winners_buf, &lanes_in, &lanes_out],
            std::mem::size_of::<SpecPush>() as u32,
            SPEC_TOP_K as u32,
        )?;
        Ok(Self { pipe, lanes_in, lanes_out, max_lanes })
    }

    pub fn max_lanes(&self) -> usize {
        self.max_lanes
    }

    pub fn lanes_in_buf(&self) -> &Buf {
        &self.lanes_in
    }

    pub fn lanes_out_buf(&self) -> &Buf {
        &self.lanes_out
    }

    pub fn pipe(&self) -> &Pipe {
        &self.pipe
    }

    pub fn push_bytes(n_lanes: u32) -> [u8; 16] {
        let pc = SpecPush { n_lanes, pad0: 0, pad1: 0, pad2: 0 };
        *bytemuck::bytes_of(&pc).first_chunk::<16>().unwrap()
    }

    pub fn item<'a>(&'a self, push: &'a [u8; 16], n_lanes: u32, barrier_before: bool) -> Item<'a> {
        Item::Dispatch2(&self.pipe, push, n_lanes, 1, barrier_before)
    }

    pub fn write_lanes(&self, gpu: &Gpu, lanes: &[SpecLaneIn]) -> Result<()> {
        ensure!(
            lanes.len() <= self.max_lanes,
            "SpecVerifierGpu: {} lanes exceeds max_lanes {}",
            lanes.len(),
            self.max_lanes
        );
        if !lanes.is_empty() {
            gpu.write_buf(&self.lanes_in, bytemuck::cast_slice(lanes))?;
        }
        Ok(())
    }

    pub fn read_outputs(&self, gpu: &Gpu, n_lanes: usize) -> Result<Vec<SpecLaneOut>> {
        ensure!(
            n_lanes <= self.max_lanes,
            "SpecVerifierGpu: read {n_lanes} lanes exceeds max_lanes {}",
            self.max_lanes
        );
        let mut out = vec![SpecLaneOut::default(); n_lanes];
        if n_lanes > 0 {
            gpu.read_buf_at(&self.lanes_out, 0, bytemuck::cast_slice_mut(&mut out))?;
        }
        Ok(out)
    }

    /// Upload `lanes`, execute the GPU verifier synchronously, and return `(outputs, gpu_secs)`.
    pub fn run(&self, gpu: &Gpu, lanes: &[SpecLaneIn]) -> Result<(Vec<SpecLaneOut>, f64)> {
        if lanes.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        self.write_lanes(gpu, lanes)?;
        let push = Self::push_bytes(lanes.len() as u32);
        let secs = gpu.run_items(&[self.item(&push, lanes.len() as u32, true)], 1)?;
        let out = self.read_outputs(gpu, lanes.len())?;
        Ok((out, secs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_sorted_row(rng: &mut Rng, base_vocab: u32, with_ties: bool) -> [TopPair; SPEC_TOP_K] {
        let mut pairs = [(0.0f32, 0u32); SPEC_TOP_K];
        for i in 0..SPEC_TOP_K {
            let u = rng.next_f64() as f32;
            let logit = if with_ties && (i == 1 || i == 2) {
                pairs[0].0
            } else {
                4.5 - (i as f32) * 0.14 + (u - 0.5) * 0.6
            };
            pairs[i] = (logit, base_vocab + ((i as u32 * 37 + 11) % 500));
        }
        // Deduplicate IDs so each candidate in top64 is unique.
        for i in 0..SPEC_TOP_K {
            pairs[i].1 = base_vocab + (i as u32) * 13 + ((rng.next_u64() as u32) % 7);
        }
        if with_ties {
            pairs[2].0 = pairs[0].0;
            pairs[1].0 = pairs[0].0;
        }
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut out = [TopPair::default(); SPEC_TOP_K];
        for (dst, &(val, id)) in out.iter_mut().zip(&pairs) {
            *dst = TopPair { val, id };
        }
        out
    }

    #[test]
    fn spec_gpu_exact_parity_single_and_multi_lane() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipping: no Metal GPU");
            return Ok(());
        };
        let total_rows = SPEC_DEFAULT_MAX_LANES * SPEC_MAX_TREE_NODES;
        let top64_buf = gpu.alloc((total_rows * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let winners_buf = gpu.alloc((total_rows * std::mem::size_of::<u32>()) as u64)?;
        let verifier = SpecVerifierGpu::new(&gpu, &top64_buf, &winners_buf, SPEC_DEFAULT_MAX_LANES)?;

        let mut data_rng = Rng::new(0x5EED_1234_ABCD_9876);
        let mut top64_host = vec![TopPair::default(); total_rows * SPEC_TOP_K];
        let mut winners_host = vec![0u32; total_rows];

        // Fill rows with rich distributions, ties, and occasional partial-valid rows (sentinels).
        for r in 0..total_rows {
            let mut row = make_sorted_row(&mut data_rng, (r as u32) * 1000, r % 5 == 0);
            if r % 11 == 7 {
                // Truncate valid entries to 12 with -inf / u32::MAX sentinels.
                for p in &mut row[12..] {
                    *p = TopPair::default();
                }
            }
            if r % 17 == 13 {
                // NaN sentinel mid-list.
                row[20] = TopPair { val: f32::NAN, id: 9999 };
            }
            winners_host[r] = row[0].id;
            top64_host[r * SPEC_TOP_K..(r + 1) * SPEC_TOP_K].copy_from_slice(&row);
        }
        gpu.write_buf(&top64_buf, bytemuck::cast_slice(&top64_host))?;
        gpu.write_buf(&winners_buf, bytemuck::cast_slice(&winners_host))?;

        let cfgs = [
            SampleCfg::greedy(),
            SampleCfg { temp: 0.6, top_k: 16, top_p: 0.90, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 0.6, top_k: 64, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 },
            SampleCfg { temp: 0.7, top_k: 16, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 },
            SampleCfg { temp: 0.7, top_k: 64, top_p: 0.90, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.05, presence_penalty: 0.0 },
        ];

        // Test B = 1..=4 batches with varied trees (branching, deep 32-node chains, stop tokens,
        // max_retained caps, winners mode, top64 greedy, sampled Gumbel-Max, and inactive lanes).
        for batch in 1..=SPEC_DEFAULT_MAX_LANES {
            for trial in 0..24usize {
                let mut lanes = Vec::with_capacity(batch);
                for b in 0..batch {
                    let row_off = b * SPEC_MAX_TREE_NODES;
                    let mut lane = SpecLaneIn::default();
                    lane.row_offset = row_off as u32;

                    // Test an inactive lane in multi-lane batches.
                    if batch >= 3 && b == batch - 1 && trial % 6 == 5 {
                        lane.active_len = 0;
                        lane.max_retained = 0;
                        lanes.push(lane);
                        continue;
                    }

                    let cfg = &cfgs[(trial + b * 3) % cfgs.len()];
                    lane.set_sample_cfg(cfg);
                    lane.input_mode = if cfg.temp <= 0.0 && (trial + b) % 2 == 1 {
                        SPEC_INPUT_WINNERS
                    } else {
                        SPEC_INPUT_TOP64
                    };

                    // Construct a branching tree whose children match likely top candidates so
                    // walks actually traverse multiple hops (including depth > 8 and up to 32 nodes).
                    let n_nodes = match (trial + b) % 4 {
                        0 => 1,
                        1 => 8,
                        2 => 16,
                        _ => SPEC_MAX_TREE_NODES,
                    };
                    let mut tokens = vec![0u32; n_nodes];
                    let mut parents = vec![-1i32; n_nodes];
                    tokens[0] = 42 + b as u32;
                    for node in 1..n_nodes {
                        let parent = if (trial + b) % 3 == 0 {
                            // Deep linear chain.
                            node - 1
                        } else {
                            // Branching tree: 2-3 children per internal node.
                            (node - 1) / 2
                        };
                        parents[node] = parent as i32;
                        let sibling_rank = (1..node).filter(|&p| parents[p] == parent as i32).count();
                        let cand_idx = sibling_rank.min(SPEC_TOP_K - 1);
                        tokens[node] = top64_host[(row_off + parent) * SPEC_TOP_K + cand_idx].id;
                    }
                    lane.set_tree(&tokens, &parents);

                    // Vary max_retained caps (1, mid-tree, full tree, and > active_len).
                    lane.max_retained = match (trial + b) % 5 {
                        0 => 1,
                        1 => (n_nodes / 2).max(1) as u32,
                        2 => n_nodes as u32,
                        _ => (n_nodes + 100) as u32,
                    };

                    // Exercise stop tokens on both accepted children and mismatched tokens.
                    if (trial + b) % 4 == 2 && n_nodes >= 3 {
                        let stop_a = tokens[2];
                        let stop_b = top64_host[(row_off + 1) * SPEC_TOP_K + 3].id;
                        assert!(lane.set_stops(&[999_991, stop_a, stop_b]));
                    }

                    let lane_rng = Rng::new(0x1000_0001u64.wrapping_add((trial * 17 + b * 101) as u64));
                    lane.fill_rng_keys(&lane_rng);
                    lanes.push(lane);
                }

                let (gpu_outs, _secs) = verifier.run(&gpu, &lanes)?;
                for (b, (lane, got)) in lanes.iter().zip(&gpu_outs).enumerate() {
                    let expected = verify_lane_cpu(lane, &top64_host, &winners_host);
                    assert_eq!(
                        *got, expected,
                        "GPU vs CPU verify mismatch (batch={batch} trial={trial} lane={b} mode={} temp={} top_k={} top_p={} min_p={})",
                        lane.input_mode, lane.temp, lane.top_k, lane.top_p, lane.min_p
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn spec_gpu_edge_cases_and_unclamped_budget_stopped_flag() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipping: no Metal GPU");
            return Ok(());
        };
        let total_rows = 32usize;
        let top64_buf = gpu.alloc((total_rows * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let winners_buf = gpu.alloc((total_rows * std::mem::size_of::<u32>()) as u64)?;
        let verifier = SpecVerifierGpu::new(&gpu, &top64_buf, &winners_buf, 4)?;

        let mut top64_host = vec![TopPair::default(); total_rows * SPEC_TOP_K];
        let mut winners_host = vec![0u32; total_rows];

        // Rows 0..16: deterministic linear chain where row[i].top0 = 100 + i + 1 (non-stop).
        for r in 0..16usize {
            top64_host[r * SPEC_TOP_K] = TopPair { val: 5.0, id: (100 + r + 1) as u32 };
            top64_host[r * SPEC_TOP_K + 1] = TopPair { val: 5.0, id: (200 + r + 1) as u32 }; // tie!
            winners_host[r] = (100 + r + 1) as u32;
        }
        // Row 16: all-sentinel row (`-inf` / `u32::MAX`) -> must emit token 0 without NaN/OOB.
        top64_host[16 * SPEC_TOP_K] = TopPair { val: f32::NEG_INFINITY, id: u32::MAX };
        // Row 17: NaN in slot 0 -> must emit token 0.
        top64_host[17 * SPEC_TOP_K] = TopPair { val: f32::NAN, id: 77 };

        gpu.write_buf(&top64_buf, bytemuck::cast_slice(&top64_host))?;
        gpu.write_buf(&winners_buf, bytemuck::cast_slice(&winners_host))?;

        let rng = Rng::new(0x1234_5678);

        // 1. Single-node tree with remaining budget `max_retained = 100 > active_len = 1`:
        //    must emit 1 token with `stopped == 0`!
        let mut l0 = SpecLaneIn::default();
        l0.fill_rng_keys(&rng); // intentionally before `set_tree` to verify order independence
        l0.row_offset = 0;
        l0.set_tree(&[100], &[-1]);
        l0.max_retained = 100;
        l0.input_mode = SPEC_INPUT_TOP64;
        l0.set_sample_cfg(&SampleCfg::greedy());

        // 2. 100%-accepted 16-node linear chain with `max_retained = 100 > active_len = 16`:
        //    must retain all 16, accept 15, emit bonus token 116, with `stopped == 0`!
        let mut l1 = SpecLaneIn::default();
        l1.row_offset = 0;
        let chain_toks: Vec<u32> = (100..116).collect();
        let chain_pars: Vec<i32> = std::iter::once(-1).chain(0..15).collect();
        l1.set_tree(&chain_toks, &chain_pars);
        l1.max_retained = 100;
        l1.input_mode = SPEC_INPUT_WINNERS;

        // 3. Subnormal tiny `temp = 1e-40` (inv_t = +inf) & `top_k = 1`, `top_p = 0.0`, `min_p = 1.0`.
        let mut l2 = SpecLaneIn::default();
        l2.row_offset = 0;
        l2.set_tree(&[100], &[-1]);
        l2.max_retained = 10;
        l2.input_mode = SPEC_INPUT_TOP64;
        l2.set_sample_cfg(&SampleCfg { temp: 1e-40, top_k: 1, top_p: 0.0, min_p: 1.0, presence_penalty: 0.0 });
        l2.fill_rng_keys(&rng);

        // 4. Empty-valid sentinel row 16 + NaN row 17 + `temp = f32::MAX` / `NaN` / `+inf`.
        let mut l3 = SpecLaneIn::default();
        l3.row_offset = 16;
        l3.set_tree(&[5], &[-1]);
        l3.max_retained = 5;
        l3.input_mode = SPEC_INPUT_TOP64;
        l3.set_sample_cfg(&SampleCfg { temp: 0.7, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 });
        l3.fill_rng_keys(&rng);

        let batch = [l0, l1, l2, l3];
        let (outs, _) = verifier.run(&gpu, &batch)?;
        assert_eq!(outs[0].retained_count, 1);
        assert_eq!(outs[0].accepted_count, 0);
        assert_eq!(outs[0].output_tokens[0], 101);
        assert_eq!(outs[0].stopped, 0, "1-node tree with max_retained=100 must NOT set stopped=1");

        assert_eq!(outs[1].retained_count, 16);
        assert_eq!(outs[1].accepted_count, 15);
        assert_eq!(outs[1].next_anchor, 116);
        assert_eq!(outs[1].stopped, 0, "100%-accepted 16-node chain with max_retained=100 must NOT set stopped=1");

        assert_eq!(outs[2], verify_lane_cpu(&l2, &top64_host, &winners_host));
        assert_eq!(outs[2].output_tokens[0], 101);
        assert_eq!(outs[2].stopped, 0);

        assert_eq!(outs[3], verify_lane_cpu(&l3, &top64_host, &winners_host));
        assert_eq!(outs[3].output_tokens[0], 0);
        assert_eq!(outs[3].stopped, 0);

        // Verify extreme temperatures (`f32::MAX`, `NaN`, `+inf`) and row 17 (`NaN` slot 0) match CPU.
        for (row_off, temp) in [(0u32, f32::MAX), (0, f32::NAN), (0, f32::INFINITY), (17, 1.0)] {
            let mut l = SpecLaneIn::default();
            l.row_offset = row_off;
            l.set_tree(&[100], &[-1]);
            l.max_retained = 10;
            l.input_mode = SPEC_INPUT_TOP64;
            l.set_sample_cfg(&SampleCfg { temp, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 });
            l.fill_rng_keys(&rng);
            let (o, _) = verifier.run(&gpu, &[l])?;
            assert_eq!(o[0], verify_lane_cpu(&l, &top64_host, &winners_host));
            assert_eq!(o[0].stopped, 0);
        }
        Ok(())
    }

    #[test]
    fn spec_gpu_gumbel_categorical_tv_distance() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipping: no Metal GPU");
            return Ok(());
        };
        // Exact categorical distribution check over 131,072 GPU Gumbel-Max draws (`TV < 0.008`).
        let small = [2.4f32, 2.0, 1.4, 0.7, -0.3, -1.2];
        let cfg = SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        let (ids, probs) = sample::target_distribution(&small, &cfg);
        let mut expected = vec![0.0f64; small.len()];
        for (&id, &p) in ids.iter().zip(&probs) {
            expected[id as usize] = f64::from(p);
        }

        let mut row = [TopPair::default(); SPEC_TOP_K];
        for (i, &v) in small.iter().enumerate() {
            row[i] = TopPair { val: v, id: i as u32 };
        }
        let top64_buf = gpu.alloc((SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let winners_buf = gpu.alloc(16)?;
        gpu.write_buf(&top64_buf, bytemuck::cast_slice(&row))?;

        let batch = 2048usize;
        let rounds = 64usize; // 131,072 draws
        let verifier = SpecVerifierGpu::new(&gpu, &top64_buf, &winners_buf, batch)?;

        let mut rng = Rng::new(0xDEAD_BEEF_1234_5678);
        let mut counts = vec![0usize; small.len()];
        let mut lanes = vec![SpecLaneIn::default(); batch];
        for lane in &mut lanes {
            lane.row_offset = 0;
            lane.set_tree(&[0], &[-1]);
            lane.max_retained = 1;
            lane.input_mode = SPEC_INPUT_TOP64;
            lane.set_sample_cfg(&cfg);
        }

        for _ in 0..rounds {
            for lane in &mut lanes {
                let k = rng.next_u64();
                lane.rng_keys_lo[0] = k as u32;
                lane.rng_keys_hi[0] = (k >> 32) as u32;
            }
            let (outs, _) = verifier.run(&gpu, &lanes)?;
            for o in &outs {
                assert_eq!(o.retained_count, 1);
                let tok = o.output_tokens[0] as usize;
                assert!(tok < small.len(), "unexpected token {tok}");
                counts[tok] += 1;
            }
        }

        let trials = batch * rounds;
        let tv: f64 = counts
            .iter()
            .zip(&expected)
            .map(|(&c, &e)| ((c as f64 / trials as f64) - e).abs())
            .sum::<f64>()
            * 0.5;
        eprintln!("spec_gpu Gumbel-Max TV ({trials} GPU draws): {tv:.5} (counts={counts:?})");
        assert!(
            tv < 0.008,
            "GPU Gumbel-Max TV distance {tv:.5} exceeded 0.008 (counts={counts:?}, expected={expected:?})"
        );
        Ok(())
    }

    #[test]
    fn spec_gpu_microbenchmark_under_150us() -> Result<()> {
        let Ok(gpu) = Gpu::new() else {
            eprintln!("skipping: no Metal GPU");
            return Ok(());
        };
        let n_nodes = 16usize;
        let total_rows = SPEC_DEFAULT_MAX_LANES * n_nodes;
        let top64_buf = gpu.alloc((total_rows * SPEC_TOP_K * std::mem::size_of::<TopPair>()) as u64)?;
        let winners_buf = gpu.alloc((total_rows * std::mem::size_of::<u32>()) as u64)?;
        let verifier = SpecVerifierGpu::new(&gpu, &top64_buf, &winners_buf, SPEC_DEFAULT_MAX_LANES)?;

        let mut rng = Rng::new(0xBEEF_CAFE);
        let mut top64_host = vec![TopPair::default(); total_rows * SPEC_TOP_K];
        for r in 0..total_rows {
            let row = make_sorted_row(&mut rng, (r as u32) * 1000, false);
            top64_host[r * SPEC_TOP_K..(r + 1) * SPEC_TOP_K].copy_from_slice(&row);
        }
        gpu.write_buf(&top64_buf, bytemuck::cast_slice(&top64_host))?;

        let cfg = SampleCfg { temp: 0.7, top_k: 64, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 };
        let mut lanes = Vec::with_capacity(SPEC_DEFAULT_MAX_LANES);
        for b in 0..SPEC_DEFAULT_MAX_LANES {
            let row_off = b * n_nodes;
            let mut lane = SpecLaneIn::default();
            lane.row_offset = row_off as u32;
            lane.input_mode = SPEC_INPUT_TOP64;
            lane.set_sample_cfg(&cfg);
            let mut tokens = vec![0u32; n_nodes];
            let mut parents = vec![-1i32; n_nodes];
            for node in 1..n_nodes {
                parents[node] = (node - 1) as i32;
                tokens[node] = top64_host[(row_off + node - 1) * SPEC_TOP_K].id;
            }
            lane.set_tree(&tokens, &parents);
            lane.max_retained = n_nodes as u32;
            lane.fill_rng_keys(&rng);
            lanes.push(lane);
        }

        for b in [1usize, 4usize] {
            verifier.write_lanes(&gpu, &lanes[..b])?;
            let push = SpecVerifierGpu::push_bytes(b as u32);
            let item = [verifier.item(&push, b as u32, true)];
            // Warm up pipeline + GPU clocks.
            let _ = gpu.run_items(&item, 20)?;
            let mean_secs = gpu.run_items(&item, 100)?;
            let mean_ms = mean_secs * 1e3;
            let outs = verifier.read_outputs(&gpu, b)?;
            for (i, (lane, got)) in lanes[..b].iter().zip(&outs).enumerate() {
                assert_eq!(*got, verify_lane_cpu(lane, &top64_host, &[]), "microbench B={b} lane={i} output mismatch");
            }
            eprintln!("spec_gpu microbench B={b} n={n_nodes}: {mean_ms:.4} ms (metal4={})", gpu.has_metal4());
            assert!(
                mean_ms < 0.15,
                "spec_gpu B={b} n={n_nodes} took {mean_ms:.4} ms, exceeding 0.15 ms budget"
            );
        }
        Ok(())
    }
}
