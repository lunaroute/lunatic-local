#![cfg(all(feature = "vulkan", target_os = "macos"))]
//! DFlash 2 for several conversations at once (`qwen4_dflash2_lanes`) against the drafter for one, on a small random
//! drafter, and timed on a real one. Needs an M5 or later; elsewhere the tests pass without running.

use anyhow::{Context, Result};
use gguf::Gguf;
use half::f16;
use model::qwen4_dflash2_gpu::{Df2DraftTree, Qwen4DFlash2Gpu};
use model::qwen4_dflash2_lanes::{LaneCommit, LaneDraft, LaneDraftAnchor};
use model::qwen4_spec::{DraftPolicy, StepCosts, VerifyBudget};
use sidecar::Sidecar;
use std::path::Path;
use vk::{Buf, Gpu, Item};

static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

const H: usize = 256;
const N_TAPS: usize = 2;
/// Short, so that the rings wrap.
const WINDOW: usize = 64;
const VOCAB: usize = 8192;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 20) % n as u64) as usize
    }
    fn f32s(&mut self, n: usize, mean: f32, spread: f32) -> Vec<f32> {
        (0..n).map(|_| mean + spread * ((self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0)).collect()
    }
    /// Bits of F16 values.
    fn f16s(&mut self, n: usize, spread: f32) -> Vec<u16> {
        self.f32s(n, 0.0, spread).into_iter().map(|v| f16::from_f32(v).to_bits()).collect()
    }
}

/// `(name, dims, ggml type, bytes)`
type Tensor = (String, Vec<u64>, u32, Vec<u8>);

fn f32_tensor(name: &str, dims: &[u64], mean: f32, spread: f32, rng: &mut Rng) -> Tensor {
    let v = rng.f32s(dims.iter().product::<u64>() as usize, mean, spread);
    (name.into(), dims.to_vec(), 0, bytemuck::cast_slice(&v).to_vec())
}

/// Q4_K with random codes and block scales, weights within about +-`spread`.
fn q4k_tensor(name: &str, dims: &[u64], spread: f32, rng: &mut Rng) -> Tensor {
    let blocks = dims.iter().product::<u64>() as usize / 256;
    let mut out = Vec::with_capacity(blocks * 144);
    for _ in 0..blocks {
        // Scales of 32 of 63 steps, with an offset that centres the 16 codes.
        out.extend_from_slice(&f16::from_f32(spread / 8.0 / 32.0).to_le_bytes());
        out.extend_from_slice(&f16::from_f32(spread * 7.5 / 8.0 / 32.0).to_le_bytes());
        out.extend((0..12).map(|_| 24 + (rng.next() >> 30) as u8 % 16));
        out.extend((0..128).map(|_| (rng.next() >> 30) as u8));
    }
    (name.into(), dims.to_vec(), 12, out)
}

fn q8_tensor(name: &str, dims: &[u64], spread: f32, rng: &mut Rng) -> Tensor {
    let blocks = dims.iter().product::<u64>() as usize / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        out.extend_from_slice(&f16::from_f32(spread / 127.0).to_le_bytes());
        out.extend((0..32).map(|_| ((rng.next() >> 30) as i8).max(-127) as u8));
    }
    (name.into(), dims.to_vec(), 8, out)
}

enum Kv {
    Str(&'static str),
    U32(u32),
    F32(f32),
    U32s(Vec<u32>),
}

fn write_gguf(path: &Path, kvs: &[(&str, Kv)], tensors: &[Tensor]) -> Result<()> {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend((kvs.len() as u64).to_le_bytes());
    for (key, value) in kvs {
        string(&mut out, key);
        match value {
            Kv::Str(s) => {
                out.extend(8u32.to_le_bytes());
                string(&mut out, s);
            }
            Kv::U32(v) => out.extend([4, *v].iter().flat_map(|x| x.to_le_bytes())),
            Kv::F32(v) => out.extend([6, v.to_bits()].iter().flat_map(|x| x.to_le_bytes())),
            Kv::U32s(v) => {
                out.extend([9u32, 4].iter().flat_map(|x| x.to_le_bytes()));
                out.extend((v.len() as u64).to_le_bytes());
                out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            }
        }
    }
    let mut at = 0u64;
    for (name, dims, ty, bytes) in tensors {
        string(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        out.extend(dims.iter().flat_map(|d| d.to_le_bytes()));
        out.extend(ty.to_le_bytes());
        out.extend(at.to_le_bytes());
        at = (at + bytes.len() as u64).next_multiple_of(32);
    }
    for (.., bytes) in tensors {
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(bytes);
    }
    std::fs::write(path, out)?;
    Ok(())
}

/// A target with nothing but its embeddings and LM head, and a 3-layer drafter for it.
struct Toy {
    dir: tempfile::TempDir,
    target: Gguf,
    sc: Sidecar,
}

impl Toy {
    fn new() -> Result<Self> {
        Self::new_with_inter(512)
    }

    fn new_with_inter(inter: u64) -> Result<Self> {
        // SAFETY: only read by `Qwen4DFlash2Gpu::open`, under `GPU_TEST_LOCK` like this.
        unsafe { std::env::set_var("LUNATIC_DFLASH2_VOCAB", "4096") };
        let dir = tempfile::tempdir()?;
        let mut rng = Rng(0x5EED_1234_5678_9ABC);
        let r = &mut rng;
        let (h, vocab) = (H as u64, VOCAB as u64);
        let trunk = dir.path().join("target.gguf");
        let tensors = [f32_tensor("token_embd.weight", &[h, vocab], 0.0, 0.3, r), q8_tensor("output.weight", &[h, vocab], 0.12, r)];
        write_gguf(&trunk, &[("general.architecture", Kv::Str("qwen4exp"))], &tensors)?;

        let (nh, nkv, hd, rank, layers) = (8u64, 2u64, 128u64, 64u64, 3u32);
        let mut t = vec![
            q4k_tensor("fc.weight", &[N_TAPS as u64 * h, h], 0.1, r),
            f32_tensor("enc.output_norm.weight", &[h], 1.0, 0.1, r),
            f32_tensor("output_norm.weight", &[h], 1.0, 0.1, r),
            q4k_tensor("selector_hidden.weight", &[h, rank], 0.1, r),
            q8_tensor("selector_predecessor.weight", &[rank, vocab], 0.6, r),
            q8_tensor("selector_successor.weight", &[rank, vocab], 0.6, r),
        ];
        for il in 0..layers {
            let n = |s: &str| format!("blk.{il}.{s}");
            t.push(f32_tensor(&n("attn_norm.weight"), &[h], 1.0, 0.1, r));
            t.push(f32_tensor(&n("ffn_norm.weight"), &[h], 1.0, 0.1, r));
            t.push(f32_tensor(&n("attn_conv_base"), &[h, 2, 2], 0.4, 0.4, r));
            t.push(f32_tensor(&n("ffn_conv_base"), &[h, 2, 2], 0.4, 0.4, r));
            t.push(q4k_tensor(&n("attn_conv_proj.weight"), &[h, 64], 0.02, r));
            t.push(q4k_tensor(&n("ffn_conv_proj.weight"), &[h, 64], 0.02, r));
            t.push(q4k_tensor(&n("attn_q.weight"), &[h, nh * hd], 0.1, r));
            t.push(q4k_tensor(&n("attn_k.weight"), &[h, nkv * hd], 0.1, r));
            t.push(q4k_tensor(&n("attn_v.weight"), &[h, nkv * hd], 0.1, r));
            t.push(q4k_tensor(&n("attn_output.weight"), &[nh * hd, h], 0.2, r));
            // Sharp enough that the attention's result depends on which keys it finds.
            t.push(f32_tensor(&n("attn_q_norm.weight"), &[hd], 2.0, 0.2, r));
            t.push(f32_tensor(&n("attn_k_norm.weight"), &[hd], 2.0, 0.2, r));
            t.push(q4k_tensor(&n("ffn_gate.weight"), &[h, inter], 0.1, r));
            t.push(q4k_tensor(&n("ffn_up.weight"), &[h, inter], 0.1, r));
            t.push(q4k_tensor(&n("ffn_down.weight"), &[inter, h], 0.2, r));
        }
        let kvs = [
            ("general.architecture", Kv::Str("dflash")),
            ("dflash.block_count", Kv::U32(layers)),
            ("dflash.embedding_length", Kv::U32(H as u32)),
            ("dflash.feed_forward_length", Kv::U32(inter as u32)),
            ("dflash.attention.head_count", Kv::U32(nh as u32)),
            ("dflash.attention.head_count_kv", Kv::U32(nkv as u32)),
            ("dflash.attention.key_length", Kv::U32(hd as u32)),
            ("dflash.attention.sliding_window", Kv::U32(WINDOW as u32)),
            ("dflash.selector_rank", Kv::U32(rank as u32)),
            ("dflash.rope.freq_base", Kv::F32(1e7)),
            ("dflash.mask_token_id", Kv::U32(127)),
            ("dflash.target_layers", Kv::U32s((0..N_TAPS as u32).collect())),
        ];
        write_gguf(&dir.path().join("draft.gguf"), &kvs, &t)?;

        let target = Gguf::open(&trunk)?;
        let qsc = dir.path().join("target.qsc");
        sidecar::build(&target, &qsc, 16384)?;
        Ok(Self { dir, sc: Sidecar::open(&qsc)?, target })
    }

    fn drafter(&self, gpu: &Gpu) -> Result<Qwen4DFlash2Gpu> {
        self.drafter_with_taps(gpu, 64)
    }

    /// A drafter that takes the taps of `rows` tokens at once.
    fn drafter_with_taps(&self, gpu: &Gpu, rows: usize) -> Result<Qwen4DFlash2Gpu> {
        let d = Qwen4DFlash2Gpu::open(&self.dir.path().join("draft.gguf"), &self.target, &self.sc, gpu, rows)?;
        d.reset_state(gpu)?;
        Ok(d)
    }
}

/// One lane's part of a round.
#[derive(Clone)]
struct Turn {
    lane: usize,
    /// Accepted taps, `N_TAPS * H` F16 values a row.
    taps: Vec<u16>,
    commit_pos: u32,
    /// Anchor token, its embedding and most drafts.
    draft: Option<(u32, Vec<f32>, usize)>,
    ctx_pos: u32,
    verify_all: bool,
    /// What a prompt lookup proposes, and how long its match is.
    burst: Option<(Vec<u32>, usize)>,
}

impl Turn {
    fn count(&self) -> usize {
        self.taps.len() / (N_TAPS * H)
    }
    fn burst_alt(&self) -> Option<(&[u32], usize)> {
        self.burst.as_ref().map(|(toks, len)| (&toks[..], *len))
    }
}

fn policy() -> DraftPolicy {
    DraftPolicy::new(StepCosts::untimed(true), false)
}

fn write_taps(gpu: &Gpu, buf: &Buf, row: usize, taps: &[u16]) -> Result<()> {
    gpu.write_buf_at(buf, (row * N_TAPS * H * 2) as u64, bytemuck::cast_slice(taps))
}

/// Run `turns` as one round, each in lane `lane_of(turn.lane)`, its taps from `rows` on. A tree per drafting turn.
fn round(gpu: &Gpu, d: &mut Qwen4DFlash2Gpu, turns: &[Turn], rows: &[usize], lane_of: impl Fn(usize) -> usize) -> Result<Vec<Df2DraftTree>> {
    // Rows that nobody commits hold NaN, which must reach no lane.
    let nan = vec![f16::NAN.to_bits(); d.lane_taps_buf().size as usize / 2];
    gpu.write_buf(d.lane_taps_buf(), bytemuck::cast_slice(&nan))?;
    let mut commits = Vec::new();
    for (t, &taps_row) in turns.iter().zip(rows) {
        if t.count() > 0 {
            write_taps(gpu, d.lane_taps_buf(), taps_row, &t.taps)?;
            commits.push(LaneCommit { lane: lane_of(t.lane), taps_row, count: t.count(), start_pos: t.commit_pos });
        }
    }
    let policy = policy();
    let drafts: Vec<LaneDraft> = turns
        .iter()
        .filter_map(|t| {
            let (tok, emb, max) = t.draft.as_ref()?;
            Some(LaneDraft {
                lane: lane_of(t.lane),
                anchor_tok: *tok,
                anchor_emb: emb,
                ctx_pos: t.ctx_pos,
                max_drafts: *max,
                policy: &policy,
                verify_all: t.verify_all,
                burst_alt: t.burst_alt(),
                stoch: None,
            })
        })
        .collect();
    let mut trees = vec![Df2DraftTree::default(); drafts.len()];
    d.lanes_commit_and_draft(gpu, &[], &commits, &drafts, &mut trees)?;
    Ok(trees)
}

fn rings(gpu: &Gpu, d: &Qwen4DFlash2Gpu, lane: Option<usize>) -> Result<Vec<u16>> {
    let out = gpu.alloc_readback(d.lane_ring_bytes())?;
    let mut items: Vec<Item> = Vec::new();
    match lane {
        Some(lane) => d.append_lane_save(lane, &out, &mut items),
        None => d.append_save_kv_items(&out, &mut items),
    }
    gpu.run_items(&items, 1)?;
    let mut v = vec![0u16; out.size as usize / 2];
    gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut v))?;
    Ok(v)
}

fn same_bits(a: &Df2DraftTree, b: &Df2DraftTree) -> bool {
    let bits = |t: &Df2DraftTree| t.cum_probs.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
    a.tokens == b.tokens && a.parents == b.parents && bits(a) == bits(b)
}

/// Random rounds over 1 to 4 lanes. Every lane must get the same bits as when its turns run alone, in another lane and
/// from other tap rows, and the trees and rings of the single-lane drafter within rounding.
#[test]
fn lanes_draft_and_commit_as_one_lane_does() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if !gpu.has_nax() {
        return Ok(());
    }
    let toy = Toy::new()?;
    let mut together = toy.drafter(&gpu)?;
    let mut apart = toy.drafter(&gpu)?;
    let mut single = (0..4).map(|_| toy.drafter(&gpu)).collect::<Result<Vec<_>>>()?;
    let mut rng = Rng(0xD1CE_0000_0000_0001);
    let (mut trees, mut other_shape, mut worst_prob, mut worst_ring) = (0, 0, 0.0f32, 0.0f64);
    let (mut cut, mut with_burst) = (0, 0);
    for n_lanes in 1..=4usize {
        let tap_rows = 8 * n_lanes;
        together.enable_lanes(&gpu, n_lanes, tap_rows)?;
        apart.enable_lanes(&gpu, 4, 8)?;
        let elsewhere = |lane: usize| 3 - lane;
        // Each lane starts from a prompt of its own in the single-lane rings.
        let mut pos: Vec<u32> = (0..n_lanes).map(|_| 20 + rng.below(80) as u32).collect();
        for lane in 0..n_lanes {
            let taps = rng.f16s(20 * N_TAPS * H, 1.0);
            for (d, to) in [(&mut together, lane), (&mut apart, elsewhere(lane)), (&mut single[lane], usize::MAX)] {
                d.reset_state(&gpu)?;
                write_taps(&gpu, d.taps_buf(), 0, &taps)?;
                d.commit_staged_taps(&gpu, 20, pos[lane] - 20)?;
                if to != usize::MAX {
                    let mut items = Vec::new();
                    d.append_lane_from_live(to, &mut items);
                    gpu.run_items(&items, 1)?;
                }
            }
        }
        for r in 0..60 {
            let mut turns = Vec::new();
            for lane in 0..n_lanes {
                let count = [0, 1 + rng.below(8)][usize::from(rng.below(4) > 0)];
                let commit_pos = pos[lane];
                pos[lane] += count as u32;
                let max = 1 + rng.below(7);
                let anchor = (rng.below(VOCAB) as u32, rng.f32s(H, 0.0, 0.3), max);
                let draft = (rng.below(4) > 0).then_some(anchor);
                if count > 0 || draft.is_some() {
                    let taps = rng.f16s(count * N_TAPS * H, 1.0);
                    let verify_all = rng.below(3) > 0;
                    // Every lane's lookup proposes tokens of its own, equal to the lane number modulo 4.
                    let burst = (rng.below(3) == 0).then(|| ((0..7).map(|_| (rng.below(VOCAB / 4) * 4 + lane) as u32).collect(), 4 + rng.below(60)));
                    turns.push(Turn { lane, taps, commit_pos, draft, ctx_pos: pos[lane], verify_all, burst });
                }
            }
            for i in (1..turns.len()).rev() {
                turns.swap(i, rng.below(i + 1));
            }
            // Tap rows in another order than the lanes, with gaps.
            let mut spare = tap_rows - turns.iter().map(Turn::count).sum::<usize>();
            let mut at = tap_rows;
            let mut rows = Vec::new();
            for t in &turns {
                let gap = rng.below(spare + 1);
                spare -= gap;
                at -= gap + t.count();
                rows.push(at);
            }
            let got = round(&gpu, &mut together, &turns, &rows, |l| l)?;
            let mut got = got.iter();
            for t in &turns {
                let alone = round(&gpu, &mut apart, std::slice::from_ref(t), &[0], elsewhere)?;
                let d = &mut single[t.lane];
                write_taps(&gpu, d.taps_buf(), 0, &t.taps)?;
                d.commit_staged_taps(&gpu, t.count(), t.commit_pos)?;
                let Some((tok, emb, max)) = &t.draft else { continue };
                let mut one = Df2DraftTree::default();
                d.propose_tree(&gpu, *tok, emb, t.ctx_pos, *max, &policy(), t.verify_all, true, t.burst_alt(), &mut one)?;
                let tree = got.next().context("a tree per draft")?;
                // The policy keeps the first nodes of the whole tree, as many as pay.
                let again = Turn { taps: Vec::new(), verify_all: true, ..t.clone() };
                let whole = round(&gpu, &mut apart, &[again], &[0], elsewhere)?.remove(0);
                let keep = if t.verify_all { whole.tokens.len() } else { 1 + policy().width(&whole.cum_probs[1..]) };
                assert!(tree.tokens == whole.tokens[..keep] && tree.parents == whole.parents[..keep], "{tree:?} of {whole:?}, verify_all {}", t.verify_all);
                cut += usize::from(keep < whole.tokens.len());
                // The chain a lookup proposed hangs from the root, as far as it was taken.
                if let Some((toks, _)) = &t.burst {
                    with_burst += usize::from((1..keep).any(|n| tree.parents[n] == 0 && tree.tokens[n] == toks[0]));
                }
                assert!(same_bits(tree, &alone[0]), "{n_lanes} lanes, round {r}, lane {}: {tree:?}\nalone: {:?}", t.lane, alone[0]);
                trees += 1;
                if tree.tokens == one.tokens && tree.parents == one.parents {
                    let off = tree.cum_probs.iter().zip(&one.cum_probs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                    worst_prob = worst_prob.max(off);
                } else {
                    other_shape += 1;
                }
            }
        }
        for (lane, single) in single.iter().enumerate().take(n_lanes) {
            let a = rings(&gpu, &together, Some(lane))?;
            assert!(a == rings(&gpu, &apart, Some(elsewhere(lane)))?, "{n_lanes} lanes: rings of lane {lane}");
            let b = rings(&gpu, single, None)?;
            assert!(a.iter().any(|&x| x != 0));
            let f = |x: u16| f16::from_bits(x).to_f64();
            let (off, all) = a.iter().zip(&b).fold((0.0, 0.0), |(o, s), (&a, &b)| (o + (f(a) - f(b)).powi(2), s + f(b).powi(2)));
            worst_ring = worst_ring.max((off / all).sqrt());
        }
    }
    assert!(cut > 10 && with_burst > 10, "the test must cover trees that the policy cuts ({cut}) and that hold a lookup's token ({with_burst})");
    eprintln!("{trees} trees, {other_shape} unlike the single lane's; else probabilities within {worst_prob}. Rings: RMS error {worst_ring:.5}");
    // The single lane rounds taps and head activations to int8, the lanes don't. The random head's scores lie close.
    assert!(worst_ring < 0.02 && other_shape * 4 < trees, "too far from the single lane");
    Ok(())
}

/// Taps that don't start at row 0 move there first, by less than their number: every row must arrive whole.
#[test]
fn taps_move_to_the_front_of_their_buffer() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    let rows = 1024usize;
    let d = Toy::new()?.drafter_with_taps(&gpu, rows)?;
    let row = N_TAPS * H;
    let taps = Rng(0x7A95).f16s(rows * row, 1.0);
    for (skipped, count) in [(24, 1000), (1, 40), (7, 64), (300, 700), (512, 512), (1000, 24)] {
        for _ in 0..5 {
            write_taps(&gpu, d.taps_buf(), 0, &taps)?;
            d.commit_staged_taps_from(&gpu, skipped, count, 0)?;
            let mut got = vec![0u16; count * row];
            gpu.read_buf_at(d.taps_buf(), 0, bytemuck::cast_slice_mut(&mut got))?;
            let wrong = got.chunks(row).zip(taps[skipped * row..].chunks(row)).filter(|(a, b)| a != b).count();
            assert_eq!(wrong, 0, "{wrong} of {count} rows wrong after moving by {skipped}");
        }
    }
    Ok(())
}

/// Stochastic multi-lane drafting (`LaneDraft { stoch: Some(..) }`):
/// - populates normalized per-node `proposals` and `is_deterministic`,
/// - keeps `cum_probs` strictly independent of the stochastic seed (the zero-bias invariant for `share_rows`),
/// - repeats identically for the same seed regardless of which other lanes run alongside.
#[test]
fn stochastic_lanes_preserve_pre_draw_reach_and_repeat_across_batches() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if !gpu.has_nax() {
        return Ok(());
    }
    let toy = Toy::new()?;
    let mut d = toy.drafter(&gpu)?;
    d.enable_lanes(&gpu, 2, 16)?;
    let mut rng = Rng(0x570C_4A57);
    let taps = rng.f16s(16 * N_TAPS * H, 1.0);
    for lane in 0..2 {
        d.reset_state(&gpu)?;
        write_taps(&gpu, d.taps_buf(), 0, &taps)?;
        d.commit_staged_taps(&gpu, 16, 0)?;
        let mut items = Vec::new();
        d.append_lane_from_live(lane, &mut items);
        gpu.run_items(&items, 1)?;
    }
    let emb = rng.f32s(H, 0.0, 0.3);
    let cfg = model::sample::SampleCfg { temp: 1.0, top_k: 16, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
    let pol = policy();

    let draft_one = |d: &mut Qwen4DFlash2Gpu, seed: u64, with_peer: bool| -> Result<Df2DraftTree> {
        let mut drafts = vec![LaneDraft {
            lane: 0,
            anchor_tok: 11,
            anchor_emb: &emb,
            ctx_pos: 16,
            max_drafts: 7,
            policy: &pol,
            verify_all: true,
            burst_alt: None,
            stoch: Some((&cfg, seed)),
        }];
        if with_peer {
            drafts.push(LaneDraft {
                lane: 1,
                anchor_tok: 22,
                anchor_emb: &emb,
                ctx_pos: 16,
                max_drafts: 7,
                policy: &pol,
                verify_all: true,
                burst_alt: None,
                stoch: Some((&cfg, seed ^ 0x55AA)),
            });
        }
        let mut trees = vec![Df2DraftTree::default(); drafts.len()];
        d.lanes_commit_and_draft(&gpu, &[], &[], &drafts, &mut trees)?;
        Ok(trees.remove(0))
    };

    let t_a = draft_one(&mut d, 101, false)?;
    let t_a_peer = draft_one(&mut d, 101, true)?;
    let t_b = draft_one(&mut d, 202, false)?;
    assert_eq!(t_a.tokens, t_a_peer.tokens, "peer lane must not change stochastic tree");
    assert_eq!(t_a.parents, t_a_peer.parents);
    assert_eq!(t_a.proposals, t_a_peer.proposals);
    assert_eq!(t_a.tokens.len(), 8);
    assert_eq!(t_a.proposals.len(), t_a.tokens.len());
    assert_eq!(t_a.is_deterministic.len(), t_a.tokens.len());
    // Root proposal must be normalized.
    let root_sum: f32 = t_a.proposals[0].probs.iter().sum();
    assert!((root_sum - 1.0).abs() < 1e-4, "root proposal sum {root_sum}");
    // ZERO-BIAS INVARIANT: `cum_probs` must be bit-identical across different stochastic seeds!
    assert_eq!(
        t_a.cum_probs.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        t_b.cum_probs.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        "cum_probs must not depend on stochastic draws"
    );
    assert_ne!(t_a.tokens, t_b.tokens, "different seeds should draw different stochastic trees");
    Ok(())
}

/// Single-stream M5+ NAX (`pipe_q4_mm_prefill_nax_opt`) + interleaved commit/propose parity against the non-NAX
/// `pipe_q4_mm` + sequential commit baseline (`LUNATIC_DFLASH2_SINGLE_NAX=0`).
#[test]
fn single_stream_nax_matches_non_nax_and_interleaved_commit() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if !gpu.has_nax() {
        return Ok(());
    }
    let toy = Toy::new_with_inter(4096)?;
    // SAFETY: under `GPU_TEST_LOCK`.
    unsafe { std::env::remove_var("LUNATIC_DFLASH2_SINGLE_NAX") };
    let mut d_nax = toy.drafter(&gpu)?;
    let mut d_seq = toy.drafter(&gpu)?;
    unsafe { std::env::set_var("LUNATIC_DFLASH2_SINGLE_NAX", "0") };
    let mut d_ref = toy.drafter(&gpu)?;
    unsafe { std::env::remove_var("LUNATIC_DFLASH2_SINGLE_NAX") };

    assert!(d_nax.uses_single_nax(), "M5+ single-stream drafter should enable NAX projections");
    assert!(!d_ref.uses_single_nax(), "LUNATIC_DFLASH2_SINGLE_NAX=0 must disable single-stream NAX");

    let mut rng = Rng(0xABCD_1010_2020_3030);
    let pol = policy();
    let mut pos = 0u32;
    let init_taps = rng.f16s(20 * N_TAPS * H, 1.0);
    for d in [&mut d_nax, &mut d_seq, &mut d_ref] {
        d.reset_state(&gpu)?;
        write_taps(&gpu, d.taps_buf(), 0, &init_taps)?;
        d.commit_staged_taps(&gpu, 20, 0)?;
    }
    pos += 20;

    let (mut same_vs_ref, mut same_vs_seq, mut worst_prob_ref, mut worst_prob_seq) = (0usize, 0usize, 0.0f32, 0.0f32);
    let rounds = 24usize;
    for r in 0..rounds {
        // Cover n_commit = 0, 1..=4, 5..=8 and wrap past WINDOW=64.
        let count = [0, 1, 2, 3, 4, 5, 6, 7, 8][r % 9];
        let taps = rng.f16s(count * N_TAPS * H, 1.0);
        let tok = rng.below(VOCAB) as u32;
        let emb = rng.f32s(H, 0.0, 0.3);
        let next_pos = pos + count as u32;

        let mut t_nax = Df2DraftTree::default();
        if count > 0 {
            write_taps(&gpu, d_nax.taps_buf(), 0, &taps)?;
        }
        d_nax.propose_tree_with_commit(&gpu, tok, &emb, next_pos, Some((None, count, pos)), 7, &pol, true, true, None, &mut t_nax)?;

        let mut t_seq = Df2DraftTree::default();
        if count > 0 {
            write_taps(&gpu, d_seq.taps_buf(), 0, &taps)?;
            d_seq.commit_staged_taps(&gpu, count, pos)?;
        }
        d_seq.propose_tree(&gpu, tok, &emb, next_pos, 7, &pol, true, true, None, &mut t_seq)?;

        let mut t_ref = Df2DraftTree::default();
        if count > 0 {
            write_taps(&gpu, d_ref.taps_buf(), 0, &taps)?;
        }
        d_ref.propose_tree_with_commit(&gpu, tok, &emb, next_pos, Some((None, count, pos)), 7, &pol, true, true, None, &mut t_ref)?;

        if t_nax.tokens == t_ref.tokens && t_nax.parents == t_ref.parents {
            same_vs_ref += 1;
            let off = t_nax.cum_probs.iter().zip(&t_ref.cum_probs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            worst_prob_ref = worst_prob_ref.max(off);
        }
        if t_nax.tokens == t_seq.tokens && t_nax.parents == t_seq.parents {
            same_vs_seq += 1;
            let off = t_nax.cum_probs.iter().zip(&t_seq.cum_probs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            worst_prob_seq = worst_prob_seq.max(off);
        }
        pos = next_pos;
    }

    let r_nax = rings(&gpu, &d_nax, None)?;
    let r_seq = rings(&gpu, &d_seq, None)?;
    let r_ref = rings(&gpu, &d_ref, None)?;
    let rms = |a: &[u16], b: &[u16]| -> f64 {
        let f = |x: u16| f16::from_bits(x).to_f64();
        let (o, s) = a.iter().zip(b).fold((0.0, 0.0), |(o, s), (&a, &b)| (o + (f(a) - f(b)).powi(2), s + f(b).powi(2)));
        (o / s.max(1e-12)).sqrt()
    };
    let rms_ref = rms(&r_nax, &r_ref);
    let rms_seq = rms(&r_nax, &r_seq);
    eprintln!(
        "single-NAX parity: vs ref {same_vs_ref}/{rounds} trees (max prob diff {worst_prob_ref:.5}, ring RMS {rms_ref:.6}); vs seq {same_vs_seq}/{rounds} trees (max prob diff {worst_prob_seq:.5}, ring RMS {rms_seq:.6})"
    );
    assert!(rms_ref < 0.01 && rms_seq < 0.01, "ring RMS too large: ref={rms_ref} seq={rms_seq}");
    assert!(same_vs_ref * 4 >= rounds * 3, "too many tree diffs vs non-NAX: {same_vs_ref}/{rounds}");
    assert!(same_vs_seq * 4 >= rounds * 3, "too many tree diffs vs sequential commit: {same_vs_seq}/{rounds}");
    Ok(())
}

/// Production `tap_rows = 32` (`PASS_ROWS`) multi-lane rounds: commits `<= 16`, straddling `16`, `> 16`,
/// and flush-only (`drafts = &[]`) must match running each lane alone bit-for-bit, with NaN in all unused rows.
#[test]
fn lanes_tap_rows_32_le16_gt16_and_flush_only_match_alone() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if !gpu.has_nax() {
        return Ok(());
    }
    let toy = Toy::new()?;
    let mut together = toy.drafter(&gpu)?;
    let mut apart = toy.drafter(&gpu)?;
    together.enable_lanes(&gpu, 3, 32)?;
    apart.enable_lanes(&gpu, 3, 8)?;
    let mut rng = Rng(0x3232_1616_0001);
    let mut pos = [0u32; 3];
    for lane in 0..3 {
        let init = rng.f16s(16 * N_TAPS * H, 1.0);
        for d in [&mut together, &mut apart] {
            d.reset_state(&gpu)?;
            write_taps(&gpu, d.taps_buf(), 0, &init)?;
            d.commit_staged_taps(&gpu, 16, 0)?;
            let mut items = Vec::new();
            d.append_lane_from_live(lane, &mut items);
            gpu.run_items(&items, 1)?;
        }
        pos[lane] = 16;
    }
    // (rows_for_lanes_0_1_2, counts_0_1_2, draft_mask)
    let cases: &[([usize; 3], [usize; 3], [bool; 3])] = &[
        ([0, 4, 8], [4, 4, 4], [true, true, true]),       // commit_end = 12 <= 16
        ([0, 12, 16], [4, 4, 0], [true, true, false]),    // commit_end = 16 <= 16
        ([14, 20, 26], [4, 4, 4], [true, true, true]),    // straddles 16, commit_end = 30 > 16
        ([24, 0, 0], [8, 0, 0], [true, false, false]),    // strictly > 16, commit_end = 32
        ([0, 5, 10], [3, 4, 5], [false, false, false]),   // flush-only <= 16
        ([18, 22, 27], [3, 4, 5], [false, false, false]), // flush-only > 16
        ([0, 0, 0], [0, 0, 0], [true, true, true]),       // draft-only (no commits)
    ];
    for &(rows, counts, do_draft) in cases {
        let mut turns = Vec::new();
        let mut turn_rows = Vec::new();
        for lane in 0..3 {
            let count = counts[lane];
            let cpos = pos[lane];
            pos[lane] += count as u32;
            let taps = rng.f16s(count * N_TAPS * H, 1.0);
            let draft = do_draft[lane].then(|| (rng.below(VOCAB) as u32, rng.f32s(H, 0.0, 0.3), 7));
            if count > 0 || draft.is_some() {
                turns.push(Turn { lane, taps, commit_pos: cpos, draft, ctx_pos: pos[lane], verify_all: true, burst: None });
                turn_rows.push(rows[lane]);
            }
        }
        let got = round(&gpu, &mut together, &turns, &turn_rows, |l| l)?;
        let mut gi = got.iter();
        for t in &turns {
            let alone = round(&gpu, &mut apart, std::slice::from_ref(t), &[0], |l| l)?;
            if t.draft.is_some() {
                let tree = gi.next().context("missing tree")?;
                assert!(same_bits(tree, &alone[0]), "lane {} tree mismatch for rows={rows:?} counts={counts:?}", t.lane);
            }
        }
    }
    for lane in 0..3 {
        assert_eq!(rings(&gpu, &together, Some(lane))?, rings(&gpu, &apart, Some(lane))?, "lane {lane} ring mismatch");
    }
    Ok(())
}

/// Async single-lane (`submit_propose_with_commit_async` / `finish_propose_tree`) and async multi-lane
/// (`submit_lanes_commit_and_draft_async` / `finish_lanes_draft`) must match their synchronous counterparts
/// bit-for-bit, populate valid `budget_labels` for `VerifyBudget`, and drain cleanly when cancelled.
#[test]
fn async_commit_and_draft_matches_sync_bit_for_bit() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    if !gpu.has_nax() {
        return Ok(());
    }
    let toy = Toy::new()?;
    let mut d_sync = toy.drafter(&gpu)?;
    let mut d_async = toy.drafter(&gpu)?;
    d_sync.enable_lanes(&gpu, 3, 16)?;
    d_async.enable_lanes(&gpu, 3, 16)?;

    let mut rng = Rng(0xA57C_0001);
    let init_taps = rng.f16s(16 * N_TAPS * H, 1.0);
    for d in [&mut d_sync, &mut d_async] {
        d.reset_state(&gpu)?;
        write_taps(&gpu, d.taps_buf(), 0, &init_taps)?;
        d.commit_staged_taps(&gpu, 16, 0)?;
        for lane in 0..3 {
            let mut items = Vec::new();
            d.append_lane_from_live(lane, &mut items);
            gpu.run_items(&items, 1)?;
        }
    }

    let mut pol = policy();
    let mut budget = VerifyBudget::new();
    let mut pos = 16u32;
    for r in 0..6 {
        let count = 1 + (r % 4);
        let taps = rng.f16s(count * N_TAPS * H, 1.0);
        let tok = rng.below(VOCAB) as u32;
        let emb = rng.f32s(H, 0.0, 0.3);

        write_taps(&gpu, d_sync.taps_buf(), 0, &taps)?;
        write_taps(&gpu, d_async.taps_buf(), 0, &taps)?;
        let mut t_sync = Df2DraftTree::default();
        let mut t_async = Df2DraftTree::default();
        d_sync.propose_tree_with_commit(&gpu, tok, &emb, pos + count as u32, Some((None, count, pos)), 7, &pol, true, true, None, &mut t_sync)?;

        let pending = d_async.submit_propose_with_commit_async(&gpu, tok, &emb, pos + count as u32, Some((None, count, pos)))?;
        // Simulate host CPU work overlapped behind in-flight GPU commit+draft.
        let _host_spin: u64 = (0..1000u64).fold(0, |a, b| a.wrapping_add(b * 3));
        d_async.finish_propose_tree(&gpu, pending, 7, &pol, true, true, None, None, &mut t_async)?;

        assert!(same_bits(&t_sync, &t_async), "single-lane async mismatch at round {r}");
        let labels = t_async.budget_labels(&[1], tok.wrapping_add(1));
        assert!(!labels.is_empty(), "draft tree must emit VerifyBudget labels");
        budget.observe_one(false, &labels);
        pol.set_acceptance(budget.acceptance(false));

        // 3-lane async vs sync
        let ltaps = rng.f16s(12 * N_TAPS * H, 1.0);
        write_taps(&gpu, d_sync.lane_taps_buf(), 0, &ltaps)?;
        write_taps(&gpu, d_async.lane_taps_buf(), 0, &ltaps)?;
        let commits: Vec<_> = (0..3).map(|lane| LaneCommit { lane, taps_row: 4 * lane, count: 4, start_pos: pos }).collect();
        let embs: Vec<_> = (0..3).map(|_| rng.f32s(H, 0.0, 0.3)).collect();
        let drafts: Vec<_> = (0..3)
            .map(|lane| LaneDraft {
                lane,
                anchor_tok: tok + lane as u32,
                anchor_emb: &embs[lane],
                ctx_pos: pos + 4,
                max_drafts: 7,
                policy: &pol,
                verify_all: true,
                burst_alt: None,
                stoch: None,
            })
            .collect();
        let anchors: Vec<_> = drafts
            .iter()
            .map(|d| LaneDraftAnchor {
                lane: d.lane,
                anchor_tok: d.anchor_tok,
                anchor_emb: d.anchor_emb,
                ctx_pos: d.ctx_pos,
                max_drafts: d.max_drafts,
            })
            .collect();
        let mut tr_sync = vec![Df2DraftTree::default(); 3];
        let mut tr_async = vec![Df2DraftTree::default(); 3];
        d_sync.lanes_commit_and_draft(&gpu, &[], &commits, &drafts, &mut tr_sync)?;
        let lp = d_async.submit_lanes_commit_and_draft_async(&gpu, &[], &commits, &anchors)?;
        d_async.finish_lanes_draft(&gpu, lp, &drafts, &mut tr_async)?;
        for lane in 0..3 {
            assert!(same_bits(&tr_sync[lane], &tr_async[lane]), "3-lane async mismatch round {r} lane {lane}");
        }
        pos += 4;
    }
    // Verify drain helpers work cleanly on in-flight tickets.
    let emb = rng.f32s(H, 0.0, 0.3);
    let p1 = d_async.submit_propose_with_commit_async(&gpu, 7, &emb, pos, None)?;
    assert!(d_async.drain_pending_draft(&gpu, p1)? >= 0.0);
    let a = [LaneDraftAnchor { lane: 0, anchor_tok: 7, anchor_emb: &emb, ctx_pos: pos, max_drafts: 7 }];
    let p2 = d_async.submit_lanes_commit_and_draft_async(&gpu, &[], &[], &a)?;
    assert!(d_async.drain_pending_lanes_draft(&gpu, p2)? >= 0.0);
    assert_eq!(rings(&gpu, &d_sync, None)?, rings(&gpu, &d_async, None)?);
    for lane in 0..3 {
        assert_eq!(rings(&gpu, &d_sync, Some(lane))?, rings(&gpu, &d_async, Some(lane))?);
    }

    // Verify `finish_lanes_draft` respects a tightened `max_drafts` (including 0) passed at finish time.
    let p3 = d_async.submit_lanes_commit_and_draft_async(&gpu, &[], &[], &a)?;
    let d_clamped = [LaneDraft {
        lane: 0,
        anchor_tok: 7,
        anchor_emb: &emb,
        ctx_pos: pos,
        max_drafts: 2,
        policy: &pol,
        verify_all: true,
        burst_alt: None,
        stoch: None,
    }];
    let mut tr_clamped = vec![Df2DraftTree::default(); 1];
    d_async.finish_lanes_draft(&gpu, p3, &d_clamped, &mut tr_clamped)?;
    assert!(
        tr_clamped[0].tokens.len() <= 3,
        "finish_lanes_draft must respect max_drafts=2, got {} nodes",
        tr_clamped[0].tokens.len()
    );
    Ok(())
}

/// `QWEN4_GGUF=<trunk> QWEN4_DRAFT=<DFlash 2 drafter> cargo test --release --features metal -p model --test
/// qwen4_dflash2_lanes -- --ignored --nocapture`: a round of 1 to 4 lanes, each committing 4 random taps and drafting,
/// against the single-lane drafter doing the same for one. Loads nothing of the trunk but its LM head,
/// from the `.qsc` beside it.
#[test]
#[ignore = "needs QWEN4_GGUF and QWEN4_DRAFT"]
fn time_lanes_on_a_real_drafter() -> Result<()> {
    let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = |var: &str| std::env::var(var).with_context(|| format!("set {var}")).map(std::path::PathBuf::from);
    let gpu = Gpu::new()?;
    let trunk = path("QWEN4_GGUF")?;
    let target = Gguf::open(&trunk)?;
    let sc = Sidecar::open(&trunk.with_extension("qsc"))?;
    // SAFETY: as in `Toy::new`.
    unsafe { std::env::remove_var("LUNATIC_DFLASH2_VOCAB") };
    let mut d = Qwen4DFlash2Gpu::open(&path("QWEN4_DRAFT")?, &target, &sc, &gpu, 64)?;
    let t0 = std::time::Instant::now();
    d.enable_lanes(&gpu, 4, 16)?;
    eprintln!("enable_lanes: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let row = d.cfg.target_layers.len() * d.cfg.h;
    let mut rng = Rng(77);
    let taps = rng.f16s(16 * row, 1.0);
    gpu.write_buf(d.lane_taps_buf(), bytemuck::cast_slice(&taps))?;
    gpu.write_buf_at(d.taps_buf(), 0, bytemuck::cast_slice(&taps))?;
    let emb = rng.f32s(d.cfg.h, 0.0, 0.05);
    let policy = policy();
    // Milliseconds in all and on the GPU, by lanes; 0 is the single-lane drafter.
    let mut ms = vec![(Vec::new(), Vec::new()); 5];
    for r in 0..44u32 {
        let pos = 3000 + 4 * r; // the window is full
        for (lanes, ms) in ms.iter_mut().enumerate() {
            let t0 = std::time::Instant::now();
            let gpu_secs = if lanes == 0 {
                let mut tree = Df2DraftTree::default();
                d.propose_tree_with_commit(&gpu, 100, &emb, pos + 4, Some((None, 4, pos)), 7, &policy, true, true, None, &mut tree)?
            } else {
                let commits: Vec<_> = (0..lanes).map(|lane| LaneCommit { lane, taps_row: 4 * lane, count: 4, start_pos: pos }).collect();
                let drafts: Vec<_> = (0..lanes)
                    .map(|lane| LaneDraft {
                        lane,
                        anchor_tok: 100,
                        anchor_emb: &emb,
                        ctx_pos: pos + 4,
                        max_drafts: 7,
                        policy: &policy,
                        verify_all: true,
                        burst_alt: None,
                        stoch: None,
                    })
                    .collect();
                let mut trees = vec![Df2DraftTree::default(); lanes];
                d.lanes_commit_and_draft(&gpu, &[], &commits, &drafts, &mut trees)?
            };
            if r >= 4 {
                ms.0.push(t0.elapsed().as_secs_f64() * 1e3);
                ms.1.push(gpu_secs * 1e3);
            }
        }
    }
    for (lanes, (wall, on_gpu)) in ms.iter_mut().enumerate() {
        wall.sort_by(f64::total_cmp);
        on_gpu.sort_by(f64::total_cmp);
        let name = if lanes == 0 { "single-lane drafter".into() } else { format!("{lanes} lanes") };
        eprintln!("{name}: median {:.2} ms [{:.2}-{:.2}], GPU {:.2} ms", wall[20], wall[2], wall[37], on_gpu[20]);
    }
    eprintln!("{}", d.profile_gpu_breakdown(&gpu, 3)?);

    // Exact A/B/A/B benchmark + parity check vs `LUNATIC_DF2_KSPLIT=0` baseline on the real drafter!
    unsafe { std::env::set_var("LUNATIC_DF2_KSPLIT", "0") };
    let mut d_base = Qwen4DFlash2Gpu::open(&path("QWEN4_DRAFT")?, &target, &sc, &gpu, 64)?;
    d_base.enable_lanes(&gpu, 4, 16)?;
    unsafe { std::env::remove_var("LUNATIC_DF2_KSPLIT") };

    // 1. Parity check: commit 20 taps + 12 rounds of commit(4)+draft on 1-lane and 3-lane.
    let init_taps = rng.f16s(20 * row, 0.5);
    for dr in [&mut d, &mut d_base] {
        dr.reset_state(&gpu)?;
        write_taps(&gpu, dr.taps_buf(), 0, &init_taps)?;
        dr.commit_staged_taps(&gpu, 20, 0)?;
        for lane in 0..3 {
            let mut items = Vec::new();
            dr.append_lane_from_live(lane, &mut items);
            gpu.run_items(&items, 1)?;
        }
    }
    let mut same_1l = 0usize;
    let mut same_3l = 0usize;
    let mut max_pdiff_1l = 0.0f32;
    let mut max_pdiff_3l = 0.0f32;
    let n_par = 12usize;
    for r in 0..n_par {
        let pos = 20 + (r as u32) * 4;
        let round_taps = rng.f16s(12 * row, 0.5);
        let tok = 100 + r as u32 * 13;
        let e = rng.f32s(d.cfg.h, 0.0, 0.05);

        // Single-lane parity
        let mut t_opt = Df2DraftTree::default();
        let mut t_bas = Df2DraftTree::default();
        gpu.write_buf_at(d.taps_buf(), 0, bytemuck::cast_slice(&round_taps[..4 * row]))?;
        gpu.write_buf_at(d_base.taps_buf(), 0, bytemuck::cast_slice(&round_taps[..4 * row]))?;
        d.propose_tree_with_commit(&gpu, tok, &e, pos + 4, Some((None, 4, pos)), 7, &policy, true, true, None, &mut t_opt)?;
        d_base.propose_tree_with_commit(&gpu, tok, &e, pos + 4, Some((None, 4, pos)), 7, &policy, true, true, None, &mut t_bas)?;
        if t_opt.tokens == t_bas.tokens && t_opt.parents == t_bas.parents {
            same_1l += 1;
            let pd = t_opt.cum_probs.iter().zip(&t_bas.cum_probs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            max_pdiff_1l = max_pdiff_1l.max(pd);
        }

        // 3-lane parity
        gpu.write_buf_at(d.lane_taps_buf(), 0, bytemuck::cast_slice(&round_taps))?;
        gpu.write_buf_at(d_base.lane_taps_buf(), 0, bytemuck::cast_slice(&round_taps))?;
        let commits: Vec<_> = (0..3).map(|lane| LaneCommit { lane, taps_row: 4 * lane, count: 4, start_pos: pos }).collect();
        let drafts: Vec<_> = (0..3)
            .map(|lane| LaneDraft {
                lane,
                anchor_tok: tok + lane as u32,
                anchor_emb: &e,
                ctx_pos: pos + 4,
                max_drafts: 7,
                policy: &policy,
                verify_all: true,
                burst_alt: None,
                stoch: None,
            })
            .collect();
        let mut tr_opt = vec![Df2DraftTree::default(); 3];
        let mut tr_bas = vec![Df2DraftTree::default(); 3];
        d.lanes_commit_and_draft(&gpu, &[], &commits, &drafts, &mut tr_opt)?;
        d_base.lanes_commit_and_draft(&gpu, &[], &commits, &drafts, &mut tr_bas)?;
        for lane in 0..3 {
            if tr_opt[lane].tokens == tr_bas[lane].tokens && tr_opt[lane].parents == tr_bas[lane].parents {
                same_3l += 1;
                let pd = tr_opt[lane].cum_probs.iter().zip(&tr_bas[lane].cum_probs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                max_pdiff_3l = max_pdiff_3l.max(pd);
            }
        }
    }
    let rms = |a: &[u16], b: &[u16]| -> f64 {
        let f = |x: u16| f16::from_bits(x).to_f64();
        let (o, s) = a.iter().zip(b).fold((0.0, 0.0), |(o, s), (&a, &b)| (o + (f(a) - f(b)).powi(2), s + f(b).powi(2)));
        (o / s.max(1e-12)).sqrt()
    };
    let ring_rms_1l = rms(&rings(&gpu, &d, None)?, &rings(&gpu, &d_base, None)?);
    let mut ring_rms_3l = 0.0f64;
    for lane in 0..3 {
        ring_rms_3l = ring_rms_3l.max(rms(&rings(&gpu, &d, Some(lane))?, &rings(&gpu, &d_base, Some(lane))?));
    }
    eprintln!(
        "Real drafter parity vs KSPLIT=0: 1-lane {same_1l}/{n_par} exact trees (max prob diff {max_pdiff_1l:.6}, ring RMS {ring_rms_1l:.6}), 3-lane {same_3l}/{} exact trees (max prob diff {max_pdiff_3l:.6}, ring RMS {ring_rms_3l:.6})",
        n_par * 3
    );
    assert!(ring_rms_1l < 0.01 && ring_rms_3l < 0.005, "ring RMS too large: 1l={ring_rms_1l} 3l={ring_rms_3l}");
    assert!(max_pdiff_1l < 0.05 && max_pdiff_3l < 0.02, "prob diff too large: 1l={max_pdiff_1l} 3l={max_pdiff_3l}");

    // 2. Interleaved A/B/A/B/A/B (3 trials x 20 rounds each) for 1-lane and 3-lane at full 2048-token window!
    gpu.write_buf(d.lane_taps_buf(), bytemuck::cast_slice(&taps))?;
    gpu.write_buf_at(d.taps_buf(), 0, bytemuck::cast_slice(&taps))?;
    gpu.write_buf(d_base.lane_taps_buf(), bytemuck::cast_slice(&taps))?;
    gpu.write_buf_at(d_base.taps_buf(), 0, bytemuck::cast_slice(&taps))?;
    let mut ab_1l = ([0.0f64; 3], [0.0f64; 3]); // (base_gpu_ms, opt_gpu_ms)
    let mut ab_3l = ([0.0f64; 3], [0.0f64; 3]);
    let mut ab_1l_w = ([0.0f64; 3], [0.0f64; 3]);
    let mut ab_3l_w = ([0.0f64; 3], [0.0f64; 3]);
    let run_block = |dr: &mut Qwen4DFlash2Gpu, lanes: usize| -> Result<(f64, f64)> {
        let mut g = Vec::with_capacity(20);
        let mut w = Vec::with_capacity(20);
        for r in 0..22u32 {
            let pos = 3000 + 4 * r;
            let t0 = std::time::Instant::now();
            let gs = if lanes == 0 {
                let mut tree = Df2DraftTree::default();
                dr.propose_tree_with_commit(&gpu, 100, &emb, pos + 4, Some((None, 4, pos)), 7, &policy, true, true, None, &mut tree)?
            } else {
                let commits: Vec<_> = (0..lanes).map(|lane| LaneCommit { lane, taps_row: 4 * lane, count: 4, start_pos: pos }).collect();
                let drafts: Vec<_> = (0..lanes)
                    .map(|lane| LaneDraft {
                        lane, anchor_tok: 100, anchor_emb: &emb, ctx_pos: pos + 4, max_drafts: 7,
                        policy: &policy, verify_all: true, burst_alt: None, stoch: None,
                    })
                    .collect();
                let mut trees = vec![Df2DraftTree::default(); lanes];
                dr.lanes_commit_and_draft(&gpu, &[], &commits, &drafts, &mut trees)?
            };
            if r >= 2 {
                g.push(gs * 1e3);
                w.push(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        g.sort_by(f64::total_cmp);
        w.sort_by(f64::total_cmp);
        Ok((g[10], w[10]))
    };
    for trial in 0..3 {
        let (bg1, bw1) = run_block(&mut d_base, 0)?;
        let (og1, ow1) = run_block(&mut d, 0)?;
        let (bg3, bw3) = run_block(&mut d_base, 3)?;
        let (og3, ow3) = run_block(&mut d, 3)?;
        ab_1l.0[trial] = bg1; ab_1l.1[trial] = og1;
        ab_1l_w.0[trial] = bw1; ab_1l_w.1[trial] = ow1;
        ab_3l.0[trial] = bg3; ab_3l.1[trial] = og3;
        ab_3l_w.0[trial] = bw3; ab_3l_w.1[trial] = ow3;
    }
    let fmt3 = |mut a: [f64; 3]| { a.sort_by(f64::total_cmp); format!("{:.2} ms [{:.2}-{:.2}]", a[1], a[0], a[2]) };
    eprintln!("A/B/A/B 1-lane GPU : base {} -> opt {}", fmt3(ab_1l.0), fmt3(ab_1l.1));
    eprintln!("A/B/A/B 1-lane wall: base {} -> opt {}", fmt3(ab_1l_w.0), fmt3(ab_1l_w.1));
    eprintln!("A/B/A/B 3-lane GPU : base {} -> opt {}", fmt3(ab_3l.0), fmt3(ab_3l.1));
    eprintln!("A/B/A/B 3-lane wall: base {} -> opt {}", fmt3(ab_3l_w.0), fmt3(ab_3l_w.1));
    Ok(())
}
