//! Muse Glimmer 1.5 text decoder. Metal reads mixed quantized and floating-point matrices directly from GGUF.
use crate::burst_draft::{ShadowBurstDrafter, SpecGovernor};
use crate::sample::{self, Rng, SampleCfg};
use anyhow::{ensure, Context, Result};
use gguf::Gguf;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

const GLIMMER_METAL_KV_MAGIC: u32 = 0x534D_4C47; // "GLMS"
const GLIMMER_METAL_KV_VERSION: u32 = 1;
const GLIMMER_METAL_KV_MIN_TOKENS: usize = 16;

fn gl_metal_kv_ident(path: &Path) -> [u64; 3] {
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

pub const CHUNK: u32 = 64;
const MAX_CHUNK: u32 = 256;
const MAX_SEGS: u32 = 32;
const FRAME_WORDS: u32 = 8 + 2 * MAX_CHUNK + MAX_SEGS;
const WINDOW: u32 = 2048;
const GLIMMER_BANK_STRIDE: usize = 512;

fn common_prefix_len_gl(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
fn compact_ring_kv_items<'a>(
    buf: &'a Buf,
    ring: usize,
    row_bytes: usize,
    start: usize,
    path: &[usize],
    emitted: usize,
    out: &mut Vec<Item<'a>>,
) {
    let len = emitted.min(path.len());
    for r in 1..len {
        let src = path[r];
        if src == r {
            continue;
        }
        let src_off = (((start + src) % ring) * row_bytes) as u64;
        let dst_off = (((start + r) % ring) * row_bytes) as u64;
        out.push(Item::Copy(buf, src_off, buf, dst_off, row_bytes as u64));
    }
}

fn advise_gguf_willneed(g: &Gguf, budget: u64) {
    #[cfg(unix)]
    {
        let (map, _) = g.primary_mapping();
        if map.len() >= (64 << 20)
            && (map.len() as u64) <= budget
            && !matches!(
                std::env::var("LUNATIC_QSC_WILLNEED").ok().as_deref(),
                Some("0" | "false")
            )
        {
            unsafe {
                let _ = libc::madvise(
                    map.as_ptr() as *mut libc::c_void,
                    map.len(),
                    libc::MADV_WILLNEED,
                );
            }
        }
    }
}

pub fn kv_q8_enabled() -> bool {
    std::env::var("LUNATIC_GLIMMER_KV_Q8")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

pub(super) fn decode_ahead_enabled() -> bool {
    !matches!(
        std::env::var("LUNATIC_DECODE_AHEAD").ok().as_deref(),
        Some("0" | "false" | "off")
    )
}

pub(super) fn force_item_barrier(item: &mut Item<'_>) {
    match item {
        Item::Dispatch2(_, _, _, _, bar)
        | Item::Dispatch3(_, _, _, _, _, bar)
        | Item::DispatchIndirect(_, _, _, _, bar)
        | Item::Fill(_, _, _, _, bar) => *bar = true,
        _ => {}
    }
}

pub(super) fn kv_row_bytes(kv_q8: bool, kv_paged: bool) -> u64 {
    if kv_q8 {
        if kv_paged { 2 * 65 * 4 } else { 2 * 68 * 4 }
    } else {
        2 * 128 * 4
    }
}

fn kv_bytes_for(ctx: u32, chunk: u32, kv_q8: bool, kv_paged: bool) -> u64 {
    (13 * u64::from(ctx) + 39 * u64::from(ctx.min(WINDOW + chunk))) * kv_row_bytes(kv_q8, kv_paged)
}

fn clamp_chunk_override(parsed: u32, ctx: u32, slots: usize) -> Option<u32> {
    if !matches!(parsed, 64 | 128 | 256 | 512 | 1024 | 2048) {
        return None;
    }
    // Multi-slot `BATCH_META` holds at most 1024 rows and 1024 tiles per wave.
    let slot_cap = if slots > 1 { 1024 } else { 2048 };
    let cap = slot_cap.min(ctx.max(CHUNK));
    let mut c = parsed.min(slot_cap);
    while c > cap && c > CHUNK {
        c /= 2;
    }
    Some(c)
}

fn parse_chunk_override(raw: Option<&str>, ctx: u32, slots: usize) -> Option<u32> {
    let parsed = raw?.trim().parse::<u32>().ok()?;
    clamp_chunk_override(parsed, ctx, slots)
}

fn resolve_chunk_override(
    cli_chunk: Option<usize>,
    env_raw: Option<&str>,
    ctx: u32,
    slots: usize,
) -> Result<Option<u32>> {
    if let Some(req) = cli_chunk {
        let Some(c) = u32::try_from(req).ok().and_then(|v| clamp_chunk_override(v, ctx, slots)) else {
            anyhow::bail!(
                "Muse Glimmer Metal --chunk must be one of 64, 128, 256, 512, 1024, 2048 (got {req})"
            );
        };
        return Ok(Some(c));
    }
    Ok(parse_chunk_override(env_raw, ctx, slots))
}

fn choose_chunk(
    g: &Gguf,
    gpu: &Gpu,
    ctx: u32,
    draft_bytes: u64,
    streaming: bool,
    kv_q8: bool,
    q4ku: bool,
    slots: usize,
    cli_chunk: Option<usize>,
) -> Result<u32> {
    let env_raw = std::env::var("LUNATIC_GLIMMER_CHUNK").ok();
    let override_chunk = resolve_chunk_override(cli_chunk, env_raw.as_deref(), ctx, slots)?;
    if streaming || !gpu.has_metal4() || ctx <= CHUNK {
        if let Some(req) = cli_chunk {
            if req != CHUNK as usize {
                eprintln!(
                    "warning: Muse Glimmer Metal forced chunk={CHUNK} (streaming={streaming}, metal4={}, ctx={ctx}); ignoring --chunk {req}",
                    gpu.has_metal4()
                );
            }
        }
        return Ok(CHUNK);
    }
    if let Some(parsed) = override_chunk {
        if let Some(req) = cli_chunk {
            if req != parsed as usize {
                eprintln!(
                    "warning: Muse Glimmer Metal clamped --chunk {req} to {parsed} (ctx={ctx}, slots={slots})"
                );
            }
        }
        return Ok(parsed);
    }
    let budget = gpu.device_local_heap_bytes();
    let weights = if q4ku {
        (g.primary_mapping().0.len() as u64 * 132) / 144 + (draft_bytes * 132) / 144
    } else {
        g.primary_mapping().0.len() as u64 + draft_bytes
    };
    let nax_ok = attn_nax::attn_nax_enabled(gpu);
    let candidates: &[u32] = if q4ku { &[1024, 512, 256, CHUNK] } else { &[MAX_CHUNK, CHUNK] };
    for &c in candidates {
        if c > ctx && c > CHUNK {
            continue;
        }
        let swa_ring = ctx.min(WINDOW + c);
        let paged = (!kv_q8 || nax_ok) && ctx.is_multiple_of(32) && swa_ring.is_multiple_of(32);
        let row_b = kv_row_bytes(kv_q8, paged);
        let swa_ring = u64::from(swa_ring);
        let mut kv = kv_bytes_for(ctx, c, kv_q8, paged);
        if slots > 1 {
            let extra = (slots - 1) as u64;
            let min_extra_glob = u64::from(ctx.min(4096));
            kv += extra * 39 * swa_ring * row_b;
            kv += extra * 13 * min_extra_glob * row_b;
            if draft_bytes > 0 {
                kv += extra * 5 * swa_ring * 1024 * 4;
            }
        }
        // Scale scratch estimate with chunk (256 -> ~1.1 GiB, 1024 -> ~1.55 GiB).
        let scratch_est = (1050u64 + u64::from(c) / 2) << 20;
        if weights + kv + scratch_est + (2 << 30) <= budget {
            return Ok(c);
        }
    }
    Ok(CHUNK)
}

fn reusable(history: &[u32], ids: &[u32], oldest: usize, head: bool) -> usize {
    // Scoring and generation always leave a token to evaluate the output head.
    let end = ids.len().saturating_sub(usize::from(head));
    let hit = history
        .iter()
        .zip(&ids[..end])
        .take_while(|(a, b)| a == b)
        .count();
    // Query `hit` attends to itself plus at most WINDOW-1 previous tokens.
    if hit.saturating_sub(WINDOW as usize - 1) < oldest {
        0
    } else {
        hit
    }
}

/// Prefix length reusable from a ring snapshot taken at `snap_pos` with earliest live entry `snap_oldest`.
/// A ring of `swa_ring` slots taken at `snap_pos` holds `[eff_oldest .. snap_pos)` uncorrupted, so any
/// hit `h <= snap_pos` whose window start `h.saturating_sub(WINDOW - 1) >= eff_oldest` is exact.
fn snapshot_reusable(
    tokens: &[u32],
    snap_pos: usize,
    snap_oldest: usize,
    swa_ring: usize,
    ids: &[u32],
    head: bool,
) -> usize {
    let cap = tokens.len().min(snap_pos);
    let eff_oldest = snap_oldest.max(snap_pos.saturating_sub(swa_ring));
    reusable(&tokens[..cap], ids, eff_oldest, head)
}
#[cfg(target_os = "macos")]
mod ane_ffn;
mod attn_nax;
mod batch;
mod dflash;
mod q4ku;
#[cfg(test)]
mod tests_batch_lookup;
use batch::BatchAttnKind;
pub use batch::{GlimmerPrefillSlot, GlimmerPrefillWaveResult};
use dflash::{Draft, DraftTree, TreeConfig, VerifyMode, MAX_TREE_NODES};
const MSL: &str = concat!(
    include_str!("glimmer.metal"),
    "\n",
    include_str!("glimmer/dflash.metal")
);

/// Keep the normal shared device when the graph fits. Otherwise reserve
/// space for transient weights in two adjacent Metal 3 submissions.
pub fn device(g: &Gguf, ctx: u32) -> Result<Gpu> {
    device_for(g, ctx, 0)
}
fn device_for(g: &Gguf, ctx: u32, draft_bytes: u64) -> Result<Gpu> {
    let gpu = Gpu::new()?;
    let budget = gpu.device_local_heap_bytes();
    let kv = kv_bytes_for(ctx, CHUNK, kv_q8_enabled(), false);
    let weights = g.primary_mapping().0.len() as u64 + draft_bytes;
    if weights + kv + (128 << 20) <= budget || std::env::var("LUNATIC_METAL4").as_deref() == Ok("1")
    {
        return Ok(gpu);
    }
    // Near the working-set limit the striped schedule needs roughly one
    // transient layer per submission. Leave more room for larger models.
    let cap = if std::env::var_os("LUNATIC_GPU_WS_MB").is_some() {
        budget
    } else {
        let margin = if weights + kv <= budget + (1280 << 20) {
            704
        } else {
            1280
        };
        (budget.saturating_sub(margin << 20) / (64 << 20)).max(1) * (64 << 20)
    };
    drop(gpu);
    eprintln!(
        "Glimmer: streaming Metal 3, pinned budget {} MiB",
        cap >> 20
    );
    Gpu::new_streaming(cap)
}

#[cfg(test)]
mod tests;

enum AttnFast {
    Target {
        split1: Pipe,
        split2: Pipe,
        gqa4: Pipe,
        tiled_q: Option<Pipe>,
        nax: Option<attn_nax::TargetAttnNax>,
        nax_batch: Option<attn_nax::TargetAttnNaxBatch>,
    },
    DraftNax {
        nax: attn_nax::DraftAttnNax,
        nax_batch: Option<attn_nax::DraftAttnNaxBatch>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AttnMode {
    Causal,
    Tree,
    Segmented,
}

struct Step {
    pipe: Pipe,
    batch_pipe: Option<Pipe>,
    tiled: Option<[Pipe; 4]>,
    q4ku: Option<[Pipe; 3]>,
    bf16_nax: Option<Pipe>,
    fused_ffn_prefill: Option<Pipe>,
    attn_fast: Option<AttnFast>,
    params: [u32; 8],
    op: u32,
    barrier: bool,
}

fn glimmer_use_mpp(gpu: &Gpu) -> i32 {
    if std::env::var("LUNATIC_GLIMMER_MPP").as_deref() == Ok("0") {
        -1
    } else {
        i32::from(gpu.has_metal4())
    }
}

// Choose the reduction from the logical sequence length, not the number of
// rows packed into a dispatch. Q8 KV can amplify even small rounding changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Projection {
    Decode,
    Tiled(usize),
}

impl Projection {
    fn for_rows(n: u32) -> Self {
        match n {
            1..=2 => Self::Decode,
            3..=8 => Self::Tiled(0),
            9..=16 => Self::Tiled(1),
            17..=32 => Self::Tiled(2),
            _ => Self::Tiled(3),
        }
    }
}

// Replay the same chunk boundaries and reductions as a cold resident prefill,
// even if a prefix hit lands part-way through a chunk. A 33..=48 row tail is
// split to avoid paying for a full 64-row tile.
fn prefill_span(pos: usize, end: usize, chunk: usize) -> (usize, Projection) {
    let offset = pos % chunk;
    let rows = (end - (pos - offset)).min(chunk);
    let (width, done) = if (33..=48).contains(&rows) {
        if offset < 32 { (32, offset) } else { (rows - 32, offset - 32) }
    } else {
        (rows, offset)
    };
    (width - done, Projection::for_rows(width as u32))
}

type DecisionBatch = (Projection, Vec<usize>);

fn decision_batches(
    prefix: usize,
    suffixes: &[&[u32]],
    chunk: usize,
    cap: usize,
) -> (Vec<DecisionBatch>, Vec<usize>) {
    let mut groups = std::collections::BTreeMap::<Projection, Vec<usize>>::new();
    let mut sequential = Vec::new();
    for (i, suf) in suffixes.iter().enumerate() {
        let (span, projection) = prefill_span(prefix, prefix + suf.len(), chunk);
        // A suffix that spans two reductions needs ordinary chunked prefill.
        if suf.len() > cap || span < suf.len() {
            sequential.push(i);
        } else {
            groups.entry(projection).or_default().push(i);
        }
    }
    let mut batches = Vec::new();
    for (projection, indices) in groups {
        let mut batch = Vec::new();
        let mut rows = 0;
        for i in indices {
            if rows + suffixes[i].len() > cap || batch.len() == MAX_SEGS as usize {
                batches.push((projection, std::mem::take(&mut batch)));
                rows = 0;
            }
            batch.push(i);
            rows += suffixes[i].len();
        }
        batches.push((projection, batch));
    }
    (batches, sequential)
}

impl Step {
    pub(super) fn push_batch_items<'a>(
        &'a self,
        total_rows: u32,
        num_tiles: u32,
        kind: BatchAttnKind,
        projection: Projection,
        out: &mut Vec<Item<'a>>,
    ) {
        if matches!(self.op, 2 | 9) {
            let [k, m, ..] = self.params;
            let pipe = self.batch_pipe.as_ref().expect("multi-slot batch KV write pipe");
            out.push(Item::Dispatch2(
                pipe,
                bytemuck::cast_slice(&self.params),
                k + m,
                total_rows,
                self.barrier,
            ));
            return;
        }
        if let Some(a) = &self.attn_fast {
            match a {
                AttnFast::DraftNax { nax_batch: Some(nb), .. } => {
                    nb.push_items(&self.params, num_tiles, total_rows, self.barrier, out);
                    return;
                }
                AttnFast::Target { nax_batch: Some(nb), .. } => {
                    match kind {
                        BatchAttnKind::Decode => {
                            nb.push_decode(&self.params, num_tiles, total_rows, self.barrier, out);
                        }
                        BatchAttnKind::Verify => {
                            nb.push_verify(&self.params, num_tiles, total_rows, self.barrier, out);
                        }
                        BatchAttnKind::Prefill => {
                            nb.push_prefill(&self.params, num_tiles, self.barrier, out);
                        }
                    }
                    return;
                }
                _ => panic!("multi-slot batch attention requires Apple10 TargetAttnNaxBatch/DraftAttnNaxBatch"),
            }
        }
        out.push(self.item_with_projection(total_rows, projection));
    }

    fn push_items<'a>(
        &'a self,
        n: u32,
        projection: Option<Projection>,
        mode: AttnMode,
        use_split_kv: bool,
        out: &mut Vec<Item<'a>>,
    ) {
        if let Some(a) = &self.attn_fast {
            match a {
                AttnFast::DraftNax { nax: dnax, .. } => {
                    dnax.push_items(&self.params, n, self.barrier, out);
                    return;
                }
                AttnFast::Target {
                    split1,
                    split2,
                    gqa4,
                    tiled_q,
                    nax,
                    ..
                } => {
                    if let Some(nax) = nax {
                        if mode == AttnMode::Causal
                            || (mode == AttnMode::Tree && n <= 32)
                            || (mode == AttnMode::Segmented && nax.supports_segmented())
                        {
                            nax.push_items(&self.params, n, mode, use_split_kv, self.barrier, out);
                            return;
                        }
                    }
                    let [heads, ..] = self.params;
                    let groups = heads / 4;
                    let non_causal = mode != AttnMode::Causal;
                    if n == 1 && !non_causal {
                        if use_split_kv {
                            out.push(Item::Dispatch2(
                                split1,
                                bytemuck::cast_slice(&self.params),
                                groups,
                                8,
                                true,
                            ));
                            out.push(Item::Dispatch2(
                                split2,
                                bytemuck::cast_slice(&self.params),
                                heads,
                                1,
                                self.barrier,
                            ));
                            return;
                        }
                    } else if n >= 16 && !non_causal {
                        if let Some(tiled_q) = tiled_q {
                            out.push(Item::Dispatch2(
                                tiled_q,
                                bytemuck::cast_slice(&self.params),
                                groups,
                                n.div_ceil(2),
                                self.barrier,
                            ));
                        } else {
                            out.push(Item::Dispatch2(
                                gqa4,
                                bytemuck::cast_slice(&self.params),
                                groups,
                                n,
                                self.barrier,
                            ));
                        }
                        return;
                    } else {
                        out.push(Item::Dispatch2(
                            gqa4,
                            bytemuck::cast_slice(&self.params),
                            groups,
                            n,
                            self.barrier,
                        ));
                        return;
                    }
                }
            }
        }
        out.push(self.item_with_projection(n, projection.unwrap_or_else(|| Projection::for_rows(n))));
    }
    fn item(&self, n: u32) -> Item<'_> {
        self.item_with_projection(n, Projection::for_rows(n))
    }
    fn item_with_projection(&self, n: u32, projection: Projection) -> Item<'_> {
        let [k, m, ..] = self.params;
        let mut x;
        let mut y = 1;
        let mut pipe = &self.pipe;
        match self.op {
            0 => {
                x = m.div_ceil(8);
                if let Some(p) = &self.tiled {
                    // BF16 uses the smallest tile at decode. The proposal head
                    // also needs a tile to skip its anchor row.
                    let tile = match projection {
                        Projection::Decode if self.params[3] == 30 || self.params[2] != 0 => Some(0),
                        Projection::Decode => None,
                        Projection::Tiled(idx) => Some(idx),
                    };
                    if let Some(idx) = tile {
                        let (rows, bn) = [(16u32, 8u32), (32, 16), (32, 32), (64, 64)][idx];
                        pipe = &p[idx];
                        x = m / rows;
                        y = n.saturating_sub(self.params[2]).max(1).div_ceil(bn);
                    } else {
                        y = n;
                    }
                }
            }
            1 | 7 | 11 | 14 | 24 => x = n,
            2 | 9 => {
                x = k + m;
                y = n;
            }
            3 => {
                x = k;
                y = n;
            }
            4 | 8 => x = (k * n).div_ceil(1024),
            13 => {
                x = k.div_ceil(512);
                y = if self.params[3] != 0 { n } else { n - 1 };
            }
            20 => {
                let x_off = self.params[2];
                let n_fixed = self.params[3];
                let n_eff = if n_fixed != 0 {
                    n_fixed
                } else if x_off == u32::MAX {
                    1
                } else {
                    n.saturating_sub(x_off).max(1)
                };
                x = k / 64;
                y = n_eff;
            }
            21 => {
                let x_off = self.params[2];
                let n_fixed = self.params[3];
                let n_eff = if n_fixed != 0 {
                    n_fixed
                } else if x_off == u32::MAX {
                    1
                } else {
                    n.saturating_sub(x_off).max(1)
                };
                // Honor `projection` so `/v1/decisions` (`eval_logits_batch`) uses identical K-reduction
                // order regardless of how segments pack across sub-batches (exact `BAT = 0.0` invariance).
                let force_op2 = !matches!(projection, Projection::Tiled(3));
                return q4ku::matmul_item(
                    self.q4ku.as_ref().unwrap(),
                    &self.params,
                    n_eff,
                    k,
                    m,
                    force_op2,
                    self.barrier,
                );
            }
            22 => {
                x = k.div_ceil(4096);
                y = n;
            }
            23 => {
                x = 1;
                y = n;
            }
            25 => {
                let m_out = if (self.params[5] & 0xFFFF) != 0 {
                    self.params[5] & 0xFFFF
                } else {
                    m
                };
                return q4ku::fused_ffn_item(
                    &self.pipe,
                    self.fused_ffn_prefill.as_ref().unwrap(),
                    &self.params,
                    n,
                    m_out,
                    self.barrier,
                );
            }
            26 => {
                return q4ku::bf16_matmul_item(
                    &self.pipe,
                    self.bf16_nax.as_ref().unwrap(),
                    &self.params,
                    n,
                    m,
                    self.barrier,
                );
            }
            _ => unreachable!(),
        }
        Item::Dispatch2(pipe, bytemuck::cast_slice(&self.params), x, y, self.barrier)
    }
}

fn pipeline(gpu: &Gpu, op: u32, ty: u32, bufs: &[&Buf]) -> Result<Pipe> {
    pipeline_with_kv(gpu, op, ty, bufs, false)
}

fn pipeline_with_kv(gpu: &Gpu, op: u32, ty: u32, bufs: &[&Buf], kv_q8: bool) -> Result<Pipe> {
    pipeline_with_kv_opts(gpu, op, ty, bufs, kv_q8, false, false)
}

fn pipeline_with_kv_opts(
    gpu: &Gpu,
    op: u32,
    ty: u32,
    bufs: &[&Buf],
    kv_q8: bool,
    batch_meta: bool,
    kv_paged: bool,
) -> Result<Pipe> {
    let fmt = gguf::GgufType::from_u32(ty).context("unknown Glimmer type")?;
    // Metal walks 256 elements at a time, including eight classic GGML blocks.
    let bytes = fmt.block_bytes() * (256 / fmt.block_elems());
    static GRIDS: [std::sync::OnceLock<String>; 24] = [const { std::sync::OnceLock::new() }; 24];
    let grid = if matches!(ty, 16..=18 | 20..=23) {
        GRIDS[ty as usize]
            .get_or_init(|| {
                use quant::ggml_tables::*;
                use std::fmt::Write;
                let mut s = String::from("#define IQ_GRID ");
                let wide: &[u64] = match ty {
                    16 => &IQ2XXS_GRID,
                    17 => &IQ2XS_GRID,
                    22 => &IQ2S_GRID,
                    _ => &[],
                };
                for &word in wide {
                    write!(s, "uint2({}u,{}u),", word as u32, word >> 32).unwrap();
                }
                let narrow: &[u32] = match ty {
                    18 => &IQ3XXS_GRID,
                    21 => &IQ3S_GRID,
                    _ => &[],
                };
                for word in narrow {
                    write!(s, "{word}u,").unwrap();
                }
                if matches!(ty, 20 | 23) {
                    for value in KVALUES_IQ4NL {
                        write!(s, "{value},").unwrap();
                    }
                    return s;
                }
                s.push_str("\n#define IQ_MASKS ");
                let masks: Vec<u8> = if matches!(ty, 21 | 22) {
                    (0..=255).collect()
                } else {
                    KSIGNS_IQ2XS.to_vec()
                };
                for signs in masks {
                    let mask = u64::from_le_bytes(std::array::from_fn(|i| {
                        if signs & (1 << i) != 0 {
                            255
                        } else {
                            0
                        }
                    }));
                    write!(s, "uint2({}u,{}u),", mask as u32, mask >> 32).unwrap();
                }
                s
            })
            .as_str()
    } else {
        ""
    };
    let q8 = u32::from(kv_q8);
    let pg = u32::from(kv_paged);
    let threads = [
        if matches!(ty, 8 | 11 | 12 | 16..=18 | 21..=22) {
            64
        } else {
            128
        },
        256,
        32,
        256,
        256,
        128,
        256,
        256,
        256,
        32,
        if ty == 12 { 64 } else { 32 },
        256,
        32,
        32,
        256,
        256,
        32,
        256,
        256,
        256,
        32,
        32,
        256,
        256,
        256,
        32,  // OP 25: commit_prep
        256, // OP 26: draft_ahead_prep
    ][op as usize];
    let batch_def = if batch_meta { "#define BATCH_META 1\n" } else { "" };
    let compile = |mpp_req: i32| -> Result<Pipe> {
        let src = format!(
            "#define OP {op}\n#define QTYPE {ty}\n#define BLOCK_BYTES {bytes}\n#define GLIMMER_REQUEST_MPP {mpp_req}\n#define KV_Q8 {q8}\n#define KV_PAGED {pg}\n{batch_def}{grid}\n{MSL}"
        );
        gpu.native_pipe(&src, bufs, 32, threads)
    };
    let mpp = glimmer_use_mpp(gpu);
    if mpp > 0 && matches!(op, 5 | 6 | 10 | 12) {
        match compile(mpp) {
            Ok(pipe) => Ok(pipe),
            Err(err) => {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| {
                    eprintln!("Glimmer: Metal MPP pipeline compile failed ({err}); falling back to SIMD");
                });
                compile(-1)
            }
        }
    } else {
        compile(mpp)
    }
}

struct Plan<'a> {
    gpu: &'a Gpu,
    g: &'a Gguf,
    buffers: Vec<Buf>,
    steps: Vec<Step>,
    weights_1d: std::collections::HashMap<String, usize>,
    q4ku_active: bool,
    bf16_nax_enabled: bool,
    q4ku_stage: Option<Buf>,
    q8_codes: Option<usize>,
    q8_scales: Option<usize>,
    ffn_q8_codes: Option<usize>,
    ffn_q8_scales: Option<usize>,
    batch_meta: Option<usize>,
    storage_rows: u32,
    q4ku_weights: std::collections::HashSet<usize>,
}

impl Plan<'_> {
    fn alloc(&mut self, floats: u32) -> Result<usize> {
        self.buffers.push(self.gpu.alloc(4 * floats as u64)?);
        Ok(self.buffers.len() - 1)
    }
    fn alloc_bytes(&mut self, bytes: u64) -> Result<usize> {
        self.buffers.push(self.gpu.alloc(bytes.max(16))?);
        Ok(self.buffers.len() - 1)
    }
    fn inv_freq(&mut self, theta: f32) -> Result<usize> {
        let data: Vec<f32> = (0..32)
            .flat_map(|i| {
                [
                    theta.powf(-(2 * i) as f32 / 64.),
                    theta.powf(-(2 * i + 1) as f32 / 64.),
                ]
            })
            .collect();
        let buf = self.gpu.alloc(4 * data.len() as u64)?;
        self.gpu.write_buf(&buf, bytemuck::cast_slice(&data))?;
        self.buffers.push(buf);
        Ok(self.buffers.len() - 1)
    }
    fn weight(&mut self, name: &str, shape: &[u64]) -> Result<(usize, u32)> {
        if shape.len() == 1 {
            if let Some(&id) = self.weights_1d.get(name) {
                return Ok((id, 0));
            }
        }
        let (offset, ty) = check_tensor(self.g, name, shape)?;
        let (map, _) = self.g.primary_mapping();
        let bytes = self.g.tensor_bytes(name)?;
        if self.q4ku_active && shape.len() == 2 && ty == 12 {
            let k = shape[0] as u32;
            let m = shape[1] as u32;
            if let Some(qbuf) = q4ku::try_repack_slice(self.gpu, bytes, k, m, self.q4ku_stage.as_ref())? {
                self.buffers.push(qbuf);
                let id = self.buffers.len() - 1;
                self.q4ku_weights.insert(id);
                return Ok((id, ty));
            }
        }
        let buf = if shape.len() == 1 {
            let b = self.gpu.alloc(bytes.len() as u64)?;
            self.gpu.write_buf(&b, bytes)?;
            b
        } else if map.len() as u64 > self.gpu.device_local_heap_bytes()
            || self.g.meta.get_str("general.architecture") == Some("dflash")
        {
            // On small Macs, avoid overlapping large import windows and pulling
            // the CPU-only embedding table into the Metal residency set.
            let page = self.gpu.min_import_align() as usize;
            let base = offset / page * page;
            self.gpu.import_from_mmap(
                &map[base..offset + bytes.len()],
                (offset - base) as u64,
                bytes.len() as u64,
            )?
        } else {
            self.gpu
                .import_from_mmap(&map, offset as u64, bytes.len() as u64)?
        };
        self.buffers.push(buf);
        let id = self.buffers.len() - 1;
        if shape.len() == 1 {
            self.weights_1d.insert(name.to_owned(), id);
        }
        Ok((id, ty))
    }
    fn is_q4ku(&self, buf_id: usize) -> bool {
        self.q4ku_weights.contains(&buf_id)
    }
    fn add_quant_act(&mut self, x: usize, k: u32, x_off: u32, n_fixed: u32, barrier: bool) -> Result<()> {
        let codes = self.q8_codes.expect("q8_codes allocated");
        let scales = self.q8_scales.expect("q8_scales allocated");
        let pipe = q4ku::bind_quant_act(
            self.gpu,
            &self.buffers[x],
            &self.buffers[codes],
            &self.buffers[scales],
            &self.buffers[0],
        )?;
        self.steps.push(Step {
            pipe,
            batch_pipe: None,
            tiled: None,
            q4ku: None,
            bf16_nax: None,
            fused_ffn_prefill: None,
            attn_fast: None,
            params: q4ku::quant_act_params(k, x_off, n_fixed, self.storage_rows),
            op: 20,
            barrier,
        });
        Ok(())
    }
    fn try_weight_qkvg(
        &mut self,
        names: [&str; 4],
        k: u32,
        qd: u32,
        kd: u32,
    ) -> Result<Option<usize>> {
        if !self.q4ku_active
            || k == 0
            || qd == 0
            || kd == 0
            || !k.is_multiple_of(256)
            || !qd.is_multiple_of(64)
            || !kd.is_multiple_of(64)
            || qd > 0xFFFF
            || kd > 0xFFFF
        {
            return Ok(None);
        }
        let dims = [qd, kd, kd, qd];
        let mut raw_slices: Vec<(&[u8], u32)> = Vec::with_capacity(4);
        for (&name, &m) in names.iter().zip(&dims) {
            let (_, ty) = check_tensor(self.g, name, &[k as u64, m as u64])?;
            if ty != 12 {
                return Ok(None);
            }
            raw_slices.push((self.g.tensor_bytes(name)?, m));
        }
        if let Some(qbuf) = q4ku::try_repack_concat(self.gpu, &raw_slices, k, self.q4ku_stage.as_ref())? {
            self.buffers.push(qbuf);
            let id = self.buffers.len() - 1;
            self.q4ku_weights.insert(id);
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn add_q4ku_qkvg(
        &mut self,
        w: usize,
        q: usize,
        k_buf: usize,
        v: usize,
        gate: usize,
        k: u32,
        qd: u32,
        kd: u32,
        barrier: bool,
    ) -> Result<()> {
        let codes = self.q8_codes.expect("q8_codes allocated");
        let scales = self.q8_scales.expect("q8_scales allocated");
        let total_m = 2 * qd + 2 * kd;
        let pipes = q4ku::bind_matmul_qkvg(
            self.gpu,
            &self.buffers[w],
            &self.buffers[codes],
            &self.buffers[scales],
            &self.buffers[q],
            &self.buffers[k_buf],
            &self.buffers[v],
            &self.buffers[gate],
            &self.buffers[0],
            k,
            total_m,
        )?;
        let dummy = q4ku::bind_quant_act(
            self.gpu,
            &self.buffers[q],
            &self.buffers[codes],
            &self.buffers[scales],
            &self.buffers[0],
        )?;
        self.steps.push(Step {
            pipe: dummy,
            batch_pipe: None,
            tiled: None,
            q4ku: Some(pipes),
            bf16_nax: None,
            fused_ffn_prefill: None,
            attn_fast: None,
            params: q4ku::qkvg_params(k, qd, kd, self.storage_rows),
            op: 21,
            barrier,
        });
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn add_q4ku_matmul_from(
        &mut self,
        w: usize,
        codes: usize,
        scales: usize,
        y: usize,
        aux: usize,
        k: u32,
        m: u32,
        x_off: u32,
        n_fixed: u32,
        ep: q4ku::Epilogue,
        barrier: bool,
    ) -> Result<()> {
        let pipes = q4ku::bind_matmul(
            self.gpu,
            &self.buffers[w],
            &self.buffers[codes],
            &self.buffers[scales],
            &self.buffers[y],
            &self.buffers[aux],
            &self.buffers[0],
            k,
            m,
            ep,
        )?;
        // Dummy primary pipe slot (unused when op == 21).
        let dummy = q4ku::bind_quant_act(
            self.gpu,
            &self.buffers[y],
            &self.buffers[codes],
            &self.buffers[scales],
            &self.buffers[0],
        )?;
        self.steps.push(Step {
            pipe: dummy,
            batch_pipe: None,
            tiled: None,
            q4ku: Some(pipes),
            bf16_nax: None,
            fused_ffn_prefill: None,
            attn_fast: None,
            params: q4ku::matmul_params(k, m, x_off, n_fixed, self.storage_rows, ep),
            op: 21,
            barrier,
        });
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn add_q4ku_matmul(
        &mut self,
        w: usize,
        y: usize,
        aux: usize,
        k: u32,
        m: u32,
        x_off: u32,
        n_fixed: u32,
        ep: q4ku::Epilogue,
        barrier: bool,
    ) -> Result<()> {
        let codes = self.q8_codes.expect("q8_codes allocated");
        let scales = self.q8_scales.expect("q8_scales allocated");
        self.add_q4ku_matmul_from(w, codes, scales, y, aux, k, m, x_off, n_fixed, ep, barrier)
    }
    fn add_fused_ffn_gate_up_quant(
        &mut self,
        w_gate: usize,
        w_up: usize,
        k: u32,
        m: u32,
        barrier: bool,
    ) -> Result<()> {
        let in_codes = self.q8_codes.expect("q8_codes allocated");
        let in_scales = self.q8_scales.expect("q8_scales allocated");
        let out_codes = self.ffn_q8_codes.expect("ffn_q8_codes allocated");
        let out_scales = self.ffn_q8_scales.expect("ffn_q8_scales allocated");
        let [pipe_dec, pipe_prefill] = q4ku::bind_fused_ffn_gate_up_quant(
            self.gpu,
            &self.buffers[w_gate],
            &self.buffers[w_up],
            &self.buffers[in_codes],
            &self.buffers[in_scales],
            &self.buffers[out_codes],
            &self.buffers[out_scales],
            &self.buffers[0],
        )?;
        self.steps.push(Step {
            pipe: pipe_dec,
            batch_pipe: None,
            tiled: None,
            q4ku: None,
            bf16_nax: None,
            fused_ffn_prefill: Some(pipe_prefill),
            attn_fast: None,
            params: q4ku::fused_ffn_params(k, m, m, self.storage_rows),
            op: 25,
            barrier,
        });
        Ok(())
    }
    fn linear_from_id(
        &mut self,
        w: usize,
        ty: u32,
        x: usize,
        y: usize,
        k: u32,
        m: u32,
        quantize: bool,
        barrier: bool,
    ) -> Result<()> {
        if self.is_q4ku(w) {
            if quantize {
                self.add_quant_act(x, k, 0, 0, barrier)?;
                self.add_q4ku_matmul(w, y, y, k, m, 0, 0, q4ku::Epilogue::None, true)
            } else {
                self.add_q4ku_matmul(w, y, y, k, m, 0, 0, q4ku::Epilogue::None, barrier)
            }
        } else if self.bf16_nax_enabled
            && self.g.meta.get_str("general.architecture") == Some("dflash")
            && ty == 30
            && k % 256 == 0
            && m % 64 == 0
        {
            let [p16, p32] = q4ku::bind_bf16_matmul(
                self.gpu,
                &self.buffers[w],
                &self.buffers[x],
                &self.buffers[y],
                &self.buffers[0],
            )?;
            self.steps.push(Step {
                pipe: p16,
                batch_pipe: None,
                tiled: None,
                q4ku: None,
                bf16_nax: Some(p32),
                fused_ffn_prefill: None,
                attn_fast: None,
                params: q4ku::matmul_params(k, m, 0, 0, self.storage_rows, q4ku::Epilogue::None),
                op: 26,
                barrier,
            });
            Ok(())
        } else {
            self.add(0, &[w, x, y], [k, m, 0, ty, 0, 0, 0, 0], barrier)
        }
    }
    fn add(&mut self, op: u32, ids: &[usize], params: [u32; 8], barrier: bool) -> Result<()> {
        self.add_inner(op, ids, params, barrier, false, op == 0)
    }
    fn add_head(&mut self, ids: &[usize], params: [u32; 8], barrier: bool) -> Result<()> {
        self.add_inner(0, ids, params, barrier, false, false)
    }
    fn add_kv(
        &mut self,
        op: u32,
        ids: &[usize],
        params: [u32; 8],
        barrier: bool,
        kv_q8: bool,
        kv_paged: bool,
    ) -> Result<()> {
        self.add_inner_opts(op, ids, params, barrier, kv_q8, false, kv_paged)
    }
    fn add_attn(
        &mut self,
        q: usize,
        cache: usize,
        gate: usize,
        out: usize,
        kv_split: Option<(usize, usize)>,
        params: [u32; 8],
        barrier: bool,
        kv_q8: bool,
        kv_paged: bool,
    ) -> Result<()> {
        let ids = [q, cache, gate, out];
        let mut refs: Vec<_> = ids.iter().map(|&i| &self.buffers[i]).collect();
        refs.push(&self.buffers[0]);
        let pipe = pipeline_with_kv_opts(self.gpu, 3, 0, &refs, kv_q8, false, kv_paged)?;
        let attn_fast = if let Some((p_out, p_stats)) = kv_split {
            let s1_refs = [
                &self.buffers[q],
                &self.buffers[cache],
                &self.buffers[p_out],
                &self.buffers[p_stats],
                &self.buffers[0],
            ];
            let s2_refs = [
                &self.buffers[p_out],
                &self.buffers[p_stats],
                &self.buffers[gate],
                &self.buffers[out],
                &self.buffers[0],
            ];
            let heads = params[0];
            let kv_heads = params[1];
            let is_local = params[3] != 0;
            let nax = if attn_nax::attn_nax_enabled(self.gpu) && kv_heads > 0 && heads / kv_heads == 16 {
                Some(attn_nax::TargetAttnNax::new(
                    self.gpu,
                    &self.buffers[q],
                    &self.buffers[cache],
                    &self.buffers[gate],
                    &self.buffers[out],
                    &self.buffers[p_out],
                    &self.buffers[p_stats],
                    &self.buffers[0],
                    kv_q8,
                    kv_paged,
                    is_local,
                )?)
            } else {
                None
            };
            let nax_batch = if nax.is_some() {
                if let Some(bm) = self.batch_meta {
                    Some(attn_nax::TargetAttnNaxBatch::new(
                        self.gpu,
                        &self.buffers[q],
                        &self.buffers[cache],
                        &self.buffers[gate],
                        &self.buffers[out],
                        &self.buffers[p_out],
                        &self.buffers[p_stats],
                        &self.buffers[0],
                        &self.buffers[bm],
                        kv_q8,
                        kv_paged,
                        is_local,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
            Some(AttnFast::Target {
                split1: pipeline_with_kv_opts(self.gpu, 15, 0, &s1_refs, kv_q8, false, kv_paged)?,
                split2: pipeline_with_kv(self.gpu, 16, 0, &s2_refs, false)?,
                gqa4: pipeline_with_kv_opts(self.gpu, 17, 0, &refs, kv_q8, false, kv_paged)?,
                tiled_q: if !kv_q8 {
                    Some(pipeline_with_kv_opts(self.gpu, 18, 0, &refs, false, false, kv_paged)?)
                } else {
                    None
                },
                nax,
                nax_batch,
            })
        } else {
            None
        };
        self.steps.push(Step {
            pipe,
            batch_pipe: None,
            tiled: None,
            q4ku: None,
            bf16_nax: None,
            fused_ffn_prefill: None,
            attn_fast,
            params,
            op: 3,
            barrier,
        });
        Ok(())
    }
    fn add_draft_attn(
        &mut self,
        q: usize,
        cache: usize,
        out: usize,
        kv_split: Option<(usize, usize)>,
        params: [u32; 8],
        barrier: bool,
    ) -> Result<()> {
        let ids = [q, cache, q, out];
        let mut refs: Vec<_> = ids.iter().map(|&i| &self.buffers[i]).collect();
        refs.push(&self.buffers[0]);
        let pipe = pipeline_with_kv(self.gpu, 3, 0, &refs, false)?;
        let attn_fast = if let Some((p_out, p_stats)) = kv_split {
            if attn_nax::attn_nax_enabled(self.gpu) && params[0] == 32 && params[1] == 8 {
                let nax = attn_nax::DraftAttnNax::new(
                    self.gpu,
                    &self.buffers[q],
                    &self.buffers[cache],
                    &self.buffers[out],
                    &self.buffers[p_out],
                    &self.buffers[p_stats],
                    &self.buffers[0],
                )?;
                let nax_batch = if let Some(bm) = self.batch_meta {
                    Some(attn_nax::DraftAttnNaxBatch::new(
                        self.gpu,
                        &self.buffers[q],
                        &self.buffers[cache],
                        &self.buffers[out],
                        &self.buffers[p_out],
                        &self.buffers[p_stats],
                        &self.buffers[0],
                        &self.buffers[bm],
                    )?)
                } else {
                    None
                };
                Some(AttnFast::DraftNax { nax, nax_batch })
            } else {
                None
            }
        } else {
            None
        };
        self.steps.push(Step {
            pipe,
            batch_pipe: None,
            tiled: None,
            q4ku: None,
            bf16_nax: None,
            fused_ffn_prefill: None,
            attn_fast,
            params,
            op: 3,
            barrier,
        });
        Ok(())
    }
    fn add_inner(
        &mut self,
        op: u32,
        ids: &[usize],
        params: [u32; 8],
        barrier: bool,
        kv_q8: bool,
        allow_tiled: bool,
    ) -> Result<()> {
        self.add_inner_opts(op, ids, params, barrier, kv_q8, allow_tiled, false)
    }
    fn add_inner_opts(
        &mut self,
        op: u32,
        ids: &[usize],
        params: [u32; 8],
        barrier: bool,
        kv_q8: bool,
        allow_tiled: bool,
        kv_paged: bool,
    ) -> Result<()> {
        let mut refs: Vec<_> = ids.iter().map(|&i| &self.buffers[i]).collect();
        refs.push(&self.buffers[0]); // dynamic frame
                                     // The window word is unused for projections; carry the GGML type there.
        let ty = if op == 0 { params[3] } else { 0 };
        let pipe = pipeline_with_kv_opts(self.gpu, op, ty, &refs, kv_q8, false, kv_paged)?;
        let batch_pipe = if matches!(op, 2 | 9) {
            if let Some(bm) = self.batch_meta {
                let mut brefs = refs.clone();
                brefs.push(&self.buffers[bm]);
                Some(pipeline_with_kv_opts(self.gpu, op, ty, &brefs, kv_q8, true, kv_paged)?)
            } else {
                None
            }
        } else {
            None
        };
        let tiled = if allow_tiled {
            ensure!(params[1] % 64 == 0, "unaligned Glimmer GEMM output");
            Some([
                pipeline(self.gpu, 12, ty, &refs)?,
                pipeline(self.gpu, 10, ty, &refs)?,
                pipeline(self.gpu, 5, ty, &refs)?,
                pipeline(self.gpu, 6, ty, &refs)?,
            ])
        } else {
            None
        };
        self.steps.push(Step {
            pipe,
            batch_pipe,
            tiled,
            q4ku: None,
            bf16_nax: None,
            fused_ffn_prefill: None,
            attn_fast: None,
            params,
            op,
            barrier,
        });
        Ok(())
    }
    fn norm(&mut self, name: &str, x: usize, y: usize, k: u32, eps: f32, post: bool) -> Result<()> {
        let (w, _) = self.weight(name, &[k as u64])?;
        self.add(
            1,
            &[x, w, y],
            [k, post as u32, 0, 0, eps.to_bits(), 0, 0, 0],
            true,
        )
    }
    fn fused_norm(
        &mut self,
        proj: usize,
        post_w: &str,
        x: usize,
        next_w: &str,
        norm: usize,
        taps: Option<(usize, usize)>,
        k: u32,
        eps_post: f32,
        eps_next: f32,
    ) -> Result<()> {
        let (wp, _) = self.weight(post_w, &[k as u64])?;
        let (wn, _) = self.weight(next_w, &[k as u64])?;
        let (tap_buf, tap_en, tap_idx) = match taps {
            Some((dst, idx)) => (dst, 1u32, idx as u32),
            None => (x, 0u32, 0u32),
        };
        self.add(
            14,
            &[proj, wp, x, wn, norm, tap_buf],
            [
                k,
                tap_en,
                tap_idx,
                0,
                eps_post.to_bits(),
                eps_next.to_bits(),
                0,
                0,
            ],
            true,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn fused_norm_quant(
        &mut self,
        proj: usize,
        post_w: &str,
        x: usize,
        next_w: &str,
        norm: usize,
        taps: Option<(usize, usize)>,
        k: u32,
        eps_post: f32,
        eps_next: f32,
        write_norm: bool,
    ) -> Result<()> {
        let (wp, _) = self.weight(post_w, &[k as u64])?;
        let (wn, _) = self.weight(next_w, &[k as u64])?;
        let (tap_buf, tap_en, tap_idx) = match taps {
            Some((dst, idx)) => (dst, 1u32, idx as u32),
            None => (x, 0u32, 0u32),
        };
        let codes = self.q8_codes.expect("q8_codes allocated");
        let scales = self.q8_scales.expect("q8_scales allocated");
        let window_flags = (self.storage_rows << 1) | u32::from(write_norm);
        self.add(
            24,
            &[proj, wp, x, wn, norm, tap_buf, codes, scales],
            [
                k,
                tap_en,
                tap_idx,
                window_flags,
                eps_post.to_bits(),
                eps_next.to_bits(),
                0,
                0,
            ],
            true,
        )
    }
    fn linear(
        &mut self,
        name: &str,
        x: usize,
        y: usize,
        k: u32,
        m: u32,
        barrier: bool,
    ) -> Result<()> {
        let (w, ty) = self.weight(name, &[k as u64, m as u64])?;
        self.linear_from_id(w, ty, x, y, k, m, true, barrier)
    }
}

fn check_tensor(g: &Gguf, name: &str, shape: &[u64]) -> Result<(usize, u32)> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing {name}"))?;
    let supported = if g.meta.get_str("general.architecture") == Some("dflash") {
        if shape.len() != 2 {
            t.ty_raw == 0
        } else if name.starts_with("selector_predecessor") || name.starts_with("selector_successor") {
            t.ty_raw == 30
        } else {
            matches!(t.ty_raw, 0..=3 | 6..=8 | 10..=14 | 16..=18 | 20..=23 | 30)
        }
    } else if shape.len() == 1 {
        t.ty_raw == 0
    } else {
        matches!(t.ty_raw, 0..=3 | 6..=8 | 10..=14 | 16..=18 | 20..=23 | 30)
    };
    // AtomicChat's exporter pads vectors and matrices with trailing singleton axes.
    ensure!(
        t.shard == 0
            && t.dims.starts_with(shape)
            && t.dims[shape.len()..].iter().all(|&n| n == 1)
            && supported,
        "invalid Glimmer tensor {name}: shape {:?}, GGML type {}",
        t.dims,
        t.ty_raw
    );
    let (map, start) = g.primary_mapping();
    let offset = start
        .checked_add(t.offset)
        .context("GGUF offset overflow")?;
    ensure!(
        offset % 16 == 0
            && offset
                .checked_add(t.nbytes)
                .is_some_and(|end| end <= map.len() as u64),
        "invalid tensor bounds: {name}"
    );
    Ok((offset as usize, t.ty_raw))
}

struct SwaAnchor {
    pos: usize,
    oldest: usize,
    swa_bufs: Vec<Buf>,
    draft_bufs: Vec<Buf>,
}

struct GlimmerKvBank {
    tokens: Vec<u32>,
    oldest: usize,
    cap_global_rows: usize,
    cap_swa_rows: usize,
    target_bufs: Vec<Buf>,
    draft_bufs: Vec<Buf>,
    prompt_anchor: Option<SwaAnchor>,
    prompt_logits: Option<(usize, usize, Vec<f32>)>, // (prompt_len, oldest_at_prompt, logits)
    lookup_idx: Option<dflash::LookupIndex>,
    last_used_tick: u64,
}

struct GlimmerHistoryCache {
    banks: Vec<GlimmerKvBank>,
    max_banks: usize,
    tick: u64,
}

impl GlimmerHistoryCache {
    fn new(max_banks: usize) -> Self {
        Self {
            banks: Vec::with_capacity(max_banks),
            max_banks,
            tick: 0,
        }
    }

    fn clear(&mut self) {
        self.banks.clear();
    }
}

const MMPROJ_HASH_SEED: u64 = 0xcbf29ce484222325;
const MMPROJ_HASH_PRIME: u64 = 0x100000001b3;

/// FNV-1a over the embedding bytes; `mm_rows` takes it mod vocab so two images never share a
/// history id.
fn image_embedding_digest(embds: &[f32]) -> u64 {
    let mut digest = MMPROJ_HASH_SEED;
    for b in bytemuck::cast_slice::<f32, u8>(embds) {
        digest = (digest ^ u64::from(*b)).wrapping_mul(MMPROJ_HASH_PRIME);
    }
    digest
}

fn rmsnorm_row(row: &mut [f32], eps: f32) {
    let inv = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32 + eps).sqrt().recip();
    for v in row {
        *v *= inv;
    }
}

/// Expand multimodal segments into history ids and embedding rows. Text rows embed via
/// `embed_text`; image rows carry the projector output, RMS-normed like a token row, and enter
/// the history as a per-row FNV-1a digest of the row (mod vocab), so prefix reuse never matches
/// a different image at that position.
fn mm_rows(
    hidden: usize,
    vocab: usize,
    ctx: usize,
    eps: f32,
    segs: &[crate::vision::InputSegment<'_>],
    embed_text: &mut dyn FnMut(u32, &mut [f32]) -> Result<()>,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let mut ids = Vec::new();
    let mut embs = Vec::new();
    let mut row = vec![0.0f32; hidden];
    for seg in segs {
        match seg {
            crate::vision::InputSegment::Text(toks) => {
                for &tok in *toks {
                    ensure!((tok as usize) < vocab, "invalid Glimmer token {tok}");
                    embed_text(tok, &mut row)?;
                    embs.extend_from_slice(&row);
                    ids.push(tok);
                }
            }
            crate::vision::InputSegment::Image(img) => {
                ensure!(
                    img.embds.len() == img.n_tokens * hidden,
                    "Glimmer image embedding dim mismatch: {} vs {}*{hidden}",
                    img.embds.len(),
                    img.n_tokens
                );
                for i in 0..img.n_tokens {
                    let row = &img.embds[i * hidden..(i + 1) * hidden];
                    let at = embs.len();
                    embs.extend_from_slice(row);
                    rmsnorm_row(&mut embs[at..at + hidden], eps);
                    // Per-row digest: the whole image shares one id under a whole-image hash, which
                    // gives ~1/vocab collision odds and a run of equal ids in `history`.
                    ids.push((image_embedding_digest(row) % vocab as u64) as u32);
                }
            }
        }
    }
    ensure!(!ids.is_empty(), "empty multimodal prompt");
    ensure!(
        ids.len() <= ctx,
        "Glimmer multimodal prompt len {} exceeds ctx {ctx}",
        ids.len()
    );
    Ok((ids, embs))
}

enum BatchHead {
    Legacy(Pipe, Buf),
    Q4ku(Pipe, [Pipe; 3], Buf),
}

#[cfg(target_os = "macos")]
struct TwoChunkLayerPipes {
    rope_kv_b: Pipe,
    attn_b: Pipe,
    post_attn_b: Pipe,
    ffn_down_a: Pipe,
    ffn_down_b: Pipe,
    post_ffn_a: Pipe,
    post_ffn_b: Pipe,
}

#[cfg(target_os = "macos")]
struct TwoChunkPipes {
    pre_norm_b: Pipe,
    layers: Vec<TwoChunkLayerPipes>,
    taps_idx: Option<usize>,
    taps_b: Option<Buf>,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct DecodeAheadLaneCfg {
    pub(super) start_pos: u32,
    pub(super) swa_base: u32,
    pub(super) swa_ring: u32,
    pub(super) glob_base: u32,
    pub(super) glob_ring: u32,
    pub(super) draft_w: u32,
    pub(super) max_ver_n: u32,
    pub(super) pad0: u32,
}

pub(super) struct DecodeAheadGpu {
    // RecordedCmds listed FIRST so their Drop drains in-flight async GPU work before any Buf drops.
    pub(super) single_verify_commit: Option<[RecordedCmd; 4]>,
    pub(super) single_tail_cmds: Option<[RecordedCmd; 2]>,
    pub(super) single_head_cmds: Option<[RecordedCmd; 2]>,
    pub(super) batch_verify_commit: std::collections::HashMap<(u32, u32, u8, u32), RecordedCmd>,
    pub(super) batch_tail_cmds: std::collections::HashMap<(u32, u32, u32), RecordedCmd>,
    pub(super) batch_head_cmds: std::collections::HashMap<u32, RecordedCmd>,
    pub(super) verifier: crate::spec_gpu::SpecVerifierGpu,
    pub(super) cfg_buf: Buf,
    pub(super) _emb_buf: Buf,
    pub(super) _mask_emb_buf: Buf,
    pub(super) _dummy_meta_buf: Option<Buf>,
    pub(super) commit_prep_pipe: Pipe,
    pub(super) draft_prep_pipe: Pipe,
    pub(super) emb_row_bytes: u32,
    pub(super) tail_includes_head: bool,
}

pub(super) struct PendingBatchAhead {
    pub(super) ticket: vk::GpuCmdTicket,
    pub(super) slot_ids: Vec<usize>,
    pub(super) positions: Vec<usize>,
    pub(super) anchors: Vec<u32>,
    pub(super) draft_w: usize,
    pub(super) includes_head: bool,
    pub(super) deferred_observed: Vec<u32>,
}

pub struct Glimmer {
    decode: Vec<RecordedCmd>,
    decode_long: Option<RecordedCmd>,
    decode_greedy: Option<(RecordedCmd, RecordedCmd, Buf)>,
    prefill_chunk: Option<RecordedCmd>,
    prefill_chunk_nodraft: Option<RecordedCmd>,
    #[cfg(target_os = "macos")]
    ane_ffn: Option<ane_ffn::AneFfnSplit>,
    #[cfg(target_os = "macos")]
    two_chunk: Option<TwoChunkPipes>,
    verify_cmds: Option<[RecordedCmd; 4]>,
    verify_cmds_32: Option<[RecordedCmd; 2]>,
    decode_ahead: Option<DecodeAheadGpu>,
    burst_verify: Option<(Vec<Step>, Step, usize)>,
    submission_steps: usize,
    steps: Vec<Step>,
    buffers: Vec<Buf>,
    // Both mappings must outlive the no-copy Metal imports.
    draft: Option<Draft>,
    mapping: Arc<memmap2::Mmap>,
    emb_resident: Option<Vec<u8>>,
    emb: usize,
    emb_type: quant::Canonical,
    logits: Vec<f32>,
    hidden: usize,
    eps: f32,
    ctx: usize,
    chunk: u32,
    swa_ring: u32,
    kv_q8: bool,
    kv_paged: bool,
    q4ku_active: bool,
    head_is_q4ku: bool,
    pre_steps: usize,
    layer_steps: usize,
    head_steps: usize,
    q8_codes: Option<usize>,
    q8_scales: Option<usize>,
    norm_buf: usize,
    head_buf: usize,
    head_ty: u32,
    head_params: [u32; 8],
    batch_head: Option<BatchHead>,
    batch_lm_head: Option<Vec<Step>>,
    batch_meta_buf: Option<usize>,
    batch_draft_cmds: std::collections::HashMap<(u32, u32), RecordedCmd>,
    batch_verify_cmds: std::collections::HashMap<(u32, u32, u8), RecordedCmd>,
    batch_compact_cmds: [Option<RecordedCmd>; 4],
    pending_batch_ahead: Option<PendingBatchAhead>,
    batch_ahead_invalidated: bool,
    #[cfg(test)]
    decode_ahead_override: Option<bool>,
    n_slots: usize,
    batch_ctx: u32,
    target_kv_specs: Vec<(usize, bool, usize)>, // (buf_idx, is_local_swa, row_bytes)
    compact_kv_pipes: Vec<(Pipe, [u32; 8], u32, bool)>, // (OP 19 pipe, params, gx, is_local) for all target+draft KV rings
    compact_frame_buf: Option<Buf>,
    compact_kv_cmd: Option<RecordedCmd>,
    mask_emb_row: Vec<f32>,
    cached_plain: Option<(usize, bool, bool, std::time::Duration)>, // (pos, sampled, split_kv, duration)
    history: Vec<u32>,
    // Earliest live local KV entry. A rewind cannot resurrect evicted keys.
    oldest: usize,
    live_saved_logits: Option<(Vec<u32>, usize, Vec<f32>)>,
    bank_cache: GlimmerHistoryCache,
    active_bank: Option<usize>,
    slot_banks: [Option<usize>; batch::MAX_METAL_SLOTS],
    slot_lookups: Vec<dflash::LookupIndex>,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
    governor: SpecGovernor,
    verify_budget: crate::qwen4_spec::VerifyBudget,
    lookup_acceptance: crate::qwen4_spec::LookupAcceptance,
}

impl Glimmer {
    pub fn n_embd(&self) -> usize {
        self.hidden
    }
    pub fn is_kv_q8(&self) -> bool {
        self.kv_q8
    }

    pub(super) fn use_decode_ahead(&self) -> bool {
        #[cfg(test)]
        if let Some(ov) = self.decode_ahead_override {
            return ov && self.decode_ahead.is_some();
        }
        decode_ahead_enabled() && self.decode_ahead.is_some()
    }

    #[cfg(test)]
    pub(super) fn set_decode_ahead_override(&mut self, enabled: Option<bool>) {
        self.decode_ahead_override = enabled;
    }

    /// Drain any in-flight multi-slot `DecodeAhead` tail before writing shared GPU buffers.
    pub(super) fn drop_batch_decode_ahead(&mut self, gpu: &Gpu) -> Result<()> {
        self.batch_ahead_invalidated = false;
        if let Some(pending) = self.pending_batch_ahead.take() {
            gpu.wait_cmd(pending.ticket)?;
            if !pending.deferred_observed.is_empty() {
                if let Some(ref mut d) = self.draft {
                    if !d.shortlist_needs_reset() {
                        d.observe_tokens(gpu, &self.buffers, self.head_buf, &pending.deferred_observed)?;
                    }
                }
            }
        }
        Ok(())
    }
    pub fn new(g: &Gguf, gpu: &Gpu, ctx: u32) -> Result<Self> {
        Self::build_with_slots(g, gpu, ctx, None, 1, None)
    }
    fn build_with_slots(
        g: &Gguf,
        gpu: &Gpu,
        ctx: u32,
        draft: Option<(&Gguf, usize)>,
        slots: usize,
        cli_chunk: Option<usize>,
    ) -> Result<Self> {
        Self::build_with_slots_kv(g, gpu, ctx, draft, slots, cli_chunk, kv_q8_enabled())
    }
    fn build_with_slots_kv(
        g: &Gguf,
        gpu: &Gpu,
        ctx: u32,
        draft: Option<(&Gguf, usize)>,
        slots: usize,
        cli_chunk: Option<usize>,
        kv_q8: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=batch::MAX_METAL_SLOTS).contains(&slots),
            "Metal Glimmer supports --slots 1..={} (got {slots})",
            batch::MAX_METAL_SLOTS
        );
        let m = &g.meta;
        let get = |key: &str| {
            m.get_u32(&format!("muse-glimmer.{key}"))
                .with_context(|| format!("missing {key}"))
        };
        let h = get("embedding_length")?;
        let ff = get("feed_forward_length")?;
        let heads = get("attention.head_count")?;
        let kv = get("attention.head_count_kv")?;
        let window = get("attention.sliding_window")?;
        let layers = get("block_count")?;
        let vocab = m
            .get_u32("muse-glimmer.vocab_size")
            .or_else(|| u32::try_from(g.vocab.tokens.len()).ok())
            .context("invalid Glimmer vocabulary")?;
        ensure!(
            (1..=get("context_length")?.min(1_048_576)).contains(&ctx),
            "invalid Glimmer context"
        );
        ensure!(
            layers == 52
                && window == WINDOW
                && kv == 2
                && (2..=32).contains(&heads)
                && heads % kv == 0
                && get("attention.key_length")? == 128
                && get("attention.value_length")? == 128
                // AtomicChat omits dimension_count: default to the full key head.
                && m.get_u32("muse-glimmer.rope.dimension_count").unwrap_or(128) == 128,
            "unsupported Glimmer attention configuration"
        );
        ensure!(
            (256..=6656).contains(&h)
                && h % 256 == 0
                && (256..=19968).contains(&ff)
                && ff % 256 == 0
                && (2..=202048).contains(&vocab)
                && vocab % 2 == 0,
            "invalid Glimmer dimensions"
        );
        let pattern = m
            .get_bool_array("muse-glimmer.attention.sliding_window_pattern")
            .context("missing SWA pattern")?;
        ensure!(
            pattern.len() == 52
                && pattern
                    .iter()
                    .enumerate()
                    .all(|(i, &local)| local == (i % 4 != 3)),
            "unsupported SWA pattern"
        );
        let eps = m
            .get_f32("muse-glimmer.attention.layer_norm_rms_epsilon")
            .context("missing RMS epsilon")?;
        let theta = m
            .get_f32("muse-glimmer.rope.freq_base_swa")
            .or_else(|| m.get_f32("muse-glimmer.rope.freq_base"))
            .context("missing RoPE base")?;
        let scale = m
            .get_f32("muse-glimmer.logit_scale")
            .context("missing logit scale")?;
        let cap = m
            .get_f32("muse-glimmer.final_logit_softcapping")
            .unwrap_or(0.);
        ensure!(
            eps.is_finite()
                && eps > 0.0
                && theta.is_finite()
                && theta > 0.0
                && scale.is_finite()
                && scale > 0.0
                && cap.is_finite()
                && cap >= 0.0,
            "invalid Glimmer numerical metadata"
        );
        let (emb, emb_ggml_ty) = check_tensor(g, "token_embd.weight", &[h as u64, vocab as u64])?;
        let emb_type = gguf::GgufType::from_u32(emb_ggml_ty)
            .and_then(quant::Canonical::from_ggml)
            .context("invalid embedding type")?;
        let streaming =
            !gpu.has_metal4() && g.primary_mapping().0.len() as u64 > gpu.device_local_heap_bytes();
        if slots > 1 {
            ensure!(
                !streaming && attn_nax::attn_nax_enabled(gpu) && heads / kv == 16,
                "Metal Glimmer multi-slot (--slots {slots}) requires resident Apple10+ Metal 4 NAX attention"
            );
        }
        if !streaming {
            advise_gguf_willneed(g, gpu.device_local_heap_bytes());
        }
        let target_q4ku_hint = !streaming && q4ku::q4ku_enabled(gpu) && q4ku::target_looks_q4ku(g);
        let draft_q4ku_hint = !streaming
            && q4ku::q4ku_enabled(gpu)
            && draft.is_some_and(|(dg, _)| q4ku::target_looks_q4ku(dg));
        let q4ku_active = target_q4ku_hint || draft_q4ku_hint;
        let draft_bytes = draft
            .map(|(dg, n)| dg.primary_mapping().0.len() as u64 + ((if n == usize::MAX { 136 } else { 96 }) << 20))
            .unwrap_or(0);
        let chunk = choose_chunk(
            g,
            gpu,
            ctx,
            draft_bytes,
            streaming,
            kv_q8,
            target_q4ku_hint,
            slots,
            cli_chunk,
        )?;
        let batch_ctx = batch::choose_batch_ctx(g, gpu, ctx, chunk, draft_bytes, kv_q8, target_q4ku_hint, slots)?;
        let swa_ring = ctx.min(window + chunk);
        let kv_paged = attn_nax::attn_nax_enabled(gpu)
            && heads / kv == 16
            && ctx.is_multiple_of(32)
            && swa_ring.is_multiple_of(32)
            && batch_ctx.is_multiple_of(32);
        let q4ku_stage = if q4ku_active {
            Some(gpu.alloc(128u64 << 20)?)
        } else {
            None
        };
        let mut p = Plan {
            gpu,
            g,
            buffers: vec![],
            steps: vec![],
            weights_1d: std::collections::HashMap::new(),
            q4ku_active,
            bf16_nax_enabled: !streaming && q4ku::q4ku_enabled(gpu),
            q4ku_stage,
            q8_codes: None,
            q8_scales: None,
            ffn_q8_codes: None,
            ffn_q8_scales: None,
            batch_meta: None,
            storage_rows: chunk,
            q4ku_weights: std::collections::HashSet::new(),
        };
        p.alloc(FRAME_WORDS)?; // frame + segmented batch metadata
        let x = p.alloc(h * chunk)?;
        let logits_rows = if streaming {
            match draft {
                Some((_, usize::MAX)) => CHUNK,
                Some(_) => 16,
                None => 1,
            }
        } else {
            CHUNK
        };
        let logits = p.alloc(vocab * logits_rows)?;
        if slots > 1 {
            p.batch_meta = Some(p.alloc(batch::BATCH_META_WORDS)?);
        }
        if q4ku_active {
            let max_k = if draft.is_some() { ff.max(h * 5) } else { ff };
            p.q8_codes = Some(p.alloc_bytes(u64::from(max_k) * u64::from(chunk))?);
            p.q8_scales = Some(p.alloc_bytes(u64::from(max_k / 64) * u64::from(chunk) * 8)?);
        }
        let taps = if draft.is_some() {
            Some(p.alloc(h * 5 * chunk)?)
        } else {
            None
        };
        let norm = p.alloc(h * chunk)?;
        let proj = p.alloc(h * chunk)?;
        let qd = heads * 128;
        let kd = kv * 128;
        let q = p.alloc(qd * chunk)?;
        let k = p.alloc(kd * chunk)?;
        let v = p.alloc(kd * chunk)?;
        let gate = p.alloc(qd * chunk)?;
        let att = p.alloc(qd * chunk)?;
        let kv_split = if !streaming && (heads / kv) % 4 == 0 {
            let slots = if attn_nax::attn_nax_enabled(gpu) && heads / kv == 16 {
                attn_nax::MAX_PARTIAL_SLOTS
            } else {
                8
            };
            let p_out = p.alloc(slots * qd)?;
            let p_stats = p.alloc(slots * heads * 2)?;
            Some((p_out, p_stats))
        } else {
            None
        };
        let rope_inv = p.inv_freq(theta)?;
        let (head_offset, _) = check_tensor(g, "output.weight", &[h as u64, vocab as u64])?;
        let (head, ty) = p.weight("output.weight", &[h as u64, vocab as u64])?;
        ensure!(
            !matches!(ty, 11 | 16..=18 | 21..=22) || vocab % 4 == 0,
            "Q3_K/IQ2/IQ3 head requires four-row alignment"
        );
        let mut order: Vec<_> = pattern.into_iter().enumerate().collect();
        if streaming {
            // Keep the 1 GiB head resident as KV allocations grow. Bit-reversed
            // import order spreads the last (unpinned) layers across passes,
            // so wiring their pages can overlap the preceding GPU work.
            gpu.note_buf_hotness(&[(&p.buffers[head], 64)], 0);
            order.sort_by_key(|(i, _)| i.reverse_bits());
        }
        struct LayerWeightIds {
            i: usize,
            local: bool,
            qkvg: Option<usize>,
            wq: Option<(usize, u32)>,
            wk: Option<(usize, u32)>,
            wv: Option<(usize, u32)>,
            wg: Option<(usize, u32)>,
            qw: usize,
            kw: usize,
            wo: (usize, u32),
            w_gate: (usize, u32),
            w_up: (usize, u32),
            w_down: (usize, u32),
        }
        let mut loaded_layers = Vec::with_capacity(layers as usize);
        for (i, local) in order {
            let name = |key: &str| format!("blk.{i}.{key}.weight");
            let nq = name("attn_q");
            let nk = name("attn_k");
            let nv = name("attn_v");
            let ng = name("attn_gate");
            let qkvg = p.try_weight_qkvg([&nq, &nk, &nv, &ng], h, qd, kd)?;
            let (wq, wk, wv, wg) = if qkvg.is_some() {
                (None, None, None, None)
            } else {
                (
                    Some(p.weight(&nq, &[h as u64, qd as u64])?),
                    Some(p.weight(&nk, &[h as u64, kd as u64])?),
                    Some(p.weight(&nv, &[h as u64, kd as u64])?),
                    Some(p.weight(&ng, &[h as u64, qd as u64])?),
                )
            };
            let (qw, _) = p.weight(&name("attn_q_norm"), &[128])?;
            let (kw, _) = p.weight(&name("attn_k_norm"), &[128])?;
            let wo = p.weight(&name("attn_output"), &[qd as u64, h as u64])?;
            let w_gate = p.weight(&name("ffn_gate"), &[h as u64, ff as u64])?;
            let w_up = p.weight(&name("ffn_up"), &[h as u64, ff as u64])?;
            let w_down = p.weight(&name("ffn_down"), &[ff as u64, h as u64])?;
            loaded_layers.push(LayerWeightIds {
                i,
                local,
                qkvg,
                wq,
                wk,
                wv,
                wg,
                qw,
                kw,
                wo,
                w_gate,
                w_up,
                w_down,
            });
        }
        loaded_layers.sort_by_key(|lw| lw.i);
        let all_trunk_q4ku = q4ku_active
            && h.is_multiple_of(64)
            && ff.is_multiple_of(64)
            && loaded_layers.iter().all(|lw| {
                lw.qkvg.is_some()
                    && p.is_q4ku(lw.wo.0)
                    && p.is_q4ku(lw.w_gate.0)
                    && p.is_q4ku(lw.w_up.0)
                    && p.is_q4ku(lw.w_down.0)
            });
        let (a_opt, b_opt) = if all_trunk_q4ku {
            p.ffn_q8_codes = Some(p.alloc_bytes(u64::from(ff) * u64::from(chunk))?);
            p.ffn_q8_scales = Some(p.alloc_bytes(u64::from(ff / 64) * u64::from(chunk) * 8)?);
            (None, None)
        } else {
            (Some(p.alloc(ff * chunk)?), Some(p.alloc(ff * chunk)?))
        };
        let mut target_kv_specs = Vec::with_capacity(layers as usize);
        let blk0_attn_norm_id = p.weight("blk.0.attn_norm.weight", &[h as u64])?.0;
        p.norm("blk.0.attn_norm.weight", x, norm, h, eps, false)?;
        if all_trunk_q4ku {
            p.add_quant_act(norm, h, 0, 0, true)?;
        }
        let pre_step = std::mem::take(&mut p.steps);
        let pre_steps = pre_step.len();
        let mut ffn_weight_ids: Vec<(usize, (usize, usize, usize))> = Vec::with_capacity(layers as usize);
        // Per-layer buffer IDs for zero-copy 2-chunk interleaved ANE prefill:
        // (cache, local, qw, kw, w_post_attn, w_ffn_norm, w_post_ffn, w_next_or_out_norm).
        #[cfg(target_os = "macos")]
        let mut tc_layer_ids: Vec<(usize, bool, usize, usize, usize, usize, usize, usize)> =
            Vec::with_capacity(layers as usize);
        let mut blocks = Vec::with_capacity(layers as usize);
        for lw in &loaded_layers {
            let i = lw.i;
            let local = lw.local;
            let name = |key: &str| format!("blk.{i}.{key}.weight");
            let win = if local { window } else { 0 };
            // Preserve the oldest key needed by the first query while writing a whole chunk.
            let ring = if local { ctx.min(window + chunk) } else { ctx };
            let cache_words = if kv_q8 {
                if kv_paged { kv * 65 } else { kv * 68 }
            } else {
                kv * 128
            };
            let alloc_rows = if local {
                ring * slots as u32
            } else {
                ctx + (slots as u32 - 1) * batch_ctx
            };
            let cache = p.alloc(alloc_rows * cache_words)?; // FP16 or Q8_0 K+V
            target_kv_specs.push((cache, local, (cache_words * 4) as usize));
            let params = [heads, kv, ring, win, eps.to_bits(), theta.to_bits(), 0, 0];
            if all_trunk_q4ku {
                // Layer 0 input is pre-quantized in `pre_step`; layers 1..51 are quantized inline by previous `OP 24`.
                p.add_q4ku_qkvg(lw.qkvg.unwrap(), q, k, v, gate, h, qd, kd, true)?;
                p.add_kv(2, &[q, k, v, lw.qw, lw.kw, cache, rope_inv], params, true, kv_q8, kv_paged)?;
                p.add_attn(q, cache, gate, att, kv_split, params, true, kv_q8, kv_paged)?;
                p.add_quant_act(att, qd, 0, 0, true)?;
                p.add_q4ku_matmul(lw.wo.0, proj, proj, qd, h, 0, 0, q4ku::Epilogue::None, true)?;
                p.fused_norm_quant(
                    proj,
                    &name("post_attention_norm"),
                    x,
                    &name("ffn_norm"),
                    norm,
                    None,
                    h,
                    1e-8,
                    eps,
                    false,
                )?;
                p.add_fused_ffn_gate_up_quant(lw.w_gate.0, lw.w_up.0, h, ff, true)?;
                let ffn_codes = p.ffn_q8_codes.unwrap();
                let ffn_scales = p.ffn_q8_scales.unwrap();
                p.add_q4ku_matmul_from(
                    lw.w_down.0,
                    ffn_codes,
                    ffn_scales,
                    proj,
                    proj,
                    ff,
                    h,
                    0,
                    0,
                    q4ku::Epilogue::None,
                    true,
                )?;
                let tap = taps.zip(dflash::TAPS.iter().position(|&l| l == i + 1));
                #[cfg(target_os = "macos")]
                {
                    let w_pa = p.weight(&name("post_attention_norm"), &[h as u64])?.0;
                    let w_fn = p.weight(&name("ffn_norm"), &[h as u64])?.0;
                    let w_pf = p.weight(&name("post_ffw_norm"), &[h as u64])?.0;
                    let next_name = if i + 1 < layers as usize {
                        format!("blk.{}.attn_norm.weight", i + 1)
                    } else {
                        "output_norm.weight".to_owned()
                    };
                    let w_nx = p.weight(&next_name, &[h as u64])?.0;
                    tc_layer_ids.push((cache, local, lw.qw, lw.kw, w_pa, w_fn, w_pf, w_nx));
                }
                if i + 1 < layers as usize {
                    let next_norm = format!("blk.{}.attn_norm.weight", i + 1);
                    p.fused_norm_quant(
                        proj,
                        &name("post_ffw_norm"),
                        x,
                        &next_norm,
                        norm,
                        tap,
                        h,
                        1e-8,
                        eps,
                        false,
                    )?;
                } else {
                    // Keep final output_norm in FP32 `norm` so lm_head, eval_logits_batch,
                    // batch_lm_head, burst_verify, and dflash::verify work unchanged.
                    p.fused_norm(
                        proj,
                        &name("post_ffw_norm"),
                        x,
                        "output_norm.weight",
                        norm,
                        tap,
                        h,
                        1e-8,
                        eps,
                    )?;
                }
            } else {
                let a = a_opt.unwrap();
                let b = b_opt.unwrap();
                if let Some(w_qkvg) = lw.qkvg {
                    p.add_quant_act(norm, h, 0, 0, true)?;
                    p.add_q4ku_qkvg(w_qkvg, q, k, v, gate, h, qd, kd, true)?;
                } else {
                    let (wq, tq) = lw.wq.unwrap();
                    let (wk, tk) = lw.wk.unwrap();
                    let (wv, tv) = lw.wv.unwrap();
                    let (wg, tg) = lw.wg.unwrap();
                    let any_qkv_q4ku = p.is_q4ku(wq) || p.is_q4ku(wk) || p.is_q4ku(wv) || p.is_q4ku(wg);
                    if any_qkv_q4ku {
                        p.add_quant_act(norm, h, 0, 0, true)?;
                    }
                    p.linear_from_id(wq, tq, norm, q, h, qd, false, true)?;
                    p.linear_from_id(wk, tk, norm, k, h, kd, false, false)?;
                    p.linear_from_id(wv, tv, norm, v, h, kd, false, false)?;
                    p.linear_from_id(wg, tg, norm, gate, h, qd, false, false)?;
                }
                p.add_kv(2, &[q, k, v, lw.qw, lw.kw, cache, rope_inv], params, true, kv_q8, kv_paged)?;
                p.add_attn(q, cache, gate, att, kv_split, params, true, kv_q8, kv_paged)?;
                p.linear_from_id(lw.wo.0, lw.wo.1, att, proj, qd, h, true, true)?;
                p.fused_norm(
                    proj,
                    &name("post_attention_norm"),
                    x,
                    &name("ffn_norm"),
                    norm,
                    None,
                    h,
                    1e-8,
                    eps,
                )?;
                let (w_gate, tg_f) = lw.w_gate;
                let (w_up, tu_f) = lw.w_up;
                if p.is_q4ku(w_gate) && p.is_q4ku(w_up) {
                    p.add_quant_act(norm, h, 0, 0, true)?;
                    p.add_q4ku_matmul(w_gate, a, a, h, ff, 0, 0, q4ku::Epilogue::None, true)?;
                    p.add_q4ku_matmul(w_up, a, a, h, ff, 0, 0, q4ku::Epilogue::SwiGluInPlace, true)?;
                } else {
                    p.linear_from_id(w_gate, tg_f, norm, a, h, ff, true, true)?;
                    p.linear_from_id(w_up, tu_f, norm, b, h, ff, !p.is_q4ku(w_gate), false)?;
                    p.add(4, &[a, b], [ff, 0, 0, 0, 0, 0, 0, 0], true)?;
                }
                p.linear_from_id(lw.w_down.0, lw.w_down.1, a, proj, ff, h, true, true)?;
                let next_norm = if i + 1 < layers as usize {
                    format!("blk.{}.attn_norm.weight", i + 1)
                } else {
                    "output_norm.weight".to_owned()
                };
                let tap = taps.zip(dflash::TAPS.iter().position(|&l| l == i + 1));
                p.fused_norm(
                    proj,
                    &name("post_ffw_norm"),
                    x,
                    &next_norm,
                    norm,
                    tap,
                    h,
                    1e-8,
                    eps,
                )?;
            }
            ffn_weight_ids.push((i, (lw.w_gate.0, lw.w_up.0, lw.w_down.0)));
            blocks.push((i, std::mem::take(&mut p.steps)));
        }
        p.steps = pre_step
            .into_iter()
            .chain(blocks.into_iter().flat_map(|(_, steps)| steps))
            .collect();
        let head_params = [h, vocab, 1, ty, 0, 0, scale.to_bits(), cap.to_bits()];
        let head_is_q4ku = p.is_q4ku(head);
        let head_steps = if head_is_q4ku {
            p.add_quant_act(norm, h, u32::MAX, 1, true)?;
            p.add_q4ku_matmul(
                head,
                logits,
                logits,
                h,
                vocab,
                u32::MAX,
                1,
                q4ku::Epilogue::HeadSoftcap { scale, cap },
                true,
            )?;
            2usize
        } else {
            p.add_head(&[head, norm, logits], head_params, true)?;
            1usize
        };
        let batch_lm_head = if slots > 1 {
            let saved_steps = std::mem::take(&mut p.steps);
            if head_is_q4ku {
                p.add_quant_act(norm, h, 0, 0, true)?;
                p.add_q4ku_matmul(
                    head,
                    logits,
                    logits,
                    h,
                    vocab,
                    0,
                    0,
                    q4ku::Epilogue::HeadSoftcap { scale, cap },
                    true,
                )?;
            } else {
                p.add_inner(
                    0,
                    &[head, norm, logits],
                    [h, vocab, 0, ty, 0, 0, 0, 0],
                    true,
                    false,
                    vocab % 64 == 0,
                )?;
            }
            let bh = std::mem::take(&mut p.steps);
            p.steps = saved_steps;
            Some(bh)
        } else {
            None
        };
        let burst_verify = if draft.is_none() && !streaming && logits_rows >= 8 {
            let saved_steps = std::mem::take(&mut p.steps);
            if head_is_q4ku {
                p.add_quant_act(norm, h, 0, 0, true)?;
                p.add_q4ku_matmul(head, logits, logits, h, vocab, 0, 0, q4ku::Epilogue::None, true)?;
            } else {
                p.add_inner(
                    0,
                    &[head, norm, logits],
                    [h, vocab, 0, ty, 0, 0, 0, 0],
                    true,
                    false,
                    vocab % 64 == 0,
                )?;
            }
            let v_head = std::mem::take(&mut p.steps);
            let b_winners = p.alloc(logits_rows)?;
            p.add(11, &[logits, b_winners], [vocab, 0, 0, 0, 0, 0, scale.to_bits(), cap.to_bits()], true)?;
            let v_am = p.steps.pop().unwrap();
            p.steps = saved_steps;
            Some((v_head, v_am, b_winners))
        } else {
            None
        };
        let target_all_q4ku = all_trunk_q4ku && head_is_q4ku;
        let mut draft = if let Some((dg, n)) = draft {
            if !streaming {
                advise_gguf_willneed(dg, gpu.device_local_heap_bytes());
            }
            ensure!(
                h == 6656 && ff == 19968 && vocab == 202048,
                "DFlash requires Glimmer 1.5 30B"
            );
            let steps = std::mem::take(&mut p.steps);
            p.g = dg;
            p.weights_1d.clear();
            let d = Draft::build(
                &mut p,
                g,
                head_offset,
                ctx,
                chunk,
                n,
                taps.unwrap(),
                norm,
                head,
                head_params,
                head_is_q4ku,
                slots,
            )?;
            p.steps = steps;
            Some(d)
        } else {
            None
        };
        // Drop the temporary 128 MiB GPU repack staging buffer right after load!
        p.q4ku_stage = None;
        let used_q4ku = target_all_q4ku;
        if !p.q4ku_weights.is_empty() {
            eprintln!(
                "Glimmer: Apple10 INT8 NAX q4ku active ({} matrices repacked, target_all={}, chunk={chunk})",
                p.q4ku_weights.len(),
                target_all_q4ku
            );
        }
        // Metal 4 binds raw addresses. Unlike Metal 3's setBuffer calls, those
        // cannot safely reference imports outside the device residency set.
        let missing = gpu.nonresident_import_bytes();
        if gpu.has_metal4() {
            ensure!(missing == 0, "Glimmer: {} MiB outside Metal 4 residency; reduce context or try LUNATIC_METAL4=0 for native Metal 3 buffer binding", missing.div_ceil(1 << 20));
        }
        // Four layers per pass when at most a quarter of the layers are
        // transient. For heavier oversubscription limit each pass to one.
        let steps_per_layer = (p.steps.len() - pre_steps - head_steps) / layers as usize;
        let submission_steps = if missing == 0 {
            p.steps.len()
        } else if missing <= (2560 << 20) {
            4 * steps_per_layer
        } else {
            steps_per_layer
        };
        let resident = submission_steps == p.steps.len();
        #[cfg(target_os = "macos")]
        let ane_ffn = if resident
            && all_trunk_q4ku
            && steps_per_layer == 9
            && ffn_weight_ids.len() == layers as usize
            && ffn_weight_ids
                .iter()
                .all(|&(_, (wg, wu, wd))| p.is_q4ku(wg) && p.is_q4ku(wu) && p.is_q4ku(wd))
        {
            let lw: Vec<(&Buf, &Buf, &Buf)> = ffn_weight_ids
                .iter()
                .map(|&(_, (wg, wu, wd))| (&p.buffers[wg], &p.buffers[wu], &p.buffers[wd]))
                .collect();
            match ane_ffn::AneFfnSplit::try_new(
                gpu,
                h,
                ff,
                chunk,
                &p.buffers[norm],
                &p.buffers[proj],
                proj,
                &lw,
            ) {
                Ok(split) => split,
                Err(err) => {
                    eprintln!("Glimmer: ANE FFN split unavailable ({err}); using GPU-only");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(target_os = "macos")]
        let two_chunk = if let Some(ref ane) = ane_ffn {
            if attn_nax::attn_nax_enabled(gpu) && tc_layer_ids.len() == layers as usize {
                let q8_c = p.q8_codes.unwrap();
                let q8_s = p.q8_scales.unwrap();
                let ffn_c = p.ffn_q8_codes.unwrap();
                let ffn_s = p.ffn_q8_scales.unwrap();
                let taps_b = if let Some(ti) = taps {
                    Some(gpu.alloc(p.buffers[ti].size)?)
                } else {
                    None
                };
                let pre_norm_b = pipeline(
                    gpu,
                    1,
                    0,
                    &[&ane.x_save_b, &p.buffers[blk0_attn_norm_id], &p.buffers[norm], &ane.frame_b],
                )?;
                let mut tc_layers = Vec::with_capacity(layers as usize);
                for (l_idx, &(cache, local, qw, kw, w_pa, w_fn, w_pf, w_nx)) in tc_layer_ids.iter().enumerate() {
                    let (_, (_, _, wd)) = ffn_weight_ids[l_idx];
                    let rope_kv_b = pipeline_with_kv_opts(
                        gpu,
                        2,
                        0,
                        &[
                            &p.buffers[q],
                            &p.buffers[k],
                            &p.buffers[v],
                            &p.buffers[qw],
                            &p.buffers[kw],
                            &p.buffers[cache],
                            &p.buffers[rope_inv],
                            &ane.frame_b,
                        ],
                        kv_q8,
                        false,
                        kv_paged,
                    )?;
                    let attn_b = attn_nax::TargetAttnNax::bind_prefill_fast(
                        gpu,
                        &p.buffers[q],
                        &p.buffers[cache],
                        &p.buffers[gate],
                        &p.buffers[att],
                        &ane.frame_b,
                        kv_q8,
                        kv_paged,
                        local,
                    )?;
                    let post_attn_b = pipeline(
                        gpu,
                        24,
                        0,
                        &[
                            &p.buffers[proj],
                            &p.buffers[w_pa],
                            &ane.x_save_b,
                            &p.buffers[w_fn],
                            &p.buffers[norm],
                            &ane.x_save_b,
                            &p.buffers[q8_c],
                            &p.buffers[q8_s],
                            &ane.frame_b,
                        ],
                    )?;
                    let ffn_down_a = q4ku::bind_matmul_prefill_only(
                        gpu,
                        &p.buffers[wd],
                        &p.buffers[ffn_c],
                        &p.buffers[ffn_s],
                        &ane.y_save_a,
                        &ane.y_save_a,
                        &p.buffers[0],
                        q4ku::Epilogue::None,
                    )?;
                    let ffn_down_b = q4ku::bind_matmul_prefill_only(
                        gpu,
                        &p.buffers[wd],
                        &p.buffers[ffn_c],
                        &p.buffers[ffn_s],
                        &ane.y_save_b,
                        &ane.y_save_b,
                        &ane.frame_b,
                        q4ku::Epilogue::None,
                    )?;
                    let tap_buf_a = taps.map_or(&p.buffers[x], |ti| &p.buffers[ti]);
                    let tap_buf_b = taps_b.as_ref().unwrap_or(&ane.x_save_b);
                    let (post_ffn_a, post_ffn_b) = if l_idx + 1 < layers as usize {
                        (
                            pipeline(
                                gpu,
                                24,
                                0,
                                &[
                                    &ane.y_save_a,
                                    &p.buffers[w_pf],
                                    &p.buffers[x],
                                    &p.buffers[w_nx],
                                    &p.buffers[norm],
                                    tap_buf_a,
                                    &p.buffers[q8_c],
                                    &p.buffers[q8_s],
                                    &p.buffers[0],
                                ],
                            )?,
                            pipeline(
                                gpu,
                                24,
                                0,
                                &[
                                    &ane.y_save_b,
                                    &p.buffers[w_pf],
                                    &ane.x_save_b,
                                    &p.buffers[w_nx],
                                    &p.buffers[norm],
                                    tap_buf_b,
                                    &p.buffers[q8_c],
                                    &p.buffers[q8_s],
                                    &ane.frame_b,
                                ],
                            )?,
                        )
                    } else {
                        (
                            pipeline(
                                gpu,
                                14,
                                0,
                                &[
                                    &ane.y_save_a,
                                    &p.buffers[w_pf],
                                    &p.buffers[x],
                                    &p.buffers[w_nx],
                                    &p.buffers[norm],
                                    &p.buffers[x],
                                    &p.buffers[0],
                                ],
                            )?,
                            pipeline(
                                gpu,
                                14,
                                0,
                                &[
                                    &ane.y_save_b,
                                    &p.buffers[w_pf],
                                    &ane.x_save_b,
                                    &p.buffers[w_nx],
                                    &p.buffers[norm],
                                    &ane.x_save_b,
                                    &ane.frame_b,
                                ],
                            )?,
                        )
                    };
                    tc_layers.push(TwoChunkLayerPipes {
                        rope_kv_b,
                        attn_b,
                        post_attn_b,
                        ffn_down_a,
                        ffn_down_b,
                        post_ffn_a,
                        post_ffn_b,
                    });
                }
                Some(TwoChunkPipes {
                    pre_norm_b,
                    layers: tc_layers,
                    taps_idx: taps,
                    taps_b,
                })
            } else {
                None
            }
        } else {
            None
        };
        let decode = p
            .steps
            .chunks(submission_steps)
            .map(|batch| {
                let mut items = Vec::with_capacity(batch.len() + 64);
                for s in batch {
                    s.push_items(1, None, AttnMode::Causal, false, &mut items);
                }
                if let Some(d) = draft.as_ref().filter(|_| resident) {
                    items.extend(d.tail(VerifyMode::None).map(|s| s.item(1)));
                }
                gpu.record_items(&items)
            })
            .collect::<Result<Vec<_>>>()?;
        let decode_long = if resident {
            let mut items = Vec::with_capacity(p.steps.len() + 64);
            for s in &p.steps {
                s.push_items(1, None, AttnMode::Causal, true, &mut items);
            }
            if let Some(d) = draft.as_ref() {
                items.extend(d.tail(VerifyMode::None).map(|s| s.item(1)));
            }
            Some(gpu.record_items(&items)?)
        } else {
            None
        };
        let (prefill_chunk, prefill_chunk_nodraft) = if resident {
            let end = p.steps.len() - head_steps;
            let mut items = Vec::with_capacity(end + 64);
            for s in &p.steps[..end] {
                s.push_items(chunk, None, AttnMode::Causal, false, &mut items);
            }
            let nodraft = if draft.is_some() {
                Some(gpu.record_items(&items)?)
            } else {
                None
            };
            if let Some(d) = draft.as_ref() {
                items.extend(d.encode_iter().map(|s| s.item(chunk)));
            }
            (Some(gpu.record_items(&items)?), nodraft)
        } else {
            (None, None)
        };
        let (verify_cmds, verify_cmds_32) = if resident {
            if let Some(d) = draft.as_mut() {
                d.record_propose(gpu)?;
                let rec = |n: u32, mode: VerifyMode| -> Result<RecordedCmd> {
                    let end = p.steps.len() - if mode.uses_verify_head(head_is_q4ku) { head_steps } else { 0 };
                    let mut items = Vec::with_capacity(end + 64);
                    for s in &p.steps[..end] {
                        mode.push_target_items(s, n, Projection::for_rows(n), AttnMode::Tree, &mut items);
                    }
                    items.extend(d.tail(mode).map(|s| s.item(n)));
                    gpu.record_items(&items)
                };
                let sampled_mode = VerifyMode::sampled(kv_q8 && !kv_paged);
                let cmds = [
                    rec(8, VerifyMode::Greedy)?,
                    rec(16, VerifyMode::Greedy)?,
                    rec(8, sampled_mode)?,
                    rec(16, sampled_mode)?,
                ];
                let cmds_32 = if TreeConfig::from_env().fixed_size == Some(32) && logits_rows >= 32 {
                    Some([rec(32, VerifyMode::Greedy)?, rec(32, sampled_mode)?])
                } else {
                    None
                };
                (Some(cmds), cmds_32)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let decode_greedy = if resident && draft.is_none() && vocab % 4 == 0 {
            let winner = gpu.alloc(4)?;
            let op11 = pipeline(gpu, 11, 0, &[&p.buffers[logits], &winner, &p.buffers[0]])?;
            let op11_params = [vocab, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0.0f32.to_bits()];
            let rec_g = |split_kv: bool| -> Result<RecordedCmd> {
                let mut items = Vec::with_capacity(p.steps.len() + 65);
                for s in &p.steps {
                    s.push_items(1, None, AttnMode::Causal, split_kv, &mut items);
                }
                items.push(Item::Dispatch2(
                    &op11,
                    bytemuck::cast_slice(&op11_params),
                    1,
                    1,
                    true,
                ));
                gpu.record_items(&items)
            };
            Some((rec_g(false)?, rec_g(true)?, winner))
        } else {
            None
        };
        let mut compact_kv_pipes = Vec::new();
        let compact_frame_buf = if draft.is_some() {
            Some(gpu.alloc(1024)?)
        } else {
            None
        };
        if let Some(ref cfb) = compact_frame_buf {
            let draft_specs = draft.as_ref().map(|d| d.kv_specs()).unwrap_or(&[]);
            compact_kv_pipes.reserve(target_kv_specs.len() + draft_specs.len());
            for &(buf_idx, is_local, row_b) in &target_kv_specs {
                let row_words = (row_b / 4) as u32;
                let ring = if is_local { swa_ring } else { ctx };
                let pipe = pipeline_with_kv_opts(
                    gpu,
                    19,
                    0,
                    &[&p.buffers[buf_idx], cfb],
                    kv_q8,
                    false,
                    kv_paged,
                )?;
                let (k_arg, m_arg, gx) = if kv_paged {
                    (256u32, kv, 1u32)
                } else {
                    (row_words, 0u32, row_words.div_ceil(256))
                };
                compact_kv_pipes.push((
                    pipe,
                    [k_arg, m_arg, ring, u32::from(is_local), 0, 0, 0, 0],
                    gx,
                    is_local,
                ));
            }
            for &(buf_idx, row_b) in draft_specs {
                let row_words = (row_b / 4) as u32;
                let pipe = pipeline_with_kv(
                    gpu,
                    19,
                    0,
                    &[&p.buffers[buf_idx], cfb],
                    false,
                )?;
                compact_kv_pipes.push((
                    pipe,
                    [row_words, 0, swa_ring, 1, 0, 0, 0, 0],
                    row_words.div_ceil(256),
                    true,
                ));
            }
        }
        let compact_kv_cmd = if !compact_kv_pipes.is_empty() {
            let items: Vec<_> = compact_kv_pipes
                .iter()
                .map(|(pipe, params, gx, _)| {
                    Item::Dispatch2(pipe, bytemuck::cast_slice(params), *gx, 1, false)
                })
                .collect();
            Some(gpu.record_items(&items)?)
        } else {
            None
        };
        if slots > 1 {
            eprintln!(
                "Glimmer multi-slot: {slots} slots active (slot 0 ctx={ctx}, batched slot_ctx_cap={batch_ctx})"
            );
        }
        let emb_row_bytes =
            (h as usize / emb_type.block_elems() as usize) * emb_type.block_bytes() as usize;
        let emb_total_bytes = (vocab as usize) * emb_row_bytes;
        let emb_resident_disabled = matches!(
            std::env::var("LUNATIC_GLIMMER_RESIDENT_EMB").ok().as_deref(),
            Some("0" | "false" | "off")
        );
        let emb_resident = if !streaming
            && gpu.device_local_heap_bytes() >= (28u64 << 30)
            && emb_total_bytes <= (1536usize << 20)
            && !emb_resident_disabled
        {
            let map = g.primary_mapping().0;
            Some(map[emb..emb + emb_total_bytes].to_vec())
        } else {
            None
        };
        let mut mask_emb_row = vec![0.0f32; h as usize];
        if (dflash::MASK as usize) < (vocab as usize) {
            let map = g.primary_mapping().0;
            let src_slice = emb_resident
                .as_deref()
                .unwrap_or(&map[emb..]);
            let off = (dflash::MASK as usize) * emb_row_bytes;
            if off + emb_row_bytes <= src_slice.len() {
                quant::dequant_row(emb_type, &src_slice[off..off + emb_row_bytes], &mut mask_emb_row);
            }
        }
        let can_gpu_embed = (h as usize).is_multiple_of(emb_type.block_elems() as usize)
            && (h as usize).is_multiple_of(4)
            && matches!(emb_ggml_ty, 0 | 1 | 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 16..=18 | 20..=23 | 30);
        let decode_ahead = if resident
            && can_gpu_embed
            && draft.is_some()
            && compact_frame_buf.is_some()
            && !compact_kv_pipes.is_empty()
        {
            let map = g.primary_mapping().0;
            let try_build = || -> Result<Option<DecodeAheadGpu>> {
                // Import only the embedding table's page-aligned span, not the whole shared mmap window.
                let emb_buf = match gpu.import_from_mmap_span(&map, emb as u64, emb_total_bytes as u64) {
                    Ok(b) => b,
                    Err(err) => {
                        eprintln!("Glimmer: DecodeAhead disabled (token_embd import failed: {err})");
                        return Ok(None);
                    }
                };
                if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
                    drop(emb_buf);
                    let _ = gpu.nonresident_import_bytes();
                    eprintln!("Glimmer: DecodeAhead disabled (token_embd import exceeds Metal 4 working set)");
                    return Ok(None);
                }
                let d = draft.as_ref().unwrap();
                let cfb = compact_frame_buf.as_ref().unwrap();
                let verifier = crate::spec_gpu::SpecVerifierGpu::new(
                    gpu,
                    &p.buffers[d.top64_buf()],
                    &p.buffers[d.winners_buf()],
                    slots.max(1),
                )?;
                let cfg_buf = gpu.alloc(
                    (batch::MAX_METAL_SLOTS * std::mem::size_of::<DecodeAheadLaneCfg>()) as u64,
                )?;
                let mask_emb_buf = gpu.alloc((h as usize * 4) as u64)?;
                gpu.write_buf(&mask_emb_buf, bytemuck::cast_slice(&mask_emb_row))?;
                let dummy_meta_buf = if p.batch_meta.is_none() {
                    Some(gpu.alloc(16)?)
                } else {
                    None
                };
                if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
                    drop(dummy_meta_buf);
                    drop(mask_emb_buf);
                    drop(cfg_buf);
                    drop(verifier);
                    drop(emb_buf);
                    let _ = gpu.nonresident_import_bytes();
                    eprintln!("Glimmer: DecodeAhead disabled (buffers exceed Metal 4 working set)");
                    return Ok(None);
                }
                let meta_ref = match p.batch_meta {
                    Some(idx) => &p.buffers[idx],
                    None => dummy_meta_buf.as_ref().unwrap(),
                };
                let commit_prep_pipe = pipeline(
                    gpu,
                    25,
                    0,
                    &[verifier.lanes_out_buf(), &cfg_buf, cfb],
                )?;
                let draft_prep_pipe = pipeline(
                    gpu,
                    26,
                    emb_ggml_ty,
                    &[
                        &emb_buf,
                        &mask_emb_buf,
                        verifier.lanes_out_buf(),
                        &cfg_buf,
                        &p.buffers[0],
                        &p.buffers[1],
                        meta_ref,
                    ],
                )?;
                let tail_includes_head = !d.has_dynamic_shortlist();
                let spec_push_1 = crate::spec_gpu::SpecVerifierGpu::push_bytes(1);
                let op25_push_1: [u32; 8] = [1, 0, 0, 0, 0, 0, 0, 0];
                let rec_vc = |n: u32, mode: VerifyMode| -> Result<RecordedCmd> {
                    let end = p.steps.len()
                        - if mode.uses_verify_head(head_is_q4ku) {
                            head_steps
                        } else {
                            0
                        };
                    let mut items = Vec::with_capacity(end + compact_kv_pipes.len() + 68);
                    for s in &p.steps[..end] {
                        mode.push_target_items(s, n, Projection::for_rows(n), AttnMode::Tree, &mut items);
                    }
                    items.extend(d.tail(mode).map(|s| s.item(n)));
                    items.push(verifier.item(&spec_push_1, 1, true));
                    items.push(Item::Dispatch2(
                        &commit_prep_pipe,
                        bytemuck::cast_slice(&op25_push_1),
                        1,
                        1,
                        true,
                    ));
                    for (ci, (pipe, params, gx, _)) in compact_kv_pipes.iter().enumerate() {
                        items.push(Item::Dispatch2(
                            pipe,
                            bytemuck::cast_slice(params),
                            *gx,
                            1,
                            ci == 0,
                        ));
                    }
                    gpu.record_items(&items)
                };
                let sampled_mode = VerifyMode::sampled(kv_q8 && !kv_paged);
                let single_verify_commit = Some([
                    rec_vc(8, VerifyMode::Greedy)?,
                    rec_vc(16, VerifyMode::Greedy)?,
                    rec_vc(8, sampled_mode)?,
                    rec_vc(16, sampled_mode)?,
                ]);
                let gx_prep = (h / 4).div_ceil(256);
                let rec_tail = |n: u32| -> Result<RecordedCmd> {
                    let op26_push: [u32; 8] = [h, vocab, 1, 0, emb_row_bytes as u32, n, 0, 0];
                    let mut items = Vec::with_capacity(132);
                    items.push(Item::Dispatch2(
                        &draft_prep_pipe,
                        bytemuck::cast_slice(&op26_push),
                        gx_prep,
                        n,
                        true,
                    ));
                    let after_prep = items.len();
                    d.push_single_tail_items(n, tail_includes_head, &mut items);
                    if let Some(first_layer_item) = items.get_mut(after_prep) {
                        force_item_barrier(first_layer_item);
                    }
                    gpu.record_items(&items)
                };
                let single_tail_cmds = Some([rec_tail(8)?, rec_tail(16)?]);
                let single_head_cmds = if !tail_includes_head {
                    let rec_head = |n: u32| -> Result<RecordedCmd> {
                        let mut items = Vec::with_capacity(8);
                        d.push_single_head_items(n, &mut items);
                        gpu.record_items(&items)
                    };
                    Some([rec_head(8)?, rec_head(16)?])
                } else {
                    None
                };
                Ok(Some(DecodeAheadGpu {
                    single_verify_commit,
                    single_tail_cmds,
                    single_head_cmds,
                    batch_verify_commit: std::collections::HashMap::new(),
                    batch_tail_cmds: std::collections::HashMap::new(),
                    batch_head_cmds: std::collections::HashMap::new(),
                    verifier,
                    cfg_buf,
                    _emb_buf: emb_buf,
                    _mask_emb_buf: mask_emb_buf,
                    _dummy_meta_buf: dummy_meta_buf,
                    commit_prep_pipe,
                    draft_prep_pipe,
                    emb_row_bytes: emb_row_bytes as u32,
                    tail_includes_head,
                }))
            };
            match try_build() {
                Ok(da) => da,
                Err(err) => {
                    eprintln!("Glimmer: DecodeAhead init failed ({err}); falling back to CPU verify");
                    None
                }
            }
        } else {
            None
        };
        Ok(Self {
            draft,
            decode,
            decode_long,
            decode_greedy,
            prefill_chunk,
            prefill_chunk_nodraft,
            #[cfg(target_os = "macos")]
            ane_ffn,
            #[cfg(target_os = "macos")]
            two_chunk,
            verify_cmds,
            verify_cmds_32,
            decode_ahead,
            burst_verify,
            submission_steps,
            steps: p.steps,
            buffers: p.buffers,
            mapping: g.primary_mapping().0,
            emb_resident,
            emb,
            emb_type,
            logits: vec![0.; vocab as usize],
            hidden: h as usize,
            eps,
            ctx: ctx as usize,
            chunk,
            swa_ring,
            kv_q8,
            kv_paged,
            q4ku_active: used_q4ku,
            head_is_q4ku,
            pre_steps,
            layer_steps: steps_per_layer,
            head_steps,
            q8_codes: p.q8_codes,
            q8_scales: p.q8_scales,
            norm_buf: norm,
            head_buf: head,
            head_ty: ty,
            head_params,
            batch_head: None,
            batch_lm_head,
            batch_meta_buf: p.batch_meta,
            batch_draft_cmds: std::collections::HashMap::new(),
            batch_verify_cmds: std::collections::HashMap::new(),
            batch_compact_cmds: [None, None, None, None],
            pending_batch_ahead: None,
            batch_ahead_invalidated: false,
            #[cfg(test)]
            decode_ahead_override: None,
            n_slots: slots,
            batch_ctx,
            target_kv_specs,
            compact_kv_pipes,
            compact_frame_buf,
            compact_kv_cmd,
            mask_emb_row,
            cached_plain: None,
            history: vec![],
            oldest: 0,
            live_saved_logits: None,
            bank_cache: GlimmerHistoryCache::new(0),
            active_bank: None,
            slot_banks: [None; batch::MAX_METAL_SLOTS],
            slot_lookups: (0..slots).map(|_| dflash::LookupIndex::new()).collect(),
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), gl_metal_kv_ident(&g.path))),
            governor: SpecGovernor::new(),
            verify_budget: crate::qwen4_spec::VerifyBudget::new(),
            lookup_acceptance: crate::qwen4_spec::LookupAcceptance::new(),
        })
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, gl_metal_kv_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        let draft_specs = self.draft.as_ref().map(|d| d.kv_specs()).unwrap_or(&[]);
        let mut w = Vec::with_capacity(8 * 11);
        for v in [
            GLIMMER_METAL_KV_MAGIC as u64 | ((GLIMMER_METAL_KV_VERSION as u64) << 32),
            ident[0],
            ident[1],
            ident[2],
            self.ctx as u64,
            self.swa_ring as u64,
            self.kv_q8 as u64,
            self.kv_paged as u64,
            self.target_kv_specs.len() as u64,
            draft_specs.len() as u64,
            self.n_slots as u64,
        ] {
            w.extend_from_slice(&v.to_le_bytes());
        }
        w
    }

    fn kv_slice_rows(&self, len: usize, is_local: bool, is_draft: bool) -> usize {
        let swa_cap = self.swa_ring as usize;
        if is_draft || is_local {
            if len > swa_cap {
                swa_cap
            } else if !is_draft && self.kv_paged {
                len.next_multiple_of(32).min(swa_cap)
            } else {
                len
            }
        } else if self.kv_paged {
            len.next_multiple_of(32).min(self.ctx)
        } else {
            len.min(self.ctx)
        }
    }

    /// Dump live SWA + Global KV (and optional DFlash-2 draft KV) to `<path>.tmp`, then atomically
    /// rename onto `<path>` so the next `serve` / proxy reload skips cold re-prefill.
    pub fn save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        if self.n_slots > 1 || self.decode.len() > 1 {
            return Ok(false);
        }
        let len = self.history.len();
        if len < GLIMMER_METAL_KV_MIN_TOKENS {
            eprintln!("Glimmer: kv snapshot skipped: live history holds only {len} tokens");
            return Ok(false);
        }
        let t0 = Instant::now();
        let draft_specs = self.draft.as_ref().map(|d| d.kv_specs()).unwrap_or(&[]);
        let mut max_bytes = 16u64;
        for &(_, is_local, row_b) in &self.target_kv_specs {
            let n = (self.kv_slice_rows(len, is_local, false) * row_b) as u64;
            max_bytes = max_bytes.max(n);
        }
        for &(_, row_b) in draft_specs {
            let n = (self.kv_slice_rows(len, true, true) * row_b) as u64;
            max_bytes = max_bytes.max(n);
        }
        let stage = gpu.alloc_readback(max_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&self.kv_snapshot_header(ident))?;
        out.write_all(&(len as u64).to_le_bytes())?;
        out.write_all(&(self.oldest as u64).to_le_bytes())?;
        out.write_all(bytemuck::cast_slice(&self.history[..len]))?;

        for &(buf_idx, is_local, row_b) in &self.target_kv_specs {
            let n = self.kv_slice_rows(len, is_local, false) * row_b;
            if n > 0 {
                gpu.run_items(&[Item::Copy(&self.buffers[buf_idx], 0, &stage, 0, n as u64)], 1)?;
                gpu.read_buf_at(&stage, 0, &mut buf[..n])?;
                out.write_all(&buf[..n])?;
            }
        }
        for &(buf_idx, row_b) in draft_specs {
            let n = self.kv_slice_rows(len, true, true) * row_b;
            if n > 0 {
                gpu.run_items(&[Item::Copy(&self.buffers[buf_idx], 0, &stage, 0, n as u64)], 1)?;
                gpu.read_buf_at(&stage, 0, &mut buf[..n])?;
                out.write_all(&buf[..n])?;
            }
        }
        out.flush()?;
        let written = out.into_inner()?.metadata().map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)
            .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
        eprintln!(
            "Glimmer: wrote kv snapshot {} ({len} tokens, draft={}, {:.1} MiB) in {:.1} ms",
            path.display(),
            !draft_specs.is_empty(),
            written as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload a `--kv-snapshot` written by the previous process into live SWA + Global KV
    /// (and optional draft KV). Missing, mismatched, or corrupt files log a warning and start cold.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        if self.n_slots > 1 || self.decode.len() > 1 {
            return Ok(false);
        }
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("Glimmer: kv snapshot {} unreadable ({e}); starting cold", path.display());
                return Ok(false);
            }
        };
        let t0 = Instant::now();
        let header = self.kv_snapshot_header(ident);
        if bytes.len() < header.len() + 16 || bytes[..header.len()] != header[..] {
            eprintln!(
                "Glimmer: kv snapshot {} ignored: written for a different model, context, or KV geometry",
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
        let Some(len_u64) = read_u64(&bytes, &mut off) else {
            eprintln!("Glimmer: kv snapshot {} truncated; starting cold", path.display());
            return Ok(false);
        };
        let Some(oldest_u64) = read_u64(&bytes, &mut off) else {
            eprintln!("Glimmer: kv snapshot {} truncated; starting cold", path.display());
            return Ok(false);
        };
        let len = len_u64 as usize;
        let oldest = oldest_u64 as usize;
        let min_oldest = len.saturating_sub(self.swa_ring as usize);
        if len < GLIMMER_METAL_KV_MIN_TOKENS || len > self.ctx || oldest < min_oldest || oldest > len {
            eprintln!("Glimmer: kv snapshot {} has invalid bounds (len={len}, oldest={oldest}, min_oldest={min_oldest}); starting cold", path.display());
            return Ok(false);
        }
        let Some(tok_bytes) = len.checked_mul(4) else {
            return Ok(false);
        };
        let Some(tok_sl) = bytes.get(off..off.saturating_add(tok_bytes)) else {
            eprintln!("Glimmer: kv snapshot {} truncated tokens; starting cold", path.display());
            return Ok(false);
        };
        let mut tokens = vec![0u32; len];
        bytemuck::cast_slice_mut(&mut tokens).copy_from_slice(tok_sl);
        off += tok_bytes;

        let draft_specs: Vec<(usize, usize)> = self.draft.as_ref().map(|d| d.kv_specs().to_vec()).unwrap_or_default();
        let mut expected_kv = 0usize;
        for &(_, is_local, row_b) in &self.target_kv_specs {
            let Some(n) = self.kv_slice_rows(len, is_local, false).checked_mul(row_b) else {
                return Ok(false);
            };
            let Some(sum) = expected_kv.checked_add(n) else { return Ok(false); };
            expected_kv = sum;
        }
        for &(_, row_b) in &draft_specs {
            let Some(n) = self.kv_slice_rows(len, true, true).checked_mul(row_b) else {
                return Ok(false);
            };
            let Some(sum) = expected_kv.checked_add(n) else { return Ok(false); };
            expected_kv = sum;
        }
        if off.checked_add(expected_kv) != Some(bytes.len()) {
            eprintln!(
                "Glimmer: kv snapshot {} size mismatch ({} vs {}); starting cold",
                path.display(),
                bytes.len(),
                off + expected_kv
            );
            return Ok(false);
        }

        let mut max_bytes = 16u64;
        for &(_, is_local, row_b) in &self.target_kv_specs {
            max_bytes = max_bytes.max((self.kv_slice_rows(len, is_local, false) * row_b) as u64);
        }
        for &(_, row_b) in &draft_specs {
            max_bytes = max_bytes.max((self.kv_slice_rows(len, true, true) * row_b) as u64);
        }
        let stage = gpu.alloc_readback(max_bytes)?;
        for &(buf_idx, is_local, row_b) in &self.target_kv_specs {
            let n = self.kv_slice_rows(len, is_local, false) * row_b;
            if n > 0 {
                gpu.write_buf_at(&stage, 0, &bytes[off..off + n])?;
                gpu.run_items(&[Item::Copy(&stage, 0, &self.buffers[buf_idx], 0, n as u64)], 1)?;
                off += n;
            }
        }
        for &(buf_idx, row_b) in &draft_specs {
            let n = self.kv_slice_rows(len, true, true) * row_b;
            if n > 0 {
                gpu.write_buf_at(&stage, 0, &bytes[off..off + n])?;
                gpu.run_items(&[Item::Copy(&stage, 0, &self.buffers[buf_idx], 0, n as u64)], 1)?;
                off += n;
            }
        }

        self.history = tokens;
        self.oldest = oldest;
        self.live_saved_logits = None;
        self.cached_plain = None;
        self.bank_cache.clear();
        self.active_bank = None;
        self.slot_banks = [None; batch::MAX_METAL_SLOTS];
        for l in &mut self.slot_lookups {
            l.clear();
        }
        if self.bank_cache.max_banks > 0 {
            let _ = self.sync_kv_bank(gpu, false);
        }
        eprintln!(
            "Glimmer: restored kv snapshot {} ({len} tokens, draft={}, {:.1} MiB) in {:.1} ms",
            path.display(),
            !draft_specs.is_empty(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Enable up to 4–6 compact grow-on-demand GPU KV history banks for multi-conversation HTTP serving
    /// (`LUNATIC_SINGLE_BANK=1` opts out).
    pub fn enable_auto_history_banks(&mut self, gpu: &Gpu) {
        let single_bank = matches!(
            std::env::var("LUNATIC_SINGLE_BANK").ok().as_deref(),
            Some("1" | "true")
        );
        if single_bank || self.decode.len() > 1 {
            return;
        }
        if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
            return;
        }
        self.bank_cache.max_banks = if gpu.device_local_heap_bytes() >= (24u64 << 30) {
            6
        } else {
            4
        };
    }

    #[inline]
    pub(super) fn emb_slice(&self) -> &[u8] {
        match self.emb_resident.as_deref() {
            Some(buf) => buf,
            None => &self.mapping[self.emb..],
        }
    }

    fn embed_row(&self, id: u32, row: &mut [f32]) -> Result<()> {
        ensure!((id as usize) < self.logits.len(), "invalid Glimmer token");
        let bytes = self.hidden / self.emb_type.block_elems() as usize
            * self.emb_type.block_bytes() as usize;
        let start = id as usize * bytes;
        let emb_data = self.emb_slice();
        quant::dequant_row(self.emb_type, &emb_data[start..start + bytes], row);
        rmsnorm_row(row, self.eps);
        Ok(())
    }

    fn embed_tokens(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let vocab = self.logits.len();
        for &id in ids {
            ensure!((id as usize) < vocab, "invalid Glimmer token");
        }
        let mut inputs = vec![0f32; ids.len() * self.hidden];
        let bytes = self.hidden / self.emb_type.block_elems() as usize
            * self.emb_type.block_bytes() as usize;
        let hidden = self.hidden;
        let emb_type = self.emb_type;
        let eps = self.eps;
        let emb_data: &[u8] = self.emb_slice();
        let work_slice = |sub_ids: &[u32], out: &mut [f32]| {
            for (&id, row) in sub_ids.iter().zip(out.chunks_exact_mut(hidden)) {
                let start = id as usize * bytes;
                quant::dequant_row(emb_type, &emb_data[start..start + bytes], row);
                rmsnorm_row(row, eps);
            }
        };
        if ids.len() >= 64 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
                .min(ids.len() / 16);
            let per = ids.len().div_ceil(n_threads);
            std::thread::scope(|s| {
                for (sub_ids, out_chunk) in ids.chunks(per).zip(inputs.chunks_mut(per * hidden)) {
                    s.spawn(move || work_slice(sub_ids, out_chunk));
                }
            });
        } else {
            work_slice(ids, &mut inputs);
        }
        Ok(inputs)
    }

    /// Expand multimodal segments into history ids and embedding rows. Text rows embed via
    /// `embed_row`; image rows are the projector output, RMS-normed like a token row, and enter
    /// the history as an FNV-1a digest of their embeddings (mod vocab), so prefix reuse never
    /// matches a different image at that position.
    fn mm_rows(&self, segs: &[crate::vision::InputSegment<'_>]) -> Result<(Vec<u32>, Vec<f32>)> {
        let (hidden, vocab, ctx, eps) = (self.hidden, self.logits.len(), self.ctx, self.eps);
        let mut embed = |id: u32, row: &mut [f32]| self.embed_row(id, row);
        mm_rows(hidden, vocab, ctx, eps, segs, &mut embed)
    }

    /// Evaluate logits for the final row of a multimodal prompt.
    pub fn eval_logits_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(Vec<f32>, usize)> {
        let (ids, embs) = self.mm_rows(segs)?;
        self.prefill(gpu, &ids, true, Some(&embs))?;
        Ok((self.logits.clone(), 0))
    }

    /// Streaming multimodal generation; DFlash-2 is skipped for image prompts (the drafter embeds
    /// by token id), draft-free `BurstEdit` still runs on the text. Returns the emitted count.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
        max: usize,
        sampling: Option<(&SampleCfg, u64)>,
        prediction: Option<&[u32]>,
        views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        let (ids, embs) = self.mm_rows(segs)?;
        let mut emitted = 0usize;
        {
            let mut count = |t: u32| {
                emitted += 1;
                sink(t)
            };
            self.generate_inner(gpu, &ids, Some(&embs), max, sampling, prediction, views, &mut count)?;
        }
        Ok(emitted)
    }

    fn run_token(&mut self, gpu: &Gpu, token: u32, sampled: bool) -> Result<()> {
        self.drop_batch_decode_ahead(gpu)?;
        // Unpaged Q8 sampled verification uses the exact OP 3 decode reduction even
        // past the long-context threshold. Plain sampled unpaged Q8 steps must match it bit-for-bit.
        let exact_q8 = sampled && self.kv_q8 && !self.kv_paged;
        let split = self.history.len() >= 256 && !exact_q8;
        self.run_projected_inner(gpu, &[token], true, VerifyMode::None, Projection::Decode, split, exact_q8, false, None)
    }
    fn run_greedy_step(&mut self, gpu: &Gpu, token: u32) -> Result<u32> {
        self.drop_batch_decode_ahead(gpu)?;
        let pos = self.history.len();
        ensure!(pos + 1 <= self.ctx, "Glimmer context exceeded");
        let inputs = self.embed_tokens(&[token])?;
        let (short_cmd, long_cmd, winner) = self.decode_greedy.as_ref().unwrap();
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[pos as u32, 1u32, 0, 0]))?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
        let cmd = if pos >= 256 { long_cmd } else { short_cmd };
        if let Err(err) = gpu.submit_recorded(cmd) {
            self.reset();
            return Err(err);
        }
        self.history.push(token);
        self.oldest = self
            .oldest
            .max(self.history.len().saturating_sub((WINDOW + self.chunk) as usize));
        let mut out = [0u32; 1];
        gpu.read_buf(winner, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out[0])
    }
    fn run_inner(&mut self, gpu: &Gpu, ids: &[u32], head: bool, verify: VerifyMode) -> Result<()> {
        self.drop_batch_decode_ahead(gpu)?;
        self.run_projected(gpu, ids, head, verify, Projection::for_rows(ids.len() as u32), false, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn run_projected(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        head: bool,
        verify: VerifyMode,
        projection: Projection,
        split: bool,
        embs: Option<&[f32]>,
    ) -> Result<()> {
        self.run_projected_inner(gpu, ids, head, verify, projection, split, false, false, embs)
    }
    #[cfg(target_os = "macos")]
    fn run_chunk_ane(&self, gpu: &Gpu, skip_draft: bool) -> Result<()> {
        let ane = self.ane_ffn.as_ref().expect("run_chunk_ane called without ane_ffn");
        let n = self.chunk;
        debug_assert_eq!(n, ane.chunk_rows);
        if let Err(err) = ane.reset_status(gpu) {
            ane.retire("ANE status reset failed");
            return Err(err);
        }
        let op24_write_params: Vec<[u32; 8]> = (0..ane.layers)
            .map(|l| {
                let mut par = self.steps[self.pre_steps + l * self.layer_steps + 5].params;
                par[3] |= 1; // write_norm = 1 so ANE rotate reads FP32 norm AND GPU FFN reads q8_codes
                par
            })
            .collect();
        let mut items = Vec::with_capacity(self.steps.len() + ane.layers * 16 + 64);
        let mut jobs: Vec<(usize, usize, u64, u64)> = Vec::with_capacity(ane.layers);
        // Overlap layer 0's ANE weight staging with pre_attn_norm + initial quant_act and layer 0 attention.
        ane.push_stage_weights(0, 0, &mut items);
        for s in &self.steps[..self.pre_steps] {
            items.push(s.item(n));
        }
        let ev = ane.event();
        for l in 0..ane.layers {
            let base = self.pre_steps + l * self.layer_steps;
            for s in &self.steps[base..base + 5] {
                s.push_items(n, None, AttnMode::Causal, false, &mut items);
            }
            // Fused post-attn norm + residual + ffn_norm -> FP32 norm (for ANE) + INT8 q8_codes (for GPU FFN).
            items.push(Item::Dispatch2(
                &self.steps[base + 5].pipe,
                bytemuck::cast_slice(&op24_write_params[l]),
                n,
                1,
                true,
            ));
            ane.push_rotate_pack(0, &mut items);
            let (ready, done) = ane.next_event_pair();
            items.push(Item::SignalEvent(ev, ready));
            jobs.push((l & 1, 0, ready, done));

            let (fused_p, down_p) = ane.layer_gpu_params(l);
            items.push(q4ku::fused_ffn_item(
                &self.steps[base + 6].pipe,
                self.steps[base + 6].fused_ffn_prefill.as_ref().unwrap(),
                fused_p,
                n,
                ane.gpu_channels,
                true,
            ));
            items.push(q4ku::matmul_item_prefill(
                self.steps[base + 7].q4ku.as_ref().unwrap(),
                down_p,
                n,
                ane.hidden,
                true,
            ));
            if l + 1 < ane.layers {
                ane.push_stage_weights(l + 1, (l + 1) & 1, &mut items);
            }

            items.push(Item::WaitEvent(ev, done));
            ane.push_join(0, &mut items);
            self.steps[base + 8].push_items(n, None, AttnMode::Causal, false, &mut items);
        }
        if !skip_draft {
            if let Some(d) = self.draft.as_ref() {
                items.extend(d.encode_iter().map(|s| s.item(n)));
            }
        }
        let ticket = match gpu.run_items_async(&items) {
            Ok(t) => t,
            Err(err) => {
                ane.retire("Metal async submit failed");
                return Err(err);
            }
        };
        let enq_res = ane.enqueue_jobs(&jobs);
        let gpu_res = gpu.wait_cmd(ticket);
        if let Err(err) = enq_res {
            ane.retire("ANE enqueue failed");
            return Err(err);
        }
        if let Err(err) = gpu_res {
            ane.retire("Metal wait_cmd failed during ANE chunk");
            return Err(err);
        }
        let _ane_ms = ane.finish_and_check(gpu)?;
        Ok(())
    }

    /// Two-chunk interleaved ANE FFN prefill (`2 × self.chunk`, e.g. `2 × 1024 = 2048` tokens):
    /// overlaps Chunk A's ANE FFN with Chunk B's GPU Attention + GPU FFN, and Chunk B's ANE FFN
    /// with Layer `l+1` Chunk A's GPU Attention + GPU FFN — keeping every GPU FFN 100% SLC-resident
    /// at `1024` rows while achieving ~100% ANE duty cycle and staging each layer's weights ONCE
    /// per 2048 tokens!
    #[cfg(target_os = "macos")]
    fn run_two_chunks_ane(
        &mut self,
        gpu: &Gpu,
        ids_ab: &[u32],
        embs_ab: Option<&[f32]>,
        capture_draft_a: bool,
        capture_draft_b: bool,
    ) -> Result<()> {
        let n = self.chunk;
        let n_us = n as usize;
        ensure!(ids_ab.len() == 2 * n_us);
        let pos_a = self.history.len();
        let pos_b = pos_a + n_us;
        let (in_a, in_b) = match embs_ab {
            Some(e) => {
                let half = n_us * self.hidden;
                (e[..half].to_vec(), e[half..].to_vec())
            }
            None => (
                self.embed_tokens(&ids_ab[..n_us])?,
                self.embed_tokens(&ids_ab[n_us..])?,
            ),
        };
        let ane = self.ane_ffn.as_ref().expect("run_two_chunks_ane called without ane_ffn");
        let tc = self.two_chunk.as_ref().expect("run_two_chunks_ane called without two_chunk");
        if let Err(err) = ane.reset_status(gpu) {
            ane.retire("ANE status reset failed");
            return Err(err);
        }
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[pos_a as u32, n, 0u32, 0u32]))?;
        gpu.write_buf(&ane.frame_b, bytemuck::cast_slice(&[pos_b as u32, n, 0u32, 0u32]))?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&in_a))?;
        gpu.write_buf(&ane.x_save_b, bytemuck::cast_slice(&in_b))?;

        let op24_write_params: Vec<[u32; 8]> = (0..ane.layers)
            .map(|l| {
                let mut par = self.steps[self.pre_steps + l * self.layer_steps + 5].params;
                par[3] |= 1;
                par
            })
            .collect();
        let op24_notap_params: Vec<[u32; 8]> = (0..ane.layers)
            .map(|l| {
                let mut par = self.steps[self.pre_steps + l * self.layer_steps + 8].params;
                par[1] = 0; // tap_en = 0 (`skip_draft == true` on 2-chunk interior chunks!)
                par
            })
            .collect();
        let mut items = Vec::with_capacity(self.steps.len() * 2 + ane.layers * 20 + 64);
        let mut jobs: Vec<(usize, usize, u64, u64)> = Vec::with_capacity(ane.layers * 2);

        // Zero-copy 2-chunk interleaved prefill: ZERO `Item::Copy` calls across all 52 layers!
        // Stage layer 0 weights once for BOTH Chunk A and Chunk B, and run pre_steps on Chunk A.
        ane.push_stage_weights(0, 0, &mut items);
        for s in &self.steps[..self.pre_steps] {
            items.push(s.item(n));
        }

        let ev_a = ane.event_for(0);
        let ev_b = ane.event_for(1);
        let mut prev_b_done: Option<u64> = None;
        for l in 0..ane.layers {
            let base = self.pre_steps + l * self.layer_steps;
            let tcl = &tc.layers[l];
            let (fused_p, down_p) = ane.layer_gpu_params(l);

            // --- Phase 1: Chunk A (overlaps with layer l-1 Chunk B ANE!) ---
            // `buffers[0]` = frame_a, `buffers[1]` = x_a, `q8_codes` = layer l Chunk A input.
            for s in &self.steps[base..base + 5] {
                s.push_items(n, None, AttnMode::Causal, false, &mut items);
            }
            items.push(Item::Dispatch2(
                &self.steps[base + 5].pipe,
                bytemuck::cast_slice(&op24_write_params[l]),
                n,
                1,
                true,
            ));
            ane.push_rotate_pack(0, &mut items);
            let (ready_a, done_a) = ane.next_event_pair_for(0);
            items.push(Item::SignalEvent(ev_a, ready_a));
            jobs.push((l & 1, 0, ready_a, done_a));
            items.push(q4ku::fused_ffn_item(
                &self.steps[base + 6].pipe,
                self.steps[base + 6].fused_ffn_prefill.as_ref().unwrap(),
                fused_p,
                n,
                ane.gpu_channels,
                true,
            ));
            // Write Chunk A's GPU FFN directly into `y_save_a` (zero copy!).
            items.push(q4ku::matmul_prefill_pipe_item(
                &tcl.ffn_down_a,
                down_p,
                n,
                ane.hidden,
                true,
            ));

            // --- Phase 2: Chunk B (overlaps with layer l Chunk A ANE!) ---
            if let Some(done_prev_b) = prev_b_done {
                let prev_tcl = &tc.layers[l - 1];
                let prev_post_b_p = if capture_draft_b {
                    &self.steps[self.pre_steps + (l - 1) * self.layer_steps + 8].params
                } else {
                    &op24_notap_params[l - 1]
                };
                items.push(Item::WaitEvent(ev_b, done_prev_b));
                ane.push_join_saved(1, &mut items);
                items.push(Item::Dispatch2(
                    &prev_tcl.post_ffn_b,
                    bytemuck::cast_slice(prev_post_b_p),
                    n,
                    1,
                    true,
                ));
            } else {
                // Layer 0 Chunk B: blk.0.attn_norm (`x_save_b -> norm`) + quant_act (`norm -> q8_codes`).
                items.push(Item::Dispatch2(
                    &tc.pre_norm_b,
                    bytemuck::cast_slice(&self.steps[0].params),
                    n,
                    1,
                    true,
                ));
                for s in &self.steps[1..self.pre_steps] {
                    items.push(s.item(n));
                }
            }
            // Chunk B attention: qkvg (`q8_codes`), rope_kv_b (`frame_b`), attn_b (`frame_b`), quant_act + wo (`proj`).
            self.steps[base].push_items(n, None, AttnMode::Causal, false, &mut items);
            {
                let s_rope = &self.steps[base + 1];
                items.push(Item::Dispatch2(
                    &tcl.rope_kv_b,
                    bytemuck::cast_slice(&s_rope.params),
                    s_rope.params[0] + s_rope.params[1],
                    n,
                    true,
                ));
            }
            {
                let s_attn = &self.steps[base + 2];
                items.push(Item::Dispatch2(
                    &tcl.attn_b,
                    bytemuck::cast_slice(&s_attn.params),
                    n.div_ceil(2),
                    s_attn.params[1],
                    true,
                ));
            }
            self.steps[base + 3].push_items(n, None, AttnMode::Causal, false, &mut items);
            self.steps[base + 4].push_items(n, None, AttnMode::Causal, false, &mut items);
            // Post-attn OP 24 directly on `x_save_b` (zero copy!).
            items.push(Item::Dispatch2(
                &tcl.post_attn_b,
                bytemuck::cast_slice(&op24_write_params[l]),
                n,
                1,
                true,
            ));
            ane.push_rotate_pack(1, &mut items);
            let (ready_b, done_b) = ane.next_event_pair_for(1);
            items.push(Item::SignalEvent(ev_b, ready_b));
            jobs.push((l & 1, 1, ready_b, done_b));
            items.push(q4ku::fused_ffn_item(
                &self.steps[base + 6].pipe,
                self.steps[base + 6].fused_ffn_prefill.as_ref().unwrap(),
                fused_p,
                n,
                ane.gpu_channels,
                true,
            ));
            // Write Chunk B's GPU FFN directly into `y_save_b` (zero copy!).
            items.push(q4ku::matmul_prefill_pipe_item(
                &tcl.ffn_down_b,
                down_p,
                n,
                ane.hidden,
                true,
            ));
            prev_b_done = Some(done_b);

            // Stage layer l+1 weights into (l+1)&1 (layer l-1 Chunk B already joined above!).
            if l + 1 < ane.layers {
                ane.push_stage_weights(l + 1, (l + 1) & 1, &mut items);
            }
            // Join Chunk A directly in `y_save_a` & run post-FFN OP 24 directly on `buffers[1]` (zero copy!).
            let post_a_p = if capture_draft_a {
                &self.steps[base + 8].params
            } else {
                &op24_notap_params[l]
            };
            items.push(Item::WaitEvent(ev_a, done_a));
            ane.push_join_saved(0, &mut items);
            items.push(Item::Dispatch2(
                &tcl.post_ffn_a,
                bytemuck::cast_slice(post_a_p),
                n,
                1,
                true,
            ));
        }
        // Final layer 51 Chunk B join directly in `y_save_b` + post-FFN directly on `x_save_b`!
        if let Some(done_last_b) = prev_b_done {
            let last_idx = ane.layers - 1;
            items.push(Item::WaitEvent(ev_b, done_last_b));
            ane.push_join_saved(1, &mut items);
            items.push(Item::Dispatch2(
                &tc.layers[last_idx].post_ffn_b,
                bytemuck::cast_slice(&op24_notap_params[last_idx]),
                n,
                1,
                true,
            ));
        }

        let ticket = match gpu.run_items_async(&items) {
            Ok(t) => t,
            Err(err) => {
                ane.retire("Metal async submit failed (2-chunk)");
                return Err(err);
            }
        };
        let enq_res = ane.enqueue_jobs(&jobs);
        let gpu_res = gpu.wait_cmd(ticket);
        if let Err(err) = enq_res {
            ane.retire("ANE enqueue failed (2-chunk)");
            return Err(err);
        }
        if let Err(err) = gpu_res {
            ane.retire("Metal wait_cmd failed during 2-chunk ANE");
            return Err(err);
        }
        let _ane_ms = ane.finish_and_check(gpu)?;
        // Run DFlash context encoder for Chunk A and/or Chunk B when inside the prompt's SWA ring.
        if let Some(ref d) = self.draft {
            if capture_draft_a {
                let enc_items: Vec<_> = d.encode_iter().map(|s| s.item(n)).collect();
                gpu.run_items(&enc_items, 1)?;
            }
            if capture_draft_b {
                let tc_ref = self.two_chunk.as_ref().unwrap();
                if let (Some(ti), Some(tb)) = (tc_ref.taps_idx, &tc_ref.taps_b) {
                    gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[pos_b as u32, n, 0u32, 0u32]))?;
                    let mut enc_items = Vec::with_capacity(16);
                    enc_items.push(Item::Copy(tb, 0, &self.buffers[ti], 0, tb.size));
                    enc_items.extend(d.encode_iter().map(|s| s.item(n)));
                    gpu.run_items(&enc_items, 1)?;
                }
            }
        }
        self.history.extend_from_slice(ids_ab);
        self.oldest = self
            .oldest
            .max(self.history.len().saturating_sub(self.swa_ring as usize));
        self.live_saved_logits = None;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_projected_inner(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        head: bool,
        verify: VerifyMode,
        projection: Projection,
        split: bool,
        exact_q8_decode: bool,
        skip_draft: bool,
        embs: Option<&[f32]>,
    ) -> Result<()> {
        let pos = self.history.len();
        ensure!(
            !ids.is_empty() && ids.len() <= self.chunk as usize && pos + ids.len() <= self.ctx,
            "Glimmer context exceeded"
        );
        let inputs = match embs {
            Some(rows) => {
                ensure!(
                    rows.len() == ids.len() * self.hidden,
                    "Glimmer multimodal embedding length mismatch: {} vs {}*{}",
                    rows.len(),
                    ids.len(),
                    self.hidden
                );
                rows.to_vec()
            }
            None => self.embed_tokens(ids)?,
        };
        let n = ids.len() as u32;
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[pos as u32, n, 0, 0]))?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
        let resident = self.decode.len() == 1;
        let is_verify = verify != VerifyMode::None;
        let result = if n == 1 && head && !is_verify && projection == Projection::Decode && !exact_q8_decode {
            if self.decode.len() > 1 {
                gpu.submit_streaming(&self.decode)
            } else if split {
                let cmd = self.decode_long.as_ref().unwrap_or(&self.decode[0]);
                gpu.submit_recorded(cmd).map(|_| ())
            } else {
                gpu.submit_recorded(&self.decode[0]).map(|_| ())
            }
        } else if resident && is_verify && (n == 8 || n == 16) && self.verify_cmds.is_some() {
            let cmds = self.verify_cmds.as_ref().unwrap();
            let idx = usize::from(n == 16) + 2 * usize::from(verify != VerifyMode::Greedy);
            gpu.submit_recorded(&cmds[idx]).map(|_| ())
        } else if resident && !head && !is_verify && n == self.chunk && self.prefill_chunk.is_some() {
            #[cfg(target_os = "macos")]
            let ane_res = if self
                .ane_ffn
                .as_ref()
                .is_some_and(|a| a.is_active() && a.ane_units <= 15)
            {
                match self.run_chunk_ane(gpu, skip_draft) {
                    Ok(()) => Some(Ok(())),
                    Err(err) => {
                        if let Some(a) = self.ane_ffn.as_ref() {
                            a.retire("run_chunk_ane failed");
                        }
                        eprintln!("Glimmer: ANE FFN split retired ({err}); falling back to GPU-only");
                        // Re-seed frame & inputs cleanly and replay on GPU-only path.
                        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[pos as u32, n, 0, 0]))?;
                        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
                        None
                    }
                }
            } else {
                None
            };
            #[cfg(not(target_os = "macos"))]
            let ane_res: Option<Result<()>> = None;
            if let Some(r) = ane_res {
                r
            } else {
                let cmd = if skip_draft {
                    self.prefill_chunk_nodraft.as_ref().or(self.prefill_chunk.as_ref()).unwrap()
                } else {
                    self.prefill_chunk.as_ref().unwrap()
                };
                gpu.submit_recorded(cmd).map(|_| ())
            }
        } else {
            let end = self.steps.len() - if !head || verify.uses_verify_head(self.head_is_q4ku) { self.head_steps } else { 0 };
            self.steps[..end]
                .chunks(self.submission_steps)
                .try_for_each(|batch| {
                    let mut items = Vec::with_capacity(batch.len() + 64);
                    for s in batch {
                        if exact_q8_decode {
                            items.push(s.item_with_projection(n, Projection::Decode));
                        } else {
                            verify.push_target_items(s, n, projection, AttnMode::Causal, &mut items);
                        }
                    }
                    if !skip_draft {
                        if let Some(d) = self.draft.as_ref().filter(|_| resident) {
                            items.extend(d.tail(verify).map(|s| s.item(n)));
                        }
                    }
                    gpu.run_items(&items, 1).map(|_| ())
                })
        };
        let result = result.and_then(|_| {
            if !skip_draft {
                if let Some(d) = self.draft.as_ref().filter(|_| !resident) {
                    d.inject_streaming(gpu, n, verify)?;
                }
            }
            Ok(())
        });
        if let Err(err) = result {
            self.reset();
            return Err(err);
        }
        self.history.extend_from_slice(ids);
        self.oldest = self
            .oldest
            .max(self.history.len().saturating_sub((WINDOW + self.chunk) as usize));
        if head && !is_verify {
            gpu.read_buf(&self.buffers[2], bytemuck::cast_slice_mut(&mut self.logits))?;
        }
        Ok(())
    }

    fn run_tree_verify(
        &mut self,
        gpu: &Gpu,
        tree: &DraftTree,
        verify: VerifyMode,
    ) -> Result<()> {
        self.drop_batch_decode_ahead(gpu)?;
        let pos = self.history.len();
        let n = tree.tokens.len();
        ensure!(
            n > 0 && n <= MAX_TREE_NODES && n <= self.chunk as usize && pos + n <= self.ctx,
            "Glimmer tree context exceeded"
        );
        let inputs = self.embed_tokens(&tree.tokens)?;
        let mut frame = vec![0u32; FRAME_WORDS as usize];
        frame[0] = pos as u32;
        frame[1] = n as u32;
        frame[2] = 2u32; // logical-depth tree verification mode
        for i in 0..n {
            frame[8 + i] = pos as u32 + tree.depths[i];
            frame[264 + i] = tree.anc_masks[i];
        }
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&frame))?;
        let resident = self.decode.len() == 1;
        let result = if resident && (n == 8 || n == 16) && self.verify_cmds.is_some() {
            let cmds = self.verify_cmds.as_ref().unwrap();
            let idx = usize::from(n == 16) + 2 * usize::from(verify != VerifyMode::Greedy);
            gpu.submit_recorded(&cmds[idx]).map(|_| ())
        } else if resident && n == 32 && self.verify_cmds_32.is_some() {
            let cmds = self.verify_cmds_32.as_ref().unwrap();
            let idx = usize::from(verify != VerifyMode::Greedy);
            gpu.submit_recorded(&cmds[idx]).map(|_| ())
        } else {
            let end = self.steps.len() - if verify.uses_verify_head(self.head_is_q4ku) { self.head_steps } else { 0 };
            let projection = Projection::for_rows(n as u32);
            self.steps[..end]
                .chunks(self.submission_steps)
                .try_for_each(|batch| {
                    let mut items = Vec::with_capacity(batch.len() + 64);
                    for s in batch {
                        verify.push_target_items(s, n as u32, projection, AttnMode::Tree, &mut items);
                    }
                    if let Some(d) = self.draft.as_ref().filter(|_| resident) {
                        items.extend(d.tail(verify).map(|s| s.item(n as u32)));
                    }
                    gpu.run_items(&items, 1).map(|_| ())
                })
        };
        let result = result.and_then(|_| {
            if let Some(d) = self.draft.as_ref().filter(|_| !resident) {
                d.inject_streaming(gpu, n as u32, verify)?;
            }
            Ok(())
        });
        // Invariant 1: always clear tree mode flags immediately after verification (including on error).
        let clear_res = gpu.write_buf(
            &self.buffers[0],
            bytemuck::cast_slice(&[pos as u32, 0u32, 0u32, 0u32]),
        );
        if let Err(err) = result.and(clear_res) {
            self.reset();
            return Err(err);
        }
        self.live_saved_logits = None;
        self.oldest = self
            .oldest
            .max((pos + n).saturating_sub(self.swa_ring as usize));
        Ok(())
    }

    pub(super) fn write_compact_frame(
        &self,
        gpu: &Gpu,
        start: usize,
        path: &[usize],
        emitted: usize,
    ) -> Result<bool> {
        let len = emitted.min(path.len());
        if (1..len).all(|r| path[r] == r) {
            return Ok(false);
        }
        ensure!(len <= MAX_TREE_NODES, "compact_tree_kv len {len} exceeds {MAX_TREE_NODES}");
        let cfb = self
            .compact_frame_buf
            .as_ref()
            .context("compact_tree_kv requires compact_frame_buf")?;
        let mut frame = [0u32; 8 + MAX_TREE_NODES];
        frame[0] = start as u32;
        frame[1] = len as u32;
        frame[2] = 0;
        frame[3] = 0;
        for (r, &p) in path[..len].iter().enumerate() {
            frame[8 + r] = p as u32;
        }
        gpu.write_buf(cfb, bytemuck::cast_slice(&frame[..8 + len]))?;
        Ok(true)
    }

    fn compact_tree_kv(
        &mut self,
        gpu: &Gpu,
        start: usize,
        path: &[usize],
        emitted: usize,
    ) -> Result<()> {
        self.drop_batch_decode_ahead(gpu)?;
        if !self.write_compact_frame(gpu, start, path, emitted)? {
            return Ok(());
        }
        if let Some(ref cmd) = self.compact_kv_cmd {
            gpu.submit_recorded(cmd)?;
            return Ok(());
        }
        ensure!(!self.compact_kv_pipes.is_empty(), "compact_tree_kv requires OP 19 pipes");
        let items: Vec<_> = self
            .compact_kv_pipes
            .iter()
            .map(|(pipe, params, gx, _)| {
                Item::Dispatch2(pipe, bytemuck::cast_slice(params), *gx, 1, false)
            })
            .collect();
        gpu.run_items(&items, 1)?;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.batch_ahead_invalidated = true;
        if let Some(ref mut pending) = self.pending_batch_ahead {
            pending.deferred_observed.clear();
        }
        self.history.clear();
        self.oldest = 0;
        self.live_saved_logits = None;
        self.active_bank = None;
        self.slot_banks = [None; batch::MAX_METAL_SLOTS];
        for l in &mut self.slot_lookups {
            l.clear();
        }
        self.bank_cache.clear();
        self.cached_plain = None;
        if let Some(ref mut d) = self.draft {
            d.mark_reset_shortlist();
        }
    }

    fn reset_live_only(&mut self) {
        self.history.clear();
        self.oldest = 0;
        self.live_saved_logits = None;
    }

    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        let mut best = reusable(&self.history, ids, self.oldest, true);
        if let Some((ref saved_ids, saved_oldest, _)) = self.live_saved_logits {
            if saved_ids == ids
                && self.history.len() >= ids.len()
                && self.history[..ids.len()] == *ids
                && ids.len().saturating_sub(WINDOW as usize - 1) >= self.oldest.max(saved_oldest)
            {
                best = ids.len();
            }
        }
        let swa_cap_max = self.swa_ring as usize;
        for b in &self.bank_cache.banks {
            if b.tokens.is_empty() || b.target_bufs.len() != self.target_kv_specs.len() {
                continue;
            }
            if let Some((plen, p_oldest, _)) = b.prompt_logits.as_ref() {
                let tip_ok = (*plen <= swa_cap_max || b.tokens.len() == *plen)
                    && ids.len().saturating_sub(WINDOW as usize - 1)
                        >= (*p_oldest).max(b.oldest).max(b.tokens.len().saturating_sub(swa_cap_max));
                let anchor_ok = b.prompt_anchor.as_ref().is_some_and(|a| {
                    a.pos == *plen
                        && ids.len().saturating_sub(WINDOW as usize - 1)
                            >= (*p_oldest).max(a.oldest).max(a.pos.saturating_sub(swa_cap_max))
                });
                if *plen == ids.len() && b.tokens.len() >= *plen && b.tokens[..*plen] == *ids && (tip_ok || anchor_ok) {
                    best = best.max(*plen);
                }
            }
            best = best.max(snapshot_reusable(&b.tokens, b.tokens.len(), b.oldest, swa_cap_max, ids, true));
            if let Some(a) = &b.prompt_anchor {
                best = best.max(snapshot_reusable(&b.tokens, a.pos, a.oldest, swa_cap_max, ids, true));
            }
        }
        best
    }

    /// Delta-sync a slot's KV region (`slot = 0..n_slots`) into `bank_cache` (GPU-to-GPU
    /// `Item::Copy`, residency-checked, preserving 32-row page alignment when `kv_paged`).
    ///
    /// - Reuses `affinity` in place when valid so multi-turn conversations do not evict sibling
    ///   banks.
    /// - When evicting, skips banks pinned in `self.slot_banks` by other active slots (and
    ///   `self.active_bank` for non-zero slots).
    /// - Captures `prompt_anchor` when `save_prompt_anchor && tokens.len() > swa_ring`.
    pub(super) fn sync_kv_region_to_bank(
        &mut self,
        gpu: &Gpu,
        slot: usize,
        tokens: &[u32],
        oldest: usize,
        affinity: Option<usize>,
        save_prompt_anchor: bool,
        save_prompt_logits: bool,
    ) -> Result<Option<usize>> {
        if self.bank_cache.max_banks == 0 || tokens.is_empty() || self.decode.len() > 1 {
            return Ok(None);
        }
        let len = tokens.len();
        let slot_cap = self.slot_glob_ring(slot) as usize;
        if len > slot_cap || len > self.ctx {
            return Ok(None);
        }
        self.bank_cache.tick += 1;
        let tick = self.bank_cache.tick;

        let bi = match affinity {
            Some(idx) if idx < self.bank_cache.banks.len() => idx,
            _ => {
                if self.bank_cache.banks.len() < self.bank_cache.max_banks {
                    self.bank_cache.banks.push(GlimmerKvBank {
                        tokens: Vec::new(),
                        oldest: 0,
                        cap_global_rows: 0,
                        cap_swa_rows: 0,
                        target_bufs: Vec::new(),
                        draft_bufs: Vec::new(),
                        prompt_anchor: None,
                        prompt_logits: None,
                        lookup_idx: None,
                        last_used_tick: tick,
                    });
                    self.bank_cache.banks.len() - 1
                } else {
                    let is_pinned = |idx: usize| -> bool {
                        self.slot_banks
                            .iter()
                            .enumerate()
                            .any(|(s, &b)| s != slot && b == Some(idx))
                            || (slot != 0 && self.active_bank == Some(idx))
                    };
                    let victim = self
                        .bank_cache
                        .banks
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| !is_pinned(i))
                        .min_by_key(|(_, b)| b.last_used_tick)
                        .or_else(|| {
                            self.bank_cache
                                .banks
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, b)| b.last_used_tick)
                        })
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    for sb in &mut self.slot_banks {
                        if *sb == Some(victim) {
                            *sb = None;
                        }
                    }
                    if self.active_bank == Some(victim) {
                        self.active_bank = None;
                    }
                    let b = &mut self.bank_cache.banks[victim];
                    b.tokens.clear();
                    b.oldest = 0;
                    b.prompt_anchor = None;
                    b.prompt_logits = None;
                    b.lookup_idx = None;
                    b.last_used_tick = tick;
                    victim
                }
            }
        };

        let swa_cap_max = self.swa_ring as usize;
        let prev_len = self.bank_cache.banks[bi].tokens.len();
        let prev_oldest = self.bank_cache.banks[bi].oldest;
        let swa_was_wrapped = prev_len > swa_cap_max || prev_oldest > 0;
        let common = common_prefix_len_gl(&self.bank_cache.banks[bi].tokens, tokens);
        if common < self.bank_cache.banks[bi].tokens.len() {
            let b = &mut self.bank_cache.banks[bi];
            b.tokens.truncate(common);
            if b.lookup_idx.as_ref().is_some_and(|l| l.len() > common) {
                b.lookup_idx = None;
            }
            if b.prompt_anchor.as_ref().is_some_and(|a| a.pos > common) {
                b.prompt_anchor = None;
            }
            if b.prompt_logits.as_ref().is_some_and(|(pl, _, _)| *pl > common) {
                b.prompt_logits = None;
            }
        }

        let full_swa_snap = len > swa_cap_max || oldest > 0;
        let need_glob = len
            .max(GLIMMER_BANK_STRIDE)
            .div_ceil(GLIMMER_BANK_STRIDE)
            .saturating_mul(GLIMMER_BANK_STRIDE)
            .min(self.ctx);
        let need_swa = if full_swa_snap {
            swa_cap_max
        } else {
            need_glob.min(swa_cap_max)
        };
        let draft_specs = self.draft.as_ref().map(|d| d.kv_specs()).unwrap_or(&[]);

        if need_glob > self.bank_cache.banks[bi].cap_global_rows
            || need_swa > self.bank_cache.banks[bi].cap_swa_rows
            || self.bank_cache.banks[bi].target_bufs.len() != self.target_kv_specs.len()
            || self.bank_cache.banks[bi].draft_bufs.len() != draft_specs.len()
        {
            let mut new_tgt = Vec::with_capacity(self.target_kv_specs.len());
            for &(_, is_local, row_b) in &self.target_kv_specs {
                let rows = if is_local { need_swa } else { need_glob };
                new_tgt.push(gpu.alloc((rows * row_b).max(16) as u64)?);
            }
            let mut new_dft = Vec::with_capacity(draft_specs.len());
            for &(_, row_b) in draft_specs {
                new_dft.push(gpu.alloc((need_swa * row_b).max(16) as u64)?);
            }
            if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
                drop(new_tgt);
                drop(new_dft);
                let _ = gpu.nonresident_import_bytes();
                return Ok(None);
            }
            // Preserve previously synced `[0..common)` global rows when growing an existing bank!
            if common > 0 && self.bank_cache.banks[bi].target_bufs.len() == new_tgt.len() {
                let mut grow_items = Vec::with_capacity(new_tgt.len() + new_dft.len());
                for ((&(_, is_local, row_b), old_b), new_b) in self
                    .target_kv_specs
                    .iter()
                    .zip(&self.bank_cache.banks[bi].target_bufs)
                    .zip(&new_tgt)
                {
                    if !is_local {
                        let rows = if self.kv_paged {
                            common.next_multiple_of(32).min(self.bank_cache.banks[bi].cap_global_rows)
                        } else {
                            common
                        };
                        grow_items.push(Item::Copy(old_b, 0, new_b, 0, (rows * row_b) as u64));
                    } else if !full_swa_snap
                        && !swa_was_wrapped
                        && common <= self.bank_cache.banks[bi].cap_swa_rows
                    {
                        let rows = if self.kv_paged {
                            common.next_multiple_of(32).min(self.bank_cache.banks[bi].cap_swa_rows)
                        } else {
                            common
                        };
                        grow_items.push(Item::Copy(old_b, 0, new_b, 0, (rows * row_b) as u64));
                    }
                }
                if !full_swa_snap
                    && !swa_was_wrapped
                    && common <= self.bank_cache.banks[bi].cap_swa_rows
                    && self.bank_cache.banks[bi].draft_bufs.len() == new_dft.len()
                {
                    for ((&(_, row_b), old_b), new_b) in draft_specs
                        .iter()
                        .zip(&self.bank_cache.banks[bi].draft_bufs)
                        .zip(&new_dft)
                    {
                        grow_items.push(Item::Copy(old_b, 0, new_b, 0, (common * row_b) as u64));
                    }
                }
                if !grow_items.is_empty() {
                    gpu.run_items(&grow_items, 1)?;
                }
            }
            let b = &mut self.bank_cache.banks[bi];
            b.target_bufs = new_tgt;
            b.draft_bufs = new_dft;
            b.cap_global_rows = need_glob;
            b.cap_swa_rows = need_swa;
        }

        let swa_base = self.slot_swa_base(slot) as usize;
        let glob_base = self.slot_glob_base(slot) as usize;
        let delta = len.saturating_sub(common);
        let need_swa_linear_reset = swa_was_wrapped && !full_swa_snap;
        let need_swa_copy = (full_swa_snap
            && (delta > 0 || prev_oldest != oldest || prev_len != len))
            || need_swa_linear_reset;
        if delta > 0 || need_swa_copy {
            let b = &self.bank_cache.banks[bi];
            let mut items = Vec::with_capacity(self.target_kv_specs.len() + draft_specs.len());
            for (&(buf_idx, is_local, row_b), dst) in self.target_kv_specs.iter().zip(&b.target_bufs) {
                if !is_local {
                    if delta > 0 {
                        let (start_r, end_r) = if self.kv_paged {
                            (common & !31, len.next_multiple_of(32).min(b.cap_global_rows))
                        } else {
                            (common, len)
                        };
                        let src_off = ((glob_base + start_r) * row_b) as u64;
                        let dst_off = (start_r * row_b) as u64;
                        items.push(Item::Copy(
                            &self.buffers[buf_idx],
                            src_off,
                            dst,
                            dst_off,
                            ((end_r - start_r) * row_b) as u64,
                        ));
                    }
                } else if full_swa_snap {
                    items.push(Item::Copy(
                        &self.buffers[buf_idx],
                        (swa_base * row_b) as u64,
                        dst,
                        0,
                        (swa_cap_max * row_b) as u64,
                    ));
                } else if need_swa_linear_reset {
                    let rows = if self.kv_paged {
                        len.next_multiple_of(32).min(b.cap_swa_rows)
                    } else {
                        len
                    };
                    items.push(Item::Copy(
                        &self.buffers[buf_idx],
                        (swa_base * row_b) as u64,
                        dst,
                        0,
                        (rows * row_b) as u64,
                    ));
                } else if delta > 0 {
                    let (start_r, end_r) = if self.kv_paged {
                        (common & !31, len.next_multiple_of(32).min(b.cap_swa_rows))
                    } else {
                        (common, len)
                    };
                    let src_off = ((swa_base + start_r) * row_b) as u64;
                    let dst_off = (start_r * row_b) as u64;
                    items.push(Item::Copy(
                        &self.buffers[buf_idx],
                        src_off,
                        dst,
                        dst_off,
                        ((end_r - start_r) * row_b) as u64,
                    ));
                }
            }
            for (&(buf_idx, row_b), dst) in draft_specs.iter().zip(&b.draft_bufs) {
                if full_swa_snap {
                    items.push(Item::Copy(
                        &self.buffers[buf_idx],
                        (swa_base * row_b) as u64,
                        dst,
                        0,
                        (swa_cap_max * row_b) as u64,
                    ));
                } else if need_swa_linear_reset {
                    items.push(Item::Copy(
                        &self.buffers[buf_idx],
                        (swa_base * row_b) as u64,
                        dst,
                        0,
                        (len * row_b) as u64,
                    ));
                } else if delta > 0 {
                    let src_off = ((swa_base + common) * row_b) as u64;
                    let dst_off = (common * row_b) as u64;
                    items.push(Item::Copy(
                        &self.buffers[buf_idx],
                        src_off,
                        dst,
                        dst_off,
                        (delta * row_b) as u64,
                    ));
                }
            }
            if !items.is_empty() {
                gpu.run_items(&items, 1)?;
            }
        }

        let b = &mut self.bank_cache.banks[bi];
        b.last_used_tick = tick;
        b.oldest = oldest;
        if len > b.tokens.len() {
            b.tokens.extend_from_slice(&tokens[common..]);
        }
        let pin_to_anchor = !save_prompt_anchor && b.prompt_anchor.is_some();
        batch::sync_bank_lookup_with_tokens(
            &mut b.lookup_idx,
            &b.tokens,
            self.slot_lookups.get(slot),
            batch::batch_lookup_enabled(),
            pin_to_anchor,
        );
        if save_prompt_logits {
            b.prompt_logits = Some((len, oldest, self.logits.clone()));
        }
        if save_prompt_anchor && len > swa_cap_max {
            // Preserve a lightweight SWA+draft anchor at prompt_end for long prompts (> swa_ring)
            // so post-generation KV advances never evict follow-up or branching document hits.
            let n_local = self.target_kv_specs.iter().filter(|&&(_, loc, _)| loc).count();
            let need_alloc = b.prompt_anchor.as_ref().is_none_or(|a| {
                a.swa_bufs.len() != n_local || a.draft_bufs.len() != draft_specs.len()
            });
            let mut anchor_ready = !need_alloc;
            if need_alloc {
                let mut swa_bufs = Vec::with_capacity(n_local);
                let mut draft_bufs = Vec::with_capacity(draft_specs.len());
                let mut ok = true;
                for &(_, is_local, row_b) in &self.target_kv_specs {
                    if is_local {
                        match gpu.alloc((swa_cap_max * row_b).max(16) as u64) {
                            Ok(buf) => swa_bufs.push(buf),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok {
                    for &(_, row_b) in draft_specs {
                        match gpu.alloc((swa_cap_max * row_b).max(16) as u64) {
                            Ok(buf) => draft_bufs.push(buf),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if ok && !(gpu.has_metal4() && gpu.nonresident_import_bytes() > 0) {
                    b.prompt_anchor = Some(SwaAnchor {
                        pos: len,
                        oldest: oldest.max(len.saturating_sub(swa_cap_max)),
                        swa_bufs,
                        draft_bufs,
                    });
                    anchor_ready = true;
                } else {
                    drop(swa_bufs);
                    drop(draft_bufs);
                    let _ = gpu.nonresident_import_bytes();
                    b.prompt_anchor = None;
                }
            }
            if anchor_ready {
                let a = b.prompt_anchor.as_mut().unwrap();
                a.pos = len;
                a.oldest = oldest.max(len.saturating_sub(swa_cap_max));
                let mut items = Vec::with_capacity(n_local + draft_specs.len());
                let mut li = 0usize;
                for &(buf_idx, is_local, row_b) in &self.target_kv_specs {
                    if is_local {
                        items.push(Item::Copy(
                            &self.buffers[buf_idx],
                            (swa_base * row_b) as u64,
                            &a.swa_bufs[li],
                            0,
                            (swa_cap_max * row_b) as u64,
                        ));
                        li += 1;
                    }
                }
                for (&(buf_idx, row_b), dst) in draft_specs.iter().zip(&a.draft_bufs) {
                    items.push(Item::Copy(
                        &self.buffers[buf_idx],
                        (swa_base * row_b) as u64,
                        dst,
                        0,
                        (swa_cap_max * row_b) as u64,
                    ));
                }
                if !items.is_empty() {
                    gpu.run_items(&items, 1)?;
                }
            }
        }
        Ok(Some(bi))
    }

    /// Delta-sync `self.history` KV into the active `GlimmerKvBank` (GPU-to-GPU `Item::Copy`, residency-checked).
    fn sync_kv_bank(&mut self, gpu: &Gpu, save_prompt_logits: bool) -> Result<()> {
        let hist = std::mem::take(&mut self.history);
        let oldest = self.oldest;
        let affinity = self.active_bank;
        let res = self.sync_kv_region_to_bank(
            gpu,
            0,
            &hist,
            oldest,
            affinity,
            save_prompt_logits,
            save_prompt_logits,
        );
        self.history = hist;
        if let Some(bi) = res? {
            self.active_bank = Some(bi);
        }
        Ok(())
    }

    /// Restore the longest valid prefix (or exact `head` match with `saved_logits`!) across live buffers + all KV banks.
    fn restore_best_bank(&mut self, gpu: &Gpu, ids: &[u32], head: bool) -> Result<(usize, bool)> {
        // 0. Exact live prompt hit (`0` GPU dispatches, `0` copies!)
        if head {
            if let Some((ref saved_ids, saved_oldest, ref saved_l)) = self.live_saved_logits {
                if saved_ids == ids
                    && self.history.len() >= ids.len()
                    && self.history[..ids.len()] == *ids
                    && ids.len().saturating_sub(WINDOW as usize - 1) >= self.oldest.max(saved_oldest)
                {
                    self.history.truncate(ids.len());
                    self.logits.copy_from_slice(saved_l);
                    return Ok((ids.len(), true));
                }
            }
        }

        let live_hit = reusable(&self.history, ids, self.oldest, head);

        // 1. Search `bank_cache` (both tip and `prompt_anchor`) for a longer match (or exact `prompt_logits` hit).
        let swa_cap_max = self.swa_ring as usize;
        // (bi, hit_len, has_exact_logits, use_anchor, tick)
        let mut best_bank: Option<(usize, usize, bool, bool, u64)> = None;
        let mut consider = |bi: usize, h: usize, exact: bool, use_anchor: bool, tick: u64| {
            if h == 0 {
                return;
            }
            let better = best_bank.map_or(true, |(_, bl, bex, _, bt)| {
                h > bl || (h == bl && ((exact && !bex) || (exact == bex && tick > bt)))
            });
            if better {
                best_bank = Some((bi, h, exact, use_anchor, tick));
            }
        };
        for (bi, b) in self.bank_cache.banks.iter().enumerate() {
            if b.tokens.is_empty() || b.target_bufs.len() != self.target_kv_specs.len() {
                continue;
            }
            if head {
                if let Some((plen, p_oldest, _)) = b.prompt_logits.as_ref() {
                    if *plen == ids.len() && b.tokens.len() >= *plen && b.tokens[..*plen] == *ids {
                        let tip_ok = (*plen <= swa_cap_max || b.tokens.len() == *plen)
                            && ids.len().saturating_sub(WINDOW as usize - 1)
                                >= (*p_oldest).max(b.oldest).max(b.tokens.len().saturating_sub(swa_cap_max));
                        if tip_ok {
                            consider(bi, *plen, true, false, b.last_used_tick);
                            continue;
                        }
                        let anchor_ok = b.prompt_anchor.as_ref().is_some_and(|a| {
                            a.pos == *plen
                                && ids.len().saturating_sub(WINDOW as usize - 1)
                                    >= (*p_oldest).max(a.oldest).max(a.pos.saturating_sub(swa_cap_max))
                        });
                        if anchor_ok {
                            consider(bi, *plen, true, true, b.last_used_tick);
                            continue;
                        }
                    }
                }
            }
            let h_tip = snapshot_reusable(&b.tokens, b.tokens.len(), b.oldest, swa_cap_max, ids, head);
            consider(bi, h_tip, false, false, b.last_used_tick);
            if let Some(a) = &b.prompt_anchor {
                let h_anc = snapshot_reusable(&b.tokens, a.pos, a.oldest, swa_cap_max, ids, head);
                consider(bi, h_anc, false, true, b.last_used_tick);
            }
        }

        if let Some((bi, b_hit, exact_logits, use_anchor, _)) = best_bank {
            if b_hit > live_hit || exact_logits {
                // Live Global KV [0..self.history.len()) is strictly append-only: reuse in place whenever prefix matches!
                let live_global_ok = self.history.len() >= b_hit && self.history[..b_hit] == ids[..b_hit];
                let live_swa_ok = !use_anchor
                    && self.active_bank == Some(bi)
                    && live_global_ok
                    && b_hit.saturating_sub(WINDOW as usize - 1) >= self.oldest;
                let draft_specs = self.draft.as_ref().map(|d| d.kv_specs()).unwrap_or(&[]);
                let saved_l = {
                    let b = &self.bank_cache.banks[bi];
                    let snap_pos = if use_anchor {
                        b.prompt_anchor.as_ref().unwrap().pos
                    } else {
                        b.tokens.len()
                    };
                    let snap_oldest = if use_anchor {
                        b.prompt_anchor.as_ref().unwrap().oldest
                    } else {
                        b.oldest
                    };
                    if !live_swa_ok && b_hit > 0 {
                        let full_swa = snap_pos > swa_cap_max || snap_oldest > 0;
                        let mut items = Vec::with_capacity(self.target_kv_specs.len() + draft_specs.len());
                        let mut li = 0usize;
                        for (&(buf_idx, is_local, row_b), bank_buf) in self.target_kv_specs.iter().zip(&b.target_bufs) {
                            if !is_local {
                                if !live_global_ok {
                                    let rows = if self.kv_paged {
                                        b_hit.next_multiple_of(32).min(b.cap_global_rows)
                                    } else {
                                        b_hit
                                    };
                                    items.push(Item::Copy(bank_buf, 0, &self.buffers[buf_idx], 0, (rows * row_b) as u64));
                                }
                            } else if use_anchor {
                                let src = &b.prompt_anchor.as_ref().unwrap().swa_bufs[li];
                                items.push(Item::Copy(src, 0, &self.buffers[buf_idx], 0, (swa_cap_max * row_b) as u64));
                                li += 1;
                            } else {
                                let rows = if full_swa {
                                    swa_cap_max
                                } else if self.kv_paged {
                                    b_hit.next_multiple_of(32).min(b.cap_swa_rows)
                                } else {
                                    b_hit
                                };
                                items.push(Item::Copy(bank_buf, 0, &self.buffers[buf_idx], 0, (rows * row_b) as u64));
                                li += 1;
                            }
                        }
                        if use_anchor {
                            let a = b.prompt_anchor.as_ref().unwrap();
                            for (&(buf_idx, row_b), src) in draft_specs.iter().zip(&a.draft_bufs) {
                                items.push(Item::Copy(src, 0, &self.buffers[buf_idx], 0, (swa_cap_max * row_b) as u64));
                            }
                        } else {
                            for (&(buf_idx, row_b), src) in draft_specs.iter().zip(&b.draft_bufs) {
                                let rows = if full_swa { swa_cap_max } else { b_hit };
                                items.push(Item::Copy(src, 0, &self.buffers[buf_idx], 0, (rows * row_b) as u64));
                            }
                        }
                        if !items.is_empty() {
                            gpu.run_items(&items, 1)?;
                        }
                    }
                    let oldest_restored = if exact_logits {
                        let (_, po, l) = b.prompt_logits.as_ref().unwrap();
                        Some((*po, l.clone()))
                    } else {
                        None
                    };
                    (snap_oldest.max(snap_pos.saturating_sub(swa_cap_max)), oldest_restored)
                };
                self.bank_cache.tick += 1;
                self.bank_cache.banks[bi].last_used_tick = self.bank_cache.tick;
                // Keep `active_bank = Some(bi)` only when continuing at the tip of `banks[bi]`;
                // restoring from `prompt_anchor` or an interior prefix forks into a new bank so `banks[bi]` stays intact!
                if !use_anchor && b_hit == self.bank_cache.banks[bi].tokens.len() {
                    self.active_bank = Some(bi);
                } else {
                    self.active_bank = None;
                }
                self.history.clear();
                self.history.extend_from_slice(&ids[..b_hit]);
                // Never decrease `self.oldest` when live SWA buffers were kept in place (`live_swa_ok`).
                self.oldest = if live_swa_ok {
                    self.oldest.max(saved_l.0)
                } else {
                    saved_l.0
                };
                if let Some((po, l)) = saved_l.1 {
                    self.oldest = self.oldest.max(po);
                    self.logits.copy_from_slice(&l);
                    self.live_saved_logits = Some((ids.to_vec(), self.oldest, l));
                    return Ok((b_hit, true));
                }
                self.live_saved_logits = None;
                return Ok((b_hit, false));
            }
        }

        if live_hit == 0 {
            self.reset_live_only();
            self.active_bank = None;
        } else {
            if let Some(bi) = self.active_bank {
                if bi < self.bank_cache.banks.len() && live_hit < self.bank_cache.banks[bi].tokens.len() {
                    // Diverging from `banks[bi]` (e.g. shared system prompt): fork into a new bank instead of truncating `banks[bi]`!
                    self.active_bank = None;
                }
            }
            self.history.truncate(live_hit);
            self.live_saved_logits = None;
        }
        Ok((live_hit, false))
    }

    fn prefill(&mut self, gpu: &Gpu, ids: &[u32], head: bool, embs: Option<&[f32]>) -> Result<usize> {
        self.drop_batch_decode_ahead(gpu)?;
        ensure!(
            !ids.is_empty() && ids.len() <= self.ctx,
            "invalid Glimmer prompt length"
        );
        if let Some(rows) = embs {
            ensure!(
                rows.len() == ids.len() * self.hidden,
                "Glimmer multimodal embedding length mismatch: {} vs {}*{}",
                rows.len(),
                ids.len(),
                self.hidden
            );
        }
        let total = ids.len();
        let (hit, exact_ready) = self.restore_best_bank(gpu, ids, head)?;
        if exact_ready {
            return Ok(hit);
        }
        while self.history.len() < total {
            let pos = self.history.len();
            let remaining = &ids[pos..];
            let chunk_us = self.chunk as usize;
            // Two-chunk interleaved ANE FFN (`2 × 1024`) overlaps ANE with BOTH Attention & FFN!
            // Align to `pos % chunk_us == 0` so any partial prefix hit runs cheaply at short context,
            // and capture DFlash taps on Chunk A / Chunk B whenever within `swa_ring` of prompt end.
            #[cfg(target_os = "macos")]
            if self.decode.len() == 1
                && pos % chunk_us == 0
                && remaining.len() > 2 * chunk_us
                && self.two_chunk.is_some()
                && self.ane_ffn.as_ref().is_some_and(|a| a.is_active() && a.chunk_rows == self.chunk)
                && self.prefill_chunk.is_some()
            {
                let rows_ab = embs.map(|e| &e[pos * self.hidden..(pos + 2 * chunk_us) * self.hidden]);
                let capture_a = self.draft.is_some()
                    && remaining.len().saturating_sub(chunk_us) < self.swa_ring as usize;
                let capture_b = self.draft.is_some()
                    && remaining.len().saturating_sub(2 * chunk_us) < self.swa_ring as usize;
                match self.run_two_chunks_ane(
                    gpu,
                    &remaining[..2 * chunk_us],
                    rows_ab,
                    capture_a,
                    capture_b,
                ) {
                    Ok(()) => continue,
                    Err(err) => {
                        eprintln!("Glimmer: 2-chunk ANE FFN retired ({err}); falling back to GPU-only");
                    }
                }
            }
            let (n, projection) = if self.decode.len() == 1 {
                prefill_span(pos, total, chunk_us)
            } else {
                // Streaming needs a single pass to avoid a second page-in.
                let n = remaining.len().min(chunk_us);
                (n, Projection::for_rows(n as u32))
            };
            let rows = embs.map(|e| &e[pos * self.hidden..(pos + n) * self.hidden]);
            // Draft only has 5 SWA layers (window=2048, ring=swa_ring) and zero global state;
            // any chunk >= swa_ring tokens before prompt end is completely overwritten before
            // prefill completes (even for SwaAnchor branching within the last swa_ring tokens).
            let skip_draft = remaining.len().saturating_sub(n) >= self.swa_ring as usize;
            self.run_projected_inner(
                gpu,
                &remaining[..n],
                head && n == remaining.len(),
                VerifyMode::None,
                projection,
                false,
                false,
                skip_draft,
                rows,
            )?;
        }
        if head {
            self.live_saved_logits = Some((ids.to_vec(), self.oldest, self.logits.clone()));
        } else {
            self.live_saved_logits = None;
        }
        let _ = self.sync_kv_bank(gpu, head);
        Ok(hit)
    }
    pub fn prime_prefix(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        self.prefill(gpu, ids, false, None)
    }
    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        let hit = self.prefill(gpu, ids, true, None)?;
        Ok((self.logits.clone(), hit))
    }

    pub fn eval_logits_batch(
        &mut self,
        gpu: &Gpu,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        self.drop_batch_decode_ahead(gpu)?;
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        ensure!(
            !suffixes.iter().any(|s| s.is_empty()),
            "empty suffix in eval_logits_batch"
        );
        let vocab = self.logits.len();
        ensure!(
            prefix.iter().all(|&t| (t as usize) < vocab),
            "invalid Glimmer token"
        );
        for suf in suffixes {
            ensure!(
                prefix.len() + suf.len() <= self.ctx,
                "invalid Glimmer prompt length"
            );
            ensure!(
                suf.iter().all(|&t| (t as usize) < vocab),
                "invalid Glimmer token"
            );
        }
        let seq_eval = |this: &mut Self, items: &[&[u32]]| -> Result<(Vec<Vec<f32>>, usize)> {
            let mut out = Vec::with_capacity(items.len());
            let mut total_hit = 0usize;
            for &suf in items {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (logits, h) = this.eval_logits(gpu, &full)?;
                total_hit += h;
                out.push(logits);
            }
            Ok((out, total_hit))
        };
        if prefix.is_empty() || suffixes.len() == 1 || self.decode.len() > 1 {
            return seq_eval(self, suffixes);
        }
        let global_free = self.ctx.saturating_sub(prefix.len());
        let swa_free = (self.swa_ring as usize).saturating_sub(WINDOW as usize);
        let swa_cap = if self.ctx > WINDOW as usize && prefix.len() + self.chunk as usize > WINDOW as usize {
            swa_free
        } else {
            self.chunk as usize
        };
        let eff_cap = (self.chunk as usize).min(MAX_CHUNK as usize).min(global_free).min(swa_cap);
        if eff_cap == 0 {
            return seq_eval(self, suffixes);
        }
        let (batches, seq_indices) = decision_batches(prefix.len(), suffixes, self.chunk as usize, eff_cap);
        if self.batch_head.is_none() && !batches.is_empty() {
            let buf = gpu.alloc(u64::from(MAX_SEGS) * vocab as u64 * 4)?;
            if gpu.has_metal4() && gpu.nonresident_import_bytes() > 0 {
                drop(buf);
                let _ = gpu.nonresident_import_bytes();
                return seq_eval(self, suffixes);
            }
            if self.head_is_q4ku {
                let codes = self.q8_codes.unwrap();
                let scales = self.q8_scales.unwrap();
                let qp = q4ku::bind_quant_act(
                    gpu,
                    &self.buffers[self.norm_buf],
                    &self.buffers[codes],
                    &self.buffers[scales],
                    &self.buffers[0],
                )?;
                let scale = f32::from_bits(self.head_params[6]);
                let cap = f32::from_bits(self.head_params[7]);
                let mp = q4ku::bind_matmul(
                    gpu,
                    &self.buffers[self.head_buf],
                    &self.buffers[codes],
                    &self.buffers[scales],
                    &buf,
                    &buf,
                    &self.buffers[0],
                    self.hidden as u32,
                    vocab as u32,
                    q4ku::Epilogue::HeadSoftcap { scale, cap },
                )?;
                self.batch_head = Some(BatchHead::Q4ku(qp, mp, buf));
            } else {
                let pipe = pipeline_with_kv(
                    gpu,
                    0,
                    self.head_ty,
                    &[
                        &self.buffers[self.head_buf],
                        &self.buffers[self.norm_buf],
                        &buf,
                        &self.buffers[0],
                    ],
                    false,
                )?;
                self.batch_head = Some(BatchHead::Legacy(pipe, buf));
            }
        }
        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut total_hit = self.prime_prefix(gpu, prefix)?;
        if !batches.is_empty() {
            let trunk_end = self.steps.len() - self.head_steps;
            let mut frame = vec![0u32; FRAME_WORDS as usize];
            let mut packed = Vec::with_capacity(eff_cap);
            let mut max_sub_n = 0usize;
            for (bi, (projection, batch)) in batches.iter().enumerate() {
                packed.clear();
                frame.fill(0);
                let n_segs = batch.len();
                let mut seg_out_idx = 0usize;
                for (si, &qi) in batch.iter().enumerate() {
                    let suf = suffixes[qi];
                    let seg0 = packed.len() as u32;
                    for (local_i, &tok) in suf.iter().enumerate() {
                        let gi = packed.len();
                        frame[8 + gi] = (prefix.len() + local_i) as u32;
                        frame[8 + MAX_CHUNK as usize + gi] = seg0;
                        packed.push(tok);
                    }
                    seg_out_idx = packed.len() - 1;
                    frame[8 + 2 * MAX_CHUNK as usize + si] = seg_out_idx as u32;
                }
                let _ = seg_out_idx;
                let sub_n = packed.len() as u32;
                max_sub_n = max_sub_n.max(sub_n as usize);
                frame[0] = prefix.len() as u32;
                frame[1] = sub_n;
                frame[2] = 1; // segmented batch mode
                frame[3] = n_segs as u32;
                let step_res: Result<Vec<f32>> = (|| {
                    let inputs = self.embed_tokens(&packed)?;
                    gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&frame))?;
                    gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
                    let mut items = Vec::with_capacity(trunk_end + 2);
                    for s in &self.steps[..trunk_end] {
                        s.push_items(sub_n, Some(*projection), AttnMode::Segmented, false, &mut items);
                    }
                    let q_params;
                    let m_params;
                    let batch_buf = match self.batch_head.as_ref().unwrap() {
                        BatchHead::Legacy(batch_pipe, buf) => {
                            items.push(Item::Dispatch2(
                                batch_pipe,
                                bytemuck::cast_slice(&self.head_params),
                                (vocab as u32).div_ceil(8),
                                n_segs as u32,
                                true,
                            ));
                            buf
                        }
                        BatchHead::Q4ku(qp, mp, buf) => {
                            q_params = q4ku::quant_act_seg_params(self.hidden as u32, n_segs as u32, self.chunk);
                            let scale = f32::from_bits(self.head_params[6]);
                            let cap = f32::from_bits(self.head_params[7]);
                            m_params = q4ku::matmul_params(
                                self.hidden as u32,
                                vocab as u32,
                                0,
                                n_segs as u32,
                                self.chunk,
                                q4ku::Epilogue::HeadSoftcap { scale, cap },
                            );
                            items.push(q4ku::quant_act_item(qp, &q_params, self.hidden as u32, n_segs as u32, true));
                            items.push(q4ku::matmul_item(mp, &m_params, n_segs as u32, self.hidden as u32, vocab as u32, true, true));
                            buf
                        }
                    };
                    gpu.run_items(&items, 1)?;
                    let mut flat = vec![0f32; n_segs * vocab];
                    gpu.read_buf(batch_buf, bytemuck::cast_slice_mut(&mut flat))?;
                    Ok(flat)
                })();
                let flat = match step_res {
                    Ok(flat) => flat,
                    Err(err) => {
                        self.reset();
                        let _ = gpu.write_buf(
                            &self.buffers[0],
                            bytemuck::cast_slice(&[0u32, 0, 0, 0]),
                        );
                        return Err(err);
                    }
                };
                for (&qi, chunk_logits) in batch.iter().zip(flat.chunks_exact(vocab)) {
                    results[qi] = Some(chunk_logits.to_vec());
                }
                if bi == 0 {
                    total_hit += n_segs.saturating_sub(1) * prefix.len();
                } else {
                    total_hit += n_segs * prefix.len();
                }
            }
            // Account for SWA slots overwritten by segmented suffix writes during rewind checks.
            self.oldest = self
                .oldest
                .max((prefix.len() + max_sub_n).saturating_sub(self.swa_ring as usize));
            self.live_saved_logits = None;
            // Invariant 1: clear segmented frame flags right after use.
            if let Err(err) = gpu.write_buf(
                &self.buffers[0],
                bytemuck::cast_slice(&[prefix.len() as u32, 0u32, 0, 0]),
            ) {
                self.reset();
                return Err(err);
            }
        }
        for (idx_pos, &qi) in seq_indices.iter().enumerate() {
            let mut full = Vec::with_capacity(prefix.len() + suffixes[qi].len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suffixes[qi]);
            let (logits, h) = self.eval_logits(gpu, &full)?;
            if !batches.is_empty() || idx_pos != 0 {
                total_hit += h;
            }
            results[qi] = Some(logits);
            self.prime_prefix(gpu, prefix)?;
        }
        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_hit))
    }
    pub fn generate(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        max: usize,
        sampling: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.generate_with_views(gpu, ids, max, sampling, None, &[], sink)
    }

    /// Greedy/sampled generation; returns the cached-prefix hit length (`generate_stream_mm`
    /// returns the number of emitted tokens instead).
    pub fn generate_with_views(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        max: usize,
        sampling: Option<(&SampleCfg, u64)>,
        prediction: Option<&[u32]>,
        views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.generate_inner(gpu, ids, None, max, sampling, prediction, views, sink)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_inner(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        embs: Option<&[f32]>,
        max: usize,
        sampling: Option<(&SampleCfg, u64)>,
        prediction: Option<&[u32]>,
        views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        let hit = self.prefill(gpu, ids, true, embs)?;
        let mut rng = Rng::new(sampling.map_or(1, |s| s.1));
        let count = max.min(self.ctx - ids.len() + 1);
        if count == 0 {
            return Ok(hit);
        }
        let has_pp = sampling.is_some_and(|(cfg, _)| cfg.has_presence_penalty());
        if self.draft.is_some() && embs.is_none() && !has_pp {
            self.observe_draft_tokens(gpu, ids)?;
            if let Err(err) = self.speculate(gpu, count, sampling, prediction, views, sink) {
                let _ = gpu.settle_async();
                self.reset();
                return Err(err);
            }
            self.live_saved_logits = None;
            let _ = self.sync_kv_bank(gpu, false);
            return Ok(hit);
        }

        // Draft-free generation with zero-VRAM `ShadowBurstDrafter` (`BurstEdit` / `"prediction"` up to `N = 64`!).
        let sampled_cfg = sampling.and_then(|(cfg, _)| (!cfg.is_greedy_plain()).then_some(cfg));
        let mut presence = sample::PresencePenalty::from_sample(sampling, self.logits.len());
        let mut cur = if let Some((cfg, _)) = sampling {
            if presence.is_active() {
                sample::sample_penalized(&self.logits, cfg, &mut rng, &presence)
            } else if dflash::coupled_gumbel_enabled() {
                sample::sample_gumbel(&self.logits, cfg, &mut rng)
            } else {
                sample::sample(&self.logits, cfg, &mut rng)
            }
        } else {
            sample::argmax(&self.logits)
        };
        presence.record(cur);
        let mut left = count - 1;
        if !sink(cur) || left == 0 {
            return Ok(hit);
        }

        if !has_pp && self.burst_verify.is_some() && self.decode.len() == 1 {
            self.governor.reset_for_request();
            let mut burst = ShadowBurstDrafter::new(&self.history, prediction, views);
            let vocab = self.logits.len();
            let max_ver_rows = ((self.buffers[2].size as usize) / (vocab * 4)).min(self.chunk as usize);
            let mut copy_width = 16usize.min(max_ver_rows);
            let mut raw_logits = Vec::new();
            let scale = f32::from_bits(self.head_params[6]);
            let cap = f32::from_bits(self.head_params[7]);

            while left > 0 {
                let start = self.history.len();
                let max_d = left.min(copy_width.saturating_sub(1));
                let prop = if max_d >= 2 {
                    burst.propose(cur, max_d).filter(|bp| {
                        self.governor.allow_spec(bp)
                            && (bp.from_prediction
                                || bp.locked_cursor
                                || (bp.from_prompt && bp.match_len >= 5 && bp.tokens.len() >= 3)
                                || (bp.match_len >= 10 && bp.consistency >= 0.8))
                    })
                } else {
                    None
                };

                if let Some(bp) = prop {
                    let t_step = Instant::now();
                    let d = bp.tokens.len().min(max_d);
                    let n = 1 + d;
                    let mut block = Vec::with_capacity(n);
                    block.push(cur);
                    block.extend_from_slice(&bp.tokens[..d]);

                    let res: Result<(usize, usize, u32, bool)> = (|| {
                        let inputs = self.embed_tokens(&block)?;
                        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[start as u32, n as u32, 0, 0]))?;
                        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
                        let proj = Projection::for_rows(n as u32);
                        let mode = if sampled_cfg.is_some() {
                            VerifyMode::sampled(self.kv_q8 && !self.kv_paged)
                        } else {
                            VerifyMode::Greedy
                        };
                        let trunk_end = self.steps.len() - self.head_steps;
                        let (ref v_head, ref v_am, winners_buf) = *self.burst_verify.as_ref().unwrap();
                        let mut items = Vec::with_capacity(trunk_end + 3);
                        for s in &self.steps[..trunk_end] {
                            mode.push_target_items(s, n as u32, proj, AttnMode::Causal, &mut items);
                        }
                        if mode == VerifyMode::SampledDecode && !self.head_is_q4ku {
                            for s in &self.steps[trunk_end..] {
                                mode.push_target_items(s, n as u32, proj, AttnMode::Causal, &mut items);
                            }
                        } else {
                            for s in v_head {
                                items.push(s.item_with_projection(n as u32, if mode == VerifyMode::SampledDecode { Projection::Decode } else { proj }));
                            }
                            if sampled_cfg.is_none() {
                                items.push(v_am.item(n as u32));
                            }
                        }
                        gpu.run_items(&items, 1)?;
                        if let Some(cfg) = sampled_cfg {
                            let (s_eff, c_eff) = if mode == VerifyMode::SampledDecode && !self.head_is_q4ku { (1.0, 0.0) } else { (scale, cap) };
                            raw_logits.resize(n * vocab, 0.0);
                            gpu.read_buf(&self.buffers[2], bytemuck::cast_slice_mut(&mut raw_logits))?;
                            dflash::verify_prefix_sampled_pub(&block, &mut raw_logits, vocab, s_eff, c_eff, cfg, &mut rng, sink)
                        } else {
                            let mut winners = [0u32; MAX_CHUNK as usize];
                            gpu.read_buf(&self.buffers[winners_buf], bytemuck::cast_slice_mut(&mut winners[..n]))?;
                            dflash::verify_prefix_pub(&block, |i| Ok(winners[i]), sink)
                        }
                    })();
                    let (emitted, accepted, last, stop) = match res {
                        Ok(v) => v,
                        Err(err) => {
                            self.reset();
                            return Err(err);
                        }
                    };
                    self.history.extend_from_slice(&block[..emitted]);
                    self.oldest = self
                        .oldest
                        .max((start + n).saturating_sub((WINDOW + self.chunk) as usize));
                    self.governor.record_spec_step(t_step.elapsed().as_secs_f64() * 1e3, emitted);
                    burst.record_outcome(&bp, accepted, last);
                    burst.push_committed(&block[..emitted]);
                    copy_width = if accepted == n - 1 {
                        max_ver_rows
                    } else {
                        16usize.min(max_ver_rows)
                    };
                    left -= emitted;
                    cur = last;
                    if stop {
                        break;
                    }
                    continue;
                }

                let t_m1 = Instant::now();
                let next = if sampling.is_none() && self.decode_greedy.is_some() {
                    self.run_greedy_step(gpu, cur)?
                } else {
                    self.run_token(gpu, cur, sampled_cfg.is_some())?;
                    if let Some((cfg, _)) = sampling {
                        if dflash::coupled_gumbel_enabled() {
                            sample::sample_gumbel(&self.logits, cfg, &mut rng)
                        } else {
                            sample::sample(&self.logits, cfg, &mut rng)
                        }
                    } else {
                        sample::argmax(&self.logits)
                    }
                };
                self.governor.record_plain_step(t_m1.elapsed().as_secs_f64() * 1e3);
                burst.push_committed(&[cur]);
                left -= 1;
                cur = next;
                if !sink(cur) {
                    break;
                }
            }
            self.live_saved_logits = None;
            let _ = self.sync_kv_bank(gpu, false);
            return Ok(hit);
        }

        while left > 0 {
            let next = if sampled_cfg.is_none() && self.decode_greedy.is_some() {
                self.run_greedy_step(gpu, cur)?
            } else {
                self.run_token(gpu, cur, sampled_cfg.is_some())?;
                if let Some((cfg, _)) = sampling {
                    if presence.is_active() {
                        sample::sample_penalized(&self.logits, cfg, &mut rng, &presence)
                    } else if dflash::coupled_gumbel_enabled() {
                        sample::sample_gumbel(&self.logits, cfg, &mut rng)
                    } else {
                        sample::sample(&self.logits, cfg, &mut rng)
                    }
                } else {
                    sample::argmax(&self.logits)
                }
            };
            presence.record(next);
            left -= 1;
            cur = next;
            if !sink(cur) {
                break;
            }
        }
        self.live_saved_logits = None;
        let _ = self.sync_kv_bank(gpu, false);
        Ok(hit)
    }
}
