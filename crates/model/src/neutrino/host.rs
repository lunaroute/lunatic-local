//! Portable (host-only) Neutrino-2 helpers shared by the CUDA engine and tests.
//!
//! Everything here is plain Rust (no GPU dependency): checkpoint loading/validation,
//! the CPU embedding lookup, route-group bounds, and the memory estimate.
use super::{open, Directory};
use anyhow::{ensure, Context, Result};
use half::f16;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Hidden size.
pub const D: usize = 2304;
/// Prefill chunk (also the local-attention ring slack and the draft context slack).
pub const BATCH: usize = 512;
/// Rows between convolution-history checkpoints.
pub const CHECKPOINT_ROWS: usize = 64;
/// Maximum route slots per expert group.
pub const ROUTES: u32 = 32;
/// Rows per causal-convolution block.
pub const CONV_ROWS: u32 = 16;
/// Vocabulary size.
pub const VOCAB: usize = 200058;
/// Scratch row stride in `f32` words (`4 * D`).
pub const STRIDE: usize = 4 * D;
/// Number of parameter sets / total visits (`24` sets, `48` visits).
pub const LAYERS: usize = 24;
pub const VISITS: usize = 48;
/// Causal-convolution history floats per visit: `(2*D + 2048) * 3`.
pub const VISIT_HISTORY: usize = (2 * D + 2048) * 3;
/// Entire history buffer (one snapshot): all 48 visits.
pub const HIST: usize = VISITS * VISIT_HISTORY;
/// Softcap winner slots per token (`ceil(VOCAB/256) * 8`).
pub const WINNERS: usize = VOCAB.div_ceil(256) * 8;
/// Prompt checkpoint capacity (`1024 / CHECKPOINT_ROWS`).
pub const PROMPT_CHECKPOINTS: usize = 1024 / CHECKPOINT_ROWS;
/// EAGLE3 draft file name (same directory as the target weights).
pub const DRAFT_FILE: &str = "neutrino-2-draft-mac-v4.weights";
/// EAGLE3 verification widths.
pub const WIDTH: usize = 10;
pub const WIDTHS: [usize; 3] = [3, 5, WIDTH];
/// Draft `DraftPick` winner slots.
pub const PICKS: usize = 129 * 8;
/// Published packed expert payload size (bytes) of `FermionResearch/Neutrino-2`.
pub const PUBLISHED_PAYLOAD_BYTES: u64 = 4_090_000_000;
/// Upper-bound number of expert weights (`24 * 128 * D * (D + D/2)`).
pub const EXPERT_WEIGHTS: usize = LAYERS * 128 * D * (D + D / 2);

/// Only the last group of each expert can have empty slots. At most 128 experts
/// waste `ROUTES - 1` slots each. Tiny batches need at most one group per route.
pub fn route_groups(rows: u32) -> u32 {
    let routes = rows * 8;
    let bound = (routes + 128 * (ROUTES - 1)) / ROUTES;
    routes.min(bound)
}

pub fn small_route_groups(rows: u32) -> u32 {
    let routes = rows * 8;
    let bound = (routes + 128 * 3) / 4;
    routes.min(bound)
}

pub fn trellis_code(state: u16) -> u16 {
    let v = (state ^ (state >> 8)).wrapping_mul(34997);
    let v = (v ^ (v >> 7)).wrapping_mul(56109);
    v ^ (v >> 9)
}

/// Validate the full expert payload span before any offsets become GPU addresses.
/// `kind` is `0` for `gu` (2304 rows) and `1` for `dn` (1152 columns).
pub fn validate_experts(raw: &[u8], kind: usize, payload: u64) -> Result<()> {
    ensure!(raw.len() == 128 * 16 && kind < 2, "invalid expert metadata");
    let mut end = 0u64;
    for v in raw.chunks_exact(16) {
        let field = |k: usize| u32::from_le_bytes(v[k * 4..k * 4 + 4].try_into().unwrap()) as u64;
        let rate = field(kind);
        ensure!(
            (4..=8).contains(&rate) && field(kind + 2) == end,
            "invalid expert rate or offset"
        );
        end += rate * 2304 * (2304 >> kind) / 32;
    }
    ensure!(payload == end, "invalid expert payload length");
    Ok(())
}

/// The vocabulary permutation must be a bijection of `0..VOCAB`.
pub fn validate_perm(inv: &[u8]) -> Result<()> {
    ensure!(inv.len() == VOCAB * 4, "bad vocabulary permutation length");
    let mut seen = vec![false; VOCAB];
    for bytes in inv.chunks_exact(4) {
        let idx = u32::from_le_bytes(bytes.try_into().unwrap()) as usize;
        ensure!(idx < VOCAB, "bad vocabulary index");
        ensure!(
            !std::mem::replace(&mut seen[idx], true),
            "duplicate vocabulary index"
        );
    }
    Ok(())
}

pub struct Loader {
    pub file: File,
    pub index: Directory,
}

impl Loader {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            file: File::open(path)?,
            index: open(path)?,
        })
    }
    /// Open the v4 EAGLE3 draft checkpoint (`FEAG3M01`).
    pub fn open_draft(path: &Path) -> Result<Self> {
        Ok(Self {
            file: File::open(path)?,
            index: super::open_draft(path)?,
        })
    }
    /// Read `n` bytes at byte offset `off` inside tensor `name` (range-checked).
    pub fn bytes_range(&mut self, name: &str, off: u64, n: usize) -> Result<Vec<u8>> {
        let e = self
            .index
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            off.checked_add(n as u64).is_some_and(|end| end <= e.nbytes),
            "out-of-range slice for {name}"
        );
        self.file.seek(SeekFrom::Start(e.offset + off))?;
        let mut v = vec![0; n];
        self.file.read_exact(&mut v)?;
        Ok(v)
    }
    pub fn bytes(&mut self, name: &str, n: usize) -> Result<Vec<u8>> {
        let e = self
            .index
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(e.nbytes == n as u64, "wrong size for {name}");
        self.file.seek(SeekFrom::Start(e.offset))?;
        let mut v = vec![0; n];
        self.file.read_exact(&mut v)?;
        Ok(v)
    }
    pub fn floats(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        Ok(self
            .bytes(name, n * 4)?
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }
    /// Fold the two rotation bits into a 16 KiB LUT (`rotation * 1024 + index` → i8 coeffs).
    pub fn book(&mut self, prefix: &str) -> Result<Vec<u8>> {
        let lut = self.bytes(&format!("{prefix}_lut_i8"), 4096)?;
        let mut data = Vec::with_capacity(4096 * 4);
        for rotation in 0..4 {
            for row in lut.chunks_exact(4) {
                for j in 0..4 {
                    data.push(row[(rotation + j) % 4]);
                }
            }
        }
        Ok(data)
    }
}

/// CPU embedding tables (tiered quantized) and `get`.
pub struct Embeddings {
    tier: Vec<u8>,
    row: Vec<u8>,
    q4: Vec<u8>,
    s4: Vec<u8>,
    q3: Vec<u8>,
    s3: Vec<u8>,
    tail: Vec<u8>,
    scale: Vec<u8>,
    ctrl: Vec<f32>,
    sign: Vec<f32>,
    q: Vec<f32>,
    norm: Vec<f32>,
    book: Vec<u8>,
}

fn half(b: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32()
}

impl Embeddings {
    pub fn load(l: &mut Loader) -> Result<Self> {
        Ok(Self {
            tier: l.bytes("embed.tier_of_tok", VOCAB)?,
            row: l.bytes("embed.row_of_tok", VOCAB * 4)?,
            q4: l.bytes("embed.q4_q", 16384 * 1152)?,
            s4: l.bytes("embed.q4_sc", 16384 * 36)?,
            q3: l.bytes("embed.q3_q", 32768 * 864)?,
            s3: l.bytes("embed.q3_sc", 32768 * 36)?,
            tail: l.bytes("embed.tail_p", 150848 * 504)?,
            scale: l.bytes("embed.tail_al", 150848 * 2)?,
            ctrl: l.floats("embed.t0_w", 58 * D)?,
            sign: l.floats("embed.sg", D)?,
            q: l.floats("embed.Q", 81)?,
            norm: l.floats("side.embed_tokens.embed_norm.weight", D)?,
            book: l.book("vocab")?,
        })
    }

    /// Host bytes of the embedding tables (kept in RAM, not VRAM).
    pub fn ram_bytes() -> usize {
        VOCAB + VOCAB * 4 + 16384 * 1152 + 16384 * 36 + 32768 * 864 + 32768 * 36 + 150848 * 504
            + 150848 * 2 + (58 * D + D + 81 + D) * 4 + 4096 * 4
    }

    pub fn get(&self, token: u32) -> Result<Vec<f32>> {
        let id = token as usize;
        ensure!(id < VOCAB, "invalid token {id}");
        let r = u32::from_le_bytes(self.row[id * 4..id * 4 + 4].try_into()?) as usize;
        let tier = self.tier[id];
        ensure!(
            tier <= 3 && r < [16384, 32768, 150848, 58][tier as usize],
            "invalid embedding row"
        );
        let mut x = vec![0f32; D];
        match tier {
            0 | 1 => {
                const NF4: [f32; 8] = [
                    0.128395006,
                    0.388048291,
                    0.656759083,
                    0.942340493,
                    1.256231189,
                    1.618046403,
                    2.069017172,
                    2.732589483,
                ];
                const NF3: [f32; 4] = [0.245094195, 0.756005287, 1.343909264, 2.151945591];
                let (bits, pay, sc, levels) = if tier == 0 {
                    (4, &self.q4, &self.s4, &NF4[..])
                } else {
                    (3, &self.q3, &self.s3, &NF3[..])
                };
                for (j, v) in x.iter_mut().enumerate() {
                    let bit = (r * D + j) * bits;
                    let off = bit / 8;
                    let b = pay[off] as usize
                        | ((pay.get(off + 1).copied().unwrap_or(0) as usize) << 8);
                    let z = (b >> (bit % 8)) & ((1 << bits) - 1);
                    let n = levels.len();
                    *v = half(sc, r * 18 + j / 128)
                        * if z < n {
                            -levels[n - z - 1]
                        } else {
                            levels[z - n]
                        };
                }
            }
            2 => {
                let scale = half(&self.scale, r) * 8. / 9.;
                for block in 0..4 {
                    let bytes = &self.tail[r * 504 + block * 126..][..126];
                    let mut state = u16::from_be_bytes([bytes[124], bytes[125]]);
                    for j in 0..144 {
                        let bit = j * 7;
                        let pair =
                            u16::from_be_bytes([bytes[bit / 8], bytes[(bit / 8 + 1) % 126]]);
                        state = (state << 7) | ((pair >> (9 - bit % 8)) & 127);
                        let code = trellis_code(state) as usize;
                        for c in 0..4 {
                            x[block * 576 + j * 4 + c] = {
                                let index = (code % 1024) + (code >> 14) * 1024;
                                let value = self.book[4 * index + c] as i8 as f32;
                                scale
                                    * value
                                    * if code & (1024 << c) != 0 {
                                        -1. / 32.
                                    } else {
                                        1. / 32.
                                    }
                            };
                        }
                    }
                }
            }
            _ => x.copy_from_slice(&self.ctrl[r * D..][..D]),
        }
        if tier != 3 {
            for chunk in x.chunks_exact_mut(256) {
                let mut h = 1;
                while h < 256 {
                    for pair in chunk.chunks_exact_mut(2 * h) {
                        for i in 0..h {
                            let (a, b) = (pair[i], pair[i + h]);
                            pair[i] = a + b;
                            pair[i + h] = a - b;
                        }
                    }
                    h *= 2;
                }
            }
            let y = x.clone();
            for (j, v) in x.iter_mut().enumerate() {
                *v = (0..9)
                    .map(|k| self.q[k * 9 + j / 256] * y[k * 256 + j % 256])
                    .sum::<f32>()
                    * self.sign[j]
                    / 16.;
            }
        }
        Ok(crate::inkling::rms_norm_w(&x, &self.norm, 1e-6))
    }
}

/// KV bytes for `ctx` tokens at `tp` ranks: 8 global visits (`ctx`, `4 KiB`/token) and
/// 40 local visits (ring `min(ctx, 1024 + BATCH)`, `4 KiB`/token). `TP=2` keeps 6 of the
/// 8 KV heads per rank (3 KiB/token).
pub fn kv_bytes(ctx: usize, tp: u32) -> usize {
    let per_tok = if tp >= 2 { 3072 } else { 4096 };
    (8 * ctx + 40 * ctx.min(1024 + BATCH)) * per_tok
}

/// Conservative GPU working set (per rank) for the CUDA engine: packed expert payload
/// (sharded at `TP=2`), KV, 2 GiB dense weights + head + scratch, and 512 MiB when the
/// draft checkpoint is loaded (replicated on both ranks).
pub fn working_set_cuda(ctx: usize, draft: bool, tp: u32) -> Result<usize> {
    ensure!(
        (1..=131_072).contains(&ctx),
        "invalid Neutrino-2 context {ctx}"
    );
    let tp = tp.max(1) as usize;
    let experts = EXPERT_WEIGHTS / 4;
    let experts = if tp <= 1 { experts } else { experts.div_ceil(tp) };
    Ok(experts + kv_bytes(ctx, tp as u32) + (2 << 30) + if draft { 512 << 20 } else { 0 })
}

/// Scratch VRAM (besides weights, head and KV) for the CUDA engine at `BATCH` rows.
pub fn scratch_bytes() -> usize {
    // 20 f32 rows of `4*D * BATCH` + `rot`/`gu`/`dn`/`links`/`packed`/`history`/`taps`/head.
    (600usize << 20)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn route_group_bounds_cover_every_slot() {
        for rows in [1u32, 3, 5, 10, 31, 32, 33, 63, 64, 65, 128, 255, 511, BATCH as u32] {
            let g = route_groups(rows);
            assert!(g * ROUTES >= rows * 8);
            assert!(g <= (rows * 8 + 128 * (ROUTES - 1)) / ROUTES);
            let s = small_route_groups(rows);
            assert!(s * 4 >= rows * 8);
        }
    }

    #[test]
    fn expert_spans_and_permutation_validate() {
        for kind in 0..2 {
            let mut raw = Vec::new();
            let mut offset = 0u32;
            for expert in 0..128 {
                let rate = 4 + expert % 5;
                raw.extend_from_slice(bytemuck::bytes_of(&[rate, rate, offset, offset]));
                offset += rate * 2304 * (2304 >> kind) / 32;
            }
            let size = u64::from(offset);
            assert!(validate_experts(&raw, kind, size).is_ok());
            assert!(validate_experts(&raw, kind, size - 1).is_err());
            assert!(validate_experts(&raw[1..], kind, size).is_err());
            raw[4 * kind] = 9;
            assert!(validate_experts(&raw, kind, size).is_err());
        }
        let mut perm: Vec<u32> = (0..VOCAB as u32).collect();
        assert!(validate_perm(bytemuck::cast_slice(&perm)).is_ok());
        perm[VOCAB - 1] = VOCAB as u32;
        assert!(validate_perm(bytemuck::cast_slice(&perm)).is_err());
        perm[VOCAB - 1] = 0;
        assert!(validate_perm(bytemuck::cast_slice(&perm)).is_err());
        assert!(validate_perm(bytemuck::cast_slice(&perm[..VOCAB - 1])).is_err());
    }

    #[test]
    fn cuda_working_set_matches_components() {
        let ws1 = working_set_cuda(2048, false, 1).unwrap();
        let ws2 = working_set_cuda(2048, false, 2).unwrap();
        assert!(ws1 > (2 << 30));
        assert!(ws2 < ws1);
        assert!(working_set_cuda(131_072, true, 2).unwrap() > ws2);
        assert!(working_set_cuda(131_073, false, 1).is_err());
        // The draft file parse still rejects a non-draft image.
        let header = json!({"format": "fermion_v51_mac_v1", "entries": []}).to_string();
        let mut data = b"FV51MAC1".to_vec();
        data.extend((header.len() as u64).to_le_bytes());
        data.extend(header.as_bytes());
        assert!(super::super::parse_bytes(&data, true).is_err());
    }
}
