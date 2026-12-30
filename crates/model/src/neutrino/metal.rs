//! Single-stream Neutrino-2 inference on Apple silicon.
//!
//! The loader expands variable-rate expert weights once. Each group of four
//! coefficients then needs one u16 lookup code. The same 24 sets of weights
//! back 48 visits, each with its own KV ring and causal convolution history.
//!
//! Decode replays a recorded command. Prefill runs the same graph over rows,
//! grouping routes to reuse expert weights. Only the last row needs the head.
//! Activation rows have a common 4 * D stride unless a kernel handles all
//! eight selected experts. GPU buffers outlive both sets of bound pipelines.
use super::{open, Directory};
use anyhow::{ensure, Context, Result};
use half::f16;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};
const D: usize = 2304;
const BATCH: usize = 512;
const CHECKPOINT_ROWS: usize = 64;
const ROUTES: u32 = 32;
const CONV_ROWS: u32 = 16;
const _: () = assert!(BATCH * 8 < u16::MAX as usize);
const VOCAB: usize = 200058;
const WINNERS: usize = VOCAB.div_ceil(256) * 8;
mod eagle;

use eagle::{Draft, WIDTH};
const _: () = assert!(WIDTH * 8 <= 128);
const SRC: &str = include_str!("fv51.metal");

// Only the last group of each expert can have empty slots. At most
// 128 experts waste ROUTES - 1 slots each. Tiny batches need at most one
// group per route.
fn route_groups(rows: u32) -> u32 {
    let routes = rows * 8;
    let bound = (routes + 128 * (ROUTES - 1)) / ROUTES;
    routes.min(bound)
}

fn small_route_groups(rows: u32) -> u32 {
    let routes = rows * 8;
    let bound = (routes + 128 * 3) / 4;
    routes.min(bound)
}

struct Loader {
    file: File,
    index: Directory,
}
impl Loader {
    fn bytes(&mut self, name: &str, n: usize) -> Result<Vec<u8>> {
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
    fn floats(&mut self, name: &str, n: usize) -> Result<Vec<f32>> {
        Ok(self
            .bytes(name, n * 4)?
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }
    fn book(&mut self, prefix: &str) -> Result<Vec<u8>> {
        let lut = self.bytes(&format!("{prefix}_lut_i8"), 4096)?;
        // Fold the two rotation bits into the table. The other four high
        // bits select signs independently, so the table fits in 16 KiB.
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

struct Embeddings {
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

fn trellis_code(state: u16) -> u16 {
    let v = (state ^ (state >> 8)).wrapping_mul(34997);
    let v = (v ^ (v >> 7)).wrapping_mul(56109);
    v ^ (v >> 9)
}

impl Embeddings {
    fn load(l: &mut Loader) -> Result<Self> {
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
    fn get(&self, token: u32) -> Result<Vec<f32>> {
        let id = token as usize;
        ensure!(id < VOCAB, "invalid token {id}");
        let r = u32::from_le_bytes(self.row[id * 4..id * 4 + 4].try_into()?) as usize;
        let tier = self.tier[id];
        ensure!(
            tier <= 3 && r < [16384, 32768, 150848, 58][tier as usize],
            "invalid embedding row"
        );
        let mut x = vec![0.; D];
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
                        let pair = u16::from_be_bytes([bytes[bit / 8], bytes[(bit / 8 + 1) % 126]]);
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

// Validate the full span before any offsets become GPU addresses.
fn validate_experts(raw: &[u8], i: usize, payload: u64) -> Result<()> {
    ensure!(raw.len() == 128 * 16 && i < 2, "invalid expert metadata");
    let mut end = 0;
    for v in raw.chunks_exact(16) {
        let field = |k: usize| u32::from_le_bytes(v[k * 4..k * 4 + 4].try_into().unwrap()) as u64;
        let rate = field(i);
        ensure!(
            (4..=8).contains(&rate) && field(i + 2) == end,
            "invalid expert rate or offset"
        );
        end += rate * 2304 * (2304 >> i) / 32;
    }
    ensure!(payload == end, "invalid expert payload length");
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    Expand,
    Expert,
    Depth,
    Rotate,
    RotateOutput,
    Nf4,
    Projection,
    Nf3,
    Dense,
    Route,
    Residual,
    UpdateKv,
    Attention,
    DenseFloat,
    NormalizePair,
    Tail,
    Unpermute,
    Copy,
    KvProjection,
    Correction,
    UnpackKv,
    MessageGate,
    Gather,
    LinkRoutes,
    Tap,
    Fuse,
    DraftNorm,
    DraftInput,
    DraftKv,
    DraftAttention,
    DraftAdd,
    DraftSilu,
    DraftPick,
    DraftNf,
    Restore,
}
use Kernel::*;

struct Dispatch {
    op: Kernel,
    barrier: bool,
    prefill: Option<Pipe>,
    single: Option<Pipe>,
    wide: Vec<Pipe>,
    pipe: Pipe,
    push: [u32; 4],
    groups: u32,
}
impl Dispatch {
    // A dispatch may span expert groups, blocks of convolution rows or individual tokens.
    fn rows(&self, n: u32) -> u32 {
        match self.op {
            Expert | Gather => route_groups(n),
            UpdateKv | Residual => n.div_ceil(CONV_ROWS),
            LinkRoutes => 1,
            _ => n,
        }
    }

    fn set_rows(&mut self, n: u32, interval: u32) {
        match self.op {
            LinkRoutes => self.push = [route_groups(n), 0, 0, n],
            UpdateKv | Residual => self.push[3] = n | (interval << 16),
            Attention => self.push[3] = n,
            _ => (),
        }
    }

    fn item(&self) -> Item<'_> {
        Item::Dispatch2(
            &self.pipe,
            bytemuck::bytes_of(&self.push),
            self.groups,
            self.rows(1),
            self.barrier,
        )
    }

    fn decode_item(&self) -> Option<Item<'_>> {
        if matches!(self.op, LinkRoutes | Gather) {
            return None;
        }
        if self.op == Expert {
            let pipe = self.single.as_ref().unwrap_or(&self.pipe);
            return Some(Item::Dispatch2(
                pipe,
                bytemuck::bytes_of(&self.push),
                72 * 8,
                1,
                self.barrier,
            ));
        }
        Some(self.item())
    }
}
struct Builder<'a> {
    gpu: &'a Gpu,
    loader: Loader,
    bufs: HashMap<String, Buf>,
    ops: Vec<Dispatch>,
    // dest weight name -> meta buffer, for experts decoded from the packed bitstream
    fused: HashMap<String, String>,
    fused_on: bool,
}
impl Builder<'_> {
    fn put(&mut self, key: &str, data: &[u8]) -> Result<()> {
        let b = self.gpu.alloc(data.len() as u64)?;
        self.gpu.write_buf(&b, data)?;
        ensure!(
            !self.bufs.contains_key(key),
            "duplicate GPU allocation {key}"
        );
        self.bufs.insert(key.to_owned(), b);
        Ok(())
    }
    fn alloc(&mut self, key: &str, n: usize) -> Result<()> {
        ensure!(
            !self.bufs.contains_key(key),
            "duplicate GPU allocation {key}"
        );
        self.bufs
            .insert(key.to_owned(), self.gpu.alloc((n * 4) as u64)?);
        Ok(())
    }
    fn weight(&mut self, key: &str, n: usize) -> Result<()> {
        if let Some(b) = self.bufs.get(key) {
            ensure!(b.size == n as u64, "inconsistent {key}");
            return Ok(());
        }
        let v = self.loader.bytes(key, n)?;
        self.put(key, &v)
    }
    fn op(
        &mut self,
        op: Kernel,
        keys: &[&str],
        threads: u32,
        groups: u32,
        push: [u32; 4],
    ) -> Result<()> {
        let b = keys
            .iter()
            .map(|k| {
                self.bufs
                    .get(*k)
                    .with_context(|| format!("missing binding {k}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let fused = if op == Expert { self.fused.get(keys[0]).cloned() } else { None };
        let mut b = b;
        if let Some(meta) = &fused {
            b.push(self.bufs.get(meta).context("missing fused meta")?);
        }
        let fused_define = if fused.is_some() { "#define NEUTRINO_FUSED 1\n" } else { "" };
        let shader = match op {
            Tap | Fuse | DraftNorm | DraftInput | DraftKv | DraftAttention | DraftAdd
            | DraftSilu | DraftPick | Restore => include_str!("eagle.metal"),
            _ => SRC,
        };
        let compile_mpp = |src: String, label: &str, wg: u32| -> Result<Pipe> {
            match self.gpu.native_pipe(&src, &b, 16, wg) {
                Ok(pipe) => Ok(pipe),
                Err(err) => {
                    eprintln!("[neutrino] MPP {label} compile failed ({err}); falling back to simdgroup");
                    self.gpu
                        .native_pipe(&format!("#define NEUTRINO_NO_MPP 1\n{src}"), &b, 16, wg)
                }
            }
        };
        let (pipe, prefill, single) = if op == Projection {
            let nf_threads = if push[0] == 24 { 256 } else { 192 };
            let decode_pipe = self
                .gpu
                .native_pipe(&format!("#define OP_Nf4 1\n{shader}"), &b, 16, nf_threads)
                .with_context(|| "Neutrino kernel Nf4(proj)")?;
            let pf_pipe = compile_mpp(
                format!("#define OP_Projection 1\n#define PROMPT_PROJECTION 1\n{shader}"),
                "Projection",
                threads,
            )?;
            (decode_pipe, Some(pf_pipe), None)
        } else {
            let src = format!(
                "{fused_define}#define OP_{op:?} 1\n#define PROMPT_BATCH {BATCH}\n#define CONV_ROWS {CONV_ROWS}u\n{shader}"
            );
            let pipe = if op == Expert {
                compile_mpp(src, "Expert", threads)
            } else {
                self.gpu.native_pipe(&src, &b, 16, threads)
            }
            .with_context(|| format!("Neutrino kernel {op:?}"))?;
            let prefill = if op == Attention {
                Some(self.gpu.native_pipe(
                    &format!("#define OP_AttentionPrefill 1\n{shader}"),
                    &b,
                    16,
                    256,
                )?)
            } else if op == KvProjection || op == DraftNf && keys[0].ends_with("_ctx.pay") {
                Some(self.gpu.native_pipe(
                    &format!("#define OP_{op:?} 1\n#define VERIFY 8\n{shader}"),
                    &b,
                    16,
                    threads,
                )?)
            } else {
                None
            };
            let single = if op == Expert {
                let rot = self.bufs.get("rot").context("missing binding rot")?;
                // b is [pay, sc, ids, x, out, lut, links, meta?]
                let mut sb = vec![b[0], b[1], b[2], rot, b[4], b[5]];
                if fused.is_some() {
                    sb.push(b[7]);
                }
                let wg = if fused.is_some() { 192 } else { 256 };
                Some(self.gpu.native_pipe(
                    &format!("{fused_define}#define OP_ExpertSmall 1\n#define SINGLE_TOKEN 1\n{shader}"),
                    &sb,
                    16,
                    wg,
                )?)
            } else {
                None
            };
            (pipe, prefill, single)
        };
        let mut wide = Vec::new();
        if self.bufs.contains_key("taps") {
            if matches!(op, Nf4 | Nf3 | Tail | KvProjection | Dense | DenseFloat | MessageGate | Correction) {
                for width in eagle::WIDTHS {
                    wide.push(self.gpu.native_pipe(
                        &format!("#define OP_{op:?} 1\n#define VERIFY {width}\n{shader}"),
                        &b,
                        16,
                        threads,
                    )?);
                }
            } else if op == Projection {
                let nf_threads = if push[0] == 24 { 256 } else { 192 };
                for width in eagle::WIDTHS {
                    wide.push(self.gpu.native_pipe(
                        &format!("#define OP_Nf4 1\n#define VERIFY {width}\n{shader}"),
                        &b,
                        16,
                        nf_threads,
                    )?);
                }
            } else if op == Expert {
                let rot = self.bufs.get("rot").context("missing binding rot")?;
                let ls = self.bufs.get("links_small").context("missing binding links_small")?;
                let mut wb = vec![b[0], b[1], b[2], rot, b[4], b[5], ls];
                if fused.is_some() {
                    wb.push(b[7]);
                }
                let wg = if fused.is_some() { 192 } else { 256 };
                let wp = self.gpu.native_pipe(
                    &format!("{fused_define}#define OP_ExpertSmall 1\n{shader}"),
                    &wb,
                    16,
                    wg,
                )?;
                wide.push(wp);
            } else if op == LinkRoutes {
                let ls = self.bufs.get("links_small").context("missing binding links_small")?;
                let lb = [b[0], ls];
                let lp = self.gpu.native_pipe(
                    &format!("#define OP_LinkSmall 1\n{shader}"),
                    &lb,
                    16,
                    128,
                )?;
                wide.push(lp);
            } else if op == Unpermute {
                let gp = self.gpu.native_pipe(
                    &format!("#define OP_Unpermute 1\n#define GREEDY_VERIFY 1\n{shader}"),
                    &b,
                    16,
                    threads,
                )?;
                wide.push(gp);
            }
        }
        // A barrier precedes a dispatch. Independent projections can run
        // together until their first consumer (KV update, correction or head).
        let barrier = match op {
            Projection => matches!(keys[3], "q" | "post"),
            DraftNf => !(keys[3] == "dv" || keys[3] == "dup" || (keys[3] == "dk" && !keys[0].contains("_ctx"))),
            Nf4 => push[2] == 0,
            Nf3 | DenseFloat | Tail | KvProjection => false,
            Dense => !(keys[2] == "logits" || keys[2] == "low" && keys[0].contains("eora")),
            _ => true,
        };
        let mut d = Dispatch {
            op,
            barrier,
            pipe,
            prefill,
            single,
            wide,
            push,
            groups,
        };
        d.set_rows(1, 0);
        self.ops.push(d);
        Ok(())
    }
    fn matrix(
        &mut self,
        name: &str,
        x: &str,
        y: &str,
        rows: u32,
        cols: u32,
        offset: u32,
        output: u32,
        fp32: bool,
    ) -> Result<()> {
        self.weight(name, (rows * cols * if fp32 { 4 } else { 2 }) as usize)?;
        self.op(
            if fp32 { DenseFloat } else { Dense },
            &[name, x, y],
            256,
            rows,
            [cols / 4, offset / 4, output, rows],
        )
    }
    fn expand(&mut self, pay: &str, meta: &str, dest: &str, kind: u32, head: bool) -> Result<()> {
        let size = self
            .loader
            .index
            .get(pay)
            .context("missing payload")?
            .nbytes;
        if self.fused_on && !head {
            // Keep the packed payload and decode codes inside the expert kernels.
            let v = self.loader.bytes(pay, size as usize)?;
            self.put(dest, &v)?;
            ensure!(!self.fused.contains_key(dest), "duplicate fused expert {dest}");
            self.fused.insert(dest.to_owned(), meta.to_owned());
            return Ok(());
        }
        let tiles = 4 >> kind;
        let rows = if head { 101696 } else { 128 * 2304 };
        let n = rows * tiles * 144;
        ensure!(size <= n as u64, "oversized payload");
        self.weight(pay, size as usize)?;
        self.alloc(dest, (n / 2) as usize)?;
        self.op(
            Expand,
            &[pay, meta, dest],
            256,
            n / 256,
            [tiles, kind, head as u32, 0],
        )?;
        let task = self.ops.pop().unwrap();
        self.gpu.run_items(&[task.item()], 1)?;
        self.bufs.remove(pay);
        Ok(())
    }
    fn layer_weights(&mut self, ip: usize) -> Result<()> {
        let a = format!("L{ip:02}");
        let m = format!("{a}.moe");
        let meta = format!("{m}.meta");
        let raw = self.loader.bytes(&meta, 128 * 16)?;
        self.put(&meta, &raw)?;
        for (i, part) in ["gu", "dn"].iter().enumerate() {
            let pay = format!("{m}.{part}_pay");
            let size = self
                .loader
                .index
                .get(&pay)
                .context("missing expert weights")?
                .nbytes;
            validate_experts(&raw, i, size).with_context(|| format!("invalid {pay}"))?;
            self.expand(&pay, &meta, &format!("{m}.{part}"), i as u32, false)?;
            self.weight(&format!("{m}.{part}_al"), 128 * D * 2)?;
        }
        for (key, n, r) in [
            ("attn_in", D, 9),
            ("o_in", 3072, 3),
            ("gu", D, 9),
            ("dn", 1152, 9),
        ] {
            self.weight(&format!("{a}.sg.{key}"), n * 4)?;
            self.weight(&format!("{a}.Q.{key}"), r * r * 4)?;
        }
        for (key, n, k) in [
            ("q", 3072, D),
            ("k", 1024, D),
            ("v", 1024, D),
            ("o", D, 3072),
            ("og", 3072, D),
            ("rel", 384, D),
        ] {
            let five = (6..18).contains(&ip) && matches!(key, "k" | "v");
            self.weight(
                &format!("{a}.attn.{key}.pay"),
                if five { n * k * 5 / 8 } else { n * k / 2 },
            )?;
            self.weight(
                &format!("{a}.attn.{key}.sc"),
                n * k / if five { 32 } else { 64 },
            )?;
        }
        if (6..18).contains(&ip) {
            for key in ["k", "v"] {
                let base = format!("{a}.attn.{key}");
                self.alloc(&base, 1024 * 1152)?;
                self.op(
                    UnpackKv,
                    &[&format!("{base}.pay"), &format!("{base}.sc"), &base],
                    128,
                    1024 * 36 / 128,
                    [0; 4],
                )?;
                let task = self.ops.pop().unwrap();
                self.gpu.run_items(&[task.item()], 1)?;
                drop(task);
                self.bufs.remove(&format!("{base}.pay"));
                self.bufs.remove(&format!("{base}.sc"));
            }
        }
        let s = format!("side.layers.{ip}");
        let global = ip % 6 == 5;
        let mut nw = Vec::new();
        if global {
            for c in ["q", "k", "v"] {
                nw.extend(
                    self.loader
                        .bytes(&format!("{s}.{c}_input_layernorm.weight"), D * 4)?,
                );
            }
        } else {
            nw = self
                .loader
                .bytes(&format!("{s}.input_layernorm.weight"), D * 4)?;
        }
        self.put(&format!("{s}.nw"), &nw)?;
        if ip != 0 {
            self.weight(
                &format!("{s}.attention_input.query"),
                if global { 12 * D } else { 4 * D },
            )?;
        }
        for (key, n) in [
            ("mlp_input.query", D),
            ("post_attention_layernorm.weight", D),
            ("post_attention_convolution.conv1d.weight", 4 * D),
            ("post_mlp_convolution.conv1d.weight", 4 * D),
            ("self_attn.q_proj.norm.scale", 3072),
            ("self_attn.relative_position_bias.norm.scale", 384),
            ("self_attn.relative_position_bias.proj", 16384),
        ] {
            self.weight(&format!("{s}.{key}"), n * 4)?;
        }
        for c in ["k", "v"] {
            let end = if global {
                "static_weight"
            } else {
                "conv1d.weight"
            };
            self.weight(&format!("{s}.self_attn.{c}_proj.sconv.{end}"), 4 * 4096)?;
        }
        Ok(())
    }
    fn gates(&mut self, ip: usize, attn: bool) -> Result<()> {
        let input = if attn && ip == 6 { "prelude" } else { "mixed" };
        let channels: &[&str] = if attn { &["q", "k", "v"] } else { &["mlp"] };
        for (j, key) in channels.iter().enumerate() {
            let base = format!("side.layers.{ip}.{key}_message_gate");
            let a = if ip % 6 == 5 { j as u32 } else { 0 };
            let b = if attn { j as u32 } else { 3 };
            // Q, K and V read the same normalized first half on local layers.
            let reuse = u32::from(a == 0 && j > 0);
            self.op(
                NormalizePair,
                &[input, "msg", "pair"],
                256,
                2 - reuse,
                [a, b, reuse, 0],
            )?;
            self.matrix(
                &format!("{base}.down_proj.weight"),
                "pair",
                "low",
                64,
                4608,
                0,
                0,
                false,
            )?;
            let gain = format!("{base}.message_gate_proj.weight");
            let forget = format!("{base}.forget_gate_proj.weight");
            self.weight(&gain, D * 64 * 2)?;
            self.weight(&forget, D * 64 * 2)?;
            self.op(
                MessageGate,
                &[&gain, &forget, "low", input, "msg", "gated"],
                128,
                18,
                [a, b, j as u32, 0],
            )?;
        }
        Ok(())
    }
    fn visit(&mut self, ip: usize, pass: usize, slot: usize, ctx: usize) -> Result<()> {
        let s = format!("side.layers.{ip}");
        let a = format!("L{ip:02}");
        let m = format!("{a}.moe");
        let global = ip % 6 == 5;
        let count = (ip / 6) as u32;
        let hist = (slot * (2 * D + 2048) * 3) as u32;
        let kv = format!("cache.{slot}");
        let len = if global { ctx } else { ctx.min(1024 + BATCH) };
        self.alloc(&kv, len * 1024)?;
        let repeat = pass > 0;
        if repeat {
            self.op(
                Depth,
                &["bank_out", "bank", "side.message_input.query", "msg"],
                256,
                4,
                [1, (ip as u32 - 6) * 4, 0, 0],
            )?;
        }
        // The middle loop always starts from the same prefix. Retain the
        // depth projection itself and the normalized block at layer six.
        let input = if ip == 6 { "prelude" } else { "mixed" };
        if ip > 0 && !(repeat && ip == 6) {
            self.op(
                Depth,
                &[
                    "cur",
                    "blocks",
                    &format!("{s}.attention_input.query"),
                    input,
                ],
                256,
                if global { 3 } else { 1 },
                [ip.div_ceil(6) as u32, 0, 0, 0],
            )?;
        }
        if repeat {
            self.gates(ip, true)?;
        }
        let x = if repeat {
            "gated"
        } else if ip == 0 {
            "cur"
        } else {
            input
        };
        let multi = global || repeat;
        self.op(
            Rotate,
            &[
                x,
                &format!("{s}.nw"),
                &format!("{a}.sg.attn_in"),
                &format!("{a}.Q.attn_in"),
                "rot",
                "norm",
            ],
            256,
            if multi { 27 } else { 9 },
            [256, global as u32, 0, 0],
        )?;
        for (c, n, off) in [
            ("q", 3072, 0),
            ("og", 3072, 0),
            ("rel", 384, 0),
            ("k", 1024, 576),
            ("v", 1024, 1152),
        ] {
            if (6..18).contains(&ip) && matches!(c, "k" | "v") {
                self.op(
                    KvProjection,
                    &[&format!("{a}.attn.{c}"), "rot", c],
                    128,
                    256,
                    [0, if multi { off } else { 0 }, 0, 0],
                )?;
                continue;
            }
            self.op(
                Projection,
                &[
                    &format!("{a}.attn.{c}.pay"),
                    &format!("{a}.attn.{c}.sc"),
                    "rot",
                    c,
                ],
                64,
                n / 32,
                [18, if multi { off } else { 0 }, 0, 0],
            )?;
        }
        if (6..18).contains(&ip) {
            self.matrix(
                &format!("{a}.attn.q.eora_B"),
                "norm",
                "low",
                32,
                2304,
                0,
                0,
                false,
            )?;
            let w = format!("{a}.attn.q.eora_A");
            self.weight(&w, 3072 * 32 * 2)?;
            self.op(Correction, &[&w, "low", "q"], 128, 3072 / 128, [0; 4])?;
        }
        let sa = format!("{s}.self_attn");
        self.matrix(
            &format!("{sa}.sink_proj.weight"),
            "norm",
            "extra",
            24,
            2304,
            0,
            0,
            true,
        )?;
        if global {
            for (c, j) in [("k", 1), ("v", 2)] {
                self.matrix(
                    &format!("{sa}.{c}_proj.sconv.weight_proj.weight"),
                    "norm",
                    "extra",
                    32,
                    2304,
                    j * 2304,
                    24 + (j - 1) * 32,
                    true,
                )?;
            }
        }
        let end = if global {
            "static_weight"
        } else {
            "conv1d.weight"
        };
        self.op(
            UpdateKv,
            &[
                "k",
                "v",
                &format!("{sa}.k_proj.sconv.{end}"),
                &format!("{sa}.v_proj.sconv.{end}"),
                "extra",
                "history",
                &kv,
                "pos",
            ],
            128,
            16,
            [hist, global as u32, len as u32, 0],
        )?;
        self.op(
            Attention,
            &[
                "q",
                "rel",
                "og",
                "extra",
                &format!("{sa}.q_proj.norm.scale"),
                &format!("{sa}.relative_position_bias.norm.scale"),
                &format!("{sa}.relative_position_bias.proj"),
                &kv,
                "pos",
                "att",
            ],
            128,
            24,
            [len as u32, global as u32, 0, 0],
        )?;
        self.op(
            RotateOutput,
            &[
                "att",
                &format!("{a}.sg.o_in"),
                &format!("{a}.Q.o_in"),
                "rot",
            ],
            256,
            3,
            [0; 4],
        )?;
        self.op(
            Projection,
            &[
                &format!("{a}.attn.o.pay"),
                &format!("{a}.attn.o.sc"),
                "rot",
                "post",
            ],
            64,
            72,
            [24, 0, 0, 0],
        )?;
        if (6..18).contains(&ip) {
            self.matrix(
                &format!("{a}.attn.o.eora_B"),
                "att",
                "low",
                32,
                3072,
                0,
                0,
                false,
            )?;
            let w = format!("{a}.attn.o.eora_A");
            self.weight(&w, 2304 * 32 * 2)?;
            self.op(Correction, &[&w, "low", "post"], 128, 2304 / 128, [0; 4])?;
        }
        if ip % 6 == 0 && !(repeat && ip == 6) {
            self.op(
                Depth,
                &["cur", "norm", "post", "blocks"],
                256,
                1,
                [0, 0, 1 + count * 2304, 0],
            )?;
        }
        self.op(
            Residual,
            &[
                "post",
                "rw",
                &format!("{s}.post_attention_convolution.conv1d.weight"),
                "history",
                "cur",
                "mid",
            ],
            256,
            9,
            [0, hist + 6144, (ip % 6 != 0) as u32, 0],
        )?;
        self.op(
            Depth,
            &["mid", "blocks", &format!("{s}.mlp_input.query"), "mixed"],
            256,
            1,
            [count + 1, 0, 0, 0],
        )?;
        if repeat {
            self.gates(ip, false)?;
        }
        let x = if repeat { "gated" } else { "mixed" };
        self.op(
            Rotate,
            &[
                x,
                &format!("{s}.post_attention_layernorm.weight"),
                &format!("{a}.sg.gu"),
                &format!("{a}.Q.gu"),
                "rot",
                "norm",
            ],
            256,
            9,
            [256, 0, 0, 0],
        )?;
        self.matrix(
            &format!("{s}.mlp.gate.weight"),
            "norm",
            "scores",
            128,
            2304,
            0,
            0,
            false,
        )?;
        self.op(
            Route,
            &["scores", "router_bias", "ids", "rw"],
            32,
            1,
            [ip as u32, 0, 0, 0],
        )?;
        self.op(LinkRoutes, &["ids", "links"], 128, 1, [0; 4])?;
        self.op(
            Gather,
            &["rot", "links", "packed"],
            128,
            ROUTES,
            [576, 0, 0, 0],
        )?;
        self.op(
            Expert,
            &[
                &format!("{m}.gu"),
                &format!("{m}.gu_al"),
                "ids",
                "packed",
                "gu",
                "ebook",
                "links",
            ],
            64,
            D as u32 / 64,
            [576, 0, 0, 0],
        )?;
        self.op(
            Rotate,
            &[
                "gu",
                "norm",
                &format!("{a}.sg.dn"),
                &format!("{a}.Q.dn"),
                "rot",
                "mixed",
            ],
            128,
            72,
            [128, 0, 0, 0],
        )?;
        self.op(
            Gather,
            &["rot", "links", "packed"],
            128,
            ROUTES,
            [288, 288, 0, 0],
        )?;
        self.op(
            Expert,
            &[
                &format!("{m}.dn"),
                &format!("{m}.dn_al"),
                "ids",
                "packed",
                "dn",
                "ebook",
                "links",
            ],
            64,
            D as u32 / 64,
            [288, 0, 0, 0],
        )?;
        self.op(
            Residual,
            &[
                "dn",
                "rw",
                &format!("{s}.post_mlp_convolution.conv1d.weight"),
                "history",
                "mid",
                "cur",
            ],
            256,
            9,
            [1, hist + 13056, 1, 0],
        )
    }
}

// Keep a bounded set of prompt boundaries. Each owns only the convolution
// history (3.66 MiB). The live sequence supplies the token IDs and KV rows.
// After the local ring wraps, at most BATCH tokens can be rewound.
const PROMPT_CHECKPOINTS: usize = 1024 / CHECKPOINT_ROWS;
struct Checkpoint {
    end: usize,
    history: Vec<u8>,
}

pub struct Engine {
    draft: Option<Draft>,
    cmd: RecordedCmd,
    body: Vec<Dispatch>,
    bufs: HashMap<String, Buf>,
    embed: Embeddings,
    pos: usize,
    ctx: usize,
    history_zero: Vec<u8>,
    processed: Vec<u32>,
    // The pinned base shares KV rows with the live sequence. Save only
    // convolution state and invalidate the base before any local ring wraps.
    base: Option<Checkpoint>,
    checkpoints: Vec<Checkpoint>,
    pub next_base: Option<usize>,
    pub last_prefix: prefix_cache::PrefixReport,
}

fn validate_perm(inv: &[u8]) -> Result<()> {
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

/// Conservative GPU working set including load-time scratch.
/// `fused` decodes expert codes from the packed payload instead of expanding them.
pub fn working_set(ctx: usize, draft: bool, fused: bool) -> Result<usize> {
    ensure!(
        (1..=131072).contains(&ctx),
        "invalid Neutrino-2 context {ctx}"
    );
    // Expert matrices hold 24 * 128 * 2D * (D + D/2) weights: one u16 code per
    // four when expanded, at most two bits each in the packed bitstream.
    let weights = 24 * 128 * D * (D + D / 2);
    let experts = if fused { weights / 4 } else { weights / 2 };
    // Include 2 GiB for dense weights, scratch and the output head.
    let kv = (8 * ctx + 40 * ctx.min(1024 + BATCH)) * 4096;
    Ok(experts + kv + (2 << 30) + if draft { 512 << 20 } else { 0 })
}

impl Engine {
    pub fn new(gpu: &Gpu, path: &Path, ctx: usize) -> Result<Self> {
        Self::open(gpu, path, ctx, None)
    }
    pub fn open(gpu: &Gpu, path: &Path, ctx: usize, draft: Option<&Path>) -> Result<Self> {
        let width = if draft.is_some() { WIDTH } else { 1 };
        let budget = gpu.device_local_heap_bytes();
        let fits = |n: usize| budget == 0 || n as u64 <= budget;
        let expanded = working_set(ctx, draft.is_some(), false)?;
        let fused_ws = working_set(ctx, draft.is_some(), true)?;
        let fused_on = match std::env::var("LUNATIC_NEUTRINO_FUSED").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => !fits(expanded),
        };
        let required = if fused_on { fused_ws } else { expanded };

        let mut loader = Loader {
            file: File::open(path)?,
            index: open(path)?,
        };
        ensure!(
            fits(required),
            "Neutrino-2 needs about {} MiB ({} MiB fused), Metal recommends at most {} MiB",
            required >> 20,
            fused_ws >> 20,
            budget >> 20
        );
        let embed = Embeddings::load(&mut loader)?;
        let mut b = Builder {
            gpu,
            loader,
            bufs: HashMap::new(),
            ops: Vec::new(),
            fused: HashMap::new(),
            fused_on,
        };
        for name in [
            "cur", "blocks", "mixed", "gated", "msg", "pair", "low", "bank_out", "bank", "prelude",
            "norm", "q", "og", "k", "v", "rel", "extra", "att", "post", "mid", "scores",
        ] {
            b.alloc(name, 4 * D * BATCH)?;
        }
        for (k, n) in [
            ("rot", 2 * D * BATCH),
            ("ids", 8 * BATCH),
            ("rw", 8 * BATCH),
            ("gu", 8 * D * BATCH),
            ("dn", 8 * D * BATCH),
            ("pos", 1),
            ("logits", VOCAB * width),
            ("result", VOCAB),
            ("candidates", WINNERS * 2 * width),
        ] {
            b.alloc(k, n)?;
        }
        // Buffers use u32 words. Each route needs one u16 slot and up to D half inputs.
        let slots = (route_groups(BATCH as u32) * ROUTES) as usize;
        b.alloc("links", slots / 2)?;
        b.alloc("links_small", small_route_groups(WIDTH as u32) as usize * 4)?;
        b.alloc("packed", slots * D / 2)?;
        // Slot zero is live. Prefill and verification share the other slots.
        b.alloc("history", eagle::HIST * width.max(BATCH / CHECKPOINT_ROWS))?;

        if draft.is_some() {
            b.alloc("taps", 4 * D * BATCH)?;
        }
        let exp = b.loader.book("exp")?;
        b.weight("router_bias", 24 * 128 * 4)?;
        b.weight("side.message_input.query", 12 * 4 * D * 4)?;
        for (name, table) in [("ebook", &exp), ("vbook", &embed.book)] {
            // Convert the signed coefficients once. Every i8 is exact in
            // half precision, and the per-weight sign bits still apply later.
            let halves: Vec<u16> = table
                .iter()
                .map(|&v| f16::from_f32(v as i8 as f32).to_bits())
                .collect();
            b.put(name, bytemuck::cast_slice(&halves))?;
        }
        let mut slot = 0;
        // Replay the middle twelve layers twice. Layer six reads its saved
        // input and has no residual connection from the old current row.
        for (pass, layers) in [(0, 0..18), (1, 6..18), (2, 6..18), (0, 18..24)] {
            if pass > 0 {
                b.op(Copy, &["cur", "bank_out"], 256, 9, [0; 4])?;
                b.op(Copy, &["blocks", "bank"], 256, 9, [4608, 0, 0, 0])?;
            }
            for ip in layers {
                if pass == 0 {
                    b.layer_weights(ip)?;
                }
                b.visit(ip, pass, slot, ctx)?;
                if draft.is_some() && ip == 17 {
                    b.op(Tap, &["cur", "taps"], 256, 9, [pass as u32, 0, 0, 0])?;
                }
                slot += 1;
            }
        }
        for (name, n) in [
            ("side.final_input.query", D * 4),
            ("side.norm.weight", D * 4),
            ("head.sg", D * 4),
            ("head.Q", 81 * 4),
            ("head.t1_pay", 32768 * 1152),
            ("head.t1_sc", 32768 * 36),
            ("head.t2_pay", 65536 * 864),
            ("head.t2_sc", 65536 * 36),
            ("head.t3_al", 101696 * 2),
        ] {
            b.weight(name, n)?;
        }
        let inv = b.loader.bytes("head.inv_perm", VOCAB * 4)?;
        validate_perm(&inv)?;
        b.put("perm", &inv)?;
        b.put("head.meta", bytemuck::bytes_of(&[8u32, 0, 0, 0]))?;
        ensure!(
            b.loader
                .index
                .get("head.t3_pay")
                .context("missing head")?
                .nbytes
                == 101696 * 576,
            "invalid head size"
        );
        b.expand("head.t3_pay", "head.meta", "tail", 0, true)?;
        let mut body_len = b.ops.len();
        b.op(
            Depth,
            &["cur", "blocks", "side.final_input.query", "mixed"],
            256,
            1,
            [4, 0, 0, 0],
        )?;
        b.op(
            Rotate,
            &[
                "mixed",
                "side.norm.weight",
                "head.sg",
                "head.Q",
                "rot",
                "norm",
            ],
            256,
            9,
            [256, 0, 0, 0],
        )?;
        let draft_cmd = if let Some(path) = draft {
            // The context network consumes every prefill row, including the final normalized tap.
            b.op(Tap, &["norm", "taps"], 256, 9, [3, 0, 0, 0])?;
            let ops = b.build_draft(path)?;
            body_len = b.ops.len();
            Some(ops)
        } else {
            None
        };
        b.op(
            Nf4,
            &["head.t1_pay", "head.t1_sc", "rot", "logits"],
            192,
            1024,
            [18, 0, 0, 0],
        )?;
        b.op(
            Nf3,
            &["head.t2_pay", "head.t2_sc", "rot", "logits"],
            192,
            2048,
            [18, 0, 32768, 0],
        )?;
        b.op(
            Tail,
            &["tail", "head.t3_al", "ids", "rot", "logits", "vbook"],
            128,
            101696 / 32,
            [576, 0, 4, 98304],
        )?;
        b.matrix("head.t0_w", "norm", "logits", 58, 2304, 0, 200000, false)?;
        b.op(
            Unpermute,
            &["logits", "perm", "result", "candidates"],
            256,
            VOCAB.div_ceil(256) as u32,
            [0; 4],
        )?;
        let items = b.ops.iter().filter_map(Dispatch::decode_item).collect::<Vec<_>>();

        eprintln!(
            "Neutrino-2 Metal buffers: {} MiB",
            b.bufs.values().map(|b| b.size).sum::<u64>() >> 20
        );
        let cmd = gpu.record_items(&items)?;
        let history_zero = vec![0; eagle::HIST * 4];
        let draft = if let Some(command) = draft_cmd {
            Some(b.verifier(command)?)
        } else {
            None
        };
        b.ops.truncate(body_len);
        Ok(Self {
            draft,
            cmd,
            body: b.ops,
            bufs: b.bufs,
            embed,
            ctx,
            pos: 0,
            processed: Vec::new(),
            base: None,
            checkpoints: Vec::new(),
            next_base: None,
            last_prefix: Default::default(),
            history_zero,
        })
    }

    pub fn reset(&mut self, gpu: &Gpu) -> Result<()> {
        self.processed.clear();
        self.pos = 0;
        self.base = None;
        self.checkpoints.clear();
        // Attention never reads positions beyond the cursor. Only the causal
        // convolution state has to be cleared before starting a new sequence.
        gpu.write_buf(&self.bufs["history"], &self.history_zero)
    }

    fn forward(&mut self, gpu: &Gpu, id: u32) -> Result<()> {
        ensure!(self.pos < self.ctx, "Neutrino-2 context exhausted");
        gpu.write_buf(
            &self.bufs["cur"],
            bytemuck::cast_slice(&self.embed.get(id)?),
        )?;
        gpu.write_buf(&self.bufs["pos"], &(self.pos as u32).to_le_bytes())?;
        self.before_write(self.pos + 1);
        if let Err(err) = gpu.submit_recorded(&self.cmd) {
            self.processed.clear();
            return Err(err);
        }
        self.processed.push(id);
        self.pos += 1;
        Ok(())
    }

    // A speculative write also evicts rows, even if the tokens are rejected.
    // The local attention and draft rings have BATCH rows of extra space.
    fn before_write(&mut self, end: usize) {
        if end > 1024 + BATCH {
            self.base = None;
            self.checkpoints.retain(|c| c.end + BATCH >= end);
        }
    }

    fn checkpoint(&self, end: usize) -> Option<&Checkpoint> {
        self.checkpoints
            .iter()
            .chain(self.base.iter())
            .filter(|c| c.end <= end)
            .max_by_key(|c| c.end)
    }

    /// Restore only an exact prefix. Always leave a token for the logits.
    pub fn reusable_prefix(&self, ids: &[u32]) -> usize {
        self.restore_len(self.common_prefix(ids).min(ids.len().saturating_sub(1)))
    }

    fn common_prefix(&self, ids: &[u32]) -> usize {
        self.processed
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count()
    }

    fn restore_len(&self, common: usize) -> usize {
        if self.pos != self.processed.len() {
            return 0;
        }
        if common == self.pos {
            return self.pos;
        }
        self.checkpoint(common).map_or(0, |c| c.end)
    }

    fn save_chunk(&mut self, gpu: &Gpu, end: usize, slot: usize) -> Result<()> {
        let mut history = if self.checkpoints.len() == PROMPT_CHECKPOINTS {
            self.checkpoints.remove(0).history
        } else {
            vec![0; self.history_zero.len()]
        };
        gpu.read_buf_at(
            &self.bufs["history"],
            (slot * history.len()) as u64,
            &mut history,
        )?;
        self.checkpoints.push(Checkpoint { end, history });
        Ok(())
    }

    fn prompt(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<()> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.ctx,
            "invalid Neutrino-2 prompt length {}",
            ids.len()
        );
        cancel::check()?;

        use prefix_cache::MissReason;
        let lcp = self.common_prefix(ids);
        let cached = self.restore_len(lcp.min(ids.len() - 1));
        self.last_prefix = prefix_cache::PrefixReport {
            prompt_tokens: ids.len(),
            restored_tokens: cached,
            best_lcp_tokens: lcp,
            reason: if cached > 0 {
                MissReason::PrefixHit
            } else if self.processed.is_empty() {
                MissReason::ColdEmpty
            } else if lcp == 0 {
                MissReason::DivergedEarly
            } else {
                MissReason::AnchorGap
            },
            ..Default::default()
        };
        let base_end = self
            .next_base
            .take()
            .filter(|&n| n > cached && n < ids.len() && n <= 1024 + BATCH);
        if cached == 0 {
            self.reset(gpu)?;
        } else if cached < self.pos {
            let saved = self.checkpoint(cached).context("missing prompt history")?;
            gpu.write_buf(&self.bufs["history"], &saved.history)?;
            self.checkpoints.retain(|c| c.end <= cached);
            if self.base.as_ref().is_some_and(|c| c.end > cached) {
                self.base = None;
            }
            self.pos = cached;
        }
        self.processed.clear();
        // Pin the protocol boundary separately from the rolling checkpoints.
        if let Some(n) = base_end {
            self.prefill(gpu, &ids[cached..n], false)?;
            let mut history = vec![0; self.history_zero.len()];
            gpu.read_buf(&self.bufs["history"], &mut history)?;
            self.base = Some(Checkpoint { end: n, history });
        }
        self.prefill(gpu, &ids[self.pos..ids.len() - 1], true)?;
        self.processed.extend_from_slice(&ids[..ids.len() - 1]);
        self.forward(gpu, ids[ids.len() - 1])
    }

    fn prefill(&mut self, gpu: &Gpu, ids: &[u32], save: bool) -> Result<()> {
        let end = self.pos + ids.len();
        for chunk in ids.chunks(BATCH) {
            cancel::check()?;
            // The CPU expands independent embeddings directly into disjoint
            // rows of unified memory before submitting the GPU work.
            const ROW_BYTES: usize = 4 * D * 4;
            let embed = &self.embed;
            gpu.try_write_buf_with(&self.bufs["cur"], 0, ROW_BYTES * chunk.len(), |dst| {
                let fill = |ids: &[u32], rows: &mut [u8]| -> Result<()> {
                    for (&id, row) in ids.iter().zip(rows.chunks_exact_mut(ROW_BYTES)) {
                        row[..D * 4].copy_from_slice(bytemuck::cast_slice(&embed.get(id)?));
                    }
                    Ok(())
                };
                if chunk.len() < 64 {
                    return fill(chunk, dst);
                }
                let per_thread = chunk.len().div_ceil(8);
                std::thread::scope(|scope| {
                    let workers = chunk
                        .chunks(per_thread)
                        .zip(dst.chunks_mut(per_thread * ROW_BYTES))
                        .map(|(ids, rows)| scope.spawn(move || fill(ids, rows)))
                        .collect::<Vec<_>>();
                    for worker in workers {
                        worker
                            .join()
                            .map_err(|_| anyhow::anyhow!("embedding worker failed"))??;
                    }
                    Ok(())
                })
            })?;
            gpu.write_buf(&self.bufs["pos"], &(self.pos as u32).to_le_bytes())?;
            let n = chunk.len() as u32;
            let chunk_end = self.pos + chunk.len();
            self.before_write(chunk_end);
            // Preserve the original edit granularity inside a larger GPU batch.
            // Ignore boundaries whose KV rows will be gone by the last token.
            let keep = save
                && chunk.len() >= CHECKPOINT_ROWS
                && (end < 1024 + BATCH || end - chunk_end < BATCH);
            let interval = if keep { CHECKPOINT_ROWS as u32 } else { 0 };
            let items = self
                .body
                .iter_mut()
                .map(|d| {
                    d.set_rows(n, interval);
                    if let Some(pipe) = &d.prefill {
                        let (x, y) = match d.op {
                            Attention => (d.groups, n.div_ceil(32)),
                            Projection => (d.groups, n.div_ceil(64)),
                            // Incomplete eight-row projections write only to scratch.
                            _ => (d.groups, n.div_ceil(8)),
                        };
                        return Item::Dispatch2(pipe, bytemuck::bytes_of(&d.push), x, y, d.barrier);
                    }
                    Item::Dispatch2(
                        &d.pipe,
                        bytemuck::bytes_of(&d.push),
                        d.groups,
                        d.rows(n),
                        d.barrier,
                    )
                })
                .collect::<Vec<_>>();
            gpu.run_items(&items, 1)?;
            if keep {
                for row in (CHECKPOINT_ROWS..=chunk.len()).step_by(CHECKPOINT_ROWS) {
                    let boundary = self.pos + row;
                    if end < 1024 + BATCH || end - boundary < BATCH {
                        let slot = if row == chunk.len() {
                            0
                        } else {
                            row / CHECKPOINT_ROWS
                        };
                        self.save_chunk(gpu, boundary, slot)?;
                    }
                }
            }
            self.pos = chunk_end;
        }

        Ok(())
    }

    fn scores(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let mut out = vec![0.; VOCAB];
        gpu.read_buf(&self.bufs["result"], bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Advance the active sequence by one known token for teacher-forced comparisons.
    pub fn step_logits(&mut self, gpu: &Gpu, id: u32) -> Result<Vec<f32>> {
        self.forward(gpu, id)?;
        self.scores(gpu)
    }

    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prompt(gpu, ids)?;
        Ok((self.scores(gpu)?, self.last_prefix.restored_tokens))
    }

    pub fn generate(
        &mut self,
        gpu: &Gpu,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&crate::sample::SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<()> {
        use crate::sample::{sample_penalized, PresencePenalty, Rng};
        self.prompt(gpu, ids)?;
        if self.draft.is_some() && !sample.is_some_and(|(cfg, _)| !cfg.is_greedy_plain()) {
            let result = self.speculate(gpu, max_new, sink);
            if result.is_err() {
                // A failed command may have partially changed the convolution history.
                self.processed.clear();
                self.base = None;
                self.checkpoints.clear();
            }
            return result;
        }
        let mut winners = vec![[0u32; 2]; WINNERS];
        let mut rng = Rng::new(sample.map_or(1, |(_, seed)| seed));
        let mut presence = PresencePenalty::from_sample(sample, VOCAB);
        for n in 0..max_new {
            let tok = match sample {
                Some((cfg, _)) if !cfg.is_greedy_plain() => {
                    sample_penalized(&self.scores(gpu)?, cfg, &mut rng, &presence)
                }
                _ => {
                    gpu.read_buf(
                        &self.bufs["candidates"],
                        bytemuck::cast_slice_mut(&mut winners),
                    )?;
                    eagle::best(&winners)
                }
            };
            presence.record(tok);
            if !sink(tok) || self.pos == self.ctx || n + 1 == max_new {
                break;
            }
            self.forward(gpu, tok)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires an Apple GPU"]
    fn expert_tiles_match_scalar_products() -> Result<()> {
        let gpu = Gpu::new()?;
        let upload = |data: &[u8]| -> Result<Buf> {
            let buffer = gpu.alloc(data.len() as u64)?;
            gpu.write_buf(&buffer, data)?;
            Ok(buffer)
        };
        // One 64 by 64 projection crosses both a SIMD-group boundary and
        // a weight buffer swap. Small integers give exact dot products.
        let half = |n: i32| f16::from_f32(n as f32).to_bits();
        let lut = (0..4096 * 4)
            .map(|k| half((k * 17 + k / 13) % 31 - 15))
            .collect::<Vec<_>>();
        let x = (0..32 * 64)
            .map(|k| half((k * 7 + k / 5) % 23 - 11))
            .collect::<Vec<_>>();
        let codes = (0..64 * 16)
            .map(|k| (k * 17027 + 37) as u16)
            .collect::<Vec<_>>();
        let weights = upload(bytemuck::cast_slice(&codes))?;
        let scales = upload(bytemuck::cast_slice(&[half(1); 64]))?;
        let ids = upload(bytemuck::cast_slice(&[0u32; 32]))?;
        let input = upload(bytemuck::cast_slice(&x))?;
        let output = gpu.alloc((32 * D * 4) as u64)?;
        let book = upload(bytemuck::cast_slice(&lut))?;
        let links = gpu.alloc(64)?;
        let mut actual = vec![0f32; 32 * D];
        // Exercise the portable SIMD fallback and Apple10 NAX macro paths on Metal 4 hardware.
        for mode in [
            "",
            "#define NEUTRINO_NO_MPP 1\n",
            "#undef LUNATIC_APPLE_FAMILY\n#define LUNATIC_APPLE_FAMILY 10\n#undef LUNATIC_HAS_NAX\n#define LUNATIC_HAS_NAX 0\n",
            "#undef LUNATIC_APPLE_FAMILY\n#define LUNATIC_APPLE_FAMILY 10\n#undef LUNATIC_HAS_NAX\n#define LUNATIC_HAS_NAX 1\n",
        ] {
            let pipe = gpu.native_pipe(
                &format!("{mode}#define OP_Expert 1\n{SRC}"),
                &[&weights, &scales, &ids, &input, &output, &book, &links],
                16,
                64,
            )?;
            for count in [1, 9, 17, 25, 32] {
                let mut slots = [u16::MAX; 32];
                for (j, id) in slots[..count].iter_mut().enumerate() {
                    *id = ((j * 7 + count) % 32) as u16;
                }
                gpu.write_buf(&links, bytemuck::cast_slice(&slots))?;
                gpu.run_items(
                    &[Item::Dispatch2(
                        &pipe,
                        bytemuck::bytes_of(&[16u32, 0, 0, 0]),
                        1,
                        1,
                        true,
                    )],
                    1,
                )?;
                gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut actual))?;
                for (j, &slot) in slots[..count].iter().enumerate() {
                    for row in 0..64 {
                        let mut dot = 0.;
                        for k in 0..64 {
                            let packet = row / 32 * 128 + k / 16 * 32 + row % 32;
                            let code = codes[packet * 4 + k / 4 % 4] as usize;
                            let v = f16::from_bits(lut[(code & 4095) * 4 + k % 4]).to_f32();
                            let w = if code & (4096 << (k % 4)) == 0 { v } else { -v };
                            dot += w * f16::from_bits(x[j * 64 + k]).to_f32();
                        }
                        assert_eq!(
                            actual[slot as usize * D + row],
                            dot * (1. / 36.),
                            "count {count}, row {row}, slot {slot}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn expert_spans_are_checked_before_gpu_expansion() {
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
            raw[16 + 8 + 4 * kind] ^= 1;
            assert!(validate_experts(&raw, kind, size).is_err());
            raw[16 + 8 + 4 * kind] ^= 1;
            raw[4 * kind] = 9;
            assert!(validate_experts(&raw, kind, size).is_err());
        }
    }

    #[test]
    #[ignore = "requires an Apple GPU"]
    fn small_expert_matches_scalar_products() -> Result<()> {
        let gpu = Gpu::new()?;
        let upload = |data: &[u8]| -> Result<Buf> {
            let buffer = gpu.alloc(data.len() as u64)?;
            gpu.write_buf(&buffer, data)?;
            Ok(buffer)
        };
        let half = |n: i32| f16::from_f32(n as f32).to_bits();
        let lut = (0..4096 * 4)
            .map(|k| half((k * 17 + k / 13) % 31 - 15))
            .collect::<Vec<_>>();
        let n_h4 = 288usize;
        let x = (0..3 * 8 * n_h4 * 4)
            .map(|k| half(((k * 7 + k / 5) % 13) as i32 - 6))
            .collect::<Vec<_>>();
        let codes = (0..64 * (n_h4 * 8 / 4) * 4)
            .map(|k| (k * 17027 + 37) as u16)
            .collect::<Vec<_>>();
        let weights = upload(bytemuck::cast_slice(&codes))?;
        let scales = upload(bytemuck::cast_slice(&[half(1); 64]))?;
        let ids = upload(bytemuck::cast_slice(&[0u32; 24]))?;
        let input = upload(bytemuck::cast_slice(&x))?;
        let output = gpu.alloc((24 * D * 4) as u64)?;
        let book = upload(bytemuck::cast_slice(&lut))?;
        let links = gpu.alloc(16)?;
        let mut actual = vec![0f32; 24 * D];
        let pipe_single = gpu.native_pipe(
            &format!("#define OP_ExpertSmall 1\n#define SINGLE_TOKEN 1\n{SRC}"),
            &[&weights, &scales, &ids, &input, &output, &book],
            16,
            256,
        )?;
        gpu.run_items(
            &[Item::Dispatch2(
                &pipe_single,
                bytemuck::bytes_of(&[n_h4 as u32, 0, 0, 0]),
                2,
                1,
                true,
            )],
            1,
        )?;
        gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut actual))?;
        for row in 0..64 {
            let mut dot = 0.0f32;
            for k in 0..n_h4 * 4 {
                let k4 = k / 4;
                let code_idx = (row / 32) * (n_h4 * 8) + (row % 32) + (k4 / 4) * 32;
                let code = codes[code_idx * 4 + k4 % 4] as usize;
                let v = f16::from_bits(lut[(code & 4095) * 4 + k % 4]).to_f32();
                let w = if code & (4096 << (k % 4)) == 0 { v } else { -v };
                dot += w * f16::from_bits(x[k]).to_f32();
            }
            assert!(
                (actual[row] - dot * (1.0 / 36.0)).abs() < 1e-4,
                "single row {row}: {} vs {}",
                actual[row],
                dot * (1.0 / 36.0),
            );
        }
        let pipe = gpu.native_pipe(
            &format!("#define OP_ExpertSmall 1\n{SRC}"),
            &[&weights, &scales, &ids, &input, &output, &book, &links],
            16,
            256,
        )?;
        for count in 1..=4usize {
            let mut slots = [u32::MAX; 4];
            for (j, slot) in slots[..count].iter_mut().enumerate() {
                *slot = (j * 5 + count) as u32;
            }
            gpu.write_buf(&links, bytemuck::cast_slice(&slots))?;
            gpu.run_items(
                &[Item::Dispatch2(
                    &pipe,
                    bytemuck::bytes_of(&[n_h4 as u32, 0, 0, 0]),
                    2,
                    1,
                    true,
                )],
                1,
            )?;
            gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut actual))?;
            for &slot in &slots[..count] {
                let row_in = (slot as usize / 8) * (4 * D) + (slot as usize % 8) * (n_h4 * 4);
                for row in 0..64 {
                    let mut dot = 0.0f32;
                    for k in 0..n_h4 * 4 {
                        let k4 = k / 4;
                        let code_idx = (row / 32) * (n_h4 * 8) + (row % 32) + (k4 / 4) * 32;
                        let code = codes[code_idx * 4 + k4 % 4] as usize;
                        let v = f16::from_bits(lut[(code & 4095) * 4 + k % 4]).to_f32();
                        let w = if code & (4096 << (k % 4)) == 0 { v } else { -v };
                        dot += w * f16::from_bits(x[row_in + k]).to_f32();
                    }
                    assert!(
                        (actual[slot as usize * D + row] - dot * (1.0 / 36.0)).abs() < 1e-4,
                        "count {count} slot {slot} row {row}: {} vs {}",
                        actual[slot as usize * D + row],
                        dot * (1.0 / 36.0),
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an Apple GPU"]
    fn prefill_routes_cover_each_slot_once() -> Result<()> {
        let gpu = Gpu::new()?;
        let ids = gpu.alloc((BATCH * 8 * 4) as u64)?;
        let links = gpu.alloc((BATCH * 8 * ROUTES as usize * 2) as u64)?;
        let pipe = gpu.native_pipe(
            &format!("#define OP_LinkRoutes 1\n{SRC}"),
            &[&ids, &links],
            16,
            128,
        )?;
        // Every token uses expert zero. Rotate the other seven to exercise
        // sparse groups, partial groups and slot indices above 255.
        let experts: Vec<u32> = (0..BATCH as u32 * 8)
            .map(|i| if i % 8 == 0 { 0 } else { 1 + i % 61 })
            .collect();
        let mut actual = vec![[0u16; ROUTES as usize]; BATCH * 8];
        // Also hit the dispatch bound. Give each expert one route,
        // then give eight experts the remaining routes.
        let skewed: Vec<u32> = (0..BATCH as u32 * 8)
            .map(|i| if i < 128 { i } else { i % 8 })
            .collect();
        let check =
            |experts: &[u32], n: usize, actual: &mut [[u16; ROUTES as usize]]| -> Result<()> {
                gpu.write_buf(&ids, bytemuck::cast_slice(experts))?;
                let groups = route_groups(n as u32);
                let pc = [groups, 0, 0, n as u32];
                gpu.run_items(
                    &[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), 1, 1, true)],
                    1,
                )?;
                gpu.read_buf(&links, bytemuck::cast_slice_mut(actual))?;
                let mut seen = vec![false; n * 8];
                let mut sizes = [0usize; 128];
                for group in &actual[..groups as usize] {
                    let slots = group;
                    let len = slots.iter().take_while(|&&id| id != u16::MAX).count();
                    assert!(slots[len..].iter().all(|&id| id == u16::MAX));
                    if len == 0 {
                        continue;
                    }
                    let expert = experts[slots[0] as usize];
                    sizes[expert as usize] += 1;
                    for &id in &slots[..len] {
                        assert_eq!(experts[id as usize], expert);
                        assert!(!std::mem::replace(&mut seen[id as usize], true));
                    }
                }
                assert!(seen.into_iter().all(|hit| hit));
                for (id, count) in sizes.iter().enumerate() {
                    let routes = experts[..n * 8].iter().filter(|&&e| e == id as u32).count();
                    assert_eq!(*count, routes.div_ceil(ROUTES as usize));
                }
                Ok(())
            };
        for n in [BATCH, 1, 3, 5, 10, 31, 32, 33, 63, 64, 65, 128, 255, 511] {
            check(&experts, n, &mut actual)?;
        }
        check(&skewed, 16, &mut actual)?;
        check(&skewed, BATCH, &mut actual)
    }

    // Build packets independently from a row-major bit stream. Odd rates
    // finish with a separate 16-bit plane. Each 32-bit word is little endian.
    #[test]
    #[ignore = "requires an Apple GPU"]
    fn cyclic_tiles_match_scalar_decoder() -> Result<()> {
        let gpu = Gpu::new()?;
        let meta = gpu.alloc(16)?;
        let src = gpu.alloc(576 * 8)?;
        let dst = gpu.alloc(32 * 144 * 2)?;
        let pipe = gpu.native_pipe(
            &format!("#define OP_Expand 1\n{SRC}"),
            &[&src, &meta, &dst],
            16,
            256,
        )?;
        for rate in 4..=8usize {
            let word = |block: usize, lane: usize, part: usize| {
                ((block * 389 + lane * 173 + part * 23 + 1) as u16).wrapping_mul(12713)
            };
            let mut packed = Vec::new();
            for block in 0..9 {
                let mut start = 0;
                for width in [8, 4, 2, 1] {
                    if rate - start < width {
                        continue;
                    }
                    for lane in 0..32 {
                        for i in 0..width {
                            let part = if width == 1 { start } else { start + (i ^ 1) };
                            packed.push(word(block, lane, part));
                        }
                    }
                    start += width;
                }
            }
            gpu.write_buf(&src, bytemuck::cast_slice(&packed))?;
            gpu.write_buf(&meta, bytemuck::bytes_of(&[rate as u32, 0, 0, 0]))?;
            let pc = [1u32, 0, 1, 0];
            gpu.run_items(
                &[Item::Dispatch2(&pipe, bytemuck::bytes_of(&pc), 18, 1, true)],
                1,
            )?;
            let mut codes = vec![0u16; 32 * 144];
            gpu.read_buf(&dst, bytemuck::cast_slice_mut(&mut codes))?;
            for lane in 0..32 {
                let mut state = word(8, lane, rate - 1);
                for j in 0..144 {
                    for bit in (j * rate)..((j + 1) * rate) {
                        let w = word(j / 16, lane, bit / 16 % rate);
                        state = (state << 1) | ((w >> (15 - bit % 16)) & 1);
                    }
                    let c = trellis_code(state);
                    let expected = (c & 1023) | ((c >> 14) << 10) | ((c & 15360) << 2);
                    assert_eq!(
                        codes[(j / 4 * 32 + lane) * 4 + j % 4],
                        expected,
                        "rate {rate} lane {lane} symbol {j}"
                    );
                }
            }
        }
        Ok(())
    }

    // Fused expert decode must reproduce the products of the codes OP_Expand
    // would have produced for the same bitstream. One row group, four column tiles.
    fn fused_expert_products(gpu: &Gpu, payload: &[u8], meta: &[u8]) -> Result<[f64; 32]> {
        let upload = |data: &[u8]| -> Result<Buf> {
            let b = gpu.alloc(data.len() as u64)?;
            gpu.write_buf(&b, data)?;
            Ok(b)
        };
        let half = |n: i32| f16::from_f32(n as f32).to_bits();
        let lut = (0..4096 * 4)
            .map(|k| half((k * 17 + k / 13) % 31 - 15))
            .collect::<Vec<_>>();
        let x = (0..576 * 4)
            .map(|k| half(((k * 7 + k / 5) % 13) as i32 - 6))
            .collect::<Vec<_>>();
        let pay = upload(payload)?;
        let meta_buf = upload(meta)?;
        let codes = gpu.alloc((576 * 32 * 2) as u64)?;
        let expand = gpu.native_pipe(
            &format!("#define OP_Expand 1\n{SRC}"),
            &[&pay, &meta_buf, &codes],
            16,
            256,
        )?;
        gpu.run_items(
            &[Item::Dispatch2(
                &expand,
                bytemuck::bytes_of(&[4u32, 0, 0, 0]),
                72,
                1,
                true,
            )],
            1,
        )?;
        let mut expanded = vec![0u16; 576 * 32];
        gpu.read_buf(&codes, bytemuck::cast_slice_mut(&mut expanded))?;
        let ids = upload(bytemuck::cast_slice(&[0u32; 8]))?;
        let input = upload(bytemuck::cast_slice(&x))?;
        let output = gpu.alloc((D * 4) as u64)?;
        let book = upload(bytemuck::cast_slice(&lut))?;
        let scales = upload(bytemuck::cast_slice(&[half(1); D]))?;
        let fused = gpu.native_pipe(
            &format!(
                "#define NEUTRINO_FUSED 1\n#define OP_ExpertSmall 1\n#define SINGLE_TOKEN 1\n{SRC}"
            ),
            &[&pay, &scales, &ids, &input, &output, &book, &meta_buf],
            16,
            192,
        )?;
        gpu.run_items(
            &[Item::Dispatch2(
                &fused,
                bytemuck::bytes_of(&[576u32, 0, 0, 0]),
                1,
                1,
                true,
            )],
            1,
        )?;
        let mut actual = vec![0f32; D];
        gpu.read_buf(&output, bytemuck::cast_slice_mut(&mut actual))?;
        let mut out = [0f64; 32];
        for lane in 0..32 {
            let mut sum = 0f64;
            for a in 0..576 {
                let c = expanded[(a / 4 * 32 + lane) * 4 + a % 4];
                for m in 0..4 {
                    let v = f16::from_bits(lut[(c & 4095) as usize * 4 + m]).to_f32() as f64;
                    let w = if c & (4096 << m) == 0 { v } else { -v };
                    sum += w * f16::from_bits(x[a * 4 + m]).to_f32() as f64;
                }
            }
            let expected = sum / 36.0;
            assert!(
                (actual[lane] as f64 - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "single row {lane}: fused {} expanded {expected}",
                actual[lane]
            );
            out[lane] = expected;
        }
        // Verify fused EAGLE3 small_routes (2 routes) and fused prefill OP_Expert
        // (including Apple10+NAX) against the same expanded reference.
        let small = upload(bytemuck::bytes_of(&[0u32, 1, u32::MAX, u32::MAX]))?;
        let out2 = gpu.alloc((2 * D * 4) as u64)?;
        let verify_pipe = gpu.native_pipe(
            &format!("#define NEUTRINO_FUSED 1\n#define OP_ExpertSmall 1\n{SRC}"),
            &[&pay, &scales, &ids, &input, &out2, &book, &small, &meta_buf],
            16,
            192,
        )?;
        gpu.run_items(
            &[Item::Dispatch2(
                &verify_pipe,
                bytemuck::bytes_of(&[576u32, 0, 0, 0]),
                1,
                1,
                true,
            )],
            1,
        )?;
        let mut got2 = vec![0f32; 2 * D];
        gpu.read_buf(&out2, bytemuck::cast_slice_mut(&mut got2))?;
        for lane in 0..32 {
            let expected = out[lane];
            assert!(
                (got2[lane] as f64 - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "verify row {lane}: fused {} expanded {expected}",
                got2[lane]
            );
        }
        // Prefill OP_Expert needs 2 row-groups (64 cols) because each threadgroup has 2 SIMD groups.
        let mut links_arr = [u16::MAX; 32];
        for (j, slot) in links_arr[..24].iter_mut().enumerate() {
            *slot = j as u16;
        }
        let links_buf = upload(bytemuck::cast_slice(&links_arr))?;
        let mut x32 = vec![0u16; 32 * 576 * 4];
        x32[..576 * 4].copy_from_slice(&x);
        let x32_buf = upload(bytemuck::cast_slice(&x32))?;
        let out32 = gpu.alloc((32 * D * 4) as u64)?;
        // Pad pay to 2 row-groups if the caller passed only 1 row-group.
        let pay2 = if payload.len() < 2 * 4 * 576 * 8 {
            let mut padded = payload.to_vec();
            padded.resize(2 * 4 * 576 * 8, 0);
            upload(&padded)?
        } else {
            upload(payload)?
        };
        for mode in [
            "",
            "#define NEUTRINO_NO_MPP 1\n",
            "#undef LUNATIC_APPLE_FAMILY\n#define LUNATIC_APPLE_FAMILY 10\n#undef LUNATIC_HAS_NAX\n#define LUNATIC_HAS_NAX 0\n",
            "#undef LUNATIC_APPLE_FAMILY\n#define LUNATIC_APPLE_FAMILY 10\n#undef LUNATIC_HAS_NAX\n#define LUNATIC_HAS_NAX 1\n",
        ] {
            let pf_pipe = gpu.native_pipe(
                &format!(
                    "{mode}#define NEUTRINO_FUSED 1\n#define OP_Expert 1\n#define PROMPT_BATCH 512\n#define CONV_ROWS 16u\n{SRC}"
                ),
                &[&pay2, &scales, &ids, &x32_buf, &out32, &book, &links_buf, &meta_buf],
                16,
                64,
            )?;
            gpu.run_items(
                &[Item::Dispatch2(
                    &pf_pipe,
                    bytemuck::bytes_of(&[576u32, 0, 0, 0]),
                    1,
                    1,
                    true,
                )],
                1,
            )?;
            let mut got32 = vec![0f32; 32 * D];
            gpu.read_buf(&out32, bytemuck::cast_slice_mut(&mut got32))?;
            for lane in 0..32 {
                let expected = out[lane];
                assert!(
                    (got32[lane] as f64 - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                    "prefill mode {mode:?} row {lane}: fused {} expanded {expected}",
                    got32[lane]
                );
            }
        }
        Ok(out)
    }

    #[test]
    #[ignore = "requires an Apple GPU"]
    fn dispatch_overhead_per_op() -> Result<()> {
        let gpu = Gpu::new()?;
        let a = gpu.alloc(16384)?;
        let b = gpu.alloc(16384)?;
        let pipe = gpu.native_pipe(
            &format!("#define OP_Copy 1\n{SRC}"),
            &[&a, &b],
            16,
            256,
        )?;
        for n in [1u32, 48, 216, 496, 1391, 1487] {
            // Each item is one threadgroup doing a 256-float copy.
            let items: Vec<Item> = (0..n)
                .map(|_| Item::Dispatch2(&pipe, bytemuck::bytes_of(&[0u32, 0, 0, 0]), 1, 1, true))
                .collect();
            let cmd = gpu.record_items(&items)?;
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                gpu.submit_recorded(&cmd)?;
                best = best.min(t.elapsed().as_secs_f64());
            }
            eprintln!("{n:5} dispatches {:7.3} ms  {:6.2} us each", best * 1e3, best * 1e6 / n as f64);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires NEUTRINO_MODEL_DIR and an Apple GPU"]
    fn profile_decode_split() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("NEUTRINO_MODEL_DIR")?);
        let gpu = Gpu::new()?;
        let engine = Engine::open(&gpu, &dir.join("neutrino-2-mac.weights"), 4096, None)?;
        let mut by_op: std::collections::BTreeMap<String, usize> = Default::default();
        for d in &engine.body {
            *by_op.entry(format!("{:?}", d.op)).or_default() += 1;
        }
        eprintln!(
            "dispatches per token: {} {by_op:?}",
            engine.body.len()
        );
        let time = |pred: &dyn Fn(Kernel) -> bool, label: &str| -> Result<()> {
            let items: Vec<Item> = engine
                .body
                .iter()
                .filter(|d| pred(d.op))
                .filter_map(|d| d.decode_item())
                .collect();
            let n = items.len();
            let cmd = gpu.record_items(&items)?;
            let mut best = f64::MAX;
            for _ in 0..5 {
                let l = std::time::Instant::now();
                let s = gpu.submit_recorded(&cmd)?;
                best = best.min(l.elapsed().as_secs_f64()).min(s.max(1e-9));
            }
            eprintln!(
                "{label:28} {n:5} items  {:6.2} ms",
                best * 1000.0
            );
            Ok(())
        };
        time(&|_| true, "all")?;
        time(&|op| op == Expert, "Expert only")?;
        time(&|op| op != Expert, "everything but Expert")?;
        time(&|op| matches!(op, Expert | Gather), "Expert + Gather")?;
        time(&|op| matches!(op, Dense | DenseFloat | Projection | Nf4 | Nf3), "matrix ops")?;
        time(&|op| op == Attention, "Attention only")?;
        time(&|op| matches!(op, Depth | Rotate | RotateOutput), "Depth/Rotate")?;
        time(&|op| matches!(op, Correction | MessageGate | NormalizePair | Residual), "elementwise")?;
        Ok(())
    }

    #[test]
    #[ignore = "requires an Apple GPU"]
    fn fused_expert_matches_expanded_codes() -> Result<()> {
        let gpu = Gpu::new()?;
        for rate in 4..=8usize {
            let word = |tile: usize, block: usize, lane: usize, part: usize| {
                ((tile * 57 + block * 389 + lane * 173 + part * 23 + 1) as u16).wrapping_mul(12713)
            };
            let mut packed = Vec::new();
            for tile in 0..4 {
                for block in 0..9 {
                    let mut start = 0;
                    for width in [8, 4, 2, 1] {
                        if rate - start < width {
                            continue;
                        }
                        for lane in 0..32 {
                            for i in 0..width {
                                let part = if width == 1 { start } else { start + (i ^ 1) };
                                packed.push(word(tile, block, lane, part));
                            }
                        }
                        start += width;
                    }
                }
            }
            fused_expert_products(&gpu, bytemuck::cast_slice(&packed), bytemuck::bytes_of(&[rate as u32, 0, 0, 0]))?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires NEUTRINO_MODEL_DIR and an Apple GPU"]
    fn fused_expert_matches_expanded_codes_on_checkpoint() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("NEUTRINO_MODEL_DIR")?);
        let path = dir.join("neutrino-2-mac.weights");
        let gpu = Gpu::new()?;
        let mut loader = Loader {
            file: File::open(&path)?,
            index: open(&path)?,
        };
        let meta = loader.bytes("L00.moe.meta", 128 * 16)?;
        let size = loader.index["L00.moe.gu_pay"].nbytes as usize;
        let payload = loader.bytes("L00.moe.gu_pay", size)?;
        fused_expert_products(&gpu, &payload, &meta)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires an Apple GPU"]
    fn fa2_matches_reference_attention() -> Result<()> {
        let gpu = Gpu::new()?;
        let upload = |data: &[u8]| -> Result<Buf> {
            let b = gpu.alloc(data.len() as u64)?;
            gpu.write_buf(&b, data)?;
            Ok(b)
        };
        let n_max = 73usize;
        let stride = 4 * D;
        let val = |i: usize, s: f32| (((i * 2654435761usize >> 20) & 255) as f32 - 127.5) * s;
        let q_data: Vec<f32> = (0..n_max * stride).map(|i| val(i, 0.01)).collect();
        let rel_data: Vec<f32> = (0..n_max * stride).map(|i| val(i + 7, 0.01)).collect();
        let gate_data: Vec<f32> = (0..n_max * stride).map(|i| val(i + 13, 0.02)).collect();
        let extra_data: Vec<f32> = (0..n_max * stride).map(|i| val(i + 19, 0.005)).collect();
        let qs_data: Vec<f32> = (0..3072).map(|i| 0.5 + (i % 17) as f32 * 0.05).collect();
        let rs_data: Vec<f32> = (0..384).map(|i| 0.5 + (i % 11) as f32 * 0.05).collect();
        let rp_data: Vec<f32> = (0..16 * 1024).map(|i| val(i + 29, 0.002)).collect();
        let q = upload(bytemuck::cast_slice(&q_data))?;
        let rel = upload(bytemuck::cast_slice(&rel_data))?;
        let gate = upload(bytemuck::cast_slice(&gate_data))?;
        let extra = upload(bytemuck::cast_slice(&extra_data))?;
        let qs = upload(bytemuck::cast_slice(&qs_data))?;
        let rs = upload(bytemuck::cast_slice(&rs_data))?;
        let rp = upload(bytemuck::cast_slice(&rp_data))?;
        let pos_buf = gpu.alloc(4)?;
        let y_ref = gpu.alloc((n_max * stride * 4) as u64)?;
        let y_fa2 = gpu.alloc((n_max * stride * 4) as u64)?;

        for (ring, is_global, pos, n) in [
            (1024 + BATCH, 0u32, 0u32, 73u32),
            (1024 + BATCH, 0u32, 1600u32, 64u32),
            (10240, 1u32, 0u32, 73u32),
            (10240, 1u32, 9000u32, 64u32),
        ] {
            let kv_data: Vec<u16> = (0..ring * 2048)
                .map(|i| f16::from_f32(val(i + 37, 0.005)).to_bits())
                .collect();
            let cache = upload(bytemuck::cast_slice(&kv_data))?;
            gpu.write_buf(&pos_buf, &pos.to_le_bytes())?;
            let p_ref = gpu.native_pipe(
                &format!("#define OP_Attention 1\n{SRC}"),
                &[&q, &rel, &gate, &extra, &qs, &rs, &rp, &cache, &pos_buf, &y_ref],
                16,
                128,
            )?;
            let p_fa2 = gpu.native_pipe(
                &format!("#define OP_AttentionPrefill 1\n{SRC}"),
                &[&q, &rel, &gate, &extra, &qs, &rs, &rp, &cache, &pos_buf, &y_fa2],
                16,
                256,
            )?;
            let pc = [ring as u32, is_global, 0, n];
            gpu.run_items(
                &[
                    Item::Dispatch2(&p_ref, bytemuck::bytes_of(&pc), 24, n, true),
                    Item::Dispatch2(&p_fa2, bytemuck::bytes_of(&pc), 24, n.div_ceil(32), true),
                ],
                1,
            )?;
            let mut ref_out = vec![0f32; n as usize * stride];
            let mut fa2_out = vec![0f32; n as usize * stride];
            gpu.read_buf(&y_ref, bytemuck::cast_slice_mut(&mut ref_out))?;
            gpu.read_buf(&y_fa2, bytemuck::cast_slice_mut(&mut fa2_out))?;
            let mut max_diff = 0.0f32;
            for r in 0..n as usize {
                for j in 0..3072 {
                    let idx = r * stride + j;
                    max_diff = max_diff.max((ref_out[idx] - fa2_out[idx]).abs());
                }
            }
            assert!(
                max_diff < 1e-3,
                "ring={ring} global={is_global} pos={pos} n={n} max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires NEUTRINO_MODEL_DIR and Apple silicon"]
    fn prefill_matches_split_batches_and_single_head_attention() -> Result<()> {
        let path = std::env::var("NEUTRINO_MODEL_DIR")?;
        let gpu = Gpu::new()?;
        let mut engine = Engine::new(&gpu, &Path::new(&path).join("neutrino-2-mac.weights"), 1152)?;
        // Use a full chunk and a partial chunk. Keep all other kernels,
        // projection widths and token positions identical on replay.
        let ids = (0..(BATCH as u32 + 89))
            .map(|i| (i * 919) % 199998)
            .collect::<Vec<_>>();
        let (packed, _) = engine.eval_logits(&gpu, &ids)?;
        engine.reset(&gpu)?;
        // Start with tiny batches so the last three convolution taps straddle
        // a batch boundary. Then exercise the checkpoint and ring offsets.
        engine.prefill(&gpu, &ids[..1], false)?;
        engine.prefill(&gpu, &ids[1..3], false)?;
        engine.prefill(&gpu, &ids[3..6], false)?;
        for chunk in ids[6..ids.len() - 1].chunks(CHECKPOINT_ROWS) {
            engine.prefill(&gpu, chunk, false)?;
        }
        engine.forward(&gpu, *ids.last().unwrap())?;
        assert!(packed == engine.scores(&gpu)?, "batch width changed logits");
        engine.reset(&gpu)?;
        for dispatch in &mut engine.body {
            if dispatch.op == Attention {
                assert!(dispatch.prefill.take().is_some());
            }
        }
        let (single, reused) = engine.eval_logits(&gpu, &ids)?;
        assert_eq!(reused, 0);
        let fa2_diff = packed
            .iter()
            .zip(&single)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(crate::sample::argmax(&packed), crate::sample::argmax(&single));
        assert!(fa2_diff < 0.1, "FA2 attention drifted: {fa2_diff}");
        engine.reset(&gpu)?;
        for dispatch in &mut engine.body {
            if dispatch.op == Projection {
                assert!(dispatch.prefill.take().is_some());
            }
        }
        let (small, _) = engine.eval_logits(&gpu, &ids)?;
        let nf4_diff = packed
            .iter()
            .zip(&small)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(crate::sample::argmax(&small), crate::sample::argmax(&packed));
        assert!(nf4_diff < 0.1, "NF4 projection tile drifted from MPP: {nf4_diff}");
        Ok(())
    }

    #[test]
    #[ignore = "requires NEUTRINO_MODEL_DIR and Apple silicon"]
    fn prompt_batching_and_cache_are_causal() -> Result<()> {
        use crate::sample::argmax;
        let path = std::env::var("NEUTRINO_MODEL_DIR")?;
        let gpu = Gpu::new()?;
        let mut engine = Engine::new(&gpu, &Path::new(&path).join("neutrino-2-mac.weights"), 1664)?;
        assert!(engine.eval_logits(&gpu, &[]).is_err());
        assert!(engine.eval_logits(&gpu, &[VOCAB as u32]).is_err());
        assert!(engine.eval_logits(&gpu, &[0; 1665]).is_err());

        // Cross both a prefill chunk boundary and the sliding attention ring.
        let mut ids = (0..1612).map(|i| (i * 193) % 199998).collect::<Vec<_>>();
        engine.next_base = Some(27);
        let (original, _) = engine.eval_logits(&gpu, &ids[..58])?;
        let (restored, hit) = engine.eval_logits(&gpu, &ids[..58])?;
        assert_eq!(hit, 27);
        assert_eq!(original, restored);
        let mut changed = ids[..58].to_vec();
        changed[0] += 1;
        assert_eq!(engine.reusable_prefix(&changed), 0);
        engine.reset(&gpu)?;
        engine.next_base = Some(27);
        let (cold, hit) = engine.eval_logits(&gpu, &ids)?;
        assert_eq!(hit, 0);
        // A 1,612-token prompt has evicted the system prefix but its last
        // complete chunk still has all 1,024 local attention rows.
        let boundary = 27 + 3 * BATCH;
        assert_eq!(engine.reusable_prefix(&ids), boundary);
        let mut edited = ids.clone();
        edited[boundary] += 1;
        let (resumed, hit) = engine.eval_logits(&gpu, &edited)?;
        assert_eq!(hit, boundary);
        engine.reset(&gpu)?;
        engine.next_base = Some(27);
        let (fresh_edit, _) = engine.eval_logits(&gpu, &edited)?;
        assert_eq!(resumed, fresh_edit);
        let (replayed, _) = engine.eval_logits(&gpu, &ids)?;
        assert_eq!(cold, replayed);
        assert_eq!(engine.reusable_prefix(&ids[..58]), 0);
        assert!(cold.iter().all(|v| v.is_finite()));
        let next = argmax(&cold);
        let mut greedy = vec![];
        engine.generate(&gpu, &ids, 4, None, &mut |id| {
            greedy.push(id);
            false
        })?;
        assert_eq!(greedy, [next]);
        ids.push(next);
        let (warm, hit) = engine.eval_logits(&gpu, &ids)?;
        assert_eq!(hit, 1612);
        engine.reset(&gpu)?;
        let (fresh, hit) = engine.eval_logits(&gpu, &ids)?;
        assert_eq!(hit, 0);
        assert_eq!(argmax(&warm), argmax(&fresh));
        let wf_diff = warm.iter().zip(fresh).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(wf_diff < 0.05, "warm vs fresh logit diff: {wf_diff}");
        engine.reset(&gpu)?;
        engine.next_base = Some(27);
        let _ = engine.eval_logits(&gpu, &ids[..400])?;
        assert_eq!(engine.checkpoints.len(), 5);
        let oldest = 27 + CHECKPOINT_ROWS;
        assert_eq!(engine.reusable_prefix(&ids[..oldest]), 27);
        assert_eq!(engine.reusable_prefix(&ids[..oldest + 1]), oldest);
        // Restore from the partial batch, each interior snapshot, and
        // the live state captured at the end of the first batch.
        for slot in (1..=5).rev() {
            let at = 27 + slot * CHECKPOINT_ROWS;
            let mut fork = ids[..400].to_vec();
            fork[at] += 1;
            let (reused, restored) = engine.eval_logits(&gpu, &fork)?;
            assert_eq!(restored, at);
            assert_eq!(engine.reusable_prefix(&ids[..400]), restored);
            engine.reset(&gpu)?;
            engine.next_base = Some(27);
            let (fresh, hit) = engine.eval_logits(&gpu, &fork)?;
            assert_eq!(hit, 0);
            assert!(reused == fresh, "restoring row {at} changed logits");
            engine.reset(&gpu)?;
            engine.next_base = Some(27);
            let _ = engine.eval_logits(&gpu, &ids[..400])?;
        }
        engine.reset(&gpu)?;
        let _ = engine.eval_logits(&gpu, &ids[..1025])?;
        assert_eq!(engine.checkpoints.len(), PROMPT_CHECKPOINTS);
        engine.before_write(1024 + BATCH);
        assert_eq!(engine.reusable_prefix(&ids[..100]), CHECKPOINT_ROWS);
        engine.before_write(1024 + BATCH + 1);
        assert_eq!(engine.reusable_prefix(&ids[..100]), 0);
        assert!(engine.checkpoints.is_empty());
        ids[10] += 1;
        ids.push(0);
        assert_eq!(engine.reusable_prefix(&ids), 0);
        Ok(())
    }

    #[test]
    fn perm_validation_rejects_oob_and_duplicates() {
        let mut perm: Vec<u32> = (0..VOCAB as u32).collect();
        assert!(validate_perm(bytemuck::cast_slice(&perm)).is_ok());

        perm[VOCAB - 1] = VOCAB as u32;
        assert!(validate_perm(bytemuck::cast_slice(&perm)).is_err());

        perm[VOCAB - 1] = 0;
        assert!(validate_perm(bytemuck::cast_slice(&perm)).is_err());

        assert!(validate_perm(bytemuck::cast_slice(&perm[..VOCAB - 1])).is_err());
    }

    #[test]
    #[ignore = "requires an Apple GPU"]
    fn greedy_verify_matches_softcap_tiebreak() -> Result<()> {
        let gpu = Gpu::new()?;
        let logits = gpu.alloc((VOCAB * 4) as u64)?;
        let perm = gpu.alloc((VOCAB * 4) as u64)?;
        let result = gpu.alloc((VOCAB * 4) as u64)?;
        let candidates = gpu.alloc((WINNERS * 2 * 4) as u64)?;
        let plain = gpu.native_pipe(
            &format!("#define OP_Unpermute 1\n{SRC}"),
            &[&logits, &perm, &result, &candidates],
            4,
            256,
        )?;
        let verify = gpu.native_pipe(
            &format!("#define OP_Unpermute 1\n#define GREEDY_VERIFY 1\n{SRC}"),
            &[&logits, &perm, &result, &candidates],
            4,
            256,
        )?;
        let mut h_logits = vec![0.0f32; VOCAB];
        h_logits[10] = 300.0;
        h_logits[42] = 330.0;
        let h_perm: Vec<u32> = (0..VOCAB as u32).collect();
        gpu.write_buf(&logits, bytemuck::cast_slice(&h_logits))?;
        gpu.write_buf(&perm, bytemuck::cast_slice(&h_perm))?;
        gpu.write_buf(&result, bytemuck::cast_slice(&vec![-123.0f32; VOCAB]))?;
        let groups = VOCAB.div_ceil(256) as u32;
        let pc = [0u32; 4];

        let mut verify_cand = vec![[0u32; 2]; WINNERS];
        gpu.run_items(
            &[Item::Dispatch2(&verify, bytemuck::bytes_of(&pc), groups, 1, true)],
            1,
        )?;
        gpu.read_buf(&candidates, bytemuck::cast_slice_mut(&mut verify_cand))?;
        let mut sentinel = [0.0f32; 1];
        gpu.read_buf_at(&result, (10 * 4) as u64, bytemuck::cast_slice_mut(&mut sentinel))?;
        assert_eq!(sentinel[0], -123.0);

        let mut plain_cand = vec![[0u32; 2]; WINNERS];
        gpu.run_items(
            &[Item::Dispatch2(&plain, bytemuck::bytes_of(&pc), groups, 1, true)],
            1,
        )?;
        gpu.read_buf(&candidates, bytemuck::cast_slice_mut(&mut plain_cand))?;

        assert_eq!(eagle::best(&plain_cand), 10);
        assert_eq!(eagle::best(&verify_cand), 10);
        Ok(())
    }

    #[test]
    #[ignore = "requires NEUTRINO_MODEL_DIR and Apple silicon"]
    fn cancelled_prefill_aborts_and_leaves_engine_usable() -> Result<()> {
        let path = std::env::var("NEUTRINO_MODEL_DIR")?;
        let gpu = Gpu::new()?;
        let mut engine = Engine::new(&gpu, &Path::new(&path).join("neutrino-2-mac.weights"), 1024)?;
        let err = {
            let _guard = cancel::scope(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)));
            engine.eval_logits(&gpu, &[1, 2, 3]).unwrap_err()
        };
        assert!(
            err.to_string().contains("generation cancelled"),
            "unexpected error: {err:#}"
        );
        let (logits, cached) = engine.eval_logits(&gpu, &[1, 2, 3])?;
        assert_eq!(cached, 0);
        assert!(logits.iter().all(|v| v.is_finite()));
        Ok(())
    }
}
