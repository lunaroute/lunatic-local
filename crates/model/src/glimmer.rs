//! Muse Glimmer 1.5 text decoder. Metal reads mixed quantized and floating-point matrices directly from GGUF.
use crate::sample::{self, Rng, SampleCfg};
use anyhow::{ensure, Context, Result};
use gguf::Gguf;
use std::sync::Arc;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

pub const CHUNK: u32 = 64;
const WINDOW: u32 = 2048;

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
mod dflash;
use dflash::Draft;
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
    let kv = (13 * u64::from(ctx) + 39 * u64::from(ctx.min(2048 + CHUNK))) * 1024;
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

struct Step {
    pipe: Pipe,
    tiled: Option<[Pipe; 4]>,
    params: [u32; 8],
    op: u32,
    barrier: bool,
}

impl Step {
    fn item(&self, n: u32) -> Item<'_> {
        let [k, m, ..] = self.params;
        let mut x;
        let mut y = 1;
        let mut pipe = &self.pipe;
        match self.op {
            0 => {
                x = m.div_ceil(8);
                if n > 1 || self.params[3] == 30 {
                    if let Some(p) = &self.tiled {
                        if n <= 2 && self.params[3] != 30 {
                            // The decode kernel can process one independent row per grid Y.
                            y = n;
                        } else {
                            let (idx, rows) = match n {
                                1..=8 => (0, 16),
                                9..=16 => (1, 32),
                                17..=32 => (2, 32),
                                _ => (3, 64),
                            };
                            pipe = &p[idx];
                            x = m / rows;
                        }
                    }
                }
            }
            1 | 7 | 11 => x = n,
            2 | 9 => {
                x = k + m;
                y = n;
            }
            3 => {
                x = k;
                y = n;
            }
            4 | 8 => x = (k * n).div_ceil(1024),
            _ => unreachable!(),
        }
        Item::Dispatch2(pipe, bytemuck::cast_slice(&self.params), x, y, self.barrier)
    }
}

fn pipeline(gpu: &Gpu, op: u32, ty: u32, bufs: &[&Buf]) -> Result<Pipe> {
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
    let src =
        format!("#define OP {op}\n#define QTYPE {ty}\n#define BLOCK_BYTES {bytes}\n{grid}\n{MSL}");
    gpu.native_pipe(
        &src,
        bufs,
        32,
        [
            if matches!(ty, 11 | 16..=18 | 21..=22) {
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
            32,
            256,
            32,
        ][op as usize],
    )
}

struct Plan<'a> {
    gpu: &'a Gpu,
    g: &'a Gguf,
    buffers: Vec<Buf>,
    steps: Vec<Step>,
}

impl Plan<'_> {
    fn alloc(&mut self, floats: u32) -> Result<usize> {
        self.buffers.push(self.gpu.alloc(4 * floats as u64)?);
        Ok(self.buffers.len() - 1)
    }
    fn weight(&mut self, name: &str, shape: &[u64]) -> Result<(usize, u32)> {
        let (offset, ty) = check_tensor(self.g, name, shape)?;
        let (map, _) = self.g.primary_mapping();
        let bytes = self.g.tensor_bytes(name)?;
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
        Ok((self.buffers.len() - 1, ty))
    }
    fn add(&mut self, op: u32, ids: &[usize], params: [u32; 8], barrier: bool) -> Result<()> {
        let mut refs: Vec<_> = ids.iter().map(|&i| &self.buffers[i]).collect();
        refs.push(&self.buffers[0]); // dynamic frame
                                     // The window word is unused for projections; carry the GGML type there.
        let ty = if op == 0 { params[3] } else { 0 };
        let pipe = pipeline(self.gpu, op, ty, &refs)?;
        let tiled = if op == 0 && params[2] == 0 {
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
            tiled,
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
        self.add(0, &[w, x, y], [k, m, 0, ty, 0, 0, 0, 0], barrier)
    }
}

fn check_tensor(g: &Gguf, name: &str, shape: &[u64]) -> Result<(usize, u32)> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing {name}"))?;
    let supported = if g.meta.get_str("general.architecture") == Some("dflash") {
        t.ty_raw
            == if shape.len() != 2 {
                0
            } else if name.contains("conv_proj") || name.starts_with("selector_") {
                30
            } else {
                12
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

pub struct Glimmer {
    decode: Vec<RecordedCmd>,
    submission_steps: usize,
    steps: Vec<Step>,
    buffers: Vec<Buf>,
    // Both mappings must outlive the no-copy Metal imports.
    draft: Option<Draft>,
    mapping: Arc<memmap2::Mmap>,
    emb: usize,
    emb_type: quant::Canonical,
    logits: Vec<f32>,
    hidden: usize,
    eps: f32,
    ctx: usize,
    history: Vec<u32>,
    // Earliest live local KV entry. A rewind cannot resurrect evicted keys.
    oldest: usize,
}

impl Glimmer {
    pub fn new(g: &Gguf, gpu: &Gpu, ctx: u32) -> Result<Self> {
        Self::build(g, gpu, ctx, None)
    }
    fn build(g: &Gguf, gpu: &Gpu, ctx: u32, draft: Option<(&Gguf, usize)>) -> Result<Self> {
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
        let (emb, ty) = check_tensor(g, "token_embd.weight", &[h as u64, vocab as u64])?;
        let emb_type = gguf::GgufType::from_u32(ty)
            .and_then(quant::Canonical::from_ggml)
            .context("invalid embedding type")?;
        let mut p = Plan {
            gpu,
            g,
            buffers: vec![],
            steps: vec![],
        };
        p.alloc(2)?; // frame
        let x = p.alloc(h * CHUNK)?;
        let logits = p.alloc(
            vocab
                * match draft {
                    Some((_, usize::MAX)) => CHUNK, // adaptive prompt-copy verification
                    Some(_) => 16,
                    None => 1,
                },
        )?;
        let taps = if draft.is_some() {
            Some(p.alloc(h * 5 * CHUNK)?)
        } else {
            None
        };
        let norm = p.alloc(h * CHUNK)?;
        let proj = p.alloc(h * CHUNK)?;
        let qd = heads * 128;
        let kd = kv * 128;
        let q = p.alloc(qd * CHUNK)?;
        let k = p.alloc(kd * CHUNK)?;
        let v = p.alloc(kd * CHUNK)?;
        let gate = p.alloc(qd * CHUNK)?;
        let att = p.alloc(qd * CHUNK)?;
        let a = p.alloc(ff * CHUNK)?;
        let b = p.alloc(ff * CHUNK)?;
        let (head, ty) = p.weight("output.weight", &[h as u64, vocab as u64])?;
        ensure!(
            !matches!(ty, 11 | 16..=18 | 21..=22) || vocab % 4 == 0,
            "Q3_K/IQ2/IQ3 head requires four-row alignment"
        );
        let streaming =
            !gpu.has_metal4() && g.primary_mapping().0.len() as u64 > gpu.device_local_heap_bytes();
        let mut blocks = Vec::new();
        let mut order: Vec<_> = pattern.into_iter().enumerate().collect();
        if streaming {
            // Keep the 1 GiB head resident as KV allocations grow. Bit-reversed
            // import order spreads the last (unpinned) layers across passes,
            // so wiring their pages can overlap the preceding GPU work.
            gpu.note_buf_hotness(&[(&p.buffers[head], 64)], 0);
            order.sort_by_key(|(i, _)| i.reverse_bits());
        }
        for (i, local) in order {
            let name = |key: &str| format!("blk.{i}.{key}.weight");
            let win = if local { window } else { 0 };
            // Preserve the oldest key needed by the first query while writing a whole chunk.
            let ring = if local { ctx.min(window + CHUNK) } else { ctx };
            let cache = p.alloc(ring * kd)?; // half K + half V
            let params = [heads, kv, ring, win, eps.to_bits(), theta.to_bits(), 0, 0];
            p.norm(&name("attn_norm"), x, norm, h, eps, false)?;
            p.linear(&name("attn_q"), norm, q, h, qd, true)?;
            p.linear(&name("attn_k"), norm, k, h, kd, false)?;
            p.linear(&name("attn_v"), norm, v, h, kd, false)?;
            p.linear(&name("attn_gate"), norm, gate, h, qd, false)?;
            let (qw, _) = p.weight(&name("attn_q_norm"), &[128])?;
            let (kw, _) = p.weight(&name("attn_k_norm"), &[128])?;
            p.add(2, &[q, k, v, qw, kw, cache], params, true)?;
            p.add(3, &[q, cache, gate, att], params, true)?;
            p.linear(&name("attn_output"), att, proj, qd, h, true)?;
            p.norm(&name("post_attention_norm"), proj, x, h, 1e-8, true)?;
            p.norm(&name("ffn_norm"), x, norm, h, eps, false)?;
            p.linear(&name("ffn_gate"), norm, a, h, ff, true)?;
            p.linear(&name("ffn_up"), norm, b, h, ff, false)?;
            p.add(4, &[a, b], [ff, 0, 0, 0, 0, 0, 0, 0], true)?;
            p.linear(&name("ffn_down"), a, proj, ff, h, true)?;
            if let Some((dst, tap)) = taps.zip(dflash::TAPS.iter().position(|&l| l == i + 1)) {
                let (w, _) = p.weight(&name("post_ffw_norm"), &[h as u64])?;
                p.add(
                    7,
                    &[proj, w, x, dst],
                    [h, 1, tap as u32, 0, 1e-8f32.to_bits(), 0, 0, 0],
                    true,
                )?;
            } else {
                p.norm(&name("post_ffw_norm"), proj, x, h, 1e-8, true)?;
            }
            blocks.push((i, std::mem::take(&mut p.steps)));
        }
        blocks.sort_by_key(|(i, _)| *i);
        p.steps = blocks.into_iter().flat_map(|(_, steps)| steps).collect();
        p.norm("output_norm.weight", x, norm, h, eps, false)?;
        p.add(
            0,
            &[head, norm, logits],
            [h, vocab, 1, ty, 0, 0, scale.to_bits(), cap.to_bits()],
            true,
        )?;
        let draft = if let Some((dg, n)) = draft {
            ensure!(
                h == 6656 && vocab == 202048,
                "DFlash requires Glimmer 1.5 30B"
            );
            let steps = std::mem::take(&mut p.steps);
            p.g = dg;
            let d = Draft::build(
                &mut p,
                ctx,
                n,
                taps.unwrap(),
                norm,
                head,
                steps.last().unwrap().params,
            )?;
            p.steps = steps;
            Some(d)
        } else {
            None
        };
        // Metal 4 binds raw addresses. Unlike Metal 3's setBuffer calls, those
        // cannot safely reference imports outside the device residency set.
        let missing = gpu.nonresident_import_bytes();
        if gpu.has_metal4() {
            ensure!(missing == 0, "Glimmer: {} MiB outside Metal 4 residency; reduce context or try LUNATIC_METAL4=0 for native Metal 3 buffer binding", missing.div_ceil(1 << 20));
        }
        // Four layers per pass when at most a quarter of the layers are
        // transient. For heavier oversubscription limit each pass to one.
        let steps_per_layer = (p.steps.len() - 2) / layers as usize;
        let submission_steps = if missing == 0 {
            p.steps.len()
        } else if missing <= (2560 << 20) {
            4 * steps_per_layer
        } else {
            steps_per_layer
        };
        let decode = p
            .steps
            .chunks(submission_steps)
            .map(|batch| gpu.record_items(&batch.iter().map(|s| s.item(1)).collect::<Vec<_>>()))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            draft,
            decode,
            submission_steps,
            steps: p.steps,
            buffers: p.buffers,
            mapping: g.primary_mapping().0,
            emb,
            emb_type,
            logits: vec![0.; vocab as usize],
            hidden: h as usize,
            eps,
            ctx: ctx as usize,
            history: vec![],
            oldest: 0,
        })
    }

    fn run(&mut self, gpu: &Gpu, ids: &[u32], head: bool) -> Result<()> {
        self.run_inner(gpu, ids, head, false)
    }
    fn run_inner(&mut self, gpu: &Gpu, ids: &[u32], head: bool, verify: bool) -> Result<()> {
        let pos = self.history.len();
        ensure!(
            !ids.is_empty() && ids.len() <= CHUNK as usize && pos + ids.len() <= self.ctx,
            "Glimmer context exceeded"
        );
        let mut inputs = vec![0f32; ids.len() * self.hidden];
        let bytes = self.hidden / self.emb_type.block_elems() as usize
            * self.emb_type.block_bytes() as usize;
        for (&id, row) in ids.iter().zip(inputs.chunks_exact_mut(self.hidden)) {
            ensure!((id as usize) < self.logits.len(), "invalid Glimmer token");
            let start = self.emb + id as usize * bytes;
            quant::dequant_row(self.emb_type, &self.mapping[start..start + bytes], row);
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / self.hidden as f32 + self.eps)
                .sqrt()
                .recip();
            for v in row {
                *v *= inv;
            }
        }
        let n = ids.len() as u32;
        gpu.write_buf(&self.buffers[0], bytemuck::cast_slice(&[pos as u32, n]))?;
        gpu.write_buf(&self.buffers[1], bytemuck::cast_slice(&inputs))?;
        let result = if n == 1 && head {
            if self.decode.len() > 1 {
                gpu.submit_streaming(&self.decode)
            } else {
                gpu.submit_recorded(&self.decode[0]).map(|_| ())
            }
        } else {
            let end = self.steps.len()
                - if verify {
                    1
                } else if head {
                    0
                } else {
                    2
                };
            self.steps[..end]
                .chunks(self.submission_steps)
                .try_for_each(|batch| {
                    let items = batch.iter().map(|s| s.item(n)).collect::<Vec<_>>();
                    gpu.run_items(&items, 1).map(|_| ())
                })
        };
        let result = result.and_then(|_| {
            if let Some(d) = &self.draft {
                d.inject(gpu, n, verify)?;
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
            .max(self.history.len().saturating_sub((WINDOW + CHUNK) as usize));
        if head && !verify {
            gpu.read_buf(&self.buffers[2], bytemuck::cast_slice_mut(&mut self.logits))?;
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.oldest = 0;
    }

    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        reusable(&self.history, ids, self.oldest, true)
    }

    fn prefill(&mut self, gpu: &Gpu, ids: &[u32], head: bool) -> Result<usize> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.ctx,
            "invalid Glimmer prompt length"
        );
        let hit = reusable(&self.history, ids, self.oldest, head);
        if hit == 0 {
            self.reset();
        } else {
            self.history.truncate(hit);
        }
        while self.history.len() < ids.len() {
            let remaining = &ids[self.history.len()..];
            // On a resident graph, don't pay for 64 GEMM rows for a 33-token
            // tail. Streaming needs a single pass to avoid a second page-in.
            let n = if self.decode.len() == 1 && (33..=48).contains(&remaining.len()) {
                32
            } else {
                remaining.len().min(CHUNK as usize)
            };
            self.run(gpu, &remaining[..n], head && n == remaining.len())?;
        }
        Ok(hit)
    }
    pub fn prime_prefix(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        self.prefill(gpu, ids, false)
    }
    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        let hit = self.prefill(gpu, ids, true)?;
        Ok((self.logits.clone(), hit))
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
        let hit = self.prefill(gpu, ids, true)?;
        let mut rng = Rng::new(sampling.map_or(1, |s| s.1));
        let count = max.min(self.ctx - ids.len() + 1);
        if self.draft.is_some() && count > 0 && sampling.is_none_or(|(cfg, _)| cfg.temp <= 0.) {
            if let Err(err) = self.speculate(gpu, count, prediction, views, sink) {
                self.reset();
                return Err(err);
            }
            return Ok(hit);
        }
        for i in 0..count {
            let token = if let Some((cfg, _)) = sampling {
                sample::sample(&self.logits, cfg, &mut rng)
            } else {
                sample::argmax(&self.logits)
            };
            if !sink(token) || i + 1 == count {
                break;
            }
            self.run(gpu, &[token], true)?;
        }
        Ok(hit)
    }
}
