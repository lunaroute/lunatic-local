//! Muse Glimmer 1.5 30B, official INT4 export on Intel Xe3.
use anyhow::{Context, Result, ensure};
use gguf::{Gguf, GgufType};

const H: u32 = 6656;
const FF: u32 = 19968;
const Q: u32 = 4096;
const KV: u32 = 256;
const VOCAB: u32 = 202048;
const WINDOW: u32 = 2048;

pub struct GlimmerConfig {
    local: Vec<bool>,
    max_ctx: u32,
}

impl GlimmerConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        ensure!(
            m.get_str("general.architecture") == Some("muse-glimmer"),
            "expected muse-glimmer"
        );
        let key = |k: &str| format!("muse-glimmer.{k}");
        for (k, v) in [
            ("block_count", 52),
            ("embedding_length", H),
            ("feed_forward_length", FF),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("attention.sliding_window", WINDOW),
            ("rope.dimension_count", 128),
            ("vocab_size", VOCAB),
        ] {
            ensure!(m.get_u32(&key(k)) == Some(v), "unsupported Glimmer {k}");
        }
        for (k, v) in [
            ("rope.freq_base_swa", 500000.),
            ("attention.layer_norm_rms_epsilon", 1e-5),
            ("logit_scale", 0.19611613),
            ("final_logit_softcapping", 20.),
        ] {
            ensure!(m.get_f32(&key(k)) == Some(v), "unsupported Glimmer {k}");
        }
        let local = m
            .get_bool_array(&key("attention.sliding_window_pattern"))
            .context("missing window pattern")?;
        ensure!(
            local.len() == 52 && local.iter().filter(|&&b| b).count() == 39,
            "unsupported window pattern"
        );
        let max_ctx = m
            .get_u32(&key("context_length"))
            .context("missing context length")?;
        ensure!(
            max_ctx <= 1_048_576 && g.vocab.tokens.len() == VOCAB as usize,
            "invalid context or vocabulary"
        );
        let check = |name: &str, dims: &[u32]| -> Result<()> {
            let t = g
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("missing {name}"))?;
            let ty = if dims.len() == 1 {
                GgufType::F32
            } else {
                GgufType::Q4K
            };
            ensure!(
                t.ty == Some(ty)
                    && t.dims
                        .iter()
                        .copied()
                        .eq(dims.iter().copied().map(u64::from)),
                "invalid {name}: expected {ty:?} {dims:?}"
            );
            Ok(())
        };
        check("token_embd.weight", &[H, VOCAB])?;
        check("output.weight", &[H, VOCAB])?;
        check("output_norm.weight", &[H])?;
        for i in 0..local.len() {
            for (name, k, n) in [
                ("attn_q", H, Q),
                ("attn_k", H, KV),
                ("attn_v", H, KV),
                ("attn_gate", H, Q),
                ("attn_output", Q, H),
                ("ffn_gate", H, FF),
                ("ffn_up", H, FF),
                ("ffn_down", FF, H),
            ] {
                check(&format!("blk.{i}.{name}.weight"), &[k, n])?;
            }
            for name in [
                "attn_norm",
                "ffn_norm",
                "post_attention_norm",
                "post_ffw_norm",
                "attn_q_norm",
                "attn_k_norm",
            ] {
                check(
                    &format!("blk.{i}.{name}.weight"),
                    &[if matches!(name, "attn_q_norm" | "attn_k_norm") {
                        128
                    } else {
                        H
                    }],
                )?;
            }
        }
        Ok(Self { local, max_ctx })
    }
    pub fn required_bytes(
        &self,
        ctx: u32,
        weights: u64,
        draft: Option<&std::path::Path>,
    ) -> Result<u64> {
        // Upper bound includes uncompressed target weights, batched scratch, and draft shortlist/KV.
        let extra = if let Some(d) = draft {
            d.metadata()?.len() + (1536 << 20)
        } else {
            0
        };
        Ok(self.kv_bytes(ctx)? + weights + (128 << 20) + extra)
    }
    pub fn kv_bytes(&self, ctx: u32) -> Result<u64> {
        ensure!(
            ctx > 0 && ctx <= self.max_ctx,
            "invalid Glimmer context length {ctx}"
        );
        Ok(self
            .local
            .iter()
            .map(|&local| {
                u64::from(if local {
                    ctx.min(WINDOW + CHUNK - 1)
                } else {
                    ctx
                }) * u64::from(KV)
                    * 4
            })
            .sum())
    }
}

use crate::qwen4_dflash2_gpu::Qwen4DFlash2Gpu;
use sidecar::Sidecar;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

// Meta's INT4 QAT export usually repeats one scale/min pair across all eight Q4_K groups.
fn compact_q4k(bytes: &[u8]) -> Option<Vec<[f32; 2]>> {
    let (blocks, tail) = bytes.as_chunks::<16>();
    if !tail.is_empty() {
        return None;
    }
    let mut pairs = Vec::with_capacity(blocks.len());
    for p in blocks {
        let m = p[8] & 63;
        if p[4..8] != [1; 4] || p[8..12] != [m | ((m >> 4) << 6); 4] || p[12..] != [(m << 4) | 1; 4]
        {
            return None;
        }
        let d = half::f16::from_le_bytes([p[0], p[1]]).to_f32();
        let min = half::f16::from_le_bytes([p[2], p[3]]).to_f32() * f32::from(m);
        pairs.push([d, min]);
    }
    Some(pairs)
}

pub(crate) fn upload_params(gpu: &Gpu, sc: &Sidecar, e: &sidecar::Entry) -> Result<Buf> {
    if e.name != "token_embd.weight"
        && e.canonical == quant::Canonical::Q4K
        && let Some(pairs) = compact_q4k(sc.params(e))
    {
        let b = gpu.alloc(pairs.len() as u64 * 8)?;
        gpu.write_buf(&b, bytemuck::cast_slice(&pairs))?;
        Ok(b)
    } else {
        kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))
    }
}

const CHUNK: u32 = 256;
const BM: u32 = 128;
const BN: u32 = 256;
const EXACT: u32 = 4;
const Q8_PREFILL: u32 = 8;
// Only a fourth accepted proposal can make the eight-row sweep pay off.
// Use a lower margin threshold after a successful run or in long contexts.
fn verify_wide(margin: f32, favor_wide: bool) -> bool {
    margin >= if favor_wide { 0.35 } else { 0.8 }
}
fn q8_width(n: u32) -> u32 {
    if n == 1 {
        1
    } else if n <= EXACT {
        EXACT
    } else {
        Q8_PREFILL
    }
}
enum Batch {
    Rows,
    Prefill(Pipe, u32),
    Output {
        exact: Pipe,
        prompt: Pipe,
    },
    Matrix {
        xmx: Pipe,
        exact: Pipe,
        prompt: Pipe,
        pc: [u32; 5],
    },
}
struct Step {
    pipe: Pipe,
    push: Vec<u8>,
    x: u32,
    batch: Batch,
}

pub struct GlimmerGpu {
    cmd: RecordedCmd,
    verify: [Option<RecordedCmd>; Q8_PREFILL as usize],
    fused: std::collections::HashMap<usize, Pipe>,
    wide: bool,
    steps: Vec<Step>,
    head: usize,
    anchor: Option<Step>,
    greedy: Option<(Step, Buf)>,
    draft: Option<Qwen4DFlash2Gpu>,
    _weights: Vec<Buf>,
    frame: Buf,
    logits: Buf,
    ctx: u32,
    next: u32,
}

impl GlimmerGpu {
    pub fn new(g: &Gguf, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        Self::with_draft(g, sc, gpu, ctx, None)
    }

    pub fn with_draft(
        g: &Gguf,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        path: Option<&std::path::Path>,
    ) -> Result<Self> {
        let cfg = GlimmerConfig::from_gguf(g)?;
        ensure!(
            gpu.props.vendor_id == 0x8086
                && gpu.coopmat.supported
                && gpu.coopmat.f16_m == 8
                && gpu.required_subgroup_size == Some(32),
            "Glimmer requires Intel XMX and SIMD32"
        );
        ensure!(!sc.needs_rebuild(g), "stale Glimmer sidecar");
        let need = cfg.required_bytes(ctx, sc.raw_bytes().len() as u64, path)?;
        ensure!(
            need <= gpu.device_local_heap_bytes(),
            "Glimmer requires {need} bytes on GPU"
        );
        let draft = path
            .map(|path| Qwen4DFlash2Gpu::open_impl(path, g, sc, gpu, CHUNK as usize, true))
            .transpose()?;
        let mut keep = vec![];
        let mut weights = std::collections::HashMap::new();
        for t in &g.tensors {
            let e = sc
                .tensor(&t.name)
                .context("missing Glimmer weight in sidecar")?;
            ensure!(
                e.dims == t.dims
                    && e.canonical
                        == quant::Canonical::from_ggml(t.ty.context("invalid GGUF type")?)
                            .context("unsupported GGUF type")?
                    && e.codes_len + e.params_len == t.nbytes
                    && e.params_len
                        == if e.canonical == quant::Canonical::Q4K {
                            t.nbytes / 144 * 16
                        } else {
                            0
                        },
                "invalid sidecar weight {}",
                t.name
            );
            weights.insert(t.name.as_str(), keep.len());
            keep.push(kernels::upload_sidecar_stream(
                gpu,
                sc,
                e.codes_off,
                sc.codes(e),
            )?);
            if e.params_len != 0 {
                keep.push(upload_params(gpu, sc, e)?);
            }
            sc.advise_dontneed(e);
        }
        let frame = gpu.alloc(u64::from(CHUNK + 2) * 4)?;
        let logits = gpu.alloc_readback(u64::from(VOCAB * Q8_PREFILL) * 4)?;
        let alloc = |n: u32| gpu.alloc(u64::from(n) * 4 * u64::from(CHUNK));
        let h = alloc(H)?;
        let x = alloc(H)?;
        let res = alloc(H)?;
        let q = alloc(Q)?;
        let k = alloc(KV)?;
        let v = alloc(KV)?;
        let gate = alloc(FF)?;
        let up = alloc(FF)?;
        let tmp = alloc(FF)?;
        // Reuse the Q8 scratch for packed FP16 inputs during XMX prefill.
        let q8 = gpu.alloc(u64::from(FF * CHUNK * 2))?;
        let sa = gpu.alloc(u64::from(FF * Q8_PREFILL / 8))?;
        let mut steps = vec![];
        let mut fused = std::collections::HashMap::new();
        let mut caches = vec![];
        let weight = |name: &str| &keep[weights[name]];
        let op = |op: u32, groups: u32, pc: [u32; 3], bufs: [&Buf; 6]| -> Result<Step> {
            let [a, b, c, d, e, f] = bufs;
            let pipe = gpu.new_pipe(
                kernels::GLIMMER_SPV,
                &[a, b, c, d, e, f, &frame],
                12,
                128,
                &[(0, op)],
            )?;
            Ok(Step {
                pipe,
                push: bytemuck::bytes_of(&pc).to_vec(),
                x: groups,
                batch: Batch::Rows,
            })
        };
        let simple = |id: u32, n: u32, a: &Buf, b: &Buf, c: &Buf| {
            op(
                id,
                if matches!(id, 1..=3) {
                    1
                } else {
                    n.div_ceil(128)
                },
                [n, 0, 0],
                [a, b, c, &x, &x, &x],
            )
        };
        let quant = |src: &Buf, n: u32| -> Result<Step> {
            let mut s = simple(4, n, src, &q8, &sa)?;
            s.batch = Batch::Prefill(simple(10, n, src, &q8, &sa)?.pipe, s.x.div_ceil(2));
            Ok(s)
        };
        let mv = |name: &str, out: &Buf| -> Result<Step> {
            let i = weights[name];
            let e = sc.tensor(name).context("missing matrix")?;
            let n = e.dims[1] as u32;
            let nb = e.dims[0] as u32 / 256;
            let compact = keep[i + 1].size * 2 == e.params_len;
            let gemv = |m| {
                gpu.new_pipe(
                    kernels::KQ_SPV,
                    &[
                        &keep[i],
                        &keep[i + 1],
                        &q8,
                        &sa,
                        out,
                        out,
                        out,
                        out,
                        out,
                        out,
                        out,
                        out,
                    ],
                    8,
                    256,
                    &[
                        (0, 5),
                        (1, 128),
                        (2, if compact { 8 } else { 16 }),
                        (3, m),
                        (4, 1),
                    ],
                )
            };
            let pipe = gemv(1)?;
            let exact = gemv(EXACT)?;
            let batch = if n == VOCAB {
                Batch::Output {
                    exact,
                    prompt: gemv(Q8_PREFILL)?,
                }
            } else {
                use kernels::qwen4::{Q4_MM_Q4K, Q4_MM_Q4K_UNIFORM, pipe_q4_mm};
                let mm = pipe_q4_mm(
                    gpu,
                    if compact {
                        Q4_MM_Q4K_UNIFORM
                    } else {
                        Q4_MM_Q4K
                    },
                    true,
                    0,
                    BM,
                    BN,
                    &keep[i],
                    &keep[i + 1],
                    &q8,
                    out,
                    &x,
                    &x,
                )?;
                Batch::Matrix {
                    xmx: mm,
                    exact,
                    prompt: gemv(Q8_PREFILL)?,
                    pc: [n, 0, nb * 256, 1, 0],
                }
            };
            Ok(Step {
                pipe,
                push: bytemuck::bytes_of(&[n, nb]).to_vec(),
                x: n.div_ceil(8),
                batch,
            })
        };
        let emb = weights["token_embd.weight"];
        let (anchor, greedy) = if let Some(df) = &draft {
            use kernels::flint::{FL_OP_ARGMAX_ROWS, pipe_flint_op};
            let anchor = simple(0, H, &keep[emb], &keep[emb + 1], df.anchor_buf())?;
            let ids = gpu.alloc(u64::from(Q8_PREFILL) * 4)?;
            let pipe = pipe_flint_op(
                gpu,
                FL_OP_ARGMAX_ROWS,
                false,
                &logits,
                &x,
                &x,
                &ids,
                &x,
                &x,
                &x,
                &x,
            )?;
            let push = kernels::qwen4::q4_op_push(FL_OP_ARGMAX_ROWS, VOCAB, 0, 0, 0, 0, 0., 0.);
            (
                Some(anchor),
                Some((
                    Step {
                        pipe,
                        push,
                        x: 1,
                        batch: Batch::Rows,
                    },
                    ids,
                )),
            )
        } else {
            (None, None)
        };
        steps.push(simple(0, H, &keep[emb], &keep[emb + 1], &x)?);
        steps.push(simple(1, H, &x, &x, &h)?);
        for (i, &local) in cfg.local.iter().enumerate() {
            if let Some(ref df) = draft {
                if let Some(j) = df.cfg.target_layers.iter().position(|&tap| tap == i) {
                    use kernels::qwen4::{Q4_OP_PACK_TAP_F16, pipe_q4_op, q4_op_push};
                    let pipe = pipe_q4_op(
                        gpu,
                        Q4_OP_PACK_TAP_F16,
                        1,
                        &h,
                        df.taps_buf(),
                        &h,
                        &h,
                        &h,
                        &h,
                    )?;
                    let push = q4_op_push(
                        Q4_OP_PACK_TAP_F16,
                        H,
                        H * df.cfg.target_layers.len() as u32,
                        j as u32 * H,
                        0,
                        0,
                        0.,
                        0.,
                    );
                    steps.push(Step {
                        pipe,
                        push,
                        x: H.div_ceil(512),
                        batch: Batch::Rows,
                    });
                }
            }
            let name = |s: &str| format!("blk.{i}.{s}.weight");
            let norm = |s: &str| weight(&name(s));
            // Keep the oldest query's window intact while scattering the whole chunk.
            let ring = if local {
                (WINDOW + CHUNK - 1).min(ctx)
            } else {
                ctx
            };
            let cache = gpu.alloc(u64::from(ring * KV) * 4)?;
            let pc = [Q, ring, u32::from(local)];
            steps.push(simple(2, H, &h, norm("attn_norm"), &x)?);
            steps.push(quant(&x, H)?);
            for (suffix, out) in [
                ("attn_q", &q),
                ("attn_k", &k),
                ("attn_v", &v),
                ("attn_gate", &gate),
            ] {
                steps.push(mv(&name(suffix), out)?);
            }
            steps.push(op(
                5,
                34,
                pc,
                [&q, &k, &v, norm("attn_q_norm"), &cache, norm("attn_k_norm")],
            )?);
            // Pipeline four KV loads per head for short batches. Large XMX batches already fill the GPU.
            let inputs = [&q, &gate, &tmp, &x, &cache, &x];
            let mut attention = op(11, 8, pc, inputs)?;
            attention.batch = Batch::Prefill(op(6, 8, pc, inputs)?.pipe, 8);
            steps.push(attention);
            steps.push(quant(&tmp, Q)?);
            steps.push(mv(&name("attn_output"), &res)?);
            steps.push(simple(3, H, &res, norm("post_attention_norm"), &h)?);
            steps.push(simple(2, H, &h, norm("ffn_norm"), &x)?);
            steps.push(quant(&x, H)?);
            if draft.is_some() {
                let g = weights[name("ffn_gate").as_str()];
                let u = weights[name("ffn_up").as_str()];
                let bytes = u64::from(FF) * u64::from(H / 256) * 8;
                if keep[g + 1].size == bytes && keep[u + 1].size == bytes {
                    let pipe = gpu.new_pipe(
                        kernels::GLIMMER_VERIFY_SPV,
                        &[
                            &keep[g],
                            &keep[g + 1],
                            &keep[u],
                            &keep[u + 1],
                            &q8,
                            &sa,
                            &tmp,
                        ],
                        8,
                        64,
                        &[(0, Q8_PREFILL)],
                    )?;
                    fused.insert(steps.len(), pipe);
                }
            }
            steps.push(mv(&name("ffn_gate"), &gate)?);
            steps.push(mv(&name("ffn_up"), &up)?);
            steps.push(simple(7, FF, &gate, &up, &tmp)?);
            steps.push(quant(&tmp, FF)?);
            steps.push(mv(&name("ffn_down"), &res)?);
            steps.push(simple(3, H, &res, norm("post_ffw_norm"), &h)?);
            caches.push(cache);
        }
        let head = steps.len();
        steps.push(op(
            9,
            1,
            [H, 0, 0],
            [&h, weight("output_norm.weight"), &x, &x, &x, &x],
        )?);
        steps.push(quant(&x, H)?);
        steps.push(mv("output.weight", &logits)?);
        steps.push(simple(8, VOCAB, &logits, &x, &x)?);
        let items: Vec<_> = steps
            .iter()
            .map(|s| Item::Dispatch2(&s.pipe, &s.push, s.x, 1, true))
            .collect();
        let cmd = gpu.record_items(&items)?;
        keep.extend(caches);
        keep.extend([h, x, res, q, k, v, gate, up, tmp, q8, sa]);
        Ok(Self {
            cmd,
            steps,
            head,
            verify: std::array::from_fn(|_| None),
            fused,
            wide: false,
            anchor,
            greedy,
            draft,
            _weights: keep,
            frame,
            logits,
            ctx,
            next: 0,
        })
    }

    pub fn observe_prompt(&mut self, gpu: &Gpu, sc: &Sidecar, ids: &[u32]) -> Result<()> {
        if let Some(d) = &mut self.draft {
            d.observe_tokens(gpu, sc, ids)?;
        }
        Ok(())
    }

    pub fn prefill_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill(gpu, ids, false)
    }

    /// FP16 XMX prefill is faster but can change near-tied predictions vs Q8 GEMV.
    pub fn prefill_xmx(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill(gpu, ids, true)
    }

    fn prefill(&mut self, gpu: &Gpu, ids: &[u32], xmx: bool) -> Result<Vec<f32>> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.ctx as usize && ids.iter().all(|&id| id < VOCAB),
            "invalid Glimmer prompt"
        );
        self.next = 0;
        self.wide = ids.len() >= WINDOW as usize;
        if let Some(d) = &self.draft {
            d.reset_state(gpu)?;
        }
        let width = if xmx { CHUNK } else { Q8_PREFILL };
        for chunk in ids.chunks(width as usize) {
            let n = chunk.len() as u32;
            let mut frame = vec![self.next, n];
            frame.extend_from_slice(chunk);
            gpu.write_buf(&self.frame, bytemuck::cast_slice(&frame))?;
            let mut items = Vec::with_capacity(self.steps.len());
            let (body, head) = self.steps.split_at_mut(self.head);
            for s in body {
                match &mut s.batch {
                    Batch::Output { .. } => unreachable!(),
                    Batch::Prefill(pipe, groups) if xmx => {
                        items.push(Item::Dispatch2(pipe, &s.push, *groups, n, true))
                    }
                    Batch::Rows | Batch::Prefill(..) => {
                        items.push(Item::Dispatch2(&s.pipe, &s.push, s.x, n, true))
                    }
                    Batch::Matrix { exact, prompt, .. } if !xmx => {
                        let pipe = match q8_width(n) {
                            1 => &s.pipe,
                            EXACT => exact,
                            _ => prompt,
                        };
                        items.push(Item::Dispatch2(pipe, &s.push, s.x, 1, true))
                    }
                    Batch::Matrix { xmx, pc, .. } => {
                        pc[1] = n;
                        items.push(Item::Dispatch2(
                            xmx,
                            bytemuck::bytes_of(pc),
                            pc[0].div_ceil(BM),
                            n.div_ceil(BN),
                            true,
                        ));
                    }
                }
            }
            if self.next + n == ids.len() as u32 {
                items.extend(
                    head.iter()
                        .map(|s| Item::Dispatch2(&s.pipe, &s.push, s.x, 1, true)),
                );
            }
            // A 256-token prefill across 52 layers can exceed the Xe job watchdog.
            if xmx {
                gpu.submit_chain(&gpu.record_chain(&items, 96)?)?;
            } else {
                gpu.run_items(&items, 1)?;
            }
            if let Some(d) = &self.draft {
                d.commit_staged_taps(gpu, n as usize, self.next)?;
            }
            self.next += n;
        }
        self.read_logits(gpu)
    }

    /// Verify a draft with the scalar Q8 arithmetic. Only accepted inputs advance either KV cache.
    pub fn draft_round(
        &mut self,
        gpu: &Gpu,
        sc: &Sidecar,
        anchor: u32,
        limit: usize,
        stops: &[u32],
    ) -> Result<Vec<u32>> {
        let d = self.draft.as_mut().context("no Glimmer draft loaded")?;
        ensure!(
            anchor < VOCAB && self.next < self.ctx && limit > 0,
            "invalid draft request"
        );
        gpu.write_buf(&self.frame, bytemuck::bytes_of(&[self.next, 1, anchor]))?;
        let lookup = self.anchor.as_ref().context("missing draft lookup")?;
        gpu.run(&lookup.pipe, &lookup.push, lookup.x, 1)?;
        let mut block = Vec::new();
        let (_, margin) = d.propose_staged(gpu, anchor, self.next, &mut block)?;
        let wide = verify_wide(margin, self.wide);
        block.truncate(
            limit
                .min(if wide { Q8_PREFILL } else { EXACT } as usize)
                .min((self.ctx - self.next) as usize),
        );
        ensure!(
            block.first() == Some(&anchor) && block.iter().all(|&id| id < VOCAB),
            "invalid Glimmer draft block"
        );
        let n = block.len() as u32;
        let mut frame = vec![self.next, n];
        frame.extend_from_slice(&block);
        gpu.write_buf(&self.frame, bytemuck::cast_slice(&frame))?;
        let (greedy, ids) = self.greedy.as_ref().context("missing greedy reduction")?;
        let slot = &mut self.verify[block.len() - 1];
        if slot.is_none() {
            let mut items = Vec::with_capacity(self.steps.len() + 1);
            let mut steps = self.steps.iter().enumerate();
            while let Some((i, s)) = steps.next() {
                if n > EXACT
                    && let Some(pipe) = self.fused.get(&i)
                {
                    // The fused gate also consumes the up projection and SwiGLU.
                    items.push(Item::Dispatch2(pipe, &s.push, FF / 2, 1, true));
                    steps.nth(1);
                    continue;
                }
                items.push(match &s.batch {
                    Batch::Matrix { exact, prompt, .. } | Batch::Output { exact, prompt } => {
                        Item::Dispatch2(
                            if n > EXACT { prompt } else { exact },
                            &s.push,
                            s.x,
                            1,
                            true,
                        )
                    }
                    _ => Item::Dispatch2(&s.pipe, &s.push, s.x, n, true),
                });
            }
            items.push(Item::Dispatch2(&greedy.pipe, &greedy.push, 1, n, true));
            *slot = Some(gpu.record_items(&items)?);
        }
        gpu.submit_recorded(slot.as_ref().unwrap())?;
        let mut predictions = [0u32; Q8_PREFILL as usize];
        gpu.read_buf(
            ids,
            bytemuck::cast_slice_mut(&mut predictions[..block.len()]),
        )?;
        let mut out = Vec::new();
        for &id in &predictions[..block.len()] {
            out.push(id);
            if stops.contains(&id) || block.get(out.len()) != Some(&id) {
                break;
            }
        }
        d.commit_staged_taps(gpu, out.len(), self.next)?;
        d.observe_tokens(gpu, sc, &block[..out.len()])?;
        // Long contexts amortize attention over more rows; narrow on immediate rejection.
        self.wide = out.len() >= EXACT as usize || (self.next >= WINDOW && out.len() > 1);
        self.next += out.len() as u32;
        Ok(out)
    }

    pub fn step_logits(&mut self, gpu: &Gpu, id: u32, pos: u32) -> Result<Vec<f32>> {
        ensure!(
            id < VOCAB && pos < self.ctx && (pos == 0 || pos == self.next),
            "invalid Glimmer token or position"
        );
        gpu.write_buf(&self.frame, bytemuck::bytes_of(&[pos, 1, id]))?;
        gpu.submit_recorded(&self.cmd)?;
        if let Some(d) = &self.draft {
            d.commit_staged_taps(gpu, 1, pos)?;
        }
        self.next = pos + 1;
        self.read_logits(gpu)
    }
    fn read_logits(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        let mut out = vec![0f32; VOCAB as usize];
        gpu.read_buf(&self.logits, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires GLIMMER, GLIMMER_DRAFT and Xe3"]
    fn glimmer_rejection_continuation() -> Result<()> {
        let g = Gguf::open(std::path::Path::new(&std::env::var("GLIMMER")?))?;
        let sc = Sidecar::open(&g.path.with_extension("qsc"))?;
        let gpu = Gpu::new()?;
        let draft = std::env::var("GLIMMER_DRAFT")?;
        let mut model =
            GlimmerGpu::with_draft(&g, &sc, &gpu, 4096, Some(std::path::Path::new(&draft)))?;
        let prompt = [
            200000, 10064, 13940, 2963, 393, 262, 16097, 20694, 5638, 341, 4440, 9759, 341, 4183,
            9144, 26,
        ];
        let mut logits = model.prefill_logits(&gpu, &prompt)?;
        let mut expected = Vec::new();
        let mut scalar_rows = Vec::new();
        for i in 0..32 {
            let id = crate::sample::argmax(&logits);
            expected.push(id);
            logits = model.step_logits(&gpu, id, prompt.len() as u32 + i)?;
            if i < Q8_PREFILL {
                scalar_rows.extend(logits.iter().map(|v| v.to_bits()));
            }
        }
        let first = model.prefill_logits(&gpu, &prompt)?;
        let mut generated = vec![crate::sample::argmax(&first)];
        assert_eq!(model.fused.len(), 52);
        assert!(
            !model.draft.as_ref().unwrap().normal_rope,
            "the assistant uses split-half RoPE"
        );
        // This prompt starts with a confident proposal and exercises both widths.
        let mut rejected = false;
        while generated.len() < expected.len() {
            let left = expected.len() - generated.len();
            let block = model.draft_round(&gpu, &sc, *generated.last().unwrap(), left, &[])?;
            rejected |= block.len() < left.min(EXACT as usize);
            generated.extend(block);
        }
        assert!(rejected);
        assert!(model.verify[Q8_PREFILL as usize - 1].is_some());
        assert!(model.verify[..EXACT as usize].iter().any(Option::is_some));

        assert_eq!(expected, generated);
        let next = model.step_logits(&gpu, generated[31], (prompt.len() + 31) as u32)?;
        assert_eq!(
            logits.iter().zip(next).filter(|(x, y)| **x != *y).count(),
            0
        );

        // Replay the wide verifier on known inputs, checking even rows normally lost to rejection.
        model.prefill_logits(&gpu, &prompt)?;
        let mut frame = vec![prompt.len() as u32, Q8_PREFILL];
        frame.extend_from_slice(&expected[..Q8_PREFILL as usize]);
        gpu.write_buf(&model.frame, bytemuck::cast_slice(&frame))?;
        gpu.submit_recorded(model.verify[Q8_PREFILL as usize - 1].as_ref().unwrap())?;
        let mut wide = vec![0u32; scalar_rows.len()];
        gpu.read_buf(&model.logits, bytemuck::cast_slice_mut(&mut wide))?;
        assert_eq!(
            wide.iter().zip(&scalar_rows).position(|(a, b)| a != b),
            None
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires GLIMMER_DRAFT sidecar"]
    fn glimmer_draft_qat_layout() -> Result<()> {
        let sc = Sidecar::open(
            &std::path::Path::new(&std::env::var("GLIMMER_DRAFT")?).with_extension("qsc"),
        )?;
        for name in ["fc.weight", "blk.0.ffn_down.weight", "blk.4.attn_q.weight"] {
            let e = sc.tensor(name).unwrap();
            let pairs = compact_q4k(sc.params(e)).context("draft is not uniform")?;
            assert_eq!(pairs.len() as u64 * 16, e.params_len);
        }
        Ok(())
    }

    #[test]
    fn glimmer_confidence_width() {
        assert!(!verify_wide(0.05, true));
        assert!(verify_wide(2.5, false));
        assert!(verify_wide(0.6, true));
        assert!(!verify_wide(0.6, false));
        assert!(verify_wide(0.35, true));
        assert!(verify_wide(0.8, false));
        assert!(!verify_wide(f32::NAN, true));
    }
    #[test]
    fn glimmer_projection_widths() {
        assert_eq!([1, 2, 3, 4, 5, 7, 8].map(q8_width), [1, 4, 4, 4, 8, 8, 8]);
    }
    #[test]
    fn glimmer_uniform_q4k() {
        for min in 0..64u8 {
            let mut p = [1u8; 16];
            p[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]);
            p[8..12].fill(min | ((min >> 4) << 6));
            p[12..].fill((min << 4) | 1);
            assert_eq!(compact_q4k(&p).unwrap(), [[1., 0.5 * min as f32]]);
            for j in 4..16 {
                let mut bad = p;
                bad[j] ^= 1;
                assert!(compact_q4k(&bad).is_none());
            }
        }
        assert!(compact_q4k(&[0; 15]).is_none());
    }
    #[test]
    #[ignore = "requires Intel Xe3, GLIMMER and sibling QSC"]
    fn glimmer_decode() -> Result<()> {
        let g = Gguf::open(std::path::Path::new(&std::env::var("GLIMMER")?))?;
        let sc = sidecar::Sidecar::open(&g.path.with_extension("qsc"))?;
        let gpu = vk::Gpu::new()?;
        let mut model = GlimmerGpu::new(&g, &sc, &gpu, 8192)?;
        for (prompt, expected) in [
            (
                &[200000, 954, 7963, 323, 11698, 373][..],
                &[13796, 26, 589, 7963, 323, 11698, 373, 13796][..],
            ),
            (
                &[200000, 1251, 20694, 50535, 23101, 1960, 257],
                &[563, 5654, 23101, 21, 5475, 220, 29, 600],
            ),
        ] {
            let mut logits = Vec::new();
            for (i, &id) in prompt.iter().enumerate() {
                logits = model.step_logits(&gpu, id, i as u32)?;
            }
            let batch = model.prefill_xmx(&gpu, prompt)?;
            let dot = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| f64::from(x) * f64::from(y))
                    .sum::<f64>()
            };
            let cos = dot(&batch, &logits) / (dot(&batch, &batch) * dot(&logits, &logits)).sqrt();
            eprintln!("logit cosine {cos}");
            assert!(cos > 0.995);
            let exact = model.prefill_logits(&gpu, prompt)?;
            assert_eq!(exact.iter().zip(&logits).filter(|(a, b)| a != b).count(), 0);
            let start = std::time::Instant::now();
            let mut got = vec![];
            for i in 0..expected.len() {
                ensure!(
                    logits.len() == VOCAB as usize
                        && logits.iter().all(|v| v.is_finite() && v.abs() <= 20.001)
                );
                let id = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                got.push(id);
                logits = model.step_logits(&gpu, id, (prompt.len() + i) as u32)?;
            }
            eprintln!(
                "decode: {:.2} tok/s",
                got.len() as f64 / start.elapsed().as_secs_f64()
            );
            assert_eq!(got, expected);
            // A second chunk with a partial tail must preserve the continuation, not just top-1.
            let seq = [prompt, got.as_slice()].concat();
            let exact = model.prefill_logits(&gpu, &seq)?;
            assert_eq!(exact.iter().zip(&logits).filter(|(a, b)| a != b).count(), 0);
            let long = prompt.iter().copied().cycle().take(512).collect::<Vec<_>>();
            let start = std::time::Instant::now();
            let last = model.prefill_xmx(&gpu, &long)?;
            eprintln!("pp512 {:.1} tok/s", 512. / start.elapsed().as_secs_f64());
            assert!(last.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires GLIMMER pointing at official INT4 Q4_K GGUF"]
    fn glimmer_layout() -> anyhow::Result<()> {
        let mut g = gguf::Gguf::open(std::path::Path::new(&std::env::var("GLIMMER")?))?;
        let cfg = GlimmerConfig::from_gguf(&g)?;
        assert_eq!(cfg.kv_bytes(8192)?, 182 * 1024 * 1024 + 255 * 39 * 1024);
        assert_eq!(cfg.kv_bytes(1024)?, 52 * 1024 * 1024);
        assert!(cfg.kv_bytes(0).is_err());
        assert!(cfg.kv_bytes(1_048_577).is_err());
        g.tensors[0].dims[0] += 1;
        assert!(GlimmerConfig::from_gguf(&g).is_err());
        Ok(())
    }
}
