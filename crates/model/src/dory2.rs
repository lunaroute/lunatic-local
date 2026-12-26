//! NVIDIA Dory 2.0 4B (looped hybrid DeltaProduct / attention / MLP): config
//! read from GGUF metadata, the layer-visit schedule for a loop count, the
//! loop-conditioning tables, a plain-CPU f32 reference forward (the oracle for
//! the Metal engine) and a synthetic toy checkpoint writer.

use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dory2LayerKind {
    /// DeltaProduct recurrent layer (`M` in `dory2.layer_pattern`).
    Gdp,
    /// Attention layer (`*`).
    Attn,
    /// Feed-forward layer (`-`).
    Mlp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dory2KvMode {
    PerLoop,
    LastLoop,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dory2Config {
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    /// Physical layers, `len == block_count`.
    pub layers: Vec<Dory2LayerKind>,
    pub n_input: usize,
    pub n_recurrent: usize,
    pub n_output: usize,
    /// `dory2.num_loops` in the file.
    pub max_loops: usize,
    pub cond_dim: usize,
    pub cond_max_loops: usize,
    pub adapter_rank: usize,
    pub input_mixing: bool,
    pub gdp_householder: usize,
    pub gdp_key_heads: usize,
    pub gdp_key_dim: usize,
    pub gdp_val_heads: usize,
    pub gdp_val_dim: usize,
    pub gdp_conv_kernel: usize,
    pub eos_ids: Vec<u32>,
}

/// One execution of a physical layer. `loop_idx` is `None` for the input and
/// output blocks. `slot` counts visits of the same layer kind in visit order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dory2Visit {
    pub layer: usize,
    pub loop_idx: Option<usize>,
    pub slot: usize,
}

pub fn is_dory2_gguf(g: &Gguf) -> bool {
    g.meta.get_str("general.architecture") == Some("dory2")
}

fn req_u32(g: &Gguf, key: &str) -> Result<usize> {
    g.meta
        .get_u32(key)
        .map(|v| v as usize)
        .with_context(|| format!("missing or non-integer GGUF key {key}"))
}

impl Dory2Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        if !is_dory2_gguf(g) {
            bail!("general.architecture is not dory2");
        }
        let m = &g.meta;
        let u = |suffix: &str| req_u32(g, &format!("dory2.{suffix}"));

        let block_count = u("block_count")?;
        let n_ctx_train = u("context_length")?;
        let n_embd = u("embedding_length")?;
        let n_ff = u("feed_forward_length")?;
        let n_head = u("attention.head_count")?;
        let n_head_kv = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length")?;
        let rms_eps = m
            .get_f32("dory2.attention.layer_norm_rms_epsilon")
            .context("missing GGUF key dory2.attention.layer_norm_rms_epsilon")?;
        let n_input = u("input_layer_count")?;
        let n_recurrent = u("recurrent_layer_count")?;
        let n_output = u("output_layer_count")?;
        let max_loops = u("num_loops")?;
        let cond_dim = u("loop_conditioning.hidden_size")?;
        let cond_max_loops = u("loop_conditioning.max_loops")?;
        let adapter_rank = u("loop_adapter_rank")?;
        let input_mixing = m
            .get_bool("dory2.loop_input_mixing")
            .context("missing GGUF key dory2.loop_input_mixing")?;
        let gdp_conv_kernel = u("ssm.conv_kernel")?;
        let gdp_key_dim = u("ssm.state_size")?;
        let gdp_val_heads = u("ssm.time_step_rank")?;
        let gdp_key_heads = u("ssm.group_count")?;
        let inner = u("ssm.inner_size")?;
        let gdp_householder = u("ssm.householder_count")?;
        let pattern = m
            .get_str("dory2.layer_pattern")
            .context("missing GGUF key dory2.layer_pattern")?;

        let mut layers = Vec::with_capacity(pattern.len());
        for c in pattern.chars() {
            layers.push(match c {
                'M' => Dory2LayerKind::Gdp,
                '*' => Dory2LayerKind::Attn,
                '-' => Dory2LayerKind::Mlp,
                other => bail!("dory2.layer_pattern has unknown layer character {other:?}"),
            });
        }
        if layers.len() != block_count {
            bail!(
                "dory2.layer_pattern has {} layers but dory2.block_count is {block_count}",
                layers.len()
            );
        }
        if n_input + n_recurrent + n_output != block_count {
            bail!(
                "dory2.input_layer_count + dory2.recurrent_layer_count + dory2.output_layer_count \
                 = {} but dory2.block_count is {block_count}",
                n_input + n_recurrent + n_output
            );
        }
        if max_loops == 0 {
            bail!("dory2.num_loops must be at least 1");
        }
        if max_loops > cond_max_loops {
            bail!(
                "dory2.num_loops {max_loops} exceeds dory2.loop_conditioning.max_loops {cond_max_loops}"
            );
        }
        if gdp_householder == 0 || gdp_householder > 16 {
            bail!("dory2.ssm.householder_count {gdp_householder} is outside 1..=16");
        }
        if n_embd == 0 || n_embd % 32 != 0 {
            bail!("dory2.embedding_length {n_embd} is not a multiple of 32");
        }
        if n_ff == 0 || n_ff % 32 != 0 {
            bail!("dory2.feed_forward_length {n_ff} is not a multiple of 32");
        }
        if adapter_rank == 0 || adapter_rank % 32 != 0 {
            bail!("dory2.loop_adapter_rank {adapter_rank} is not a multiple of 32");
        }
        if head_dim == 0 || head_dim % 16 != 0 {
            bail!("dory2.attention.key_length {head_dim} is not a multiple of 16");
        }
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            bail!(
                "dory2.attention.head_count {n_head} is not a positive multiple of \
                 dory2.attention.head_count_kv {n_head_kv}"
            );
        }
        if (n_head * head_dim) % 32 != 0 {
            bail!(
                "dory2.attention.head_count * dory2.attention.key_length = {} is not a multiple of 32",
                n_head * head_dim
            );
        }
        if gdp_val_heads == 0 || gdp_key_heads == 0 || gdp_val_heads % gdp_key_heads != 0 {
            bail!(
                "dory2.ssm.time_step_rank {gdp_val_heads} is not a positive multiple of \
                 dory2.ssm.group_count {gdp_key_heads}"
            );
        }
        if inner == 0 || inner % gdp_val_heads != 0 || inner % 32 != 0 {
            bail!(
                "dory2.ssm.inner_size {inner} is not a multiple of 32 and of dory2.ssm.time_step_rank {gdp_val_heads}"
            );
        }
        if gdp_key_dim == 0 {
            bail!("dory2.ssm.state_size must be at least 1");
        }
        if gdp_conv_kernel == 0 {
            bail!("dory2.ssm.conv_kernel must be at least 1");
        }

        let tokens = m
            .get_str_array("tokenizer.ggml.tokens")
            .context("missing GGUF key tokenizer.ggml.tokens")?;
        let n_vocab = tokens.len();
        let mut eos_ids: Vec<u32> = tokens
            .iter()
            .enumerate()
            .filter(|(_, t)| *t == "</s>" || *t == "<|im_end|>")
            .map(|(i, _)| i as u32)
            .collect();
        if let Some(e) = m.get_u32("tokenizer.ggml.eos_token_id") {
            eos_ids.push(e);
        }
        eos_ids.sort_unstable();
        eos_ids.dedup();
        if eos_ids.is_empty() {
            bail!(
                "no stop tokens: tokenizer.ggml.tokens has neither </s> nor <|im_end|> and \
                 tokenizer.ggml.eos_token_id is absent"
            );
        }

        Ok(Self {
            n_embd,
            n_vocab,
            n_ctx_train,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            rms_eps,
            layers,
            n_input,
            n_recurrent,
            n_output,
            max_loops,
            cond_dim,
            cond_max_loops,
            adapter_rank,
            input_mixing,
            gdp_householder,
            gdp_key_heads,
            gdp_key_dim,
            gdp_val_heads,
            gdp_val_dim: inner / gdp_val_heads,
            gdp_conv_kernel,
            eos_ids,
        })
    }

    /// Convolution channels: `m` value projections plus `m + 1` key
    /// projections, `m` being the Householder step count.
    pub fn conv_dim(&self) -> usize {
        let m = self.gdp_householder;
        m * self.gdp_val_heads * self.gdp_val_dim + (m + 1) * self.gdp_key_heads * self.gdp_key_dim
    }

    fn count(&self, kind: Dory2LayerKind, range: std::ops::Range<usize>) -> usize {
        self.layers[range].iter().filter(|&&k| k == kind).count()
    }

    fn input_range(&self) -> std::ops::Range<usize> {
        0..self.n_input
    }
    fn recurrent_range(&self) -> std::ops::Range<usize> {
        self.n_input..self.n_input + self.n_recurrent
    }
    fn output_range(&self) -> std::ops::Range<usize> {
        self.n_input + self.n_recurrent..self.layers.len()
    }

    fn visits_of(&self, kind: Dory2LayerKind, loops: usize) -> usize {
        self.count(kind, self.input_range())
            + loops * self.count(kind, self.recurrent_range())
            + self.count(kind, self.output_range())
    }

    pub fn gdp_instances(&self, loops: usize) -> usize {
        self.visits_of(Dory2LayerKind::Gdp, loops)
    }

    /// Attention KV caches needed in `per_loop` mode: one per attention visit.
    pub fn attn_caches(&self, loops: usize) -> usize {
        self.visits_of(Dory2LayerKind::Attn, loops)
    }

    /// Every layer visit in execution order: input block once, recurrent
    /// block `loops` times, output block once.
    pub fn schedule(&self, loops: usize) -> Vec<Dory2Visit> {
        let mut out = Vec::with_capacity(self.n_input + loops * self.n_recurrent + self.n_output);
        let mut slots = [0usize; 3];
        let mut push = |layer: usize, loop_idx: Option<usize>, out: &mut Vec<Dory2Visit>| {
            let k = match self.layers[layer] {
                Dory2LayerKind::Gdp => 0,
                Dory2LayerKind::Attn => 1,
                Dory2LayerKind::Mlp => 2,
            };
            out.push(Dory2Visit { layer, loop_idx, slot: slots[k] });
            slots[k] += 1;
        };
        for l in self.input_range() {
            push(l, None, &mut out);
        }
        for k in 0..loops {
            for l in self.recurrent_range() {
                push(l, Some(k), &mut out);
            }
        }
        for l in self.output_range() {
            push(l, None, &mut out);
        }
        out
    }
}

/// Tokens per prefill batch when the server does not set one; the Metal
/// engine's per-batch scratch is sized for `min(chunk, ctx)` tokens.
pub const DORY2_DEFAULT_CHUNK: usize = 512;

/// Prefix anchors a lane keeps: the pinned system-and-tools anchor and the
/// newest others.
pub const DORY2_ANCHOR_RING: usize = 8;

/// Why the engine refuses the `last_loop` cache mode.
pub const DORY2_LAST_LOOP_UNSUPPORTED: &str = "last_loop cache mode is not supported yet";

impl Dory2KvMode {
    /// The `LUNATIC_DORY_KV_MODE` spelling.
    pub fn name(self) -> &'static str {
        match self {
            Dory2KvMode::PerLoop => "per_loop",
            Dory2KvMode::LastLoop => "last_loop",
        }
    }
}

/// Loop and cache-mode settings for a Dory 2 model, read from the
/// `LUNATIC_DORY_*` variables. The Metal engine (`Dory2Opts::from_lookup`)
/// and `lunatic-local info` both read them through here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dory2LoopSettings {
    pub loops: usize,
    pub max_loops: usize,
    pub kv_mode: Dory2KvMode,
}

impl Dory2LoopSettings {
    /// Reads `LUNATIC_DORY_LOOPS` (default 2), `LUNATIC_DORY_MAX_LOOPS`
    /// (default 4, at most the file's `dory2.num_loops`, `file_max_loops`)
    /// and `LUNATIC_DORY_KV_MODE` (`per_loop`, the default; `last_loop` is
    /// not supported yet) through `lookup`, and validates them.
    pub fn from_lookup(file_max_loops: usize, lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        ensure!(file_max_loops >= 1, "the model allows no loops (dory2.num_loops is 0)");
        let num = |key: &str, default: usize| -> Result<usize> {
            match lookup(key) {
                None => Ok(default),
                Some(v) => v.trim().parse::<usize>().with_context(|| format!("{key}={v:?} is not a whole number")),
            }
        };
        let max_loops = num("LUNATIC_DORY_MAX_LOOPS", 4.min(file_max_loops))?;
        ensure!(
            (1..=file_max_loops).contains(&max_loops),
            "LUNATIC_DORY_MAX_LOOPS={max_loops} is outside 1..={file_max_loops} (the model's dory2.num_loops)"
        );
        let loops = num("LUNATIC_DORY_LOOPS", 2.min(max_loops))?;
        ensure!(
            (1..=max_loops).contains(&loops),
            "LUNATIC_DORY_LOOPS={loops} is outside 1..={max_loops} (LUNATIC_DORY_MAX_LOOPS)"
        );
        let kv_mode = match lookup("LUNATIC_DORY_KV_MODE").as_deref().map(str::trim) {
            None | Some("per_loop") => Dory2KvMode::PerLoop,
            Some("last_loop") => bail!("LUNATIC_DORY_KV_MODE=last_loop: {DORY2_LAST_LOOP_UNSUPPORTED}"),
            Some(other) => bail!("LUNATIC_DORY_KV_MODE={other:?} is not per_loop or last_loop"),
        };
        Ok(Self { loops, max_loops, kv_mode })
    }
}

/// Engine options. `chunk` is the most tokens per prefill batch; lane
/// buffers are sized for `max_loops` loops at `ctx` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dory2Opts {
    pub ctx: usize,
    pub loops: usize,
    pub max_loops: usize,
    pub kv_mode: Dory2KvMode,
    pub chunk: usize,
}

impl Dory2Opts {
    /// The loop and cache-mode settings from [`Dory2LoopSettings::from_lookup`]
    /// (the `LUNATIC_DORY_*` variables, read through `lookup`) at `ctx`
    /// tokens, with the default prefill chunk.
    pub fn from_lookup(ctx: usize, file_max_loops: usize, lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        ensure!(ctx >= 1, "context length must be at least 1");
        let Dory2LoopSettings { loops, max_loops, kv_mode } = Dory2LoopSettings::from_lookup(file_max_loops, lookup)?;
        Ok(Self { ctx, loops, max_loops, kv_mode, chunk: DORY2_DEFAULT_CHUNK.min(ctx) })
    }
}

/// The weight bytes [`dory2_memory_bytes`] counts for `cfg`: matrices as BF16
/// (2 bytes), vectors as f32 (4 bytes), plus the token embedding. A checkpoint
/// that keeps its own formats (`dory2_hf::estimate_dory2_hf_budget`) swaps this
/// term for its header-derived figure.
pub fn dory2_weight_bytes(cfg: &Dory2Config) -> u64 {
    let c = cfg;
    let (d, v, ff, r) = (c.n_embd, c.n_vocab, c.n_ff, c.adapter_rank);
    let (qd, kvd) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
    let m = c.gdp_householder;
    let (kd, hv) = (c.gdp_key_heads * c.gdp_key_dim, c.gdp_val_heads);
    let vd = hv * c.gdp_val_dim;
    let gdp_rows = kd + m * kd + m * vd + vd + hv + m * hv;

    let mut mat = v * d /* output */ + v * d /* embedding */ + d * d /* state_update */;
    let mut vecs = 4 * d; // output_norm, loop_entry_norm, state_update bias, state_alpha
    for (p, kind) in c.layers.iter().enumerate() {
        vecs += d;
        if p >= c.n_input {
            mat += 2 * d * r;
        }
        match kind {
            Dory2LayerKind::Mlp => mat += 2 * d * ff,
            Dory2LayerKind::Attn => mat += 2 * d * qd + 2 * d * kvd,
            Dory2LayerKind::Gdp => {
                mat += d * gdp_rows + vd * d;
                vecs += 2 * hv + c.conv_dim() * c.gdp_conv_kernel + vd;
            }
        }
    }
    (mat * 2 + vecs * 4) as u64
}

/// Memory the Metal engine holds for `cfg` at `ctx` tokens with lanes sized
/// for `max_loops`, with the default prefill chunk. It counts:
///
/// - weights: every BF16 matrix and f32 vector the engine uploads, plus the
///   token embedding, which stays in the mapped file and is read on the host;
/// - the f32 conditioning table for every loop count up to `max_loops`;
/// - the f16 KV pool, one cache per attention visit (`per_loop` mode);
/// - one DeltaProduct state and convolution tail per DeltaProduct visit;
/// - the prefix-anchor ring at its worst case: [`DORY2_ANCHOR_RING`] anchors,
///   each a copy of every DeltaProduct visit's state and tail at `max_loops`
///   (allocated lazily, so a fresh engine holds less);
/// - the per-batch scratch buffers and the logits row.
///
/// The conditioning MLP and head weights are read once at load to build the
/// table and are not held.
pub fn dory2_memory_bytes(cfg: &Dory2Config, ctx: usize, max_loops: usize) -> u64 {
    let c = cfg;
    let (d, v, ff, r) = (c.n_embd, c.n_vocab, c.n_ff, c.adapter_rank);
    let (qd, kvd) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
    let m = c.gdp_householder;
    let (kd, hv) = (c.gdp_key_heads * c.gdp_key_dim, c.gdp_val_heads);
    let vd = hv * c.gdp_val_dim;
    let gdp_rows = kd + m * kd + m * vd + vd + hv + m * hv;

    let weights = dory2_weight_bytes(c);

    let layer_cond = 3 * d + r;
    let loop_cond = 3 * d + if c.input_mixing { d } else { 0 };
    let cond: usize = (1..=max_loops).map(|k| k * (c.n_recurrent * layer_cond + loop_cond) + c.n_output * layer_cond).sum();

    let kv = (c.attn_caches(max_loops) * ctx * 2 * kvd * 2) as u64;
    let state_elems = hv * c.gdp_val_dim * c.gdp_key_dim + c.gdp_conv_kernel.saturating_sub(1) * c.conv_dim();
    let states = (c.gdp_instances(max_loops) * state_elems * 4) as u64;

    let n = DORY2_DEFAULT_CHUNK.min(ctx).max(1);
    let scratch_f32 = n * (8 * d + r + ff + qd + 2 * kvd + gdp_rows + c.conv_dim() + hv + m * hv + 2 * vd)
        + qd /* decode attention output */
        + 8 * (qd + 2 * c.n_head) /* split-K partials */
        + d + v /* head input and logits */;
    let scratch = (scratch_f32 * 4 + n * qd * 2 /* f16 prefill attention output */ + 64) as u64;

    weights + (cond * 4) as u64 + kv + states * (1 + DORY2_ANCHOR_RING as u64) + scratch
}

/// Execution weight precision for [`crate::dory2_gpu::Dory2Gpu`]:
/// - `Bf16`: exact BF16 as stored (default).
/// - `Q8_0`: 8-bit block-32 symmetric (`34 B / 32` weights).
/// - `Q4_1`: 4-bit block-32 asymmetric (`20 B / 32` weights) on trunk mixers/MLPs,
///   with `output.weight`, `state_update` and loop adapters kept in `Q8_0`.
/// - `Native`: take each tensor's sidecar format (`Nvfp4` / `Q8` / `Bf16`), as
///   a Hugging Face cache keeps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dory2Quant {
    #[default]
    Bf16,
    Q8_0,
    Q4_1,
    Native,
}

impl Dory2Quant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_1 => "q4_1",
            Self::Native => "native",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "bf16" => Ok(Self::Bf16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "q4_1" | "q4" => Ok(Self::Q4_1),
            "native" => Ok(Self::Native),
            other => bail!("unsupported Dory 2 --quant / LUNATIC_DORY_QUANT {other:?} (expected bf16, q8_0, q4_1 or native)"),
        }
    }

    pub fn from_lookup(lookup: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        match lookup("LUNATIC_DORY_QUANT") {
            None => Ok(Self::Bf16),
            Some(v) => Self::parse(&v),
        }
    }
}

/// Memory estimate matching [`dory2_memory_bytes`] for `Bf16`, or the reduced
/// GPU weight footprint when quantized on load to `Q8_0` or `Q4_1`. `Native`
/// takes the sidecar formats, whose sizes `cfg` does not show, so it gives the
/// BF16 figure; callers with a cache pass the sidecar figure.
pub fn dory2_memory_bytes_quant(cfg: &Dory2Config, ctx: usize, max_loops: usize, quant: Dory2Quant) -> u64 {
    let base = dory2_memory_bytes(cfg, ctx, max_loops);
    if matches!(quant, Dory2Quant::Bf16 | Dory2Quant::Native) {
        return base;
    }
    let c = cfg;
    let (d, v, ff, r) = (c.n_embd, c.n_vocab, c.n_ff, c.adapter_rank);
    let (qd, kvd) = (c.n_head * c.head_dim, c.n_head_kv * c.head_dim);
    let m = c.gdp_householder;
    let (kd, hv) = (c.gdp_key_heads * c.gdp_key_dim, c.gdp_val_heads);
    let vd = hv * c.gdp_val_dim;
    let gdp_rows = kd + m * kd + m * vd + vd + hv + m * hv;

    let mut q8_elems = v * d /* output */ + d * d /* state_update */;
    let mut trunk_elems = 0usize;
    for (p, kind) in c.layers.iter().enumerate() {
        if p >= c.n_input {
            q8_elems += 2 * d * r;
        }
        match kind {
            Dory2LayerKind::Mlp => trunk_elems += 2 * d * ff,
            Dory2LayerKind::Attn => trunk_elems += 2 * d * qd + 2 * d * kvd,
            Dory2LayerKind::Gdp => trunk_elems += d * gdp_rows + vd * d,
        }
    }
    let old_mat_bytes = ((q8_elems + trunk_elems + v * d) * 2) as u64;
    let q8_bytes = |elems: usize| ((elems / 32) * 34) as u64;
    let q41_bytes = |elems: usize| ((elems / 32) * 20) as u64;
    // `token_embd` is demand-paged on the host (only active vocabulary rows fault in).
    let emb_working = ((v * d * 2) as u64).min(64 << 20);
    let new_mat_bytes = match quant {
        Dory2Quant::Bf16 | Dory2Quant::Native => old_mat_bytes,
        Dory2Quant::Q8_0 => q8_bytes(q8_elems + trunk_elems) + emb_working,
        Dory2Quant::Q4_1 => q8_bytes(q8_elems) + q41_bytes(trunk_elems) + emb_working,
    };
    base.saturating_sub(old_mat_bytes) + new_mat_bytes
}

// ---------------------------------------------------------------------------
// CPU reference forward
// ---------------------------------------------------------------------------
//
// A plain f32 forward pass, the oracle for the Metal engine. Weights stay as
// stored (BF16 in the shipped file) in the memory map and are widened one row
// at a time. Every multiply runs on up to `MAX_THREADS` threads over output
// rows. Attention keys and values are rounded to f16 when they are written,
// as both the reference build and the Metal engine store them.

use half::{bf16, f16};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// Worker threads for the CPU reference. The machine it runs on is shared.
const MAX_THREADS: usize = 6;
/// Below this many multiply-adds a job runs on the calling thread.
const PAR_MIN_WORK: usize = 1 << 18;
const F16_MAX: f32 = 65504.0;
pub(crate) const L2_EPS: f32 = 1e-6;

fn n_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(MAX_THREADS)
}

/// Split `0..n` into at most `n_threads()` ranges and run `f` on each, in
/// order. `work` (multiply-adds) decides whether threads are worth starting.
fn par_ranges<T: Send>(n: usize, work: usize, f: impl Fn(Range<usize>) -> T + Sync) -> Vec<(Range<usize>, T)> {
    let nt = if work < PAR_MIN_WORK { 1 } else { n_threads().min(n) };
    if nt <= 1 {
        return vec![(0..n, f(0..n))];
    }
    let per = n.div_ceil(nt);
    let ranges: Vec<Range<usize>> =
        (0..nt).map(|i| i * per..((i + 1) * per).min(n)).filter(|r| !r.is_empty()).collect();
    let f = &f;
    std::thread::scope(|s| {
        let hs: Vec<_> = ranges
            .into_iter()
            .map(|r| s.spawn(move || (r.clone(), f(r))))
            .collect();
        hs.into_iter().map(|h| h.join().expect("dory2 CPU worker panicked")).collect()
    })
}

/// An f16 operand as the shared prefill multiply stages it: clamped to the
/// f16 range, then rounded.
#[inline]
fn round_f16(v: f32) -> f32 {
    f16::from_f32(v.clamp(-F16_MAX, F16_MAX)).to_f32()
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// As ggml's CPU softplus.
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `out = x / sqrt(mean(x²) + eps) * w` (weight applied directly).
fn rms_norm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let mean = (ss / x.len() as f64) as f32;
    let r = 1.0 / (mean + eps).sqrt();
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

fn l2_normalise(x: &mut [f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let r = 1.0 / (ss + L2_EPS).sqrt();
    for v in x {
        *v *= r;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WType {
    F32,
    F16,
    Bf16,
}

impl WType {
    fn of(t: &gguf::TensorInfo) -> Result<Self> {
        Ok(match t.ty {
            Some(gguf::GgufType::F32) => WType::F32,
            Some(gguf::GgufType::F16) => WType::F16,
            Some(gguf::GgufType::Bf16) => WType::Bf16,
            other => bail!("tensor {} has type {other:?}; the Dory 2 CPU reference reads F32, F16 or BF16", t.name),
        })
    }
    fn size(self) -> usize {
        match self {
            WType::F32 => 4,
            WType::F16 | WType::Bf16 => 2,
        }
    }
}

fn widen_into(bytes: &[u8], ty: WType, out: &mut [f32]) {
    match ty {
        WType::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        WType::Bf16 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = f32::from_bits((u16::from_le_bytes(*c) as u32) << 16);
            }
        }
        WType::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = f16::from_bits(u16::from_le_bytes(*c)).to_f32();
            }
        }
    }
}

fn tensor_info<'a>(g: &'a Gguf, name: &str, dims: &[usize]) -> Result<&'a gguf::TensorInfo> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing tensor {name}"))?;
    let got: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    if got != dims {
        bail!("tensor {name} has dims {got:?}, expected {dims:?}");
    }
    Ok(t)
}

/// A whole tensor widened to f32 (for vectors and the small conditioning
/// matrices).
pub(crate) fn tensor_f32(g: &Gguf, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
    let t = tensor_info(g, name, dims)?;
    let ty = WType::of(t)?;
    let bytes = g.tensor_bytes(name)?;
    let mut out = vec![0f32; dims.iter().product()];
    widen_into(bytes, ty, &mut out);
    Ok(out)
}

/// `W x + b` for a row-major `out × in` f32 matrix.
fn linear_f32(w: &[f32], b: Option<&[f32]>, x: &[f32]) -> Vec<f32> {
    let n_in = x.len();
    w.chunks_exact(n_in)
        .enumerate()
        .map(|(o, row)| dot(row, x) + b.map_or(0.0, |b| b[o]))
        .collect()
}

/// A matrix left in the memory map: ggml `ne = {cols, rows}`, so row `r` is
/// contiguous and `y = W x` has `rows` outputs.
#[derive(Debug, Clone, Copy)]
struct Mat {
    off: usize,
    rows: usize,
    cols: usize,
    ty: WType,
}

impl Mat {
    fn find(g: &Gguf, name: &str, cols: usize, rows: usize) -> Result<Self> {
        let t = tensor_info(g, name, &[cols, rows])?;
        let ty = WType::of(t)?;
        let (shard, off, nbytes) = g.tensor_file_location(name)?;
        if shard != 0 {
            bail!("tensor {name} is in shard {shard}; the Dory 2 CPU reference reads single-file GGUFs");
        }
        if nbytes as usize != rows * cols * ty.size() {
            bail!("tensor {name} has {nbytes} bytes, expected {}", rows * cols * ty.size());
        }
        Ok(Mat { off: off as usize, rows, cols, ty })
    }
}

/// Rows `r0..r1` of `x · Wᵀ` for `n` tokens, as `[token][row - r0]`.
fn mm_rows(map: &[u8], m: Mat, rows: Range<usize>, x: &[f32], n: usize, half: bool) -> Vec<f32> {
    const RB: usize = 8;
    let (cols, esz) = (m.cols, m.ty.size());
    let len = rows.len();
    let mut out = vec![0f32; n * len];
    let mut buf = vec![0f32; RB * cols];
    let mut r = rows.start;
    while r < rows.end {
        let nb = RB.min(rows.end - r);
        for i in 0..nb {
            let row = &mut buf[i * cols..(i + 1) * cols];
            let off = m.off + (r + i) * cols * esz;
            widen_into(&map[off..off + cols * esz], m.ty, row);
            if half {
                for v in row.iter_mut() {
                    *v = round_f16(*v);
                }
            }
        }
        for t in 0..n {
            let xt = &x[t * cols..(t + 1) * cols];
            let o = &mut out[t * len + (r - rows.start)..];
            for i in 0..nb {
                o[i] = dot(&buf[i * cols..(i + 1) * cols], xt);
            }
        }
        r += nb;
    }
    out
}

/// Conditioning for one layer visit: the raw outputs of the layer's heads.
/// The forward uses `1 + gamma` as the scale and `1 + gate` as the gate.
#[derive(Debug, Clone, PartialEq)]
pub struct Dory2LayerCond {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub gate: Vec<f32>,
    pub adapter_gate: Vec<f32>,
}

/// Conditioning for loop `k` of a run at `K` loops.
#[derive(Debug, Clone, PartialEq)]
pub struct Dory2LoopCond {
    /// `Cond((k + 1) / K, min(K, kmax) / kmax)`, `cond_dim` wide.
    pub cond: Vec<f32>,
    /// Raw `EntryGamma(c)`; the seam scales by `1 + entry_gamma`. Unused at loop 0.
    pub entry_gamma: Vec<f32>,
    pub entry_beta: Vec<f32>,
    /// Empty when `dory2.loop_input_mixing` is false.
    pub input_mix: Vec<f32>,
    /// Raw `ExitGate(c)`; loop 0 adds 1, later loops add nothing.
    pub exit_gate: Vec<f32>,
    /// One per recurrent-block layer, in layer order.
    pub layers: Vec<Dory2LayerCond>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dory2CondK {
    pub loops: Vec<Dory2LoopCond>,
    /// `Cond(1.0, min(K, kmax) / kmax)`.
    pub output_cond: Vec<f32>,
    /// One per output-block layer, in layer order.
    pub output: Vec<Dory2LayerCond>,
}

/// Every conditioning value, for each loop count `K` in `1..=max_loops`,
/// computed in f32 from the weights.
#[derive(Debug, Clone)]
pub struct Dory2CondTables {
    per_k: Vec<Dory2CondK>,
}

/// `Cond(progress, budget)` from the conditioning MLP weights.
fn cond_vector(up_w: &[f32], up_b: &[f32], down_w: &[f32], down_b: &[f32], cond_dim: usize, progress: f32, budget: f32) -> Vec<f32> {
    let half = cond_dim / 2;
    let freq: Vec<f32> = (0..half).map(|i| (i as f32 * (-(100f32).ln() / half as f32)).exp()).collect();
    let mut e = Vec::with_capacity(2 * cond_dim);
    for v in [progress, budget] {
        let args: Vec<f32> = freq.iter().map(|&f| f * (100.0 * v)).collect();
        e.extend(args.iter().map(|a| a.cos()));
        e.extend(args.iter().map(|a| a.sin()));
    }
    let hidden: Vec<f32> = linear_f32(up_w, Some(up_b), &e).into_iter().map(silu).collect();
    linear_f32(down_w, Some(down_b), &hidden)
}

impl Dory2CondTables {
    pub fn build(g: &Gguf, cfg: &Dory2Config) -> Result<Self> {
        let (d, c) = (cfg.n_embd, cfg.cond_dim);
        if c == 0 || c % 2 != 0 {
            bail!("dory2.loop_conditioning.hidden_size {c} must be even and positive");
        }
        let up_w = tensor_f32(g, "loop_cond_up.weight", &[2 * c, c])?;
        let up_b = tensor_f32(g, "loop_cond_up.bias", &[c])?;
        let down_w = tensor_f32(g, "loop_cond_down.weight", &[c, c])?;
        let down_b = tensor_f32(g, "loop_cond_down.bias", &[c])?;
        let kmax = cfg.cond_max_loops;
        let ks: Vec<usize> = (1..=cfg.max_loops).collect();
        let budget = |k: usize| k.min(kmax) as f32 / kmax as f32;
        let loop_conds: Vec<Vec<Vec<f32>>> = ks
            .iter()
            .map(|&k| {
                (0..k)
                    .map(|i| cond_vector(&up_w, &up_b, &down_w, &down_b, c, (i + 1) as f32 / k as f32, budget(k)))
                    .collect()
            })
            .collect();
        let out_conds: Vec<Vec<f32>> =
            ks.iter().map(|&k| cond_vector(&up_w, &up_b, &down_w, &down_b, c, 1.0, budget(k))).collect();

        let head = |name: &str, n_out: usize| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((tensor_f32(g, &format!("{name}.weight"), &[c, n_out])?, tensor_f32(g, &format!("{name}.bias"), &[n_out])?))
        };
        let apply = |h: &(Vec<f32>, Vec<f32>), cv: &[f32]| linear_f32(&h.0, Some(&h.1), cv);

        let eg = head("loop_entry_gamma", d)?;
        let eb = head("loop_entry_beta", d)?;
        let ex = head("loop_exit_gate", d)?;
        let im = if cfg.input_mixing { Some(head("loop_input_mix", d)?) } else { None };

        let layer_cond = |p: usize, cvs: &[&[f32]]| -> Result<Vec<Dory2LayerCond>> {
            let gm = head(&format!("blk.{p}.loop_gamma"), d)?;
            let bt = head(&format!("blk.{p}.loop_beta"), d)?;
            let gt = head(&format!("blk.{p}.loop_gate"), d)?;
            let ag = head(&format!("blk.{p}.loop_adapter_gate"), cfg.adapter_rank)?;
            Ok(cvs
                .iter()
                .map(|cv| Dory2LayerCond {
                    gamma: apply(&gm, cv),
                    beta: apply(&bt, cv),
                    gate: apply(&gt, cv),
                    adapter_gate: apply(&ag, cv),
                })
                .collect())
        };

        // Every (K, k) loop vector in one list, so each layer's heads are read once.
        let flat: Vec<&[f32]> = loop_conds.iter().flat_map(|v| v.iter().map(|x| x.as_slice())).collect();
        let mut rec_layers: Vec<Vec<Dory2LayerCond>> = Vec::with_capacity(cfg.n_recurrent);
        for p in cfg.recurrent_range() {
            rec_layers.push(layer_cond(p, &flat)?);
        }
        let outs: Vec<&[f32]> = out_conds.iter().map(|v| v.as_slice()).collect();
        let mut out_layers: Vec<Vec<Dory2LayerCond>> = Vec::with_capacity(cfg.n_output);
        for p in cfg.output_range() {
            out_layers.push(layer_cond(p, &outs)?);
        }

        let mut per_k = Vec::with_capacity(ks.len());
        let mut fi = 0;
        for (ki, &k) in ks.iter().enumerate() {
            let mut loops = Vec::with_capacity(k);
            for cv in &loop_conds[ki] {
                loops.push(Dory2LoopCond {
                    cond: cv.clone(),
                    entry_gamma: apply(&eg, cv),
                    entry_beta: apply(&eb, cv),
                    input_mix: im.as_ref().map_or_else(Vec::new, |h| apply(h, cv)),
                    exit_gate: apply(&ex, cv),
                    layers: rec_layers.iter().map(|l| l[fi].clone()).collect(),
                });
                fi += 1;
            }
            per_k.push(Dory2CondK {
                loops,
                output_cond: out_conds[ki].clone(),
                output: out_layers.iter().map(|l| l[ki].clone()).collect(),
            });
        }
        Ok(Self { per_k })
    }

    /// Tables for a run at `loops` loops (`1..=max_loops`).
    pub fn for_loops(&self, loops: usize) -> &Dory2CondK {
        assert!(
            (1..=self.per_k.len()).contains(&loops),
            "loop count {loops} is outside 1..={}",
            self.per_k.len()
        );
        &self.per_k[loops - 1]
    }

    pub fn max_loops(&self) -> usize {
        self.per_k.len()
    }
}

/// Offsets (in floats) of one layer visit's conditioning in the table.
#[derive(Debug, Clone, Copy)]
pub struct LayerOff {
    pub gamma: u32,
    pub beta: u32,
    pub gate: u32,
    pub adapter_gate: u32,
}

pub struct LoopOff {
    pub entry_gamma: u32,
    pub entry_beta: u32,
    pub input_mix: u32,
    pub exit_gate: u32,
    /// One per recurrent-block layer.
    pub layers: Vec<LayerOff>,
}

pub struct CondOffK {
    pub loops: Vec<LoopOff>,
    /// One per output-block layer.
    pub output: Vec<LayerOff>,
}

/// The conditioning table: every vector for every loop count up to
/// `max_loops`, and where each one starts.
pub fn build_cond_table(cfg: &Dory2Config, tables: &Dory2CondTables, max_loops: usize) -> (Vec<f32>, Vec<CondOffK>) {
    let mut tab: Vec<f32> = Vec::new();
    let mut put = |v: &[f32]| -> u32 {
        let o = tab.len() as u32;
        tab.extend_from_slice(v);
        o
    };
    let mut out = Vec::with_capacity(max_loops);
    for k in 1..=max_loops {
        let ck = tables.for_loops(k);
        let mut layer = |l: &crate::dory2::Dory2LayerCond| LayerOff {
            gamma: put(&l.gamma),
            beta: put(&l.beta),
            gate: put(&l.gate),
            adapter_gate: put(&l.adapter_gate),
        };
        let mut loops = Vec::with_capacity(k);
        for lc in &ck.loops {
            let layers: Vec<LayerOff> = lc.layers.iter().map(&mut layer).collect();
            loops.push(LoopOff { entry_gamma: 0, entry_beta: 0, input_mix: 0, exit_gate: 0, layers });
        }
        let output: Vec<LayerOff> = ck.output.iter().map(&mut layer).collect();
        for (lo, lc) in loops.iter_mut().zip(&ck.loops) {
            lo.entry_gamma = put(&lc.entry_gamma);
            lo.entry_beta = put(&lc.entry_beta);
            lo.input_mix = if cfg.input_mixing { put(&lc.input_mix) } else { 0 };
            lo.exit_gate = put(&lc.exit_gate);
        }
        out.push(CondOffK { loops, output });
    }
    (tab, out)
}

/// One DeltaProduct layer's weights widened to f32, row-major `out × in`.
/// For `cpu_gdp_step` and tests; the forward keeps weights in the map.
#[derive(Debug, Clone)]
pub struct GdpWeightsF32 {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wz: Vec<f32>,
    pub wa: Vec<f32>,
    pub wb: Vec<f32>,
    /// `-exp(A_log)`, one per value head.
    pub ssm_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `[channel][tap]`, the last tap on the current token.
    pub conv: Vec<f32>,
    pub norm: Vec<f32>,
    pub wout: Vec<f32>,
}

/// DeltaProduct tensor shapes for one layer: `(name suffix, dims)`.
pub(crate) fn gdp_dims(cfg: &Dory2Config) -> [(&'static str, Vec<usize>); 11] {
    let (d, m) = (cfg.n_embd, cfg.gdp_householder);
    let kd = cfg.gdp_key_heads * cfg.gdp_key_dim;
    let vd = cfg.gdp_val_heads * cfg.gdp_val_dim;
    let hv = cfg.gdp_val_heads;
    [
        ("attn_q.weight", vec![d, kd]),
        ("attn_k.weight", vec![d, m * kd]),
        ("attn_v.weight", vec![d, m * vd]),
        ("attn_gate.weight", vec![d, vd]),
        ("ssm_alpha.weight", vec![d, hv]),
        ("ssm_beta.weight", vec![d, m * hv]),
        ("ssm_a", vec![hv]),
        ("ssm_dt.bias", vec![hv]),
        ("ssm_conv1d.weight", vec![cfg.gdp_conv_kernel, cfg.conv_dim()]),
        ("ssm_norm.weight", vec![vd]),
        ("ssm_out.weight", vec![vd, d]),
    ]
}

impl GdpWeightsF32 {
    pub fn from_gguf(g: &Gguf, cfg: &Dory2Config, layer: usize) -> Result<Self> {
        if cfg.layers.get(layer) != Some(&Dory2LayerKind::Gdp) {
            bail!("layer {layer} is not a DeltaProduct layer");
        }
        let mut v: Vec<Vec<f32>> = Vec::with_capacity(11);
        for (suffix, dims) in gdp_dims(cfg) {
            v.push(tensor_f32(g, &format!("blk.{layer}.{suffix}"), &dims)?);
        }
        let mut it = v.into_iter();
        let mut next = || it.next().unwrap();
        Ok(Self {
            wq: next(),
            wk: next(),
            wv: next(),
            wz: next(),
            wa: next(),
            wb: next(),
            ssm_a: next(),
            dt_bias: next(),
            conv: next(),
            norm: next(),
            wout: next(),
        })
    }
}

// The DeltaProduct steps below are shared by `cpu_gdp_step` and the batched
// forward, so the step test covers the forward's arithmetic.

/// Steps 3–4 for one token. `mixed` is the step-2 vector `v | k | q`
/// (`conv_dim`). `tail` holds the previous `kernel - 1` such vectors, oldest
/// first (`[tap][channel]`), and is shifted to include `mixed`. `out` gets the
/// convolved, SiLU'd channels with each key and query head L2-normalised.
fn gdp_conv_norm(cfg: &Dory2Config, conv_w: &[f32], mixed: &[f32], tail: &mut [f32], out: &mut [f32]) {
    let cd = cfg.conv_dim();
    let ker = cfg.gdp_conv_kernel;
    for c in 0..cd {
        let w = &conv_w[c * ker..(c + 1) * ker];
        let mut acc = w[ker - 1] * mixed[c];
        for i in 0..ker - 1 {
            acc += w[i] * tail[i * cd + c];
        }
        out[c] = silu(acc);
    }
    if ker > 1 {
        tail.copy_within(cd.., 0);
        tail[(ker - 2) * cd..].copy_from_slice(mixed);
    }
    let m = cfg.gdp_householder;
    let dk = cfg.gdp_key_dim;
    let vd = cfg.gdp_val_heads * cfg.gdp_val_dim;
    for head in out[m * vd..].chunks_exact_mut(dk) {
        l2_normalise(head);
    }
}

/// Step 6 for one token: `g` per value head and `beta` as `[step][head]`.
fn gdp_gates(cfg: &Dory2Config, ssm_a: &[f32], dt_bias: &[f32], a: &[f32], b: &[f32], g: &mut [f32], beta: &mut [f32]) {
    for h in 0..cfg.gdp_val_heads {
        g[h] = ssm_a[h] * softplus(a[h] + dt_bias[h]);
    }
    for (o, &x) in beta.iter_mut().zip(b) {
        *o = sigmoid(x);
    }
}

/// Step 7 for value head `h` of one token. `s` is that head's state, stored
/// value-major: `s[c * key_dim + i] = S[i][c]`. `o` gets `dv` outputs.
fn gdp_head(cfg: &Dory2Config, h: usize, conv: &[f32], g: f32, beta: &[f32], s: &mut [f32], o: &mut [f32]) {
    let (m, dk, dv) = (cfg.gdp_householder, cfg.gdp_key_dim, cfg.gdp_val_dim);
    let (hv, hk) = (cfg.gdp_val_heads, cfg.gdp_key_heads);
    let (kd, vd) = (hk * dk, hv * dv);
    let kh = h / (hv / hk);
    let decay = g.exp();
    for x in s.iter_mut() {
        *x *= decay;
    }
    for j in 0..m {
        let k = &conv[m * vd + j * kd + kh * dk..][..dk];
        let v = &conv[j * vd + h * dv..][..dv];
        let bj = beta[j * hv + h];
        for (c, row) in s.chunks_exact_mut(dk).enumerate() {
            let delta = (v[c] - dot(row, k)) * bj;
            for (r, &ki) in row.iter_mut().zip(k) {
                *r += ki * delta;
            }
        }
    }
    let q = &conv[m * vd + m * kd + kh * dk..][..dk];
    let scale = 1.0 / (dk as f32).sqrt();
    for (c, row) in s.chunks_exact(dk).enumerate() {
        o[c] = dot(row, q) * scale;
    }
}

/// Step 8: `o ⊙ silu(z)`, RMSNorm over `key_heads` groups, times `ssm_norm`.
fn gdp_gate_norm(cfg: &Dory2Config, o: &[f32], z: &[f32], norm_w: &[f32], out: &mut [f32]) {
    let gated: Vec<f32> = o.iter().zip(z).map(|(&a, &b)| a * silu(b)).collect();
    let gsz = gated.len() / cfg.gdp_key_heads;
    for ((x, w), y) in gated.chunks_exact(gsz).zip(norm_w.chunks_exact(gsz)).zip(out.chunks_exact_mut(gsz)) {
        rms_norm_into(x, w, cfg.rms_eps, y);
    }
}

/// One token through a DeltaProduct layer (the design doc's steps 1–9) with
/// f32 weights. `y` is the conditioned, normalised input (`n_embd`);
/// `conv_tail` is `(kernel - 1) × conv_dim` and `state` is
/// `val_heads × key_dim × val_dim` (layouts as in the forward); `out` gets
/// `n_embd` values.
pub fn cpu_gdp_step(cfg: &Dory2Config, w: &GdpWeightsF32, y: &[f32], conv_tail: &mut [f32], state: &mut [f32], out: &mut [f32]) {
    let p = cpu_gdp_project(w, y);
    let pre = cpu_gdp_mix(cfg, w, &p, conv_tail, state);
    out.copy_from_slice(&linear_f32(&w.wout, None, &pre));
}

/// Step 1's six projections of one token, in the orderings of the design doc.
#[derive(Debug, Clone)]
pub struct GdpProjF32 {
    /// `[key head][key dim]`.
    pub q: Vec<f32>,
    /// `[step][key head][key dim]`.
    pub k: Vec<f32>,
    /// `[step][value head][value dim]`.
    pub v: Vec<f32>,
    /// `[value head][value dim]`.
    pub z: Vec<f32>,
    /// `[value head]`.
    pub a: Vec<f32>,
    /// `[step][value head]`.
    pub b: Vec<f32>,
}

/// Step 1 of `cpu_gdp_step`: the projections of `y`.
pub fn cpu_gdp_project(w: &GdpWeightsF32, y: &[f32]) -> GdpProjF32 {
    GdpProjF32 {
        q: linear_f32(&w.wq, None, y),
        k: linear_f32(&w.wk, None, y),
        v: linear_f32(&w.wv, None, y),
        z: linear_f32(&w.wz, None, y),
        a: linear_f32(&w.wa, None, y),
        b: linear_f32(&w.wb, None, y),
    }
}

/// Steps 2–8 of `cpu_gdp_step` from the projections: updates `conv_tail` and
/// `state` and returns the `val_heads × val_dim` vector that feeds the output
/// projection. Reads only `ssm_a`, `dt_bias`, `conv` and `norm` from `w`.
pub fn cpu_gdp_mix(cfg: &Dory2Config, w: &GdpWeightsF32, p: &GdpProjF32, conv_tail: &mut [f32], state: &mut [f32]) -> Vec<f32> {
    let (hv, dk, dv) = (cfg.gdp_val_heads, cfg.gdp_key_dim, cfg.gdp_val_dim);
    let mixed = [p.v.as_slice(), &p.k, &p.q].concat();
    let mut conv = vec![0f32; cfg.conv_dim()];
    gdp_conv_norm(cfg, &w.conv, &mixed, conv_tail, &mut conv);
    let mut g = vec![0f32; hv];
    let mut beta = vec![0f32; p.b.len()];
    gdp_gates(cfg, &w.ssm_a, &w.dt_bias, &p.a, &p.b, &mut g, &mut beta);
    let mut o = vec![0f32; hv * dv];
    for h in 0..hv {
        gdp_head(cfg, h, &conv, g[h], &beta, &mut state[h * dk * dv..(h + 1) * dk * dv], &mut o[h * dv..(h + 1) * dv]);
    }
    let mut pre = vec![0f32; hv * dv];
    gdp_gate_norm(cfg, &o, &p.z, &w.norm, &mut pre);
    pre
}

struct GdpW {
    q: Mat,
    k: Mat,
    v: Mat,
    z: Mat,
    a: Mat,
    b: Mat,
    out: Mat,
    ssm_a: Vec<f32>,
    dt_bias: Vec<f32>,
    conv: Vec<f32>,
    norm: Vec<f32>,
}

enum MixerW {
    Mlp { up: Mat, down: Mat },
    Attn { q: Mat, k: Mat, v: Mat, o: Mat },
    Gdp(GdpW),
}

struct LayerW {
    norm: Vec<f32>,
    /// `(down, up)` for conditioned layers.
    adapter: Option<(Mat, Mat)>,
    mixer: MixerW,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Dory2CpuOpts {
    /// Round weights and activations to f16 (activations clamped to ±65504
    /// first) in every multiply of an `eval` call of more than one token, and
    /// stage attention queries, probabilities and outputs as f16 there, as the
    /// shared Metal prefill kernels do. Single-token calls stay exact f32.
    pub half_operands_in_batches: bool,
}

/// One attention visit's cache. Values are f16-rounded, held as f32.
#[derive(Debug, Clone, Default)]
pub struct Dory2KvCache {
    /// `[token][kv head][head dim]`.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// One DeltaProduct visit's recurrent state.
#[derive(Debug, Clone)]
pub struct Dory2GdpState {
    /// Previous `kernel - 1` pre-convolution vectors, `[tap][channel]`, oldest first.
    pub conv_tail: Vec<f32>,
    /// `[value head][value][key]`.
    pub s: Vec<f32>,
}

/// Per-sequence state: one cache per attention visit and one recurrent state
/// per DeltaProduct visit (`per_loop` mode), indexed by `Dory2Visit::slot`.
#[derive(Debug, Clone)]
pub struct Dory2CpuState {
    pub loops: usize,
    pub n_tokens: usize,
    pub kv: Vec<Dory2KvCache>,
    pub gdp: Vec<Dory2GdpState>,
    schedule: Vec<Dory2Visit>,
}

pub struct Dory2Cpu {
    cfg: Dory2Config,
    opts: Dory2CpuOpts,
    map: Arc<memmap2::Mmap>,
    embd: Mat,
    output: Mat,
    output_norm: Vec<f32>,
    entry_norm: Vec<f32>,
    state_update: Mat,
    state_update_b: Vec<f32>,
    /// `softplus(state_alpha)`.
    alpha: Vec<f32>,
    layers: Vec<LayerW>,
    cond: Dory2CondTables,
}

impl Dory2Cpu {
    pub fn open(g: &Gguf, opts: Dory2CpuOpts) -> Result<Self> {
        let cfg = Dory2Config::from_gguf(g)?;
        let (map, _) = g.primary_mapping();
        let d = cfg.n_embd;
        let mat = |name: &str, cols: usize, rows: usize| Mat::find(g, name, cols, rows);
        let embd = mat("token_embd.weight", d, cfg.n_vocab)?;
        let output = mat("output.weight", d, cfg.n_vocab)?;
        let output_norm = tensor_f32(g, "output_norm.weight", &[d])?;
        let entry_norm = tensor_f32(g, "loop_entry_norm.weight", &[d])?;
        let state_update = mat("state_update.weight", d, d)?;
        let state_update_b = tensor_f32(g, "state_update.bias", &[d])?;
        let alpha = tensor_f32(g, "state_alpha.weight", &[d])?.into_iter().map(softplus).collect();
        let (qd, kvd) = (cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim);
        let mut layers = Vec::with_capacity(cfg.layers.len());
        for (p, &kind) in cfg.layers.iter().enumerate() {
            let norm = tensor_f32(g, &format!("blk.{p}.attn_norm.weight"), &[d])?;
            let adapter = if p >= cfg.n_input {
                Some((
                    mat(&format!("blk.{p}.loop_adapter_down.weight"), d, cfg.adapter_rank)?,
                    mat(&format!("blk.{p}.loop_adapter_up.weight"), cfg.adapter_rank, d)?,
                ))
            } else {
                None
            };
            let mixer = match kind {
                Dory2LayerKind::Mlp => MixerW::Mlp {
                    up: mat(&format!("blk.{p}.ffn_up.weight"), d, cfg.n_ff)?,
                    down: mat(&format!("blk.{p}.ffn_down.weight"), cfg.n_ff, d)?,
                },
                Dory2LayerKind::Attn => MixerW::Attn {
                    q: mat(&format!("blk.{p}.attn_q.weight"), d, qd)?,
                    k: mat(&format!("blk.{p}.attn_k.weight"), d, kvd)?,
                    v: mat(&format!("blk.{p}.attn_v.weight"), d, kvd)?,
                    o: mat(&format!("blk.{p}.attn_output.weight"), qd, d)?,
                },
                Dory2LayerKind::Gdp => {
                    let dims = gdp_dims(&cfg);
                    let m = |i: usize| mat(&format!("blk.{p}.{}", dims[i].0), dims[i].1[0], dims[i].1[1]);
                    let v = |i: usize| tensor_f32(g, &format!("blk.{p}.{}", dims[i].0), &dims[i].1);
                    MixerW::Gdp(GdpW {
                        q: m(0)?,
                        k: m(1)?,
                        v: m(2)?,
                        z: m(3)?,
                        a: m(4)?,
                        b: m(5)?,
                        ssm_a: v(6)?,
                        dt_bias: v(7)?,
                        conv: v(8)?,
                        norm: v(9)?,
                        out: m(10)?,
                    })
                }
            };
            layers.push(LayerW { norm, adapter, mixer });
        }
        let cond = Dory2CondTables::build(g, &cfg)?;
        Ok(Self {
            cfg,
            opts,
            map,
            embd,
            output,
            output_norm,
            entry_norm,
            state_update,
            state_update_b,
            alpha,
            layers,
            cond,
        })
    }

    pub fn config(&self) -> &Dory2Config {
        &self.cfg
    }

    pub fn cond(&self) -> &Dory2CondTables {
        &self.cond
    }

    pub fn new_state(&self, loops: usize) -> Dory2CpuState {
        assert!(
            (1..=self.cfg.max_loops).contains(&loops),
            "loop count {loops} is outside 1..={}",
            self.cfg.max_loops
        );
        let c = &self.cfg;
        let gdp = Dory2GdpState {
            conv_tail: vec![0.0; (c.gdp_conv_kernel - 1) * c.conv_dim()],
            s: vec![0.0; c.gdp_val_heads * c.gdp_key_dim * c.gdp_val_dim],
        };
        Dory2CpuState {
            loops,
            n_tokens: 0,
            kv: vec![Dory2KvCache::default(); c.attn_caches(loops)],
            gdp: vec![gdp; c.gdp_instances(loops)],
            schedule: c.schedule(loops),
        }
    }

    /// Feed `ids` as one batch; returns logits `[ids.len()][n_vocab]`.
    pub fn eval(&self, st: &mut Dory2CpuState, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.forward(st, ids, true)
    }

    /// As `eval`, but computes logits for the last token only.
    pub fn eval_last(&self, st: &mut Dory2CpuState, ids: &[u32]) -> Result<Vec<f32>> {
        Ok(self.forward(st, ids, false)?.pop().unwrap_or_default())
    }

    fn matmul(&self, m: Mat, x: &[f32], n: usize, half: bool) -> Vec<f32> {
        debug_assert_eq!(x.len(), n * m.cols);
        let rounded: Vec<f32>;
        let x = if half {
            rounded = x.iter().map(|&v| round_f16(v)).collect();
            &rounded[..]
        } else {
            x
        };
        let map = &self.map[..];
        let parts = par_ranges(m.rows, m.rows * m.cols * n, |r| mm_rows(map, m, r, x, n, half));
        if parts.len() == 1 {
            return parts.into_iter().next().unwrap().1;
        }
        let mut out = vec![0f32; n * m.rows];
        for (r, c) in parts {
            let len = r.len();
            for t in 0..n {
                out[t * m.rows + r.start..][..len].copy_from_slice(&c[t * len..(t + 1) * len]);
            }
        }
        out
    }

    fn forward(&self, st: &mut Dory2CpuState, ids: &[u32], all_logits: bool) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let n = ids.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(&bad) = ids.iter().find(|&&id| id as usize >= c.n_vocab) {
            bail!("token id {bad} is outside the vocabulary of {}", c.n_vocab);
        }
        let half = self.opts.half_operands_in_batches && n > 1;
        let d = c.n_embd;
        let mut x = vec![0f32; n * d];
        for (t, &id) in ids.iter().enumerate() {
            let e = self.embd;
            let off = e.off + id as usize * d * e.ty.size();
            widen_into(&self.map[off..off + d * e.ty.size()], e.ty, &mut x[t * d..(t + 1) * d]);
        }
        let condk = self.cond.for_loops(st.loops);
        let schedule = std::mem::take(&mut st.schedule);
        let mut visits = schedule.iter();

        for _ in c.input_range() {
            self.layer(st, *visits.next().unwrap(), &mut x, n, None, half);
        }
        let h_in = x;
        let mut s = h_in.clone();
        for (k, lc) in condk.loops.iter().enumerate() {
            let x_loop: Vec<f32> = s.iter().zip(&h_in).map(|(a, b)| a + b).collect();
            let mut cur = x_loop.clone();
            if k > 0 {
                for t in 0..n {
                    let row = &mut cur[t * d..(t + 1) * d];
                    rms_norm_into(&x_loop[t * d..(t + 1) * d], &self.entry_norm, c.rms_eps, row);
                    for i in 0..d {
                        row[i] = row[i] * (1.0 + lc.entry_gamma[i]) + lc.entry_beta[i];
                        if c.input_mixing {
                            row[i] += h_in[t * d + i] * lc.input_mix[i];
                        }
                    }
                }
            }
            for (li, _) in c.recurrent_range().enumerate() {
                self.layer(st, *visits.next().unwrap(), &mut cur, n, Some(&lc.layers[li]), half);
            }
            let su = self.matmul(self.state_update, &x_loop, n, half);
            let prior = if k == 0 { 1.0 } else { 0.0 };
            for t in 0..n {
                for i in 0..d {
                    let j = t * d + i;
                    let beta = sigmoid(su[j] + self.state_update_b[i]) * self.alpha[i];
                    let s_new = s[j] + beta * (cur[j] - s[j]);
                    let gate = lc.exit_gate[i] + prior;
                    s[j] += gate * (s_new - s[j]);
                }
            }
        }
        let mut x = s;
        for (li, _) in c.output_range().enumerate() {
            self.layer(st, *visits.next().unwrap(), &mut x, n, Some(&condk.output[li]), half);
        }
        debug_assert!(visits.next().is_none());
        st.schedule = schedule;
        st.n_tokens += n;

        let first = if all_logits { 0 } else { n - 1 };
        let rows = n - first;
        let mut normed = vec![0f32; rows * d];
        for t in 0..rows {
            rms_norm_into(&x[(first + t) * d..(first + t + 1) * d], &self.output_norm, c.rms_eps, &mut normed[t * d..(t + 1) * d]);
        }
        let logits = self.matmul(self.output, &normed, rows, half && rows > 1);
        Ok(logits.chunks_exact(c.n_vocab).map(|r| r.to_vec()).collect())
    }

    fn layer(&self, st: &mut Dory2CpuState, visit: Dory2Visit, x: &mut [f32], n: usize, cond: Option<&Dory2LayerCond>, half: bool) {
        let c = &self.cfg;
        let d = c.n_embd;
        let lw = &self.layers[visit.layer];
        let mut y = vec![0f32; n * d];
        for t in 0..n {
            rms_norm_into(&x[t * d..(t + 1) * d], &lw.norm, c.rms_eps, &mut y[t * d..(t + 1) * d]);
        }
        if let Some(cd) = cond {
            for row in y.chunks_exact_mut(d) {
                for i in 0..d {
                    row[i] = row[i] * (1.0 + cd.gamma[i]) + cd.beta[i];
                }
            }
            let (down, up) = lw.adapter.expect("conditioned layer without adapter");
            let mut a = self.matmul(down, &y, n, half);
            for row in a.chunks_exact_mut(c.adapter_rank) {
                for (v, &g) in row.iter_mut().zip(&cd.adapter_gate) {
                    *v *= g;
                }
            }
            let u = self.matmul(up, &a, n, half);
            for (v, a) in y.iter_mut().zip(&u) {
                *v += a;
            }
        }
        let mut out = match &lw.mixer {
            MixerW::Mlp { up, down } => {
                let mut h = self.matmul(*up, &y, n, half);
                for v in h.iter_mut() {
                    let r = v.max(0.0);
                    *v = r * r;
                }
                self.matmul(*down, &h, n, half)
            }
            MixerW::Attn { q, k, v, o } => {
                let kv = &mut st.kv[visit.slot];
                let a = self.attention(*q, *k, *v, kv, &y, n, half);
                self.matmul(*o, &a, n, half)
            }
            MixerW::Gdp(w) => {
                let gs = &mut st.gdp[visit.slot];
                self.gdp(w, gs, &y, n, half)
            }
        };
        if let Some(cd) = cond {
            for row in out.chunks_exact_mut(d) {
                for (v, &g) in row.iter_mut().zip(&cd.gate) {
                    *v *= 1.0 + g;
                }
            }
        }
        for (xv, o) in x.iter_mut().zip(&out) {
            *xv += o;
        }
    }

    /// Causal attention without positions; returns `[token][head][dim]`.
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, wq: Mat, wk: Mat, wv: Mat, kv: &mut Dory2KvCache, y: &[f32], n: usize, half: bool) -> Vec<f32> {
        let c = &self.cfg;
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let mut q = self.matmul(wq, y, n, half);
        let k = self.matmul(wk, y, n, half);
        let v = self.matmul(wv, y, n, half);
        let pos0 = kv.k.len() / (nkv * hd);
        kv.k.extend(k.iter().map(|&x| f16::from_f32(x).to_f32()));
        kv.v.extend(v.iter().map(|&x| f16::from_f32(x).to_f32()));
        if half {
            for x in q.iter_mut() {
                *x = round_f16(*x);
            }
        }
        let (kc, vc) = (&kv.k, &kv.v);
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let work = n * (pos0 + n) * nh * hd * 2;
        let parts = par_ranges(n, work, |r| {
            let mut out = vec![0f32; r.len() * nh * hd];
            let mut p = Vec::new();
            for (ti, t) in r.enumerate() {
                let len = pos0 + t + 1;
                for h in 0..nh {
                    let kh = h / group;
                    let qh = &q[(t * nh + h) * hd..][..hd];
                    p.clear();
                    p.extend((0..len).map(|j| dot(qh, &kc[(j * nkv + kh) * hd..][..hd]) * scale));
                    let mx = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for e in p.iter_mut() {
                        *e = (*e - mx).exp();
                        sum += *e;
                    }
                    let o = &mut out[(ti * nh + h) * hd..][..hd];
                    for (j, &e) in p.iter().enumerate() {
                        let w = if half { round_f16(e / sum) } else { e / sum };
                        let vj = &vc[(j * nkv + kh) * hd..][..hd];
                        for (ov, &vv) in o.iter_mut().zip(vj) {
                            *ov += w * vv;
                        }
                    }
                    if half {
                        for ov in o.iter_mut() {
                            *ov = round_f16(*ov);
                        }
                    }
                }
            }
            out
        });
        parts.into_iter().flat_map(|(_, v)| v).collect()
    }

    /// A DeltaProduct layer over `n` tokens; returns `[token][n_embd]`.
    fn gdp(&self, w: &GdpW, gs: &mut Dory2GdpState, y: &[f32], n: usize, half: bool) -> Vec<f32> {
        let c = &self.cfg;
        let (m, hv, dk, dv) = (c.gdp_householder, c.gdp_val_heads, c.gdp_key_dim, c.gdp_val_dim);
        let (kd, vd, cd) = (c.gdp_key_heads * dk, hv * dv, c.conv_dim());
        let q = self.matmul(w.q, y, n, half);
        let k = self.matmul(w.k, y, n, half);
        let v = self.matmul(w.v, y, n, half);
        let z = self.matmul(w.z, y, n, half);
        let a = self.matmul(w.a, y, n, half);
        let b = self.matmul(w.b, y, n, half);
        let mut conv = vec![0f32; n * cd];
        let mut g = vec![0f32; n * hv];
        let mut beta = vec![0f32; n * m * hv];
        let mut mixed = vec![0f32; cd];
        for t in 0..n {
            mixed[..m * vd].copy_from_slice(&v[t * m * vd..(t + 1) * m * vd]);
            mixed[m * vd..m * vd + m * kd].copy_from_slice(&k[t * m * kd..(t + 1) * m * kd]);
            mixed[m * vd + m * kd..].copy_from_slice(&q[t * kd..(t + 1) * kd]);
            gdp_conv_norm(c, &w.conv, &mixed, &mut gs.conv_tail, &mut conv[t * cd..(t + 1) * cd]);
            gdp_gates(
                c,
                &w.ssm_a,
                &w.dt_bias,
                &a[t * hv..(t + 1) * hv],
                &b[t * m * hv..(t + 1) * m * hv],
                &mut g[t * hv..(t + 1) * hv],
                &mut beta[t * m * hv..(t + 1) * m * hv],
            );
        }
        let hs = dk * dv;
        let state = &gs.s;
        let work = n * hv * hs * (2 * m + 2);
        // Each worker runs its heads over every token in order and returns
        // the heads' new state and outputs.
        let parts = par_ranges(hv, work, |heads| {
            let mut s = state[heads.start * hs..heads.end * hs].to_vec();
            let nh = heads.len();
            let mut o = vec![0f32; n * nh * dv];
            for t in 0..n {
                for (hi, h) in heads.clone().enumerate() {
                    gdp_head(
                        c,
                        h,
                        &conv[t * cd..(t + 1) * cd],
                        g[t * hv + h],
                        &beta[t * m * hv..(t + 1) * m * hv],
                        &mut s[hi * hs..(hi + 1) * hs],
                        &mut o[(t * nh + hi) * dv..(t * nh + hi + 1) * dv],
                    );
                }
            }
            (s, o)
        });
        let mut o_all = vec![0f32; n * vd];
        for (heads, (s, o)) in parts {
            gs.s[heads.start * hs..heads.end * hs].copy_from_slice(&s);
            let w_len = heads.len() * dv;
            for t in 0..n {
                o_all[t * vd + heads.start * dv..][..w_len].copy_from_slice(&o[t * w_len..(t + 1) * w_len]);
            }
        }
        let mut pre = vec![0f32; n * vd];
        for t in 0..n {
            gdp_gate_norm(c, &o_all[t * vd..(t + 1) * vd], &z[t * vd..(t + 1) * vd], &w.norm, &mut pre[t * vd..(t + 1) * vd]);
        }
        self.matmul(w.out, &pre, n, half)
    }
}

// ---------------------------------------------------------------------------
// Toy checkpoint
// ---------------------------------------------------------------------------

/// The shipped model's `dory2.layer_pattern`, also used by the toy file.
pub const DORY2_LAYER_PATTERN: &str = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";

#[derive(Debug, Clone, Copy, Default)]
pub struct Dory2ToyOpts {
    pub seed: u64,
    /// `(token, bias)`: raise that token's logit by about `bias` or more at
    /// every position. Every embedding gets a large positive channel 0 that
    /// no layer writes to, and the token's output row reads only that channel.
    pub logit_bias: Option<(u32, f32)>,
}

enum ToyKv {
    Str(String),
    U32(u32),
    F32(f32),
    Bool(bool),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
}

struct ToyTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: u32,
    data: Vec<u8>,
}

struct ToyWriter {
    seed: u64,
    tensors: Vec<ToyTensor>,
}

impl ToyWriter {
    fn rng(&self, name: &str) -> impl FnMut() -> f32 {
        // FNV-1a of the name, mixed with the seed: each tensor its own stream.
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in name.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        let mut s = (h ^ self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn uniform(&self, name: &str, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let mut r = self.rng(name);
        (0..n).map(|_| lo + (r() + 1.0) * 0.5 * (hi - lo)).collect()
    }

    fn push_f32(&mut self, name: &str, dims: &[usize], vals: &[f32]) {
        self.tensors.push(ToyTensor {
            name: name.to_string(),
            dims: dims.iter().map(|&d| d as u64).collect(),
            ggml_type: 0,
            data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
    }

    fn push_bf16(&mut self, name: &str, cols: usize, rows: usize, vals: &[f32]) {
        self.tensors.push(ToyTensor {
            name: name.to_string(),
            dims: vec![cols as u64, rows as u64],
            ggml_type: 30,
            data: vals.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect(),
        });
    }

    /// A vector `lo..hi`.
    fn vec(&mut self, name: &str, n: usize, lo: f32, hi: f32) {
        let v = self.uniform(name, n, lo, hi);
        self.push_f32(name, &[n], &v);
    }

    /// An `n_in → n_out` BF16 matrix whose outputs have about `gain` times
    /// the rms of its inputs.
    fn mat_vals(&self, name: &str, n_in: usize, n_out: usize, gain: f32) -> Vec<f32> {
        let a = gain * (3.0 / n_in as f32).sqrt();
        self.uniform(name, n_in * n_out, -a, a)
    }

    fn mat(&mut self, name: &str, n_in: usize, n_out: usize, gain: f32) {
        let v = self.mat_vals(name, n_in, n_out, gain);
        self.push_bf16(name, n_in, n_out, &v);
    }

    /// A residual writer: with a logit bias, its output row 0 is zero.
    fn writer(&mut self, name: &str, n_in: usize, n_out: usize, gain: f32, keep_ch0: bool) {
        let mut v = self.mat_vals(name, n_in, n_out, gain);
        if keep_ch0 {
            v[..n_in].fill(0.0);
        }
        self.push_bf16(name, n_in, n_out, &v);
    }

    /// `name.weight` (`n_in → n_out`) and `name.bias` in `±bias`.
    fn linear(&mut self, name: &str, n_in: usize, n_out: usize, gain: f32, bias: (f32, f32)) {
        self.mat(&format!("{name}.weight"), n_in, n_out, gain);
        self.vec(&format!("{name}.bias"), n_out, bias.0, bias.1);
    }
}

/// gpt2 byte-level encoding of one byte.
fn gpt2_byte_char(b: u8) -> char {
    let printable = |x: u8| (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x);
    if printable(b) {
        return char::from_u32(b as u32).unwrap();
    }
    let n = (0..b).filter(|&x| !printable(x)).count() as u32;
    char::from_u32(256 + n).unwrap()
}

fn write_gguf_file(path: &Path, kvs: &[(&str, ToyKv)], tensors: &[ToyTensor]) -> Result<()> {
    const ALIGN: usize = 32;
    fn put_str(v: &mut Vec<u8>, s: &str) {
        v.extend_from_slice(&(s.len() as u64).to_le_bytes());
        v.extend_from_slice(s.as_bytes());
    }
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    h.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        put_str(&mut h, k);
        match v {
            ToyKv::Str(s) => {
                h.extend_from_slice(&8u32.to_le_bytes());
                put_str(&mut h, s);
            }
            ToyKv::U32(x) => {
                h.extend_from_slice(&4u32.to_le_bytes());
                h.extend_from_slice(&x.to_le_bytes());
            }
            ToyKv::F32(x) => {
                h.extend_from_slice(&6u32.to_le_bytes());
                h.extend_from_slice(&x.to_le_bytes());
            }
            ToyKv::Bool(x) => {
                h.extend_from_slice(&7u32.to_le_bytes());
                h.push(u8::from(*x));
            }
            ToyKv::StrArr(a) => {
                h.extend_from_slice(&9u32.to_le_bytes());
                h.extend_from_slice(&8u32.to_le_bytes());
                h.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for s in a {
                    put_str(&mut h, s);
                }
            }
            ToyKv::I32Arr(a) => {
                h.extend_from_slice(&9u32.to_le_bytes());
                h.extend_from_slice(&5u32.to_le_bytes());
                h.extend_from_slice(&(a.len() as u64).to_le_bytes());
                for x in a {
                    h.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    let mut off = 0usize;
    for t in tensors {
        put_str(&mut h, &t.name);
        h.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            h.extend_from_slice(&d.to_le_bytes());
        }
        h.extend_from_slice(&t.ggml_type.to_le_bytes());
        h.extend_from_slice(&(off as u64).to_le_bytes());
        off = (off + t.data.len()).div_ceil(ALIGN) * ALIGN;
    }
    h.resize(h.len().div_ceil(ALIGN) * ALIGN, 0);
    for t in tensors {
        h.extend_from_slice(&t.data);
        h.resize(h.len().div_ceil(ALIGN) * ALIGN, 0);
    }
    std::fs::write(path, h).with_context(|| format!("writing {}", path.display()))
}

// Toy dimensions shared by both toy checkpoints; `ToyDims` widens `d`, `ff`
// and `rank` for the HF toy so NVFP4's 64-wide blocks fit.
const TOY_VOCAB: usize = 288;
const TOY_NH: usize = 6;
const TOY_NKV: usize = 2;
const TOY_HD: usize = 16;
const TOY_GDP_STEPS: usize = 3;
const TOY_KEY_HEADS: usize = 2;
const TOY_KEY_DIM: usize = 8;
const TOY_VAL_HEADS: usize = 24;
const TOY_VAL_DIM: usize = 4;
const TOY_CONV_KERNEL: usize = 4;
const TOY_COND: usize = 16;
const TOY_N_IN: usize = 14;
const TOY_N_REC: usize = 24;
const TOY_N_OUT: usize = 14;
const TOY_LOOPS: usize = 4;
const TOY_CTX: usize = 4096;
const TOY_EOS: usize = 11;

/// The three toy dimensions the two writers differ in.
#[derive(Debug, Clone, Copy)]
struct ToyDims {
    d: usize,
    ff: usize,
    rank: usize,
}

const TOY_CONTROL: [&str; 12] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "<|im_start|>",
    "<|im_end|>",
];
const TOY_MARKERS: [&str; 6] = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"];
const TOY_PIECES: [&str; 14] = ["He", "ll", "llo", "Hello", "Ġt", "in", "th", "the", "er", "on", "an", "at", "en", "es"];

/// The toy tokenizer: 12 control ids (2 = `</s>`, 11 = `<|im_end|>`), the 6
/// think and tool markers, then the 256 byte tokens and 14 merged pieces.
fn toy_tokens() -> Vec<String> {
    let mut tokens: Vec<String> = TOY_CONTROL.iter().chain(TOY_MARKERS.iter()).map(|s| s.to_string()).collect();
    tokens.extend((0..=255u8).map(|b| gpt2_byte_char(b).to_string()));
    tokens.extend(TOY_PIECES.iter().map(|s| s.to_string()));
    tokens
}

/// Toy weights as GGUF-named tensors: matrices BF16, vectors and the
/// `conv1d` kernel F32.
fn toy_tensors(opts: &Dory2ToyOpts, dims: ToyDims) -> Result<ToyWriter> {
    let ToyDims { d, ff, rank } = dims;
    let (kd, vd) = (TOY_KEY_HEADS * TOY_KEY_DIM, TOY_VAL_HEADS * TOY_VAL_DIM);
    let cd = TOY_GDP_STEPS * vd + (TOY_GDP_STEPS + 1) * kd;
    let bias = opts.logit_bias;
    if let Some((id, _)) = bias
        && id as usize >= TOY_VOCAB
    {
        bail!("logit_bias token {id} is outside the toy vocabulary of {TOY_VOCAB}");
    }
    let keep = bias.is_some();
    const CH0: f32 = 4.0;

    let mut w = ToyWriter { seed: opts.seed, tensors: Vec::new() };
    let mut embd = w.uniform("token_embd.weight", d * TOY_VOCAB, -1.0, 1.0);
    if keep {
        for row in embd.chunks_exact_mut(d) {
            row[0] = CH0;
        }
    }
    w.push_bf16("token_embd.weight", d, TOY_VOCAB, &embd);
    let mut onorm = w.uniform("output_norm.weight", d, 0.9, 1.1);
    let mut out = w.mat_vals("output.weight", d, TOY_VOCAB, 1.0);
    if let Some((id, b)) = bias {
        onorm[0] = 1.0;
        let row = &mut out[id as usize * d..(id as usize + 1) * d];
        row.fill(0.0);
        // Channel 0 of the final state is at least CH0 and the rms of a
        // `d`-wide state is a few units, so this adds about `b` or more.
        row[0] = b / 2.0;
    }
    w.push_f32("output_norm.weight", &[d], &onorm);
    w.push_bf16("output.weight", d, TOY_VOCAB, &out);
    w.linear("loop_cond_up", 2 * TOY_COND, TOY_COND, 1.0, (-0.1, 0.1));
    w.linear("loop_cond_down", TOY_COND, TOY_COND, 1.0, (-0.1, 0.1));
    w.vec("loop_entry_norm.weight", d, 0.9, 1.1);
    w.linear("loop_entry_gamma", TOY_COND, d, 0.3, (-0.1, 0.1));
    w.linear("loop_entry_beta", TOY_COND, d, 0.3, (-0.1, 0.1));
    w.linear("loop_exit_gate", TOY_COND, d, 0.3, (0.2, 0.6));
    w.linear("loop_input_mix", TOY_COND, d, 0.3, (-0.2, 0.2));
    w.linear("state_update", d, d, 1.0, (-0.2, 0.2));
    w.vec("state_alpha.weight", d, -0.5, 1.0);

    let kinds: Vec<char> = DORY2_LAYER_PATTERN.chars().collect();
    for (p, &kind) in kinds.iter().enumerate() {
        w.vec(&format!("blk.{p}.attn_norm.weight"), d, 0.9, 1.1);
        if p >= TOY_N_IN {
            w.linear(&format!("blk.{p}.loop_gamma"), TOY_COND, d, 0.3, (-0.05, 0.05));
            w.linear(&format!("blk.{p}.loop_beta"), TOY_COND, d, 0.3, (-0.05, 0.05));
            w.linear(&format!("blk.{p}.loop_gate"), TOY_COND, d, 0.3, (-0.05, 0.05));
            w.linear(&format!("blk.{p}.loop_adapter_gate"), TOY_COND, rank, 1.0, (-0.1, 0.1));
            w.mat(&format!("blk.{p}.loop_adapter_down.weight"), d, rank, 0.5);
            w.mat(&format!("blk.{p}.loop_adapter_up.weight"), rank, d, 0.5);
        }
        match kind {
            '-' => {
                w.mat(&format!("blk.{p}.ffn_up.weight"), d, ff, 1.0);
                w.writer(&format!("blk.{p}.ffn_down.weight"), ff, d, 0.3, keep);
            }
            '*' => {
                w.mat(&format!("blk.{p}.attn_q.weight"), d, TOY_NH * TOY_HD, 1.0);
                w.mat(&format!("blk.{p}.attn_k.weight"), d, TOY_NKV * TOY_HD, 1.0);
                w.mat(&format!("blk.{p}.attn_v.weight"), d, TOY_NKV * TOY_HD, 1.0);
                w.writer(&format!("blk.{p}.attn_output.weight"), TOY_NH * TOY_HD, d, 0.3, keep);
            }
            _ => {
                w.mat(&format!("blk.{p}.attn_q.weight"), d, kd, 1.0);
                w.mat(&format!("blk.{p}.attn_k.weight"), d, TOY_GDP_STEPS * kd, 1.0);
                w.mat(&format!("blk.{p}.attn_v.weight"), d, TOY_GDP_STEPS * vd, 1.0);
                w.mat(&format!("blk.{p}.attn_gate.weight"), d, vd, 1.0);
                w.mat(&format!("blk.{p}.ssm_alpha.weight"), d, TOY_VAL_HEADS, 1.0);
                w.mat(&format!("blk.{p}.ssm_beta.weight"), d, TOY_GDP_STEPS * TOY_VAL_HEADS, 1.0);
                let a: Vec<f32> =
                    w.uniform(&format!("blk.{p}.ssm_a"), TOY_VAL_HEADS, -1.0, 0.5).iter().map(|x| -x.exp()).collect();
                w.push_f32(&format!("blk.{p}.ssm_a"), &[TOY_VAL_HEADS], &a);
                w.vec(&format!("blk.{p}.ssm_dt.bias"), TOY_VAL_HEADS, -1.0, 0.5);
                let conv = w.uniform(&format!("blk.{p}.ssm_conv1d.weight"), TOY_CONV_KERNEL * cd, -0.5, 0.5);
                w.push_f32(&format!("blk.{p}.ssm_conv1d.weight"), &[TOY_CONV_KERNEL, cd], &conv);
                w.vec(&format!("blk.{p}.ssm_norm.weight"), vd, 0.9, 1.1);
                w.writer(&format!("blk.{p}.ssm_out.weight"), vd, d, 0.3, keep);
            }
        }
    }
    Ok(w)
}

/// Synthetic checkpoint with the toy dimensions (`n_embd 96`, `n_ff 192`,
/// vocab 288, attention 6 / 2 heads × 16, DeltaProduct 3 steps, 2 key heads
/// × 8, 24 value heads × 4, conv kernel 4, cond dim 16, adapter rank 32,
/// blocks 14 / 24 / 14 with the real layer pattern, `num_loops 4`), BF16
/// matrices and F32 vectors as in the shipped file, and a tokenizer: ids
/// 0–11 control (2 = `</s>`, 10 = `<|im_start|>`, 11 = `<|im_end|>`), 12–17
/// the think and tool markers as user-defined tokens, then 256 byte tokens,
/// padded to 288 with merged pieces.
pub fn write_toy_dory2_gguf(path: &Path, opts: &Dory2ToyOpts) -> Result<Dory2Config> {
    let dims = ToyDims { d: 96, ff: 192, rank: 32 };
    let ToyDims { d, ff, rank } = dims;
    let vd = TOY_VAL_HEADS * TOY_VAL_DIM;
    let w = toy_tensors(opts, dims)?;
    let tokens = toy_tokens();
    debug_assert_eq!(tokens.len(), TOY_VOCAB);
    let mut types = vec![3i32; TOY_CONTROL.len()];
    types.extend(std::iter::repeat_n(4, TOY_MARKERS.len()));
    types.extend(std::iter::repeat_n(1, 256 + TOY_PIECES.len()));

    let s = |x: &str| ToyKv::Str(x.to_string());
    let kvs: Vec<(&str, ToyKv)> = vec![
        ("general.architecture", s("dory2")),
        ("general.name", s("dory2-toy")),
        ("dory2.block_count", ToyKv::U32(DORY2_LAYER_PATTERN.len() as u32)),
        ("dory2.context_length", ToyKv::U32(TOY_CTX as u32)),
        ("dory2.embedding_length", ToyKv::U32(d as u32)),
        ("dory2.feed_forward_length", ToyKv::U32(ff as u32)),
        ("dory2.attention.head_count", ToyKv::U32(TOY_NH as u32)),
        ("dory2.attention.head_count_kv", ToyKv::U32(TOY_NKV as u32)),
        ("dory2.attention.key_length", ToyKv::U32(TOY_HD as u32)),
        ("dory2.attention.value_length", ToyKv::U32(TOY_HD as u32)),
        ("dory2.attention.layer_norm_rms_epsilon", ToyKv::F32(1e-5)),
        ("dory2.input_layer_count", ToyKv::U32(TOY_N_IN as u32)),
        ("dory2.recurrent_layer_count", ToyKv::U32(TOY_N_REC as u32)),
        ("dory2.output_layer_count", ToyKv::U32(TOY_N_OUT as u32)),
        ("dory2.num_loops", ToyKv::U32(TOY_LOOPS as u32)),
        ("dory2.layer_pattern", s(DORY2_LAYER_PATTERN)),
        ("dory2.recurrent_kv_cache_mode", s("per_loop")),
        ("dory2.loop_conditioning.hidden_size", ToyKv::U32(TOY_COND as u32)),
        ("dory2.loop_conditioning.max_loops", ToyKv::U32(TOY_LOOPS as u32)),
        ("dory2.loop_adapter_rank", ToyKv::U32(rank as u32)),
        ("dory2.loop_input_mixing", ToyKv::Bool(true)),
        ("dory2.ssm.conv_kernel", ToyKv::U32(TOY_CONV_KERNEL as u32)),
        ("dory2.ssm.inner_size", ToyKv::U32(vd as u32)),
        ("dory2.ssm.state_size", ToyKv::U32(TOY_KEY_DIM as u32)),
        ("dory2.ssm.time_step_rank", ToyKv::U32(TOY_VAL_HEADS as u32)),
        ("dory2.ssm.group_count", ToyKv::U32(TOY_KEY_HEADS as u32)),
        ("dory2.ssm.householder_count", ToyKv::U32(TOY_GDP_STEPS as u32)),
        ("tokenizer.ggml.model", s("gpt2")),
        ("tokenizer.ggml.pre", s("pixtral")),
        ("tokenizer.ggml.tokens", ToyKv::StrArr(tokens)),
        ("tokenizer.ggml.token_type", ToyKv::I32Arr(types)),
        ("tokenizer.ggml.bos_token_id", ToyKv::U32(1)),
        ("tokenizer.ggml.eos_token_id", ToyKv::U32(TOY_EOS as u32)),
        ("tokenizer.ggml.add_bos_token", ToyKv::Bool(false)),
    ];
    write_gguf_file(path, &kvs, &w.tensors)?;
    let g = Gguf::open(path)?;
    Dory2Config::from_gguf(&g)
}

// ---------------------------------------------------------------------------
// Toy HF checkpoint directory
// ---------------------------------------------------------------------------

use crate::nemochonk_config::{e4m3_to_f32, f32_to_e4m3_rtne, mxfp4_e2m1_to_f32, upward_pow2_scale_f32};
use crate::safetensors::{write_safetensors, Dtype, Safetensors};

/// Stored format of one toy HF matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToyHfKind {
    /// ModelOpt NVFP4: U8 `weight` `[rows, cols/2]`, F8_E4M3 `weight_scale`
    /// `[rows, cols/16]` and F32 `weight_scale_2` `[1]`.
    Nvfp4,
    /// MXFP8: F8_E4M3 `weight` `[rows, cols]` and U8 UE8M0 `weight_scale`
    /// `[rows, cols/32]`.
    Mxfp8,
    /// BF16 `weight` `[rows, cols]`.
    Bf16,
}

/// Appendix A's HF name for a toy GGUF tensor name.
fn hf_tensor_name(gguf: &str) -> Option<String> {
    const GLOBAL: &[(&str, &str)] = &[
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output.weight", "lm_head.weight"),
        ("output_norm.weight", "model.norm_f.weight"),
        ("loop_cond_up.weight", "model.loop_conditioner.mlp.0.weight"),
        ("loop_cond_up.bias", "model.loop_conditioner.mlp.0.bias"),
        ("loop_cond_down.weight", "model.loop_conditioner.mlp.2.weight"),
        ("loop_cond_down.bias", "model.loop_conditioner.mlp.2.bias"),
        ("loop_entry_norm.weight", "model.loop_seam.entry_norm.weight"),
        ("loop_entry_gamma.weight", "model.loop_seam.entry_gamma.weight"),
        ("loop_entry_gamma.bias", "model.loop_seam.entry_gamma.bias"),
        ("loop_entry_beta.weight", "model.loop_seam.entry_beta.weight"),
        ("loop_entry_beta.bias", "model.loop_seam.entry_beta.bias"),
        ("loop_exit_gate.weight", "model.loop_seam.exit_gate.weight"),
        ("loop_exit_gate.bias", "model.loop_seam.exit_gate.bias"),
        ("loop_input_mix.weight", "model.loop_seam.input_mix.weight"),
        ("loop_input_mix.bias", "model.loop_seam.input_mix.bias"),
        ("state_update.weight", "model.state_update.proj.weight"),
        ("state_update.bias", "model.state_update.proj.bias"),
        ("state_alpha.weight", "model.state_update.base_alpha_raw"),
    ];
    if let Some(&(_, hf)) = GLOBAL.iter().find(|(g, _)| *g == gguf) {
        return Some(hf.to_string());
    }
    let (p, tail) = gguf.strip_prefix("blk.")?.split_once('.')?;
    let hf = match tail {
        "attn_norm.weight" => "norm.weight",
        "attn_q.weight" => "mixer.q_proj.weight",
        "attn_k.weight" => "mixer.k_proj.weight",
        "attn_v.weight" => "mixer.v_proj.weight",
        "attn_output.weight" => "mixer.o_proj.weight",
        "attn_gate.weight" => "mixer.z_proj.weight",
        "ffn_up.weight" => "mixer.up_proj.weight",
        "ffn_down.weight" => "mixer.down_proj.weight",
        "ssm_out.weight" => "mixer.out_proj.weight",
        "ssm_alpha.weight" => "mixer.a_proj.weight",
        "ssm_beta.weight" => "mixer.b_proj.weight",
        "ssm_a" => "mixer.A_log",
        "ssm_dt.bias" => "mixer.dt_bias",
        "ssm_conv1d.weight" => "mixer.conv1d.weight",
        "ssm_norm.weight" => "mixer.norm.weight",
        "loop_gamma.weight" => "loop_conditioning.gamma_head.weight",
        "loop_gamma.bias" => "loop_conditioning.gamma_head.bias",
        "loop_beta.weight" => "loop_conditioning.beta_head.weight",
        "loop_beta.bias" => "loop_conditioning.beta_head.bias",
        "loop_gate.weight" => "loop_conditioning.gate_head.weight",
        "loop_gate.bias" => "loop_conditioning.gate_head.bias",
        "loop_adapter_gate.weight" => "loop_conditioning.adapter_gate.weight",
        "loop_adapter_gate.bias" => "loop_conditioning.adapter_gate.bias",
        "loop_adapter_down.weight" => "loop_conditioning.down_proj.weight",
        "loop_adapter_up.weight" => "loop_conditioning.up_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{p}.{hf}"))
}

/// A toy GGUF-named tensor's values widened to f32.
fn toy_tensor_f32(t: &ToyTensor) -> Vec<f32> {
    match t.ggml_type {
        0 => t.data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        _ => t.data.as_chunks::<2>().0.iter().map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32()).collect(),
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect()
}

/// Nearest E2M1 code of `x`, sign bit included.
fn e2m1_nibble(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 8 } else { 0 };
    let a = x.abs();
    let mut best = 0u8;
    let mut err = f32::INFINITY;
    for c in 0..8u8 {
        let e = (a - mxfp4_e2m1_to_f32(c)).abs();
        if e < err {
            err = e;
            best = c;
        }
    }
    sign | best
}

/// ModelOpt NVFP4: one F8_E4M3 scale per 16-weight group, one F32 scale for
/// the tensor, and 8 code bytes per group where byte `k < 4` packs weights
/// `2k` (low nibble) and `2k + 1` (high) and byte `4 + k` packs `8 + 2k` and
/// `9 + 2k`, the order `glimmer_hf::pack_modelopt_nvfp4_row_streams` reads.
/// Returns `(codes, scales, scale_2)`.
fn nvfp4_pack(name: &str, vals: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    ensure!(cols % 64 == 0, "{name}: NVFP4 stored width {cols} is not a multiple of 64");
    ensure!(
        vals.len() == rows * cols,
        "{name}: {rows}x{cols} needs {} weights, got {}",
        rows * cols,
        vals.len()
    );
    let amax_all = vals.iter().fold(0f32, |m, &v| m.max(v.abs()));
    let s2 = if amax_all > 0.0 { amax_all / 6.0 } else { 1.0 };
    let mut codes = vec![0u8; rows * cols / 2];
    let mut scales = vec![0u8; rows * cols / 16];
    for (r, row) in vals.chunks_exact(cols).enumerate() {
        for (g, blk) in row.chunks_exact(16).enumerate() {
            let amax_g = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let sb = f32_to_e4m3_rtne((amax_g / 6.0 / s2).min(448.0)) & 0x7F;
            scales[r * (cols / 16) + g] = sb;
            let sv = e4m3_to_f32(sb) * s2;
            let inv = if sv > 0.0 { 1.0 / sv } else { 0.0 };
            let mut nib = [0u8; 16];
            for (i, &w) in blk.iter().enumerate() {
                nib[i] = e2m1_nibble(w * inv);
            }
            let pg = &mut codes[r * (cols / 2) + g * 8..][..8];
            for k in 0..4 {
                pg[k] = nib[2 * k] | (nib[2 * k + 1] << 4);
                pg[4 + k] = nib[8 + 2 * k] | (nib[9 + 2 * k] << 4);
            }
        }
    }
    Ok((codes, scales, s2.to_le_bytes().to_vec()))
}

/// MXFP8: one UE8M0 scale per 32-weight group and E4M3 codes of
/// `w / 2^ceil(log2(amax / 448))`. Returns `(codes, scales)`.
fn mxfp8_pack(name: &str, vals: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(cols % 32 == 0, "{name}: MXFP8 stored width {cols} is not a multiple of 32");
    ensure!(
        vals.len() == rows * cols,
        "{name}: {rows}x{cols} needs {} weights, got {}",
        rows * cols,
        vals.len()
    );
    let mut codes = vec![0u8; rows * cols];
    let mut scales = vec![0u8; rows * cols / 32];
    for r in 0..rows {
        for g in 0..cols / 32 {
            let base = r * cols + g * 32;
            let blk = &vals[base..base + 32];
            let amax = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let (_scale, inv, exp) = upward_pow2_scale_f32(amax, 2f32.powi(-120), 448.0);
            scales[r * (cols / 32) + g] = exp;
            for (i, &w) in blk.iter().enumerate() {
                codes[base + i] = f32_to_e4m3_rtne((w * inv).clamp(-448.0, 448.0));
            }
        }
    }
    Ok((codes, scales))
}

/// The `Dory2Config` the toy dimensions and `config.json` imply.
fn toy_config(dims: ToyDims) -> Dory2Config {
    let layers = DORY2_LAYER_PATTERN
        .chars()
        .map(|c| match c {
            'M' => Dory2LayerKind::Gdp,
            '*' => Dory2LayerKind::Attn,
            '-' => Dory2LayerKind::Mlp,
            other => panic!("dory2.layer_pattern has unknown layer character {other:?}"),
        })
        .collect();
    // `Dory2Config::from_gguf`'s stop-token rule over the toy tokenizer.
    let mut eos_ids: Vec<u32> = toy_tokens()
        .iter()
        .enumerate()
        .filter(|(_, t)| *t == "</s>" || *t == "<|im_end|>")
        .map(|(i, _)| i as u32)
        .collect();
    eos_ids.push(TOY_EOS as u32);
    eos_ids.sort_unstable();
    eos_ids.dedup();
    Dory2Config {
        n_embd: dims.d,
        n_vocab: TOY_VOCAB,
        n_ctx_train: TOY_CTX,
        n_ff: dims.ff,
        n_head: TOY_NH,
        n_head_kv: TOY_NKV,
        head_dim: TOY_HD,
        rms_eps: 1e-5,
        layers,
        n_input: TOY_N_IN,
        n_recurrent: TOY_N_REC,
        n_output: TOY_N_OUT,
        max_loops: TOY_LOOPS,
        cond_dim: TOY_COND,
        cond_max_loops: TOY_LOOPS,
        adapter_rank: dims.rank,
        input_mixing: true,
        gdp_householder: TOY_GDP_STEPS,
        gdp_key_heads: TOY_KEY_HEADS,
        gdp_key_dim: TOY_KEY_DIM,
        gdp_val_heads: TOY_VAL_HEADS,
        gdp_val_dim: TOY_VAL_DIM,
        gdp_conv_kernel: TOY_CONV_KERNEL,
        eos_ids,
    }
}

/// Synthetic HF checkpoint directory with the toy layer pattern, tokenizer and
/// dims widened to `n_embd 128`, `n_ff 256` and adapter rank 64 so NVFP4's
/// 64-wide blocks fit: `config.json` (`model_type: "dory2"`), `tokenizer.json`
/// and `model.safetensors`. `kind` receives each matrix's GGUF tensor name and
/// picks its stored format; vectors and `ssm_conv1d` are BF16.
pub fn write_toy_dory2_hf_dir(
    dir: &Path,
    opts: &Dory2ToyOpts,
    kind: &dyn Fn(&str) -> ToyHfKind,
) -> Result<Dory2Config> {
    let dims = ToyDims { d: 128, ff: 256, rank: 64 };
    let w = toy_tensors(opts, dims)?;
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;

    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for t in &w.tensors {
        let hf = hf_tensor_name(&t.name).with_context(|| format!("no HF tensor name for {}", t.name))?;
        let shape: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
        let vals = toy_tensor_f32(t);
        let conv = t.name.ends_with("ssm_conv1d.weight");
        // The HF checkpoint stores `A_log`, the GGUF `ssm_a = -exp(A_log)`.
        let vals: Vec<f32> = if t.name.ends_with(".ssm_a") { vals.iter().map(|&v| (-v).ln()).collect() } else { vals };
        if shape.len() == 2 && !conv {
            // GGUF `[cols, rows]` → HF `[rows, cols]`, same row-major values.
            let (rows, cols) = (shape[1], shape[0]);
            let base = hf.strip_suffix(".weight").with_context(|| format!("{hf}: matrix name has no .weight"))?;
            match kind(&t.name) {
                ToyHfKind::Nvfp4 => {
                    let (codes, scales, s2) = nvfp4_pack(&t.name, &vals, rows, cols)?;
                    tensors.push((hf.clone(), "U8", vec![rows, cols / 2], codes));
                    tensors.push((format!("{base}.weight_scale"), "F8_E4M3", vec![rows, cols / 16], scales));
                    tensors.push((format!("{base}.weight_scale_2"), "F32", vec![1], s2));
                }
                ToyHfKind::Mxfp8 => {
                    let (codes, scales) = mxfp8_pack(&t.name, &vals, rows, cols)?;
                    tensors.push((hf.clone(), "F8_E4M3", vec![rows, cols], codes));
                    tensors.push((format!("{base}.weight_scale"), "U8", vec![rows, cols / 32], scales));
                }
                ToyHfKind::Bf16 => tensors.push((hf, "BF16", vec![rows, cols], bf16_bytes(&vals))),
            }
        } else {
            let hf_shape = if conv { vec![shape[1], 1, shape[0]] } else { shape };
            tensors.push((hf, "BF16", hf_shape, bf16_bytes(&vals)));
        }
    }
    let refs: Vec<(&str, &str, &[usize], &[u8])> = tensors
        .iter()
        .map(|(n, ty, shape, data)| (n.as_str(), *ty, shape.as_slice(), data.as_slice()))
        .collect();
    let st_path = dir.join("model.safetensors");
    write_safetensors(&st_path, &refs).with_context(|| format!("writing {}", st_path.display()))?;

    let layers = DORY2_LAYER_PATTERN.len();
    let cfg = serde_json::json!({
        "architectures": ["Dory2ForCausalLM"],
        "model_type": "dory2",
        "max_position_embeddings": TOY_CTX,
        "hidden_size": dims.d,
        "intermediate_size": dims.ff,
        "num_hidden_layers": layers,
        "num_attention_heads": TOY_NH,
        "num_key_value_heads": TOY_NKV,
        "head_dim": TOY_HD,
        "rms_norm_eps": 1e-5,
        "n_input_layers": TOY_N_IN,
        "n_recurrent_layers": TOY_N_REC,
        "n_output_layers": TOY_N_OUT,
        "n_recurrent_loops": TOY_LOOPS,
        "recurrent_kv_cache_mode": "per_loop",
        "loop_conditioning_hidden_size": TOY_COND,
        "loop_conditioning_max_loops": TOY_LOOPS,
        "loop_adapter_rank": dims.rank,
        "loop_input_mixing": true,
        "linear_conv_kernel_dim": TOY_CONV_KERNEL,
        "linear_num_value_heads": TOY_VAL_HEADS,
        "linear_value_head_dim": TOY_VAL_DIM,
        "linear_key_head_dim": TOY_KEY_DIM,
        "linear_num_key_heads": TOY_KEY_HEADS,
        "linear_num_householder": TOY_GDP_STEPS,
        "eos_token_id": TOY_EOS,
        "vocab_size": TOY_VOCAB,
    });
    let cfg_path = dir.join("config.json");
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)
        .with_context(|| format!("writing {}", cfg_path.display()))?;

    let mut vocab = serde_json::Map::new();
    for (id, tok) in toy_tokens().iter().enumerate() {
        ensure!(vocab.insert(tok.clone(), id.into()).is_none(), "duplicate toy token {tok:?}");
    }
    let tok_path = dir.join("tokenizer.json");
    std::fs::write(&tok_path, serde_json::to_string(&serde_json::json!({ "model": { "vocab": vocab } }))?)
        .with_context(|| format!("writing {}", tok_path.display()))?;
    Ok(toy_config(dims))
}

/// The `<stem>.scale` F32 value the native cache stores beside an NVFP4 matrix.
fn oracle_nvfp4_scale(g: &Gguf, weight: &str) -> Result<f32> {
    let name = format!("{}.scale", weight.strip_suffix(".weight").unwrap_or(weight));
    let b = g.tensor_bytes(&name).with_context(|| format!("NVFP4 weight {weight} has no {name}"))?;
    ensure!(b.len() >= 4, "{name}: truncated F32 scale");
    Ok(f32::from_le_bytes(b[..4].try_into().unwrap()))
}

/// An F32 oracle GGUF at `to_path` built from the toy HF directory's native
/// cache pair: the cache's metadata (minus `lunatic.hf_fingerprint`) and every
/// tensor as an F32 payload, the sidecar matrices dequantized block by block
/// (NVFP4 multiplied by its `<stem>.scale`). Only tests use it: the CPU
/// reference reads plain F32/F16/BF16 payloads.
pub fn write_toy_dory2_oracle_gguf(from_dir: &Path, to_path: &Path) -> Result<Dory2Config> {
    let (g, sc) = crate::dory2_hf::open_or_build_dory2_hf_cache(from_dir, false)?;
    let mut entries: Vec<(&String, &gguf::Value)> = g.meta.entries().collect();
    entries.sort_by_key(|(k, _)| k.as_str());
    let mut kvs: Vec<(&str, ToyKv)> = Vec::with_capacity(entries.len());
    for (k, v) in entries {
        if k == "lunatic.hf_fingerprint" {
            continue;
        }
        let kv = match v {
            gguf::Value::Str(s) => ToyKv::Str(s.clone()),
            gguf::Value::U32(x) => ToyKv::U32(*x),
            gguf::Value::F32(x) => ToyKv::F32(*x),
            gguf::Value::Bool(x) => ToyKv::Bool(*x),
            gguf::Value::Arr(items) => ToyKv::StrArr(
                items
                    .iter()
                    .map(|it| match it {
                        gguf::Value::Str(s) => Ok(s.clone()),
                        other => bail!("meta {k}: array element {other:?} is not a string"),
                    })
                    .collect::<Result<_>>()?,
            ),
            other => bail!("meta {k}: unsupported value {other:?}"),
        };
        kvs.push((k.as_str(), kv));
    }

    let mut tensors: Vec<ToyTensor> = Vec::with_capacity(g.tensors.len());
    for t in &g.tensors {
        let dims = t.dims.clone();
        let elems = dims.iter().product::<u64>() as usize;
        let mut vals = vec![0f32; elems];
        if let Some(e) = sc.tensor(&t.name) {
            let c = e.canonical;
            let segs = quant::segments(c);
            let stream_len = |want: u8| -> usize { segs.iter().filter(|s| s.0 == want).map(|s| s.2 as usize).sum() };
            let (cpb, ppb) = (stream_len(quant::STREAM_CODES), stream_len(quant::STREAM_PARAMS));
            let (codes, params) = (sc.codes(e), sc.params(e));
            let (bb, be) = (c.block_bytes() as usize, c.block_elems() as usize);
            let n_blocks = elems / be;
            ensure!(
                codes.len() == n_blocks * cpb && params.len() == n_blocks * ppb,
                "{}: sidecar streams are {:?} bytes for {n_blocks} blocks of {} ({cpb}, {ppb} bytes/block)",
                t.name,
                (codes.len(), params.len()),
                c.name()
            );
            let mut inter = vec![0u8; n_blocks * bb];
            for (b, blk) in inter.chunks_exact_mut(bb).enumerate() {
                let (mut co, mut po) = (0usize, 0usize);
                for &(stream, start, len) in segs {
                    let (start, len) = (start as usize, len as usize);
                    let (src, off) = if stream == quant::STREAM_CODES {
                        let off = b * cpb + co;
                        co += len;
                        (codes, off)
                    } else {
                        let off = b * ppb + po;
                        po += len;
                        (params, off)
                    };
                    blk[start..start + len].copy_from_slice(&src[off..off + len]);
                }
            }
            quant::dequant_row(c, &inter, &mut vals);
            if c == quant::Canonical::Nvfp4 {
                let scale = oracle_nvfp4_scale(&g, &t.name)?;
                for v in &mut vals {
                    *v *= scale;
                }
            }
        } else {
            let ty = WType::of(t)?;
            widen_into(g.tensor_bytes(&t.name)?, ty, &mut vals);
        }
        tensors.push(ToyTensor {
            name: t.name.clone(),
            dims,
            ggml_type: 0,
            data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        });
    }
    write_gguf_file(to_path, &kvs, &tensors)?;
    let g = Gguf::open(to_path)?;
    Dory2Config::from_gguf(&g)
}

/// E2M1 nibble → value: the low 3 bits index the table, bit 3 is the sign.
fn ref_e2m1(nib: u8) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = V[(nib & 7) as usize];
    if nib & 8 != 0 { -v } else { v }
}

/// F8_E4M3 byte → value.
fn ref_e4m3(b: u8) -> f32 {
    let e = ((b >> 3) & 0x0F) as i32;
    let m = (b & 7) as f32;
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    if e == 15 && b & 7 == 7 {
        f32::NAN
    } else if e == 0 {
        sign * m / 512.0
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// UE8M0 byte → value.
fn ref_ue8m0(b: u8) -> f32 {
    if b == 255 { f32::NAN } else if b == 0 { 2f32.powi(-127) } else { 2f32.powi(b as i32 - 127) }
}

/// Independent reference decoder for the toy HF directory: ModelOpt NVFP4
/// (`e2m1[code] * e4m3(scale_byte) * weight_scale_2`), MXFP8
/// (`e4m3[code] * 2^(ue8m0 - 127)`) or BF16. `hf_name` is the HF tensor name
/// without its `.weight` suffix; returns the logical shape (`[rows, cols]`, or
/// the stored shape for BF16) and its row-major f32 values.
pub fn toy_hf_dequant(dir: &Path, hf_name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let st = Safetensors::open_dir(dir)?;
    let weight = format!("{hf_name}.weight");
    let (v, raw) = st.raw(&weight)?;
    let shape = v.shape.clone();
    match v.dtype {
        Dtype::Bf16 => {
            let vals = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect();
            Ok((shape, vals))
        }
        Dtype::U8 => {
            ensure!(shape.len() == 2, "{weight}: NVFP4 tensor is not a matrix");
            let (rows, cols) = (shape[0], shape[1] * 2);
            let (sv, scales) = st.raw(&format!("{hf_name}.weight_scale"))?;
            let (s2v, s2_raw) = st.raw(&format!("{hf_name}.weight_scale_2"))?;
            ensure!(sv.dtype == Dtype::F8E4M3, "{hf_name}.weight_scale is {:?}, not F8_E4M3", sv.dtype);
            ensure!(s2v.dtype == Dtype::F32, "{hf_name}.weight_scale_2 is {:?}, not F32", s2v.dtype);
            ensure!(scales.len() == rows * (cols / 16), "{hf_name}.weight_scale has {} bytes", scales.len());
            ensure!(s2_raw.len() >= 4, "{hf_name}.weight_scale_2 is truncated");
            let s2 = f32::from_le_bytes(s2_raw[..4].try_into().unwrap());
            let mut out = vec![0f32; rows * cols];
            for r in 0..rows {
                for g in 0..cols / 16 {
                    let sc = ref_e4m3(scales[r * (cols / 16) + g]) * s2;
                    let pg = &raw[r * (cols / 2) + g * 8..][..8];
                    for k in 0..4 {
                        out[r * cols + g * 16 + 2 * k] = ref_e2m1(pg[k] & 0xF) * sc;
                        out[r * cols + g * 16 + 2 * k + 1] = ref_e2m1(pg[k] >> 4) * sc;
                        out[r * cols + g * 16 + 8 + 2 * k] = ref_e2m1(pg[4 + k] & 0xF) * sc;
                        out[r * cols + g * 16 + 9 + 2 * k] = ref_e2m1(pg[4 + k] >> 4) * sc;
                    }
                }
            }
            Ok((vec![rows, cols], out))
        }
        Dtype::F8E4M3 => {
            ensure!(shape.len() == 2, "{weight}: MXFP8 tensor is not a matrix");
            let (rows, cols) = (shape[0], shape[1]);
            let (sv, scales) = st.raw(&format!("{hf_name}.weight_scale"))?;
            ensure!(sv.dtype == Dtype::U8, "{hf_name}.weight_scale is {:?}, not U8", sv.dtype);
            ensure!(scales.len() == rows * (cols / 32), "{hf_name}.weight_scale has {} bytes", scales.len());
            let out = raw
                .iter()
                .enumerate()
                .map(|(i, &b)| ref_e4m3(b) * ref_ue8m0(scales[i / 32]))
                .collect();
            Ok((vec![rows, cols], out))
        }
        other => bail!("{weight}: toy_hf_dequant cannot decode dtype {other:?}"),
    }
}

#[cfg(test)]
mod loop_settings_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn loop_settings_from_lookup() {
        let run = |vars: &[(&str, &str)]| {
            let m: HashMap<String, String> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            Dory2LoopSettings::from_lookup(4, &|k: &str| m.get(k).cloned())
        };
        let d = run(&[]).unwrap();
        assert_eq!((d.loops, d.max_loops, d.kv_mode), (2, 4, Dory2KvMode::PerLoop));
        assert_eq!(run(&[("LUNATIC_DORY_LOOPS", "3")]).unwrap().loops, 3);
        assert_eq!(run(&[("LUNATIC_DORY_LOOPS", " 3 ")]).unwrap().loops, 3);
        assert_eq!(run(&[("LUNATIC_DORY_MAX_LOOPS", "2")]).unwrap().max_loops, 2);
        assert_eq!(run(&[("LUNATIC_DORY_KV_MODE", "per_loop")]).unwrap().kv_mode, Dory2KvMode::PerLoop);
        for bad in [
            &[("LUNATIC_DORY_LOOPS", "0")][..],
            &[("LUNATIC_DORY_LOOPS", "5")],
            &[("LUNATIC_DORY_LOOPS", "two")],
            &[("LUNATIC_DORY_LOOPS", "3"), ("LUNATIC_DORY_MAX_LOOPS", "2")],
            &[("LUNATIC_DORY_MAX_LOOPS", "0")],
            &[("LUNATIC_DORY_MAX_LOOPS", "5")],
            &[("LUNATIC_DORY_KV_MODE", "bogus")],
        ] {
            assert!(run(bad).is_err(), "{bad:?} accepted");
        }
        let err = run(&[("LUNATIC_DORY_KV_MODE", "last_loop")]).unwrap_err();
        assert!(err.to_string().contains(DORY2_LAST_LOOP_UNSUPPORTED), "{err}");
        // A file that allows fewer loops caps the default maximum.
        let small = Dory2LoopSettings::from_lookup(2, &|_| None).unwrap();
        assert_eq!((small.loops, small.max_loops), (2, 2));
        let one = Dory2LoopSettings::from_lookup(1, &|_| None).unwrap();
        assert_eq!((one.loops, one.max_loops), (1, 1));
        assert!(Dory2LoopSettings::from_lookup(0, &|_| None).is_err(), "a file with no loops accepted");
    }
}

#[cfg(test)]
mod cond_table_tests {
    use super::*;

    /// `build_cond_table` covers every vector of every loop count once, in
    /// loop-count order, with contiguous offsets.
    #[test]
    fn cond_table_offsets_are_contiguous() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("toy.gguf");
        let cfg = write_toy_dory2_gguf(&path, &Dory2ToyOpts::default()).unwrap();
        let g = Gguf::open(&path).unwrap();
        let tables = Dory2CondTables::build(&g, &cfg).unwrap();
        let (tab, offs) = build_cond_table(&cfg, &tables, 2);
        assert_eq!(offs.len(), 2);
        let d = cfg.n_embd as u32;
        let r = cfg.adapter_rank as u32;
        for (ki, off) in offs.iter().enumerate() {
            assert_eq!(off.loops.len(), ki + 1);
            assert_eq!(off.output.len(), cfg.n_output);
            for lo in &off.loops {
                assert_eq!(lo.layers.len(), cfg.n_recurrent);
                for lc in &lo.layers {
                    assert_eq!((lc.beta, lc.gate, lc.adapter_gate), (lc.gamma + d, lc.gamma + 2 * d, lc.gamma + 3 * d));
                    assert!(lc.adapter_gate + r <= tab.len() as u32);
                }
                assert!(lo.exit_gate + d <= tab.len() as u32);
                if cfg.input_mixing {
                    assert_eq!(lo.input_mix, lo.entry_beta + d);
                } else {
                    assert_eq!(lo.input_mix, 0);
                }
            }
            for lc in &off.output {
                assert!(lc.adapter_gate + r <= tab.len() as u32);
            }
            let last = off.loops.last().unwrap();
            if ki + 1 == offs.len() {
                assert_eq!(last.exit_gate + d, tab.len() as u32);
            }
        }
        let loop_cond = 3 * d + if cfg.input_mixing { d } else { 0 };
        let per_k = |k: u32| (k * cfg.n_recurrent as u32 + cfg.n_output as u32) * (3 * d + r) + k * loop_cond;
        assert_eq!(per_k(1) + per_k(2), tab.len() as u32);
        // The offsets index the f32 vectors they were built from.
        let first = &tables.for_loops(1).loops[0].layers[0];
        let off = offs[0].loops[0].layers[0];
        assert_eq!(&tab[off.gamma as usize..][..d as usize], first.gamma.as_slice());
        assert_eq!(&tab[off.beta as usize..][..d as usize], first.beta.as_slice());
        assert_eq!(&tab[off.gate as usize..][..d as usize], first.gate.as_slice());
        assert_eq!(&tab[off.adapter_gate as usize..][..r as usize], first.adapter_gate.as_slice());
    }
}
