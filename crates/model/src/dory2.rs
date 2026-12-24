//! NVIDIA Dory 2.0 4B (looped hybrid DeltaProduct / attention / MLP): config
//! read from GGUF metadata, and the layer-visit schedule for a loop count.

use anyhow::{bail, Context, Result};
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

#[derive(Debug, Clone)]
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
