//! CPU FP32 Code Predictor (5L transformer producing 15 residual acoustic codes per frame).
//!
//! Matches `mlx_audio.tts.models.qwen3_tts.talker.Qwen3TTSTalkerCodePredictor`:
//! - Note: `codec_embedding[0..15]` always has width `talker_hidden_size` (1024 on 0.6B, 2048 on 1.7B).
//! - On 1.7B (`cp.hidden_size != talker_hidden_size`), `small_to_mtp_projection` (`Linear(2048 -> 1024, bias=true)`)
//!   maps Talker-width inputs into the predictor's 1024-wide hidden state before the 5 transformer layers.
//! - Step 0 takes `[last_talker_hidden, talker.codec_embed(c0)]` (KV occupancy = 2);
//!   step `s` (`1..15`) takes `[predictor.codec_embed[s-1](code[s])]` (KV occupancy = `s + 2`).

use super::config::CodePredictorConfig;
use super::sampling::{sample_logits, TtsRng, TtsSampleParams};
use super::talker::{rmsnorm_inplace, LayerKvCache, QwenLayerF32};
use super::weights::{load_f32_1d, load_f32_2d, LinearF32};
use crate::safetensors::Safetensors;
use anyhow::{ensure, Result};

#[derive(Clone)]
pub struct CodePredictor {
    pub cfg: CodePredictorConfig,
    pub talker_hidden: usize,
    pub small_to_mtp: Option<LinearF32>,
    /// 15 embedding tables, each `[vocab_size, talker_hidden]`.
    pub codec_embeddings: Vec<Vec<f32>>,
    pub layers: Vec<QwenLayerF32>,
    pub norm: Vec<f32>,
    /// 15 LM heads, each `Linear(cp.hidden_size -> cp.vocab_size, bias=false)`.
    pub lm_heads: Vec<LinearF32>,
}

impl CodePredictor {
    pub fn load(st: &Safetensors, cfg: &CodePredictorConfig, talker_hidden: usize) -> Result<Self> {
        let p = "talker.code_predictor";
        let n_res = cfg.num_code_groups - 1;
        let small_to_mtp = if cfg.hidden_size != talker_hidden {
            Some(LinearF32::load(
                st,
                &format!("{p}.small_to_mtp_projection"),
                talker_hidden,
                cfg.hidden_size,
                true,
            )?)
        } else {
            None
        };
        let mut codec_embeddings = Vec::with_capacity(n_res);
        for i in 0..n_res {
            codec_embeddings.push(load_f32_2d(
                st,
                &format!("{p}.model.codec_embedding.{i}.weight"),
                cfg.vocab_size,
                talker_hidden,
            )?);
        }
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(QwenLayerF32::load(
                st,
                &format!("{p}.model.layers.{i}"),
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                cfg.rope_theta,
            )?);
        }
        let norm = load_f32_1d(st, &format!("{p}.model.norm.weight"), cfg.hidden_size)?;
        let mut lm_heads = Vec::with_capacity(n_res);
        for i in 0..n_res {
            lm_heads.push(LinearF32::load(
                st,
                &format!("{p}.lm_head.{i}"),
                cfg.hidden_size,
                cfg.vocab_size,
                false,
            )?);
        }
        Ok(Self {
            cfg: cfg.clone(),
            talker_hidden,
            small_to_mtp,
            codec_embeddings,
            layers,
            norm,
            lm_heads,
        })
    }

    pub fn make_cache(&self) -> Vec<LayerKvCache> {
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        (0..self.layers.len()).map(|_| LayerKvCache::new(kv_dim)).collect()
    }

    /// Run a single micro-step (`step` in `0..15`) on `seq_len` Talker-width input rows.
    /// Returns logits `[vocab_size]` for `lm_heads[step]` from the last token.
    pub fn forward_step(
        &self,
        talker_width_in: &[f32],
        seq_len: usize,
        step: usize,
        cache: &mut [LayerKvCache],
    ) -> Result<Vec<f32>> {
        let th = self.talker_hidden;
        let ch = self.cfg.hidden_size;
        ensure!(talker_width_in.len() == seq_len * th && seq_len >= 1, "invalid CP input shape");
        ensure!(step < self.lm_heads.len(), "CP step {step} out of range");

        let start_pos = cache[0].len();
        let mut last_hidden = vec![0.0f32; ch];
        let mut x = vec![0.0f32; ch];
        for t in 0..seq_len {
            let src = &talker_width_in[t * th..(t + 1) * th];
            if let Some(proj) = &self.small_to_mtp {
                proj.forward_vec(src, &mut x);
            } else {
                x.copy_from_slice(src);
            }
            let pos = start_pos + t;
            for (layer, lcache) in self.layers.iter().zip(cache.iter_mut()) {
                layer.forward_token(&mut x, pos, lcache);
            }
            rmsnorm_inplace(&mut x, &self.norm, self.cfg.rms_norm_eps);
            if t + 1 == seq_len {
                last_hidden.copy_from_slice(&x);
            }
        }
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.lm_heads[step].forward_vec(&last_hidden, &mut logits);
        Ok(logits)
    }

    /// Predict all 15 residual acoustic codes `[c1..c15]` given `c0`, `last_talker_hidden`,
    /// and `c0_embed` (from `talker.codec_embedding`). Resets `cache` at the start of the frame.
    /// Predictor receives NO Talker suppression list and NO repetition penalty.
    pub fn predict_frame(
        &self,
        c0: u32,
        last_talker_hidden: &[f32],
        c0_embed: &[f32],
        sample_params: &TtsSampleParams,
        rng: &mut TtsRng,
        cache: &mut [LayerKvCache],
        capture_logits: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<u32>> {
        for c in cache.iter_mut() {
            c.clear();
        }
        let th = self.talker_hidden;
        let mut codes = Vec::with_capacity(self.cfg.num_code_groups);
        codes.push(c0);

        let mut step0_in = Vec::with_capacity(2 * th);
        step0_in.extend_from_slice(last_talker_hidden);
        step0_in.extend_from_slice(c0_embed);

        let mut cap = capture_logits;
        let mut cp_params = *sample_params;
        cp_params.repetition_penalty = 1.0;

        for step in 0..(self.cfg.num_code_groups - 1) {
            let logits = if step == 0 {
                self.forward_step(&step0_in, 2, 0, cache)?
            } else {
                let prev = *codes.last().unwrap() as usize;
                let emb_row = &self.codec_embeddings[step - 1][prev * th..(prev + 1) * th];
                self.forward_step(emb_row, 1, step, cache)?
            };
            let next_c = sample_logits(&logits, &cp_params, rng);
            if let Some(buf) = cap.as_deref_mut() {
                buf.push(logits);
            }
            codes.push(next_c);
        }
        Ok(codes)
    }

    /// Add the 15 residual code embeddings to `acc` (width `talker_hidden`).
    pub fn add_residual_codec_embeds(&self, codes: &[u32], acc: &mut [f32]) {
        let th = self.talker_hidden;
        for (i, &c) in codes[1..].iter().enumerate() {
            let row = &self.codec_embeddings[i][(c as usize) * th..(c as usize + 1) * th];
            for d in 0..th {
                acc[d] += row[d];
            }
        }
    }
}
