//! Qwen3-TTS-12Hz (`0.6B`/`1.7B`, `Base` X-vector + `CustomVoice`) CPU FP32 reference oracle
//! and shared types for the native Apple Silicon Metal engine.

pub mod config;
pub mod predictor;
pub mod prompt;
pub mod sampling;
pub mod speaker;
pub mod stream;
pub mod talker;
pub mod vocoder;
pub mod weights;

pub use config::{
    CodePredictorConfig, Qwen3TtsConfig, SpeakerEncoderConfig, TalkerConfig, TtsModelType,
    VocoderDecoderConfig,
};
pub use prompt::expected_prefill_len;
pub use sampling::{TtsRng, TtsSampleParams};
pub use speaker::SpeakerEncoder;
pub use stream::{check_abort, StopReason, TtsTiming};
pub use vocoder::{VocoderDecoder, VocoderState};

/// Maximum Talker KV context length supported by the Metal engine (and validated on CPU).
pub const MAX_TALKER_POS: usize = 2048;

use crate::qwen3_tts_audio::mel_spectrogram_24k;
use anyhow::{bail, ensure, Result};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Metal execution precision (CPU oracle always runs in FP32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsQuant {
    /// Q8_0 Talker + Code Predictor weights (with F16 vocoder weights for high SNR).
    Q8_0,
    /// F16 Talker + Code Predictor + Vocoder weights.
    F16,
}

impl TtsQuant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::F16 => "f16",
        }
    }

    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "f16" | "fp16" => Ok(Self::F16),
            other => bail!("unsupported TTS execution quant '{other}' (expected 'q8_0' or 'f16')"),
        }
    }
}

/// Request parameters shared between CPU oracle and Metal engine.
pub struct Qwen3TtsRequest<'a> {
    /// Pre-tokenized `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`.
    pub chat_ids: &'a [u32],
    /// Optional pre-tokenized `<|im_start|>user\n{instruct}<|im_end|>\n` (`1.7B CustomVoice`).
    pub instruct_ids: Option<&'a [u32]>,
    pub language: &'a str,
    pub preset_speaker: Option<&'a str>,
    pub xvec_speaker: Option<&'a [f32]>,
    pub max_tokens: usize,
    pub sampling: TtsSampleParams,
    pub seed: u64,
    pub streaming_chunk_frames: usize,
    pub deadline: Option<Duration>,
    pub cancel: Option<&'a AtomicBool>,
}

/// Complete pure-CPU FP32 reference oracle for Qwen3-TTS-12Hz.
pub struct Qwen3TtsCpu {
    pub cfg: Qwen3TtsConfig,
    pub speaker_encoder: Option<SpeakerEncoder>,
    pub talker: talker::TalkerModel,
    pub predictor: predictor::CodePredictor,
    pub vocoder: VocoderDecoder,
}

impl Qwen3TtsCpu {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = Qwen3TtsConfig::from_dir(dir)?;
        let (root_st, tok_st) = weights::open_validated_roots(dir)?;
        let speaker_encoder = match (&cfg.speaker_encoder, cfg.model_type) {
            (Some(se_cfg), TtsModelType::Base) => Some(SpeakerEncoder::load(&root_st, se_cfg)?),
            _ => None,
        };
        let talker = talker::TalkerModel::load(&root_st, &cfg.talker)?;
        let predictor = predictor::CodePredictor::load(
            &root_st,
            &cfg.talker.code_predictor_config,
            cfg.talker.hidden_size,
        )?;
        let vocoder = VocoderDecoder::load(&tok_st, &cfg.vocoder)?;
        Ok(Self {
            cfg,
            speaker_encoder,
            talker,
            predictor,
            vocoder,
        })
    }

    pub fn encode_speaker_24k(&self, pcm_24k: &[f32]) -> Result<Vec<f32>> {
        let se = self
            .speaker_encoder
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("speaker encoder not available for this model variant"))?;
        let (mel, n_frames) = mel_spectrogram_24k(pcm_24k)?;
        se.forward(&mel, n_frames)
    }

    pub fn build_prefill(
        &self,
        chat_ids: &[u32],
        instruct_ids: Option<&[u32]>,
        language: &str,
        preset_speaker: Option<&str>,
        xvec_speaker: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<f32>, usize)> {
        prompt::build_prefill_embeds(
            &self.cfg,
            chat_ids,
            instruct_ids,
            language,
            preset_speaker,
            xvec_speaker,
            &self.talker.text_embedding,
            &self.talker.codec_embedding,
            &self.talker.text_fc1,
            &self.talker.text_fc2,
        )
    }

    pub fn synthesize_stream<F>(
        &self,
        req: &Qwen3TtsRequest<'_>,
        mut on_chunk: F,
    ) -> Result<TtsTiming>
    where
        F: FnMut(&[f32]) -> Result<bool>,
    {
        ensure!(req.max_tokens > 0, "max_tokens must be > 0");
        let chunk_frames = req.streaming_chunk_frames.max(1);
        let t_start = Instant::now();
        let mut ttfa_ms = 0.0f64;
        let mut first_emitted = false;
        let mut talker_ms = 0.0f64;
        let mut prefill_ms = 0.0f64;
        let mut predictor_ms = 0.0f64;
        let mut vocoder_ms = 0.0f64;
        let mut total_frames = 0usize;
        let mut stop_reason = StopReason::MaxTokens;

        if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
            return Ok(TtsTiming {
                ttfa_ms: 0.0,
                prep_ms: 0.0,
                prefill_ms: 0.0,
                talker_ms: 0.0,
                predictor_ms: 0.0,
                vocoder_ms: 0.0,
                total_ms: t_start.elapsed().as_secs_f64() * 1e3,
                prefix_cache_hit_tokens: 0,
                frames: 0,
                sample_rate: self.cfg.sample_rate,
                stop_reason: reason,
                eos_hit: false,
            });
        }

        let expected_len = expected_prefill_len(
            &self.cfg,
            req.chat_ids.len(),
            req.instruct_ids.map_or(0, |s| s.len()),
            req.language,
            req.preset_speaker,
            req.xvec_speaker.is_some(),
        )?;
        ensure!(
            expected_len + req.max_tokens <= MAX_TALKER_POS,
            "prompt ({expected_len}) + max_tokens ({}) exceeds TTS KV limit ({MAX_TALKER_POS})",
            req.max_tokens
        );
        let t_prep = Instant::now();
        let (prefill, tts_pad, prefill_len) = self.build_prefill(
            req.chat_ids,
            req.instruct_ids,
            req.language,
            req.preset_speaker,
            req.xvec_speaker,
        )?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        let mut t_cache = self.talker.make_cache();
        let mut cp_cache = self.predictor.make_cache();
        let mut v_state = self.vocoder.make_state();
        let mut rng = TtsRng::new(req.seed);
        let mut history_c0: Vec<u32> = Vec::with_capacity(req.max_tokens);
        let mut pending: Vec<Vec<u32>> = Vec::with_capacity(chunk_frames);
        let mut cur_emb = prefill;
        let mut cur_len = prefill_len;
        let eos_id = self.cfg.talker.codec_eos_token_id;
        let h = self.cfg.talker.hidden_size;

        for step in 0..req.max_tokens {
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
                break;
            }
            let tt = Instant::now();
            let (mut logits, last_hidden) = self.talker.forward_embeds(&cur_emb, cur_len, &mut t_cache)?;
            let step_ms = tt.elapsed().as_secs_f64() * 1e3;
            talker_ms += step_ms;
            if step == 0 {
                prefill_ms = step_ms;
            }

            sampling::apply_talker_masks(
                &mut logits,
                eos_id,
                &history_c0,
                req.sampling.repetition_penalty,
                req.sampling.repetition_window,
            );
            let c0 = sampling::sample_logits(&logits, &req.sampling, &mut rng);
            if c0 == eos_id {
                stop_reason = StopReason::Eos;
                break;
            }

            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
                break;
            }

            let c0_emb = self.talker.codec_embed_row(c0).to_vec();
            let tp = Instant::now();
            let codes = self.predictor.predict_frame(
                c0,
                &last_hidden,
                &c0_emb,
                &req.sampling,
                &mut rng,
                &mut cp_cache,
                None,
            )?;
            predictor_ms += tp.elapsed().as_secs_f64() * 1e3;

            history_c0.push(c0);
            pending.push(codes.clone());
            total_frames += 1;

            // Next Talker input: tts_pad + codec_embed(c0) + sum(cp.codec_embed[i](c_{i+1}))
            let mut next_emb = tts_pad.clone();
            for d in 0..h {
                next_emb[d] += c0_emb[d];
            }
            self.predictor.add_residual_codec_embeds(&codes, &mut next_emb);
            cur_emb = next_emb;
            cur_len = 1;

            if pending.len() >= chunk_frames {
                if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                    stop_reason = reason;
                    break;
                }
                let tv = Instant::now();
                let wav = self.vocoder.streaming_step(&pending, &mut v_state)?;
                vocoder_ms += tv.elapsed().as_secs_f64() * 1e3;
                pending.clear();
                if !first_emitted {
                    ttfa_ms = t_start.elapsed().as_secs_f64() * 1e3;
                    first_emitted = true;
                }
                if !on_chunk(&wav)? {
                    stop_reason = StopReason::ConsumerClosed;
                    break;
                }
            }
        }

        // Flush remaining partial chunk ONLY on clean EOS completion.
        if stop_reason == StopReason::Eos && !pending.is_empty() {
            if let Some(reason) = check_abort(req.cancel, t_start, req.deadline) {
                stop_reason = reason;
            } else {
                let tv = Instant::now();
                let wav = self.vocoder.streaming_step(&pending, &mut v_state)?;
                vocoder_ms += tv.elapsed().as_secs_f64() * 1e3;
                pending.clear();
                if !first_emitted {
                    ttfa_ms = t_start.elapsed().as_secs_f64() * 1e3;
                }
                if !on_chunk(&wav)? {
                    stop_reason = StopReason::ConsumerClosed;
                }
            }
        }

        Ok(TtsTiming {
            ttfa_ms,
            prep_ms,
            prefill_ms,
            talker_ms,
            predictor_ms,
            vocoder_ms,
            total_ms: t_start.elapsed().as_secs_f64() * 1e3,
            prefix_cache_hit_tokens: 0,
            frames: total_frames,
            sample_rate: self.cfg.sample_rate,
            eos_hit: stop_reason == StopReason::Eos,
            stop_reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vocoder::*;
    use weights::{Conv1dF32, ConvT1dF32, LinearF32, SnakeBetaParams};

    fn make_lin(in_d: usize, out_d: usize, bias: bool, seed: u32) -> LinearF32 {
        let weight: Vec<f32> = (0..out_d * in_d)
            .map(|i| (((i as u32).wrapping_mul(2654435761) ^ seed) % 1000) as f32 * 0.0005 - 0.25)
            .collect();
        let b = bias.then(|| (0..out_d).map(|i| (i as f32) * 0.01 - 0.05).collect());
        LinearF32 { weight, bias: b, in_dim: in_d, out_dim: out_d }
    }

    fn make_conv1d(in_c: usize, out_c: usize, k: usize, dilation: usize, groups: usize, seed: u32) -> CausalConv1d {
        let icg = in_c / groups;
        let weight: Vec<f32> = (0..out_c * icg * k)
            .map(|i| (((i as u32).wrapping_mul(1664525) ^ seed) % 1000) as f32 * 0.0004 - 0.2)
            .collect();
        let bias: Vec<f32> = (0..out_c).map(|i| ((i + 1) as f32) * 0.03).collect(); // deliberately nonzero!
        CausalConv1d::new(Conv1dF32 { weight, bias, in_c, out_c, k, dilation, groups })
    }

    fn make_conv_t(in_c: usize, out_c: usize, k: usize, stride: usize, seed: u32) -> CausalTransposeConv1d {
        let weight: Vec<f32> = (0..in_c * out_c * k)
            .map(|i| (((i as u32).wrapping_mul(22695477) ^ seed) % 1000) as f32 * 0.0004 - 0.2)
            .collect();
        let bias: Vec<f32> = (0..out_c).map(|i| ((i as f32) * 0.07) - 0.1).collect(); // deliberately nonzero!
        CausalTransposeConv1d::new(ConvT1dF32 { weight, bias, in_c, out_c, k, stride })
    }

    fn make_tiny_vocoder(window: usize) -> VocoderDecoder {
        let cfg = VocoderDecoderConfig {
            latent_dim: 16,
            codebook_dim: 8,
            codebook_size: 16,
            decoder_dim: 16,
            hidden_size: 8,
            intermediate_size: 16,
            head_dim: 4,
            num_attention_heads: 2,
            num_hidden_layers: 1,
            num_key_value_heads: 2,
            num_quantizers: 4,
            num_semantic_quantizers: 1,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            sliding_window: window,
            upsample_rates: vec![2, 2, 2, 2],
            upsampling_ratios: vec![2, 2],
        };
        let rvq = SplitRvq {
            semantic_codebook: (0..16 * 4).map(|i| (i as f32) * 0.02 - 0.5).collect(),
            semantic_out_proj: make_lin(4, 8, true, 1),
            acoustic_codebooks: (0..3)
                .map(|q| (0..16 * 4).map(|i| ((i + q * 7) as f32) * 0.015 - 0.3).collect())
                .collect(),
            acoustic_out_proj: make_lin(4, 8, true, 2), // intentionally different from semantic!
            rvq_dim: 4,
            out_dim: 8,
            bins: 16,
        };
        let make_snake = |c: usize, s: u32| SnakeBetaParams::from_raw(
            (0..c).map(|i| (((i + s as usize) % 11) as f32 - 5.0) * 0.08).collect(),
            (0..c).map(|i| (((i + s as usize) % 13) as f32 - 6.0) * 0.06).collect(),
        );
        let make_cnx = |d: usize, s: u32| ConvNeXtBlock {
            dwconv: make_conv1d(d, d, 7, 1, d, s),
            ln_weight: vec![1.0; d],
            ln_bias: vec![0.02; d],
            pwconv1: make_lin(d, 4 * d, true, s + 1),
            pwconv2: make_lin(4 * d, d, true, s + 2),
            gamma: vec![0.1; d],
            dim: d,
        };
        let make_res = |d: usize, dil: usize, s: u32| DecoderResidualUnit {
            act1: make_snake(d, s),
            conv1: make_conv1d(d, d, 7, dil, 1, s + 1),
            act2: make_snake(d, s + 2),
            conv2: make_conv1d(d, d, 1, 1, 1, s + 3),
            dim: d,
        };
        let make_blk = |in_d: usize, out_d: usize, r: usize, s: u32| DecoderBlock {
            snake: make_snake(in_d, s),
            upsample: make_conv_t(in_d, out_d, 2 * r, r, s + 1),
            units: [
                make_res(out_d, 1, s + 10),
                make_res(out_d, 3, s + 20),
                make_res(out_d, 9, s + 30),
            ],
            in_dim: in_d,
            out_dim: out_d,
        };
        VocoderDecoder {
            cfg,
            rvq,
            pre_conv: make_conv1d(8, 16, 3, 1, 1, 10),
            pt_in_proj: make_lin(16, 8, true, 11),
            pt_layers: vec![VocoderAttnLayer {
                input_norm: vec![1.0; 8],
                post_norm: vec![1.0; 8],
                q_proj: make_lin(8, 8, false, 12),
                k_proj: make_lin(8, 8, false, 13),
                v_proj: make_lin(8, 8, false, 14),
                o_proj: make_lin(8, 8, false, 15),
                attn_scale: vec![0.5; 8],
                gate_proj: make_lin(8, 16, false, 16),
                up_proj: make_lin(8, 16, false, 17),
                down_proj: make_lin(16, 8, false, 18),
                mlp_scale: vec![0.3; 8],
            }],
            pt_norm: vec![1.0; 8],
            pt_out_proj: make_lin(8, 16, true, 19),
            upsample: [
                (make_conv_t(16, 16, 2, 2, 20), make_cnx(16, 21)),
                (make_conv_t(16, 16, 2, 2, 25), make_cnx(16, 26)),
            ],
            init_conv: make_conv1d(16, 16, 7, 1, 1, 30),
            blocks: [
                make_blk(16, 8, 2, 40),
                make_blk(8, 4, 2, 80),
                make_blk(4, 2, 2, 120),
                make_blk(2, 1, 2, 160),
            ],
            out_snake: make_snake(1, 200),
            out_conv: make_conv1d(1, 1, 7, 1, 1, 201),
        }
    }

    #[test]
    fn vocoder_streaming_matches_full_across_swa_boundary_matrix() -> Result<()> {
        // Test SWA=72 boundary crossings across lengths and chunk sizes with nonzero biases!
        let voc = make_tiny_vocoder(72);
        for &len in &[71usize, 72, 73, 75, 76, 143, 144, 145] {
            let frames: Vec<Vec<u32>> = (0..len)
                .map(|t| (0..4).map(|q| ((t * 5 + q * 3) % 16) as u32).collect())
                .collect();
            let full = voc.decode_full(&frames)?;
            assert_eq!(full.len(), len * 64);
            for &chunk in &[1usize, 2, 3, 4, 7, 16] {
                let mut st = voc.make_state();
                let mut streamed = Vec::with_capacity(full.len());
                for c in frames.chunks(chunk) {
                    streamed.extend_from_slice(&voc.streaming_step(c, &mut st)?);
                }
                assert_eq!(streamed.len(), full.len());
                let max_err = full
                    .iter()
                    .zip(&streamed)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_err < 1e-4, "len={len} chunk={chunk} max_err={max_err}");
            }
        }
        Ok(())
    }

    #[test]
    fn split_rvq_uses_distinct_semantic_and_acoustic_projections() -> Result<()> {
        let mut sem_w = vec![0.0f32; 8 * 4];
        let mut ac_w = vec![0.0f32; 8 * 4];
        for i in 0..4 {
            sem_w[i * 4 + i] = 2.0; // diagonal 2x
            ac_w[(i + 4) * 4 + i] = 3.0; // lower half 3x
        }
        let rvq = SplitRvq {
            semantic_codebook: vec![1.0; 2 * 4],
            semantic_out_proj: LinearF32 { weight: sem_w, bias: None, in_dim: 4, out_dim: 8 },
            acoustic_codebooks: vec![vec![1.0; 2 * 4]],
            acoustic_out_proj: LinearF32 { weight: ac_w, bias: None, in_dim: 4, out_dim: 8 },
            rvq_dim: 4,
            out_dim: 8,
            bins: 2,
        };
        let out = rvq.decode_frames(&[vec![0, 1]])?;
        assert_eq!(out, vec![2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]);
        Ok(())
    }

    #[test]
    fn cancel_and_state_reset_isolate_requests() {
        let cancel = AtomicBool::new(true);
        assert_eq!(
            check_abort(Some(&cancel), Instant::now(), None),
            Some(StopReason::Cancelled)
        );
        let cancel = AtomicBool::new(false);
        assert_eq!(
            check_abort(Some(&cancel), Instant::now(), Some(Duration::from_nanos(0))),
            Some(StopReason::Deadline)
        );
    }
}
