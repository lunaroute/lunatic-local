//! Exact Qwen3-TTS prompt embedding assembly (dual text + codec additive fusion).
//!
//! Matches `mlx_audio.tts.models.qwen3_tts.qwen3_tts._prepare_generation_inputs`:
//! ```text
//! chat_ids = encode("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")
//! C = codec_prefix + optional_speaker + [codec_pad, codec_bos]
//! prefill =
//!     optional_instruct
//!     + proj(chat_ids[:3])
//!     + ([tts_pad] * (len(C) - 2) + [tts_bos]) ⊕ C[:-1]
//!     + (proj(chat_ids[3:-5]) + [tts_eos]) ⊕ codec_pad
//!     + [tts_pad ⊕ codec_bos]
//! ```
//! Notice the three separate token namespaces:
//! - Chat tokens: `<|im_start|>=151644`, `<|im_end|>=151645`
//! - TTS text tokens: `pad=151671`, `bos=151672`, `eod=151673`
//! - Codec tokens: `pad=2148`, `bos=2149`, `eos=2150`, `think=2154`, `nothink=2155`, `think_bos=2156`, `think_eos=2157`

use super::config::Qwen3TtsConfig;
use super::weights::LinearF32;
use anyhow::{ensure, Result};

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Project text token IDs through `text_embedding` then biased 2-layer `ResizeMLP` (`fc1 -> SiLU -> fc2`).
pub fn project_text_ids(
    ids: &[u32],
    text_emb: &[f32],
    text_hidden: usize,
    fc1: &LinearF32,
    fc2: &LinearF32,
) -> Vec<f32> {
    let out_h = fc2.out_dim;
    let mut out = vec![0.0f32; ids.len() * out_h];
    let mut mid = vec![0.0f32; fc1.out_dim];
    for (t, &id) in ids.iter().enumerate() {
        let row = &text_emb[(id as usize) * text_hidden..(id as usize + 1) * text_hidden];
        fc1.forward_vec(row, &mut mid);
        for v in &mut mid {
            *v = silu(*v);
        }
        fc2.forward_vec(&mid, &mut out[t * out_h..(t + 1) * out_h]);
    }
    out
}

/// Lookup codec token IDs from `talker.model.codec_embedding`.
pub fn lookup_codec_ids(ids: &[u32], codec_emb: &[f32], hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; ids.len() * hidden];
    for (t, &id) in ids.iter().enumerate() {
        let src = &codec_emb[(id as usize) * hidden..(id as usize + 1) * hidden];
        out[t * hidden..(t + 1) * hidden].copy_from_slice(src);
    }
    out
}

/// Compute exact prefill sequence length without allocating or projecting token embeddings.
pub fn expected_prefill_len(
    cfg: &Qwen3TtsConfig,
    chat_ids_len: usize,
    instruct_ids_len: usize,
    language: &str,
    preset_speaker: Option<&str>,
    has_xvec_speaker: bool,
) -> Result<usize> {
    ensure!(
        chat_ids_len >= 8,
        "chat token sequence too short ({chat_ids_len} < 8); expected <|im_start|>assistant\\n...<|im_end|>\\n<|im_start|>assistant\\n"
    );
    let codec_prefix_len = if cfg.talker.resolve_language_id(language, preset_speaker).is_some() {
        4
    } else {
        3
    };
    let has_speaker = has_xvec_speaker || preset_speaker.is_some();
    let codec_len = codec_prefix_len + usize::from(has_speaker) + 2;
    Ok(instruct_ids_len + codec_len + chat_ids_len - 4)
}

/// Build the full prefill embedding matrix `[seq_len, hidden]` and `tts_pad_embed` `[hidden]`.
#[allow(clippy::too_many_arguments)]
pub fn build_prefill_embeds(
    cfg: &Qwen3TtsConfig,
    chat_ids: &[u32],
    instruct_ids: Option<&[u32]>,
    language: &str,
    preset_speaker: Option<&str>,
    xvec_speaker: Option<&[f32]>,
    text_emb: &[f32],
    codec_emb: &[f32],
    fc1: &LinearF32,
    fc2: &LinearF32,
) -> Result<(Vec<f32>, Vec<f32>, usize)> {
    ensure!(
        chat_ids.len() >= 8,
        "chat token sequence too short ({} < 8); expected <|im_start|>assistant\\n...<|im_end|>\\n<|im_start|>assistant\\n",
        chat_ids.len()
    );
    let h = cfg.talker.hidden_size;
    let th = cfg.talker.text_hidden_size;
    let tc = &cfg.talker;

    // Validate token bounds early.
    for &id in chat_ids {
        ensure!((id as usize) < tc.text_vocab_size, "chat token id {id} out of text vocab");
    }
    if let Some(ins) = instruct_ids {
        for &id in ins {
            ensure!((id as usize) < tc.text_vocab_size, "instruct token id {id} out of text vocab");
        }
    }

    let text_proj = project_text_ids(chat_ids, text_emb, th, fc1, fc2);
    let tts_specials = project_text_ids(
        &[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id],
        text_emb,
        th,
        fc1,
        fc2,
    );
    let tts_bos = &tts_specials[0..h];
    let tts_eos = &tts_specials[h..2 * h];
    let tts_pad = &tts_specials[2 * h..3 * h];

    // Resolve speaker embedding (X-vector takes precedence on Base; spk_id on CustomVoice).
    let spk_owned: Option<Vec<f32>>;
    let speaker_vec: Option<&[f32]> = if let Some(xv) = xvec_speaker {
        ensure!(xv.len() == h, "speaker embedding len {} != talker hidden {h}", xv.len());
        Some(xv)
    } else if let Some(name) = preset_speaker {
        let sid = tc
            .speaker_id(name)
            .ok_or_else(|| anyhow::anyhow!("unknown preset speaker '{name}'"))?;
        spk_owned = Some(lookup_codec_ids(&[sid], codec_emb, h));
        spk_owned.as_deref()
    } else {
        None
    };

    // Language codec prefix (with dialect override for CustomVoice speakers).
    let lang_id = tc.resolve_language_id(language, preset_speaker);
    let codec_prefix: Vec<u32> = if let Some(lid) = lang_id {
        vec![tc.codec_think_id, tc.codec_think_bos_id, lid, tc.codec_think_eos_id]
    } else {
        vec![tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id]
    };
    let codec_prefix_emb = lookup_codec_ids(&codec_prefix, codec_emb, h);
    let codec_pad_emb = &codec_emb[(tc.codec_pad_id as usize) * h..(tc.codec_pad_id as usize + 1) * h];
    let codec_bos_emb = &codec_emb[(tc.codec_bos_id as usize) * h..(tc.codec_bos_id as usize + 1) * h];

    // C = codec_prefix + optional_speaker + [codec_pad, codec_bos]
    let mut codec_seq: Vec<f32> = Vec::with_capacity((codec_prefix.len() + 3) * h);
    codec_seq.extend_from_slice(&codec_prefix_emb);
    if let Some(sv) = speaker_vec {
        codec_seq.extend_from_slice(sv);
    }
    codec_seq.extend_from_slice(codec_pad_emb);
    codec_seq.extend_from_slice(codec_bos_emb);
    let codec_len = codec_seq.len() / h;

    let mut out = Vec::new();
    // 1. optional instruct prefix (1.7B CustomVoice)
    if let Some(ins_ids) = instruct_ids {
        if !ins_ids.is_empty() {
            let ins_emb = project_text_ids(ins_ids, text_emb, th, fc1, fc2);
            out.extend_from_slice(&ins_emb);
        }
    }
    // 2. role_embed = projected_text[:3]
    out.extend_from_slice(&text_proj[0..3 * h]);
    // 3. ([tts_pad] * (len(C) - 2) + [tts_bos]) + C[:-1]
    let pad_count = codec_len - 2;
    for i in 0..pad_count {
        let c_row = &codec_seq[i * h..(i + 1) * h];
        for d in 0..h {
            out.push(tts_pad[d] + c_row[d]);
        }
    }
    {
        let c_row = &codec_seq[pad_count * h..(pad_count + 1) * h];
        for d in 0..h {
            out.push(tts_bos[d] + c_row[d]);
        }
    }
    // 4. (projected_text[3:-5] + [tts_eos]) + codec_pad
    let body_end = chat_ids.len() - 5;
    for t in 3..body_end {
        let t_row = &text_proj[t * h..(t + 1) * h];
        for d in 0..h {
            out.push(t_row[d] + codec_pad_emb[d]);
        }
    }
    for d in 0..h {
        out.push(tts_eos[d] + codec_pad_emb[d]);
    }
    // 5. [tts_pad + codec_bos]
    for d in 0..h {
        out.push(tts_pad[d] + codec_bos_emb[d]);
    }

    let seq_len = out.len() / h;
    Ok((out, tts_pad.to_vec(), seq_len))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen3_tts::config::{CodePredictorConfig, TalkerConfig, TtsModelType, VocoderDecoderConfig};
    use std::collections::HashMap;

    fn tiny_cfg() -> Qwen3TtsConfig {
        let mut lang_ids = HashMap::new();
        lang_ids.insert("english".to_string(), 2050u32);
        let mut spk_ids = HashMap::new();
        spk_ids.insert("ryan".to_string(), serde_json::json!(3061u32));
        Qwen3TtsConfig {
            model_type: TtsModelType::Base,
            model_size: "0b6".into(),
            tts_bos_token_id: 2,
            tts_eos_token_id: 3,
            tts_pad_token_id: 1,
            gen_defaults: Default::default(),
            sample_rate: 24_000,
            talker: TalkerConfig {
                hidden_size: 4,
                intermediate_size: 8,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 2,
                rms_norm_eps: 1e-6,
                rope_theta: 1e6,
                vocab_size: 3200,
                text_vocab_size: 16,
                text_hidden_size: 4,
                num_code_groups: 2,
                codec_bos_id: 10,
                codec_eos_token_id: 11,
                codec_pad_id: 12,
                codec_think_id: 13,
                codec_nothink_id: 14,
                codec_think_bos_id: 15,
                codec_think_eos_id: 16,
                codec_language_id: lang_ids,
                spk_id: spk_ids,
                spk_is_dialect: HashMap::new(),
                code_predictor_config: CodePredictorConfig {
                    hidden_size: 4,
                    intermediate_size: 8,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: 1,
                    head_dim: 2,
                    rms_norm_eps: 1e-6,
                    rope_theta: 1e6,
                    vocab_size: 16,
                    num_code_groups: 2,
                },
            },
            speaker_encoder: None,
            vocoder: VocoderDecoderConfig {
                codebook_size: 16,
                codebook_dim: 4,
                num_quantizers: 2,
                num_semantic_quantizers: 1,
                latent_dim: 4,
                decoder_dim: 8,
                hidden_size: 4,
                intermediate_size: 8,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 2,
                rms_norm_eps: 1e-6,
                rope_theta: 1e4,
                sliding_window: 72,
                upsampling_ratios: vec![2, 2],
                upsample_rates: vec![2, 2, 2, 2],
            },
        }
    }

    #[test]
    fn expected_prefill_len_matches_built_embeds() -> Result<()> {
        let cfg = tiny_cfg();
        let text_emb = vec![0.01f32; 16 * 4];
        let codec_emb = vec![0.02f32; 3200 * 4];
        let fc1 = LinearF32 { weight: vec![0.1; 16], bias: Some(vec![0.0; 4]), in_dim: 4, out_dim: 4 };
        let fc2 = LinearF32 { weight: vec![0.1; 16], bias: Some(vec![0.0; 4]), in_dim: 4, out_dim: 4 };
        let xvec = vec![0.05f32; 4];
        for chat_len in [8usize, 13, 25] {
            let chat_ids = vec![6u32; chat_len];
            for lang in ["auto", "english"] {
                for ins in [None, Some(&[7u32, 8, 9][..])] {
                    for (preset, xv) in [(None, None), (None, Some(&xvec[..])), (Some("ryan"), None)] {
                        let exp = expected_prefill_len(
                            &cfg,
                            chat_ids.len(),
                            ins.map_or(0, |s| s.len()),
                            lang,
                            preset,
                            xv.is_some(),
                        )?;
                        let (_, _, actual) = build_prefill_embeds(
                            &cfg, &chat_ids, ins, lang, preset, xv, &text_emb, &codec_emb, &fc1, &fc2,
                        )?;
                        assert_eq!(exp, actual, "chat={chat_len} lang={lang} ins={} preset={preset:?} xv={}", ins.is_some(), xv.is_some());
                    }
                }
            }
        }
        Ok(())
    }
}
