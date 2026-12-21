//! NVIDIA Nemotron 3.5 ASR Streaming 0.6B (`nemotron3_5_asr`) config, tokenizer, and 2-layer LSTM RNN-T predictor.

use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NemotronAsrConfig {
    pub enc_layers: usize,
    pub enc_dim: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub enc_inter: usize,
    pub enc_conv_kernel: usize,
    pub sliding_window: usize,
    pub default_lookahead: usize,
    pub sub_channels: usize,
    pub sub_factor: usize,
    pub num_mel_bins: usize,
    pub scale_input: bool,

    pub dec_layers: usize,
    pub dec_dim: usize,
    pub vocab_size: usize,
    pub blank_token_id: u32,
    pub max_symbols_per_step: usize,
    pub num_prompts: usize,
    pub prompt_inter: usize,
    pub default_prompt_id: usize,
    pub prompt_dict: HashMap<String, usize>,
}

impl NemotronAsrConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: serde_json::Value = serde_json::from_str(&txt).context("parse config.json")?;
        let mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        if mt != "nemotron3_5_asr" && mt != "nemotron_asr_streaming" {
            bail!("expected model_type=\"nemotron3_5_asr\", got \"{mt}\"");
        }
        let enc = root.get("encoder_config").context("missing encoder_config")?;
        let u = |v: &serde_json::Value, k: &str, def: usize| {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def)
        };
        let b = |v: &serde_json::Value, k: &str, def: bool| {
            v.get(k).and_then(|x| x.as_bool()).unwrap_or(def)
        };

        let mut prompt_dict = HashMap::new();
        let proc_path = dir.join("processor_config.json");
        if proc_path.is_file() {
            if let Ok(ptxt) = std::fs::read_to_string(&proc_path) {
                if let Ok(pv) = serde_json::from_str::<serde_json::Value>(&ptxt) {
                    if let Some(pd) = pv.get("prompt_dictionary").and_then(|v| v.as_object()) {
                        for (k, v) in pd {
                            if let Some(id) = v.as_u64() {
                                prompt_dict.insert(k.to_ascii_lowercase(), id as usize);
                            }
                        }
                    }
                }
            }
        }

        let enc_dim = u(enc, "hidden_size", 1024);
        let enc_heads = u(enc, "num_attention_heads", 8);
        Ok(Self {
            enc_layers: u(enc, "num_hidden_layers", 24),
            enc_dim,
            enc_heads,
            enc_head_dim: enc_dim / enc_heads,
            enc_inter: u(enc, "intermediate_size", 4096),
            enc_conv_kernel: u(enc, "conv_kernel_size", 9),
            sliding_window: u(enc, "sliding_window", 57),
            default_lookahead: u(enc, "default_num_lookahead_tokens", 3),
            sub_channels: u(enc, "subsampling_conv_channels", 256),
            sub_factor: u(enc, "subsampling_factor", 8),
            num_mel_bins: u(enc, "num_mel_bins", 128),
            scale_input: b(enc, "scale_input", false),

            dec_layers: u(&root, "num_decoder_layers", 2),
            dec_dim: u(&root, "decoder_hidden_size", 640),
            vocab_size: u(&root, "vocab_size", 13_088),
            blank_token_id: u(&root, "blank_token_id", 13_087) as u32,
            max_symbols_per_step: u(&root, "max_symbols_per_step", 10),
            num_prompts: u(&root, "num_prompts", 128),
            prompt_inter: u(&root, "prompt_intermediate_size", 2048),
            default_prompt_id: u(&root, "default_prompt_id", 101),
            prompt_dict,
        })
    }

    pub fn resolve_prompt_id(&self, lang: Option<&str>) -> usize {
        match lang {
            Some(l) if !l.is_empty() => self
                .prompt_dict
                .get(&l.to_ascii_lowercase())
                .copied()
                .unwrap_or(self.default_prompt_id),
            _ => self.default_prompt_id,
        }
    }

    /// Offline causal Conv2D subsampling output length: 3 layers of `floor(L / 2) + 1`.
    pub fn subsampled_len(&self, mel_frames: usize) -> usize {
        let mut t = mel_frames;
        let n_down = self.sub_factor.trailing_zeros();
        for _ in 0..n_down {
            t = t / 2 + 1;
        }
        t
    }
}

pub struct NemotronAsrTokenizer {
    id_to_piece: Vec<String>,
    special_ids: HashSet<u32>,
}

impl NemotronAsrTokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("tokenizer.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: serde_json::Value = serde_json::from_str(&txt).context("parse tokenizer.json")?;
        let vocab_obj = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .context("tokenizer.json missing model.vocab")?;
        let mut max_id = vocab_obj.len();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for a in added {
                if let Some(id) = a.get("id").and_then(|x| x.as_u64()) {
                    max_id = max_id.max(id as usize + 1);
                }
            }
        }
        let mut id_to_piece = vec![String::new(); max_id];
        let mut special_ids = HashSet::new();
        for (piece, id_v) in vocab_obj {
            if let Some(id) = id_v.as_u64() {
                if (id as usize) < id_to_piece.len() {
                    id_to_piece[id as usize] = piece.clone();
                }
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for a in added {
                if let (Some(id), Some(content)) = (
                    a.get("id").and_then(|x| x.as_u64()),
                    a.get("content").and_then(|x| x.as_str()),
                ) {
                    if (id as usize) < id_to_piece.len() {
                        id_to_piece[id as usize] = content.to_string();
                    }
                    if a.get("special").and_then(|x| x.as_bool()).unwrap_or(false) {
                        special_ids.insert(id as u32);
                    }
                }
            }
        }
        Ok(Self { id_to_piece, special_ids })
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            for ch in piece.chars() {
                if ch == '▁' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        let s = String::from_utf8_lossy(&bytes);
        s.trim_start().to_string()
    }

    /// Decode `(token_id, encoder_frame)` pairs into `(text, word_timestamps)` using 80 ms/frame.
    pub fn decode_with_word_timestamps(
        &self,
        tokens_and_frames: &[(u32, usize)],
        frame_sec: f64,
        max_sec: f64,
    ) -> (String, Vec<crate::cohere_asr::WordTimestamp>) {
        let mut all_bytes = Vec::with_capacity(tokens_and_frames.len() * 4);
        let mut words: Vec<crate::cohere_asr::WordTimestamp> = Vec::new();
        let mut cur_bytes: Vec<u8> = Vec::new();
        let mut cur_start: Option<f64> = None;
        let mut cur_end: f64 = 0.0;

        let flush = |words: &mut Vec<crate::cohere_asr::WordTimestamp>,
                     cur_bytes: &mut Vec<u8>,
                     cur_start: &mut Option<f64>,
                     cur_end: f64,
                     max_sec: f64| {
            if !cur_bytes.is_empty() {
                let w = String::from_utf8_lossy(cur_bytes).trim().to_string();
                if !w.is_empty() {
                    let s = cur_start.unwrap_or(0.0).min(max_sec);
                    let e = (cur_end.max(s + frame_sec)).min(max_sec);
                    words.push(crate::cohere_asr::WordTimestamp {
                        word: w,
                        start: (s * 100.0).round() / 100.0,
                        end: (e * 100.0).round() / 100.0,
                    });
                }
                cur_bytes.clear();
            }
            *cur_start = None;
        };

        for &(id, frame) in tokens_and_frames {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            let t_sec = frame as f64 * frame_sec;
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    all_bytes.push(b);
                    if cur_start.is_none() { cur_start = Some(t_sec); }
                    cur_bytes.push(b);
                    cur_end = t_sec + frame_sec;
                    continue;
                }
            }
            for ch in piece.chars() {
                if ch == '▁' {
                    all_bytes.push(b' ');
                    flush(&mut words, &mut cur_bytes, &mut cur_start, cur_end, max_sec);
                } else {
                    let mut buf = [0u8; 4];
                    let enc = ch.encode_utf8(&mut buf).as_bytes();
                    all_bytes.extend_from_slice(enc);
                    if cur_start.is_none() { cur_start = Some(t_sec); }
                    cur_bytes.extend_from_slice(enc);
                    cur_end = t_sec + frame_sec;
                }
            }
        }
        flush(&mut words, &mut cur_bytes, &mut cur_start, cur_end, max_sec);
        let s = String::from_utf8_lossy(&all_bytes);
        (s.trim_start().to_string(), words)
    }
}

/// Exact 2-layer PyTorch LSTM + linear projector for RNN-T prediction network (runs only on non-blank tokens!).
pub struct NemotronRnntPredictor {
    pub d: usize,
    pub n_layers: usize,
    pub blank_id: u32,
    pub embedding: Vec<f32>, // [vocab, d]
    pub w_ih: Vec<Vec<f32>>, // per layer: [4*d, d]
    pub w_hh: Vec<Vec<f32>>, // per layer: [4*d, d]
    pub bias: Vec<Vec<f32>>, // per layer: bias_ih + bias_hh [4*d]
    pub proj_w: Vec<f32>,    // [d, d]
    pub proj_b: Vec<f32>,    // [d]
}

impl NemotronRnntPredictor {
    /// Run one LSTM step for `tok_id` updating `(h_state, c_state)` and returning projected `[d]` vector.
    pub fn step(&self, tok_id: u32, h_state: &mut [Vec<f32>], c_state: &mut [Vec<f32>], out: &mut [f32]) {
        let d = self.d;
        let mut inp = vec![0.0f32; d];
        let emb_off = (tok_id as usize) * d;
        if emb_off + d <= self.embedding.len() {
            inp.copy_from_slice(&self.embedding[emb_off..emb_off + d]);
        }
        let mut gates = vec![0.0f32; 4 * d];
        let mut next_h = vec![0.0f32; d];
        for l in 0..self.n_layers {
            let w_ih = &self.w_ih[l];
            let w_hh = &self.w_hh[l];
            let b = &self.bias[l];
            let h_prev = &h_state[l];
            let c_cur = &mut c_state[l];
            // Zero-overhead single-thread 4-way unrolled NEON-vectorizable matvec (avoids 250+ OS thread spawns/clip!)
            for r in 0..4 * d {
                let r_off = r * d;
                let wih_r = &w_ih[r_off..r_off + d];
                let whh_r = &w_hh[r_off..r_off + d];
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut j = 0;
                while j + 4 <= d {
                    a0 += wih_r[j] * inp[j] + whh_r[j] * h_prev[j];
                    a1 += wih_r[j + 1] * inp[j + 1] + whh_r[j + 1] * h_prev[j + 1];
                    a2 += wih_r[j + 2] * inp[j + 2] + whh_r[j + 2] * h_prev[j + 2];
                    a3 += wih_r[j + 3] * inp[j + 3] + whh_r[j + 3] * h_prev[j + 3];
                    j += 4;
                }
                gates[r] = b[r] + (a0 + a1) + (a2 + a3);
            }
            // PyTorch LSTM gate order: i (0..d), f (d..2d), g (2d..3d), o (3d..4d)
            for j in 0..d {
                let gi = 1.0 / (1.0 + (-gates[j]).exp());
                let gf = 1.0 / (1.0 + (-gates[d + j]).exp());
                let gg = gates[2 * d + j].tanh();
                let go = 1.0 / (1.0 + (-gates[3 * d + j]).exp());
                let c_new = gf * c_cur[j] + gi * gg;
                c_cur[j] = c_new;
                next_h[j] = go * c_new.tanh();
            }
            h_state[l].copy_from_slice(&next_h);
            inp.copy_from_slice(&next_h);
        }
        // decoder_projector: [d, d] + bias
        for r in 0..d {
            let w_r = &self.proj_w[r * d..(r + 1) * d];
            let mut acc = self.proj_b[r];
            for j in 0..d {
                acc += w_r[j] * inp[j];
            }
            out[r] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_subsampling_length_matches_nemo() {
        let cfg = NemotronAsrConfig {
            enc_layers: 24, enc_dim: 1024, enc_heads: 8, enc_head_dim: 128, enc_inter: 4096,
            enc_conv_kernel: 9, sliding_window: 57, default_lookahead: 3, sub_channels: 256,
            sub_factor: 8, num_mel_bins: 128, scale_input: false, dec_layers: 2, dec_dim: 640,
            vocab_size: 13088, blank_token_id: 13087, max_symbols_per_step: 10,
            num_prompts: 128, prompt_inter: 2048, default_prompt_id: 101, prompt_dict: HashMap::new(),
        };
        assert_eq!(cfg.subsampled_len(128), 17);
        assert_eq!(cfg.subsampled_len(1002), 127);
    }
}
