//! OpenAI Whisper (`whisper`: Large v3, Large v3 Turbo, etc.) config, exact N_FFT=400 log-mel
//! frontend, and GPT-2 ByteLevel BPE tokenizer.

use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::path::Path;

pub const WHISPER_SAMPLE_RATE: u32 = 16_000;
pub const WHISPER_N_FFT: usize = 400;
pub const WHISPER_HOP_LENGTH: usize = 160;
pub const WHISPER_N_FREQ_BINS: usize = WHISPER_N_FFT / 2 + 1; // 201
pub const WHISPER_CHUNK_SAMPLES: usize = 30 * WHISPER_SAMPLE_RATE as usize; // 480,000
pub const WHISPER_CHUNK_FRAMES: usize = 3_000; // 30s @ 100 Hz

#[derive(Debug, Clone)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub enc_layers: usize,
    pub enc_heads: usize,
    pub enc_ffn_dim: usize,
    pub dec_layers: usize,
    pub dec_heads: usize,
    pub dec_ffn_dim: usize,
    pub head_dim: usize,
    pub num_mel_bins: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub vocab_size: usize,
    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
}

impl WhisperConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: serde_json::Value = serde_json::from_str(&txt).context("parse config.json")?;
        let mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        if mt != "whisper" {
            bail!("expected model_type=\"whisper\", got \"{mt}\"");
        }
        let u = |k: &str, def: usize| {
            root.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def)
        };
        let d_model = u("d_model", 1280);
        let enc_heads = u("encoder_attention_heads", 20);
        let dec_heads = u("decoder_attention_heads", enc_heads);
        anyhow::ensure!(
            enc_heads != 0 && enc_heads == dec_heads && d_model % enc_heads == 0,
            "unsupported Whisper head geometry: d_model={d_model}, enc_heads={enc_heads}, dec_heads={dec_heads}"
        );
        Ok(Self {
            d_model,
            enc_layers: u("encoder_layers", 32),
            enc_heads,
            enc_ffn_dim: u("encoder_ffn_dim", d_model * 4),
            dec_layers: u("decoder_layers", 4),
            dec_heads,
            dec_ffn_dim: u("decoder_ffn_dim", d_model * 4),
            head_dim: d_model / enc_heads,
            num_mel_bins: u("num_mel_bins", 128),
            max_source_positions: u("max_source_positions", 1500),
            max_target_positions: u("max_target_positions", 448),
            vocab_size: u("vocab_size", 51_866),
            decoder_start_token_id: u("decoder_start_token_id", 50_258) as u32,
            eos_token_id: u("eos_token_id", 50_257) as u32,
        })
    }
}

/// Exact Whisper log-mel frontend (`n_fft=400`, `hop=160`, periodic Hann window, Slaney mel bank,
/// `log10` dynamic-range clamping and `(x + 4) / 4` normalization).
pub struct WhisperMelFrontend {
    n_mels: usize,
    window: [f32; WHISPER_N_FFT],
    mel_fb: Vec<f32>, // [n_mels, 201]
    mel_ranges: Vec<(u16, u16)>,
    // Precomputed 16-pt & 25-pt DFT twiddles for exact Cooley-Tukey 400 = 16 * 25 FFT!
    tw16_re: [[f32; 16]; 16],
    tw16_im: [[f32; 16]; 16],
    tw25_re: [[f32; 25]; 25],
    tw25_im: [[f32; 25]; 25],
    tw400_re: [[f32; 16]; 25],
    tw400_im: [[f32; 16]; 25],
}

impl WhisperMelFrontend {
    pub fn new(n_mels: usize) -> Self {
        // Periodic Hann window (torch.hann_window(400, periodic=True))
        let mut window = [0.0f32; WHISPER_N_FFT];
        for i in 0..WHISPER_N_FFT {
            window[i] = 0.5 * (1.0 - (2.0 * PI * i as f32 / WHISPER_N_FFT as f32).cos());
        }
        let mel_fb = build_whisper_slaney_mel_fb(n_mels);
        let mut mel_ranges = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let row = &mel_fb[m * WHISPER_N_FREQ_BINS..(m + 1) * WHISPER_N_FREQ_BINS];
            let mut s = WHISPER_N_FREQ_BINS;
            let mut e = 0usize;
            for b in 0..WHISPER_N_FREQ_BINS {
                if row[b] != 0.0 {
                    if s == WHISPER_N_FREQ_BINS { s = b; }
                    e = b + 1;
                }
            }
            mel_ranges.push(if s < e { (s as u16, e as u16) } else { (0, 0) });
        }

        let mut tw16_re = [[0.0f32; 16]; 16];
        let mut tw16_im = [[0.0f32; 16]; 16];
        for k in 0..16 {
            for n in 0..16 {
                let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / 16.0;
                tw16_re[k][n] = a.cos() as f32;
                tw16_im[k][n] = a.sin() as f32;
            }
        }
        let mut tw25_re = [[0.0f32; 25]; 25];
        let mut tw25_im = [[0.0f32; 25]; 25];
        for k in 0..25 {
            for n in 0..25 {
                let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / 25.0;
                tw25_re[k][n] = a.cos() as f32;
                tw25_im[k][n] = a.sin() as f32;
            }
        }
        let mut tw400_re = [[0.0f32; 16]; 25];
        let mut tw400_im = [[0.0f32; 16]; 25];
        for k2 in 0..25 {
            for n1 in 0..16 {
                let a = -2.0 * std::f64::consts::PI * (k2 * n1) as f64 / 400.0;
                tw400_re[k2][n1] = a.cos() as f32;
                tw400_im[k2][n1] = a.sin() as f32;
            }
        }
        Self { n_mels, window, mel_fb, mel_ranges, tw16_re, tw16_im, tw25_re, tw25_im, tw400_re, tw400_im }
    }

    /// Compute Whisper log-mel spectrogram `[n_frames, n_mels]` for `n_frames` (must be even, <= 3000).
    /// Pass `n_frames = 3000` for the classic 30-second window, or a shorter multiple of 128 for dynamic-length encoding.
    pub fn extract_frames(&self, pcm: &[f32], n_frames: usize) -> Vec<f32> {
        const SILENCE_LOG_MEL: f32 = -10.0; // log10(1e-10)
        let n_frames = n_frames.clamp(128, WHISPER_CHUNK_FRAMES);
        let n_audio = n_frames * WHISPER_HOP_LENGTH;
        let pad = WHISPER_N_FFT / 2; // 200
        let copy_n = pcm.len().min(n_audio);
        let n_mels = self.n_mels;
        if copy_n == 0 {
            return vec![(SILENCE_LOG_MEL + 4.0) * 0.25; n_frames * n_mels];
        }

        // A window starting after the copied PCM is all zero. If any such
        // windows fit, the samples reflected at the right edge are also zero:
        // the copied PCM ends at least one hop plus `pad` before that edge.
        let live_frames = (pad + copy_n).div_ceil(WHISPER_HOP_LENGTH).min(n_frames);
        let mut padded = vec![0.0f32; (live_frames - 1) * WHISPER_HOP_LENGTH + WHISPER_N_FFT];
        padded[pad..pad + copy_n].copy_from_slice(&pcm[..copy_n]);
        // Reflect padding (`torch.stft(..., center=True, pad_mode="reflect")`)
        for i in 0..pad {
            padded[pad - 1 - i] = padded[pad + 1 + i];
        }
        let right = pad + n_audio;
        for i in 0..padded.len().saturating_sub(right) {
            padded[right + i] = padded[right - 2 - i];
        }

        let mut mel = vec![0.0f32; n_frames * n_mels];
        let (live_mel, silence) = mel.split_at_mut(live_frames * n_mels);
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
        let chunk = live_frames.div_ceil(n_threads);
        let mut chunk_maxes = vec![f32::NEG_INFINITY; n_threads];

        std::thread::scope(|s| {
            let mut rest = &mut *live_mel;
            let mut max_rest = chunk_maxes.as_mut_slice();
            let padded_ref = padded.as_slice();
            for tid in 0..n_threads {
                let f0 = tid * chunk;
                if f0 >= live_frames { break; }
                let cnt = chunk.min(live_frames - f0);
                let (dst, tail) = rest.split_at_mut(cnt * n_mels);
                rest = tail;
                let (m_slot, m_tail) = max_rest.split_at_mut(1);
                max_rest = m_tail;
                s.spawn(move || {
                    // Four frames at a time: every lane runs the same scalar operations in the
                    // same order, so the result is bit-identical frame by frame while LLVM
                    // vectorises the lane loops (SSE2 baseline, NEON on aarch64).
                    const LANES: usize = 4;
                    let mut xw = [[0.0f32; LANES]; WHISPER_N_FFT];
                    let mut tmp_re = [[[0.0f32; LANES]; 16]; 25];
                    let mut tmp_im = [[[0.0f32; LANES]; 16]; 25];
                    let mut power = [[0.0f32; LANES]; WHISPER_N_FREQ_BINS];
                    let mut local_max = f32::NEG_INFINITY;
                    for lf0 in (0..cnt).step_by(LANES) {
                        let nb = LANES.min(cnt - lf0);
                        for i in 0..WHISPER_N_FFT {
                            let w = self.window[i];
                            for l in 0..LANES {
                                let start = (f0 + lf0 + l.min(nb - 1)) * WHISPER_HOP_LENGTH;
                                xw[i][l] = padded_ref[start + i] * w;
                            }
                        }
                        // Exact 400-pt Cooley-Tukey FFT (N = 16 * 25):
                        // Step 1: 16 DFTs of length 25 (real input) + twiddle W_400^{k2 * n1}
                        for n1 in 0..16 {
                            for k2 in 0..25 {
                                let mut re = [0.0f32; LANES];
                                let mut im = [0.0f32; LANES];
                                let wr = &self.tw25_re[k2];
                                let wi = &self.tw25_im[k2];
                                for n2 in 0..25 {
                                    let v = xw[16 * n2 + n1];
                                    for l in 0..LANES {
                                        re[l] += v[l] * wr[n2];
                                        im[l] += v[l] * wi[n2];
                                    }
                                }
                                let tr = self.tw400_re[k2][n1];
                                let ti = self.tw400_im[k2][n1];
                                for l in 0..LANES {
                                    tmp_re[k2][n1][l] = re[l] * tr - im[l] * ti;
                                    tmp_im[k2][n1][l] = re[l] * ti + im[l] * tr;
                                }
                            }
                        }
                        // Step 2: Compute bins k = 25*k1 + k2 for k = 0..=200 (only need k1 in 0..=8!)
                        for b in 0..WHISPER_N_FREQ_BINS {
                            let k1 = b / 25;
                            let k2 = b - k1 * 25;
                            let tr = &tmp_re[k2];
                            let ti = &tmp_im[k2];
                            let wr = &self.tw16_re[k1];
                            let wi = &self.tw16_im[k1];
                            let mut re = [0.0f32; LANES];
                            let mut im = [0.0f32; LANES];
                            for n1 in 0..16 {
                                for l in 0..LANES {
                                    re[l] += tr[n1][l] * wr[n1] - ti[n1][l] * wi[n1];
                                    im[l] += tr[n1][l] * wi[n1] + ti[n1][l] * wr[n1];
                                }
                            }
                            for l in 0..LANES {
                                power[b][l] = re[l] * re[l] + im[l] * im[l];
                            }
                        }
                        for m in 0..n_mels {
                            let (sb, eb) = self.mel_ranges[m];
                            let fb_row = &self.mel_fb[m * WHISPER_N_FREQ_BINS..(m + 1) * WHISPER_N_FREQ_BINS];
                            let mut acc = [0.0f32; LANES];
                            for b in sb as usize..eb as usize {
                                let fb = fb_row[b];
                                for l in 0..LANES {
                                    acc[l] += fb * power[b][l];
                                }
                            }
                            for l in 0..nb {
                                let lv = acc[l].max(1e-10).log10();
                                if lv > local_max { local_max = lv; }
                                dst[(lf0 + l) * n_mels + m] = lv;
                            }
                        }
                    }
                    m_slot[0] = local_max;
                });
            }
        });

        let gmax = chunk_maxes.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let floor = gmax - 8.0;
        for v in live_mel {
            *v = (v.max(floor) + 4.0) * 0.25;
        }
        silence.fill((SILENCE_LOG_MEL.max(floor) + 4.0) * 0.25);
        mel
    }

    /// Compute exact Whisper 30-second log-mel spectrogram `[3000, n_mels]` (row-major).
    pub fn extract_30s(&self, pcm: &[f32]) -> Vec<f32> {
        self.extract_frames(pcm, WHISPER_CHUNK_FRAMES)
    }
}

fn hz_to_mel_slaney(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp }
}

fn mel_to_hz_slaney(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
}

fn build_whisper_slaney_mel_fb(n_mels: usize) -> Vec<f32> {
    let f_max = WHISPER_SAMPLE_RATE as f64 / 2.0;
    let m_min = hz_to_mel_slaney(0.0);
    let m_max = hz_to_mel_slaney(f_max);
    let mut mel_pts = Vec::with_capacity(n_mels + 2);
    for i in 0..n_mels + 2 {
        let m = m_min + (m_max - m_min) * (i as f64 / (n_mels + 1) as f64);
        mel_pts.push(mel_to_hz_slaney(m));
    }
    let mut fft_freqs = Vec::with_capacity(WHISPER_N_FREQ_BINS);
    for b in 0..WHISPER_N_FREQ_BINS {
        fft_freqs.push(b as f64 * (f_max / (WHISPER_N_FREQ_BINS - 1) as f64));
    }
    let mut fb = vec![0.0f32; n_mels * WHISPER_N_FREQ_BINS];
    for m in 0..n_mels {
        let (f_lo, f_mid, f_hi) = (mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]);
        let enorm = 2.0 / (f_hi - f_lo);
        for b in 0..WHISPER_N_FREQ_BINS {
            let f = fft_freqs[b];
            let up = (f - f_lo) / (f_mid - f_lo);
            let dn = (f_hi - f) / (f_hi - f_mid);
            fb[m * WHISPER_N_FREQ_BINS + b] = (up.min(dn).max(0.0) * enorm) as f32;
        }
    }
    fb
}

/// GPT-2 ByteLevel BPE decoder + prompt builder for Whisper.
pub struct WhisperTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: HashSet<u32>,
    byte_decoder: HashMap<char, u8>,
}

fn gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' { bs.push(b); }
    for b in 0xA1u8..=0xACu8 { bs.push(b); }
    for b in 0xAEu8..=0xFFu8 { bs.push(b); }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b);
        }
    }
    map
}

impl WhisperTokenizer {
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
        let mut piece_to_id = HashMap::with_capacity(max_id);
        let mut special_ids = HashSet::new();
        for (piece, id_v) in vocab_obj {
            if let Some(id) = id_v.as_u64() {
                if (id as usize) < id_to_piece.len() {
                    id_to_piece[id as usize] = piece.clone();
                }
                piece_to_id.insert(piece.clone(), id as u32);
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
                    piece_to_id.insert(content.to_string(), id as u32);
                    if a.get("special").and_then(|x| x.as_bool()).unwrap_or(false)
                        || (content.starts_with("<|") && content.ends_with("|>"))
                    {
                        special_ids.insert(id as u32);
                    }
                }
            }
        }
        Ok(Self { id_to_piece, piece_to_id, special_ids, byte_decoder: gpt2_byte_decoder() })
    }

    pub fn token_id(&self, piece: &str) -> Result<u32> {
        self.piece_to_id
            .get(piece)
            .copied()
            .with_context(|| format!("unknown Whisper token '{piece}'"))
    }

    /// Return Whisper's silence token ID (`<|nospeech|>` in v3/Turbo, `<|nocaptions|>` in v1/v2).
    pub fn no_speech_token_id(&self) -> Option<u32> {
        self.piece_to_id
            .get("<|nospeech|>")
            .or_else(|| self.piece_to_id.get("<|nocaptions|>"))
            .copied()
    }

    /// Build the 4-token Whisper prompt: `<|startoftranscript|>`, `<|lang|>`, `<|transcribe|>`, `<|notimestamps|>`.
    /// Defaults to `"en"` if `lang` is `None` or `"auto"`.
    pub fn build_prompt(&self, lang: Option<&str>, task: &str) -> Result<Vec<u32>> {
        let lang_code = match lang {
            Some(l) if !l.is_empty() && l != "auto" => l.split('-').next().unwrap_or(l).to_ascii_lowercase(),
            _ => "en".to_string(),
        };
        let lang_tok = format!("<|{lang_code}|>");
        let task_tok = if task == "translate" { "<|translate|>" } else { "<|transcribe|>" };
        Ok(vec![
            self.token_id("<|startoftranscript|>")?,
            self.token_id(&lang_tok)?,
            self.token_id(task_tok)?,
            self.token_id("<|notimestamps|>")?,
        ])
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
            for ch in piece.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

/// Default OpenAI Whisper silence & hallucination-loop thresholds.
pub const DEFAULT_NO_SPEECH_THRESHOLD: f32 = 0.6;
pub const DEFAULT_LOG_PROB_THRESHOLD: f32 = -1.0;
pub const DEFAULT_HIGH_NO_SPEECH_THRESHOLD: f32 = 0.85;
pub const DEFAULT_HIGH_NO_SPEECH_LOG_PROB_THRESHOLD: f32 = -0.5;
pub const DEFAULT_COMPRESSION_RATIO_THRESHOLD: f32 = 2.4;

/// Configurable thresholds for Whisper's built-in silence and hallucination-loop gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhisperFilterOptions {
    /// Enable built-in silence/loop suppression (default `true`; metrics are still recorded when `false`).
    pub enabled: bool,
    /// Silence probability threshold paired with `log_prob_threshold` (`0.0..=1.0`, default `0.6`; `1.0` disables silence gate).
    pub no_speech_threshold: f32,
    /// Mean token log-probability threshold paired with `no_speech_threshold` (`<= 0.0`, default `-1.0`).
    pub log_prob_threshold: f32,
    /// LZ77 text compression ratio cutoff for hallucination loops (`> 0.0`, default `2.4`).
    pub compression_ratio_threshold: f32,
}

impl Default for WhisperFilterOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            no_speech_threshold: DEFAULT_NO_SPEECH_THRESHOLD,
            log_prob_threshold: DEFAULT_LOG_PROB_THRESHOLD,
            compression_ratio_threshold: DEFAULT_COMPRESSION_RATIO_THRESHOLD,
        }
    }
}

impl WhisperFilterOptions {
    /// True when suppression is active (enabled and `LUNATIC_WHISPER_NO_FILTER` is not `"1"`).
    pub fn is_active(&self) -> bool {
        self.enabled && std::env::var("LUNATIC_WHISPER_NO_FILTER").ok().as_deref() != Some("1")
    }
}

/// Zero-dependency LZ77 compression ratio (`utf8_len / compressed_len`), calibrated to match
/// OpenAI Whisper's zlib `compression_ratio` threshold (`2.4`) on normal speech vs repeat loops.
pub fn compression_ratio(text: &str) -> f32 {
    let b = text.as_bytes();
    if b.is_empty() {
        return 0.0;
    }
    let mut out_bytes = 8usize; // framing overhead keeps short phrases below threshold
    let mut i = 0usize;
    while i < b.len() {
        let win_start = i.saturating_sub(1024);
        let mut best_len = 0usize;
        let max_len = (b.len() - i).min(258);
        if max_len >= 3 {
            let first = b[i];
            let mut j = win_start;
            while j < i {
                if b[j] == first {
                    let mut len = 1usize;
                    while len < max_len && b[j + len] == b[i + len] {
                        len += 1;
                    }
                    if len > best_len {
                        best_len = len;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
                j += 1;
            }
        }
        if best_len >= 3 {
            out_bytes += 2;
            i += best_len;
        } else {
            out_bytes += 1;
            i += 1;
        }
    }
    b.len() as f32 / out_bytes as f32
}

/// True when the trailing tokens form an unambiguous hallucination repeat cycle (`>= 24` tokens).
pub fn has_token_repeat_loop(out_ids: &[u32]) -> bool {
    let n = out_ids.len();
    if n < 24 {
        return false;
    }
    for p in 1..=16usize {
        let min_reps = match p {
            1 => 12,
            2..=3 => 6,
            4..=6 => 5,
            _ => 4,
        };
        let span = p * min_reps;
        if span > n {
            continue;
        }
        let tail = &out_ids[n - span..];
        let pat = &tail[span - p..];
        if tail.chunks_exact(p).all(|c| c == pat) {
            return true;
        }
    }
    false
}

/// Apply Whisper's built-in silence and hallucination-loop suppression to a decoded chunk.
/// Set `opts.enabled = false` or `LUNATIC_WHISPER_NO_FILTER=1` to bypass suppression while still recording metrics.
pub fn finalize_whisper_chunk(
    text: String,
    out_ids: &mut Vec<u32>,
    no_speech_prob: Option<f32>,
    sum_logprob: f64,
    lp_count: usize,
    loop_detected: bool,
    opts: &WhisperFilterOptions,
) -> (String, Option<f32>, Option<f32>, Option<f32>) {
    let avg_logprob = (lp_count > 0).then(|| (sum_logprob / lp_count as f64) as f32);
    let comp = (!text.is_empty()).then(|| compression_ratio(&text));
    if !opts.is_active() {
        return (text, no_speech_prob, avg_logprob, comp);
    }
    let ns_thr = opts.no_speech_threshold;
    let lp_thr = opts.log_prob_threshold;
    // Keep the secondary high-confidence silence cutoff no stricter than explicit caller thresholds.
    let high_ns = DEFAULT_HIGH_NO_SPEECH_THRESHOLD.max(ns_thr);
    let high_lp = DEFAULT_HIGH_NO_SPEECH_LOG_PROB_THRESHOLD.min(lp_thr + 0.5);
    let silence_hit = if ns_thr >= 1.0 {
        false
    } else {
        match (no_speech_prob, avg_logprob) {
            (Some(ns), Some(lp)) => (ns > ns_thr && lp < lp_thr) || (ns > high_ns && lp < high_lp),
            (Some(ns), None) => ns > high_ns,
            _ => false,
        }
    };
    let loop_hit = loop_detected
        || (opts.compression_ratio_threshold > 0.0
            && text.len() >= 24
            && comp.is_some_and(|c| c > opts.compression_ratio_threshold));
    if silence_hit || loop_hit {
        out_ids.clear();
        (String::new(), no_speech_prob, avg_logprob, comp)
    } else {
        (text, no_speech_prob, avg_logprob, comp)
    }
}

/// Aggregate multi-chunk (>30 s) Whisper chunk metrics into `total`.
pub struct WhisperChunkStats {
    n_kept: usize,
    kept_ns_sum: f64,
    kept_ns_n: usize,
    kept_lp_sum: f64,
    kept_lp_n: usize,
    max_ns: Option<f32>,
    all_lp_sum: f64,
    all_lp_n: usize,
}

impl WhisperChunkStats {
    pub fn new() -> Self {
        Self {
            n_kept: 0,
            kept_ns_sum: 0.0,
            kept_ns_n: 0,
            kept_lp_sum: 0.0,
            kept_lp_n: 0,
            max_ns: None,
            all_lp_sum: 0.0,
            all_lp_n: 0,
        }
    }

    pub fn push(&mut self, tm: &crate::cohere_asr::CohereTiming, kept: bool) {
        if let Some(ns) = tm.no_speech_prob {
            self.max_ns = Some(self.max_ns.map_or(ns, |m| m.max(ns)));
            if kept {
                self.kept_ns_sum += ns as f64;
                self.kept_ns_n += 1;
            }
        }
        if let Some(lp) = tm.avg_logprob {
            self.all_lp_sum += lp as f64;
            self.all_lp_n += 1;
            if kept {
                self.kept_lp_sum += lp as f64;
                self.kept_lp_n += 1;
            }
        }
        if kept {
            self.n_kept += 1;
        }
    }

    pub fn finish(&self, joined_text: &str, total: &mut crate::cohere_asr::CohereTiming) {
        total.no_speech_prob = if self.n_kept > 0 && self.kept_ns_n > 0 {
            Some((self.kept_ns_sum / self.kept_ns_n as f64) as f32)
        } else {
            self.max_ns
        };
        total.avg_logprob = if self.n_kept > 0 && self.kept_lp_n > 0 {
            Some((self.kept_lp_sum / self.kept_lp_n as f64) as f32)
        } else if self.all_lp_n > 0 {
            Some((self.all_lp_sum / self.all_lp_n as f64) as f32)
        } else {
            None
        };
        total.compression_ratio = (!joined_text.is_empty()).then(|| compression_ratio(joined_text));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whisper_mel_30s_shape_and_range() {
        let fe = WhisperMelFrontend::new(128);
        let pcm: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
        let mel = fe.extract_30s(&pcm);
        assert_eq!(mel.len(), WHISPER_CHUNK_FRAMES * 128);
        assert!(mel.iter().all(|v| v.is_finite() && *v >= -1.5 && *v <= 2.0));
    }

    #[test]
    fn whisper_mel_implicit_padding_matches_explicit_zeros() {
        let fe = WhisperMelFrontend::new(80);
        let frames = 129;
        let samples = frames * WHISPER_HOP_LENGTH;
        let mut pcm = vec![0.0; samples + 1];
        // Surround the last skippable frame boundary, the start of samples
        // reflected at the right edge, and the truncation boundary.
        for len in [0, 1, 120, 121, samples - 361, samples - 360, samples - 359,
                    samples - 201, samples - 200, samples - 121, samples - 120,
                    samples - 119, samples - 1, samples, samples + 1] {
            for (i, v) in pcm[..len].iter_mut().enumerate() {
                *v = (i as f32 * 0.05).sin() * 0.7 + 0.1;
            }
            let implicit = fe.extract_frames(&pcm[..len], frames);
            let explicit = fe.extract_frames(&pcm, frames);
            assert_eq!(implicit, explicit, "PCM length {len}");
            pcm[..len].fill(0.0);
        }
    }

    #[test]
    fn whisper_bytelevel_decode_utf8() {
        let tok = WhisperTokenizer {
            id_to_piece: vec!["ĠHello".into(), "ĠcafÃ©".into(), "<|endoftext|>".into()],
            piece_to_id: HashMap::new(),
            special_ids: [2u32].into_iter().collect(),
            byte_decoder: gpt2_byte_decoder(),
        };
        assert_eq!(tok.decode(&[0, 1, 2]), "Hello café");
    }

    #[test]
    fn whisper_no_speech_token_supports_v3_and_v2_names() {
        let mut v3 = HashMap::new();
        v3.insert("<|nospeech|>".to_string(), 50363u32);
        let tok_v3 = WhisperTokenizer {
            id_to_piece: Vec::new(),
            piece_to_id: v3,
            special_ids: HashSet::new(),
            byte_decoder: HashMap::new(),
        };
        assert_eq!(tok_v3.no_speech_token_id(), Some(50363));

        let mut v2 = HashMap::new();
        v2.insert("<|nocaptions|>".to_string(), 50362u32);
        let tok_v2 = WhisperTokenizer {
            id_to_piece: Vec::new(),
            piece_to_id: v2,
            special_ids: HashSet::new(),
            byte_decoder: HashMap::new(),
        };
        assert_eq!(tok_v2.no_speech_token_id(), Some(50362));
    }

    #[test]
    fn whisper_compression_ratio_separates_prose_from_loops() {
        let jfk = "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
        let r_jfk = compression_ratio(jfk);
        assert!(r_jfk > 0.9 && r_jfk < 2.0, "normal speech ratio out of range: {r_jfk}");

        let short = "yeah, okay";
        assert!(compression_ratio(short) < 1.5);

        let halluc = "Thank you. ".repeat(6);
        let r_loop = compression_ratio(halluc.trim());
        assert!(r_loop > DEFAULT_COMPRESSION_RATIO_THRESHOLD, "expected loop ratio > 2.4, got {r_loop}");
    }

    #[test]
    fn whisper_token_repeat_loop_catches_cycles_and_ignores_short_sequences() {
        assert!(!has_token_repeat_loop(&vec![42u32; 23]));
        assert!(has_token_repeat_loop(&vec![42u32; 24]));
        let mut cyc3 = vec![1, 2, 3, 4, 5, 6];
        for _ in 0..6 {
            cyc3.extend_from_slice(&[100, 200, 300]);
        }
        assert!(has_token_repeat_loop(&cyc3));
        let normal: Vec<u32> = (0..40).collect();
        assert!(!has_token_repeat_loop(&normal));
    }

    #[test]
    fn whisper_finalize_suppresses_silence_and_loops_but_keeps_speech() {
        let def = WhisperFilterOptions::default();

        // Normal speech kept.
        let mut ids = vec![10, 11, 12];
        let (txt, ns, lp, comp) = finalize_whisper_chunk(
            "yeah, okay".into(), &mut ids, Some(0.15), -0.8, 4, false, &def,
        );
        assert_eq!(txt, "yeah, okay");
        assert_eq!(ids.len(), 3);
        assert_eq!(ns, Some(0.15));
        assert!((lp.unwrap() - (-0.2)).abs() < 1e-5);
        assert!(comp.unwrap() < 1.5);

        // OpenAI standard silence rule: no_speech_prob > 0.6 && avg_logprob < -1.0.
        let mut ids = vec![10, 11];
        let (txt, ns, lp, _) = finalize_whisper_chunk(
            "Thank you.".into(), &mut ids, Some(0.72), -3.6, 3, false, &def,
        );
        assert!(txt.is_empty());
        assert!(ids.is_empty());
        assert_eq!(ns, Some(0.72));
        assert!(lp.unwrap() < -1.0);

        // High-confidence silence hallucination ("Thank you." with ns=0.92, avg_lp=-0.65).
        let mut ids = vec![10, 11];
        let (txt, _, _, _) = finalize_whisper_chunk(
            "Thank you.".into(), &mut ids, Some(0.92), -1.95, 3, false, &def,
        );
        assert!(txt.is_empty());
        assert!(ids.is_empty());

        // Raising no_speech_threshold = 0.95 or 1.0 relaxes both primary and high-confidence cutoffs.
        let relaxed = WhisperFilterOptions { no_speech_threshold: 0.95, ..def };
        let mut ids = vec![10, 11];
        let (txt, _, _, _) = finalize_whisper_chunk(
            "Thank you.".into(), &mut ids, Some(0.92), -1.95, 3, false, &relaxed,
        );
        assert_eq!(txt, "Thank you.");

        // Disabling via enabled = false keeps everything while still reporting metrics.
        let off = WhisperFilterOptions { enabled: false, ..def };
        let mut ids = vec![10, 11];
        let (txt, ns, lp, _) = finalize_whisper_chunk(
            "Thank you.".into(), &mut ids, Some(0.99), -6.0, 3, true, &off,
        );
        assert_eq!(txt, "Thank you.");
        assert_eq!(ns, Some(0.99));
        assert!((lp.unwrap() - (-2.0)).abs() < 1e-5);

        // Loop hallucination suppressed even with low no_speech_prob.
        let mut ids = vec![10; 24];
        let (txt, _, _, comp) = finalize_whisper_chunk(
            "Thank you. ".repeat(6).trim().to_string(), &mut ids, Some(0.1), -5.0, 25, true, &def,
        );
        assert!(txt.is_empty());
        assert!(ids.is_empty());
        assert!(comp.unwrap() > DEFAULT_COMPRESSION_RATIO_THRESHOLD);

        // Missing no_speech token (synthetic tiny checkpoints) never misfires on short output.
        let mut ids = vec![10, 11];
        let (txt, ns, _, _) = finalize_whisper_chunk(
            "w10 w11".into(), &mut ids, None, -12.0, 3, false, &def,
        );
        assert_eq!(txt, "w10 w11");
        assert_eq!(ns, None);
    }
}
