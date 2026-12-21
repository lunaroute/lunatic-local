//! Dedicated Qwen3-TTS sampling (no `MAX_K=64` cap when `top_k == 0`).
//!
//! Matches `mlx_audio.tts.models.qwen3_tts.qwen3_tts._sample_token`:
//! - Talker: suppress `[vocab_size - 1024, vocab_size)` except `codec_eos_token_id`;
//!   apply signed repetition penalty over unique codec-0 tokens in the last 64 frames;
//!   if `temp <= 0` return greedy argmax; else `/temp`, optional `top_k`, `top_p`, draw.
//! - Code Predictor: `temp`, optional `top_k`, `top_p`, draw (no suppression, no repetition penalty).

/// Deterministic xorshift64* PRNG (shared across CPU oracle and Metal sampler).
#[derive(Clone, Debug)]
pub struct TtsRng(u64);

impl TtsRng {
    pub fn new(seed: u64) -> Self {
        // Avoid the zero absorbing state.
        Self(seed.max(1))
    }

    pub fn state(&self) -> u64 {
        self.0
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TtsSampleParams {
    pub temperature: f32,
    /// `0` disables top-k (considers full vocabulary).
    pub top_k: usize,
    /// `>= 1.0` or `<= 0.0` disables nucleus filtering.
    pub top_p: f32,
    /// `1.0` disables repetition penalty (Talker only).
    pub repetition_penalty: f32,
    /// Number of recent accepted codec-0 frames examined for repetition penalty.
    pub repetition_window: usize,
}

impl TtsSampleParams {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repetition_window: 64,
        }
    }

    pub fn xvec_default() -> Self {
        Self {
            temperature: 0.6,
            top_k: 25,
            top_p: 0.9,
            repetition_penalty: 1.5,
            repetition_window: 64,
        }
    }
}

/// Apply Talker suppression mask + signed repetition penalty in-place.
pub fn apply_talker_masks(
    logits: &mut [f32],
    eos_token_id: u32,
    history_c0: &[u32],
    repetition_penalty: f32,
    repetition_window: usize,
) {
    let vocab = logits.len();
    let sup_start = vocab.saturating_sub(1024);
    for (i, v) in logits.iter_mut().enumerate().skip(sup_start) {
        if i as u32 != eos_token_id {
            *v = f32::NEG_INFINITY;
        }
    }
    if repetition_penalty != 1.0 && !history_c0.is_empty() && repetition_window > 0 {
        let start = history_c0.len().saturating_sub(repetition_window);
        let mut seen = Vec::with_capacity(history_c0.len() - start);
        for &tok in &history_c0[start..] {
            if (tok as usize) >= vocab || seen.contains(&tok) {
                continue;
            }
            seen.push(tok);
            let slot = &mut logits[tok as usize];
            if slot.is_finite() {
                if *slot < 0.0 {
                    *slot *= repetition_penalty;
                } else {
                    *slot /= repetition_penalty;
                }
            }
        }
    }
}

/// Sample one token ID from `logits` with full-vocabulary support when `top_k == 0`.
pub fn sample_logits(logits: &[f32], params: &TtsSampleParams, rng: &mut TtsRng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if params.temperature <= 0.0 || !params.temperature.is_finite() {
        let mut best_idx = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i as u32;
            }
        }
        return best_idx;
    }

    let inv_t = 1.0f64 / (params.temperature as f64);
    let mut cands: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.is_finite().then_some((v, i as u32)))
        .collect();
    if cands.is_empty() {
        return 0;
    }
    // Sort descending by logit, tie-break by lower token ID.
    cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    if params.top_k > 0 && params.top_k < cands.len() {
        cands.truncate(params.top_k);
    }

    let max_l = cands[0].0 as f64;
    let mut weights: Vec<f64> = cands
        .iter()
        .map(|&(v, _)| ((v as f64 - max_l) * inv_t).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    if !(total > 0.0 && total.is_finite()) {
        return cands[0].1;
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        let thresh = params.top_p as f64;
        for &w in &weights {
            cum += w / total;
            keep += 1;
            if cum >= thresh {
                break;
            }
        }
        weights.truncate(keep.max(1));
        cands.truncate(weights.len());
    }

    let kept_total: f64 = weights.iter().sum();
    let u = rng.next_f64() * kept_total;
    let mut acc = 0.0f64;
    for (i, &w) in weights.iter().enumerate() {
        acc += w;
        if u <= acc {
            return cands[i].1;
        }
    }
    cands.last().map_or(0, |x| x.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn talker_suppression_preserves_eos_and_signed_penalty() {
        let mut logits = vec![1.0f32; 3072];
        logits[2048] = 10.0; // suppressed
        logits[2150] = 5.0; // EOS preserved
        logits[10] = 6.0; // positive repeated
        logits[11] = -4.0; // negative repeated
        apply_talker_masks(&mut logits, 2150, &[10, 10, 11], 1.5, 64);
        assert!(logits[2048].is_infinite() && logits[2048].is_sign_negative());
        assert_eq!(logits[2150], 5.0);
        // Repeated IDs only penalized once even if duplicated in history!
        assert!((logits[10] - 4.0).abs() < 1e-6);
        assert!((logits[11] - -6.0).abs() < 1e-6);
        assert_eq!(sample_logits(&logits, &TtsSampleParams::greedy(), &mut TtsRng::new(1)), 2150);
    }

    #[test]
    fn top_k_zero_considers_full_vocab_beyond_64() {
        let mut logits = vec![-100.0f32; 512];
        for i in 0..80 {
            logits[i] = 0.0;
        }
        logits[400] = 20.0;
        let params = TtsSampleParams {
            temperature: 0.5,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            repetition_window: 64,
        };
        assert_eq!(sample_logits(&logits, &params, &mut TtsRng::new(42)), 400);
    }

    #[test]
    fn fixed_seed_sampling_is_deterministic() {
        let logits: Vec<f32> = (0..128).map(|i| (i as f32 * 0.1).sin()).collect();
        let p = TtsSampleParams {
            temperature: 0.8,
            top_k: 100,
            top_p: 0.9,
            repetition_penalty: 1.0,
            repetition_window: 64,
        };
        let a: Vec<u32> = {
            let mut r = TtsRng::new(999);
            (0..16).map(|_| sample_logits(&logits, &p, &mut r)).collect()
        };
        let b: Vec<u32> = {
            let mut r = TtsRng::new(999);
            (0..16).map(|_| sample_logits(&logits, &p, &mut r)).collect()
        };
        assert_eq!(a, b);
    }
}
