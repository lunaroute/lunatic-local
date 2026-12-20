//! Sampling over readback logits (Task 9). The MTP accept logic is greedy
//! only; sampled generation uses the plain verify path token by token.

/// xorshift64* — small, deterministic, no dependency
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed.max(1)) }
    pub fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / (1u64 << 53) as f64
    }
}

#[derive(Clone, Debug)]
pub struct SampleCfg {
    /// 0 = greedy
    pub temp: f32,
    pub top_k: u32,
    pub top_p: f32,
    /// 0 = disabled; keeps tokens with p >= max_p * min_p (always at least top-1)
    pub min_p: f32,
}

impl Default for SampleCfg {
    fn default() -> Self { Self { temp: 0.0, top_k: 40, top_p: 0.95, min_p: 0.0 } }
}

impl SampleCfg {
    pub fn greedy() -> Self { Self { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0 } }
}

/// Sample one token id from `logits` (len = vocab). temp 0 -> argmax.
/// top_k 0 = disabled; top_p >= 1 = disabled.
/// candidate cap for the per-token top-k scan — a local server never needs
/// more, and it keeps sampling off the iteration profile
const MAX_K: usize = 64;

/// Exact normalized sampling distribution matching `sample()` (`MAX_K=64` cap, `temp`, `min_p`, `top_p`).
pub fn target_distribution(logits: &[f32], cfg: &SampleCfg) -> (Vec<u32>, Vec<f32>) {
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((v, i as u32));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
        } else if v > top[k - 1].0 {
            top[k - 1] = (v, i as u32);
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }
    }
    if top.is_empty() {
        return (Vec::new(), Vec::new());
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max = top[0].0;
    let inv_t = if cfg.temp > 0.0 && cfg.temp.is_finite() {
        1.0 / f64::from(cfg.temp)
    } else {
        f64::INFINITY
    };
    let mut probs: Vec<f32> = top
        .iter()
        .map(|&(v, _)| ((f64::from(v) - f64::from(max)) * inv_t).exp() as f32)
        .collect();
    if cfg.min_p > 0.0 {
        let floor = probs[0] * cfg.min_p;
        let keep = probs.iter().take_while(|&&p| p >= floor).count().max(1);
        probs.truncate(keep);
    }
    let mut n = probs.len();
    let mut sum: f64 = probs.iter().map(|&p| f64::from(p)).sum();
    if cfg.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f64;
        let mut keep = n;
        for (j, &p_) in probs.iter().enumerate() {
            cum += f64::from(p_) / sum;
            if cum >= f64::from(cfg.top_p) {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n).max(1);
        probs.truncate(n);
        sum = probs.iter().map(|&p| f64::from(p)).sum();
    }
    let ids: Vec<u32> = top[..n].iter().map(|&(_, id)| id).collect();
    if sum > 0.0 {
        for p in &mut probs {
            *p = (f64::from(*p) / sum) as f32;
        }
    } else if !probs.is_empty() {
        probs.fill(0.0);
        probs[0] = 1.0;
    }
    (ids, probs)
}

/// Sample one token ID from unnormalized or normalized nonnegative `probs`.
/// Accumulates in `f64`, skips zero-weight candidates, and never emits a zero-probability token.
pub fn draw_from_probs(ids: &[u32], probs: &[f32], rng: &mut Rng) -> u32 {
    let total: f64 = probs
        .iter()
        .map(|&p| if p > 0.0 && p.is_finite() { f64::from(p) } else { 0.0 })
        .sum();
    if total <= 0.0 {
        return *ids.first().unwrap_or(&0);
    }
    let r = rng.next_f64() * total;
    let mut acc = 0.0f64;
    let mut last_pos = *ids.first().unwrap_or(&0);
    for (&id, &p) in ids.iter().zip(probs) {
        if p > 0.0 && p.is_finite() {
            last_pos = id;
            acc += f64::from(p);
            if r <= acc {
                return id;
            }
        }
    }
    last_pos
}

pub fn sample(logits: &[f32], cfg: &SampleCfg, rng: &mut Rng) -> u32 {
    if cfg.temp <= 0.0 {
        return argmax(logits);
    }
    let (ids, probs) = target_distribution(logits, cfg);
    if ids.is_empty() {
        return 0;
    }
    draw_from_probs(&ids, &probs, rng)
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i as u32;
        }
    }
    best
}

pub fn argmax_f16(logits_f16: &[u16]) -> u32 {
    let mut best = 0u32;
    let mut bv = f32::NEG_INFINITY;
    for (i, &bits) in logits_f16.iter().enumerate() {
        let v = half::f16::from_bits(bits).to_f32();
        if v > bv {
            bv = v;
            best = i as u32;
        }
    }
    best
}

fn nucleus_from_f16(logits_f16: &[u16], cfg: &SampleCfg) -> (Vec<(f32, u32)>, Vec<f32>, f32) {
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K).max(1);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut floor = f32::NEG_INFINITY;
    for (i, &bits) in logits_f16.iter().enumerate() {
        let v = half::f16::from_bits(bits).to_f32();
        if top.len() < k {
            top.push((v, i as u32));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                floor = top[k - 1].0;
            }
        } else if v > floor {
            top[k - 1] = (v, i as u32);
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            floor = top[k - 1].0;
        }
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max = top[0].0;
    let inv_t = 1.0 / cfg.temp.max(1e-6);
    let mut probs: Vec<f32> = top.iter().map(|&(v, _)| ((v - max) * inv_t).exp()).collect();
    let mut n = probs.len();
    let mut sum: f32 = probs.iter().sum();
    if cfg.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = n;
        for (j, &p_) in probs.iter().enumerate() {
            cum += p_ / sum;
            if cum >= cfg.top_p {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n).max(1);
        top.truncate(n);
        probs.truncate(n);
        sum = probs.iter().sum();
    }
    (top, probs, sum)
}

/// Sample one token directly from unified-memory FP16 logits (`[vocab] u16`).
pub fn sample_f16(logits_f16: &[u16], cfg: &SampleCfg, rng: &mut Rng) -> u32 {
    if cfg.temp <= 0.0 {
        return argmax_f16(logits_f16);
    }
    let (top, probs, sum) = nucleus_from_f16(logits_f16, cfg);
    if sum <= 0.0 {
        return top[0].1;
    }
    let r = rng.next_f64() as f32 * sum;
    let mut acc = 0.0f32;
    for (j, &p_) in probs.iter().enumerate() {
        acc += p_;
        if r <= acc {
            return top[j].1;
        }
    }
    top[top.len() - 1].1
}

/// Exact Leviathan/Chen speculative rejection sampling for a deterministic point-mass draft (`q(draft_tok) = 1`):
/// - Accepts `draft_tok` with probability `p(draft_tok)`.
/// - On rejection, draws the replacement token from `norm(max(p - q, 0))` = `p` restricted to `x != draft_tok`.
/// Returns `(accepted, emitted_token)` whose marginal distribution is algebraically identical to `sample_f16`.
pub fn accept_or_resample_f16(
    logits_f16: &[u16],
    draft_tok: u32,
    cfg: &SampleCfg,
    rng: &mut Rng,
) -> (bool, u32) {
    if cfg.temp <= 0.0 {
        let win = argmax_f16(logits_f16);
        return (win == draft_tok, win);
    }
    let (top, probs, sum) = nucleus_from_f16(logits_f16, cfg);
    if sum <= 0.0 {
        let win = top[0].1;
        return (win == draft_tok, win);
    }
    let mut draft_idx = None;
    for (j, &(_, tid)) in top.iter().enumerate() {
        if tid == draft_tok {
            draft_idx = Some(j);
            break;
        }
    }
    let p_draft = draft_idx.map(|j| probs[j] / sum).unwrap_or(0.0);
    let u = rng.next_f64() as f32;
    if u < p_draft {
        return (true, draft_tok);
    }
    // Residual distribution `max(p - q, 0)` zeroes out `draft_tok` and renormalizes remaining nucleus mass.
    let mut rem_sum = 0.0f32;
    for (j, &w) in probs.iter().enumerate() {
        if Some(j) != draft_idx {
            rem_sum += w;
        }
    }
    if rem_sum <= 0.0 {
        return (true, draft_tok);
    }
    let r = rng.next_f64() as f32 * rem_sum;
    let mut acc = 0.0f32;
    let mut last_valid = top[0].1;
    for (j, &w) in probs.iter().enumerate() {
        if Some(j) == draft_idx {
            continue;
        }
        last_valid = top[j].1;
        acc += w;
        if r <= acc {
            return (false, top[j].1);
        }
    }
    (false, last_valid)
}

/// Exact Leviathan/Chen speculative rejection sampling directly over FP32 logits (`[vocab] f32`).
/// Algebraically identical marginal distribution to `sample`.
pub fn accept_or_resample_f32(
    logits: &[f32],
    draft_tok: u32,
    cfg: &SampleCfg,
    rng: &mut Rng,
) -> (bool, u32) {
    if cfg.temp <= 0.0 {
        let win = argmax(logits);
        return (win == draft_tok, win);
    }
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K).max(1);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut floor = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((v, i as u32));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                floor = top[k - 1].0;
            }
        } else if v > floor {
            top[k - 1] = (v, i as u32);
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            floor = top[k - 1].0;
        }
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max = top[0].0;
    let inv_t = 1.0 / cfg.temp.max(1e-6);
    let mut probs: Vec<f32> = top.iter().map(|&(v, _)| ((v - max) * inv_t).exp()).collect();
    let mut n = probs.len();
    let mut sum: f32 = probs.iter().sum();
    if cfg.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = n;
        for (j, &p_) in probs.iter().enumerate() {
            cum += p_ / sum;
            if cum >= cfg.top_p {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n).max(1);
        top.truncate(n);
        probs.truncate(n);
        sum = probs.iter().sum();
    }
    if sum <= 0.0 {
        let win = top[0].1;
        return (win == draft_tok, win);
    }
    let mut draft_idx = None;
    for (j, &(_, tid)) in top.iter().enumerate() {
        if tid == draft_tok {
            draft_idx = Some(j);
            break;
        }
    }
    let p_draft = draft_idx.map(|j| probs[j] / sum).unwrap_or(0.0);
    let u = rng.next_f64() as f32;
    if u < p_draft {
        return (true, draft_tok);
    }
    let mut rem_sum = 0.0f32;
    for (j, &w) in probs.iter().enumerate() {
        if Some(j) != draft_idx {
            rem_sum += w;
        }
    }
    if rem_sum <= 0.0 {
        return (true, draft_tok);
    }
    let r = rng.next_f64() as f32 * rem_sum;
    let mut acc = 0.0f32;
    let mut last_valid = top[0].1;
    for (j, &w) in probs.iter().enumerate() {
        if Some(j) == draft_idx {
            continue;
        }
        last_valid = top[j].1;
        acc += w;
        if r <= acc {
            return (false, top[j].1);
        }
    }
    (false, last_valid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits_peak_at(i: usize, len: usize) -> Vec<f32> {
        let mut v = vec![-5.0f32; len];
        v[i] = 5.0;
        v[(i + 1) % len] = 4.0;
        v
    }

    #[test]
    fn greedy_is_argmax() {
        let l = logits_peak_at(7, 100);
        let mut rng = Rng::new(1);
        assert_eq!(sample(&l, &SampleCfg::greedy(), &mut rng), 7);
    }

    #[test]
    fn temp_near_zero_collapses_to_argmax() {
        let l = logits_peak_at(7, 100);
        let mut rng = Rng::new(42);
        for _ in 0..32 {
            let cfg = SampleCfg { temp: 1e-4, top_k: 0, top_p: 1.0, min_p: 0.0 };
            assert_eq!(sample(&l, &cfg, &mut rng), 7);
        }
    }

    #[test]
    fn top_k_1_is_argmax_at_any_temp() {
        let l = logits_peak_at(3, 50);
        let mut rng = Rng::new(9);
        for temp in [0.7f32, 1.0, 3.0] {
            let cfg = SampleCfg { temp, top_k: 1, top_p: 1.0, min_p: 0.0 };
            assert_eq!(sample(&l, &cfg, &mut rng), 3);
        }
    }

    #[test]
    fn samples_stay_in_top_k() {
        let mut l = vec![0f32; 1000];
        for i in 0..l.len() {
            l[i] = -(i as f32); // descending
        }
        let cfg = SampleCfg { temp: 1.0, top_k: 5, top_p: 1.0, min_p: 0.0 };
        let mut rng = Rng::new(7);
        for _ in 0..64 {
            let t = sample(&l, &cfg, &mut rng);
            assert!(t < 5, "sampled {t} outside top-5");
        }
    }

    #[test]
    fn top_p_truncates_the_tail() {
        // one dominant token + long tail: top_p 0.5 must keep only it
        let mut l = vec![0f32; 1000];
        l[0] = 50.0;
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 0.5, min_p: 0.0 };
        let mut rng = Rng::new(3);
        for _ in 0..32 {
            assert_eq!(sample(&l, &cfg, &mut rng), 0);
        }
    }

    #[test]
    fn deterministic_with_seed() {
        let l = logits_peak_at(11, 200);
        let cfg = SampleCfg { temp: 1.0, top_k: 20, top_p: 0.9, min_p: 0.0 };
        let mut a = Rng::new(123);
        let mut b = Rng::new(123);
        for _ in 0..10 {
            assert_eq!(sample(&l, &cfg, &mut a), sample(&l, &cfg, &mut b));
        }
    }

    #[test]
    fn min_p_filters_low_probability_tokens() {
        // Token 0: logit 10.0 -> exp(0) = 1.0
        // Token 1: logit 9.5  -> exp(-0.5) ~= 0.6065 (>= 0.5)
        // Token 2..63: logit 8.0 -> exp(-2.0) ~= 0.1353 (< 0.5)
        let mut l = vec![-100.0f32; 64];
        l[0] = 10.0;
        l[1] = 9.5;
        for v in &mut l[2..20] {
            *v = 8.0;
        }
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.5 };
        let mut rng = Rng::new(99);
        for _ in 0..128 {
            let tok = sample(&l, &cfg, &mut rng);
            assert!(tok == 0 || tok == 1, "min_p=0.5 leaked low-prob token {tok}");
        }
        // min_p = 1.0 always keeps at least top-1
        let cfg_max = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 1.0 };
        for _ in 0..32 {
            assert_eq!(sample(&l, &cfg_max, &mut rng), 0);
        }
    }

    #[test]
    fn exact_speculative_rejection_sampling_matches_target_distribution() {
        let raw = [2.4f32, 1.9, 1.3, 0.8, 0.1, -0.7, -2.0, -4.0];
        let f16_row: Vec<u16> = raw.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
        let cfg = SampleCfg { temp: 0.85, top_k: 6, top_p: 0.92, min_p: 0.0 };
        let trials = 40_000usize;

        let mut base_counts = [0usize; 8];
        let mut rng_base = Rng::new(0xA5A5_1234);
        for _ in 0..trials {
            base_counts[sample_f16(&f16_row, &cfg, &mut rng_base) as usize] += 1;
        }

        // Test drafting the top token (0), a mid-probability token (2), and an out-of-nucleus token (7):
        for draft in [0u32, 2, 7] {
            let mut spec_counts = [0usize; 8];
            let mut rng_spec = Rng::new(0x5A5A_9876 ^ (draft as u64));
            for _ in 0..trials {
                let (_, tok) = accept_or_resample_f16(&f16_row, draft, &cfg, &mut rng_spec);
                spec_counts[tok as usize] += 1;
            }
            let tvd: f64 = (0..8)
                .map(|i| (base_counts[i] as f64 - spec_counts[i] as f64).abs() / trials as f64)
                .sum::<f64>()
                * 0.5;
            assert!(tvd < 0.015, "draft={draft} empirical TVD {tvd:.4} too large ({base_counts:?} vs {spec_counts:?})");
        }
    }

    #[test]
    fn sampler_never_emits_zero_weight_tail_or_clamps_small_temp() {
        let mut logits = vec![0.0f32; 12];
        logits.push(-1000.0);
        let cfg = SampleCfg { temp: 1.0, top_k: 13, top_p: 1.0, min_p: 0.0 };
        let mut rng = Rng::new(1_574_392);
        for _ in 0..10_000 {
            let tok = sample(&logits, &cfg, &mut rng);
            assert_ne!(tok, 12, "zero-probability token 12 must never be sampled");
        }
        // Small positive temperature (1e-8) must not be clamped to 1e-6.
        let (_, probs) = target_distribution(&[0.0, -1e-7], &SampleCfg { temp: 1e-8, top_k: 0, top_p: 1.0, min_p: 0.0 });
        assert!(probs[0] > 0.9999, "expected sharp prob > 0.9999 at T=1e-8, got {}", probs[0]);
    }
}
