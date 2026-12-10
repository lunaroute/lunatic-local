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

pub fn sample(logits: &[f32], cfg: &SampleCfg, rng: &mut Rng) -> u32 {
    if cfg.temp <= 0.0 {
        return argmax(logits);
    }
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K);
    // linear top-k scan: (logit, id) pairs, worst at the root of a small heap
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((v, i as u32));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            }
        } else if v > top[k - 1].0 {
            top[k - 1] = (v, i as u32);
            // replace-and-sift: n is tiny, a full re-sort of 64 is fine
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        }
    }
    if top.is_empty() {
        return 0;
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let max = top[0].0;
    let mut probs: Vec<f32> = top.iter().map(|&(v, _)| ((v - max) / cfg.temp).exp()).collect();
    if cfg.min_p > 0.0 {
        let floor = probs[0] * cfg.min_p;
        let keep = probs.iter().take_while(|&&p| p >= floor).count().max(1);
        probs.truncate(keep);
    }
    let mut n = probs.len();
    let mut sum: f32 = probs.iter().sum();
    if cfg.top_p < 1.0 {
        // nucleus: keep the smallest prefix with cumulative p >= top_p
        let mut cum = 0.0f32;
        let mut keep = n;
        for (j, &p_) in probs.iter().enumerate() {
            cum += p_ / sum;
            if cum >= cfg.top_p {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n);
        probs.truncate(n);
        sum = probs.iter().sum();
    }
    let r = rng.next_f64() as f32 * sum;
    let mut acc = 0.0f32;
    for (j, &p_) in probs.iter().enumerate() {
        acc += p_;
        if r <= acc {
            return top[j].1;
        }
    }
    top[n - 1].1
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
}
