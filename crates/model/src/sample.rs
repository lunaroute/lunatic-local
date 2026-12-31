//! Sampling over readback logits (Task 9). The MTP accept logic is greedy
//! only; sampled generation uses the plain verify path token by token.

/// xorshift64* — small, deterministic, no dependency
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self { Self(seed.max(1)) }
    #[inline]
    pub fn state(&self) -> u64 { self.0 }
    #[inline]
    pub fn set_state(&mut self, state: u64) { self.0 = state.max(1); }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / (1u64 << 53) as f64
    }
    /// Exact 24-bit uniform draw in `[0, 1)`, bit-identical to GPU `xorshift64_next_f32`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0f32 / ((1u32 << 24) as f32))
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
    /// 0 = disabled; OpenAI-style presence penalty (`-2.0..=2.0`) subtracted from raw logits of
    /// distinct generated tokens before temperature / top-k / min-p / top-p / argmax.
    pub presence_penalty: f32,
}

impl Default for SampleCfg {
    fn default() -> Self {
        Self { temp: 0.0, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 }
    }
}

impl SampleCfg {
    pub fn greedy() -> Self {
        Self { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 }
    }

    #[inline]
    pub fn has_presence_penalty(&self) -> bool {
        self.presence_penalty != 0.0 && self.presence_penalty.is_finite()
    }

    /// True when decoding is plain unpenalized greedy argmax (`temp <= 0` and `presence_penalty == 0`).
    #[inline]
    pub fn is_greedy_plain(&self) -> bool {
        !(self.temp > 0.0 && self.temp.is_finite()) && !self.has_presence_penalty()
    }
}

/// Tracks distinct generated token IDs for OpenAI-style `presence_penalty`.
/// Zero allocations when `penalty == 0.0`.
#[derive(Clone, Debug, Default)]
pub struct PresencePenalty {
    penalty: f32,
    seen_ids: Vec<u32>,
    bits: Vec<u64>,
}

impl PresencePenalty {
    pub fn new(penalty: f32, vocab: usize) -> Self {
        if !(penalty != 0.0 && penalty.is_finite()) || vocab == 0 {
            return Self::default();
        }
        Self {
            penalty,
            seen_ids: Vec::new(),
            bits: vec![0u64; vocab.div_ceil(64)],
        }
    }

    pub fn from_sample(sample: Option<(&SampleCfg, u64)>, vocab: usize) -> Self {
        let p = sample.map_or(0.0, |(sc, _)| sc.presence_penalty);
        Self::new(p, vocab)
    }

    #[inline]
    pub fn penalty(&self) -> f32 {
        self.penalty
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.penalty != 0.0
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.penalty != 0.0 && !self.seen_ids.is_empty()
    }

    #[inline]
    pub fn seen_ids(&self) -> &[u32] {
        &self.seen_ids
    }

    #[inline]
    pub fn contains(&self, id: u32) -> bool {
        let idx = (id >> 6) as usize;
        idx < self.bits.len() && ((self.bits[idx] >> (id & 63)) & 1) != 0
    }

    #[inline]
    pub fn record(&mut self, id: u32) {
        if self.penalty == 0.0 {
            return;
        }
        let idx = (id >> 6) as usize;
        if idx >= self.bits.len() {
            return;
        }
        let mask = 1u64 << (id & 63);
        if (self.bits[idx] & mask) == 0 {
            self.bits[idx] |= mask;
            self.seen_ids.push(id);
        }
    }

    /// Subtract `penalty` from every seen token ID in `logits` in place (`O(|seen|)`).
    pub fn apply_f32(&self, logits: &mut [f32]) {
        if !self.is_active() {
            return;
        }
        let pen = self.penalty;
        for &id in &self.seen_ids {
            if let Some(v) = logits.get_mut(id as usize) {
                *v -= pen;
            }
        }
    }
}

/// Sample one token id from `logits` (len = vocab). temp 0 -> argmax.
/// top_k 0 = disabled; top_p >= 1 = disabled.
/// candidate cap for the per-token top-k scan — a local server never needs
/// more, and it keeps sampling off the iteration profile
const MAX_K: usize = 64;

/// Shared softmax + `min_p` + `top_p` + normalization over a descending-sorted top-k candidate list.
fn finalize_top_k(top: &[(f32, u32)], cfg: &SampleCfg) -> (Vec<u32>, Vec<f32>) {
    if top.is_empty() {
        return (Vec::new(), Vec::new());
    }
    if !(cfg.temp > 0.0 && cfg.temp.is_finite()) {
        return (vec![top[0].1], vec![1.0]);
    }
    let max = top[0].0;
    let inv_t = 1.0 / f64::from(cfg.temp);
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

/// Exact normalized sampling distribution from pre-sorted top-K `(logit, token_id)` pairs
/// (descending by finite logit, ascending by token_id on ties). Bit-for-bit identical to
/// `target_distribution` when `sorted_top` holds at least `min(top_k, MAX_K)` top entries.
pub fn target_distribution_from_sorted_top(
    sorted_top: &[(f32, u32)],
    cfg: &SampleCfg,
) -> (Vec<u32>, Vec<f32>) {
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K);
    let valid_end = sorted_top
        .iter()
        .take(k)
        .take_while(|&&(v, id)| v.is_finite() && id != u32::MAX)
        .count();
    finalize_top_k(&sorted_top[..valid_end], cfg)
}

/// Deterministic IEEE-754 `f32` natural log for normal `x > 0.0` (`<= 2 ULP` accuracy across normal `f32`),
/// written solely with bit-ops, `mul_add` (`fma`), and IEEE-754 division so CPU and Metal GPU
/// (`spec_gpu.metal`, compiled with `MTLMathModeSafe`) execute the exact same operations.
#[inline]
pub fn ln_pos_f32(x: f32) -> f32 {
    const SQRT2: f32 = 1.41421356_f32;
    const LN2_HI: f32 = 0.693145751953125_f32; // 0x3f317200
    const LN2_LO: f32 = 1.428606765330187e-6_f32; // 0x35bfbe8e
    let bits = x.to_bits();
    let mut e = ((bits >> 23) as i32) - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m >= SQRT2 {
        m *= 0.5_f32;
        e += 1;
    }
    let r = (m - 1.0_f32) / (m + 1.0_f32);
    let r2 = r * r;
    let mut poly = r2.mul_add(0.14285715_f32, 0.2_f32);
    poly = r2.mul_add(poly, 0.33333334_f32);
    poly = r2.mul_add(poly, 1.0_f32);
    let ln_m = (2.0_f32 * r) * poly;
    let ef = e as f32;
    ef.mul_add(LN2_HI, ef.mul_add(LN2_LO, ln_m))
}

/// Deterministic IEEE-754 `f32` `exp(x)` for `x <= 0.0` (`<= 2 ULP` accuracy across `[-87.3, 0]`),
/// matching `spec_gpu.metal` bit-for-bit across CPU and Metal GPU.
#[inline]
pub fn exp_neg_f32(x: f32) -> f32 {
    const INV_LN2: f32 = 1.4426950408889634_f32;
    const LN2_HI: f32 = 0.693145751953125_f32;
    const LN2_LO: f32 = 1.428606765330187e-6_f32;
    if !x.is_finite() {
        return if x.is_nan() || x < 0.0_f32 { 0.0_f32 } else { 1.0_f32 };
    }
    if x >= 0.0_f32 {
        return 1.0_f32;
    }
    if x <= -87.33654_f32 {
        return 0.0_f32;
    }
    let kf = x.mul_add(INV_LN2, -0.5_f32).trunc();
    let k = kf as i32;
    let r = kf.mul_add(-LN2_HI, x);
    let r = kf.mul_add(-LN2_LO, r);
    let mut p = r.mul_add(1.3888889e-3_f32, 8.333334e-3_f32);
    p = r.mul_add(p, 4.1666668e-2_f32);
    p = r.mul_add(p, 1.6666667e-1_f32);
    p = r.mul_add(p, 0.5_f32);
    p = r.mul_add(p, 1.0_f32);
    p = r.mul_add(p, 1.0_f32);
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    scale * p
}

/// Deterministic per-(key, token) Exp(1) draw in `f32` using SplitMix64 mixing (bit-identical
/// between CPU `sample.rs` and Metal GPU `spec_gpu.metal`). Uses `-ln(1 - u)` with a small-`u`
/// Taylor branch so small exponential draws (the winning Gumbel-Max scores) retain full precision.
#[inline]
pub fn gumbel_exp_f32(key: u64, token: u32) -> f32 {
    let mut z = key ^ u64::from(token).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let bits = (z >> 32) as u32;
    let u = ((bits as f32) + 0.5_f32) * (1.0_f32 / 4294967296.0_f32);
    if u < 9.765625e-4_f32 {
        let u2 = u * u;
        u2.mul_add(u * 0.33333334_f32, u2.mul_add(0.5_f32, u))
    } else {
        let v = (1.0_f32 - u).max(2.9802322e-8_f32);
        -ln_pos_f32(v)
    }
}

/// Deterministic per-(key, token) Exp(1) draw using SplitMix64 mixing (`f64` wrapper over
/// [`gumbel_exp_f32`] so CPU coupled draft selectors and GPU verifiers share identical draws).
#[inline]
pub fn gumbel_exp(key: u64, token: u32) -> f64 {
    f64::from(gumbel_exp_f32(key, token))
}

#[inline]
pub fn is_sampled_temp_f32(temp: f32) -> bool {
    if !(temp >= f32::MIN_POSITIVE && temp.is_finite()) {
        return false;
    }
    let inv_t = 1.0_f32 / temp;
    inv_t.is_finite() && inv_t >= f32::MIN_POSITIVE
}

/// Exact Gumbel-Max sample from pre-sorted top-K `(logit, token_id)` pairs using `key`, computed
/// in deterministic IEEE-754 `f32` bit-for-bit identical to Metal GPU `spec_gpu.metal`.
pub fn sample_gumbel_with_key(sorted_top: &[(f32, u32)], cfg: &SampleCfg, key: u64) -> u32 {
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K);
    let mut n = sorted_top
        .iter()
        .take(k)
        .take_while(|&&(v, id)| v.is_finite() && id != u32::MAX)
        .count();
    if n == 0 {
        return 0;
    }
    if !is_sampled_temp_f32(cfg.temp) {
        return sorted_top[0].1;
    }
    let max_v = sorted_top[0].0;
    let inv_t = 1.0_f32 / cfg.temp;
    let mut w = [0.0_f32; MAX_K];
    for i in 0..n {
        w[i] = exp_neg_f32((sorted_top[i].0 - max_v) * inv_t);
    }
    if cfg.min_p > 0.0 {
        let floor_w = w[0] * cfg.min_p;
        let mut keep = 1usize;
        while keep < n && w[keep] >= floor_w {
            keep += 1;
        }
        n = keep;
    }
    let mut sum = 0.0_f32;
    for i in 0..n {
        sum += w[i];
    }
    if cfg.top_p < 1.0 && sum > 0.0 {
        let thresh = cfg.top_p * sum;
        let mut cum = 0.0_f32;
        let mut keep = n;
        for j in 0..n {
            cum += w[j];
            if cum >= thresh {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n).max(1);
    }
    let mut best_score = f32::NEG_INFINITY;
    let mut best_id = sorted_top[0].1;
    for i in 0..n {
        let wi = w[i];
        if !(wi > 0.0_f32) {
            continue;
        }
        let id = sorted_top[i].1;
        let sc = wi / gumbel_exp_f32(key, id);
        if sc > best_score || (sc == best_score && id < best_id) {
            best_score = sc;
            best_id = id;
        }
    }
    best_id
}

/// Exact Gumbel-Max sample from pre-sorted top-K `(logit, token_id)` pairs, advancing `rng` once.
pub fn sample_gumbel_from_top_k(sorted_top: &[(f32, u32)], cfg: &SampleCfg, rng: &mut Rng) -> u32 {
    if !is_sampled_temp_f32(cfg.temp) {
        return sample_gumbel_with_key(sorted_top, cfg, 0);
    }
    let key = rng.next_u64();
    sample_gumbel_with_key(sorted_top, cfg, key)
}

/// Exact Gumbel-Max sample from full vocabulary `logits`, advancing `rng` once.
/// Bit-for-bit identical to `sample_gumbel_from_top_k` on the exact same distribution.
pub fn sample_gumbel(logits: &[f32], cfg: &SampleCfg, rng: &mut Rng) -> u32 {
    if !is_sampled_temp_f32(cfg.temp) {
        return argmax(logits);
    }
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut rest = 0;
    while top.len() < k && rest < logits.len() {
        if logits[rest].is_finite() {
            top.push((logits[rest], rest as u32));
        }
        rest += 1;
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (b, block) in logits[rest..].chunks(64).enumerate() {
        let floor = top[k - 1].0;
        if !block.iter().fold(false, |any, &v| any | (v > floor)) {
            continue;
        }
        for (j, &v) in block.iter().enumerate() {
            if v > top[k - 1].0 && v.is_finite() {
                top[k - 1] = (v, (rest + b * 64 + j) as u32);
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
        }
    }
    let key = rng.next_u64();
    sample_gumbel_with_key(&top, cfg, key)
}

/// Sample one token from pre-sorted top-K `(logit, token_id)` pairs (e.g. extracted on GPU).
/// Bit-for-bit and RNG-for-RNG identical to `sample()`.
pub fn sample_from_top_k(sorted_top: &[(f32, u32)], cfg: &SampleCfg, rng: &mut Rng) -> u32 {
    if cfg.temp <= 0.0 {
        return sorted_top
            .first()
            .filter(|&&(v, id)| v.is_finite() && id != u32::MAX)
            .map_or(0, |&(_, id)| id);
    }
    let (ids, probs) = target_distribution_from_sorted_top(sorted_top, cfg);
    if ids.is_empty() {
        return 0;
    }
    draw_from_probs(&ids, &probs, rng)
}

/// Exact normalized sampling distribution matching `sample()` (`MAX_K=64` cap, `temp`, `min_p`, `top_p`).
pub fn target_distribution(logits: &[f32], cfg: &SampleCfg) -> (Vec<u32>, Vec<f32>) {
    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut rest = 0;
    while top.len() < k && rest < logits.len() {
        if logits[rest].is_finite() {
            top.push((logits[rest], rest as u32));
        }
        rest += 1;
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    // Few values make the top k, so look for them in blocks, which the compiler turns into vector compares.
    for (b, block) in logits[rest..].chunks(64).enumerate() {
        let floor = top[k - 1].0;
        if !block.iter().fold(false, |any, &v| any | (v > floor)) {
            continue;
        }
        for (j, &v) in block.iter().enumerate() {
            if v > top[k - 1].0 && v.is_finite() {
                top[k - 1] = (v, (rest + b * 64 + j) as u32);
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
        }
    }
    finalize_top_k(&top, cfg)
}

/// Sort and deduplicate a mutable slice of GPU `survived_tiles` in place once per verify step,
/// returning the unique tile count. Passing `&buf[..n]` to `target_distribution_sparse_tiles`
/// or `sample_logits_sparse_tiles` across all `M` rows skips per-row allocation and sorting.
pub fn sort_survived_tiles(tiles: &mut [u32]) -> usize {
    if tiles.len() <= 1 {
        return tiles.len();
    }
    // Fast O(N + W) stack-bitset sort+dedup for dense/medium surviving lists (`tile < 16384`, covering V <= 524,288).
    const BITSET_WORDS: usize = 256; // 16,384 bits = 2 KiB on stack
    const BITSET_MAX: u32 = (BITSET_WORDS * 64) as u32;
    if tiles.len() > 256 && tiles.iter().all(|&t| t < BITSET_MAX) {
        let mut bits = [0u64; BITSET_WORDS];
        let mut max_w = 0usize;
        for &t in tiles.iter() {
            let w = (t >> 6) as usize;
            bits[w] |= 1u64 << (t & 63);
            if w > max_w {
                max_w = w;
            }
        }
        let mut write = 0usize;
        for (w, &word_init) in bits[..=max_w].iter().enumerate() {
            let mut word = word_init;
            let base = (w as u32) << 6;
            while word != 0 {
                let b = word.trailing_zeros();
                tiles[write] = base + b;
                write += 1;
                word &= word - 1;
            }
        }
        return write;
    }
    tiles.sort_unstable();
    let mut write = 1usize;
    for read in 1..tiles.len() {
        if tiles[read] != tiles[write - 1] {
            tiles[write] = tiles[read];
            write += 1;
        }
    }
    write
}

#[inline]
fn is_strictly_ascending(tiles: &[u32]) -> bool {
    tiles.windows(2).all(|w| w[0] < w[1])
}

#[inline]
fn scan_span_top_k(
    slice: &[f32],
    start: usize,
    k: usize,
    top: &mut Vec<(f32, u32)>,
    is_sorted: &mut bool,
) {
    let mut off = 0usize;
    if !*is_sorted {
        while top.len() < k && off < slice.len() {
            let v = slice[off];
            if v.is_finite() {
                top.push((v, (start + off) as u32));
            }
            off += 1;
        }
        if top.len() < k {
            return;
        }
        top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        *is_sorted = true;
    }
    let rem = &slice[off..];
    let base = start + off;
    // Scan contiguous runs in 64-float SIMD blocks (matching `target_distribution` throughput on dense runs)
    // and fast 32-float SIMD checks on single surviving tiles.
    let mut pos = 0usize;
    while pos + 64 <= rem.len() {
        let block = &rem[pos..pos + 64];
        let floor = top[k - 1].0;
        if block.iter().fold(false, |any, &v| any | (v > floor)) {
            for (j, &v) in block.iter().enumerate() {
                if v > top[k - 1].0 && v.is_finite() {
                    top[k - 1] = (v, (base + pos + j) as u32);
                    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                }
            }
        }
        pos += 64;
    }
    if pos < rem.len() {
        let tail = &rem[pos..];
        let floor = top[k - 1].0;
        let any_above = if let Ok(arr) = <&[f32; 32]>::try_from(tail) {
            arr.iter().fold(false, |any, &v| any | (v > floor))
        } else {
            tail.iter().fold(false, |any, &v| any | (v > floor))
        };
        if any_above {
            for (j, &v) in tail.iter().enumerate() {
                if v > top[k - 1].0 && v.is_finite() {
                    top[k - 1] = (v, (base + pos + j) as u32);
                    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                }
            }
        }
    }
}

/// Exact normalized sampling distribution scanning ONLY the surviving `tiles` of a ranked LM head row.
///
/// Sorts and deduplicates `tiles` in ascending order (zero-copy fast path if already strictly ascending,
/// e.g. after calling `sort_survived_tiles` once per step) and coalesces adjacent surviving tiles into
/// contiguous spans so tie-breaking and FP32/FP64 accumulation are **bit-for-bit identical** to
/// `target_distribution` over a dense row where non-surviving tiles are `-inf`, while never reading
/// non-surviving (potentially stale) slices of `logits`.
pub fn target_distribution_sparse_tiles(
    logits: &[f32],
    tiles: &[u32],
    tile_cols: usize,
    vocab: usize,
    cfg: &SampleCfg,
) -> (Vec<u32>, Vec<f32>) {
    let limit = vocab.min(logits.len());
    if limit == 0 || tile_cols == 0 || tiles.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let owned: Vec<u32>;
    let ordered: &[u32] = if is_strictly_ascending(tiles) {
        tiles
    } else {
        let mut v = tiles.to_vec();
        let n = sort_survived_tiles(&mut v);
        v.truncate(n);
        owned = v;
        &owned
    };

    let k = if cfg.top_k == 0 { MAX_K } else { cfg.top_k as usize }.min(MAX_K);
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut is_sorted = false;

    let mut idx = 0usize;
    while idx < ordered.len() {
        let t0 = ordered[idx];
        let start = (t0 as usize).saturating_mul(tile_cols);
        if start >= limit {
            break;
        }
        // Coalesce consecutive surviving tiles `[t0, t0+1, ..., t_end]` into one contiguous SIMD span.
        let mut t_end = t0;
        idx += 1;
        while idx < ordered.len() && ordered[idx] == t_end + 1 {
            t_end = ordered[idx];
            idx += 1;
        }
        let end = ((t_end as usize).saturating_add(1)).saturating_mul(tile_cols).min(limit);
        scan_span_top_k(&logits[start..end], start, k, &mut top, &mut is_sorted);
    }
    if !is_sorted {
        top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    }
    finalize_top_k(&top, cfg)
}

/// Sample one token ID scanning ONLY the surviving `tiles` of a ranked LM head row.
/// Bit-for-bit identical (output token and RNG state) to `sample()` over a dense row with `-inf` elsewhere.
pub fn sample_logits_sparse_tiles(
    logits: &[f32],
    tiles: &[u32],
    tile_cols: usize,
    vocab: usize,
    cfg: &SampleCfg,
    rng: &mut Rng,
) -> u32 {
    if cfg.temp <= 0.0 {
        let limit = vocab.min(logits.len());
        if limit == 0 || tile_cols == 0 || tiles.is_empty() {
            return 0;
        }
        let owned: Vec<u32>;
        let ordered: &[u32] = if is_strictly_ascending(tiles) {
            tiles
        } else {
            let mut v = tiles.to_vec();
            let n = sort_survived_tiles(&mut v);
            v.truncate(n);
            owned = v;
            &owned
        };
        let mut best = 0u32;
        let mut bv = f32::NEG_INFINITY;
        for &tile in ordered {
            let start = (tile as usize).saturating_mul(tile_cols);
            if start >= limit {
                break;
            }
            let end = start.saturating_add(tile_cols).min(limit);
            for (j, &v) in logits[start..end].iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = (start + j) as u32;
                }
            }
        }
        return best;
    }
    let (ids, probs) = target_distribution_sparse_tiles(logits, tiles, tile_cols, vocab, cfg);
    if ids.is_empty() {
        return 0;
    }
    draw_from_probs(&ids, &probs, rng)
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

/// Exact normalized sampling distribution with `presence_penalty` applied to distinct generated
/// tokens in `seen` (`logit[id] -= penalty`), without copying `logits`.
pub fn target_distribution_penalized(
    logits: &[f32],
    cfg: &SampleCfg,
    seen: &PresencePenalty,
) -> (Vec<u32>, Vec<f32>) {
    if !seen.is_active() {
        return target_distribution(logits, cfg);
    }
    let k = if !(cfg.temp > 0.0 && cfg.temp.is_finite()) {
        1
    } else if cfg.top_k == 0 {
        MAX_K
    } else {
        (cfg.top_k as usize).min(MAX_K)
    };
    let pen = seen.penalty();
    let cmp_cand = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);

    if pen > 0.0 {
        // Every penalized value is <= raw logit, so raw blocks <= floor can be skipped via SIMD.
        let mut rest = 0usize;
        while top.len() < k && rest < logits.len() {
            let raw = logits[rest];
            let id = rest as u32;
            let v = if seen.contains(id) { raw - pen } else { raw };
            if v.is_finite() {
                top.push((v, id));
            }
            rest += 1;
        }
        top.sort_unstable_by(cmp_cand);
        if top.len() == k {
            for (b, block) in logits[rest..].chunks(64).enumerate() {
                let floor = top[k - 1].0;
                if !block.iter().fold(false, |any, &v| any | (v > floor)) {
                    continue;
                }
                for (j, &raw) in block.iter().enumerate() {
                    if raw > top[k - 1].0 {
                        let id = (rest + b * 64 + j) as u32;
                        let v = if seen.contains(id) { raw - pen } else { raw };
                        if v > top[k - 1].0 && v.is_finite() {
                            top[k - 1] = (v, id);
                            top.sort_unstable_by(cmp_cand);
                        }
                    }
                }
            }
        }
    } else {
        // Negative presence penalty boosts seen tokens; score seen IDs first, then scan unseen IDs.
        for &id in &seen.seen_ids {
            if let Some(&raw) = logits.get(id as usize) {
                let v = raw - pen;
                if !v.is_finite() {
                    continue;
                }
                if top.len() < k {
                    top.push((v, id));
                    if top.len() == k {
                        top.sort_unstable_by(cmp_cand);
                    }
                } else if cmp_cand(&(v, id), &top[k - 1]).is_lt() {
                    top[k - 1] = (v, id);
                    top.sort_unstable_by(cmp_cand);
                }
            }
        }
        top.sort_unstable_by(cmp_cand);
        let mut rest = 0usize;
        while top.len() < k && rest < logits.len() {
            let id = rest as u32;
            if !seen.contains(id) {
                let v = logits[rest];
                if v.is_finite() {
                    top.push((v, id));
                }
            }
            rest += 1;
        }
        top.sort_unstable_by(cmp_cand);
        if top.len() == k {
            for (b, block) in logits[rest..].chunks(64).enumerate() {
                let floor = top[k - 1].0;
                if !block.iter().fold(false, |any, &v| any | (v >= floor)) {
                    continue;
                }
                for (j, &v) in block.iter().enumerate() {
                    if v >= top[k - 1].0 && v.is_finite() {
                        let id = (rest + b * 64 + j) as u32;
                        if !seen.contains(id) && cmp_cand(&(v, id), &top[k - 1]).is_lt() {
                            top[k - 1] = (v, id);
                            top.sort_unstable_by(cmp_cand);
                        }
                    }
                }
            }
        }
    }
    finalize_top_k(&top, cfg)
}

/// Sample one token from `logits`, applying `presence_penalty` for tokens in `seen`.
/// Handles both `temp > 0` (stochastic) and `temp <= 0` (greedy argmax over penalized logits).
pub fn sample_penalized(
    logits: &[f32],
    cfg: &SampleCfg,
    rng: &mut Rng,
    seen: &PresencePenalty,
) -> u32 {
    if !seen.is_active() {
        return sample(logits, cfg, rng);
    }
    let (ids, probs) = target_distribution_penalized(logits, cfg, seen);
    if ids.is_empty() {
        return 0;
    }
    if !(cfg.temp > 0.0 && cfg.temp.is_finite()) {
        return ids[0];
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

/// Sample one token from FP16 `logits_f16` with `presence_penalty` applied to tokens in `seen`.
pub fn sample_f16_penalized(
    logits_f16: &[u16],
    cfg: &SampleCfg,
    rng: &mut Rng,
    seen: &PresencePenalty,
) -> u32 {
    if !seen.is_active() {
        return sample_f16(logits_f16, cfg, rng);
    }
    let f32s: Vec<f32> = logits_f16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
    sample_penalized(&f32s, cfg, rng, seen)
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

/// Verify a fixed draft against one ordinary FP32 target draw.
/// The draft matches with probability p(draft). On a miss the draw already
/// follows the target conditioned on excluding the draft.
pub fn accept_or_resample_f32(
    logits: &[f32],
    draft_tok: u32,
    cfg: &SampleCfg,
    rng: &mut Rng,
) -> (bool, u32) {
    let token = sample(logits, cfg, rng);
    (token == draft_tok, token)
}

/// Follow the target through a verified draft tree. `tokens[0]` is the last committed token; `parents[c]` is the node
/// that draft `c` continues, or with `None` every draft continues the one before it. `target(node)` gives the target's
/// next token after `node`: its argmax, or one draw from its sampling distribution.
///
/// Returns the accepted nodes in order, and the target's token at the first node without a matching child.
///
/// Every emitted token is the target's own, asked for exactly once per position and before looking at the drafts, so the
/// output follows the target whatever was drafted. Asking again after a miss, or preferring a drafted token, would not.
pub fn walk_drafts(
    tokens: &[u32],
    parents: Option<&[u8]>,
    mut target: impl FnMut(usize) -> anyhow::Result<u32>,
) -> anyhow::Result<(Vec<usize>, u32)> {
    let (mut path, mut node) = (Vec::new(), 0);
    loop {
        let token = target(node)?;
        let child = (node + 1..tokens.len())
            .find(|&c| tokens[c] == token && parents.map_or(c - 1, |p| usize::from(p[c])) == node);
        match child {
            Some(c) => {
                path.push(c);
                node = c;
            }
            None => return Ok((path, token)),
        }
    }
}

/// Per-node normalized proposal distribution `q(· | node)` for exact multi-child tree rejection sampling.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NodeProposal {
    pub ids: Vec<u32>,
    pub probs: Vec<f32>,
}

/// Sample one token ID from unnormalized or normalized nonnegative `f64` probabilities.
fn draw_from_probs_f64(ids: &[u32], probs: &[f64], rng: &mut Rng) -> u32 {
    let total: f64 = probs
        .iter()
        .map(|&p| if p > 0.0 && p.is_finite() { p } else { 0.0 })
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
            acc += p;
            if r <= acc {
                return id;
            }
        }
    }
    last_pos
}

/// Follow the target through a verified draft tree using exact multi-child recursive residual rejection sampling.
///
/// At each visited node `u`:
/// - `target_dist(u)` is called once for the normalized target distribution `p_1 = target_distribution(logits[u], cfg)`.
/// - Children `c_1, ..., c_m` of `u` are verified in order:
///   - Deterministic candidates (`is_deterministic[c] == true` or empty `proposals[u]`, e.g. `ShadowBurst`):
///     accept with `p_j(c)`; on reject, set `p_{j+1} = norm(p_j restricted to x != c)` and remove `c` from `q_j`.
///   - Stochastic without-replacement children (`is_deterministic[c] == false`):
///     accept with `min(1, p_j(c) / q_j(c))`; on reject, set `p_{j+1} = norm(max(p_j - q_j, 0))` and
///     `q_{j+1} = norm(q_j restricted to x != c)`.
/// - If all children reject (or `u` has no children), draw the replacement/bonus token from `p_{m+1}`.
pub fn walk_drafts_reject(
    tokens: &[u32],
    parents: Option<&[u8]>,
    proposals: &[NodeProposal],
    is_deterministic: &[bool],
    rng: &mut Rng,
    target_dist: impl FnMut(usize) -> anyhow::Result<(Vec<u32>, Vec<f32>)>,
) -> anyhow::Result<(Vec<usize>, u32)> {
    walk_drafts_reject_inner(tokens, parents, proposals, is_deterministic, rng, None, false, target_dist)
}

#[allow(clippy::too_many_arguments)]
fn walk_drafts_reject_inner(
    tokens: &[u32],
    parents: Option<&[u8]>,
    proposals: &[NodeProposal],
    is_deterministic: &[bool],
    rng: &mut Rng,
    relax: Option<RelaxThinkCfg>,
    mut in_think: bool,
    mut target_dist: impl FnMut(usize) -> anyhow::Result<(Vec<u32>, Vec<f32>)>,
) -> anyhow::Result<(Vec<usize>, u32)> {
    let (mut path, mut node) = (Vec::new(), 0usize);
    loop {
        let (p_ids, p_f32) = target_dist(node)?;
        if p_ids.is_empty() {
            return Ok((path, 0));
        }
        let mut p_cur: Vec<f64> = p_f32
            .iter()
            .map(|&v| if v > 0.0 && v.is_finite() { f64::from(v) } else { 0.0 })
            .collect();
        let p_sum: f64 = p_cur.iter().sum();
        if p_sum > 0.0 {
            let inv = 1.0 / p_sum;
            for v in &mut p_cur {
                *v *= inv;
            }
        } else {
            p_cur[0] = 1.0;
        }

        let (q_ids, mut q_cur): (&[u32], Vec<f64>) = match proposals.get(node) {
            Some(prop) if !prop.ids.is_empty() => {
                let mut qv: Vec<f64> = prop
                    .probs
                    .iter()
                    .map(|&v| if v > 0.0 && v.is_finite() { f64::from(v) } else { 0.0 })
                    .collect();
                let qs: f64 = qv.iter().sum();
                if qs > 0.0 {
                    let inv = 1.0 / qs;
                    for v in &mut qv {
                        *v *= inv;
                    }
                }
                (&prop.ids, qv)
            }
            _ => (&[], Vec::new()),
        };

        let mut accepted_child: Option<usize> = None;
        for c in node + 1..tokens.len() {
            let par = parents.map_or(c - 1, |p| usize::from(p[c]));
            if par != node {
                continue;
            }
            let c_tok = tokens[c];
            let det = is_deterministic.get(c).copied().unwrap_or(false) || q_ids.is_empty();
            let p_c: f64 = p_ids
                .iter()
                .zip(&p_cur)
                .filter(|&(&id, _)| id == c_tok)
                .map(|(_, &v)| v)
                .sum();

            if det {
                if rng.next_f64() < p_c {
                    accepted_child = Some(c);
                    break;
                }
                let mut rem_p = 0.0f64;
                for (&id, v) in p_ids.iter().zip(&mut p_cur) {
                    if id == c_tok {
                        *v = 0.0;
                    } else {
                        rem_p += *v;
                    }
                }
                if rem_p <= 0.0 {
                    accepted_child = Some(c);
                    break;
                }
                let inv_p = 1.0 / rem_p;
                for v in &mut p_cur {
                    *v *= inv_p;
                }
                if !q_cur.is_empty() {
                    let mut rem_q = 0.0f64;
                    for (&id, v) in q_ids.iter().zip(&mut q_cur) {
                        if id == c_tok {
                            *v = 0.0;
                        } else {
                            rem_q += *v;
                        }
                    }
                    if rem_q > 0.0 {
                        let inv_q = 1.0 / rem_q;
                        for v in &mut q_cur {
                            *v *= inv_q;
                        }
                    }
                }
            } else {
                let q_c: f64 = q_ids
                    .iter()
                    .zip(&q_cur)
                    .filter(|&(&id, _)| id == c_tok)
                    .map(|(_, &v)| v)
                    .sum();
                let accept_prob = if q_c > 0.0 { (p_c / q_c).min(1.0) } else { 0.0 };
                if rng.next_f64() < accept_prob {
                    accepted_child = Some(c);
                    break;
                }
                let mut rem_p = 0.0f64;
                for (&id, v) in p_ids.iter().zip(&mut p_cur) {
                    let qv: f64 = q_ids
                        .iter()
                        .zip(&q_cur)
                        .filter(|&(&qid, _)| qid == id)
                        .map(|(_, &qv)| qv)
                        .sum();
                    let diff = (*v - qv).max(0.0);
                    *v = diff;
                    rem_p += diff;
                }
                if rem_p <= 0.0 {
                    accepted_child = Some(c);
                    break;
                }
                let inv_p = 1.0 / rem_p;
                for v in &mut p_cur {
                    *v *= inv_p;
                }
                let mut rem_q = 0.0f64;
                for (&id, v) in q_ids.iter().zip(&mut q_cur) {
                    if id == c_tok {
                        *v = 0.0;
                    } else {
                        rem_q += *v;
                    }
                }
                if rem_q > 0.0 {
                    let inv_q = 1.0 / rem_q;
                    for v in &mut q_cur {
                        *v *= inv_q;
                    }
                }
            }
        }

        if accepted_child.is_none() && in_think {
            if let Some(rc) = relax {
                accepted_child = try_relax_accept(tokens, parents, node, &p_ids, &p_f32, rc);
            }
        }

        match accepted_child {
            Some(c) => {
                if let Some(rc) = relax {
                    in_think = rc.advance(in_think, tokens[c]);
                }
                path.push(c);
                node = c;
            }
            None => {
                let bonus = draw_from_probs_f64(&p_ids, &p_cur, rng);
                return Ok((path, bonus));
            }
        }
    }
}

/// Unified draft-tree verification used by both single-stream (`qwen4_gpu`) and multi-lane (`qwen4_lanes`).
///
/// - When `spec_reject` is `true`, `sample` has `temp > 0.0`, and `proposals` is `Some`: runs exact
///   multi-child recursive residual rejection (`walk_drafts_reject`).
/// - Otherwise (greedy `temp <= 0.0`, `spec_reject == false`, or purely deterministic drafts without proposals):
///   runs single-draw verification (`walk_drafts`), preserving exact seeded identity with plain sampling.
pub fn verify_draft_tree(
    tokens: &[u32],
    parents: Option<&[u8]>,
    proposals: Option<(&[NodeProposal], &[bool])>,
    spec_reject: bool,
    sample: Option<(&SampleCfg, &mut Rng)>,
    greedy_pred: impl FnMut(usize) -> anyhow::Result<u32>,
    target_dist: impl FnMut(usize, &SampleCfg) -> anyhow::Result<(Vec<u32>, Vec<f32>)>,
) -> anyhow::Result<(Vec<usize>, u32)> {
    verify_draft_tree_relaxed(tokens, parents, proposals, spec_reject, sample, None, false, greedy_pred, target_dist)
}

/// Softmax configuration used by greedy `<think>`-only relaxed verification (`top_k = 64` fits `LM_HEAD_RANKED_MAX_K`).
pub const RELAX_THINK_GREEDY_CFG: SampleCfg = SampleCfg { temp: 1.0, top_k: 64, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };

/// Optional `<think>`-only entropy-adaptive relaxed speculative acceptance configuration.
///
/// Strictly disabled (`None`) by default. Outside `<think>` (or after `</think>`), verification is
/// always 100% strict. Inside `<think>` ONLY, when standard verification rejects all children of
/// node `u`, a draft child `c` is accepted when `p_max < pmax_tau` AND `p_target(c) >= alpha * p_max`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelaxThinkCfg {
    pub alpha: f32,
    pub pmax_tau: f32,
    pub think_open: u32,
    pub think_close: u32,
}

impl RelaxThinkCfg {
    /// Parse `LUNATIC_Q4_RELAX_THINK=<alpha>` (default off) and `LUNATIC_Q4_RELAX_PMAX=<tau>` (default `0.75`).
    pub fn from_env(think_open: Option<u32>, think_close: Option<u32>) -> Option<Self> {
        Self::parse_env(
            std::env::var("LUNATIC_Q4_RELAX_THINK").ok().as_deref(),
            std::env::var("LUNATIC_Q4_RELAX_PMAX").ok().as_deref(),
            think_open,
            think_close,
        )
    }

    pub fn parse_env(
        raw_alpha: Option<&str>,
        raw_pmax: Option<&str>,
        think_open: Option<u32>,
        think_close: Option<u32>,
    ) -> Option<Self> {
        let (open, close) = (think_open?, think_close?);
        if open == close {
            return None;
        }
        let s = raw_alpha?.trim();
        if s.is_empty()
            || s.eq_ignore_ascii_case("0")
            || s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("false")
        {
            return None;
        }
        let alpha: f32 = s.parse().ok()?;
        let pmax_tau: f32 = raw_pmax
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&v| v > 0.0 && v <= 1.0 && v.is_finite())
            .unwrap_or(0.75);
        let cfg = Self { alpha, pmax_tau, think_open: open, think_close: close };
        cfg.is_valid().then_some(cfg)
    }

    /// True when thresholds are finite in `(0, 1]` and `<think>` / `</think>` IDs are distinct.
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.alpha > 0.0
            && self.alpha <= 1.0
            && self.alpha.is_finite()
            && self.pmax_tau > 0.0
            && self.pmax_tau <= 1.0
            && self.pmax_tau.is_finite()
            && self.think_open != self.think_close
    }

    #[inline]
    pub fn advance(&self, in_think: bool, tok: u32) -> bool {
        if !self.is_valid() {
            return false;
        }
        if tok == self.think_open {
            true
        } else if tok == self.think_close {
            false
        } else {
            in_think
        }
    }

    /// Determine whether `history` followed by `next` ends inside an unclosed `<think>` span.
    #[inline]
    pub fn state_after(&self, history: &[u32], next: u32) -> bool {
        if !self.is_valid() {
            return false;
        }
        let s = think_state_from_tokens(history, Some(self.think_open), Some(self.think_close));
        self.advance(s, next)
    }

    /// True if a greedy verify pass needs top-K logits for relaxed verification: there is at least one
    /// draft child (`tokens.len() > 1`) and either we are already in `<think>`, or an interior draft node
    /// (`tokens[1..tokens.len() - 1]`) could open `<think>` mid-tree before a child is verified.
    #[inline]
    pub fn needs_logits(&self, in_think: bool, tokens: &[u32]) -> bool {
        self.is_valid()
            && tokens.len() > 1
            && (in_think || tokens[1..tokens.len() - 1].contains(&self.think_open))
    }
}

/// Determine whether a token sequence is currently inside an unclosed `<think>` span.
pub fn think_state_from_tokens(tokens: &[u32], think_open: Option<u32>, think_close: Option<u32>) -> bool {
    let (Some(open), Some(close)) = (think_open, think_close) else {
        return false;
    };
    if open == close {
        return false;
    }
    let mut in_think = false;
    for &t in tokens {
        if t == open {
            in_think = true;
        } else if t == close {
            in_think = false;
        }
    }
    in_think
}

fn has_child(tokens: &[u32], parents: Option<&[u8]>, node: usize) -> bool {
    (node + 1..tokens.len()).any(|c| parents.map_or(c - 1, |p| usize::from(p[c])) == node)
}

/// Check if any child of `node` qualifies for `<think>`-only entropy-adaptive relaxed acceptance:
/// `p_max < relax.pmax_tau` AND `p_target(child) >= relax.alpha * p_max`.
/// Never relax-accepts `</think>` (`relax.think_close`), zero-probability tokens, or invalid configs.
/// When multiple children qualify, picks the highest-probability child.
fn try_relax_accept(
    tokens: &[u32],
    parents: Option<&[u8]>,
    node: usize,
    p_ids: &[u32],
    p_probs: &[f32],
    relax: RelaxThinkCfg,
) -> Option<usize> {
    if !relax.is_valid() {
        return None;
    }
    let mut p_sum = 0.0f64;
    let mut p_max = 0.0f64;
    for &v in p_probs {
        if v.is_finite() && v > 0.0 {
            let vf = f64::from(v);
            p_sum += vf;
            if vf > p_max {
                p_max = vf;
            }
        }
    }
    if !(p_sum > 0.0 && p_max > 0.0) {
        return None;
    }
    let p_max_norm = p_max / p_sum;
    if !(p_max_norm < f64::from(relax.pmax_tau)) {
        return None;
    }
    let thresh = f64::from(relax.alpha) * p_max;
    let mut best: Option<(usize, f64)> = None;
    for c in node + 1..tokens.len() {
        let par = parents.map_or(c - 1, |p| usize::from(p[c]));
        if par != node {
            continue;
        }
        let c_tok = tokens[c];
        if c_tok == relax.think_close {
            continue;
        }
        let p_c: f64 = p_ids
            .iter()
            .zip(p_probs)
            .filter(|&(&id, &v)| id == c_tok && v.is_finite() && v > 0.0)
            .map(|(_, &v)| f64::from(v))
            .sum();
        if p_c > 0.0 && p_c >= thresh && best.is_none_or(|(_, bp)| p_c > bp) {
            best = Some((c, p_c));
        }
    }
    best.map(|(c, _)| c)
}

/// Like [`verify_draft_tree`], with optional `<think>`-only entropy-adaptive relaxed acceptance.
/// When `relax` is `None` (default) or outside `<think>`, behavior is 100% identical to `verify_draft_tree`.
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_tree_relaxed(
    tokens: &[u32],
    parents: Option<&[u8]>,
    proposals: Option<(&[NodeProposal], &[bool])>,
    spec_reject: bool,
    sample: Option<(&SampleCfg, &mut Rng)>,
    relax: Option<RelaxThinkCfg>,
    mut in_think: bool,
    mut greedy_pred: impl FnMut(usize) -> anyhow::Result<u32>,
    mut target_dist: impl FnMut(usize, &SampleCfg) -> anyhow::Result<(Vec<u32>, Vec<f32>)>,
) -> anyhow::Result<(Vec<usize>, u32)> {
    match sample {
        Some((cfg, rng)) if cfg.temp > 0.0 => {
            if spec_reject {
                if let Some((props, is_det)) = proposals {
                    return walk_drafts_reject_inner(tokens, parents, props, is_det, rng, relax, in_think, |node| {
                        target_dist(node, cfg)
                    });
                }
            }
            if let Some(rc) = relax {
                let (mut path, mut node) = (Vec::new(), 0usize);
                loop {
                    let (p_ids, p_f32) = target_dist(node, cfg)?;
                    if p_ids.is_empty() {
                        return Ok((path, 0));
                    }
                    let token = draw_from_probs(&p_ids, &p_f32, rng);
                    let mut child = (node + 1..tokens.len())
                        .find(|&c| tokens[c] == token && parents.map_or(c - 1, |p| usize::from(p[c])) == node);
                    if child.is_none() && in_think {
                        child = try_relax_accept(tokens, parents, node, &p_ids, &p_f32, rc);
                    }
                    match child {
                        Some(c) => {
                            in_think = rc.advance(in_think, tokens[c]);
                            path.push(c);
                            node = c;
                        }
                        None => return Ok((path, token)),
                    }
                }
            } else {
                walk_drafts(tokens, parents, |node| {
                    let (ids, probs) = target_dist(node, cfg)?;
                    if ids.is_empty() {
                        return Ok(0);
                    }
                    Ok(draw_from_probs(&ids, &probs, rng))
                })
            }
        }
        _ => {
            if let Some(rc) = relax {
                let (mut path, mut node) = (Vec::new(), 0usize);
                loop {
                    let token = greedy_pred(node)?;
                    let mut child = (node + 1..tokens.len())
                        .find(|&c| tokens[c] == token && parents.map_or(c - 1, |p| usize::from(p[c])) == node);
                    if child.is_none() && in_think && has_child(tokens, parents, node) {
                        let (p_ids, p_f32) = target_dist(node, &RELAX_THINK_GREEDY_CFG)?;
                        child = try_relax_accept(tokens, parents, node, &p_ids, &p_f32, rc);
                    }
                    match child {
                        Some(c) => {
                            in_think = rc.advance(in_think, tokens[c]);
                            path.push(c);
                            node = c;
                        }
                        None => return Ok((path, token)),
                    }
                }
            } else {
                walk_drafts(tokens, parents, greedy_pred)
            }
        }
    }
}

/// Exact Leviathan/Chen speculative rejection sampling for a stochastic draft distribution
/// `(draft_ids, draft_probs)` produced by `target_distribution(draft_logits, cfg)`:
/// - Accepts `draft_tok` with probability `min(1, p(draft_tok) / q(draft_tok))`.
/// - On rejection, draws from normalized `max(p - q, 0)`.
/// Returns `(accepted, emitted_token)` with marginal distribution equal to `sample(target_logits, cfg)`.
pub fn verify_draft_token_f32(
    target_logits: &[f32],
    draft_tok: u32,
    draft_ids: &[u32],
    draft_probs: &[f32],
    cfg: &SampleCfg,
    rng: &mut Rng,
) -> (bool, u32) {
    if cfg.temp <= 0.0 {
        let win = argmax(target_logits);
        return (win == draft_tok, win);
    }
    let (p_ids, p_probs) = target_distribution(target_logits, cfg);
    if p_ids.is_empty() {
        return (draft_tok == 0, 0);
    }
    let p_d = p_ids
        .iter()
        .position(|&id| id == draft_tok)
        .map(|i| p_probs[i])
        .unwrap_or(0.0);
    let q_d = draft_ids
        .iter()
        .position(|&id| id == draft_tok)
        .map(|i| draft_probs[i])
        .unwrap_or(0.0);
    if q_d > 0.0 && (p_d >= q_d || rng.next_f64() < f64::from(p_d) / f64::from(q_d)) {
        return (true, draft_tok);
    }
    let res: Vec<f32> = p_ids
        .iter()
        .zip(&p_probs)
        .map(|(&id, &p)| {
            let q = draft_ids
                .iter()
                .position(|&did| did == id)
                .map(|j| draft_probs[j])
                .unwrap_or(0.0);
            (p - q).max(0.0)
        })
        .collect();
    let res_sum: f64 = res.iter().map(|&w| f64::from(w)).sum();
    if res_sum > 0.0 {
        (false, draw_from_probs(&p_ids, &res, rng))
    } else {
        (false, draw_from_probs(&p_ids, &p_probs, rng))
    }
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
            let cfg = SampleCfg { temp: 1e-4, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
            assert_eq!(sample(&l, &cfg, &mut rng), 7);
        }
    }

    #[test]
    fn top_k_1_is_argmax_at_any_temp() {
        let l = logits_peak_at(3, 50);
        let mut rng = Rng::new(9);
        for temp in [0.7f32, 1.0, 3.0] {
            let cfg = SampleCfg { temp, top_k: 1, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
            assert_eq!(sample(&l, &cfg, &mut rng), 3);
        }
    }

    #[test]
    fn samples_stay_in_top_k() {
        let mut l = vec![0f32; 1000];
        for i in 0..l.len() {
            l[i] = -(i as f32); // descending
        }
        let cfg = SampleCfg { temp: 1.0, top_k: 5, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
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
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 0.5, min_p: 0.0, presence_penalty: 0.0 };
        let mut rng = Rng::new(3);
        for _ in 0..32 {
            assert_eq!(sample(&l, &cfg, &mut rng), 0);
        }
    }

    #[test]
    fn deterministic_with_seed() {
        let l = logits_peak_at(11, 200);
        let cfg = SampleCfg { temp: 1.0, top_k: 20, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 };
        let mut a = Rng::new(123);
        let mut b = Rng::new(123);
        for _ in 0..10 {
            assert_eq!(sample(&l, &cfg, &mut a), sample(&l, &cfg, &mut b));
        }
    }

    #[test]
    fn block_scan_finds_the_same_top_k_as_a_full_sort() {
        let mut rng = Rng::new(3);
        for case in 0..400 {
            let n = [1, 5, 63, 64, 65, 200, 1000][case % 7];
            // Coarse values give many ties; some are not finite.
            let logits: Vec<f32> = (0..n)
                .map(|_| match (rng.next_f64() * 40.0) as u32 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    x => (x as f32 - 20.0) * if case % 2 == 0 { 0.5 } else { rng.next_f64() as f32 },
                })
                .collect();
            for top_k in [0, 1, 3, 20, 64, 100] {
                let k = if top_k == 0 { MAX_K } else { top_k.min(MAX_K) };
                let mut want: Vec<u32> = (0..n as u32).filter(|&i| logits[i as usize].is_finite()).collect();
                want.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap().then(a.cmp(&b)));
                want.truncate(k);
                let cfg = SampleCfg { temp: 1.0, top_k: top_k as u32, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
                assert_eq!(target_distribution(&logits, &cfg).0, want, "case {case}, top_k {top_k}");
            }
        }
    }

    #[test]
    fn fixed_draft_respects_min_p() {
        let cfg = SampleCfg { temp: 1.0, top_k: 2, top_p: 1.0, min_p: 0.5, presence_penalty: 0.0 };
        // exp(-1) < min_p. Seed 5 would accept token 1 without the filter.
        let mut rng = Rng::new(5);
        assert_eq!(accept_or_resample_f32(&[0.0, -1.0], 1, &cfg, &mut rng), (false, 0));
    }

    #[test]
    fn fixed_draft_matches_sample_and_rng() {
        let logits = [0.0, -1.0];
        for temp in [0.0, 1e-8, 1.0] {
            let cfg = SampleCfg { temp, top_k: 2, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
            let mut plain = Rng::new(42);
            let mut spec = plain.clone();
            for draft in [0, 1] {
                let token = sample(&logits, &cfg, &mut plain);
                assert_eq!(accept_or_resample_f32(&logits, draft, &cfg, &mut spec), (token == draft, token));
                assert_eq!(plain.0, spec.0);
            }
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
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.5, presence_penalty: 0.0 };
        let mut rng = Rng::new(99);
        for _ in 0..128 {
            let tok = sample(&l, &cfg, &mut rng);
            assert!(tok == 0 || tok == 1, "min_p=0.5 leaked low-prob token {tok}");
        }
        // min_p = 1.0 always keeps at least top-1
        let cfg_max = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 1.0, presence_penalty: 0.0 };
        for _ in 0..32 {
            assert_eq!(sample(&l, &cfg_max, &mut rng), 0);
        }
    }

    #[test]
    fn exact_speculative_rejection_sampling_matches_target_distribution() {
        let raw = [2.4f32, 1.9, 1.3, 0.8, 0.1, -0.7, -2.0, -4.0];
        let f16_row: Vec<u16> = raw.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
        let cfg = SampleCfg { temp: 0.85, top_k: 6, top_p: 0.92, min_p: 0.0, presence_penalty: 0.0 };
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
        let cfg = SampleCfg { temp: 1.0, top_k: 13, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let mut rng = Rng::new(1_574_392);
        for _ in 0..10_000 {
            let tok = sample(&logits, &cfg, &mut rng);
            assert_ne!(tok, 12, "zero-probability token 12 must never be sampled");
        }
        // Small positive temperature (1e-8) must not be clamped to 1e-6.
        let (_, probs) = target_distribution(&[0.0, -1e-7], &SampleCfg { temp: 1e-8, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 });
        assert!(probs[0] > 0.9999, "expected sharp prob > 0.9999 at T=1e-8, got {}", probs[0]);
    }

    /// The target distribution over `logits.len()` tokens, written out plainly and separately from
    /// `target_distribution` so that a mistake there cannot hide itself.
    fn exact_target(logits: &[f64], cfg: &SampleCfg) -> Vec<f64> {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let k = if cfg.top_k == 0 { MAX_K } else { (cfg.top_k as usize).min(MAX_K) };
        order.truncate(k);
        let best = logits[order[0]];
        let w = |i: usize| ((logits[i] - best) / f64::from(cfg.temp)).exp();
        order.retain(|&i| w(i) >= f64::from(cfg.min_p));
        // Nucleus: the shortest prefix whose share of the surviving mass reaches top_p.
        let total: f64 = order.iter().map(|&i| w(i)).sum();
        let mut cum = 0.0;
        let keep = order.iter().position(|&i| {
            cum += w(i) / total;
            cfg.top_p < 1.0 && cum >= f64::from(cfg.top_p)
        });
        order.truncate(keep.map_or(order.len(), |j| j + 1));
        let total: f64 = order.iter().map(|&i| w(i)).sum();
        let mut p = vec![0.0; logits.len()];
        for i in order {
            p[i] = w(i) / total;
        }
        p
    }

    /// Draw `n` outcomes from `draw` and test them against the exact probabilities `want` (chi-square).
    ///
    /// Any sampler fits: `draw` returns an outcome index, which can be one token or a whole encoded token sequence.
    /// The seed is fixed, so a result never changes between runs. The limit is the 1 - 1e-6 quantile, so a correct
    /// sampler has about a one in a million chance of needing another seed when its random-number use changes.
    fn check_distribution(want: &[f64], n: usize, seed: u64, mut draw: impl FnMut(&mut Rng) -> usize) -> Result<(), String> {
        assert!((want.iter().sum::<f64>() - 1.0).abs() < 1e-9, "want must sum to 1");
        let mut rng = Rng::new(seed);
        let mut got = vec![0usize; want.len()];
        for _ in 0..n {
            got[draw(&mut rng)] += 1;
        }
        // Outcomes expected fewer than 5 times share one bin, as the chi-square approximation needs.
        let (mut chi2, mut bins, mut rare) = (0.0, 0usize, (0.0, 0.0));
        for (i, (&p, &c)) in want.iter().zip(&got).enumerate() {
            let (e, c) = (p * n as f64, c as f64);
            if p == 0.0 && c > 0.0 {
                return Err(format!("outcome {i} has probability 0 but was drawn {c} times"));
            }
            if e >= 5.0 {
                chi2 += (c - e) * (c - e) / e;
                bins += 1;
            } else {
                rare = (rare.0 + e, rare.1 + c);
            }
        }
        if rare.0 > 0.0 {
            chi2 += (rare.1 - rare.0) * (rare.1 - rare.0) / rare.0.max(1.0);
            bins += 1;
        }
        // Wilson-Hilferty approximation of the chi-square quantile; z = 4.753 is the normal quantile at 1 - 1e-6.
        let df = bins.saturating_sub(1) as f64;
        let limit = if df == 0.0 { 1e-9 } else { df * (1.0 - 2.0 / (9.0 * df) + 4.753 * (2.0 / (9.0 * df)).sqrt()).powi(3) };
        let tv = want.iter().zip(&got).map(|(&p, &c)| (p - c as f64 / n as f64).abs()).sum::<f64>() / 2.0;
        if chi2 > limit {
            return Err(format!("chi2 {chi2:.1} > {limit:.1} (df {df}), total variation {tv:.4}"));
        }
        Ok(())
    }

    const DRAWS: usize = 200_000;
    /// Exactly representable in FP16, so the f16 and f32 samplers have the same target.
    const LOGITS: [f32; 8] = [2.5, 2.0, 1.25, 0.75, 0.125, -0.75, -2.0, -4.0];

    fn cfgs() -> Vec<SampleCfg> {
        let c = |temp, top_k, top_p, min_p| SampleCfg { temp, top_k, top_p, min_p, presence_penalty: 0.0 };
        vec![
            c(1.0, 0, 1.0, 0.0),
            c(0.6, 0, 1.0, 0.0),
            c(1.5, 0, 1.0, 0.0),
            c(1.0, 3, 1.0, 0.0),
            c(1.0, 0, 0.8, 0.0),
            c(0.85, 6, 0.92, 0.0),
            c(1.0, 1, 1.0, 0.0),
        ]
    }

    fn wide(row: &[f32]) -> Vec<f64> {
        row.iter().map(|&v| f64::from(v)).collect()
    }

    /// Check one accept/resample rule for every config, against each fixed draft and against drafts drawn at random
    /// from a drafter that disagrees with the target.
    fn check_verifier(mut verify: impl FnMut(&[f32], u32, &SampleCfg, &mut Rng) -> (bool, u32)) -> Result<(), String> {
        for cfg in cfgs() {
            let want = exact_target(&wide(&LOGITS), &cfg);
            for draft in [0u32, 1, 3, 7] {
                let mut accepted = 0usize;
                check_distribution(&want, DRAWS, 0xD1CE + u64::from(draft), |rng| {
                    let (ok, tok) = verify(&LOGITS, draft, &cfg, rng);
                    assert_eq!(ok, tok == draft, "accepted flag disagrees with the token");
                    accepted += usize::from(ok);
                    tok as usize
                })
                .map_err(|e| format!("{cfg:?} draft {draft}: {e}"))?;
                let (rate, p) = (accepted as f64 / DRAWS as f64, want[draft as usize]);
                if (rate - p).abs() > 0.01 {
                    return Err(format!("{cfg:?} draft {draft}: accept rate {rate:.4}, target probability {p:.4}"));
                }
            }
            let ids: Vec<u32> = (0..8).collect();
            let q = [0.05f32, 0.4, 0.05, 0.2, 0.1, 0.1, 0.05, 0.05];
            check_distribution(&want, DRAWS, 0xD1CE_0008, |rng| {
                let draft = draw_from_probs(&ids, &q, rng);
                verify(&LOGITS, draft, &cfg, rng).1 as usize
            })
            .map_err(|e| format!("{cfg:?} random draft: {e}"))?;
        }
        Ok(())
    }

    fn verify_f16(row: &[f32], draft: u32, cfg: &SampleCfg, rng: &mut Rng) -> (bool, u32) {
        let row: Vec<u16> = row.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        accept_or_resample_f16(&row, draft, cfg, rng)
    }

    #[test]
    fn plain_sampling_follows_the_exact_target() {
        for cfg in cfgs().into_iter().chain([SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.2, presence_penalty: 0.0 }]) {
            let want = exact_target(&wide(&LOGITS), &cfg);
            check_distribution(&want, DRAWS, 0xBA5E, |rng| sample(&LOGITS, &cfg, rng) as usize)
                .unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
        }
    }

    #[test]
    fn verified_drafts_follow_the_exact_target() {
        check_verifier(accept_or_resample_f32).unwrap_or_else(|e| panic!("f32: {e}"));
        check_verifier(verify_f16).unwrap_or_else(|e| panic!("f16: {e}"));
    }

    /// The whole round as the generation loop runs it: verify drafts in order, stop at the first miss, add a bonus
    /// token when all are accepted. Sequences of three tokens must follow the target's joint distribution.
    #[test]
    fn verified_draft_chains_follow_the_joint_target() {
        // Each token's successor has its own logits.
        let next = [[1.0f32, 0.25, -0.5, -2.0], [-1.0, 1.5, 0.5, 0.0], [0.0, 0.25, 0.5, 0.75], [2.0, -1.0, 1.75, -3.0]];
        for cfg in [
            SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 0.8, top_k: 3, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 },
        ] {
            let p: Vec<Vec<f64>> = next.iter().map(|r| exact_target(&wide(r), &cfg)).collect();
            let want: Vec<f64> = (0..64).map(|s| p[0][s / 16] * p[s / 16][s / 4 % 4] * p[s / 4 % 4][s % 4]).collect();
            let mut full_rounds = 0usize;
            check_distribution(&want, DRAWS, 0x5E9, |rng| {
                let mut seq = vec![0u32];
                while seq.len() < 4 {
                    let mut cur = *seq.last().unwrap();
                    let drafts: Vec<u32> = (0..2)
                        .map(|_| {
                            cur = draw_from_probs(&[0, 1, 2, 3], &[0.4, 0.3, 0.2, 0.1], rng);
                            cur
                        })
                        .collect();
                    let mut all_accepted = true;
                    for &d in &drafts {
                        let (ok, tok) = accept_or_resample_f32(&next[*seq.last().unwrap() as usize], d, &cfg, rng);
                        seq.push(tok);
                        if !ok {
                            all_accepted = false;
                            break;
                        }
                    }
                    if all_accepted {
                        seq.push(sample(&next[*seq.last().unwrap() as usize], &cfg, rng));
                        full_rounds += 1;
                    }
                }
                (seq[1] * 16 + seq[2] * 4 + seq[3]) as usize
            })
            .unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
            assert!(full_rounds > 1000, "the bonus-token path was hardly exercised ({full_rounds})");
        }
    }

    /// The checks above are only worth something if a wrong sampler fails them.
    #[test]
    fn distribution_check_rejects_biased_samplers() {
        // Resampling from the full target after a rejection, without removing the draft, favours the draft.
        let keeps_draft = |row: &[f32], draft: u32, cfg: &SampleCfg, rng: &mut Rng| {
            if sample(row, cfg, rng) == draft {
                return (true, draft);
            }
            let tok = sample(row, cfg, rng);
            (tok == draft, tok)
        };
        // Removing the draft but not renormalizing dumps the lost mass on the last candidate.
        let no_renorm = |row: &[f32], draft: u32, cfg: &SampleCfg, rng: &mut Rng| {
            let (ids, probs) = target_distribution(row, cfg);
            let pd = ids.iter().position(|&i| i == draft).map_or(0.0, |j| f64::from(probs[j]));
            if rng.next_f64() < pd {
                return (true, draft);
            }
            let (mut r, mut tok) = (rng.next_f64(), draft);
            for (&id, &p) in ids.iter().zip(&probs).filter(|(id, _)| **id != draft) {
                tok = id;
                r -= f64::from(p);
                if r <= 0.0 {
                    break;
                }
            }
            (tok == draft, tok)
        };
        // Verifying against an unfiltered target leaks tokens outside top-k / top-p.
        let ignores_filters = |row: &[f32], draft: u32, cfg: &SampleCfg, rng: &mut Rng| {
            accept_or_resample_f32(row, draft, &SampleCfg { top_k: 0, top_p: 1.0, ..cfg.clone() }, rng)
        };
        for (name, err) in [
            ("keeps draft", check_verifier(keeps_draft)),
            ("no renormalization", check_verifier(no_renorm)),
            ("ignores filters", check_verifier(ignores_filters)),
        ] {
            let e = err.expect_err(name);
            println!("{name}: {e}");
        }
        // Small bias: 1.5% of the draws replaced by the draft token.
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let e = check_distribution(&exact_target(&wide(&LOGITS), &cfg), DRAWS, 0xD1CE, |rng| {
            if rng.next_f64() < 0.015 { 3 } else { sample(&LOGITS, &cfg, rng) as usize }
        })
        .expect_err("1.5% bias");
        println!("1.5% bias: {e}");
    }

    type Walk = fn(&[u32], Option<&[u8]>, &mut dyn FnMut(usize) -> u32) -> (Vec<usize>, u32);

    /// Rounds of `walk` over random draft trees until three tokens are out. Their joint distribution must be the
    /// target's. Returns the longest accepted path and the number of accepted siblings (not the first child).
    fn check_tree_walk(cfg: &SampleCfg, walk: Walk) -> Result<(usize, usize), String> {
        // Each token's successor has its own logits.
        let next = [[1.0f32, 0.25, -0.5, -2.0], [-1.0, 1.5, 0.5, 0.0], [0.0, 0.25, 0.5, 0.75], [2.0, -1.0, 1.75, -3.0]];
        let p: Vec<Vec<f64>> = next.iter().map(|r| exact_target(&wide(r), cfg)).collect();
        let want: Vec<f64> = (0..64).map(|s| p[0][s / 16] * p[s / 16][s / 4 % 4] * p[s / 4 % 4][s % 4]).collect();
        let (mut longest, mut siblings) = (0, 0);
        check_distribution(&want, DRAWS, 0x7EEE, |rng| {
            let mut seq = vec![0u32];
            while seq.len() < 4 {
                // Up to 7 drafts, each under a random earlier node, siblings distinct as in the drafter's trees.
                let (mut tokens, mut parents) = (vec![*seq.last().unwrap()], vec![0u8]);
                for _ in 0..(rng.next_f64() * 8.0) as usize {
                    let parent = (rng.next_f64() * tokens.len() as f64) as u8;
                    let tok = draw_from_probs(&[0, 1, 2, 3], &[0.4, 0.3, 0.2, 0.1], rng);
                    if !(1..tokens.len()).any(|c| parents[c] == parent && tokens[c] == tok) {
                        tokens.push(tok);
                        parents.push(parent);
                    }
                }
                let (path, bonus) =
                    walk(&tokens, Some(&parents), &mut |node| sample(&next[tokens[node] as usize], cfg, rng));
                longest = longest.max(path.len());
                siblings += path.iter().filter(|&&c| (1..c).any(|b| parents[b] == parents[c])).count();
                seq.extend(path.iter().map(|&c| tokens[c]).chain([bonus]));
            }
            (seq[1] * 16 + seq[2] * 4 + seq[3]) as usize
        })?;
        Ok((longest, siblings))
    }

    #[test]
    fn draft_tree_walks_follow_the_joint_target() {
        for cfg in [
            SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 0.8, top_k: 3, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 },
        ] {
            let (longest, siblings) =
                check_tree_walk(&cfg, |t, p, f| walk_drafts(t, p, |n| Ok(f(n))).unwrap()).unwrap_or_else(|e| panic!("{cfg:?}: {e}"));
            assert!(longest >= 3 && siblings > 1000, "trees barely used: longest {longest}, siblings {siblings}");
        }
        // The same check must catch a walk that draws again when no child matches the first draw.
        let redraws: Walk = |tokens, parents, f| {
            walk_drafts(tokens, parents, |n| {
                let first = f(n);
                let hit = (n + 1..tokens.len()).any(|c| usize::from(parents.unwrap()[c]) == n && tokens[c] == first);
                Ok(if hit { first } else { f(n) })
            })
            .unwrap()
        };
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        println!("draws again: {}", check_tree_walk(&cfg, redraws).expect_err("a walk that draws again must fail"));
    }

    #[test]
    fn draft_walk_paths() {
        let walk = |tokens: &[u32], parents: Option<&[u8]>, target: &[u32]| {
            walk_drafts(tokens, parents, |n| Ok(target[n])).unwrap()
        };
        assert_eq!(walk(&[9, 5, 6], None, &[5, 6, 7]), (vec![1, 2], 7));
        assert_eq!(walk(&[9, 5, 6], None, &[5, 1, 7]), (vec![1], 1));
        assert_eq!(walk(&[9], None, &[3]), (vec![], 3));
        // Token 6 hangs under both the root and node 1; only the child of the current node counts.
        assert_eq!(walk(&[9, 5, 6, 6, 8], Some(&[0, 0, 0, 1, 3]), &[5, 6, 0, 8, 2]), (vec![1, 3, 4], 2));
        assert_eq!(walk(&[9, 5, 6, 6, 8], Some(&[0, 0, 0, 1, 3]), &[6, 0, 8, 0, 0]), (vec![2], 8));
    }

    /// Helper: draw one token without replacement from `prop` excluding `used`.
    fn draw_without_replacement(prop: &NodeProposal, used: &[u32], rng: &mut Rng) -> Option<u32> {
        let mut ids = Vec::new();
        let mut probs = Vec::new();
        for (&id, &p) in prop.ids.iter().zip(&prop.probs) {
            if p > 0.0 && !used.contains(&id) {
                ids.push(id);
                probs.push(p);
            }
        }
        if ids.is_empty() {
            None
        } else {
            Some(draw_from_probs(&ids, &probs, rng))
        }
    }

    #[test]
    fn reject_multi_sibling_trees_follow_the_joint_target() {
        let next = [
            [1.0f32, 0.25, -0.5, -2.0],
            [-1.0, 1.5, 0.5, 0.0],
            [0.0, 0.25, 0.5, 0.75],
            [2.0, -1.0, 1.75, -3.0],
        ];
        // Intentionally mismatched drafter distributions `q != p`.
        let q_rows: [[f32; 4]; 4] = [
            [0.35, 0.35, 0.20, 0.10],
            [0.15, 0.45, 0.25, 0.15],
            [0.25, 0.25, 0.25, 0.25],
            [0.40, 0.10, 0.40, 0.10],
        ];
        let q_prop = |tok: u32| NodeProposal {
            ids: vec![0, 1, 2, 3],
            probs: q_rows[tok as usize].to_vec(),
        };

        let test_cfgs = [
            SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 0.6, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.5, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.0, top_k: 3, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.0, top_k: 0, top_p: 0.8, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.2, presence_penalty: 0.0 },
            SampleCfg { temp: 0.85, top_k: 3, top_p: 0.9, min_p: 0.05, presence_penalty: 0.0 },
        ];
        for cfg in &test_cfgs {
            let p: Vec<Vec<f64>> = next.iter().map(|r| exact_target(&wide(r), cfg)).collect();
            let want: Vec<f64> = (0..64).map(|s| p[0][s / 16] * p[s / 16][s / 4 % 4] * p[s / 4 % 4][s % 4]).collect();
            let mut draft_rng = Rng::new(0xD4AF_7001);
            let (mut longest, mut siblings) = (0usize, 0usize);
            check_distribution(&want, DRAWS, 0x7E10, |rng| {
                let mut seq = vec![0u32];
                while seq.len() < 4 {
                    let root = *seq.last().unwrap();
                    let mut tokens = vec![root];
                    let mut parents = vec![0u8];
                    let mut proposals = vec![q_prop(root)];
                    let mut is_det = vec![false];
                    // Build a random multi-sibling without-replacement tree of 1..=7 drafts.
                    // Parent choice uses ONLY already-drawn nodes (never the draw being added).
                    let target_k = 1 + (draft_rng.next_f64() * 7.0) as usize;
                    for _ in 0..target_k {
                        let parent = (draft_rng.next_f64() * tokens.len() as f64) as usize;
                        let used: Vec<u32> = (1..tokens.len())
                            .filter(|&c| usize::from(parents[c]) == parent)
                            .map(|c| tokens[c])
                            .collect();
                        if let Some(tok) = draw_without_replacement(&proposals[parent], &used, &mut draft_rng) {
                            tokens.push(tok);
                            parents.push(parent as u8);
                            proposals.push(q_prop(tok));
                            is_det.push(false);
                        }
                    }
                    let (path, bonus) = walk_drafts_reject(
                        &tokens,
                        Some(&parents),
                        &proposals,
                        &is_det,
                        rng,
                        |node| Ok(target_distribution(&next[tokens[node] as usize], cfg)),
                    )
                    .unwrap();
                    longest = longest.max(path.len());
                    siblings += path.iter().filter(|&&c| (1..c).any(|b| parents[b] == parents[c])).count();
                    seq.extend(path.iter().map(|&c| tokens[c]).chain([bonus]));
                }
                (seq[1] * 16 + seq[2] * 4 + seq[3]) as usize
            })
            .unwrap_or_else(|e| panic!("multi-sibling reject {cfg:?}: {e}"));
            assert!(
                longest >= 3 && siblings > 1000,
                "multi-sibling trees barely used for {cfg:?}: longest {longest}, siblings {siblings}"
            );
        }
    }

    #[test]
    fn reject_hybrid_deterministic_and_stochastic_siblings_follow_the_joint_target() {
        let next = [
            [1.0f32, 0.25, -0.5, -2.0],
            [-1.0, 1.5, 0.5, 0.0],
            [0.0, 0.25, 0.5, 0.75],
            [2.0, -1.0, 1.75, -3.0],
        ];
        let q_prop = NodeProposal { ids: vec![0, 1, 2, 3], probs: vec![0.4, 0.3, 0.2, 0.1] };
        let cfg = SampleCfg { temp: 0.9, top_k: 3, top_p: 0.92, min_p: 0.05, presence_penalty: 0.0 };
        let p: Vec<Vec<f64>> = next.iter().map(|r| exact_target(&wide(r), &cfg)).collect();
        let want: Vec<f64> = (0..64).map(|s| p[0][s / 16] * p[s / 16][s / 4 % 4] * p[s / 4 % 4][s % 4]).collect();

        // Test all 3 orderings of deterministic ShadowBurst child `b` relative to stochastic children:
        // 0 = det before stoch, 1 = det between stoch_1 and stoch_2, 2 = det after stoch_1 & stoch_2.
        for placement in 0..3usize {
            let mut draft_rng = Rng::new(0xB057_0001 + placement as u64);
            let mut det_hits = 0usize;
            let mut stoch_hits = 0usize;
            check_distribution(&want, DRAWS, 0xB057_1000 + placement as u64, |rng| {
                let mut seq = vec![0u32];
                while seq.len() < 4 {
                    let root = *seq.last().unwrap();
                    let burst_tok = (root + 1) % 4; // deterministic ShadowBurst candidate
                    let mut tokens = vec![root];
                    let mut parents = vec![0u8];
                    let mut proposals = vec![q_prop.clone()];
                    let mut is_det = vec![false];
                    let mut used_root = Vec::new();

                    let add_det = |toks: &mut Vec<u32>, pars: &mut Vec<u8>, props: &mut Vec<NodeProposal>, dets: &mut Vec<bool>, used: &mut Vec<u32>| {
                        if !used.contains(&burst_tok) {
                            toks.push(burst_tok);
                            pars.push(0);
                            props.push(q_prop.clone());
                            dets.push(true);
                            used.push(burst_tok);
                        }
                    };
                    let add_stoch = |toks: &mut Vec<u32>, pars: &mut Vec<u8>, props: &mut Vec<NodeProposal>, dets: &mut Vec<bool>, used: &mut Vec<u32>, drng: &mut Rng| {
                        if let Some(tok) = draw_without_replacement(&q_prop, used, drng) {
                            toks.push(tok);
                            pars.push(0);
                            props.push(q_prop.clone());
                            dets.push(false);
                            used.push(tok);
                        }
                    };

                    match placement {
                        0 => {
                            add_det(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root);
                            add_stoch(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root, &mut draft_rng);
                            add_stoch(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root, &mut draft_rng);
                        }
                        1 => {
                            add_stoch(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root, &mut draft_rng);
                            add_det(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root);
                            add_stoch(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root, &mut draft_rng);
                        }
                        _ => {
                            add_stoch(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root, &mut draft_rng);
                            add_stoch(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root, &mut draft_rng);
                            add_det(&mut tokens, &mut parents, &mut proposals, &mut is_det, &mut used_root);
                        }
                    }
                    // Also add one depth-2 child under node 1.
                    if tokens.len() > 1 {
                        if let Some(d2) = draw_without_replacement(&q_prop, &[], &mut draft_rng) {
                            tokens.push(d2);
                            parents.push(1);
                            proposals.push(q_prop.clone());
                            is_det.push(false);
                        }
                    }

                    let (path, bonus) = walk_drafts_reject(
                        &tokens,
                        Some(&parents),
                        &proposals,
                        &is_det,
                        rng,
                        |node| Ok(target_distribution(&next[tokens[node] as usize], &cfg)),
                    )
                    .unwrap();
                    for &n in &path {
                        if is_det[n] { det_hits += 1; } else { stoch_hits += 1; }
                    }
                    seq.extend(path.iter().map(|&c| tokens[c]).chain([bonus]));
                }
                (seq[1] * 16 + seq[2] * 4 + seq[3]) as usize
            })
            .unwrap_or_else(|e| panic!("hybrid placement {placement}: {e}"));
            assert!(det_hits > 1000 && stoch_hits > 1000, "placement {placement}: det {det_hits}, stoch {stoch_hits}");
        }
    }

    #[test]
    fn reject_variable_prefix_truncation_is_unbiased_and_post_draw_truncation_fails_chi2() {
        use crate::qwen4_spec::{DraftPolicy, StepCosts};

        let logits = [0.0f32, 0.0, -1.0, -2.0];
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let want = exact_target(&wide(&logits), &cfg);
        let q_prop = NodeProposal { ids: vec![0, 1, 2, 3], probs: vec![0.65, 0.15, 0.15, 0.05] };
        // Costs where width(&[0.38]) == 1, width(&[0.30]) == 0, width(&[0.30, 0.65]) == 2, width(&[0.30, 0.01]) == 0.
        let policy = DraftPolicy::new(StepCosts { plain: 15.0, draft: 4.0, verify: [19.0, 24.5, 36.0, 45.36] }, true);
        assert_eq!(policy.width(&[0.30]), 0);
        assert_eq!(policy.width(&[0.38]), 1);
        assert_eq!(policy.width(&[0.30, 0.65]), 2);
        assert_eq!(policy.width(&[0.30, 0.01]), 0);

        // (a) POSITIVE: Truncation using pre-draw reach (strictly independent of realized C_j) PASSES chi-square!
        let mut draft_rng = Rng::new(0x1111);
        let mut kept_counts = [0usize; 3];
        check_distribution(&want, DRAWS, 0x2222, |rng| {
            let mut tokens = vec![0u32];
            let mut parents = vec![0u8];
            let mut proposals = vec![q_prop.clone()];
            let mut is_det = vec![false];
            let mut used = Vec::new();
            for _ in 0..2 {
                let tok = draw_without_replacement(&q_prop, &used, &mut draft_rng).unwrap();
                used.push(tok);
                tokens.push(tok);
                parents.push(0);
                proposals.push(q_prop.clone());
                is_det.push(false);
            }
            // Pre-draw reach chosen purely from round index / external state (independent of C_1, C_2).
            let mode = (draft_rng.next_u64() % 3) as usize;
            let pre_reach: &[f32] = match mode {
                0 => &[0.30, 0.01], // width -> 0
                1 => &[0.38, 0.01], // width -> 1
                _ => &[0.38, 0.65], // width -> 2
            };
            let k = policy.width(pre_reach);
            kept_counts[k] += 1;
            tokens.truncate(1 + k);
            parents.truncate(1 + k);
            proposals.truncate(1 + k);
            is_det.truncate(1 + k);
            let (path, bonus) = walk_drafts_reject(
                &tokens,
                Some(&parents),
                &proposals,
                &is_det,
                rng,
                |_| Ok(target_distribution(&logits, &cfg)),
            )
            .unwrap();
            let first_out = path.first().map_or(bonus, |&c| tokens[c]);
            first_out as usize
        })
        .expect("pre-draw variable truncation must be unbiased");
        assert!(kept_counts.iter().all(|&c| c > 10_000), "all truncation widths must be exercised: {kept_counts:?}");

        // (b) NEGATIVE / MUTATION 1: Conditioning truncation on C_1's realized probability q(C_1) FAILS chi-square!
        let mut bad_rng1 = Rng::new(0x3333);
        let err1 = check_distribution(&want, DRAWS, 0x4444, |rng| {
            let c1 = draw_without_replacement(&q_prop, &[], &mut bad_rng1).unwrap();
            let q_c1 = q_prop.probs[c1 as usize]; // BUG: inspecting C_1's own realized probability!
            let k = policy.width(&[q_c1]);
            let mut tokens = vec![0u32, c1];
            let mut parents = vec![0u8, 0];
            let mut proposals = vec![q_prop.clone(), q_prop.clone()];
            let mut is_det = vec![false, false];
            tokens.truncate(1 + k);
            parents.truncate(1 + k);
            proposals.truncate(1 + k);
            is_det.truncate(1 + k);
            let (path, bonus) = walk_drafts_reject(
                &tokens,
                Some(&parents),
                &proposals,
                &is_det,
                rng,
                |_| Ok(target_distribution(&logits, &cfg)),
            )
            .unwrap();
            path.first().map_or(bonus, |&c| tokens[c]) as usize
        })
        .expect_err("conditioning truncation on q(C_1) MUST fail chi-square");
        println!("post-draw q(C_1) truncation bias caught: {err1}");

        // (c) NEGATIVE / MUTATION 2: Conditioning reach[1] (node 2) on C_1 when width() can drop node 1 FAILS chi-square!
        let mut bad_rng2 = Rng::new(0x5555);
        let err2 = check_distribution(&want, DRAWS, 0x6666, |rng| {
            let c1 = draw_without_replacement(&q_prop, &[], &mut bad_rng2).unwrap();
            let c2 = draw_without_replacement(&q_prop, &[c1], &mut bad_rng2).unwrap();
            // reach[0] = 0.30 does not depend on C_1, BUT reach[1] depends on C_1 (e.g. child/sibling reach after C_1)!
            // Because policy.width() inspects all of reach[], reach[1] toggles k between 2 (verify C_1) and 0 (drop C_1)!
            let r2 = if c1 == 0 { 0.65 } else { 0.01 };
            let k = policy.width(&[0.30, r2]);
            let mut tokens = vec![0u32, c1, c2];
            let mut parents = vec![0u8, 0, 0];
            let mut proposals = vec![q_prop.clone(); 3];
            let mut is_det = vec![false; 3];
            tokens.truncate(1 + k);
            parents.truncate(1 + k);
            proposals.truncate(1 + k);
            is_det.truncate(1 + k);
            let (path, bonus) = walk_drafts_reject(
                &tokens,
                Some(&parents),
                &proposals,
                &is_det,
                rng,
                |_| Ok(target_distribution(&logits, &cfg)),
            )
            .unwrap();
            path.first().map_or(bonus, |&c| tokens[c]) as usize
        })
        .expect_err("conditioning later reach[1] on C_1 when global width() can drop C_1 MUST fail chi-square");
        println!("cross-node reach[1](C_1) truncation bias caught: {err2}");
    }

    #[test]
    fn verify_draft_tree_unified_dispatch_respects_spec_reject_flag() {
        let logits = [0.0f32, 0.0, -10.0, -10.0]; // p = [0.5, 0.5, 0, 0]
        let cfg = SampleCfg { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let q_prop = NodeProposal { ids: vec![0, 1], probs: vec![0.5, 0.5] }; // q == p -> 100% accept under rejection!
        let proposals = [q_prop.clone(), q_prop];
        let is_det = [false, false];

        // 1. spec_reject == false: exact identity with plain sample() AND same RNG advancement!
        let mut plain_rng = Rng::new(777);
        let mut spec_rng = Rng::new(777);
        let mut single_hits = 0usize;
        for i in 0..200 {
            let draft = (i % 2) as u32;
            let tokens = [0u32, draft];
            let parents = [0u8, 0];
            let plain_tok = sample(&logits, &cfg, &mut plain_rng);
            let (path, bonus) = verify_draft_tree(
                &tokens,
                Some(&parents),
                Some((&proposals, &is_det)),
                false,
                Some((&cfg, &mut spec_rng)),
                |_| Ok(0),
                |_, c| Ok(target_distribution(&logits, c)),
            )
            .unwrap();
            let first = path.first().map_or(bonus, |&c| tokens[c]);
            assert_eq!(first, plain_tok);
            if path.is_empty() {
                assert_eq!(spec_rng.0, plain_rng.0, "spec_reject=false must preserve RNG state on miss");
            } else {
                single_hits += 1;
                // On hit, a bonus draw consumed one more RNG step.
                let plain_bonus = sample(&logits, &cfg, &mut plain_rng);
                assert_eq!(bonus, plain_bonus);
                assert_eq!(spec_rng.0, plain_rng.0, "spec_reject=false must preserve RNG state on hit");
            }
        }
        assert!(single_hits < 140, "expected ~50% single-draw hits, got {single_hits}");

        // 2. spec_reject == true with q == p: MUST accept 100% of drafts!
        let mut rej_rng = Rng::new(777);
        let mut drng = Rng::new(888);
        let mut rej_hits = 0usize;
        for _ in 0..200 {
            let draft = draw_from_probs(&[0, 1], &[0.5, 0.5], &mut drng);
            let tokens = [0u32, draft];
            let parents = [0u8, 0];
            let (path, _) = verify_draft_tree(
                &tokens,
                Some(&parents),
                Some((&proposals, &is_det)),
                true,
                Some((&cfg, &mut rej_rng)),
                |_| Ok(0),
                |_, c| Ok(target_distribution(&logits, c)),
            )
            .unwrap();
            if !path.is_empty() {
                rej_hits += 1;
            }
        }
        assert_eq!(rej_hits, 200, "with q == p, spec_reject=true must accept 100% of drafts");
    }

    #[test]
    fn sparse_tiles_matches_dense_bit_for_bit() {
        let mut rng = Rng::new(0x5A17_C0DE_2026);
        let tile_cols = 32usize;
        for &vocab in &[1usize, 17, 32, 33, 128, 1000, 4099, 20_000] {
            let n_tiles = vocab.div_ceil(tile_cols);
            for case in 0..16 {
                // Build a subset of surviving tiles in shuffled order, with occasional duplicates and out-of-range IDs.
                // At vocab = 20_000 (625 tiles), case 0 & case 2 (> 256 surviving tiles) exercise the stack-bitset path
                // and contiguous-run coalescing.
                let mut surviving = Vec::new();
                for t in 0..n_tiles {
                    if case == 0 || (case == 2 && t % 2 == 0) || (rng.next_u64() % 5 == 0) {
                        surviving.push(t as u32);
                    }
                }
                if case == 1 {
                    surviving.clear(); // empty surviving tiles edge case
                }
                let mut shuffled = surviving.clone();
                if !shuffled.is_empty() {
                    // Add a duplicate and an OOB tile id on odd cases.
                    if case % 2 == 1 {
                        let dup = shuffled[0];
                        shuffled.push(dup);
                        shuffled.push((n_tiles + 7) as u32);
                    }
                    // Fisher-Yates shuffle so GPU atomic arrival order is completely scrambled.
                    for i in (1..shuffled.len()).rev() {
                        let j = (rng.next_u64() as usize) % (i + 1);
                        shuffled.swap(i, j);
                    }
                }

                // `dense`: `-inf` on non-surviving tiles; `stale`: poisoned `+999.0` on non-surviving tiles
                // to prove sparse scanning NEVER reads rejected tiles!
                let mut dense = vec![f32::NEG_INFINITY; vocab];
                let mut stale = vec![999.0f32; vocab];
                for &t in &surviving {
                    let start = (t as usize) * tile_cols;
                    let end = (start + tile_cols).min(vocab);
                    for i in start..end {
                        // Mix coarse tied values, continuous floats, NaN, +inf, -inf.
                        let v = match (rng.next_u64() % 30) as u32 {
                            0 => f32::NAN,
                            1 => f32::INFINITY,
                            2 => f32::NEG_INFINITY,
                            3..=10 => ((rng.next_u64() % 7) as f32) - 3.0, // heavy ties across tiles!
                            _ => (rng.next_f64() as f32) * 20.0 - 10.0,
                        };
                        dense[i] = v;
                        stale[i] = v;
                    }
                }

                let cfgs = [
                    SampleCfg::greedy(),
                    SampleCfg { temp: 0.7, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
                    SampleCfg { temp: 0.8, top_k: 1, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 },
                    SampleCfg { temp: 0.7, top_k: 20, top_p: 0.95, min_p: 0.05, presence_penalty: 0.0 },
                    SampleCfg { temp: 1.2, top_k: 64, top_p: 0.85, min_p: 0.01, presence_penalty: 0.0 },
                    SampleCfg { temp: 1e-8, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
                ];
                for cfg in &cfgs {
                    let (want_ids, want_probs) = target_distribution(&dense, cfg);
                    let (got_ids, got_probs) =
                        target_distribution_sparse_tiles(&stale, &shuffled, tile_cols, vocab, cfg);
                    assert_eq!(got_ids, want_ids, "ids mismatch vocab={vocab} case={case} cfg={cfg:?}");
                    let got_bits: Vec<u32> = got_probs.iter().map(|v| v.to_bits()).collect();
                    let want_bits: Vec<u32> = want_probs.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(got_bits, want_bits, "probs bits mismatch vocab={vocab} case={case} cfg={cfg:?}");
                    // Also verify pre-sorted zero-copy fast path (`sort_survived_tiles`).
                    let mut presorted = shuffled.clone();
                    let n_u = sort_survived_tiles(&mut presorted);
                    let (ps_ids, ps_probs) =
                        target_distribution_sparse_tiles(&stale, &presorted[..n_u], tile_cols, vocab, cfg);
                    assert_eq!(ps_ids, want_ids);
                    assert_eq!(ps_probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want_bits);

                    let mut r1 = Rng::new(0x1234_5678 ^ (vocab as u64));
                    let mut r2 = r1.clone();
                    for draw_i in 0..8 {
                        let tok_dense = sample(&dense, cfg, &mut r1);
                        let tok_sparse = sample_logits_sparse_tiles(&stale, &shuffled, tile_cols, vocab, cfg, &mut r2);
                        assert_eq!(tok_sparse, tok_dense, "sample mismatch vocab={vocab} case={case} draw={draw_i}");
                        assert_eq!(r2.0, r1.0, "rng mismatch vocab={vocab} case={case} draw={draw_i}");
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_tiles_edge_cases_match_dense() {
        let tile_cols = 32usize;
        let cfg_t = SampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.05, presence_penalty: 0.0 };
        let cfg_g = SampleCfg::greedy();

        // 1. Sentinel / OOB-only tiles, empty tiles, and all-nonfinite rows.
        let stale = vec![999.0f32; 64];
        let all_neginf = vec![f32::NEG_INFINITY; 64];
        for tiles in [&[][..], &[u32::MAX], &[2, u32::MAX]] {
            assert_eq!(target_distribution_sparse_tiles(&stale, tiles, tile_cols, 64, &cfg_t), (vec![], vec![]));
            let mut r1 = Rng::new(9);
            let mut r2 = r1.clone();
            assert_eq!(sample_logits_sparse_tiles(&stale, tiles, tile_cols, 64, &cfg_t, &mut r1), sample(&all_neginf, &cfg_t, &mut r2));
            assert_eq!(r1.0, r2.0);
            assert_eq!(sample_logits_sparse_tiles(&stale, tiles, tile_cols, 64, &cfg_g, &mut r1), sample(&all_neginf, &cfg_g, &mut r2));
        }

        // 2. Tail tile past vocab (vocab = 33, tile 1 has only 1 valid element at index 32; indices 33..64 poisoned).
        let mut stale_tail = vec![999.0f32; 64];
        stale_tail[32] = 4.25;
        let mut dense_tail = vec![f32::NEG_INFINITY; 33];
        dense_tail[32] = 4.25;
        assert_eq!(
            target_distribution_sparse_tiles(&stale_tail, &[1, u32::MAX], tile_cols, 33, &cfg_t),
            target_distribution(&dense_tail, &cfg_t)
        );

        // 3. `sort_survived_tiles` with >256 elements containing tile >= 16384 (bitset fallback) and duplicates.
        let mut big: Vec<u32> = (0..300u32).rev().map(|i| if i == 0 { 20_000 } else { i % 150 }).collect();
        let n = sort_survived_tiles(&mut big);
        assert_eq!(n, 151);
        assert!(big[..n].windows(2).all(|w| w[0] < w[1]));
        assert_eq!(big[n - 1], 20_000);
    }

    #[test]
    fn relax_think_parse_env_and_state_tracking() {
        assert_eq!(RelaxThinkCfg::parse_env(None, None, Some(10), Some(11)), None);
        assert_eq!(RelaxThinkCfg::parse_env(Some("0"), None, Some(10), Some(11)), None);
        assert_eq!(RelaxThinkCfg::parse_env(Some("off"), None, Some(10), Some(11)), None);
        assert_eq!(RelaxThinkCfg::parse_env(Some("1.5"), None, Some(10), Some(11)), None);
        assert_eq!(RelaxThinkCfg::parse_env(Some("0.25"), None, Some(10), None), None);
        let cfg = RelaxThinkCfg::parse_env(Some("0.25"), None, Some(10), Some(11)).unwrap();
        assert!((cfg.alpha - 0.25).abs() < 1e-6);
        assert!((cfg.pmax_tau - 0.75).abs() < 1e-6);
        let cfg2 = RelaxThinkCfg::parse_env(Some("0.30"), Some("0.80"), Some(10), Some(11)).unwrap();
        assert!((cfg2.pmax_tau - 0.80).abs() < 1e-6);

        assert!(!think_state_from_tokens(&[1, 2, 3], Some(10), Some(11)));
        assert!(think_state_from_tokens(&[1, 10, 2, 3], Some(10), Some(11)));
        assert!(!think_state_from_tokens(&[1, 10, 2, 11, 3], Some(10), Some(11)));
        assert!(think_state_from_tokens(&[1, 10, 11, 10, 4], Some(10), Some(11)));
        assert!(!think_state_from_tokens(&[1, 10, 2], Some(10), None));

        assert!(cfg.needs_logits(true, &[1, 2]));
        assert!(cfg.needs_logits(false, &[1, 10, 2]));
        assert!(!cfg.needs_logits(false, &[1, 2, 3]));
    }

    #[test]
    fn relax_think_strict_outside_and_above_tau_and_accepts_inside_think() {
        const THINK_O: u32 = 248_068;
        const THINK_C: u32 = 248_069;
        let relax = RelaxThinkCfg { alpha: 0.25, pmax_tau: 0.75, think_open: THINK_O, think_close: THINK_C };

        let low_conf = (vec![0u32, 1, 2, 3], vec![0.50f32, 0.30, 0.20, 0.0]);
        let high_conf = (vec![0u32, 1], vec![0.85f32, 0.15]);

        // 1. Greedy outside <think>: must reject draft token 1 (strict).
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, 1],
            None,
            None,
            true,
            None,
            Some(relax),
            false,
            |_| Ok(0),
            |_, _| Ok(low_conf.clone()),
        )
        .unwrap();
        assert!(path.is_empty() && bonus == 0);

        // 2. Greedy inside <think> with p_max >= pmax_tau: must reject draft token 1 (strict).
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, 1],
            None,
            None,
            true,
            None,
            Some(relax),
            true,
            |_| Ok(0),
            |_, _| Ok(high_conf.clone()),
        )
        .unwrap();
        assert!(path.is_empty() && bonus == 0);

        // 3. Greedy inside <think> with p_max < pmax_tau: picks highest-p qualifying child (child 2 -> tok 1, p=0.30).
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, 2, 1],
            Some(&[0, 0, 0]),
            None,
            true,
            None,
            Some(relax),
            true,
            |_| Ok(0),
            |_, _| Ok(low_conf.clone()),
        )
        .unwrap();
        assert_eq!(path, vec![2]);
        assert_eq!(bonus, 0);

        // 4. Mid-tree </think> transition: node 1 is </think>, node 2 is draft tok 1 -> MUST BE STRICT!
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, THINK_C, 1],
            None,
            None,
            true,
            None,
            Some(relax),
            true,
            |node| Ok(if node == 0 { THINK_C } else { 0 }),
            |_, _| Ok(low_conf.clone()),
        )
        .unwrap();
        assert_eq!(path, vec![1], "must stop immediately after </think> instead of relaxing node 2");
        assert_eq!(bonus, 0);

        // 5. Mid-tree <think> transition: node 1 is <think>, node 2 is draft tok 1 -> CAN RELAX!
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, THINK_O, 1],
            None,
            None,
            true,
            None,
            Some(relax),
            false,
            |node| Ok(if node == 0 { THINK_O } else { 0 }),
            |_, _| Ok(low_conf.clone()),
        )
        .unwrap();
        assert_eq!(path, vec![1, 2], "after accepting <think> strictly, node 2 inside <think> should relax");
        assert_eq!(bonus, 0);

        // 6. Sampled spec_reject inside <think>: accepts qualifying draft even when rejection would reject.
        let cfg = SampleCfg { temp: 1.0, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let q_prop = NodeProposal { ids: vec![1], probs: vec![1.0] };
        let props = [q_prop.clone(), q_prop];
        let is_det = [false, false];
        let mut rng = Rng::new(12345);
        for _ in 0..50 {
            let (path, _) = verify_draft_tree_relaxed(
                &[99, 1],
                None,
                Some((&props, &is_det)),
                true,
                Some((&cfg, &mut rng)),
                Some(relax),
                true,
                |_| Ok(0),
                |_, _| Ok(low_conf.clone()),
            )
            .unwrap();
            assert_eq!(path, vec![1], "sampled spec_reject inside <think> must relax-accept qualifying draft");
        }
    }

    #[test]
    fn relax_think_never_relaxes_think_close() {
        const THINK_O: u32 = 248_068;
        const THINK_C: u32 = 248_069;
        let relax = RelaxThinkCfg { alpha: 0.25, pmax_tau: 0.75, think_open: THINK_O, think_close: THINK_C };

        // Inside <think>, draft child `</think>` with p=0.20 (while argmax tok 0 has p=0.50)
        // must NOT be prematurely relax-accepted; only strict target selection may close `<think>`.
        let dist_with_close = (vec![0u32, THINK_C, 2], vec![0.50f32, 0.20, 0.30]);
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, THINK_C],
            None,
            None,
            true,
            None,
            Some(relax),
            true,
            |_| Ok(0),
            |_, _| Ok(dist_with_close.clone()),
        )
        .unwrap();
        assert!(path.is_empty() && bonus == 0, "must never relax-accept </think>, got path={path:?} bonus={bonus}");
    }

    #[test]
    fn relax_think_rejects_invalid_cfg_and_out_of_vocab() {
        const THINK_O: u32 = 248_068;
        const THINK_C: u32 = 248_069;
        let low_conf = (vec![0u32, 1, 2], vec![0.50f32, 0.30, 0.20]);
        let high_conf = (vec![0u32, 1], vec![0.99f32, 0.01]);

        let bad_alpha_zero = RelaxThinkCfg { alpha: 0.0, pmax_tau: 0.75, think_open: THINK_O, think_close: THINK_C };
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, 999_999],
            None,
            None,
            true,
            None,
            Some(bad_alpha_zero),
            true,
            |_| Ok(0),
            |_, _| Ok(low_conf.clone()),
        )
        .unwrap();
        assert!(path.is_empty() && bonus == 0, "alpha=0 must not accept out-of-vocab token, got path={path:?}");

        let bad_nan_tau = RelaxThinkCfg { alpha: 0.25, pmax_tau: f32::NAN, think_open: THINK_O, think_close: THINK_C };
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, 1],
            None,
            None,
            true,
            None,
            Some(bad_nan_tau),
            true,
            |_| Ok(0),
            |_, _| Ok(high_conf.clone()),
        )
        .unwrap();
        assert!(path.is_empty() && bonus == 0, "NaN pmax_tau must not bypass p_max gate, got path={path:?}");

        assert_eq!(RelaxThinkCfg::parse_env(Some("0.25"), None, Some(10), Some(10)), None);
        assert!(!think_state_from_tokens(&[1, 10, 2], Some(10), Some(10)));
    }

    #[test]
    fn relax_think_normalizes_target_probs() {
        const THINK_O: u32 = 248_068;
        const THINK_C: u32 = 248_069;
        let relax = RelaxThinkCfg { alpha: 0.25, pmax_tau: 0.75, think_open: THINK_O, think_close: THINK_C };

        // Unnormalized target_dist with true p_max = 0.25 / 0.32 = 0.78125 >= 0.75 (while 0.07 >= 0.25 * 0.25)
        // must NOT relax because the true normalized p_max exceeds pmax_tau.
        let unnorm_high = (vec![0u32, 1], vec![0.25f32, 0.07]);
        let (path, bonus) = verify_draft_tree_relaxed(
            &[99, 1],
            None,
            None,
            true,
            None,
            Some(relax),
            true,
            |_| Ok(0),
            |_, _| Ok(unnorm_high.clone()),
        )
        .unwrap();
        assert!(path.is_empty() && bonus == 0, "unnormalized high-confidence dist (true p_max=0.781) must stay strict, got path={path:?}");
    }

    #[test]
    fn relax_think_needs_logits_skips_anchor_only_and_leaf_think_open() {
        const THINK_O: u32 = 248_068;
        const THINK_C: u32 = 248_069;
        let relax = RelaxThinkCfg { alpha: 0.25, pmax_tau: 0.75, think_open: THINK_O, think_close: THINK_C };

        assert!(!relax.needs_logits(true, &[99]), "anchor-only tree has no drafts to relax");
        assert!(!relax.needs_logits(false, &[99, THINK_O]), "leaf <think> has no child to relax");
        assert!(!relax.needs_logits(false, &[THINK_O, 1]), "root token does not flip in_think");
        assert!(relax.needs_logits(false, &[99, THINK_O, 1]));
        assert!(relax.needs_logits(true, &[99, 1]));
    }

    #[test]
    fn relax_think_preserves_rng_and_strict_parity_outside_think_and_above_tau() {
        const THINK_O: u32 = 248_068;
        const THINK_C: u32 = 248_069;
        let relax = RelaxThinkCfg { alpha: 0.25, pmax_tau: 0.75, think_open: THINK_O, think_close: THINK_C };
        let cfg = SampleCfg { temp: 1.0, top_k: 40, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
        let low_conf = (vec![0u32, 1, 2, 3], vec![0.50f32, 0.30, 0.15, 0.05]);
        let high_conf = (vec![0u32, 1, 2], vec![0.80f32, 0.15, 0.05]);
        let q_prop = NodeProposal { ids: vec![1, 2], probs: vec![0.6, 0.4] };
        let props = [q_prop.clone(), q_prop.clone(), q_prop];
        let is_det = [false, false, false];
        let tokens = [99u32, 1, 2];
        let parents = [0u8, 0, 0];

        // Outside <think> (in_think=false) AND inside <think> with p_max >= pmax_tau:
        // both spec_reject and naive sampled paths must be bit-for-bit identical (path, bonus, AND rng) to relax=None.
        for (in_think, dist) in [(false, &low_conf), (true, &high_conf)] {
            for spec_reject in [false, true] {
                for seed in 1u64..=32 {
                    let mut rng_a = Rng::new(seed);
                    let mut rng_b = Rng::new(seed);
                    let a = verify_draft_tree(
                        &tokens,
                        Some(&parents),
                        Some((&props, &is_det)),
                        spec_reject,
                        Some((&cfg, &mut rng_a)),
                        |_| Ok(0),
                        |_, _| Ok(dist.clone()),
                    )
                    .unwrap();
                    let b = verify_draft_tree_relaxed(
                        &tokens,
                        Some(&parents),
                        Some((&props, &is_det)),
                        spec_reject,
                        Some((&cfg, &mut rng_b)),
                        Some(relax),
                        in_think,
                        |_| Ok(0),
                        |_, _| Ok(dist.clone()),
                    )
                    .unwrap();
                    assert_eq!(a, b, "parity mismatch (in_think={in_think}, spec_reject={spec_reject}, seed={seed})");
                    assert_eq!(rng_a.next_u64(), rng_b.next_u64(), "RNG diverged (in_think={in_think}, spec_reject={spec_reject}, seed={seed})");
                }
            }
        }

        // state_after & parse_env edge cases (NaN, inf, negative, >1.0, pmax fallback).
        assert_eq!(RelaxThinkCfg::parse_env(Some("NaN"), None, Some(10), Some(11)), None);
        assert_eq!(RelaxThinkCfg::parse_env(Some("inf"), None, Some(10), Some(11)), None);
        assert_eq!(RelaxThinkCfg::parse_env(Some("-0.25"), None, Some(10), Some(11)), None);
        assert_eq!(RelaxThinkCfg::parse_env(Some("0.0"), None, Some(10), Some(11)), None);
        let fb = RelaxThinkCfg::parse_env(Some("0.25"), Some("NaN"), Some(10), Some(11)).unwrap();
        assert!((fb.pmax_tau - 0.75).abs() < 1e-6);
        assert!(relax.state_after(&[1, THINK_O], 2));
        assert!(!relax.state_after(&[1, THINK_O], THINK_C));
        assert!(relax.state_after(&[1, 2], THINK_O));
        assert!(!relax.state_after(&[1, THINK_O, THINK_C], 2));
    }

    #[test]
    fn sample_from_top_k_matches_sample_exact() {
        let mut logits = vec![-10.0f32; 500];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i as f32) * 0.31).sin() * 4.0;
        }
        // Inject exact tie, NaN, and -inf
        logits[17] = 5.5;
        logits[42] = 5.5;
        logits[99] = f32::NAN;
        logits[100] = f32::NEG_INFINITY;

        let mut sorted: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (v, i as u32))
            .collect();
        sorted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        sorted.truncate(MAX_K);

        let cfgs = [
            SampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 0.7, top_k: 16, top_p: 0.85, min_p: 0.05, presence_penalty: 0.0 },
            SampleCfg { temp: 1.3, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
        ];
        for cfg in &cfgs {
            let mut rng_a = Rng::new(0xDEAD_BEEF);
            let mut rng_b = Rng::new(0xDEAD_BEEF);
            for _ in 0..64 {
                let ta = sample(&logits, cfg, &mut rng_a);
                let tb = sample_from_top_k(&sorted, cfg, &mut rng_b);
                assert_eq!(ta, tb, "mismatch for cfg={cfg:?}");
                assert_eq!(rng_a.0, rng_b.0, "RNG drift for cfg={cfg:?}");
            }
        }
    }
    #[test]
    fn presence_penalty_matches_mutated_logits_for_positive_negative_and_greedy() {
        let mut rng_gen = Rng::new(0xC0FFEE);
        let vocab = 1024usize;
        let mut logits: Vec<f32> = (0..vocab)
            .map(|_| (rng_gen.next_f64() as f32) * 10.0 - 5.0)
            .collect();
        logits[10] = 4.5;
        logits[200] = 4.5;
        logits[500] = 4.5;
        logits[33] = f32::NAN;
        logits[77] = f32::NEG_INFINITY;

        let seen_list = [10u32, 200, 10, 42, 700, 999, 33, 500];
        for pen in [0.0f32, 1.5, 2.0, -1.5, -2.0] {
            let mut pp = PresencePenalty::new(pen, vocab);
            for &t in &seen_list {
                pp.record(t);
            }
            let mut mutated = logits.clone();
            pp.apply_f32(&mut mutated);
            assert!((mutated[10] - (logits[10] - pen)).abs() < 1e-6);

            let cfgs = [
                SampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: pen },
                SampleCfg { temp: 0.7, top_k: 20, top_p: 0.95, min_p: 0.05, presence_penalty: pen },
                SampleCfg { temp: 1.0, top_k: 0, top_p: 0.9, min_p: 0.0, presence_penalty: pen },
                SampleCfg { temp: 1.2, top_k: 64, top_p: 1.0, min_p: 0.01, presence_penalty: pen },
            ];
            for cfg in &cfgs {
                let (ids_got, probs_got) = target_distribution_penalized(&logits, cfg, &pp);
                let mut ref_cfg = cfg.clone();
                ref_cfg.presence_penalty = 0.0;
                if cfg.temp <= 0.0 {
                    assert_eq!(ids_got, vec![argmax(&mutated)], "greedy mismatch pen={pen}");
                } else {
                    let (ids_ref, probs_ref) = target_distribution(&mutated, &ref_cfg);
                    assert_eq!(ids_got, ids_ref, "ids mismatch pen={pen} cfg={cfg:?}");
                    assert_eq!(probs_got, probs_ref, "probs mismatch pen={pen} cfg={cfg:?}");
                }
                for seed in [1u64, 42, 999] {
                    let mut r1 = Rng::new(seed);
                    let mut r2 = Rng::new(seed);
                    assert_eq!(
                        sample_penalized(&logits, cfg, &mut r1, &pp),
                        sample(&mutated, &ref_cfg, &mut r2),
                        "draw mismatch pen={pen} cfg={cfg:?} seed={seed}"
                    );
                }
            }

            let f16s: Vec<u16> = logits.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
            let mut f16_mut: Vec<f32> = f16s.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
            pp.apply_f32(&mut f16_mut);
            let cfg_f16 = SampleCfg { temp: 0.8, top_k: 16, top_p: 0.9, min_p: 0.0, presence_penalty: pen };
            let mut r1 = Rng::new(77);
            let mut r2 = Rng::new(77);
            assert_eq!(
                sample_f16_penalized(&f16s, &cfg_f16, &mut r1, &pp),
                sample(&f16_mut, &SampleCfg { presence_penalty: 0.0, ..cfg_f16 }, &mut r2),
            );
        }
    }

    #[test]
    fn presence_penalty_breaks_greedy_repetition_loop() {
        let logits = [1.0f32, 5.0, 4.2, 3.0];
        let cfg = SampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 1.5 };
        let mut pp = PresencePenalty::new(cfg.presence_penalty, logits.len());
        let mut rng = Rng::new(1);
        let t0 = sample_penalized(&logits, &cfg, &mut rng, &pp);
        assert_eq!(t0, 1);
        pp.record(t0);
        let t1 = sample_penalized(&logits, &cfg, &mut rng, &pp);
        assert_eq!(t1, 2);
        pp.record(t1);
        let t2 = sample_penalized(&logits, &cfg, &mut rng, &pp);
        assert_eq!(t2, 1);
    }

    #[test]
    fn sample_gumbel_matches_distribution_and_top_k_exact() {
        let mut logits = vec![-10.0f32; 256];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i as f32) * 0.27).sin() * 3.5;
        }
        logits[5] = 4.2;
        logits[19] = 4.2;
        logits[77] = f32::NAN;

        let mut sorted: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (v, i as u32))
            .collect();
        sorted.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        sorted.truncate(MAX_K);

        let cfgs = [
            SampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 },
            SampleCfg { temp: 0.7, top_k: 16, top_p: 0.85, min_p: 0.05, presence_penalty: 0.0 },
        ];
        for cfg in &cfgs {
            let mut rng_a = Rng::new(0xCAFE_BABE);
            let mut rng_b = Rng::new(0xCAFE_BABE);
            for _ in 0..64 {
                let ta = sample_gumbel(&logits, cfg, &mut rng_a);
                let tb = sample_gumbel_from_top_k(&sorted, cfg, &mut rng_b);
                assert_eq!(ta, tb, "gumbel full vs top_k mismatch for cfg={cfg:?}");
                assert_eq!(rng_a.0, rng_b.0, "gumbel RNG drift for cfg={cfg:?}");
            }
        }

        // Exact categorical distribution check over 120k trials (total variation < 0.008).
        let small = [2.4f32, 2.0, 1.4, 0.7, -0.3, -1.2];
        let cfg = SampleCfg { temp: 1.0, top_k: 64, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        let (ids, probs) = target_distribution(&small, &cfg);
        let mut counts = vec![0usize; small.len()];
        let trials = 120_000usize;
        let mut rng = Rng::new(1234567);
        for _ in 0..trials {
            let t = sample_gumbel(&small, &cfg, &mut rng) as usize;
            counts[t] += 1;
        }
        let mut expected = vec![0.0f64; small.len()];
        for (&id, &p) in ids.iter().zip(&probs) {
            expected[id as usize] = f64::from(p);
        }
        let tv: f64 = counts
            .iter()
            .zip(&expected)
            .map(|(&c, &e)| ((c as f64 / trials as f64) - e).abs())
            .sum::<f64>()
            * 0.5;
        assert!(tv < 0.008, "Gumbel-Max TV distance {tv:.5} exceeded 0.008 (counts={counts:?}, expected={expected:?})");
    }

    #[test]
    fn verify_draft_token_f32_matches_target_distribution() {
        let target_logits = [2.2f32, 1.8, 1.2, 0.7, 0.0, -0.8, -2.5, -5.0];
        let cases = [
            // Mismatched draft distribution with overlapping nucleus
            ([0.5f32, 2.5, 1.5, 0.2, 1.1, -0.5, -1.0, -3.0], SampleCfg { temp: 0.9, top_k: 6, top_p: 0.92, min_p: 0.0, presence_penalty: 0.0 }),
            // Draft favors low-probability / min_p-filtered tokens
            ([-3.0f32, -2.0, -1.0, 0.0, 1.0, 2.0, 2.5, 3.0], SampleCfg { temp: 1.0, top_k: 0, top_p: 0.95, min_p: 0.1, presence_penalty: 0.0 }),
            // Disjoint support between draft and target
            ([-10.0f32, -10.0, -10.0, -10.0, -10.0, -10.0, 2.0, 2.5], SampleCfg { temp: 0.8, top_k: 4, top_p: 0.9, min_p: 0.0, presence_penalty: 0.0 }),
        ];
        let trials = 100_000usize;
        for (ci, (draft_logits, cfg)) in cases.iter().enumerate() {
            let (t_ids, t_probs) = target_distribution(&target_logits, cfg);
            let mut target_pdf = [0.0f64; 8];
            for (&id, &p) in t_ids.iter().zip(&t_probs) {
                target_pdf[id as usize] = f64::from(p);
            }
            let (d_ids, d_probs) = target_distribution(draft_logits, cfg);
            let mut counts = [0usize; 8];
            let mut rng = Rng::new(0xD042_0001u64 + ci as u64);
            for _ in 0..trials {
                let dtok = draw_from_probs(&d_ids, &d_probs, &mut rng);
                let (_, tok) = verify_draft_token_f32(&target_logits, dtok, &d_ids, &d_probs, cfg, &mut rng);
                counts[tok as usize] += 1;
            }
            let tvd: f64 = (0..8)
                .map(|i| (counts[i] as f64 / trials as f64 - target_pdf[i]).abs())
                .sum::<f64>()
                * 0.5;
            assert!(
                tvd < 0.01,
                "case {ci}: empirical TVD {tvd:.5} too large ({counts:?} vs {target_pdf:?})"
            );
        }
    }
}
