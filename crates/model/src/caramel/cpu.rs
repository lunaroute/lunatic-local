//! CPU take generation: the flow-matching loop and autoregressive steps of `caramel.py`'s
//! `_patches` / `_patches_batch`, with seeded (or injected) noise and the batch stop rules.

use crate::caramel::{
    config::Plan,
    model::CaramelModel,
    tables::{self, FlowSchedule},
};
use anyhow::{bail, Context, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One synthesis request (see the design spec, "API surface").
#[derive(Clone, Debug)]
pub struct CaramelRequest {
    pub text_ids: Vec<u32>,
    pub voice: usize,
    pub seed: u64,
    pub steps: usize,
    pub best_of: usize,
    pub schedule: String,
    /// Patch cap; `0` selects the model's automatic cap.
    pub max_patches: usize,
    pub chunk_frames: usize,
    pub deadline: Option<Duration>,
    pub cancel: Option<Arc<AtomicBool>>,
}

/// One generated take: patches `[T][4*64]` (4 frames of 64 features per patch).
#[derive(Clone, Debug)]
pub struct Take {
    pub patches: Vec<f32>,
    pub stopped: bool,
    /// Stop-head logits seen before each patch was accepted (`[continue, stop]`).
    pub stop_logits: Vec<[f32; 2]>,
}

/// xorshift64* + Box–Muller standard normals (deterministic per seed).
pub struct CaramelRng(u64);

impl CaramelRng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
    }

    pub fn normal(&mut self) -> f32 {
        // Box–Muller; u1 is kept off zero.
        let (u1, u2) = (self.uniform().max(1e-7), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }

    pub fn noise_for(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.normal()).collect()
    }
}

/// Per-take noise `[cap][4*64]`: `injected` when given (fixtures), else drawn from `seed + k`.
pub fn inject_or_draw_noise(seed: u64, best_of: usize, cap: usize, injected: Option<&[Vec<f32>]>) -> Vec<Vec<f32>> {
    match injected {
        Some(v) => v.to_vec(),
        None => (0..best_of)
            .map(|k| CaramelRng::new(seed.wrapping_add(k as u64)).noise_for(cap * 256))
            .collect(),
    }
}

/// How many patches a batch generates before stopping all takes: every take stops at its own
/// end; once at least `(b + 1) / 2` takes have finished, the rest are cut at
/// `min(cap, median(finished) * 1.35 + 4)`; the cap always applies.
pub fn batch_patch_budget(finished: &[Option<usize>], cap: usize, b: usize) -> usize {
    let lens: Vec<usize> = finished.iter().flatten().copied().collect();
    if b <= 1 {
        return lens.first().copied().unwrap_or(cap);
    }
    if lens.len() >= (b + 1) / 2 && !lens.is_empty() {
        let mut sorted = lens.clone();
        sorted.sort_unstable();
        let median = if sorted.len() % 2 == 1 {
            sorted[sorted.len() / 2] as f64
        } else {
            (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) as f64 / 2.0
        };
        return ((median * 1.35 + 4.0) as usize).min(cap);
    }
    cap
}

/// Generate `best_of` takes for a request. Takes run one after another (the reference batches
/// them; each row is independent) and the batch stop rule is applied afterwards.
#[allow(clippy::too_many_arguments)]
pub fn run_takes(
    m: &CaramelModel<'_>,
    text_ids: &[u32],
    voice: usize,
    noise: &[Vec<f32>],
    steps: usize,
    schedule: &str,
    max_patches: usize,
    deadline: Option<Instant>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Take>> {
    let cfg = m.cfg;
    let ref_len = m.voice_len(voice)?;
    let plan = Plan::for_request(text_ids.len(), ref_len, max_patches, cfg.max_length)?;
    let sched: FlowSchedule = tables::guidance_schedule(steps, schedule)?;
    let t_embs = m.time_table(steps, schedule)?;
    let prefix = m.prefill(text_ids, voice)?;
    let best_of = noise.len().max(1);
    let mut finished: Vec<Option<usize>> = vec![None; best_of];
    let mut raw: Vec<(Vec<Vec<f32>>, Vec<[f32; 2]>)> = Vec::with_capacity(best_of);
    for (k, nk) in noise.iter().enumerate() {
        let mut st = prefix.clone();
        let mut patches: Vec<Vec<f32>> = Vec::new();
        let mut stop_trace: Vec<[f32; 2]> = Vec::new();
        let mut cond = m.cond_projection(&vec![0.0; 256])?;
        let mut mu = m.mu(&st.lm_h, &st.res_h)?;
        let mu_zero = vec![0.0; mu.len()];
        for i in 0..plan.cap {
            check_cancelled(cancel, deadline)?;
            if nk.len() < (i + 1) * 256 {
                bail!("noise for take {k} holds only {} patches, need {}", nk.len() / 256, i + 1);
            }
            let mut x = nk[i * 256..(i + 1) * 256].to_vec();
            for j in sched.zero..steps {
                let pos = m.velocity(&x, &mu, &t_embs[j], &cond)?;
                let neg = m.velocity(&x, &mu_zero, &t_embs[j], &cond)?;
                let (pn, nn): (f32, f32) = pos.iter().zip(&neg).map(|(p, n)| (p * n, n * n)).fold((0.0, 0.0), |(a, b), (p, n)| (a + p, b + n));
                let stt = pn / (nn + 1e-8);
                let w = sched.ws[j];
                let dt = sched.dts[j];
                for t in 0..256 {
                    let base = neg[t] * stt;
                    let guided = base + w * (pos[t] - base);
                    x[t] -= dt * guided;
                }
            }
            let out = m.ar_step(&mut st, &x, plan.prefix_len + i)?;
            stop_trace.push([out.stop_logits[0], out.stop_logits[1]]);
            st.lm_h = out.lm_h.clone();
            st.res_h = out.res_h.clone();
            mu = m.mu(&st.lm_h, &st.res_h)?;
            cond = m.cond_projection(&x)?;
            patches.push(x);
            let stop = out.stop_logits[1] > out.stop_logits[0];
            if i > 2 && stop {
                finished[k] = Some(i + 1);
                break;
            }
        }
        raw.push((patches, stop_trace));
    }
    let budget = batch_patch_budget(&finished, plan.cap, best_of);
    Ok(raw
        .into_iter()
        .enumerate()
        .map(|(k, (mut p, stop_trace))| {
            p.truncate(finished[k].unwrap_or(budget).min(budget));
            Take { patches: p.into_iter().flatten().collect(), stopped: finished[k].is_some(), stop_logits: stop_trace }
        })
        .collect())
}

fn check_cancelled(cancel: Option<&AtomicBool>, deadline: Option<Instant>) -> Result<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        bail!("cancelled");
    }
    if deadline.is_some_and(|d| Instant::now() >= d) {
        bail!("deadline exceeded");
    }
    Ok(())
}

impl Plan {
    /// Plan for a request with the model's automatic cap when `max_patches == 0`.
    pub fn for_request(text_len: usize, ref_len: usize, max_patches: usize, max_length: usize) -> Result<Self> {
        crate::caramel::config::plan(text_len, ref_len, max_patches, max_length).with_context(|| "Caramel-2 request does not fit")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_matches_reference_shape() {
        let n = CaramelRng::new(1).noise_for(100_000);
        let mean = n.iter().sum::<f32>() / n.len() as f32;
        let var = n.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n.len() as f32;
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02, "mean {mean} var {var}");
    }
}
