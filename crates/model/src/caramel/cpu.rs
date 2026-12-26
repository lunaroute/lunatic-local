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

/// Stage timings of one [`run_takes_timed`] call (milliseconds).
#[derive(Debug, Default, Clone, Copy)]
pub struct TakeTiming {
    pub prefill_ms: f64,
    pub flow_ms: f64,
    pub lm_ms: f64,
}

/// Generate `best_of` takes for a request. Takes run one after another (the reference batches
/// them; each row is independent) and the batch stop rule is applied afterwards.
#[allow(clippy::too_many_arguments)]
pub fn run_takes(
    m: &CaramelModel,
    text_ids: &[u32],
    voice: usize,
    noise: &[Vec<f32>],
    steps: usize,
    schedule: &str,
    max_patches: usize,
    deadline: Option<Instant>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<Take>> {
    Ok(run_takes_timed(m, text_ids, voice, noise, steps, schedule, max_patches, deadline, cancel)?.0)
}

/// [`run_takes`] with stage timings.
#[allow(clippy::too_many_arguments)]
pub fn run_takes_timed(
    m: &CaramelModel,
    text_ids: &[u32],
    voice: usize,
    noise: &[Vec<f32>],
    steps: usize,
    schedule: &str,
    max_patches: usize,
    deadline: Option<Instant>,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<Take>, TakeTiming)> {
    let cfg = m.cfg();
    let mut timing = TakeTiming::default();
    let t = Instant::now();
    let ref_len = m.voice_len(voice)?;
    let plan = Plan::for_request(text_ids.len(), ref_len, max_patches, cfg.max_length)?;
    anyhow::ensure!((2..=64).contains(&steps), "steps must be in 2..=64, got {steps}");
    anyhow::ensure!(plan.cap <= 4096, "patch cap {} exceeds 4096", plan.cap);
    let sched: FlowSchedule = tables::guidance_schedule(steps, schedule)?;
    let t_embs = m.time_table(steps, schedule)?;
    let prefix = m.prefill_with_cap(text_ids, voice, max_patches)?;
    timing.prefill_ms = t.elapsed().as_secs_f64() * 1e3;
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
        let take_cap = batch_patch_budget(&finished, plan.cap, best_of);
        for i in 0..take_cap {
            check_cancelled(cancel, deadline)?;
            if nk.len() < (i + 1) * 256 {
                bail!("noise for take {k} holds only {} patches, need {}", nk.len() / 256, i + 1);
            }
            let mut x = nk[i * 256..(i + 1) * 256].to_vec();
            let tf = Instant::now();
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
            timing.flow_ms += tf.elapsed().as_secs_f64() * 1e3;
            let tl = Instant::now();
            let out = m.ar_step(&mut st, &x, plan.prefix_len + i)?;
            timing.lm_ms += tl.elapsed().as_secs_f64() * 1e3;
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
    Ok((
        raw.into_iter()
            .enumerate()
            .map(|(k, (mut p, stop_trace))| {
                p.truncate(finished[k].unwrap_or(budget));
                Take { patches: p.into_iter().flatten().collect(), stopped: finished[k].is_some(), stop_logits: stop_trace }
            })
            .collect(),
        timing,
    ))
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

/// Where a synthesis ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaramelStop {
    /// The model's stop head fired.
    Eos,
    /// The patch cap was reached first.
    MaxPatches,
    /// The cancel flag was set.
    Cancelled,
    /// The wall-clock deadline passed.
    Deadline,
    /// A streaming consumer returned `Ok(false)`.
    ConsumerClosed,
}

#[derive(Debug, Clone, Default)]
pub struct CaramelTiming {
    pub prep_ms: f64,
    pub prefill_ms: f64,
    pub flow_ms: f64,
    pub lm_ms: f64,
    pub vocoder_ms: f64,
    pub score_ms: f64,
    pub master_ms: f64,
    pub ttfa_ms: f64,
}

/// One synthesis result. `pcm` is 48 kHz mono; streamed results deliver audio through the
/// callback instead and leave `pcm` empty.
#[derive(Debug, Clone)]
pub struct CaramelResult {
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
    pub timing: CaramelTiming,
    /// Winning take of a buffered request (`None` for a single take).
    pub best: Option<usize>,
    pub patches: usize,
    pub stop: CaramelStop,
}

/// A finished take with its decoded, unmastered waveform.
#[derive(Debug, Clone)]
pub struct DecodedTake {
    pub patches: Vec<f32>,
    pub stopped: bool,
    pub wav: Vec<f32>,
}

/// The CPU engine: the parity oracle and the `--cpu` fallback.
pub struct CaramelCpu {
    weights: std::sync::Arc<crate::caramel::weights::CaramelWeights>,
    model: CaramelModel,
    vocoder: crate::caramel::vocoder::Vocoder,
    tokenizer: crate::caramel::tokenize::CaramelTokenizer,
    ffmpeg: Option<std::path::PathBuf>,
    ref_vecs: Vec<Vec<f64>>,
}

impl CaramelCpu {
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        let weights = std::sync::Arc::new(crate::caramel::weights::CaramelWeights::open(dir)?);
        let model = CaramelModel::new(std::sync::Arc::clone(&weights));
        let vocoder = crate::caramel::vocoder::Vocoder::load(&weights)?;
        let tokenizer = crate::caramel::tokenize::CaramelTokenizer::from_dir(dir)?;
        let mut ref_vecs = Vec::new();
        for v in 0..crate::caramel::CARAMEL_VOICES.len() {
            ref_vecs.push(crate::caramel::score::reference_vector(&weights.voice_tensor(v, "vec")?.as_f32()?));
        }
        Ok(Self { weights, model, vocoder, tokenizer, ffmpeg: crate::caramel::master::find_ffmpeg(), ref_vecs })
    }

    /// Text to token ids for a tone (BOS, chunks, pause tags, `AUDIO_START`).
    pub fn encode(&self, text: &str, tone: &str) -> Result<Vec<u32>> {
        crate::caramel::encode_text(&self.tokenizer, text, tone)
    }

    /// Buffered synthesis: `best_of` takes, scored, the winner vocoded and mastered to −16 LUFS.
    pub fn generate(&mut self, req: &CaramelRequest) -> Result<CaramelResult> {
        let (takes, decoded, mut timing, best) = self.generate_inner(req)?;
        let t = Instant::now();
        let pcm = crate::caramel::master::master_audio(&decoded[best].wav, 48_000, crate::caramel::master::TARGET_LUFS, self.ffmpeg.as_deref());
        timing.master_ms = t.elapsed().as_secs_f64() * 1e3;
        let patches = decoded[best].patches.len() / 256;
        Ok(CaramelResult { pcm, sample_rate: 48_000, timing, best: (takes.len() > 1).then_some(best), patches, stop: stop_of(&takes[best], patches, req) })
    }

    /// Like [`Self::generate`] but the winner's unmastered vocoder output is returned as `pcm`.
    pub fn generate_unmastered(&mut self, req: &CaramelRequest) -> Result<CaramelResult> {
        let (takes, decoded, timing, best) = self.generate_inner(req)?;
        let patches = decoded[best].patches.len() / 256;
        Ok(CaramelResult { pcm: decoded[best].wav.clone(), sample_rate: 48_000, timing, best: (takes.len() > 1).then_some(best), patches, stop: stop_of(&takes[best], patches, req) })
    }

    fn generate_inner(&mut self, req: &CaramelRequest) -> Result<(Vec<Take>, Vec<DecodedTake>, CaramelTiming, usize)> {
        let (_, noise) = self.noise_for(req, req.best_of.clamp(1, 4))?;
        let deadline = req.deadline.map(|d| Instant::now() + d);
        let (takes, tt) = run_takes_timed(&self.model, &req.text_ids, req.voice, &noise, req.steps, &req.schedule, req.max_patches, deadline, req.cancel.as_deref())?;
        let t = Instant::now();
        let decoded: Vec<DecodedTake> = takes
            .iter()
            .map(|tk| Ok(DecodedTake { patches: tk.patches.clone(), stopped: tk.stopped, wav: self.vocoder.decode(&tk.patches, None)? }))
            .collect::<Result<_>>()?;
        let vocoder_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let cands: Vec<crate::caramel::score::ScoreCandidate> = decoded.iter().map(|d| crate::caramel::score::ScoreCandidate { patches: &d.patches, wav: &d.wav, stopped: d.stopped }).collect();
        let best = crate::caramel::score::score_candidates(&cands, &self.ref_vecs[req.voice], 48_000)?;
        let score_ms = t.elapsed().as_secs_f64() * 1e3;
        let timing = CaramelTiming {
            prep_ms: tt.prefill_ms,
            prefill_ms: tt.prefill_ms,
            flow_ms: tt.flow_ms,
            lm_ms: tt.lm_ms,
            vocoder_ms,
            score_ms,
            master_ms: 0.0,
            ttfa_ms: 0.0,
        };
        Ok((takes, decoded, timing, best))
    }

    /// Streaming synthesis: one take, unmastered vocoder output in whole-patch chunks of
    /// `chunk_frames` (at least one patch) through `on_chunk`; `Ok(false)` stops early.
    pub fn stream<F: FnMut(&[f32]) -> Result<bool>>(&mut self, req: &CaramelRequest, mut on_chunk: F) -> Result<CaramelResult> {
        let start = Instant::now();
        let one = CaramelRequest { best_of: 1, steps: if req.steps == 0 { 7 } else { req.steps }, ..req.clone() };
        let (_, noise) = self.noise_for(&one, 1)?;
        let deadline = one.deadline.map(|d| Instant::now() + d);
        let (takes, tt) = match run_takes_timed(&self.model, &one.text_ids, one.voice, &noise, one.steps, &one.schedule, one.max_patches, deadline, one.cancel.as_deref()) {
            Ok(v) => v,
            Err(e) if e.to_string() == "cancelled" => return Ok(self.early_stop(CaramelStop::Cancelled, start)),
            Err(e) if e.to_string() == "deadline exceeded" => return Ok(self.early_stop(CaramelStop::Deadline, start)),
            Err(e) => return Err(e),
        };
        let take = &takes[0];
        let patches = take.patches.len() / 256;
        let per_chunk = (one.chunk_frames.max(4) / 4).min(patches.max(1)); // patches per chunk
        let mut state = crate::caramel::vocoder::VocoderState::new(&self.vocoder.weights);
        let mut vocoder_ms = 0.0;
        let mut ttfa_ms = 0.0;
        let mut sent = 0;
        let mut stop = stop_of(take, patches, &one);
        while sent < patches {
            let n = per_chunk.min(patches - sent);
            let t = Instant::now();
            let wav = self.vocoder.decode(&take.patches[sent * 256..(sent + n) * 256], Some(&mut state))?;
            vocoder_ms += t.elapsed().as_secs_f64() * 1e3;
            if ttfa_ms == 0.0 {
                ttfa_ms = start.elapsed().as_secs_f64() * 1e3;
            }
            sent += n;
            if !on_chunk(&wav)? {
                stop = CaramelStop::ConsumerClosed;
                break;
            }
        }
        Ok(CaramelResult {
            pcm: Vec::new(),
            sample_rate: 48_000,
            timing: CaramelTiming { prefill_ms: tt.prefill_ms, prep_ms: tt.prefill_ms, flow_ms: tt.flow_ms, lm_ms: tt.lm_ms, vocoder_ms, ttfa_ms, ..Default::default() },
            best: None,
            patches: sent,
            stop,
        })
    }

    fn early_stop(&self, stop: CaramelStop, start: Instant) -> CaramelResult {
        CaramelResult { pcm: Vec::new(), sample_rate: 48_000, timing: CaramelTiming { ttfa_ms: start.elapsed().as_secs_f64() * 1e3, ..Default::default() }, best: None, patches: 0, stop }
    }

    fn noise_for(&self, req: &CaramelRequest, best_of: usize) -> Result<(usize, Vec<Vec<f32>>)> {
        let ref_len = self.weights.voice_len(req.voice)?;
        let plan = crate::caramel::config::plan(req.text_ids.len(), ref_len, req.max_patches, self.weights.cfg.max_length)?;
        Ok((plan.cap, inject_or_draw_noise(req.seed, best_of, plan.cap, None)))
    }
}

fn stop_of(take: &Take, patches: usize, req: &CaramelRequest) -> CaramelStop {
    if take.stopped { CaramelStop::Eos } else if req.max_patches > 0 && patches >= req.max_patches { CaramelStop::MaxPatches } else { CaramelStop::MaxPatches }
}
