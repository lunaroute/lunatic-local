//! Live parity test for the Nemotron-3-Diarization Metal encoder step: every step of the reference
//! run is replayed with the reference's own speaker-cache and FIFO rows (teacher forcing), and the
//! step's 10 ms speaker probabilities must match the f32 Transformers reference within 0.02.
//! Skips unless `NEMOTRON_DIAR_DIR` (model) and `NEMOTRON_DIAR_REF` (reference data) are set.
#![cfg(all(feature = "vulkan", target_os = "macos"))]

use model::cohere_audio::load_wav_16k_mono;
use model::nemotron3_diar::refdata::RefDir;
use model::nemotron3_diar_gpu::Nemotron3DiarGpu;
use std::path::{Path, PathBuf};
use vk::Gpu;

const BOUND: f32 = 0.02;

fn env_dirs() -> Option<(PathBuf, PathBuf)> {
    let (Ok(m), Ok(r)) = (std::env::var("NEMOTRON_DIAR_DIR"), std::env::var("NEMOTRON_DIAR_REF")) else {
        eprintln!("skip: NEMOTRON_DIAR_DIR and NEMOTRON_DIAR_REF must both be set");
        return None;
    };
    Some((PathBuf::from(m), PathBuf::from(r)))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn teacher_forced_steps_match_reference() {
    let Some((model_dir, ref_root)) = env_dirs() else { return };
    let gpu = Gpu::new().unwrap();
    let mut eng = Nemotron3DiarGpu::load(&gpu, &model_dir).unwrap();
    let cfg = eng.config().clone();
    let window = cfg.chunk_len + cfg.right_ctx;
    let mut failures = Vec::new();
    for clip in ["memo10s", "lisp2m", "en2002b", "odd27_2s1"] {
        let dir = Path::new(&ref_root).join(clip);
        let r = RefDir::open(&dir).unwrap();
        let (pcm, _) = load_wav_16k_mono(&dir.join("audio.wav")).unwrap();
        let info = eng.embed(&gpu, &pcm).unwrap();

        // Frame counts computed here from the sample count, independently of the engine: the
        // reference has n + 1 mel rows (the last one zero and masked) stacked in groups of 8.
        let n = pcm.len() / 160;
        let n_enc = (n + 1).div_ceil(8);
        let (_, mel_shape) = r.f32("mel").unwrap();
        assert_eq!(mel_shape[0], n + 1, "{clip}: reference mel rows");
        assert_eq!((info.n_mel, info.n_mel_valid, info.n_enc), (n + 1, n, n_enc), "{clip}: embed frame counts");
        // Encoder frame k is real audio iff 8k < n; only the last frame of the file can be padding.
        let last_is_pad = 8 * (n_enc - 1) >= n;

        let (mut worst, mut worst_step, mut worst_row) = (0f32, 0usize, 0usize);
        let (mut worst80, mut worst80_at) = (0f32, (0usize, 0usize));
        let n_steps = r.n_steps();
        for i in 0..n_steps {
            let p = format!("step{i:05}_");
            let (cache, _) = r.i32(&format!("{p}cache_src")).unwrap();
            let (fifo, _) = r.i32(&format!("{p}fifo_src")).unwrap();
            let cs = r.scalar(&format!("{p}chunk_start")).unwrap() as usize;
            let (ref_logits, lshape) = r.f32(&format!("{p}logits10")).unwrap();
            let (ref_p80, _) = r.f32(&format!("{p}probs80")).unwrap();
            let mut src: Vec<i32> = cache.iter().chain(&fifo).copied().collect();
            src.extend((cs..(cs + window).min(n_enc)).map(|k| k as i32));
            let l = src.len();
            assert_eq!(l * 8, lshape[0], "{clip} step {i}: step length vs reference logits rows");
            let n_valid = if last_is_pad && *src.last().unwrap() as usize == n_enc - 1 { l - 1 } else { l };

            let out = eng.run_step(&gpu, &src, n_valid).unwrap();
            assert_eq!((out.logits10.len(), out.probs80.len()), (8 * l, l), "{clip} step {i}: output rows");
            for (row, got) in out.logits10.iter().enumerate() {
                for s in 0..8 {
                    let d = (sigmoid(got[s]) - sigmoid(ref_logits[row * 8 + s])).abs();
                    if !(d <= worst) {
                        (worst, worst_step, worst_row) = (if d.is_nan() { f32::INFINITY } else { d }, i, row);
                    }
                }
            }
            // The pooled probabilities of the real frames (the reference zeroes the padding frame's).
            for (t, got) in out.probs80.iter().enumerate().take(n_valid) {
                for s in 0..8 {
                    let d = (got[s] - ref_p80[t * 8 + s]).abs();
                    if !(d <= worst80) {
                        (worst80, worst80_at) = (if d.is_nan() { f32::INFINITY } else { d }, (i, t));
                    }
                }
            }
        }
        println!(
            "{clip}: {n_steps} steps, n_enc {n_enc}{}, worst |dp| {worst:.4} at step {worst_step} row {worst_row}; \
             probs80 {worst80:.4} at step {} frame {}",
            if last_is_pad { " (last frame padding)" } else { "" },
            worst80_at.0,
            worst80_at.1
        );
        if !(worst <= BOUND) {
            failures.push(format!("{clip}: worst |dp| {worst} at step {worst_step} row {worst_row}"));
        }
        if !(worst80 <= BOUND) {
            failures.push(format!("{clip}: probs80 |dp| {worst80} at step {} frame {}", worst80_at.0, worst80_at.1));
        }
    }
    assert!(failures.is_empty(), "teacher-forced parity over {BOUND}: {failures:?}");
}

#[test]
fn run_step_without_embed_is_an_error() {
    let Some((model_dir, _)) = env_dirs() else { return };
    let gpu = Gpu::new().unwrap();
    let mut eng = Nemotron3DiarGpu::load(&gpu, &model_dir).unwrap();
    let err = eng.run_step(&gpu, &[-1, -1], 2).err().expect("run_step before embed must fail");
    assert!(format!("{err:#}").contains("embed"), "{err:#}");
    // After an embed, a step over the silence row runs; an out-of-range source is refused.
    let info = eng.embed(&gpu, &vec![0.0f32; 16_000]).unwrap();
    assert_eq!((info.n_mel, info.n_enc, info.n_enc_valid), (101, 13, 13));
    assert_eq!(eng.run_step(&gpu, &[-1, 0, 12], 3).unwrap().logits10.len(), 24);
    assert!(eng.run_step(&gpu, &[0, 13], 2).is_err());
}
