//! Live tests of the Nemotron-3-Diarization GPU engine against the f32 Transformers reference.
//! Teacher forcing: every step of the reference run is replayed with the reference's own speaker-cache
//! and FIFO rows, and the step's 10 ms probabilities must match within 0.02. Free running: `diarize`
//! over whole clips must match within 0.02 on the short clips and agree on at least 98% of speech
//! frames on the long ones (the speaker cache can diverge over a long file).
//! Skips unless `NEMOTRON_DIAR_DIR` (model) and `NEMOTRON_DIAR_REF` (reference data) are set.
#![cfg(feature = "vulkan")]

use model::cohere_audio::{load_wav_16k_mono, mel_frame_count};
use model::nemotron3_diar::parity::{frame_agreement, max_abs_diff};
use model::nemotron3_diar::post::DiarOptions;
use model::nemotron3_diar::refdata::RefDir;
use model::nemotron3_diar_gpu::Nemotron3DiarGpu;
use std::path::{Path, PathBuf};
use vk::Gpu;

const BOUND: f32 = 0.02;

fn env_model_dir() -> Option<PathBuf> {
    let Ok(m) = std::env::var("NEMOTRON_DIAR_DIR") else {
        eprintln!("skip: NEMOTRON_DIAR_DIR must be set");
        return None;
    };
    Some(PathBuf::from(m))
}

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
    let Some(model_dir) = env_model_dir() else { return };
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

/// The reference's 10 ms probabilities, cut to the `n = samples / 160` rows `diarize` returns: the
/// reference has one more row, the centred STFT's extra frame, which `extract_speaker_dict` drops
/// with the attention mask.
fn ref_probs(r: &RefDir, n: usize) -> Vec<[f32; 8]> {
    let (p, shape) = r.f32("probs").unwrap();
    assert_eq!(shape, vec![n + 1, 8], "reference probs shape");
    p.chunks_exact(8).take(n).map(|c| c.try_into().unwrap()).collect()
}

/// Writes `[T, 8]` float32 as a version 1.0 `.npy` (C order, little-endian).
fn write_npy(path: &Path, probs: &[[f32; 8]]) {
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 8), }}", probs.len());
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((header.len() as u16).to_le_bytes());
    out.extend(header.as_bytes());
    out.extend(probs.iter().flatten().flat_map(|x| x.to_le_bytes()));
    std::fs::write(path, out).unwrap();
}

#[test]
fn short_clips_match_reference_within_bound() {
    let Some((model_dir, ref_root)) = env_dirs() else { return };
    let gpu = Gpu::new().unwrap();
    let mut eng = Nemotron3DiarGpu::load(&gpu, &model_dir).unwrap();
    let mut failures = Vec::new();
    for clip in ["memo10s", "silence5s", "odd27_21s", "odd27_2s1"] {
        let dir = Path::new(&ref_root).join(clip);
        let r = RefDir::open(&dir).unwrap();
        let (pcm, _) = load_wav_16k_mono(&dir.join("audio.wav")).unwrap();
        let n = pcm.len() / 160;
        assert_eq!(n, mel_frame_count(pcm.len()));
        let want = ref_probs(&r, n);
        let got = eng.diarize(&gpu, &pcm, &DiarOptions::default()).unwrap();
        assert_eq!(got.probs.len(), n, "{clip}: probability rows");
        let d = max_abs_diff(&want, &got.probs).unwrap();
        let t = &got.timing;
        println!(
            "{clip}: {n} rows, {} steps, max |dp| {d:.4}, {} speakers; {:.1} ms (mel {:.1}, embed {:.1}, steps {:.1}, cache {:.2})",
            t.n_steps, got.n_speakers, t.total_ms, t.mel_ms, t.embed_ms, t.steps_ms, t.cache_ms
        );
        if !(d <= BOUND) {
            failures.push(format!("{clip}: max |dp| {d}"));
        }
    }
    assert!(failures.is_empty(), "free-running parity over {BOUND}: {failures:?}");
}

#[test]
fn long_clips_agree_with_reference() {
    let Some((model_dir, ref_root)) = env_dirs() else { return };
    let gpu = Gpu::new().unwrap();
    let mut eng = Nemotron3DiarGpu::load(&gpu, &model_dir).unwrap();
    let out_dir = tempfile::Builder::new().prefix("nemotron3-diar-").tempdir().unwrap().keep();
    let mut failures = Vec::new();
    for clip in ["lisp2m", "en2002b"] {
        let dir = Path::new(&ref_root).join(clip);
        let r = RefDir::open(&dir).unwrap();
        let (pcm, _) = load_wav_16k_mono(&dir.join("audio.wav")).unwrap();
        let n = mel_frame_count(pcm.len());
        let want = ref_probs(&r, n);
        let got = eng.diarize(&gpu, &pcm, &DiarOptions::default()).unwrap();
        assert_eq!(got.probs.len(), n, "{clip}: probability rows");
        assert_eq!(got.timing.n_steps, r.n_steps(), "{clip}: steps");
        let (agree, map) = frame_agreement(&want, &got.probs, 0.5).unwrap();
        let d = max_abs_diff(&want, &got.probs).unwrap();
        let (port, refp) = (out_dir.join(format!("{clip}.port.npy")), out_dir.join(format!("{clip}.ref.npy")));
        write_npy(&port, &got.probs);
        write_npy(&refp, &want);
        let t = &got.timing;
        println!(
            "{clip}: {n} rows, {} steps, agreement {agree:.5} (map {map:?}), max |dp| {d:.4}, {} speakers; \
             {:.1} ms (mel {:.1}, embed {:.1}, steps {:.1}, cache {:.2}), {:.0}x real time",
            t.n_steps,
            got.n_speakers,
            t.total_ms,
            t.mel_ms,
            t.embed_ms,
            t.steps_ms,
            t.cache_ms,
            t.rtfx()
        );
        println!("{clip}: port probs {} ; reference probs {}", port.display(), refp.display());
        if !(agree >= 0.98) {
            failures.push(format!("{clip}: agreement {agree}"));
        }
    }
    assert!(failures.is_empty(), "frame agreement under 0.98: {failures:?}");
}

#[test]
fn degenerate_audio_returns_empty() {
    let Some(model_dir) = env_model_dir() else { return };
    let gpu = Gpu::new().unwrap();
    let mut eng = Nemotron3DiarGpu::load(&gpu, &model_dir).unwrap();
    let opts = DiarOptions::default();
    // Under one mel frame: nothing to score, an empty result.
    for len in [0usize, 1, 159] {
        let res = eng.diarize(&gpu, &vec![0.1f32; len], &opts).unwrap();
        assert!(res.probs.is_empty() && res.segments.is_empty(), "{len} samples: {} rows", res.probs.len());
        assert_eq!((res.n_speakers, res.timing.n_steps), (0, 0), "{len} samples");
    }
    // 1279 samples: 7 mel frames, one real encoder frame, one step.
    let tone: Vec<f32> = (0..1279).map(|i| 0.3 * (i as f32 * 0.07).sin()).collect();
    let res = eng.diarize(&gpu, &tone, &opts).unwrap();
    assert_eq!((res.probs.len(), res.timing.n_steps), (7, 1));
    assert!(res.probs.iter().flatten().all(|p| p.is_finite()));
    // 1280 samples: 8 mel frames, so the second encoder frame is padding (masked).
    let res = eng.diarize(&gpu, &vec![0.0f32; 1280], &opts).unwrap();
    assert_eq!(res.probs.len(), 8);
    // 5 s of zeros: no speech.
    let res = eng.diarize(&gpu, &vec![0.0f32; 80_000], &opts).unwrap();
    assert_eq!(res.probs.len(), mel_frame_count(80_000));
    assert!(res.segments.is_empty(), "{:?}", res.segments);
    assert_eq!(res.n_speakers, 0);
    // An empty result after a real one leaves the engine usable.
    assert!(eng.diarize(&gpu, &[], &opts).unwrap().probs.is_empty());
    assert_eq!(eng.diarize(&gpu, &tone, &opts).unwrap().probs.len(), 7);
}

/// The per-kind profile accounts for the measured step: the kinds' times, each with the submit
/// overhead taken off, add up to the whole-step submit within 35%. Needs only the model.
#[test]
fn profile_step_kinds_sum_to_step() {
    let Some(model_dir) = env_model_dir() else { return };
    let gpu = Gpu::new().unwrap();
    let mut eng = Nemotron3DiarGpu::load(&gpu, &model_dir).unwrap();
    assert!(eng.profile_step(&gpu, 684).is_err(), "profile_step needs an embedded file");
    eng.embed(&gpu, &vec![0.0f32; 16_000]).unwrap();
    for l in [684usize, 380] {
        let p = eng.profile_step(&gpu, l).unwrap();
        // gather_ln; ln, qkv_gemm, rope_split, attn, o_gemm, fc1_gemm, gelu, fc2_gemm per layer; then
        // final_ln, proj_gemm, proj_bias, im2col, conv_gemm, conv_bias_relu, dense_gemm, head_out.
        // RDNA fuses rope_split into the QKV GEMM epilogue.
        let separate_gelu = cfg!(target_os = "macos");
        let fused_rope = cfg!(not(target_os = "macos")) && gpu.coopmat.f16_m == 16;
        assert_eq!(p.kinds.iter().any(|(name, _)| name == "gelu"), separate_gelu);
        assert_eq!(p.kinds.iter().any(|(name, _)| name == "rope_split"), !fused_rope);
        assert_eq!(p.kinds.len(), 16 + usize::from(separate_gelu) - usize::from(fused_rope), "L {l}: {:?}", p.kinds);
        assert!(p.kinds.iter().all(|(_, ms)| ms.is_finite() && *ms >= 0.0), "{:?}", p.kinds);
        assert!(p.step_ms.is_finite() && p.step_ms > 0.0 && p.baseline_ms.is_finite());
        let sum: f64 = p.kinds.iter().map(|k| k.1).sum();
        println!(
            "profile L={l}: step {:.2} ms, kinds sum {sum:.2} ms ({:.0}% of step), submit baseline {:.3} ms",
            p.step_ms,
            100.0 * sum / p.step_ms,
            p.baseline_ms
        );
        let mut by_share = p.kinds.clone();
        by_share.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (kind, ms) in &by_share {
            println!("  {kind:<15} {ms:7.3} ms {:5.1}%", 100.0 * ms / p.step_ms);
        }
        if l == 684 {
            let ratio = sum / p.step_ms;
            assert!((0.65..=1.35).contains(&ratio), "L {l}: kinds sum {sum:.2} ms vs step {:.2} ms", p.step_ms);
        }
    }
}
