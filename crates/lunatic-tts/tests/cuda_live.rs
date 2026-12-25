//! Live NVIDIA CUDA TTS tests for `lunatic-tts` (Qwen3-TTS-12Hz).
//!
//! Synthetic contract tests run whenever a supported CUDA GPU is present. Real-checkpoint
//! parity tests need `QWEN3_TTS_DIR` pointing at a Qwen3-TTS-12Hz checkpoint directory and are
//! skipped (with a message) otherwise.
#![cfg(feature = "cuda")]

use lunatic_tts::{rms_f32, SynthesizeOptions, TtsEngine};
use std::path::PathBuf;

fn model_dir() -> Option<PathBuf> {
    let Ok(p) = std::env::var("QWEN3_TTS_DIR") else {
        eprintln!("SKIP: QWEN3_TTS_DIR unset");
        return None;
    };
    let dir = PathBuf::from(p);
    if dir.join("config.json").is_file() {
        Some(dir)
    } else {
        eprintln!("SKIP: {} is not a Qwen3-TTS checkpoint directory", dir.display());
        None
    }
}

#[test]
fn cuda_devices_are_enumerated() {
    let count = cuda::runtime::Device::count().unwrap_or(0);
    if count == 0 {
        eprintln!("skip: no CUDA device");
        return;
    }
    let devs = lunatic_tts::devices();
    let cuda_devs: Vec<_> = devs.iter().filter(|d| d.backend == lunatic_tts::BackendKind::Cuda).collect();
    if let Ok(cc) = cuda::runtime::Device::get(0).and_then(|d| d.compute_capability()) {
        if matches!(cc, (8, 6) | (8, 9) | (12, 0) | (12, 1)) {
            assert!(!cuda_devs.is_empty(), "supported CUDA GPU not reported by devices(): {devs:?}");
            assert!(cuda_devs.iter().all(|d| d.memory_bytes > 0 && !d.name.is_empty()));
        }
    }
}

#[test]
fn cuda_engine_synthesizes_deterministically_and_reuses_prefix() {
    let Some(dir) = model_dir() else { return; };
    let mut eng = TtsEngine::load(&dir, Some("q8_0"), Some(0)).expect("load CUDA TTS engine");
    assert!(!eng.is_cpu());
    let opts = SynthesizeOptions {
        language: "english",
        voice: Some("ryan"),
        max_tokens: 32,
        temperature: 0.6,
        seed: 42,
        streaming_chunk_frames: 4,
        ..Default::default()
    };
    let (pcm1, tm1) = eng.synthesize("Hello there.", &opts).expect("synthesize run 1");
    assert!(tm1.frames > 0 && !pcm1.is_empty(), "no audio produced");
    assert_eq!(pcm1.len(), tm1.frames * 1920);
    assert!(pcm1.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)), "PCM out of [-1, 1] or non-finite");
    let r = rms_f32(&pcm1);
    assert!(r > 1e-3 && r < 0.9, "suspicious PCM RMS {r}");
    assert!(tm1.total_ms < 60_000.0, "CUDA synthesis unexpectedly slow: {:.0} ms", tm1.total_ms);

    let (pcm2, tm2) = eng.synthesize("Hello there.", &opts).expect("synthesize run 2");
    assert!(tm2.prefix_cache_hit_tokens > 0, "second identical request should reuse the speaker/language KV prefix");
    assert_eq!(pcm1, pcm2, "seeded CUDA synthesis must be deterministic across prefix-cached runs");
}

#[test]
fn cuda_matches_cpu_oracle_greedy_short() {
    let Some(dir) = model_dir() else { return; };
    let mut gpu = TtsEngine::load(&dir, Some("f16"), Some(0)).expect("load CUDA TTS engine");
    let mut cpu = TtsEngine::load_cpu(&dir).expect("load CPU oracle");
    let opts = SynthesizeOptions {
        language: "english",
        voice: Some("ryan"),
        max_tokens: 4,
        temperature: 0.0,
        seed: 42,
        streaming_chunk_frames: 4,
        ..Default::default()
    };
    let (pcm_gpu, tm_gpu) = gpu.synthesize("Hello there.", &opts).expect("GPU synthesize");
    let (pcm_cpu, tm_cpu) = cpu.synthesize("Hello there.", &opts).expect("CPU synthesize");
    assert_eq!(tm_gpu.frames, tm_cpu.frames, "frame count mismatch");
    assert_eq!(pcm_gpu.len(), pcm_cpu.len(), "sample count mismatch");
    let max_diff = pcm_gpu
        .iter()
        .zip(&pcm_cpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("greedy 4-frame max sample diff CUDA vs CPU: {max_diff:.6} (cpu rms {:.5}, gpu rms {:.5})", rms_f32(&pcm_cpu), rms_f32(&pcm_gpu));
    assert!(max_diff < 0.05, "CUDA vs CPU greedy audio diverged: max_diff={max_diff}");
}
