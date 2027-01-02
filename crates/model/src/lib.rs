//! Model graphs, hyperparameters, CPU reference oracles, and Vulkan decode
//! engines for `lunatic-local` (`qwen35`, `inkling2_loop`, and `dflash`/DSpark).
pub mod asr_cache;
pub mod blocks;
pub mod burst_draft;
pub mod caramel;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod caramel_gpu;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod caramel_vk;
pub mod cohere_asr;
pub mod cohere_asr_cpu;
#[cfg(feature = "vulkan")]
pub mod cohere_asr_gpu;
pub mod cohere_audio;
pub mod config;
pub mod cpu;
pub mod cpu_lane;
pub mod dory2;
#[cfg(feature = "vulkan")]
pub mod dory2_gpu;
pub mod dory2_hf;
pub mod dspark;
#[cfg(feature = "vulkan")]
pub mod dflash_gpu;
#[cfg(feature = "vulkan")]
pub mod dspark_gpu;
pub mod flint;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod glimmer;
pub mod glm5_config;
pub mod glimmer_vk;
#[cfg(feature = "vulkan")]
pub mod flint_gpu;
#[cfg(all(feature = "vulkan", target_os = "linux"))]
pub mod glimmer_xe;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod glimmer_gpu;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod hunyuan_gpu;
pub mod forward;
#[cfg(feature = "vulkan")]
pub mod gpu;
#[cfg(feature = "vulkan")]
pub mod gpu_prefill;
pub mod inkling;
pub mod neutrino;
#[cfg(feature = "vulkan")]
pub mod inkling_gpu;
#[cfg(feature = "vulkan")]
pub mod moe_stream;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod nemochonk;
pub mod nemochonk_config;
pub mod nemotron3_diar;
#[cfg(feature = "vulkan")]
pub mod nemotron3_diar_gpu;
pub mod nemotron_asr;
#[cfg(feature = "vulkan")]
pub mod nemotron_asr_gpu;
pub mod nemotron_decision;
#[cfg(feature = "vulkan")]
pub(crate) mod decider_b256;
pub mod nemotron_decision_hf;
pub mod pplx_decider;
#[cfg(feature = "vulkan")]
pub mod pplx_decider_gpu;
pub mod pplx_decider_hf;
pub mod pplx_locate;
#[cfg(feature = "vulkan")]
pub mod nemotron_decision_gpu;
#[cfg(feature = "vulkan")]
mod nemotron_decision_state;
pub mod nemotron_h;
#[cfg(feature = "vulkan")]
pub mod nemotron_h_gpu;
pub mod nemotron_transcribe;
#[cfg(feature = "vulkan")]
pub mod nemotron_transcribe_gpu;
pub mod qwen35;
#[cfg(feature = "vulkan")]
pub mod qwen35_gpu;
#[cfg(feature = "vulkan")]
pub mod qwen35_metal;
#[cfg(feature = "vulkan")]
mod qwen35_prefill;
pub mod qwen3_tts;
pub mod qwen3_tts_audio;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod qwen3_tts_gpu;
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod qwen3_tts_vk;
pub mod qwen4;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod qwen4_decode_ahead;
#[cfg(feature = "vulkan")]
pub mod qwen4_dflash2_gpu;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod qwen4_dflash2_lanes;
#[cfg(feature = "vulkan")]
pub mod qwen4_gpu;
pub mod qwen4_spec;
pub mod safetensors;
pub mod silero_vad;
#[cfg(all(feature = "vulkan", target_os = "macos"))]
pub mod spec_gpu;
pub mod tinyasr;
pub mod speaker_embedding;
pub mod suffix;
#[cfg(feature = "vulkan")]
mod qwen4_prefill;
#[cfg(feature = "vulkan")]
mod qwen4_wht;
pub mod sample;
pub mod tts_cache;
pub mod vision;
#[cfg(feature = "vulkan")]
pub mod weight_image;
pub mod whisper;
pub mod whisper_cpu;
#[cfg(feature = "vulkan")]
pub mod whisper_gpu;

pub use blocks::{validate, BlockKind, Inventory};
pub use config::Config;

/// True when the Vulkan device can run the Qwen3-TTS kernels (32-lane subgroups).
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub fn tts_vulkan_supported(gpu: &vk::Gpu) -> bool {
    kernels::tts::tts_supported(gpu)
}

pub use prefix_cache::{KV_SNAPSHOT_ENV, kv_snapshot_disabled, kv_snapshot_file};

/// Stream into a unique temporary file beside the destination, then atomically publish it.
/// Returns the callback result and the number of bytes in the published file.
pub fn write_file_atomic_streaming<R, F>(path: &std::path::Path, write_fn: F) -> anyhow::Result<(R, u64)>
where
    F: FnOnce(&mut std::io::BufWriter<&mut std::fs::File>) -> anyhow::Result<R>,
{
    use anyhow::Context;
    use std::io::Write;

    let dir = match path.parent().filter(|d| !d.as_os_str().is_empty()) {
        Some(dir) => {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
            dir
        }
        None => std::path::Path::new("."),
    };
    let mut tmp = tempfile::NamedTempFile::new_in(dir)
        .with_context(|| format!("create temporary file in {}", dir.display()))?;
    let result = {
        let mut out = std::io::BufWriter::new(tmp.as_file_mut());
        let result = write_fn(&mut out)?;
        out.flush()?;
        result
    };
    let size = tmp.as_file().metadata()?.len();
    tmp.persist(path).map_err(|e| {
        let context = format!("rename {} -> {}", e.file.path().display(), path.display());
        anyhow::Error::new(e.error).context(context)
    })?;
    Ok((result, size))
}

#[cfg(test)]
mod atomic_streaming_tests {
    use super::write_file_atomic_streaming;
    use std::fs;
    use std::io::{Read, Write};

    #[test]
    fn atomic_streaming_preserves_sibling_and_replaces_tmp_destination() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("foo.kv");
        let sibling = dir.path().join("foo.tmp");
        fs::write(&sibling, b"existing sibling").unwrap();

        let result = write_file_atomic_streaming(&path, |out| {
            out.write_all(b"snapshot")?;
            Ok(42)
        })
        .unwrap();
        assert_eq!(result, (42, 8));
        assert_eq!(fs::read(&path).unwrap(), b"snapshot");
        assert_eq!(fs::read(&sibling).unwrap(), b"existing sibling");

        let mut original = fs::File::open(&sibling).unwrap();
        write_file_atomic_streaming(&sibling, |out| {
            out.write_all(b"replacement")?;
            Ok(())
        })
        .unwrap();

        let mut original_bytes = Vec::new();
        original.read_to_end(&mut original_bytes).unwrap();
        assert_eq!(original_bytes, b"existing sibling");
        assert_eq!(fs::read(&sibling).unwrap(), b"replacement");
        assert_eq!(fs::read(&path).unwrap(), b"snapshot");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn atomic_streaming_callback_error_preserves_live_file_and_cleans_up() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("foo.kv");
        fs::write(&path, b"live snapshot").unwrap();

        let result = write_file_atomic_streaming::<(), _>(&path, |out| {
            out.write_all(b"incomplete snapshot")?;
            out.flush()?;
            anyhow::bail!("callback failed");
        });
        assert_eq!(result.unwrap_err().to_string(), "callback failed");
        assert_eq!(fs::read(&path).unwrap(), b"live snapshot");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn atomic_streaming_concurrent_writers_publish_complete_payloads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("foo.kv");
        let payloads = [vec![0xa5; 64 * 1024], vec![0x5a; 128 * 1024]];
        let ready = std::sync::Barrier::new(payloads.len());
        std::thread::scope(|scope| {
            for payload in &payloads {
                scope.spawn(|| {
                    write_file_atomic_streaming(&path, |out| {
                        let (first, rest) = payload.split_at(payload.len() / 2);
                        out.write_all(first)?;
                        ready.wait();
                        out.write_all(rest)?;
                        Ok(())
                    })
                    .unwrap();
                });
            }
        });

        assert!(payloads.contains(&fs::read(&path).unwrap()));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
