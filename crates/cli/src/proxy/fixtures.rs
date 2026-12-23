//! Temporary checkpoints for proxy registry and CLI tests.

use crate::proxy::config::Config;
use std::path::Path;
use tempfile::TempDir;

pub(crate) const DECISION_GGUF: &str = "models/nemotron-decision.gguf";
pub(crate) const QWEN4_HF_DIR: &str = "models/qwen4-hf";
pub(crate) const INKLING_HF_DIR: &str = "models/inkling-hf";

enum GgufVal<'a> {
    Str(&'a str),
    U32(u32),
}

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

fn write_gguf(path: &Path, kvs: &[(&str, GgufVal<'_>)]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, 0);
    put_u64(&mut hdr, kvs.len() as u64);
    for (k, v) in kvs {
        put_str(&mut hdr, k);
        match v {
            GgufVal::Str(s) => {
                put_u32(&mut hdr, 8);
                put_str(&mut hdr, s);
            }
            GgufVal::U32(n) => {
                put_u32(&mut hdr, 4);
                put_u32(&mut hdr, *n);
            }
        }
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, hdr).unwrap();
}

/// Materializes the `example.yaml` checkpoints under a fresh temp directory and parses the sample.
pub(crate) fn demo() -> (TempDir, Config) {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path();

    write_gguf(
        &base.join("models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        &[
            ("general.architecture", GgufVal::Str("qwen4exp")),
            ("qwen4exp.context_length", GgufVal::U32(1_048_576)),
        ],
    );
    write_gguf(
        &base.join("models/flint-Q4_K_M.gguf"),
        &[
            ("general.architecture", GgufVal::Str("flint")),
            ("flint.context_length", GgufVal::U32(262_144)),
        ],
    );
    write_gguf(
        &base.join("models/Hy-MT3-1.8B-Q4_K_M.gguf"),
        &[
            ("general.architecture", GgufVal::Str("hunyuan-dense")),
            ("hunyuan-dense.context_length", GgufVal::U32(32_768)),
        ],
    );
    write_gguf(
        &base.join(DECISION_GGUF),
        &[
            ("general.architecture", GgufVal::Str("mistral3")),
            ("mistral3.decision.type", GgufVal::Str("nvidia-nemotron-decision")),
            ("mistral3.context_length", GgufVal::U32(131_072)),
        ],
    );

    let qwen4_hf = base.join(QWEN4_HF_DIR);
    std::fs::create_dir_all(&qwen4_hf).unwrap();
    std::fs::write(
        qwen4_hf.join("config.json"),
        r#"{"model_type":"qwen4_moe","max_position_embeddings":1048576}"#,
    )
    .unwrap();
    let inkling_hf = base.join(INKLING_HF_DIR);
    std::fs::create_dir_all(&inkling_hf).unwrap();
    std::fs::write(
        inkling_hf.join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"model_max_length":262144}}"#,
    )
    .unwrap();

    let whisper = base.join("models/whisper-large-v3");
    std::fs::create_dir_all(&whisper).unwrap();
    std::fs::write(
        whisper.join("config.json"),
        r#"{"model_type":"whisper","decoder_layers":32}"#,
    )
    .unwrap();

    let cohere = base.join("models/cohere-transcribe-2.0-nano");
    std::fs::create_dir_all(&cohere).unwrap();
    std::fs::write(cohere.join("config.json"), r#"{"model_type":"cohere_asr_v2"}"#).unwrap();

    let tts = base.join("models/Qwen3-TTS-12Hz-0.6B-CustomVoice");
    std::fs::create_dir_all(tts.join("speech_tokenizer")).unwrap();
    std::fs::write(
        tts.join("speech_tokenizer/config.json"),
        r#"{"output_sample_rate":24000,"decoder_config":{"num_quantizers":16}}"#,
    )
    .unwrap();
    std::fs::write(
        tts.join("config.json"),
        r#"{
          "model_type":"qwen3_tts",
          "tts_model_type":"custom_voice",
          "tts_model_size":"0b6",
          "talker_config":{
            "code_predictor_config":{"num_code_groups":16},
            "codec_language_id":{"english":2050},
            "spk_id":{"ryan":3061}
          }
        }"#,
    )
    .unwrap();

    let diar = base.join("models/Nemotron-3-Diarization");
    std::fs::create_dir_all(&diar).unwrap();
    std::fs::write(
        diar.join("config.json"),
        format!(r#"{{"model_type":"{}"}}"#, model::nemotron3_diar::MODEL_TYPE),
    )
    .unwrap();

    let cfg = Config::parse(crate::proxy::EXAMPLE, base).unwrap();
    (dir, cfg)
}
