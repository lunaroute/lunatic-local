//! End-to-end CPU Cohere engine tests on tiny synthetic checkpoints.

use model::cohere_asr::CohereQuant;
use model::cohere_asr_cpu::CohereAsrCpu;
use serde_json::json;
use std::path::Path;
use std::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn load_engine(dir: &Path, quant: CohereQuant) -> CohereAsrCpu {
    let _g = ENV_LOCK.lock().unwrap();
    CohereAsrCpu::load(dir, quant).unwrap()
}

#[derive(Clone)]
struct TinyCfg {
    enc_layers: usize,
    dec_layers: usize,
    enc_dim: usize,
    enc_heads: usize,
    enc_head_dim: usize,
    enc_inter: usize,
    dec_dim: usize,
    dec_heads: usize,
    dec_kv_heads: usize,
    dec_head_dim: usize,
    dec_inter: usize,
    vocab_size: usize,
    eos_token_id: u32,
    ff_scale: f32,
}

impl TinyCfg {
    fn tiny() -> Self {
        Self {
            enc_layers: 1,
            dec_layers: 1,
            enc_dim: 32,
            enc_heads: 2,
            enc_head_dim: 16,
            enc_inter: 64,
            dec_dim: 32,
            dec_heads: 2,
            dec_kv_heads: 1,
            dec_head_dim: 16,
            dec_inter: 64,
            vocab_size: 32,
            eos_token_id: 3,
            ff_scale: 0.5,
        }
    }
}

fn det(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = ((i * 37 + seed * 101 + 13) % 97) as f32 / 97.0 - 0.5;
            v * scale
        })
        .collect()
}

fn write_safetensors(
    dir: &Path,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        for &v in *values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        header.insert(
            (*name).to_string(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    std::fs::write(dir.join("model.safetensors"), out)?;
    Ok(())
}

fn write_tokenizer(dir: &Path, vocab: usize) -> Result<(), Box<dyn std::error::Error>> {
    let specials = [
        ("<unk>", 0usize),
        ("<s>", 1),
        ("</s>", 2),
        ("<|eos|>", 3),
        ("▁", 4),
        ("<|startofcontext|>", 5),
        ("<|startoftranscript|>", 6),
        ("<|pnc|>", 7),
        ("<|nopnc|>", 8),
        ("<|verbatim|>", 9),
        ("<|clean|>", 10),
        ("<|unklang|>", 11),
        ("<|en|>", 12),
    ];
    let mut map = serde_json::Map::new();
    let mut added = Vec::new();
    for &(piece, id) in &specials {
        map.insert(piece.to_string(), json!(id));
        added.push(json!({"id": id, "content": piece, "special": true}));
    }
    for i in specials.len()..vocab {
        map.insert(format!("▁w{i}"), json!(i));
    }
    let tok = json!({"model": {"vocab": map}, "added_tokens": added});
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_vec(&tok)?)?;
    Ok(())
}

fn build_tiny_checkpoint(
    dir: &Path,
    cfg: &TinyCfg,
    skip_tensor: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    build_tiny_checkpoint_inner(dir, cfg, skip_tensor, None, None)
}

fn build_tiny_checkpoint_inner(
    dir: &Path,
    cfg: &TinyCfg,
    skip_tensor: Option<&str>,
    bad_len: Option<(&str, usize)>,
    bad_shape: Option<(&str, Vec<usize>)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = json!({
        "model_type": "cohere_asr_v2",
        "vocab_size": cfg.vocab_size,
        "eos_token_id": cfg.eos_token_id,
        "bos_token_id": 4,
        "decoder_start_token_id": 13764,
        "encoder_config": {
            "model_type": "cohere_asr_v2_encoder",
            "hidden_size": cfg.enc_dim,
            "num_hidden_layers": cfg.enc_layers,
            "num_attention_heads": cfg.enc_heads,
            "head_dim": cfg.enc_head_dim,
            "intermediate_size": cfg.enc_inter,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 256,
            "num_mel_bins": 128,
            "feed_forward_residual_scale": cfg.ff_scale,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0}
        },
        "decoder_config": {
            "model_type": "cohere_asr_v2_decoder",
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.dec_dim,
            "num_hidden_layers": cfg.dec_layers,
            "num_attention_heads": cfg.dec_heads,
            "num_key_value_heads": cfg.dec_kv_heads,
            "head_dim": cfg.dec_head_dim,
            "intermediate_size": cfg.dec_inter,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
            "max_position_embeddings": 4096,
            "eos_token_id": cfg.eos_token_id
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&config)?)?;
    write_tokenizer(dir, cfg.vocab_size)?;

    let d = cfg.enc_dim;
    let dh = cfg.enc_head_dim;
    let inter = cfg.enc_inter;
    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
        owned.push((name.to_string(), shape, data));
    };
    add("encoder.pre_encode.conv.0.weight", vec![256, 9], det(256 * 9, 1, 0.05));
    add("encoder.pre_encode.conv.0.bias", vec![256], det(256, 2, 0.05));
    for (suffix, seed) in [
        ("encoder.pre_encode.conv.2", 3usize),
        ("encoder.pre_encode.conv.5", 6usize),
    ] {
        add(&format!("{suffix}.weight"), vec![256, 9], det(256 * 9, seed, 0.05));
        add(&format!("{suffix}.bias"), vec![256], vec![0.0; 256]);
    }
    for (suffix, seed) in [
        ("encoder.pre_encode.conv.3", 4usize),
        ("encoder.pre_encode.conv.6", 7usize),
    ] {
        add(&format!("{suffix}.weight"), vec![256, 256], det(256 * 256, seed, 0.03));
        add(&format!("{suffix}.bias"), vec![256], vec![0.0; 256]);
    }
    let out_k = 256 * 16;
    add("encoder.pre_encode.out.weight", vec![d, out_k], det(d * out_k, 8, 0.01));
    add("encoder.pre_encode.out.bias", vec![d], det(d, 9, 0.02));
    for l in 0..cfg.enc_layers {
        let p = format!("encoder.layers.{l}");
        let base = l * 97;
        add(&format!("{p}.norm_feed_forward1.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.feed_forward1.gate_proj.weight"), vec![inter, d], det(inter * d, 10 + base, 0.05));
        add(&format!("{p}.feed_forward1.gate_proj.bias"), vec![inter], det(inter, 11 + base, 0.03));
        add(&format!("{p}.feed_forward1.up_proj.weight"), vec![inter, d], det(inter * d, 12 + base, 0.05));
        add(&format!("{p}.feed_forward1.up_proj.bias"), vec![inter], det(inter, 13 + base, 0.03));
        add(&format!("{p}.feed_forward1.down_proj.weight"), vec![d, inter], det(d * inter, 14 + base, 0.05));
        add(&format!("{p}.feed_forward1.down_proj.bias"), vec![d], det(d, 15 + base, 0.03));
        add(&format!("{p}.norm_self_att.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.self_attn.linear_q.weight"), vec![d, d], det(d * d, 16 + base, 0.05));
        add(&format!("{p}.self_attn.linear_k.weight"), vec![d, d], det(d * d, 17 + base, 0.05));
        add(&format!("{p}.self_attn.linear_v.weight"), vec![d, d], det(d * d, 18 + base, 0.05));
        add(&format!("{p}.self_attn.q_norm.weight"), vec![dh], vec![1.0; dh]);
        add(&format!("{p}.self_attn.k_norm.weight"), vec![dh], vec![1.0; dh]);
        add(&format!("{p}.self_attn.linear_out.weight"), vec![d, d], det(d * d, 19 + base, 0.05));
        add(&format!("{p}.self_attn.linear_out.bias"), vec![d], det(d, 20 + base, 0.03));
        add(&format!("{p}.norm_conv.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.conv.pointwise_conv1.weight"), vec![2 * d, d], det(2 * d * d, 21 + base, 0.05));
        add(&format!("{p}.conv.pointwise_conv1.bias"), vec![2 * d], det(2 * d, 22 + base, 0.03));
        add(&format!("{p}.conv.depthwise_conv.weight"), vec![d, 9], det(d * 9, 23 + base, 0.05));
        add(&format!("{p}.conv.depthwise_conv.bias"), vec![d], det(d, 24 + base, 0.03));
        add(&format!("{p}.conv.batch_norm.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.conv.batch_norm.bias"), vec![d], vec![0.0; d]);
        add(&format!("{p}.conv.batch_norm.running_mean"), vec![d], vec![0.0; d]);
        add(&format!("{p}.conv.batch_norm.running_var"), vec![d], vec![1.0; d]);
        add(&format!("{p}.conv.pointwise_conv2.weight"), vec![d, d], det(d * d, 25 + base, 0.05));
        add(&format!("{p}.conv.pointwise_conv2.bias"), vec![d], det(d, 26 + base, 0.03));
        add(&format!("{p}.norm_feed_forward2.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.feed_forward2.gate_proj.weight"), vec![inter, d], det(inter * d, 27 + base, 0.05));
        add(&format!("{p}.feed_forward2.gate_proj.bias"), vec![inter], det(inter, 28 + base, 0.03));
        add(&format!("{p}.feed_forward2.up_proj.weight"), vec![inter, d], det(inter * d, 29 + base, 0.05));
        add(&format!("{p}.feed_forward2.up_proj.bias"), vec![inter], det(inter, 30 + base, 0.03));
        add(&format!("{p}.feed_forward2.down_proj.weight"), vec![d, inter], det(d * inter, 31 + base, 0.05));
        add(&format!("{p}.feed_forward2.down_proj.bias"), vec![d], det(d, 32 + base, 0.03));
    }
    add("encoder.final_norm.weight", vec![d], vec![1.0; d]);
    add("transf_decoder._decoder.encoder_bridge.weight", vec![cfg.dec_dim, d], det(cfg.dec_dim * d, 33, 0.05));

    let dd = cfg.dec_dim;
    let ddh = cfg.dec_head_dim;
    let q_dim = cfg.dec_heads * ddh;
    let kv_dim = cfg.dec_kv_heads * ddh;
    for l in 0..cfg.dec_layers {
        let p = format!("transf_decoder._decoder.layers.{l}");
        let base = l * 113;
        add(&format!("{p}.self_norm.weight"), vec![dd], vec![1.0; dd]);
        add(&format!("{p}.self_attention.q_proj.weight"), vec![q_dim, dd], det(q_dim * dd, 40 + base, 0.05));
        add(&format!("{p}.self_attention.k_proj.weight"), vec![kv_dim, dd], det(kv_dim * dd, 41 + base, 0.05));
        add(&format!("{p}.self_attention.v_proj.weight"), vec![kv_dim, dd], det(kv_dim * dd, 42 + base, 0.05));
        add(&format!("{p}.self_attention.q_norm.weight"), vec![ddh], vec![1.0; ddh]);
        add(&format!("{p}.self_attention.k_norm.weight"), vec![ddh], vec![1.0; ddh]);
        add(&format!("{p}.self_attention.o_proj.weight"), vec![dd, q_dim], det(dd * q_dim, 43 + base, 0.05));
        add(&format!("{p}.cross_norm.weight"), vec![dd], vec![1.0; dd]);
        add(&format!("{p}.cross_attention.q_proj.weight"), vec![q_dim, dd], det(q_dim * dd, 44 + base, 0.05));
        add(&format!("{p}.cross_attention.q_norm.weight"), vec![ddh], vec![1.0; ddh]);
        add(&format!("{p}.cross_attention.k_proj.weight"), vec![q_dim, dd], det(q_dim * dd, 45 + base, 0.05));
        add(&format!("{p}.cross_attention.k_norm.weight"), vec![ddh], vec![1.0; ddh]);
        add(&format!("{p}.cross_attention.v_proj.weight"), vec![q_dim, dd], det(q_dim * dd, 46 + base, 0.05));
        add(&format!("{p}.cross_attention.o_proj.weight"), vec![dd, q_dim], det(dd * q_dim, 47 + base, 0.05));
        add(&format!("{p}.ffn_norm.weight"), vec![dd], vec![1.0; dd]);
        add(&format!("{p}.ffn.gate_proj.weight"), vec![cfg.dec_inter, dd], det(cfg.dec_inter * dd, 48 + base, 0.05));
        add(&format!("{p}.ffn.up_proj.weight"), vec![cfg.dec_inter, dd], det(cfg.dec_inter * dd, 49 + base, 0.05));
        add(&format!("{p}.ffn.down_proj.weight"), vec![dd, cfg.dec_inter], det(dd * cfg.dec_inter, 50 + base, 0.05));
    }
    add("transf_decoder._decoder.final_norm.weight", vec![dd], vec![1.0; dd]);
    add(
        "transf_decoder._decoder.embedding.token_embedding.weight",
        vec![cfg.vocab_size, dd],
        det(cfg.vocab_size * dd, 51, 0.1),
    );

    if let Some((name, new_len)) = bad_len {
        for (n, shape, data) in owned.iter_mut() {
            if n == name {
                data.resize(new_len, 0.0);
                *shape = vec![new_len];
                break;
            }
        }
    }
    if let Some((name, new_shape)) = bad_shape {
        for (n, shape, _) in owned.iter_mut() {
            if n == name {
                *shape = new_shape;
                break;
            }
        }
    }
    let refs: Vec<(&str, &[usize], &[f32])> = owned
        .iter()
        .filter(|(name, _, _)| skip_tensor != Some(name.as_str()))
        .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
        .collect();
    write_safetensors(dir, &refs)?;
    Ok(())
}

fn pcm(seconds: f32) -> Vec<f32> {
    let n = (seconds * 16_000.0) as usize;
    (0..n).map(|i| ((i as f32) * 0.07).sin() * 0.25).collect()
}

#[test]
fn all_six_formats_load_cache_and_transcribe() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let audio = pcm(0.2);
    for quant in ["q4_0", "q4_1", "q5_0", "q8_0", "f16", "bf16"] {
        let q = CohereQuant::from_str(quant).unwrap();
        let mut engine = load_engine(dir.path(), q);
        assert!(engine.threads() >= 1);
        let (text1, tm1) = engine.transcribe(&audio, Some("en"), "verbatim", true, 2).unwrap();
        assert!(tm1.enc_frames > 0, "{quant}");
        assert!(tm1.n_tokens <= 2, "{quant}");
        let (text2, tm2) = engine.transcribe(&audio, Some("en"), "verbatim", true, 2).unwrap();
        assert_eq!(text1, text2, "{quant}");
        assert_eq!(tm1.n_tokens, tm2.n_tokens, "{quant}");
        let cache_files = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                n.starts_with(".lunatic-cohere-cpu-") && n.ends_with(".asrc")
            })
            .count();
        assert!(cache_files > 0, "{quant}: no cpu cache file");
        let mut engine2 = load_engine(dir.path(), q);
        let (text3, _) = engine2.transcribe(&audio, Some("en"), "verbatim", true, 2).unwrap();
        assert_eq!(text1, text3, "{quant} cache-hit");
    }
}

#[test]
fn different_head_layout_loads_and_transcribes() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = TinyCfg::tiny();
    cfg.dec_heads = 4;
    cfg.dec_kv_heads = 2;
    cfg.dec_head_dim = 8;
    build_tiny_checkpoint(dir.path(), &cfg, None).unwrap();
    let mut engine = load_engine(dir.path(), CohereQuant::from_str("q4_1").unwrap());
    let (text, tm) = engine.transcribe(&pcm(0.4), Some("en"), "verbatim", true, 2).unwrap();
    assert!(tm.enc_frames > 0);
    assert!(tm.n_tokens <= 2);
    let _ = text;
}

#[test]
fn invalid_checkpoint_tensor_shape_errors() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(
        dir.path(),
        &TinyCfg::tiny(),
        Some("transf_decoder._decoder.layers.0.self_attention.q_proj.weight"),
    )
    .unwrap();
    let err = match CohereAsrCpu::load(dir.path(), CohereQuant::from_str("q4_1").unwrap()) {
        Ok(_) => panic!("expected missing tensor error"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("q_proj.weight"), "unexpected error: {err}");
}

#[test]
fn empty_audio_and_high_max_tokens_are_safe() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let mut engine = load_engine(dir.path(), CohereQuant::from_str("f16").unwrap());
    let (text, tm) = engine.transcribe(&[], Some("en"), "verbatim", true, 4).unwrap();
    assert!(text.is_empty());
    assert_eq!(tm.n_tokens, 0);
    let (_, tm) = engine
        .transcribe(&pcm(0.5), Some("en"), "verbatim", true, 100_000)
        .unwrap();
    assert!(tm.n_tokens <= 506);
}

#[test]
fn repeated_transcriptions_do_not_leak_state() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let mut engine = load_engine(dir.path(), CohereQuant::from_str("f16").unwrap());
    let short = pcm(0.2);
    let long = pcm(1.0);
    let (t1, tm1) = engine.transcribe(&short, Some("en"), "verbatim", true, 3).unwrap();
    let (_, tml) = engine.transcribe(&long, Some("en"), "verbatim", true, 3).unwrap();
    let (t3, tm3) = engine.transcribe(&short, Some("en"), "verbatim", true, 3).unwrap();
    assert_eq!(t1, t3);
    assert_eq!(tm1.enc_frames, 3);
    assert_eq!(tm3.enc_frames, 3);
    assert!(tml.enc_frames > tm1.enc_frames);
}

#[test]
fn transcribe_handles_empty_and_long_audio() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let mut engine = load_engine(dir.path(), CohereQuant::from_str("f16").unwrap());
    let (text, tm) = engine.transcribe(&[], Some("en"), "verbatim", true, 1).unwrap();
    assert!(text.is_empty());
    assert_eq!(tm.n_tokens, 0);
    let long = vec![0.0f32; 36 * 16_000];
    assert!(model::cohere_audio::split_audio_chunks(&long).len() >= 2);
    let chunk = pcm(1.1);
    let (_, tm) = engine.transcribe(&chunk, Some("en"), "verbatim", true, 1).unwrap();
    assert!((tm.audio_s - 1.1).abs() < 0.01);
    assert!(tm.enc_frames > 0);
}

#[test]
fn scalar_vs_simd_end_to_end_parity() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let audio = pcm(0.5);
    let q = CohereQuant::from_str("q4_1").unwrap();
    let (scalar_text, scalar_tm, scalar_words) = {
        let _g = ENV_LOCK.lock().unwrap();
        unsafe { std::env::set_var("LUNATIC_ASR_SIMD", "scalar") };
        let mut e = CohereAsrCpu::load(dir.path(), q).unwrap();
        let (text, tm) = e.transcribe(&audio, Some("en"), "verbatim", true, 4).unwrap();
        unsafe { std::env::remove_var("LUNATIC_ASR_SIMD") };
        let words = tm.words.clone();
        (text, tm, words)
    };
    #[cfg(target_arch = "x86_64")]
    let best_env = if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
    {
        Some("avx2")
    } else {
        None
    };
    #[cfg(not(target_arch = "x86_64"))]
    let best_env: Option<&str> = None;
    let (simd_text, simd_tm, simd_words) = {
        let _g = ENV_LOCK.lock().unwrap();
        if let Some(v) = best_env {
            unsafe { std::env::set_var("LUNATIC_ASR_SIMD", v) };
        } else {
            unsafe { std::env::remove_var("LUNATIC_ASR_SIMD") };
        }
        let mut e = CohereAsrCpu::load(dir.path(), q).unwrap();
        let (text, tm) = e.transcribe(&audio, Some("en"), "verbatim", true, 4).unwrap();
        unsafe { std::env::remove_var("LUNATIC_ASR_SIMD") };
        let words = tm.words.clone();
        (text, tm, words)
    };
    assert_eq!(scalar_text, simd_text);
    assert_eq!(scalar_tm.n_tokens, simd_tm.n_tokens);
    assert_eq!(scalar_tm.enc_frames, simd_tm.enc_frames);
    assert_eq!(scalar_tm.timestamps_exact, simd_tm.timestamps_exact);
    assert_eq!(scalar_words.len(), simd_words.len());
    for (a, b) in scalar_words.iter().zip(simd_words.iter()) {
        assert_eq!(a.word, b.word);
        assert!((a.start - b.start).abs() < 1e-3);
        assert!((a.end - b.end).abs() < 1e-3);
    }
}

#[test]
fn invalid_checkpoint_non_matrix_tensor_shape_errors() {
    let q = CohereQuant::from_str("q4_1").unwrap();
    for (tensor, new_len) in [
        ("encoder.pre_encode.conv.0.bias", 100usize),
        ("transf_decoder._decoder.layers.0.self_norm.weight", 3usize),
    ] {
        let dir = tempfile::tempdir().unwrap();
        build_tiny_checkpoint_inner(dir.path(), &TinyCfg::tiny(), None, Some((tensor, new_len)), None).unwrap();
        let err = match CohereAsrCpu::load(dir.path(), q) {
            Ok(_) => panic!("expected shape error for {tensor}"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains(tensor), "unexpected error for {tensor}: {err}");
    }
}

#[test]
fn invalid_checkpoint_same_count_matrix_shape_errors() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint_inner(
        dir.path(),
        &TinyCfg::tiny(),
        None,
        None,
        Some(("encoder.layers.0.feed_forward1.gate_proj.weight", vec![32, 64])),
    )
    .unwrap();
    let err = match CohereAsrCpu::load(dir.path(), CohereQuant::from_str("q4_1").unwrap()) {
        Ok(_) => panic!("expected transposed matrix shape error"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("gate_proj.weight"), "unexpected error: {err}");
}
