//! CPU backend tests for lunatic-asr using a tiny synthetic checkpoint.

use lunatic_asr::{AsrEngine, ModelFamily, StreamConfig, TranscribeOptions};
use std::path::Path;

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
    let mut entries = Vec::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        for &v in *values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            shape_s.join(",")
        ));
    }
    let header_bytes = format!("{{{}}}", entries.join(",")).into_bytes();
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
    let mut map = Vec::new();
    let mut added = Vec::new();
    for &(piece, id) in &specials {
        map.push(format!("\"{piece}\":{id}"));
        added.push(format!("{{\"id\":{id},\"content\":\"{piece}\",\"special\":true}}"));
    }
    for i in specials.len()..vocab {
        map.push(format!("\"▁w{i}\":{i}"));
    }
    let tok = format!(
        "{{\"model\":{{\"vocab\":{{{}}}}},\"added_tokens\":[{}]}}",
        map.join(","),
        added.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok)?;
    Ok(())
}

fn build_tiny_checkpoint(
    dir: &Path,
    cfg: &TinyCfg,
    skip_tensor: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let config = format!(
        "{{\"model_type\":\"cohere_asr_v2\",\"vocab_size\":{},\"eos_token_id\":{},\"bos_token_id\":4,\"decoder_start_token_id\":13764,\"encoder_config\":{{\"model_type\":\"cohere_asr_v2_encoder\",\"hidden_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"head_dim\":{},\"intermediate_size\":{},\"conv_kernel_size\":9,\"subsampling_factor\":8,\"subsampling_conv_channels\":256,\"num_mel_bins\":128,\"feed_forward_residual_scale\":{},\"rms_norm_eps\":2.44140625e-10,\"rope_parameters\":{{\"rope_theta\":10000.0}}}},\"decoder_config\":{{\"model_type\":\"cohere_asr_v2_decoder\",\"vocab_size\":{},\"hidden_size\":{},\"num_hidden_layers\":{},\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},\"intermediate_size\":{},\"rms_norm_eps\":2.44140625e-10,\"rope_parameters\":{{\"rope_theta\":10000.0}},\"max_position_embeddings\":4096,\"eos_token_id\":{}}}}}",
        cfg.vocab_size, cfg.eos_token_id, cfg.enc_dim, cfg.enc_layers, cfg.enc_heads,
        cfg.enc_head_dim, cfg.enc_inter, cfg.ff_scale, cfg.vocab_size, cfg.dec_dim,
        cfg.dec_layers, cfg.dec_heads, cfg.dec_kv_heads, cfg.dec_head_dim, cfg.dec_inter,
        cfg.eos_token_id
    );
    std::fs::write(dir.join("config.json"), config)?;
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
fn load_cpu_transcribes_and_is_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let mut engine = AsrEngine::load_cpu(dir.path(), Some("q4_1")).unwrap();
    assert_eq!(engine.info().family, ModelFamily::CohereTranscribe);
    let audio = pcm(0.5);
    let opts = TranscribeOptions {
        language: Some("en".into()),
        max_tokens: 2,
        ..Default::default()
    };
    let (t1, tm1) = engine.transcribe(&audio, &opts).unwrap();
    assert!(tm1.total_ms > 0.0);
    assert_eq!(tm1.audio_s, 0.5);
    let (t2, tm2) = engine.transcribe(&audio, &opts).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(tm1.n_tokens, tm2.n_tokens);
}

#[cfg(not(any(feature = "gpu", feature = "cuda")))]
#[test]
fn auto_load_refuses_non_nano() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let err = match AsrEngine::load(dir.path(), Some("q4_1"), None) {
        Ok(_) => panic!("expected non-Nano auto refusal"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("--device cpu"), "unexpected error: {err}");
    let mut engine = AsrEngine::load_cpu(dir.path(), Some("q4_1")).unwrap();
    let (_, tm) = engine
        .transcribe(
            &pcm(0.3),
            &TranscribeOptions { language: Some("en".into()), max_tokens: 1, ..Default::default() },
        )
        .unwrap();
    assert!(tm.enc_frames > 0);
}

#[test]
fn load_cpu_stream_smoke() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_checkpoint(dir.path(), &TinyCfg::tiny(), None).unwrap();
    let mut engine = AsrEngine::load_cpu(dir.path(), Some("q4_1")).unwrap();
    let opts = TranscribeOptions {
        language: Some("en".into()),
        max_tokens: 1,
        ..Default::default()
    };
    let mut stream = engine.stream(StreamConfig { transcribe: opts, ..Default::default() });
    let audio = pcm(1.0);
    let mut deltas = String::new();
    for chunk in audio.chunks(8_000) {
        let u = stream.push_pcm(chunk).unwrap();
        deltas.push_str(&u.committed_delta);
    }
    let u = stream.finalize().unwrap();
    deltas.push_str(&u.committed_delta);
    assert_eq!(deltas, u.committed);
}

// ── Whisper CPU backend ─────────────────────────────────────────────────────

fn build_tiny_whisper(
    dir: &Path,
    d: usize,
    heads: usize,
    ffn: usize,
    layers: usize,
    vocab: usize,
    mel_bins: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let dh = d / heads;
    let config = format!(
        "{{\"model_type\":\"whisper\",\"d_model\":{d},\"encoder_layers\":{layers},\"encoder_attention_heads\":{heads},\"encoder_ffn_dim\":{ffn},\"decoder_layers\":{layers},\"decoder_attention_heads\":{heads},\"decoder_ffn_dim\":{ffn},\"num_mel_bins\":{mel_bins},\"max_source_positions\":1500,\"max_target_positions\":448,\"vocab_size\":{vocab},\"eos_token_id\":50257,\"decoder_start_token_id\":50258}}"
    );
    std::fs::write(dir.join("config.json"), config)?;
    // Tokenizer needs the 4 prompt pieces plus <|endoftext|>.
    let mut map = Vec::new();
    let mut added = Vec::new();
    for (i, piece) in [
        "<|startoftranscript|>",
        "<|en|>",
        "<|transcribe|>",
        "<|translate|>",
        "<|notimestamps|>",
        "<|endoftext|>",
    ]
    .iter()
    .enumerate()
    {
        map.push(format!("\"{piece}\":{i}"));
        added.push(format!("{{\"id\":{i},\"content\":\"{piece}\",\"special\":true}}"));
    }
    for i in 6..vocab {
        map.push(format!("\"Ġw{i}\":{i}"));
    }
    let tok = format!(
        "{{\"model\":{{\"vocab\":{{{}}}}},\"added_tokens\":[{}]}}",
        map.join(","),
        added.join(","),
        // eos id in the synthetic checkpoint is unused but keep ids aligned.
    );
    std::fs::write(dir.join("tokenizer.json"), tok)?;

    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
        owned.push((name.to_string(), shape, data));
    };
    add("model.encoder.conv1.weight", vec![d, mel_bins, 3], det(d * mel_bins * 3, 1, 0.08));
    add("model.encoder.conv1.bias", vec![d], det(d, 2, 0.05));
    add("model.encoder.conv2.weight", vec![d, d, 3], det(d * d * 3, 3, 0.05));
    add("model.encoder.conv2.bias", vec![d], det(d, 4, 0.05));
    add("model.encoder.embed_positions.weight", vec![1500, d], det(1500 * d, 5, 0.02));
    for l in 0..layers {
        let p = format!("model.encoder.layers.{l}");
        let b = 10 + l * 31;
        add(&format!("{p}.self_attn.q_proj.weight"), vec![d, d], det(d * d, b, 0.08));
        add(&format!("{p}.self_attn.q_proj.bias"), vec![d], det(d, b + 1, 0.02));
        add(&format!("{p}.self_attn.k_proj.weight"), vec![d, d], det(d * d, b + 2, 0.08));
        add(&format!("{p}.self_attn.v_proj.weight"), vec![d, d], det(d * d, b + 3, 0.08));
        add(&format!("{p}.self_attn.v_proj.bias"), vec![d], det(d, b + 4, 0.02));
        add(&format!("{p}.self_attn.out_proj.weight"), vec![d, d], det(d * d, b + 5, 0.08));
        add(&format!("{p}.self_attn.out_proj.bias"), vec![d], det(d, b + 6, 0.02));
        add(&format!("{p}.self_attn_layer_norm.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.self_attn_layer_norm.bias"), vec![d], vec![0.0; d]);
        add(&format!("{p}.fc1.weight"), vec![ffn, d], det(ffn * d, b + 7, 0.06));
        add(&format!("{p}.fc1.bias"), vec![ffn], det(ffn, b + 8, 0.02));
        add(&format!("{p}.fc2.weight"), vec![d, ffn], det(d * ffn, b + 9, 0.06));
        add(&format!("{p}.fc2.bias"), vec![d], det(d, b + 10, 0.02));
        add(&format!("{p}.final_layer_norm.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.final_layer_norm.bias"), vec![d], vec![0.0; d]);
    }
    add("model.encoder.layer_norm.weight", vec![d], vec![1.0; d]);
    add("model.encoder.layer_norm.bias", vec![d], vec![0.0; d]);
    add("model.decoder.embed_tokens.weight", vec![vocab, d], det(vocab * d, 900, 0.08));
    add("model.decoder.embed_positions.weight", vec![448, d], det(448 * d, 901, 0.02));
    for l in 0..layers {
        let p = format!("model.decoder.layers.{l}");
        let b = 300 + l * 41;
        add(&format!("{p}.self_attn.q_proj.weight"), vec![d, d], det(d * d, b, 0.08));
        add(&format!("{p}.self_attn.q_proj.bias"), vec![d], det(d, b + 1, 0.02));
        add(&format!("{p}.self_attn.k_proj.weight"), vec![d, d], det(d * d, b + 2, 0.08));
        add(&format!("{p}.self_attn.v_proj.weight"), vec![d, d], det(d * d, b + 3, 0.08));
        add(&format!("{p}.self_attn.v_proj.bias"), vec![d], det(d, b + 4, 0.02));
        add(&format!("{p}.self_attn.out_proj.weight"), vec![d, d], det(d * d, b + 5, 0.08));
        add(&format!("{p}.self_attn.out_proj.bias"), vec![d], det(d, b + 6, 0.02));
        add(&format!("{p}.self_attn_layer_norm.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.self_attn_layer_norm.bias"), vec![d], vec![0.0; d]);
        add(&format!("{p}.encoder_attn.q_proj.weight"), vec![d, d], det(d * d, b + 7, 0.08));
        add(&format!("{p}.encoder_attn.q_proj.bias"), vec![d], det(d, b + 8, 0.02));
        add(&format!("{p}.encoder_attn.k_proj.weight"), vec![d, d], det(d * d, b + 9, 0.08));
        add(&format!("{p}.encoder_attn.v_proj.weight"), vec![d, d], det(d * d, b + 10, 0.08));
        add(&format!("{p}.encoder_attn.v_proj.bias"), vec![d], det(d, b + 11, 0.02));
        add(&format!("{p}.encoder_attn.out_proj.weight"), vec![d, d], det(d * d, b + 12, 0.08));
        add(&format!("{p}.encoder_attn.out_proj.bias"), vec![d], det(d, b + 13, 0.02));
        add(&format!("{p}.encoder_attn_layer_norm.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.encoder_attn_layer_norm.bias"), vec![d], vec![0.0; d]);
        add(&format!("{p}.fc1.weight"), vec![ffn, d], det(ffn * d, b + 14, 0.06));
        add(&format!("{p}.fc1.bias"), vec![ffn], det(ffn, b + 15, 0.02));
        add(&format!("{p}.fc2.weight"), vec![d, ffn], det(d * ffn, b + 16, 0.06));
        add(&format!("{p}.fc2.bias"), vec![d], det(d, b + 17, 0.02));
        add(&format!("{p}.final_layer_norm.weight"), vec![d], vec![1.0; d]);
        add(&format!("{p}.final_layer_norm.bias"), vec![d], vec![0.0; d]);
    }
    add("model.decoder.layer_norm.weight", vec![d], vec![1.0; d]);
    add("model.decoder.layer_norm.bias", vec![d], vec![0.0; d]);

    let refs: Vec<(&str, &[usize], &[f32])> = owned
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
        .collect();
    write_safetensors(dir, &refs)?;
    let _ = dh;
    Ok(())
}

#[test]
fn load_cpu_whisper_transcribes_and_is_deterministic() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_whisper(dir.path(), 64, 2, 128, 1, 32, 80).unwrap();
    let mut engine = AsrEngine::load_cpu(dir.path(), Some("q4_1")).unwrap();
    assert_eq!(engine.info().family, ModelFamily::Whisper);
    let audio = pcm(0.5);
    let opts = TranscribeOptions {
        language: Some("en".into()),
        max_tokens: 4,
        ..Default::default()
    };
    let (t1, tm1) = engine.transcribe(&audio, &opts).unwrap();
    assert_eq!(tm1.enc_frames, 1500);
    assert!(tm1.n_tokens <= 4);
    let (t2, tm2) = engine.transcribe(&audio, &opts).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(tm1.n_tokens, tm2.n_tokens);
    // Default quant is `hybrid` (F16 encoder / Q8_0 decoder) and must load too.
    let mut hybrid = AsrEngine::load_cpu(dir.path(), None).unwrap();
    let _ = hybrid.transcribe(&audio, &opts).unwrap();
}

#[test]
fn load_cpu_whisper_stream_smoke() {
    let dir = tempfile::tempdir().unwrap();
    build_tiny_whisper(dir.path(), 64, 2, 128, 1, 32, 80).unwrap();
    let mut engine = AsrEngine::load_cpu(dir.path(), Some("q4_1")).unwrap();
    let opts = TranscribeOptions {
        language: Some("en".into()),
        max_tokens: 2,
        ..Default::default()
    };
    let mut stream = engine.stream(StreamConfig { transcribe: opts, ..Default::default() });
    let audio = pcm(1.0);
    let mut deltas = String::new();
    for chunk in audio.chunks(8_000) {
        let u = stream.push_pcm(chunk).unwrap();
        deltas.push_str(&u.committed_delta);
    }
    let u = stream.finalize().unwrap();
    deltas.push_str(&u.committed_delta);
    assert_eq!(deltas, u.committed);
}

#[cfg(not(any(feature = "gpu", feature = "cuda")))]
#[test]
fn whisper_auto_fallback_uses_cpu_without_gpu() {
    // Standard Whisper geometry (head_dim=64, vocab 51865, 1500 source positions) is eligible
    // for automatic CPU fallback when no ASR-capable GPU exists.
    let dir = tempfile::tempdir().unwrap();
    build_tiny_whisper(dir.path(), 64, 1, 128, 1, 51865, 128).unwrap();
    let mut engine = AsrEngine::load(dir.path(), Some("q4_1"), None).unwrap();
    assert_eq!(engine.info().family, ModelFamily::Whisper);
    let (_, tm) = engine
        .transcribe(
            &pcm(0.3),
            &TranscribeOptions { language: Some("en".into()), max_tokens: 1, ..Default::default() },
        )
        .unwrap();
    assert!(tm.enc_frames > 0);

    // A non-standard geometry (vocab 32) is rejected for auto selection but still loads when
    // `--device cpu` / `load_cpu` is explicit.
    let dir2 = tempfile::tempdir().unwrap();
    build_tiny_whisper(dir2.path(), 64, 2, 128, 1, 32, 80).unwrap();
    let err = match AsrEngine::load(dir2.path(), Some("q4_1"), None) {
        Ok(_) => panic!("expected Whisper auto refusal for non-standard vocab"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("--device cpu"), "unexpected error: {err}");
    let _ = AsrEngine::load_cpu(dir2.path(), Some("q4_1")).unwrap();
}
