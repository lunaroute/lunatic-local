//! Real-checkpoint CPU FP32 oracle vs MLX golden fixture parity tests (`#[ignore]`).
//!
//! Run with:
//!   cargo test --release -p lunatic-tts --features metal --test oracle_parity -- --ignored --nocapture

use lunatic_tts::{
    format_chat_text, inspect_model, mel_spectrogram_24k, Qwen3TtsCpu, StopReason,
    SynthesizeOptions, TtsEngine, TtsModelType, TtsSampleParams,
};
use std::path::PathBuf;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("LUNATIC_TTS_FIXTURES_DIR")
            .expect("set LUNATIC_TTS_FIXTURES_DIR to generated MLX golden fixtures directory"),
    )
}

fn read_f32_fixture(name: &str) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(fixtures_dir().join(name)).expect("read fixture");
    let ndim = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let mut off = 4;
    let mut shape = Vec::with_capacity(ndim);
    let mut count = 1usize;
    for _ in 0..ndim {
        let d = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        shape.push(d);
        count *= d;
        off += 4;
    }
    let mut vals = Vec::with_capacity(count);
    for i in 0..count {
        vals.push(f32::from_le_bytes(bytes[off + i * 4..off + (i + 1) * 4].try_into().unwrap()));
    }
    (shape, vals)
}

fn read_i32_fixture(name: &str) -> (Vec<usize>, Vec<i32>) {
    let bytes = std::fs::read(fixtures_dir().join(name)).expect("read fixture");
    let ndim = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    let mut off = 4;
    let mut shape = Vec::with_capacity(ndim);
    let mut count = 1usize;
    for _ in 0..ndim {
        let d = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        shape.push(d);
        count *= d;
        off += 4;
    }
    let mut vals = Vec::with_capacity(count);
    for i in 0..count {
        vals.push(i32::from_le_bytes(bytes[off + i * 4..off + (i + 1) * 4].try_into().unwrap()));
    }
    (shape, vals)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "len mismatch {} vs {}", a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn find_snapshot(repo_dir: &str) -> PathBuf {
    let home = std::env::var("HOME").unwrap();
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub")
        .join(repo_dir)
        .join("snapshots");
    let mut entries: Vec<_> = std::fs::read_dir(&snaps)
        .unwrap_or_else(|e| panic!("read {}: {e}", snaps.display()))
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    entries.sort();
    entries.pop().expect("no snapshot found")
}

#[test]
#[ignore]
fn oracle_06b_matches_mlx_fixtures_end_to_end() -> anyhow::Result<()> {
    let dir = find_snapshot("models--mlx-community--Qwen3-TTS-12Hz-0.6B-Base-bf16");
    let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;

    // 1. Exact Qwen2 tokenizer parity (all 9 languages + NFC + Arabic + digits/punct + chat/instruct)
    let tok_json: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(
        fixtures_dir().join("tokenizer_qwen2.json"),
    )?)?;
    for row in &tok_json {
        let name = row["name"].as_str().unwrap();
        let text = row["text"].as_str().unwrap();
        let expected: Vec<u32> = row["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = tok.encode(text)?;
        assert_eq!(got, expected, "tokenizer mismatch for '{name}' ({text:?})");
    }
    println!("[PASS] Tokenizer: {}/{} exact ID matches", tok_json.len(), tok_json.len());

    // 2. Mel spectrogram parity
    let (_, ref_24k) = read_f32_fixture("ref_24k.f32");
    let (mel_shape, mel_ref) = read_f32_fixture("mel_06b.f32");
    let (mel_got, mel_t) = mel_spectrogram_24k(&ref_24k)?;
    assert_eq!([mel_t, 128], mel_shape.as_slice());
    let mel_cos = cosine(&mel_got, &mel_ref);
    let mel_max = max_abs(&mel_got, &mel_ref);
    println!("[CHECK] Mel: frames={mel_t} cos={mel_cos:.6} max_abs={mel_max:.4e}");
    assert!(mel_cos >= 0.9999 && mel_max < 5e-3, "mel parity failed");

    // 3. Load CPU FP32 oracle
    let cpu = Qwen3TtsCpu::load(&dir)?;
    let se = cpu.speaker_encoder.as_ref().unwrap();
    let (emb, b0, mfa, asp) = se.forward_with_intermediates(&mel_got, mel_t)?;
    let (_, b0_ref) = read_f32_fixture("ecapa_block0.f32");
    let (_, mfa_ref) = read_f32_fixture("ecapa_mfa.f32");
    let (_, asp_ref) = read_f32_fixture("ecapa_asp.f32");
    let (_, emb_ref) = read_f32_fixture("spk_emb_06b.f32");
    let asp_flat: Vec<f32> = asp_ref; // [2*1536, 1]
    println!(
        "[CHECK] ECAPA: b0_cos={:.6} mfa_cos={:.6} asp_cos={:.6} emb_cos={:.6} emb_max={:.4e}",
        cosine(&b0, &b0_ref),
        cosine(&mfa, &mfa_ref),
        cosine(&asp, &asp_flat),
        cosine(&emb, &emb_ref),
        max_abs(&emb, &emb_ref),
    );
    assert!(cosine(&emb, &emb_ref) >= 0.9999, "ECAPA embedding parity failed");

    // 4. Prompt input_embeds parity (auto & english)
    let chat_ids = tok.encode(&format_chat_text("Hello world."))?;
    for lang in ["auto", "english"] {
        let (p_shape, p_ref) = read_f32_fixture(&format!("prompt_{lang}_06b.f32"));
        let (_, pad_ref) = read_f32_fixture(&format!("tts_pad_{lang}_06b.f32"));
        let (p_got, pad_got, seq_len) = cpu.build_prefill(&chat_ids, None, lang, None, Some(&emb))?;
        assert_eq!([seq_len, cpu.cfg.talker.hidden_size], p_shape.as_slice());
        let p_cos = cosine(&p_got, &p_ref);
        let pad_cos = cosine(&pad_got, &pad_ref);
        println!("[CHECK] Prompt ({lang}): seq={seq_len} cos={p_cos:.6} pad_cos={pad_cos:.6}");
        assert!(p_cos >= 0.9999 && pad_cos >= 0.9999);
    }

    // 5. Talker prefill + 4-step forced-code logits + Code Predictor 15-head logits
    let (_, forced_flat) = read_i32_fixture("forced_codes_06b.i32"); // [4, 16]
    let (_, t_logits_ref) = read_f32_fixture("talker_steps_logits_06b.f32"); // [4, 3072]
    let (_, cp_logits_ref) = read_f32_fixture("cp_steps_logits_06b.f32"); // [4, 15, 2048]
    let (prefill, tts_pad, p_len) = cpu.build_prefill(&chat_ids, None, "english", None, Some(&emb))?;

    let mut t_cache = cpu.talker.make_cache();
    let mut cp_cache = cpu.predictor.make_cache();
    let mut cur_emb = prefill;
    let mut cur_len = p_len;
    let vocab = cpu.cfg.talker.vocab_size;
    let cp_vocab = cpu.cfg.talker.code_predictor_config.vocab_size;
    let h = cpu.cfg.talker.hidden_size;

    for step in 0..4 {
        let (logits, hidden) = cpu.talker.forward_embeds(&cur_emb, cur_len, &mut t_cache)?;
        let ref_row = &t_logits_ref[step * vocab..(step + 1) * vocab];
        let cos = cosine(&logits, ref_row);
        let got_top = {
            let mut m = logits.clone();
            model::qwen3_tts::sampling::apply_talker_masks(&mut m, cpu.cfg.talker.codec_eos_token_id, &[], 1.0, 0);
            model::qwen3_tts::sampling::sample_logits(&m, &TtsSampleParams::greedy(), &mut model::qwen3_tts::TtsRng::new(1))
        };
        let exp_c0 = forced_flat[step * 16] as u32;
        println!("[CHECK] Talker step {step}: cos={cos:.6} got_c0={got_top} exp_c0={exp_c0}");
        assert!(cos >= 0.9999, "talker step {step} cos={cos}");
        assert_eq!(got_top, exp_c0, "talker step {step} greedy mismatch");

        let c0_emb = cpu.talker.codec_embed_row(exp_c0).to_vec();
        let mut cap = Vec::new();
        let got_codes = cpu.predictor.predict_frame(
            exp_c0,
            &hidden,
            &c0_emb,
            &TtsSampleParams::greedy(),
            &mut model::qwen3_tts::TtsRng::new(1),
            &mut cp_cache,
            Some(&mut cap),
        )?;
        for ci in 0..15 {
            let r_off = (step * 15 + ci) * cp_vocab;
            let c_cos = cosine(&cap[ci], &cp_logits_ref[r_off..r_off + cp_vocab]);
            let exp_ci = forced_flat[step * 16 + ci + 1] as u32;
            assert!(c_cos >= 0.999, "cp step {step}.{ci} cos={c_cos}");
            assert_eq!(got_codes[ci + 1], exp_ci, "cp step {step}.{ci} greedy mismatch");
        }
        println!("[PASS] CP step {step}: 15/15 exact greedy codes & cos >= 0.999");

        let mut next_emb = tts_pad.clone();
        for d in 0..h {
            next_emb[d] += c0_emb[d];
        }
        cpu.predictor.add_residual_codec_embeds(&got_codes, &mut next_emb);
        cur_emb = next_emb;
        cur_len = 1;
    }

    // 6. Vocoder full & 4-frame streaming parity on 80 frames (crossing SWA=72 boundary)
    let (_, voc_flat) = read_i32_fixture("voc_codes_80.i32"); // [16, 80]
    let (_, wav_full_ref) = read_f32_fixture("voc_full_80.f32");
    let (_, wav_stream_ref) = read_f32_fixture("voc_stream_80.f32");
    let mut frames = Vec::with_capacity(80);
    for t in 0..80 {
        let mut f = Vec::with_capacity(16);
        for q in 0..16 {
            f.push(voc_flat[q * 80 + t] as u32);
        }
        frames.push(f);
    }
    let wav_full = cpu.vocoder.decode_full(&frames)?;
    let full_cos = cosine(&wav_full, &wav_full_ref);
    let full_max = max_abs(&wav_full, &wav_full_ref);
    println!("[CHECK] Vocoder full (80f): cos={full_cos:.6} max_abs={full_max:.4e}");
    assert!(full_cos >= 0.9999 && full_max < 1e-3);

    let mut vstate = cpu.vocoder.make_state();
    let mut wav_stream = Vec::with_capacity(wav_full.len());
    for chunk in frames.chunks(4) {
        wav_stream.extend_from_slice(&cpu.vocoder.streaming_step(chunk, &mut vstate)?);
    }
    let st_cos = cosine(&wav_stream, &wav_stream_ref);
    let st_vs_full = max_abs(&wav_stream, &wav_full);
    println!("[CHECK] Vocoder stream4 (80f): cos_vs_mlx={st_cos:.6} max_vs_full={st_vs_full:.4e}");
    assert!(st_cos >= 0.9999 && st_vs_full < 1e-4);

    Ok(())
}

#[test]
#[ignore]
fn oracle_rejects_mlx_8bit_and_loads_hf_17b_and_custom_voice() -> anyhow::Result<()> {
    // 1. MLX 8-bit must fail loudly with a clear diagnostic
    let d8 = find_snapshot("models--mlx-community--Qwen3-TTS-12Hz-1.7B-Base-8bit");
    let err = TtsEngine::load_cpu(&d8).err().expect("MLX 8-bit must be rejected");
    println!("[PASS] MLX 8-bit rejected: {err}");
    assert!(err.to_string().contains("MLX pre-quantized") || err.to_string().contains("unsupported"));

    // 2. Standard HF 0.6B-CustomVoice loads & runs 2 frames cleanly
    let dcv = find_snapshot("models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice");
    let info_cv = inspect_model(&dcv)?.unwrap();
    assert_eq!(info_cv.variant, TtsModelType::CustomVoice);
    assert!(!info_cv.supports_voice_cloning);
    let mut eng_cv = TtsEngine::load_cpu(&dcv)?;
    let (pcm, tm) = eng_cv.synthesize(
        "Hello.",
        &SynthesizeOptions {
            language: "english",
            voice: Some("ryan"),
            max_tokens: 2,
            temperature: 0.0,
            streaming_chunk_frames: 2,
            ..Default::default()
        },
    )?;
    assert_eq!(tm.stop_reason, StopReason::MaxTokens);
    assert!(!tm.eos_hit);
    assert_eq!(pcm.len(), 2 * 1920);
    assert!(pcm.iter().all(|v| v.is_finite()));
    println!("[PASS] HF 0.6B-CustomVoice CPU smoke: {} samples, {:?}, speakers={:?}", pcm.len(), tm.stop_reason, info_cv.speakers);

    // 3. Standard HF 1.7B-Base loads & validates small_to_mtp_projection + enc_dim=2048
    let d17 = find_snapshot("models--Qwen--Qwen3-TTS-12Hz-1.7B-Base");
    let info_17 = inspect_model(&d17)?.unwrap();
    assert_eq!(info_17.variant, TtsModelType::Base);
    assert_eq!(info_17.model_size, "1b7");
    let eng_17 = TtsEngine::load_cpu(&d17)?;
    let (_, ref_24k) = read_f32_fixture("ref_24k.f32");
    let spk = eng_17.encode_speaker(&ref_24k)?;
    assert_eq!(spk.dim(), 2048);
    println!("[PASS] HF 1.7B-Base CPU smoke: speaker dim={}", spk.dim());

    Ok(())
}
