//! Metal and Vulkan GPU live parity, recorded-replay, SWA wrap, and cancellation tests.
//!
//! Synthetic tests run in normal CI (skipping gracefully on headless hosts without a supported GPU
//! unless `LUNATIC_REQUIRE_GPU=1`). Real-checkpoint parity tests are `#[ignore]`.

#[cfg(any(
    all(feature = "gpu", target_os = "macos"),
    all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda"))
))]
mod common {
    pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    pub fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    fn write_safetensors_f32(path: &std::path::Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> anyhow::Result<()> {
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        for (name, shape, data) in tensors {
            let nbytes = data.len() * 4;
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [off, off + nbytes],
                }),
            );
            off += nbytes;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        while !hdr_bytes.len().is_multiple_of(8) {
            hdr_bytes.push(b' ');
        }
        let mut buf = Vec::with_capacity(8 + hdr_bytes.len() + off);
        buf.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&hdr_bytes);
        for (_, _, data) in tensors {
            for &v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, buf)?;
        Ok(())
    }

    pub fn build_synthetic_checkpoint(dir: &std::path::Path, cp_h: usize) -> anyhow::Result<()> {
        std::fs::create_dir_all(dir.join("speech_tokenizer"))?;
        let mut vocab = serde_json::Map::new();
        let mut extra = 0u32;
        for b in 0u8..=255u8 {
            let cpt = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                b as u32
            } else {
                let c = 256 + extra;
                extra += 1;
                c
            };
            vocab.insert(char::from_u32(cpt).unwrap().to_string(), serde_json::json!(b as u64));
        }
        std::fs::write(dir.join("vocab.json"), serde_json::Value::Object(vocab).to_string())?;
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\n")?;
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{
              "add_bos_token": false,
              "added_tokens_decoder": {
                "256": {"content": "<|im_start|>", "special": true},
                "257": {"content": "<|im_end|>", "special": true},
                "260": {"content": "<tts_pad>", "special": true},
                "261": {"content": "<tts_bos>", "special": true},
                "262": {"content": "<tts_text_eod>", "special": true}
              }
            }"#,
        )?;
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "model_type": "qwen3_tts",
                "tts_model_type": "custom_voice",
                "tts_model_size": "1b7",
                "tts_pad_token_id": 260,
                "tts_bos_token_id": 261,
                "tts_eos_token_id": 262,
                "talker_config": {
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "num_code_groups": 4,
                    "text_hidden_size": 64,
                    "text_vocab_size": 280,
                    "vocab_size": 1088,
                    "codec_pad_id": 1048,
                    "codec_bos_id": 1049,
                    "codec_eos_token_id": 1050,
                    "codec_think_id": 1054,
                    "codec_nothink_id": 1055,
                    "codec_think_bos_id": 1056,
                    "codec_think_eos_id": 1057,
                    "codec_language_id": {"english": 1051, "spanish": 1052},
                    "spk_id": {"ryan": 1060},
                    "code_predictor_config": {
                        "vocab_size": 64,
                        "hidden_size": cp_h,
                        "intermediate_size": 64,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 2,
                        "num_key_value_heads": 1,
                        "head_dim": 16,
                        "num_code_groups": 4
                    }
                }
            })
            .to_string(),
        )?;
        std::fs::write(
            dir.join("speech_tokenizer/config.json"),
            serde_json::json!({
                "output_sample_rate": 24000,
                "decoder_config": {
                    "latent_dim": 160,
                    "codebook_dim": 64,
                    "codebook_size": 64,
                    "decoder_dim": 64,
                    "hidden_size": 64,
                    "intermediate_size": 128,
                    "head_dim": 16,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "num_hidden_layers": 2,
                    "num_quantizers": 4,
                    "num_semantic_quantizers": 1,
                    "sliding_window": 4,
                    "upsampling_ratios": [2, 2],
                    "upsample_rates": [2, 2, 2, 2]
                }
            })
            .to_string(),
        )?;

        let det = |seed: u64, n: usize, scale: f32| -> Vec<f32> {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).max(1);
            (0..n)
                .map(|i| {
                    s ^= s >> 12;
                    s ^= s << 25;
                    s ^= s >> 27;
                    let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
                    ((u * 2.0 - 1.0) + ((i % 7) as f32 - 3.0) * 0.05) * scale
                })
                .collect()
        };
        let ones_jitter = |seed: u64, n: usize| -> Vec<f32> {
            det(seed, n, 0.15).into_iter().map(|v| 1.0 + v).collect()
        };

        let mut root = Vec::new();
        let push = |t: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: &str, shape: &[usize], scale: f32, norm_like: bool| {
            let n: usize = shape.iter().product();
            let h = name.bytes().fold(14695981039346656037u64, |a, b| (a ^ b as u64).wrapping_mul(1099511628211));
            let data = if norm_like { ones_jitter(h, n) } else { det(h, n, scale) };
            t.push((name.to_string(), shape.to_vec(), data));
        };

        push(&mut root, "talker.model.text_embedding.weight", &[280, 64], 0.2, false);
        push(&mut root, "talker.model.codec_embedding.weight", &[1088, 64], 0.2, false);
        push(&mut root, "talker.text_projection.linear_fc1.weight", &[64, 64], 0.15, false);
        push(&mut root, "talker.text_projection.linear_fc1.bias", &[64], 0.05, false);
        push(&mut root, "talker.text_projection.linear_fc2.weight", &[64, 64], 0.15, false);
        push(&mut root, "talker.text_projection.linear_fc2.bias", &[64], 0.05, false);
        for i in 0..2 {
            let p = format!("talker.model.layers.{i}");
            push(&mut root, &format!("{p}.input_layernorm.weight"), &[64], 1.0, true);
            push(&mut root, &format!("{p}.post_attention_layernorm.weight"), &[64], 1.0, true);
            push(&mut root, &format!("{p}.self_attn.q_proj.weight"), &[64, 64], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.k_proj.weight"), &[32, 64], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.v_proj.weight"), &[32, 64], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.o_proj.weight"), &[64, 64], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.q_norm.weight"), &[16], 1.0, true);
            push(&mut root, &format!("{p}.self_attn.k_norm.weight"), &[16], 1.0, true);
            push(&mut root, &format!("{p}.mlp.gate_proj.weight"), &[128, 64], 0.12, false);
            push(&mut root, &format!("{p}.mlp.up_proj.weight"), &[128, 64], 0.12, false);
            push(&mut root, &format!("{p}.mlp.down_proj.weight"), &[64, 128], 0.12, false);
        }
        push(&mut root, "talker.model.norm.weight", &[64], 1.0, true);
        push(&mut root, "talker.codec_head.weight", &[1088, 64], 0.15, false);

        if cp_h != 64 {
            push(&mut root, "talker.code_predictor.small_to_mtp_projection.weight", &[cp_h, 64], 0.15, false);
            push(&mut root, "talker.code_predictor.small_to_mtp_projection.bias", &[cp_h], 0.05, false);
        }
        for i in 0..3 {
            push(&mut root, &format!("talker.code_predictor.model.codec_embedding.{i}.weight"), &[64, 64], 0.2, false);
            push(&mut root, &format!("talker.code_predictor.lm_head.{i}.weight"), &[64, cp_h], 0.15, false);
        }
        for i in 0..2 {
            let p = format!("talker.code_predictor.model.layers.{i}");
            push(&mut root, &format!("{p}.input_layernorm.weight"), &[cp_h], 1.0, true);
            push(&mut root, &format!("{p}.post_attention_layernorm.weight"), &[cp_h], 1.0, true);
            push(&mut root, &format!("{p}.self_attn.q_proj.weight"), &[32, cp_h], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.k_proj.weight"), &[16, cp_h], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.v_proj.weight"), &[16, cp_h], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.o_proj.weight"), &[cp_h, 32], 0.12, false);
            push(&mut root, &format!("{p}.self_attn.q_norm.weight"), &[16], 1.0, true);
            push(&mut root, &format!("{p}.self_attn.k_norm.weight"), &[16], 1.0, true);
            push(&mut root, &format!("{p}.mlp.gate_proj.weight"), &[64, cp_h], 0.12, false);
            push(&mut root, &format!("{p}.mlp.up_proj.weight"), &[64, cp_h], 0.12, false);
            push(&mut root, &format!("{p}.mlp.down_proj.weight"), &[cp_h, 64], 0.12, false);
        }
        push(&mut root, "talker.code_predictor.model.norm.weight", &[cp_h], 1.0, true);
        write_safetensors_f32(&dir.join("model.safetensors"), &root)?;

        let mut tok = Vec::new();
        push(&mut tok, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", &[64, 32], 0.25, false);
        push(&mut tok, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", &[64], 1.0, true);
        push(&mut tok, "decoder.quantizer.rvq_first.output_proj.weight", &[64, 32, 1], 0.15, false);
        push(&mut tok, "decoder.quantizer.rvq_first.output_proj.bias", &[64], 0.03, false);
        for i in 0..3 {
            push(&mut tok, &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"), &[64, 32], 0.25, false);
            push(&mut tok, &format!("decoder.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"), &[64], 1.0, true);
        }
        push(&mut tok, "decoder.quantizer.rvq_rest.output_proj.weight", &[64, 32, 1], 0.15, false);
        push(&mut tok, "decoder.quantizer.rvq_rest.output_proj.bias", &[64], 0.03, false);
        push(&mut tok, "decoder.pre_conv.conv.weight", &[160, 64, 3], 0.12, false);
        push(&mut tok, "decoder.pre_conv.conv.bias", &[160], 0.02, false);
        push(&mut tok, "decoder.pre_transformer.input_proj.weight", &[64, 160], 0.12, false);
        push(&mut tok, "decoder.pre_transformer.input_proj.bias", &[64], 0.02, false);
        for i in 0..2 {
            let p = format!("decoder.pre_transformer.layers.{i}");
            push(&mut tok, &format!("{p}.input_layernorm.weight"), &[64], 1.0, true);
            push(&mut tok, &format!("{p}.post_attention_layernorm.weight"), &[64], 1.0, true);
            push(&mut tok, &format!("{p}.self_attn.q_proj.weight"), &[64, 64], 0.12, false);
            push(&mut tok, &format!("{p}.self_attn.k_proj.weight"), &[32, 64], 0.12, false);
            push(&mut tok, &format!("{p}.self_attn.v_proj.weight"), &[32, 64], 0.12, false);
            push(&mut tok, &format!("{p}.self_attn.o_proj.weight"), &[64, 64], 0.12, false);
            push(&mut tok, &format!("{p}.self_attn_layer_scale.scale"), &[64], 1.0, true);
            push(&mut tok, &format!("{p}.mlp.gate_proj.weight"), &[128, 64], 0.12, false);
            push(&mut tok, &format!("{p}.mlp.up_proj.weight"), &[128, 64], 0.12, false);
            push(&mut tok, &format!("{p}.mlp.down_proj.weight"), &[64, 128], 0.12, false);
            push(&mut tok, &format!("{p}.mlp_layer_scale.scale"), &[64], 1.0, true);
        }
        push(&mut tok, "decoder.pre_transformer.norm.weight", &[64], 1.0, true);
        push(&mut tok, "decoder.pre_transformer.output_proj.weight", &[160, 64], 0.12, false);
        push(&mut tok, "decoder.pre_transformer.output_proj.bias", &[160], 0.02, false);
        for i in 0..2 {
            let p = format!("decoder.upsample.{i}");
            push(&mut tok, &format!("{p}.0.conv.weight"), &[160, 160, 2], 0.12, false);
            push(&mut tok, &format!("{p}.0.conv.bias"), &[160], 0.02, false);
            push(&mut tok, &format!("{p}.1.dwconv.conv.weight"), &[160, 1, 7], 0.12, false);
            push(&mut tok, &format!("{p}.1.dwconv.conv.bias"), &[160], 0.02, false);
            push(&mut tok, &format!("{p}.1.norm.weight"), &[160], 1.0, true);
            push(&mut tok, &format!("{p}.1.norm.bias"), &[160], 0.03, false);
            push(&mut tok, &format!("{p}.1.pwconv1.weight"), &[640, 160], 0.08, false);
            push(&mut tok, &format!("{p}.1.pwconv1.bias"), &[640], 0.02, false);
            push(&mut tok, &format!("{p}.1.pwconv2.weight"), &[160, 640], 0.08, false);
            push(&mut tok, &format!("{p}.1.pwconv2.bias"), &[160], 0.02, false);
            push(&mut tok, &format!("{p}.1.gamma"), &[160], 1.0, true);
        }
        push(&mut tok, "decoder.decoder.0.conv.weight", &[64, 160, 7], 0.10, false);
        push(&mut tok, "decoder.decoder.0.conv.bias", &[64], 0.02, false);
        let dims = [(64usize, 32usize), (32, 16), (16, 8), (8, 4)];
        for (bi, (in_d, out_d)) in dims.into_iter().enumerate() {
            let p = format!("decoder.decoder.{}", bi + 1);
            push(&mut tok, &format!("{p}.block.0.alpha"), &[in_d], 0.1, false);
            push(&mut tok, &format!("{p}.block.0.beta"), &[in_d], 0.1, false);
            push(&mut tok, &format!("{p}.block.1.conv.weight"), &[in_d, out_d, 4], 0.10, false);
            push(&mut tok, &format!("{p}.block.1.conv.bias"), &[out_d], 0.02, false);
            for u in 0..3 {
                let up = format!("{p}.block.{}", u + 2);
                push(&mut tok, &format!("{up}.act1.alpha"), &[out_d], 0.1, false);
                push(&mut tok, &format!("{up}.act1.beta"), &[out_d], 0.1, false);
                push(&mut tok, &format!("{up}.conv1.conv.weight"), &[out_d, out_d, 7], 0.10, false);
                push(&mut tok, &format!("{up}.conv1.conv.bias"), &[out_d], 0.02, false);
                push(&mut tok, &format!("{up}.act2.alpha"), &[out_d], 0.1, false);
                push(&mut tok, &format!("{up}.act2.beta"), &[out_d], 0.1, false);
                push(&mut tok, &format!("{up}.conv2.conv.weight"), &[out_d, out_d, 1], 0.10, false);
                push(&mut tok, &format!("{up}.conv2.conv.bias"), &[out_d], 0.02, false);
            }
        }
        push(&mut tok, "decoder.decoder.5.alpha", &[4], 0.1, false);
        push(&mut tok, "decoder.decoder.5.beta", &[4], 0.1, false);
        push(&mut tok, "decoder.decoder.6.conv.weight", &[1, 4, 7], 0.15, false);
        push(&mut tok, "decoder.decoder.6.conv.bias", &[1], 0.02, false);
        write_safetensors_f32(&dir.join("speech_tokenizer/model.safetensors"), &tok)?;
        Ok(())
    }
}

#[cfg(all(feature = "gpu", target_os = "macos"))]
mod metal_tests {
    use lunatic_tts::{
        format_chat_text, Qwen3TtsCpu, StopReason, SynthesizeOptions, TtsEngine, TtsQuant,
        TtsSampleParams,
    };
    use model::qwen3_tts::TtsRng;
    use model::qwen3_tts_gpu::Qwen3TtsMetal;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(
            std::env::var("LUNATIC_TTS_FIXTURES_DIR")
                .expect("set LUNATIC_TTS_FIXTURES_DIR to generated MLX golden fixtures directory"),
        )
    }

    fn read_f32_fixture(name: &str) -> Vec<f32> {
        let bytes = std::fs::read(fixtures_dir().join(name)).expect("read fixture");
        let ndim = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut off = 4 + 4 * ndim;
        let mut out = Vec::with_capacity((bytes.len() - off) / 4);
        while off + 4 <= bytes.len() {
            out.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        out
    }

    fn read_i32_fixture(name: &str) -> Vec<i32> {
        let bytes = std::fs::read(fixtures_dir().join(name)).expect("read fixture");
        let ndim = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut off = 4 + 4 * ndim;
        let mut out = Vec::with_capacity((bytes.len() - off) / 4);
        while off + 4 <= bytes.len() {
            out.push(i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        out
    }

    use super::common::{build_synthetic_checkpoint, cosine, max_abs};

    fn find_snapshot(repo_dir: &str) -> PathBuf {
        let home = std::env::var("HOME").unwrap();
        let snaps = PathBuf::from(home).join(".cache/huggingface/hub").join(repo_dir).join("snapshots");
        let mut entries: Vec<_> = std::fs::read_dir(&snaps).unwrap().filter_map(|e| e.ok().map(|x| x.path())).collect();
        entries.sort();
        entries.pop().expect("snapshot missing")
    }

    #[test]
    fn metal_device_available_for_tts() {
        if vk::Gpu::new().is_err() && std::env::var_os("LUNATIC_REQUIRE_GPU").is_none() {
            return;
        }
        let devs = lunatic_tts::devices();
        assert!(!devs.is_empty());
        assert_eq!(devs[0].backend, lunatic_tts::BackendKind::Metal);
        assert!(devs[0].memory_bytes > 0);
    }

    #[test]
    fn metal_shader_compiles_all_ops() -> anyhow::Result<()> {
        let Ok(gpu) = vk::Gpu::new() else {
            if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() {
                panic!("Metal GPU required");
            }
            return Ok(());
        };
        let src = include_str!("../../model/src/qwen3_tts.metal");
        let b = gpu.alloc(1024)?;
        let bufs: Vec<&vk::Buf> = vec![&b; 8];
        for op in 0..=24u32 {
            let n_bufs = match op {
                1 | 4 | 10 | 12 | 24 => 5,
                9 | 17 => 6,
                0 | 13 | 15 | 16 | 21 | 22 | 23 => 4,
                2 | 6 | 7 | 11 | 19 => 3,
                3 => 7,
                5 => 2,
                8 => 4,
                14 | 18 => 1,
                20 => 2,
                _ => 1,
            };
            let full = format!("#define OP {op}\n{src}");
            let tg = match op { 0 | 1 | 5 | 21 | 23 | 24 => 256, 2 | 9 | 10 | 13 | 16 | 17 | 22 => 128, 3 | 4 => 32, 8 | 12 => 64, _ => 256 };
            let _ = gpu.native_pipe(&full, &bufs[..n_bufs], 32, tg)
                .unwrap_or_else(|e| panic!("OP {op} compile failed: {e}"));
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn metal_06b_f16_matches_cpu_oracle_and_swa_replay() -> anyhow::Result<()> {
        let dir = find_snapshot("models--mlx-community--Qwen3-TTS-12Hz-0.6B-Base-bf16");
        let tok = tokenizer::Tokenizer::from_hf_dir(&dir)?;
        let gpu = vk::Gpu::new()?;
        let has_m4 = gpu.has_metal4();
        println!("Testing on {} (metal4={has_m4})", gpu.device_name());
        let mut metal = Qwen3TtsMetal::load(gpu, &dir, TtsQuant::F16)?;
        let cpu = Qwen3TtsCpu::load(&dir)?;

        let ref_24k = read_f32_fixture("ref_24k.f32");
        let spk = metal.encode_speaker_24k(&ref_24k)?;
        let chat_ids = tok.encode(&format_chat_text("Hello world."))?;
        let (prefill, tts_pad, p_len) = metal.build_prefill(&chat_ids, None, "english", None, Some(&spk))?;
        let h = cpu.cfg.talker.hidden_size;

        // 1. Batched Talker prefill + 4 decode steps (Metal F16 vs CPU FP32)
        let mut t_cache = cpu.talker.make_cache();
        let (cpu_lg, mut cpu_hd) = cpu.talker.forward_embeds(&prefill, p_len, &mut t_cache)?;
        let (mut gpu_lg, mut gpu_hd) = metal.talker_prefill(&prefill, p_len)?;
        let t_cos = cosine(&gpu_lg, &cpu_lg);
        let hd_cos = cosine(&gpu_hd, &cpu_hd);
        println!("[CHECK] Batched Talker prefill (len={p_len}): logits_cos={t_cos:.6} hidden_cos={hd_cos:.6}");
        assert!(t_cos >= 0.9999 && hd_cos >= 0.9999);

        let forced_flat = read_i32_fixture("forced_codes_06b.i32");
        let mut cp_cache = cpu.predictor.make_cache();
        let mut cur_pos = p_len;
        for step in 0..4 {
            let exp_c0 = forced_flat[step * 16] as u32;
            let got_c0 = {
                let mut m = gpu_lg.clone();
                model::qwen3_tts::sampling::apply_talker_masks(&mut m, cpu.cfg.talker.codec_eos_token_id, &[], 1.0, 0);
                model::qwen3_tts::sampling::sample_logits(&m, &TtsSampleParams::greedy(), &mut TtsRng::new(1))
            };
            assert_eq!(got_c0, exp_c0, "step {step} Metal F16 greedy c0 mismatch");

            let c0_emb = metal.talker_codec_embed_row(exp_c0).to_vec();
            let mut gpu_cp_lg = Vec::new();
            let mut cpu_cp_lg = Vec::new();
            let gpu_codes_fast = metal.predict_frame(exp_c0, &gpu_hd, &c0_emb, &TtsSampleParams::greedy(), &mut TtsRng::new(1), None)?;
            let gpu_codes = metal.predict_frame(exp_c0, &gpu_hd, &c0_emb, &TtsSampleParams::greedy(), &mut TtsRng::new(1), Some(&mut gpu_cp_lg))?;
            let cpu_codes = cpu.predictor.predict_frame(exp_c0, &cpu_hd, &c0_emb, &TtsSampleParams::greedy(), &mut TtsRng::new(1), &mut cp_cache, Some(&mut cpu_cp_lg))?;
            assert_eq!(gpu_codes_fast, cpu_codes, "step {step} Metal F16 1-submit CP vs CPU codes mismatch");
            assert_eq!(gpu_codes, cpu_codes, "step {step} Metal F16 vs CPU codes mismatch");
            let min_cp_cos = gpu_cp_lg.iter().zip(&cpu_cp_lg).map(|(a, b)| cosine(a, b)).fold(1.0f64, f64::min);
            println!("[PASS] Step {step}: c0={got_c0} 15/15 exact codes (1-submit + capture, min_cp_cos={min_cp_cos:.6})");

            let mut next_emb = tts_pad.clone();
            for d in 0..h { next_emb[d] += c0_emb[d]; }
            metal.add_residual_codec_embeds(&gpu_codes, &mut next_emb)?;
            let (gl, gh) = metal.talker_step(&next_emb, cur_pos)?;
            let (cl, ch) = cpu.talker.forward_embeds(&next_emb, 1, &mut t_cache)?;
            assert!(cosine(&gl, &cl) >= 0.999);
            assert!(cosine(&gh, &ch) >= 0.999);
            gpu_lg = gl;
            gpu_hd = gh;
            cpu_hd = ch;
            cur_pos += 1;
        }

        // 2. Vocoder 80 frames (crossing SWA=72 boundary) Metal F16 vs CPU FP32
        let voc_flat = read_i32_fixture("voc_codes_80.i32");
        let mut frames = Vec::with_capacity(80);
        for t in 0..80 {
            frames.push((0..16).map(|q| voc_flat[q * 80 + t] as u32).collect());
        }
        metal.reset_vocoder_state();
        let mut gpu_wav = Vec::with_capacity(80 * 1920);
        for chunk in frames.chunks(4) {
            gpu_wav.extend_from_slice(&metal.vocoder_step(chunk)?);
        }
        let cpu_wav = read_f32_fixture("voc_full_80.f32");
        let v_cos = cosine(&gpu_wav, &cpu_wav);
        let v_max = max_abs(&gpu_wav, &cpu_wav);
        println!("[CHECK] Vocoder stream4 (80f, SWA=72 wrap): cos={v_cos:.6} max_abs={v_max:.4e}");
        assert!(v_cos >= 0.999 && v_max < 0.02);

        // 3. 160-frame continuous streaming test (2x SWA wrap, no NaN/Inf, finite!)
        metal.reset_vocoder_state();
        let mut wav_160 = Vec::with_capacity(160 * 1920);
        for rep in 0..2 {
            let _ = rep;
            for chunk in frames.chunks(4) {
                wav_160.extend_from_slice(&metal.vocoder_step(chunk)?);
            }
        }
        assert_eq!(wav_160.len(), 160 * 1920);
        assert!(wav_160.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        println!("[PASS] Vocoder 160-frame (20s / 2x SWA wrap) streaming clean");

        // 4. Cancellation & immediate reuse isolation
        let cancel = Arc::new(AtomicBool::new(true));
        let mut eng = TtsEngine::load(&dir, Some("f16"), None)?;
        let spk_e = eng.encode_speaker(&ref_24k)?;
        let (_, tm_c) = eng.synthesize("Cancel me.", &SynthesizeOptions {
            language: "english", speaker: Some(&spk_e), cancel: Some(cancel), ..Default::default()
        })?;
        assert_eq!(tm_c.stop_reason, StopReason::Cancelled);
        assert!(!tm_c.eos_hit);
        let (pcm_ok, tm_ok) = eng.synthesize("Hello again.", &SynthesizeOptions {
            language: "english", speaker: Some(&spk_e), max_tokens: 4, temperature: 0.0, streaming_chunk_frames: 4, ..Default::default()
        })?;
        assert_eq!(pcm_ok.len(), 4 * 1920);
        assert!(pcm_ok.iter().all(|v| v.is_finite()));
        println!("[PASS] Cancel + immediate reuse clean ({:?})", tm_ok.stop_reason);
        Ok(())
    }

    #[test]
    #[ignore]
    fn metal_17b_and_custom_voice_q8_smoke() -> anyhow::Result<()> {
        let ref_24k = read_f32_fixture("ref_24k.f32");

        // 1.7B-Base Q8_0 (exercises small_to_mtp_projection + 2048-wide Talker + enc_dim=2048!)
        let d17 = find_snapshot("models--Qwen--Qwen3-TTS-12Hz-1.7B-Base");
        let mut eng17 = TtsEngine::load(&d17, Some("q8_0"), None)?;
        let spk17 = eng17.encode_speaker(&ref_24k)?;
        let (pcm17, tm17) = eng17.synthesize("Hello and welcome to customer support.", &SynthesizeOptions {
            language: "english", speaker: Some(&spk17), max_tokens: 80, seed: 42, ..Default::default()
        })?;
        assert!(!pcm17.is_empty() && pcm17.iter().all(|v| v.is_finite()));
        assert_eq!(tm17.prefix_cache_hit_tokens, 0);
        // Consecutive identical speaker+language call must hit Talker KV prefix cache and match PCM.
        let (pcm17_hit, tm17_hit) = eng17.synthesize("Hello and welcome to customer support.", &SynthesizeOptions {
            language: "english", speaker: Some(&spk17), max_tokens: 80, seed: 42, ..Default::default()
        })?;
        assert!(tm17_hit.prefix_cache_hit_tokens > 0, "expected Talker prefix cache hit");
        assert_eq!(tm17_hit.frames, tm17.frames);
        let p_diff = max_abs(&pcm17, &pcm17_hit);
        assert!(p_diff < 1e-4, "prefix-cached PCM diverged: max_abs={p_diff}");
        // Switching language must miss the prefix cache cleanly.
        let (_, tm17_es) = eng17.synthesize("Hola y bienvenido.", &SynthesizeOptions {
            language: "spanish", speaker: Some(&spk17), max_tokens: 8, seed: 42, ..Default::default()
        })?;
        assert_eq!(tm17_es.prefix_cache_hit_tokens, 0);
        println!("[PASS] 1.7B-Base Q8_0: frames={} audio={:.2}s ttfa={:.1}ms->hit:{:.1}ms prep={:.1}ms prefill={:.1}ms->{:.1}ms prefix_hit={} diff={p_diff:.2e} rtf={:.3} stop={:?}",
            tm17.frames, tm17.audio_s(), tm17.ttfa_ms, tm17_hit.ttfa_ms, tm17.prep_ms, tm17.prefill_ms, tm17_hit.prefill_ms, tm17_hit.prefix_cache_hit_tokens, tm17.rtf(), tm17.stop_reason);

        // 0.6B-CustomVoice Q8_0 (preset speaker 'ryan')
        let dcv = find_snapshot("models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice");
        let mut eng_cv = TtsEngine::load(&dcv, Some("q8_0"), None)?;
        let (pcm_cv, tm_cv) = eng_cv.synthesize("Good morning, how can I help you today?", &SynthesizeOptions {
            language: "english", voice: Some("ryan"), max_tokens: 80, seed: 42, ..Default::default()
        })?;
        assert!(!pcm_cv.is_empty() && pcm_cv.iter().all(|v| v.is_finite()));
        println!("[PASS] 0.6B-CustomVoice Q8_0: frames={} audio={:.2}s ttfa={:.1}ms rtf={:.3} stop={:?}",
            tm_cv.frames, tm_cv.audio_s(), tm_cv.ttfa_ms, tm_cv.rtf(), tm_cv.stop_reason);
        Ok(())
    }


    #[test]
    fn synthetic_checkpoint_metal_matches_cpu_oracle_f16_and_q8() -> anyhow::Result<()> {
        if vk::Gpu::new().is_err() && std::env::var_os("LUNATIC_REQUIRE_GPU").is_none() {
            return Ok(());
        }
        // Test both cp_h == 64 (0.6B direct cp_in->cp_x path) and cp_h == 32 (1.7B small_to_mtp path).
        for cp_h in [64usize, 32usize] {
            let tmp = tempfile::tempdir()?;
            build_synthetic_checkpoint(tmp.path(), cp_h)?;
            let tok = tokenizer::Tokenizer::from_hf_dir(tmp.path())?;
            let cpu = Qwen3TtsCpu::load(tmp.path())?;
            let chat_ids = tok.encode(&format_chat_text("Hello Metal TTS parity check."))?;

            for quant in [TtsQuant::F16, TtsQuant::Q8_0] {
                // Cold .ttsc build followed by warm .ttsc mmap hit.
                let _warm_build = Qwen3TtsMetal::load(vk::Gpu::new()?, tmp.path(), quant)?;
                let mut metal = Qwen3TtsMetal::load(vk::Gpu::new()?, tmp.path(), quant)?;

                let (cpu_pf, _, cpu_len) = cpu.build_prefill(&chat_ids, None, "english", Some("ryan"), None)?;
                let (gpu_pf, _, gpu_len) = metal.build_prefill(&chat_ids, None, "english", Some("ryan"), None)?;
                assert_eq!(cpu_len, gpu_len);
                assert!(cosine(&gpu_pf, &cpu_pf) >= 0.9999, "OP 23 prefill proj cos too low");

                let mut t_cache = cpu.talker.make_cache();
                let (cpu_lg, cpu_hd) = cpu.talker.forward_embeds(&cpu_pf, cpu_len, &mut t_cache)?;
                let (gpu_lg, gpu_hd) = metal.talker_prefill(&gpu_pf, gpu_len)?;
                let min_cos = if quant == TtsQuant::F16 { 0.9995 } else { 0.995 };
                assert!(cosine(&gpu_lg, &cpu_lg) >= min_cos, "cp_h={cp_h} {quant:?} talker logits cos");
                assert!(cosine(&gpu_hd, &cpu_hd) >= min_cos, "cp_h={cp_h} {quant:?} talker hidden cos");

                // 1-submit Code Predictor fast chain vs per-step fallback vs CPU FP32 oracle.
                let c0 = 7u32;
                let c0_emb = metal.talker_codec_embed_row(c0).to_vec();
                let mut gpu_cp_lg = Vec::new();
                let mut cpu_cp_lg = Vec::new();
                let mut cp_cache = cpu.predictor.make_cache();
                let fast_codes = metal.predict_frame(c0, &gpu_hd, &c0_emb, &TtsSampleParams::greedy(), &mut TtsRng::new(1), None)?;
                let step_codes = metal.predict_frame(c0, &gpu_hd, &c0_emb, &TtsSampleParams::greedy(), &mut TtsRng::new(1), Some(&mut gpu_cp_lg))?;
                let _cpu_codes = cpu.predictor.predict_frame(c0, &cpu_hd, &c0_emb, &TtsSampleParams::greedy(), &mut TtsRng::new(1), &mut cp_cache, Some(&mut cpu_cp_lg))?;
                assert_eq!(fast_codes, step_codes, "1-submit CP chain diverged from per-step CP");
                for (gl, cl) in gpu_cp_lg.iter().zip(&cpu_cp_lg) {
                    assert!(cosine(gl, cl) >= min_cos, "cp_h={cp_h} {quant:?} CP logits cos");
                }
                // On-GPU sampler (greedy / top-k / top-p) must match host per-step sampling.
                for params in [TtsSampleParams::xvec_default(), TtsSampleParams::greedy()] {
                    for seed in [1u64, 42u64] {
                        let fast = vulkan.predict_frame(
                            c0, &gpu_hd, &c0_emb, &params, &mut TtsRng::new(seed), None,
                        )?;
                        let mut cap2 = Vec::new();
                        let mut rng2 = TtsRng::new(seed);
                        let slow = vulkan.predict_frame(
                            c0, &gpu_hd, &c0_emb, &params, &mut rng2, Some(&mut cap2),
                        )?;
                        assert_eq!(fast, slow, "GPU sampler diverged from host sampling seed={seed}");
                    }
                }

                // Vocoder streaming across 3x SWA=4 boundary wraps + ConvNeXt OP 13 LayerNorm (dim=160).
                let frames: Vec<Vec<u32>> = (0..12)
                    .map(|t| (0..4).map(|q| ((t * 7 + q * 5) % 64) as u32).collect())
                    .collect();
                let cpu_wav = cpu.vocoder.decode_full(&frames)?;
                metal.reset_vocoder_state();
                let mut gpu_wav = Vec::with_capacity(cpu_wav.len());
                for chunk in frames.chunks(3) {
                    gpu_wav.extend_from_slice(&metal.vocoder_step(chunk)?);
                }
                assert_eq!(gpu_wav.len(), cpu_wav.len());
                assert!(gpu_wav.iter().all(|v| v.is_finite()));
                let v_cos = cosine(&gpu_wav, &cpu_wav);
                let v_max = max_abs(&gpu_wav, &cpu_wav);
                assert!(v_cos >= 0.999 && v_max < 1e-2, "vocoder parity failed: cos={v_cos} max_abs={v_max}");
                // Repeated vocoder runs must produce bit-identical output (catches OP 13 shared-memory races).
                for _ in 0..8 {
                    metal.reset_vocoder_state();
                    let mut again = Vec::with_capacity(cpu_wav.len());
                    for chunk in frames.chunks(3) {
                        again.extend_from_slice(&metal.vocoder_step(chunk)?);
                    }
                    assert_eq!(max_abs(&gpu_wav, &again), 0.0, "non-deterministic vocoder output (race)");
                }
            }

            // End-to-end TtsEngine synthesis: prefix cache hit + non-fast-chain (top_k=0) preservation.
            let mut eng_gpu = TtsEngine::load(tmp.path(), Some("f16"), None)?;
            let mut eng_cpu = TtsEngine::load_cpu(tmp.path())?;
            let greedy_opts = SynthesizeOptions {
                language: "english",
                voice: Some("ryan"),
                max_tokens: 6,
                temperature: 0.0,
                top_k: 25,
                streaming_chunk_frames: 3,
                ..Default::default()
            };
            let (pcm_cpu, _) = eng_cpu.synthesize("Hi there.", &greedy_opts)?;
            let (pcm_cold, tm_cold) = eng_gpu.synthesize("Hi there.", &greedy_opts)?;
            assert_eq!(tm_cold.prefix_cache_hit_tokens, 0);
            assert!(cosine(&pcm_cold, &pcm_cpu) >= 0.999, "end-to-end Metal F16 vs CPU PCM cos");

            let (pcm_warm, tm_warm) = eng_gpu.synthesize("Hi there.", &greedy_opts)?;
            assert!(tm_warm.prefix_cache_hit_tokens > 0, "expected Talker prefix cache hit");
            assert!(max_abs(&pcm_cold, &pcm_warm) < 1e-5, "prefix-cached PCM diverged");

            // Non-fast-chain sampled request (top_k = 0) must NOT invalidate the Talker prefix cache.
            let fallback_opts = SynthesizeOptions {
                temperature: 0.6,
                top_k: 0,
                seed: 7,
                max_tokens: 4,
                ..greedy_opts.clone()
            };
            let (_, tm_fb) = eng_gpu.synthesize("Another line.", &fallback_opts)?;
            assert!(tm_fb.prefix_cache_hit_tokens > 0);
            let (_, tm_after_fb) = eng_gpu.synthesize("Third line.", &greedy_opts)?;
            assert!(tm_after_fb.prefix_cache_hit_tokens > 0, "fallback talker_step invalidated prefix cache");
        }
        Ok(())
    }
}

#[cfg(all(feature = "gpu", not(target_os = "macos"), not(feature = "cuda")))]
mod vulkan_tests {
    use lunatic_tts::{
        format_chat_text, Qwen3TtsCpu, StopReason, SynthesizeOptions, TtsEngine, TtsQuant,
        TtsSampleParams,
    };
    use model::qwen3_tts::TtsRng;
    use model::qwen3_tts_vk::Qwen3TtsVulkan;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    use super::common::{build_synthetic_checkpoint, cosine, max_abs};

    fn env_model_dir() -> Option<PathBuf> {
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
    fn vulkan_device_available_for_tts() {
        if vk::Gpu::new().is_err() && std::env::var_os("LUNATIC_REQUIRE_GPU").is_none() {
            return;
        }
        let Ok(gpu) = vk::Gpu::new() else { return; };
        if !model::tts_vulkan_supported(&gpu) {
            if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() {
                panic!("32-lane Vulkan subgroups required for TTS");
            }
            return;
        }
        let devs = lunatic_tts::devices();
        assert!(
            devs.iter().any(|d| d.backend == lunatic_tts::BackendKind::Vulkan),
            "Vulkan TTS device not reported by devices(): {devs:?}"
        );
        assert!(devs.iter().all(|d| d.memory_bytes > 0 && !d.name.is_empty()));
    }

    #[test]
    fn vulkan_shader_compiles_all_ops() -> anyhow::Result<()> {
        let Ok(gpu) = vk::Gpu::new() else {
            if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() {
                panic!("Vulkan GPU required");
            }
            return Ok(());
        };
        if !model::tts_vulkan_supported(&gpu) {
            return Ok(());
        }
        model::qwen3_tts_vk::compile_all_ops(&gpu)?;
        Ok(())
    }

    #[test]
    fn synthetic_checkpoint_vulkan_matches_cpu_oracle_f16_and_q8() -> anyhow::Result<()> {
        let Ok(gpu) = vk::Gpu::new() else {
            if std::env::var_os("LUNATIC_REQUIRE_GPU").is_some() {
                panic!("Vulkan GPU required");
            }
            return Ok(());
        };
        if !model::tts_vulkan_supported(&gpu) {
            return Ok(());
        }
        drop(gpu);
        // Both cp_h == 64 (0.6B direct cp_in->cp_x path) and cp_h == 32 (1.7B small_to_mtp path).
        for cp_h in [64usize, 32usize] {
            let tmp = tempfile::tempdir()?;
            build_synthetic_checkpoint(tmp.path(), cp_h)?;
            let tok = tokenizer::Tokenizer::from_hf_dir(tmp.path())?;
            let cpu = Qwen3TtsCpu::load(tmp.path())?;
            let chat_ids = tok.encode(&format_chat_text("Hello Vulkan TTS parity check."))?;

            for quant in [TtsQuant::F16, TtsQuant::Q8_0] {
                // Cold .ttsc build followed by warm .ttsc mmap hit.
                let _warm_build = Box::new(Qwen3TtsVulkan::load(vk::Gpu::new()?, tmp.path(), quant)?);
                let mut vulkan = Box::new(Qwen3TtsVulkan::load(vk::Gpu::new()?, tmp.path(), quant)?);

                let (cpu_pf, _, cpu_len) =
                    cpu.build_prefill(&chat_ids, None, "english", Some("ryan"), None)?;
                let (gpu_pf, _, gpu_len) =
                    vulkan.build_prefill(&chat_ids, None, "english", Some("ryan"), None)?;
                assert_eq!(cpu_len, gpu_len);
                assert!(cosine(&gpu_pf, &cpu_pf) >= 0.9999, "OP 23 prefill proj cos too low");

                let mut t_cache = cpu.talker.make_cache();
                let (cpu_lg, cpu_hd) = cpu.talker.forward_embeds(&cpu_pf, cpu_len, &mut t_cache)?;
                let (gpu_lg, gpu_hd) = vulkan.talker_prefill(&gpu_pf, gpu_len)?;
                let min_cos = if quant == TtsQuant::F16 { 0.9995 } else { 0.995 };
                assert!(cosine(&gpu_lg, &cpu_lg) >= min_cos, "cp_h={cp_h} {quant:?} talker logits cos");
                assert!(cosine(&gpu_hd, &cpu_hd) >= min_cos, "cp_h={cp_h} {quant:?} talker hidden cos");

                // 1-submit Code Predictor fast chain vs per-step fallback vs CPU FP32 oracle.
                let c0 = 7u32;
                let c0_emb = vulkan.talker_codec_embed_row(c0).to_vec();
                let mut gpu_cp_lg = Vec::new();
                let mut cpu_cp_lg = Vec::new();
                let mut cp_cache = cpu.predictor.make_cache();
                let fast_codes = vulkan.predict_frame(
                    c0,
                    &gpu_hd,
                    &c0_emb,
                    &TtsSampleParams::greedy(),
                    &mut TtsRng::new(1),
                    None,
                )?;
                let step_codes = vulkan.predict_frame(
                    c0,
                    &gpu_hd,
                    &c0_emb,
                    &TtsSampleParams::greedy(),
                    &mut TtsRng::new(1),
                    Some(&mut gpu_cp_lg),
                )?;
                let _cpu_codes = cpu.predictor.predict_frame(
                    c0,
                    &cpu_hd,
                    &c0_emb,
                    &TtsSampleParams::greedy(),
                    &mut TtsRng::new(1),
                    &mut cp_cache,
                    Some(&mut cpu_cp_lg),
                )?;
                assert_eq!(fast_codes, step_codes, "1-submit CP chain diverged from per-step CP");
                for (gl, cl) in gpu_cp_lg.iter().zip(&cpu_cp_lg) {
                    assert!(cosine(gl, cl) >= min_cos, "cp_h={cp_h} {quant:?} CP logits cos");
                }

                // Vocoder streaming across SWA=4 boundary wraps + ConvNeXt LayerNorm.
                let frames: Vec<Vec<u32>> = (0..12)
                    .map(|t| (0..4).map(|q| ((t * 7 + q * 5) % 64) as u32).collect())
                    .collect();
                let cpu_wav = cpu.vocoder.decode_full(&frames)?;
                vulkan.reset_vocoder_state();
                let mut gpu_wav = Vec::with_capacity(cpu_wav.len());
                for chunk in frames.chunks(3) {
                    gpu_wav.extend_from_slice(&vulkan.vocoder_step(chunk)?);
                }
                assert_eq!(gpu_wav.len(), cpu_wav.len());
                assert!(gpu_wav.iter().all(|v| v.is_finite()));
                let v_cos = cosine(&gpu_wav, &cpu_wav);
                let v_max = max_abs(&gpu_wav, &cpu_wav);
                assert!(
                    v_cos >= 0.999 && v_max < 1e-2,
                    "vocoder parity failed: cos={v_cos} max_abs={v_max}"
                );
                // Repeated vocoder runs must be bit-identical (catches shared-memory races).
                for _ in 0..8 {
                    vulkan.reset_vocoder_state();
                    let mut again = Vec::with_capacity(cpu_wav.len());
                    for chunk in frames.chunks(3) {
                        again.extend_from_slice(&vulkan.vocoder_step(chunk)?);
                    }
                    assert_eq!(max_abs(&gpu_wav, &again), 0.0, "non-deterministic vocoder output (race)");
                }
            }

            // End-to-end TtsEngine synthesis: prefix cache hit + non-fast-chain (top_k=0) preservation.
            let mut eng_gpu = TtsEngine::load(tmp.path(), Some("f16"), None)?;
            let mut eng_cpu = TtsEngine::load_cpu(tmp.path())?;
            let greedy_opts = SynthesizeOptions {
                language: "english",
                voice: Some("ryan"),
                max_tokens: 6,
                temperature: 0.0,
                top_k: 25,
                streaming_chunk_frames: 3,
                ..Default::default()
            };
            let (pcm_cpu, _) = eng_cpu.synthesize("Hi there.", &greedy_opts)?;
            let (pcm_cold, tm_cold) = eng_gpu.synthesize("Hi there.", &greedy_opts)?;
            assert_eq!(tm_cold.prefix_cache_hit_tokens, 0);
            assert!(cosine(&pcm_cold, &pcm_cpu) >= 0.999, "end-to-end Vulkan F16 vs CPU PCM cos");

            let (pcm_warm, tm_warm) = eng_gpu.synthesize("Hi there.", &greedy_opts)?;
            assert!(tm_warm.prefix_cache_hit_tokens > 0, "expected Talker prefix cache hit");
            assert!(max_abs(&pcm_cold, &pcm_warm) < 1e-5, "prefix-cached PCM diverged");

            let fallback_opts = SynthesizeOptions {
                temperature: 0.6,
                top_k: 0,
                seed: 7,
                max_tokens: 4,
                ..greedy_opts.clone()
            };
            let (_, tm_fb) = eng_gpu.synthesize("Another line.", &fallback_opts)?;
            assert!(tm_fb.prefix_cache_hit_tokens > 0);
            let (_, tm_after_fb) = eng_gpu.synthesize("Third line.", &greedy_opts)?;
            assert!(tm_after_fb.prefix_cache_hit_tokens > 0, "fallback talker_step invalidated prefix cache");
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn vulkan_real_checkpoint_greedy_matches_cpu_oracle() -> anyhow::Result<()> {
        let Some(dir) = env_model_dir() else { return Ok(()); };
        let mut gpu = TtsEngine::load(&dir, Some("f16"), None)?;
        assert!(!gpu.is_cpu());
        let mut cpu = TtsEngine::load_cpu(&dir)?;
        let opts = SynthesizeOptions {
            language: "english",
            voice: Some("ryan"),
            max_tokens: 4,
            temperature: 0.0,
            seed: 42,
            streaming_chunk_frames: 4,
            ..Default::default()
        };
        let (pcm_gpu, tm_gpu) = gpu.synthesize("Hello there.", &opts)?;
        let (pcm_cpu, tm_cpu) = cpu.synthesize("Hello there.", &opts)?;
        assert_eq!(tm_gpu.frames, tm_cpu.frames, "frame count mismatch");
        assert_eq!(pcm_gpu.len(), pcm_cpu.len(), "sample count mismatch");
        let max_diff = pcm_gpu
            .iter()
            .zip(&pcm_cpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "greedy 4-frame max sample diff Vulkan vs CPU: {max_diff:.6} (ttfa={:.1}ms prep={:.1}ms prefill={:.1}ms talker={:.1}ms predictor={:.1}ms vocoder={:.1}ms total={:.1}ms)",
            tm_gpu.ttfa_ms, tm_gpu.prep_ms, tm_gpu.prefill_ms, tm_gpu.talker_ms, tm_gpu.predictor_ms,
            tm_gpu.vocoder_ms, tm_gpu.total_ms
        );
        assert!(max_diff < 0.05, "Vulkan vs CPU greedy audio diverged: max_diff={max_diff}");

        // Prefix cache + deterministic repeat.
        let (pcm2, tm2) = gpu.synthesize("Hello there.", &opts)?;
        assert!(tm2.prefix_cache_hit_tokens > 0, "expected Talker prefix cache hit");
        assert!(max_abs(&pcm_gpu, &pcm2) < 1e-5, "prefix-cached PCM diverged");

        // Cancellation check.
        let cancel = Arc::new(AtomicBool::new(true));
        let cancel_opts = SynthesizeOptions {
            cancel: Some(cancel),
            ..opts.clone()
        };
        let (pcm_cancel, tm_cancel) = gpu.synthesize("Hello there.", &cancel_opts)?;
        assert!(pcm_cancel.is_empty());
        assert_eq!(tm_cancel.stop_reason, StopReason::Cancelled);
        Ok(())
    }
}
