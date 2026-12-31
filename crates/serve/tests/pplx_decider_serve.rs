#![cfg(feature = "vulkan")]
//! End-to-end `serve::Engine` and `/v1/systemone` + `/v1/decisions` integration tests
//! for Perplexity `pplx-decider-v4` (both GGUF and HF safetensors directory with `--quant q8_0`).

use anyhow::Result;
use half::bf16;
use serde_json::json;
use std::path::Path;
use std::sync::{Arc, Mutex};

fn synth_bf16(n: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
        out.extend_from_slice(&bf16::from_f32(u * scale).to_bits().to_le_bytes());
    }
    out
}
fn gen_f32(n: usize, seed: u64, base: f32, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
            base + u * amp
        })
        .collect()
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}
fn bf16_from_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes()).collect()
}

fn build_byte_level_vocab() -> (Vec<String>, serde_json::Value) {
    // 256 byte tokens (0..256) mapped directly to UTF-8 bytes via GPT2/Qwen byte-level BPE or simple chars,
    // plus special tokens 256..260.
    let mut tokens: Vec<String> = Vec::with_capacity(264);
    let mut vocab_map = serde_json::Map::new();
    // Standard printable ASCII + whitespace + fallback bytes (matching GPT-2 byte alphabet)
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(161u8..=172);
    bs.extend(174u8..=255);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_ch = [' '; 256];
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        byte_to_ch[b as usize] = char::from_u32(c).unwrap();
    }
    for b in 0..256usize {
        let s = byte_to_ch[b].to_string();
        vocab_map.insert(s.clone(), json!(b));
        tokens.push(s);
    }
    let specials = [
        (256usize, "<|endoftext|>"),
        (257, "<|im_start|>"),
        (258, "<|im_end|>"),
        (259, "<|fim_middle|>"),
        (260, "<|fim_suffix|>"),
        (261, "<|vision_start|>"),
        (262, "<|image_pad|>"),
        (263, "<|vision_end|>"),
    ];
    let mut added = Vec::new();
    for (id, s) in specials {
        tokens.push(s.to_string());
        vocab_map.insert(s.to_string(), json!(id));
        added.push(json!({"id": id, "content": s, "special": true}));
    }
    let tok_json = json!({
        "version": "1.0",
        "model": { "type": "BPE", "vocab": vocab_map, "merges": [] },
        "added_tokens": added
    });
    (tokens, tok_json)
}

fn build_synthetic_hf_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let (tokens, tok_json) = build_byte_level_vocab();
    let vocab = tokens.len();
    let e = 256usize;
    let ff = 256usize;
    let n_layer = 4usize;
    let n_head = 2usize;
    let n_kv = 1usize;
    let hd = 256usize;
    let ds = 128usize;
    let nk = 1usize;
    let nv = 2usize;
    let ck = 4usize;
    let kd = nk * ds;
    let vd = nv * ds;
    let cd = 2 * kd + vd;
    let n_codes = 8usize;

    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["Qwen3_5Model"],
            "model_type": "qwen3_5",
            "dtype": "bfloat16",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": e,
                "intermediate_size": ff,
                "num_hidden_layers": n_layer,
                "num_attention_heads": n_head,
                "num_key_value_heads": n_kv,
                "head_dim": hd,
                "rms_norm_eps": 1e-6,
                "partial_rotary_factor": 0.25,
                "rope_parameters": { "rope_theta": 10000000.0, "mrope_section": [11, 11, 10], "mrope_interleaved": true },
                "full_attention_interval": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "linear_conv_kernel_dim": ck,
                "linear_key_head_dim": ds,
                "linear_num_key_heads": nk,
                "linear_num_value_heads": nv,
                "linear_value_head_dim": ds,
                "max_position_embeddings": 2048,
                "vocab_size": vocab,
                "eos_token_id": 256
            }
        }))?,
    )?;
    std::fs::write(
        dir.join("decision_config.json"),
        serde_json::to_string_pretty(&json!({
            "format_version": 2,
            "attention_mode": "noncausal_full_attention",
            "pooling": "last",
            "temperature": 1.25,
            "max_pixels": 1638400,
            "codes": ["A", "B", "C", "D", "E", "F", "G", "H"]
        }))?,
    )?;
    std::fs::write(
        dir.join("joint_config.json"),
        serde_json::to_string_pretty(&json!({
            "version": 4,
            "template": "joint-chunked-readout-v1",
            "marker": "<|fim_suffix|>",
            "separator": "<|fim_middle|>"
        }))?,
    )?;
    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;

    let write_st = |path: &Path, items: Vec<(String, &str, Vec<usize>, Vec<u8>)>| -> Result<()> {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in items {
            let start = data.len();
            data.extend_from_slice(&bytes);
            let end = data.len();
            hdr.insert(name, json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }));
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + data.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&data);
        std::fs::write(path, out)?;
        Ok(())
    };

    let mut seed = 900u64;
    let mut ns = || {
        seed += 23;
        seed
    };

    write_st(
        &dir.join("readout.safetensors"),
        vec![("weight".into(), "BF16", vec![n_codes, e], synth_bf16(n_codes * e, ns(), 0.2))],
    )?;

    let mut st: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    st.push(("language_model.embed_tokens.weight".into(), "BF16", vec![vocab, e], synth_bf16(vocab * e, ns(), 0.25)));
    st.push(("language_model.norm.weight".into(), "BF16", vec![e], bf16_from_f32(&gen_f32(e, ns(), 0.0, 0.2))));
    for il in 0..n_layer {
        let lp = |s: &str| format!("language_model.layers.{il}.{s}");
        st.push((lp("input_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&gen_f32(e, ns(), 0.0, 0.2))));
        st.push((lp("post_attention_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&gen_f32(e, ns(), 0.0, 0.2))));
        if (il + 1) % 4 != 0 {
            st.push((lp("linear_attn.in_proj_qkv.weight"), "BF16", vec![cd, e], synth_bf16(cd * e, ns(), 0.08)));
            st.push((lp("linear_attn.in_proj_z.weight"), "BF16", vec![vd, e], synth_bf16(vd * e, ns(), 0.08)));
            st.push((lp("linear_attn.in_proj_a.weight"), "BF16", vec![nv, e], synth_bf16(nv * e, ns(), 0.08)));
            st.push((lp("linear_attn.in_proj_b.weight"), "BF16", vec![nv, e], synth_bf16(nv * e, ns(), 0.08)));
            st.push((lp("linear_attn.conv1d.weight"), "BF16", vec![cd, 1, ck], synth_bf16(cd * ck, ns(), 0.15)));
            st.push((lp("linear_attn.A_log"), "F32", vec![nv], f32_bytes(&gen_f32(nv, ns(), -0.3, 0.4))));
            st.push((lp("linear_attn.dt_bias"), "BF16", vec![nv], bf16_from_f32(&gen_f32(nv, ns(), -0.5, 0.4))));
            st.push((lp("linear_attn.norm.weight"), "BF16", vec![ds], bf16_from_f32(&gen_f32(ds, ns(), 1.0, 0.2))));
            st.push((lp("linear_attn.out_proj.weight"), "BF16", vec![e, vd], synth_bf16(e * vd, ns(), 0.08)));
        } else {
            st.push((lp("self_attn.q_proj.weight"), "BF16", vec![2 * n_head * hd, e], synth_bf16(2 * n_head * hd * e, ns(), 0.08)));
            st.push((lp("self_attn.k_proj.weight"), "BF16", vec![n_kv * hd, e], synth_bf16(n_kv * hd * e, ns(), 0.08)));
            st.push((lp("self_attn.v_proj.weight"), "BF16", vec![n_kv * hd, e], synth_bf16(n_kv * hd * e, ns(), 0.08)));
            st.push((lp("self_attn.o_proj.weight"), "BF16", vec![e, n_head * hd], synth_bf16(e * n_head * hd, ns(), 0.08)));
            st.push((lp("self_attn.q_norm.weight"), "BF16", vec![hd], bf16_from_f32(&gen_f32(hd, ns(), 0.0, 0.2))));
            st.push((lp("self_attn.k_norm.weight"), "BF16", vec![hd], bf16_from_f32(&gen_f32(hd, ns(), 0.0, 0.2))));
        }
        st.push((lp("mlp.gate_proj.weight"), "BF16", vec![ff, e], synth_bf16(ff * e, ns(), 0.08)));
        st.push((lp("mlp.up_proj.weight"), "BF16", vec![ff, e], synth_bf16(ff * e, ns(), 0.08)));
        st.push((lp("mlp.down_proj.weight"), "BF16", vec![e, ff], synth_bf16(e * ff, ns(), 0.08)));
    }
    write_st(&dir.join("model.safetensors"), st)?;
    Ok(())
}

#[test]
fn pplx_decider_serve_hf_dir_and_systemone_decisions_endpoints() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("pplx_serve_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    build_synthetic_hf_dir(&dir)?;

    let mut eng = serve::Engine::open(&dir, 1024)?;
    assert!(eng.is_decision_only());
    assert_eq!(eng.model_dialect(), serve::ModelDialect::PplxDeciderV4);

    // /v1/models surface gating: decision-only
    let models = serve::http::format_models_list_with_surfaces(
        &eng.model_name,
        1,
        eng.max_model_len,
        eng.supports_vision(),
        eng.is_decision_only(),
    );
    assert_eq!(models["data"][0]["surfaces"], json!(["decisions", "systemone"]));

    // Chat/generation rejected on decision-only engine
    assert!(eng.eval_logits(&[1, 2, 3]).is_err());
    let shared = Arc::new(Mutex::new(eng));

    // /v1/systemone with noul, choice, score, and null state
    let body = serde_json::to_vec(&json!({
        "state": "Customer reports 401 error <|fim_suffix|> after key rotation.",
        "questions": {
            "urgent": { "type": "noul", "instructions": "Is the customer blocked?" },
            "team": {
                "type": "choice",
                "criteria": { "billing": "Charges", "support": "API errors", "sales": null }
            },
            "severity": { "type": "score", "criteria": ["low", "med", "high"] }
        }
    }))?;
    let parsed = serve::decisions::parse_systemone_request("application/json", false, &body)
        .map_err(|e| anyhow::anyhow!("parse_systemone: {:?}", e.body))?;
    let metrics = serve::decisions::evaluate_decisions(&shared, &parsed.input, &parsed.questions, false)
        .map_err(|e| anyhow::anyhow!("eval_systemone: {:?}", e.body))?;
    assert_eq!(metrics.answers.len(), 3);
    assert!(metrics.input_tokens > 0);
    let resp = serve::decisions::format_systemone_response(
        &metrics.model_name,
        &parsed.questions,
        &metrics.answers,
        metrics.input_tokens,
        0,
    );
    let p_noul = resp["answers"]["urgent"]["noul"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&p_noul));
    assert!(resp["answers"]["team"]["choice"].is_string());
    let score = resp["answers"]["severity"]["score"].as_f64().unwrap();
    assert!((0.0..=2.0).contains(&score));

    // /v1/decisions OpenAI surface works identically
    let oai_body = serde_json::to_vec(&json!({
        "input": "Customer reports 401 error after key rotation.",
        "questions": [
            { "type": "predicate", "name": "blocked", "instructions": "Is the customer blocked?" },
            {
                "type": "choice",
                "name": "team",
                "choices": [
                    { "value": "billing", "description": "Charges" },
                    { "value": "support", "description": "API errors" }
                ]
            }
        ]
    }))?;
    let oai_parsed = serve::decisions::parse_openai_decision(&oai_body)
        .map_err(|e| anyhow::anyhow!("parse_oai: {:?}", e.body))?;
    let oai_metrics = serve::decisions::evaluate_decisions(&shared, &oai_parsed.input, &oai_parsed.questions, true)
        .map_err(|e| anyhow::anyhow!("eval_oai: {:?}", e.body))?;
    assert_eq!(oai_metrics.answers.len(), 2);

    // JSON-array batching & multi-request coalescing match solo Separate probabilities cleanly
    let arr_body = serde_json::to_vec(&json!([
        {
            "state": "Customer reports 401 error <|fim_suffix|> after key rotation.",
            "questions": { "urgent": { "type": "noul", "instructions": "Is the customer blocked?" } }
        },
        {
            "state": "Please send an invoice copy for last month.",
            "questions": {
                "team": { "type": "choice", "criteria": { "billing": "Charges", "support": "API errors" } }
            }
        }
    ]))?;
    let batch_parsed = serve::decisions::parse_systemone_batch_if_array("application/json", false, &arr_body)
        .map_err(|e| anyhow::anyhow!("parse_batch: {:?}", e.body))?
        .expect("expected JSON array batch");
    assert_eq!(batch_parsed.len(), 2);
    let refs: Vec<_> = batch_parsed
        .iter()
        .map(|r| (&r.input, r.questions.as_slice(), true))
        .collect();
    let batch_outs = serve::decisions::evaluate_pplx_decisions_batch(&shared, &refs);
    assert_eq!(batch_outs.len(), 2);
    let m0 = batch_outs[0].as_ref().expect("batch[0] ok");
    let solo0 = serve::decisions::evaluate_decisions(&shared, &batch_parsed[0].input, &batch_parsed[0].questions, true)
        .map_err(|e| anyhow::anyhow!("solo0: {:?}", e.body))?;
    let r_b0 = serve::decisions::format_systemone_response(&m0.model_name, &batch_parsed[0].questions, &m0.answers, m0.input_tokens, 0);
    let r_s0 = serve::decisions::format_systemone_response(&solo0.model_name, &batch_parsed[0].questions, &solo0.answers, solo0.input_tokens, 0);
    let p_b0 = r_b0["answers"]["urgent"]["noul"].as_f64().unwrap();
    let p_s0 = r_s0["answers"]["urgent"]["noul"].as_f64().unwrap();
    assert!((p_b0 - p_s0).abs() < 1e-4, "batched vs solo drifted: {p_b0} vs {p_s0}");

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
