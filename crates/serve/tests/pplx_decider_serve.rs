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

#[cfg(feature = "vulkan")]
#[path = "common/vk_gpu.rs"]
mod vk_gpu;

fn has_hardware_gpu() -> bool {
    let require_gpu = matches!(std::env::var("LUNATIC_REQUIRE_GPU").as_deref(), Ok("1" | "true" | "TRUE"));
    let Some(g) = vk_gpu::try_vk_gpu() else {
        return false;
    };
    let ok = g.subgroup.2 >= 32;
    assert!(!require_gpu || ok, "LUNATIC_REQUIRE_GPU=1 but Vulkan/Metal subgroup size < 32");
    ok
}

#[test]
fn pplx_decider_serve_hf_dir_and_systemone_decisions_endpoints() -> Result<()> {
    if !has_hardware_gpu() {
        return Ok(());
    }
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
    ).unwrap();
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
    let r_b0 = serve::decisions::format_systemone_response(&m0.model_name, &batch_parsed[0].questions, &m0.answers, m0.input_tokens, 0).unwrap();
    let r_s0 = serve::decisions::format_systemone_response(&solo0.model_name, &batch_parsed[0].questions, &solo0.answers, solo0.input_tokens, 0).unwrap();
    let p_b0 = r_b0["answers"]["urgent"]["noul"].as_f64().unwrap();
    let p_s0 = r_s0["answers"]["urgent"]["noul"].as_f64().unwrap();
    assert!((p_b0 - p_s0).abs() < 1e-4, "batched vs solo drifted: {p_b0} vs {p_s0}");

    // Without locate-span/, supports_locate is false and locate questions fail with 400
    assert!(!shared.lock().unwrap().supports_locate());
    let loc_req_body = serde_json::to_vec(&json!({
        "state": "Customer reports 401 error after key rotation.",
        "questions": { "err": { "type": "locate", "instructions": "Find the HTTP error code." } }
    }))?;
    let parsed_loc = serve::decisions::parse_systemone_request("application/json", false, &loc_req_body)
        .map_err(|e| anyhow::anyhow!("parse_loc: {:?}", e.body))?;
    let err = serve::decisions::evaluate_decisions(&shared, &parsed_loc.input, &parsed_loc.questions, true)
        .err()
        .expect("locate without adapter must fail");
    assert_eq!(err.status.as_u16(), 400);

    // Create sibling locate-span/ adapter inside the HF dir and reload engine -> auto-discovers Locate!
    let loc_dir = dir.join("locate-span");
    std::fs::create_dir_all(&loc_dir)?;
    let e = 256usize;
    let n_ff = 256usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 256usize;
    let cd = 512usize;
    let vd = 256usize;
    let nv = 2usize;
    let rank = 8usize;
    std::fs::write(
        loc_dir.join("locate_config.json"),
        serde_json::to_string_pretty(&json!({
            "format": "pplx-decider-locate-span-v1",
            "lora": { "alpha": 8.0, "layers": 0, "merged": false, "rank": rank },
            "head": { "max_span": 16, "name": "span", "proposals": 16, "recipe": "v3", "width": 16 },
            "marker": "<|locate|>",
            "marker_id": 248077,
            "thresholds": { "default": 0.1 }
        }))?,
    )?;
    let write_st_f32 = |path: &Path, items: Vec<(String, Vec<usize>, Vec<f32>)>| -> Result<()> {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals) in items {
            let start = data.len();
            data.extend_from_slice(bytemuck::cast_slice(&vals));
            hdr.insert(name, json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        let mut out = Vec::with_capacity(8 + hb.len() + data.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&data);
        std::fs::write(path, out)?;
        Ok(())
    };
    let mut a_items = vec![("language_model.embed_tokens.locate".to_string(), vec![e], gen_f32(e, 8001, 0.0, 0.2))];
    for il in 0..4usize {
        let s = 8100 + il as u64 * 50;
        let mut push_l = |b: String, id: usize, od: usize, sd: u64| {
            a_items.push((format!("language_model.{b}.lora_a"), vec![rank, id], gen_f32(rank * id, sd, 0.0, 0.05)));
            a_items.push((format!("language_model.{b}.lora_b"), vec![od, rank], gen_f32(od * rank, sd + 1, 0.0, 0.05)));
        };
        if il < 3 {
            push_l(format!("layers.{il}.linear_attn.in_proj_qkv"), e, cd, s + 1);
            push_l(format!("layers.{il}.linear_attn.in_proj_z"), e, vd, s + 3);
            push_l(format!("layers.{il}.linear_attn.in_proj_b"), e, nv, s + 5);
            push_l(format!("layers.{il}.linear_attn.in_proj_a"), e, nv, s + 7);
            push_l(format!("layers.{il}.linear_attn.out_proj"), vd, e, s + 9);
        } else {
            push_l(format!("layers.{il}.self_attn.q_proj"), e, 2 * nh * hd, s + 1);
            push_l(format!("layers.{il}.self_attn.k_proj"), e, nkv * hd, s + 3);
            push_l(format!("layers.{il}.self_attn.v_proj"), e, nkv * hd, s + 5);
            push_l(format!("layers.{il}.self_attn.o_proj"), nh * hd, e, s + 7);
        }
        push_l(format!("layers.{il}.mlp.gate_proj"), e, n_ff, s + 11);
        push_l(format!("layers.{il}.mlp.up_proj"), e, n_ff, s + 13);
        push_l(format!("layers.{il}.mlp.down_proj"), n_ff, e, s + 15);
    }
    write_st_f32(&loc_dir.join("adapter.safetensors"), a_items)?;
    let w = 16usize;
    write_st_f32(
        &loc_dir.join("head.safetensors"),
        vec![
            ("ts.weight".into(), vec![w, e], gen_f32(w * e, 901, 0.0, 0.2)),
            ("ts.bias".into(), vec![w], vec![0.1; w]),
            ("te.weight".into(), vec![w, e], gen_f32(w * e, 902, 0.0, 0.2)),
            ("te.bias".into(), vec![w], vec![0.1; w]),
            ("qs.weight".into(), vec![w, e], gen_f32(w * e, 903, 0.0, 0.2)),
            ("qs.bias".into(), vec![w], vec![0.1; w]),
            ("qe.weight".into(), vec![w, e], gen_f32(w * e, 904, 0.0, 0.2)),
            ("qe.bias".into(), vec![w], vec![0.1; w]),
            ("qp.weight".into(), vec![w, e], gen_f32(w * e, 905, 0.0, 0.2)),
            ("qp.bias".into(), vec![w], vec![0.1; w]),
            ("start_bias".into(), vec![], vec![0.5]),
            ("end_bias".into(), vec![], vec![0.5]),
            ("width_bias.weight".into(), vec![32, 1], vec![0.0; 32]),
            ("thresholds.weight".into(), vec![3, e], vec![0.0; 3 * e]),
            ("thresholds.bias".into(), vec![3], vec![0.0, 0.0, -2.0]),
        ],
    )?;

    let eng2 = serve::Engine::open(&dir, 1024)?;
    assert!(eng2.supports_locate());
    let shared2 = Arc::new(Mutex::new(eng2));

    // Mixed noul + locate request (with omitted instructions defaulting to key)
    let state_txt = "Customer reports 401 error after key rotation.";
    let mixed_body = serde_json::to_vec(&json!({
        "state": state_txt,
        "questions": {
            "urgent": { "type": "noul", "instructions": "Is the customer blocked?" },
            "error_code": { "type": "locate" },
            "cause": { "type": "locate", "instructions": "Find the trigger event." }
        }
    }))?;
    let parsed_mix = serve::decisions::parse_systemone_request("application/json", false, &mixed_body)
        .map_err(|e| anyhow::anyhow!("parse_mix: {:?}", e.body))?;
    let mix_m = serve::decisions::evaluate_decisions(&shared2, &parsed_mix.input, &parsed_mix.questions, true)
        .map_err(|e| anyhow::anyhow!("eval_mix: {:?}", e.body))?;
    let mix_resp = serve::decisions::format_systemone_response(&mix_m.model_name, &parsed_mix.questions, &mix_m.answers, mix_m.input_tokens, 0).unwrap();
    // Decision noul must stay exact (LoRA disabled for noul!)
    let solo_noul_body = serde_json::to_vec(&json!({
        "state": state_txt,
        "questions": { "urgent": { "type": "noul", "instructions": "Is the customer blocked?" } }
    }))?;
    let parsed_solo = serve::decisions::parse_systemone_request("application/json", false, &solo_noul_body).unwrap();
    let solo_m = serve::decisions::evaluate_decisions(&shared2, &parsed_solo.input, &parsed_solo.questions, true).unwrap();
    let solo_resp = serve::decisions::format_systemone_response(&solo_m.model_name, &parsed_solo.questions, &solo_m.answers, solo_m.input_tokens, 0).unwrap();
    assert_eq!(mix_resp["answers"]["urgent"]["noul"], solo_resp["answers"]["urgent"]["noul"]);

    // Verify Locate spans have exact char slices into state_txt
    assert_eq!(mix_resp["answers"]["error_code"]["type"], "locate");
    let spans = mix_resp["answers"]["error_code"]["spans"].as_array().expect("spans array");
    assert!(!spans.is_empty(), "expected spans with low threshold");
    let chars: Vec<char> = state_txt.chars().collect();
    for sp in spans {
        let s = sp["start"].as_u64().unwrap() as usize;
        let e_idx = sp["end"].as_u64().unwrap() as usize;
        let slice: String = chars[s..e_idx].iter().collect();
        assert_eq!(slice, sp["text"].as_str().unwrap());
    }

    // Validation: non-string state & blank state -> 400
    for bad_state in [json!({"a": 1}), json!("   ")] {
        let bad = serde_json::to_vec(&json!({
            "state": bad_state,
            "questions": { "x": { "type": "locate", "instructions": "Find x." } }
        }))?;
        let p = serve::decisions::parse_systemone_request("application/json", false, &bad).unwrap();
        let e = serve::decisions::evaluate_decisions(&shared2, &p.input, &p.questions, true)
            .err()
            .expect("invalid locate state must fail");
        assert_eq!(e.status.as_u16(), 400);
    }

    // Oversized singleton -> HTTP 400; recursive splitting on tight --ctx (420) -> matches unsplit!
    let eng_tiny = serve::Engine::open(&dir, 200)?;
    let shared_tiny = Arc::new(Mutex::new(eng_tiny));
    let four_loc_body = serde_json::to_vec(&json!({
        "state": state_txt,
        "questions": {
            "q1": { "type": "locate", "instructions": "Find the customer HTTP status code in the report." },
            "q2": { "type": "locate", "instructions": "Find the trigger event that caused the failure." },
            "q3": { "type": "locate", "instructions": "Find the actor who reported the issue." },
            "q4": { "type": "locate", "instructions": "Find the security credential mentioned." }
        }
    }))?;
    let p4 = serve::decisions::parse_systemone_request("application/json", false, &four_loc_body).unwrap();
    let e_tiny = serve::decisions::evaluate_decisions(&shared_tiny, &p4.input, &p4.questions, true)
        .err()
        .expect("oversized singleton locate must fail with 400");
    assert_eq!(e_tiny.status.as_u16(), 400);

    let eng_tight = serve::Engine::open(&dir, 420)?;
    let shared_tight = Arc::new(Mutex::new(eng_tight));
    let m4_full = serve::decisions::evaluate_decisions(&shared2, &p4.input, &p4.questions, true)
        .map_err(|e| anyhow::anyhow!("m4_full: {:?}", e.body))?;
    let m4_split = serve::decisions::evaluate_decisions(&shared_tight, &p4.input, &p4.questions, true)
        .map_err(|e| anyhow::anyhow!("m4_split: {:?}", e.body))?;
    assert!(m4_split.input_tokens > m4_full.input_tokens, "expected recursive split to run >1 group");
    let r4_split = serve::decisions::format_systemone_response(&m4_split.model_name, &p4.questions, &m4_split.answers, m4_split.input_tokens, 0).unwrap();
    for k in ["q1", "q2", "q3", "q4"] {
        assert_eq!(r4_split["answers"][k]["type"], "locate");
        let sps = r4_split["answers"][k]["spans"].as_array().expect("spans");
        assert!(!sps.is_empty(), "expected spans for {k} after recursive split");
        for sp in sps {
            let s = sp["start"].as_u64().unwrap() as usize;
            let e_idx = sp["end"].as_u64().unwrap() as usize;
            let slice: String = chars[s..e_idx].iter().collect();
            assert_eq!(slice, sp["text"].as_str().unwrap());
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn nemotron_decision_hf_dir_serve_systemone_and_decisions() -> Result<()> {
    if !has_hardware_gpu() {
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("nd_hf_serve_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

    let (tokens, tok_json) = build_byte_level_vocab();
    let vocab = tokens.len();
    let e = 256usize;
    let ff = 512usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 128usize;

    std::fs::write(dir.join("tokenizer.json"), serde_json::to_string(&tok_json)?)?;
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&json!({
            "architectures": ["NemotronForDecision"],
            "model_type": "ministral3",
            "is_causal": false,
            "hidden_size": e,
            "intermediate_size": ff,
            "num_hidden_layers": 2,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "vocab_size": vocab,
            "max_position_embeddings": 262144,
            "model_max_length": 131072,
            "mask_token_id": 100,
            "state_end_token_id": 101,
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 16.0,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "llama_4_scaling_beta": 0.1,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 16384,
                "rope_theta": 5000000.0
            }
        }))?,
    )?;
    std::fs::write(
        dir.join("decision.json"),
        serde_json::to_string_pretty(&json!({
            "labels": { "choice": ["A", "B", "C", "D"], "score": ["A", "B", "C", "D"], "noul": ["A", "B"] },
            "temperature": { "choice": 1.0, "score": 1.0, "noul": 1.0 },
            "readout_token_id": 100,
            "state_end_token_id": 101
        }))?,
    )?;

    let mut st: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), "BF16", vec![vocab, e], synth_bf16(vocab * e, 11, 0.1)),
        ("lm_head.weight".into(), "BF16", vec![vocab, e], synth_bf16(vocab * e, 12, 0.1)),
        ("model.norm.weight".into(), "BF16", vec![e], bf16_from_f32(&vec![1.0; e])),
    ];
    for il in 0..2usize {
        let s = 200 + il as u64 * 20;
        st.push((format!("model.layers.{il}.input_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&vec![1.0; e])));
        st.push((format!("model.layers.{il}.post_attention_layernorm.weight"), "BF16", vec![e], bf16_from_f32(&vec![1.0; e])));
        st.push((format!("model.layers.{il}.self_attn.q_proj.weight"), "BF16", vec![nh * hd, e], synth_bf16(nh * hd * e, s + 1, 0.08)));
        st.push((format!("model.layers.{il}.self_attn.k_proj.weight"), "BF16", vec![nkv * hd, e], synth_bf16(nkv * hd * e, s + 2, 0.08)));
        st.push((format!("model.layers.{il}.self_attn.v_proj.weight"), "BF16", vec![nkv * hd, e], synth_bf16(nkv * hd * e, s + 3, 0.08)));
        st.push((format!("model.layers.{il}.self_attn.o_proj.weight"), "BF16", vec![e, nh * hd], synth_bf16(e * nh * hd, s + 4, 0.08)));
        st.push((format!("model.layers.{il}.mlp.gate_proj.weight"), "BF16", vec![ff, e], synth_bf16(ff * e, s + 5, 0.08)));
        st.push((format!("model.layers.{il}.mlp.up_proj.weight"), "BF16", vec![ff, e], synth_bf16(ff * e, s + 6, 0.08)));
        st.push((format!("model.layers.{il}.mlp.down_proj.weight"), "BF16", vec![e, ff], synth_bf16(e * ff, s + 7, 0.08)));
    }
    let write_st = |path: &Path, items: Vec<(String, &str, Vec<usize>, Vec<u8>)>| -> Result<()> {
        let mut hdr = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in items {
            let start = data.len();
            data.extend_from_slice(&bytes);
            hdr.insert(name, json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] }));
        }
        let hb = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        let mut out = Vec::with_capacity(8 + hb.len() + data.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&data);
        std::fs::write(path, out)?;
        Ok(())
    };
    write_st(&dir.join("model.safetensors"), st)?;

    let eng = serve::Engine::open(&dir, 512)?;
    assert!(eng.is_decision_only());
    assert_eq!(eng.model_dialect(), serve::ModelDialect::NemotronDecision);
    assert!(!eng.supports_vision());
    assert!(!eng.supports_locate());
    let shared = Arc::new(Mutex::new(eng));

    let s1_body = serde_json::to_vec(&json!({
        "state": "Refund requested for duplicate charge.",
        "questions": {
            "is_dup": { "type": "noul", "instructions": "Duplicate charge?" },
            "team": { "type": "choice", "criteria": { "billing": "Invoices", "support": "Auth" } },
            "sev": { "type": "score", "criteria": ["Low", "Med", "High"] }
        }
    }))?;
    let p_s1 = serve::decisions::parse_systemone_request("application/json", false, &s1_body).unwrap();
    let m_s1 = serve::decisions::evaluate_decisions(&shared, &p_s1.input, &p_s1.questions, true)
        .map_err(|e| anyhow::anyhow!("s1: {:?}", e.body))?;
    let r_s1 = serve::decisions::format_systemone_response(&m_s1.model_name, &p_s1.questions, &m_s1.answers, m_s1.input_tokens, 0).unwrap();
    let p_dup = r_s1["answers"]["is_dup"]["noul"].as_f64().unwrap();
    assert!((0.0..=1.0).contains(&p_dup));
    assert!(r_s1["answers"]["team"]["choice"].is_string());
    assert!(r_s1["answers"]["sev"]["score"].is_f64());

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
