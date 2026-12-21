#![cfg(feature = "cuda")]
#![recursion_limit = "256"]
//! End-to-end GPU test for HuggingFace BF16 / FP8 Qwen4 checkpoints using Transformers v5
//! fused 3D MoE expert layout (`experts.gate_up_proj [E, 2*inter, H]` + `experts.down_proj [E, H, inter]`),
//! sharded BF16 PLE Engram tables (`ngram_embedding.shard_0..N.weight`), unconventional shard filenames
//! (`model-00011-weights.safetensors` via `model.safetensors.index.json`), and `tokenizer-compat/tokenizer.json`
//! — matching `ukisai/Swift-Qwen4-35B-A3B` and official BF16 `Qwen/Qwen4-35B-A3B`.
//!
//! Verifies bit-exact parity between fused 3D expert loading and split per-expert loading
//! (`experts.{ei}.{gate_proj,up_proj,down_proj}.weight`) on both `sm_86` and `sm_120a`!

use anyhow::Result;
use cuda::qwen4_config::Qwen4HfConfig;
use cuda::runtime::{has_cuda_gpu, init, Device};
use cuda::safetensors::write_safetensors;
use cuda::{CudaOpts, Qwen4Cuda};
use half::bf16;
use std::path::Path;

fn gen_bf16_bytes(n: usize, seed: u64, scale: f32, bias: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u32 << 24) as f32);
        let v = (u * 2.0 - 1.0) * scale + bias;
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn gen_fp8_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        // Finite non-NaN E4M3 codes (sign bit + small exponent 0..10 + mantissa 0..7)
        let sign = ((s >> 40) & 1) as u8;
        let exp = (((s >> 41) % 10) as u8) + 1;
        let mant = ((s >> 45) & 7) as u8;
        out.push((sign << 7) | (exp << 3) | mant);
    }
    out
}

struct OwnedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_toy_swift_qwen4_hf(dir: &Path, fused_3d_experts: bool, fp8_experts: bool) -> Result<()> {
    std::fs::create_dir_all(dir.join("tokenizer-compat"))?;

    // Minimal valid Qwen4 config matching `ukisai/Swift-Qwen4-35B-A3B` schema:
    // 4 layers (3 GDN + 1 QSA), PLE at 1-indexed layer 2 (0-indexed layer 1), 8 experts top-4,
    // `hidden_size = 128`, `hc_count = 4`, `hc_lowrank = 64`, `moe_intermediate_size = 64` (all multiples of 64 -> repacked!).
    let h = 128usize;
    let hc = 4usize;
    let hc_dim = hc * h; // 512
    let lr = 64usize;
    let vocab = 128usize;
    let n_layers = 4usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 256usize;
    let idx_nh = 4usize;
    let idx_hd = 128usize;
    let nk = 2usize;
    let nv = 4usize;
    let ds = 128usize;
    let cd = 2 * nk * ds + nv * ds; // 1024
    let vd = nv * ds; // 512
    let n_exp = 16usize;
    let top_k = 8usize;
    let inter = 64usize;
    let inter_sh = 64usize;
    let ple_embed_dim = 256usize;
    let ngram_size = 3usize;
    let heads_per_ngram = 2usize;
    let ple_n_heads = (ngram_size - 1) * heads_per_ngram; // 4
    let ple_hdim = ple_embed_dim / ple_n_heads; // 64
    let split_ngram_parts = 4usize;
    let rows_per_shard = 64usize;

    let config_json = serde_json::json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 125,
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "dtype": "bfloat16",
            "bos_token_id": 120,
            "eos_token_id": 120,
            "full_attention_interval": 4,
            "hc_count": hc,
            "hc_lowrank": lr,
            "head_dim": hd,
            "heads_per_ngram": heads_per_ngram,
            "hidden_size": h,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": idx_hd,
            "indexer_kv_heads": 1,
            "indexer_n_heads": idx_nh,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": ds,
            "linear_num_key_heads": nk,
            "linear_num_value_heads": nv,
            "linear_value_head_dim": ds,
            "max_position_embeddings": 4096,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": inter,
            "mtp_num_hidden_layers": 0,
            "ngram_size": ngram_size,
            "num_attention_heads": nh,
            "num_experts": n_exp,
            "num_experts_per_tok": top_k,
            "num_hidden_layers": n_layers,
            "num_key_value_heads": nkv,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": ple_embed_dim,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0
            },
            "shared_expert_intermediate_size": inter_sh,
            "split_ngram_parts": split_ngram_parts,
            "tie_word_embeddings": false,
            "vocab_size": vocab
        }
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&config_json)?)?;

    // Write `tokenizer_config.json` (root) + `tokenizer-compat/tokenizer.json` (matching Swift-Qwen4 repo layout!)
    let tok_cfg = serde_json::json!({
        "tokenizer_class": "Qwen4Tokenizer",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "add_bos_token": false
    });
    std::fs::write(dir.join("tokenizer_config.json"), serde_json::to_string_pretty(&tok_cfg)?)?;
    let mut vocab_map = serde_json::Map::new();
    for i in 0..120usize {
        vocab_map.insert(format!("t{i}"), serde_json::json!(i));
    }
    let tok_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": vocab_map,
            "merges": []
        },
        "added_tokens": [
            { "id": 120, "content": "<|endoftext|>", "special": true },
            { "id": 121, "content": "<|im_start|>", "special": true },
            { "id": 122, "content": "<|im_end|>", "special": true },
            { "id": 123, "content": "<think>", "special": true },
            { "id": 124, "content": "</think>", "special": true },
            { "id": 125, "content": "<|image_pad|>", "special": true }
        ]
    });
    std::fs::write(
        dir.join("tokenizer-compat/tokenizer.json"),
        serde_json::to_string_pretty(&tok_json)?,
    )?;

    let mut shard_a: Vec<OwnedTensor> = Vec::new(); // model-00001-of-00002.safetensors
    let mut shard_b: Vec<OwnedTensor> = Vec::new(); // model-00011-weights.safetensors (unconventional name like Swift!)
    let mut seed = 4201u64;
    let mut push_bf16 = |dst: &mut Vec<OwnedTensor>, name: String, shape: Vec<usize>, scale: f32, bias: f32| {
        let ne: usize = shape.iter().product();
        seed += 1;
        dst.push(OwnedTensor {
            name,
            dtype: "BF16",
            shape,
            bytes: gen_bf16_bytes(ne, seed, scale, bias),
        });
    };
    let push_i64 = |dst: &mut Vec<OwnedTensor>, name: String, vals: &[i64]| {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        dst.push(OwnedTensor { name, dtype: "I64", shape: vec![vals.len()], bytes });
    };

    let pfx = "model.language_model.";
    push_bf16(&mut shard_a, format!("{pfx}embed_tokens.weight"), vec![vocab, h], 0.25, 0.0);
    push_bf16(&mut shard_a, "lm_head.weight".into(), vec![vocab, h], 0.15, 0.0);
    push_bf16(&mut shard_a, format!("{pfx}hyper_connection_mixer.hc_norm.weight"), vec![hc_dim], 0.05, 0.0);
    push_bf16(&mut shard_a, format!("{pfx}hyper_connection_mixer.input_mix_weight_down.weight"), vec![lr, hc_dim], 0.05, 0.0);
    push_bf16(&mut shard_a, format!("{pfx}hyper_connection_mixer.input_mix_weight_up.weight"), vec![hc_dim, lr], 0.05, 0.0);

    for l in 0..n_layers {
        let p = format!("{pfx}layers.{l}");
        if l == 1 {
            let pb = format!("{p}.ple");
            push_bf16(&mut shard_a, format!("{pb}.key_proj.weight"), vec![hc_dim, ple_embed_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{pb}.value_proj.weight"), vec![h, ple_embed_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{pb}.norm_key.weight"), vec![hc_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{pb}.norm_query.weight"), vec![hc_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{pb}.norm_conv.weight"), vec![hc_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{pb}.conv1d.weight"), vec![hc_dim, 1, 4], 0.12, 0.0);

            let pe = format!("{pb}.ple_embedding");
            push_i64(&mut shard_a, format!("{pe}.layer_multipliers"), &[17, 31, 53]);
            push_i64(&mut shard_a, format!("{pe}.ngram_heads_offsets"), &[0, 64, 128, 192]);
            push_i64(&mut shard_a, format!("{pe}.ngram_heads_vocab_sizes"), &[59, 61, 53, 47]);
            for s in 0..split_ngram_parts {
                push_bf16(
                    &mut shard_a,
                    format!("{pe}.ngram_embedding.shard_{s}.weight"),
                    vec![rows_per_shard, ple_hdim],
                    0.15,
                    0.0,
                );
            }
        }

        for kind in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let hb = format!("{p}.{kind}");
            push_bf16(&mut shard_a, format!("{hb}.hc_norm.weight"), vec![hc_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{hb}.input_mix_weight_down.weight"), vec![lr, hc_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{hb}.block_inject_weight.weight"), vec![hc, hc_dim], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{hb}.input_mix_weight_up.weight"), vec![hc_dim, lr], 0.05, 0.0);
        }

        if l < 3 {
            let lb = format!("{p}.linear_attn");
            push_bf16(&mut shard_a, format!("{lb}.in_proj_qkv.weight"), vec![cd, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{lb}.in_proj_z.weight"), vec![vd, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{lb}.in_proj_b.weight"), vec![nv, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{lb}.in_proj_a.weight"), vec![nv, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{lb}.conv1d.weight"), vec![cd, 1, 4], 0.12, 0.0);
            push_bf16(&mut shard_a, format!("{lb}.dt_bias"), vec![nv], 0.1, -0.5);
            push_bf16(&mut shard_a, format!("{lb}.A_log"), vec![nv], 0.1, -0.5);
            push_bf16(&mut shard_a, format!("{lb}.norm.weight"), vec![ds], 0.05, 1.0);
            push_bf16(&mut shard_a, format!("{lb}.out_proj.weight"), vec![h, vd], 0.05, 0.0);
        } else {
            let sb = format!("{p}.self_attn");
            push_bf16(&mut shard_a, format!("{sb}.q_proj.weight"), vec![nh * hd * 2, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.k_proj.weight"), vec![nkv * hd, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.v_proj.weight"), vec![nkv * hd, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.indexer.index_qk_proj.weight"), vec![(idx_nh + 1) * idx_hd, h], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.q_norm.weight"), vec![hd], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.k_norm.weight"), vec![hd], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.indexer.q_layernorm.weight"), vec![idx_hd], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.indexer.k_layernorm.weight"), vec![idx_hd], 0.05, 0.0);
            push_bf16(&mut shard_a, format!("{sb}.o_proj.weight"), vec![h, nh * hd], 0.05, 0.0);
        }

        push_bf16(&mut shard_a, format!("{p}.mlp.gate.weight"), vec![n_exp, h], 0.15, 0.0);
        push_bf16(&mut shard_a, format!("{p}.mlp.shared_expert_gate.weight"), vec![1, h], 0.1, 0.0);
        push_bf16(&mut shard_a, format!("{p}.mlp.shared_expert.gate_proj.weight"), vec![inter_sh, h], 0.05, 0.0);
        push_bf16(&mut shard_a, format!("{p}.mlp.shared_expert.up_proj.weight"), vec![inter_sh, h], 0.05, 0.0);
        push_bf16(&mut shard_a, format!("{p}.mlp.shared_expert.down_proj.weight"), vec![h, inter_sh], 0.05, 0.0);

        // Generate identical per-expert weight bytes for BOTH fused-3D and split-per-expert layouts!
        let mut all_gu = Vec::new();
        let mut all_dn = Vec::new();
        let mut all_gu_sc = Vec::new();
        let mut all_dn_sc = Vec::new();
        let mut exp_seed = 9001u64 + (l as u64) * 1000;
        for ei in 0..n_exp {
            exp_seed += 1;
            let gw = if fp8_experts { gen_fp8_bytes(inter * h, exp_seed) } else { gen_bf16_bytes(inter * h, exp_seed, 0.06, 0.0) };
            exp_seed += 1;
            let uw = if fp8_experts { gen_fp8_bytes(inter * h, exp_seed) } else { gen_bf16_bytes(inter * h, exp_seed, 0.06, 0.0) };
            exp_seed += 1;
            let dw = if fp8_experts { gen_fp8_bytes(h * inter, exp_seed) } else { gen_bf16_bytes(h * inter, exp_seed, 0.06, 0.0) };
            let g_sc = (0.04f32 + 0.003 * ei as f32).to_le_bytes().to_vec();
            let u_sc = (0.05f32 + 0.002 * ei as f32).to_le_bytes().to_vec();
            let d_sc = (0.03f32 + 0.004 * ei as f32).to_le_bytes().to_vec();
            if fused_3d_experts {
                all_gu.extend_from_slice(&gw);
                all_gu.extend_from_slice(&uw);
                all_dn.extend_from_slice(&dw);
                if fp8_experts {
                    all_gu_sc.extend_from_slice(&g_sc);
                    all_gu_sc.extend_from_slice(&u_sc);
                    all_dn_sc.extend_from_slice(&d_sc);
                }
            } else {
                let dt = if fp8_experts { "F8_E4M3" } else { "BF16" };
                let ep = format!("{p}.mlp.experts.{ei}");
                shard_b.push(OwnedTensor { name: format!("{ep}.gate_proj.weight"), dtype: dt, shape: vec![inter, h], bytes: gw });
                shard_b.push(OwnedTensor { name: format!("{ep}.up_proj.weight"), dtype: dt, shape: vec![inter, h], bytes: uw });
                shard_b.push(OwnedTensor { name: format!("{ep}.down_proj.weight"), dtype: dt, shape: vec![h, inter], bytes: dw });
                if fp8_experts {
                    shard_b.push(OwnedTensor { name: format!("{ep}.gate_proj.weight_scale_inv"), dtype: "F32", shape: vec![1, 1], bytes: g_sc });
                    shard_b.push(OwnedTensor { name: format!("{ep}.up_proj.weight_scale_inv"), dtype: "F32", shape: vec![1, 1], bytes: u_sc });
                    shard_b.push(OwnedTensor { name: format!("{ep}.down_proj.weight_scale_inv"), dtype: "F32", shape: vec![1, 1], bytes: d_sc });
                }
            }
        }
        if fused_3d_experts {
            let dt = if fp8_experts { "F8_E4M3" } else { "BF16" };
            shard_b.push(OwnedTensor {
                name: format!("{p}.mlp.experts.gate_up_proj"),
                dtype: dt,
                shape: vec![n_exp, 2 * inter, h],
                bytes: all_gu,
            });
            shard_b.push(OwnedTensor {
                name: format!("{p}.mlp.experts.down_proj"),
                dtype: dt,
                shape: vec![n_exp, h, inter],
                bytes: all_dn,
            });
            if fp8_experts {
                // Shape [E, 2, 1]: 1 block-scale row for gate, 1 block-scale row for up!
                shard_b.push(OwnedTensor {
                    name: format!("{p}.mlp.experts.gate_up_proj_scale_inv"),
                    dtype: "F32",
                    shape: vec![n_exp, 2, 1],
                    bytes: all_gu_sc,
                });
                shard_b.push(OwnedTensor {
                    name: format!("{p}.mlp.experts.down_proj_scale_inv"),
                    dtype: "F32",
                    shape: vec![n_exp, 1, 1],
                    bytes: all_dn_sc,
                });
            }
        }
    }

    let f_a = "model-00001-of-00002.safetensors";
    let f_b = "model-00011-weights.safetensors";
    let refs_a: Vec<(&str, &str, &[usize], &[u8])> = shard_a
        .iter()
        .map(|t| (t.name.as_str(), t.dtype, t.shape.as_slice(), t.bytes.as_slice()))
        .collect();
    let refs_b: Vec<(&str, &str, &[usize], &[u8])> = shard_b
        .iter()
        .map(|t| (t.name.as_str(), t.dtype, t.shape.as_slice(), t.bytes.as_slice()))
        .collect();
    write_safetensors(&dir.join(f_a), &refs_a)?;
    write_safetensors(&dir.join(f_b), &refs_b)?;

    let mut wmap = serde_json::Map::new();
    for t in &shard_a {
        wmap.insert(t.name.clone(), serde_json::Value::String(f_a.to_string()));
    }
    for t in &shard_b {
        wmap.insert(t.name.clone(), serde_json::Value::String(f_b.to_string()));
    }
    let idx = serde_json::json!({ "metadata": {}, "weight_map": wmap });
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string_pretty(&idx)?)?;
    Ok(())
}

#[test]
fn swift_qwen4_hf_fused3d_bf16_and_fp8_match_split_experts_bit_exact() -> Result<()> {
    let req = std::env::var("LUNATIC_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !has_cuda_gpu() || init().is_err() || Device::count().unwrap_or(0) == 0 {
        if req {
            panic!("CUDA GPU required");
        }
        eprintln!("skipping swift_qwen4_hf_fused3d test: no CUDA GPU");
        return Ok(());
    }

    let tmp = tempfile::tempdir()?;
    let prompt = [3u32, 11, 7, 19, 5, 13, 2, 29, 41, 17, 23, 31];
    for (label, fp8_experts, force_nvfp4, expected) in [
        ("BF16", false, false, "nvfp4(requantized:bf16)"),
        ("FP8", true, false, "mxfp8"),
        ("FP8-opt-in-4bit", true, true, "nvfp4(requantized:fp8)"),
    ] {
        let mut opts = CudaOpts::fast(false);
        opts.qwen4_nvfp4_moe = force_nvfp4;
        opts.disable_fp8_weights(); // --bf16 must not force FP8 experts to 4 bits.
        let dir_fused = tmp.path().join(format!("swift-fused-{label}"));
        let dir_split = tmp.path().join(format!("swift-split-{label}"));
        write_toy_swift_qwen4_hf(&dir_fused, true, fp8_experts)?;
        write_toy_swift_qwen4_hf(&dir_split, false, fp8_experts)?;

        assert!(Qwen4HfConfig::is_qwen4_dir(&dir_fused));

        let mut eng_fused = Qwen4Cuda::open_with_device(&dir_fused, None, 256, 64, opts, Some("0"))?;
        let mut eng_split = Qwen4Cuda::open_with_device(&dir_split, None, 256, 64, opts, Some("0"))?;

        assert_eq!(eng_fused.experts_precision().label(), expected);
        assert_eq!(eng_split.experts_precision().label(), expected);
        let mut toks_fused = Vec::new();
        let mut toks_fused_2 = Vec::new();
        let mut toks_split = Vec::new();
        let _ = eng_fused.generate_stream(&prompt, 12, None, &mut |tok| {
            toks_fused.push(tok);
            true
        })?;
        eng_fused.reset()?;
        let _ = eng_fused.generate_stream(&prompt, 12, None, &mut |tok| {
            toks_fused_2.push(tok);
            true
        })?;
        let _ = eng_split.generate_stream(&prompt, 12, None, &mut |tok| {
            toks_split.push(tok);
            true
        })?;
        println!("Swift-Qwen4 HF {label}: fused1={toks_fused:?} fused2={toks_fused_2:?} split={toks_split:?}");
        assert_eq!(toks_fused.len(), 12);
        assert_eq!(
            toks_fused, toks_fused_2,
            "Swift-Qwen4 HF {label} must be deterministic across reset()"
        );
        assert_eq!(
            toks_fused, toks_split,
            "Swift-Qwen4 HF {label} fused 3D experts must match split per-expert output bit-exactly"
        );
    }
    Ok(())
}
