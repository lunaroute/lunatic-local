//! Tests for `pplx-decider-v4` Locate verbatim span extraction:
//! config/discovery, `SpanHead` v3 math, Unicode char-offset mapping, CPU LoRA oracle,
//! `ND_OP_LORA_ADD` kernel parity, and GPU-vs-CPU parity (split & fused GDN layouts).

use anyhow::Result;
use model::pplx_locate::{
    discover_locate_dir, is_locate_adapter_dir, map_token_char_offsets, resolve_spans,
    LocateConfig, LocateSpan, SpanHead,
};
use serde_json::json;
use std::path::Path;

fn write_safetensors(path: &Path, items: Vec<(String, &str, Vec<usize>, Vec<u8>)>) -> Result<()> {
    let mut hdr = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in items {
        let start = data.len();
        data.extend_from_slice(&bytes);
        hdr.insert(
            name,
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] }),
        );
    }
    let hb = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&data);
    std::fs::write(path, out)?;
    Ok(())
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

#[test]
fn locate_config_discovery_and_unicode_char_offsets() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("pplx_loc_cfg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let loc_dir = dir.join("locate-span");
    std::fs::create_dir_all(&loc_dir)?;
    std::fs::write(
        loc_dir.join("locate_config.json"),
        serde_json::to_string_pretty(&json!({
            "format": "pplx-decider-locate-span-v1",
            "lora": { "alpha": 64, "layers": 0, "merged": false, "rank": 64 },
            "head": { "max_span": 128, "name": "span", "proposals": 128, "recipe": "v3", "width": 128 },
            "marker": "<|locate|>",
            "marker_id": 248077,
            "thresholds": { "default": 0.5 }
        }))?,
    )?;
    write_safetensors(&loc_dir.join("adapter.safetensors"), vec![])?;
    write_safetensors(&loc_dir.join("head.safetensors"), vec![])?;

    assert!(is_locate_adapter_dir(&loc_dir));
    let cfg = LocateConfig::from_dir(&loc_dir)?;
    assert_eq!(cfg.rank, 64);
    assert!((cfg.scale() - 1.0).abs() < 1e-6);
    assert_eq!(cfg.width, 128);
    assert_eq!(cfg.max_span, 128);
    assert_eq!(cfg.proposals, 128);
    assert_eq!(cfg.marker_id, 248077);
    assert!((cfg.threshold - 0.5).abs() < 1e-6);

    // Discovery from both HF directory and sibling GGUF file
    let fake_gguf = dir.join("model.gguf");
    std::fs::write(&fake_gguf, b"")?;
    assert_eq!(discover_locate_dir(&dir), Some(loc_dir.clone()));
    assert_eq!(discover_locate_dir(&fake_gguf), Some(loc_dir.clone()));

    // Unicode + escaped special token char-offset mapping:
    // state has ASCII `<|locate|>` (10 chars, 10 bytes); escaped has `＜|locate|＞` (10 chars, 14 bytes!).
    let state = "  café 🚀 <|locate|>  401  ";
    let escaped = "  café 🚀 ＜|locate|＞  401  ";
    let pieces: Vec<&[u8]> = vec![
        "  ".as_bytes(),
        "caf".as_bytes(),
        "é".as_bytes(),
        " ".as_bytes(),
        "🚀".as_bytes(),
        " ".as_bytes(),
        "＜|locate|＞".as_bytes(),
        "  ".as_bytes(),
        "401".as_bytes(),
        "  ".as_bytes(),
    ];
    let offs = map_token_char_offsets(escaped, &pieces);
    assert_eq!(offs.len(), pieces.len());
    // Resolve two overlapping spans that trim to the same `"café 🚀"` (keep max score) plus `"401"`
    let spans: Vec<LocateSpan> = resolve_spans(
        state,
        &offs,
        &[(8, 9, 0.92), (0, 4, 0.70), (1, 4, 0.85)],
    );
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].text, "café 🚀");
    assert_eq!(spans[0].start, 2);
    assert_eq!(spans[0].end, 8);
    assert!((spans[0].score - 0.85).abs() < 1e-6);
    assert_eq!(spans[1].text, "401");
    let state_chars: Vec<char> = state.chars().collect();
    for sp in &spans {
        let slice: String = state_chars[sp.start..sp.end].iter().collect();
        assert_eq!(slice, sp.text);
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn span_head_predict_matches_exact_v3_formula() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("pplx_loc_head_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;

    let hidden = 4usize;
    let width = 4usize;
    let head_path = dir.join("head.safetensors");
    // Construct deterministic SpanHead where token 1..=2 strongly matches label 0!
    let mut ts_w = vec![0.0f32; width * hidden];
    let mut te_w = vec![0.0f32; width * hidden];
    let mut qs_w = vec![0.0f32; width * hidden];
    let mut qe_w = vec![0.0f32; width * hidden];
    let mut qp_w = vec![0.0f32; width * hidden];
    for i in 0..width {
        ts_w[i * hidden + i] = 1.0;
        te_w[i * hidden + i] = 1.0;
        qs_w[i * hidden + i] = 1.0;
        qe_w[i * hidden + i] = 1.0;
        qp_w[i * hidden + i] = 1.0;
    }
    let zeros_w = vec![0.0f32; width];
    let wb = vec![0.0f32; 32];
    let thr_w = vec![0.0f32; 3 * hidden];
    let thr_b = vec![0.0f32, 0.0, 1.5]; // threshold[i, 2] = 1.5

    write_safetensors(
        &head_path,
        vec![
            ("ts.weight".into(), "F32", vec![width, hidden], f32_bytes(&ts_w)),
            ("ts.bias".into(), "F32", vec![width], f32_bytes(&zeros_w)),
            ("te.weight".into(), "F32", vec![width, hidden], f32_bytes(&te_w)),
            ("te.bias".into(), "F32", vec![width], f32_bytes(&zeros_w)),
            ("qs.weight".into(), "F32", vec![width, hidden], f32_bytes(&qs_w)),
            ("qs.bias".into(), "F32", vec![width], f32_bytes(&zeros_w)),
            ("qe.weight".into(), "F32", vec![width, hidden], f32_bytes(&qe_w)),
            ("qe.bias".into(), "F32", vec![width], f32_bytes(&zeros_w)),
            ("qp.weight".into(), "F32", vec![width, hidden], f32_bytes(&qp_w)),
            ("qp.bias".into(), "F32", vec![width], f32_bytes(&zeros_w)),
            ("start_bias".into(), "F32", vec![], f32_bytes(&[0.0])),
            ("end_bias".into(), "F32", vec![], f32_bytes(&[0.0])),
            ("width_bias.weight".into(), "F32", vec![32, 1], f32_bytes(&wb)),
            ("thresholds.weight".into(), "F32", vec![3, hidden], f32_bytes(&thr_w)),
            ("thresholds.bias".into(), "F32", vec![3], f32_bytes(&thr_b)),
        ],
    )?;

    let head = SpanHead::from_safetensors(&head_path, hidden, width, 4)?;
    // 4 document tokens: token 1 & 2 align with label 0 (`[2, 0, 0, 0]`), tokens 0 & 3 are negative
    let doc: Vec<f32> = vec![
        -2.0, 0.0, 0.0, 0.0, // tok 0
         2.0, 0.0, 0.0, 0.0, // tok 1
         2.0, 0.0, 0.0, 0.0, // tok 2
        -2.0, 0.0, 0.0, 0.0, // tok 3
    ];
    let labels: Vec<f32> = vec![2.0, 0.0, 0.0, 0.0];
    let preds = head.predict(&doc, 4, &labels, 1, 0.5, 4);
    assert_eq!(preds.len(), 1);
    // For (1, 2): start=4/2=2, end=4/2=2, pair=(2*tanh(2)*2)/2 ≈ 1.928, total - 1.5 ≈ 4.428 -> sigmoid ≈ 0.988
    let span_12 = preds[0].iter().find(|&&(a, b, _)| a == 1 && b == 2).expect("missing (1, 2) span");
    let expected = 1.0f32 / (1.0 + (-(2.0 + 2.0 + (2.0 * 2.0f32.tanh() * 2.0) / 2.0 - 1.5)).exp());
    assert!((span_12.2 - expected).abs() < 1e-5, "got {} expected {}", span_12.2, expected);
    // Invalid reverse span (2, 1) must never be emitted
    assert!(preds[0].iter().all(|&(a, b, _)| a <= b));

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
fn hardware_gpu() -> Option<vk::Gpu> {
    let g = vk::Gpu::new().ok()?;
    if g.subgroup.2 < 32 {
        return None;
    }
    Some(g)
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
#[test]
fn nd_op_lora_add_f32_and_f16_with_col_offset_matches_cpu() -> Result<()> {
    use half::f16;
    use kernels::nemotron_decision::{nd_op_push, pipe_nd_op, ND_OP_LORA_ADD};
    use vk::Item;

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let n_tok = 3usize;
    let out_stride = 10usize;
    let delta_cols = 4usize;
    let col_off = 4usize;
    let scale = 1.25f32;

    // 1. F32 mode (a3 = 0)
    let mut base_f32: Vec<f32> = (0..n_tok * out_stride).map(|i| (i as f32) * 0.1 - 1.0).collect();
    let delta_f32: Vec<f32> = (0..n_tok * delta_cols).map(|i| ((i as f32) - 5.0) * 0.25).collect();
    let mut expected_f32 = base_f32.clone();
    for t in 0..n_tok {
        for c in 0..delta_cols {
            expected_f32[t * out_stride + col_off + c] += scale * delta_f32[t * delta_cols + c];
        }
    }

    let b_out = gpu.alloc((base_f32.len() * 4) as u64)?;
    gpu.write_buf(&b_out, bytemuck::cast_slice(&base_f32))?;
    let b_delta = gpu.alloc((delta_f32.len() * 4) as u64)?;
    gpu.write_buf(&b_delta, bytemuck::cast_slice(&delta_f32))?;
    let dummy = gpu.alloc(16)?;
    let pipe = pipe_nd_op(&gpu, ND_OP_LORA_ADD, &b_out, &b_delta, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy)?;
    let pc = nd_op_push(ND_OP_LORA_ADD, delta_cols as u32, out_stride as u32, col_off as u32, 0, n_tok as u32, scale, 0.0);
    gpu.run_items(&[Item::Dispatch3(&pipe, &pc, (delta_cols as u32).div_ceil(256), n_tok as u32, 1, true)], 1)?;
    let mut got_bytes = vec![0u8; base_f32.len() * 4];
    gpu.read_buf(&b_out, &mut got_bytes)?;
    let got_f32: &[f32] = bytemuck::cast_slice(&got_bytes);
    for (i, (&g, &e)) in got_f32.iter().zip(expected_f32.iter()).enumerate() {
        assert!((g - e).abs() < 1e-5, "f32 mismatch at {i}: got {g} expected {e}");
    }

    // 2. Packed F16 mode (a3 = 1; stride/cols/off in u32 pairs)
    for v in &mut base_f32 { *v = f16::from_f32(*v).to_f32(); }
    let base_u16: Vec<u16> = base_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let b_out_f16 = gpu.alloc((base_u16.len() * 2) as u64)?;
    gpu.write_buf(&b_out_f16, bytemuck::cast_slice(&base_u16))?;
    let pipe_f16 = pipe_nd_op(&gpu, ND_OP_LORA_ADD, &b_out_f16, &b_delta, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy)?;
    let pc_f16 = nd_op_push(
        ND_OP_LORA_ADD,
        (delta_cols / 2) as u32,
        (out_stride / 2) as u32,
        (col_off / 2) as u32,
        1,
        n_tok as u32,
        scale,
        0.0,
    );
    gpu.run_items(&[Item::Dispatch3(&pipe_f16, &pc_f16, ((delta_cols / 2) as u32).div_ceil(256), n_tok as u32, 1, true)], 1)?;
    let mut got_f16_bytes = vec![0u8; base_u16.len() * 2];
    gpu.read_buf(&b_out_f16, &mut got_f16_bytes)?;
    let got_u16: &[u16] = bytemuck::cast_slice(&got_f16_bytes);
    for (i, (&gb, &e)) in got_u16.iter().zip(expected_f32.iter()).enumerate() {
        let g = f16::from_bits(gb).to_f32();
        assert!((g - e).abs() < 2e-3, "f16 mismatch at {i}: got {g} expected {e}");
    }
    Ok(())
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
#[test]
fn pplx_locate_gpu_matches_cpu_split_and_fused_gdn() -> Result<()> {
    use gguf::Gguf;
    use model::pplx_decider::{pack_pplx_batch, PplxDeciderConfig, PplxDeciderMode};
    use model::pplx_decider_gpu::{LocateAdapterGpu, PplxDeciderGpu};
    use model::pplx_locate::PplxLocateCpu;
    use vk::Gpu;

    fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }
    fn write_test_gguf(path: &Path, fused_gdn: bool) -> Result<()> {
        let e = 64u64;
        let n_ff = 128u64;
        let nh = 4u64;
        let nkv = 2u64;
        let hd = 64u64;
        let ds = 128u64;
        let nk = 2u64;
        let nv = 4u64;
        let cd = 2 * nk * ds + nv * ds; // 1024
        let vd = nv * ds; // 512
        let vocab = 32u64;

        let mut kv: Vec<(&str, u32, Vec<u8>)> = Vec::new();
        let p_str = |kv: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, v: &str| {
            let mut b = Vec::new();
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            b.extend_from_slice(v.as_bytes());
            kv.push((k, 8, b));
        };
        let p_u32 = |kv: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, v: u32| {
            kv.push((k, 4, v.to_le_bytes().to_vec()));
        };
        let p_f32 = |kv: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, v: f32| {
            kv.push((k, 6, v.to_le_bytes().to_vec()));
        };
        let p_u32_arr = |kv: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, vals: &[u32]| {
            let mut b = Vec::new();
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
            kv.push((k, 9, b));
        };
        let p_str_arr = |kv: &mut Vec<(&str, u32, Vec<u8>)>, k: &'static str, vals: &[&str]| {
            let mut b = Vec::new();
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &s in vals {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            }
            kv.push((k, 9, b));
        };

        p_str(&mut kv, "general.architecture", "qwen35");
        p_str(&mut kv, "qwen35.decision.type", "pplx-decider-v4");
        p_str_arr(&mut kv, "qwen35.decision.codes", &["noul_true", "noul_false", "choice_0", "choice_1"]);
        p_u32(&mut kv, "qwen35.block_count", 4);
        p_u32(&mut kv, "qwen35.embedding_length", e as u32);
        p_u32(&mut kv, "qwen35.feed_forward_length", n_ff as u32);
        p_u32(&mut kv, "qwen35.attention.head_count", nh as u32);
        p_u32(&mut kv, "qwen35.attention.head_count_kv", nkv as u32);
        p_u32(&mut kv, "qwen35.attention.key_length", hd as u32);
        p_u32(&mut kv, "qwen35.attention.value_length", hd as u32);
        p_f32(&mut kv, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
        p_u32(&mut kv, "qwen35.full_attention_interval", 4);
        p_u32(&mut kv, "qwen35.ssm.conv_kernel", 4);
        p_u32(&mut kv, "qwen35.ssm.state_size", ds as u32);
        p_u32(&mut kv, "qwen35.ssm.group_count", nk as u32);
        p_u32(&mut kv, "qwen35.ssm.time_step_rank", nv as u32);
        p_u32(&mut kv, "qwen35.ssm.inner_size", vd as u32);
        p_u32(&mut kv, "qwen35.rope.dimension_count", 32);
        p_f32(&mut kv, "qwen35.rope.freq_base", 10_000.0);
        p_u32_arr(&mut kv, "qwen35.rope.dimension_sections", &[6, 5, 5, 0]);
        p_u32(&mut kv, "qwen35.context_length", 512);

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let add_f32 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: String, dims: Vec<u64>, vals: Vec<f32>| {
            tensors.push((name, dims, 0, f32_bytes(&vals)));
        };
        let add_f16 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>, name: String, dims: Vec<u64>, vals: Vec<f32>| {
            let bits: Vec<u16> = vals.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
            tensors.push((name, dims, 1, bytemuck::cast_slice(&bits).to_vec()));
        };
        add_f16(&mut tensors, "token_embd.weight".into(), vec![e, vocab], det_f32(1, (e * vocab) as usize, 0.25));
        add_f32(&mut tensors, "output_norm.weight".into(), vec![e], vec![1.0; e as usize]);
        add_f32(&mut tensors, "readout.weight".into(), vec![e, 4], det_f32(2, (e * 4) as usize, 0.25));

        for il in 0..4u64 {
            let s0 = 100 + il * 50;
            add_f32(&mut tensors, format!("blk.{il}.attn_norm.weight"), vec![e], vec![1.0; e as usize]);
            add_f32(&mut tensors, format!("blk.{il}.post_attention_norm.weight"), vec![e], vec![1.0; e as usize]);
            if il < 3 {
                let qkv = det_f32(s0 + 1, (cd * e) as usize, 0.12);
                let gate = det_f32(s0 + 2, (vd * e) as usize, 0.12);
                let beta = det_f32(s0 + 3, (nv * e) as usize, 0.12);
                let alpha = det_f32(s0 + 4, (nv * e) as usize, 0.12);
                if fused_gdn {
                    let mut qz = qkv;
                    qz.extend_from_slice(&gate);
                    add_f16(&mut tensors, format!("blk.{il}.attn_qkv_gate.weight"), vec![e, cd + vd], qz);
                    let mut ba = beta;
                    ba.extend_from_slice(&alpha);
                    add_f16(&mut tensors, format!("blk.{il}.ssm_beta_alpha.weight"), vec![e, 2 * nv], ba);
                } else {
                    add_f16(&mut tensors, format!("blk.{il}.attn_qkv.weight"), vec![e, cd], qkv);
                    add_f16(&mut tensors, format!("blk.{il}.attn_gate.weight"), vec![e, vd], gate);
                    add_f16(&mut tensors, format!("blk.{il}.ssm_beta.weight"), vec![e, nv], beta);
                    add_f16(&mut tensors, format!("blk.{il}.ssm_alpha.weight"), vec![e, nv], alpha);
                }
                add_f32(&mut tensors, format!("blk.{il}.ssm_conv1d.weight"), vec![4, cd], det_f32(s0 + 5, (4 * cd) as usize, 0.2));
                add_f32(&mut tensors, format!("blk.{il}.ssm_dt.bias"), vec![nv], det_f32(s0 + 6, nv as usize, 0.2));
                add_f32(&mut tensors, format!("blk.{il}.ssm_a"), vec![nv], vec![-0.5; nv as usize]);
                add_f32(&mut tensors, format!("blk.{il}.ssm_norm.weight"), vec![ds], vec![1.0; ds as usize]);
                add_f16(&mut tensors, format!("blk.{il}.ssm_out.weight"), vec![vd, e], det_f32(s0 + 7, (vd * e) as usize, 0.12));
            } else {
                add_f16(&mut tensors, format!("blk.{il}.attn_q.weight"), vec![e, 2 * nh * hd], det_f32(s0 + 1, (2 * nh * hd * e) as usize, 0.1));
                add_f16(&mut tensors, format!("blk.{il}.attn_k.weight"), vec![e, nkv * hd], det_f32(s0 + 2, (nkv * hd * e) as usize, 0.1));
                add_f16(&mut tensors, format!("blk.{il}.attn_v.weight"), vec![e, nkv * hd], det_f32(s0 + 3, (nkv * hd * e) as usize, 0.1));
                add_f32(&mut tensors, format!("blk.{il}.attn_q_norm.weight"), vec![hd], vec![1.0; hd as usize]);
                add_f32(&mut tensors, format!("blk.{il}.attn_k_norm.weight"), vec![hd], vec![1.0; hd as usize]);
                add_f16(&mut tensors, format!("blk.{il}.attn_output.weight"), vec![nh * hd, e], det_f32(s0 + 4, (nh * hd * e) as usize, 0.1));
            }
            add_f16(&mut tensors, format!("blk.{il}.ffn_gate.weight"), vec![e, n_ff], det_f32(s0 + 8, (n_ff * e) as usize, 0.12));
            add_f16(&mut tensors, format!("blk.{il}.ffn_up.weight"), vec![e, n_ff], det_f32(s0 + 9, (n_ff * e) as usize, 0.12));
            add_f16(&mut tensors, format!("blk.{il}.ffn_down.weight"), vec![n_ff, e], det_f32(s0 + 10, (e * n_ff) as usize, 0.12));
        }

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, ty, val) in &kv {
            hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
            hdr.extend_from_slice(k.as_bytes());
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(val);
        }
        let mut data = Vec::new();
        for (name, dims, ty, bytes) in &tensors {
            while data.len() % 32 != 0 { data.push(0); }
            let off = data.len() as u64;
            data.extend_from_slice(bytes);
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while hdr.len() % 32 != 0 { hdr.push(0); }
        hdr.extend_from_slice(&data);
        std::fs::write(path, hdr)?;
        Ok(())
    }

    let dir = std::env::temp_dir().join(format!("pplx_loc_gpu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let loc_dir = dir.join("locate-span");
    std::fs::create_dir_all(&loc_dir)?;

    let e = 64usize;
    let n_ff = 128usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let cd = 1024usize;
    let vd = 512usize;
    let nv = 4usize;
    let rank = 8usize; // tests non-multiple-of-32 rank zero-padding too!

    std::fs::write(
        loc_dir.join("locate_config.json"),
        serde_json::to_string_pretty(&json!({
            "format": "pplx-decider-locate-span-v1",
            "lora": { "alpha": 12.0, "layers": 0, "merged": false, "rank": rank },
            "head": { "max_span": 16, "name": "span", "proposals": 16, "recipe": "v3", "width": 16 },
            "marker": "<|locate|>",
            "marker_id": 248077,
            "thresholds": { "default": 0.5 }
        }))?,
    )?;

    let mut lora_items: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    lora_items.push((
        "language_model.embed_tokens.locate".into(),
        "F32",
        vec![e],
        f32_bytes(&det_f32(9001, e, 0.3)),
    ));
    let mut push_lora = |base: String, in_d: usize, out_d: usize, seed: u64| {
        lora_items.push((format!("language_model.{base}.lora_a"), "F32", vec![rank, in_d], f32_bytes(&det_f32(seed, rank * in_d, 0.15))));
        lora_items.push((format!("language_model.{base}.lora_b"), "F32", vec![out_d, rank], f32_bytes(&det_f32(seed + 1, out_d * rank, 0.15))));
    };
    for il in 0..4usize {
        let s = 2000 + (il as u64) * 100;
        if il < 3 {
            push_lora(format!("layers.{il}.linear_attn.in_proj_qkv"), e, cd, s + 1);
            push_lora(format!("layers.{il}.linear_attn.in_proj_z"), e, vd, s + 3);
            push_lora(format!("layers.{il}.linear_attn.in_proj_b"), e, nv, s + 5);
            push_lora(format!("layers.{il}.linear_attn.in_proj_a"), e, nv, s + 7);
            push_lora(format!("layers.{il}.linear_attn.out_proj"), vd, e, s + 9);
        } else {
            push_lora(format!("layers.{il}.self_attn.q_proj"), e, 2 * nh * hd, s + 1);
            push_lora(format!("layers.{il}.self_attn.k_proj"), e, nkv * hd, s + 3);
            push_lora(format!("layers.{il}.self_attn.v_proj"), e, nkv * hd, s + 5);
            push_lora(format!("layers.{il}.self_attn.o_proj"), nh * hd, e, s + 7);
        }
        push_lora(format!("layers.{il}.mlp.gate_proj"), e, n_ff, s + 11);
        push_lora(format!("layers.{il}.mlp.up_proj"), e, n_ff, s + 13);
        push_lora(format!("layers.{il}.mlp.down_proj"), n_ff, e, s + 15);
    }
    write_safetensors(&loc_dir.join("adapter.safetensors"), lora_items)?;

    let w = 16usize;
    write_safetensors(
        &loc_dir.join("head.safetensors"),
        vec![
            ("ts.weight".into(), "F32", vec![w, e], f32_bytes(&det_f32(301, w * e, 0.2))),
            ("ts.bias".into(), "F32", vec![w], f32_bytes(&det_f32(302, w, 0.1))),
            ("te.weight".into(), "F32", vec![w, e], f32_bytes(&det_f32(303, w * e, 0.2))),
            ("te.bias".into(), "F32", vec![w], f32_bytes(&det_f32(304, w, 0.1))),
            ("qs.weight".into(), "F32", vec![w, e], f32_bytes(&det_f32(305, w * e, 0.2))),
            ("qs.bias".into(), "F32", vec![w], f32_bytes(&det_f32(306, w, 0.1))),
            ("qe.weight".into(), "F32", vec![w, e], f32_bytes(&det_f32(307, w * e, 0.2))),
            ("qe.bias".into(), "F32", vec![w], f32_bytes(&det_f32(308, w, 0.1))),
            ("qp.weight".into(), "F32", vec![w, e], f32_bytes(&det_f32(309, w * e, 0.2))),
            ("qp.bias".into(), "F32", vec![w], f32_bytes(&det_f32(310, w, 0.1))),
            ("start_bias".into(), "F32", vec![], f32_bytes(&[0.05])),
            ("end_bias".into(), "F32", vec![], f32_bytes(&[-0.05])),
            ("width_bias.weight".into(), "F32", vec![32, 1], f32_bytes(&det_f32(311, 32, 0.1))),
            ("thresholds.weight".into(), "F32", vec![3, e], f32_bytes(&det_f32(312, 3 * e, 0.1))),
            ("thresholds.bias".into(), "F32", vec![3], f32_bytes(&[0.0, 0.0, -0.5])),
        ],
    )?;

    let Some(gpu) = hardware_gpu() else {
        let _ = std::fs::remove_dir_all(&dir);
        return Ok(());
    };
    for fused_gdn in [false, true] {
        let gguf_path = dir.join(if fused_gdn { "fused.gguf" } else { "split.gguf" });
        write_test_gguf(&gguf_path, fused_gdn)?;
        let g = Gguf::open(&gguf_path)?;
        let cfg = PplxDeciderConfig::from_gguf(&g)?;
        let sc_path = gguf_path.with_extension("qsc");
        sidecar::build(&g, &sc_path, 4096)?;
        let sc = sidecar::Sidecar::open(&sc_path)?;
        let mut eng = PplxDeciderGpu::new(&g, &cfg, &sc, &gpu, 512)?;
        let mut adapter = LocateAdapterGpu::load(&loc_dir, &cfg, &gpu)?;

        let all_ids: Vec<u32> = (1..=14).collect();
        let ctx_mrope: Vec<[u32; 3]> = (0..7).map(|p| [p, p, p]).collect();
        let batch = pack_pplx_batch(PplxDeciderMode::Isolated, 7, &ctx_mrope, &[3, 4]);
        let packed_ids: Vec<u32> = batch.token_indices.iter().map(|&idx| all_ids[idx]).collect();
        let mut embeds = eng.embed_tokens(&g, &packed_ids)?;
        // Replace marker positions with adapter.marker_embed_f32
        for &pos in &batch.readout_positions {
            let p = pos as usize;
            embeds[p * e..(p + 1) * e].copy_from_slice(&adapter.marker_embed_f32);
        }

        // Plain decision readout BEFORE locate
        let ro_w = det_f32(55, 4 * e, 0.25);
        let before = eng.eval_readouts(&gpu, &embeds, &batch, &ro_w)?;

        // Gather document tokens [2, 3, 4, 5] + marker positions
        let mut gather_pos = vec![2u32, 3, 4, 5];
        gather_pos.extend_from_slice(&batch.readout_positions);

        let gpu_hidden = eng.eval_locate_hidden(&gpu, &mut adapter, &embeds, &batch, &gather_pos)?;
        let cpu = PplxLocateCpu::new(cfg.clone(), adapter.cfg.clone());
        let cpu_hidden = cpu.eval_hidden_with_lora(&g, &loc_dir.join("adapter.safetensors"), &embeds, &batch, &gather_pos)?;

        assert_eq!(gpu_hidden.len(), cpu_hidden.len());
        let max_diff = gpu_hidden
            .iter()
            .zip(cpu_hidden.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1.5e-2, "fused={fused_gdn} GPU-vs-CPU Locate hidden max_diff={max_diff}");

        // Verify SpanHead::predict on GPU vs CPU hidden states agrees closely
        let n_doc = 4usize;
        let n_lbl = batch.readout_positions.len();
        let gpu_spans = adapter.head.predict(&gpu_hidden[..n_doc * e], n_doc, &gpu_hidden[n_doc * e..], n_lbl, 0.0, 16);
        let cpu_spans = adapter.head.predict(&cpu_hidden[..n_doc * e], n_doc, &cpu_hidden[n_doc * e..], n_lbl, 0.0, 16);
        assert_eq!(gpu_spans.len(), cpu_spans.len());
        for (gs, cs) in gpu_spans.iter().zip(cpu_spans.iter()) {
            assert_eq!(gs.len(), cs.len());
            for (&(ga, gb, gp), &(ca, cb, cp)) in gs.iter().zip(cs.iter()) {
                assert_eq!((ga, gb), (ca, cb));
                assert!((gp - cp).abs() < 1e-2, "span prob mismatch: gpu={gp} cpu={cp}");
            }
        }

        // Plain decision readout AFTER locate must be bit-identical!
        let after = eng.eval_readouts(&gpu, &embeds, &batch, &ro_w)?;
        let delta = before
            .iter()
            .flatten()
            .zip(after.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(delta, 0.0, "fused={fused_gdn} Locate polluted decision readouts: delta={delta}");
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
#[test]
fn pplx_lora_b_add_f32_and_f16_strided_matches_cpu() -> Result<()> {
    use half::f16;
    use kernels::nemotron_decision::{pipe_pplx_lora_b_add, PcLoraBAdd};
    use vk::Item;

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let k = 64usize;
    let x_stride = 256usize;
    let x_col_off = 128usize;

    for (m, n, bm, bn, out_f16, y_stride, y_col_off) in [
        (70usize, 37usize, 64u32, 64u32, false, 96usize, 12usize),
        (24usize, 19usize, 32u32, 32u32, false, 64usize, 32usize),
        (68usize, 41usize, 64u32, 64u32, true, 128usize, 32usize),
        (32usize, 13usize, 32u32, 32u32, true, 96usize, 64usize),
    ] {
        let w_f32: Vec<f32> = (0..m * k).map(|i| f16::from_f32(((i % 29) as f32 - 14.0) * 0.03).to_f32()).collect();
        let x_f32: Vec<f32> = (0..n * x_stride).map(|i| f16::from_f32(((i % 23) as f32 - 11.0) * 0.04).to_f32()).collect();
        let base_y: Vec<f32> = (0..n * y_stride).map(|i| f16::from_f32(((i % 19) as f32 - 9.0) * 0.05).to_f32()).collect();

        let mut expected = base_y.clone();
        for t in 0..n {
            for r in 0..m {
                let mut acc = 0.0f64;
                for j in 0..k {
                    acc += w_f32[r * k + j] as f64 * x_f32[t * x_stride + x_col_off + j] as f64;
                }
                expected[t * y_stride + y_col_off + r] += acc as f32;
            }
        }

        let w_u16: Vec<u16> = w_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let x_u16: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let bw = gpu.alloc((w_u16.len() * 2) as u64)?;
        gpu.write_buf(&bw, bytemuck::cast_slice(&w_u16))?;
        let bx = gpu.alloc((x_u16.len() * 2) as u64)?;
        gpu.write_buf(&bx, bytemuck::cast_slice(&x_u16))?;

        let by = if out_f16 {
            let yu: Vec<u16> = base_y.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let b = gpu.alloc((yu.len() * 2) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&yu))?;
            b
        } else {
            let b = gpu.alloc((base_y.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&base_y))?;
            b
        };

        let (pipe, ebm, ebn) = pipe_pplx_lora_b_add(&gpu, out_f16, bm, bn, &bw, &bx, &by)?;
        let pc = PcLoraBAdd {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            x_stride: x_stride as u32,
            x_col_off: x_col_off as u32,
            y_stride: y_stride as u32,
            y_col_off: y_col_off as u32,
            pad: 0,
        };
        gpu.run_items(
            &[Item::Dispatch3(&pipe, bytemuck::bytes_of(&pc), (m as u32).div_ceil(ebm), (n as u32).div_ceil(ebn), 1, true)],
            1,
        )?;

        let tol = if out_f16 { 5e-3 } else { 1e-3 };
        if out_f16 {
            let mut raw = vec![0u8; base_y.len() * 2];
            gpu.read_buf(&by, &mut raw)?;
            let got: &[u16] = bytemuck::cast_slice(&raw);
            for (i, (&gb, &ex)) in got.iter().zip(expected.iter()).enumerate() {
                let g = f16::from_bits(gb).to_f32();
                assert!((g - ex).abs() < tol, "out_f16 m={m} n={n} i={i}: got {g} exp {ex}");
            }
        } else {
            let mut raw = vec![0u8; base_y.len() * 4];
            gpu.read_buf(&by, &mut raw)?;
            let got: &[f32] = bytemuck::cast_slice(&raw);
            for (i, (&g, &ex)) in got.iter().zip(expected.iter()).enumerate() {
                assert!((g - ex).abs() < tol, "out_f32 m={m} n={n} i={i}: got {g} exp {ex}");
            }
        }
    }
    Ok(())
}

#[cfg(any(feature = "metal", feature = "vulkan"))]
#[test]
#[ignore]
fn bench_pplx_lora_b_add_tiles() -> Result<()> {
    use kernels::nemotron_decision::{pipe_pplx_lora_b_add, PcLoraBAdd};
    use vk::Item;

    let Some(gpu) = hardware_gpu() else {
        return Ok(());
    };
    let k = 64u32;
    for (m, n, out_f16) in [(9216u32, 210u32, false), (9216, 885, false), (8192, 885, true)] {
        let bw = gpu.alloc((m * k * 2) as u64)?;
        let bx = gpu.alloc((n * 256 * 2) as u64)?;
        let by = gpu.alloc((n * m * if out_f16 { 2 } else { 4 }) as u64)?;
        let pc = PcLoraBAdd { m, n, k, x_stride: 256, x_col_off: 0, y_stride: m, y_col_off: 0, pad: 0 };
        let pc_b = bytemuck::bytes_of(&pc).to_vec();
        for (bm, bn) in [(32u32, 32u32), (64, 64), (64, 128), (128, 64)] {
            let (pipe, ebm, ebn) = pipe_pplx_lora_b_add(&gpu, out_f16, bm, bn, &bw, &bx, &by)?;
            let it = Item::Dispatch3(&pipe, &pc_b, m.div_ceil(ebm), n.div_ceil(ebn), 1, true);
            let items: Vec<Item> = (0..16).map(|_| Item::Dispatch3(&pipe, &pc_b, m.div_ceil(ebm), n.div_ceil(ebn), 1, true)).collect();
            let cmd = gpu.record_items(&items)?;
            let _ = it;
            gpu.submit_recorded(&cmd)?;
            let t0 = std::time::Instant::now();
            for _ in 0..4 { gpu.submit_recorded(&cmd)?; }
            let us = t0.elapsed().as_secs_f64() * 1e6 / 64.0;
            let tflops = (2.0 * m as f64 * n as f64 * k as f64) / (us * 1e6);
            eprintln!("m={m:4} n={n:3} f16={out_f16:5} tile={bm:3}x{bn:3}: {us:7.1} us ({tflops:.2} TFLOPS)");
        }
    }
    Ok(())
}
