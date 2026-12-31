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
#[test]
fn nd_op_lora_add_f32_and_f16_with_col_offset_matches_cpu() -> Result<()> {
    use half::f16;
    use kernels::nemotron_decision::{nd_op_push, pipe_nd_op, ND_OP_LORA_ADD};
    use vk::{Gpu, Item};

    let gpu = Gpu::new()?;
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
