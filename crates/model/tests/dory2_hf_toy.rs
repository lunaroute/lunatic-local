//! Toy Dory 2.0 HF checkpoint directory (`write_toy_dory2_hf_dir`) and its
//! independent ModelOpt NVFP4 / MXFP8 / BF16 reference decoder
//! (`toy_hf_dequant`). No GPU, no real model.

use gguf::{Gguf, GgufType};
use model::dory2::{
    toy_hf_dequant, write_toy_dory2_hf_dir, write_toy_dory2_oracle_gguf, Dory2Config, Dory2Cpu, Dory2CpuOpts,
    Dory2ToyOpts, ToyHfKind,
};
use model::dory2_hf::is_dory2_hf_dir;
use model::safetensors::{Dtype, Safetensors};

/// E2M1 code → value, indexable by the low 3 bits; bit 3 is the sign.
fn e2m1(nib: u8) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = V[(nib & 7) as usize];
    if nib & 8 != 0 { -v } else { v }
}

/// F8_E4M3 byte → value.
fn e4m3(b: u8) -> f32 {
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    if e == 0 {
        sign * m / 512.0
    } else {
        sign * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// UE8M0 byte → value.
fn ue8m0(b: u8) -> f32 {
    if b == 255 { f32::NAN } else if b == 0 { 2f32.powi(-127) } else { 2f32.powi(b as i32 - 127) }
}

#[test]
fn toy_dir_matches_its_config() {
    let dir = tempfile::tempdir().unwrap();
    // Every big matrix NVFP4, except the 96-wide ones (attn_output, ssm_out) and
    // the conditioning matrices / adapters (16-32 wide): BF16 or MXFP8.
    let kind = |name: &str| {
        if name.contains("loop_") || name.ends_with("attn_output.weight") {
            ToyHfKind::Bf16
        } else if name.ends_with("ssm_out.weight") {
            ToyHfKind::Mxfp8
        } else {
            ToyHfKind::Nvfp4
        }
    };
    let cfg = write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 7, logit_bias: None }, &kind).unwrap();
    assert_eq!(cfg.n_embd, 128);
    assert_eq!(cfg.n_ff, 256);
    assert_eq!(cfg.n_ctx_train, 4096);
    assert!(!cfg.eos_ids.is_empty());
    assert!(is_dory2_hf_dir(dir.path()));
}

#[test]
fn oracle_gguf_runs_in_the_cpu_reference() {
    let dir = tempfile::tempdir().unwrap();
    // NVFP4 where width allows, BF16 elsewhere (same closure as the other toy tests).
    let kind = |name: &str| {
        if name.contains("loop_") || name.ends_with("attn_output.weight") {
            ToyHfKind::Bf16
        } else if name.ends_with("ssm_out.weight") {
            ToyHfKind::Mxfp8
        } else {
            ToyHfKind::Nvfp4
        }
    };
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 13, logit_bias: None }, &kind).unwrap();
    let out = tempfile::tempdir().unwrap();
    let path = out.path().join("oracle.gguf");
    let cfg = write_toy_dory2_oracle_gguf(dir.path(), &path).unwrap();
    let g = Gguf::open(&path).unwrap();
    assert!(g.tensors.iter().all(|t| t.ty == Some(GgufType::F32)), "all tensors F32");
    assert_eq!(cfg, Dory2Config::from_gguf(&g).unwrap());
    let cpu = Dory2Cpu::open(&g, Dory2CpuOpts { half_operands_in_batches: false }).unwrap();
    let mut st = cpu.new_state(2);
    let logits = cpu.eval(&mut st, &[5u32, 7, 9]).unwrap();
    assert_eq!(logits.len(), 3);
    assert!(logits.iter().flatten().all(|v| v.is_finite()), "oracle logits finite");

    // An NVFP4 matrix in the oracle is the independent ModelOpt decoder's values.
    let (_, want) = toy_hf_dequant(dir.path(), "model.layers.0.mixer.q_proj").unwrap();
    let got: Vec<f32> = g
        .tensor_bytes("blk.0.attn_q.weight")
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(got.len(), want.len());
    for (i, (gv, wv)) in got.iter().zip(&want).enumerate() {
        assert!((gv - wv).abs() <= 1e-6, "blk.0.attn_q.weight[{i}]: got {gv} want {wv}");
    }
}

#[test]
fn reference_decoder_reads_all_three_kinds() {
    let dir = tempfile::tempdir().unwrap();
    // Layer 0 is a DeltaProduct layer: q_proj [16, 128] NVFP4, k_proj [48, 128]
    // MXFP8, z_proj [96, 128] BF16; everything else BF16.
    let kind = |name: &str| match name {
        "blk.0.attn_q.weight" => ToyHfKind::Nvfp4,
        "blk.0.attn_k.weight" => ToyHfKind::Mxfp8,
        _ => ToyHfKind::Bf16,
    };
    write_toy_dory2_hf_dir(dir.path(), &Dory2ToyOpts { seed: 3, logit_bias: None }, &kind).unwrap();

    let (nv_shape, nv) = toy_hf_dequant(dir.path(), "model.layers.0.mixer.q_proj").unwrap();
    let (mx_shape, mx) = toy_hf_dequant(dir.path(), "model.layers.0.mixer.k_proj").unwrap();
    let (bf_shape, bf) = toy_hf_dequant(dir.path(), "model.layers.0.mixer.z_proj").unwrap();
    assert_eq!(nv_shape, vec![16, 128]);
    assert_eq!(nv.len(), 16 * 128);
    assert_eq!(mx_shape, vec![48, 128]);
    assert_eq!(mx.len(), 48 * 128);
    assert_eq!(bf_shape, vec![96, 128]);
    assert_eq!(bf.len(), 96 * 128);

    let st = Safetensors::open_dir(dir.path()).unwrap();

    // NVFP4: decode the raw ModelOpt bytes here, independently of `toy_hf_dequant`:
    // per 16-weight group, 8 code bytes where byte k < 4 packs weights 2k (low
    // nibble) and 2k+1 (high) and byte 4+k packs weights 8+2k and 9+2k.
    let (v, codes) = st.raw("model.layers.0.mixer.q_proj.weight").unwrap();
    assert_eq!(v.dtype, Dtype::U8);
    assert_eq!(v.shape, vec![16, 64]);
    let (_, scales) = st.raw("model.layers.0.mixer.q_proj.weight_scale").unwrap();
    let (sv, s2_bytes) = st.raw("model.layers.0.mixer.q_proj.weight_scale_2").unwrap();
    assert_eq!(sv.dtype, Dtype::F32);
    let s2 = f32::from_le_bytes(s2_bytes[..4].try_into().unwrap());
    let (rows, cols) = (16usize, 128usize);
    assert_eq!(scales.len(), rows * cols / 16);
    for r in 0..rows {
        for g in 0..cols / 16 {
            let sc = e4m3(scales[r * (cols / 16) + g]) * s2;
            let pg = &codes[r * (cols / 2) + g * 8..][..8];
            for k in 0..4 {
                let pairs = [
                    (2 * k, pg[k] & 0xF),
                    (2 * k + 1, pg[k] >> 4),
                    (8 + 2 * k, pg[4 + k] & 0xF),
                    (9 + 2 * k, pg[4 + k] >> 4),
                ];
                for (c, nib) in pairs {
                    let want = e2m1(nib) * sc;
                    let got = nv[r * cols + g * 16 + c];
                    assert!(
                        (got - want).abs() <= 1e-6,
                        "q_proj [{r}, {}]: got {got} want {want} (nibble {nib:#x} scale {sc})",
                        g * 16 + c
                    );
                }
            }
        }
    }
    assert!(nv.iter().any(|&v| v != 0.0), "decoded NVFP4 matrix is all zero");

    // MXFP8: F8_E4M3 codes * 2^(ue8m0 - 127), 32-weight blocks.
    let (v, mx_codes) = st.raw("model.layers.0.mixer.k_proj.weight").unwrap();
    assert_eq!(v.dtype, Dtype::F8E4M3);
    let (mxs, mx_scales) = st.raw("model.layers.0.mixer.k_proj.weight_scale").unwrap();
    assert_eq!(mxs.dtype, Dtype::U8);
    let (mrows, mcols) = (48usize, 128usize);
    assert_eq!(mx_scales.len(), mrows * mcols / 32);
    for i in 0..mrows * mcols {
        let want = e4m3(mx_codes[i]) * ue8m0(mx_scales[i / 32]);
        assert!((mx[i] - want).abs() <= 1e-6, "k_proj[{i}]: got {} want {want}", mx[i]);
    }
    assert!(mx.iter().any(|&v| v != 0.0), "decoded MXFP8 matrix is all zero");

    // BF16: widened exactly.
    let (v, bf_raw) = st.raw("model.layers.0.mixer.z_proj.weight").unwrap();
    assert_eq!(v.dtype, Dtype::Bf16);
    assert_eq!(bf_raw.len(), 96 * 128 * 2);
    for (i, chunk) in bf_raw.chunks_exact(2).enumerate() {
        let want = half::bf16::from_bits(u16::from_le_bytes(chunk.try_into().unwrap())).to_f32();
        assert_eq!(bf[i], want, "z_proj[{i}]");
    }
}
