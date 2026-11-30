use std::path::Path;

/// Every committed fixture must decode to ggml's own floats, bit for bit.
#[test]
fn decoders_match_ggml_bit_exactly() {
    let dir = Path::new("tests/fixtures");
    let mut checked = 0;
    let mut failures: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(dir).expect("fixtures dir") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("bin") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..5], b"QGFIX", "{}", path.display());
        let ty = gguf::GgufType::from_u32(bytes[5] as u32).expect("fixture type is known");
        let canon = quant::Canonical::from_ggml(ty).expect("fixture type is mapped");
        let n_blocks = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as usize;
        let bb = canon.block_bytes() as usize;
        let raw = &bytes[10..10 + n_blocks * bb];
        let expected: Vec<f32> = bytes[10 + n_blocks * bb..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(expected.len(), n_blocks * canon.block_elems() as usize);

        let mut got = vec![0f32; expected.len()];
        quant::dequant_row(canon, raw, &mut got);
        let be = canon.block_elems() as usize;
        let mut bad = 0;
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            if a.to_bits() != b.to_bits() {
                if bad < 3 {
                    println!("{} block {} elem {}: got {a} want {b}", canon.name(), i / be, i % be);
                }
                bad += 1;
            }
        }
        if bad > 0 {
            failures.push(format!("{}: {bad}/{} values differ", canon.name(), expected.len()));
        }
        checked += 1;
    }
    assert!(checked >= 13, "expected the committed fixtures, found {checked}");
    assert!(failures.is_empty(), "decoder mismatches:\n{}", failures.join("\n"));
}

/// `gemv_ref` is the yardstick the GPU kernels are measured against, so it gets
/// its own check: row/block indexing, and agreement with a naive dot product.
#[test]
fn gemv_ref_indexes_rows_and_blocks_correctly() {
    let bytes = std::fs::read("tests/fixtures/iq4_xs.bin").unwrap();
    let n_blocks = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as usize;
    let canon = quant::Canonical::Iq4Xs;
    let bb = canon.block_bytes() as usize;
    let raw = &bytes[10..10 + n_blocks * bb];
    let k = n_blocks * canon.block_elems() as usize;
    let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.017).sin() * 1.3 - 0.2).collect();

    // split the interleaved fixture into the sidecar's two streams
    let bb = canon.block_bytes() as usize;
    let (mut codes, mut params) = (Vec::new(), Vec::new());
    for blk in raw.chunks_exact(bb) {
        for (stream, start, len) in quant::segments(canon) {
            let seg = &blk[*start as usize..*start as usize + *len as usize];
            if *stream == quant::STREAM_CODES { codes.extend_from_slice(seg) } else { params.extend_from_slice(seg) }
        }
    }

    // independent expectation: dequantize, then dot with the same int8 activations
    let mut deq = vec![0f32; k];
    quant::dequant_row(canon, raw, &mut deq);
    let (qa, sa) = quant::quantize_acts(&x);
    let want: f32 = (0..k).map(|i| deq[i] * (qa[i] as f32 * sa[i / 32])).sum();

    let got = quant::gemv_ref(canon, &codes, &params, 1, k as u64, &x);
    assert_eq!(got.len(), 1);
    assert!(
        (got[0] - want).abs() <= 1e-3 * want.abs().max(1.0),
        "gemv_ref {} vs naive {}", got[0], want
    );

    // two identical rows must produce two identical results, not one shifted row
    let mut two_c = codes.clone();
    two_c.extend_from_slice(&codes);
    let mut two_p = params.clone();
    two_p.extend_from_slice(&params);
    let g2 = quant::gemv_ref(canon, &two_c, &two_p, 2, k as u64, &x);
    assert_eq!(g2.len(), 2);
    assert_eq!(g2[0].to_bits(), got[0].to_bits());
    assert_eq!(g2[1].to_bits(), got[0].to_bits());
}

#[test]
fn bf16_q5_0_nvfp4_decoders_match_ggml_spec() {
    use quant::{dequant_block, ue4m3_to_fp32_half, Canonical};

    // BF16: upper 16 bits of f32
    let mut y1 = [0f32; 1];
    dequant_block(Canonical::Bf16, &0x3F80u16.to_le_bytes(), &mut y1);
    assert_eq!(y1[0], 1.0);
    dequant_block(Canonical::Bf16, &0xBF40u16.to_le_bytes(), &mut y1);
    assert_eq!(y1[0], -0.75);

    // Q5_0: d=0.5 (f16 0x3800), qh=0x0001_0001 (bit 0 and bit 16 set), qs[0]=0x21 -> lo=1|16=17 -> +1*0.5, hi=2|16=18 -> +2*0.5
    let mut q5 = [0u8; 22];
    q5[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
    q5[2..6].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    q5[6] = 0x21;
    let mut y32 = [0f32; 32];
    dequant_block(Canonical::Q5_0, &q5, &mut y32);
    assert_eq!(y32[0], 0.5);
    assert_eq!(y32[16], 1.0);
    assert_eq!(y32[1], -8.0); // (0 | 0) - 16 = -16, * 0.5 = -8.0

    // ue4m3 edge cases (matching ggml_ue4m3_to_fp32 with folded *0.5)
    assert_eq!(ue4m3_to_fp32_half(0x00), 0.0);
    assert_eq!(ue4m3_to_fp32_half(0x7F), 0.0);
    assert_eq!(ue4m3_to_fp32_half(0x01), 1.0 / 1024.0);
    assert_eq!(ue4m3_to_fp32_half(0x08), 1.0 / 128.0);
    assert_eq!(ue4m3_to_fp32_half(0x38), 0.5);
    assert_eq!(ue4m3_to_fp32_half(0x7E), 224.0);
    assert_eq!(ue4m3_to_fp32_half(0xFF), 240.0); // bit 7 ignored, only 0x7F is NaN->0

    // NVFP4: 4 sub-blocks of 16; sub 0 scale 0x38 (raw=1.0, half=0.5), qs[0]=0xF7 -> lo=7(+12*0.5=6.0), hi=15(-12*0.5=-6.0)
    let mut nv = [0u8; 36];
    nv[0] = 0x38;
    nv[1] = 0x00;
    nv[2] = 0x7F;
    nv[3] = 0x40; // exp=8, man=0 -> raw=2.0, half=1.0
    nv[4] = 0xF7;
    nv[4 + 24] = 0x32; // sub 3, j=0: lo=2(+2*1=2.0), hi=3(+3*1=3.0)
    let mut y64 = [0f32; 64];
    dequant_block(Canonical::Nvfp4, &nv, &mut y64);
    assert_eq!(y64[0], 6.0);
    assert_eq!(y64[8], -6.0);
    assert_eq!(y64[16], 0.0);
    assert_eq!(y64[32], 0.0);
    assert_eq!(y64[48], 2.0);
    assert_eq!(y64[56], 3.0);
}
