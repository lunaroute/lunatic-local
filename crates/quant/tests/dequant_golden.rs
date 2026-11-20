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
