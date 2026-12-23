#[test]
fn maps_every_type_in_the_real_model() {
    let path = std::path::Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    if !path.exists() { return; }
    let g = gguf::Gguf::open(path).unwrap();
    let hist = quant::type_histogram(&g.tensors);
    assert_eq!(hist.len(), 13, "this model uses 13 distinct ggml types");
    assert_eq!(*hist.get(&quant::GgmlType::Iq4Xs).unwrap() / 1_000_000, 8055);
    for t in &g.tensors {
        assert!(
            t.ty.and_then(quant::Canonical::from_ggml).is_some(),
            "unmapped tensor {} with type id {}", t.name, t.ty_raw
        );
    }
}

#[test]
fn unmapped_type_is_none_not_a_guess() {
    assert_eq!(quant::Canonical::from_ggml(quant::GgmlType::Mxfp4), Some(quant::Canonical::Mxfp4));
    assert_eq!(quant::Canonical::from_ggml(quant::GgmlType::Q8_1), None);
    assert_eq!(quant::Canonical::from_ggml(quant::GgmlType::Q8K), None);
    assert_eq!(quant::GgmlType::from_u32(9999), None);
}
