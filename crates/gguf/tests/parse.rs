#[test]
fn parses_real_model_metadata() {
    let path = std::path::Path::new("../../models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    if !path.exists() { return; }              // skipped without the model
    let g = gguf::Gguf::open(path).unwrap();
    assert_eq!(g.meta.get_str("general.architecture"), Some("qwen35"));
    assert_eq!(g.meta.get_u32("qwen35.block_count"), Some(65));
    assert_eq!(g.meta.get_u32("qwen35.embedding_length"), Some(5120));
    assert_eq!(g.tensors.len(), 866);
    assert_eq!(g.vocab.tokens.len(), 248320);
    assert_eq!(g.vocab.bos, 248044);
    assert_eq!(g.tensor_bytes("blk.0.ssm_norm.weight").unwrap().len(), 128 * 4);
}
