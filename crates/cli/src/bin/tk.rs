fn main() -> anyhow::Result<()> {
    let model = std::path::Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let g = gguf::Gguf::open(model)?;
    let m = &g.meta;
    println!("model: {}", m.get_str("tokenizer.ggml.model").unwrap_or_default());
    println!("tokens: {}", m.get_str_array("tokenizer.ggml.tokens").map(|v| v.len()).unwrap_or(0));
    println!("merges: {}", m.get_str_array("tokenizer.ggml.merges").map(|v| v.len()).unwrap_or(0));
    println!("pre: {}", m.get_str("tokenizer.ggml.pre").unwrap_or_default());
    let t = m.get_str_array("tokenizer.ggml.tokens").unwrap();
    println!("first tokens: {:?}", &t[..6.min(t.len())]);
    println!("bos/eos: {} / {}", m.get_u32("tokenizer.ggml.bos_token_id").unwrap_or(0), m.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(0));
    println!("chat_template: {} bytes", m.get_str("tokenizer.chat_template").map(|s| s.len()).unwrap_or(0));
    Ok(())
}
