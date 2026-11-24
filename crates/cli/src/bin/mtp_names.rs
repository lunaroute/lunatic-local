fn main() -> anyhow::Result<()> {
    let model = std::path::Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    for e in sc.tensors() {
        if e.name.contains("64.") || e.name.contains("nextn") {
            println!("{:40} {:?} rows={} bytes={}", e.name, e.canonical, e.rows, e.codes_len + e.params_len);
        }
    }
    Ok(())
}
