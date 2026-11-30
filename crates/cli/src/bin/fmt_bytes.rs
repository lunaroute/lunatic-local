fn main() -> anyhow::Result<()> {
    let model = std::path::Path::new("models/Qwen3.8-27B-UD-IQ4_XS.gguf");
    let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
    use quant::Canonical::*;
    let mut tot: std::collections::BTreeMap<String, (u64, usize)> = Default::default();
    for e in sc.tensors() {
        let c = e.canonical;
        // only decode-graph tensors: skip mtp/dupes by name prefix budget
        if e.name.starts_with("mtp") { continue; }
        let g = c.name();
        let e2 = tot.entry(g.to_string()).or_insert((0,0));
        e2.0 += e.codes_len + e.params_len; e2.1 += 1;
    }
    let mut all: Vec<_> = tot.iter().collect();
    all.sort_by_key(|(_, (b,_))| std::cmp::Reverse(*b));
    let mut sum = 0;
    for (k, (b, n)) in all { println!("{k:9} {b:>12} B = {:>6.2} GB  ({n} tensors)", *b as f32/1e9); sum += b; }
    println!("TOTAL {sum} B = {:.2} GB", sum as f32 / 1e9);
    Ok(())
}
