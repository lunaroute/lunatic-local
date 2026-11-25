fn main() -> anyhow::Result<()> {
    let sc = sidecar::Sidecar::open(std::path::Path::new("models/Qwen3.8-27B-UD-IQ4_XS.qsc"))?;
    use std::collections::BTreeMap;
    let mut wave: BTreeMap<String, (u64, u64)> = BTreeMap::new(); // fmt -> (n, MB)
    for il in 0..65 {
        for t in ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_out", "ffn_gate", "ffn_up", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_output"] {
            let n = format!("blk.{il}.{t}.weight");
            if let Some(e) = sc.tensor(&n) {
                let e2 = wave.entry(format!("{:?}", e.canonical)).or_insert((0, 0));
                *e2 = (e2.0 + 1, e2.1 + e.codes_len + e.params_len);
            }
        }
    }
    println!("all matvec formats (count, MB):");
    for (f, (c, mb)) in wave { println!("  {f}: {c} tensors, {} MB", mb / 1048576); }
    Ok(())
}
