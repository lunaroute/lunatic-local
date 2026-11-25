fn main() -> anyhow::Result<()> {
    let sc = sidecar::Sidecar::open(std::path::Path::new("models/Qwen3.8-27B-UD-IQ4_XS.qsc"))?;
    for n in ["blk.0.attn_qkv.weight","blk.0.attn_gate.weight","blk.0.ssm_beta.weight","blk.0.ssm_alpha.weight","blk.1.attn_qkv.weight","blk.1.attn_gate.weight","blk.1.ssm_beta.weight","blk.1.ssm_alpha.weight"] {
        if let Some(e) = sc.tensor(n) { println!("{n}: {:?} rows={} k_per_row~", e.canonical, e.rows); }
    }
    Ok(())
}
