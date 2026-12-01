//! Real-model checks. Run with: cargo test -p lunatic-local -- --ignored --nocapture
const MODEL: &str = "../../models/Qwen3.8-27B-UD-IQ4_XS.gguf";

#[test]
#[ignore = "needs the 27B model"]
fn build_is_fast_load_is_instant_and_nothing_is_lost() {
    let model = std::path::Path::new(MODEL);
    if !model.exists() {
        eprintln!("model absent, nothing to check");
        return;
    }
    let g = gguf::Gguf::open(model).unwrap();
    let out = model.with_extension("qsc.test");
    let _ = std::fs::remove_file(&out);

    let t = std::time::Instant::now();
    let h = sidecar::build(&g, &out, 4096).unwrap();
    let build_s = t.elapsed().as_secs_f64();
    // 60 s is the target for the shipped release binary; an unoptimised test
    // build pays ~14x for the same byte copies.
    let budget = if cfg!(debug_assertions) { 180.0 } else { 60.0 };
    assert!(build_s <= budget, "build took {build_s:.1}s (budget {budget}s)");

    let payload: u64 = h.tensors.iter().map(|e| e.codes_len + e.params_len).sum();
    let src: u64 = g.tensors.iter().map(|t| t.nbytes).sum();
    assert_eq!(payload, src, "every weight byte must survive the relayout");

    let t = std::time::Instant::now();
    let sc = sidecar::Sidecar::open(&out).unwrap();
    let open_s = t.elapsed().as_secs_f64();
    assert!(open_s < 2.0, "warm open took {open_s:.3}s");
    assert_eq!(sc.tensors().len(), 866);

    std::fs::remove_file(&out).ok();
    eprintln!("build {build_s:.1}s, open {open_s:.3}s, {} tensors", sc.tensors().len());
}
