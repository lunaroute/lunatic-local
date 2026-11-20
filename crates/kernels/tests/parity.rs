//! Every GPU kernel must match the CPU reference, which is itself bit-exact
//! against ggml. Run: cargo test --release -p kernels -- --ignored --nocapture
use quant::Canonical;
use std::path::Path;

const MODEL: &str = "../../models/Qwen3.8-27B-UD-IQ4_XS.gguf";

#[test]
#[ignore = "needs the 27B model and its sidecar"]
fn every_kernel_matches_the_reference() {
    let model = Path::new(MODEL);
    if !model.exists() {
        eprintln!("model absent");
        return;
    }
    let gpu = vk::Gpu::new().unwrap();
    let g = gguf::Gguf::open(model).unwrap();
    let sc_path = model.with_extension("qsc");
    if !sc_path.exists() {
        sidecar::build(&g, &sc_path, 4096).unwrap();
    }
    let sc = sidecar::Sidecar::open(&sc_path).unwrap();

    let mut checked = 0;
    for canon in [
        Canonical::Iq4Xs, Canonical::Q8, Canonical::Q4K, Canonical::Q5K,
        Canonical::Q6K, Canonical::Q2K, Canonical::Q3K,
        // F32/F16 appear only as 1-D norms in this model, which are elementwise
        // and never go through a GEMV; scalar GEMV stays untested until a model
        // has a 2-D F16 tensor.
    ] {
        let Some(e) = sc.tensors().iter().find(|e| e.canonical == canon).cloned() else {
            println!("{:?}: not present in this model, skipped", canon);
            continue;
        };
        let k = (e.n_blocks * canon.block_elems() / e.rows) as usize;
        // a tensor with a large k tests the strided loop; small ones test layout
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.013).sin() * 2.0 - 0.1).collect();

        let got = kernels::gemv(&gpu, &sc, &e.name, &x).unwrap();
        let want = quant::gemv_ref(canon, sc.codes(&e), sc.params(&e), e.rows, k as u64, &x);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let rel = max_err / scale;
        println!(
            "{:<9} {} rows={} k={} max abs err {:.2e} (rel {:.2e})",
            canon.name(), e.name, e.rows, k, max_err, rel
        );
        assert!(rel < 3e-2, "{} ({:?}) diverges: rel {:.2e}", e.name, canon, rel);
        checked += 1;
    }
    assert!(checked >= 7, "checked only {checked} formats");
}
