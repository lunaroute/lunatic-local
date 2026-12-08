#![cfg(feature = "vulkan")]
//! Live Vulkan smoke test for `VisionEncoder` across Qwen4-35B-A3B, Qwen3.8-27B, and Inkling-2-Mini `mmproj-F16.gguf`.

use model::vision::VisionEncoder;
use std::path::Path;
use vk::Gpu;

#[test]
#[ignore]
fn vision_encoders_all_three_mmproj_smoke() {
    let gpu = Gpu::new().expect("vulkan gpu");
    let img_bytes = std::fs::read("/home/eran/work/lunatic-qwen-intel/llama.cpp/tools/mtmd/test-1.jpeg")
        .expect("read test-1.jpeg");
    let paths = [
        ("Qwen4-35B-A3B", "/home/eran/work/lunatic-qwen-intel/models/Qwen4-35B-A3B-UD-IQ4_XS/mmproj-F16.gguf"),
        ("Qwen3.8-27B", "/home/eran/work/lunatic-qwen-intel/models/Qwen3.8-27B-mmproj-F16.gguf"),
        ("Inkling-2-Mini", "/home/eran/work/lunatic-qwen-intel/models/Inkling-2-Mini-mmproj-F16.gguf"),
    ];
    for (name, p) in paths {
        let path = Path::new(p);
        if !path.exists() { continue; }
        let enc = VisionEncoder::open(path, &gpu).expect(name);
        // Warm once, then time
        let _ = enc.encode_image_bytes(&gpu, &img_bytes).expect(name);
        let out = enc.encode_image_bytes(&gpu, &img_bytes).expect(name);
        let nan_c = out.embds.iter().filter(|v| !v.is_finite()).count();
        let rms = (out.embds.iter().map(|v| v * v).sum::<f32>() / out.embds.len() as f32).sqrt();
        eprintln!(
            "[{name}] arch={:?} grid={}x{} ({} toks x {}) | {:.1} ms | rms={rms:.4} nan={nan_c} | [0..4]={:.3?}",
            enc.cfg.arch, out.nx, out.ny, out.n_tokens, enc.cfg.proj_dim, out.encode_ms, &out.embds[..4]
        );
        assert_eq!(nan_c, 0);
        assert!(rms > 0.01 && rms < 100.0, "{name} bad rms {rms}");
    }
}
