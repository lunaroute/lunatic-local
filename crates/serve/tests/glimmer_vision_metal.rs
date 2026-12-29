//! Ignored: needs the real checkpoint pair.
//! GLIMMER_GGUF=models/muse-glimmer/Muse-Glimmer-1.5-30B-IQ2_XXS.gguf
//! GLIMMER_MMPROJ=models/muse-glimmer/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
use std::path::Path;

/// The 16 GiB Mac cannot hold two loaded 30B Glimmer engines at once.
static BIG: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn png64() -> Vec<u8> {
    let img = image::RgbImage::from_fn(64, 64, |x, y| image::Rgb([(x * 4) as u8, (y * 4) as u8, 128]));
    let mut c = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut c, image::ImageFormat::Png)
        .unwrap();
    c.into_inner()
}

#[test]
#[ignore]
fn serves_an_image_on_mac_metal() {
    let _big = BIG.lock().unwrap();
    let gguf = std::env::var("GLIMMER_GGUF").unwrap();
    let mmproj = std::env::var("GLIMMER_MMPROJ").unwrap();
    let mut eng = serve::Engine::open_with_mmproj(
        Path::new(&gguf),
        None,
        0,
        1024,
        None,
        false,
        false,
        false,
        Some(Path::new(&mmproj)),
        false,
    )
    .unwrap();
    assert!(eng.supports_vision(), "expected a vision encoder");
    let image = eng.encode_image_bytes(&png64()).unwrap();
    let chunks = eng.split_prompt_with_images(&format!("{}What is in this image?", serve::IMAGE_SENTINEL), 1).unwrap();
    let (logits, cached) = eng.eval_logits_mm(&chunks, &[image.clone()]).unwrap();
    assert!(!logits.is_empty() && cached == 0);
    let n = eng.chat_tokens_mm(&chunks, &[image], 8, None, &mut |_| true).unwrap();
    assert!(n > 0 && n <= 8);
}

#[test]
#[ignore]
fn rejects_a_bad_mmproj_path() {
    let _big = BIG.lock().unwrap();
    let gguf = std::env::var("GLIMMER_GGUF").unwrap();
    let bad = std::env::temp_dir().join("lunatic-not-a-mmproj.bin");
    std::fs::write(&bad, b"nope").unwrap();
    let r = serve::Engine::open_with_mmproj(
        Path::new(&gguf),
        None,
        0,
        1024,
        None,
        false,
        false,
        false,
        Some(&bad),
        false,
    );
    assert!(r.is_err(), "an explicit non-mmproj path must fail open");
}
