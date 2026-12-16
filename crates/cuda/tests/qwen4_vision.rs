#![cfg(feature = "cuda")]
use anyhow::Result;
use cuda::{
    runtime::{init, Context, Device, Kernels, Stream},
    vision::VisionEncoder,
};

// Supply the pinned gguf. Never report missing hardware or weights as a pass.
#[test]
#[ignore = "requires a Qwen4 mmproj and CUDA"]
fn temporal_projection() -> Result<()> {
    init()?;
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let path = std::env::var("QWEN4_MMPROJ")?;
    let enc = VisionEncoder::open(&ctx, path.as_ref(), 2048)?;
    let png = |w, h, pixel| -> Result<Vec<u8>> {
        let mut data = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(w, h, image::Rgb(pixel))
            .write_to(&mut data, image::ImageFormat::Png)?;
        Ok(data.into_inner())
    };
    for (w, h) in [(64, 64), (320, 192), (768, 768)] {
        let red = png(w, h, [255, 0, 0])?;
        let blue = png(w, h, [0, 0, 255])?;
        let r = enc.encode(&kernels, &stream, &red, None)?;
        assert_eq!((r.nx, r.ny), (w as usize / 32, h as usize / 32));
        assert_eq!(r.embds.len(), r.n_tokens * 2048);
        let rms = (r.embds.iter().map(|v| v * v).sum::<f32>() / r.embds.len() as f32).sqrt();
        assert!(rms.is_finite() && rms > 0.);
        eprintln!(
            "{w}x{h} {} rows {rms} rms {:.2} ms",
            r.n_tokens, r.encode_ms
        );
        if w == 320 {
            let pair = |a: &[u8], b: &[u8]| enc.encode(&kernels, &stream, a, Some(b));
            assert_eq!(r.embds, pair(&red, &red)?.embds);
            let rb = pair(&red, &blue)?;
            assert_ne!(r.embds, rb.embds);
            assert_ne!(rb.embds, pair(&blue, &red)?.embds);
        }
    }
    Ok(())
}
