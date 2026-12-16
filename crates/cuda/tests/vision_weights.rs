#![cfg(feature = "cuda")]
use anyhow::Result;
use cuda::{
    runtime::{init, Context, Device, Kernels, Stream},
    vision::VisionEncoder,
};

// Both files must describe the same revision and weights, with a lossless
// BF16-to-F16 conversion for matrices. Compare every output, before decoding.
#[test]
#[ignore = "requires matching native and GGUF weights and CUDA"]
fn native_matches_projector() -> Result<()> {
    init()?;
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, dev.sm()?)?;
    let dir = std::env::var("VISION_NATIVE")?;
    let path = std::env::var("VISION_GGUF")?;
    let width = std::env::var("VISION_WIDTH")?.parse::<usize>()?;
    let native = VisionEncoder::native(&ctx, dir.as_ref(), width)?.unwrap();
    let gguf = VisionEncoder::open(&ctx, path.as_ref(), width)?;
    // Distinguish axes, channels and positions. Cover interpolation and
    // a final partial tile with a rectangular, unaligned input.
    let img = image::RgbImage::from_fn(211, 157, |x, y| {
        image::Rgb([x as u8, y as u8, (x ^ y) as u8])
    });
    let mut data = std::io::Cursor::new(Vec::new());
    img.write_to(&mut data, image::ImageFormat::Png)?;
    let encode = |encoder: &VisionEncoder| encoder.encode(&kernels, &stream, data.get_ref(), None);
    let a = encode(&native)?;
    let b = encode(&gguf)?;
    assert_eq!((a.nx, a.ny, a.is_mrope), (b.nx, b.ny, b.is_mrope));
    assert_eq!(a.embds.len(), b.embds.len());
    assert!(a.embds.iter().any(|&x| x != 0.));
    let max = a
        .embds
        .iter()
        .zip(&b.embds)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    eprintln!(
        "{dir} {width} columns {} rows, max absolute difference {max}",
        a.n_tokens
    );
    assert_eq!(max, 0.);
    Ok(())
}
