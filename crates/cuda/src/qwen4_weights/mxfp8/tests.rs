use super::*;
use crate::runtime::{has_cuda_gpu, Device, Sm};
use crate::safetensors::write_safetensors;
use crate::toy_ckpt::{e4m3_from_f32, e4m3_to_f32, pow2ceil};

// Independent CPU block conversion, then the pre-existing generic MMA
// repacker. Test two TP shards, non-power-of-two scales and a tail batch.
#[test]
fn fused_fp8_to_mxfp8_matches_reference() -> Result<()> {
    if !has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    let ctx = Context::primary(&dev)?;
    let stream = Stream::new(&ctx, 0)?;
    let kernels = Kernels::load_auto(&ctx, Sm::from_cc(dev.compute_capability()?))?;
    let (e, h, inter) = (5usize, 256usize, 256usize);
    let mut seed = 123456789u64;
    let mut gen_codes = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if i / 32 % 127 == 0 {
                    0
                } else {
                    (seed >> 56) as u8 & 0xfd
                }
            })
            .collect()
    };
    let gu = gen_codes(e * 2 * inter * h);
    let down = gen_codes(e * h * inter);
    let scales: Vec<f32> = (0..e * 8).map(|i| (1 + i) as f32 * 0.00037).collect();
    let file = tempfile::NamedTempFile::new()?;
    write_safetensors(
        file.path(),
        &[
            (
                "l.mlp.experts.gate_up_proj",
                "F8_E4M3",
                &[e, 2 * inter, h],
                &gu,
            ),
            (
                "l.mlp.experts.gate_up_proj_scale_inv",
                "F32",
                &[e, 4, 2],
                bytemuck::cast_slice(&scales),
            ),
            ("l.mlp.experts.down_proj", "F8_E4M3", &[e, h, inter], &down),
            (
                "l.mlp.experts.down_proj_scale_inv",
                "F32",
                &[e, 2, 2],
                bytemuck::cast_slice(&scales[..e * 4]),
            ),
        ],
    )?;
    let st = Safetensors::open_file(file.path())?;
    let local = inter / 2;
    let staging = DeviceBuffer::alloc(&ctx, 2 * h * local)?;
    let ref_staging = DeviceBuffer::alloc(&ctx, e * 2 * h * local)?;
    for rank in 0..2 {
        let DevExperts::Mxfp8 {
            w13,
            w13_scale,
            w2,
            w2_scale,
            repacked,
        } = load(
            &ctx, &stream, &kernels, &staging, &st, "l", true, e, h, inter, local, rank,
        )?
        else {
            panic!("wrong expert format")
        };
        assert!(repacked);
        for (is_down, rows, cols, codes, scale_buf) in [
            (false, 2 * local, h, w13, w13_scale),
            (true, h, local, w2, w2_scale),
        ] {
            let mut q = Vec::new();
            let mut s = Vec::new();
            for ei in 0..e {
                for r in 0..rows {
                    for c in (0..cols).step_by(32) {
                        let (src, full_r, full_c, width) = if is_down {
                            (&down, ei * h + r, rank * local + c, inter)
                        } else {
                            (&gu, (2 * ei + r % 2) * inter + rank * local + r / 2, c, h)
                        };
                        let scale = scales[(full_r / 128) * (width / 128) + full_c / 128];
                        let off = full_r * width + full_c;
                        let block = &src[off..off + 32];
                        let val = |x: &u8| e4m3_to_f32(*x) * scale;
                        let mx = block.iter().map(val).map(f32::abs).fold(0.0, f32::max);
                        let p2 = pow2ceil((mx / 448.0).max(f32::MIN_POSITIVE));
                        s.push(if mx == 0.0 {
                            0
                        } else {
                            (p2.to_bits() >> 23) as u8
                        });
                        q.extend(block.iter().map(val).map(|v| e4m3_from_f32(v / p2)));
                    }
                }
            }
            for (dst, src, kernel, div) in [
                (codes, q, "ink2_repack_moe_codes_mma", 32),
                (scale_buf, s, "ink2_repack_mxfp8_scales_mma", 2),
            ] {
                let reference = repack_moe_buf(
                    &ctx,
                    &stream,
                    &kernels,
                    &ref_staging,
                    kernel,
                    &src,
                    e,
                    rows,
                    src.len() / e / rows,
                    div,
                )?;
                stream.synchronize()?;
                let mut expected = vec![0; src.len()];
                let mut actual = vec![0; src.len()];
                reference.read(0, &mut expected)?;
                dst.read(0, &mut actual)?;
                if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                    panic!(
                        "{kernel} rank={rank} down={is_down} at {i}: {} != {}",
                        actual[i], expected[i]
                    );
                }
            }
        }
    }
    Ok(())
}
