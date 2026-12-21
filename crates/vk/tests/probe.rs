#[test]
#[ignore = "requires the Arc B390"]
fn streaming_read_reaches_the_measured_ceiling() {
    let gpu = vk::Gpu::new().unwrap();
    let bytes = 1u64 << 30;
    let secs = vk::probe_bw(&gpu, bytes, 1_048_576).unwrap();
    let gbs = bytes as f64 / secs / 1e9;
    println!("streaming read: {gbs:.1} GB/s, import align {}", gpu.min_import_align());
    // a sanity bound, not a benchmark: the desktop shares this memory system.
    // measured 93-103 GB/s depending on what else is running.
    assert!(gbs > 85.0, "got {gbs:.1} GB/s; the GPU path looks broken");
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires an Intel Arc or AMD RDNA UMA iGPU"]
fn readback_gpu_written_logits() -> anyhow::Result<()> {
    use std::time::Instant;
    let gpu = vk::Gpu::new()?;
    eprintln!("{}", gpu.info());
    let n = 248_320 * 2 * 4;
    let size = (n + 32) as u64;
    let mut out = vec![0; n + 2];
    let mut median = |buf: vk::Buf| -> anyhow::Result<_> {
        let mut times = Vec::new();
        for i in 0..21 {
            let word = 0x01234567u32 + i;
            gpu.run_items(&[vk::Item::Fill(&buf, 0, size, word, false)], 1)?;
            let start = Instant::now();
            gpu.read_buf(&buf, &mut out[1..=n])?;
            times.push(start.elapsed());
            assert!(out[1..=n].chunks_exact(4).all(|x| x == word.to_ne_bytes()));
        }
        for off in [0, 1, 32] {
            for len in [0, 31, 32, 4095, 4096, 4097, n] {
                out.fill(0xaa);
                gpu.read_buf_at(&buf, off as u64, &mut out[1..1 + len])?;
                assert_eq!((out[0], out[1 + len]), (0xaa, 0xaa));
                let pattern = (0x01234567u32 + 20).to_ne_bytes();
                assert!(out[1..1 + len].iter().enumerate().all(|(j, &x)| x == pattern[(off + j) % 4]));
            }
        }
        times.sort_unstable();
        Ok(times[10])
    };
    let normal = median(gpu.alloc(size)?)?;
    let readback = median(gpu.alloc_readback(size)?)?;
    eprintln!("two rows: normal={normal:?} readback={readback:?}");
    assert!(readback * 2 < normal);
    Ok(())
}
