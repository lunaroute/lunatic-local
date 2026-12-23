#[cfg(target_os = "linux")]
#[test]
fn stream_fence_reuse() -> anyhow::Result<()> {
    let Ok(gpu) = vk::Gpu::new() else { eprintln!("skipping: no Vulkan GPU"); return Ok(()) };
    eprintln!("{}", gpu.info().lines().next().unwrap());
    let buf = gpu.alloc_readback(4096)?;
    let rec = gpu.record_items(&[vk::Item::Fill(&buf, 0, 4096, 123, false)])?;
    // SAFETY: the readback buffer stays live until all submissions retire.
    let retired = unsafe { gpu.submit_recorded_async(&rec)? };
    assert_ne!(retired.0, 0);
    assert!(unsafe { gpu.submit_recorded_async(&rec) }.is_err());
    assert!(gpu.submit_recorded(&rec).is_err());
    let transient = unsafe { gpu.run_items_async(&[vk::Item::Fill(&buf, 0, 4096, 456, true)]) };
    let first = gpu.wait_cmd(retired);
    let transient = transient?;
    gpu.wait_cmd(transient)?;
    first?;
    assert_ne!(retired, transient);
    let mut got = [0u32; 1024];
    gpu.read_buf(&buf, bytemuck::cast_slice_mut(&mut got))?;
    assert!(got.iter().all(|&v| v == 456));
    let next = unsafe { gpu.submit_recorded_async(&rec)? };
    drop(rec);
    assert_ne!(next, retired);
    assert!(gpu.wait_cmd(retired).is_err());
    gpu.wait_cmd(next)?;
    assert!(gpu.wait_cmd(next).is_err());
    gpu.read_buf(&buf, bytemuck::cast_slice_mut(&mut got))?;
    assert!(got.iter().all(|&v| v == 123));
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires Vulkan UMA host import"]
fn imported_expert_reuse() -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;
    let gpu = vk::Gpu::new()?;
    eprintln!("{} host alignment {}", gpu.info(), gpu.min_import_align());
    let size = 128 << 10;
    let parent = gpu.alloc_imported_expert(size + 16384)?;
    let buf = gpu.subview(&parent, 16384, size)?;
    assert!(buf.is_imported_expert() && parent.is_imported_expert());
    drop(parent);
    assert_eq!(gpu.allocated.load(Ordering::Relaxed), size + 16384);
    assert_eq!(buf.ptr as usize % 16384, 0);
    let out = gpu.alloc_readback(size)?;
    assert!(!out.is_imported_expert());
    let pipe = vk::consume_pipe(&gpu, &out, &buf, &out)?;
    let push = vk::flag_push(5, 0, size as u32 / 4);
    let mut words = vec![0u32; size as usize / 4];
    for i in 0..3 {
        let mut expected: Vec<_> = (0..words.len() as u32).map(|x| x ^ (0x12345678 + i.min(1))).collect();
        if i == 2 { *expected.last_mut().unwrap() ^= 1; }
        gpu.write_buf(&buf, bytemuck::cast_slice(&expected))?;
        if i == 2 { *expected.last_mut().unwrap() ^= 1; }
        gpu.run_items(&[vk::Item::Dispatch(&pipe, &push, 1)], 1)?;
        gpu.read_buf(&out, bytemuck::cast_slice_mut(&mut words))?;
        let first_bad = words.iter().zip(&expected).position(|(a, b)| a != b);
        assert_eq!(first_bad, (i == 2).then_some(words.len() - 1));
    }
    Ok(())
}

#[test]
#[ignore = "requires Arc B390 or AMD Strix UMA"]
fn streaming_read_reaches_the_measured_ceiling() {
    let gpu = vk::Gpu::new().unwrap();
    let bytes = 1u64 << 30;
    let secs = vk::probe_bw(&gpu, bytes, 1_048_576).unwrap();
    let gbs = bytes as f64 / secs / 1e9;
    println!("streaming read: {gbs:.1} GB/s, import align {}", gpu.min_import_align());
    // a sanity bound, not a benchmark: the desktop shares this memory system.
    // measured 93-103 GB/s on Arc B390 and 81-87 GB/s on Strix Point 890M depending on desktop activity.
    #[cfg(not(target_os = "macos"))]
    let floor = if (gpu.props.vendor_id, gpu.props.device_id) == (0x1002, 0x150e) { 75.0 } else { 85.0 };
    #[cfg(target_os = "macos")]
    let floor = 85.0;
    assert!(gbs > floor, "got {gbs:.1} GB/s (floor {floor:.1}); the GPU path looks broken");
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
