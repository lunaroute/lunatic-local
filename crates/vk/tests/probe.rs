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
