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

#[cfg(not(target_os = "macos"))]
#[test]
fn info_uses_only_reported_memory_entries() {
    let Ok(mut gpu) = vk::Gpu::new() else { return };
    let heaps = gpu.mem_props.memory_heap_count as usize;
    let types = gpu.mem_props.memory_type_count as usize;
    // Unused array elements are not part of the Vulkan device description.
    for heap in &mut gpu.mem_props.memory_heaps[heaps..] {
        heap.size = 1 << 30;
    }
    for ty in &mut gpu.mem_props.memory_types[types..] {
        ty.heap_index = 0;
    }
    let info = gpu.info();
    assert!(info.contains(&format!("max workgroup count: {:?}", gpu.props.limits.max_compute_work_group_count)));
    assert_eq!(info.lines().filter(|line| line.starts_with("heap[")).count(), heaps);
    assert_eq!(info.lines().filter(|line| line.starts_with("  type[")).count(), types);
}
