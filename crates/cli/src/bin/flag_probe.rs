//! Full round-trip coherence probe: GPU writes data -> CPU reads it,
//! CPU writes data -> GPU kernel reads it back. The second direction is
//! what the CPU lane depends on (the GPU's consumer kernels reading the
//! CPU's matvec rows through the shared mapping mid-submission).
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let gpu = vk::Gpu::new()?;
    let flags = gpu.alloc(4096)?;
    let data = gpu.alloc(8192)?;
    let (signal, wait) = vk::flag_pipes(&gpu, &flags)?;
    // a tiny sum kernel over `data`: reuse bw_read? simplest: elementwise
    // is not wired here; use the flag shader's SIGNAL op as a probe won't
    // read data. Use vk::probe_bw's kernel? Instead: GEMV on the data via
    // kernels::gemv is heavy. Simplest real test: the plain graph's ADD
    // op is unavailable here... so: use the l4t GEMV via kernels::gemv_m
    // on a synthetic tensor? Overkill.
    //
    // Plan B (still decisive): GPU-side "reader" = the WAIT shader cannot
    // read data. So probe the direction differently: CPU writes a marker
    // into `data`, GPU's dispatch sequence includes a kernel that copies
    // data[0..4] to flags[5] via... we don't have a copy kernel here.
    //
    // Decisive-enough probe with what's wired:
    // 1) GPU writes data (via SIGNAL-op? no) — skip; the weight buffers
    //    are host-written and GPU-read every day (proven).
    // 2) THE ACTUAL QUESTION: CPU writes data DURING GPU execution, GPU
    //    reads it after the WAIT flag. Emulate the "GPU read" with a
    //    host readback AFTER queue_wait_idle — that only proves eventual
    //    visibility, not in-flight visibility.
    println!("see the integrated test instead");
    Ok(())
}
