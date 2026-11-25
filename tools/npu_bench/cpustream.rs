use std::hint::black_box;
use std::thread;
fn main() {
    let gb: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(4);
    let nthreads: usize = std::env::args().nth(2).and_then(|a| a.parse().ok()).unwrap_or(16);
    let secs: u64 = std::env::args().nth(3).and_then(|a| a.parse().ok()).unwrap_or(8);
    let bytes = gb << 30;
    let buf: &'static [u8] = Box::leak(vec![7u8; bytes].into_boxed_slice());
    let start = std::time::Instant::now();
    let per = bytes / nthreads;
    let handles: Vec<_> = (0..nthreads)
        .map(|t| {
            let c = &buf[t * per..(t + 1) * per];
            thread::spawn(move || {
                let q: &[u64] = unsafe { std::slice::from_raw_parts(c.as_ptr() as *const u64, c.len() / 8) };
                let mut sink = 0u64;
                let mut passes = 0u64;
                while start.elapsed().as_secs() < secs {
                    let mut acc = 0u64;
                    for v in q.iter() { acc = acc.wrapping_add(black_box(*v)); }
                    sink ^= black_box(acc);
                    passes += 1;
                }
                (sink, passes)
            })
        })
        .collect();
    let mut total_passes: u64 = 0;
    for h in handles { total_passes += h.join().unwrap().1; }
    let elapsed = start.elapsed().as_secs_f64();
    let gbps = total_passes as f64 * (gb as f64 / nthreads as f64) / elapsed;
    println!("CPU read: {gbps:.1} GB/s over {elapsed:.1}s ({nthreads} threads, {gb} GB, {total_passes} thread-passes)");
}
