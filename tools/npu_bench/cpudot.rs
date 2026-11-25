// compute-laden streaming: int8 dot-product accumulate (the GEMV inner op)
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
                    for &w in q.iter() {
                        // int8 x int8 dot of 8 bytes: the dp4a shape
                        let mut p = 0u64;
                        for b in 0..8 {
                            let x = ((w >> (8 * b)) & 0xFF) as i8 as i64;
                            let y = b as i64 + 3;
                            p = p.wrapping_add((x * y) as u64);
                        }
                        acc = acc.wrapping_add(black_box(p));
                    }
                    sink ^= black_box(acc);
                    passes += 1;
                }
                (sink, passes)
            })
        })
        .collect();
    let mut total: u64 = 0;
    for h in handles { total += h.join().unwrap().1; }
    let elapsed = start.elapsed().as_secs_f64();
    let gbps = total as f64 * (gb as f64 / nthreads as f64) / elapsed;
    println!("CPU int8-dot stream: {gbps:.1} GB/s over {elapsed:.1}s ({nthreads} threads)");
}
