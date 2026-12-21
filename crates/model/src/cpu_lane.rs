//! Row-split IQ4_XS decode. A completed GPU submission publishes the input;
//! all workers must finish before the next submission consumes their rows.
//! Polling a shader-written checksum cannot distinguish repeated activations,
//! and a bounded shader spin can expire before the host is scheduled.

use anyhow::{Result, ensure};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

#[derive(Clone, Copy)]
pub(crate) struct CpuTensor {
    pub codes: *const u8,
    pub params: *const u8,
    pub rows: u32,
    pub blocks_per_row: u32,
    pub act: *const u32,
    pub scales: *const f32,
    pub out: *mut f32,
    pub split: u32,
}

// GpuDecode retains the mapping and buffers. Workers read immutable inputs
// and chunk() assigns non-overlapping output intervals to each worker.
unsafe impl Send for CpuTensor {}
unsafe impl Sync for CpuTensor {}

pub(crate) struct Wave {
    pub words: u32,
    pub tensors: Vec<CpuTensor>,
}

struct Worker {
    work: mpsc::Sender<Arc<Wave>>,
    done: mpsc::Receiver<()>,
    thread: JoinHandle<()>,
}

pub struct CpuLane {
    workers: Vec<Worker>,
    _weights: Arc<memmap2::MmapRaw>,
}

impl CpuLane {
    pub(crate) fn spawn(n: usize, weights: Arc<memmap2::MmapRaw>) -> Result<Self> {
        #[cfg(target_arch = "x86_64")]
        ensure!(
            std::is_x86_feature_detected!("avx2"),
            "CPU lane requires AVX2"
        );
        #[cfg(target_arch = "aarch64")]
        ensure!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "CPU lane requires dotprod"
        );
        let mut lane = Self {
            workers: Vec::new(),
            _weights: weights,
        };
        for id in 0..n {
            let (work, rx) = mpsc::channel::<Arc<Wave>>();
            let (tx, done) = mpsc::channel();
            let thread = std::thread::Builder::new()
                .name(format!("cpu-lane-{id}"))
                .spawn(move || {
                    let mut act = Vec::<u32>::new();
                    let mut scales = Vec::<f32>::new();
                    let debug = std::env::var_os("QWEN_LANE_DEBUG").is_some();
                    let write = std::env::var_os("QWEN_CPU_NOWRITE").is_none();
                    while let Ok(wave) = rx.recv() {
                        let words = wave.words as usize;
                        act.resize(words, 0);
                        scales.resize(words / 8, 0.0);
                        // Cache the mapped activation once per worker, not once per row.
                        let input = wave.tensors[0];
                        unsafe {
                            std::ptr::copy_nonoverlapping(input.act, act.as_mut_ptr(), words);
                            std::ptr::copy_nonoverlapping(
                                input.scales,
                                scales.as_mut_ptr(),
                                words / 8,
                            );
                        }
                        for &t in &wave.tensors {
                            if let Some((lo, hi)) = chunk(t.split, t.rows, id as u32, n as u32) {
                                let t = CpuTensor {
                                    act: act.as_ptr(),
                                    scales: scales.as_ptr(),
                                    ..t
                                };
                                unsafe { rows::iq4xs_rows(t, lo, hi, debug, write) };
                            }
                        }
                        if tx.send(()).is_err() {
                            break;
                        }
                    }
                })?;
            lane.workers.push(Worker { work, done, thread });
        }
        Ok(lane)
    }

    /// # Safety
    /// All pointers must remain valid until return. The input planes must be
    /// host-visible and idle, and CPU output ranges exclusively owned.
    pub(crate) unsafe fn run(&self, wave: &Arc<Wave>) -> Result<()> {
        // Drain all successful sends even if another worker disconnected.
        let mut sent = 0;
        for w in &self.workers {
            if w.work.send(wave.clone()).is_err() {
                break;
            }
            sent += 1;
        }
        let mut ok = sent == self.workers.len();
        for w in &self.workers[..sent] {
            ok &= w.done.recv().is_ok();
        }
        ensure!(ok, "CPU lane worker exited during decode");
        Ok(())
    }
}

impl Drop for CpuLane {
    fn drop(&mut self) {
        for w in self.workers.drain(..) {
            drop(w.work);
            let _ = w.thread.join();
        }
    }
}

mod rows;
use rows::chunk;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_finish_repeated_waves_before_drop() {
        #[cfg(target_arch = "x86_64")]
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let codes = vec![0x88u8; 128 * 5];
        let params = [0x3c00u64; 5];
        let scales = [1.0f32; 8];
        let weights = memmap2::MmapMut::map_anon(4096).unwrap();
        let lane = CpuLane::spawn(4, Arc::new(weights.into())).unwrap();
        for value in [1u32, 1, 3, 2] {
            let act = [0x01010101u32 * value; 64];
            let mut out = [0f32; 5];
            let wave = Arc::new(Wave {
                words: 64,
                tensors: vec![CpuTensor {
                    codes: codes.as_ptr(),
                    params: params.as_ptr().cast(),
                    rows: 5,
                    blocks_per_row: 1,
                    act: act.as_ptr(),
                    scales: scales.as_ptr(),
                    out: out.as_mut_ptr(),
                    split: 2,
                }],
            });
            unsafe { lane.run(&wave) }.unwrap();
            assert_eq!(&out[..2], &[0.0; 2]);
            let expected =
                -32.0 * 256.0 * quant::ggml_tables::KVALUES_IQ4NL[8] as f32 * value as f32;
            assert_eq!(&out[2..], &[expected; 3]);
        }
    }
}
