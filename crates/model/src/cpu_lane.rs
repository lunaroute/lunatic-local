//! The CPU lane: N worker threads computing a row-share of the model's
//! IQ4_XS matvecs concurrently with the GPU's share — harvesting the
//! ~45-50 GB/s of idle bandwidth beside the iGPU's 102 (measured).
//!
//! Protocol per wave (the graph builder inserts the flag steps):
//!   the GPU fills the wave's input plane (QUANT), then SIGNALs
//!   flags[input] = seq. Every worker polls that slot, computes its
//!   chunk of rows [split, R) for each tensor in the wave, then bumps a
//!   task counter; the worker that sees the counter complete the wave
//!   writes flags[done] = seq. The GPU's WAIT spin on flags[done]
//!   clears and consumers run. Waves serialize through the GPU's own
//!   dependency chain, so workers never run ahead more than one wave
//!   poll. Token completion is implied: the GPU's last WAIT cannot pass
//!   until the lane's last write.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

/// one participating tensor's CPU-side description. All raw pointers:
/// the sidecar mmap and the graph's host-visible buffers outlive the lane.
#[derive(Clone, Copy)]
pub struct CpuTensor {
    pub codes: *const u8,
    pub params: *const u8,
    pub rows: u32,
    pub blocks_per_row: u32, // 256-elem blocks
    /// act plane base (u32 words, 4 int8 each) for this tensor's input
    pub act: *const u32,
    /// scale plane base (f32 per 32 elems)
    pub scales: *const f32,
    /// output buffer (f32 per row); the CPU owns rows [split, rows)
    pub out: *mut f32,
    pub split: u32,
}

unsafe impl Send for CpuTensor {}
unsafe impl Sync for CpuTensor {}

/// a wave: tensors sharing one input plane, one checksum/wait pair.
/// The GPU writes an FNV hash of one word per 64B line of `plane`
/// (first `words` u32s) into flags[input_flag]; the CPU verifies its
/// own view of the plane against it before computing — the GPU's flag
/// write can become host-visible before its bulk writes do (measured).
#[derive(Clone, Copy)]
pub struct Wave {
    pub input_flag: u32,
    pub done_flag: u32,
    pub plane: *const u32,
    pub words: u32,
    pub scales: *const u32, // f32 bits, words/8 of them
    pub tensors: &'static [CpuTensor],
}

unsafe impl Send for Wave {}
unsafe impl Sync for Wave {}

/// per-token plan; armed before the schedule runs. Leaked by the caller
/// for the token's duration (pointers are stable, the vec is small).
pub struct LanePlan {
    pub seq: u32,
    pub waves: Vec<Wave>,
}

unsafe impl Send for LanePlan {}
unsafe impl Sync for LanePlan {}

pub struct CpuLane {
    #[allow(dead_code)]
    n: u32,
    stop: Arc<AtomicBool>,
    armed_seq: Arc<AtomicU32>,
    task_counter: Arc<AtomicU32>,
    plan_slot: Arc<std::sync::Mutex<Option<&'static LanePlan>>>,
    threads: Vec<JoinHandle<()>>,
}

impl CpuLane {
    /// `flags_addr`: mapped pointer of the GPU flag buffer (u32 slots)
    pub fn spawn(n_threads: usize, flags_addr: usize) -> Self {
        let n = n_threads.max(1) as u32;
        let stop = Arc::new(AtomicBool::new(false));
        let armed_seq = Arc::new(AtomicU32::new(0));
        let task_counter = Arc::new(AtomicU32::new(0));
        let plan_slot: Arc<std::sync::Mutex<Option<&'static LanePlan>>> =
            Arc::new(std::sync::Mutex::new(None));
        let mut threads = Vec::new();
        for worker_id in 0..n {
            let stop = stop.clone();
            let armed = armed_seq.clone();
            let counter = task_counter.clone();
            let slot = plan_slot.clone();
            threads.push(std::thread::spawn(move || {
                let mut last_seq = 0u32;
                loop {
                    if stop.load(Ordering::Relaxed) {
                        return;
                    }
                    let seq = armed.load(Ordering::Acquire);
                    if seq == 0 || seq == last_seq {
                        std::hint::spin_loop();
                        continue;
                    }
                    // new token: read the plan (unchanged for the token)
                    let plan = (*slot.lock().unwrap()).expect("armed without plan");
                    let mut wave_no: u32 = 0;
                    // per-worker staging (allocated per token; the words
                    // are small). Normal heap memory: cached CPU reads.
                    let mut act_stg: Vec<u32> = Vec::with_capacity(4608);
                    let mut sa_stg: Vec<f32> = Vec::with_capacity(576);
                    for wave in plan.waves.iter() {
                        // wait for the GPU's checksum of the plane, then
                        // verify our view of it matches (line-sample hash)
                        unsafe {
                            let f = flags_addr as *const u32;
                            let mut tries = 0u64;
                            loop {
                                let h = f.add(wave.input_flag as usize).read();
                                if h != 0 {
                                    let mine = sample_fnv(wave.plane, wave.words, wave.scales);
                                    if h == mine {
                                        break;
                                    }
                                    if std::env::var_os("QWEN_LANE_DEBUG").is_some() && tries == 0 {
                                        let pv: Vec<u32> = (0..8).map(|i| wave.plane.add(i).read()).collect();
                                        let sv: Vec<u32> = (0..4).map(|i| wave.scales.add(i).read()).collect();
                                        let pn: Vec<u32> = (0..4).map(|i| wave.plane.add(wave.words as usize / 4 * 4 - 16 + i * 4).read()).collect();
                                        eprintln!(
                                            "w{worker_id} wave{wave_no}: gpu {h:08x} != mine {mine:08x}; plane[0..8]={pv:08x?} tail={pn:08x?} sa[0..4]={sv:08x?} words={}",
                                            wave.words
                                        );
                                    }
                                    tries += 1;
                                }
                                std::hint::spin_loop();
                            }
                        }
                        // compute this worker's chunk of each tensor
                        let dbg = std::env::var_os("QWEN_LANE_DEBUG").is_some();
                        // stage the WC-mapped twin into normal memory once:
                        // rows re-read the plane per block-group, and each
                        // uncached WC load costs ~200 cycles (measured
                        // 500x slowdown without staging)
                        act_stg.resize(wave.words as usize, 0);
                        sa_stg.resize(wave.words as usize / 8, 0.0);
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                wave.plane,
                                act_stg.as_mut_ptr(),
                                wave.words as usize,
                            );
                            std::ptr::copy_nonoverlapping(
                                wave.scales as *const f32,
                                sa_stg.as_mut_ptr(),
                                wave.words as usize / 8,
                            );
                        }
                        let mut mine_chunks: Vec<(CpuTensor, u32, u32)> = Vec::new();
                        for &t in wave.tensors {
                            let mine = chunk(t.split, t.rows, worker_id, n);
                            if let Some((lo, hi)) = mine {
                                let ts = CpuTensor {
                                    act: act_stg.as_ptr(),
                                    scales: sa_stg.as_ptr(),
                                    ..t
                                };
                                let t0 = std::time::Instant::now();
                                unsafe { iq4xs_rows_dbg(ts, lo, hi, dbg, worker_id) };
                                if dbg {
                                    eprintln!(
                                        "w{worker_id} tensor rows [{lo},{hi}) in {:?}",
                                        t0.elapsed()
                                    );
                                }
                                mine_chunks.push((ts, lo, hi));
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        {
                            // push written rows to DRAM: GPU loads (shaders and
                            // the copy engine alike) do not snoop CPU-LLC-dirty
                            // lines; clflushopt is ~20 cycles per 64B line.
                            for &(t, lo, hi) in &mine_chunks {
                                let base = t.out as usize + lo as usize * 4;
                                let end = t.out as usize + hi as usize * 4;
                                let mut p = base & !63usize;
                                while p < end {
                                    unsafe { std::arch::x86_64::_mm_clflush(p as *const u8) };
                                    p += 64;
                                }
                            }
                            // every worker drains its WC buffers (the staging
                            // row writes) before signaling completion — the
                            // tail of a contiguous run would otherwise linger
                            // in the write-combining buffer (only the last
                            // 64B-aligned fragment flushes itself).
                            unsafe { core::arch::asm!("sfence", options(nostack)) };
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let _ = &mine_chunks;
                            std::sync::atomic::fence(Ordering::SeqCst);
                        }
                        // wave completion: the LAST worker writes the done flag
                        if std::env::var_os("QWEN_LANE_DEBUG").is_some() {
                            eprintln!("w{worker_id} wave{wave_no} done chunk");
                        }
                        let c = counter.fetch_add(1, Ordering::AcqRel) + 1;
                        if c == n * (wave_no + 1) {
                            unsafe {
                                let f = flags_addr as *mut u32;
                                (f.add(wave.done_flag as usize)).write_volatile(seq);
                                #[cfg(target_arch = "x86_64")]
                                {
                                    // WC-mapped flag: a lone 4-byte store
                                    // lingers in the write-combining buffer;
                                    // sfence pushes it to the LLC (streaming
                                    // row stores self-flush by line fill).
                                    core::arch::asm!("sfence", options(nostack));
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                {
                                    std::sync::atomic::fence(Ordering::SeqCst);
                                }
                            }
                        }
                        wave_no += 1;
                    }
                    last_seq = seq;
                }
            }));
        }
        Self { n, stop, armed_seq, task_counter, plan_slot, threads }
    }

    /// arm for a token: install the plan, reset the counter, publish seq.
    /// called by the main thread before submitting the token's schedule;
    /// the next arm happens only after this token completes.
    pub fn arm_seq(&self, seq: u32, plan: &'static LanePlan) {
        self.task_counter.store(0, Ordering::Relaxed);
        *self.plan_slot.lock().unwrap() = Some(plan);
        self.armed_seq.store(seq, Ordering::Release);
    }

    pub fn shutdown(mut self) {
        self.stop.store(true, Ordering::Release);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// FNV-1a over one u32 per 64B line of the plane plus all scale words —
/// must match flag.comp op 2. Line granularity is enough: a line
/// becomes visible as a unit.
fn sample_fnv(p: *const u32, words: u32, sa: *const u32) -> u32 {
    let mut h = 2166136261u32;
    for i in 0..words as usize {
        h = h.wrapping_mul(16777619) ^ unsafe { p.add(i).read() };
    }
    for i in 0..(words / 8) as usize {
        h = h.wrapping_mul(16777619) ^ unsafe { sa.add(i).read() };
    }
    h
}

fn chunk(split: u32, rows: u32, worker: u32, n: u32) -> Option<(u32, u32)> {
    let total = rows - split;
    if total == 0 || worker >= n {
        return None;
    }
    let per = total / n;
    let rem = total % n;
    let (lo_off, len) = if worker < rem {
        (worker * (per + 1), per + 1)
    } else {
        (rem * (per + 1) + (worker - rem) * per, per)
    };
    if len == 0 {
        return None;
    }
    Some((split + lo_off, split + lo_off + len))
}

/// rows [lo, hi) of one IQ4_XS tensor: the bit-gated kernel from
/// cpu_gemv (worst rel 1.088e-6 vs the GPU's own M=1 sweep).
///
/// Safety: t's pointers must be valid; rows within [split, rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq4xs_rows_dbg(t: CpuTensor, lo: u32, hi: u32, dbg: bool, _wid: u32) {
    use std::arch::x86_64::*;
    const K_LUT: [i8; 16] = quant::ggml_tables::KVALUES_IQ4NL;
    let mask4 = _mm_set1_epi8(0xF);
    let klut = _mm_loadu_si128(K_LUT.as_ptr() as *const _);
    let bb = 128usize; // sidecar bytes per block (nibbles only)
    let n_blocks = t.blocks_per_row as usize;
    for r in lo..hi {
        let crow = (r as usize) * (n_blocks * bb);
        let prow = (r as usize) * (n_blocks * 8);
        let mut acc_f = 0f32;
        for b in 0..n_blocks {
            let u0 = u32::from_le_bytes(std::ptr::read_unaligned(
                (t.params as *const u8).add(prow + b * 8) as *const [u8; 4],
            ));
            let u1 = u32::from_le_bytes(std::ptr::read_unaligned(
                (t.params as *const u8).add(prow + b * 8 + 4) as *const [u8; 4],
            ));
            let d = half::f16::from_bits((u0 & 0xFFFF) as u16).to_f32();
            let qs = (t.codes as *const u8).add(crow + b * bb);
            let sa = t.scales.add(b * 8);
            for ib in 0..8 {
                let ls = ((u1 >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xF)
                    | (((u0 >> 16) >> (2 * ib)) & 3) << 4;
                let dl = d * (ls as f32 - 32.0);
                let q = _mm_loadu_si128(qs.add(ib * 16) as *const _);
                let wlo = _mm_shuffle_epi8(klut, _mm_and_si128(q, mask4));
                let whi = _mm_shuffle_epi8(klut, _mm_and_si128(_mm_srli_epi16(q, 4), mask4));
                let acts = t.act.add(b * 64 + ib * 8) as *const i8;
                let a0 = _mm_loadu_si128(acts as *const _);
                let a1 = _mm_loadu_si128(acts.add(16) as *const _);
                let dlo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(wlo), _mm256_cvtepi8_epi16(a0));
                let dhi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(whi), _mm256_cvtepi8_epi16(a1));
                let v = _mm256_add_epi32(dlo, dhi);
                let d = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                let dot = _mm_cvtsi128_si32(d)
                    .wrapping_add(_mm_extract_epi32(d, 1))
                    .wrapping_add(_mm_extract_epi32(d, 2))
                    .wrapping_add(_mm_extract_epi32(d, 3));
                acc_f += dl * *sa.add(ib as usize) * dot as f32;
            }
        }
        if std::env::var_os("QWEN_CPU_NOWRITE").is_none() {
            if dbg && (r - lo) < 3 {
                eprintln!(
                    "w? row {r} acc={acc_f:.4}",
                );
            }
            *t.out.add(r as usize) = acc_f;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn iq4xs_rows_dbg(t: CpuTensor, lo: u32, hi: u32, dbg: bool, _wid: u32) { unsafe {
    use std::arch::aarch64::*;
    const K_LUT: [i8; 16] = quant::ggml_tables::KVALUES_IQ4NL;
    let mask4 = vdupq_n_u8(0x0F);
    let klut = vld1q_s8(K_LUT.as_ptr());
    let bb = 128usize;
    let n_blocks = t.blocks_per_row as usize;
    for r in lo..hi {
        let crow = (r as usize) * (n_blocks * bb);
        let prow = (r as usize) * (n_blocks * 8);
        let mut acc_f = 0f32;
        for b in 0..n_blocks {
            let u0 = u32::from_le_bytes(std::ptr::read_unaligned(
                (t.params as *const u8).add(prow + b * 8) as *const [u8; 4],
            ));
            let u1 = u32::from_le_bytes(std::ptr::read_unaligned(
                (t.params as *const u8).add(prow + b * 8 + 4) as *const [u8; 4],
            ));
            let d = half::f16::from_bits((u0 & 0xFFFF) as u16).to_f32();
            let qs = (t.codes as *const u8).add(crow + b * bb);
            let sa = t.scales.add(b * 8);
            for ib in 0..8 {
                let ls = ((u1 >> (8 * (ib / 2) + 4 * (ib % 2))) & 0xF)
                    | (((u0 >> 16) >> (2 * ib)) & 3) << 4;
                let dl = d * (ls as f32 - 32.0);
                let q = vld1q_u8(qs.add(ib * 16));
                let wlo = vqtbl1q_s8(klut, vandq_u8(q, mask4));
                let whi = vqtbl1q_s8(klut, vshrq_n_u8::<4>(q));
                let acts = t.act.add(b * 64 + ib * 8) as *const i8;
                let a0 = vld1q_s8(acts);
                let a1 = vld1q_s8(acts.add(16));
                let sum0 = vdotq_s32(vdupq_n_s32(0), wlo, a0);
                let sum1 = vdotq_s32(sum0, whi, a1);
                let dot = vaddvq_s32(sum1);
                acc_f += dl * *sa.add(ib as usize) * dot as f32;
            }
        }
        if std::env::var_os("QWEN_CPU_NOWRITE").is_none() {
            if dbg && (r - lo) < 3 {
                eprintln!("w? row {r} acc={acc_f:.4}");
            }
            *t.out.add(r as usize) = acc_f;
        }
    }
}}
