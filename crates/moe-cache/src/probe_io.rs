//! Fast (< 30 ms) startup NVMe read-rate micro-probe and per-layer runtime prefill crossover.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct NvmeMetrics {
    pub bw_seq_gbps: f64,
    pub bw_rand_qd1_gbps: f64,
    pub bw_rand_qd8_gbps: f64,
    pub is_slow_fs: bool,
}

impl Default for NvmeMetrics {
    fn default() -> Self {
        Self {
            bw_seq_gbps: 7.0,
            bw_rand_qd1_gbps: 2.2,
            bw_rand_qd8_gbps: 5.5,
            is_slow_fs: false,
        }
    }
}

pub struct NvmeProbe;

impl NvmeProbe {
    /// Measure actual sequential and bundle-sized random read bandwidth on `path` within a strict
    /// `<= 30 ms` wall-clock cap using uncached reads (`F_NOCACHE` on macOS) so OS page cache never skews results.
    pub fn probe_file(path: &Path, bundle_stride: u64) -> NvmeMetrics {
        let Ok(file) = File::open(path) else {
            return NvmeMetrics::default();
        };
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if file_len < (4 << 20) {
            return NvmeMetrics::default();
        }

        let mut is_slow_fs = false;
        #[cfg(target_os = "macos")]
        unsafe {
            use std::os::unix::io::AsRawFd;
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
            let mut sfs: libc::statfs = std::mem::zeroed();
            if libc::fstatfs(file.as_raw_fd(), &mut sfs) == 0 {
                let fstype = std::ffi::CStr::from_ptr(sfs.f_fstypename.as_ptr()).to_string_lossy();
                if fstype.eq_ignore_ascii_case("exfat") || fstype.eq_ignore_ascii_case("msdos") {
                    is_slow_fs = true;
                }
            }
        }
        #[cfg(target_os = "linux")]
        unsafe {
            use std::os::unix::io::AsRawFd;
            let _ = libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
            let mut sfs: libc::statfs = std::mem::zeroed();
            if libc::fstatfs(file.as_raw_fd(), &mut sfs) == 0 {
                let ft = sfs.f_type as u64;
                // exFAT, FAT, NFS, SMB2, FUSE
                if matches!(ft, 0x2011_BAB0 | 0x4d44 | 0x6969 | 0xFE53_4D42 | 0x6573_5546) {
                    is_slow_fs = true;
                }
            }
        }

        let probe_start = Instant::now();
        let seq_chunk = (2usize << 20).min((file_len / 2) as usize).max(16_384);
        let mut buf = vec![0u8; seq_chunk];

        // 1. Sequential read probe (start in the uncached middle of the file rather than offset 0,
        // where `Sidecar::open` just `MADV_WILLNEED`-ed the pinned trunk into Linux page cache).
        let t_seq = Instant::now();
        let mut seq_bytes = 0usize;
        let mut off = ((file_len / 2) & !16_383u64).min(file_len.saturating_sub((seq_chunk * 2) as u64));
        for _ in 0..2 {
            if off + seq_chunk as u64 > file_len || probe_start.elapsed().as_millis() >= 12 {
                break;
            }
            if file.read_exact_at(&mut buf, off).is_ok() {
                seq_bytes += seq_chunk;
                off += seq_chunk as u64;
            } else {
                break;
            }
        }
        let dt_seq = t_seq.elapsed().as_secs_f64().max(1e-6);
        let bw_seq = if seq_bytes > 0 {
            ((seq_bytes as f64) / dt_seq / 1e9).clamp(0.25, 30.0)
        } else {
            7.0
        };

        // 2. Single-bundle QD=1 random probe (up to 6 reads or 25 ms total budget)
        let bsz = (bundle_stride as usize).clamp(16_384, 2 << 20).min(seq_chunk);
        let max_slots = (file_len / (bsz as u64)).max(1);
        let t_qd1 = Instant::now();
        let mut qd1_bytes = 0usize;
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..6 {
            if probe_start.elapsed().as_millis() >= 26 {
                break;
            }
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9).wrapping_add(1);
            let roff = ((h % max_slots) * (bsz as u64)) & !16_383u64;
            if roff + bsz as u64 <= file_len && file.read_exact_at(&mut buf[..bsz], roff).is_ok() {
                qd1_bytes += bsz;
            }
        }
        let dt_qd1 = t_qd1.elapsed().as_secs_f64().max(1e-6);
        let bw_qd1 = if qd1_bytes > 0 {
            ((qd1_bytes as f64) / dt_qd1 / 1e9).clamp(0.10, bw_seq)
        } else {
            (bw_seq * 0.35).max(0.25)
        };
        let bw_qd8 = (bw_qd1 * 2.4).min(bw_seq * 0.92).max(bw_qd1);

        NvmeMetrics {
            bw_seq_gbps: bw_seq,
            bw_rand_qd1_gbps: bw_qd1,
            bw_rand_qd8_gbps: bw_qd8,
            is_slow_fs,
        }
    }
}

impl NvmeMetrics {
    /// Recommended cross-layer lookahead distance (`1` MoE layer on fast >= 5 GB/s NVMe, `2` on slower drives).
    pub fn recommended_lookahead_layers(&self) -> usize {
        if self.bw_rand_qd8_gbps >= 5.0 && !self.is_slow_fs {
            1
        } else {
            2
        }
    }

    /// Exact runtime crossover: returns `true` when sequentially streaming the entire `n_experts * bundle_stride`
    /// layer into a transient `ping`/`pong` buffer is faster than fetching `n_misses` individual bundles!
    pub fn should_stream_full_layer(
        &self,
        n_misses: u32,
        n_experts: u32,
        bundle_stride: u64,
    ) -> bool {
        if n_misses == 0 || n_experts == 0 {
            return false;
        }
        if n_misses >= n_experts {
            return true;
        }
        let eff_rand_bw = if n_misses <= 1 {
            self.bw_rand_qd1_gbps
        } else if n_misses >= 8 {
            self.bw_rand_qd8_gbps
        } else {
            let t = (n_misses - 1) as f64 / 7.0;
            self.bw_rand_qd1_gbps + t * (self.bw_rand_qd8_gbps - self.bw_rand_qd1_gbps)
        };
        let rand_secs = (n_misses as f64 * bundle_stride as f64) / (eff_rand_bw.max(0.05) * 1e9);
        let seq_secs = (n_experts as f64 * bundle_stride as f64) / (self.bw_seq_gbps.max(0.05) * 1e9);
        rand_secs > seq_secs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossover_switches_from_slot_fetches_to_full_layer_stream_at_bandwidth_ratio() {
        let m = NvmeMetrics {
            bw_seq_gbps: 10.0,
            bw_rand_qd1_gbps: 2.0,
            bw_rand_qd8_gbps: 5.0,
            is_slow_fs: false,
        };
        // 256 experts: sequential full layer = 256 / 10.0 = 25.6 units.
        // At 16 misses: 16 / 5.0 = 3.2 < 25.6 -> keep slot fetches!
        assert!(!m.should_stream_full_layer(16, 256, 1_048_576));
        // At 120 misses: 120 / 5.0 = 24.0 < 25.6 -> still slightly faster to fetch misses.
        assert!(!m.should_stream_full_layer(120, 256, 1_048_576));
        // At 140 misses: 140 / 5.0 = 28.0 > 25.6 -> switch to full-layer sequential stream!
        assert!(m.should_stream_full_layer(140, 256, 1_048_576));
    }
}
