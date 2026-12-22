//! Cross-platform MoE NVMe expert slot-pool manager, `W-TinyLFU` + cost-weighted `GDSF`
//! cache policy, LBA read coalescer, NVMe bandwidth micro-probe, and persistent `<model>.moe.prof`
//! routing telemetry (`LMOEPROF` v1).

pub mod pool;
pub mod probe_io;
pub mod profile;

pub use pool::{
    ExpertKey, ExpertSlotPool, PoolClassKey, PoolConfig, PoolStats, ResolvedLayer, SlotMiss,
};
pub use probe_io::{NvmeMetrics, NvmeProbe};
pub use profile::{
    resolve_profile_path, CoactTop4, ExpertStatRecord, MoeProfile, MoeProfileHeader,
    PROFILE_MAGIC, PROFILE_VERSION,
};

use anyhow::Result;

/// Opaque completion handle returned by an asynchronous NVMe -> slot DMA submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IoTicket(pub u64);

/// Contiguous byte read from `file_off` in `<model>.moe.qsc` into `dst_byte_off` of a wired slot buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LbaReadOp {
    pub file_off: u64,
    pub dst_byte_off: u64,
    pub byte_len: usize,
}

/// Platform-specific async NVMe -> GPU/UMA slot DMA driver:
/// - macOS: `F_NOCACHE` `PreadPool` (`n == 1`) + `MTLIOCommandQueue` (`n >= 2` / lookahead)
/// - Linux UMA Vulkan (AMD Strix / Intel Xe): `io_uring` `IORING_OP_READ_FIXED` + `O_DIRECT`
/// - Linux Discrete Vulkan / CUDA: `io_uring` `O_DIRECT` + Tier-2 pinned RAM victim cache / `cuFile` GDS
pub trait AsyncExpertIo: Send + Sync {
    fn submit_ops(&self, ops: &[LbaReadOp], high_priority: bool) -> Result<IoTicket>;
    fn is_ready(&self, ticket: IoTicket) -> bool;
    fn wait(&self, ticket: IoTicket) -> Result<()>;
}

/// Sort read operations by ascending disk LBA (`file_off`) and fuse physically adjacent
/// `[off, off + len)` + `[off + len, off + len + len2)` spans that also target contiguous
/// destination offsets (`dst_byte_off + len == next.dst_byte_off`) into a single DMA transfer.
pub fn coalesce_lba_ops(ops: &mut Vec<LbaReadOp>) {
    ops.retain(|op| op.byte_len > 0);
    if ops.len() <= 1 {
        return;
    }
    ops.sort_unstable_by_key(|op| (op.file_off, op.dst_byte_off));
    let mut write_idx = 0usize;
    for read_idx in 1..ops.len() {
        let cur = ops[read_idx];
        let prev = &mut ops[write_idx];
        if prev.file_off + prev.byte_len as u64 == cur.file_off
            && prev.dst_byte_off + prev.byte_len as u64 == cur.dst_byte_off
        {
            prev.byte_len += cur.byte_len;
        } else {
            write_idx += 1;
            ops[write_idx] = cur;
        }
    }
    ops.truncate(write_idx + 1);
}

/// Pure-Rust Castagnoli CRC32C (`0x82F63B78` reflected polynomial, zero external crate dependencies).
pub(crate) fn crc32c(bytes: &[u8]) -> u32 {
    const fn build_table() -> [u32; 256] {
        let mut tab = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if (c & 1) != 0 {
                    (c >> 1) ^ 0x82F6_3B78
                } else {
                    c >> 1
                };
                k += 1;
            }
            tab[i] = c;
            i += 1;
        }
        tab
    }
    static TABLE: [u32; 256] = build_table();
    let mut crc = !0u32;
    for &b in bytes {
        crc = (crc >> 8) ^ TABLE[((crc as u8) ^ b) as usize];
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_sorted_contiguous_lba_and_dest_spans() {
        let mut ops = vec![
            LbaReadOp { file_off: 16384 * 3, dst_byte_off: 16384 * 2, byte_len: 16384 },
            LbaReadOp { file_off: 16384 * 1, dst_byte_off: 16384 * 0, byte_len: 16384 },
            LbaReadOp { file_off: 16384 * 2, dst_byte_off: 16384 * 1, byte_len: 16384 },
            // Contiguous on disk (4 follows 3), but non-contiguous dst (5 != 3) -> must NOT merge!
            LbaReadOp { file_off: 16384 * 4, dst_byte_off: 16384 * 5, byte_len: 16384 },
        ];
        coalesce_lba_ops(&mut ops);
        assert_eq!(
            ops,
            vec![
                LbaReadOp { file_off: 16384, dst_byte_off: 0, byte_len: 16384 * 3 },
                LbaReadOp { file_off: 16384 * 4, dst_byte_off: 16384 * 5, byte_len: 16384 },
            ]
        );
    }

    #[test]
    fn crc32c_matches_standard_check_value() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }
}
