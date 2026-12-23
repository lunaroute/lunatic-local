//! Opening the cache, and deciding whether it is still current.
//!
//! Freshness is size + mtime + inode, never a re-hash: hashing 13.36 GiB would
//! cost 7-15 s of the startup budget. The SHA-256 in the header is forensic
//! only (it lets a human confirm a sidecar matches a source after the fact).

use crate::header::{Entry, ExpertBundleGroup, SidecarHeader};
use anyhow::{bail, ensure, Result};
use gguf::Gguf;
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

pub struct Sidecar {
    path: PathBuf,
    file: File,
    header: SidecarHeader,
    mmap: std::sync::Arc<memmap2::MmapRaw>,
    /// Set true when the GPU backend imports `mmap` zero-copy in-place (e.g. Metal UMA `newBufferWithBytesNoCopy`),
    /// so `advise_dontneed` does not evict GPU-wired weight pages.
    zero_copy_pinned: std::sync::atomic::AtomicBool,
}

fn os_page_mask() -> usize {
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let align = if ps > 0 && (ps as usize).is_power_of_two() {
        ps as usize
    } else if cfg!(target_os = "macos") {
        16384
    } else {
        4096
    };
    !(align - 1)
}

/// Companion streaming sidecar path (`Foo.gguf` -> `Foo.moe.qsc`).
pub fn moe_sidecar_path(model_path: &Path) -> PathBuf {
    let mut os = model_path.with_extension("").into_os_string();
    os.push(".moe.qsc");
    PathBuf::from(os)
}

impl Sidecar {
    pub fn inspect(path: &Path) -> Result<Sidecar> {
        Self::open_inner(path, false)
    }

    pub fn file(&self) -> &File {
        &self.file
    }

    pub fn open(path: &Path) -> Result<Sidecar> {
        Self::open_inner(path, true)
    }

    fn open_inner(path: &Path, prefetch: bool) -> Result<Sidecar> {
        let f = File::open(path)
            .map_err(|e| anyhow::anyhow!("cannot open sidecar {}: {e}", path.display()))?;
        // Use MAP_SHARED read-only (`map_raw_read_only`) so macOS Metal `newBufferWithBytesNoCopy`
        // wires file-backed unified memory pages directly in-place without MAP_PRIVATE COW duplication.
        let mmap = memmap2::MmapOptions::new().map_raw_read_only(&f)?;
        let bytes = unsafe { std::slice::from_raw_parts(mmap.as_ptr(), mmap.len()) };
        let header = SidecarHeader::from_bytes(bytes)?;

        // a truncated or half-written file must never read as valid
        let len = mmap.len() as u64;
        if header.data_start > len {
            bail!("sidecar data start past end of file");
        }
        for e in &header.tensors {
            if e.codes_off.saturating_add(e.codes_len) > len {
                bail!("sidecar truncated: {} codes run past end of file", e.name);
            }
            if e.params_len > 0 && e.params_off.saturating_add(e.params_len) > len {
                bail!("sidecar truncated: {} params run past end of file", e.name);
            }
        }
        for b in &header.bundles {
            use crate::header::{stream_bytes, BundleProjKind, BUNDLE_ALIGN, STREAM_CODES, STREAM_PARAMS};
            ensure!((1..=65535).contains(&b.n_experts) && b.bundle_stride != 0
                && b.bundle_stride % BUNDLE_ALIGN == 0 && b.bundle_stride <= u32::MAX as u64,
                "blk.{} invalid expert count or stride", b.layer_idx);
            let elems = b.hidden as u64 * b.inter as u64;
            ensure!(elems > 0 && elems <= u32::MAX as u64, "invalid expert geometry");
            for (i, canon) in [b.w13_canon, b.up_canon, b.dn_canon].into_iter().enumerate() {
                let count = match (i, b.kind) {
                    (0, BundleProjKind::FusedGateUpDown) => elems * 2,
                    (1, BundleProjKind::FusedGateUpDown | BundleProjKind::TwoProjUpDown) => 0,
                    _ => elems,
                };
                ensure!(count % canon.block_elems() == 0, "partial expert block");
                let blocks = count / canon.block_elems();
                let params = blocks * stream_bytes(canon, STREAM_PARAMS);
                let external = if b.direct_gguf {
                    ensure!(!b.params_pinned, "compact bundles cannot pin scales");
                    blocks * canon.block_bytes()
                } else if b.params_pinned { params * b.n_experts as u64 } else { 0 };
                ensure!(b.sub_lens[i] as u64 == blocks * stream_bytes(canon, STREAM_CODES)
                    && b.sub_lens[i + 3] as u64 == if b.params_pinned { 0 } else { params }
                    && b.pinned_params_lens[i] == external, "blk.{} invalid projection {i}", b.layer_idx);
            }
            if !b.direct_gguf {
                let group_end = b
                    .file_off
                    .checked_add((b.n_experts as u64).saturating_mul(b.bundle_stride))
                    .unwrap_or(u64::MAX);
                if group_end > len {
                    bail!("sidecar truncated: blk.{} expert bundles run past end of file", b.layer_idx);
                }
            }
            ensure!(
                b.disk_order.len() == b.n_experts as usize,
                "blk.{} disk_order len {} != n_experts {}",
                b.layer_idx,
                b.disk_order.len(),
                b.n_experts
            );
            let mut seen = vec![false; b.disk_order.len()];
            for &slot in &b.disk_order {
                ensure!(
                    (slot as u32) < b.n_experts && !std::mem::replace(&mut seen[slot as usize], true),
                    "blk.{} invalid or repeated disk_order slot {} of {}",
                    b.layer_idx,
                    slot,
                    b.n_experts
                );
            }
            for s in 0..6 {
                let sub_end = (b.sub_offs[s] as u64) + (b.sub_lens[s] as u64);
                ensure!(
                    sub_end <= b.bundle_stride,
                    "blk.{} bundle sub[{s}] exceeds stride {}",
                    b.layer_idx,
                    b.bundle_stride
                );
            }
            if !b.direct_gguf {
                for k in 0..3 {
                    if b.pinned_params_lens[k] > 0
                        && b.pinned_params_offs[k].saturating_add(b.pinned_params_lens[k]) > len
                    {
                        bail!("sidecar truncated: blk.{} pinned params[{k}] past end of file", b.layer_idx);
                    }
                }
            }
        }

        // Only `MADV_WILLNEED` the pinned trunk region! For `.moe.qsc` v2 streaming files,
        // never page-fault the multi-tens-of-GB expert bundle region into OS page cache.
        #[cfg(unix)]
        if prefetch && !matches!(
            std::env::var("LUNATIC_QSC_WILLNEED").ok().as_deref(),
            Some("0" | "false")
        ) {
            let willneed_end = header
                .bundles
                .iter()
                .filter(|b| !b.direct_gguf)
                .map(|b| b.file_off as usize)
                .min()
                .unwrap_or_else(|| mmap.len())
                .min(mmap.len());
            if willneed_end >= (64 << 20) {
                unsafe {
                    let _ = libc::madvise(
                        mmap.as_ptr() as *mut libc::c_void,
                        willneed_end,
                        libc::MADV_WILLNEED,
                    );
                }
            }
            if willneed_end < mmap.len() {
                unsafe {
                    let _ = libc::madvise(
                        mmap.as_ptr().add(willneed_end) as *mut libc::c_void,
                        mmap.len() - willneed_end,
                        libc::MADV_RANDOM,
                    );
                }
            }
        }

        Ok(Sidecar {
            path: path.to_path_buf(),
            file: f,
            header,
            mmap: std::sync::Arc::new(mmap),
            zero_copy_pinned: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &SidecarHeader {
        &self.header
    }

    /// Retain the exact mapping backing raw weight pointers held by a decode graph.
    pub fn retain_mapping(&self) -> std::sync::Arc<memmap2::MmapRaw> {
        self.mmap.clone()
    }

    pub fn raw_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.mmap.as_ptr(), self.mmap.len()) }
    }

    pub fn mark_zero_copy_pinned(&self) {
        self.zero_copy_pinned.store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn tensors(&self) -> &[Entry] {
        &self.header.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&Entry> {
        self.header.tensors.iter().find(|e| e.name == name)
    }

    pub fn bundles(&self) -> &[ExpertBundleGroup] {
        &self.header.bundles
    }

    pub fn bundle_for_layer(&self, layer_idx: u32) -> Option<&ExpertBundleGroup> {
        self.header.bundles.iter().find(|b| b.layer_idx == layer_idx)
    }

    /// Exact 16 KiB-aligned byte offset of `logical_eid` inside this `.moe.qsc` file.
    pub fn expert_bundle_file_offset(&self, b: &ExpertBundleGroup, logical_eid: usize) -> u64 {
        let disk_slot = b.disk_order[logical_eid] as u64;
        b.file_off + disk_slot * b.bundle_stride
    }

    /// Slice of `bundle_stride` bytes for `logical_eid` (useful in tests & full-RAM zero-copy verification).
    pub fn expert_bundle_bytes(&self, b: &ExpertBundleGroup, logical_eid: usize) -> &[u8] {
        let off = self.expert_bundle_file_offset(b, logical_eid) as usize;
        &self.raw_bytes()[off..off + b.bundle_stride as usize]
    }

    /// Full `[n_experts * rows]` pinned scale parameter stream for `proj_idx` (`0 = w13/gate`, `1 = up`, `2 = down`).
    pub fn pinned_bundle_params(&self, b: &ExpertBundleGroup, proj_idx: usize) -> &[u8] {
        let len = b.pinned_params_lens[proj_idx] as usize;
        if len == 0 {
            return &[];
        }
        let off = b.pinned_params_offs[proj_idx] as usize;
        &self.raw_bytes()[off..off + len]
    }

    pub fn codes(&self, e: &Entry) -> &[u8] {
        &self.raw_bytes()[e.codes_off as usize..(e.codes_off + e.codes_len) as usize]
    }

    pub fn params(&self, e: &Entry) -> &[u8] {
        if e.params_len == 0 {
            return &[];
        }
        &self.raw_bytes()[e.params_off as usize..(e.params_off + e.params_len) as usize]
    }

    /// Release OS page-cache pages backing a tensor after GPU upload (keeps RSS flat on 30 GiB UMA).
    pub fn advise_dontneed(&self, e: &Entry) {
        if self.zero_copy_pinned.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let mask = os_page_mask();
        let drop_range = |off: u64, len: u64| {
            if len == 0 {
                return;
            }
            let start = (off as usize) & mask;
            let end = ((off + len) as usize).min(self.mmap.len());
            if end > start {
                unsafe {
                    libc::madvise(
                        self.mmap.as_ptr().add(start) as *mut libc::c_void,
                        end - start,
                        libc::MADV_DONTNEED,
                    );
                }
            }
        };
        drop_range(e.codes_off, e.codes_len);
        drop_range(e.params_off, e.params_len);
    }

    pub fn advise_dontneed_all(&self) {
        if self.zero_copy_pinned.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        unsafe {
            libc::madvise(
                self.mmap.as_ptr() as *mut libc::c_void,
                self.mmap.len(),
                libc::MADV_DONTNEED,
            );
        }
    }

    /// True when the cache no longer matches its source.
    pub fn needs_rebuild(&self, g: &Gguf) -> bool {
        let Ok(meta) = g.shard_files()[0].metadata() else {
            return true;
        };
        let mtime_ns = (meta.mtime() as u128) * 1_000_000_000
            + (meta.mtime_nsec() as u128).clamp(0, 999_999_999);
        meta.size() != self.header.src_size
            || mtime_ns != self.header.src_mtime_ns
            || meta.ino() != self.header.src_inode
            || g.meta.hparams_fingerprint() != self.header.hparams_fp
    }
}
