//! Opening the cache, and deciding whether it is still current.
//!
//! Freshness is size + mtime + inode, never a re-hash: hashing 13.36 GiB would
//! cost 7-15 s of the startup budget. The SHA-256 in the header is forensic
//! only (it lets a human confirm a sidecar matches a source after the fact).

use crate::header::{Entry, SidecarHeader};
use anyhow::{bail, Result};
use gguf::Gguf;
use std::fs::File;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

pub struct Sidecar {
    path: PathBuf,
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

impl Sidecar {
    pub fn open(path: &Path) -> Result<Sidecar> {
        let f = File::open(path)
            .map_err(|e| anyhow::anyhow!("cannot open sidecar {}: {e}", path.display()))?;
        // Use MAP_SHARED read-only (`map_raw_read_only`) so macOS Metal `newBufferWithBytesNoCopy`
        // wires file-backed unified memory pages directly in-place without MAP_PRIVATE COW duplication.
        let mmap = memmap2::MmapOptions::new().map_raw_read_only(&f)?;
        #[cfg(unix)]
        if mmap.len() >= (64 << 20)
            && !matches!(
                std::env::var("LUNATIC_QSC_WILLNEED").ok().as_deref(),
                Some("0" | "false")
            )
        {
            unsafe {
                let _ = libc::madvise(
                    mmap.as_ptr() as *mut libc::c_void,
                    mmap.len(),
                    libc::MADV_WILLNEED,
                );
            }
        }
        let bytes = unsafe { std::slice::from_raw_parts(mmap.as_ptr(), mmap.len()) };
        let header = SidecarHeader::from_bytes(bytes)?;

        // a truncated or half-written file must never read as valid
        let len = mmap.len() as u64;
        if header.data_start > len {
            bail!("sidecar data start past end of file");
        }
        for e in &header.tensors {
            if e.codes_off + e.codes_len > len {
                bail!("sidecar truncated: {} codes run past end of file", e.name);
            }
            if e.params_len > 0 && e.params_off + e.params_len > len {
                bail!("sidecar truncated: {} params run past end of file", e.name);
            }
        }
        Ok(Sidecar {
            path: path.to_path_buf(),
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
            if len == 0 { return; }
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
        let Ok(meta) = std::fs::metadata(&g.path) else {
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
