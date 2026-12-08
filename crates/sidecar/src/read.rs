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
    mmap: memmap2::Mmap,
}

impl Sidecar {
    pub fn open(path: &Path) -> Result<Sidecar> {
        let f = File::open(path)
            .map_err(|e| anyhow::anyhow!("cannot open sidecar {}: {e}", path.display()))?;
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        let header = SidecarHeader::from_bytes(&mmap)?;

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
        Ok(Sidecar { path: path.to_path_buf(), header, mmap })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &SidecarHeader {
        &self.header
    }

    pub fn tensors(&self) -> &[Entry] {
        &self.header.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&Entry> {
        self.header.tensors.iter().find(|e| e.name == name)
    }

    pub fn codes(&self, e: &Entry) -> &[u8] {
        &self.mmap[e.codes_off as usize..(e.codes_off + e.codes_len) as usize]
    }

    pub fn params(&self, e: &Entry) -> &[u8] {
        if e.params_len == 0 {
            return &[];
        }
        &self.mmap[e.params_off as usize..(e.params_off + e.params_len) as usize]
    }

    /// Release OS page-cache pages backing a tensor after GPU upload (keeps RSS flat on 30 GiB UMA).
    pub fn advise_dontneed(&self, e: &Entry) {
        let drop_range = |off: u64, len: u64| {
            if len == 0 { return; }
            let start = (off as usize) & !4095usize;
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
