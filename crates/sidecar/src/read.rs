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
    /// `None` when the image was laid out in memory and has no file behind it.
    file: Option<File>,
    header: SidecarHeader,
    mmap: std::sync::Arc<memmap2::MmapRaw>,
    /// Set true when the GPU backend imports `mmap` zero-copy in-place (e.g. Metal UMA `newBufferWithBytesNoCopy`),
    /// so `advise_dontneed` does not evict GPU-wired weight pages.
    zero_copy_pinned: std::sync::atomic::AtomicBool,
    /// Working set the model needs besides this image, as [`crate::open_or_build`] was told.
    pub(crate) reserved: u64,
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

    /// The file behind the mapping. Only MoE streaming reads it, and a streaming sidecar always has one.
    pub fn file(&self) -> &File {
        self.file.as_ref().expect("an in-memory weight image has no file")
    }

    /// True when the image is anonymous memory: the OS can swap it but never drop and re-read it.
    pub fn in_memory(&self) -> bool {
        self.file.is_none()
    }

    pub(crate) fn from_memory(gguf_path: PathBuf, header: SidecarHeader, image: memmap2::Mmap) -> Sidecar {
        Sidecar {
            path: gguf_path,
            file: None,
            header,
            mmap: std::sync::Arc::new(image.into()),
            zero_copy_pinned: std::sync::atomic::AtomicBool::new(false),
            reserved: 0,
        }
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
            file: Some(f),
            header,
            mmap: std::sync::Arc::new(mmap),
            zero_copy_pinned: std::sync::atomic::AtomicBool::new(false),
            reserved: 0,
        })
    }

    /// The sidecar file, or the source GGUF when the image is in memory.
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

    /// This image plus the KV and state its model needs: what a drafter opened beside it must leave alone.
    pub fn working_set(&self) -> u64 {
        (self.mmap.len() as u64).saturating_add(self.reserved)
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
    /// An in-memory image has no file to read the pages back from, so it stays put.
    pub fn advise_dontneed(&self, e: &Entry) {
        if self.in_memory() || self.zero_copy_pinned.load(std::sync::atomic::Ordering::Acquire) {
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
        if self.in_memory() || self.zero_copy_pinned.load(std::sync::atomic::Ordering::Acquire) {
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

    /// Borrowed view of one tensor's split weight streams for host-side row dequantization.
    /// Keeps only the shared mapping alive, not a copy of the tensor.
    pub fn row_reader(&self, name: &str) -> Result<RowReader> {
        let e = self
            .tensor(name)
            .ok_or_else(|| anyhow::anyhow!("missing sidecar tensor {name}"))?;
        let c = e.canonical;
        let be = c.block_elems() as usize;
        let bb = c.block_bytes() as usize;
        ensure!(bb <= RowReader::MAX_BLOCK_BYTES, "{name}: block of {bb} bytes exceeds row buffer");
        let row_elems = e.dims.first().copied().unwrap_or(0) as usize;
        let blocks_per_row = row_elems.div_ceil(be) as u64;
        ensure!(
            e.rows > 0 && blocks_per_row > 0 && e.n_blocks == blocks_per_row * e.rows,
            "{name}: shape {:?} does not divide into {} rows of whole blocks",
            e.dims,
            e.rows
        );
        let codes_per_block = crate::header::stream_bytes(c, quant::STREAM_CODES) as usize;
        let params_per_block = crate::header::stream_bytes(c, quant::STREAM_PARAMS) as usize;
        ensure!(e.codes_len == e.n_blocks * codes_per_block as u64, "{name}: codes stream length mismatch");
        ensure!(e.params_len == e.n_blocks * params_per_block as u64, "{name}: params stream length mismatch");
        Ok(RowReader {
            mapping: self.mmap.clone(),
            canonical: c,
            rows: e.rows,
            blocks_per_row: blocks_per_row as usize,
            codes_off: e.codes_off as usize,
            params_off: e.params_off as usize,
            codes_per_block,
            params_per_block,
            block_bytes: bb,
            block_elems: be,
        })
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

/// Dequantizes individual rows straight from a [`Sidecar`]'s split streams, matching the
/// values the GGUF mapping holds without faulting those bytes into the process.
#[derive(Clone)]
pub struct RowReader {
    mapping: std::sync::Arc<memmap2::MmapRaw>,
    canonical: quant::Canonical,
    rows: u64,
    blocks_per_row: usize,
    codes_off: usize,
    params_off: usize,
    codes_per_block: usize,
    params_per_block: usize,
    block_bytes: usize,
    block_elems: usize,
}

impl RowReader {
    const MAX_BLOCK_BYTES: usize = 256;

    /// Write row `row` as F32 into `out` (must hold `blocks_per_row * block_elems` floats).
    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        ensure!(row < self.rows as usize, "row {row} out of range for {} rows", self.rows);
        ensure!(
            out.len() >= self.blocks_per_row * self.block_elems,
            "row output {} floats, need {}",
            out.len(),
            self.blocks_per_row * self.block_elems
        );
        let raw = unsafe { std::slice::from_raw_parts(self.mapping.as_ptr(), self.mapping.len()) };
        let mut block = [0u8; Self::MAX_BLOCK_BYTES];
        let block_bytes = self.block_bytes;
        let block_elems = self.block_elems;
        let first = row * self.blocks_per_row;
        for bi in 0..self.blocks_per_row {
            let b = first + bi;
            let codes_start = self.codes_off + b * self.codes_per_block;
            let params_start = self.params_off + b * self.params_per_block;
            let codes = &raw[codes_start..codes_start + self.codes_per_block];
            let params = &raw[params_start..params_start + self.params_per_block];
            let (mut ci, mut pi) = (0usize, 0usize);
            for &(stream, start, len) in quant::segments(self.canonical) {
                let (src, at) = if stream == quant::STREAM_CODES {
                    (codes, &mut ci)
                } else {
                    (params, &mut pi)
                };
                let (start, len) = (start as usize, len as usize);
                block[start..start + len].copy_from_slice(&src[*at..*at + len]);
                *at += len;
            }
            quant::dequant_block(
                self.canonical,
                &block[..block_bytes],
                &mut out[bi * block_elems..(bi + 1) * block_elems],
            );
        }
        Ok(())
    }
}
