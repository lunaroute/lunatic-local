//! The same v1 image `build` writes, laid out in anonymous memory instead of a file.
//!
//! The destination is dirty memory the OS cannot drop, so the source must not pile up beside it:
//! workers read the GGUF through small private buffers and, on macOS, past the page cache.

use crate::header::{segments, stream_bytes, STREAM_CODES, STREAM_PARAMS};
use crate::read::Sidecar;
use crate::write::{f8e4m3_entry_streams, two_stream_layout, TwoStreamLayout};
use anyhow::{anyhow, ensure, Context, Result};
use gguf::Gguf;
use memmap2::MmapMut;
use quant::Canonical;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Source bytes per read: long enough for full SSD throughput, small enough to share out evenly.
pub(crate) const CHUNK: u64 = 4 << 20;
/// Uncached reads bypass the page cache only when offset, length and buffer are page-aligned.
pub(crate) const PAGE: u64 = 16_384;
const MAX_WORKERS: usize = 16;

/// Reads past the page cache on macOS while alive. The flag belongs to the open file, so restore it.
pub(crate) struct Uncached<'a>(&'a [File]);

impl<'a> Uncached<'a> {
    pub(crate) fn new(files: &'a [File]) -> Self {
        Self::set(files, true);
        Self(files)
    }

    #[cfg(target_os = "macos")]
    fn set(files: &[File], on: bool) {
        use std::os::fd::AsRawFd;
        for f in files {
            unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, on as libc::c_int) };
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn set(_: &[File], _: bool) {}
}

impl Drop for Uncached<'_> {
    fn drop(&mut self) {
        Self::set(self.0, false);
    }
}

/// The image being filled. Jobs cover disjoint ranges, so workers may write concurrently.
struct Image {
    ptr: *mut u8,
    len: usize,
}
unsafe impl Sync for Image {}

impl Image {
    /// # Safety
    /// No two live slices may overlap.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self, off: u64, len: u64) -> &mut [u8] {
        let (off, len) = (off as usize, len as usize);
        assert!(off.checked_add(len).is_some_and(|end| end <= self.len));
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), len) }
    }
}

pub(crate) enum Job {
    /// Split `src_len` bytes at `src_off` of a shard into its two destinations.
    Split { entry: usize, shard: usize, src_off: u64, src_len: u64, codes_at: u64, params_at: u64 },
    /// Convert a whole `F8_E4M3` tensor.
    Convert { entry: usize, scale: f32 },
}

pub(crate) fn split_blocks(src: &[u8], canonical: Canonical, codes: &mut [u8], params: &mut [u8]) {
    if params.is_empty() {
        codes.copy_from_slice(src);
        return;
    }
    let bb = canonical.block_bytes() as usize;
    let (cb, pb) = (stream_bytes(canonical, STREAM_CODES) as usize, stream_bytes(canonical, STREAM_PARAMS) as usize);
    let blocks = src.chunks_exact(bb).zip(codes.chunks_exact_mut(cb)).zip(params.chunks_exact_mut(pb));
    for ((blk, c), p) in blocks {
        let (mut ci, mut pi) = (0, 0);
        for &(stream, start, len) in segments(canonical) {
            let (start, len) = (start as usize, len as usize);
            let (dst, at) = if stream == STREAM_CODES { (&mut *c, &mut ci) } else { (&mut *p, &mut pi) };
            dst[*at..*at + len].copy_from_slice(&blk[start..start + len]);
            *at += len;
        }
    }
}

/// Read at least `[off, off + len)` with aligned requests and return exactly that range.
pub(crate) fn read_range<'b>(f: &File, buf: &'b mut [u8], off: u64, len: u64) -> Result<&'b [u8]> {
    let start = off - off % PAGE;
    let skip = (off - start) as usize;
    let need = skip + len as usize;
    let want = need.next_multiple_of(PAGE as usize);
    let mut got = 0;
    while got < need {
        match f.read_at(&mut buf[got..want], start + got as u64) {
            Ok(0) => return Err(anyhow!("GGUF ends early at byte {}", start + got as u64)),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(&buf[skip..need])
}

pub(crate) fn plan_jobs(g: &Gguf, layout: &TwoStreamLayout) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for (entry, e) in layout.header.tensors.iter().enumerate() {
        if let Some(&scale) = layout.f8_scales.get(&e.name) {
            jobs.push(Job::Convert { entry, scale });
            continue;
        }
        let (shard, src_off, src_len) = g.tensor_file_location(&e.name)?;
        let bb = e.canonical.block_bytes();
        // A longer source means a partly used last block, which the layout has no room for.
        ensure!(src_len == e.n_blocks * bb, "{}: {src_len} bytes are not {} whole blocks", e.name, e.n_blocks);
        let (cb, pb) = (stream_bytes(e.canonical, STREAM_CODES), stream_bytes(e.canonical, STREAM_PARAMS));
        let step = CHUNK / bb;
        for first in (0..e.n_blocks).step_by(step as usize) {
            jobs.push(Job::Split {
                entry,
                shard,
                src_off: src_off + first * bb,
                src_len: step.min(e.n_blocks - first) * bb,
                codes_at: e.codes_off + first * cb,
                params_at: e.params_off + first * pb,
            });
        }
    }
    // Model order is not always file order; keep the reads close to sequential.
    jobs.sort_by_key(|j| match *j {
        Job::Split { shard, src_off, .. } => (shard, src_off),
        Job::Convert { .. } => (usize::MAX, 0),
    });
    Ok(jobs)
}

/// Lay `g` out in anonymous memory, byte for byte as [`crate::build`] writes it, touching no disk.
///
/// The one difference is `src_sha256`, left zero: it is informational, and hashing the source is
/// serial, so it would take longer than everything else here.
pub fn build_in_memory(g: &Gguf, align: u64) -> Result<Sidecar> {
    let layout = two_stream_layout(g, align)?;
    let len = usize::try_from(layout.total)?;
    let mut map = MmapMut::map_anon(len).with_context(|| format!("cannot reserve {len} bytes for the weights"))?;
    let header = layout.header.to_bytes();
    map[..header.len()].copy_from_slice(&header);

    let jobs = plan_jobs(g, &layout)?;
    let image = Image { ptr: map.as_mut_ptr(), len };
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let error = Mutex::new(None);
    let run = |job: &Job, buf: &mut [u8]| -> Result<()> {
        // SAFETY: the layout gives each tensor its own codes and params ranges, and the jobs of one
        // tensor cover disjoint block ranges.
        match *job {
            Job::Split { entry, shard, src_off, src_len, codes_at, params_at } => {
                let e = &layout.header.tensors[entry];
                let src = read_range(&g.shard_files()[shard], buf, src_off, src_len)
                    .with_context(|| format!("reading {}", e.name))?;
                let codes_len = src_len / e.canonical.block_bytes() * stream_bytes(e.canonical, STREAM_CODES);
                let codes = unsafe { image.slice(codes_at, codes_len) };
                let params = unsafe { image.slice(params_at, src_len - codes_len) };
                split_blocks(src, e.canonical, codes, params);
            }
            Job::Convert { entry, scale } => {
                let e = &layout.header.tensors[entry];
                let (codes, params) = f8e4m3_entry_streams(g, e, scale)?;
                unsafe {
                    image.slice(e.codes_off, e.codes_len).copy_from_slice(&codes);
                    image.slice(e.params_off, e.params_len).copy_from_slice(&params);
                }
            }
        }
        Ok(())
    };

    let uncached = Uncached::new(g.shard_files());
    let workers = std::thread::available_parallelism().map_or(8, |n| n.get()).min(MAX_WORKERS).min(jobs.len());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let result = MmapMut::map_anon((CHUNK + 2 * PAGE) as usize).map_err(anyhow::Error::from).and_then(|mut buf| {
                    while !failed.load(Ordering::Relaxed) {
                        let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                        run(job, &mut buf)?;
                    }
                    Ok(())
                });
                if let Err(e) = result {
                    failed.store(true, Ordering::Relaxed);
                    error.lock().unwrap().get_or_insert(e);
                }
            });
        }
    });
    drop(uncached);
    if let Some(e) = error.into_inner().unwrap() {
        return Err(e);
    }
    Ok(Sidecar::from_memory(g.path.clone(), layout.header, map.make_read_only()?))
}
