#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, ErrorKind};

    #[test]
    fn expert_io_retries_entire_range_only_for_unsupported_reads() {
        let mut calls = 0;
        let mut dst = [0; 16];
        let result = direct_read(&mut dst, 32, |buf, off| {
            calls += 1;
            match calls {
                1 => Err(ErrorKind::Interrupted.into()),
                2 => {
                    buf[..4].fill(0xa5);
                    Ok(4)
                }
                _ => {
                    assert_eq!(off, 36);
                    Err(io::Error::from_raw_os_error(libc::EINVAL))
                }
            }
        });
        assert!(!result.unwrap());
        assert_eq!(calls, 3);
        assert!(direct_read(&mut dst, 0, |_, _| Ok(0)).is_err());
        assert!(
            direct_read(&mut dst, 0, |_, _| Err(io::Error::from_raw_os_error(
                libc::EIO
            )))
            .is_err()
        );
    }

    #[test]
    fn expert_io_ranges() {
        let op = LbaIoOp {
            file_off: 0,
            dst_off: 4,
            byte_len: 8,
        };
        assert!(ranges(100, 12, &[op]).is_ok());
        assert!(ranges(100, 12, &[op, op]).is_err());
        assert!(ranges(100, 11, &[op]).is_err());
        assert!(
            ranges(
                100,
                12,
                &[LbaIoOp {
                    file_off: u64::MAX,
                    ..op
                }]
            )
            .is_err()
        );
        assert!(
            ranges(
                100,
                12,
                &[LbaIoOp {
                    dst_off: u64::MAX,
                    ..op
                }]
            )
            .is_err()
        );
    }

    #[test]
    fn expert_io_priority_under_saturation() {
        let mut q = Queue::default();
        for id in 1..=64 {
            q.push(
                Job {
                    id,
                    ..Default::default()
                },
                id == 64,
            );
        }
        q.promote(63);
        assert_eq!(q.pop().unwrap().id, 64);
        assert_eq!(q.pop().unwrap().id, 63);
        assert_eq!(q.pop().unwrap().id, 1);
    }
}

use crate::{Buf, Gpu, GpuIoTicket, LbaIoOp, device::HostImport};
use anyhow::{Context, Result, anyhow, ensure};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::ops::Range;
use std::os::unix::{fs::FileExt, io::AsRawFd};
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread::JoinHandle;

const QUEUE_DEPTH: usize = 64;
const BUNDLE_WORKERS: usize = 4;

// False means retry the ORIGINAL span, even when the failed read made partial progress.
fn direct_read(
    mut buf: &mut [u8],
    mut offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
) -> io::Result<bool> {
    while !buf.is_empty() {
        match read(buf, offset) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.raw_os_error(),
                    Some(libc::EINVAL | libc::EOPNOTSUPP | libc::ENOSYS)
                ) =>
            {
                return Ok(false);
            }
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn ranges(base: usize, size: u64, ops: &[LbaIoOp]) -> Result<Vec<Range<usize>>> {
    let mut spans = Vec::with_capacity(ops.len());
    for op in ops {
        ensure!(
            op.byte_len != 0
                && op
                    .file_off
                    .checked_add(op.byte_len as u64)
                    .is_some_and(|n| n <= i64::MAX as u64),
            "invalid MoE file range"
        );
        let end = op
            .dst_off
            .checked_add(op.byte_len as u64)
            .context("MoE offset overflow")?;
        ensure!(
            end <= size && end <= isize::MAX as u64,
            "MoE read exceeds destination"
        );
        let end = base
            .checked_add(end as usize)
            .context("MoE address overflow")?;
        spans.push(end - op.byte_len..end);
    }
    spans.sort_unstable_by_key(|s| s.start);
    ensure!(
        spans.windows(2).all(|w| w[0].end <= w[1].start),
        "overlapping MoE reads"
    );
    Ok(spans)
}

struct Batch {
    _lease: Arc<HostImport>,
    ranges: Vec<Range<usize>>,
    left: usize,
    result: Result<()>,
}

#[derive(Default)]
struct Job {
    id: u64,
    addr: usize,
    offset: u64,
    len: usize,
    bounce: bool,
}

const BOUNCE_ALIGN: usize = 16384;
const BOUNCE_BYTES: usize = 4 << 20;

#[derive(Default)]
struct DirectBounce {
    raw_addr: usize,
    raw_len: usize,
    aligned_addr: usize,
}

impl DirectBounce {
    fn slice_mut(&mut self, len: usize) -> io::Result<&mut [u8]> {
        debug_assert!(len <= BOUNCE_BYTES);
        if self.raw_addr == 0 {
            let span = BOUNCE_BYTES + BOUNCE_ALIGN;
            let addr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    span,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if addr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            self.raw_addr = addr as usize;
            self.raw_len = span;
            self.aligned_addr = (addr as usize).next_multiple_of(BOUNCE_ALIGN);
            // Pre-fault writable PTEs once so Btrfs `get_user_pages_fast` never falls back to buffered read.
            unsafe {
                std::ptr::write_bytes(self.aligned_addr as *mut u8, 0, BOUNCE_BYTES);
            }
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.aligned_addr as *mut u8, len) })
    }
}

impl Drop for DirectBounce {
    fn drop(&mut self) {
        if self.raw_addr != 0 {
            unsafe {
                libc::munmap(self.raw_addr as *mut _, self.raw_len);
            }
        }
    }
}

#[derive(Default)]
struct Queue {
    urgent: VecDeque<Job>,
    normal: VecDeque<Job>,
    batches: HashMap<u64, Batch>,
    next: u64,
    closed: bool,
}

impl Queue {
    fn push(&mut self, job: Job, priority: bool) {
        if priority {
            self.urgent.push_back(job)
        } else {
            self.normal.push_back(job)
        }
    }
    fn pop(&mut self) -> Option<Job> {
        self.urgent.pop_front().or_else(|| self.normal.pop_front())
    }
    fn promote(&mut self, id: u64) {
        for _ in 0..self.normal.len() {
            let job = self.normal.pop_front().unwrap();
            let priority = job.id == id;
            self.push(job, priority);
        }
    }
}

struct Readers {
    direct: Option<File>,
    buffered: File,
    fallback: AtomicBool,
    queue: Mutex<Queue>,
    wake: Condvar,
}

impl Readers {
    fn read(&self, job: &Job, bounce: &mut DirectBounce) -> Result<()> {
        // Batch owns the leased allocation. Admission excludes overlapping writers until wait.
        let buf = unsafe { std::slice::from_raw_parts_mut(job.addr as *mut u8, job.len) };
        if let Some(ref direct_file) = self.direct {
            if !self.fallback.load(Ordering::Relaxed) {
                let ok = if job.bounce {
                    if (job.offset as usize | job.len).is_multiple_of(4096) {
                        let mut done = 0usize;
                        let mut supported = true;
                        while done < job.len {
                            let chunk = (job.len - done).min(BOUNCE_BYTES);
                            let scratch = bounce.slice_mut(chunk)?;
                            if !direct_read(scratch, job.offset + done as u64, |b, off| direct_file.read_at(b, off))? {
                                supported = false;
                                break;
                            }
                            buf[done..done + chunk].copy_from_slice(scratch);
                            done += chunk;
                        }
                        supported
                    } else {
                        false
                    }
                } else {
                    (job.addr | job.offset as usize | job.len).is_multiple_of(4096)
                        && direct_read(buf, job.offset, |b, off| direct_file.read_at(b, off))?
                };
                if ok {
                    return Ok(());
                }
                if !self.fallback.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "moe-stream: direct read unsupported; retrying buffered on the same inode"
                    );
                }
            }
        }
        self.buffered.read_exact_at(buf, job.offset)?;
        Ok(())
    }

    fn worker(&self) {
        let mut bounce = DirectBounce::default();
        let mut q = self.queue.lock().unwrap();
        loop {
            let Some(job) = q.pop() else {
                if q.closed {
                    return;
                }
                q = self.wake.wait(q).unwrap();
                continue;
            };
            self.wake.notify_all(); // producer capacity is released by workers, not by waiters
            drop(q);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.read(&job, &mut bounce)
            }))
            .unwrap_or_else(|_| Err(anyhow!("expert read worker panicked")));
            q = self.queue.lock().unwrap();
            let batch = q.batches.get_mut(&job.id).unwrap();
            if batch.result.is_ok() {
                batch.result = result;
            }
            batch.left -= 1;
            if batch.left == 0 {
                self.wake.notify_all();
            }
        }
    }
}

pub struct GpuExpertIo {
    file: File,
    readers: Option<Arc<Readers>>,
    workers: Vec<JoinHandle<()>>,
    closed: bool,
}

impl Gpu {
    pub fn open_expert_io(&self, path: &std::path::Path) -> Result<GpuExpertIo> {
        self.open_bundle_io(&File::open(path)?, false)
    }

    pub fn open_bundle_io(&self, file: &File, direct: bool) -> Result<GpuExpertIo> {
        let mut io = GpuExpertIo {
            file: file.try_clone()?,
            readers: None,
            workers: vec![],
            closed: false,
        };
        #[cfg(target_os = "linux")]
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM);
        }
        #[cfg(target_os = "linux")]
        if self.is_integrated() {
            use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
            let direct_file = if direct {
                let path = format!("/proc/self/fd/{}", file.as_raw_fd());
                match File::options()
                    .read(true)
                    .custom_flags(libc::O_DIRECT)
                    .open(path)
                {
                    Ok(f) => {
                        let (a, b) = (file.metadata()?, f.metadata()?);
                        ensure!(
                            (a.dev(), a.ino()) == (b.dev(), b.ino()),
                            "MoE sidecar identity changed"
                        );
                        Some(f)
                    }
                    Err(e) => {
                        eprintln!("moe-stream: direct open unavailable ({e}); async buffered");
                        None
                    }
                }
            } else {
                None
            };
            let r = Arc::new(Readers {
                direct: direct_file,
                buffered: file.try_clone()?,
                fallback: AtomicBool::new(false),
                queue: Mutex::default(),
                wake: Condvar::new(),
            });
            io.readers = Some(r.clone());
            for i in 0..BUNDLE_WORKERS {
                let reader = r.clone();
                io.workers.push(
                    std::thread::Builder::new()
                        .name(format!("moe-bundle-{i}"))
                        .spawn(move || reader.worker())?,
                );
            }
        }
        Ok(io)
    }
}

impl GpuExpertIo {
    pub fn direct(&self) -> bool {
        self.readers.as_ref().is_some_and(|r| r.direct.is_some())
    }

    pub fn async_pool(&self) -> bool {
        self.readers.is_some()
    }

    /// # Safety
    /// Keep the GPU alive and grant exclusive access to every destination range until wait or shutdown.
    pub unsafe fn submit_reads(
        &self,
        dst: &Buf,
        ops: &[LbaIoOp],
        high_priority: bool,
    ) -> Result<GpuIoTicket> {
        ensure!(!self.closed, "MoE I/O is closed");
        if ops.is_empty() {
            return Ok(GpuIoTicket(0));
        }
        ensure!(
            dst.host_visible && !dst.ptr.is_null(),
            "MoE reads require a host-visible destination"
        );
        let spans = ranges(dst.ptr as usize, dst.size, ops)?;
        let Some(r) = self.readers.as_ref().filter(|_| dst.is_imported_expert()) else {
            for op in ops {
                let buf = unsafe {
                    std::slice::from_raw_parts_mut(dst.ptr.add(op.dst_off as usize), op.byte_len)
                };
                self.file.read_exact_at(buf, op.file_off)?;
            }
            return Ok(GpuIoTicket(0));
        };
        let mut q = r.queue.lock().unwrap();
        for live in q.batches.values() {
            ensure!(
                !live
                    .ranges
                    .iter()
                    .any(|a| spans.iter().any(|b| a.start < b.end && b.start < a.end)),
                "MoE destination still leased"
            );
        }
        let lease = dst.import.as_ref().unwrap().clone();
        let bounce = lease.needs_direct_bounce();
        let id = q.next.checked_add(1).context("MoE I/O ticket overflow")?;
        q.next = id;
        q.batches.insert(
            id,
            Batch {
                _lease: lease,
                ranges: spans,
                left: ops.len(),
                result: Ok(()),
            },
        );
        for op in ops {
            while q.urgent.len() + q.normal.len() >= QUEUE_DEPTH {
                q = r.wake.wait(q).unwrap();
            }
            q.push(
                Job {
                    id,
                    addr: dst.ptr as usize + op.dst_off as usize,
                    offset: op.file_off,
                    len: op.byte_len,
                    bounce,
                },
                high_priority,
            );
        }
        let n_ops = ops.len();
        drop(q);
        if n_ops > 1 {
            r.wake.notify_all();
        } else {
            r.wake.notify_one();
        }
        Ok(GpuIoTicket(id))
    }

    pub fn is_ready(&self, ticket: GpuIoTicket) -> bool {
        ticket.0 == 0
            || self.readers.as_ref().is_none_or(|r| {
                r.queue
                    .lock()
                    .unwrap()
                    .batches
                    .get(&ticket.0)
                    .is_none_or(|b| b.left == 0)
            })
    }

    pub fn wait(&self, ticket: GpuIoTicket) -> Result<()> {
        if ticket.0 == 0 {
            return Ok(());
        }
        let r = self.readers.as_ref().context("invalid MoE ticket")?;
        let mut q = r.queue.lock().unwrap();
        q.promote(ticket.0);
        while q.batches.get(&ticket.0).context("retired MoE ticket")?.left != 0 {
            q = r.wake.wait(q).unwrap();
        }
        q.batches.remove(&ticket.0).unwrap().result
    }

    pub fn shutdown(&mut self) -> Result<()> {
        self.closed = true;
        let Some(r) = self.readers.take() else {
            return Ok(());
        };
        r.queue.lock().unwrap().closed = true;
        r.wake.notify_all();
        let mut result = Ok(());
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                result = Err(anyhow!("expert worker exited abnormally"));
            }
        }
        for (_, batch) in r.queue.lock().unwrap().batches.drain() {
            result = result.and(batch.result);
        }
        result
    }
}

impl Drop for GpuExpertIo {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
