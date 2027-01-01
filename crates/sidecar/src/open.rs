//! Choosing where a resident model's weight image lives: a `.qsc` file, or memory only.

use crate::memory::build_in_memory;
use crate::read::Sidecar;
use crate::write::{build, image_bytes};
use anyhow::{bail, ensure, Result};
use gguf::Gguf;
use std::path::Path;

/// `--sidecar` / `LUNATIC_SIDECAR`. Only macOS honours it; elsewhere the image is always a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidecarMode {
    /// Prefer a fresh `.qsc` or build one when the volume has room; fall back to an
    /// in-memory layout if the model fits but the directory is tight or read-only.
    Auto,
    /// Lay the weights out in memory, ignoring any `.qsc`.
    Memory,
    /// Reuse `.qsc`, building it when missing or stale.
    File,
}

impl SidecarMode {
    pub const ENV: &'static str = "LUNATIC_SIDECAR";

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim() {
            "auto" => Self::Auto,
            "memory" => Self::Memory,
            "file" => Self::File,
            other => bail!("expected --sidecar auto|memory|file, got '{other}'"),
        })
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var(Self::ENV) {
            Ok(s) if !s.trim().is_empty() => Self::parse(&s),
            _ => Ok(Self::Auto),
        }
    }
}

/// Memory the image has to share with everything else.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    /// What the GPU may keep wired at once.
    pub working_set: u64,
    pub total_ram: u64,
    /// Working set this process needs besides the image: KV, state, other models.
    pub reserved: u64,
    /// Weights of a drafter still to be opened for this model.
    pub drafter: u64,
}

/// Installed RAM that must remain beyond this model's estimated needs before `Auto` picks memory: room
/// for the OS, other apps and this process's host-side tables. RAM already in use is not looked at,
/// so the choice is the same on every run.
///
/// macOS unwires both kinds of image once the GPU has been idle for some seconds. Under pressure it
/// then drops pages of a `.qsc` and reads them back later, but has to compress or swap an image that
/// has no file, so a tight machine is better served by the file.
pub const FREE_RAM: u64 = 8 << 30;

impl Room {
    fn margin(&self) -> u64 {
        (256u64 << 20).min(self.working_set / 16)
    }

    /// The rule resident MoE models already follow, plus room for memory that cannot be reclaimed.
    fn fits_in_memory(&self, image: u64) -> bool {
        let need = image.saturating_add(self.reserved).saturating_add(self.drafter);
        need.saturating_add(self.margin()) <= self.working_set && need.saturating_add(FREE_RAM) <= self.total_ram
    }
}

/// Free bytes on the filesystem holding `path`'s directory, if it can be queried.
fn free_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let c = CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return None;
    }
    let frsize = if st.f_frsize > 0 { st.f_frsize } else { st.f_bsize } as u64;
    Some((st.f_bavail as u64).saturating_mul(frsize))
}

fn build_memory(g: &Gguf, align: u64, started: std::time::Instant) -> Result<Sidecar> {
    let sc = build_in_memory(g, align)?;
    eprintln!(
        "lunatic-local: laid out {:.2} GiB of weights in memory in {:.1}s, no .qsc written ({})",
        sc.raw_bytes().len() as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64(),
        g.path.display()
    );
    Ok(sc)
}

fn build_file(g: &Gguf, align: u64, path: &Path, started: std::time::Instant) -> Result<Sidecar> {
    eprintln!("building sidecar {} (one pass over the weights)...", path.display());
    let h = build(g, path, align)?;
    eprintln!(
        "built: {} tensors, align {} in {:.1}s",
        h.tensors.len(),
        h.align,
        started.elapsed().as_secs_f64()
    );
    Sidecar::open(path)
}

/// Open the weight image of a model that stays resident, building it where [`SidecarMode`] says.
/// Never deletes a `.qsc`, and overwrites a stale one only when the image goes to a file.
pub fn open_or_build(g: &Gguf, align: u64, room: Room) -> Result<Sidecar> {
    let mut sc = place(g, align, room)?;
    sc.reserved = room.reserved;
    Ok(sc)
}

fn place(g: &Gguf, align: u64, room: Room) -> Result<Sidecar> {
    let mode = if cfg!(target_os = "macos") { SidecarMode::from_env()? } else { SidecarMode::File };
    let path = g.path.with_extension("qsc");
    // Metal imports whole 16 KiB pages; elsewhere any 4 KiB-aligned file is usable as it is.
    let usable = if cfg!(target_os = "macos") { align } else { align.min(4096) };
    if mode != SidecarMode::Memory
        && Sidecar::inspect(&path).is_ok_and(|s| !s.needs_rebuild(g) && s.header().align >= usable)
    {
        return Sidecar::open(&path);
    }
    let started = std::time::Instant::now();
    let image = image_bytes(g, align)?;
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    match mode {
        SidecarMode::Memory => {
            ensure!(
                image <= room.working_set,
                "--sidecar memory: {:.2} GiB of weights exceed the {:.2} GiB GPU working set; use --sidecar file",
                gib(image),
                gib(room.working_set)
            );
            build_memory(g, align, started)
        }
        SidecarMode::File => build_file(g, align, &path, started),
        SidecarMode::Auto => {
            let fits = room.fits_in_memory(image);
            // A file-backed `.qsc` is clean, reclaimable memory and is reused by later
            // launches. Prefer it when the directory has room; fall back to the anonymous
            // layout only when the volume is tight/read-only or the build fails.
            let disk_ok = free_bytes(&path)
                .is_some_and(|free| free >= image.saturating_add(image.max(1 << 30)));
            if fits && !disk_ok {
                return build_memory(g, align, started);
            }
            match build_file(g, align, &path, started) {
                Ok(sc) => Ok(sc),
                Err(e) if fits => {
                    eprintln!(
                        "lunatic-local: sidecar file unavailable ({e:#}); using in-memory weights instead"
                    );
                    build_memory(g, align, started)
                }
                Err(e) => Err(e),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn mode_names() {
        assert_eq!(SidecarMode::parse("auto").unwrap(), SidecarMode::Auto);
        assert_eq!(SidecarMode::parse(" memory ").unwrap(), SidecarMode::Memory);
        assert_eq!(SidecarMode::parse("file").unwrap(), SidecarMode::File);
        assert!(SidecarMode::parse("disk").is_err());
    }

    #[test]
    fn auto_needs_the_working_set_and_spare_ram() {
        let fits = |ram: u64, ws: u64, image: u64| {
            Room { working_set: ws * GIB, total_ram: ram * GIB, reserved: GIB / 2, drafter: 0 }.fits_in_memory(image * GIB)
        };
        assert!(fits(48, 36, 22));
        assert!(fits(36, 27, 22));
        assert!(!fits(48, 36, 36), "KV must fit the working set too");
        assert!(fits(16, 11, 5));
        assert!(!fits(16, 11, 9), "within the working set, but only 6.5 GiB of 16 would remain");
        assert!(!fits(8, 5, 2), "8 GiB Macs keep the reclaimable file");
        let room = Room { working_set: 27 * GIB, total_ram: 36 * GIB, reserved: 2 * GIB, drafter: 0 };
        assert!(room.fits_in_memory(24 * GIB));
        assert!(!Room { drafter: GIB, ..room }.fits_in_memory(24 * GIB), "its drafter must fit too");
    }
}
