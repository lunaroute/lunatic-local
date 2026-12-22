//! Pure-host CUDA target architecture & Linux shared-memory helpers.

use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sm {
    Sm80,
    Sm86,
    Sm89,
    Sm100a,
    Sm103a,
    Sm120a,
    Sm121a,
    Other(u32),
}

impl Sm {
    pub fn from_cc(cc: (i32, i32)) -> Self {
        match cc {
            (8, 0) => Self::Sm80,
            (8, 6) => Self::Sm86,
            (8, 9) => Self::Sm89,
            (10, 0) => Self::Sm100a,
            (10, 3) => Self::Sm103a,
            (12, 0) => Self::Sm120a,
            (12, 1) => Self::Sm121a,
            (a, b) => Self::Other((a.max(0) * 10 + b.max(0)) as u32),
        }
    }

    pub fn cc_num(&self) -> u32 {
        match self {
            Self::Sm80 => 80,
            Self::Sm86 => 86,
            Self::Sm89 => 89,
            Self::Sm100a => 100,
            Self::Sm103a => 103,
            Self::Sm120a => 120,
            Self::Sm121a => 121,
            Self::Other(n) => *n,
        }
    }

    pub fn arch_name(&self) -> String {
        match self {
            Self::Sm80 => "sm_80".into(),
            Self::Sm86 => "sm_86".into(),
            Self::Sm89 => "sm_89".into(),
            Self::Sm100a => "sm_100a".into(),
            Self::Sm103a => "sm_103a".into(),
            Self::Sm120a => "sm_120a".into(),
            Self::Sm121a => "sm_121a".into(),
            Self::Other(n) => format!("sm_{n}"),
        }
    }

    pub fn has_cp_async(&self) -> bool {
        self.cc_num() >= 80
    }

    pub fn has_imma_s8(&self) -> bool {
        self.cc_num() >= 80
    }

    pub fn has_fp8_hw(&self) -> bool {
        self.cc_num() >= 89
    }

    pub fn has_pdl(&self) -> bool {
        self.cc_num() >= 90
    }

    pub fn has_clusters(&self) -> bool {
        self.cc_num() >= 90
    }

    pub fn has_nvfp4_hw(&self) -> bool {
        self.cc_num() >= 100
    }
}

/// Linux counts reclaimable file cache in `MemAvailable`.
pub fn available_host_memory() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = info.lines().find_map(|line| line.strip_prefix("MemAvailable:"))?;
    kb.split_whitespace().next()?.parse::<usize>().ok()?.checked_mul(1024)
}

/// Returns true only when `cgroup_text` points into a cgroup v2 hierarchy rooted at `root`
/// where every `memory.max` along the path is `"max"` (or absent at the root).
pub fn parse_unbounded_cgroup_v2(cgroup_text: &str, root: &Path) -> bool {
    let Some(relative) = cgroup_text.lines().find_map(|line| line.strip_prefix("0::/")) else {
        return false;
    };
    if !root.join("cgroup.controllers").is_file() {
        return false;
    }
    let is_unbounded = |p: &Path| -> bool {
        let Ok(s) = std::fs::read_to_string(p) else { return false };
        s.trim() == "max"
    };
    let root_max = root.join("memory.max");
    if root_max.is_file() && !is_unbounded(&root_max) {
        return false;
    }
    let mut dir = root.to_path_buf();
    for component in Path::new(relative).components() {
        let std::path::Component::Normal(name) = component else { return false };
        dir.push(name);
        if !is_unbounded(&dir.join("memory.max")) {
            return false;
        }
    }
    true
}

fn parse_cgroup_dir_available(dir: &Path, root_optional: bool) -> Option<usize> {
    let max_path = dir.join("memory.max");
    if root_optional && !max_path.is_file() {
        return Some(usize::MAX);
    }
    let raw_max = std::fs::read_to_string(&max_path).ok()?;
    let trimmed = raw_max.trim();
    if trimmed == "max" {
        return Some(usize::MAX);
    }
    let limit = trimmed.parse::<usize>().ok()?;
    let current = std::fs::read_to_string(dir.join("memory.current"))
        .ok()?
        .trim()
        .parse::<usize>()
        .ok()?;
    let reclaimable = std::fs::read_to_string(dir.join("memory.stat"))
        .ok()
        .map(|stat| {
            let mut sum = 0usize;
            for line in stat.lines() {
                let mut parts = line.split_whitespace();
                if matches!(parts.next(), Some("inactive_file" | "slab_reclaimable")) {
                    if let Some(v) = parts.next().and_then(|s| s.parse::<usize>().ok()) {
                        sum = sum.saturating_add(v);
                    }
                }
            }
            sum
        })
        .unwrap_or(0)
        .min(current);
    Some(limit.saturating_sub(current - reclaimable))
}

/// Returns the tightest cgroup v2 memory headroom (`usize::MAX` if every ancestor is `"max"`),
/// counting `inactive_file + slab_reclaimable` inside numeric `memory.max` levels as reclaimable
/// and failing closed (`None`) if any numeric level lacks a readable `memory.current`.
pub fn cgroup_v2_available_memory(cgroup_text: &str, root: &Path) -> Option<usize> {
    let relative = cgroup_text.lines().find_map(|line| line.strip_prefix("0::/"))?;
    if !root.join("cgroup.controllers").is_file() {
        return None;
    }
    let mut avail = parse_cgroup_dir_available(root, true)?;
    let mut dir = root.to_path_buf();
    for component in Path::new(relative).components() {
        let std::path::Component::Normal(name) = component else { return None };
        dir.push(name);
        avail = avail.min(parse_cgroup_dir_available(&dir, false)?);
    }
    Some(avail)
}

pub fn integrated_available_memory(host_avail: usize, cgroup_text: &str, root: &Path) -> Option<usize> {
    Some(host_avail.min(cgroup_v2_available_memory(cgroup_text, root)?))
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub fn integrated_host_memory() -> Option<usize> {
    let host_avail = available_host_memory()?;
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    integrated_available_memory(host_avail, &groups, Path::new("/sys/fs/cgroup"))
}

pub fn device_ple_enabled(_is_integrated: bool, _force_on: bool, force_off: bool) -> bool {
    !force_off
}

pub fn should_upload_device_ple(
    available_bytes: usize,
    ple_bytes: usize,
    n_slots: usize,
    tp_size: usize,
    enabled_by_env: bool,
) -> bool {
    enabled_by_env
        && n_slots >= 1
        && tp_size == 1
        && ple_bytes > 0
        && available_bytes >= ple_bytes.saturating_add(16usize << 30)
}

pub fn inkling_sample_seed(base_seed: u64, out_idx: usize) -> u64 {
    base_seed.wrapping_add((out_idx as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Clamp `top_k` to `2^24` (`16_777_216`, exact in `f32` and strictly `< i32::MAX`) so
/// `(int)(cfg[3] + 0.5f)` in `ink2_sample_rows_f32` never overflows signed 32-bit `int`
/// while remaining above every model vocabulary (`<= 262_144`).
#[inline]
pub fn clamp_gpu_sample_top_k_f32(top_k: usize) -> f32 {
    top_k.min(1usize << 24) as f32
}

pub fn max_burst_draft_tokens(emitted: usize, max_new: usize, pos: usize, ctx_cap: usize) -> usize {
    let tok_room = max_new.saturating_sub(emitted).saturating_sub(1);
    let ctx_room = ctx_cap.saturating_sub(pos.saturating_add(1));
    tok_room.min(ctx_room).min(3)
}

pub fn markov_row_norm(row: &[u8]) -> f32 {
    let mut ssq = 0.0_f32;
    for ch in row.chunks_exact(2) {
        let x = half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
        ssq += x * x;
    }
    ssq.sqrt()
}

pub fn markov_top_ids(rows: &[u8], rank: usize, valid: usize, count: usize) -> Vec<u32> {
    let mut scores: Vec<_> = rows
        .chunks_exact(rank * 2)
        .take(valid)
        .enumerate()
        .map(|(id, row)| (markov_row_norm(row), id as u32))
        .collect();
    if scores.len() > count {
        scores.select_nth_unstable_by(count, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scores.truncate(count);
    }
    let mut ids: Vec<_> = scores.into_iter().map(|(_, id)| id).collect();
    ids.sort_unstable();
    ids
}

/// Fills both the sorted static shortlist prefix and the initial weakest-first rolling dynamic ring.
pub fn finish_qwen_prior(mut ids: Vec<u32>, scored: &mut [(f32, u32)], static_len: usize, dyn_len: usize) -> Vec<u32> {
    let need = static_len - ids.len();
    let by_score = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0);
    scored.select_nth_unstable_by(need, by_score);
    ids.extend(scored[..need].iter().map(|&(_, id)| id));
    ids.sort_unstable();
    let tail = &mut scored[need..];
    tail.select_nth_unstable_by(dyn_len, by_score);
    tail[..dyn_len].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    ids.extend(tail[..dyn_len].iter().map(|&(_, id)| id));
    ids
}

pub const MAX_VERIFY_W: usize = 32;
pub const MAX_BATCH_SLOTS: usize = 64;
pub const MAX_BATCH_VERIFY_W: usize = 16;
pub const HC_FOUR_WAY_ROWS: usize = 512;

pub fn verification_rows(slots: usize, has_draft: bool) -> usize {
    let batch = if has_draft { slots * MAX_BATCH_VERIFY_W } else { slots };
    batch.max(MAX_VERIFY_W).max(MAX_BATCH_SLOTS)
}

pub fn hc_split_limit(chunk: usize, verify_rows: usize, spark: bool) -> usize {
    if spark { 4 * chunk.max(verify_rows).min(HC_FOUR_WAY_ROWS) } else { chunk }
}

pub fn hc_down_splits(m: usize, partial_rows: usize) -> u32 {
    if m <= 16 || 4 * m > partial_rows {
        1
    } else if m <= HC_FOUR_WAY_ROWS {
        4
    } else {
        2
    }
}

pub fn verify_span(pos: usize, width: usize, budget: usize) -> (usize, bool) {
    if pos < budget {
        (width.min(budget - pos), true)
    } else {
        (width, false)
    }
}

pub fn propose_periodic_history(h: &[u32], block: &mut [u32; MAX_VERIFY_W], vocab: usize) -> bool {
    const WIDTH: usize = 16;
    const TAIL: usize = 2 * WIDTH;
    let n = h.len();
    if n < WIDTH * 3 {
        return false;
    }
    let tail = &h[n - TAIL..];
    let Some(period) = (WIDTH..=(n / 3).min(2048)).find(|&p| {
        let prev = &h[n - p - TAIL..n - p];
        tail.iter().zip(prev).filter(|(a, b)| a == b).count() >= 24
    }) else {
        return false;
    };
    for i in 1..WIDTH {
        let j = n + i - 1;
        let (a, b, c) = (h[j - period], h[j - 2 * period], h[j - 3 * period]);
        if i < 8 {
            if a == b && b == c {
                block[i] = a;
            }
        } else {
            let next = 2 * i64::from(a) - i64::from(b);
            block[i] = if a == c {
                b
            } else if i64::from(a) + i64::from(c) == 2 * i64::from(b) && (0..vocab as i64).contains(&next) {
                next as u32
            } else {
                a
            };
        }
    }
    true
}

#[derive(Default)]
pub struct PromptCacheKeys {
    pub boundary: Vec<u32>,
    pub end: Vec<u32>,
    pub scoring: bool,
    pub draft: bool,
    pub hit: usize,
}

impl PromptCacheKeys {
    pub fn invalidate(&mut self) {
        self.boundary.clear();
        self.end.clear();
        self.hit = 0;
    }

    /// Returns `Some((is_boundary, hit_len))` when a live prefix matches `ids`.
    pub fn lookup(&mut self, ids: &[u32], scoring: bool, draft: bool) -> Option<(bool, usize)> {
        if self.scoring != scoring || self.draft != draft {
            self.invalidate();
        }
        self.scoring = scoring;
        self.draft = draft;
        if !ids.starts_with(&self.boundary) {
            self.boundary.clear();
        }
        if self.end != ids {
            self.end.clear();
        }
        let use_boundary = self.end.is_empty();
        self.hit = if use_boundary { self.boundary.len() } else { self.end.len() };
        (self.hit != 0).then_some((use_boundary, self.hit))
    }
}

/// Linux `posix_fadvise` page-cache hints.
///
/// These are pure performance hints (readahead tuning, prefetch, drop-after-read). They are
/// no-ops on non-Linux hosts so that the CUDA host-side Rust code (`qwen4.rs`,
/// `qwen4_weights.rs`) still type-checks with `cargo check -p cuda --features cuda` on macOS.
#[allow(dead_code)]
pub(crate) mod fadvise {
    use std::os::unix::io::RawFd;

    /// Disable readahead for the whole file (`POSIX_FADV_RANDOM`).
    #[cfg(target_os = "linux")]
    pub(crate) fn random(fd: RawFd) {
        // SAFETY: `fd` is an open descriptor; `posix_fadvise` does not take ownership of it.
        unsafe {
            libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM);
        }
    }
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn random(_fd: RawFd) {}

    /// Prefetch `[off, off + len)` into the page cache (`POSIX_FADV_WILLNEED`).
    #[cfg(target_os = "linux")]
    pub(crate) fn will_need(fd: RawFd, off: u64, len: u64) {
        // SAFETY: `fd` is an open descriptor; `posix_fadvise` does not take ownership of it.
        unsafe {
            libc::posix_fadvise(
                fd,
                off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn will_need(_fd: RawFd, _off: u64, _len: u64) {}

    /// Drop `[off, off + len)` from the page cache (`POSIX_FADV_DONTNEED`).
    #[cfg(target_os = "linux")]
    pub(crate) fn dont_need(fd: RawFd, off: u64, len: u64) {
        // SAFETY: `fd` is an open descriptor; `posix_fadvise` does not take ownership of it.
        unsafe {
            libc::posix_fadvise(
                fd,
                off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    pub(crate) fn dont_need(_fd: RawFd, _off: u64, _len: u64) {}
}
