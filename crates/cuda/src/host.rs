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

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn unbounded_host_memory() -> Option<usize> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    if !parse_unbounded_cgroup_v2(&groups, Path::new("/sys/fs/cgroup")) {
        return None;
    }
    available_host_memory()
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
