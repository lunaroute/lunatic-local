//! Persistent `<model>.moe.prof` (`LMOEPROF` v1) routing telemetry & budget-independent warm-start selector.

use crate::crc32c;
use anyhow::{bail, ensure, Context, Result};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const PROFILE_MAGIC: [u8; 8] = *b"LMOEPROF";
pub const PROFILE_VERSION: u32 = 1;
pub const FLAG_HAS_COACT_TOP4: u32 = 1 << 0;
pub const FLAG_LOOPED_PHYS_LAYERS: u32 = 1 << 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MoeProfileHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub hparams_fp: [u8; 32],
    pub n_logical_layers: u32,
    pub max_experts: u32,
    pub top_k: u32,
    pub reserved: u32,
    pub total_decode_tokens: u64,
    pub total_prefill_tokens: u64,
    pub updated_unix_ms: u64,
    pub header_crc32c: u32,
    pub body_crc32c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExpertStatRecord {
    pub decode_hits: u64,
    pub prefill_hits: u64,
    pub ema_hotness: f32,
    pub router_mass_ema: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CoactTop4 {
    pub next_eid: [u16; 4],
    pub count_q16: [u16; 4],
}

impl Default for CoactTop4 {
    fn default() -> Self {
        Self { next_eid: [u16::MAX; 4], count_q16: [0; 4] }
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn hex16(fp: &[u8; 32]) -> String {
    let mut s = String::with_capacity(16);
    for &b in &fp[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn dir_is_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        if let Ok(c) = std::ffi::CString::new(dir.as_os_str().as_bytes()) {
            return unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 };
        }
    }
    true
}

/// Resolve the persistent `<model>.moe.prof` path, respecting `--moe-profile` / `LUNATIC_MOE_PROFILE`
/// and falling back cleanly to `$LUNATIC_MOE_PROFILE_DIR/<fp>.moe.prof` when the model directory is read-only.
pub fn resolve_profile_path(
    model_path: &Path,
    hparams_fp: &[u8; 32],
    explicit: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if let Ok(env_val) = std::env::var("LUNATIC_MOE_PROFILE") {
        let trimmed = env_val.trim();
        if matches!(trimmed, "0" | "off" | "false" | "none") {
            return None;
        }
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }

    let primary = if model_path.is_dir() {
        model_path.join("lunatic.moe.prof")
    } else {
        let mut os = model_path.as_os_str().to_os_string();
        os.push(".moe.prof");
        PathBuf::from(os)
    };

    // If an existing profile sits next to the model on a read-only mount, we can still load it;
    // when choosing a writable save target on read-only mounts, fall back to `LUNATIC_MOE_PROFILE_DIR`.
    if let Some(parent) = primary.parent() {
        let check_dir = if parent.as_os_str().is_empty() { Path::new(".") } else { parent };
        if dir_is_writable(check_dir) || primary.exists() {
            return Some(primary);
        }
    }
    if let Ok(dir) = std::env::var("LUNATIC_MOE_PROFILE_DIR") {
        let d = PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&d);
        return Some(d.join(format!("{}.moe.prof", hex16(hparams_fp))));
    }
    Some(primary)
}

pub struct MoeProfile {
    pub hparams_fp: [u8; 32],
    pub n_logical_layers: u32,
    pub max_experts: u32,
    pub top_k: u32,
    pub looped_phys: bool,
    pub total_decode_tokens: u64,
    pub total_prefill_tokens: u64,
    pub records: Vec<ExpertStatRecord>,
    pub coact: Vec<CoactTop4>,
    dirty_tokens: u64,
    tokens_since_decay: u32,
    last_save_at: Instant,
    pub save_every_tokens: u64,
    pub save_every_secs: u64,
    bg_saving: Arc<AtomicBool>,
}

impl MoeProfile {
    pub fn new(
        hparams_fp: [u8; 32],
        n_logical_layers: u32,
        max_experts: u32,
        top_k: u32,
        looped_phys: bool,
    ) -> Self {
        let n = (n_logical_layers as usize).saturating_mul(max_experts as usize);
        let save_every_tokens = std::env::var("LUNATIC_MOE_SAVE_TOKENS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(4_096);
        let save_every_secs = std::env::var("LUNATIC_MOE_SAVE_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(300);
        Self {
            hparams_fp,
            n_logical_layers,
            max_experts,
            top_k,
            looped_phys,
            total_decode_tokens: 0,
            total_prefill_tokens: 0,
            records: vec![ExpertStatRecord::default(); n],
            coact: vec![CoactTop4::default(); n],
            dirty_tokens: 0,
            tokens_since_decay: 0,
            last_save_at: Instant::now(),
            save_every_tokens,
            save_every_secs,
            bg_saving: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Load an existing `<model>.moe.prof` if compatible; returns `Err` on mismatch or corruption
    /// so callers can log once and start with a fresh profile without failing model load.
    pub fn load_checked(
        path: &Path,
        expected_fp: &[u8; 32],
        expected_layers: u32,
        expected_max_experts: u32,
    ) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read MoE profile {}", path.display()))?;
        let hdr_sz = std::mem::size_of::<MoeProfileHeader>();
        ensure!(bytes.len() >= hdr_sz, "MoE profile too small ({} B)", bytes.len());
        let hdr: MoeProfileHeader = *bytemuck::from_bytes(&bytes[..hdr_sz]);
        if hdr.magic != PROFILE_MAGIC {
            bail!("invalid MoE profile magic");
        }
        if hdr.version != PROFILE_VERSION {
            bail!("unsupported MoE profile version {}", hdr.version);
        }
        // Header CRC covers the header up to `header_crc32c` (excluding the last 8 CRC bytes).
        let calc_hdr_crc = crc32c(&bytes[..hdr_sz - 8]);
        if calc_hdr_crc != hdr.header_crc32c {
            bail!("MoE profile header CRC32C mismatch (expected {:08x}, got {:08x})", hdr.header_crc32c, calc_hdr_crc);
        }
        if &hdr.hparams_fp != expected_fp {
            bail!("MoE profile hparams fingerprint mismatch (different model architecture)");
        }
        if hdr.n_logical_layers != expected_layers || hdr.max_experts != expected_max_experts {
            bail!(
                "MoE profile shape {}x{} != expected {}x{}",
                hdr.n_logical_layers,
                hdr.max_experts,
                expected_layers,
                expected_max_experts
            );
        }
        let body = &bytes[hdr_sz..];
        let calc_body_crc = crc32c(body);
        if calc_body_crc != hdr.body_crc32c {
            bail!("MoE profile body CRC32C mismatch (corrupted profile)");
        }

        let n = (expected_layers as usize) * (expected_max_experts as usize);
        let rec_bytes = n * std::mem::size_of::<ExpertStatRecord>();
        let has_coact = (hdr.flags & FLAG_HAS_COACT_TOP4) != 0;
        let coact_bytes = if has_coact { n * std::mem::size_of::<CoactTop4>() } else { 0 };
        ensure!(
            body.len() == rec_bytes + coact_bytes,
            "MoE profile body size {} != expected {}",
            body.len(),
            rec_bytes + coact_bytes
        );

        let mut prof = Self::new(
            hdr.hparams_fp,
            hdr.n_logical_layers,
            hdr.max_experts,
            hdr.top_k,
            (hdr.flags & FLAG_LOOPED_PHYS_LAYERS) != 0,
        );
        prof.total_decode_tokens = hdr.total_decode_tokens;
        prof.total_prefill_tokens = hdr.total_prefill_tokens;
        prof.records.copy_from_slice(bytemuck::cast_slice(&body[..rec_bytes]));
        if has_coact {
            prof.coact
                .copy_from_slice(bytemuck::cast_slice(&body[rec_bytes..rec_bytes + coact_bytes]));
        }
        Ok(prof)
    }

    #[inline]
    pub fn record_at(&self, layer: u32, eid: u16) -> ExpertStatRecord {
        let idx = (layer as usize) * (self.max_experts as usize) + (eid as usize);
        self.records.get(idx).copied().unwrap_or_default()
    }

    #[inline]
    pub fn coact_hints(&self, layer: u32, eid: u16) -> [u16; 4] {
        let idx = (layer as usize) * (self.max_experts as usize) + (eid as usize);
        self.coact.get(idx).map(|c| c.next_eid).unwrap_or([u16::MAX; 4])
    }

    /// Record accepted decode / verified speculative activations for one logical MoE layer.
    /// Callers pass ONLY accepted token selections (`(logical_eid, router_weight)`), never rejected draft tokens!
    pub fn record_decode_layer(
        &mut self,
        layer: u32,
        active: &[(u16, f32)],
        prev_layer_with_eids: Option<(u32, &[u16])>,
    ) {
        if layer >= self.n_logical_layers {
            return;
        }
        let base = (layer as usize) * (self.max_experts as usize);
        for &(eid, rw) in active {
            if (eid as u32) >= self.max_experts {
                continue;
            }
            let r = &mut self.records[base + eid as usize];
            r.decode_hits = r.decode_hits.saturating_add(1);
            r.ema_hotness += 1.0 + rw.clamp(0.0, 1.0);
            let w = rw.clamp(0.0, 1.0);
            r.router_mass_ema = if r.decode_hits == 1 {
                w
            } else {
                0.96 * r.router_mass_ema + 0.04 * w
            };
        }

        if let Some((prev_l, prev_eids)) = prev_layer_with_eids {
            if prev_l < self.n_logical_layers {
                let prev_base = (prev_l as usize) * (self.max_experts as usize);
                // Space-Saving top-4 conditional co-activation update from top-2 previous experts -> top-2 current experts
                for &pe in prev_eids.iter().take(2) {
                    if (pe as u32) >= self.max_experts {
                        continue;
                    }
                    let slot = &mut self.coact[prev_base + pe as usize];
                    for &(ce, _) in active.iter().take(2) {
                        if (ce as u32) >= self.max_experts {
                            continue;
                        }
                        Self::bump_coact(slot, ce);
                    }
                }
            }
        }
    }

    fn bump_coact(c: &mut CoactTop4, next_eid: u16) {
        for i in 0..4 {
            if c.next_eid[i] == next_eid {
                c.count_q16[i] = c.count_q16[i].saturating_add(1);
                if c.count_q16[i] == u16::MAX {
                    for v in &mut c.count_q16 {
                        *v >>= 1;
                    }
                }
                while i > 0 && c.count_q16[i] > c.count_q16[i - 1] {
                    c.count_q16.swap(i, i - 1);
                    c.next_eid.swap(i, i - 1);
                }
                return;
            }
        }
        for i in 0..4 {
            if c.next_eid[i] == u16::MAX {
                c.next_eid[i] = next_eid;
                c.count_q16[i] = 1;
                return;
            }
        }
        // Replace minimum slot (index 3) if count <= 1, else decrement min (Space-Saving decay).
        if c.count_q16[3] <= 1 {
            c.next_eid[3] = next_eid;
            c.count_q16[3] = 1;
        } else {
            c.count_q16[3] -= 1;
        }
    }

    /// Advance decode token counter after completing a step of `accepted_tokens` across all layers.
    pub fn finish_decode_step(&mut self, accepted_tokens: u32) {
        if accepted_tokens == 0 {
            return;
        }
        self.total_decode_tokens = self.total_decode_tokens.saturating_add(accepted_tokens as u64);
        self.dirty_tokens = self.dirty_tokens.saturating_add(accepted_tokens as u64);
        self.tokens_since_decay = self.tokens_since_decay.saturating_add(accepted_tokens);
        // Amortized macro EMA decay every 256 decode tokens (~32,768-token half-life: 0.9946^128 ≈ 0.5).
        if self.tokens_since_decay >= 256 {
            let steps = self.tokens_since_decay / 256;
            self.tokens_since_decay %= 256;
            let factor = 0.9946f32.powi(steps.min(64) as i32);
            for r in &mut self.records {
                r.ema_hotness *= factor;
            }
        }
    }

    /// Record prefill activations separately so bulk 64K prompts never overwrite decode hotness.
    pub fn record_prefill_layer(&mut self, layer: u32, eids: &[u16]) {
        if layer >= self.n_logical_layers {
            return;
        }
        let base = (layer as usize) * (self.max_experts as usize);
        for &eid in eids {
            if (eid as u32) < self.max_experts {
                self.records[base + eid as usize].prefill_hits =
                    self.records[base + eid as usize].prefill_hits.saturating_add(1);
            }
        }
    }

    pub fn finish_prefill_chunk(&mut self, n_tokens: u32) {
        self.total_prefill_tokens = self.total_prefill_tokens.saturating_add(n_tokens as u64);
        self.dirty_tokens = self.dirty_tokens.saturating_add(1);
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty_tokens > 0
    }

    /// Compute cost-weighted warm-start priority score `W(l, e)` for selecting initial resident slots.
    pub fn warm_score(&self, layer: u32, eid: u16, bundle_kib: u32) -> f32 {
        let r = self.record_at(layer, eid);
        if r.decode_hits == 0 && r.prefill_hits == 0 && r.ema_hotness <= 0.0 {
            return 0.0;
        }
        let dec_norm = if self.total_decode_tokens > 0 {
            (r.decode_hits as f32) / (self.total_decode_tokens as f32)
        } else {
            0.0
        };
        let pf_norm = if self.total_prefill_tokens > 0 {
            (r.prefill_hits as f32) / (self.total_prefill_tokens as f32)
        } else {
            0.0
        };
        let base = 0.75 * r.ema_hotness + 25.0 * dec_norm + 5.0 * pf_norm;
        base * (0.5 + r.router_mass_ema) * (bundle_kib.max(1) as f32)
    }

    /// Select up to `max_slots` highest-scoring `(layer, logical_eid)` candidates across `layers`
    /// (`(layer_idx, n_experts, bundle_kib)`). Ensures every layer gets at least `min_per_layer`
    /// warm experts when budget allows, and covers cold starts deterministically (`eid 0..min`).
    pub fn select_warm_experts(
        &self,
        layers: &[(u32, u32, u32)],
        max_slots: usize,
        min_per_layer: usize,
    ) -> Vec<(u32, u16, f32)> {
        if max_slots == 0 || layers.is_empty() {
            return Vec::new();
        }
        let mut chosen: Vec<(u32, u16, f32)> = Vec::with_capacity(max_slots);
        let mut picked = std::collections::HashSet::with_capacity(max_slots * 2);

        // Pass 1: guarantee each layer gets up to `min_per_layer` top experts so no layer starts 100% empty.
        let eff_floor = min_per_layer.min(max_slots / layers.len().max(1));
        if eff_floor > 0 {
            for &(l, ne, kib) in layers {
                let mut cands: Vec<(u16, f32)> = (0..ne as u16)
                    .map(|e| (e, self.warm_score(l, e, kib)))
                    .collect();
                cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for (e, sc) in cands.into_iter().take(eff_floor) {
                    if chosen.len() < max_slots && picked.insert((l, e)) {
                        chosen.push((l, e, sc));
                    }
                }
            }
        }

        // Pass 2: fill remaining global pool capacity with highest `W(l, e)` across all layers in the class!
        if chosen.len() < max_slots {
            let mut rest: Vec<(u32, u16, f32)> = Vec::new();
            for &(l, ne, kib) in layers {
                for e in 0..ne as u16 {
                    if !picked.contains(&(l, e)) {
                        rest.push((l, e, self.warm_score(l, e, kib)));
                    }
                }
            }
            rest.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            let rem = max_slots - chosen.len();
            chosen.extend(rest.into_iter().take(rem));
        }
        chosen
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let hdr_sz = std::mem::size_of::<MoeProfileHeader>();
        let rec_bytes: &[u8] = bytemuck::cast_slice(&self.records);
        let coact_bytes: &[u8] = bytemuck::cast_slice(&self.coact);
        let mut body = Vec::with_capacity(rec_bytes.len() + coact_bytes.len());
        body.extend_from_slice(rec_bytes);
        body.extend_from_slice(coact_bytes);
        let body_crc = crc32c(&body);

        let mut flags = FLAG_HAS_COACT_TOP4;
        if self.looped_phys {
            flags |= FLAG_LOOPED_PHYS_LAYERS;
        }
        let mut hdr = MoeProfileHeader {
            magic: PROFILE_MAGIC,
            version: PROFILE_VERSION,
            flags,
            hparams_fp: self.hparams_fp,
            n_logical_layers: self.n_logical_layers,
            max_experts: self.max_experts,
            top_k: self.top_k,
            reserved: 0,
            total_decode_tokens: self.total_decode_tokens,
            total_prefill_tokens: self.total_prefill_tokens,
            updated_unix_ms: now_unix_ms(),
            header_crc32c: 0,
            body_crc32c: body_crc,
        };
        let hdr_raw = bytemuck::bytes_of(&hdr);
        hdr.header_crc32c = crc32c(&hdr_raw[..hdr_sz - 8]);

        let mut out = Vec::with_capacity(hdr_sz + body.len());
        out.extend_from_slice(bytemuck::bytes_of(&hdr));
        out.extend_from_slice(&body);
        out
    }

    /// Crash-safe atomic write (`<path>.tmp.<pid>.<seq>` -> `sync_all` -> `rename`).
    pub fn write_bytes_atomic(path: &Path, payload: &[u8]) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let pid = std::process::id();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{pid}.{seq}"));
        let tmp_path = PathBuf::from(tmp_os);
        {
            let mut f = File::create(&tmp_path)
                .with_context(|| format!("failed to create temp MoE profile {}", tmp_path.display()))?;
            f.write_all(payload)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            anyhow::anyhow!("failed to rename MoE profile to {}: {e}", path.display())
        })
    }

    /// Synchronous atomic flush (used on `SIGINT`/`SIGTERM` shutdown and `Drop`).
    pub fn save_sync(&mut self, path: &Path) -> Result<bool> {
        if self.dirty_tokens == 0 {
            return Ok(false);
        }
        let bytes = self.to_bytes();
        Self::write_bytes_atomic(path, &bytes)?;
        self.dirty_tokens = 0;
        self.last_save_at = Instant::now();
        Ok(true)
    }

    /// Zero-stall periodic background checkpoint during inference (`< 30 us` host snapshot).
    pub fn maybe_checkpoint_background(&mut self, path: &Path) {
        if self.dirty_tokens == 0 {
            return;
        }
        let due = self.dirty_tokens >= self.save_every_tokens
            || self.last_save_at.elapsed().as_secs() >= self.save_every_secs;
        if !due {
            return;
        }
        if self
            .bg_saving
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let payload = self.to_bytes();
        let dst = path.to_path_buf();
        let flag = Arc::clone(&self.bg_saving);
        self.dirty_tokens = 0;
        self.last_save_at = Instant::now();
        let _ = std::thread::Builder::new()
            .name("lunatic-moe-prof".into())
            .spawn(move || {
                let _ = Self::write_bytes_atomic(&dst, &payload);
                flag.store(false, Ordering::Release);
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_roundtrip_crc_corruption_and_budget_portable_warm_select() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("model.gguf.moe.prof");
        let fp = [0x42u8; 32];

        let mut p = MoeProfile::new(fp, 2, 16, 4, false);
        for _ in 0..50 {
            p.record_decode_layer(0, &[(3, 0.55), (7, 0.25), (1, 0.12), (9, 0.08)], None);
            p.record_decode_layer(
                1,
                &[(11, 0.60), (2, 0.20), (5, 0.10), (14, 0.10)],
                Some((0, &[3, 7, 1, 9])),
            );
            p.finish_decode_step(1);
        }
        // Bulk prefill touches expert 15 100 times — must NOT outrank decode expert 3!
        for _ in 0..100 {
            p.record_prefill_layer(0, &[15]);
        }
        p.finish_prefill_chunk(100);

        assert!(p.save_sync(&path).unwrap());
        assert!(!p.is_dirty());

        let loaded = MoeProfile::load_checked(&path, &fp, 2, 16).unwrap();
        assert_eq!(loaded.total_decode_tokens, 50);
        assert_eq!(loaded.total_prefill_tokens, 100);
        assert_eq!(loaded.record_at(0, 3).decode_hits, 50);
        assert_eq!(loaded.coact_hints(0, 3)[0], 11);

        // Budget-portable warm selection into only 4 total slots (2 per layer floor):
        let warm = loaded.select_warm_experts(&[(0, 16, 1024), (1, 16, 1024)], 4, 2);
        assert_eq!(warm.len(), 4);
        assert!(warm.iter().any(|&(l, e, _)| l == 0 && e == 3));
        assert!(warm.iter().any(|&(l, e, _)| l == 0 && e == 7));
        assert!(warm.iter().any(|&(l, e, _)| l == 1 && e == 11));
        assert!(warm.iter().any(|&(l, e, _)| l == 1 && e == 2));
        // Prefill-only expert 15 did NOT displace hot decode experts!
        assert!(!warm.iter().any(|&(l, e, _)| l == 0 && e == 15));

        // Flip 1 byte in body -> CRC32C must reject cleanly!
        let mut raw = std::fs::read(&path).unwrap();
        let last = raw.len() - 5;
        raw[last] ^= 0xFF;
        std::fs::write(&path, &raw).unwrap();
        assert!(MoeProfile::load_checked(&path, &fp, 2, 16).is_err());
    }
}
