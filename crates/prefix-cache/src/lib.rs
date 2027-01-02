//! Shared backend-agnostic two-tier prefix cache policy, structural prompt hints,
//! and miss attribution for hybrid (contiguous KV + recurrent/SWA/conv) models.
//!
//! All policy decisions (longest-prefix matching, structural + recency-biased anchor
//! placement, append-only KV bank sync planning, mode-decoupled restore with graceful
//! speculative degradation, priority/session-aware LRU eviction, and miss attribution)
//! live here as pure deterministic CPU logic so every CUDA/Metal/Vulkan runner and
//! TP/PP rank makes identical cache decisions without duplicating policy code.

/// Environment variable containing the snapshot path or a disable sentinel.
pub const KV_SNAPSHOT_ENV: &str = "LUNATIC_KV_SNAPSHOT";

pub fn kv_snapshot_disabled(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "" | "off" | "false" | "none" | "0"
    )
}

pub fn kv_snapshot_env_path() -> Option<std::path::PathBuf> {
    let raw = std::env::var(KV_SNAPSHOT_ENV).ok()?;
    if kv_snapshot_disabled(&raw) {
        return None;
    }
    Some(std::path::PathBuf::from(raw.trim()))
}

/// `(model file-name hash, size, mtime secs)`: rejects a snapshot written for a different model file.
pub fn kv_snapshot_ident(model_path: &std::path::Path) -> [u64; 3] {
    let md = std::fs::metadata(model_path).ok();
    let name = model_path
        .file_name()
        .map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [
        fnv1a64(name),
        md.as_ref().map_or(0, |m| m.len()),
        mtime,
    ]
}

/// Derive a snapshot filename while distinguishing IDs that sanitize to the same string.
pub fn kv_snapshot_file(dir: &std::path::Path, model_id: &str) -> std::path::PathBuf {
    let safe: String = model_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    dir.join(format!("{safe}-{:016x}.kv", fnv1a64(model_id.as_bytes())))
}

/// Minimum prefix length worth snapshotting.
pub const MIN_ANCHOR_LEN: usize = 16;

/// Legacy degradation threshold retained for out-of-crate callers that still trade a shorter
/// aux-ready anchor for a longer trunk anchor. [`PrefixCacheIndex::plan_restore`] no longer
/// applies it: the restored length must not depend on `want_aux` or on anchor aux flags.
pub const DEGRADE_AUX_MIN_GAIN: usize = 256;

/// Priority order for anchor retention (lowest -> highest eviction protection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnchorKind {
    /// Post-generation opportunistic anchor (may fail to match on re-render due to
    /// BPE non-invertibility, template trimming, or client JSON normalization).
    /// Never allowed to evict a higher-priority anchor.
    GenEnd = 0,
    /// Mid-prefill interior checkpoint (recency-biased or strided).
    Periodic = 1,
    /// Explicit interior structural boundary (e.g. Anthropic `cache_control` breakpoint
    /// or turn-start before the newest user/tool messages).
    Structural = 2,
    /// Prompt-end request-coordinate boundary (primary multi-turn conversation tip).
    PromptEnd = 3,
    /// Constant leading block (`system + tools + effort`); survives compaction,
    /// branching, and multi-session interleaving.
    PinnedBase = 4,
}

/// Structural token offsets and session affinity derived by the HTTP prompt renderer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptHints {
    /// Exact token offset immediately after the leading constant block
    /// (system instructions + tool declarations + effort header), when large enough (>= 64)
    /// to warrant pinning.
    pub base_end: Option<usize>,
    /// Exact token offset right before non-echoed generation-prompt scaffolding
    /// (e.g. Inkling's `<|message_model|><|content_thinking|>Respond directly...`).
    /// When set, backends use this as the primary `PromptEnd` anchor position instead of
    /// allocating a second slot right at `prompt_len`.
    pub pre_gen_end: Option<usize>,
    /// Additional structural boundaries in ascending order (e.g. `cache_control`
    /// breakpoints and the boundary before the newest user/tool turn).
    pub breakpoints: Vec<usize>,
    /// Optional session affinity key (from client header / `prompt_cache_key` or
    /// synthesized from the leading conversation prefix).
    pub session_key: Option<u64>,
}

/// Deterministic 64-bit FNV-1a hash for session keys (portable across TP/PP ranks).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Deterministic session key derived from a leading token slice.
pub fn session_key_from_tokens(tokens: &[u32]) -> Option<u64> {
    if tokens.is_empty() {
        return None;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    Some(h)
}

/// A queued writer keeps its checkpoint alive by holding this lease.
#[must_use = "dropping the lease releases this writer's claim"]
pub struct ParkLease {
    _claim: std::sync::Arc<()>,
}

/// The checkpoint observes claims but never owns one.
#[derive(Default)]
pub struct ParkPin(std::sync::Weak<()>);

impl ParkPin {
    /// An identical second park shares the checkpoint without replacing the first claim.
    pub fn pin(&mut self) -> ParkLease {
        let claim = self.0.upgrade().unwrap_or_default();
        self.0 = std::sync::Arc::downgrade(&claim);
        ParkLease { _claim: claim }
    }

    pub fn held(&self) -> bool {
        self.0.strong_count() != 0
    }
}

impl PromptHints {
    /// Plan ascending `(token_pos, AnchorKind)` targets to snapshot strictly inside
    /// `(restored_len, prompt_len)` during chunked prefill.
    ///
    /// Combines exact structural boundaries (`base_end`, `breakpoints`) with
    /// recency-biased interior checkpoints (denser near the prompt tip where late
    /// retries/edits happen, sparser in ancient history) aligned down to `align`.
    pub fn plan_prefill_anchors(
        &self,
        prompt_len: usize,
        restored_len: usize,
        align: usize,
        min_gap: usize,
        max_periodic: usize,
    ) -> Vec<(usize, AnchorKind)> {
        let align = align.max(1);
        let min_gap = min_gap.max(align).max(MIN_ANCHOR_LEN);
        let align_down = |p: usize| (p / align) * align;

        let mut targets: Vec<(usize, AnchorKind)> = Vec::new();
        let mut insert_or_upgrade = |pos: usize, kind: AnchorKind| {
            if pos < MIN_ANCHOR_LEN || pos <= restored_len || pos >= prompt_len {
                return;
            }
            if let Some(existing) = targets.iter_mut().find(|(p, _)| *p == pos) {
                if kind > existing.1 {
                    existing.1 = kind;
                }
            } else {
                targets.push((pos, kind));
            }
        };

        if let Some(base) = self.base_end {
            insert_or_upgrade(align_down(base), AnchorKind::PinnedBase);
        }
        for &bp in &self.breakpoints {
            insert_or_upgrade(align_down(bp), AnchorKind::Structural);
        }

        // Recency-biased interior checkpoints when the uncached suffix is long enough.
        let uncached = prompt_len.saturating_sub(restored_len);
        if max_periodic > 0 && uncached >= min_gap.saturating_mul(2) {
            let mut periodic_cands: Vec<usize> = Vec::new();

            // 1. Exponentially spaced offsets backward from `prompt_len` (closest first).
            let mut back = min_gap;
            let deep_cutoff = min_gap.saturating_mul(8).max(16_384);
            while back <= deep_cutoff && back < uncached {
                let p = align_down(prompt_len - back);
                if p > restored_len && p < prompt_len && p >= MIN_ANCHOR_LEN {
                    periodic_cands.push(p);
                }
                match back.checked_mul(2) {
                    Some(next) if next > back => back = next,
                    _ => break,
                }
            }

            // 2. Sparse uniform stride through deep history earlier than `prompt_len - deep_cutoff`.
            if prompt_len > deep_cutoff {
                let deep_end = prompt_len - deep_cutoff;
                let deep_stride = deep_cutoff;
                let mut p = ((restored_len / deep_stride) + 1).saturating_mul(deep_stride);
                while p < deep_end {
                    let pa = align_down(p);
                    if pa > restored_len && pa < deep_end && pa >= MIN_ANCHOR_LEN {
                        periodic_cands.push(pa);
                    }
                    match p.checked_add(deep_stride) {
                        Some(next) if next > p => p = next,
                        _ => break,
                    }
                }
            }

            // Prefer candidates closest to the tip when capped by `max_periodic`.
            periodic_cands.sort_unstable_by(|a, b| b.cmp(a));
            periodic_cands.dedup();

            let proximity = (min_gap / 2).max(MIN_ANCHOR_LEN);
            let mut added_periodic = 0usize;
            for cand in periodic_cands {
                if added_periodic >= max_periodic {
                    break;
                }
                if prompt_len.saturating_sub(cand) < proximity
                    || cand.saturating_sub(restored_len) < proximity
                {
                    continue;
                }
                let too_close = targets
                    .iter()
                    .any(|&(existing, _)| existing.abs_diff(cand) < proximity);
                if !too_close {
                    targets.push((cand, AnchorKind::Periodic));
                    added_periodic += 1;
                }
            }
        }

        targets.sort_unstable_by_key(|&(p, _)| p);
        targets
    }
}

/// Classification of a prefix lookup outcome for observability and client feedback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissReason {
    /// Restored the full prompt (`restored == prompt_tokens`, exact retry hit).
    ExactHit,
    /// Restored the longest common prefix up to the true divergence.
    PrefixHit,
    /// Deep common prefix existed (`best_lcp >= restored + MIN_ANCHOR_LEN`), but no
    /// anchor was stored close to the divergence point.
    AnchorGap,
    /// A longer matching anchor existed, but was rejected because required auxiliary
    /// state (MTP / draft KV) was missing and degradation was disallowed.
    ModeMismatch,
    /// A longer matching anchor existed, but its backing attention KV was evicted or
    /// overwritten.
    KvEvicted,
    /// Cache was non-empty, but incoming prompt diverged within `< MIN_ANCHOR_LEN`
    /// tokens (brand-new conversation or early mutation).
    DivergedEarly,
    /// No cached entries existed yet (cold start or cleared cache).
    #[default]
    ColdEmpty,
    /// Prefix caching disabled or bypassed (e.g. multimodal or multi-slot batch).
    Disabled,
}

impl MissReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExactHit => "exact-hit",
            Self::PrefixHit => "prefix-hit",
            Self::AnchorGap => "anchor-gap",
            Self::ModeMismatch => "mode-mismatch",
            Self::KvEvicted => "kv-evicted",
            Self::DivergedEarly => "diverged-early",
            Self::ColdEmpty => "cold-empty",
            Self::Disabled => "disabled",
        }
    }
}

/// Attributed result of a prefix-cache lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixReport {
    pub prompt_tokens: usize,
    pub restored_tokens: usize,
    pub best_lcp_tokens: usize,
    pub first_diff_pos: Option<usize>,
    /// Small token window around `first_diff_pos` from the closest cached entry.
    pub cached_diff_tokens: Vec<u32>,
    /// Small token window around `first_diff_pos` from the incoming prompt.
    pub incoming_diff_tokens: Vec<u32>,
    pub reason: MissReason,
    /// True when the trunk prefix was restored without auxiliary (MTP/draft) state
    /// so speculative decoding degrades gracefully for this turn instead of cold-prefilling.
    pub degraded_spec: bool,
}

impl PrefixReport {
    pub fn disabled(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            reason: MissReason::Disabled,
            ..Default::default()
        }
    }

    pub fn format_log_line<F>(&self, decode: F) -> String
    where
        F: Fn(&[u32]) -> String,
    {
        let mut s = format!(
            "[prefix] prompt={} restored={} lcp={} reason={}",
            self.prompt_tokens,
            self.restored_tokens,
            self.best_lcp_tokens,
            self.reason.as_str()
        );
        if self.degraded_spec {
            s.push_str(" degraded_spec=true");
        }
        if let Some(pos) = self.first_diff_pos {
            let c_txt = decode(&self.cached_diff_tokens).replace('\n', "\\n");
            let i_txt = decode(&self.incoming_diff_tokens).replace('\n', "\\n");
            s.push_str(&format!(
                " diff_pos={pos} cached={c_txt:?} incoming={i_txt:?}"
            ));
        }
        s
    }
}

/// Compute the longest common prefix length of two token slices.
#[inline]
pub fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Capture up to 12 tokens around `diff_pos` (2 tokens of leading context + 10 after).
fn diff_window(tokens: &[u32], diff_pos: usize) -> Vec<u32> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let start = diff_pos.saturating_sub(2).min(tokens.len());
    let end = (diff_pos.saturating_add(10)).min(tokens.len());
    tokens[start..end].to_vec()
}

/// Build an attributed `PrefixReport` for simpler caches that don't use `PrefixCacheIndex`.
pub fn build_simple_report<'a, I>(
    prompt: &[u32],
    restored_tokens: usize,
    entries: I,
    had_mode_mismatch: bool,
    had_kv_evicted: bool,
    degraded_spec: bool,
) -> PrefixReport
where
    I: IntoIterator<Item = &'a [u32]>,
{
    let mut best_lcp = 0usize;
    let mut best_slice: Option<&[u32]> = None;
    let mut any_entry = false;
    for tok in entries {
        if tok.is_empty() {
            continue;
        }
        any_entry = true;
        let lcp = longest_common_prefix(prompt, tok);
        if best_slice.is_none() || lcp > best_lcp {
            best_lcp = lcp;
            best_slice = Some(tok);
        }
    }
    finalize_report(
        prompt,
        restored_tokens,
        best_lcp,
        best_slice,
        any_entry,
        had_mode_mismatch,
        had_kv_evicted,
        degraded_spec,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_report(
    prompt: &[u32],
    restored_tokens: usize,
    best_lcp: usize,
    best_slice: Option<&[u32]>,
    any_entry: bool,
    had_mode_mismatch: bool,
    had_kv_evicted: bool,
    degraded_spec: bool,
) -> PrefixReport {
    let prompt_tokens = prompt.len();
    let (first_diff_pos, cached_diff_tokens, incoming_diff_tokens) = match best_slice {
        Some(cached) if best_lcp < prompt_tokens => (
            Some(best_lcp),
            diff_window(cached, best_lcp),
            diff_window(prompt, best_lcp),
        ),
        _ => (None, Vec::new(), Vec::new()),
    };

    let reason = if !any_entry && restored_tokens == 0 {
        MissReason::ColdEmpty
    } else if restored_tokens == prompt_tokens && prompt_tokens > 0 {
        MissReason::ExactHit
    } else if had_mode_mismatch {
        MissReason::ModeMismatch
    } else if had_kv_evicted {
        MissReason::KvEvicted
    } else if best_lcp >= restored_tokens.saturating_add(MIN_ANCHOR_LEN) {
        MissReason::AnchorGap
    } else if restored_tokens > 0 {
        MissReason::PrefixHit
    } else {
        MissReason::DivergedEarly
    };

    PrefixReport {
        prompt_tokens,
        restored_tokens,
        best_lcp_tokens: best_lcp.max(restored_tokens),
        first_diff_pos,
        cached_diff_tokens,
        incoming_diff_tokens,
        reason,
        degraded_spec,
    }
}

/// Which attention KV backing an anchor refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorBacking {
    /// Shares the single live GPU KV buffer (valid only while `live_kv_tokens[..len] == tokens`).
    LiveOnly,
    /// Mid-prefill anchor created before the prompt-end KV bank sync; bound to a bank on sync.
    PendingLive,
    /// Backed by `banks[idx]` (`tokens` is a valid prefix of `banks[idx].tokens`).
    Bank(usize),
    /// Live-arena backed one-off anchor (the `/v1/decisions` shared state prefix and its kin).
    /// Valid only while live KV covers `tokens` (like `LiveOnly`), never admitted to a bank,
    /// never synced, cleared by `on_live_reset`, never session-owned, and the first eviction
    /// victim of any persistent save: a one-off state can never clobber a conversation bank.
    Ephemeral,
}

#[derive(Debug, Clone)]
pub struct KvBankMeta {
    pub tokens: Vec<u32>,
    /// Prefix length `[0..aux_kv_len]` for which auxiliary (MTP / draft) KV is valid in this bank.
    pub aux_kv_len: usize,
    /// Prompt-end token count of the latest turn synced to this bank (used to detect
    /// re-serialized latest assistant replies and overwrite in place rather than branching).
    pub last_prompt_len: usize,
    pub session_key: Option<u64>,
    pub last_used_tick: u64,
    /// Dedicated base-only bank storing `[0..base_len]` for `PinnedBase` anchors.
    pub is_base_bank: bool,
}

impl KvBankMeta {
    fn new(is_base_bank: bool) -> Self {
        Self {
            tokens: Vec::new(),
            aux_kv_len: 0,
            last_prompt_len: 0,
            session_key: None,
            last_used_tick: 0,
            is_base_bank,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AnchorMeta {
    pub backing: AnchorBacking,
    pub tokens: Vec<u32>,
    pub kind: AnchorKind,
    pub has_aux: bool,
    pub has_exact_logits: bool,
    pub session_key: Option<u64>,
    pub last_used_tick: u64,
}

impl AnchorMeta {
    fn empty() -> Self {
        Self {
            backing: AnchorBacking::LiveOnly,
            tokens: Vec::new(),
            kind: AnchorKind::GenEnd,
            has_aux: false,
            has_exact_logits: false,
            session_key: None,
            last_used_tick: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Configuration for [`PrefixCacheIndex`].
#[derive(Debug, Clone, Copy)]
pub struct CacheConfig {
    /// Number of conversation KV banks (`0` = unbanked live-KV-only mode).
    pub n_conv_banks: usize,
    /// Allocate an additional dedicated base-only KV bank for `PinnedBase` anchors
    /// so the system+tools prefix survives even when all conversation banks churn.
    pub has_base_bank: bool,
    /// Total number of recurrent / SWA / conv checkpoint slots.
    pub n_anchors: usize,
    /// Maximum number of simultaneously pinned `PinnedBase` anchors.
    pub max_pinned_bases: usize,
}

impl CacheConfig {
    pub fn unbanked(n_anchors: usize) -> Self {
        let max_pinned_bases = if n_anchors >= 4 {
            2
        } else if n_anchors >= 2 {
            1
        } else {
            0
        };
        Self {
            n_conv_banks: 0,
            has_base_bank: false,
            n_anchors,
            max_pinned_bases,
        }
    }

    pub fn banked(n_conv_banks: usize, has_base_bank: bool, n_anchors: usize) -> Self {
        let max_pinned_bases = if n_anchors >= 6 {
            2
        } else if n_anchors >= 2 {
            1
        } else {
            0
        };
        Self {
            n_conv_banks,
            // `PinnedBase` anchors are the base bank's only writer, so a pool that can never
            // hold one (`max_pinned_bases == 0`, i.e. `n_anchors < 2`) must not advertise or
            // allocate a base bank it can never populate.
            has_base_bank: has_base_bank && max_pinned_bases > 0,
            n_anchors,
            max_pinned_bases,
        }
    }
}

/// Plan returned by [`PrefixCacheIndex::plan_restore`] for the backend to execute via DMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestorePlan {
    pub anchor_slot: usize,
    pub len: usize,
    pub bank_id: Option<usize>,
    /// True when live GPU KV does not already contain `[0..len]` (including aux KV if
    /// `restore_aux`), so the backend must copy `[0..len]` from `bank_id` into live KV.
    pub need_kv_copy: bool,
    /// True when auxiliary (MTP/draft) KV & recurrent state should be restored and kept valid.
    pub restore_aux: bool,
    /// True when `len == prompt.len()` (exact prompt retry).
    pub is_exact: bool,
}

/// KV bank delta copy plan returned inside [`SavePlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BankSyncPlan {
    pub bank_id: usize,
    /// Copy trunk KV `[sync_from..sync_to]` from live GPU KV into `banks[bank_id]`.
    pub sync_from: usize,
    pub sync_to: usize,
    /// If `Some(aux_from)`, copy aux (MTP/draft) KV `[aux_from..sync_to]` into `banks[bank_id]`.
    pub sync_aux_from: Option<usize>,
    pub is_base_bank: bool,
}

/// Plan returned by [`PrefixCacheIndex::plan_save`] for the backend to execute via DMA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavePlan {
    pub anchor_slot: usize,
    pub target_backing: AnchorBacking,
    pub bank_sync: Option<BankSyncPlan>,
    pub len: usize,
    /// False when an exact-match anchor already holds the identical recurrent state
    /// (with equal or richer aux state), avoiding redundant DMA and preventing downgrade.
    pub copy_recurrent: bool,
    /// True when auxiliary (MTP/draft) recurrent state should be copied into `anchor_slot`.
    pub copy_aux: bool,
    /// Resulting `has_aux` flag to commit (preserves existing `true` on exact match).
    pub final_has_aux: bool,
}

/// Shared two-tier (`KvBank` × `AnchorMeta`) prefix-cache policy engine.
#[derive(Debug, Clone)]
pub struct PrefixCacheIndex {
    cfg: CacheConfig,
    banks: Vec<KvBankMeta>,
    anchors: Vec<AnchorMeta>,
    live_kv_tokens: Vec<u32>,
    live_aux_kv_tokens: Vec<u32>,
    live_bank_idx: Option<usize>,
    live_restored_len: usize,
    base_seen: Vec<(u64, usize)>,
    base_bank_hits: usize,
    tick: u64,
}

impl PrefixCacheIndex {
    pub fn new(cfg: CacheConfig) -> Self {
        // Enforce the same invariant for hand-built `CacheConfig` literals: no pinned capacity
        // means no base bank, so `config()`, `base_bank_id()` and `banks()` never disagree.
        let cfg = if cfg.max_pinned_bases == 0 {
            CacheConfig {
                has_base_bank: false,
                ..cfg
            }
        } else {
            cfg
        };
        let mut banks = Vec::with_capacity(cfg.n_conv_banks + usize::from(cfg.has_base_bank));
        for _ in 0..cfg.n_conv_banks {
            banks.push(KvBankMeta::new(false));
        }
        if cfg.has_base_bank {
            banks.push(KvBankMeta::new(true));
        }
        let anchors = vec![AnchorMeta::empty(); cfg.n_anchors];
        Self {
            cfg,
            banks,
            anchors,
            live_kv_tokens: Vec::new(),
            live_aux_kv_tokens: Vec::new(),
            live_bank_idx: None,
            live_restored_len: 0,
            base_seen: Vec::new(),
            base_bank_hits: 0,
            tick: 0,
        }
    }

    fn note_base_seen(&mut self, hash: u64) -> usize {
        if let Some(pos) = self.base_seen.iter().position(|&(h, _)| h == hash) {
            self.base_seen[pos].1 = self.base_seen[pos].1.saturating_add(1);
            let cnt = self.base_seen[pos].1;
            let entry = self.base_seen.remove(pos);
            self.base_seen.push(entry);
            cnt
        } else {
            if self.base_seen.len() >= 16 {
                self.base_seen.remove(0);
            }
            self.base_seen.push((hash, 1));
            1
        }
    }

    pub fn config(&self) -> CacheConfig {
        self.cfg
    }

    pub fn banked(&self) -> bool {
        self.cfg.n_conv_banks > 0
    }

    /// Current cache clock (anchors and banks are evicted oldest-first by their last tick).
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// Restores the clock after a snapshot reload so restored anchors keep their relative age.
    pub fn set_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    pub fn base_bank_id(&self) -> Option<usize> {
        self.cfg.has_base_bank.then_some(self.cfg.n_conv_banks)
    }

    pub fn banks(&self) -> &[KvBankMeta] {
        &self.banks
    }

    pub fn anchors(&self) -> &[AnchorMeta] {
        &self.anchors
    }

    pub fn live_kv_tokens(&self) -> &[u32] {
        &self.live_kv_tokens
    }

    pub fn live_aux_kv_tokens(&self) -> &[u32] {
        &self.live_aux_kv_tokens
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Record that tokens `toks` were written to live GPU KV starting at `pos0`.
    /// Never clears valid auxiliary KV strictly before `pos0` when `with_aux == false`.
    pub fn record_live_written(&mut self, pos0: usize, toks: &[u32], with_aux: bool) {
        if self.live_kv_tokens.len() > pos0 {
            self.live_kv_tokens.truncate(pos0);
        }
        if self.live_kv_tokens.len() == pos0 {
            self.live_kv_tokens.extend_from_slice(toks);
        }
        if with_aux {
            if self.live_aux_kv_tokens.len() > pos0 {
                self.live_aux_kv_tokens.truncate(pos0);
            }
            if self.live_aux_kv_tokens.len() == pos0 {
                self.live_aux_kv_tokens.extend_from_slice(toks);
            }
        } else if self.live_aux_kv_tokens.len() > pos0 {
            // Keep any prefix of `live_aux_kv_tokens[pos0..]` that matches the written `toks`
            // (e.g., MTP draft pre-wrote `pos0` before trunk verify recorded `[pos0..pos0+k]`),
            // and truncate only at the first diverging token.
            let keep = pos0 + longest_common_prefix(&self.live_aux_kv_tokens[pos0..], toks);
            self.live_aux_kv_tokens.truncate(keep);
        }
    }

    /// Reset ONLY the live working state (cold start for the current request),
    /// preserving all banked KV histories and their anchors.
    pub fn on_live_reset(&mut self) {
        self.live_kv_tokens.clear();
        self.live_aux_kv_tokens.clear();
        self.live_bank_idx = None;
        self.live_restored_len = 0;
        for a in &mut self.anchors {
            if matches!(
                a.backing,
                AnchorBacking::PendingLive | AnchorBacking::LiveOnly | AnchorBacking::Ephemeral
            ) {
                a.tokens.clear();
                a.has_aux = false;
                a.has_exact_logits = false;
                a.backing = AnchorBacking::LiveOnly;
            }
        }
    }

    /// Clear every bank and every anchor (explicit full reset).
    pub fn clear_all(&mut self) {
        self.live_kv_tokens.clear();
        self.live_aux_kv_tokens.clear();
        self.live_bank_idx = None;
        self.live_restored_len = 0;
        self.base_seen.clear();
        self.base_bank_hits = 0;
        for b in &mut self.banks {
            b.tokens.clear();
            b.aux_kv_len = 0;
            b.last_prompt_len = 0;
            b.session_key = None;
            b.last_used_tick = 0;
        }
        for a in &mut self.anchors {
            *a = AnchorMeta::empty();
        }
    }

    /// CPU-only query of how many tokens of `prompt` a restore would reuse right now.
    /// Used by `Engine::uncached_tokens()` for SJF / prefix-aware queue ordering.
    pub fn reusable_prefix_len(
        &self,
        prompt: &[u32],
        want_aux: bool,
        allow_degraded_aux: bool,
        allow_exact: bool,
    ) -> usize {
        self.plan_restore(prompt, want_aux, allow_degraded_aux, allow_exact)
            .0
            .map(|p| p.len)
            .unwrap_or(0)
    }

    /// Check whether an anchor's backing KV is valid for `[0..len]` and whether aux KV is valid.
    fn anchor_kv_validity(&self, a: &AnchorMeta) -> (bool, bool) {
        let l = a.tokens.len();
        match a.backing {
            AnchorBacking::Bank(bi) => {
                let Some(b) = self.banks.get(bi) else {
                    return (false, false);
                };
                let trunk_ok = b.tokens.len() >= l && b.tokens[..l] == a.tokens[..l];
                let aux_ok = trunk_ok && a.has_aux && b.aux_kv_len >= l;
                (trunk_ok, aux_ok)
            }
            AnchorBacking::LiveOnly | AnchorBacking::Ephemeral | AnchorBacking::PendingLive => {
                let trunk_ok =
                    self.live_kv_tokens.len() >= l && self.live_kv_tokens[..l] == a.tokens[..l];
                let aux_ok = trunk_ok
                    && a.has_aux
                    && self.live_aux_kv_tokens.len() >= l
                    && self.live_aux_kv_tokens[..l] == a.tokens[..l];
                (trunk_ok, aux_ok)
            }
        }
    }

    /// Find the optimal restore plan for `prompt` and compute full miss attribution.
    pub fn plan_restore(
        &self,
        prompt: &[u32],
        want_aux: bool,
        allow_degraded_aux: bool,
        allow_exact: bool,
    ) -> (Option<RestorePlan>, PrefixReport) {
        if prompt.is_empty() {
            return (
                None,
                PrefixReport {
                    prompt_tokens: 0,
                    reason: MissReason::ColdEmpty,
                    ..Default::default()
                },
            );
        }

        // 1. Measure best LCP across ALL stored banks and anchors for attribution.
        let mut any_entry = false;
        let mut best_lcp = 0usize;
        let mut best_slice: Option<&[u32]> = None;
        for b in &self.banks {
            if b.tokens.is_empty() {
                continue;
            }
            any_entry = true;
            let lcp = longest_common_prefix(prompt, &b.tokens);
            if best_slice.is_none() || lcp > best_lcp {
                best_lcp = lcp;
                best_slice = Some(&b.tokens);
            }
        }
        for a in &self.anchors {
            if a.tokens.is_empty() {
                continue;
            }
            any_entry = true;
            let lcp = longest_common_prefix(prompt, &a.tokens);
            if best_slice.is_none() || lcp > best_lcp {
                best_lcp = lcp;
                best_slice = Some(&a.tokens);
            }
        }

        // 2. Scan candidate anchors: track the longest matched anchor by `(len, tick)`.
        let mut best_trunk: Option<(usize, usize, u64)> = None; // (slot, len, tick)
        let mut longest_mode_mismatch = 0usize;
        let mut longest_kv_evicted = 0usize;

        for (si, a) in self.anchors.iter().enumerate() {
            let l = a.tokens.len();
            if l == 0 || l > prompt.len() {
                continue;
            }
            if l == prompt.len() && (!allow_exact || !a.has_exact_logits) {
                continue;
            }
            if prompt[..l] != a.tokens[..l] {
                continue;
            }
            let (trunk_ok, aux_ok) = self.anchor_kv_validity(a);
            if !trunk_ok {
                longest_kv_evicted = longest_kv_evicted.max(l);
                continue;
            }
            let cand = (si, l, a.last_used_tick);
            if best_trunk.map_or(true, |(_, bl, bt)| (l, a.last_used_tick) > (bl, bt)) {
                best_trunk = Some(cand);
            }
            if want_aux && !aux_ok {
                longest_mode_mismatch = longest_mode_mismatch.max(l);
            }
        }

        // 3. Select the restore LENGTH by matched prefix length alone (ties by tick). It may not
        //    read `want_aux` or the anchors' aux flags: PP stages disagree on both (only the
        //    last stage loads the MTP head) while sharing one anchor/len set, and a rank-local
        //    length makes lead and workers prefill the same ids at different positions. Aux is a
        //    decoration on that one length: restore it when the chosen anchor still has it.
        let mut strict_mode_mismatch = false;
        let (chosen, restore_aux, degraded_spec) = match best_trunk {
            Some((si, l, _)) => {
                let (_, aux_ok) = self.anchor_kv_validity(&self.anchors[si]);
                let degraded = want_aux && !aux_ok;
                if degraded && !allow_degraded_aux {
                    strict_mode_mismatch = true;
                    (None, false, false)
                } else {
                    (Some((si, l)), aux_ok, degraded)
                }
            }
            None => (None, false, false),
        };

        let Some((si, l)) = chosen else {
            let report = finalize_report(
                prompt,
                0,
                best_lcp,
                best_slice,
                any_entry,
                strict_mode_mismatch || longest_mode_mismatch > 0,
                longest_kv_evicted > 0,
                false,
            );
            return (None, report);
        };

        let bank_id = match self.anchors[si].backing {
            AnchorBacking::Bank(bi) => Some(bi),
            AnchorBacking::LiveOnly | AnchorBacking::PendingLive | AnchorBacking::Ephemeral => None,
        };

        let live_trunk_ok =
            self.live_kv_tokens.len() >= l && self.live_kv_tokens[..l] == prompt[..l];
        let live_aux_ok = !restore_aux
            || (self.live_aux_kv_tokens.len() >= l
                && self.live_aux_kv_tokens[..l] == prompt[..l]);
        let need_kv_copy = bank_id.is_some() && !(live_trunk_ok && live_aux_ok);

        let plan = RestorePlan {
            anchor_slot: si,
            len: l,
            bank_id,
            need_kv_copy,
            restore_aux,
            is_exact: l == prompt.len(),
        };

        let report = finalize_report(
            prompt,
            l,
            best_lcp,
            best_slice,
            any_entry,
            want_aux && !allow_degraded_aux && longest_mode_mismatch > l,
            longest_kv_evicted > l,
            degraded_spec,
        );
        (Some(plan), report)
    }

    /// Commit metadata after the backend successfully executed `plan`.
    pub fn commit_restore(&mut self, plan: &RestorePlan, prompt: &[u32]) {
        let l = plan.len;
        let tick = self.next_tick();
        if let Some(a) = self.anchors.get_mut(plan.anchor_slot) {
            a.last_used_tick = tick;
        }
        if let Some(bi) = plan.bank_id {
            if let Some(b) = self.banks.get_mut(bi) {
                b.last_used_tick = tick;
                if !b.is_base_bank {
                    self.live_bank_idx = Some(bi);
                } else {
                    self.live_bank_idx = None;
                    self.base_bank_hits = self.base_bank_hits.saturating_add(1);
                }
            }
        } else {
            self.live_bank_idx = None;
        }
        // Also credit `base_bank` when any conversation restore starts with its pinned base prefix.
        if let Some(base_bi) = self.base_bank_id() {
            let bl = self.banks[base_bi].tokens.len();
            if bl > 0 && l >= bl && prompt[..bl] == self.banks[base_bi].tokens[..] {
                self.banks[base_bi].last_used_tick = tick;
                if plan.bank_id != Some(base_bi) {
                    self.base_bank_hits = self.base_bank_hits.saturating_add(1);
                }
            }
        }
        self.live_restored_len = l;

        if self.live_kv_tokens.len() >= l && self.live_kv_tokens[..l] == prompt[..l] {
            self.live_kv_tokens.truncate(l);
        } else {
            self.live_kv_tokens.clear();
            self.live_kv_tokens.extend_from_slice(&prompt[..l]);
        }

        // Mode-decoupling invariant: NEVER blindly clear valid live aux KV!
        if plan.restore_aux {
            if self.live_aux_kv_tokens.len() >= l && self.live_aux_kv_tokens[..l] == prompt[..l] {
                self.live_aux_kv_tokens.truncate(l);
            } else {
                self.live_aux_kv_tokens.clear();
                self.live_aux_kv_tokens.extend_from_slice(&prompt[..l]);
            }
        } else if plan.need_kv_copy {
            // We copied trunk KV from `bank_id`; preserve aux KV up to bank's valid aux_kv_len if matching.
            let valid_aux = plan
                .bank_id
                .and_then(|bi| self.banks.get(bi))
                .map(|b| b.aux_kv_len.min(l))
                .unwrap_or(0);
            if valid_aux > 0
                && self.live_aux_kv_tokens.len() >= valid_aux
                && self.live_aux_kv_tokens[..valid_aux] == prompt[..valid_aux]
            {
                self.live_aux_kv_tokens.truncate(valid_aux);
            } else {
                self.live_aux_kv_tokens.clear();
            }
        } else {
            // Live KV was already in place! Keep whatever prefix of live aux KV still matches `[0..l]`.
            let keep = longest_common_prefix(&self.live_aux_kv_tokens, &prompt[..l]);
            self.live_aux_kv_tokens.truncate(keep);
        }
    }

    /// Plan saving a recurrent anchor (and optional delta KV bank sync) for `tok_hist`.
    ///
    /// Returns `None` if `tok_hist` is too short, live KV doesn't match `tok_hist`,
    /// or `kind == GenEnd` and no lower/equal-priority slot is available.
    pub fn plan_save(
        &mut self,
        tok_hist: &[u32],
        kind: AnchorKind,
        aux_ok: bool,
        session_key: Option<u64>,
        sync_bank: bool,
    ) -> Option<SavePlan> {
        let len = tok_hist.len();
        if len < MIN_ANCHOR_LEN || self.anchors.is_empty() {
            return None;
        }
        if self.live_kv_tokens.len() < len || self.live_kv_tokens[..len] != tok_hist[..len] {
            return None;
        }
        let eff_aux_ok = aux_ok
            && self.live_aux_kv_tokens.len() >= len
            && self.live_aux_kv_tokens[..len] == tok_hist[..len];

        // 1. Plan KV bank sync (if banked or saving `PinnedBase` to the dedicated base bank).
        // Cost- and reuse-aware base-bank admission: a one-off throwaway system prompt
        // (`seen_count == 1`) never clobbers an already-occupied hot `base_bank`; instead it
        // falls back to `Structural` on its conversation bank until repeated use proves it is
        // a real constant base!
        let mut eff_kind = kind;
        let mut admit_to_base_bank = false;
        if kind == AnchorKind::PinnedBase {
            if let Some(bi) = self.base_bank_id() {
                let h = session_key_from_tokens(tok_hist).unwrap_or(0);
                let seen_cnt = self.note_base_seen(h);
                let b = &self.banks[bi];
                let already_covered =
                    b.tokens.len() >= len && b.tokens[..len] == tok_hist[..len];
                let pure_ext = !already_covered
                    && !b.tokens.is_empty()
                    && b.tokens.len() < len
                    && tok_hist[..b.tokens.len()] == b.tokens[..];
                if b.tokens.is_empty() {
                    admit_to_base_bank = true;
                } else if seen_cnt >= 2 {
                    // The one-off guard applies to covering and extending variants too: they
                    // would rewrite the sole pinned anchor's key (and, for an extension, the
                    // resident base bytes) on behalf of a base seen exactly once.
                    let stale = self.tick.saturating_sub(b.last_used_tick) >= 16
                        && len.saturating_mul(2) >= b.tokens.len();
                    if already_covered || pure_ext || seen_cnt >= self.base_bank_hits || stale {
                        admit_to_base_bank = true;
                    } else {
                        eff_kind = AnchorKind::Structural;
                    }
                } else {
                    eff_kind = AnchorKind::Structural;
                }
            } else if self.cfg.max_pinned_bases == 0 {
                // No slot can ever hold a `PinnedBase` anchor, so this save belongs to neither
                // a base bank nor a pinned slot: store it as `Structural` instead of dropping it.
                eff_kind = AnchorKind::Structural;
            }
        }

        let bank_sync: Option<BankSyncPlan> = if admit_to_base_bank {
            let bi = self.base_bank_id().unwrap();
            let b = &self.banks[bi];
            let already_covered = b.tokens.len() >= len && b.tokens[..len] == tok_hist[..len];
            let pure_ext = !already_covered
                && !b.tokens.is_empty()
                && b.tokens.len() < len
                && tok_hist[..b.tokens.len()] == b.tokens[..];
            let sync_from = if already_covered {
                len
            } else if pure_ext {
                b.tokens.len()
            } else {
                0
            };
            let sync_aux_from = if eff_aux_ok {
                if b.aux_kv_len >= len && already_covered {
                    None
                } else {
                    let from = if pure_ext && b.aux_kv_len >= b.tokens.len() {
                        b.tokens.len()
                    } else if already_covered && b.aux_kv_len < len {
                        b.aux_kv_len
                    } else {
                        0
                    };
                    (from < len).then_some(from)
                }
            } else {
                None
            };
            Some(BankSyncPlan {
                bank_id: bi,
                sync_from,
                sync_to: len,
                sync_aux_from,
                is_base_bank: true,
            })
        } else if sync_bank && self.banked() {
            let (bi, sync_from) = self.choose_conv_bank(tok_hist, session_key);
            let b = &self.banks[bi];
            let sync_aux_from = if eff_aux_ok {
                let aux_from = if b.aux_kv_len < sync_from {
                    0
                } else {
                    sync_from
                };
                if aux_from < len {
                    Some(aux_from)
                } else {
                    None
                }
            } else {
                None
            };
            Some(BankSyncPlan {
                bank_id: bi,
                sync_from,
                sync_to: len,
                sync_aux_from,
                is_base_bank: false,
            })
        } else {
            None
        };

        let target_backing = match bank_sync {
            Some(bs) => AnchorBacking::Bank(bs.bank_id),
            None if self.banked() => AnchorBacking::PendingLive,
            None => AnchorBacking::LiveOnly,
        };

        // 2. Choose recurrent anchor slot (respecting priority, session protection, and reusing
        //    any slot on `bank_sync.bank_id` that is about to be invalidated by this save!).
        let anchor_slot =
            self.choose_anchor_slot(target_backing, tok_hist, eff_kind, session_key, bank_sync)?;
        let existing = &self.anchors[anchor_slot];
        let exact_same = existing.backing == target_backing
            && existing.tokens.len() == len
            && existing.tokens[..] == tok_hist[..len];

        let (copy_recurrent, copy_aux, final_has_aux) = if exact_same {
            // Identical token prefix -> recurrent state is identical! Only copy aux if upgrading
            // false -> true. Re-derive the aux claim from the store that actually backs the
            // anchor: a raw `has_aux` can outlive the bank aux bytes it described, and
            // propagating it into `bank.aux_kv_len` would advertise aux that was never DMA'd.
            let backed_aux = match existing.backing {
                AnchorBacking::PendingLive => {
                    existing.has_aux
                        && self.live_aux_kv_tokens.len() >= len
                        && self.live_aux_kv_tokens[..len] == tok_hist[..len]
                }
                _ => self.anchor_kv_validity(existing).1,
            };
            let upgrade_aux = eff_aux_ok && !backed_aux;
            (false, upgrade_aux, backed_aux || eff_aux_ok)
        } else {
            (true, eff_aux_ok, eff_aux_ok)
        };

        Some(SavePlan {
            anchor_slot,
            target_backing,
            bank_sync,
            len,
            copy_recurrent,
            copy_aux,
            final_has_aux,
        })
    }

    /// Plan saving a live-only, non-persistent (`Ephemeral`) anchor for a one-off prompt such as
    /// the shared `state` prefix multi-question `/v1/decisions` and `/v1/systemone` prime.
    ///
    /// The anchor is live-arena backed: no `KvBank` is selected, synced, or evicted, so a one-off
    /// state can never displace a conversation session's warm bank. The slot comes from an empty
    /// or already-ephemeral anchor only; when neither exists this returns `None` and nothing is
    /// evicted (the caller loses per-question reuse, never a chat bank).
    pub fn plan_save_ephemeral(&mut self, tok_hist: &[u32], aux_ok: bool) -> Option<SavePlan> {
        let len = tok_hist.len();
        if len < MIN_ANCHOR_LEN || self.anchors.is_empty() {
            return None;
        }
        if self.live_kv_tokens.len() < len || self.live_kv_tokens[..len] != tok_hist[..len] {
            return None;
        }
        let eff_aux_ok = aux_ok
            && self.live_aux_kv_tokens.len() >= len
            && self.live_aux_kv_tokens[..len] == tok_hist[..len];

        // Prefer an ephemeral slot holding this exact prefix (recurrent state already identical),
        // then any other ephemeral slot (keeps the one-off footprint at a single slot instead of
        // consuming persistent capacity), then any empty slot. Never a Bank/PendingLive/LiveOnly
        // anchor.
        let anchor_slot = self
            .anchors
            .iter()
            .position(|a| {
                a.backing == AnchorBacking::Ephemeral
                    && a.tokens.len() == len
                    && a.tokens[..] == tok_hist[..len]
            })
            .or_else(|| {
                self.anchors
                    .iter()
                    .position(|a| a.backing == AnchorBacking::Ephemeral)
            })
            .or_else(|| self.anchors.iter().position(|a| a.is_empty()))?;
        let existing = &self.anchors[anchor_slot];
        let exact_same = existing.backing == AnchorBacking::Ephemeral
            && existing.tokens.len() == len
            && existing.tokens[..] == tok_hist[..len];
        let (copy_recurrent, copy_aux, final_has_aux) = if exact_same {
            // Same token prefix -> recurrent state identical; only copy aux when upgrading.
            let backed_aux = self.anchor_kv_validity(existing).1;
            let upgrade_aux = eff_aux_ok && !backed_aux;
            (false, upgrade_aux, backed_aux || eff_aux_ok)
        } else {
            (true, eff_aux_ok, eff_aux_ok)
        };

        Some(SavePlan {
            anchor_slot,
            target_backing: AnchorBacking::Ephemeral,
            bank_sync: None,
            len,
            copy_recurrent,
            copy_aux,
            final_has_aux,
        })
    }

    /// Pre-invalidate any bank suffix / anchor slot about to be overwritten by DMA so a
    /// mid-transfer error can never leave a stale key pointing at partially written memory.
    pub fn pre_invalidate_for_save(&mut self, plan: &SavePlan) {
        if let Some(bs) = plan.bank_sync {
            let bi = bs.bank_id;
            // When `bs.sync_from == bs.sync_to`, the bank already covers `[0..len]` (no trunk KV
            // overwritten), so keep any longer prefix and its anchors on `banks[bi]` intact!
            let covering = bs.sync_from == bs.sync_to;
            if !covering && bs.sync_from < self.banks[bi].tokens.len() {
                self.banks[bi].tokens.truncate(bs.sync_from);
                self.banks[bi].aux_kv_len = self.banks[bi].aux_kv_len.min(bs.sync_from);
                for a in &mut self.anchors {
                    if a.backing == AnchorBacking::Bank(bi) && a.tokens.len() > bs.sync_from {
                        a.tokens.clear();
                        a.has_aux = false;
                        a.has_exact_logits = false;
                    }
                }
            }
        }
        if plan.copy_recurrent {
            let a = &mut self.anchors[plan.anchor_slot];
            a.tokens.clear();
            a.has_aux = false;
            a.has_exact_logits = false;
        }
    }

    /// Commit metadata after the backend successfully executed `plan`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_save(
        &mut self,
        plan: &SavePlan,
        tok_hist: &[u32],
        kind: AnchorKind,
        session_key: Option<u64>,
        is_prompt_end: bool,
        has_exact_logits: bool,
    ) {
        let len = plan.len;
        let tick = self.next_tick();

        if let Some(bs) = plan.bank_sync {
            let bi = bs.bank_id;
            let bank = &mut self.banks[bi];
            let covering = bs.sync_from == len
                && bank.tokens.len() >= len
                && bank.tokens[..len] == tok_hist[..len];
            if !covering {
                if bank.tokens.len() > bs.sync_from {
                    bank.tokens.truncate(bs.sync_from);
                }
                if bank.tokens.len() == bs.sync_from {
                    bank.tokens.extend_from_slice(&tok_hist[bs.sync_from..len]);
                } else {
                    bank.tokens.clear();
                    bank.tokens.extend_from_slice(&tok_hist[..len]);
                }
            }
            // `bank.aux_kv_len` records aux bytes a real aux DMA (or the untouched resident
            // bank) actually holds; the anchor's `final_has_aux` claim never authorizes bytes
            // the bank does not have.
            if bs.sync_aux_from.is_some() {
                bank.aux_kv_len = bank.aux_kv_len.max(len);
            } else if !covering {
                bank.aux_kv_len = bank.aux_kv_len.min(bs.sync_from);
            }
            if !covering && (is_prompt_end || bs.sync_from == 0) {
                bank.last_prompt_len = len;
            }
            // A covering save copies zero bytes, so it must not re-tag the resident bank's
            // owner: `choose_conv_bank` arm (b) keys in-place updates on `b.session_key`.
            // Evicting from `sync_from == 0` with `session_key == None` clears the old tenant's key.
            if !covering && (bs.sync_from == 0 || session_key.is_some()) {
                bank.session_key = session_key;
            }
            bank.last_used_tick = tick;

            if bs.is_base_bank {
                if bs.sync_from == 0 {
                    self.base_bank_hits = 1;
                } else {
                    self.base_bank_hits = self.base_bank_hits.saturating_add(1);
                }
            } else {
                self.live_bank_idx = Some(bi);
                self.live_restored_len = len;
                let bank_aux_kv_len = self.banks[bi].aux_kv_len;
                // Bind any mid-prefill `PendingLive` anchors from this request directly to `Bank(bi)`.
                for a in &mut self.anchors {
                    if a.backing == AnchorBacking::PendingLive {
                        let al = a.tokens.len();
                        if al > 0 && al <= len && tok_hist[..al] == a.tokens[..] {
                            a.backing = AnchorBacking::Bank(bi);
                            // The bank may hold aux for less than `al` after a trunk-only sync,
                            // so the anchor's aux claim cannot outlive the bytes behind it.
                            a.has_aux = a.has_aux && bank_aux_kv_len >= al;
                        } else {
                            a.tokens.clear();
                            a.has_aux = false;
                            a.has_exact_logits = false;
                            a.backing = AnchorBacking::LiveOnly;
                        }
                    }
                }
            }
        }

        // If `kind == PinnedBase` was NOT admitted to `base_bank`, store it as `Structural` so it
        // does not take up a `PinnedBase` protection slot on a churnable conversation bank. The
        // same demotion applies when the pool has no pinned capacity at all (mirroring
        // `plan_save`), otherwise the commit would pin an anchor no `PinnedBase` save may own.
        let effective_commit_kind = if kind == AnchorKind::PinnedBase
            && !matches!(plan.bank_sync, Some(bs) if bs.is_base_bank)
            && (self.base_bank_id().is_some() || self.cfg.max_pinned_bases == 0)
        {
            AnchorKind::Structural
        } else {
            kind
        };
        let a = &mut self.anchors[plan.anchor_slot];
        let upgraded_kind = if !a.tokens.is_empty() && a.tokens[..] == tok_hist[..len] {
            a.kind.max(effective_commit_kind)
        } else {
            effective_commit_kind
        };
        a.backing = plan.target_backing;
        if a.tokens.len() != len || a.tokens[..] != tok_hist[..len] {
            a.tokens.clear();
            a.tokens.extend_from_slice(&tok_hist[..len]);
        }
        a.kind = upgraded_kind;
        a.has_aux = plan.final_has_aux;
        a.has_exact_logits = a.has_exact_logits || has_exact_logits;
        // Shared `PinnedBase` anchors are cross-session; an ephemeral anchor is one-off and never
        // session-owned. Leaving a session_key on either would let a stranger's anchor inherit
        // `is_session_tip` protection.
        if plan.target_backing == AnchorBacking::Ephemeral || upgraded_kind == AnchorKind::PinnedBase {
            a.session_key = None;
        } else {
            // Unconditional: a `None` incoming key must clear the evicted anchor's stale tag,
            // otherwise the reused slot keeps protecting a tenant that no longer owns it.
            a.session_key = session_key;
        }
        a.last_used_tick = tick;
    }

    fn choose_conv_bank(&self, tok_hist: &[u32], session_key: Option<u64>) -> (usize, usize) {
        let len = tok_hist.len();
        let conv_banks = &self.banks[..self.cfg.n_conv_banks];

        // (0) Already covered by an existing conversation bank (`b.tokens` starts with `tok_hist`):
        //     0 bytes copied, 0 extra banks consumed, 0 evictions!
        if let Some((bi, _)) = conv_banks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.tokens.len() >= len && b.tokens[..len] == tok_hist[..len])
            .max_by_key(|(_, b)| (b.tokens.len(), b.last_used_tick))
        {
            return (bi, len);
        }

        // (a) Pure extension of an existing conversation bank (`tok_hist` starts with `b.tokens`).
        if let Some((bi, b)) = conv_banks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                !b.tokens.is_empty()
                    && b.tokens.len() <= len
                    && tok_hist[..b.tokens.len()] == b.tokens[..]
            })
            .max_by_key(|(_, b)| (b.tokens.len(), b.last_used_tick))
        {
            return (bi, b.tokens.len());
        }

        // (b) Same conversation continuing from its latest turn's prompt-end OR pre-generation-prompt
        //     boundary (within 32 tokens of `last_prompt_len`, e.g. Inkling's 7-token effort=0 tail
        //     or Qwen4's 3-token `<|im_start|>assistant\n<think>` tail, or a re-serialized reply):
        //     update the active bank in place from `r` instead of allocating a new bank and evicting
        //     another conversation!
        if let Some(bi) = self.live_bank_idx.filter(|&bi| {
            bi < self.cfg.n_conv_banks && {
                let r = self.live_restored_len;
                let b = &conv_banks[bi];
                let near_latest_prompt = r <= b.last_prompt_len
                    && b.last_prompt_len.saturating_sub(r) <= 32;
                let same_sess_tail = session_key.is_some()
                    && b.session_key == session_key
                    && b.tokens.len().saturating_sub(r) <= 256;
                r >= MIN_ANCHOR_LEN
                    && r <= len
                    && (near_latest_prompt || same_sess_tail)
                    && b.tokens.len() >= r
                    && tok_hist[..r] == b.tokens[..r]
            }
        }) {
            return (bi, self.live_restored_len);
        }

        // (c) Empty bank available.
        if let Some(bi) = conv_banks.iter().position(|b| b.tokens.is_empty()) {
            return (bi, 0);
        }

        // (d) Reclaim a conversation bank. A bank owned by the incoming `session_key` outranks
        //     the plain LRU fallback, including when it is `live_bank_idx`: reclaiming the
        //     caller's own bank costs one cold re-prefill, evicting a bystander's warm bank
        //     costs the bystander's whole history.
        let session_match =
            |b: &KvBankMeta| session_key.is_some() && b.session_key == session_key;
        conv_banks
            .iter()
            .enumerate()
            .min_by_key(|(i, b)| {
                (
                    !session_match(b),
                    Some(*i) == self.live_bank_idx,
                    b.last_used_tick,
                )
            })
            .map(|(i, _)| (i, 0))
            .unwrap_or((0, 0))
    }

    fn choose_anchor_slot(
        &self,
        target_backing: AnchorBacking,
        tok_hist: &[u32],
        kind: AnchorKind,
        session_key: Option<u64>,
        bank_sync: Option<BankSyncPlan>,
    ) -> Option<usize> {
        let len = tok_hist.len();

        // 1. Exact match in same backing: reuse in place.
        if let Some(i) = self.anchors.iter().position(|a| {
            a.backing == target_backing && a.tokens.len() == len && a.tokens[..] == tok_hist[..len]
        }) {
            return Some(i);
        }

        // 2. If `PinnedBase` exceeds `max_pinned_bases`, replace the cheapest victim: an ephemeral
        //    (one-off, disposable) slot when one exists, else the LRU `PinnedBase`.
        if kind == AnchorKind::PinnedBase {
            if self.cfg.max_pinned_bases == 0 {
                return None;
            }
            let pinned_count = self
                .anchors
                .iter()
                .filter(|a| !a.is_empty() && a.kind == AnchorKind::PinnedBase)
                .count();
            if pinned_count >= self.cfg.max_pinned_bases {
                if let Some(i) = self
                    .anchors
                    .iter()
                    .position(|a| !a.is_empty() && a.backing == AnchorBacking::Ephemeral)
                {
                    return Some(i);
                }
                return self
                    .anchors
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| !a.is_empty() && a.kind == AnchorKind::PinnedBase)
                    .min_by_key(|(_, a)| a.last_used_tick)
                    .map(|(i, _)| i);
            }
        }

        // 3. Free empty slot.
        if let Some(i) = self.anchors.iter().position(|a| a.is_empty()) {
            return Some(i);
        }

        // 3b. Reuse a doomed slot on the bank about to be overwritten (`pre_invalidate_for_save`
        //     will clear it anyway!), avoiding needless eviction of live or PendingLive anchors.
        if let Some(bs) = bank_sync {
            if bs.sync_from < bs.sync_to {
                if let Some(i) = self.anchors.iter().position(|a| {
                    !a.is_empty()
                        && a.backing == AnchorBacking::Bank(bs.bank_id)
                        && a.tokens.len() > bs.sync_from
                }) {
                    return Some(i);
                }
            }
        }

        // 3c. Prefer a `PendingLive` slot that this save's binding loop is guaranteed to clear
        //     (its tokens are not a prefix of the incoming `tok_hist`): reusing it costs no live
        //     anchor. The binding loop runs for every non-base conv-bank sync regardless of
        //     whether any bytes are DMA'd, so this covers the covering case (`sync_from ==
        //     sync_to`) too. No `eligible` kind filter applies: the slot is wiped either way, so
        //     reusing it is strictly better than evicting a restorable anchor.
        if let Some(bs) = bank_sync {
            if !bs.is_base_bank {
                if let Some(i) = self.anchors.iter().position(|a| {
                    !a.is_empty()
                        && a.backing == AnchorBacking::PendingLive
                        && {
                            let al = a.tokens.len();
                            al > len || tok_hist[..al] != a.tokens[..]
                        }
                }) {
                    return Some(i);
                }
            }
        }

        // 3d. Reclaim an ephemeral (one-off, non-persistent) slot before evicting any persistent
        //     anchor. Its KV never entered a bank, so reclaiming it costs no conversation history.
        if let Some(i) = self
            .anchors
            .iter()
            .position(|a| !a.is_empty() && a.backing == AnchorBacking::Ephemeral)
        {
            return Some(i);
        }

        // 4. Compute per-bank anchor counts and per-session tip slots so eviction protects
        //    each bank's sole anchor and each active session's newest tip when alternatives exist.
        let mut bank_counts = vec![0usize; self.banks.len()];
        for a in &self.anchors {
            if !a.is_empty() {
                if let AnchorBacking::Bank(bi) = a.backing {
                    if let Some(c) = bank_counts.get_mut(bi) {
                        *c += 1;
                    }
                }
            }
        }

        let is_session_tip = |idx: usize, a: &AnchorMeta| -> bool {
            if a.kind == AnchorKind::PinnedBase {
                return false;
            }
            let Some(sk) = a.session_key else {
                return false;
            };
            // Don't protect the incoming session's own old tip against its newer anchor.
            if Some(sk) == session_key {
                return false;
            }
            !self.anchors.iter().enumerate().any(|(j, other)| {
                j != idx
                    && !other.is_empty()
                    && other.kind != AnchorKind::PinnedBase
                    && other.session_key == Some(sk)
                    // Only a newer anchor of at least this priority retires it as the session's
                    // tip: an opportunistic `GenEnd` (or interior `Periodic`) appended to the
                    // same turn must never demote the session's `PromptEnd` tip.
                    && other.kind >= a.kind
                    && other.last_used_tick > a.last_used_tick
            })
        };

        let eligible = |a: &AnchorMeta| -> bool {
            // An ephemeral anchor is disposable: any save may reclaim it regardless of its kind.
            if a.backing == AnchorBacking::Ephemeral {
                return true;
            }
            if a.kind == AnchorKind::PinnedBase && kind != AnchorKind::PinnedBase {
                return false;
            }
            // A save may never evict a strictly higher-priority resident anchor (GenEnd vs
            // Periodic..PinnedBase, Structural vs PromptEnd, ...).
            if a.kind > kind {
                return false;
            }
            true
        };

        let is_sole_bank_anchor = |a: &AnchorMeta| -> bool {
            matches!(a.backing, AnchorBacking::Bank(bi) if bank_counts.get(bi).copied().unwrap_or(0) <= 1)
        };

        // Eviction ranking (smallest key is evicted first):
        //   0. An ephemeral (one-off) anchor outranks every persistent anchor as a victim.
        //   1. Never evict sole anchor of an active bank if a multi-anchor victim exists.
        //   2. Never evict another session's sole/tip anchor if a non-tip victim exists.
        //   3. Prefer lower `AnchorKind` (GenEnd < Periodic < PromptEnd < Structural < PinnedBase).
        //   4. Oldest `last_used_tick`.
        self.anchors
            .iter()
            .enumerate()
            .filter(|(_, a)| eligible(a))
            .min_by_key(|&(i, a)| {
                (
                    a.backing != AnchorBacking::Ephemeral,
                    is_sole_bank_anchor(a),
                    is_session_tip(i, a),
                    a.kind,
                    a.last_used_tick,
                )
            })
            .map(|(i, _)| i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_snapshot_disable_sentinels() {
        for value in ["", "   ", "off", "OFF", "false", "none", "0", " FaLsE "] {
            assert!(kv_snapshot_disabled(value), "{value:?}");
        }
        for value in ["foo.kv", "./off", "/tmp/0", " snapshots/model.kv "] {
            assert!(!kv_snapshot_disabled(value), "{value:?}");
        }
    }

    #[test]
    fn kv_snapshot_file_distinguishes_sanitized_model_ids() {
        let dir = std::path::Path::new("snapshots");
        let paths = ["a:b", "a/b", "a_b"].map(|id| kv_snapshot_file(dir, id));
        assert!(paths[0] != paths[1] && paths[0] != paths[2] && paths[1] != paths[2]);
        for (id, path) in ["a:b", "a/b", "a_b"].into_iter().zip(paths) {
            assert_eq!(
                path,
                dir.join(format!("a_b-{:016x}.kv", fnv1a64(id.as_bytes())))
            );
        }
    }

    #[test]
    fn park_lease_release_spares_the_overlapping_park() {
        // Two checkpoints of one overlapping conversation: the earlier park's tokens are a
        // prefix of the later writer's prompt, the exact shape the prefix scan matched on.
        let mut early = ParkPin::default();
        let mut late = ParkPin::default();
        let lease_early = early.pin();
        let lease_late = late.pin();
        assert!(early.held() && late.held());
        drop(lease_early);
        assert!(!early.held(), "the released writer's own park must free");
        assert!(late.held(), "an overlapping park must survive the other writer's release");
        drop(lease_late);
        assert!(!late.held());
    }

    #[test]
    fn park_lease_identical_parks_share_one_pin() {
        // Two queued writers parked the very same generation: the shared checkpoint stays
        // pinned until both leases are gone.
        let mut slot = ParkPin::default();
        let first = slot.pin();
        let second = slot.pin();
        drop(second);
        assert!(slot.held(), "the original writer still holds the shared park");
        drop(first);
        assert!(!slot.held());
    }

    #[test]
    fn park_lease_abandonment_and_invalidation_free_the_pin() {
        // A writer dropped with its request, without any release call, frees the pin at once.
        let mut slot = ParkPin::default();
        let lease = slot.pin();
        assert!(slot.held());
        drop(lease);
        assert!(!slot.held(), "an abandoned park must free with its request");
        // Engine invalidation (anchor replaced, bank overwritten, full reset) clears the
        // checkpoint's half outright; a stale lease released afterwards must not re-pin it.
        let stale = slot.pin();
        slot = ParkPin::default();
        assert!(!slot.held());
        let again = slot.pin();
        drop(stale);
        assert!(slot.held(), "a stale lease must not free a replacement");
        drop(again);
        assert!(!slot.held());
    }

    fn seq(start: u32, len: usize) -> Vec<u32> {
        (start..start + len as u32).collect()
    }

    #[test]
    fn gen_end_never_evicts_prompt_end_or_pinned_base() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::unbanked(2));
        let base = seq(1, 32);
        idx.record_live_written(0, &base, true);
        let p_base = idx
            .plan_save(&base, AnchorKind::PinnedBase, true, Some(1), false)
            .expect("save pinned base");
        idx.commit_save(&p_base, &base, AnchorKind::PinnedBase, Some(1), false, false);

        let mut prompt1 = base.clone();
        prompt1.extend(seq(100, 32));
        idx.record_live_written(32, &prompt1[32..], true);
        let p_pe = idx
            .plan_save(&prompt1, AnchorKind::PromptEnd, true, Some(1), false)
            .expect("save prompt end");
        idx.commit_save(&p_pe, &prompt1, AnchorKind::PromptEnd, Some(1), true, false);

        // Now all 2 slots hold PinnedBase + PromptEnd. GenEnd must be skipped rather than evicting either.
        let mut gen1 = prompt1.clone();
        gen1.extend(seq(200, 16));
        idx.record_live_written(64, &gen1[64..], true);
        assert!(
            idx.plan_save(&gen1, AnchorKind::GenEnd, true, Some(1), false)
                .is_none(),
            "GenEnd must never evict PinnedBase or PromptEnd"
        );
    }

    #[test]
    fn need_aux_false_never_wipes_live_aux_kv() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::unbanked(4));
        let prompt1 = seq(1, 64);
        idx.record_live_written(0, &prompt1, true);
        let plan = idx
            .plan_save(&prompt1, AnchorKind::PromptEnd, true, None, false)
            .unwrap();
        idx.commit_save(&plan, &prompt1, AnchorKind::PromptEnd, None, true, false);

        // /v1/decisions runs with want_aux = false on an extension of prompt1.
        let mut dec_prompt = prompt1.clone();
        dec_prompt.extend(seq(1000, 16));
        let (r_dec, rep_dec) = idx.plan_restore(&dec_prompt, false, true, false);
        let r_dec = r_dec.expect("decisions hits prompt1");
        assert_eq!(r_dec.len, 64);
        assert_eq!(rep_dec.reason, MissReason::PrefixHit);
        idx.commit_restore(&r_dec, &dec_prompt);
        // Suffix written without aux.
        idx.record_live_written(64, &dec_prompt[64..], false);
        assert_eq!(idx.live_aux_kv_tokens().len(), 64);

        // Next MTP chat turn with want_aux = true MUST still hit prompt1 with full aux!
        let mut chat2 = prompt1.clone();
        chat2.extend(seq(2000, 24));
        let (r_chat, rep_chat) = idx.plan_restore(&chat2, true, true, false);
        let r_chat = r_chat.expect("MTP chat still hits prompt1 after /v1/decisions");
        assert_eq!(r_chat.len, 64);
        assert!(r_chat.restore_aux);
        assert!(!rep_chat.degraded_spec);
    }

    #[test]
    fn graceful_spec_degradation_takes_long_trunk_hit() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 6));
        let prompt1 = seq(1, 512);
        idx.record_live_written(0, &prompt1, false); // trunk-only!
        let sp = idx
            .plan_save(&prompt1, AnchorKind::PromptEnd, false, Some(7), true)
            .unwrap();
        idx.commit_save(&sp, &prompt1, AnchorKind::PromptEnd, Some(7), true, false);

        let mut prompt2 = prompt1.clone();
        prompt2.extend(seq(1000, 32));

        // Disallowing degradation reports ModeMismatch cleanly.
        let (r_strict, rep_strict) = idx.plan_restore(&prompt2, true, false, false);
        assert!(r_strict.is_none());
        assert_eq!(rep_strict.reason, MissReason::ModeMismatch);
        assert_eq!(rep_strict.best_lcp_tokens, 512);

        // Allowing degradation restores all 512 trunk tokens with degraded_spec = true.
        let (r_deg, rep_deg) = idx.plan_restore(&prompt2, true, true, false);
        let r_deg = r_deg.expect("degraded hit");
        assert_eq!(r_deg.len, 512);
        assert!(!r_deg.restore_aux);
        assert!(rep_deg.degraded_spec);
        assert_eq!(rep_deg.reason, MissReason::PrefixHit);
    }

    /// PP stages disagree on `want_aux` (only the last stage loads the MTP head), yet every
    /// stage must restore the same length or they prefill the same ids at different positions.
    #[test]
    fn restored_len_ignores_want_aux_flag() {
        // Short aux-valid anchor (64) under a longer trunk-only anchor (96): the old policy
        // traded 32 tokens for aux when `want_aux` was set, splitting lead and worker.
        let mut idx = PrefixCacheIndex::new(CacheConfig::unbanked(4));
        let p_short = seq(1, 64);
        idx.record_live_written(0, &p_short, true);
        let sp_short = idx
            .plan_save(&p_short, AnchorKind::PromptEnd, true, None, false)
            .unwrap();
        idx.commit_save(&sp_short, &p_short, AnchorKind::PromptEnd, None, true, false);

        let p_long = seq(1, 96);
        idx.record_live_written(64, &p_long[64..], false); // trunk-only extension
        let sp_long = idx
            .plan_save(&p_long, AnchorKind::PromptEnd, false, None, false)
            .unwrap();
        idx.commit_save(&sp_long, &p_long, AnchorKind::PromptEnd, None, true, false);

        let mut prompt = p_long.clone();
        prompt.extend(seq(1000, 24));

        let (r_aux, rep_aux) = idx.plan_restore(&prompt, true, true, false);
        let r_aux = r_aux.expect("degraded hit");
        let (r_plain, _) = idx.plan_restore(&prompt, false, true, false);
        let r_plain = r_plain.expect("trunk hit");

        assert_eq!(r_aux.len, 96, "want_aux must not shorten the restored prefix");
        assert_eq!(r_plain.len, r_aux.len);
        assert_eq!(r_plain.anchor_slot, r_aux.anchor_slot);
        assert!(!r_aux.restore_aux);
        assert!(rep_aux.degraded_spec);
    }

    /// Same cache state, anchors differing only in `has_aux`: the restored length must not move.
    #[test]
    fn restored_len_ignores_anchor_aux_flags() {
        let build = |aux_valid: bool| {
            let mut idx = PrefixCacheIndex::new(CacheConfig::unbanked(4));
            let p_short = seq(1, 64);
            idx.record_live_written(0, &p_short, aux_valid);
            let sp_short = idx
                .plan_save(&p_short, AnchorKind::PromptEnd, aux_valid, None, false)
                .unwrap();
            idx.commit_save(&sp_short, &p_short, AnchorKind::PromptEnd, None, true, false);

            let p_long = seq(1, 96);
            idx.record_live_written(64, &p_long[64..], aux_valid);
            let sp_long = idx
                .plan_save(&p_long, AnchorKind::PromptEnd, aux_valid, None, false)
                .unwrap();
            idx.commit_save(&sp_long, &p_long, AnchorKind::PromptEnd, None, true, false);
            idx
        };
        let aux_idx = build(true);
        let plain_idx = build(false);

        let mut prompt = seq(1, 96);
        prompt.extend(seq(1000, 24));

        let (a_aux, _) = aux_idx.plan_restore(&prompt, true, true, false);
        let (a_plain, _) = aux_idx.plan_restore(&prompt, false, true, false);
        let (b_aux, _) = plain_idx.plan_restore(&prompt, true, true, false);
        let (b_plain, _) = plain_idx.plan_restore(&prompt, false, true, false);

        let len = |r: Option<RestorePlan>| r.expect("hit").len;
        assert_eq!(len(a_aux), 96);
        assert_eq!(len(a_aux), len(a_plain));
        assert_eq!(len(b_aux), len(a_aux));
        assert_eq!(len(b_plain), len(a_aux));
    }

    #[test]
    fn dedicated_base_bank_survives_compaction_and_multi_session_churn() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 8));
        let sys_tools = seq(1, 128);

        // Session A: prefill sys_tools + turn 1.
        let mut s_a = sys_tools.clone();
        s_a.extend(seq(500, 128));
        idx.record_live_written(0, &sys_tools, true);
        let p_base = idx
            .plan_save(&sys_tools, AnchorKind::PinnedBase, true, Some(1), false)
            .unwrap();
        assert!(p_base.bank_sync.unwrap().is_base_bank);
        idx.pre_invalidate_for_save(&p_base);
        idx.commit_save(&p_base, &sys_tools, AnchorKind::PinnedBase, Some(1), false, false);

        idx.record_live_written(128, &s_a[128..], true);
        let p_a = idx
            .plan_save(&s_a, AnchorKind::PromptEnd, true, Some(1), true)
            .unwrap();
        idx.pre_invalidate_for_save(&p_a);
        idx.commit_save(&p_a, &s_a, AnchorKind::PromptEnd, Some(1), true, false);

        // Two totally unrelated conversations churn BOTH conversation banks.
        for (sess, start) in [(2u64, 5000u32), (3u64, 9000u32)] {
            idx.on_live_reset();
            let other = seq(start, 200);
            idx.record_live_written(0, &other, true);
            let p_o = idx
                .plan_save(&other, AnchorKind::PromptEnd, true, Some(sess), true)
                .unwrap();
            idx.pre_invalidate_for_save(&p_o);
            idx.commit_save(&p_o, &other, AnchorKind::PromptEnd, Some(sess), true, false);
        }

        // Session A compacts (drops turn 1, keeps sys_tools + summary).
        let mut s_a_compact = sys_tools.clone();
        s_a_compact.extend(seq(7777, 64));
        let (r, rep) = idx.plan_restore(&s_a_compact, true, true, false);
        let r = r.expect("pinned base survived full conversation-bank churn");
        assert_eq!(r.len, 128);
        assert_eq!(r.bank_id, idx.base_bank_id());
        assert!(r.need_kv_copy);
        assert!(r.restore_aux);
        assert_eq!(rep.reason, MissReason::PrefixHit);
    }

    #[test]
    fn recency_biased_plan_anchors_exact_base_and_denser_tip() {
        let hints = PromptHints {
            base_end: Some(7_400),
            breakpoints: vec![39_100],
            ..Default::default()
        };
        let targets = hints.plan_prefill_anchors(40_000, 0, 1, 2_048, 8);
        assert!(targets.contains(&(7_400, AnchorKind::PinnedBase)));
        assert!(targets.contains(&(39_100, AnchorKind::Structural)));
        // Must be strictly ascending and inside (0, 40_000).
        for w in targets.windows(2) {
            assert!(w[0].0 < w[1].0);
        }
        assert!(targets.iter().all(|&(p, _)| p > 0 && p < 40_000));
        // Should have periodic anchors near tip (e.g. ~35904, ~31808, ~23616) and deep history (~16384).
        let periodic: Vec<usize> = targets
            .iter()
            .filter(|&&(_, k)| k == AnchorKind::Periodic)
            .map(|&(p, _)| p)
            .collect();
        assert!(periodic.len() >= 3, "expected >=3 periodic anchors, got {periodic:?}");
    }

    #[test]
    fn attribution_pinpoints_exact_divergence_and_anchor_gap() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, false, 4));
        let prompt1 = seq(1, 200);
        idx.record_live_written(0, &prompt1, true);
        let sp = idx
            .plan_save(&prompt1, AnchorKind::PromptEnd, true, None, true)
            .unwrap();
        idx.commit_save(&sp, &prompt1, AnchorKind::PromptEnd, None, true, false);

        // Mutate token 120: no anchor exists at <=120, so restored=0, best_lcp=120 -> AnchorGap!
        let mut mutated = prompt1.clone();
        mutated[120] = 99_999;
        let (r, rep) = idx.plan_restore(&mutated, true, true, false);
        assert!(r.is_none());
        assert_eq!(rep.reason, MissReason::AnchorGap);
        assert_eq!(rep.best_lcp_tokens, 120);
        assert_eq!(rep.first_diff_pos, Some(120));
        assert!(rep.cached_diff_tokens.contains(&121)); // token at pos 120 is 1 + 120 = 121
        assert!(rep.incoming_diff_tokens.contains(&99_999));
    }

    #[test]
    fn exact_match_skips_recurrent_copy_and_never_downgrades_aux() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, false, 4));
        let prompt = seq(1, 64);
        idx.record_live_written(0, &prompt, true);
        let sp1 = idx
            .plan_save(&prompt, AnchorKind::PromptEnd, true, Some(1), true)
            .unwrap();
        assert!(sp1.copy_recurrent);
        assert!(sp1.copy_aux);
        assert!(sp1.final_has_aux);
        idx.commit_save(&sp1, &prompt, AnchorKind::PromptEnd, Some(1), true, false);

        // Re-saving exact same tokens without aux must NOT overwrite recurrent state or clear has_aux!
        let sp2 = idx
            .plan_save(&prompt, AnchorKind::PromptEnd, false, Some(1), true)
            .unwrap();
        assert_eq!(sp2.anchor_slot, sp1.anchor_slot);
        assert!(!sp2.copy_recurrent);
        assert!(!sp2.copy_aux);
        assert!(sp2.final_has_aux);
        assert_eq!(sp2.bank_sync.unwrap().sync_from, 64);
    }

    #[test]
    fn reserialized_reply_overwrites_same_bank_in_place_and_binds_pending_anchors() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, false, 6));
        let turn1_prompt = seq(1, 100);
        idx.record_live_written(0, &turn1_prompt[..50], true);
        let p_mid = idx
            .plan_save(&turn1_prompt[..50], AnchorKind::Periodic, true, Some(10), false)
            .unwrap();
        assert_eq!(p_mid.target_backing, AnchorBacking::PendingLive);
        idx.commit_save(&p_mid, &turn1_prompt[..50], AnchorKind::Periodic, Some(10), false, false);

        idx.record_live_written(50, &turn1_prompt[50..], true);
        let p_end = idx
            .plan_save(&turn1_prompt, AnchorKind::PromptEnd, true, Some(10), true)
            .unwrap();
        let bi = p_end.bank_sync.unwrap().bank_id;
        idx.commit_save(&p_end, &turn1_prompt, AnchorKind::PromptEnd, Some(10), true, false);
        // Mid-prefill PendingLive anchor is now bound to Bank(bi)!
        assert_eq!(idx.anchors()[p_mid.anchor_slot].backing, AnchorBacking::Bank(bi));

        // Turn 1 generation produces tokens [1000..1020]
        let mut turn1_gen = turn1_prompt.clone();
        turn1_gen.extend(seq(1000, 20));
        idx.record_live_written(100, &turn1_gen[100..], true);
        let p_gen = idx
            .plan_save(&turn1_gen, AnchorKind::GenEnd, true, Some(10), true)
            .unwrap();
        assert_eq!(p_gen.bank_sync.unwrap().bank_id, bi);
        assert_eq!(p_gen.bank_sync.unwrap().sync_from, 100);
        idx.commit_save(&p_gen, &turn1_gen, AnchorKind::GenEnd, Some(10), false, false);

        // Turn 2 client re-serializes assistant reply differently ([2000..2020]) + user msg ([3000..3020]):
        // Restores PromptEnd (len 100, zero KV copy!) and overwrites Bank(bi) from sync_from = 100!
        let mut turn2 = turn1_prompt.clone();
        turn2.extend(seq(2000, 20));
        turn2.extend(seq(3000, 20));
        let (r2, _) = idx.plan_restore(&turn2, true, true, false);
        let r2 = r2.unwrap();
        assert_eq!(r2.len, 100);
        assert!(!r2.need_kv_copy);
        idx.commit_restore(&r2, &turn2);
        idx.record_live_written(100, &turn2[100..], true);
        let p_t2 = idx
            .plan_save(&turn2, AnchorKind::PromptEnd, true, Some(10), true)
            .unwrap();
        assert_eq!(p_t2.bank_sync.unwrap().bank_id, bi);
        assert_eq!(p_t2.bank_sync.unwrap().sync_from, 100);
    }

    #[test]
    fn multi_session_eviction_protects_other_session_tip() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, false, 4));
        // Session B stores one PromptEnd tip on bank 0.
        let sb = seq(500, 64);
        idx.record_live_written(0, &sb, true);
        let pb = idx
            .plan_save(&sb, AnchorKind::PromptEnd, true, Some(2), true)
            .unwrap();
        idx.commit_save(&pb, &sb, AnchorKind::PromptEnd, Some(2), true, false);

        // Session A fills remaining 3 slots with Periodic + Periodic + PromptEnd on bank 1.
        idx.on_live_reset();
        let sa = seq(1, 200);
        for &(cut, kind, sync) in &[
            (40usize, AnchorKind::Periodic, false),
            (80usize, AnchorKind::Periodic, false),
            (120usize, AnchorKind::PromptEnd, true),
        ] {
            let prev = idx.live_kv_tokens().len();
            idx.record_live_written(prev, &sa[prev..cut], true);
            let p = idx.plan_save(&sa[..cut], kind, true, Some(1), sync).unwrap();
            idx.commit_save(&p, &sa[..cut], kind, Some(1), sync, false);
        }

        // Session A adds another PromptEnd at 200 -> must evict Session A's Periodic slot, NOT Session B's tip!
        idx.record_live_written(120, &sa[120..200], true);
        let p_new = idx
            .plan_save(&sa, AnchorKind::PromptEnd, true, Some(1), true)
            .unwrap();
        assert_ne!(p_new.anchor_slot, pb.anchor_slot, "must not evict Session B's sole tip");
    }

    #[test]
    fn one_off_throwaway_bases_never_clobber_hot_pinned_base() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 8));
        let main_base = seq(1, 256);

        // Main harness installs its base into the dedicated base bank.
        idx.record_live_written(0, &main_base, true);
        let p_main = idx
            .plan_save(&main_base, AnchorKind::PinnedBase, true, Some(1), false)
            .unwrap();
        assert!(p_main.bank_sync.unwrap().is_base_bank);
        idx.pre_invalidate_for_save(&p_main);
        idx.commit_save(&p_main, &main_base, AnchorKind::PinnedBase, Some(1), false, false);

        // 3 one-off throwaway requests each with their own tiny system prompt + user turn.
        for i in 0..3u32 {
            idx.on_live_reset();
            let tiny_sys = seq(5000 + i * 100, 32);
            idx.record_live_written(0, &tiny_sys, true);
            let p_tiny = idx
                .plan_save(&tiny_sys, AnchorKind::PinnedBase, true, Some(10 + i as u64), false)
                .unwrap();
            // Must NOT overwrite the dedicated base bank!
            assert!(
                p_tiny.bank_sync.is_none(),
                "one-off base #{i} must not clobber occupied base bank"
            );
            idx.pre_invalidate_for_save(&p_tiny);
            idx.commit_save(&p_tiny, &tiny_sys, AnchorKind::PinnedBase, Some(10 + i as u64), false, false);

            let mut full = tiny_sys.clone();
            full.extend(seq(9000 + i * 100, 32));
            idx.record_live_written(32, &full[32..], true);
            let p_end = idx
                .plan_save(&full, AnchorKind::PromptEnd, true, Some(10 + i as u64), true)
                .unwrap();
            idx.pre_invalidate_for_save(&p_end);
            idx.commit_save(&p_end, &full, AnchorKind::PromptEnd, Some(10 + i as u64), true, false);
        }

        // Compacted main harness request MUST STILL hit `main_base` from the dedicated base bank!
        let mut compacted = main_base.clone();
        compacted.extend(seq(77_777, 40));
        let (r, rep) = idx.plan_restore(&compacted, true, true, false);
        let r = r.expect("main_base must survive 3 throwaway system prompts");
        assert_eq!(r.len, 256);
        assert_eq!(r.bank_id, idx.base_bank_id());
        assert_eq!(rep.reason, MissReason::PrefixHit);
    }

    #[test]
    fn pre_gen_prompt_turn2_updates_same_bank_without_evicting_other_session() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 8));
        // Session A occupies bank 0.
        let sa = seq(1, 120);
        idx.record_live_written(0, &sa, true);
        let pa = idx.plan_save(&sa, AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        idx.pre_invalidate_for_save(&pa);
        idx.commit_save(&pa, &sa, AnchorKind::PromptEnd, Some(1), true, false);
        let bank_a = pa.bank_sync.unwrap().bank_id;

        // Session B Turn 1 saves Structural pre_gen_prompt at 100 and PromptEnd at 107 (7-tok gen prompt) on bank 1.
        idx.on_live_reset();
        let mut sb1 = seq(500, 100);
        sb1.extend(seq(900, 7));
        idx.record_live_written(0, &sb1[..100], true);
        let pb_pre = idx.plan_save(&sb1[..100], AnchorKind::Structural, true, Some(2), false).unwrap();
        idx.commit_save(&pb_pre, &sb1[..100], AnchorKind::Structural, Some(2), false, false);
        idx.record_live_written(100, &sb1[100..], true);
        let pb_end = idx.plan_save(&sb1, AnchorKind::PromptEnd, true, Some(2), true).unwrap();
        let bank_b = pb_end.bank_sync.unwrap().bank_id;
        assert_ne!(bank_b, bank_a);
        idx.pre_invalidate_for_save(&pb_end);
        idx.commit_save(&pb_end, &sb1, AnchorKind::PromptEnd, Some(2), true, false);

        // Session B Turn 2 diverges at 100 (pre_gen_prompt): restores 100 on bank_b, MUST update bank_b in place!
        let mut sb2 = sb1[..100].to_vec();
        sb2.extend(seq(1500, 40));
        let (rb2, _) = idx.plan_restore(&sb2, true, true, false);
        let rb2 = rb2.unwrap();
        assert_eq!(rb2.len, 100);
        assert_eq!(rb2.bank_id, Some(bank_b));
        idx.commit_restore(&rb2, &sb2);
        idx.record_live_written(100, &sb2[100..], true);
        let pb2 = idx.plan_save(&sb2, AnchorKind::PromptEnd, true, Some(2), true).unwrap();
        assert_eq!(pb2.bank_sync.unwrap().bank_id, bank_b, "Turn 2 must update bank_b in place, not evict Session A!");
        assert_eq!(pb2.bank_sync.unwrap().sync_from, 100);
        idx.pre_invalidate_for_save(&pb2);
        idx.commit_save(&pb2, &sb2, AnchorKind::PromptEnd, Some(2), true, false);

        // Session A MUST STILL BE INTACT on bank_a!
        let mut sa2 = sa.clone();
        sa2.extend(seq(2000, 20));
        let (ra2, _) = idx.plan_restore(&sa2, true, true, false);
        let ra2 = ra2.expect("Session A must still be warm on bank_a");
        assert_eq!(ra2.len, 120);
        assert_eq!(ra2.bank_id, Some(bank_a));
    }

    #[test]
    fn bank_overwrite_reuses_doomed_slot_preserving_pending_periodic_anchors() {
        // Mirrors Inkling's tight 5-slot, 2-conv-bank + 1-base-bank envelope:
        // when a long cold prompt overwrites conv_bank[1], PromptEnd MUST reuse conv_bank[1]'s
        // doomed slot rather than evicting the current request's PendingLive periodic anchor!
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 4));
        // Slot 0: PinnedBase on base_bank.
        let base = seq(1, 32);
        idx.record_live_written(0, &base, true);
        let pb = idx.plan_save(&base, AnchorKind::PinnedBase, true, Some(1), false).unwrap();
        idx.pre_invalidate_for_save(&pb);
        idx.commit_save(&pb, &base, AnchorKind::PinnedBase, Some(1), false, false);

        // Slot 1: Session A on conv_bank[0]; Slot 2: old Session B on conv_bank[1].
        for (sess, start) in [(1u64, 100u32), (2u64, 500u32)] {
            idx.on_live_reset();
            let s = seq(start, 64);
            idx.record_live_written(0, &s, true);
            let p = idx.plan_save(&s, AnchorKind::PromptEnd, true, Some(sess), true).unwrap();
            idx.pre_invalidate_for_save(&p);
            idx.commit_save(&p, &s, AnchorKind::PromptEnd, Some(sess), true, false);
        }
        // Touch Session A so conv_bank[1] (Session B) is LRU.
        let mut sa_ext = seq(100, 64);
        sa_ext.push(999);
        let (ra, _) = idx.plan_restore(&sa_ext, true, true, false);
        idx.commit_restore(&ra.unwrap(), &sa_ext);

        // New long cold prompt saves PendingLive Periodic(100) into Slot 3 (all 4 slots now full!),
        // then saves PromptEnd(200) overwriting conv_bank[1]: MUST reuse Slot 2 (doomed), keeping Slot 3!
        idx.on_live_reset();
        let long_p = seq(2000, 200);
        idx.record_live_written(0, &long_p[..100], true);
        let p_mid = idx.plan_save(&long_p[..100], AnchorKind::Periodic, true, Some(3), false).unwrap();
        idx.pre_invalidate_for_save(&p_mid);
        idx.commit_save(&p_mid, &long_p[..100], AnchorKind::Periodic, Some(3), false, false);

        idx.record_live_written(100, &long_p[100..], true);
        let p_end = idx.plan_save(&long_p, AnchorKind::PromptEnd, true, Some(3), true).unwrap();
        assert_ne!(
            p_end.anchor_slot, p_mid.anchor_slot,
            "PromptEnd must reuse doomed bank slot instead of evicting PendingLive Periodic anchor!"
        );
        idx.pre_invalidate_for_save(&p_end);
        idx.commit_save(&p_end, &long_p, AnchorKind::PromptEnd, Some(3), true, false);

        // Mutating token 150 must now hit Periodic(100) cleanly!
        let mut mutated = long_p.clone();
        mutated[150] = 88_888;
        let (rm, _) = idx.plan_restore(&mutated, true, true, false);
        assert_eq!(rm.expect("Periodic(100) survived").len, 100);
    }

    #[test]
    fn shared_pinned_base_hit_by_session_b_does_not_steal_session_a_tip() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 5));
        let base = seq(1, 64);

        // Session A installs PinnedBase(64), Structural(100), PromptEnd(120).
        idx.record_live_written(0, &base, true);
        let pb = idx.plan_save(&base, AnchorKind::PinnedBase, true, Some(1), false).unwrap();
        idx.pre_invalidate_for_save(&pb);
        idx.commit_save(&pb, &base, AnchorKind::PinnedBase, Some(1), false, false);
        assert_eq!(idx.anchors()[pb.anchor_slot].session_key, None);

        let mut sa = base.clone();
        sa.extend(seq(100, 56));
        idx.record_live_written(64, &sa[64..100], true);
        let pa_s = idx.plan_save(&sa[..100], AnchorKind::Structural, true, Some(1), false).unwrap();
        idx.pre_invalidate_for_save(&pa_s);
        idx.commit_save(&pa_s, &sa[..100], AnchorKind::Structural, Some(1), false, false);
        idx.record_live_written(100, &sa[100..], true);
        let pa_e = idx.plan_save(&sa, AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        idx.pre_invalidate_for_save(&pa_e);
        idx.commit_save(&pa_e, &sa, AnchorKind::PromptEnd, Some(1), true, false);

        // Session B restores PinnedBase(64) (bumping PinnedBase.last_used_tick!) and runs 2 turns.
        let mut sb1 = base.clone();
        sb1.extend(seq(500, 32));
        let (rb1, _) = idx.plan_restore(&sb1, true, true, false);
        idx.commit_restore(&rb1.unwrap(), &sb1);
        idx.record_live_written(64, &sb1[64..], true);
        let pb1 = idx.plan_save(&sb1, AnchorKind::PromptEnd, true, Some(2), true).unwrap();
        idx.pre_invalidate_for_save(&pb1);
        idx.commit_save(&pb1, &sb1, AnchorKind::PromptEnd, Some(2), true, false);

        let mut sb2 = sb1.clone();
        sb2.extend(seq(600, 40));
        let (rb2, _) = idx.plan_restore(&sb2, true, true, false);
        idx.commit_restore(&rb2.unwrap(), &sb2);
        idx.record_live_written(96, &sb2[96..116], true);
        let pb2_s = idx.plan_save(&sb2[..116], AnchorKind::Structural, true, Some(2), false).unwrap();
        idx.pre_invalidate_for_save(&pb2_s);
        idx.commit_save(&pb2_s, &sb2[..116], AnchorKind::Structural, Some(2), false, false);
        idx.record_live_written(116, &sb2[116..], true);
        let pb2_e = idx.plan_save(&sb2, AnchorKind::PromptEnd, true, Some(2), true).unwrap();
        idx.pre_invalidate_for_save(&pb2_e);
        idx.commit_save(&pb2_e, &sb2, AnchorKind::PromptEnd, Some(2), true, false);

        // Session A's PromptEnd(120) tip MUST survive (evicting Structural(100) before PromptEnd(120))!
        let mut sa2 = sa.clone();
        sa2.extend(seq(900, 20));
        let (ra2, _) = idx.plan_restore(&sa2, true, true, false);
        assert_eq!(ra2.expect("Session A tip survived").len, 120);
    }

    #[test]
    fn covering_save_does_not_retag_bank_session_key() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 5));
        let a = seq(1, 300);
        idx.record_live_written(0, &a, true);
        let pa = idx.plan_save(&a, AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        idx.pre_invalidate_for_save(&pa);
        idx.commit_save(&pa, &a, AnchorKind::PromptEnd, Some(1), true, false);
        let bank_a = pa.bank_sync.unwrap().bank_id;
        assert_eq!(idx.banks()[bank_a].session_key, Some(1));

        // Tenant B's 100-token prompt is fully covered by bank_a: 0 bytes copied.
        idx.on_live_reset();
        let b = seq(1, 100);
        idx.record_live_written(0, &b, true);
        let pb = idx.plan_save(&b, AnchorKind::PromptEnd, true, Some(2), true).unwrap();
        let bs = pb.bank_sync.unwrap();
        assert_eq!(bs.bank_id, bank_a);
        assert_eq!((bs.sync_from, bs.sync_to), (100, 100));
        idx.pre_invalidate_for_save(&pb);
        idx.commit_save(&pb, &b, AnchorKind::PromptEnd, Some(2), true, false);

        assert_eq!(
            idx.banks()[bank_a].session_key,
            Some(1),
            "covering save must not steal ownership of the resident bank"
        );
        assert_eq!(idx.banks()[bank_a].tokens.len(), 300);
        assert_eq!(idx.banks()[bank_a].last_prompt_len, 300);
    }

    #[test]
    fn anchor_session_key_clears_when_incoming_key_is_none() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::unbanked(1));
        let p1 = seq(1, 64);
        idx.record_live_written(0, &p1, true);
        let sp1 = idx.plan_save(&p1, AnchorKind::PromptEnd, true, Some(1), false).unwrap();
        idx.commit_save(&sp1, &p1, AnchorKind::PromptEnd, Some(1), true, false);
        assert_eq!(idx.anchors()[sp1.anchor_slot].session_key, Some(1));

        // A keyless request reuses the only slot: the evicted anchor's tag must clear.
        let p2 = seq(500, 80);
        idx.record_live_written(0, &p2, true);
        let sp2 = idx.plan_save(&p2, AnchorKind::PromptEnd, true, None, false).unwrap();
        assert_eq!(sp2.anchor_slot, sp1.anchor_slot);
        idx.commit_save(&sp2, &p2, AnchorKind::PromptEnd, None, true, false);
        assert_eq!(idx.anchors()[sp1.anchor_slot].session_key, None);
    }

    #[test]
    fn compacting_session_reclaims_its_own_bank_not_a_bystander() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, false, 3));
        let a1 = seq(1, 200);
        idx.record_live_written(0, &a1, true);
        let pa1 = idx.plan_save(&a1, AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        idx.pre_invalidate_for_save(&pa1);
        idx.commit_save(&pa1, &a1, AnchorKind::PromptEnd, Some(1), true, false);
        let bank_a = pa1.bank_sync.unwrap().bank_id;

        idx.on_live_reset();
        let b1 = seq(500, 200);
        idx.record_live_written(0, &b1, true);
        let pb1 = idx.plan_save(&b1, AnchorKind::PromptEnd, true, Some(2), true).unwrap();
        idx.pre_invalidate_for_save(&pb1);
        idx.commit_save(&pb1, &b1, AnchorKind::PromptEnd, Some(2), true, false);
        let bank_b = pb1.bank_sync.unwrap().bank_id;
        assert_ne!(bank_a, bank_b);

        // Session A extends its turn 1; its own bank becomes the newest tick.
        let a2 = seq(1, 260);
        idx.on_live_reset();
        idx.record_live_written(0, &a2, true);
        let pa2 = idx.plan_save(&a2, AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        assert_eq!(pa2.bank_sync.unwrap().bank_id, bank_a);
        idx.pre_invalidate_for_save(&pa2);
        idx.commit_save(&pa2, &a2, AnchorKind::PromptEnd, Some(1), true, false);

        let b2 = seq(500, 220);
        assert_eq!(idx.plan_restore(&b2, true, true, false).0.map(|r| r.len), Some(200));

        // Session A compacts, diverging after token 40.
        idx.on_live_reset();
        let mut a3 = seq(1, 40);
        a3.extend(seq(9000, 80));
        let (r, _) = idx.plan_restore(&a3, true, true, false);
        match r {
            Some(r) => {
                idx.commit_restore(&r, &a3);
                idx.record_live_written(r.len, &a3[r.len..], true);
            }
            None => {
                idx.on_live_reset();
                idx.record_live_written(0, &a3, true);
            }
        }
        let pa3 = idx.plan_save(&a3, AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        assert_eq!(
            pa3.bank_sync.unwrap().bank_id,
            bank_a,
            "compacting session must reclaim its own bank, not the bystander's older bank"
        );
        idx.pre_invalidate_for_save(&pa3);
        idx.commit_save(&pa3, &a3, AnchorKind::PromptEnd, Some(1), true, false);

        assert_eq!(idx.banks()[bank_b].tokens, b1[..]);
        assert_eq!(idx.banks()[bank_b].session_key, Some(2));
        assert_eq!(idx.plan_restore(&b2, true, true, false).0.map(|r| r.len), Some(200));
    }

    #[test]
    fn interior_anchor_cannot_evict_prompt_end_tip() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, false, 2));
        let a = seq(1, 200);
        idx.record_live_written(0, &a, true);
        let pa = idx.plan_save(&a, AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        idx.pre_invalidate_for_save(&pa);
        idx.commit_save(&pa, &a, AnchorKind::PromptEnd, Some(1), true, false);

        idx.on_live_reset();
        let b = seq(500, 200);
        idx.record_live_written(0, &b, true);
        let pb = idx.plan_save(&b, AnchorKind::PromptEnd, true, Some(2), true).unwrap();
        idx.pre_invalidate_for_save(&pb);
        idx.commit_save(&pb, &b, AnchorKind::PromptEnd, Some(2), true, false);

        // Both slots hold PromptEnd tips; a mid-prefill Structural save must be refused.
        idx.on_live_reset();
        let c = seq(900, 80);
        idx.record_live_written(0, &c, true);
        assert!(
            idx.plan_save(&c, AnchorKind::Structural, true, Some(3), false).is_none(),
            "Structural must never evict a PromptEnd tip"
        );

        let mut a2 = a.clone();
        a2.extend(seq(700, 20));
        assert_eq!(idx.plan_restore(&a2, true, true, false).0.map(|r| r.len), Some(200));
        let mut b2 = b.clone();
        b2.extend(seq(800, 20));
        assert_eq!(idx.plan_restore(&b2, true, true, false).0.map(|r| r.len), Some(200));
    }

    #[test]
    fn gen_end_cannot_evict_periodic_or_prompt_end() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, false, 2));
        let p = seq(1, 220);
        idx.record_live_written(0, &p[..100], true);
        let pm = idx.plan_save(&p[..100], AnchorKind::Periodic, true, Some(1), false).unwrap();
        idx.commit_save(&pm, &p[..100], AnchorKind::Periodic, Some(1), false, false);

        idx.record_live_written(100, &p[100..200], true);
        let pe = idx.plan_save(&p[..200], AnchorKind::PromptEnd, true, Some(1), true).unwrap();
        idx.pre_invalidate_for_save(&pe);
        idx.commit_save(&pe, &p[..200], AnchorKind::PromptEnd, Some(1), true, false);

        // Both slots hold Periodic + PromptEnd; GenEnd must be refused rather than evict either.
        idx.record_live_written(200, &p[200..], true);
        assert!(
            idx.plan_save(&p, AnchorKind::GenEnd, true, Some(1), false).is_none(),
            "GenEnd must never evict Periodic or PromptEnd"
        );
    }

    /// An anchor's `has_aux` may not outlive the bank aux bytes it described, and a bank may
    /// not be credited aux bytes that no DMA wrote: both would make `plan_restore` serve stale
    /// aux to the speculative head and report `degraded_spec = false`.
    #[test]
    fn pending_live_binding_and_exact_resave_never_fabricate_bank_aux() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(1, false, 4));

        // A: bank 0 holds an aux-valid 32-token sequence.
        let t = seq(1, 32);
        idx.record_live_written(0, &t, true);
        let pa = idx
            .plan_save(&t, AnchorKind::PromptEnd, true, Some(1), true)
            .unwrap();
        idx.pre_invalidate_for_save(&pa);
        idx.commit_save(&pa, &t, AnchorKind::PromptEnd, Some(1), true, false);
        assert_eq!(idx.banks()[0].aux_kv_len, 32);

        // B: a mid-prefill (bank-unsynced) anchor carrying aux.
        let x = seq(100, 16);
        idx.on_live_reset();
        idx.record_live_written(0, &x, true);
        let p_pend = idx
            .plan_save(&x, AnchorKind::Periodic, true, Some(2), false)
            .unwrap();
        assert_eq!(p_pend.target_backing, AnchorBacking::PendingLive);
        idx.commit_save(&p_pend, &x, AnchorKind::Periodic, Some(2), false, false);
        let pend_slot = p_pend.anchor_slot;
        assert!(idx.anchors()[pend_slot].has_aux);

        // C: a trunk-only PromptEnd save of X+Z overwrites bank 0 from token 0 and binds the
        // PendingLive anchor to bank 0 — the bank now holds no aux for it at all.
        let mut xz = x.clone();
        xz.extend(seq(300, 8));
        idx.record_live_written(16, &xz[16..], false);
        let pc = idx
            .plan_save(&xz, AnchorKind::PromptEnd, false, Some(2), true)
            .unwrap();
        idx.pre_invalidate_for_save(&pc);
        idx.commit_save(&pc, &xz, AnchorKind::PromptEnd, Some(2), true, false);
        assert_eq!(idx.banks()[0].aux_kv_len, 0);
        assert_eq!(idx.anchors()[pend_slot].backing, AnchorBacking::Bank(0));
        assert!(
            !idx.anchors()[pend_slot].has_aux,
            "a bound anchor must not keep aux the bank no longer holds"
        );

        // D: re-saving exactly that length trunk-only must not promote bank aux back to 16.
        idx.on_live_reset();
        idx.record_live_written(0, &x, false);
        let pd = idx
            .plan_save(&x, AnchorKind::Periodic, false, Some(2), true)
            .unwrap();
        assert_eq!(pd.anchor_slot, pend_slot);
        assert!(!pd.final_has_aux);
        idx.pre_invalidate_for_save(&pd);
        idx.commit_save(&pd, &x, AnchorKind::Periodic, Some(2), false, false);
        assert_eq!(idx.banks()[0].aux_kv_len, 0, "no aux DMA -> no aux bytes claimed");

        // E: the restore must report the truth instead of consuming stale aux.
        let mut prompt = x.clone();
        prompt.extend(seq(500, 16));
        let (r, rep) = idx.plan_restore(&prompt, true, true, false);
        let r = r.expect("trunk hit");
        assert_eq!(r.len, 16);
        assert!(!r.restore_aux);
        assert!(rep.degraded_spec);
    }

    /// `commit_save`'s binding loop clears every `PendingLive` anchor that is not a prefix of the
    /// incoming save, so that slot must be the first victim — never a still-restorable Bank anchor.
    #[test]
    fn doomed_pending_live_slot_is_reused_before_a_restorable_bank_anchor() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 4));
        // Slot 0: PinnedBase on the base bank.
        let base = seq(1, 32);
        idx.record_live_written(0, &base, true);
        let pb = idx
            .plan_save(&base, AnchorKind::PinnedBase, true, Some(1), false)
            .unwrap();
        idx.pre_invalidate_for_save(&pb);
        idx.commit_save(&pb, &base, AnchorKind::PinnedBase, Some(1), false, false);
        assert_eq!(
            idx.anchors()[pb.anchor_slot].backing,
            AnchorBacking::Bank(idx.base_bank_id().unwrap())
        );

        // Slots 1 + 2: session B's Structural(40) and PromptEnd(64) share conv bank 0.
        idx.on_live_reset();
        let b64 = seq(500, 64);
        idx.record_live_written(0, &b64[..40], true);
        let b_struct = idx
            .plan_save(&b64[..40], AnchorKind::Structural, true, Some(2), false)
            .unwrap();
        idx.commit_save(&b_struct, &b64[..40], AnchorKind::Structural, Some(2), false, false);
        idx.record_live_written(40, &b64[40..], true);
        let b_end = idx
            .plan_save(&b64, AnchorKind::PromptEnd, true, Some(2), true)
            .unwrap();
        idx.pre_invalidate_for_save(&b_end);
        idx.commit_save(&b_end, &b64, AnchorKind::PromptEnd, Some(2), true, false);
        assert_eq!(idx.anchors()[b_struct.anchor_slot].backing, AnchorBacking::Bank(0));

        // Slot 3: a bank-unsynced PendingLive PromptEnd(80) that the next save dooms.
        let c80 = seq(700, 80);
        idx.on_live_reset();
        idx.record_live_written(0, &c80, true);
        let c_pend = idx
            .plan_save(&c80, AnchorKind::PromptEnd, true, Some(3), false)
            .unwrap();
        assert_eq!(c_pend.target_backing, AnchorBacking::PendingLive);
        idx.commit_save(&c_pend, &c80, AnchorKind::PromptEnd, Some(3), false, false);
        let doomed_slot = c_pend.anchor_slot;

        // Session B's next turn restores PromptEnd(64) and extends bank 0 to 96.
        let mut b96 = b64.clone();
        b96.extend(seq(900, 32));
        let (r, _) = idx.plan_restore(&b96, true, true, false);
        let r = r.unwrap();
        assert_eq!(r.len, 64);
        idx.commit_restore(&r, &b96);
        idx.record_live_written(64, &b96[64..], true);
        let op = idx
            .plan_save(&b96, AnchorKind::PromptEnd, true, Some(2), true)
            .unwrap();
        assert_eq!(
            op.anchor_slot, doomed_slot,
            "the doomed PendingLive slot must be the victim, not a restorable Bank anchor"
        );
        idx.pre_invalidate_for_save(&op);
        idx.commit_save(&op, &b96, AnchorKind::PromptEnd, Some(2), true, false);

        // Session B's Structural(40) anchor is still restorable after a mutation at token 50.
        let mut mutated = b64.clone();
        mutated[50] = 4242;
        let (rm, rep) = idx.plan_restore(&mutated, true, true, false);
        assert_eq!(rm.expect("Structural(40) survived").len, 40);
        assert_eq!(rep.reason, MissReason::PrefixHit);
    }

    /// The session tip is the highest-priority anchor, not the newest tick: a `GenEnd` appended
    /// after the turn must not demote the session's `PromptEnd`.
    #[test]
    fn gen_end_does_not_steal_session_tip_protection_from_prompt_end() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(3, false, 4));
        let mut gen_slots = Vec::new();
        for (sess, start) in [(1u64, 1u32), (2u64, 500u32)] {
            idx.on_live_reset();
            let p200 = seq(start, 200);
            idx.record_live_written(0, &p200, true);
            let pe = idx
                .plan_save(&p200, AnchorKind::PromptEnd, true, Some(sess), true)
                .unwrap();
            idx.pre_invalidate_for_save(&pe);
            idx.commit_save(&pe, &p200, AnchorKind::PromptEnd, Some(sess), true, false);

            let mut p220 = p200.clone();
            p220.extend(seq(start + 1000, 20));
            idx.record_live_written(200, &p220[200..], true);
            let ge = idx
                .plan_save(&p220, AnchorKind::GenEnd, true, Some(sess), true)
                .unwrap();
            idx.pre_invalidate_for_save(&ge);
            idx.commit_save(&ge, &p220, AnchorKind::GenEnd, Some(sess), false, false);
            gen_slots.push(ge.anchor_slot);
        }

        // Session C's PromptEnd lands on the still-empty third conv bank; all 4 slots are full.
        idx.on_live_reset();
        let c200 = seq(900, 200);
        idx.record_live_written(0, &c200, true);
        let c_pe = idx
            .plan_save(&c200, AnchorKind::PromptEnd, true, Some(3), true)
            .unwrap();
        assert_eq!(
            c_pe.anchor_slot, gen_slots[0],
            "the victim must be session A's opportunistic GenEnd, not its PromptEnd tip"
        );
        idx.pre_invalidate_for_save(&c_pe);
        idx.commit_save(&c_pe, &c200, AnchorKind::PromptEnd, Some(3), true, false);

        // Session A's PromptEnd(200) tip is still restorable.
        let mut a_next = seq(1, 200);
        a_next.extend(seq(4000, 20));
        let (ra, rep) = idx.plan_restore(&a_next, true, true, false);
        assert_eq!(ra.expect("session A PromptEnd tip survived").len, 200);
        assert_eq!(rep.reason, MissReason::PrefixHit);
    }

    /// `seen_count == 1` never clobbers an occupied hot `base_bank`: covering and extending
    /// variants of the resident base hit the same one-off guard as an unrelated base.
    #[test]
    fn one_off_base_variant_never_clobbers_hot_pinned_base() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 2));
        let base = seq(1, 128);

        idx.record_live_written(0, &base, true);
        let hot = idx
            .plan_save(&base, AnchorKind::PinnedBase, true, Some(1), false)
            .unwrap();
        assert!(hot.bank_sync.unwrap().is_base_bank);
        idx.pre_invalidate_for_save(&hot);
        idx.commit_save(&hot, &base, AnchorKind::PinnedBase, Some(1), false, false);
        let base_bank = idx.base_bank_id().unwrap();
        assert_eq!(idx.banks()[base_bank].tokens, base[..]);

        let mut hot_next = base.clone();
        hot_next.extend(seq(900, 40));
        assert_eq!(
            idx.plan_restore(&hot_next, true, true, false).0.map(|r| r.len),
            Some(128)
        );

        // One-off (seen once) *superset* of the hot base.
        idx.on_live_reset();
        let mut superset = base.clone();
        superset.extend(seq(2000, 32));
        idx.record_live_written(0, &superset, true);
        let p_sup = idx
            .plan_save(&superset, AnchorKind::PinnedBase, true, Some(9), false)
            .unwrap();
        assert!(
            p_sup.bank_sync.is_none(),
            "one-off base variant must not sync the occupied base bank"
        );
        assert_ne!(p_sup.anchor_slot, hot.anchor_slot);
        idx.pre_invalidate_for_save(&p_sup);
        idx.commit_save(&p_sup, &superset, AnchorKind::PinnedBase, Some(9), false, false);
        assert_eq!(idx.banks()[base_bank].tokens, base[..]);
        assert_eq!(
            idx.plan_restore(&hot_next, true, true, false).0.map(|r| r.len),
            Some(128)
        );

        // One-off (seen once) *shorter covering* variant of the hot base.
        idx.on_live_reset();
        let shorter = base[..64].to_vec();
        idx.record_live_written(0, &shorter, true);
        let p_short = idx
            .plan_save(&shorter, AnchorKind::PinnedBase, true, Some(10), false)
            .unwrap();
        assert!(p_short.bank_sync.is_none());
        idx.pre_invalidate_for_save(&p_short);
        idx.commit_save(&p_short, &shorter, AnchorKind::PinnedBase, Some(10), false, false);
        assert_eq!(
            idx.plan_restore(&hot_next, true, true, false).0.map(|r| r.len),
            Some(128)
        );
    }

    /// A single-slot pool can never hold a `PinnedBase` anchor, so it must not advertise or
    /// allocate a base bank it cannot write, and a base-boundary save is demoted, not dropped.
    #[test]
    fn single_anchor_pool_does_not_advertise_an_unusable_base_bank() {
        let cfg = CacheConfig::banked(2, true, 1);
        assert_eq!(cfg.max_pinned_bases, 0);
        assert!(!cfg.has_base_bank, "no pinned capacity -> no base bank to populate");

        let mut idx = PrefixCacheIndex::new(cfg);
        assert_eq!(idx.base_bank_id(), None);
        assert_eq!(idx.banks().len(), 2);
        assert!(idx.banks().iter().all(|b| !b.is_base_bank));

        // A hand-built config is normalized to the same invariant.
        let raw = PrefixCacheIndex::new(CacheConfig {
            n_conv_banks: 2,
            has_base_bank: true,
            n_anchors: 1,
            max_pinned_bases: 0,
        });
        assert_eq!(raw.base_bank_id(), None);
        assert!(!raw.config().has_base_bank);

        // The base-boundary save is demoted to `Structural` instead of vanishing.
        let base = seq(1, 128);
        idx.record_live_written(0, &base, true);
        let p = idx
            .plan_save(&base, AnchorKind::PinnedBase, true, Some(1), false)
            .unwrap();
        assert!(p.bank_sync.is_none());
        idx.pre_invalidate_for_save(&p);
        idx.commit_save(&p, &base, AnchorKind::PinnedBase, Some(1), false, false);
        assert_eq!(idx.anchors()[p.anchor_slot].kind, AnchorKind::Structural);
        assert!(idx.banks().iter().all(|b| b.tokens.is_empty()));

        // The per-turn PromptEnd tip contract is intact in the single slot.
        let mut prompt = base.clone();
        prompt.extend(seq(500, 64));
        idx.record_live_written(128, &prompt[128..], true);
        let pe = idx
            .plan_save(&prompt, AnchorKind::PromptEnd, true, Some(1), true)
            .unwrap();
        idx.pre_invalidate_for_save(&pe);
        idx.commit_save(&pe, &prompt, AnchorKind::PromptEnd, Some(1), true, false);

        let mut next = prompt.clone();
        next.extend(seq(900, 16));
        let (r, _) = idx.plan_restore(&next, true, true, false);
        assert_eq!(r.expect("PromptEnd tip still restorable").len, prompt.len());
    }

    /// Build the M01-A/M02-A witness shape: both conversation banks hold a session's chat
    /// anchor and the pool has room for one more slot. Returns `(idx, bank_a, bank_b, slot_a, slot_b)`.
    fn two_warm_chat_sessions(n_anchors: usize) -> (PrefixCacheIndex, usize, usize, usize, usize) {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, n_anchors));
        let mut banks = Vec::new();
        let mut slots = Vec::new();
        for (sess, start) in [(1u64, 1u32), (2u64, 500u32)] {
            idx.on_live_reset();
            let p = seq(start, 96);
            idx.record_live_written(0, &p, true);
            let sp = idx
                .plan_save(&p, AnchorKind::PromptEnd, true, Some(sess), true)
                .unwrap();
            assert!(sp.bank_sync.is_some());
            idx.pre_invalidate_for_save(&sp);
            idx.commit_save(&sp, &p, AnchorKind::PromptEnd, Some(sess), true, false);
            banks.push(sp.bank_sync.unwrap().bank_id);
            slots.push(sp.anchor_slot);
        }
        (idx, banks[0], banks[1], slots[0], slots[1])
    }

    /// A one-off `/v1/decisions` state prime must not touch any conversation bank: after the
    /// ephemeral save the warm chat sessions restore exactly as before (same length, same bank,
    /// same reason, no `pre_invalidate_for_save` truncation of their banks).
    #[test]
    fn ephemeral_save_never_evicts_warm_chat_banks() {
        let (mut idx, bank_a, bank_b, slot_a, slot_b) = two_warm_chat_sessions(6);
        let bank_a_before = idx.banks()[bank_a].tokens.clone();
        let bank_b_before = idx.banks()[bank_b].tokens.clone();

        // Multi-question /v1/decisions: one-off state prefix primed and committed.
        idx.on_live_reset();
        let state = seq(9000, 80);
        idx.record_live_written(0, &state, true);
        let ep = idx
            .plan_save_ephemeral(&state, true)
            .expect("an empty slot is available for the ephemeral anchor");
        assert_eq!(ep.target_backing, AnchorBacking::Ephemeral);
        assert!(ep.bank_sync.is_none(), "ephemeral saves never plan a bank sync");
        idx.pre_invalidate_for_save(&ep);
        idx.commit_save(&ep, &state, AnchorKind::PromptEnd, None, true, false);

        assert_eq!(idx.banks()[bank_a].tokens, bank_a_before);
        assert_eq!(idx.banks()[bank_b].tokens, bank_b_before);
        assert_eq!(idx.banks()[bank_a].session_key, Some(1));
        assert_eq!(idx.banks()[bank_b].session_key, Some(2));
        assert_eq!(idx.anchors()[slot_a].backing, AnchorBacking::Bank(bank_a));
        assert_eq!(idx.anchors()[slot_b].backing, AnchorBacking::Bank(bank_b));

        // A second distinct one-off state must reuse that same ephemeral slot instead of
        // consuming another one (the multi-question sequence that used to eat one bank per call).
        idx.on_live_reset();
        let state2 = seq(12_000, 80);
        idx.record_live_written(0, &state2, true);
        let ep2 = idx.plan_save_ephemeral(&state2, true).unwrap();
        assert_eq!(ep2.anchor_slot, ep.anchor_slot);
        assert!(ep2.bank_sync.is_none());
        idx.pre_invalidate_for_save(&ep2);
        idx.commit_save(&ep2, &state2, AnchorKind::PromptEnd, None, true, false);
        assert_eq!(idx.banks()[bank_a].tokens, bank_a_before);
        assert_eq!(idx.banks()[bank_b].tokens, bank_b_before);

        // Session A's next turn still restores its whole warm prompt from its own bank.
        let mut a_next = seq(1, 96);
        a_next.extend(seq(1500, 24));
        let (ra, rep) = idx.plan_restore(&a_next, true, true, false);
        let ra = ra.expect("session A must still be warm after a decision prime");
        assert_eq!(ra.len, 96);
        assert_eq!(ra.bank_id, Some(bank_a));
        assert!(ra.restore_aux);
        assert_eq!(rep.reason, MissReason::PrefixHit);

        let mut b_next = seq(500, 96);
        b_next.extend(seq(1700, 24));
        let (rb, rep_b) = idx.plan_restore(&b_next, true, true, false);
        let rb = rb.expect("session B must still be warm after a decision prime");
        assert_eq!(rb.len, 96);
        assert_eq!(rb.bank_id, Some(bank_b));
        assert_eq!(rep_b.reason, MissReason::PrefixHit);
    }

    /// The ephemeral anchor itself is usable for per-question reuse while live KV covers it, is
    /// never session-owned or bank-backed, is dropped by `on_live_reset`, and stops validating
    /// once the live KV arena is overwritten.
    #[test]
    fn ephemeral_anchor_restores_while_live_then_clears_on_reset() {
        let (mut idx, bank_a, bank_b, _, _) = two_warm_chat_sessions(5);
        idx.on_live_reset();
        let state = seq(9000, 80);
        idx.record_live_written(0, &state, true);
        let ep = idx.plan_save_ephemeral(&state, true).unwrap();
        idx.pre_invalidate_for_save(&ep);
        idx.commit_save(&ep, &state, AnchorKind::PromptEnd, None, true, false);
        let slot = ep.anchor_slot;
        assert_eq!(idx.anchors()[slot].backing, AnchorBacking::Ephemeral);
        assert_eq!(idx.anchors()[slot].session_key, None, "ephemeral anchors are not session-owned");
        assert_eq!(idx.anchors()[slot].kind, AnchorKind::PromptEnd);
        assert!(idx.anchors()[slot].has_aux);

        // Question 1: `state` restores live-only (zero KV copy, no bank).
        let mut q1 = state.clone();
        q1.extend(seq(20_000, 16));
        let (r1, rep1) = idx.plan_restore(&q1, true, true, false);
        let r1 = r1.expect("state prefix restores from the ephemeral anchor");
        assert_eq!(r1.len, 80);
        assert_eq!(r1.anchor_slot, slot);
        assert_eq!(r1.bank_id, None);
        assert!(!r1.need_kv_copy, "ephemeral anchors restore from live KV");
        assert!(r1.restore_aux);
        assert_eq!(rep1.reason, MissReason::PrefixHit);
        idx.commit_restore(&r1, &q1);
        assert!(idx.banks()[bank_a].tokens.starts_with(&seq(1, 96)));
        assert!(idx.banks()[bank_b].tokens.starts_with(&seq(500, 96)));

        // Question 2: after question 1's suffix was prefilled, the state prefix still hits.
        idx.record_live_written(80, &q1[80..], true);
        let mut q2 = state.clone();
        q2.extend(seq(21_000, 16));
        let (r2, _) = idx.plan_restore(&q2, true, true, false);
        let r2 = r2.expect("second question reuses the same ephemeral anchor");
        assert_eq!(r2.len, 80);
        assert_eq!(r2.anchor_slot, slot);

        // Overwriting live KV with an unrelated prompt invalidates it (live-only backing).
        idx.record_live_written(0, &seq(40_000, 30), true);
        let (r3, _) = idx.plan_restore(&q2, true, true, false);
        assert!(r3.is_none(), "ephemeral anchor must not validate against foreign live KV");

        // A live reset frees the slot: nothing of the one-off state outlives the request.
        idx.on_live_reset();
        assert!(idx.anchors()[slot].is_empty(), "on_live_reset clears ephemeral anchors");
        idx.record_live_written(0, &state, true);
        assert!(
            idx.plan_restore(&q1, true, true, false).0.is_none(),
            "a cleared ephemeral anchor cannot be restored"
        );
    }

    /// A persistent save reclaims an ephemeral slot ahead of any restorable persistent anchor,
    /// even when the ephemeral anchor is newer and of equal kind.
    #[test]
    fn persistent_save_prefers_ephemeral_victim_over_restorable_anchor() {
        let (mut idx, bank_a, bank_b, slot_a, slot_b) = two_warm_chat_sessions(3);
        let bank_a_before = idx.banks()[bank_a].tokens.clone();
        let bank_b_before = idx.banks()[bank_b].tokens.clone();
        let state = seq(9000, 40);
        idx.on_live_reset();
        idx.record_live_written(0, &state, true);
        let ep = idx.plan_save_ephemeral(&state, true).unwrap();
        idx.pre_invalidate_for_save(&ep);
        idx.commit_save(&ep, &state, AnchorKind::PromptEnd, None, true, false);
        let ep_slot = ep.anchor_slot;
        assert_eq!(idx.anchors()[ep_slot].backing, AnchorBacking::Ephemeral);

        // Covering (zero-byte) chat save for a third session: neither bank is overwritten, so no
        // doomed bank slot exists and the ephemeral slot must be the victim.
        idx.on_live_reset();
        let covered = seq(1, 60);
        idx.record_live_written(0, &covered, true);
        let sp = idx
            .plan_save(&covered, AnchorKind::PromptEnd, true, Some(3), true)
            .expect("a disposable ephemeral slot is available");
        let bs = sp.bank_sync.unwrap();
        assert_eq!((bs.bank_id, bs.sync_from, bs.sync_to), (bank_a, 60, 60));
        assert_eq!(sp.anchor_slot, ep_slot, "ephemeral slot is reclaimed before any Bank anchor");
        idx.pre_invalidate_for_save(&sp);
        idx.commit_save(&sp, &covered, AnchorKind::PromptEnd, Some(3), true, false);
        assert_eq!(idx.banks()[bank_a].tokens, bank_a_before);
        assert_eq!(idx.banks()[bank_b].tokens, bank_b_before);

        // Both warm conversation anchors are still restorable with their full prompt.
        let mut a_next = seq(1, 96);
        a_next.extend(seq(7000, 8));
        let (ra, _) = idx.plan_restore(&a_next, true, true, false);
        let ra = ra.expect("session A anchor survived");
        assert_eq!(ra.anchor_slot, slot_a);
        assert_eq!(ra.len, 96);
        let mut b_next = seq(500, 96);
        b_next.extend(seq(7100, 8));
        let (rb, _) = idx.plan_restore(&b_next, true, true, false);
        let rb = rb.expect("session B anchor survived");
        assert_eq!(rb.anchor_slot, slot_b);
        assert_eq!(rb.len, 96);

        // Unbanked pool: an ephemeral slot is reclaimed by any save class, even one that may
        // never evict a same-kind persistent anchor (`GenEnd` vs. a `PromptEnd` ephemeral).
        let mut idx = PrefixCacheIndex::new(CacheConfig::unbanked(3));
        let state = seq(9000, 40);
        idx.record_live_written(0, &state, true);
        let ep = idx.plan_save_ephemeral(&state, true).unwrap();
        idx.pre_invalidate_for_save(&ep);
        idx.commit_save(&ep, &state, AnchorKind::PromptEnd, None, true, false);
        let ep_slot = ep.anchor_slot;
        let mut live = state.clone();
        let mut live_slots = Vec::new();
        for (sess, start) in [(1u64, 41_000u32), (2u64, 42_000u32)] {
            let prev = live.len();
            live.extend(seq(start, 16));
            idx.record_live_written(prev, &live[prev..], true);
            let sp = idx
                .plan_save(&live, AnchorKind::PromptEnd, true, Some(sess), false)
                .unwrap();
            idx.commit_save(&sp, &live, AnchorKind::PromptEnd, Some(sess), true, false);
            live_slots.push(sp.anchor_slot);
        }
        assert!(live_slots.iter().all(|&s| s != ep_slot));

        let new_p = seq(30_000, 64);
        idx.record_live_written(0, &new_p, true);
        let sp = idx.plan_save(&new_p, AnchorKind::GenEnd, true, Some(3), false).unwrap();
        assert_eq!(sp.anchor_slot, ep_slot, "GenEnd reclaims the disposable ephemeral slot");
        idx.pre_invalidate_for_save(&sp);
        idx.commit_save(&sp, &new_p, AnchorKind::GenEnd, Some(3), false, false);
        for s in live_slots {
            assert!(!idx.anchors()[s].is_empty());
        }
    }

    /// With no empty and no ephemeral slot free, an ephemeral save is refused instead of evicting
    /// a persistent anchor, and nothing in the cache changes.
    #[test]
    fn ephemeral_save_returns_none_when_no_slot_is_free() {
        let (mut idx, bank_a, bank_b, slot_a, slot_b) = two_warm_chat_sessions(2);
        let bank_a_before = idx.banks()[bank_a].tokens.clone();
        let bank_b_before = idx.banks()[bank_b].tokens.clone();

        idx.on_live_reset();
        let state = seq(9000, 80);
        idx.record_live_written(0, &state, true);
        assert!(
            idx.plan_save_ephemeral(&state, true).is_none(),
            "a full persistent pool must refuse the ephemeral save"
        );

        assert_eq!(idx.banks()[bank_a].tokens, bank_a_before);
        assert_eq!(idx.banks()[bank_b].tokens, bank_b_before);
        assert_eq!(idx.anchors()[slot_a].backing, AnchorBacking::Bank(bank_a));
        assert_eq!(idx.anchors()[slot_b].backing, AnchorBacking::Bank(bank_b));
        assert!(idx.anchors().iter().all(|a| !a.is_empty()));

        // Both chat sessions still restore from their untouched banks.
        let mut a_next = seq(1, 96);
        a_next.extend(seq(1500, 24));
        let (ra, _) = idx.plan_restore(&a_next, true, true, false);
        assert_eq!(ra.expect("session A intact").bank_id, Some(bank_a));
        let mut b_next = seq(500, 96);
        b_next.extend(seq(1700, 24));
        let (rb, _) = idx.plan_restore(&b_next, true, true, false);
        assert_eq!(rb.expect("session B intact").bank_id, Some(bank_b));

        // Short or live-KV-mismatched histories are rejected on the same terms as `plan_save`.
        let mut unbanked = PrefixCacheIndex::new(CacheConfig::unbanked(1));
        let short = seq(1, MIN_ANCHOR_LEN - 1);
        unbanked.record_live_written(0, &short, true);
        assert!(unbanked.plan_save_ephemeral(&short, true).is_none());
        let p = seq(1, 64);
        unbanked.record_live_written(0, &seq(2, 64), true);
        assert!(unbanked.plan_save_ephemeral(&p, true).is_none());
    }

    #[test]
    fn pending_live_anchor_restores_after_cancelled_prefill_while_live_kv_matches() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(2, true, 4));
        let p = seq(100, 128);
        idx.record_live_written(0, &p[..64], true);
        let p_mid = idx
            .plan_save(&p[..64], AnchorKind::Periodic, true, Some(7), false)
            .unwrap();
        assert_eq!(p_mid.target_backing, AnchorBacking::PendingLive);
        idx.pre_invalidate_for_save(&p_mid);
        idx.commit_save(&p_mid, &p[..64], AnchorKind::Periodic, Some(7), false, false);

        // Prefill writes one more chunk, then client cancels before PromptEnd bank sync.
        idx.record_live_written(64, &p[64..96], true);

        let mut retry = p[..64].to_vec();
        retry.extend(seq(9000, 32));
        let (r, rep) = idx.plan_restore(&retry, true, true, false);
        let r = r.expect("PendingLive anchor must restore while live_kv_tokens still matches");
        assert_eq!(r.len, 64);
        assert_eq!(r.bank_id, None);
        assert!(!r.need_kv_copy);
        assert!(r.restore_aux);
        assert_eq!(rep.reason, MissReason::PrefixHit);

        // Overwriting live KV from 0 invalidates the PendingLive anchor.
        idx.record_live_written(0, &seq(50_000, 64), true);
        assert!(idx.plan_restore(&retry, true, true, false).0.is_none());
    }

    #[test]
    fn keyless_bank_eviction_clears_stale_tenant_session_key() {
        let mut idx = PrefixCacheIndex::new(CacheConfig::banked(1, false, 2));
        let a = seq(1, 64);
        idx.record_live_written(0, &a, true);
        let pa = idx.plan_save(&a, AnchorKind::PromptEnd, true, Some(42), true).unwrap();
        idx.pre_invalidate_for_save(&pa);
        idx.commit_save(&pa, &a, AnchorKind::PromptEnd, Some(42), true, false);
        assert_eq!(idx.banks()[0].session_key, Some(42));

        // Keyless request (`session_key == None`) evicts bank 0 from `sync_from == 0`.
        idx.on_live_reset();
        let b = seq(500, 64);
        idx.record_live_written(0, &b, true);
        let pb = idx.plan_save(&b, AnchorKind::PromptEnd, true, None, true).unwrap();
        assert_eq!(pb.bank_sync.unwrap().sync_from, 0);
        idx.pre_invalidate_for_save(&pb);
        idx.commit_save(&pb, &b, AnchorKind::PromptEnd, None, true, false);
        assert_eq!(
            idx.banks()[0].session_key,
            None,
            "evicting a bank from sync_from == 0 with session_key == None must clear old tenant key"
        );
    }
}

#[cfg(test)]
mod restored_snapshot_tests {
    use super::*;

    /// A snapshot restore writes the live KV first and then re-plans each saved anchor; every
    /// kind must find a slot on a fresh (banked) index without a prior request.
    #[test]
    fn plan_save_works_on_restored_live_tokens_without_a_request() {
        let toks: Vec<u32> = (100..600).collect();
        for kind in [AnchorKind::PinnedBase, AnchorKind::PromptEnd, AnchorKind::Structural, AnchorKind::GenEnd, AnchorKind::Periodic] {
            let mut ix = PrefixCacheIndex::new(CacheConfig::banked(3, true, 16));
            ix.on_live_reset();
            ix.record_live_written(0, &toks, false);
            let plan = ix
                .plan_save(&toks[..500], kind, false, None, false)
                .unwrap_or_else(|| panic!("{kind:?} anchor must plan on restored live tokens"));
            assert_eq!(plan.len, 500);
        }
    }
}
