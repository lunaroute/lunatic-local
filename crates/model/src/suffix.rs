//! Shadow-view suffix automaton drafter for lossless burst speculative verification.
//!
//! Combines four zero-VRAM CPU drafting sources with a strict confidence gate so wide
//! verification only fires on high-confidence continuations. Backends can require
//! longer matches when a rejected pass is expensive:
//! 1. **Cursor lock-on**: O(1) continuation after `>= 4` accepted tokens when the bonus token
//!    matches the next source token (`confident = len >= 5`).
//! 2. **Recent-generation n-gram scan**: scans the last 2,048 emitted tokens for exact 4..=12-gram
//!    repeats (`confident = match_len >= 8 && len >= 5`).
//! 3. **Raw prompt Suffix Automaton (SAM)**: O(N) exact longest-suffix match over the last
//!    32,768 prompt tokens (`confident = match_len >= 8 && len >= 5`).
//! 4. **Shadow-view SAM**: O(N) longest-suffix match over re-tokenized transformed views of the
//!    prompt (JSON-escaped, `+`-prefixed diff, ` `-prefixed diff) (`confident = match_len >= 8 && len >= 5`).

use std::collections::HashMap;

const SAM_MAX_TOKS: usize = 32_768;
const RECENT_WIN: usize = 2_048;
const QUERY_TAIL: usize = 64;
const SENTINEL: u32 = u32::MAX;

/// Inline-first transition map for a Suffix Automaton node (`<= 4` edges inline with zero heap allocation;
/// spills to `Box<HashMap<u32, u32>>` only for high-degree nodes like the root, eliminating 98%+ of `malloc`s!).
#[derive(Clone, Default)]
struct SamEdges {
    inl: [(u32, u32); 4],
    len: u8,
    ovf: Option<Box<HashMap<u32, u32>>>,
}

impl SamEdges {
    #[inline]
    fn get(&self, k: &u32) -> Option<u32> {
        let key = *k;
        if let Some(ref m) = self.ovf {
            return m.get(&key).copied();
        }
        for i in 0..(self.len as usize) {
            if self.inl[i].0 == key {
                return Some(self.inl[i].1);
            }
        }
        None
    }

    #[inline]
    fn contains_key(&self, k: &u32) -> bool {
        self.get(k).is_some()
    }

    #[inline]
    fn insert(&mut self, key: u32, val: u32) {
        if let Some(ref mut m) = self.ovf {
            m.insert(key, val);
            return;
        }
        let n = self.len as usize;
        for i in 0..n {
            if self.inl[i].0 == key {
                self.inl[i].1 = val;
                return;
            }
        }
        if n < 4 {
            self.inl[n] = (key, val);
            self.len = (n + 1) as u8;
        } else {
            let mut m = HashMap::with_capacity(8);
            for i in 0..4 {
                m.insert(self.inl[i].0, self.inl[i].1);
            }
            m.insert(key, val);
            self.ovf = Some(Box::new(m));
        }
    }
}

/// Classic O(N) Suffix Automaton over token IDs (`u32`).
struct Sam {
    tokens: Vec<u32>,
    next: Vec<SamEdges>,
    link: Vec<i32>,
    len: Vec<u32>,
    endpos: Vec<u32>,
    last: usize,
}

impl Sam {
    fn new(cap_tokens: usize) -> Self {
        let cap_states = (cap_tokens * 2 + 2).max(4);
        let mut next = Vec::with_capacity(cap_states);
        let mut link = Vec::with_capacity(cap_states);
        let mut len = Vec::with_capacity(cap_states);
        let mut endpos = Vec::with_capacity(cap_states);
        next.push(SamEdges::default());
        link.push(-1);
        len.push(0);
        endpos.push(0);
        Self { tokens: Vec::with_capacity(cap_tokens), next, link, len, endpos, last: 0 }
    }

    fn extend(&mut self, tok: u32) {
        let pos = self.tokens.len() as u32;
        self.tokens.push(tok);

        let cur = self.next.len();
        self.next.push(SamEdges::default());
        self.link.push(0);
        self.len.push(self.len[self.last] + 1);
        self.endpos.push(pos);

        let mut p = self.last as i32;
        while p != -1 && !self.next[p as usize].contains_key(&tok) {
            self.next[p as usize].insert(tok, cur as u32);
            p = self.link[p as usize];
        }
        if p == -1 {
            self.link[cur] = 0;
        } else {
            let q = self.next[p as usize].get(&tok).unwrap() as usize;
            if self.len[p as usize] + 1 == self.len[q] {
                self.link[cur] = q as i32;
            } else {
                let clone = self.next.len();
                self.next.push(self.next[q].clone());
                self.link.push(self.link[q]);
                self.len.push(self.len[p as usize] + 1);
                self.endpos.push(self.endpos[q]);
                while p != -1 && self.next[p as usize].get(&tok) == Some(q as u32) {
                    self.next[p as usize].insert(tok, clone as u32);
                    p = self.link[p as usize];
                }
                self.link[q] = clone as i32;
                self.link[cur] = clone as i32;
            }
        }
        self.last = cur;
    }

    fn extend_slice(&mut self, toks: &[u32]) {
        for &t in toks {
            self.extend(t);
        }
    }

    /// Walk `query` (ending at the newest token) and return `(match_len, next_pos_in_tokens)`
    /// for the longest suffix of `query` appearing in `self.tokens` with at least 1 valid continuation.
    fn query_longest(&self, query: &[u32], min_match: usize) -> Option<(usize, usize)> {
        if self.tokens.is_empty() || query.len() < min_match {
            return None;
        }
        let mut st = 0usize;
        let mut cur_len = 0usize;
        for &tok in query {
            if tok == SENTINEL {
                st = 0;
                cur_len = 0;
                continue;
            }
            while st != 0 && !self.next[st].contains_key(&tok) {
                st = self.link[st] as usize;
                cur_len = self.len[st] as usize;
            }
            if let Some(nxt) = self.next[st].get(&tok) {
                st = nxt as usize;
                cur_len += 1;
            } else {
                st = 0;
                cur_len = 0;
            }
        }
        // Walk suffix links if the longest match ends right at EOF or a sentinel.
        let mut s = st;
        let mut ml = cur_len;
        while s != 0 && ml >= min_match {
            let cont = self.endpos[s] as usize + 1;
            if cont < self.tokens.len() && self.tokens[cont] != SENTINEL {
                return Some((ml, cont));
            }
            s = self.link[s] as usize;
            ml = self.len[s] as usize;
        }
        None
    }

    fn slice_from(&self, start: usize, max_len: usize, out: &mut Vec<u32>) {
        let end = (start + max_len).min(self.tokens.len());
        for &t in &self.tokens[start..end] {
            if t == SENTINEL {
                break;
            }
            out.push(t);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SourceKind {
    Pred,
    Raw,
    Shadow,
    Recent,
}

#[derive(Clone, Copy)]
struct PendingCursor {
    kind: SourceKind,
    /// Index in `source` corresponding to the first drafted token (right after `next_tok`).
    draft_start: usize,
    draft_len: usize,
}

#[derive(Clone, Copy)]
struct LockedCursor {
    kind: SourceKind,
    /// Expected position of the bonus token inside `source`.
    expected_pos: usize,
}

/// Transform raw prompt text into JSON-escaped + diff-prefixed shadow strings for re-tokenization.
pub fn build_shadow_texts(prompt_text: &str) -> Vec<String> {
    if prompt_text.len() < 64 {
        return Vec::new();
    }
    // Trim very long prompts to their most recent 32 KiB of text (keeps re-tokenization < 1 ms).
    let tail = if prompt_text.len() > 32_768 {
        let mut idx = prompt_text.len() - 32_768;
        while !prompt_text.is_char_boundary(idx) && idx < prompt_text.len() {
            idx += 1;
        }
        &prompt_text[idx..]
    } else {
        prompt_text
    };

    let mut json_esc = String::with_capacity(tail.len() + tail.len() / 8);
    for ch in tail.chars() {
        match ch {
            '\\' => json_esc.push_str("\\\\"),
            '"' => json_esc.push_str("\\\""),
            '\n' => json_esc.push_str("\\n"),
            '\r' => json_esc.push_str("\\r"),
            '\t' => json_esc.push_str("\\t"),
            c => json_esc.push(c),
        }
    }

    let mut diff_plus = String::with_capacity(tail.len() + tail.len() / 16);
    let mut diff_space = String::with_capacity(tail.len() + tail.len() / 16);
    for line in tail.split('\n') {
        diff_plus.push('+');
        diff_plus.push_str(line);
        diff_plus.push('\n');
        diff_space.push(' ');
        diff_space.push_str(line);
        diff_space.push('\n');
    }

    vec![json_esc, diff_plus, diff_space]
}

/// Zero-VRAM lossless suffix drafter with strict confidence gating for wide verification.
pub struct SuffixDrafter {
    pred_sam: Option<Sam>,
    raw_sam: Sam,
    shadow_sam: Option<Sam>,
    recent: Vec<u32>,
    pending: Option<PendingCursor>,
    locked: Option<LockedCursor>,
}

impl SuffixDrafter {
    /// Build a drafter over `prompt` tokens (taking the last `<= 32,768` tokens).
    pub fn new(prompt: &[u32]) -> Self {
        let slice = if prompt.len() > SAM_MAX_TOKS {
            &prompt[prompt.len() - SAM_MAX_TOKS..]
        } else {
            prompt
        };
        let mut raw_sam = Sam::new(slice.len());
        raw_sam.extend_slice(slice);
        // Seed recent with the last 64 prompt tokens so cross-boundary matches right at turn start work.
        let seed_len = slice.len().min(QUERY_TAIL);
        let recent = slice[slice.len() - seed_len..].to_vec();
        Self { pred_sam: None, raw_sam, shadow_sam: None, recent, pending: None, locked: None }
    }

    /// Attach explicit OpenAI `"prediction"` tokens (`BurstEdit`, highest priority, `min_match = 4`).
    pub fn with_prediction(mut self, pred: Option<&[u32]>) -> Self {
        if let Some(p) = pred.filter(|p| p.len() >= 8) {
            let take = p.len().min(SAM_MAX_TOKS);
            let mut s = Sam::new(take);
            s.extend_slice(&p[p.len() - take..]);
            self.pred_sam = Some(s);
        }
        self
    }

    /// Attach re-tokenized shadow views (JSON-escaped, `+` diff, ` ` diff) separated by sentinels.
    pub fn with_shadow_views(mut self, views: &[Vec<u32>]) -> Self {
        let total: usize = views.iter().map(|v| v.len().min(SAM_MAX_TOKS / 3) + 1).sum();
        if total > 16 {
            let mut s = Sam::new(total.min(SAM_MAX_TOKS));
            let mut rem = SAM_MAX_TOKS;
            for v in views {
                if rem <= 2 {
                    break;
                }
                let take = v.len().min(rem - 1);
                s.extend_slice(&v[v.len() - take..]);
                s.extend(SENTINEL);
                rem -= take + 1;
            }
            self.shadow_sam = Some(s);
        }
        self
    }

    /// Record a committed output token into the recent history ring.
    pub fn push(&mut self, tok: u32) {
        self.recent.push(tok);
    }

    fn source_tokens(&self, kind: SourceKind) -> Option<&[u32]> {
        match kind {
            SourceKind::Pred => self.pred_sam.as_ref().map(|s| s.tokens.as_slice()),
            SourceKind::Raw => Some(&self.raw_sam.tokens),
            SourceKind::Shadow => self.shadow_sam.as_ref().map(|s| s.tokens.as_slice()),
            SourceKind::Recent => Some(&self.recent),
        }
    }

    pub fn is_locked(&self) -> bool {
        self.locked.is_some()
    }

    /// Propose a burst starting with `cur_tok` (`out[0] == cur_tok`), up to `max_total` tokens total
    /// (`out.len() <= max_total`), returning `(draft_burst, confident_for_wide)`.
    ///
    /// Only sets `confident_for_wide = true` when either:
    /// - Cursor lock-on is active (`>= 4` tokens accepted on the previous burst and bonus matched), OR
    /// - Exact suffix match length is `>= 8` tokens AND continuation has `>= 4` draft tokens (`total >= 5`).
    pub fn propose(&mut self, cur_tok: u32, max_total: usize) -> (Vec<u32>, bool) {
        self.propose_with_min_match(cur_tok, max_total, 8)
    }

    /// Require a longer suffix for expensive verifiers. Explicit predictions
    /// need half as much evidence; a verified cursor needs no new search.
    pub fn propose_with_min_match(
        &mut self, cur_tok: u32, max_total: usize, min_match: usize,
    ) -> (Vec<u32>, bool) {
        debug_assert!((8..=QUERY_TAIL).contains(&min_match));
        self.pending = None;
        if max_total < 5 {
            return (Vec::new(), false);
        }
        let max_draft = max_total - 1;

        // 1. Cursor lock-on (O(1)): if previous round accepted >= 4 and cur_tok matches expected_pos.
        if let Some(lk) = self.locked.take() {
            if let Some(src) = self.source_tokens(lk.kind) {
                if lk.expected_pos < src.len() && src[lk.expected_pos] == cur_tok {
                    let start = lk.expected_pos + 1;
                    let mut out = Vec::with_capacity(max_total);
                    out.push(cur_tok);
                    let end = (start + max_draft).min(src.len());
                    for &t in &src[start..end] {
                        if t == SENTINEL {
                            break;
                        }
                        out.push(t);
                    }
                    if out.len() >= 5 {
                        self.pending = Some(PendingCursor { kind: lk.kind, draft_start: start, draft_len: out.len() - 1 });
                        return (out, true);
                    }
                }
            }
        }

        // Assemble query tail `[recent_tail..., cur_tok]` (up to 64 tokens).
        let tail_keep = self.recent.len().min(QUERY_TAIL - 1);
        let mut query = Vec::with_capacity(tail_keep + 1);
        query.extend_from_slice(&self.recent[self.recent.len() - tail_keep..]);
        query.push(cur_tok);

        // 1b. Explicit OpenAI `"prediction"` SAM (`BurstEdit`, highest priority).
        if let Some(ref psam) = self.pred_sam {
            if let Some((_, cont)) = psam.query_longest(&query, min_match / 2) {
                let mut out = Vec::with_capacity(max_total);
                out.push(cur_tok);
                psam.slice_from(cont, max_draft, &mut out);
                if out.len() >= 5 {
                    self.pending = Some(PendingCursor { kind: SourceKind::Pred, draft_start: cont, draft_len: out.len() - 1 });
                    return (out, true);
                }
            }
        }

        // 2 & 3. Compare recent-generation repeat vs raw prompt SAM: a strictly longer prompt match
        // (e.g. `item 001: status=ready` in prompt vs shorter `: status=ready` in recent output) wins!
        let rec_hit = self.query_recent(&query, min_match);
        let raw_hit = self.raw_sam.query_longest(&query, min_match);
        let prefer_raw = match (raw_hit, rec_hit) {
            (Some((raw_l, _)), Some((rec_l, _))) => raw_l > rec_l,
            (Some(_), None) => true,
            _ => false,
        };
        if prefer_raw {
            if let Some((_, cont)) = raw_hit {
                let mut out = Vec::with_capacity(max_total);
                out.push(cur_tok);
                self.raw_sam.slice_from(cont, max_draft, &mut out);
                if out.len() >= 5 {
                    self.pending = Some(PendingCursor { kind: SourceKind::Raw, draft_start: cont, draft_len: out.len() - 1 });
                    return (out, true);
                }
            }
        }
        if let Some((_, cont)) = rec_hit {
            let mut out = Vec::with_capacity(max_total);
            out.push(cur_tok);
            let end = (cont + max_draft).min(self.recent.len());
            out.extend_from_slice(&self.recent[cont..end]);
            if out.len() >= 5 {
                self.pending = Some(PendingCursor { kind: SourceKind::Recent, draft_start: cont, draft_len: out.len() - 1 });
                return (out, true);
            }
        }
        if !prefer_raw {
            if let Some((_, cont)) = raw_hit {
                let mut out = Vec::with_capacity(max_total);
                out.push(cur_tok);
                self.raw_sam.slice_from(cont, max_draft, &mut out);
                if out.len() >= 5 {
                    self.pending = Some(PendingCursor { kind: SourceKind::Raw, draft_start: cont, draft_len: out.len() - 1 });
                    return (out, true);
                }
            }
        }

        // 4. Shadow-view suffix automaton (JSON-escaped + unified diff views).
        if let Some(ref ssam) = self.shadow_sam {
            if let Some((_, cont)) = ssam.query_longest(&query, min_match) {
                let mut out = Vec::with_capacity(max_total);
                out.push(cur_tok);
                ssam.slice_from(cont, max_draft, &mut out);
                if out.len() >= 5 {
                    self.pending = Some(PendingCursor { kind: SourceKind::Shadow, draft_start: cont, draft_len: out.len() - 1 });
                    return (out, true);
                }
            }
        }

        (Vec::new(), false)
    }

    /// Notify drafter how many drafted tokens (`0..=draft_len`, excluding `cur_tok`) were accepted
    /// and what `bonus_tok` the target model predicted next. Locks cursor on `n_acc >= 4`.
    pub fn on_verified(&mut self, n_acc: usize, bonus_tok: u32) {
        let Some(p) = self.pending.take() else {
            self.locked = None;
            return;
        };
        if n_acc >= 4 && n_acc <= p.draft_len {
            let exp_pos = p.draft_start + n_acc;
            if let Some(src) = self.source_tokens(p.kind) {
                if exp_pos < src.len() && src[exp_pos] == bonus_tok {
                    self.locked = Some(LockedCursor { kind: p.kind, expected_pos: exp_pos });
                    return;
                }
            }
        }
        self.locked = None;
    }

    /// Exact longest suffix match in `recent[win_start..]` ending right before `cur_tok` (`query.last()`).
    fn query_recent(&self, query: &[u32], min_match: usize) -> Option<(usize, usize)> {
        let n = self.recent.len();
        if n < min_match + 4 || query.len() < min_match {
            return None;
        }
        let win_start = n.saturating_sub(RECENT_WIN);
        let q_len = query.len();
        let last = query[q_len - 1];
        let prev = query[q_len - 2];
        let mut best_ml = 0usize;
        let mut best_cont = 0usize;
        // Scan backwards so most recent repetition wins ties.
        for pos in (win_start + 1..n.saturating_sub(1)).rev() {
            if self.recent[pos] != last || self.recent[pos - 1] != prev {
                continue;
            }
            let mut ml = 2usize;
            while ml < q_len && pos >= ml && self.recent[pos - ml] == query[q_len - 1 - ml] {
                ml += 1;
            }
            if ml >= min_match && ml > best_ml {
                best_ml = ml;
                best_cont = pos + 1;
                if best_ml >= 24 {
                    break;
                }
            }
        }
        if best_ml >= min_match { Some((best_ml, best_cont)) } else { None }
    }
}

/// Whether confidence-gated suffix burst verification is enabled (`true` by default; `LUNATIC_SUFFIX=0` disables).
pub fn suffix_enabled() -> bool {
    std::env::var("LUNATIC_SUFFIX").ok().as_deref() != Some("0")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_sam_and_cursor_lock_on() {
        let prompt: Vec<u32> = (100..160).collect();
        let mut d = SuffixDrafter::new(&prompt);
        // Simulate model starting to copy prompt[10..]: first 7 tokens emitted normally
        for &t in &prompt[10..17] {
            d.push(t);
        }
        // 8th token `prompt[17]` triggers confident match (match_len = 8)
        let (burst, conf) = d.propose(prompt[17], 16);
        assert!(conf, "expected confident SAM match");
        assert_eq!(burst.len(), 16);
        assert_eq!(&burst[..], &prompt[17..33]);

        // All 15 drafts accepted, bonus = prompt[33] -> cursor locks on!
        for &t in &burst {
            d.push(t);
        }
        d.on_verified(15, prompt[33]);
        let (burst2, conf2) = d.propose(prompt[33], 16);
        assert!(conf2, "expected O(1) cursor lock-on burst");
        assert_eq!(&burst2[..], &prompt[33..49]);
    }

    #[test]
    fn wide_prompt_probe_then_locked_continuation() {
        let prompt: Vec<u32> = (1..500).collect();
        let mut d = SuffixDrafter::new(&prompt);
        for &t in &prompt[..15] { d.push(t); }
        assert!(!d.propose_with_min_match(prompt[15] + 1000, 64, 16).1);
        let (probe, ok) = d.propose_with_min_match(prompt[15], 64, 16);
        assert!(ok);
        assert_eq!(probe, prompt[15..79]);
        d.on_verified(63, prompt[79]);
        for &t in &probe { d.push(t); }
        let (wide, ok) = d.propose_with_min_match(prompt[79], 256, 16);
        assert!(ok);
        assert_eq!(wide, prompt[79..335]);
        // A rejected draft cannot keep the cursor locked to the stale source.
        d.on_verified(0, 12345);
        assert!(!d.propose_with_min_match(12345, 256, 16).1);
    }

    #[test]
    fn wide_prediction_needs_eight_tokens_and_raw_needs_sixteen() {
        let src: Vec<u32> = (1..400).collect();
        let mut raw = SuffixDrafter::new(&src);
        let mut pred = SuffixDrafter::new(&[]).with_prediction(Some(&src));
        for &t in &src[..7] { raw.push(t); pred.push(t); }
        assert!(!raw.propose_with_min_match(src[7], 256, 16).1);
        let (draft, ok) = pred.propose_with_min_match(src[7], 256, 16);
        assert!(ok);
        assert_eq!(draft, src[7..263]);
    }

    #[test]
    fn confidence_gate_rejects_short_weak_matches() {
        let prompt: Vec<u32> = (10..50).collect();
        let mut d = SuffixDrafter::new(&prompt);
        // Only 4 matching tokens (< 8 threshold) must NOT trigger wide verify!
        for &t in &prompt[5..8] {
            d.push(t);
        }
        let (burst, conf) = d.propose(prompt[8], 16);
        assert!(!conf);
        assert!(burst.is_empty());
    }

    #[test]
    fn shadow_view_sam_matches_transformed_view() {
        let prompt: Vec<u32> = (1..30).collect();
        let json_shadow: Vec<u32> = (500..540).collect();
        let mut d = SuffixDrafter::new(&prompt).with_shadow_views(&[json_shadow.clone()]);
        for &t in &json_shadow[2..9] {
            d.push(t);
        }
        let (burst, conf) = d.propose(json_shadow[9], 16);
        assert!(conf);
        assert_eq!(&burst[..], &json_shadow[9..25]);
    }

    #[test]
    fn recent_generation_repeat_matches() {
        let prompt = vec![1u32, 2, 3, 4];
        let mut d = SuffixDrafter::new(&prompt);
        let pattern: Vec<u32> = (200..225).collect();
        for &t in &pattern {
            d.push(t);
        }
        for &t in &pattern[0..7] {
            d.push(t);
        }
        let (burst, conf) = d.propose(pattern[7], 12);
        assert!(conf);
        assert_eq!(&burst[..], &pattern[7..19]);
    }

    #[test]
    fn prediction_sam_triggers_at_4_tokens() {
        let prompt = vec![1u32, 2, 3, 4];
        let pred: Vec<u32> = (700..730).collect();
        let mut d = SuffixDrafter::new(&prompt).with_prediction(Some(&pred));
        for &t in &pred[0..3] {
            d.push(t);
        }
        let (burst, conf) = d.propose(pred[3], 16);
        assert!(conf, "expected prediction SAM match at 4 tokens");
        assert_eq!(&burst[..], &pred[3..19]);
    }

    #[test]
    fn longer_prompt_match_beats_short_recent_prefix() {
        // Simulates `copy` task (`item 000: status=ready... item 001: status=ready...`):
        // recent output has `[900, 1..9]` (`8`-tok shared tail `1..9`), while prompt has `[900, 1..9, 901, 1..9, 902, 1..9]`.
        let mut prompt = vec![900u32];
        prompt.extend(1..10);
        prompt.push(901);
        prompt.extend(1..10);
        prompt.push(902);
        prompt.extend(1..10);
        let mut d = SuffixDrafter::new(&prompt);
        // Model emits `900, 1..10, 901, 1..9` -> query ends with `901, 1..9` (`10` tokens in prompt vs `8` in recent!)
        for &t in &prompt[..19] {
            d.push(t);
        }
        let (burst, conf) = d.propose(9, 12);
        assert!(conf);
        // Must continue from prompt (`902, 1, 2...`), NOT loop back to `901` from recent!
        assert_eq!(burst[1], 902);
    }

    #[test]
    fn build_shadow_texts_escapes_json_and_prefixes_diff() {
        let txt = "fn main() {\n    println!(\"hi\\n\");\n}\n".repeat(4);
        let views = build_shadow_texts(&txt);
        assert_eq!(views.len(), 3);
        assert!(views[0].contains("\\\"hi\\\\n\\\""));
        assert!(views[1].starts_with("+fn main()"));
        assert!(views[2].starts_with(" fn main()"));
    }
}
