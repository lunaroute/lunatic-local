//! SentencePiece-style byte-pair encoder for Caramel-2's `tokenizer.json`.
//!
//! The shared `tokenizer` crate is byte-level BPE (GPT-2 style). Caramel-2's tokenizer is a
//! SentencePiece BPE: normalizer `▁` prepend + space → `▁`, no pre-tokenizer, `byte_fallback`,
//! `ignore_merges = false`, no special tokens added by the encoder. Matches `tokenizers`
//! (`add_special_tokens=False`) on the reference fixtures in O(N log N) time using ID-indexed
//! priority-queue merges.

use anyhow::{bail, Context, Result};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

pub struct CaramelTokenizer {
    id_of: HashMap<String, u32>,
    /// `(left_id, right_id) -> (merge_rank, merged_id)` for O(N log N) integer-only BPE.
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_id: [u32; 256],
    unk: u32,
}

impl CaramelTokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let root: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)
            .with_context(|| format!("parse {}", path.display()))?;
        let model = root.get("model").context("tokenizer.json missing model")?;
        if model.get("type").and_then(|v| v.as_str()) != Some("BPE") {
            bail!("tokenizer.json model.type must be BPE");
        }
        if model.get("ignore_merges").and_then(|v| v.as_bool()) == Some(true) {
            bail!("tokenizer.json ignore_merges=true is not supported by this encoder");
        }
        let mut id_of = HashMap::new();
        let vocab = model.get("vocab").and_then(|v| v.as_object()).context("missing vocab")?;
        for (tok, id) in vocab {
            id_of.insert(tok.clone(), id.as_u64().context("vocab id")? as u32);
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                let id = item.get("id").and_then(|v| v.as_u64()).context("added id")? as u32;
                let content = item.get("content").and_then(|v| v.as_str()).context("added content")?;
                id_of.insert(content.to_string(), id);
            }
        }
        let mut merges = HashMap::new();
        for (i, entry) in model.get("merges").and_then(|v| v.as_array()).context("missing merges")?.iter().enumerate() {
            let s = entry.as_str().context("merge entry is not a string")?;
            let (l, r) = s.split_once(' ').context("merge entry without separator")?;
            if let (Some(&lid), Some(&rid)) = (id_of.get(l), id_of.get(r)) {
                let merged = format!("{l}{r}");
                if let Some(&mid) = id_of.get(&merged) {
                    merges.insert((lid, rid), (i as u32, mid));
                }
            }
        }
        let mut byte_id = [u32::MAX; 256];
        for b in 0..256 {
            byte_id[b] = id_of.get(&format!("<0x{b:02X}>")).copied().unwrap_or(u32::MAX);
        }
        let unk = id_of.get("<unk>").copied().context("vocab has no <unk>")?;
        Ok(Self { id_of, merges, byte_id, unk })
    }

    /// Encoder with an empty vocabulary, for tests that only exercise prompt rules.
    pub fn empty_for_tests() -> Self {
        let mut id_of = HashMap::new();
        id_of.insert("<unk>".to_string(), 0);
        Self { id_of, merges: HashMap::new(), byte_id: [u32::MAX; 256], unk: 0 }
    }

    /// Encode normalized text to ids, adding no special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for word in normalize(text).split(|c: char| c.is_whitespace()) {
            if word.is_empty() {
                continue;
            }
            out.extend(self.encode_word(word));
        }
        out
    }

    fn encode_word(&self, word: &str) -> Vec<u32> {
        // Initial symbols are character token IDs; unknown characters fall back to `<0xNN>` byte
        // IDs, which never take part in merges (`tokenizers`'s `byte_fallback`).
        let mut tok: Vec<u32> = Vec::with_capacity(word.len());
        let mut is_byte: Vec<bool> = Vec::with_capacity(word.len());
        let mut buf = [0u8; 4];
        for ch in word.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.id_of.get(s) {
                tok.push(id);
                is_byte.push(false);
                continue;
            }
            let bytes = s.as_bytes();
            if bytes.iter().all(|&b| self.byte_id[b as usize] != u32::MAX) {
                for &b in bytes {
                    tok.push(self.byte_id[b as usize]);
                    is_byte.push(true);
                }
            } else {
                tok.push(self.unk);
                is_byte.push(false);
            }
        }
        let n = tok.len();
        if n < 2 || self.merges.is_empty() {
            return tok;
        }
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (0..n).map(|i| if i + 1 < n { i + 1 } else { usize::MAX }).collect();
        let mut alive = vec![true; n];
        let mut ver = vec![0u32; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32, u32)>> = BinaryHeap::with_capacity(n);
        let push_pair = |i: usize, j: usize, tok: &[u32], is_byte: &[bool], ver: &[u32], heap: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>| {
            if i != usize::MAX && j != usize::MAX && !is_byte[i] && !is_byte[j] {
                if let Some(&(rank, _)) = self.merges.get(&(tok[i], tok[j])) {
                    heap.push(Reverse((rank, i, ver[i], ver[j])));
                }
            }
        };
        for i in 0..n - 1 {
            push_pair(i, i + 1, &tok, &is_byte, &ver, &mut heap);
        }
        while let Some(Reverse((_, i, vi, vj))) = heap.pop() {
            if !alive[i] || ver[i] != vi {
                continue;
            }
            let j = next[i];
            if j == usize::MAX || !alive[j] || ver[j] != vj {
                continue;
            }
            let Some(&(_, merged)) = self.merges.get(&(tok[i], tok[j])) else { continue };
            tok[i] = merged;
            ver[i] = ver[i].wrapping_add(1);
            alive[j] = false;
            let k = next[j];
            next[i] = k;
            if k != usize::MAX {
                prev[k] = i;
            }
            push_pair(prev[i], i, &tok, &is_byte, &ver, &mut heap);
            push_pair(i, k, &tok, &is_byte, &ver, &mut heap);
        }
        let mut out = Vec::with_capacity(n);
        let mut cur = 0;
        while cur != usize::MAX {
            out.push(tok[cur]);
            cur = next[cur];
        }
        out
    }
}

/// `Prepend("▁")` then `Replace(" " -> "▁")`, as the tokenizer's normalizer sequence does.
pub fn normalize(text: &str) -> String {
    let mut s = String::with_capacity(text.len() + 3);
    s.push('▁');
    s.extend(text.chars().map(|c| if c == ' ' { '▁' } else { c }));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_prepends_and_replaces_spaces() {
        assert_eq!(normalize("hello world"), "▁hello▁world");
        assert_eq!(normalize(""), "▁");
    }
}
