//! SentencePiece-style byte-pair encoder for Caramel-2's `tokenizer.json`.
//!
//! The shared `tokenizer` crate is byte-level BPE (GPT-2 style). Caramel-2's tokenizer is a
//! SentencePiece BPE: normalizer `▁` prepend + space → `▁`, no pre-tokenizer, `byte_fallback`,
//! `ignore_merges = false`, no special tokens added by the encoder. Matches `tokenizers`
//! (`add_special_tokens=False`) on the reference fixtures.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct CaramelTokenizer {
    id_of: HashMap<String, u32>,
    rank_of: HashMap<(String, String), u32>,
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
        let mut rank_of = HashMap::new();
        for (i, entry) in model.get("merges").and_then(|v| v.as_array()).context("missing merges")?.iter().enumerate() {
            let s = entry.as_str().context("merge entry is not a string")?;
            // `tokenizers` serialises merges as "<left> <right>"; either side may be the literal
            // single space token, serialized as "▁" only after SentencePiece conversion, so a
            // plain split at the first space is correct here (no merge side is a bare space).
            let (l, r) = s.split_once(' ').context("merge entry without separator")?;
            rank_of.insert((l.to_string(), r.to_string()), i as u32);
        }
        let mut byte_id = [u32::MAX; 256];
        for b in 0..256 {
            byte_id[b] = id_of.get(&format!("<0x{b:02X}>")).copied().unwrap_or(u32::MAX);
        }
        let unk = id_of.get("<unk>").copied().context("vocab has no <unk>")?;
        Ok(Self { id_of, rank_of, byte_id, unk })
    }

    /// Encoder with an empty vocabulary, for tests that only exercise prompt rules.
    pub fn empty_for_tests() -> Self {
        let mut id_of = HashMap::new();
        id_of.insert("<unk>".to_string(), 0);
        Self { id_of, rank_of: HashMap::new(), byte_id: [u32::MAX; 256], unk: 0 }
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
        // Initial symbols are characters; unknown characters fall back to `<0xNN>` byte ids,
        // which never take part in merges (tokenizers' `byte_fallback`).
        #[derive(Clone, PartialEq)]
        enum Sym {
            Tok(String),
            Byte(u32),
        }
        let mut symbols: Vec<Sym> = Vec::new();
        for ch in word.chars() {
            let s = ch.to_string();
            if self.id_of.contains_key(&s) {
                symbols.push(Sym::Tok(s));
                continue;
            }
            let mut utf8 = [0u8; 4];
            let bytes = ch.encode_utf8(&mut utf8).as_bytes();
            let ids: Option<Vec<u32>> = bytes
                .iter()
                .map(|&b| (self.byte_id[b as usize] != u32::MAX).then(|| self.byte_id[b as usize]))
                .collect();
            match ids {
                Some(ids) => symbols.extend(ids.into_iter().map(Sym::Byte)),
                None => symbols.push(Sym::Tok("<unk>".to_string())),
            }
        }
        // Lowest-rank pair first, merging every non-overlapping occurrence left to right per pass.
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let (Sym::Tok(l), Sym::Tok(r)) = (&symbols[i], &symbols[i + 1]) else { continue };
                if let Some(&rank) = self.rank_of.get(&(l.clone(), r.clone())) {
                    if best.map_or(true, |(r0, _)| rank < r0) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, first)) = best else { break };
            let (Sym::Tok(l), Sym::Tok(r)) = (&symbols[first], &symbols[first + 1]) else { unreachable!() };
            let (l, r) = (l.clone(), r.clone());
            let merged = Sym::Tok(format!("{l}{r}"));
            let mut out: Vec<Sym> = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == Sym::Tok(l.clone()) && symbols[i + 1] == Sym::Tok(r.clone()) {
                    out.push(merged.clone());
                    i += 2;
                } else {
                    out.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = out;
        }
        symbols
            .into_iter()
            .map(|s| match s {
                Sym::Byte(id) => id,
                Sym::Tok(s) => self.id_of.get(&s).copied().unwrap_or(self.unk),
            })
            .collect()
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
