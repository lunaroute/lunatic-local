//! Byte-level BPE tokenizer for `lunatic-local` supporting multiple model
//! pre-tokenizers with exact `llama.cpp` parity.

use anyhow::Result;
use std::collections::HashMap;

/// QWEN35 pre-tokenizer (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN35)
const PRE_QWEN35: &[&str] = &["(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
/// GPT4O / inkling2 pre-tokenizer (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_GPT4O)
const PRE_GPT4O: &[&str] = &["[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
/// FLINT 3-stage sequential pre-tokenizer (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_FLINT)
const PRE_FLINT: &[&str] = &[
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

pub struct Tokenizer {
    /// byte-encoded token text -> id
    id_of: HashMap<String, u32>,
    /// merge pair (byte-encoded left, right) -> rank (index in merges)
    rank_of: HashMap<(String, String), u32>,
    /// special tokens (control/user-defined, len > 2), longest-first
    specials: Vec<(String, u32)>,
    tok_text: Vec<String>,
    bos: Option<u32>,
    eos: u32,
    pre: &'static [&'static str],
    ignore_merges: bool,
}

impl Tokenizer {
    pub fn from_gguf(g: &gguf::Gguf) -> Result<Self> {
        let m = &g.meta;
        let tokens = m.get_str_array("tokenizer.ggml.tokens")
            .ok_or_else(|| anyhow::anyhow!("missing tokenizer.ggml.tokens"))?;
        let mut id_of = HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            id_of.insert(t.clone(), id as u32);
        }
        let mut rank_of = HashMap::new();
        if let Some(merges) = m.get_str_array("tokenizer.ggml.merges") {
            for (i, entry) in merges.iter().enumerate() {
                if let Some(sep) = entry.as_bytes()[1..].iter().position(|&c| c == b' ') {
                    let sep = sep + 1;
                    let (l, r) = (&entry[..sep], &entry[sep + 1..]);
                    rank_of.insert((l.to_string(), r.to_string()), i as u32);
                }
            }
        }
        let types = m.get_i32_array("tokenizer.ggml.token_type");
        let mut specials = Vec::new();
        for (id, t) in tokens.iter().enumerate() {
            let ty = types.as_ref().and_then(|v| v.get(id)).copied().unwrap_or(1);
            // ggml token types: 1=normal, 2=unknown, 3=control, 4=user-defined
            if ty >= 3 && t.len() > 2 {
                specials.push((t.clone(), id as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let pre_name = m.get_str("tokenizer.ggml.pre").unwrap_or("qwen35");
        let (pre, ignore_merges) = match pre_name {
            "inkling2" | "gpt-4o" => (PRE_GPT4O, true),
            "qwen4" => (PRE_QWEN35, true),
            "flint" => (PRE_FLINT, false),
            _ => (PRE_QWEN35, false),
        };
        let add_bos = m.get_bool("tokenizer.ggml.add_bos_token");
        let bos = if matches!(pre_name, "inkling2" | "qwen4" | "flint") || add_bos == Some(false) {
            None
        } else {
            m.get_u32("tokenizer.ggml.bos_token_id")
        };
        let eos = m.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        Ok(Self { id_of, rank_of, specials, tok_text: tokens, bos, eos, pre, ignore_merges })
    }

    /// Load a HuggingFace `tokenizer.json` (+ optional `config.json`) directory.
    pub fn from_hf_dir(dir: &std::path::Path) -> Result<Self> {
        use anyhow::Context;
        let raw = std::fs::read_to_string(dir.join("tokenizer.json"))
            .with_context(|| format!("missing {}/tokenizer.json", dir.display()))?;
        let root: serde_json::Value = serde_json::from_str(&raw).context("parse tokenizer.json")?;
        let model = root.get("model").context("tokenizer.json missing model")?;
        let vocab = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .context("tokenizer.json missing model.vocab")?;

        let added = root.get("added_tokens").and_then(|v| v.as_array());
        let mut max_id = 0usize;
        for (_, v) in vocab {
            let id = v.as_u64().context("non-u64 vocab id")? as usize;
            max_id = max_id.max(id);
        }
        if let Some(arr) = added {
            for item in arr {
                if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
                    max_id = max_id.max(id as usize);
                }
            }
        }

        let mut tok_text = vec![String::new(); max_id + 1];
        let mut id_of = HashMap::with_capacity(max_id + 1);
        for (tok, v) in vocab {
            let id = v.as_u64().unwrap() as u32;
            tok_text[id as usize] = tok.clone();
            id_of.insert(tok.clone(), id);
        }

        let mut specials = Vec::new();
        if let Some(arr) = added {
            for item in arr {
                let id = item.get("id").and_then(|v| v.as_u64()).context("added_token missing id")? as u32;
                let content = item.get("content").and_then(|v| v.as_str()).context("added_token missing content")?;
                let is_special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
                let encoded = Self::byte_encode(content.as_bytes());
                tok_text[id as usize] = encoded.clone();
                id_of.insert(encoded, id);
                if is_special && content.len() > 2 {
                    specials.push((content.to_string(), id));
                }
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut rank_of = HashMap::new();
        if let Some(merges) = model.get("merges").and_then(|v| v.as_array()) {
            for (i, entry) in merges.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some(sep) = s.as_bytes().get(1..).and_then(|b| b.iter().position(|&c| c == b' ')) {
                        let sep = sep + 1;
                        rank_of.insert((s[..sep].to_string(), s[sep + 1..].to_string()), i as u32);
                    }
                } else if let Some(pair) = entry.as_array() {
                    if pair.len() == 2 {
                        let l = pair[0].as_str().context("merge[0] not str")?;
                        let r = pair[1].as_str().context("merge[1] not str")?;
                        rank_of.insert((l.to_string(), r.to_string()), i as u32);
                    }
                }
            }
        }

        let cfg_val: Option<serde_json::Value> = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let model_type = cfg_val
            .as_ref()
            .and_then(|c| c.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("");
        let is_inkling = model_type.starts_with("inkling2") || id_of.contains_key("<|end_message|>");

        let parse_id = |v: &serde_json::Value| -> Option<u32> {
            v.as_u64()
                .map(|n| n as u32)
                .or_else(|| v.as_array()?.first()?.as_u64().map(|n| n as u32))
        };
        let cfg_eos = cfg_val.as_ref().and_then(|c| {
            c.get("eos_token_id")
                .and_then(parse_id)
                .or_else(|| c.get("text_config").and_then(|t| t.get("eos_token_id")).and_then(parse_id))
        });
        let cfg_bos = cfg_val.as_ref().and_then(|c| {
            c.get("bos_token_id")
                .and_then(parse_id)
                .or_else(|| c.get("text_config").and_then(|t| t.get("bos_token_id")).and_then(parse_id))
        });

        let (pre, ignore_merges, bos, eos) = if is_inkling {
            let fallback_eos = id_of.get("<|content_model_end_sampling|>").copied().unwrap_or(200_006);
            (PRE_GPT4O, true, None, cfg_eos.unwrap_or(fallback_eos))
        } else {
            let ign = model.get("ignore_merges").and_then(|v| v.as_bool()).unwrap_or(false);
            (PRE_QWEN35, ign, cfg_bos, cfg_eos.unwrap_or(2))
        };

        Ok(Self { id_of, rank_of, specials, tok_text, bos, eos, pre, ignore_merges })
    }

    pub fn bos(&self) -> Option<u32> { self.bos }
    pub fn eos(&self) -> u32 { self.eos }

    /// bytes -> gpt2 byte-encoder chars
    fn byte_encode(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let cpt = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                b as u32
            } else {
                256 + TABLE_EXTRA[b as usize] as u32
            };
            s.push(char::from_u32(cpt).unwrap());
        }
        s
    }

    /// bpe-merge one byte-encoded word into vocab pieces (llama.cpp's
    /// bigram queue as a rescan; word pieces are few)
    fn bpe(&self, word: &str) -> Vec<String> {
        if word.chars().count() <= 1 {
            return vec![word.to_string()];
        }
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            // lowest merge rank over adjacent pairs (leftmost on ties,
            // like the priority queue's stable order)
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len() - 1 {
                if let Some(&r) = self.rank_of.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.is_none() || r < best.unwrap().0 {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, li)) = best else { break };
            let joined = syms[li].clone() + &syms[li + 1];
            syms[li] = joined;
            syms.remove(li + 1);
        }
        syms
    }

    /// tokenize raw text; specials (like <|im_start|>) become single ids
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let res: Vec<fancy_regex::Regex> = self
            .pre
            .iter()
            .map(|p| fancy_regex::Regex::new(p))
            .collect::<std::result::Result<_, _>>()?;
        let mut out = Vec::new();
        let mut rest = text;
        while let Some((s, e, id)) = self.find_special(rest) {
            self.encode_plain(&rest[..s], &res, &mut out)?;
            out.push(id);
            rest = &rest[e..];
        }
        self.encode_plain(rest, &res, &mut out)?;
        Ok(out)
    }

    /// earliest special-token match in text (longest on position ties)
    fn find_special(&self, text: &str) -> Option<(usize, usize, u32)> {
        let mut best: Option<(usize, usize, u32)> = None;
        for (s, id) in &self.specials {
            if let Some(pos) = text.find(s.as_str()) {
                let better = match best {
                    None => true,
                    Some((bp, be, _)) => pos < bp || (pos == bp && s.len() > be - bp),
                };
                if better {
                    best = Some((pos, pos + s.len(), *id));
                }
            }
        }
        best
    }

    fn encode_plain(&self, text: &str, res: &[fancy_regex::Regex], out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        // Apply regexes sequentially like llama.cpp unicode_regex_split: matched spans are kept
        // as finalized pieces, unmatched gaps are passed to the next regex.
        let mut pieces: Vec<(&str, bool)> = vec![(text, false)];
        for re in res {
            let mut next = Vec::with_capacity(pieces.len() * 2);
            for (seg, done) in pieces {
                if done || seg.is_empty() {
                    if !seg.is_empty() {
                        next.push((seg, true));
                    }
                    continue;
                }
                let mut last = 0usize;
                for m in re.find_iter(seg).filter_map(|r| r.ok()) {
                    if m.start() > last {
                        next.push((&seg[last..m.start()], false));
                    }
                    next.push((m.as_str(), true));
                    last = m.end();
                }
                if last < seg.len() {
                    next.push((&seg[last..], false));
                }
            }
            pieces = next;
        }
        for (seg, _) in pieces {
            if seg.is_empty() {
                continue;
            }
            let word = Self::byte_encode(seg.as_bytes());
            if self.ignore_merges {
                if let Some(&id) = self.id_of.get(&word) {
                    out.push(id);
                    continue;
                }
            }
            for piece in self.bpe(&word) {
                match self.id_of.get(&piece) {
                    Some(&id) => out.push(id),
                    None => anyhow::bail!("piece {piece:?} not in vocab"),
                }
            }
        }
        Ok(())
    }

    /// ids -> raw bytes (the gpt2 byte map reversed); the streaming server
    /// slices this at utf-8 boundaries
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for &id in ids {
            let text = self.tok_text.get(id as usize)
                .ok_or_else(|| anyhow::anyhow!("token id {id} out of range"))?;
            for c in text.chars() {
                let cpt = c as u32;
                bytes.push(if cpt < 256 {
                    cpt as u8
                } else {
                    EXTRA_INV[(cpt - 256) as usize]
                });
            }
        }
        Ok(bytes)
    }

    /// ids -> text; specials included verbatim, lossy on invalid utf-8
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }
}

/// byte -> its index among non-printable bytes (gpt2 bytes_to_unicode)
static TABLE_EXTRA: [u8; 256] = build_table_extra();
static EXTRA_INV: [u8; 68] = build_extra_inv();

const fn printable(b: usize) -> bool {
    (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
}

const fn build_table_extra() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut b = 0usize;
    let mut n = 0u8;
    while b < 256 {
        if !printable(b) {
            t[b] = n;
            n += 1;
        }
        b += 1;
    }
    t
}

const fn build_extra_inv() -> [u8; 68] {
    let mut t = [0u8; 68];
    let mut b = 0usize;
    while b < 256 {
        if !printable(b) {
            t[TABLE_EXTRA[b] as usize] = b as u8;
        }
        b += 1;
    }
    t
}
