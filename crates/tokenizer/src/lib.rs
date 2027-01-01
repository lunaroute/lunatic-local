//! Byte-level BPE tokenizer for `lunatic-local` supporting multiple model
//! pre-tokenizers with exact `llama.cpp` parity.

use anyhow::Result;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic FxHash for hot BPE token & merge-pair lookups (zero external crates).
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517cc1b727220a95;
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(K);
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// QWEN35 pre-tokenizer (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_QWEN35)
const PRE_QWEN35: &[&str] = &["(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
/// QWEN2 pre-tokenizer (transformers Qwen2Tokenizer PRETOKENIZE_REGEX, paired with NFC normalization)
const PRE_QWEN2: &[&str] = &[r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"];
/// GPT4O / inkling2 pre-tokenizer (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_GPT4O)
const PRE_GPT4O: &[&str] = &["[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
// Hunyuan dense: split numbers, then CJK runs, then words and punctuation.
const PRE_HUNYUAN: &[&str] = &[
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r"[[:punct:]][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];
/// FLINT 3-stage sequential pre-tokenizer (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_FLINT)
const PRE_FLINT: &[&str] = &[
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];
/// Qwen3.x renderer-owned protocol markers resolved by `Tokenizer::tokenize_protocol_segment`.
/// The scanner resolves the earliest marker in the text, preferring the longest marker on
/// position ties regardless of table order; a marker absent from the vocabulary falls back to
/// ordinary BPE.
const QWEN35_PROTOCOL_TOKENS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
];

/// Qwen3.5/3.6/3.8 HF `model_type` values (`qwen35`, `qwen35moe`, `qwen3_5`, `qwen3_5_text`).
fn is_qwen35_model_type(s: &str) -> bool {
    s.starts_with("qwen35") || s.starts_with("qwen3_5")
}

/// Tekken / Pixtral 2-stage sequential pre-tokenizer (llama.cpp llama-vocab.cpp, LLAMA_VOCAB_PRE_TYPE_TEKKEN)
const PRE_PIXTRAL: &[&str] = &[
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "\\p{N}",
];

/// Tekken v15 (`tekken-num3`, Mistral 5 Nano / NemoChonk) pre-tokenizer splitting digits into right-aligned groups of 3.
const PRE_TEKKEN_NUM3: &[&str] = &[
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
];

/// Cached plain-text BPE tokenization with provably regex-boundary-invariant checkpoints
/// (`(byte_offset, token_offset)` at safe `\n` line boundaries) so prompts sharing
/// a long prefix reuse cached token IDs directly with bit-exact parity.
struct SegCacheEntry {
    hash: u64,
    text: String,
    toks: Vec<u32>,
    checkpoints: Vec<(usize, usize)>,
}

const SEG_CACHE_MAX_ENTRIES: usize = 24;
const SEG_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
const SEG_CP_STRIDE: usize = 1024;
const SEG_CP_TAIL_WINDOW: usize = 4096;
const SEG_CP_TAIL_STRIDE: usize = 64;

/// Splitting right after `\n` is 100% regex-boundary invariant for single-regex pre-tokenizers
/// (`PRE_QWEN35`, `PRE_QWEN2`, `PRE_GPT4O`, `PRE_TEKKEN_NUM3`) whenever:
/// 1. `bytes[idx]` is printable ASCII non-whitespace other than `'/'` (`[\r\n/]*` in GPT4O/Tekken
///    can consume a leading `'/'` after `\n`, whereas no branch crosses `\n` into any other
///    printable ASCII non-whitespace byte), or
/// 2. `bytes[idx]` is ASCII `' '` or `'\t'` and scanning horizontal spaces/tabs on that line hits
///    a printable ASCII non-whitespace byte before `\r`, `\n`, or EOF (ensuring `\s*[\r\n]+`
///    terminates at `\n` and cannot consume the indented line).
#[inline]
fn is_safe_split_boundary(bytes: &[u8], idx: usize) -> bool {
    if idx == 0 || idx >= bytes.len() || bytes[idx - 1] != b'\n' {
        return false;
    }
    let b = bytes[idx];
    if (0x21..=0x7E).contains(&b) && b != b'/' {
        return true;
    }
    if b == b' ' || b == b'\t' {
        let mut j = idx + 1;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        return j < bytes.len() && (0x21..=0x7E).contains(&bytes[j]);
    }
    false
}

#[inline]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    while i + 8 <= n {
        if a[i..i + 8] != b[i..i + 8] {
            break;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

pub struct Tokenizer {
    /// byte-encoded token text -> id
    id_of: HashMap<String, u32>,
    /// complete merge entry (`"left right"`) -> rank (index in merges)
    rank_of: HashMap<Box<str>, u32>,
    /// E14-FAST-BPE: raw byte slice -> id (for tokens whose `byte_encode(raw) == tok_text`, zero-alloc lookup!)
    raw_id_of: FxMap<Box<[u8]>, u32>,
    /// E14-FAST-BPE: single raw byte `0..255` -> token id
    byte_ids: [u32; 256],
    has_all_byte_ids: bool,
    /// Vocabulary carries explicit merge ranks (not tiktoken rank-by-id).
    has_merges: bool,
    /// Number of merge entries `pair_merge` was built from.
    merge_count: usize,
    /// E14-FAST-BPE: `(left_id << 32) | right_id` -> `(rank, merged_id)` for zero-alloc integer BPE
    pair_merge: FxMap<u64, (u32, u32)>,
    /// Pre-decoded raw bytes per token id for O(1) zero-char-loop streaming decode
    tok_raw: Vec<Box<[u8]>>,
    /// special tokens (control/user-defined, len > 2), longest-first
    specials: Vec<(String, u32)>,
    all_specials_lt: bool,
    /// exact special-token string -> id (for O(1) control token lookup)
    special_id_of: HashMap<String, u32>,
    /// Qwen3.x protocol markers resolved from the vocabulary once at construction,
    /// longest-first (every marker starts with `<`), for linear protocol segmentation.
    protocol_markers: Vec<(&'static str, u32)>,
    bos: Option<u32>,
    eos: u32,
    extra_stops: Vec<u32>,
    is_qwen4: bool,
    is_qwen35: bool,
    is_dory2: bool,
    /// Nemotron-H ships a Tekken (`pixtral`) tokenizer but speaks ChatML, not the Mistral protocol.
    is_nemotron_h: bool,
    is_tekken: bool,
    is_gpt4o_pre: bool,
    is_neutrino: bool,
    res: Vec<fancy_regex::Regex>,
    ignore_merges: bool,
    normalize_nfc: bool,
    seg_cache: std::sync::Mutex<Vec<SegCacheEntry>>,
}

impl Tokenizer {
    fn decode_gpt2_piece(text: &str) -> Option<Vec<u8>> {
        let mut bytes = Vec::with_capacity(text.len());
        for c in text.chars() {
            let cpt = c as u32;
            bytes.push(if cpt < 256 {
                cpt as u8
            } else {
                *EXTRA_INV.get((cpt - 256) as usize)?
            });
        }
        Some(bytes)
    }

    fn build_fast_tables<S: AsRef<str>>(
        tokens: &[S],
        id_of: &HashMap<String, u32>,
        rank_of: &HashMap<Box<str>, u32>,
    ) -> (FxMap<Box<[u8]>, u32>, [u32; 256], bool, FxMap<u64, (u32, u32)>, Vec<Box<[u8]>>) {
        let mut raw_id_of: FxMap<Box<[u8]>, u32> = FxMap::with_capacity_and_hasher(tokens.len(), Default::default());
        let mut tok_raw: Vec<Box<[u8]>> = Vec::with_capacity(tokens.len());
        for (id, ts) in tokens.iter().enumerate() {
            let t = ts.as_ref();
            if let Some(raw) = Self::decode_gpt2_piece(t) {
                if Self::byte_encode(&raw) == t {
                    raw_id_of.insert(raw.clone().into_boxed_slice(), id as u32);
                }
                tok_raw.push(raw.into_boxed_slice());
            } else {
                tok_raw.push(t.as_bytes().to_vec().into_boxed_slice());
            }
        }
        let mut byte_ids = [u32::MAX; 256];
        let mut has_all = true;
        for b in 0u8..=255u8 {
            if let Some(&id) = raw_id_of.get(&[b][..]) {
                byte_ids[b as usize] = id;
            } else {
                has_all = false;
            }
        }
        let mut pair_merge: FxMap<u64, (u32, u32)> = FxMap::with_capacity_and_hasher(rank_of.len(), Default::default());
        if !rank_of.is_empty() {
            let mut joined = String::with_capacity(64);
            for (entry, &rank) in rank_of {
                if let Some(sep) = entry.as_bytes().get(1..).and_then(|b| b.iter().position(|&c| c == b' ')) {
                    let sep = sep + 1;
                    let (l, r) = (&entry[..sep], &entry[sep + 1..]);
                    if let (Some(&lid), Some(&rid)) = (id_of.get(l), id_of.get(r)) {
                        joined.clear();
                        joined.push_str(l);
                        joined.push_str(r);
                        if let Some(&mid) = id_of.get(&joined) {
                            pair_merge.insert(((lid as u64) << 32) | (rid as u64), (rank, mid));
                        }
                    }
                }
            }
        }
        (raw_id_of, byte_ids, has_all, pair_merge, tok_raw)
    }
    pub fn from_gguf(g: &gguf::Gguf) -> Result<Self> {
        let m = &g.meta;
        let tokens = m.get_str_refs("tokenizer.ggml.tokens")
            .ok_or_else(|| anyhow::anyhow!("missing tokenizer.ggml.tokens"))?;
        let arch = m.get_str("general.architecture").unwrap_or("");
        let pre_name = match m.get_str("tokenizer.ggml.pre").unwrap_or("qwen35") {
            // AtomicChat labels the identical Meta Glimmer vocabulary/merges llama4.
            "llama4" if arch == "muse-glimmer" => "inkling2",
            name => name,
        };
        let is_tekken = matches!(pre_name, "pixtral" | "tekken" | "tekken-num3") || arch == "nemochonk";
        let types = m.get_i32_array("tokenizer.ggml.token_type");
        let mut id_of = HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            let ty = types.as_ref().and_then(|v| v.get(id)).copied().unwrap_or(1);
            if !(is_tekken && ty >= 3) {
                id_of.insert(t.to_string(), id as u32);
            }
        }
        let mut rank_of: HashMap<Box<str>, u32> = HashMap::new();
        if !is_tekken {
            if let Some(merges) = m.get_str_refs("tokenizer.ggml.merges") {
                for (i, entry) in merges.iter().enumerate() {
                    if entry.as_bytes().get(1..).is_some_and(|b| b.iter().any(|&c| c == b' ')) {
                        rank_of.entry((*entry).into()).or_insert(i as u32);
                    }
                }
            }
        }
        let mut specials = Vec::new();
        let mut special_id_of = HashMap::new();
        for (id, t) in tokens.iter().enumerate() {
            let ty = types.as_ref().and_then(|v| v.get(id)).copied().unwrap_or(1);
            // ggml token types: 1=normal, 2=unknown, 3=control, 4=user-defined
            let keep_special = if is_tekken { ty >= 3 && !t.is_empty() } else { ty >= 3 && t.len() > 2 };
            if keep_special {
                specials.push((t.to_string(), id as u32));
                special_id_of.insert(t.to_string(), id as u32);
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let is_qwen4 = pre_name == "qwen4" || arch == "qwen4exp";
        let is_qwen35 = arch == "qwen35" || arch == "qwen35moe";
        let is_dory2 = arch == "dory2";
        let is_nemotron_h = arch == "nemotron_h" || arch == "nemotron_h_moe";
        let (pre, ignore_merges) = match pre_name {
            // llama.cpp's Inkling converter writes `"inkling"`; older exports used `"inkling2"`.
            "inkling2" | "inkling" | "gpt-4o" => (PRE_GPT4O, true),
            "qwen4" => (PRE_QWEN35, true),
            "flint" => (PRE_FLINT, false),
            "hunyuan-dense" => (PRE_HUNYUAN, false),
            "pixtral" | "tekken" => (PRE_PIXTRAL, true),
            "tekken-num3" => (PRE_TEKKEN_NUM3, true),
            // Missing/unrecognized `tokenizer.ggml.pre`: fall back to the architecture instead
            // of silently selecting the Qwen3.5 pre-tokenizer for Inkling/Flint/NemoChonk weights.
            _ => match arch {
                "inkling2_loop" | "inkling2" | "muse-glimmer" => (PRE_GPT4O, true),
                "flint" => (PRE_FLINT, false),
                "nemochonk" => (PRE_TEKKEN_NUM3, true),
                _ => (PRE_QWEN35, is_qwen4),
            },
        };
        let add_bos = m.get_bool("tokenizer.ggml.add_bos_token");
        let bos = if matches!(pre_name, "inkling2" | "inkling" | "qwen4" | "flint")
            || matches!(arch, "inkling2_loop" | "inkling2" | "flint")
            || is_qwen4
            || add_bos == Some(false)
        {
            None
        } else {
            m.get_u32("tokenizer.ggml.bos_token_id")
        };
        let mut eos = m.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(2);
        let mut extra_stops = Vec::new();
        if is_qwen4 {
            if let Some(&im_end) = special_id_of.get("<|im_end|>") {
                eos = im_end;
            }
            if let Some(&eot) = special_id_of.get("<|endoftext|>") {
                if eot != eos {
                    extra_stops.push(eot);
                }
            }
        }
        let res: Vec<fancy_regex::Regex> = pre
            .iter()
            .map(|p| fancy_regex::Regex::new(p))
            .collect::<std::result::Result<_, _>>()?;
        let (mut raw_id_of, byte_ids, has_all_byte_ids, pair_merge, mut tok_raw) =
            Self::build_fast_tables(&tokens, &id_of, &rank_of);
        if is_tekken {
            for (id, t) in tokens.iter().enumerate() {
                let ty = types.as_ref().and_then(|v| v.get(id)).copied().unwrap_or(1);
                if ty >= 3 {
                    if let Some(raw) = Self::decode_gpt2_piece(t) {
                        if raw_id_of.get(raw.as_slice()) == Some(&(id as u32)) {
                            raw_id_of.remove(raw.as_slice());
                        }
                    }
                    tok_raw[id] = t.as_bytes().to_vec().into_boxed_slice();
                }
            }
        }
        let all_specials_lt = !specials.is_empty() && specials.iter().all(|(s, _)| s.as_bytes().first() == Some(&b'<'));
        let protocol_markers = Self::resolve_protocol_markers(&special_id_of, &id_of);
        let has_merges = !rank_of.is_empty();
        let merge_count = rank_of.len();
        // When the integer merge path covers the whole vocabulary, the string maps only
        // feed debug/legacy fallbacks; drop them to keep multi-megabyte maps out of RAM.
        if has_merges
            && has_all_byte_ids
            && pair_merge.len() == merge_count
            && std::env::var("LUNATIC_FAST_BPE").ok().as_deref() != Some("0")
        {
            id_of = HashMap::new();
            rank_of = HashMap::new();
        }
        Ok(Self {
            id_of,
            rank_of,
            raw_id_of,
            byte_ids,
            has_all_byte_ids,
            has_merges,
            merge_count,
            pair_merge,
            tok_raw,
            specials,
            all_specials_lt,
            special_id_of,
            protocol_markers,
            bos,
            eos,
            extra_stops,
            is_qwen4,
            is_qwen35,
            is_dory2,
            is_nemotron_h,
            is_tekken,
            is_neutrino: false,
            is_gpt4o_pre: std::ptr::eq(pre, PRE_GPT4O),
            res,
            ignore_merges,
            normalize_nfc: false,
            seg_cache: std::sync::Mutex::new(Vec::with_capacity(16)),
        })
    }

    /// Load a Mistral Tekken (`tekken.json`) tokenizer directly (`default_num_special_tokens` special IDs
    /// followed by `rank`-ordered base64 BPE vocabulary pieces, with anti-injection control-token separation).
    pub fn from_tekken_file(path: &std::path::Path) -> Result<Self> {
        use anyhow::Context;

        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read {}", path.display()))?;
        let root: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", path.display()))?;
        let cfg = root.get("config").context("tekken.json missing config")?;
        let pattern = cfg
            .get("pattern")
            .and_then(|v| v.as_str())
            .context("tekken.json missing config.pattern")?;
        let num_special = cfg
            .get("default_num_special_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(1000) as usize;
        let default_vocab_size = cfg
            .get("default_vocab_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(262_144) as usize;
        let num_ordinary = default_vocab_size.saturating_sub(num_special);

        let vocab_arr = root
            .get("vocab")
            .and_then(|v| v.as_array())
            .context("tekken.json missing vocab array")?;
        let mut tok_raw: Vec<Box<[u8]>> = vec![Box::default(); default_vocab_size];
        let mut id_of = HashMap::with_capacity(num_ordinary);
        let mut raw_id_of: FxMap<Box<[u8]>, u32> =
            FxMap::with_capacity_and_hasher(num_ordinary, Default::default());
        let mut byte_ids = [u32::MAX; 256];

        for item in vocab_arr {
            let rank = item
                .get("rank")
                .and_then(|v| v.as_u64())
                .context("tekken vocab entry missing rank")? as usize;
            if rank >= num_ordinary {
                continue;
            }
            let b64 = item
                .get("token_bytes")
                .and_then(|v| v.as_str())
                .context("tekken vocab entry missing token_bytes")?;
            let bytes = decode_base64(b64).context("tekken vocab invalid base64")?;
            let id = (num_special + rank) as u32;
            let enc = Self::byte_encode(&bytes);
            if bytes.len() == 1 && byte_ids[bytes[0] as usize] == u32::MAX {
                byte_ids[bytes[0] as usize] = id;
            }
            id_of.insert(enc, id);
            raw_id_of.insert(bytes.clone().into_boxed_slice(), id);
            tok_raw[id as usize] = bytes.into_boxed_slice();
        }
        let has_all_byte_ids = byte_ids.iter().all(|&x| x != u32::MAX);

        let mut specials = Vec::new();
        let mut special_id_of = HashMap::new();
        if let Some(sp_arr) = root.get("special_tokens").and_then(|v| v.as_array()) {
            for item in sp_arr {
                let rank = item
                    .get("rank")
                    .and_then(|v| v.as_u64())
                    .context("tekken special_tokens entry missing rank")? as usize;
                if rank >= num_special {
                    continue;
                }
                let s = item
                    .get("token_str")
                    .and_then(|v| v.as_str())
                    .context("tekken special_tokens entry missing token_str")?;
                let id = rank as u32;
                tok_raw[id as usize] = s.as_bytes().to_vec().into_boxed_slice();
                special_id_of.insert(s.to_string(), id);
                if !s.is_empty() {
                    specials.push((s.to_string(), id));
                }
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let bos = special_id_of.get("<s>").copied();
        let eos = special_id_of.get("</s>").copied().unwrap_or(2);
        let res = vec![fancy_regex::Regex::new(pattern)?];

        let all_specials_lt = !specials.is_empty() && specials.iter().all(|(s, _)| s.as_bytes().first() == Some(&b'<'));
        let protocol_markers = Self::resolve_protocol_markers(&special_id_of, &id_of);
        Ok(Self {
            id_of,
            rank_of: HashMap::new(),
            raw_id_of,
            byte_ids,
            has_all_byte_ids,
            has_merges: false,
            merge_count: 0,
            pair_merge: FxMap::default(),
            tok_raw,
            specials,
            all_specials_lt,
            special_id_of,
            protocol_markers,
            bos,
            eos,
            extra_stops: Vec::new(),
            is_qwen4: false,
            is_qwen35: false,
            is_dory2: false,
            is_nemotron_h: false,
            is_tekken: true,
            is_neutrino: false,
            is_gpt4o_pre: false,
            res,
            ignore_merges: true,
            normalize_nfc: false,
            seg_cache: std::sync::Mutex::new(Vec::with_capacity(16)),
        })
    }

    /// Load a HuggingFace `tokenizer.json`, `tokenizer-compat/tokenizer.json`,
    /// `tekken.json`, `vocab.json` + `merges.txt`, or `tiktoken.model` + `tokenizer_config.json` directory.
    pub fn from_hf_dir(dir: &std::path::Path) -> Result<Self> {
        if dir.join("tekken.json").is_file() {
            return Self::from_tekken_file(&dir.join("tekken.json"));
        }
        use anyhow::Context;

        let cfg_val: Option<serde_json::Value> = std::fs::read_to_string(dir.join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let tok_cfg_val: Option<serde_json::Value> = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .or_else(|_| std::fs::read_to_string(dir.join("tokenizer-compat/tokenizer_config.json")))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());

        let model_type = cfg_val
            .as_ref()
            .and_then(|c| c.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("");
        let tok_class = tok_cfg_val
            .as_ref()
            .and_then(|c| c.get("tokenizer_class").and_then(|v| v.as_str()))
            .unwrap_or("");

        let tok_json_path = if dir.join("tokenizer.json").is_file() {
            Some(dir.join("tokenizer.json"))
        } else if dir.join("tokenizer-compat/tokenizer.json").is_file() {
            Some(dir.join("tokenizer-compat/tokenizer.json"))
        } else {
            None
        };

        // Dedicated Qwen2 `vocab.json` + `merges.txt` + `tokenizer_config.json` loader (e.g. Qwen3-TTS).
        if tok_json_path.is_none() && dir.join("vocab.json").is_file() && dir.join("merges.txt").is_file() {
            return Self::from_qwen2_vocab_dir(dir, cfg_val.as_ref(), tok_cfg_val.as_ref());
        }

        let mut rank_of = HashMap::new();
        let mut specials = Vec::new();
        let mut special_id_of = HashMap::new();
        let mut tok_text: Vec<String>;
        let mut id_of: HashMap<String, u32>;
        let json_ignore_merges: bool;

        if let Some(tj_path) = tok_json_path {
            let raw = std::fs::read_to_string(&tj_path)
                .with_context(|| format!("read {}", tj_path.display()))?;
            let root: serde_json::Value = serde_json::from_str(&raw).context("parse tokenizer.json")?;
            let model = root.get("model").context("tokenizer.json missing model")?;
            json_ignore_merges = model.get("ignore_merges").and_then(|v| v.as_bool()).unwrap_or(false);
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

            tok_text = vec![String::new(); max_id + 1];
            id_of = HashMap::with_capacity(max_id + 1);
            for (tok, v) in vocab {
                let id = v.as_u64().unwrap() as u32;
                tok_text[id as usize] = tok.clone();
                id_of.insert(tok.clone(), id);
            }

            if let Some(arr) = added {
                for item in arr {
                    let id = item.get("id").and_then(|v| v.as_u64()).context("added_token missing id")? as u32;
                    let content = item.get("content").and_then(|v| v.as_str()).context("added_token missing content")?;
                    let is_special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
                    let encoded = Self::byte_encode(content.as_bytes());
                    tok_text[id as usize] = encoded.clone();
                    id_of.insert(encoded, id);
                    if is_special {
                        special_id_of.insert(content.to_string(), id);
                        if content.len() > 2 {
                            specials.push((content.to_string(), id));
                        }
                    }
                }
            }

            if let Some(merges) = model.get("merges").and_then(|v| v.as_array()) {
                for (i, entry) in merges.iter().enumerate() {
                    if let Some(s) = entry.as_str() {
                        if s.as_bytes().get(1..).and_then(|b| b.iter().position(|&c| c == b' ')).is_some() {
                            rank_of.insert(Box::<str>::from(s), i as u32);
                        }
                    } else if let Some(pair) = entry.as_array() {
                        if pair.len() == 2 {
                            let l = pair[0].as_str().context("merge[0] not str")?;
                            let r = pair[1].as_str().context("merge[1] not str")?;
                            rank_of.insert(format!("{l} {r}").into_boxed_str(), i as u32);
                        }
                    }
                }
            }
        } else if dir.join("tiktoken.model").is_file() {
            let tt_raw = std::fs::read_to_string(dir.join("tiktoken.model"))
                .with_context(|| format!("read {}/tiktoken.model", dir.display()))?;
            json_ignore_merges = true;
            let mut entries: Vec<(u32, String)> = Vec::new();
            let mut max_id = 0usize;
            for line in tt_raw.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let mut it = line.split_whitespace();
                let b64 = it.next().context("tiktoken.model missing b64 token")?;
                let rank: u32 = it
                    .next()
                    .context("tiktoken.model missing rank")?
                    .parse()
                    .context("tiktoken.model invalid rank")?;
                let raw_bytes = decode_base64(b64).context("tiktoken.model invalid base64")?;
                let enc = Self::byte_encode(&raw_bytes);
                max_id = max_id.max(rank as usize);
                entries.push((rank, enc));
            }
            let added_dec = tok_cfg_val
                .as_ref()
                .and_then(|c| c.get("added_tokens_decoder"))
                .and_then(|v| v.as_object());
            if let Some(map) = added_dec {
                for k in map.keys() {
                    if let Ok(id) = k.parse::<usize>() {
                        max_id = max_id.max(id);
                    }
                }
            }
            tok_text = vec![String::new(); max_id + 1];
            id_of = HashMap::with_capacity(max_id + 1);
            for (rank, enc) in entries {
                tok_text[rank as usize] = enc.clone();
                id_of.insert(enc, rank);
            }
            if let Some(map) = added_dec {
                for (k, item) in map {
                    let id: u32 = k.parse().context("added_tokens_decoder non-u32 key")?;
                    let content = item.get("content").and_then(|v| v.as_str()).context("added_token missing content")?;
                    let is_special = item.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
                    let enc = Self::byte_encode(content.as_bytes());
                    tok_text[id as usize] = enc.clone();
                    id_of.insert(enc, id);
                    if is_special {
                        special_id_of.insert(content.to_string(), id);
                        if content.len() > 2 {
                            specials.push((content.to_string(), id));
                        }
                    }
                }
            }
        } else {
            anyhow::bail!(
                "missing tokenizer.json (or tokenizer-compat/tokenizer.json or tiktoken.model) in {}",
                dir.display()
            );
        }

        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let is_qwen35 = is_qwen35_model_type(model_type)
            || cfg_val
                .as_ref()
                .and_then(|c| c.get("text_config"))
                .and_then(|t| t.get("model_type"))
                .and_then(|v| v.as_str())
                .is_some_and(is_qwen35_model_type);
        let is_glimmer = matches!(model_type, "muse_glimmer" | "muse_glimmer_text")
            || cfg_val
                .as_ref()
                .and_then(|c| c.get("text_config"))
                .and_then(|t| t.get("model_type"))
                .and_then(|v| v.as_str())
                .is_some_and(|s| matches!(s, "muse_glimmer" | "muse_glimmer_text"))
            || cfg_val
                .as_ref()
                .and_then(|c| c.get("architectures"))
                .and_then(|v| v.as_array())
                .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("MuseGlimmerForConditionalGeneration")));
        let is_inkling = model_type.starts_with("inkling2") || special_id_of.contains_key("<|end_message|>");
        let is_qwen4 = !is_inkling
            && !is_glimmer
            && (model_type.starts_with("qwen4")
                || tok_class == "Qwen4Tokenizer"
                || cfg_val
                    .as_ref()
                    .and_then(|c| c.get("text_config"))
                    .and_then(|t| t.get("model_type"))
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| s.starts_with("qwen4")));

        let is_ministral3 = matches!(model_type, "ministral3" | "mistral3")
            || cfg_val
                .as_ref()
                .and_then(|c| c.get("architectures"))
                .and_then(|v| v.as_array())
                .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("NemotronForDecision")));
        if is_ministral3 {
            // Mirror `from_gguf`: keep Tekken special tokens out of `id_of`/`raw_id_of` so
            // `encode_no_special` never matches special tokens on untrusted text.
            for (content, &id) in &special_id_of {
                let encoded = Self::byte_encode(content.as_bytes());
                if id_of.get(&encoded) == Some(&id) {
                    id_of.remove(&encoded);
                }
            }
        }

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
        let add_bos = tok_cfg_val
            .as_ref()
            .and_then(|c| c.get("add_bos_token"))
            .and_then(|v| v.as_bool());
        let cfg_bos = if add_bos == Some(false) {
            None
        } else {
            cfg_val.as_ref().and_then(|c| {
                c.get("bos_token_id")
                    .and_then(parse_id)
                    .or_else(|| c.get("text_config").and_then(|t| t.get("bos_token_id")).and_then(parse_id))
            })
        };

        let mut extra_stops = Vec::new();
        let (pre, ignore_merges, bos, eos) = if is_inkling {
            let fallback_eos = special_id_of
                .get("<|content_model_end_sampling|>")
                .or_else(|| id_of.get("<|content_model_end_sampling|>"))
                .copied()
                .unwrap_or(200_006);
            (PRE_GPT4O, true, None, cfg_eos.unwrap_or(fallback_eos))
        } else if is_glimmer {
            let fallback_eos = special_id_of
                .get("<|end_of_text|>")
                .or_else(|| id_of.get("<|end_of_text|>"))
                .copied()
                .unwrap_or(200_001);
            (PRE_GPT4O, true, None, cfg_eos.unwrap_or(fallback_eos))
        } else if is_qwen4 {
            let im_end = special_id_of
                .get("<|im_end|>")
                .or_else(|| id_of.get("<|im_end|>"))
                .copied();
            let eot = special_id_of
                .get("<|endoftext|>")
                .or_else(|| id_of.get("<|endoftext|>"))
                .copied();
            let primary_eos = im_end.or(cfg_eos).or(eot).unwrap_or(248_046);
            if let Some(e) = eot {
                if e != primary_eos {
                    extra_stops.push(e);
                }
            }
            if let Some(ce) = cfg_eos {
                if ce != primary_eos && !extra_stops.contains(&ce) {
                    extra_stops.push(ce);
                }
            }
            (PRE_QWEN35, true, None, primary_eos)
        } else if is_ministral3 {
            (PRE_PIXTRAL, true, cfg_bos, cfg_eos.unwrap_or(2))
        } else {
            (PRE_QWEN35, json_ignore_merges, cfg_bos, cfg_eos.unwrap_or(2))
        };

        let res: Vec<fancy_regex::Regex> = pre
            .iter()
            .map(|p| fancy_regex::Regex::new(p))
            .collect::<std::result::Result<_, _>>()?;
        let (raw_id_of, byte_ids, has_all_byte_ids, pair_merge, tok_raw) =
            Self::build_fast_tables(&tok_text, &id_of, &rank_of);
        let all_specials_lt = !specials.is_empty() && specials.iter().all(|(s, _)| s.as_bytes().first() == Some(&b'<'));
        let protocol_markers = Self::resolve_protocol_markers(&special_id_of, &id_of);
        let has_merges = !rank_of.is_empty();
        let merge_count = rank_of.len();
        if has_merges
            && has_all_byte_ids
            && pair_merge.len() == merge_count
            && std::env::var("LUNATIC_FAST_BPE").ok().as_deref() != Some("0")
        {
            id_of = HashMap::new();
            rank_of = HashMap::new();
        }
        Ok(Self {
            id_of,
            rank_of,
            raw_id_of,
            byte_ids,
            has_all_byte_ids,
            has_merges,
            merge_count,
            pair_merge,
            tok_raw,
            specials,
            all_specials_lt,
            special_id_of,
            protocol_markers,
            bos,
            eos,
            extra_stops,
            is_qwen4,
            is_qwen35,
            is_dory2: false,
            is_nemotron_h: false,
            is_tekken: is_ministral3,
            is_neutrino: model_type == "neutrino2",
            is_gpt4o_pre: is_inkling || is_glimmer,
            res,
            ignore_merges,
            normalize_nfc: false,
            seg_cache: std::sync::Mutex::new(Vec::with_capacity(16)),
        })
    }

    /// Load a Qwen2 byte-level BPE tokenizer from `vocab.json` + `merges.txt` + optional `tokenizer_config.json`.
    /// Uses `PRE_QWEN2` + Unicode NFC normalization, preserves merge rank order (skipping `#version` only if
    /// present), handles sparse `added_tokens_decoder` IDs, and keeps `ignore_merges = false`.
    fn from_qwen2_vocab_dir(
        dir: &std::path::Path,
        cfg_val: Option<&serde_json::Value>,
        tok_cfg_val: Option<&serde_json::Value>,
    ) -> Result<Self> {
        use anyhow::Context;

        let vocab_path = dir.join("vocab.json");
        let vocab_raw = std::fs::read_to_string(&vocab_path)
            .with_context(|| format!("read {}", vocab_path.display()))?;
        let vocab_val: serde_json::Value =
            serde_json::from_str(&vocab_raw).context("parse vocab.json")?;
        let vocab = vocab_val
            .as_object()
            .context("vocab.json must be a JSON object")?;

        let mut max_id = 0usize;
        for (_, v) in vocab {
            let id = v.as_u64().context("non-u64 vocab id in vocab.json")? as usize;
            max_id = max_id.max(id);
        }

        let added_dec = tok_cfg_val
            .and_then(|c| c.get("added_tokens_decoder"))
            .and_then(|v| v.as_object());
        if let Some(map) = added_dec {
            for k in map.keys() {
                let id: usize = k.parse().context("added_tokens_decoder non-numeric key")?;
                max_id = max_id.max(id);
            }
        }

        let mut tok_text = vec![String::new(); max_id + 1];
        let mut id_of = HashMap::with_capacity(vocab.len() + added_dec.map_or(0, |m| m.len()));
        for (tok, v) in vocab {
            let id = v.as_u64().unwrap() as u32;
            tok_text[id as usize] = tok.clone();
            id_of.insert(tok.clone(), id);
        }

        let mut specials = Vec::new();
        let mut special_id_of = HashMap::new();
        if let Some(map) = added_dec {
            for (k, item) in map {
                let id: u32 = k.parse().context("added_tokens_decoder non-u32 key")?;
                let content = item
                    .get("content")
                    .and_then(|v| v.as_str())
                    .context("added_token missing content")?;
                let is_special = item
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let enc = Self::byte_encode(content.as_bytes());
                tok_text[id as usize] = enc.clone();
                id_of.insert(enc, id);
                if is_special {
                    special_id_of.insert(content.to_string(), id);
                    if !content.is_empty() {
                        specials.push((content.to_string(), id));
                    }
                }
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let merges_path = dir.join("merges.txt");
        let merges_raw = std::fs::read_to_string(&merges_path)
            .with_context(|| format!("read {}", merges_path.display()))?;
        let mut rank_of = HashMap::new();
        let mut rank = 0u32;
        for (idx, line) in merges_raw.lines().enumerate() {
            if idx == 0 && line.starts_with("#version") {
                continue;
            }
            if line.is_empty() {
                continue;
            }
            if line.as_bytes().get(1..).and_then(|b| b.iter().position(|&c| c == b' ')).is_some() {
                rank_of.insert(Box::<str>::from(line), rank);
                rank += 1;
            }
        }

        let parse_tok_str = |v: &serde_json::Value| -> Option<u32> {
            v.as_u64()
                .map(|n| n as u32)
                .or_else(|| v.as_str().and_then(|s| special_id_of.get(s).copied()))
        };
        let add_bos = tok_cfg_val
            .and_then(|c| c.get("add_bos_token"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let bos = if add_bos {
            tok_cfg_val
                .and_then(|c| c.get("bos_token"))
                .and_then(parse_tok_str)
                .or_else(|| cfg_val.and_then(|c| c.get("bos_token_id")).and_then(parse_tok_str))
        } else {
            None
        };
        let eos = tok_cfg_val
            .and_then(|c| c.get("eos_token"))
            .and_then(parse_tok_str)
            .or_else(|| special_id_of.get("<|im_end|>").copied())
            .or_else(|| special_id_of.get("<|endoftext|>").copied())
            .unwrap_or(151_645);

        let res: Vec<fancy_regex::Regex> = PRE_QWEN2
            .iter()
            .map(|p| fancy_regex::Regex::new(p))
            .collect::<std::result::Result<_, _>>()?;
        let (raw_id_of, byte_ids, has_all_byte_ids, pair_merge, tok_raw) =
            Self::build_fast_tables(&tok_text, &id_of, &rank_of);
        let all_specials_lt = !specials.is_empty() && specials.iter().all(|(s, _)| s.as_bytes().first() == Some(&b'<'));
        let model_type = cfg_val
            .and_then(|c| c.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let is_qwen35 = is_qwen35_model_type(model_type)
            || cfg_val
                .and_then(|c| c.get("text_config"))
                .and_then(|t| t.get("model_type"))
                .and_then(|v| v.as_str())
                .is_some_and(is_qwen35_model_type);
        let protocol_markers = Self::resolve_protocol_markers(&special_id_of, &id_of);
        let has_merges = !rank_of.is_empty();
        let merge_count = rank_of.len();
        if has_merges
            && has_all_byte_ids
            && pair_merge.len() == merge_count
            && std::env::var("LUNATIC_FAST_BPE").ok().as_deref() != Some("0")
        {
            id_of = HashMap::new();
            rank_of = HashMap::new();
        }
        Ok(Self {
            id_of,
            rank_of,
            raw_id_of,
            byte_ids,
            has_all_byte_ids,
            has_merges,
            merge_count,
            pair_merge,
            tok_raw,
            specials,
            all_specials_lt,
            special_id_of,
            protocol_markers,
            bos,
            eos,
            extra_stops: Vec::new(),
            is_qwen4: false,
            is_qwen35,
            is_dory2: false,
            is_nemotron_h: false,
            is_tekken: false,
            is_neutrino: false,
            is_gpt4o_pre: false,
            res,
            ignore_merges: false,
            normalize_nfc: true,
            seg_cache: std::sync::Mutex::new(Vec::with_capacity(16)),
        })
    }

    pub fn bos(&self) -> Option<u32> { self.bos }
    pub fn eos(&self) -> u32 { self.eos }
    pub fn extra_stops(&self) -> &[u32] { &self.extra_stops }
    pub fn is_qwen4(&self) -> bool { self.is_qwen4 }
    pub fn is_qwen35(&self) -> bool { self.is_qwen35 }
    pub fn is_dory2(&self) -> bool { self.is_dory2 }
    pub fn is_neutrino(&self) -> bool { self.is_neutrino }
    pub fn is_nemotron_h(&self) -> bool { self.is_nemotron_h }
    /// Mark a tokenizer read from a HuggingFace directory as Dory 2.0's: `tokenizer.json` and
    /// `tekken.json` do not carry the architecture, so `from_hf_dir` cannot derive the flag.
    pub fn set_dory2(&mut self, on: bool) { self.is_dory2 = on; }
    pub fn is_tekken(&self) -> bool { self.is_tekken }

    /// Canonical all-or-nothing `<tool_call>` / `</tool_call>` pair for Qwen3.x/Qwen4/Dory 2.0 tool
    /// protocol parsing. Both IDs must exist so a half-enabled parser is impossible.
    pub fn qwen_tool_call_ids(&self) -> Option<(u32, u32)> {
        if !(self.is_qwen4 || self.is_qwen35 || self.is_dory2) {
            return None;
        }
        Some((self.special_id("<tool_call>")?, self.special_id("</tool_call>")?))
    }
    pub fn vocab_size(&self) -> usize { self.tok_raw.len() }

    /// Look up an exact special/control token ID (e.g. `"<think>"`, `"</think>"`, `"<tool_call>"`).
    pub fn special_id(&self, content: &str) -> Option<u32> {
        self.special_id_of
            .get(content)
            .copied()
            .or_else(|| self.raw_id_of.get(content.as_bytes()).copied())
            .or_else(|| {
                (!self.id_of.is_empty())
                    .then(|| self.id_of.get(&Self::byte_encode(content.as_bytes())).copied())
                    .flatten()
            })
    }

    pub fn is_special_id(&self, id: u32) -> bool {
        self.special_id_of.values().any(|&sid| sid == id)
    }

    /// Zero-allocation pre-decoded raw bytes for a single token id (O(1)).
    #[inline]
    pub fn token_bytes_slice(&self, id: u32) -> Option<&[u8]> {
        self.tok_raw.get(id as usize).map(|b| b.as_ref())
    }

    pub fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let raw = self.tok_raw.get(id as usize)?;
        if raw.is_empty() {
            return None;
        }
        Some(raw.to_vec())
    }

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
        let use_id_ranks = !self.has_merges;
        loop {
            // lowest merge rank over adjacent pairs (leftmost on ties,
            // like the priority queue's stable order)
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len() - 1 {
                let maybe_rank = if use_id_ranks {
                    let mut cand = String::with_capacity(syms[i].len() + syms[i + 1].len());
                    cand.push_str(&syms[i]);
                    cand.push_str(&syms[i + 1]);
                    self.id_of.get(&cand).copied()
                } else {
                    let mut key = String::with_capacity(syms[i].len() + 1 + syms[i + 1].len());
                    key.push_str(&syms[i]);
                    key.push(' ');
                    key.push_str(&syms[i + 1]);
                    self.rank_of.get(key.as_str()).copied()
                };
                if let Some(r) = maybe_rank {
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
        self.tokenize_segment(text, true)
    }

    /// tokenize ordinary data text without recognizing control/special tokens
    /// (`encoding_qwen4.py`: `tokenize_segment(text, allow_special=False)`).
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenize_segment(text, false)
    }

    /// Alias for `encode_ordinary`: never parses embedded special/control tokens.
    pub fn encode_no_special(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenize_segment(text, false)
    }

    /// Segment tokenizer with explicit special-token recognition control.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        if !allow_special {
            self.encode_plain(text, &self.res, &mut out)?;
            return Ok(out);
        }
        let mut rest = text;
        while let Some((s, e, id)) = self.find_special(rest) {
            self.encode_plain(&rest[..s], &self.res, &mut out)?;
            out.push(id);
            rest = &rest[e..];
        }
        self.encode_plain(rest, &self.res, &mut out)?;
        Ok(out)
    }

    /// Tokenize a renderer-owned Qwen3.x protocol segment: every added protocol marker present
    /// in the vocabulary (including `"special": false` entries such as `<tool_call>`) becomes
    /// its exact ID, while everything between markers uses ordinary `encode_plain` BPE.
    /// `encode()` / `tokenize_segment()` are unchanged so data text cannot inject control tokens.
    pub fn tokenize_protocol_segment(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let markers = &self.protocol_markers;
        let mut rest = text;
        while !rest.is_empty() {
            // Every protocol marker starts with `<`: jump to each `<`, then test the
            // longest-first marker table with `starts_with` (same earliest-position, longest
            // tie-break as before, but linear in the text length).
            let mut found: Option<(usize, usize, u32)> = None;
            let mut off = 0usize;
            while let Some(rel) = rest[off..].find('<') {
                let p = off + rel;
                let tail = &rest[p..];
                if let Some(&(m, id)) = markers.iter().find(|(m, _)| tail.starts_with(*m)) {
                    found = Some((p, p + m.len(), id));
                    break;
                }
                off = p + 1;
            }
            match found {
                Some((s, e, id)) => {
                    self.encode_plain(&rest[..s], &self.res, &mut out)?;
                    out.push(id);
                    rest = &rest[e..];
                }
                None => {
                    self.encode_plain(rest, &self.res, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    /// Resolve the Qwen3.x protocol marker table from the vocabulary once at construction.
    /// Longest-first so a marker that is a prefix of another still wins at the same position.
    fn resolve_protocol_markers(
        special_id_of: &HashMap<String, u32>,
        id_of: &HashMap<String, u32>,
    ) -> Vec<(&'static str, u32)> {
        let mut markers: Vec<(&'static str, u32)> = QWEN35_PROTOCOL_TOKENS
            .iter()
            .filter_map(|m| {
                let id = special_id_of
                    .get(*m)
                    .copied()
                    .or_else(|| id_of.get(&Self::byte_encode(m.as_bytes())).copied())?;
                Some((*m, id))
            })
            .collect();
        markers.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        markers
    }

    /// earliest special-token match in text (longest on position ties)
    fn find_special(&self, text: &str) -> Option<(usize, usize, u32)> {
        if self.specials.is_empty() || text.is_empty() {
            return None;
        }
        if self.all_specials_lt {
            let mut off = 0usize;
            while let Some(rel) = text[off..].find('<') {
                let p = off + rel;
                let tail = &text[p..];
                for (s, id) in &self.specials {
                    if tail.starts_with(s.as_str()) {
                        return Some((p, p + s.len(), *id));
                    }
                }
                off = p + 1;
            }
            return None;
        }
        let mut best: Option<(usize, usize, u32)> = None;
        for (s, id) in &self.specials {
            let search_in = match best {
                // Widen to the next char boundary: `bp + s.len()` can land inside a
                // multi-byte special (e.g. `/think` then `<｜hy_EOT｜>`) and slicing there panics.
                Some((bp, _, _)) => {
                    let mut end = (bp + s.len()).min(text.len());
                    while end < text.len() && !text.is_char_boundary(end) {
                        end += 1;
                    }
                    &text[..end]
                }
                None => text,
            };
            if let Some(pos) = search_in.find(s.as_str()) {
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

    /// Zero-allocation fast BPE over raw bytes (`E14-FAST-BPE`), supporting both explicit GGUF merges
    /// (`pair_merge`) and tiktoken rank-by-id (`raw_id_of`). Returns `true` if handled, `false` to fallback.
    fn bpe_bytes_fast(&self, bytes: &[u8], out: &mut Vec<u32>, sym_buf: &mut Vec<u32>, span_buf: &mut Vec<(usize, usize)>) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if self.ignore_merges {
            if let Some(&id) = self.raw_id_of.get(bytes) {
                out.push(id);
                return true;
            }
        }
        if bytes.len() == 1 {
            let id = self.byte_ids[bytes[0] as usize];
            if id != u32::MAX {
                out.push(id);
                return true;
            }
            return false;
        }
        if self.has_merges {
            if !self.has_all_byte_ids || self.pair_merge.len() != self.merge_count {
                return false;
            }
            sym_buf.clear();
            for &b in bytes {
                sym_buf.push(self.byte_ids[b as usize]);
            }
            while sym_buf.len() > 1 {
                let mut best_rank = u32::MAX;
                let mut best_idx = 0usize;
                let mut best_mid = 0u32;
                for i in 0..sym_buf.len() - 1 {
                    let key = ((sym_buf[i] as u64) << 32) | (sym_buf[i + 1] as u64);
                    if let Some(&(r, mid)) = self.pair_merge.get(&key) {
                        if r < best_rank {
                            best_rank = r;
                            best_idx = i;
                            best_mid = mid;
                        }
                    }
                }
                if best_rank == u32::MAX {
                    break;
                }
                sym_buf[best_idx] = best_mid;
                sym_buf.remove(best_idx + 1);
            }
            out.extend_from_slice(sym_buf);
            true
        } else {
            // Tiktoken rank-by-id BPE directly over byte spans (zero String allocations!)
            span_buf.clear();
            for i in 0..bytes.len() {
                span_buf.push((i, i + 1));
            }
            while span_buf.len() > 1 {
                let mut best_rank = u32::MAX;
                let mut best_idx = 0usize;
                for i in 0..span_buf.len() - 1 {
                    let slice = &bytes[span_buf[i].0..span_buf[i + 1].1];
                    if let Some(&r) = self.raw_id_of.get(slice) {
                        if r < best_rank {
                            best_rank = r;
                            best_idx = i;
                        }
                    }
                }
                if best_rank == u32::MAX {
                    break;
                }
                span_buf[best_idx].1 = span_buf[best_idx + 1].1;
                span_buf.remove(best_idx + 1);
            }
            let start_len = out.len();
            for &(s, e) in span_buf.iter() {
                if let Some(&id) = self.raw_id_of.get(&bytes[s..e]) {
                    out.push(id);
                } else {
                    out.truncate(start_len);
                    return false;
                }
            }
            true
        }
    }

    fn encode_plain_serial(&self, text: &str, res: &[fancy_regex::Regex], out: &mut Vec<u32>) -> Result<()> {
        self.encode_plain_serial_with_cp(text, res, out, None)
    }

    fn encode_plain_serial_with_cp(
        &self,
        text: &str,
        res: &[fancy_regex::Regex],
        out: &mut Vec<u32>,
        mut cp: Option<(usize, usize, &mut Vec<(usize, usize)>)>,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let fast_bpe = std::env::var("LUNATIC_FAST_BPE").ok().as_deref() != Some("0");
        let mut sym_buf: Vec<u32> = Vec::with_capacity(64);
        let mut span_buf: Vec<(usize, usize)> = Vec::with_capacity(64);
        let mut emit_seg = |seg: &str, out: &mut Vec<u32>| -> Result<()> {
            if seg.is_empty() {
                return Ok(());
            }
            if fast_bpe && self.bpe_bytes_fast(seg.as_bytes(), out, &mut sym_buf, &mut span_buf) {
                return Ok(());
            }
            if self.has_merges && self.rank_of.is_empty() {
                // The string maps were dropped after the integer merge table proved complete.
                if self.bpe_bytes_fast(seg.as_bytes(), out, &mut sym_buf, &mut span_buf) {
                    return Ok(());
                }
                anyhow::bail!("piece {seg:?} not in vocab");
            }
            let word = Self::byte_encode(seg.as_bytes());
            if self.ignore_merges {
                if let Some(&id) = self.id_of.get(&word) {
                    out.push(id);
                    return Ok(());
                }
            }
            for piece in self.bpe(&word) {
                match self.id_of.get(&piece) {
                    Some(&id) => out.push(id),
                    None => anyhow::bail!("piece {piece:?} not in vocab"),
                }
            }
            Ok(())
        };

        let bytes = text.as_bytes();
        let mut next_cp = SEG_CP_STRIDE;
        let maybe_record_cp = |end: usize, out_len: usize, next_cp: &mut usize, cp: &mut Option<(usize, usize, &mut Vec<(usize, usize)>)>| {
            let Some((base_byte, total_len, cps)) = cp.as_mut() else { return };
            let abs_end = *base_byte + end;
            let in_tail = (*total_len).saturating_sub(abs_end) <= SEG_CP_TAIL_WINDOW;
            if (end >= *next_cp || in_tail && end >= (*next_cp).saturating_sub(SEG_CP_STRIDE - SEG_CP_TAIL_STRIDE))
                && is_safe_split_boundary(bytes, end)
            {
                cps.push((abs_end, out_len));
                let stride = if in_tail { SEG_CP_TAIL_STRIDE } else { SEG_CP_STRIDE };
                *next_cp = end + stride;
            }
        };

        // Fast zero-regex pure-ASCII DFA for `PRE_GPT4O` (`inkling2` / `muse-glimmer`):
        // Eliminates `fancy_regex` lookahead backtracking (`~1,000x` faster on ASCII prompts) with 100% span parity.
        if self.is_gpt4o_pre && res.len() == 1 && text.is_ascii() {
            let mut idx = 0usize;
            while idx < bytes.len() {
                let end = scan_gpt4o_ascii_next(bytes, idx);
                emit_seg(&text[idx..end], out)?;
                maybe_record_cp(end, out.len(), &mut next_cp, &mut cp);
                idx = end;
            }
            return Ok(());
        }

        // Fast single-regex path (Qwen3.5/Qwen4/GPT4o): avoids intermediate `Vec<(&str, bool)>` allocation!
        if res.len() == 1 {
            let re = &res[0];
            let mut last = 0usize;
            for m in re.find_iter(text).filter_map(|r| r.ok()) {
                if m.start() > last {
                    emit_seg(&text[last..m.start()], out)?;
                }
                emit_seg(m.as_str(), out)?;
                last = m.end();
                maybe_record_cp(last, out.len(), &mut next_cp, &mut cp);
            }
            if last < text.len() {
                emit_seg(&text[last..], out)?;
            }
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
            emit_seg(seg, out)?;
        }
        Ok(())
    }

    fn encode_plain(&self, text: &str, res: &[fancy_regex::Regex], out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let nfc_owned;
        let text = if self.normalize_nfc && !text.is_ascii() {
            use unicode_normalization::UnicodeNormalization;
            nfc_owned = text.nfc().collect::<String>();
            nfc_owned.as_str()
        } else {
            text
        };
        let cacheable = text.len() >= 1024 && text.len() <= 1_048_576;
        let h = if cacheable {
            let mut fx = FxHasher::default();
            fx.write(text.as_bytes());
            fx.finish()
        } else {
            0
        };
        let start_len = out.len();
        let mut prefix_byte = 0usize;
        let mut checkpoints: Vec<(usize, usize)> = Vec::new();
        if cacheable {
            if let Ok(mut guard) = self.seg_cache.lock() {
                if let Some(pos) = guard.iter().position(|e| e.hash == h && e.text == text) {
                    let entry = guard.remove(pos);
                    out.extend_from_slice(&entry.toks);
                    guard.push(entry);
                    return Ok(());
                }
                // Prefix-cache hit for single-regex tokenizers: reuse cached token IDs up to the
                // deepest provably regex-invariant `\n`+[a-zA-Z#] boundary within the shared prefix.
                if res.len() == 1 && text.len() >= 2_048 {
                    let tbytes = text.as_bytes();
                    let mut best: Option<(usize, usize, usize)> = None; // (entry_idx, cp_byte, cp_tok)
                    for (ei, e) in guard.iter().enumerate() {
                        if e.text.len() < 1024 || e.text.as_bytes().get(..64) != tbytes.get(..64) {
                            continue;
                        }
                        let lcp = common_prefix_len(e.text.as_bytes(), tbytes);
                        if lcp < 1024 {
                            continue;
                        }
                        let mut cand: Option<(usize, usize)> = None;
                        if lcp == e.text.len() && is_safe_split_boundary(tbytes, lcp) {
                            cand = Some((lcp, e.toks.len()));
                        } else {
                            let idx = e.checkpoints.partition_point(|&(cb, _)| cb <= lcp);
                            for &(cb, ct) in e.checkpoints[..idx].iter().rev() {
                                if is_safe_split_boundary(tbytes, cb) {
                                    cand = Some((cb, ct));
                                    break;
                                }
                            }
                        }
                        if let Some((cb, ct)) = cand {
                            if cb >= 1024 && best.is_none_or(|(_, bcb, _)| cb > bcb) {
                                best = Some((ei, cb, ct));
                            }
                        }
                    }
                    if let Some((ei, cb, ct)) = best {
                        let e = &guard[ei];
                        out.extend_from_slice(&e.toks[..ct]);
                        let keep_n = e.checkpoints.partition_point(|&(b, _)| b <= cb);
                        checkpoints.extend_from_slice(&e.checkpoints[..keep_n]);
                        if checkpoints.last().copied() != Some((cb, ct)) {
                            checkpoints.push((cb, ct));
                        }
                        prefix_byte = cb;
                    }
                }
            }
        }

        let tail = &text[prefix_byte..];
        let total_len = text.len();

        // Parallel newline-boundary chunking for long single-regex spans (`PRE_QWEN35` / `PRE_GPT4O`):
        // Splitting right after `\n` when the next byte is an ASCII letter (`a-zA-Z`) or `'#'` is 100%
        // regex-boundary invariant because `[\r\n]+` / `[^\s\p{L}\p{N}]+[\r\n/]*` never consume a trailing letter or `'#'`!
        let mut did_par = false;
        let par_ok = res.len() == 1
            && tail.len() >= 2_048
            && std::env::var("LUNATIC_PAR_BPE").ok().as_deref() != Some("0");
        if par_ok {
            let n_thr = std::thread::available_parallelism()
                .map_or(4, |n| n.get())
                .clamp(2, 32)
                .min(tail.len() / 1024);
            if n_thr >= 2 {
                let bytes = tail.as_bytes();
                let mut splits = Vec::with_capacity(n_thr + 1);
                splits.push(0usize);
                for ti in 1..n_thr {
                    let mut idx = (tail.len() * ti) / n_thr;
                    let mut found = false;
                    while idx + 1 < bytes.len() {
                        if is_safe_split_boundary(bytes, idx + 1) {
                            idx += 1;
                            found = true;
                            break;
                        }
                        idx += 1;
                    }
                    if found && idx > *splits.last().unwrap() && idx < bytes.len() {
                        splits.push(idx);
                    }
                }
                splits.push(bytes.len());
                if splits.len() >= 3 {
                    let parts: Result<Vec<(Vec<u32>, Vec<(usize, usize)>, usize)>> = std::thread::scope(|s| {
                        let handles: Vec<_> = splits
                            .windows(2)
                            .map(|w| {
                                let sub = &tail[w[0]..w[1]];
                                let base_b = prefix_byte + w[0];
                                let end_b = prefix_byte + w[1];
                                s.spawn(move || {
                                    let mut loc = Vec::with_capacity(sub.len() / 3);
                                    let mut loc_cp = if cacheable { Vec::with_capacity(sub.len() / SEG_CP_STRIDE + 4) } else { Vec::new() };
                                    let cp_arg = cacheable.then_some((base_b, total_len, &mut loc_cp));
                                    self.encode_plain_serial_with_cp(sub, res, &mut loc, cp_arg)?;
                                    Ok::<(Vec<u32>, Vec<(usize, usize)>, usize), anyhow::Error>((loc, loc_cp, end_b))
                                })
                            })
                            .collect();
                        handles.into_iter().map(|jh| jh.join().unwrap()).collect()
                    });
                    for (part, loc_cp, end_b) in parts? {
                        let tok_base = out.len() - start_len;
                        if cacheable {
                            for (b, t) in loc_cp {
                                checkpoints.push((b, tok_base + t));
                            }
                        }
                        out.extend_from_slice(&part);
                        if cacheable && end_b < total_len {
                            let end_t = out.len() - start_len;
                            if checkpoints.last().copied() != Some((end_b, end_t)) {
                                checkpoints.push((end_b, end_t));
                            }
                        }
                    }
                    did_par = true;
                }
            }
        }

        if !did_par {
            if cacheable && res.len() == 1 {
                let mut loc_cp = Vec::with_capacity(tail.len() / SEG_CP_STRIDE + 4);
                let tail_tok_start = out.len();
                self.encode_plain_serial_with_cp(tail, res, out, Some((prefix_byte, total_len, &mut loc_cp)))?;
                let tok_base = tail_tok_start - start_len;
                for (b, t) in loc_cp {
                    checkpoints.push((b, tok_base + (t - tail_tok_start)));
                }
            } else {
                self.encode_plain_serial(tail, res, out)?;
            }
        }
        if cacheable {
            let seg_toks = out[start_len..].to_vec();
            if let Ok(mut guard) = self.seg_cache.lock() {
                let mut total_bytes: usize = guard.iter().map(|e| e.text.len()).sum();
                while guard.len() >= SEG_CACHE_MAX_ENTRIES
                    || (!guard.is_empty() && total_bytes + text.len() > SEG_CACHE_MAX_BYTES)
                {
                    let ev = guard.remove(0);
                    total_bytes = total_bytes.saturating_sub(ev.text.len());
                }
                guard.push(SegCacheEntry {
                    hash: h,
                    text: text.to_string(),
                    toks: seg_toks,
                    checkpoints,
                });
            }
        }
        Ok(())
    }

    /// ids -> raw bytes (the gpt2 byte map reversed); the streaming server
    /// slices this at utf-8 boundaries
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let raw = self.tok_raw.get(id as usize)
                .ok_or_else(|| anyhow::anyhow!("token id {id} out of range"))?;
            bytes.extend_from_slice(raw);
        }
        Ok(bytes)
    }

    /// ids -> text; specials included verbatim, lossy on invalid utf-8
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }
}

#[inline]
fn is_ascii_unicode_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

#[inline]
fn match_gpt4o_contraction_ascii(bytes: &[u8], i: usize) -> usize {
    let rem = bytes.len() - i;
    if rem < 2 || bytes[i] != b'\'' {
        return i;
    }
    let c1 = bytes[i + 1] | 0x20;
    if rem >= 3 {
        let c2 = bytes[i + 2] | 0x20;
        if (c1 == b'r' && c2 == b'e') || (c1 == b'v' && c2 == b'e') || (c1 == b'l' && c2 == b'l') {
            return i + 3;
        }
    }
    if matches!(c1, b's' | b't' | b'm' | b'd') {
        return i + 2;
    }
    i
}

/// Exact single-token pure-ASCII matcher for `PRE_GPT4O[0]`, returning `end > i`.
#[inline]
fn scan_gpt4o_ascii_next(bytes: &[u8], i: usize) -> usize {
    let n = bytes.len();
    let b0 = bytes[i];
    let can_prefix = b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_alphabetic() && !b0.is_ascii_digit();

    // Branch 1: [^\r\n\p{L}\p{N}]? [A-Z]* [a-z]+ (?:'s|'t|'re|'ve|'m|'ll|'d)?
    for step in 0..2 {
        let p = if step == 0 {
            if !can_prefix {
                continue;
            }
            i + 1
        } else {
            i
        };
        if p < n {
            let mut u = p;
            while u < n && bytes[u].is_ascii_uppercase() {
                u += 1;
            }
            let mut l = u;
            while l < n && bytes[l].is_ascii_lowercase() {
                l += 1;
            }
            if l > u {
                return match_gpt4o_contraction_ascii(bytes, l);
            }
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]? [A-Z]+ [a-z]* (?:'s|'t|'re|'ve|'m|'ll|'d)?
    for step in 0..2 {
        let p = if step == 0 {
            if !can_prefix {
                continue;
            }
            i + 1
        } else {
            i
        };
        if p < n && bytes[p].is_ascii_uppercase() {
            let mut u = p + 1;
            while u < n && bytes[u].is_ascii_uppercase() {
                u += 1;
            }
            let mut l = u;
            while l < n && bytes[l].is_ascii_lowercase() {
                l += 1;
            }
            return match_gpt4o_contraction_ascii(bytes, l);
        }
    }

    // Branch 3: \p{N}{1,3}
    if b0.is_ascii_digit() {
        let mut d = i + 1;
        let cap = (i + 3).min(n);
        while d < cap && bytes[d].is_ascii_digit() {
            d += 1;
        }
        return d;
    }

    // Branch 4: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    let is_punct = |b: u8| !is_ascii_unicode_ws(b) && !b.is_ascii_alphabetic() && !b.is_ascii_digit();
    let p4 = if b0 == b' ' && i + 1 < n && is_punct(bytes[i + 1]) {
        Some(i + 1)
    } else if is_punct(b0) {
        Some(i)
    } else {
        None
    };
    if let Some(p) = p4 {
        let mut q = p + 1;
        while q < n && is_punct(bytes[q]) {
            q += 1;
        }
        while q < n && matches!(bytes[q], b'\r' | b'\n' | b'/') {
            q += 1;
        }
        return q;
    }

    // Branches 5, 6, 7: `\s*[\r\n]+ | \s+(?!\S) | \s+`
    let mut ws = i;
    let mut last_crlf = None;
    while ws < n && is_ascii_unicode_ws(bytes[ws]) {
        if bytes[ws] == b'\r' || bytes[ws] == b'\n' {
            last_crlf = Some(ws);
        }
        ws += 1;
    }
    if let Some(crlf_idx) = last_crlf {
        return crlf_idx + 1;
    }
    if ws > i {
        if ws == n {
            return ws;
        }
        if ws - i >= 2 {
            return ws - 1;
        }
        return ws;
    }
    i + 1
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in bytes {
        if b == b'=' {
            break;
        }
        let v = val(b)? as u32;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_tiktoken_and_anti_injection_segments() -> Result<()> {
        let tmp = std::env::temp_dir().join(format!("lunatic_q4_tok_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp)?;

        // Build a minimal tiktoken.model covering printable ASCII + space/newline + multi-byte merge "th", "in", "think", "<", "|", ">"
        let mut lines = String::new();
        let mut rank = 0u32;
        let b64_enc = |bytes: &[u8]| -> String {
            const ALPH: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in bytes.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
                let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
                let v = (b0 << 16) | (b1 << 8) | b2;
                out.push(ALPH[((v >> 18) & 63) as usize] as char);
                out.push(ALPH[((v >> 12) & 63) as usize] as char);
                out.push(if chunk.len() > 1 { ALPH[((v >> 6) & 63) as usize] as char } else { '=' });
                out.push(if chunk.len() > 2 { ALPH[(v & 63) as usize] as char } else { '=' });
            }
            out
        };
        for b in 0u8..=127u8 {
            lines.push_str(&format!("{} {}\n", b64_enc(&[b]), rank));
            rank += 1;
        }
        for piece in [&b"th"[..], &b"in"[..], &b"think"[..]] {
            lines.push_str(&format!("{} {}\n", b64_enc(piece), rank));
            rank += 1;
        }
        std::fs::write(tmp.join("tiktoken.model"), lines)?;
        std::fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","bos_token_id":248044,"eos_token_id":248044}}"#,
        )?;
        std::fs::write(
            tmp.join("tokenizer_config.json"),
            r#"{
              "tokenizer_class":"Qwen4Tokenizer",
              "add_bos_token":false,
              "added_tokens_decoder":{
                "248044":{"content":"<|endoftext|>","special":true},
                "248045":{"content":"<|im_start|>","special":true},
                "248046":{"content":"<|im_end|>","special":true},
                "248068":{"content":"<think>","special":true},
                "248069":{"content":"</think>","special":true}
              }
            }"#,
        )?;

        let tok = Tokenizer::from_hf_dir(&tmp)?;
        assert!(tok.is_qwen4());
        assert_eq!(tok.bos(), None);
        assert_eq!(tok.eos(), 248046);
        assert_eq!(tok.extra_stops(), &[248044]);
        assert_eq!(tok.special_id("<think>"), Some(248068));

        // Scaffolding recognizes <think> as 248068, while data segment never injects 248068 or 248046!
        let sp = tok.tokenize_segment("<|im_start|>assistant\n<think>", true)?;
        assert_eq!(sp.first().copied(), Some(248045));
        assert_eq!(sp.last().copied(), Some(248068));

        let dt = tok.tokenize_segment("user typed <think> and <|im_end|>", false)?;
        assert!(!dt.contains(&248068));
        assert!(!dt.contains(&248046));
        assert_eq!(tok.decode(&dt)?, "user typed <think> and <|im_end|>");

        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    /// Multi-byte specials (`<｜hy_EOT｜>`) mixed with ASCII specials (`/think`) used to
    /// slice `text[..bp + s.len()]` inside a `｜` character and panic.
    #[test]
    fn multi_byte_specials_next_to_ascii_specials() -> Result<()> {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab = serde_json::Map::new();
        let mut next = 0u64;
        for b in 0u8..=255u8 {
            vocab.insert(Tokenizer::byte_encode(&[b]), serde_json::json!(next));
            next += 1;
        }
        std::fs::write(dir.path().join("vocab.json"), serde_json::Value::Object(vocab).to_string())?;
        std::fs::write(dir.path().join("merges.txt"), "#version: 0.2\n")?;
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
              "add_bos_token": true,
              "added_tokens_decoder": {
                "120000": {"content": "<｜hy_begin▁of▁sentence｜>", "special": true},
                "120006": {"content": "<｜hy_User｜>", "special": true},
                "120007": {"content": "<｜hy_Assistant｜>", "special": true},
                "120020": {"content": "<｜hy_EOT｜>", "special": true},
                "120039": {"content": "/think", "special": true},
                "120040": {"content": "/no_think", "special": true}
              }
            }"#,
        )?;
        let tok = Tokenizer::from_hf_dir(dir.path())?;
        assert!(!tok.all_specials_lt, "ASCII specials disable the '<' fast path");
        assert_eq!(tok.special_id("/think"), Some(120_039));

        let text = "<｜hy_begin▁of▁sentence｜><｜hy_User｜>hi/think<｜hy_EOT｜>";
        let ids = tok.encode(text)?;
        assert_eq!(ids[0], 120_000);
        assert!(ids.contains(&120_039), "ASCII special must still be recognized: {ids:?}");
        assert!(ids.contains(&120_020), "multi-byte special must still be recognized: {ids:?}");
        assert_eq!(tok.decode(&ids)?, text);
        Ok(())
    }

    #[test]
    fn pixtral_pretokenizer_splits_digits_individually() -> Result<()> {
        let res: Vec<fancy_regex::Regex> = PRE_PIXTRAL
            .iter()
            .map(|p| fancy_regex::Regex::new(p))
            .collect::<std::result::Result<_, _>>()?;
        // Apply sequential regex splitting like `encode_plain`
        let input = "{\"state\": \"Ticket #4096\", \"x\": 12.34}";
        let mut pieces: Vec<(&str, bool)> = vec![(input, false)];
        for re in &res {
            let mut next = Vec::new();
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
        let strs: Vec<&str> = pieces.iter().map(|(s, _)| *s).collect();
        // Every multi-digit number must be split into single digits
        assert!(strs.contains(&"4") && strs.contains(&"0") && strs.contains(&"9") && strs.contains(&"6"));
        assert!(!strs.contains(&"4096"));
        assert!(strs.contains(&"1") && strs.contains(&"2") && strs.contains(&"3"));
        Ok(())
    }

    #[test]
    fn gpt4o_ascii_scanner_matches_fancy_regex_across_10k_inputs() -> Result<()> {
        let re = fancy_regex::Regex::new(PRE_GPT4O[0])?;
        let check = |s: &str| {
            assert!(s.is_ascii());
            let mut expected: Vec<&str> = Vec::new();
            let mut last = 0usize;
            for m in re.find_iter(s).filter_map(|r| r.ok()) {
                if m.start() > last {
                    expected.push(&s[last..m.start()]);
                }
                expected.push(m.as_str());
                last = m.end();
            }
            if last < s.len() {
                expected.push(&s[last..]);
            }

            let bytes = s.as_bytes();
            let mut actual: Vec<&str> = Vec::new();
            let mut idx = 0usize;
            while idx < bytes.len() {
                let end = scan_gpt4o_ascii_next(bytes, idx);
                assert!(end > idx, "stalled at {idx} in {s:?}");
                actual.push(&s[idx..end]);
                idx = end;
            }
            assert_eq!(actual, expected, "PRE_GPT4O ASCII mismatch on {s:?}");
        };

        let edge_cases = [
            "",
            " ",
            "  ",
            "   foo",
            "  \n  \n  foo",
            "  \r\n\t  bar",
            "HTTPServer's URL'll work, won't it? I'VE seen IT'S 1234567/89//\r\n/test!",
            " 's 'll 'RE 'Ve 'd 'M 't ''s  '123  //---\n\n\t\x0b\x0c end   ",
            "def merge_intervals(a: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    return a\n",
            "{\"key\": [1, 22, 333, 4444], \"url\": \"https://example.com/a/b/c/\"}",
            "\x00\x01\x7f \t\r\nA1!a'sB'S",
        ];
        for s in edge_cases {
            check(s);
        }

        let alphabet: &[u8] = b"abXYZ0129 '\"\t\r\n\x0b\x0c/_-:.,!@#()[]{}svreldtmSVRELDTM";
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for t in 0..10_000 {
            let len = (t % 97) + 1;
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let b = if (rng & 15) == 0 {
                    (rng >> 8) as u8 & 0x7F
                } else {
                    alphabet[((rng >> 8) as usize) % alphabet.len()]
                };
                buf.push(b);
            }
            let s = std::str::from_utf8(&buf).unwrap();
            check(s);
        }
        Ok(())
    }

    #[test]
    fn qwen2_vocab_dir_handles_nfc_sparse_specials_and_merges_without_header() {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab = serde_json::Map::new();
        let mut next = 0u64;
        for b in 0u8..=255u8 {
            let enc = Tokenizer::byte_encode(&[b]);
            vocab.insert(enc, serde_json::json!(next));
            next += 1;
        }
        let merged_cafe = Tokenizer::byte_encode("café".as_bytes());
        let ca = Tokenizer::byte_encode(b"ca");
        let fe = Tokenizer::byte_encode("fé".as_bytes());
        let e_ac = Tokenizer::byte_encode("é".as_bytes());
        vocab.insert(ca.clone(), serde_json::json!(next)); next += 1;
        vocab.insert(e_ac.clone(), serde_json::json!(next)); next += 1;
        vocab.insert(fe.clone(), serde_json::json!(next)); next += 1;
        vocab.insert(merged_cafe.clone(), serde_json::json!(next));
        std::fs::write(dir.path().join("vocab.json"), serde_json::Value::Object(vocab).to_string()).unwrap();

        let c = Tokenizer::byte_encode(b"c");
        let a = Tokenizer::byte_encode(b"a");
        let f = Tokenizer::byte_encode(b"f");
        let eb0 = Tokenizer::byte_encode(&[0xC3]);
        let eb1 = Tokenizer::byte_encode(&[0xA9]);
        let merges_no_hdr = format!("{c} {a}\n{eb0} {eb1}\n{f} {e_ac}\n{ca} {fe}\n");
        std::fs::write(dir.path().join("merges.txt"), &merges_no_hdr).unwrap();

        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
              "add_bos_token": false,
              "added_tokens_decoder": {
                "151644": {"content": "<|im_start|>", "special": true},
                "151645": {"content": "<|im_end|>", "special": true},
                "151673": {"content": "<tts_text_eod>", "special": true}
              }
            }"#,
        ).unwrap();

        let tok = Tokenizer::from_hf_dir(dir.path()).unwrap();
        assert_eq!(tok.bos(), None);
        assert_eq!(tok.special_id("<tts_text_eod>"), Some(151_673));
        let nfd = tok.encode("cafe\u{0301}").unwrap();
        let nfc = tok.encode("café").unwrap();
        assert_eq!(nfd, nfc);
        assert_eq!(nfd.len(), 1);
        let wrapped = tok.encode("<|im_start|>café<|im_end|>").unwrap();
        assert_eq!(wrapped[0], 151_644);
        assert_eq!(*wrapped.last().unwrap(), 151_645);
        assert_eq!(wrapped.len(), 3);

        std::fs::write(dir.path().join("merges.txt"), format!("#version: 0.2\n{merges_no_hdr}")).unwrap();
        let tok_hdr = Tokenizer::from_hf_dir(dir.path()).unwrap();
        assert_eq!(tok_hdr.encode("cafe\u{0301}").unwrap(), nfc);
    }

    /// Byte-vocab `tokenizer.json` + `config.json` with arbitrary added tokens (including
    /// `"special": false`, which official Qwen3.5 exports use for `<tool_call>` and friends).
    fn protocol_tok(added: &[(u32, &str, bool)], model_type: &str) -> Tokenizer {
        protocol_tok_cfg(added, serde_json::json!({"model_type": model_type}))
    }

    fn protocol_tok_cfg(added: &[(u32, &str, bool)], config: serde_json::Value) -> Tokenizer {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255u8 {
            vocab.insert(Tokenizer::byte_encode(&[b]), serde_json::json!(b as u32));
        }
        let added_tokens: Vec<serde_json::Value> = added
            .iter()
            .map(|(id, content, special)| {
                serde_json::json!({"id": id, "content": content, "special": special})
            })
            .collect();
        let tok_json = serde_json::json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": added_tokens
        });
        std::fs::write(dir.path().join("tokenizer.json"), tok_json.to_string()).unwrap();
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        Tokenizer::from_hf_dir(dir.path()).unwrap()
    }

    #[test]
    fn qwen35_protocol_tokens_include_non_special_added_tokens() -> Result<()> {
        let tok = protocol_tok(
            &[
                (256, "<tool_call>", false),
                (257, "</tool_call>", false),
                (258, "<tool_response>", false),
                (259, "</tool_response>", false),
                (260, "<think>", false),
                (261, "</think>", false),
            ],
            "qwen35",
        );
        assert!(tok.is_qwen35());
        assert_eq!(tok.qwen_tool_call_ids(), Some((256, 257)));
        let ids = tok
            .tokenize_protocol_segment("A<tool_call>B</tool_call>C<tool_response>D</tool_response><think>E</think>")?;
        assert_eq!(ids, vec![65, 256, 66, 257, 67, 258, 68, 259, 260, 69, 261]);
        let ordinary = tok.tokenize_segment("A<tool_call>B", true)?;
        assert!(!ordinary.contains(&256), "ordinary tokenization must be unchanged");
        assert_eq!(tok.decode(&ordinary)?, "A<tool_call>B");
        Ok(())
    }

    #[test]
    fn qwen35_tool_call_ids_require_a_complete_pair() {
        let tok = protocol_tok(&[(256, "<tool_call>", false)], "qwen35");
        assert!(tok.is_qwen35());
        assert_eq!(tok.qwen_tool_call_ids(), None);
    }

    #[test]
    fn qwen35_protocol_segment_falls_back_for_absent_markers() -> Result<()> {
        // Only `<tool_call>` exists in this vocabulary: absent markers must stay ordinary BPE
        // text instead of vanishing or erroring.
        let tok = protocol_tok(&[(256, "<tool_call>", false)], "qwen35");
        assert_eq!(tok.special_id("</tool_call>"), None);
        assert_eq!(tok.special_id("<tool_response>"), None);
        let text = "A<tool_call>B</tool_call>C<tool_response>";
        let ids = tok.tokenize_protocol_segment(text)?;
        assert_eq!(ids.iter().filter(|&&id| id == 256).count(), 1);
        assert_eq!(tok.decode(&ids)?, text);
        Ok(())
    }

    #[test]
    fn qwen35_protocol_scanner_table_is_lt_prefixed_longest_first_and_linear() -> Result<()> {
        // The linear scanner jumps from `<` to `<`, which requires every marker to begin with
        // `<`, and tests the table longest-first so a prefix marker still wins at one position.
        assert!(QWEN35_PROTOCOL_TOKENS.iter().all(|m| m.starts_with('<')));
        let tok = protocol_tok(
            &[
                (256, "<tool_call>", false),
                (257, "</tool_call>", false),
                (258, "<think>", false),
                (259, "</think>", false),
            ],
            "qwen35",
        );
        assert!(
            tok.protocol_markers.windows(2).all(|w| w[0].0.len() >= w[1].0.len()),
            "resolved markers must be longest-first: {:?}",
            tok.protocol_markers
        );
        assert_eq!(tok.protocol_markers.len(), 4);
        // Unattached `<` before a real marker, markers at adjacent offsets, and ordinary text
        // between them keep the earliest-position / longest tie-break. Absent markers (e.g.
        // `<|im_end|>`, `<tool_response>`) must not end the scan or split the text.
        let ids = tok.tokenize_protocol_segment("a < b <tool_call>x</tool_call><think></think>z")?;
        assert_eq!(ids, vec![97, 32, 60, 32, 98, 32, 256, 120, 257, 258, 259, 122]);
        Ok(())
    }

    #[test]
    fn qwen35_capability_accepts_text_config_model_type() {
        let tok = protocol_tok_cfg(
            &[(256, "<tool_call>", false), (257, "</tool_call>", false)],
            serde_json::json!({
                "model_type": "qwen2_5_vl",
                "text_config": {"model_type": "qwen3_5"}
            }),
        );
        assert!(tok.is_qwen35(), "text_config.model_type qwen3_5 must select the Qwen3.x family");
        assert_eq!(tok.qwen_tool_call_ids(), Some((256, 257)));
        // The plain top-level `qwen3_5` spelling resolves through the same model-type helper.
        let tok_top = protocol_tok(&[], "qwen3_5");
        assert!(tok_top.is_qwen35());
    }

    #[test]
    fn non_qwen_tokenizer_tool_tokens_are_not_tool_call_ids() {
        // Both protocol tokens exist, but the family gate keeps `qwen_tool_call_ids` off for
        // tokenizers that are neither Qwen4 nor Qwen3.x.
        let tok = protocol_tok(&[(256, "<tool_call>", true), (257, "</tool_call>", true)], "nemotron_h");
        assert!(tok.special_id("<tool_call>").is_some());
        assert!(tok.special_id("</tool_call>").is_some());
        assert!(!tok.is_qwen4() && !tok.is_qwen35());
        assert_eq!(tok.qwen_tool_call_ids(), None);
    }

    fn build_tok_gguf(arch: &str, pre: Option<&str>, tool_tokens: bool) -> Tokenizer {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("tok.gguf");
            let mut vocab: Vec<String> = (0u8..=255u8).map(|b| Tokenizer::byte_encode(&[b])).collect();
            const TOOL_TOKENS: [&str; 6] = [
                "<tool_call>",
                "</tool_call>",
                "<tool_response>",
                "</tool_response>",
                "<think>",
                "</think>",
            ];
            if tool_tokens {
                vocab.extend(TOOL_TOKENS.iter().map(|s| s.to_string()));
            }
            let mut kv = Vec::new();
            let mut n_kv = 0u64;
            let mut push_str = |k: &str, v: &str| {
                kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
                kv.extend_from_slice(k.as_bytes());
                kv.extend_from_slice(&8u32.to_le_bytes());
                kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
                kv.extend_from_slice(v.as_bytes());
                n_kv += 1;
            };
            push_str("general.architecture", arch);
            if let Some(p) = pre {
                push_str("tokenizer.ggml.pre", p);
            }
            let k = "tokenizer.ggml.tokens";
            kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
            kv.extend_from_slice(k.as_bytes());
            kv.extend_from_slice(&9u32.to_le_bytes());
            kv.extend_from_slice(&8u32.to_le_bytes());
            kv.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
            for s in &vocab {
                kv.extend_from_slice(&(s.len() as u64).to_le_bytes());
                kv.extend_from_slice(s.as_bytes());
            }
            n_kv += 1;
            if tool_tokens {
                let k = "tokenizer.ggml.token_type";
                let mut types: Vec<i32> = vec![1; 256];
                types.extend(std::iter::repeat_n(4, TOOL_TOKENS.len()));
                kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
                kv.extend_from_slice(k.as_bytes());
                kv.extend_from_slice(&9u32.to_le_bytes());
                kv.extend_from_slice(&5u32.to_le_bytes());
                kv.extend_from_slice(&(types.len() as u64).to_le_bytes());
                for t in types {
                    kv.extend_from_slice(&(t as u32).to_le_bytes());
                }
                n_kv += 1;
            }

            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&n_kv.to_le_bytes());
            out.extend_from_slice(&kv);
            std::fs::write(&path, out).unwrap();
            let g = gguf::Gguf::open(&path).unwrap();
            Tokenizer::from_gguf(&g).unwrap()
        }

    #[test]
    fn gguf_inkling_pre_and_arch_fallbacks_enable_gpt4o_ascii_fast_path() {
        let t_inkling = build_tok_gguf("inkling2_loop", Some("inkling"), false);
        assert!(t_inkling.is_gpt4o_pre, "pre_name == \"inkling\" must enable is_gpt4o_pre");

        let t_arch_loop = build_tok_gguf("inkling2_loop", None, false);
        assert!(t_arch_loop.is_gpt4o_pre, "arch == \"inkling2_loop\" fallback must enable is_gpt4o_pre");

        let t_arch_ink2 = build_tok_gguf("inkling2", None, false);
        assert!(t_arch_ink2.is_gpt4o_pre, "arch == \"inkling2\" fallback must enable is_gpt4o_pre");

        let t_qwen = build_tok_gguf("qwen35", Some("qwen35"), false);
        assert!(!t_qwen.is_gpt4o_pre, "qwen35 must not enable is_gpt4o_pre");

        let t = build_tok_gguf("qwen35moe", Some("qwen35"), true);
        assert!(t.is_qwen35());
        assert_eq!(t.qwen_tool_call_ids(), Some((256, 257)));
    }

    #[test]
    fn glimmer_hf_dir_selects_gpt4o_pretokenizer_and_matches_3digit_splits() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "bos_token_id": 260,
                "eos_token_id": 261
            }
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            vocab.insert(Tokenizer::byte_encode(&[b]), serde_json::Value::from(b as u64));
        }
        vocab.insert(Tokenizer::byte_encode(b"948"), serde_json::Value::from(256u64));
        vocab.insert(Tokenizer::byte_encode(b"12"), serde_json::Value::from(257u64));
        vocab.insert(Tokenizer::byte_encode(b"774"), serde_json::Value::from(258u64));
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "BPE",
                "ignore_merges": true,
                "vocab": vocab,
                "merges": []
            },
            "added_tokens": [
                { "id": 260, "content": "<|begin_of_text|>", "special": true },
                { "id": 261, "content": "<|end_of_text|>", "special": true },
                { "id": 262, "content": "<|eot|>", "special": true }
            ]
        });
        std::fs::write(dir.path().join("tokenizer.json"), serde_json::to_vec(&tok_json).unwrap()).unwrap();

        let tok = Tokenizer::from_hf_dir(dir.path()).unwrap();
        assert!(tok.is_gpt4o_pre, "Muse Glimmer HF dir must select PRE_GPT4O");
        assert_eq!(tok.bos(), None);
        assert_eq!(tok.eos(), 261);
        // `PRE_GPT4O` splits `\p{N}{1,3}`, so `"94812"` resolves directly to `[256 ("948"), 257 ("12")]`
        // instead of 5 single-digit byte tokens under `PRE_QWEN35` (`\p{N}`).
        assert_eq!(tok.encode("94812").unwrap(), vec![256, 257]);
    }

    #[test]
    fn dory2_flag_and_tool_call_ids_follow_the_architecture() {
        let dory = build_tok_gguf("dory2", Some("tekken"), true);
        assert!(dory.is_dory2());
        assert_eq!(dory.qwen_tool_call_ids(), Some((256, 257)));
        // Same Tekken vocabulary and tool tokens under another architecture: not Dory.
        let other = build_tok_gguf("nemochonk", Some("tekken"), true);
        assert!(!other.is_dory2());
        assert_eq!(other.qwen_tool_call_ids(), None);
    }

    #[test]
    fn set_dory2_marks_an_hf_directory_tokenizer() {
        let added = [(256, "<tool_call>", false), (257, "</tool_call>", false)];
        // A directory's `tokenizer.json` says nothing about the architecture: the flag and the
        // tool-call ids are off until the caller marks the tokenizer as Dory 2.0's.
        let mut tok = protocol_tok(&added, "dory2");
        assert!(!tok.is_dory2());
        assert_eq!(tok.qwen_tool_call_ids(), None);
        tok.set_dory2(true);
        assert!(tok.is_dory2());
        assert_eq!(tok.qwen_tool_call_ids(), Some((256, 257)));
        tok.set_dory2(false);
        assert!(!tok.is_dory2());
        assert_eq!(tok.qwen_tool_call_ids(), None);
    }

    #[test]
    fn tekken_gguf_uses_tiktoken_rank_by_id_without_gguf_merges_corruption() {
        let gg_path = std::path::Path::new("../../models/NemoChonk-Nano-95B-A7B-Preview-26.8G-DMix-IQ2_XXS.gguf");
        if gg_path.is_file() {
            let g = gguf::Gguf::open(gg_path).unwrap();
            let t_gguf = Tokenizer::from_gguf(&g).unwrap();
            assert!(t_gguf.is_tekken());
            assert!(t_gguf.rank_of.is_empty(), "Tekken GGUF must use Tiktoken rank-by-id, not GGUF merges");
            let snippet = "pub struct CacheStats {\n    pub hits: u64,\n    pub misses: u64,\n    pub bytes_read: u64,\n}\n";
            let ids = t_gguf.encode(snippet).unwrap();
            assert_eq!(t_gguf.decode(&ids).unwrap(), snippet);
        }
    }

    #[test]
    fn prefix_seg_cache_is_bit_exact_across_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let build_tok = |arch: &str, pre: &str| {
            let path = dir.path().join(format!("prefix_{arch}_{pre}.gguf"));
            let mut vocab: Vec<String> = (0u8..=255u8).map(|b| Tokenizer::byte_encode(&[b])).collect();
            let extra = [
                "th", "the", "Th", "The", "an", "and", "in", "ing", "tion", "document", "question", "sentence",
                "##", "\n\n", "!\n", "?\n", "   ", "Alpha", "Beta", "123",
            ];
            for s in extra {
                vocab.push(Tokenizer::byte_encode(s.as_bytes()));
            }
            let merges: Vec<String> = [
                ("t", "h"), ("th", "e"), ("T", "h"), ("Th", "e"), ("a", "n"), ("an", "d"),
                ("i", "n"), ("in", "g"), ("!", "\n"), ("?", "\n"), ("\n", "\n"), ("#", "#"),
            ]
            .into_iter()
            .map(|(a, b)| format!("{} {}", Tokenizer::byte_encode(a.as_bytes()), Tokenizer::byte_encode(b.as_bytes())))
            .collect();

            let mut kv = Vec::new();
            let mut n_kv = 0u64;
            {
                let mut push_str = |k: &str, v: &str| {
                    kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
                    kv.extend_from_slice(k.as_bytes());
                    kv.extend_from_slice(&8u32.to_le_bytes());
                    kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    kv.extend_from_slice(v.as_bytes());
                    n_kv += 1;
                };
                push_str("general.architecture", arch);
                push_str("tokenizer.ggml.pre", pre);
            }
            let mut push_arr = |k: &str, arr: &[String]| {
                kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
                kv.extend_from_slice(k.as_bytes());
                kv.extend_from_slice(&9u32.to_le_bytes());
                kv.extend_from_slice(&8u32.to_le_bytes());
                kv.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in arr {
                    kv.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    kv.extend_from_slice(s.as_bytes());
                }
                n_kv += 1;
            };
            push_arr("tokenizer.ggml.tokens", &vocab);
            push_arr("tokenizer.ggml.merges", &merges);
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&n_kv.to_le_bytes());
            out.extend_from_slice(&kv);
            std::fs::write(&path, out).unwrap();
            let g = gguf::Gguf::open(&path).unwrap();
            Tokenizer::from_gguf(&g).unwrap()
        };

        // Build a long document with punctuation-before-newline, headings, trailing spaces, and Unicode.
        let mut doc = String::new();
        for i in 0..180 {
            doc.push_str(&format!(
                "Section {i} Alpha Beta!\n#Heading_{i} the document and question?\n   trailing spaces   \nCafé naïve {i}\n"
            ));
        }
        let doc_a = format!("{doc}+----------\n\n</document>\nAnswer all 6 questions.");
        let doc_b = format!("{doc}+----------\n\n\nIn one sentence, who would need to read this document?");
        let doc_c = format!("{doc}ExtraAlpha line directly after cached prefix!\nDone.");
        let doc_exact_ext = format!("{doc_a}\nFollowupLine after exact cached entry.");

        for (arch, pre) in [("qwen4", "qwen35"), ("inkling2_loop", "inkling")] {
            let tok = build_tok(arch, pre);
            // Reference serial tokenization on a fresh cache.
            let serial_of = |s: &str| {
                let mut v = Vec::new();
                let nfc;
                let s_nfc = if tok.normalize_nfc && !s.is_ascii() {
                    use unicode_normalization::UnicodeNormalization;
                    nfc = s.nfc().collect::<String>();
                    nfc.as_str()
                } else {
                    s
                };
                tok.encode_plain_serial(s_nfc, &tok.res, &mut v).unwrap();
                v
            };

            let ref_a = serial_of(&doc_a);
            let ref_b = serial_of(&doc_b);
            let ref_c = serial_of(&doc_c);
            let ref_ext = serial_of(&doc_exact_ext);

            // Populate cache with `doc_a`, then exercise prefix hits on `doc_b`, `doc_c`, `doc_exact_ext`.
            assert_eq!(tok.encode_ordinary(&doc_a).unwrap(), ref_a, "{arch}/{pre}: doc_a");
            assert!(
                !tok.seg_cache.lock().unwrap()[0].checkpoints.is_empty(),
                "{arch}/{pre}: checkpoints must be recorded"
            );
            assert_eq!(tok.encode_ordinary(&doc_b).unwrap(), ref_b, "{arch}/{pre}: doc_b");
            assert_eq!(tok.encode_ordinary(&doc_c).unwrap(), ref_c, "{arch}/{pre}: doc_c");
            assert_eq!(tok.encode_ordinary(&doc_exact_ext).unwrap(), ref_ext, "{arch}/{pre}: doc_exact_ext");
            // Exact hit after prefix entries are populated.
            assert_eq!(tok.encode_ordinary(&doc_b).unwrap(), ref_b, "{arch}/{pre}: doc_b exact");
        }
    }

    #[test]
    fn prefix_seg_cache_checkpoints_indented_tables_bit_exact() {
        let dir = tempfile::tempdir().unwrap();
        let build_tok = |arch: &str, pre: &str| {
            let path = dir.path().join(format!("tbl_{arch}_{pre}.gguf"));
            let mut vocab: Vec<String> = (0u8..=255u8).map(|b| Tokenizer::byte_encode(&[b])).collect();
            for s in [
                "th", "the", "an", "and", "in", "ing", "  ", "   ", "--", "----", "====", "Paid", "Total",
                "Committee", "\n\n", "\r\n", "</", "document", "sentence", "123", "456", "!\n", "/\n",
            ] {
                vocab.push(Tokenizer::byte_encode(s.as_bytes()));
            }
            let merges: Vec<String> = [
                ("t", "h"), ("th", "e"), ("a", "n"), ("an", "d"), ("i", "n"), ("in", "g"),
                (" ", " "), ("-", "-"), ("!", "\n"), ("\n", "\n"), ("\r", "\n"), ("<", "/"),
            ]
            .into_iter()
            .map(|(a, b)| format!("{} {}", Tokenizer::byte_encode(a.as_bytes()), Tokenizer::byte_encode(b.as_bytes())))
            .collect();

            let mut kv = Vec::new();
            let mut n_kv = 0u64;
            {
                let mut push_str = |k: &str, v: &str| {
                    kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
                    kv.extend_from_slice(k.as_bytes());
                    kv.extend_from_slice(&8u32.to_le_bytes());
                    kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    kv.extend_from_slice(v.as_bytes());
                    n_kv += 1;
                };
                push_str("general.architecture", arch);
                push_str("tokenizer.ggml.pre", pre);
            }
            let mut push_arr = |k: &str, arr: &[String]| {
                kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
                kv.extend_from_slice(k.as_bytes());
                kv.extend_from_slice(&9u32.to_le_bytes());
                kv.extend_from_slice(&8u32.to_le_bytes());
                kv.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in arr {
                    kv.extend_from_slice(&(s.len() as u64).to_le_bytes());
                    kv.extend_from_slice(s.as_bytes());
                }
                n_kv += 1;
            };
            push_arr("tokenizer.ggml.tokens", &vocab);
            push_arr("tokenizer.ggml.merges", &merges);
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&n_kv.to_le_bytes());
            out.extend_from_slice(&kv);
            std::fs::write(&path, out).unwrap();
            let g = gguf::Gguf::open(&path).unwrap();
            Tokenizer::from_gguf(&g).unwrap()
        };

        // Long prefix followed by a ~1 KB indented ASCII table (modeling C19 Table 17)
        // plus tricky whitespace-only lines, slashes, tabs, CRLF, digits, and NBSP.
        let mut prefix = String::new();
        for i in 0..80 {
            prefix.push_str(&format!("Paragraph {i} describing relief data and totals.\n"));
        }
        let table_start = prefix.len();
        prefix.push_str("TABLE 17.--VALUE AT REDUCED RATES\nTHE COMMITTEE\n\n");
        for i in 0..16 {
            prefix.push_str(&format!(
                "  Row {i:02} Paid by Committee   | $11,573.{i:02} | $33,337.{i:02} | $44,910.{i:02}\n"
            ));
        }
        prefix.push_str("  -------------------------+-----------+-----------+----------\n");
        let doc_a = format!("{prefix}</document>\n");
        let variants = [
            format!("{prefix}\nIn one sentence, who would need to read this document?"),
            format!("{prefix}   \nIn one sentence, after a spaces-only blank line?"),
            format!("{prefix}/slash-leading-line\nAfter slash."),
            format!("{prefix}\t/tab-then-slash\nAfter tab."),
            format!("{prefix}123456\r\n  windows indented line\r\n   "),
            format!("{prefix}\u{00A0}nbsp-leading-line\nDone."),
        ];

        for (arch, pre) in [
            ("qwen4", "qwen35"),
            ("inkling2_loop", "inkling"),
            ("nemochonk", "tekken-num3"),
        ] {
            let tok = build_tok(arch, pre);
            let serial_of = |s: &str| {
                let mut v = Vec::new();
                tok.encode_plain_serial(s, &tok.res, &mut v).unwrap();
                v
            };

            let ref_a = serial_of(&doc_a);
            assert_eq!(tok.encode_ordinary(&doc_a).unwrap(), ref_a, "{arch}/{pre}: doc_a");
            let max_cp = tok
                .seg_cache
                .lock()
                .unwrap()
                .first()
                .and_then(|e| e.checkpoints.last().map(|&(b, _)| b))
                .unwrap_or(0);
            assert!(
                max_cp > table_start + 800 && prefix.len().saturating_sub(max_cp) <= 160,
                "{arch}/{pre}: deepest checkpoint ({max_cp}) should land near the end of the indented table (table_start={table_start}, prefix_len={})",
                prefix.len()
            );
            for (vi, v) in variants.iter().enumerate() {
                let expected = serial_of(v);
                let got = tok.encode_ordinary(v).unwrap();
                assert_eq!(got, expected, "{arch}/{pre}: variant {vi} must match serial BPE bit-for-bit");
            }
        }
    }

    #[test]
    fn parallel_bpe_no_split_boundary_matches_serial_and_handles_trailing_utf8() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("par_nosplit.gguf");
        let mut vocab: Vec<String> = (0u8..=255u8).map(|b| Tokenizer::byte_encode(&[b])).collect();
        for s in ["th", "the", "an", "and", "\n\n"] {
            vocab.push(Tokenizer::byte_encode(s.as_bytes()));
        }
        let merges: Vec<String> = [("t", "h"), ("th", "e"), ("a", "n"), ("an", "d"), ("\n", "\n")]
            .into_iter()
            .map(|(a, b)| format!("{} {}", Tokenizer::byte_encode(a.as_bytes()), Tokenizer::byte_encode(b.as_bytes())))
            .collect();

        let mut kv = Vec::new();
        let mut n_kv = 0u64;
        {
            let mut push_str = |k: &str, v: &str| {
                kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
                kv.extend_from_slice(k.as_bytes());
                kv.extend_from_slice(&8u32.to_le_bytes());
                kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
                kv.extend_from_slice(v.as_bytes());
                n_kv += 1;
            };
            push_str("general.architecture", "qwen4");
            push_str("tokenizer.ggml.pre", "qwen35");
        }
        let mut push_arr = |k: &str, arr: &[String]| {
            kv.extend_from_slice(&(k.len() as u64).to_le_bytes());
            kv.extend_from_slice(k.as_bytes());
            kv.extend_from_slice(&9u32.to_le_bytes());
            kv.extend_from_slice(&8u32.to_le_bytes());
            kv.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for s in arr {
                kv.extend_from_slice(&(s.len() as u64).to_le_bytes());
                kv.extend_from_slice(s.as_bytes());
            }
            n_kv += 1;
        };
        push_arr("tokenizer.ggml.tokens", &vocab);
        push_arr("tokenizer.ggml.merges", &merges);
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out.extend_from_slice(&kv);
        std::fs::write(&path, out).unwrap();
        let g = gguf::Gguf::open(&path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();

        let serial_of = |s: &str| {
            let mut v = Vec::new();
            tok.encode_plain_serial(s, &tok.res, &mut v).unwrap();
            v
        };

        // 1) >= 2048 bytes with zero safe split boundaries (all lines start with '/'), ending in multi-byte UTF-8 `'é'`.
        let mut utf8_text = "/0123456789/the/and/0123456789\n".repeat(90);
        utf8_text.push('é');
        assert!(utf8_text.len() >= 2048);
        assert_eq!(tok.encode_ordinary(&utf8_text).unwrap(), serial_of(&utf8_text));

        // 2) >= 2048 bytes with zero safe split boundaries ending in multi-byte BPE token `"the"`.
        let mut ascii_text = "/0123456789/0123456789\n".repeat(100);
        ascii_text.push_str("/the");
        assert!(ascii_text.len() >= 2048);
        assert_eq!(tok.encode_ordinary(&ascii_text).unwrap(), serial_of(&ascii_text));

        // 3) Prefix-cache hit followed by >= 2048-byte uncached tail with zero safe split boundaries ending in `"and"`.
        let mut prefix = String::new();
        for i in 0..80 {
            prefix.push_str(&format!("Line {i} the and\n#Heading_{i}\n"));
        }
        let doc_a = format!("{prefix}Alpha end.");
        let _ = tok.encode_ordinary(&doc_a).unwrap();
        let mut doc_b = prefix.clone();
        doc_b.push_str(&"/9876543210/9876543210\n".repeat(100));
        doc_b.push_str("/and");
        assert_eq!(tok.encode_ordinary(&doc_b).unwrap(), serial_of(&doc_b));
    }
}
