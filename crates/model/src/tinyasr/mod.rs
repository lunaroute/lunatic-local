//! Native `TelegramMessenger/TinyASR` (Zipformer2 + Zapformer INT4) CPU ASR engine with
//! `tinylid` spoken language detection, comma-separated `--lang` candidate shortlists,
//! and dynamic on-demand language-pack loading via a bounded LRU cache.

pub mod fbank;
pub mod kernels;
pub mod lid;
pub mod onnx;
pub mod par;
pub mod text;
mod tinypar;
pub mod tzf;
pub mod vad;
#[cfg(target_arch = "x86_64")]
pub mod x86;
pub mod zapformer;
pub mod zipformer;

use crate::cohere_asr::{CohereTiming, WordTimestamp};
use anyhow::{bail, Context, Result};
use lid::LidModel;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tzf::{read_maybe_gz, read_tzf_langs};
use vad::Vad;
use zipformer::PackModel;

pub const DEFAULT_BEAM: usize = 4;
pub const DEFAULT_MAX_PACKS: usize = 2;

/// All 75 language codes covered by `TelegramMessenger/TinyASR`.
pub const TINYASR_LANGUAGES: &[&str] = &[
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bs", "cs", "da", "de", "el", "en",
    "es", "et", "fa", "fi", "fr", "gu", "he", "hi", "hr", "hu", "hy", "id", "is", "it", "ja",
    "ka", "kk", "km", "kn", "ko", "ku", "ky", "lo", "lt", "lv", "mk", "ml", "mn", "mr", "ms",
    "my", "nb", "nl", "nn", "or", "pa", "pl", "pt", "ro", "ru", "si", "sk", "sl", "sq", "sr",
    "sv", "ta", "te", "tg", "th", "tk", "tr", "tt", "uk", "ur", "uz", "vi", "yue", "zh",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackEntry {
    pub path: PathBuf,
    pub is_gz: bool,
    pub langs: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct TinyAsrLayout {
    pub name: String,
    pub root: PathBuf,
    pub packs: Vec<PackEntry>,
    pub vad_path: Option<PathBuf>,
    pub lid_path: Option<PathBuf>,
    pub para_path: Option<PathBuf>,
}

fn is_tzf_filename(name: &str) -> bool {
    name.ends_with(".tzf") || name.ends_with(".tzf.gz")
}

fn find_companion(dir: &Path, stem: &str) -> Option<PathBuf> {
    let plain = dir.join(stem);
    if plain.is_file() {
        return Some(plain);
    }
    let gz = dir.join(format!("{stem}.gz"));
    if gz.is_file() {
        return Some(gz);
    }
    None
}

/// Inspect a single `.tzf`/`.tzf.gz` file or a directory of TinyASR language packs without
/// decompressing tensor weights (reads only the ~2 KiB TZF header).
pub fn discover_tinyasr(path: &Path) -> Result<Option<TinyAsrLayout>> {
    if path.is_file() {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            return Ok(None);
        };
        if !is_tzf_filename(fname) {
            return Ok(None);
        }
        let langs = read_tzf_langs(path)?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let name = fname
            .strip_suffix(".tzf.gz")
            .or_else(|| fname.strip_suffix(".tzf"))
            .unwrap_or(fname)
            .to_string();
        return Ok(Some(TinyAsrLayout {
            name: format!("tinyasr-{name}"),
            root: parent.to_path_buf(),
            packs: vec![PackEntry {
                path: path.to_path_buf(),
                is_gz: fname.ends_with(".gz"),
                langs,
            }],
            vad_path: find_companion(parent, "silero_vad.onnx"),
            lid_path: find_companion(parent, "tinylid.bin"),
            para_path: find_companion(parent, "tinypar.tpar"),
        }));
    }
    if !path.is_dir() {
        return Ok(None);
    }
    let mut tzf_paths: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(path).with_context(|| format!("read_dir {}", path.display()))? {
        let entry = entry?;
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(is_tzf_filename)
        {
            tzf_paths.push(p);
        }
    }
    if tzf_paths.is_empty() {
        return Ok(None);
    }
    tzf_paths.sort();
    let mut packs = Vec::with_capacity(tzf_paths.len());
    for p in tzf_paths {
        let is_gz = p
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.ends_with(".gz"));
        let langs = read_tzf_langs(&p)?;
        packs.push(PackEntry { path: p, is_gz, langs });
    }
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && *s != "models")
        .map(str::to_string)
        .unwrap_or_else(|| "tinyasr".to_string());
    Ok(Some(TinyAsrLayout {
        name,
        root: path.to_path_buf(),
        packs,
        vad_path: find_companion(path, "silero_vad.onnx"),
        lid_path: find_companion(path, "tinylid.bin"),
        para_path: find_companion(path, "tinypar.tpar"),
    }))
}

fn lang_eq(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes().zip(b.bytes()).all(|(x, y)| {
            x.eq_ignore_ascii_case(&y) || (matches!(x, b'-' | b'_') && matches!(y, b'-' | b'_'))
        })
}

fn lang_base(code: &str) -> &str {
    code.split(['-', '_']).next().unwrap_or(code)
}

fn match_local_lang<'a>(query: &str, available: &'a [String]) -> Option<&'a str> {
    if let Some(exact) = available.iter().find(|c| lang_eq(c, query)) {
        return Some(exact.as_str());
    }
    // Base-language match (e.g. "uz" -> "uz-Latn", or "zh-CN" -> "zh").
    let qb = lang_base(query);
    if let Some(m) = available.iter().find(|c| lang_eq(lang_base(c), qb)) {
        return Some(m.as_str());
    }
    None
}

/// Parse `lang` (`None`, `"auto"`, single code, or comma-separated candidate list) against
/// `available` languages in the local pack directory.
pub(crate) fn parse_lang_candidates(raw: Option<&str>, available: &[String]) -> Result<Vec<String>> {
    let trimmed = raw.map(str::trim).unwrap_or("");
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(available.to_vec());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        let Some(matched) = match_local_lang(tok, available) else {
            bail!(
                "TinyASR language '{tok}' is not covered by any pack in this directory (available: {})",
                available.join(", ")
            );
        };
        if !out.iter().any(|c: &String| lang_eq(c, matched)) {
            out.push(matched.to_string());
        }
    }
    if out.is_empty() {
        return Ok(available.to_vec());
    }
    Ok(out)
}

/// Choose which pack index in `packs` should serve `lang`, preferring:
/// 1. A pack already resident in `resident_indices` (avoids LRU eviction/reload).
/// 2. A single-language pack (`packs[i].langs.len() == 1`).
/// 3. The earliest pack in sorted order (deterministic).
pub(crate) fn select_pack_index(
    packs: &[PackEntry],
    resident_indices: &[usize],
    lang: &str,
) -> Option<usize> {
    let covers = |p: &PackEntry| {
        p.langs.iter().any(|c| lang_eq(c, lang))
            || p.langs.iter().any(|c| lang_eq(lang_base(c), lang_base(lang)))
    };
    if let Some(&idx) = resident_indices
        .iter()
        .find(|&&i| packs.get(i).is_some_and(covers))
    {
        return Some(idx);
    }
    if let Some(idx) = packs
        .iter()
        .position(|p| p.langs.len() == 1 && covers(p))
    {
        return Some(idx);
    }
    packs.iter().position(covers)
}

/// Generic bounded LRU tracker (MRU at back, LRU at front).
pub(crate) struct PackLru<T> {
    max_packs: usize,
    entries: VecDeque<(usize, T)>,
}

impl<T> PackLru<T> {
    pub fn new(max_packs: usize) -> Self {
        Self {
            max_packs: max_packs.max(1),
            entries: VecDeque::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn resident_indices(&self) -> Vec<usize> {
        // Most-recently-used first so tie-breaking prefers hot packs.
        self.entries.iter().rev().map(|(idx, _)| *idx).collect()
    }

    pub fn touch(&mut self, pack_idx: usize) -> bool {
        if let Some(pos) = self.entries.iter().position(|(i, _)| *i == pack_idx) {
            if let Some(item) = self.entries.remove(pos) {
                self.entries.push_back(item);
            }
            true
        } else {
            false
        }
    }

    pub fn get_mru(&self) -> Option<&T> {
        self.entries.back().map(|(_, v)| v)
    }

    pub fn insert(&mut self, pack_idx: usize, val: T) -> Option<usize> {
        let mut evicted = None;
        if let Some(pos) = self.entries.iter().position(|(i, _)| *i == pack_idx) {
            self.entries.remove(pos);
        } else if self.entries.len() >= self.max_packs {
            evicted = self.entries.pop_front().map(|(i, _)| i);
        }
        self.entries.push_back((pack_idx, val));
        evicted
    }
}

/// Where a pack's TZF bytes come from: a plain `.tzf` (or a fresh decompressed cache) read via
/// seeks, or freshly gunzipped bytes.
enum PackSource {
    File(PathBuf),
    Bytes(Vec<u8>),
}

/// Decompressed-file cache path for a `.gz` file: `<name>.gz` -> `<name>.cache`
/// (sibling, or in `LUNATIC_TINYASR_CACHE_DIR`). `None` when `LUNATIC_TINYASR_CACHE=0`.
fn decompressed_cache_path(gz: &Path) -> Option<PathBuf> {
    if std::env::var("LUNATIC_TINYASR_CACHE").ok().as_deref() == Some("0") {
        return None;
    }
    let fname = gz.file_name()?.to_str()?;
    let stem = fname.strip_suffix(".gz").unwrap_or(fname);
    if let Some(dir) = std::env::var_os("LUNATIC_TINYASR_CACHE_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir).join(format!("{stem}.cache")));
    }
    Some(gz.with_file_name(format!("{stem}.cache")))
}

/// A cache file is reusable when it exists, is non-empty, and is at least as new as the `.gz`.
fn cache_fresh(cache: &Path, gz: &Path) -> bool {
    let (Ok(c), Ok(g)) = (std::fs::metadata(cache), std::fs::metadata(gz)) else {
        return false;
    };
    if c.len() == 0 {
        return false;
    }
    match (c.modified(), g.modified()) {
        (Ok(cm), Ok(gm)) => cm >= gm,
        _ => false,
    }
}

fn write_decompressed_cache(cache: &Path, raw: &[u8]) {
    if let Some(dir) = cache.parent() {
        if !dir.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(dir);
        }
    }
    let tmp = cache.with_extension(format!("cache.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, raw).is_ok() && std::fs::rename(&tmp, cache).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// `read_maybe_gz` with the same decompressed-file cache (used for the Silero VAD ONNX and tinylid).
fn read_maybe_gz_cached(path: &Path) -> Result<Vec<u8>> {
    let is_gz = path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.ends_with(".gz"));
    if !is_gz {
        return read_maybe_gz(path);
    }
    let Some(cache) = decompressed_cache_path(path) else {
        return read_maybe_gz(path);
    };
    if cache_fresh(&cache, path) {
        if let Ok(b) = std::fs::read(&cache) {
            return Ok(b);
        }
    }
    let raw = read_maybe_gz(path)?;
    write_decompressed_cache(&cache, &raw);
    Ok(raw)
}

/// Source of a pack's TZF bytes. Decompresses a `.tzf.gz` once, writes the raw TZF to the cache
/// file (`~150 ms` inflate per CLI run otherwise), and reuses it while it is newer than the `.gz`.
/// A failed cache write just falls back to the in-memory bytes.
fn pack_source(entry: &PackEntry) -> Result<PackSource> {
    if !entry.is_gz {
        return Ok(PackSource::File(entry.path.clone()));
    }
    let Some(cache) = decompressed_cache_path(&entry.path) else {
        return Ok(PackSource::Bytes(read_maybe_gz(&entry.path)?));
    };
    if cache_fresh(&cache, &entry.path) {
        return Ok(PackSource::File(cache));
    }
    let raw = read_maybe_gz(&entry.path)?;
    write_decompressed_cache(&cache, &raw);
    Ok(PackSource::Bytes(raw))
}

pub struct TinyAsrEngine {
    layout: TinyAsrLayout,
    available_langs: Vec<String>,
    vad: Vad,
    lid: Option<LidModel>,
    /// Optional `tinypar.tpar[.gz]` paragraph / line-break model (transcripts >= 300 chars only).
    para: Option<tinypar::TinyPar>,
    lru: PackLru<PackModel>,
    threads: usize,
    beam: usize,
}

impl TinyAsrEngine {
    pub fn load(path: &Path) -> Result<Self> {
        #[cfg(target_arch = "x86_64")]
        let _ = x86::validate_env()?;
        let layout = discover_tinyasr(path)?
            .with_context(|| format!("no TinyASR .tzf/.tzf.gz pack found at {}", path.display()))?;
        let vad_path = layout
            .vad_path
            .clone()
            .or_else(|| {
                std::env::var("LUNATIC_VAD_MODEL")
                    .ok()
                    .map(PathBuf::from)
                    .filter(|p| {
                        p.is_file()
                            && p.file_name()
                                .and_then(|s| s.to_str())
                                .is_some_and(|n| n.ends_with(".onnx") || n.ends_with(".onnx.gz"))
                    })
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "TinyASR requires silero_vad.onnx (or silero_vad.onnx.gz) in {}",
                    layout.root.display()
                )
            })?;
        let vad_bytes = read_maybe_gz_cached(&vad_path)?;
        let vad = Vad::from_onnx(&vad_bytes)
            .with_context(|| format!("load Silero VAD {}", vad_path.display()))?;

        let lid = if let Some(ref lp) = layout.lid_path {
            let bytes = read_maybe_gz_cached(lp)?;
            let mut m = LidModel::from_bytes(&bytes)
                .with_context(|| format!("load tinylid {}", lp.display()))?;
            m.set_vad(&vad_bytes)?;
            Some(m)
        } else {
            None
        };

        // Optional `tinypar` paragraph / line-break model (TPAR4, ~790 KB): a missing file just leaves
        // paragraphs off; an unreadable/incompatible one warns and is ignored. `LUNATIC_TINYASR_PARA=0`
        // disables it.
        let para = match (&layout.para_path, std::env::var("LUNATIC_TINYASR_PARA").ok().as_deref()) {
            (Some(pp), Some("0")) => None,
            (Some(pp), _) => match read_maybe_gz_cached(pp) {
                Ok(bytes) => match tinypar::TinyPar::from_bytes(&bytes) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        eprintln!("lunatic-local: tinypar {} ignored: {e}", pp.display());
                        None
                    }
                },
                Err(e) => {
                    eprintln!("lunatic-local: tinypar {} unreadable: {e:#}", pp.display());
                    None
                }
            },
            (None, _) => None,
        };

        let mut available_langs: Vec<String> = Vec::new();
        for p in &layout.packs {
            for l in &p.langs {
                if !available_langs.iter().any(|x| lang_eq(x, l)) {
                    available_langs.push(l.clone());
                }
            }
        }

        let max_packs = std::env::var("LUNATIC_TINYASR_MAX_PACKS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_PACKS)
            .max(1);
        let threads = std::env::var("LUNATIC_ASR_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                // Physical cores (with the Linux hybrid L3 budget), capped at 8: measured 1.21x over 4 on a
                // 16-core Core Ultra X7 358H (8 = 114 ms vs 139 ms for 11 s JFK) and 1.24x on a 24-thread
                // Strix Point; past 8 the decoder regresses, so 16 is slower than 4.
                crate::cohere_asr_cpu::kernels::default_thread_count().min(8)
            })
            .max(1);
        let beam = std::env::var("LUNATIC_TINYASR_BEAM")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_BEAM)
            .max(1);

        let mut engine = Self {
            layout,
            available_langs,
            vad,
            lid,
            para,
            lru: PackLru::new(max_packs),
            threads,
            beam,
        };
        // Eagerly load when there is a single pack so corrupt files fail fast at startup.
        if engine.layout.packs.len() == 1 {
            engine.ensure_pack_loaded(0)?;
        }
        Ok(engine)
    }

    pub fn available_languages(&self) -> &[String] {
        &self.available_langs
    }

    pub fn loaded_pack_count(&self) -> usize {
        self.lru.len()
    }

    fn ensure_pack_loaded(&mut self, pack_idx: usize) -> Result<&PackModel> {
        if !self.lru.touch(pack_idx) {
            let entry = &self.layout.packs[pack_idx];
            let ctx = || format!("load TinyASR pack {}", entry.path.display());
            let model = match pack_source(entry)? {
                PackSource::File(p) if !entry.is_gz => {
                    PackModel::from_file(&p).with_context(ctx)?
                }
                PackSource::File(p) => match PackModel::from_file(&p) {
                    Ok(m) => m,
                    Err(_) => {
                        // Corrupt/stale cache: re-decompress and rewrite it.
                        let raw = read_maybe_gz(&entry.path)?;
                        write_decompressed_cache(&p, &raw);
                        PackModel::from_bytes(&raw).with_context(ctx)?
                    }
                },
                PackSource::Bytes(raw) => PackModel::from_bytes(&raw).with_context(ctx)?,
            };
            self.lru.insert(pack_idx, model);
        }
        Ok(self.lru.get_mru().expect("pack just loaded"))
    }

    pub fn transcribe(
        &mut self,
        pcm_16k_mono: &[f32],
        lang: Option<&str>,
    ) -> Result<(String, CohereTiming)> {
        let t0 = Instant::now();
        let audio_s = pcm_16k_mono.len() as f64 / 16_000.0;
        let candidates = parse_lang_candidates(lang, &self.available_langs)?;
        let mut shared_vad_probs: Option<Vec<f32>> = None;
        let mut vad_ms = 0.0f64;
        let mut lid_ms = 0.0f64;
        let resolved_lang = if candidates.len() == 1 {
            candidates[0].clone()
        } else {
            let Some(ref lid) = self.lid else {
                bail!(
                    "TinyASR has {} languages ({}) and no tinylid.bin[.gz] was found in {}; pass --lang <code> or place tinylid.bin.gz in the model directory",
                    candidates.len(),
                    candidates.join(", "),
                    self.layout.root.display()
                );
            };
            let t_vad = Instant::now();
            let vad_probs = text::compute_vad_probs(&self.vad, pcm_16k_mono);
            vad_ms = t_vad.elapsed().as_secs_f64() * 1000.0;
            let lid_chunks = pcm_16k_mono.len() / vad::CHUNK;
            let cand_refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
            let t_lid = Instant::now();
            let detected = par::with_threads(self.threads, || {
                lid.detect_with_vad_probs(pcm_16k_mono, &vad_probs[..lid_chunks.min(vad_probs.len())], &cand_refs)
            });
            lid_ms = t_lid.elapsed().as_secs_f64() * 1000.0;
            shared_vad_probs = Some(vad_probs);
            match detected {
                Some((code, _prob)) => code,
                None => {
                    // Silence / no speech detected by VAD: return empty transcript without loading a pack.
                    return Ok((
                        String::new(),
                        CohereTiming {
                            audio_s,
                            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            timestamps_exact: true,
                            ..Default::default()
                        },
                    ));
                }
            }
        };

        let resident = self.lru.resident_indices();
        let pack_idx = select_pack_index(&self.layout.packs, &resident, &resolved_lang)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no TinyASR pack in {} covers language '{resolved_lang}'",
                    self.layout.root.display()
                )
            })?;
        let threads = self.threads;
        let beam = self.beam;
        let t_load = Instant::now();
        self.ensure_pack_loaded(pack_idx)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let model = self.lru.get_mru().expect("pack loaded");
        let lang_idx = model
            .langs
            .iter()
            .position(|l| lang_eq(&l.code, &resolved_lang))
            .or_else(|| {
                model
                    .langs
                    .iter()
                    .position(|l| lang_eq(lang_base(&l.code), lang_base(&resolved_lang)))
            })
            .ok_or_else(|| anyhow::anyhow!("pack does not contain language '{resolved_lang}'"))?;

        let (words, st) = par::with_threads(threads, || {
            text::transcribe_recording(
                model,
                &self.vad,
                pcm_16k_mono,
                lang_idx,
                beam,
                shared_vad_probs.as_deref(),
            )
        });
        // Paragraph / line-break formatting (`tinypar`) for long finished recordings: inserts `\n` /
        // `\n\n` pseudo-words at sentence boundaries; word text and timestamps are unchanged.
        let words = match &self.para {
            Some(para) => para.format_all(vec![words], &resolved_lang),
            None => words,
        };
        let full_text = text::assemble_text(&words);
        let word_ts: Vec<WordTimestamp> = words
            .iter()
            .filter(|w| w.text != "\n" && w.text != "\n\n")
            .map(|w| WordTimestamp {
                word: w.text.clone(),
                start: w.start as f64,
                end: w.end as f64,
            })
            .collect();
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let total_vad_ms = vad_ms + st.vad_ms;
        if std::env::var("LUNATIC_TINYASR_TIMING").is_ok_and(|v| v == "1") {
            #[cfg(target_arch = "x86_64")]
            let simd_tag = x86::X86Simd::active().as_str();
            #[cfg(target_arch = "aarch64")]
            let simd_tag = if std::arch::is_aarch64_feature_detected!("i8mm") {
                "aarch64+i8mm"
            } else if std::arch::is_aarch64_feature_detected!("dotprod") {
                "aarch64+dotprod"
            } else {
                "aarch64+neon"
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let simd_tag = std::env::consts::ARCH;
            eprintln!(
                "[tinyasr] simd={simd_tag} threads={threads} audio={audio_s:.2}s total={total_ms:.1}ms \
                 vad={total_vad_ms:.1}ms lid={lid_ms:.1}ms load={load_ms:.1}ms mel={:.1}ms \
                 embed={:.1}ms stacks={:.1}ms dec={:.1}ms pieces={} eou={}",
                st.mel_ms, st.embed_ms, st.stacks_ms, st.dec_ms, st.pieces, st.eou_checks
            );
        }
        Ok((
            full_text,
            CohereTiming {
                audio_s,
                mel_ms: st.mel_ms,
                enc_ms: st.embed_ms + st.stacks_ms,
                dec_ms: st.dec_ms,
                total_ms,
                n_tokens: word_ts.len(),
                words: word_ts,
                timestamps_exact: true,
                ..Default::default()
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn build_synthetic_tzf_header(magic: &[u8; 4], langs: &[&str]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(magic);
        // cfg: 1 entry ("n_langs" -> langs.len())
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(7u16).to_le_bytes());
        buf.extend_from_slice(b"n_langs");
        buf.extend_from_slice(&(langs.len() as i32).to_le_bytes());
        // text: lang.0..lang.(n-1)
        buf.extend_from_slice(&(langs.len() as u32).to_le_bytes());
        for (i, l) in langs.iter().enumerate() {
            let k = format!("lang.{i}");
            buf.extend_from_slice(&(k.len() as u16).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&(l.len() as u16).to_le_bytes());
            buf.extend_from_slice(l.as_bytes());
        }
        // 0 tensors, 0 pieces
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf
    }

    #[test]
    fn pack_source_caches_the_decompressed_tzf_and_revalidates_on_mtime() {
        let dir = tempfile::tempdir().unwrap();
        let plain_bytes = build_synthetic_tzf_header(b"TZF3", &["en", "ru", "uk"]);
        let gz_path = dir.path().join("en-ru-uk.tzf.gz");
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&plain_bytes).unwrap();
        std::fs::write(&gz_path, enc.finish().unwrap()).unwrap();
        let entry = PackEntry { path: gz_path.clone(), is_gz: true, langs: vec!["en".into()] };
        // First call decompresses and writes the cache.
        match pack_source(&entry).unwrap() {
            PackSource::Bytes(b) => assert_eq!(b, plain_bytes),
            PackSource::File(_) => panic!("expected freshly decompressed bytes on first load"),
        }
        let cache = decompressed_cache_path(&gz_path).unwrap();
        assert_eq!(cache.file_name().unwrap().to_str(), Some("en-ru-uk.tzf.cache"));
        assert_eq!(std::fs::read(&cache).unwrap(), plain_bytes);
        // Second call reuses the cache file (no inflate).
        match pack_source(&entry).unwrap() {
            PackSource::File(p) => assert_eq!(p, cache),
            PackSource::Bytes(_) => panic!("expected the cache file on the second load"),
        }
        // A newer .gz (mtime after the cache) invalidates it.
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
        std::fs::File::options().write(true).open(&gz_path).unwrap().set_modified(later).unwrap();
        assert!(!cache_fresh(&cache, &gz_path));
        match pack_source(&entry).unwrap() {
            PackSource::Bytes(_) => {}
            PackSource::File(_) => panic!("expected re-decompression after the .gz changed"),
        }
        // Empty cache is never fresh.
        std::fs::write(&cache, b"").unwrap();
        assert!(!cache_fresh(&cache, &gz_path));
        // `read_maybe_gz_cached` reuses the same cache naming for the VAD / tinylid files.
        let vad_gz = dir.path().join("silero_vad.onnx.gz");
        let vad_raw = b"onnx-bytes".repeat(64);
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&vad_raw).unwrap();
        std::fs::write(&vad_gz, enc.finish().unwrap()).unwrap();
        assert_eq!(read_maybe_gz_cached(&vad_gz).unwrap(), vad_raw);
        let vad_cache = decompressed_cache_path(&vad_gz).unwrap();
        assert_eq!(vad_cache.file_name().unwrap().to_str(), Some("silero_vad.onnx.cache"));
        assert_eq!(std::fs::read(&vad_cache).unwrap(), vad_raw);
        // A newer .gz invalidates the cache here too.
        std::fs::File::options().write(true).open(&vad_gz).unwrap().set_modified(later).unwrap();
        assert_eq!(read_maybe_gz_cached(&vad_gz).unwrap(), vad_raw);
        // A plain pack is always read directly.
        let plain = dir.path().join("fr-de.tzf");
        std::fs::write(&plain, &plain_bytes).unwrap();
        let pe = PackEntry { path: plain.clone(), is_gz: false, langs: vec!["fr".into()] };
        match pack_source(&pe).unwrap() {
            PackSource::File(p) => assert_eq!(p, plain),
            PackSource::Bytes(_) => panic!("plain packs never decompress"),
        }
    }

    #[test]
    fn tzf_header_reads_plain_and_gzip_and_rejects_bad_magic() {
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().join("en-ru-uk.tzf");
        std::fs::write(&plain, build_synthetic_tzf_header(b"TZF3", &["en", "ru", "uk"])).unwrap();
        assert_eq!(read_tzf_langs(&plain).unwrap(), vec!["en", "ru", "uk"]);

        let gz = dir.path().join("fr-de.tzf.gz");
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&build_synthetic_tzf_header(b"TZF7", &["fr", "de"]))
            .unwrap();
        std::fs::write(&gz, enc.finish().unwrap()).unwrap();
        assert_eq!(read_tzf_langs(&gz).unwrap(), vec!["fr", "de"]);

        let bad = dir.path().join("bad.tzf");
        std::fs::write(&bad, b"NOPE1234").unwrap();
        assert!(read_tzf_langs(&bad).is_err());

        let trunc = dir.path().join("trunc.tzf");
        std::fs::write(&trunc, b"TZF3\x01").unwrap();
        assert!(read_tzf_langs(&trunc).is_err());
    }

    #[test]
    fn discover_tinyasr_handles_single_file_and_pack_directory() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("en-ru-uk.tzf.gz");
        let mut enc = GzEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&build_synthetic_tzf_header(b"TZF3", &["en", "ru", "uk"]))
            .unwrap();
        std::fs::write(&p1, enc.finish().unwrap()).unwrap();

        let p2 = dir.path().join("fr-de.tzf");
        std::fs::write(&p2, build_synthetic_tzf_header(b"TZF5", &["fr", "de"])).unwrap();
        std::fs::write(dir.path().join("silero_vad.onnx.gz"), b"vad").unwrap();
        std::fs::write(dir.path().join("tinylid.bin.gz"), b"lid").unwrap();
        std::fs::write(dir.path().join("tinypar.tpar.gz"), b"par").unwrap();
        std::fs::write(dir.path().join("README.md"), b"ignored").unwrap();

        let layout = discover_tinyasr(dir.path()).unwrap().unwrap();
        assert_eq!(layout.packs.len(), 2);
        assert_eq!(layout.packs[0].langs, vec!["en", "ru", "uk"]);
        assert!(layout.packs[0].is_gz);
        assert_eq!(layout.packs[1].langs, vec!["fr", "de"]);
        assert!(!layout.packs[1].is_gz);
        assert!(layout.vad_path.is_some());
        assert!(layout.lid_path.is_some());
        assert!(layout.para_path.is_some());

        let single = discover_tinyasr(&p2).unwrap().unwrap();
        assert_eq!(single.packs.len(), 1);
        assert_eq!(single.name, "tinyasr-fr-de");
        assert!(single.vad_path.is_some());
    }

    #[test]
    fn select_pack_prefers_resident_then_single_lang_then_lex() {
        let packs = vec![
            PackEntry { path: PathBuf::from("en-es-it-pt.tzf.gz"), is_gz: true, langs: vec!["en".into(), "es".into()] },
            PackEntry { path: PathBuf::from("en-fa.tzf.gz"), is_gz: true, langs: vec!["en".into(), "fa".into()] },
            PackEntry { path: PathBuf::from("en-ru-uk.tzf.gz"), is_gz: true, langs: vec!["en".into(), "ru".into()] },
            PackEntry { path: PathBuf::from("fa.tzf.gz"), is_gz: true, langs: vec!["fa".into()] },
        ];
        // Resident pack wins over everything else.
        assert_eq!(select_pack_index(&packs, &[2], "en"), Some(2));
        // Single-language pack wins when none resident.
        assert_eq!(select_pack_index(&packs, &[], "fa"), Some(3));
        // Otherwise deterministic lexicographical first.
        assert_eq!(select_pack_index(&packs, &[], "en"), Some(0));
    }

    #[test]
    fn parse_lang_candidates_handles_single_multi_auto_and_errors() {
        let avail: Vec<String> = ["en", "ru", "uk", "de", "uz-Latn"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(parse_lang_candidates(None, &avail).unwrap(), avail);
        assert_eq!(parse_lang_candidates(Some("auto"), &avail).unwrap(), avail);
        assert_eq!(parse_lang_candidates(Some("de"), &avail).unwrap(), vec!["de"]);
        assert_eq!(
            parse_lang_candidates(Some("en, de, ru"), &avail).unwrap(),
            vec!["en", "de", "ru"]
        );
        assert_eq!(parse_lang_candidates(Some("uz"), &avail).unwrap(), vec!["uz-Latn"]);
        let err = parse_lang_candidates(Some("en,xx"), &avail).unwrap_err();
        assert!(err.to_string().contains("xx"));
    }

    #[test]
    fn lru_cache_evicts_oldest_and_promotes_hits() {
        let mut lru = PackLru::new(2);
        assert_eq!(lru.insert(0, "a"), None);
        assert_eq!(lru.insert(1, "b"), None);
        assert!(lru.touch(0)); // 0 is now MRU, 1 is LRU
        assert_eq!(lru.insert(2, "c"), Some(1)); // 1 evicted
        assert_eq!(lru.resident_indices(), vec![2, 0]);
    }

    #[test]
    fn assemble_words_respects_join_flag() {
        let words = vec![
            text::Word { text: "Hello".into(), start: 0.0, end: 0.4, join: false },
            text::Word { text: "world.".into(), start: 0.4, end: 0.8, join: false },
        ];
        assert_eq!(text::assemble_text(&words), "Hello world.");

        let cjk = vec![
            text::Word { text: "你".into(), start: 0.0, end: 0.2, join: false },
            text::Word { text: "好".into(), start: 0.2, end: 0.4, join: true },
        ];
        assert_eq!(text::assemble_text(&cjk), "你好");
    }
}
