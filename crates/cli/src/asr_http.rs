//! Persistent OpenAI-compatible HTTP ASR server (`POST /v1/audio/transcriptions`,
//! `GET /v1/models`, `GET /health`) and warm-model `--stdin-jsonl` worker for
//! Cohere Transcribe 2.0, Nemotron 3.5 ASR Streaming 0.6B, and Whisper Large v3 / Turbo.

use anyhow::{bail, Context, Result};
use model::cohere_asr::{estimate_word_timestamps, is_cjk_char, CohereTiming};
use model::cohere_audio::{decode_audio_16k_mono, load_wav_16k_mono};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::diar_format::{format_diarized_json, format_verbose_json_diarized, label_words, Labelled};
use lunatic_asr::{diarization_support, AsrEngine as Engine, DiarResult, ModelInfo, Task, TranscribeOptions};

/// Whether a request asks for speaker labels, and in which response shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiarRequest {
    Off,
    /// `verbose_json` with `diarize` set: today's verbose JSON plus speakers.
    Verbose,
    /// OpenAI's `diarized_json`.
    DiarizedJson,
}

/// `diarized_json` always diarises; `verbose_json` does when `diarize` is 1, true or yes; nothing else does.
pub fn diar_request(response_format: &str, diarize_field: Option<&str>) -> DiarRequest {
    let yes = diarize_field.map(str::trim).is_some_and(|v| {
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes")
    });
    match response_format {
        "diarized_json" => DiarRequest::DiarizedJson,
        "verbose_json" if yes => DiarRequest::Verbose,
        _ => DiarRequest::Off,
    }
}

pub const NO_DIARIZER: &str = "this server was started without --diarizer";

/// Why a diarised request must be refused, decided before any work: an ASR model without model-aligned
/// word times (checked first, because restarting with `--diarizer` can't help it), or no diariser loaded.
/// `None` when the request can be served.
pub fn diar_refusal(req: DiarRequest, info: &ModelInfo, have_diarizer: bool) -> Option<String> {
    if req == DiarRequest::Off {
        return None;
    }
    if let Err(why) = diarization_support(info) {
        return Some(why);
    }
    (!have_diarizer).then(|| NO_DIARIZER.to_string())
}

/// The loaded diariser, if any. Diarisation runs on Apple Silicon Metal, AMD RDNA / Intel Arc Vulkan and NVIDIA CUDA.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub type DiarSlot = Option<lunatic_asr::Diarizer>;
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
pub type DiarSlot = ();

/// Load the diariser in `dir` on `device`, or an empty slot when `dir` is `None`.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub fn load_diar_slot(dir: Option<&Path>, device: Option<usize>) -> Result<DiarSlot> {
    dir.map(|d| lunatic_asr::Diarizer::load(d, device)).transpose()
}
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
pub fn load_diar_slot(dir: Option<&Path>, _device: Option<usize>) -> Result<DiarSlot> {
    anyhow::ensure!(dir.is_none(), "diarisation needs Apple Silicon Metal, AMD RDNA/Intel Arc Vulkan or NVIDIA CUDA");
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "vulkan"))]
fn diar_loaded(slot: &DiarSlot) -> bool {
    slot.is_some()
}
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
fn diar_loaded(_slot: &DiarSlot) -> bool {
    false
}

/// Diarise 16 kHz mono PCM with the slot's diariser.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
pub fn run_diar(slot: &mut DiarSlot, pcm: &[f32]) -> Result<DiarResult> {
    slot.as_mut().context(NO_DIARIZER)?.diarize(pcm)
}
#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
pub fn run_diar(_slot: &mut DiarSlot, _pcm: &[f32]) -> Result<DiarResult> {
    bail!("diarisation needs Apple Silicon Metal, AMD RDNA/Intel Arc Vulkan or NVIDIA CUDA")
}

/// Both engines behind the server's one lock, so requests run one at a time.
struct Engines {
    asr: Engine,
    diar: DiarSlot,
}

/// A request field value fit for a log line: control characters replaced, at most 100 characters,
/// `-` when absent or empty.
fn log_value(v: Option<&str>) -> String {
    match v.map(str::trim).filter(|s| !s.is_empty()) {
        None => "-".to_string(),
        Some(s) => s.chars().take(100).map(|c| if c.is_control() { '_' } else { c }).collect(),
    }
}

pub(crate) const MAX_ASR_BODY_BYTES: usize = 256 * 1024 * 1024; // 256 MiB (~2 hours of 16 kHz PCM)

/// Transcription request settings from the query string, overridden by multipart form fields.
/// OpenAI's `chunking_strategy`, `known_speaker_names[]` and `known_speaker_references[]` are accepted
/// and ignored (no speaker naming).
pub(crate) struct RequestFields {
    lang: Option<String>,
    mode: String,
    max_tokens: usize,
    leading_space_words: bool,
    pub(crate) response_format: String,
    pub(crate) task: Option<String>,
    pub(crate) diarize: Option<String>,
    pub(crate) request_model: Option<String>,
}

fn is_yes(v: &str) -> bool {
    matches!(v, "1" | "true" | "TRUE" | "yes")
}

impl RequestFields {
    pub(crate) fn from_query(q: &HashMap<String, String>, default_mode: &str, default_max_tokens: usize) -> Self {
        let response_format = q
            .get("response_format")
            .cloned()
            .or_else(|| {
                q.get("output").and_then(|o| match o.as_str() {
                    "txt" | "text" => Some("text".to_string()),
                    "json" => Some("json".to_string()),
                    _ => None,
                })
            })
            .unwrap_or_else(|| "json".to_string());
        let mut leading_space_words =
            std::env::var("LUNATIC_ASR_LEADING_SPACE_WORDS").ok().as_deref().is_some_and(is_yes);
        if let Some(v) = q.get("leading_space_words") {
            leading_space_words = is_yes(v);
        }
        Self {
            lang: q.get("language").or_else(|| q.get("lang")).cloned(),
            response_format,
            mode: q.get("mode").cloned().unwrap_or_else(|| default_mode.to_string()),
            task: q.get("task").cloned(),
            max_tokens: q.get("max_tokens").and_then(|s| s.parse::<usize>().ok()).unwrap_or(default_max_tokens),
            leading_space_words,
            diarize: q.get("diarize").cloned(),
            request_model: q.get("model").cloned(),
        }
    }

    pub(crate) fn apply_multipart(&mut self, fields: &HashMap<String, &[u8]>) {
        let text = |k: &str| fields.get(k).and_then(|v| std::str::from_utf8(v).ok()).map(str::trim);
        let nonempty = |k: &str| text(k).filter(|s| !s.is_empty()).map(str::to_string);
        let lang = fields.get("language").or_else(|| fields.get("lang"));
        if let Some(s) = lang.and_then(|v| std::str::from_utf8(v).ok()).map(str::trim).filter(|s| !s.is_empty()) {
            self.lang = Some(s.to_string());
        }
        if let Some(s) = nonempty("response_format") {
            self.response_format = s;
        }
        if let Some(s) = nonempty("mode") {
            self.mode = s;
        }
        if let Some(v) = fields.get("task") {
            self.task = Some(std::str::from_utf8(v).unwrap_or_default().trim().to_string());
        }
        if let Some(n) = text("max_tokens").and_then(|s| s.parse::<usize>().ok()) {
            self.max_tokens = n;
        }
        if let Some(s) = text("leading_space_words") {
            self.leading_space_words = is_yes(s);
        }
        if let Some(s) = text("diarize") {
            self.diarize = Some(s.to_string());
        }
        if let Some(s) = nonempty("model") {
            self.request_model = Some(s);
        }
    }
}

pub(crate) fn request_task(path: &str, requested: Option<&str>, supports_translate: bool) -> Result<Task> {
    let translations = path == "/v1/audio/translations";
    let task = Task::from_str(requested.unwrap_or(if translations { "translate" } else { "transcribe" }))?;
    anyhow::ensure!(!translations || task == Task::Translate, "translations require task=translate");
    anyhow::ensure!(task != Task::Translate || supports_translate, "model does not support translation");
    Ok(task)
}

/// Build the OpenAI-compatible response payload (`json`, `verbose_json`, or `text`).
pub fn format_transcription_response(
    text: &str,
    tm: &CohereTiming,
    lang: Option<&str>,
    response_format: &str,
) -> (String, &'static str) {
    format_transcription_response_with_opts(text, tm, lang, response_format, false)
}

/// Build the OpenAI-compatible response payload with optional leading-space word formatting
/// (`leading_space_words = true` emits `" word"` entries for `whisper_streaming` / WLK compatibility).
pub fn format_transcription_response_with_opts(
    text: &str,
    tm: &CohereTiming,
    lang: Option<&str>,
    response_format: &str,
    leading_space_words: bool,
) -> (String, &'static str) {
    format_response(text, tm, lang, response_format, leading_space_words, Task::Transcribe)
}

fn format_response(text: &str, tm: &CohereTiming, lang: Option<&str>, response_format: &str,
                   leading_space_words: bool, task: Task) -> (String, &'static str) {
    match response_format {
        "text" => (format!("{text}\n"), "text/plain; charset=utf-8"),
        "verbose_json" => {
            let words_vec = if !tm.words.is_empty() {
                tm.words.clone()
            } else {
                estimate_word_timestamps(text, 0.0, tm.audio_s)
            };
            let words_json: Vec<Value> = words_vec
                .iter()
                .map(|w| {
                    let starts_cjk = w.word.chars().next().is_some_and(is_cjk_char);
                    let word = if leading_space_words && !starts_cjk && !w.word.starts_with(' ') {
                        format!(" {}", w.word)
                    } else {
                        w.word.clone()
                    };
                    json!({ "word": word, "start": w.start, "end": w.end })
                })
                .collect();
            let dur = (tm.audio_s * 1000.0).round() / 1000.0;
            let body = json!({
                "task": task.as_str(),
                "language": lang.unwrap_or("auto"),
                "duration": dur,
                "text": text,
                "words": words_json,
                "timestamps_exact": tm.timestamps_exact,
                "segments": [{
                    "id": 0,
                    "start": 0.0,
                    "end": dur,
                    "text": text,
                }],
                "usage": {
                    "audio_s": dur,
                    "elapsed_ms": (tm.total_ms * 100.0).round() / 100.0,
                    "rtfx": (tm.rtfx() * 10.0).round() / 10.0,
                    "mel_ms": (tm.mel_ms * 100.0).round() / 100.0,
                    "enc_ms": (tm.enc_ms * 100.0).round() / 100.0,
                    "dec_ms": (tm.dec_ms * 100.0).round() / 100.0,
                    "tokens": tm.n_tokens,
                }
            });
            (body.to_string(), "application/json")
        }
        _ => (json!({ "text": text }).to_string(), "application/json"),
    }
}

/// Persistent warm-model JSON-lines worker on `stdin`/`stdout`.
/// Input line: `{"wav": "/path/to.wav", "language": "en", "mode": "verbatim"}`
///          or `{"wav_base64": "...", "language": "en"}`
///          or `{"pcm_s16le_base64": "...", "language": "en"}`
pub fn run_stdin_jsonl(
    engine: &mut Engine,
    default_lang: Option<&str>,
    default_mode: &str,
    default_max_tokens: usize,
) -> Result<()> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match handle_jsonl_line(engine, trimmed, default_lang, default_mode, default_max_tokens) {
            Ok(v) => v,
            Err(e) => json!({ "error": e.to_string() }),
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}

fn handle_jsonl_line(
    engine: &mut Engine,
    line: &str,
    default_lang: Option<&str>,
    default_mode: &str,
    default_max_tokens: usize,
) -> Result<Value> {
    let v: Value = serde_json::from_str(line).context("invalid JSON line")?;
    let lang = v
        .get("language")
        .or_else(|| v.get("lang"))
        .and_then(|x| x.as_str())
        .or(default_lang);
    let mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or(default_mode);
    let max_tokens = v
        .get("max_tokens")
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .unwrap_or(default_max_tokens);

    let pcm = if let Some(p) = v.get("wav").and_then(|x| x.as_str()) {
        load_wav_16k_mono(Path::new(p))?.0
    } else if let Some(b64) = v.get("wav_base64").and_then(|x| x.as_str()) {
        let bytes = decode_base64(b64)?;
        decode_audio_16k_mono(&bytes)?.0
    } else if let Some(b64) = v.get("pcm_s16le_base64").and_then(|x| x.as_str()) {
        let bytes = decode_base64(b64)?;
        decode_pcm_s16le(&bytes)
    } else if let Some(b64) = v.get("pcm_f32le_base64").and_then(|x| x.as_str()) {
        let bytes = decode_base64(b64)?;
        decode_pcm_f32le(&bytes)
    } else {
        bail!("JSON line must include 'wav', 'wav_base64', 'pcm_s16le_base64', or 'pcm_f32le_base64'");
    };

    let (text, tm) = engine.transcribe(&pcm, &TranscribeOptions {
        language: lang.map(str::to_owned), mode: mode.to_owned(), max_tokens, ..Default::default()
    })?;
    let (body, _) = format_transcription_response(&text, &tm, lang, "verbose_json");
    Ok(serde_json::from_str(&body)?)
}

/// Start a persistent HTTP/1.1 ASR server exposing `/v1/audio/transcriptions`, `/v1/models`, and `/health`.
/// With a diariser in `diarizer`, `diarized_json` and `verbose_json` + `diarize=true` requests get speakers.
pub fn serve_asr_http(
    bind_addr: SocketAddr,
    model_name: String,
    engine: Engine,
    diarizer: DiarSlot,
    default_mode: String,
    default_max_tokens: usize,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr).with_context(|| format!("bind {bind_addr}"))?;
    serve::http::report_proxy_addr(listener.local_addr()?)?;
    let info = Arc::new(engine.info().clone());
    let have_diarizer = diar_loaded(&diarizer);
    let engines = Arc::new(Mutex::new(Engines { asr: engine, diar: diarizer }));
    println!(
        "serving ASR on http://{bind_addr} (model={model_name}{}; POST /v1/audio/transcriptions, GET /v1/models, GET /health)",
        if have_diarizer { ", diarizer loaded" } else { "" }
    );
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let eng = Arc::clone(&engines);
        let info = Arc::clone(&info);
        let mname = model_name.clone();
        let dmode = default_mode.clone();
        std::thread::spawn(move || {
            let _ = handle_conn(stream, &mname, &info, &eng, have_diarizer, &dmode, default_max_tokens);
        });
    }
    Ok(())
}

fn handle_conn(
    mut stream: TcpStream,
    model_name: &str,
    info: &ModelInfo,
    engines: &Arc<Mutex<Engines>>,
    have_diarizer: bool,
    default_mode: &str,
    default_max_tokens: usize,
) -> Result<()> {
    let supports_translate = info.supports_translate;
    let _ = stream.set_nodelay(true);
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    let (path, query_str) = raw_target.split_once('?').unwrap_or((raw_target, ""));

    let mut headers: HashMap<String, String> = HashMap::new();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 {
            break;
        }
        let t = h.trim();
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if headers
        .get("expect")
        .map(|v| v.eq_ignore_ascii_case("100-continue"))
        .unwrap_or(false)
    {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    match (method, path) {
        ("GET", "/health") => {
            let body = json!({ "status": "ok", "model": model_name, "type": "asr" }).to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let entry = format_asr_model_entry(model_name, supports_translate);
            let body = json!({
                "object": "list",
                "data": [entry],
                "first_id": model_name,
                "last_id": model_name,
                "has_more": false,
            })
            .to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
        }
        ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/models/") => {
            let raw_id = p
                .strip_prefix("/v1/models/")
                .or_else(|| p.strip_prefix("/models/"))
                .unwrap_or("")
                .trim_end_matches('/');
            let decoded = url_decode(raw_id);
            if !decoded.is_empty() && (decoded == model_name || decoded == "default") {
                let body = format_asr_model_entry(model_name, supports_translate).to_string();
                write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())?;
            } else {
                let err = json!({ "error": { "message": format!("model '{decoded}' not found (loaded model: '{model_name}')") } }).to_string();
                write_http(&mut stream, 404, "Not Found", "application/json", err.as_bytes())?;
            }
        }
        ("POST", "/v1/audio/transcriptions") | ("POST", "/v1/audio/translations") => {
            let body = match read_http_body(&mut reader, &headers) {
                Ok(b) => b,
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes())?;
                    return Ok(());
                }
            };
            let ct = headers.get("content-type").map(String::as_str).unwrap_or("");
            let mut rf = RequestFields::from_query(&parse_query(query_str), default_mode, default_max_tokens);
            let fields = extract_boundary_or_sniff(ct, &body).map(|b| parse_multipart(&body, &b));
            if let Some(f) = &fields {
                rf.apply_multipart(f);
            }

            let task = match request_task(path, rf.task.as_deref(), supports_translate) {
                Ok(task) => task,
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
                }
            };
            let diar = diar_request(&rf.response_format, rf.diarize.as_deref());
            if let Some(reason) = diar_refusal(diar, info, have_diarizer) {
                eprintln!(
                    "asr: refused diarised request: request_model={} model={} family={} reason={}",
                    log_value(rf.request_model.as_deref()),
                    model_name,
                    info.family.as_str(),
                    reason
                );
                let err = json!({ "error": { "message": reason } }).to_string();
                return write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes());
            }

            let pcm_res = if let Some(fields) = &fields {
                if let Some(audio_bytes) = fields.get("file").or_else(|| fields.get("audio_file")) {
                    decode_audio_16k_mono(audio_bytes).map(|(p, _)| p)
                } else {
                    Err(anyhow::anyhow!("multipart body missing 'file' field"))
                }
            } else if ct.contains("audio/pcm") {
                if ct.contains("f32") {
                    Ok(decode_pcm_f32le(&body))
                } else {
                    Ok(decode_pcm_s16le(&body))
                }
            } else {
                decode_audio_16k_mono(&body).map(|(p, _)| p)
            };
            let pcm = match pcm_res {
                Ok(p) if !p.is_empty() => p,
                Ok(_) => {
                    let err = json!({ "error": { "message": "empty audio payload" } }).to_string();
                    write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes())?;
                    return Ok(());
                }
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    write_http(&mut stream, 400, "Bad Request", "application/json", err.as_bytes())?;
                    return Ok(());
                }
            };

            let RequestFields { lang, response_format, mode, max_tokens, leading_space_words, .. } = rf;
            let res: Result<(String, CohereTiming, Option<Labelled>)> = {
                let mut guard = engines
                    .lock()
                    .map_err(|_| anyhow::anyhow!("ASR engine lock poisoned"))?;
                let g = &mut *guard;
                g.asr
                    .transcribe(&pcm, &TranscribeOptions {
                        language: lang.clone(), mode, task, max_tokens, ..Default::default()
                    })
                    .and_then(|(text, tm)| {
                        // The same decoded PCM the ASR engine just transcribed, under the same lock.
                        let labelled = match diar {
                            DiarRequest::Off => None,
                            _ => Some(label_words(&text, &tm, &run_diar(&mut g.diar, &pcm)?)),
                        };
                        Ok((text, tm, labelled))
                    })
            };
            match res {
                Ok((text, tm, labelled)) => {
                    let (resp_body, resp_ct) = match (diar, &labelled) {
                        (DiarRequest::DiarizedJson, Some(l)) => (format_diarized_json(&text, &tm, l), "application/json"),
                        (DiarRequest::Verbose, Some(l)) => (
                            format_verbose_json_diarized(&text, &tm, lang.as_deref(), task, leading_space_words, l),
                            "application/json",
                        ),
                        _ => format_response(&text, &tm, lang.as_deref(), &response_format, leading_space_words, task),
                    };
                    write_http(&mut stream, 200, "OK", resp_ct, resp_body.as_bytes())?;
                }
                Err(e) => {
                    let err = json!({ "error": { "message": e.to_string() } }).to_string();
                    write_http(&mut stream, 500, "Internal Server Error", "application/json", err.as_bytes())?;
                }
            }
        }
        _ => {
            let err = json!({ "error": { "message": format!("unsupported route {method} {path}") } }).to_string();
            write_http(&mut stream, 404, "Not Found", "application/json", err.as_bytes())?;
        }
    }
    Ok(())
}

fn write_http(stream: &mut TcpStream, status: u16, reason: &str, ct: &str, body: &[u8]) -> Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn read_http_body<R: BufRead>(reader: &mut R, headers: &HashMap<String, String>) -> Result<Vec<u8>> {
    if headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            reader.read_line(&mut sz_line)?;
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("");
            let sz = usize::from_str_radix(sz_hex, 16).context("invalid chunk size")?;
            if sz == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if out.len().saturating_add(sz) > MAX_ASR_BODY_BYTES {
                bail!("request body exceeds 256 MiB limit");
            }
            let start = out.len();
            out.resize(start + sz, 0);
            reader.read_exact(&mut out[start..])?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf)?;
        }
        return Ok(out);
    }
    let len: usize = headers
        .get("content-length")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if len > MAX_ASR_BODY_BYTES {
        bail!("content-length {len} exceeds 256 MiB limit");
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

fn url_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn format_asr_model_entry(model_name: &str, supports_translate: bool) -> Value {
    let surfaces = if supports_translate {
        vec!["audio/transcriptions", "audio/translations"]
    } else {
        vec!["audio/transcriptions"]
    };
    let endpoints = if supports_translate {
        vec!["/v1/audio/transcriptions", "/v1/audio/translations"]
    } else {
        vec!["/v1/audio/transcriptions"]
    };
    json!({
        "id": model_name,
        "object": "model",
        "type": "model",
        "display_name": model_name,
        "owned_by": "lunatic-local",
        "lifecycle": "active",
        "surfaces": surfaces,
        "endpoints": endpoints,
        "status": { "value": "loaded" },
        "architecture": {
            "modality": "audio->text",
            "input_modalities": ["audio"],
            "output_modalities": ["text"]
        },
        "capabilities": {
            "audio_transcription": { "supported": true },
            "audio_translation": { "supported": supports_translate },
            "chat": { "supported": false },
            "decisions": { "supported": false }
        }
    })
}

pub(crate) fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        }
    }
    map
}

pub fn extract_boundary(ct: &str) -> Option<String> {
    if !ct.to_ascii_lowercase().contains("multipart/form-data") {
        return None;
    }
    for part in ct.split(';').skip(1) {
        let t = part.trim();
        if let Some(rest) = t.strip_prefix("boundary=").or_else(|| t.strip_prefix("BOUNDARY=")) {
            return Some(rest.trim_matches('"').to_string());
        }
    }
    None
}

/// Extract `boundary=` from `Content-Type`, or sniff it from the first `--<boundary>\r\n`
/// line of the body when a client (e.g. `triggered-whisper` / OkHttp with manual
/// `Content-Type: multipart/form-data`) omits the `boundary=` parameter.
pub fn extract_boundary_or_sniff(ct: &str, body: &[u8]) -> Option<String> {
    if let Some(b) = extract_boundary(ct) {
        return Some(b);
    }
    if !ct.to_ascii_lowercase().contains("multipart/form-data") || !body.starts_with(b"--") {
        return None;
    }
    let line_end = body.iter().position(|&b| b == b'\r' || b == b'\n')?;
    let candidate = std::str::from_utf8(&body[2..line_end]).ok()?.trim();
    if candidate.is_empty() || candidate.ends_with("--") {
        return None;
    }
    Some(candidate.to_string())
}

pub fn parse_multipart<'a>(body: &'a [u8], boundary: &str) -> HashMap<String, &'a [u8]> {
    let mut out = HashMap::new();
    let delim = format!("--{boundary}");
    let dbytes = delim.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = find_bytes(&body[pos..], dbytes) {
        let part_start = pos + rel + dbytes.len();
        if part_start + 2 > body.len() || &body[part_start..part_start + 2] == b"--" {
            break;
        }
        let header_start = if &body[part_start..part_start + 2] == b"\r\n" {
            part_start + 2
        } else {
            part_start
        };
        let Some(hdr_end_rel) = find_bytes(&body[header_start..], b"\r\n\r\n") else {
            break;
        };
        let hdr_bytes = &body[header_start..header_start + hdr_end_rel];
        let val_start = header_start + hdr_end_rel + 4;
        let Some(next_rel) = find_bytes(&body[val_start..], dbytes) else {
            break;
        };
        let mut val_end = val_start + next_rel;
        if val_end >= val_start + 2 && &body[val_end - 2..val_end] == b"\r\n" {
            val_end -= 2;
        }
        if let Ok(hdr_str) = std::str::from_utf8(hdr_bytes) {
            if let Some(name) = extract_form_name(hdr_str) {
                out.insert(name, &body[val_start..val_end]);
            }
        }
        pos = val_start + next_rel;
    }
    out
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_form_name(headers: &str) -> Option<String> {
    for line in headers.lines() {
        if line.to_ascii_lowercase().starts_with("content-disposition:") {
            for seg in line.split(';') {
                let t = seg.trim();
                if let Some(rest) = t.strip_prefix("name=") {
                    return Some(rest.trim_matches('"').to_string());
                }
            }
        }
    }
    None
}

fn decode_pcm_s16le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 * (1.0 / 32768.0))
        .collect()
}

fn decode_pcm_f32le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            vals.push(0xFFu8);
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("invalid base64 byte {b}"),
        };
        vals.push(v);
    }
    if vals.len() % 4 != 0 {
        bail!("invalid base64 length");
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    for ch in vals.chunks_exact(4) {
        let (a, b, c, d) = (ch[0], ch[1], ch[2], ch[3]);
        out.push((a << 2) | (b >> 4));
        if c != 0xFF {
            out.push((b << 4) | (c >> 2));
        }
        if d != 0xFF {
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_requires_model_support() {
        for path in ["/v1/audio/translations", "/v1/audio/transcriptions"] {
            assert!(request_task(path, Some("translate"), false).is_err());
            assert_eq!(request_task(path, Some("translate"), true).unwrap(), Task::Translate);
        }
        assert!(request_task("/v1/audio/translations", Some("transcribe"), true).is_err());
        assert!(request_task("/v1/audio/transcriptions", Some("invalid"), true).is_err());
        assert_eq!(request_task("/v1/audio/transcriptions", None, false).unwrap(), Task::Transcribe);
        assert_eq!(request_task("/v1/audio/translations", None, true).unwrap(), Task::Translate);
    }

    #[test]
    fn multipart_extracts_file_and_fields() {
        let ct = "multipart/form-data; boundary=----WebKitFormBoundary7MA4YWxkTrZu0gW";
        let b = extract_boundary(ct).unwrap();
        let body = concat!(
            "------WebKitFormBoundary7MA4YWxkTrZu0gW\r\n",
            "Content-Disposition: form-data; name=\"language\"\r\n\r\n",
            "en\r\n",
            "------WebKitFormBoundary7MA4YWxkTrZu0gW\r\n",
            "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n",
            "Content-Type: audio/wav\r\n\r\n",
            "RIFF1234\r\n",
            "------WebKitFormBoundary7MA4YWxkTrZu0gW--\r\n"
        );
        let fields = parse_multipart(body.as_bytes(), &b);
        assert_eq!(fields.get("language").copied(), Some(&b"en"[..]));
        assert_eq!(fields.get("file").copied(), Some(&b"RIFF1234"[..]));

        // Clients like triggered-whisper send `Content-Type: multipart/form-data` without `boundary=`.
        let sniffed = extract_boundary_or_sniff("multipart/form-data", body.as_bytes()).unwrap();
        assert_eq!(sniffed, "----WebKitFormBoundary7MA4YWxkTrZu0gW");
    }

    fn info(family: lunatic_asr::ModelFamily) -> lunatic_asr::ModelInfo {
        lunatic_asr::ModelInfo {
            name: "m".into(),
            family,
            arch: "x",
            languages: &[],
            supports_streaming: false,
            timestamps: lunatic_asr::TimestampQuality::Estimated,
            supports_translate: false,
            default_quant: "q4_1",
        }
    }

    #[test]
    fn request_kinds() {
        assert_eq!(diar_request("diarized_json", None), DiarRequest::DiarizedJson);
        assert_eq!(diar_request("diarized_json", Some("false")), DiarRequest::DiarizedJson);
        for yes in ["1", "true", "yes"] {
            assert_eq!(diar_request("verbose_json", Some(yes)), DiarRequest::Verbose);
        }
        assert_eq!(diar_request("verbose_json", None), DiarRequest::Off);
        assert_eq!(diar_request("verbose_json", Some("false")), DiarRequest::Off);
        assert_eq!(diar_request("json", Some("true")), DiarRequest::Off);
        assert_eq!(diar_request("text", Some("true")), DiarRequest::Off);
    }

    #[test]
    fn refusals() {
        use lunatic_asr::ModelFamily;
        let whisper = info(ModelFamily::Whisper);
        let cohere = info(ModelFamily::CohereTranscribe);
        // A Whisper server never has a diariser (`serve` refuses `--diarizer` for it at startup), so the
        // reachable Whisper case is no diariser: it must say why Whisper can't, not suggest --diarizer.
        for req in [DiarRequest::DiarizedJson, DiarRequest::Verbose] {
            let msg = diar_refusal(req, &whisper, false).unwrap();
            assert!(msg.contains("estimated"), "{msg}");
            assert!(!msg.contains("--diarizer"), "{msg}");
        }
        let msg = diar_refusal(DiarRequest::Verbose, &cohere, false).unwrap();
        assert!(msg.contains("--diarizer"), "{msg}");
        let msg = diar_refusal(DiarRequest::DiarizedJson, &cohere, false).unwrap();
        assert!(msg.contains("--diarizer"), "{msg}");
        assert_eq!(diar_refusal(DiarRequest::DiarizedJson, &cohere, true), None);
        assert_eq!(diar_refusal(DiarRequest::Verbose, &info(ModelFamily::NemotronAsr), true), None);
        assert_eq!(diar_refusal(DiarRequest::Off, &whisper, false), None);
        assert_eq!(diar_refusal(DiarRequest::Off, &cohere, false), None);
    }

    #[test]
    fn diar_request_fields_and_ignored_openai_fields() {
        let ct = "multipart/form-data; boundary=XyZ";
        let part = |name: &str, val: &str| {
            format!("--XyZ\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n")
        };
        let body = [
            part("model", "gpt-4o-transcribe-diarize"),
            part("response_format", "verbose_json"),
            part("diarize", "true"),
            part("chunking_strategy", "auto"),
            part("known_speaker_names[]", "agent"),
            part("known_speaker_references[]", "data:audio/wav;base64,AAAA"),
            part("file", "RIFF1234"),
            "--XyZ--\r\n".to_string(),
        ]
        .concat();
        let fields = parse_multipart(body.as_bytes(), &extract_boundary(ct).unwrap());
        let mut q = RequestFields::from_query(&parse_query("diarize=false&model=q"), "verbatim", 448);
        q.apply_multipart(&fields);
        assert_eq!(q.request_model.as_deref(), Some("gpt-4o-transcribe-diarize"));
        assert_eq!(diar_request(&q.response_format, q.diarize.as_deref()), DiarRequest::Verbose);
        assert_eq!(fields.get("file").copied(), Some(&b"RIFF1234"[..]));

        let q = RequestFields::from_query(&parse_query("response_format=diarized_json"), "verbatim", 448);
        assert_eq!(q.request_model, None);
        assert_eq!(diar_request(&q.response_format, q.diarize.as_deref()), DiarRequest::DiarizedJson);
    }

    #[test]
    fn log_value_strips_control_characters() {
        assert_eq!(log_value(None), "-");
        assert_eq!(log_value(Some("")), "-");
        assert_eq!(log_value(Some("a\nb\tc")), "a_b_c");
        assert_eq!(log_value(Some(&"x".repeat(500))).len(), 100);
    }

    #[test]
    fn verbose_json_includes_words_and_usage() {
        let tm = CohereTiming {
            audio_s: 2.0,
            mel_ms: 1.0,
            enc_ms: 20.0,
            dec_ms: 10.0,
            total_ms: 31.0,
            enc_frames: 25,
            n_tokens: 4,
            ..Default::default()
        };
        let (s, ct) = format_transcription_response("hello world", &tm, Some("en"), "verbose_json");
        assert_eq!(ct, "application/json");
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["text"], "hello world");
        assert_eq!(v["words"].as_array().unwrap().len(), 2);
        assert_eq!(v["words"][0]["word"], "hello");
        assert_eq!(v["words"][1]["word"], "world");

        let (s_ls, _) =
            format_transcription_response_with_opts("hello world", &tm, Some("en"), "verbose_json", true);
        let v_ls: Value = serde_json::from_str(&s_ls).unwrap();
        assert_eq!(v_ls["words"][0]["word"], " hello");
        assert_eq!(v_ls["words"][1]["word"], " world");
    }

    #[test]
    fn asr_model_entry_reports_surfaces_modalities_and_status() {
        let cohere = format_asr_model_entry("cohere-transcribe-2.0-nano", false);
        assert_eq!(cohere["id"], "cohere-transcribe-2.0-nano");
        assert_eq!(cohere["object"], "model");
        assert_eq!(cohere["type"], "model");
        assert_eq!(cohere["status"]["value"], "loaded");
        assert_eq!(cohere["surfaces"], json!(["audio/transcriptions"]));
        assert_eq!(cohere["architecture"]["modality"], "audio->text");
        assert_eq!(cohere["capabilities"]["audio_translation"]["supported"], false);

        let whisper = format_asr_model_entry("whisper-large-v3", true);
        assert_eq!(whisper["surfaces"], json!(["audio/transcriptions", "audio/translations"]));
        assert_eq!(whisper["capabilities"]["audio_translation"]["supported"], true);
    }
}
