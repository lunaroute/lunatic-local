//! Persistent OpenAI-compatible HTTP/1.1 TTS server (`POST /v1/audio/speech`,
//! `GET /v1/models`, `GET /health`) and warm-model `--stdin-jsonl` worker for
//! Qwen3-TTS-12Hz (`0.6B`/`1.7B`, `Base` X-vector voice cloning + `CustomVoice`).

use anyhow::{bail, ensure, Context, Result};
use lunatic_tts::{
    encode_pcm16_le, encode_wav_pcm16_24k, prepare_reference_wav_24k, rms_f32, StopReason,
    SynthesizeOptions, TtsEngine,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const MAX_TTS_BODY_BYTES: usize = 16 * 1024 * 1024; // 16 MiB
const DEFAULT_MAX_TOKENS: usize = 320;
const DEFAULT_CHUNK_FRAMES: usize = 4;
const DEFAULT_WALL_DEADLINE_S: u64 = 30;
const MAX_HTTP_HEADERS: usize = 128;

fn wall_deadline(max_tokens: usize, is_cpu: bool) -> Option<Duration> {
    if let Ok(raw) = std::env::var("LUNATIC_TTS_DEADLINE_S") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            return (secs > 0).then(|| Duration::from_secs(secs));
        }
    }
    let secs = if is_cpu {
        (max_tokens as u64).saturating_mul(2).max(120)
    } else {
        ((max_tokens as u64).div_ceil(8) + 15).max(DEFAULT_WALL_DEADLINE_S)
    };
    Some(Duration::from_secs(secs))
}

#[derive(Debug, Clone)]
pub struct SpeechRequest {
    pub input: String,
    pub voice: Option<String>,
    pub language: String,
    pub instruct: Option<String>,
    pub response_format: String,
    pub stream: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    /// `None` = omitted (Qwen3-TTS uses `DEFAULT_MAX_TOKENS`, Caramel-2 uses automatic patch cap).
    pub max_tokens: Option<usize>,
    pub seed: u64,
    pub chunk_frames: usize,
    pub ref_wav: Option<Vec<u8>>,
    /// Caramel-2 only.
    pub tone: Option<String>,
    pub steps: Option<usize>,
    pub best_of: Option<usize>,
    pub schedule: Option<String>,
}

#[derive(Debug)]
struct HttpErr {
    code: u16,
    reason: &'static str,
    msg: String,
}

impl HttpErr {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self { code: 400, reason: "Bad Request", msg: msg.into() }
    }
}

/// Start a persistent HTTP/1.1 TTS server exposing `/v1/audio/speech`, `/v1/models`, and `/health`.
pub fn serve_tts_http(
    bind_addr: SocketAddr,
    model_name: String,
    engine: TtsEngine,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr).with_context(|| format!("bind {bind_addr}"))?;
    serve::http::report_proxy_addr(listener.local_addr()?)?;
    let info = Arc::new(engine.info().clone());
    let engine = Arc::new(Mutex::new(engine));
    let status = Arc::new(crate::ServiceStatus::new());
    println!(
        "serving TTS on http://{bind_addr} (model={model_name}, variant={}, sr={}, voice_cloning={}; \
         POST /v1/audio/speech, GET /v1/models, GET /health)",
        info.variant.as_str(),
        info.sample_rate,
        info.supports_voice_cloning
    );
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let eng = Arc::clone(&engine);
        let inf = Arc::clone(&info);
        let mname = model_name.clone();
        let st = Arc::clone(&status);
        std::thread::spawn(move || {
            let _ = handle_conn(stream, &mname, &inf, &eng, &st);
        });
    }
    Ok(())
}

/// CLI default synthesis parameters forwarded into the `--stdin-jsonl` worker.
#[derive(Clone, Debug)]
pub struct JsonlDefaults<'a> {
    pub language: &'a str,
    pub voice: Option<&'a str>,
    pub instruct: Option<&'a str>,
    pub ref_wav: Option<&'a [u8]>,
    pub tone: Option<&'a str>,
    pub steps: Option<usize>,
    pub best_of: Option<usize>,
    pub schedule: Option<&'a str>,
    pub max_tokens: Option<usize>,
    pub chunk_frames: usize,
    pub seed: u64,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
}

/// Wall-clock deadline for a Caramel-2 request: takes run one at a time on Metal (~0.3 s per patch at
/// 16 steps), so budget from the automatic patch cap, `best_of` and `steps`, with a 120 s floor.
fn caramel_deadline(req: &SpeechRequest, is_cpu: bool) -> Duration {
    let steps = req.steps.unwrap_or(16).max(2) as u64;
    let best_of = req.best_of.unwrap_or(4).max(1) as u64;
    let cap = match req.max_tokens {
        Some(n) if n > 0 => n as u64,
        _ => (6 * (req.input.len() as u64 / 4 + 1) + 10).min(4096),
    };
    let per_patch_ms = 20 * steps; // ~20 ms per flow step per patch
    // The CPU oracle is roughly 30x slower than the Metal engine per patch.
    let cpu_factor: u64 = if is_cpu { 30 } else { 1 };
    Duration::from_millis((120_000 + cap * per_patch_ms * best_of * cpu_factor).min(3_600_000 * cpu_factor))
}

/// Persistent warm-model JSON-lines worker on `stdin`/`stdout`.
/// Input line: `{"input": "Hello", "voice": "ryan", "language": "english", "response_format": "wav"}`
///          or `{"input": "Hello", "ref_audio": "/path/to/ref.wav"}` / `{"ref_audio_base64": "..."}`
pub fn run_tts_stdin_jsonl(
    engine: &mut TtsEngine,
    defaults: &JsonlDefaults<'_>,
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
        let resp = match handle_jsonl_line(engine, trimmed, defaults) {
            Ok(v) => v,
            Err(e) => json!({ "error": e.to_string() }),
        };
        writeln!(out, "{resp}")?;
        out.flush()?;
    }
    Ok(())
}

fn parse_jsonl_request(
    line: &str,
    defaults: &JsonlDefaults<'_>,
) -> Result<SpeechRequest> {
    let v: Value = serde_json::from_str(line).context("invalid JSON line")?;
    let obj = v.as_object().context("JSON line must be an object")?;
    let input = match obj.get("input").or_else(|| obj.get("text")) {
        Some(Value::String(s)) => s.clone(),
        Some(_) => bail!("JSON line field 'input' must be a string"),
        None => bail!("JSON line requires 'input' (or 'text')"),
    };
    let voice = match json_opt_str(obj, "voice").map_err(|e| anyhow::anyhow!(e.msg))? {
        Some(s) if !s.is_empty() => Some(s),
        _ => defaults.voice.map(str::to_string),
    };
    let language = match obj.get("language").or_else(|| obj.get("lang")) {
        None | Some(Value::Null) => defaults.language.to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => bail!("field 'language' must be a string"),
    };
    let instruct = match obj.get("instruct") {
        None | Some(Value::Null) => defaults.instruct.map(str::to_string),
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => bail!("field 'instruct' must be a string"),
    };
    let response_format = json_opt_str(obj, "response_format")
        .map_err(|e| anyhow::anyhow!(e.msg))?
        .unwrap_or_else(|| "wav".to_string())
        .to_ascii_lowercase();
    let tone = match obj.get("tone") {
        None | Some(Value::Null) => defaults.tone.map(str::to_string),
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => bail!("field 'tone' must be a string"),
    };
    let steps = json_opt_usize_present(obj, "steps")
        .map_err(|e| anyhow::anyhow!(e.msg))?
        .or(defaults.steps);
    let best_of = json_opt_usize_present(obj, "best_of")
        .map_err(|e| anyhow::anyhow!(e.msg))?
        .or(defaults.best_of);
    let schedule = match obj.get("schedule") {
        None | Some(Value::Null) => defaults.schedule.map(str::to_string),
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => bail!("field 'schedule' must be a string"),
    };
    let max_tokens = json_opt_usize_present(obj, "max_tokens")
        .map_err(|e| anyhow::anyhow!(e.msg))?
        .or(defaults.max_tokens);
    let chunk_frames = json_opt_usize(obj, "chunk_frames", defaults.chunk_frames)
        .map_err(|e| anyhow::anyhow!(e.msg))?;
    let seed = json_opt_u64(obj, "seed", defaults.seed)
        .map_err(|e| anyhow::anyhow!(e.msg))?;
    let temperature = json_opt_f32(obj, "temperature", defaults.temperature)
        .map_err(|e| anyhow::anyhow!(e.msg))?;
    let top_k = json_opt_usize(obj, "top_k", defaults.top_k)
        .map_err(|e| anyhow::anyhow!(e.msg))?;
    let top_p = json_opt_f32(obj, "top_p", defaults.top_p)
        .map_err(|e| anyhow::anyhow!(e.msg))?;
    let repetition_penalty = json_opt_f32(obj, "repetition_penalty", defaults.repetition_penalty)
        .map_err(|e| anyhow::anyhow!(e.msg))?;
    let ref_wav = if let Some(b64) = json_opt_str(obj, "ref_audio_base64").map_err(|e| anyhow::anyhow!(e.msg))? {
        if b64.trim().is_empty() {
            defaults.ref_wav.map(|b| b.to_vec())
        } else {
            Some(decode_base64(&b64)?)
        }
    } else if let Some(path) = json_opt_str(obj, "ref_audio").map_err(|e| anyhow::anyhow!(e.msg))? {
        Some(std::fs::read(Path::new(&path)).with_context(|| format!("read {path}"))?)
    } else {
        defaults.ref_wav.map(|b| b.to_vec())
    };

    Ok(SpeechRequest {
        input,
        voice,
        language,
        instruct,
        tone,
        steps,
        best_of,
        schedule,
        response_format,
        stream: false,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        max_tokens,
        seed,
        chunk_frames,
        ref_wav,
    })
}

fn handle_jsonl_line(
    engine: &mut TtsEngine,
    line: &str,
    defaults: &JsonlDefaults<'_>,
) -> Result<Value> {
    let req = parse_jsonl_request(line, defaults)?;
    let response_format = req.response_format.clone();
    validate_speech_request(&req, engine.info()).map_err(|e| anyhow::anyhow!(e.msg))?;
    let sample_rate = engine.info().sample_rate;

    let spk = match &req.ref_wav {
        Some(bytes) => {
            let (pcm24, _) = prepare_reference_wav_24k(bytes)?;
            Some(engine.encode_speaker(&pcm24)?)
        }
        None => None,
    };
    let deadline = if engine.info().family == lunatic_tts::ModelFamily::Caramel2 {
        Some(caramel_deadline(&req, engine.is_cpu()))
    } else {
        wall_deadline(req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS), engine.is_cpu())
    };
    let mut opts = synth_options(&req, engine.info(), deadline, None);
    opts.speaker = spk.as_ref();
    let (pcm, tm) = engine.synthesize(&req.input, &opts)?;
    ensure!(
        tm.stop_reason == StopReason::Eos && !pcm.is_empty() && rms_f32(&pcm) >= 1e-4,
        "synthesis did not complete cleanly (stop_reason={}, frames={})",
        tm.stop_reason.as_str(),
        tm.frames
    );
    let mut out = json!({
        "sample_rate": tm.sample_rate,
        "frames": tm.frames,
        "audio_s": (tm.audio_s() * 1000.0).round() / 1000.0,
        "stop_reason": tm.stop_reason.as_str(),
        "eos_hit": tm.eos_hit,
        "ttfa_ms": (tm.ttfa_ms * 10.0).round() / 10.0,
        "total_ms": (tm.total_ms * 10.0).round() / 10.0,
        "rtf": (tm.rtf() * 1000.0).round() / 1000.0,
    });
    if response_format == "pcm" {
        out["pcm_s16le_base64"] = json!(encode_base64(&encode_pcm16_le(&pcm)));
    } else {
        out["wav_base64"] = json!(encode_base64(&lunatic_tts::encode_wav_pcm16(&pcm, sample_rate)));
    }
    Ok(out)
}

/// Caramel-2 request rules: one of the two voices, a known tone/schedule, steps 2..=64, best_of 1..=4,
/// whole-patch chunk sizes (multiples of 4 frames), no reference audio.
fn validate_caramel_request(req: &SpeechRequest, info: &lunatic_tts::ModelInfo) -> std::result::Result<(), HttpErr> {
    let Some(voice) = req.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()) else {
        return Err(HttpErr::bad_request(format!("Caramel-2 requires 'voice' (available: {})", info.speakers.join(", "))));
    };
    if !info.speakers.iter().any(|s| s == voice) {
        return Err(HttpErr::bad_request(format!("unknown voice '{voice}' (available: {})", info.speakers.join(", "))));
    }
    if let Some(tone) = req.tone.as_deref().filter(|t| !t.trim().is_empty()) {
        if !lunatic_tts::caramel_tones().contains(&tone) {
            return Err(HttpErr::bad_request(format!("unknown tone '{tone}' (available: {})", lunatic_tts::caramel_tones().join(", "))));
        }
    }
    if let Some(s) = req.schedule.as_deref() {
        if !lunatic_tts::CARAMEL_SCHEDULES.contains(&s) {
            return Err(HttpErr::bad_request(format!("unknown schedule '{s}' (available: {})", lunatic_tts::CARAMEL_SCHEDULES.join(", "))));
        }
    }
    if let Some(n) = req.steps {
        if !(2..=64).contains(&n) {
            return Err(HttpErr::bad_request("'steps' must be in 2..=64"));
        }
    }
    if let Some(n) = req.best_of {
        if !(1..=4).contains(&n) {
            return Err(HttpErr::bad_request("'best_of' must be in 1..=4"));
        }
    }
    if req.chunk_frames == 0 || req.chunk_frames % 4 != 0 || req.chunk_frames > 64 {
        return Err(HttpErr::bad_request("'chunk_frames' must be a multiple of 4 in 4..=64"));
    }
    if let Some(m) = req.max_tokens {
        if m == 0 || m > 4096 {
            return Err(HttpErr::bad_request("'max_tokens' must be in 1..=4096 patches"));
        }
    }
    if req.ref_wav.is_some() {
        return Err(HttpErr::bad_request("Caramel-2 has two fixed voices; omit ref_audio"));
    }
    Ok(())
}

/// `SynthesizeOptions` for a request: Qwen3-TTS fields pass through; Caramel-2 fields map to
/// tone/steps/best_of/schedule, with streamed PCM defaulting to 7 steps and a single unmastered take.
fn synth_options<'a>(req: &'a SpeechRequest, info: &lunatic_tts::ModelInfo, deadline: Option<Duration>, cancel: Option<Arc<AtomicBool>>) -> SynthesizeOptions<'a> {
    let caramel = info.family == lunatic_tts::ModelFamily::Caramel2;
    SynthesizeOptions {
        language: &req.language,
        voice: req.voice.as_deref(),
        speaker: None,
        instruct: req.instruct.as_deref(),
        tone: if caramel { req.tone.as_deref().or(req.instruct.as_deref()) } else { None },
        steps: if caramel { Some(req.steps.unwrap_or(if req.stream { 7 } else { 16 })) } else { None },
        best_of: if caramel { Some(if req.stream { 1 } else { req.best_of.unwrap_or(4) }) } else { None },
        schedule: if caramel { req.schedule.as_deref().or(Some("cosine125_180")) } else { None },
        unmastered_stream: caramel && req.stream,
        max_tokens: if caramel { req.max_tokens.unwrap_or(0) } else { req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS) },
        temperature: req.temperature,
        top_k: req.top_k,
        top_p: req.top_p,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed,
        streaming_chunk_frames: req.chunk_frames,
        deadline,
        cancel,
    }
}

fn validate_speech_request(req: &SpeechRequest, info: &lunatic_tts::ModelInfo) -> std::result::Result<(), HttpErr> {
    if req.input.trim().is_empty() {
        return Err(HttpErr::bad_request("'input' must not be empty"));
    }
    if req.response_format != "wav" && req.response_format != "pcm" {
        return Err(HttpErr::bad_request(format!(
            "unsupported response_format '{}' (expected 'wav' or 'pcm')",
            req.response_format
        )));
    }
    if req.stream && req.response_format == "wav" {
        return Err(HttpErr::bad_request(
            "streaming WAV is not supported; use response_format='pcm' for stream=true",
        ));
    }
    if info.family == lunatic_tts::ModelFamily::Caramel2 {
        return validate_caramel_request(req, info);
    }
    for (field, present) in [
        ("tone", req.tone.is_some()), ("steps", req.steps.is_some()), ("best_of", req.best_of.is_some()), ("schedule", req.schedule.is_some()),
    ] {
        if present {
            return Err(HttpErr::bad_request(format!("field '{field}' is only supported by Caramel-2 models")));
        }
    }
    if req.voice.is_some() && req.ref_wav.is_some() {
        return Err(HttpErr::bad_request(
            "pass either 'voice' (CustomVoice preset) or 'ref_audio' (Base voice cloning), not both",
        ));
    }
    if !req.temperature.is_finite() || req.temperature < 0.0 {
        return Err(HttpErr::bad_request("'temperature' must be finite and >= 0.0"));
    }
    if !req.top_p.is_finite() || req.top_p <= 0.0 || req.top_p > 1.0 {
        return Err(HttpErr::bad_request("'top_p' must be in (0.0, 1.0]"));
    }
    if !req.repetition_penalty.is_finite() || req.repetition_penalty <= 0.0 {
        return Err(HttpErr::bad_request("'repetition_penalty' must be finite and > 0.0"));
    }
    let max_tokens = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens == 0 || max_tokens > 1024 {
        return Err(HttpErr::bad_request("'max_tokens' must be in 1..=1024"));
    }
    if req.chunk_frames == 0 || req.chunk_frames > 16 {
        return Err(HttpErr::bad_request("'chunk_frames' must be in 1..=16"));
    }
    let lang_l = req.language.to_ascii_lowercase();
    if lang_l != "auto" && !info.languages.iter().any(|l| l.to_ascii_lowercase() == lang_l) {
        return Err(HttpErr::bad_request(format!(
            "unsupported language '{}' (available: {})",
            req.language,
            info.languages.join(", ")
        )));
    }
    match info.variant {
        lunatic_tts::TtsModelType::Caramel2 => unreachable!("Caramel-2 requests are validated by validate_caramel_request"),
        lunatic_tts::TtsModelType::Base => {
            if req.voice.is_some() {
                return Err(HttpErr::bad_request(
                    "Base models have no preset voices; omit 'voice' and pass 'ref_audio' / 'ref_audio_base64'",
                ));
            }
            if req.instruct.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                return Err(HttpErr::bad_request("Base models do not support 'instruct'"));
            }
        }
        lunatic_tts::TtsModelType::CustomVoice => {
            if req.ref_wav.is_some() {
                return Err(HttpErr::bad_request(
                    "CustomVoice models do not support reference voice cloning; use a Base checkpoint",
                ));
            }
            let Some(v) = req.voice.as_deref() else {
                return Err(HttpErr::bad_request(format!(
                    "CustomVoice model requires 'voice' (available: {})",
                    info.speakers.join(", ")
                )));
            };
            if !info.speakers.iter().any(|s| s.eq_ignore_ascii_case(v)) {
                return Err(HttpErr::bad_request(format!(
                    "unknown speaker '{v}' (available: {})",
                    info.speakers.join(", ")
                )));
            }
            if req.instruct.as_deref().is_some_and(|s| !s.trim().is_empty()) && !info.supports_instruct {
                return Err(HttpErr::bad_request(format!(
                    "{} CustomVoice does not support 'instruct'",
                    info.model_size
                )));
            }
        }
    }
    Ok(())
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

pub fn format_tts_model_entry(model_name: &str, info: &lunatic_tts::ModelInfo) -> Value {
    let is_caramel = info.family == lunatic_tts::ModelFamily::Caramel2;
    let mut entry = json!({
        "id": model_name,
        "object": "model",
        "type": "model",
        "display_name": model_name,
        "owned_by": "lunatic-local",
        "lifecycle": "active",
        "surfaces": ["audio/speech"],
        "endpoints": ["/v1/audio/speech"],
        "status": { "value": "loaded" },
        "sample_rate": info.sample_rate,
        "variant": info.variant.as_str(),
        "speakers": info.speakers,
        "languages": info.languages,
        "voice_cloning": info.supports_voice_cloning,
        "architecture": {
            "modality": "text->audio",
            "input_modalities": ["text"],
            "output_modalities": ["audio"]
        },
        "capabilities": {
            "audio_speech": { "supported": true },
            "voice_cloning": { "supported": info.supports_voice_cloning },
            "instruct": { "supported": info.supports_instruct },
            "chat": { "supported": false },
            "decisions": { "supported": false }
        }
    });
    if is_caramel {
        entry["tones"] = json!(lunatic_tts::caramel_tones());
        entry["supports_best_of"] = json!(true);
        entry["capabilities"]["best_of"] = json!({ "supported": true });
    }
    entry
}

fn handle_conn(
    mut stream: TcpStream,
    model_name: &str,
    info: &lunatic_tts::ModelInfo,
    engine: &Arc<Mutex<TtsEngine>>,
    status: &crate::ServiceStatus,
) -> Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line)? == 0 {
        return Ok(());
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/");

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut content_length = 0usize;
    for _ in 0..MAX_HTTP_HEADERS {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vv = v.trim().to_string();
            if kl == "content-length" {
                content_length = vv.parse().unwrap_or(usize::MAX);
            }
            headers.insert(kl, vv);
        }
    }

    if method == "GET" && path == "/health" {
        let body = json!({
            "status": "ok",
            "model": model_name,
            "variant": info.variant.as_str(),
            "model_size": info.model_size,
            "sample_rate": info.sample_rate,
            "supports_voice_cloning": info.supports_voice_cloning,
            "supports_instruct": info.supports_instruct,
            "speakers": info.speakers,
            "languages": info.languages,
        })
        .to_string();
        return send_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
    }

    if method == "GET" && matches!(path, "/status" | "/v1/status") {
        let body = status.json(model_name, "tts").to_string();
        return send_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
    }

    if method == "GET" && matches!(path, "/v1/models" | "/models") {
        let entry = format_tts_model_entry(model_name, info);
        let body = json!({
            "object": "list",
            "data": [entry],
            "first_id": model_name,
            "last_id": model_name,
            "has_more": false,
        })
        .to_string();
        return send_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
    }

    if method == "GET" && (path.starts_with("/v1/models/") || path.starts_with("/models/")) {
        let raw_id = path
            .strip_prefix("/v1/models/")
            .or_else(|| path.strip_prefix("/models/"))
            .unwrap_or("")
            .trim_end_matches('/');
        let decoded = url_decode(raw_id);
        if !decoded.is_empty() && (decoded == model_name || decoded == "default") {
            let body = format_tts_model_entry(model_name, info).to_string();
            return send_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
        let body = json!({ "error": { "message": format!("model '{decoded}' not found (loaded model: '{model_name}')") } }).to_string();
        return send_response(&mut stream, 404, "Not Found", "application/json", body.as_bytes());
    }

    if method != "POST" || path != "/v1/audio/speech" {
        let body = json!({ "error": { "message": "not found" } }).to_string();
        return send_response(&mut stream, 404, "Not Found", "application/json", body.as_bytes());
    }

    if content_length > MAX_TTS_BODY_BYTES {
        let body = json!({ "error": { "message": format!("request body exceeds {MAX_TTS_BODY_BYTES} bytes") } }).to_string();
        return send_response(&mut stream, 413, "Payload Too Large", "application/json", body.as_bytes());
    }

    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body)?;
    let content_type = headers.get("content-type").map(String::as_str).unwrap_or("");
    let req = match parse_speech_request(content_type, &body) {
        Ok(r) => r,
        Err(e) => return send_err(&mut stream, e),
    };

    if let Err(e) = validate_speech_request(&req, info) {
        return send_err(&mut stream, e);
    }

    // Validate prompt length + max_tokens against the context limit before encoding speaker audio
    // or emitting streaming HTTP 200 headers.
    let mut guard = match engine.lock() {
        Ok(g) => g,
        Err(_) => {
            let msg = json!({ "error": { "message": "TTS engine lock poisoned" } }).to_string();
            return send_response(&mut stream, 500, "Internal Server Error", "application/json", msg.as_bytes());
        }
    };
    let deadline = if info.family == lunatic_tts::ModelFamily::Caramel2 {
        Some(caramel_deadline(&req, guard.is_cpu()))
    } else {
        wall_deadline(req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS), guard.is_cpu())
    };
    let precheck_opts = synth_options(&req, info, deadline, None);
    if let Err(e) = guard.validate_request_budget(&req.input, &precheck_opts) {
        drop(guard);
        return send_err(&mut stream, HttpErr::bad_request(e.to_string()));
    }

    let spk = match &req.ref_wav {
        Some(bytes) => match prepare_reference_wav_24k(bytes).and_then(|(pcm, _)| guard.encode_speaker(&pcm)) {
            Ok(emb) => Some(emb),
            Err(e) => {
                drop(guard);
                return send_err(&mut stream, HttpErr::bad_request(format!("invalid ref_audio: {e}")));
            }
        },
        None => None,
    };

    // Re-check budget with exact speaker presence (Base with speaker adds 1 codec prefix position).
    let budget_opts = SynthesizeOptions {
        speaker: spk.as_ref(),
        ..precheck_opts
    };
    if let Err(e) = guard.validate_request_budget(&req.input, &budget_opts) {
        drop(guard);
        return send_err(&mut stream, HttpErr::bad_request(e.to_string()));
    }

    let mut req_guard = status.begin();
    if req.stream && req.response_format == "pcm" {
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nX-Sample-Rate: {}\r\n\
             Transfer-Encoding: chunked\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            info.sample_rate
        );
        stream.write_all(header.as_bytes())?;
        stream.flush()?;

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_cb = Arc::clone(&cancel);
        let mut emitted_samples = 0usize;
        let mut sum_sq = 0.0f64;
        let synth_res = guard.synthesize_stream(
            &req.input,
            &SynthesizeOptions {
                cancel: Some(cancel),
                ..budget_opts
            },
            |chunk| {
                emitted_samples += chunk.len();
                for &s in chunk {
                    sum_sq += (s as f64) * (s as f64);
                }
                let pcm_bytes = encode_pcm16_le(chunk);
                if write_chunk(&mut stream, &pcm_bytes).is_err() {
                    cancel_cb.store(true, Ordering::Relaxed);
                    return Ok(false);
                }
                Ok(true)
            },
        );
        drop(guard);
        if let Ok(tm) = synth_res {
            let rms = if emitted_samples > 0 {
                (sum_sq / emitted_samples as f64).sqrt()
            } else {
                0.0
            };
            // Emit zero-length chunked terminator ONLY on verified clean EOS with non-silent audio.
            if tm.stop_reason == StopReason::Eos && emitted_samples > 0 && rms >= 1e-4 {
                req_guard.finish_ok();
                let _ = stream.write_all(b"0\r\n\r\n");
                let _ = stream.flush();
            }
        }
        return Ok(());
    }

    let synth_res = guard.synthesize(&req.input, &budget_opts);
    // Release the engine mutex BEFORE encoding and writing the buffered HTTP response.
    drop(guard);
    let (pcm, tm) = match synth_res {
        Ok(res) => res,
        Err(e) => {
            let msg = json!({ "error": { "message": format!("synthesis error: {e}") } }).to_string();
            return send_response(&mut stream, 500, "Internal Server Error", "application/json", msg.as_bytes());
        }
    };
    if tm.stop_reason != StopReason::Eos || pcm.is_empty() || rms_f32(&pcm) < 1e-4 {
        let msg = json!({
            "error": {
                "message": format!("synthesis failed or hit cap (stop_reason={}, frames={})", tm.stop_reason.as_str(), tm.frames)
            }
        })
        .to_string();
        return send_response(&mut stream, 500, "Internal Server Error", "application/json", msg.as_bytes());
    }
    req_guard.finish_ok();
    if req.response_format == "pcm" {
        send_response(&mut stream, 200, "OK", "audio/pcm", &encode_pcm16_le(&pcm))
    } else {
        send_response(&mut stream, 200, "OK", "audio/wav", &lunatic_tts::encode_wav_pcm16(&pcm, info.sample_rate))
    }
}

fn json_opt_str(obj: &serde_json::Map<String, Value>, key: &str) -> std::result::Result<Option<String>, HttpErr> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(HttpErr::bad_request(format!("field '{key}' must be a string"))),
    }
}

fn json_opt_bool(obj: &serde_json::Map<String, Value>, key: &str, default: bool) -> std::result::Result<bool, HttpErr> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(HttpErr::bad_request(format!("field '{key}' must be a boolean"))),
    }
}

fn json_opt_f32(obj: &serde_json::Map<String, Value>, key: &str, default: f32) -> std::result::Result<f32, HttpErr> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| HttpErr::bad_request(format!("field '{key}' must be a finite number"))),
        Some(_) => Err(HttpErr::bad_request(format!("field '{key}' must be a number"))),
    }
}

fn json_opt_u64(obj: &serde_json::Map<String, Value>, key: &str, default: u64) -> std::result::Result<u64, HttpErr> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| HttpErr::bad_request(format!("field '{key}' must be a non-negative integer"))),
        Some(_) => Err(HttpErr::bad_request(format!("field '{key}' must be a non-negative integer"))),
    }
}

fn json_opt_usize(obj: &serde_json::Map<String, Value>, key: &str, default: usize) -> std::result::Result<usize, HttpErr> {
    let v = json_opt_u64(obj, key, default as u64)?;
    usize::try_from(v).map_err(|_| HttpErr::bad_request(format!("field '{key}' out of range")))
}

fn json_opt_usize_present(obj: &serde_json::Map<String, Value>, key: &str) -> std::result::Result<Option<usize>, HttpErr> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .ok_or_else(|| HttpErr::bad_request(format!("field '{key}' must be a non-negative integer")))?;
            usize::try_from(v)
                .map(Some)
                .map_err(|_| HttpErr::bad_request(format!("field '{key}' out of range")))
        }
        Some(_) => Err(HttpErr::bad_request(format!("field '{key}' must be a non-negative integer"))),
    }
}

fn mp_opt_usize_present(fields: &HashMap<String, String>, key: &str) -> std::result::Result<Option<usize>, HttpErr> {
    match fields.get(key) {
        None => Ok(None),
        Some(s) if s.trim().is_empty() => Ok(None),
        Some(s) => s
            .trim()
            .parse::<usize>()
            .map(Some)
            .map_err(|_| HttpErr::bad_request(format!("invalid value '{s}' for field '{key}'"))),
    }
}

fn mp_opt_bool(fields: &HashMap<String, String>, key: &str, default: bool) -> std::result::Result<bool, HttpErr> {
    match fields.get(key) {
        None => Ok(default),
        Some(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err(HttpErr::bad_request(format!("field '{key}' must be a boolean (true/false/1/0)"))),
        },
    }
}

fn mp_opt_parse<T: std::str::FromStr>(fields: &HashMap<String, String>, key: &str, default: T) -> std::result::Result<T, HttpErr> {
    match fields.get(key) {
        None => Ok(default),
        Some(s) => s
            .trim()
            .parse::<T>()
            .map_err(|_| HttpErr::bad_request(format!("invalid value '{s}' for field '{key}'"))),
    }
}

fn parse_speech_request(content_type: &str, body: &[u8]) -> std::result::Result<SpeechRequest, HttpErr> {
    if content_type.to_ascii_lowercase().starts_with("multipart/form-data") {
        let boundary = content_type
            .split(';')
            .find_map(|p| p.trim().strip_prefix("boundary="))
            .map(|b| b.trim_matches('"'))
            .ok_or_else(|| HttpErr::bad_request("multipart/form-data missing boundary"))?;
        return parse_multipart(body, boundary);
    }
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| HttpErr::bad_request(format!("invalid JSON body: {e}")))?;
    let obj = v
        .as_object()
        .ok_or_else(|| HttpErr::bad_request("JSON body must be an object"))?;
    let input = json_opt_str(obj, "input")?.unwrap_or_default();
    let ref_wav = match json_opt_str(obj, "ref_audio_base64")? {
        Some(b64) if !b64.trim().is_empty() => Some(
            decode_base64(&b64).map_err(|e| HttpErr::bad_request(format!("invalid ref_audio_base64: {e}")))?,
        ),
        _ => None,
    };
    Ok(SpeechRequest {
        input,
        voice: json_opt_str(obj, "voice")?.filter(|s| !s.is_empty()),
        language: json_opt_str(obj, "language")?.unwrap_or_else(|| "auto".to_string()),
        instruct: json_opt_str(obj, "instruct")?,
        tone: json_opt_str(obj, "tone")?.filter(|s| !s.is_empty()),
        steps: json_opt_usize_present(obj, "steps")?,
        best_of: json_opt_usize_present(obj, "best_of")?,
        schedule: json_opt_str(obj, "schedule")?.filter(|s| !s.is_empty()),
        response_format: json_opt_str(obj, "response_format")?.unwrap_or_else(|| "wav".to_string()).to_ascii_lowercase(),
        stream: json_opt_bool(obj, "stream", false)?,
        temperature: json_opt_f32(obj, "temperature", 0.6)?,
        top_k: json_opt_usize(obj, "top_k", 25)?,
        top_p: json_opt_f32(obj, "top_p", 0.9)?,
        repetition_penalty: json_opt_f32(obj, "repetition_penalty", 1.5)?,
        max_tokens: json_opt_usize_present(obj, "max_tokens")?,
        seed: json_opt_u64(obj, "seed", 42)?,
        chunk_frames: json_opt_usize(obj, "chunk_frames", DEFAULT_CHUNK_FRAMES)?,
        ref_wav,
    })
}

fn parse_multipart(body: &[u8], boundary: &str) -> std::result::Result<SpeechRequest, HttpErr> {
    let delim = format!("--{boundary}").into_bytes();
    let mut fields: HashMap<String, String> = HashMap::new();
    let mut ref_wav: Option<Vec<u8>> = None;

    let mut pos = 0usize;
    while let Some(rel) = find_bytes(&body[pos..], &delim) {
        let start = pos + rel + delim.len();
        if body[start..].starts_with(b"--") {
            break;
        }
        let part_start = if body[start..].starts_with(b"\r\n") { start + 2 } else { start };
        let next_rel = find_bytes(&body[part_start..], &delim)
            .ok_or_else(|| HttpErr::bad_request("unterminated multipart part"))?;
        let mut part = &body[part_start..part_start + next_rel];
        if let Some(stripped) = part.strip_suffix(b"\r\n") {
            part = stripped;
        }
        let hdr_end = find_bytes(part, b"\r\n\r\n")
            .ok_or_else(|| HttpErr::bad_request("multipart part missing header separator"))?;
        let hdrs = String::from_utf8_lossy(&part[..hdr_end]);
        let content = &part[hdr_end + 4..];
        let name = hdrs
            .split(';')
            .find_map(|s| s.trim().strip_prefix("name=\""))
            .and_then(|s| s.split('"').next())
            .unwrap_or("");
        if name == "ref_audio" || name == "file" {
            ref_wav = Some(content.to_vec());
        } else if !name.is_empty() {
            fields.insert(name.to_string(), String::from_utf8_lossy(content).to_string());
        }
        pos = part_start + next_rel;
    }

    let stream = mp_opt_bool(&fields, "stream", false)?;
    let temperature = mp_opt_parse(&fields, "temperature", 0.6f32)?;
    let top_k = mp_opt_parse(&fields, "top_k", 25usize)?;
    let top_p = mp_opt_parse(&fields, "top_p", 0.9f32)?;
    let repetition_penalty = mp_opt_parse(&fields, "repetition_penalty", 1.5f32)?;
    let max_tokens = mp_opt_usize_present(&fields, "max_tokens")?;
    let seed = mp_opt_parse(&fields, "seed", 42u64)?;
    let chunk_frames = mp_opt_parse(&fields, "chunk_frames", DEFAULT_CHUNK_FRAMES)?;
    let steps = mp_opt_usize_present(&fields, "steps")?;
    let best_of = mp_opt_usize_present(&fields, "best_of")?;

    Ok(SpeechRequest {
        input: fields.remove("input").unwrap_or_default(),
        voice: fields.remove("voice").filter(|s| !s.is_empty()),
        language: fields.remove("language").unwrap_or_else(|| "auto".to_string()),
        instruct: fields.remove("instruct"),
        tone: fields.remove("tone").filter(|s| !s.is_empty()),
        steps,
        best_of,
        schedule: fields.remove("schedule").filter(|s| !s.is_empty()),
        response_format: fields.remove("response_format").unwrap_or_else(|| "wav".to_string()).to_ascii_lowercase(),
        stream,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        max_tokens,
        seed,
        chunk_frames,
        ref_wav,
    })
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn write_chunk(stream: &mut TcpStream, data: &[u8]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    write!(stream, "{:x}\r\n", data.len())?;
    stream.write_all(data)?;
    stream.write_all(b"\r\n")?;
    stream.flush()
}

fn send_err(stream: &mut TcpStream, err: HttpErr) -> Result<()> {
    let body = json!({ "error": { "message": err.msg } }).to_string();
    send_response(stream, err.code, err.reason, "application/json", body.as_bytes())
}

fn send_response(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {content_type}\r\n\
         Content-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\r' | b'\n' | b'\t' => continue,
            _ => bail!("invalid base64 byte {b}"),
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

fn encode_base64(input: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TBL[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TBL[(n & 63) as usize] as char } else { '=' });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use lunatic_tts::{ModelFamily, ModelInfo, TtsModelType};

    fn base_info() -> ModelInfo {
        ModelInfo {
            name: "qwen3-tts-base".into(),
            family: ModelFamily::Qwen3Tts12Hz,
            arch: "qwen3_tts",
            variant: TtsModelType::Base,
            model_size: "1b7".into(),
            sample_rate: 24_000,
            languages: vec!["auto".into(), "english".into(), "spanish".into()],
            speakers: vec![],
            supports_voice_cloning: true,
            supports_instruct: false,
            supports_streaming: true,
            default_quant: "q8_0",
        }
    }

    fn cv_info() -> ModelInfo {
        ModelInfo {
            variant: TtsModelType::CustomVoice,
            model_size: "0b6".into(),
            speakers: vec!["ryan".into(), "vivian".into()],
            supports_voice_cloning: false,
            ..base_info()
        }
    }

    #[test]
    fn speech_request_validation_enforces_error_table() {
        let ok_base = parse_speech_request("application/json", br#"{"input":"Hi","language":"english"}"#).unwrap();
        assert!(validate_speech_request(&ok_base, &base_info()).is_ok());

        // Empty input
        let e = parse_speech_request("application/json", br#"{"input":"   "}"#).unwrap();
        assert_eq!(validate_speech_request(&e, &base_info()).unwrap_err().code, 400);
        // Streaming WAV rejected
        let sw = parse_speech_request("application/json", br#"{"input":"Hi","stream":true,"response_format":"wav"}"#).unwrap();
        assert_eq!(validate_speech_request(&sw, &base_info()).unwrap_err().code, 400);
        // Streaming PCM allowed
        let sp = parse_speech_request("application/json", br#"{"input":"Hi","stream":true,"response_format":"pcm"}"#).unwrap();
        assert!(validate_speech_request(&sp, &base_info()).is_ok());
        // Preset voice on Base rejected
        let vb = parse_speech_request("application/json", br#"{"input":"Hi","voice":"ryan"}"#).unwrap();
        assert_eq!(validate_speech_request(&vb, &base_info()).unwrap_err().code, 400);
        // ref_audio on CustomVoice rejected
        let rc = parse_speech_request("application/json", br#"{"input":"Hi","voice":"ryan","ref_audio_base64":"AAAA"}"#).unwrap();
        assert_eq!(validate_speech_request(&rc, &cv_info()).unwrap_err().code, 400);
        // Unknown speaker rejected
        let us = parse_speech_request("application/json", br#"{"input":"Hi","voice":"nobody"}"#).unwrap();
        assert_eq!(validate_speech_request(&us, &cv_info()).unwrap_err().code, 400);
        // Instruct on 0.6B CustomVoice rejected
        let ic = parse_speech_request("application/json", br#"{"input":"Hi","voice":"ryan","instruct":"happy"}"#).unwrap();
        assert_eq!(validate_speech_request(&ic, &cv_info()).unwrap_err().code, 400);
        // Valid CustomVoice
        let ok_cv = parse_speech_request("application/json", br#"{"input":"Hi","voice":"ryan"}"#).unwrap();
        assert!(validate_speech_request(&ok_cv, &cv_info()).is_ok());
    }

    #[test]
    fn multipart_and_base64_roundtrip() {
        let raw = b"RIFFfakewavbytes";
        let b64 = encode_base64(raw);
        assert_eq!(decode_base64(&b64).unwrap(), raw);
        let body = b"--b\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\nHello\r\n--b\r\nContent-Disposition: form-data; name=\"ref_audio\"; filename=\"a.wav\"\r\n\r\nRIFFDATA\r\n--b--\r\n";
        let req = parse_multipart(body, "b").unwrap();
        assert_eq!(req.input, "Hello");
        assert_eq!(req.ref_wav.as_deref(), Some(&b"RIFFDATA"[..]));
    }

    #[test]
    fn malformed_json_and_multipart_options_return_400() {
        for bad in [
            br#"{"input":"Hi","max_tokens":-1}"#.as_slice(),
            br#"{"input":"Hi","stream":"true"}"#.as_slice(),
            br#"{"input":"Hi","temperature":"bad"}"#.as_slice(),
            br#"{"input":123}"#.as_slice(),
            br#"{"input":"Hi","voice":99}"#.as_slice(),
            br#"["not-an-object"]"#.as_slice(),
        ] {
            let err = parse_speech_request("application/json", bad).unwrap_err();
            assert_eq!(err.code, 400, "expected 400 for {}", String::from_utf8_lossy(bad));
        }
        let bad_mp_int = b"--b\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\nHi\r\n--b\r\nContent-Disposition: form-data; name=\"max_tokens\"\r\n\r\nabc\r\n--b--\r\n";
        assert_eq!(parse_multipart(bad_mp_int, "b").unwrap_err().code, 400);
        let bad_mp_bool = b"--b\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\nHi\r\n--b\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\nmaybe\r\n--b--\r\n";
        assert_eq!(parse_multipart(bad_mp_bool, "b").unwrap_err().code, 400);
    }

    #[test]
    fn jsonl_defaults_propagate_and_line_overrides_win() {
        let defaults = JsonlDefaults {
            language: "spanish",
            voice: Some("ryan"),
            instruct: Some("cheerful"),
            tone: None,
            steps: None,
            best_of: None,
            schedule: None,
            ref_wav: None,
            max_tokens: Some(180),
            chunk_frames: 2,
            seed: 99,
            temperature: 0.0,
            top_k: 10,
            top_p: 0.8,
            repetition_penalty: 1.2,
        };
        let r1 = parse_jsonl_request(r#"{"input":"Hola"}"#, &defaults).unwrap();
        assert_eq!(r1.language, "spanish");
        assert_eq!(r1.voice.as_deref(), Some("ryan"));
        assert_eq!(r1.instruct.as_deref(), Some("cheerful"));
        assert_eq!(r1.max_tokens, Some(180));
        assert_eq!(r1.chunk_frames, 2);
        assert_eq!(r1.seed, 99);
        assert_eq!(r1.temperature, 0.0);
        assert_eq!(r1.top_k, 10);
        assert_eq!(r1.top_p, 0.8);
        assert_eq!(r1.repetition_penalty, 1.2);

        let r2 = parse_jsonl_request(
            r#"{"input":"Hi","language":"english","temperature":0.7,"max_tokens":120,"seed":7,"chunk_frames":4}"#,
            &defaults,
        )
        .unwrap();
        assert_eq!(r2.language, "english");
        assert_eq!(r2.temperature, 0.7);
        assert_eq!(r2.max_tokens, Some(120));
        assert_eq!(r2.seed, 7);
        assert_eq!(r2.chunk_frames, 4);
        assert!(parse_jsonl_request(r#"{"input":"Hi","temperature":"hot"}"#, &defaults).is_err());
    }

    fn caramel_info() -> ModelInfo {
        ModelInfo {
            name: "caramel-2".into(),
            family: ModelFamily::Caramel2,
            arch: "caramel2",
            variant: TtsModelType::Caramel2,
            model_size: "1b1".into(),
            sample_rate: 48_000,
            languages: vec!["english".into()],
            speakers: vec!["caramel-2-female".into(), "caramel-2-male".into()],
            supports_voice_cloning: false,
            supports_instruct: true,
            supports_streaming: true,
            default_quant: "bf16".into(),
        }
    }

    #[test]
    fn caramel_request_fields_parse_from_json_and_multipart() {
        let body = br#"{"input":"Hi","voice":"caramel-2-male","tone":"happy","steps":12,"best_of":2,"schedule":"flat125"}"#;
        let req = parse_speech_request("application/json", body).unwrap();
        assert_eq!(req.tone.as_deref(), Some("happy"));
        assert_eq!((req.steps, req.best_of, req.schedule.as_deref()), (Some(12), Some(2), Some("flat125")));
        let mp = format!(
            "--b\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\nHi\r\n--b\r\nContent-Disposition: form-data; name=\"tone\"\r\n\r\nshout\r\n--b\r\nContent-Disposition: form-data; name=\"steps\"\r\n\r\n8\r\n--b--\r\n"
        );
        let req = parse_speech_request("multipart/form-data; boundary=b", mp.as_bytes()).unwrap();
        assert_eq!((req.tone.as_deref(), req.steps), (Some("shout"), Some(8)));
        assert!(req.best_of.is_none() && req.schedule.is_none());
    }

    #[test]
    fn unknown_tone_voice_schedule_are_rejected() {
        let info = caramel_info();
        let base = SpeechRequest {
            input: "Hi".into(), voice: Some("caramel-2-female".into()), language: "auto".into(), instruct: None,
            response_format: "wav".into(), stream: false, temperature: 0.6, top_k: 25, top_p: 0.9, repetition_penalty: 1.5,
            max_tokens: None, seed: 42, chunk_frames: 8, ref_wav: None, tone: None, steps: None, best_of: None, schedule: None,
        };
        for (field, bad, expect) in [
            ("voice", "ryan", "caramel-2-female"),
            ("tone", "cheery", "thinking, happy"),
            ("schedule", "cosine", "cosine125_180"),
        ] {
            let mut r = base.clone();
            match field {
                "voice" => r.voice = Some(bad.into()),
                "tone" => r.tone = Some(bad.into()),
                _ => r.schedule = Some(bad.into()),
            }
            let err = validate_speech_request(&r, &info).unwrap_err();
            assert_eq!(err.code, 400);
            assert!(err.msg.contains(expect), "{field}: {}", err.msg);
        }
        let mut r = base.clone();
        r.steps = Some(0);
        assert_eq!(validate_speech_request(&r, &info).unwrap_err().code, 400);
        let mut r = base.clone();
        r.steps = Some(1);
        assert_eq!(validate_speech_request(&r, &info).unwrap_err().code, 400);
        let mut r = base.clone();
        r.best_of = Some(0);
        assert_eq!(validate_speech_request(&r, &info).unwrap_err().code, 400);
        let mut r = base.clone();
        r.best_of = Some(5);
        assert_eq!(validate_speech_request(&r, &info).unwrap_err().code, 400);
        let mut r = base.clone();
        r.max_tokens = Some(0);
        assert_eq!(validate_speech_request(&r, &info).unwrap_err().code, 400);
        // Zero values in JSON must parse as Some(0) and be rejected (not silently treated as default).
        let r0 = parse_speech_request("application/json", br#"{"input":"Hi","voice":"caramel-2-female","steps":0}"#).unwrap();
        assert_eq!(r0.steps, Some(0));
        assert_eq!(validate_speech_request(&r0, &info).unwrap_err().code, 400);
        assert_eq!(validate_speech_request(&r0, &cv_info()).unwrap_err().code, 400);
        let mut r = base.clone();
        r.voice = None;
        assert_eq!(validate_speech_request(&r, &info).unwrap_err().code, 400);
        assert!(validate_speech_request(&base, &info).is_ok());
    }

    #[test]
    fn caramel_fields_on_qwen_model_are_rejected() {
        let info = cv_info();
        let mut req = SpeechRequest {
            input: "Hi".into(), voice: Some("ryan".into()), language: "auto".into(), instruct: None,
            response_format: "wav".into(), stream: false, temperature: 0.6, top_k: 25, top_p: 0.9, repetition_penalty: 1.5,
            max_tokens: None, seed: 42, chunk_frames: 4, ref_wav: None, tone: None, steps: None, best_of: None, schedule: None,
        };
        assert!(validate_speech_request(&req, &info).is_ok());
        req.tone = Some("happy".into());
        let err = validate_speech_request(&req, &info).unwrap_err();
        assert!(err.msg.contains("tone") && err.msg.contains("Caramel-2"), "{}", err.msg);
    }

    #[test]
    fn stream_forces_best_of_one_and_steps_seven() {
        let info = caramel_info();
        let req = SpeechRequest {
            input: "Hi".into(), voice: Some("caramel-2-female".into()), language: "auto".into(), instruct: None,
            response_format: "pcm".into(), stream: true, temperature: 0.6, top_k: 25, top_p: 0.9, repetition_penalty: 1.5,
            max_tokens: None, seed: 42, chunk_frames: 8, ref_wav: None, tone: None, steps: None, best_of: Some(4), schedule: None,
        };
        let o = synth_options(&req, &info, None, None);
        assert_eq!((o.steps, o.best_of, o.unmastered_stream), (Some(7), Some(1), true));
        let mut buffered = req.clone();
        buffered.stream = false;
        let o = synth_options(&buffered, &info, None, None);
        assert_eq!((o.steps, o.best_of, o.unmastered_stream), (Some(16), Some(4), false));
        // Omitted max_tokens maps to auto-cap (0); explicit 320 and 40 pass through verbatim.
        assert_eq!(synth_options(&buffered, &info, None, None).max_tokens, 0);
        let mut explicit_320 = buffered.clone();
        explicit_320.max_tokens = Some(DEFAULT_MAX_TOKENS);
        assert_eq!(synth_options(&explicit_320, &info, None, None).max_tokens, DEFAULT_MAX_TOKENS);
        let mut explicit = buffered.clone();
        explicit.max_tokens = Some(40);
        assert_eq!(synth_options(&explicit, &info, None, None).max_tokens, 40);
        assert!(caramel_deadline(&explicit, false) >= Duration::from_secs(120));
        assert!(caramel_deadline(&explicit, true) > caramel_deadline(&explicit, false));
        // /v1/models advertises Caramel-2 tones and best_of.
        let entry = format_tts_model_entry("caramel-2", &info);
        assert_eq!(entry["supports_best_of"], true);
        assert_eq!(entry["capabilities"]["best_of"]["supported"], true);
        assert!(entry["tones"].as_array().unwrap().len() == 6);
    }

    #[test]
    fn wav_header_uses_model_sample_rate() {
        let pcm = vec![0.0f32; 4800];
        let wav = lunatic_tts::encode_wav_pcm16(&pcm, 48_000);
        assert_eq!(&wav[24..28], &48_000u32.to_le_bytes());
        let wav24 = lunatic_tts::encode_wav_pcm16(&pcm, 24_000);
        assert_eq!(&wav24[24..28], &24_000u32.to_le_bytes());
    }

    #[test]
    fn wall_deadline_scales_for_long_utterances_and_cpu() {
        if std::env::var_os("LUNATIC_TTS_DEADLINE_S").is_none() {
            assert_eq!(wall_deadline(64, false), Some(Duration::from_secs(30)));
            assert!(wall_deadline(1024, false).unwrap() >= Duration::from_secs(120));
            assert!(wall_deadline(64, true).unwrap() >= Duration::from_secs(120));
            assert!(wall_deadline(1024, true).unwrap() >= Duration::from_secs(1024));
        }
    }

    #[test]
    fn tts_model_entry_reports_surfaces_modalities_and_status() {
        let info = base_info();
        let entry = format_tts_model_entry("Qwen3-TTS-12Hz-1.7B-Base", &info);
        assert_eq!(entry["id"], "Qwen3-TTS-12Hz-1.7B-Base");
        assert_eq!(entry["object"], "model");
        assert_eq!(entry["type"], "model");
        assert_eq!(entry["status"]["value"], "loaded");
        assert_eq!(entry["surfaces"], json!(["audio/speech"]));
        assert_eq!(entry["architecture"]["modality"], "text->audio");
        assert_eq!(entry["voice_cloning"], true);
        assert_eq!(entry["capabilities"]["voice_cloning"]["supported"], true);
    }
}
