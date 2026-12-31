//! Standalone Voice ID HTTP server (`POST /v1/audio/embeddings`,
//! `POST /v1/audio/voiceprints/identify`, `GET /v1/models`, `GET /health`) plus shared
//! Voice ID request parsing and discovery formatting for ASR and `proxy` surfaces.

use crate::asr_http::{
    decode_pcm_f32le, decode_pcm_s16le, extract_boundary_or_sniff, parse_multipart, parse_query,
    read_http_body_limited, BodyReadError,
};
use anyhow::{Context, Result};
use lunatic_asr::voice_id::{
    resolve_operating_point, validate_candidates_json, MatchOverrides, SpeakerEmbeddingEngine,
    SpeakerModelInfo, SpeakerRecognizer, VoiceIdError, VoiceIdErrorCode, MIN_EMBED_SPEECH_MS,
};
use lunatic_asr::SileroVad;
use model::cohere_audio::decode_audio_16k_mono;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;

pub const MAX_VOICE_BODY_BYTES: usize = 32 * 1024 * 1024; // 32 MiB
const MAX_HTTP_HEADERS: usize = 128;

/// `capabilities.voice_id` discovery entry for ASR (`--speaker-model`) and `proxy` models.
///
/// `info: None` reports `{ supported: false, reason }` (e.g. `not_configured`,
/// `unsupported_backend`).
pub fn format_voice_id_capability(info: Option<&SpeakerModelInfo>, reason: Option<&str>) -> Value {
    match info {
        Some(info) => json!({
            "supported": true,
            "model_key": info.model_key,
            "dimension": info.dimension,
            "calibrated": info.operating_point.is_some(),
        }),
        None => json!({
            "supported": false,
            "reason": reason.unwrap_or("not_configured"),
        }),
    }
}

/// `GET /v1/models` entry for a standalone `serve <spk_dir>` Voice ID server.
pub fn format_speaker_model_entry(model_name: &str, info: &SpeakerModelInfo) -> Value {
    json!({
        "id": model_name,
        "object": "model",
        "type": "model",
        "display_name": model_name,
        "owned_by": "lunatic-local",
        "lifecycle": "active",
        "surfaces": ["audio/embeddings"],
        "endpoints": ["/v1/audio/embeddings", "/v1/audio/voiceprints/identify"],
        "status": { "value": "loaded" },
        "architecture": {
            "modality": "audio->embedding",
            "input_modalities": ["audio"],
            "output_modalities": ["embedding"]
        },
        "capabilities": {
            "audio_embeddings": {
                "supported": true,
                "model_key": info.model_key,
                "dimension": info.dimension,
            },
            "voice_id": format_voice_id_capability(Some(info), None),
            "chat": { "supported": false },
            "decisions": { "supported": false }
        }
    })
}

/// Parse optional `accept_threshold`, `ambiguity_margin` and `min_speech_ms` request values.
///
/// Only syntax is checked here; [`resolve_operating_point`] validates ranges and requires both
/// thresholds when the model's `config.json` has no calibrated `operating_point`.
pub fn parse_match_overrides(
    accept: Option<&str>,
    margin: Option<&str>,
    min_speech: Option<&str>,
) -> Result<MatchOverrides, VoiceIdError> {
    fn parse<T: std::str::FromStr>(name: &str, raw: Option<&str>) -> Result<Option<T>, VoiceIdError> {
        raw.map(|s| {
            s.trim().parse::<T>().map_err(|_| {
                VoiceIdError::new(
                    VoiceIdErrorCode::InvalidRequest,
                    format!("invalid value '{s}' for {name}"),
                )
            })
        })
        .transpose()
    }
    Ok(MatchOverrides {
        accept_threshold: parse::<f32>("accept_threshold", accept)?,
        ambiguity_margin: parse::<f32>("ambiguity_margin", margin)?,
        min_speech_ms: parse::<u32>("min_speech_ms", min_speech)?,
    })
}

struct VoiceState {
    model_name: String,
    info: Arc<SpeakerModelInfo>,
    engine: Arc<SpeakerEmbeddingEngine>,
    vad: Arc<Option<SileroVad>>,
    status: crate::ServiceStatus,
}

/// Start a persistent HTTP/1.1 Voice ID server exposing `/v1/audio/embeddings`,
/// `/v1/audio/voiceprints/identify`, `/v1/models` and `/health`.
pub fn serve_voice_http(
    bind_addr: SocketAddr,
    model_name: String,
    engine: SpeakerEmbeddingEngine,
    vad: Option<SileroVad>,
) -> Result<()> {
    let listener = TcpListener::bind(bind_addr).with_context(|| format!("bind {bind_addr}"))?;
    serve_listener(listener, model_name, engine, vad)
}

fn serve_listener(
    listener: TcpListener,
    model_name: String,
    engine: SpeakerEmbeddingEngine,
    vad: Option<SileroVad>,
) -> Result<()> {
    let addr = listener.local_addr()?;
    serve::http::report_proxy_addr(addr)?;
    let state = Arc::new(VoiceState {
        model_name,
        info: Arc::new(engine.info().clone()),
        engine: Arc::new(engine),
        vad: Arc::new(vad),
        status: crate::ServiceStatus::new(),
    });
    println!(
        "serving Voice ID on http://{addr} (model={}, model_key={}, dimension={}, vad={}; \
         POST /v1/audio/embeddings, POST /v1/audio/voiceprints/identify, GET /v1/models, GET /health)",
        state.model_name,
        state.info.model_key,
        state.info.dimension,
        if state.vad.is_some() { "silero" } else { "energy" }
    );
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            let _ = handle_conn(stream, &st);
        });
    }
    Ok(())
}

fn handle_conn(mut stream: TcpStream, state: &VoiceState) -> Result<()> {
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
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    if headers
        .get("expect")
        .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
    {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    match (method, path) {
        ("GET", "/health") => {
            let body = json!({ "status": "ok", "model": state.model_name, "type": "speaker_embedding" }).to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())
        }
        ("GET", "/status") | ("GET", "/v1/status") => {
            let body = state.status.json(&state.model_name, "speaker_embedding").to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let entry = format_speaker_model_entry(&state.model_name, &state.info);
            let body = json!({
                "object": "list",
                "data": [entry],
                "first_id": state.model_name,
                "last_id": state.model_name,
                "has_more": false,
            })
            .to_string();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())
        }
        ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/models/") => {
            let raw_id = p
                .strip_prefix("/v1/models/")
                .or_else(|| p.strip_prefix("/models/"))
                .unwrap_or("")
                .trim_end_matches('/');
            let decoded = url_decode(raw_id);
            if !decoded.is_empty() && (decoded == state.model_name || decoded == "default") {
                let body = format_speaker_model_entry(&state.model_name, &state.info).to_string();
                write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())
            } else {
                let err = VoiceIdError::new(
                    VoiceIdErrorCode::ModelNotFound,
                    format!("model '{decoded}' not found (loaded model: '{}')", state.model_name),
                );
                write_voice_error(&mut stream, &err)
            }
        }
        ("POST", "/v1/audio/embeddings") => {
            let mut req_guard = state.status.begin();
            let body = match read_http_body_limited(&mut reader, &headers, MAX_VOICE_BODY_BYTES) {
                Ok(b) => b,
                Err(e) => return write_body_error(&mut stream, e),
            };
            let ct = headers.get("content-type").map(String::as_str).unwrap_or("");
            let pcm = match decode_request_pcm(ct, &body) {
                Ok(p) => p,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let embedding = match state
                .engine
                .embed_pcm(&pcm, 16_000, state.vad.as_ref().as_ref())
            {
                Ok(e) => e,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            if embedding.speech_ms < MIN_EMBED_SPEECH_MS {
                let err = VoiceIdError::new(
                    VoiceIdErrorCode::InsufficientSpeech,
                    format!(
                        "audio contains {} ms of speech; at least {MIN_EMBED_SPEECH_MS} ms is required to embed",
                        embedding.speech_ms
                    ),
                );
                return write_voice_error(&mut stream, &err);
            }
            let body = json!({
                "object": "audio.embedding",
                "model_key": embedding.model_key,
                "dimension": embedding.dimension,
                "embedding": embedding.vector,
                "duration_ms": embedding.duration_ms,
                "speech_ms": embedding.speech_ms,
            })
            .to_string();
            req_guard.finish_ok();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())
        }
        ("POST", "/v1/audio/voiceprints/identify") => {
            let mut req_guard = state.status.begin();
            let body = match read_http_body_limited(&mut reader, &headers, MAX_VOICE_BODY_BYTES) {
                Ok(b) => b,
                Err(e) => return write_body_error(&mut stream, e),
            };
            let ct = headers.get("content-type").map(String::as_str).unwrap_or("");
            let fields = extract_boundary_or_sniff(ct, &body).map(|b| parse_multipart(&body, &b));
            let mut params = parse_query(query_str);
            if let Some(fields) = &fields {
                for (k, v) in fields {
                    if matches!(k.as_str(), "file" | "audio_file") {
                        continue;
                    }
                    let value = String::from_utf8_lossy(v);
                    let value = value.trim();
                    if !value.is_empty() {
                        params.insert(k.clone(), value.to_string());
                    }
                }
            }
            let overrides = match parse_match_overrides(
                params.get("accept_threshold").map(String::as_str),
                params.get("ambiguity_margin").map(String::as_str),
                params.get("min_speech_ms").map(String::as_str),
            ) {
                Ok(o) => o,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let op = match resolve_operating_point(state.info.operating_point.as_ref(), &overrides) {
                Ok(op) => op,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let Some(raw_candidates) = params.get("candidates") else {
                let err = VoiceIdError::new(
                    VoiceIdErrorCode::InvalidCandidates,
                    "request missing 'candidates' JSON field",
                );
                return write_voice_error(&mut stream, &err);
            };
            let candidates = match validate_candidates_json(
                raw_candidates,
                &state.info.model_key,
                state.info.dimension,
            ) {
                Ok(c) => c,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let audio_payload: Option<&[u8]> = match &fields {
                Some(fields) => fields
                    .get("file")
                    .or_else(|| fields.get("audio_file"))
                    .copied(),
                None if ct.contains("audio/pcm") => Some(&body),
                None => None,
            };
            let Some(audio_payload) = audio_payload else {
                let err = VoiceIdError::new(
                    VoiceIdErrorCode::InvalidAudio,
                    "multipart body missing 'file' field",
                );
                return write_voice_error(&mut stream, &err);
            };
            let pcm = match decode_pcm_payload(ct, audio_payload) {
                Ok(p) => p,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let embedding = match state
                .engine
                .embed_pcm(&pcm, 16_000, state.vad.as_ref().as_ref())
            {
                Ok(e) => e,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let result = match SpeakerRecognizer::match_embedding(&embedding, &candidates, &op) {
                Ok(r) => r,
                Err(e) => return write_voice_error(&mut stream, &e),
            };
            let body = json!({
                "status": result.outcome.as_str(),
                "voiceprint_id": result.voiceprint_id,
                "name": result.name,
                "speech_ms": result.speech_ms,
            })
            .to_string();
            req_guard.finish_ok();
            write_http(&mut stream, 200, "OK", "application/json", body.as_bytes())
        }
        _ => write_structured_error(
            &mut stream,
            404,
            VoiceIdErrorCode::InvalidRequest.as_str(),
            &format!("unsupported route {method} {path}"),
        ),
    }
}

fn decode_pcm_payload(ct: &str, audio: &[u8]) -> Result<Vec<f32>, VoiceIdError> {
    if ct.contains("audio/pcm") {
        return Ok(if ct.contains("f32") {
            decode_pcm_f32le(audio)
        } else {
            decode_pcm_s16le(audio)
        });
    }
    if audio.is_empty() {
        return Err(VoiceIdError::new(
            VoiceIdErrorCode::InvalidAudio,
            "empty audio payload",
        ));
    }
    decode_audio_16k_mono(audio)
        .map(|(pcm, _)| pcm)
        .map_err(|e| VoiceIdError::new(VoiceIdErrorCode::InvalidAudio, format!("{e:#}")))
}

fn decode_request_pcm(ct: &str, body: &[u8]) -> Result<Vec<f32>, VoiceIdError> {
    if let Some(boundary) = extract_boundary_or_sniff(ct, body) {
        let fields = parse_multipart(body, &boundary);
        let Some(audio) = fields.get("file").or_else(|| fields.get("audio_file")) else {
            return Err(VoiceIdError::new(
                VoiceIdErrorCode::InvalidAudio,
                "multipart body missing 'file' field",
            ));
        };
        return decode_pcm_payload("", audio);
    }
    decode_pcm_payload(ct, body)
}

fn write_body_error(stream: &mut TcpStream, err: BodyReadError) -> Result<()> {
    match err {
        BodyReadError::TooLarge(limit) => write_structured_error(
            stream,
            413,
            VoiceIdErrorCode::PayloadTooLarge.as_str(),
            &format!("request body exceeds {limit} bytes"),
        ),
        BodyReadError::Malformed(msg) => {
            let err = VoiceIdError::new(VoiceIdErrorCode::InvalidRequest, msg);
            write_voice_error(stream, &err)
        }
    }
}

pub(crate) fn write_voice_error(stream: &mut TcpStream, err: &VoiceIdError) -> Result<()> {
    write_structured_error(stream, err.code.http_status(), err.code.as_str(), &err.message)
}

pub(crate) fn write_structured_error(
    stream: &mut TcpStream,
    status: u16,
    code: &str,
    message: &str,
) -> Result<()> {
    let body = json!({ "error": { "message": message, "code": code } }).to_string();
    write_http(stream, status, reason_phrase(status), "application/json", body.as_bytes())
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use model::speaker_embedding::OperatingPoint;
    use model::speaker_embedding::write_tiny_ecapa_dir;
    use serde_json::{json, Value};
    use std::f32::consts::PI;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::time::Duration;

    fn tone(samples: usize, freq_hz: f32, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| (2.0 * PI * freq_hz * i as f32 / 16_000.0).sin() * amp)
            .collect()
    }

    fn wav_bytes(pcm: &[f32]) -> Vec<u8> {
        model::qwen3_tts_audio::encode_wav_pcm16(pcm, 16_000)
    }

    fn calibrated_op() -> OperatingPoint {
        OperatingPoint {
            accept_threshold: 0.5,
            ambiguity_margin: 0.1,
            min_speech_ms: 500,
            overlap_threshold: 0.3,
        }
    }

    fn spawn(engine: SpeakerEmbeddingEngine, vad: Option<SileroVad>) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let _ = serve_listener(listener, "speaker-test".to_string(), engine, vad);
        });
        addr
    }

    /// Send one raw HTTP/1.1 request and return `(status_code, parsed_json_body)`.
    fn request(
        addr: SocketAddr,
        method: &str,
        path: &str,
        content_type: Option<&str>,
        body: &[u8],
    ) -> (u16, Value) {
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
        if let Some(ct) = content_type {
            head.push_str(&format!("Content-Type: {ct}\r\n"));
        }
        head.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        client.write_all(head.as_bytes()).unwrap();
        client.write_all(body).unwrap();
        client.flush().unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        let (head, body) = resp.split_once("\r\n\r\n").expect("http response");
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap_or(Value::Null))
    }

    fn multipart(
        boundary: &str,
        parts: &[(&str, Option<&str>, &[u8])],
    ) -> (String, Vec<u8>) {
        let mut body = Vec::new();
        for (name, filename, data) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            match filename {
                Some(f) => body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\n\r\n"
                    )
                    .as_bytes(),
                ),
                None => body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                ),
            }
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        (format!("multipart/form-data; boundary={boundary}"), body)
    }

    #[test]
    fn health_and_models_advertise_audio_embeddings() {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), Some(calibrated_op())).unwrap();
        let engine = SpeakerEmbeddingEngine::load(dir.path()).unwrap();
        let info = engine.info().clone();
        let addr = spawn(engine, None);

        let (status, health) = request(addr, "GET", "/health", None, b"");
        assert_eq!(status, 200, "{health}");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["model"], "speaker-test");
        assert_eq!(health["type"], "speaker_embedding");

        for sp in ["/status", "/v1/status"] {
            let (code, st) = request(addr, "GET", sp, None, b"");
            assert_eq!(code, 200, "{st}");
            assert_eq!(st["status"], "ok");
            assert_eq!(st["model"], "speaker-test");
            assert_eq!(st["type"], "speaker_embedding");
            assert_eq!(st["requests"], json!({"submitted": 0, "completed": 0, "cancelled": 0, "failed": 0}));
        }
        let (code, _) = request(addr, "POST", "/v1/audio/embeddings", Some("audio/wav"), b"not-a-wav");
        assert_eq!(code, 400);
        let (code, st) = request(addr, "GET", "/status", None, b"");
        assert_eq!(code, 200);
        assert_eq!(st["requests"], json!({"submitted": 1, "completed": 0, "cancelled": 0, "failed": 1}));

        for path in ["/v1/models", "/models"] {
            let (status, models) = request(addr, "GET", path, None, b"");
            assert_eq!(status, 200, "{models}");
            let entry = &models["data"][0];
            assert_eq!(entry["id"], "speaker-test");
            assert_eq!(entry["surfaces"], json!(["audio/embeddings"]));
            assert_eq!(
                entry["endpoints"],
                json!(["/v1/audio/embeddings", "/v1/audio/voiceprints/identify"])
            );
            assert_eq!(entry["architecture"]["modality"], "audio->embedding");
            assert_eq!(entry["capabilities"]["audio_embeddings"]["supported"], true);
            assert_eq!(
                entry["capabilities"]["audio_embeddings"]["model_key"],
                info.model_key
            );
            assert_eq!(entry["capabilities"]["audio_embeddings"]["dimension"], 16);
            assert_eq!(entry["capabilities"]["voice_id"]["supported"], true);
            assert_eq!(entry["capabilities"]["voice_id"]["calibrated"], true);
        }

        let (status, entry) = request(addr, "GET", "/v1/models/speaker-test", None, b"");
        assert_eq!(status, 200, "{entry}");
        assert_eq!(entry["id"], "speaker-test");
        let (status, err) = request(addr, "GET", "/v1/models/nope", None, b"");
        assert_eq!(status, 404, "{err}");
        assert_eq!(err["error"]["code"], "model_not_found");

        // Unsupported capability form used by ASR / proxy discovery.
        assert_eq!(
            format_voice_id_capability(None, Some("unsupported_backend")),
            json!({ "supported": false, "reason": "unsupported_backend" })
        );
        assert_eq!(
            format_voice_id_capability(None, None)["reason"],
            "not_configured"
        );
    }

    #[test]
    fn embeddings_endpoint_returns_vector_and_rejects_silence() {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), Some(calibrated_op())).unwrap();
        let engine = SpeakerEmbeddingEngine::load(dir.path()).unwrap();
        let model_key = engine.info().model_key.clone();
        let addr = spawn(engine, None);

        let pcm = tone(16_000, 220.0, 0.3);
        let wav = wav_bytes(&pcm);
        let (ct, body) = multipart("bnd", &[("file", Some("clip.wav"), &wav)]);
        let (status, resp) = request(addr, "POST", "/v1/audio/embeddings", Some(&ct), &body);
        assert_eq!(status, 200, "{resp}");
        assert_eq!(resp["object"], "audio.embedding");
        assert_eq!(resp["model_key"], model_key);
        assert_eq!(resp["dimension"], 16);
        assert!(resp["speech_ms"].as_u64().unwrap() > 0, "{resp}");
        assert!(resp["duration_ms"].as_u64().unwrap() >= 900, "{resp}");
        let vector: Vec<f32> = serde_json::from_value(resp["embedding"].clone()).unwrap();
        assert_eq!(vector.len(), 16);
        let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm = {norm}");

        // Raw s16le PCM body (`audio/pcm`) is accepted too.
        let raw_pcm: Vec<u8> = pcm
            .iter()
            .flat_map(|v| ((*v * 32767.0).round() as i16).to_le_bytes())
            .collect();
        let (status, raw) = request(
            addr,
            "POST",
            "/v1/audio/embeddings",
            Some("audio/pcm"),
            &raw_pcm,
        );
        assert_eq!(status, 200, "{raw}");
        assert_eq!(raw["embedding"].as_array().unwrap().len(), 16);

        // Pure silence is rejected with 422 insufficient_speech.
        let silence = wav_bytes(&vec![0.0f32; 16_000]);
        let (ct, body) = multipart("bnd", &[("file", Some("silence.wav"), &silence)]);
        let (status, err) = request(addr, "POST", "/v1/audio/embeddings", Some(&ct), &body);
        assert_eq!(status, 422, "{err}");
        assert_eq!(err["error"]["code"], "insufficient_speech");
    }

    #[test]
    fn identify_endpoint_matches_and_fails_closed_uncalibrated() {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(dir.path(), Some(calibrated_op())).unwrap();
        let engine = SpeakerEmbeddingEngine::load(dir.path()).unwrap();
        let info = engine.info().clone();
        let pcm = tone(16_000, 220.0, 0.3);
        let enrolled = engine.embed_pcm(&pcm, 16_000, None).unwrap();
        let wav = wav_bytes(&pcm);
        let candidates = json!([{
            "id": "p1",
            "name": "Alex",
            "model_key": info.model_key,
            "embeddings": [enrolled.vector],
        }])
        .to_string();
        let addr = spawn(engine, None);

        let (ct, body) = multipart(
            "bnd",
            &[
                ("candidates", None, candidates.as_bytes()),
                ("file", Some("clip.wav"), &wav),
            ],
        );
        let (status, resp) = request(
            addr,
            "POST",
            "/v1/audio/voiceprints/identify",
            Some(&ct),
            &body,
        );
        assert_eq!(status, 200, "{resp}");
        assert_eq!(resp["status"], "matched");
        assert_eq!(resp["voiceprint_id"], "p1");
        assert_eq!(resp["name"], "Alex");
        assert!(resp["speech_ms"].as_u64().unwrap() >= 500, "{resp}");
        assert!(resp.get("embedding").is_none(), "{resp}");
        assert!(resp.get("candidates").is_none(), "{resp}");
        assert!(resp.get("scores").is_none(), "{resp}");

        // Empty multipart fields must not clobber query parameters.
        let (qct, qbody) = multipart(
            "bnd",
            &[
                ("candidates", None, candidates.as_bytes()),
                ("file", Some("clip.wav"), &wav),
                ("model", None, b""),
                ("accept_threshold", None, b""),
                ("ambiguity_margin", None, b"  "),
                ("min_speech_ms", None, b""),
            ],
        );
        let (status, resp) = request(
            addr,
            "POST",
            "/v1/audio/voiceprints/identify?accept_threshold=0.5&ambiguity_margin=0.1&min_speech_ms=500",
            Some(&qct),
            &qbody,
        );
        assert_eq!(status, 200, "{resp}");
        assert_eq!(resp["status"], "matched");
        assert_eq!(resp["voiceprint_id"], "p1");

        // Candidate model_key mismatch fails closed with 400 model_incompatible.
        let bad = json!([{
            "id": "p1",
            "model_key": "ecapa_tdnn_speaker:v1:16:ffffffffffffffff",
            "embeddings": [vec![1.0f32; 16]],
        }])
        .to_string();
        let (ct, body) = multipart(
            "bnd",
            &[
                ("candidates", None, bad.as_bytes()),
                ("file", Some("clip.wav"), &wav),
            ],
        );
        let (status, err) = request(
            addr,
            "POST",
            "/v1/audio/voiceprints/identify",
            Some(&ct),
            &body,
        );
        assert_eq!(status, 400, "{err}");
        assert_eq!(err["error"]["code"], "model_incompatible");

        // Uncalibrated checkpoint fails closed unless BOTH threshold overrides are supplied.
        let udir = tempfile::tempdir().unwrap();
        write_tiny_ecapa_dir(udir.path(), None).unwrap();
        let uengine = SpeakerEmbeddingEngine::load(udir.path()).unwrap();
        let uinfo = uengine.info().clone();
        let uenrolled = uengine.embed_pcm(&pcm, 16_000, None).unwrap();
        let ucandidates = json!([{
            "id": "p1",
            "name": "Alex",
            "model_key": uinfo.model_key,
            "embeddings": [uenrolled.vector],
        }])
        .to_string();
        let uaddr = spawn(uengine, None);

        let (uct, ubody) = multipart(
            "bnd",
            &[
                ("candidates", None, ucandidates.as_bytes()),
                ("file", Some("clip.wav"), &wav),
            ],
        );
        let (status, err) = request(
            uaddr,
            "POST",
            "/v1/audio/voiceprints/identify",
            Some(&uct),
            &ubody,
        );
        assert_eq!(status, 400, "{err}");
        assert_eq!(err["error"]["code"], "model_uncalibrated");

        let (pct, pbody) = multipart(
            "bnd",
            &[
                ("candidates", None, ucandidates.as_bytes()),
                ("file", Some("clip.wav"), &wav),
                ("accept_threshold", None, b"0.5"),
            ],
        );
        let (status, err) = request(
            uaddr,
            "POST",
            "/v1/audio/voiceprints/identify",
            Some(&pct),
            &pbody,
        );
        assert_eq!(status, 400, "{err}");
        assert_eq!(err["error"]["code"], "model_uncalibrated");

        // Thresholds without min_speech_ms use the 1500 ms default: short speech is a 200 outcome.
        let (bct, bbody) = multipart(
            "bnd",
            &[
                ("candidates", None, ucandidates.as_bytes()),
                ("file", Some("clip.wav"), &wav),
                ("accept_threshold", None, b"0.5"),
                ("ambiguity_margin", None, b"0.1"),
            ],
        );
        let (status, resp) = request(
            uaddr,
            "POST",
            "/v1/audio/voiceprints/identify",
            Some(&bct),
            &bbody,
        );
        assert_eq!(status, 200, "{resp}");
        assert_eq!(resp["status"], "insufficient_audio");
        assert!(resp["voiceprint_id"].is_null(), "{resp}");

        let (oct, obody) = multipart(
            "bnd",
            &[
                ("candidates", None, ucandidates.as_bytes()),
                ("file", Some("clip.wav"), &wav),
                ("accept_threshold", None, b"0.5"),
                ("ambiguity_margin", None, b"0.1"),
                ("min_speech_ms", None, b"500"),
            ],
        );
        let (status, resp) = request(
            uaddr,
            "POST",
            "/v1/audio/voiceprints/identify",
            Some(&oct),
            &obody,
        );
        assert_eq!(status, 200, "{resp}");
        assert_eq!(resp["status"], "matched");
        assert_eq!(resp["voiceprint_id"], "p1");

        // Body over the 32 MiB cap is rejected before reading the payload.
        let mut client = TcpStream::connect(uaddr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let head = format!(
            "POST /v1/audio/embeddings HTTP/1.1\r\nHost: localhost\r\n\
             Content-Type: audio/wav\r\nContent-Length: {}\r\n\r\n",
            MAX_VOICE_BODY_BYTES + 1
        );
        client.write_all(head.as_bytes()).unwrap();
        client.flush().unwrap();
        let mut resp = String::new();
        client.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 413"), "{resp}");
        assert!(resp.contains("\"payload_too_large\""), "{resp}");
    }

    #[test]
    fn parse_match_overrides_parses_and_rejects_garbage() {
        let parsed = parse_match_overrides(Some("0.5"), Some(" 0.1 "), Some("1200")).unwrap();
        assert_eq!(
            parsed,
            MatchOverrides {
                accept_threshold: Some(0.5),
                ambiguity_margin: Some(0.1),
                min_speech_ms: Some(1200),
            }
        );
        assert_eq!(
            parse_match_overrides(None, None, None).unwrap(),
            MatchOverrides::default()
        );
        for (accept, margin, min_speech) in [
            (Some("abc"), None, None),
            (None, Some("x"), None),
            (None, None, Some("-1")),
        ] {
            assert_eq!(
                parse_match_overrides(accept, margin, min_speech)
                    .unwrap_err()
                    .code,
                VoiceIdErrorCode::InvalidRequest
            );
        }
    }
}
