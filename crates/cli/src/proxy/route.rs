//! Request routing and body-size limits for the proxy.

use super::Problem;
use super::registry::{Entry, Kind, Registry};
use crate::asr_http::{self, DiarRequest, MAX_ASR_BODY_BYTES};
use crate::tts_http::MAX_TTS_BODY_BYTES;
use crate::voice_http::{MAX_VOICE_BODY_BYTES, parse_match_overrides};
use hyper::{StatusCode, Uri};
use lunatic_asr::voice_id::{VoiceIdError, VoiceIdErrorCode, resolve_operating_point, validate_candidates_json};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Chat,
    Decision,
    Transcript,
    Translate,
    Speech,
    SpeakerEmbed,
    VoiceprintIdentify,
}

fn endpoint(path: &str) -> Option<Endpoint> {
    match path {
        "/v1/completions" | "/v1/chat/completions" | "/v1/responses" | "/responses"
        | "/v1/messages" | "/v1/messages/count_tokens" => Some(Endpoint::Chat),
        "/v1/decisions" | "/decisions" | "/v1/systemone" | "/systemone" => Some(Endpoint::Decision),
        "/v1/audio/transcriptions" => Some(Endpoint::Transcript),
        "/v1/audio/translations" => Some(Endpoint::Translate),
        "/v1/audio/speech" => Some(Endpoint::Speech),
        "/v1/audio/embeddings" => Some(Endpoint::SpeakerEmbed),
        "/v1/audio/voiceprints/identify" => Some(Endpoint::VoiceprintIdentify),
        _ => None,
    }
}

pub(super) fn limit(path: &str) -> Option<usize> {
    match endpoint(path)? {
        Endpoint::Chat | Endpoint::Decision => Some(serve::decisions::MAX_BODY_BYTES),
        Endpoint::Transcript | Endpoint::Translate => Some(MAX_ASR_BODY_BYTES),
        Endpoint::Speech => Some(MAX_TTS_BODY_BYTES),
        Endpoint::SpeakerEmbed | Endpoint::VoiceprintIdentify => Some(MAX_VOICE_BODY_BYTES),
    }
}

fn compatible(kind: Kind, ep: Endpoint) -> bool {
    match ep {
        Endpoint::Chat => kind == Kind::Text,
        Endpoint::Decision => matches!(kind, Kind::Text | Kind::Decision),
        Endpoint::Transcript => matches!(kind, Kind::Asr { .. }),
        Endpoint::Translate => matches!(kind, Kind::Asr { translate: true }),
        Endpoint::Speech => kind == Kind::Tts,
        Endpoint::SpeakerEmbed | Endpoint::VoiceprintIdentify => kind == Kind::SpeakerEmbedding,
    }
}

fn voice_problem(err: VoiceIdError) -> Problem {
    let status = StatusCode::from_u16(err.code.http_status()).unwrap_or(StatusCode::BAD_REQUEST);
    Problem::coded(status, err.code.as_str(), err.message)
}

fn validate_selector(selector: &str) -> Result<(), Problem> {
    let valid = selector == "default"
        || (!selector.is_empty()
            && selector.split('/').all(|segment| {
                let mut chars = segment.chars();
                matches!(chars.next(), Some(c) if c.is_ascii_alphanumeric())
                    && chars.all(|c| {
                        c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '+' | '-')
                    })
            }));
    if valid {
        Ok(())
    } else {
        Err(Problem::new(
            StatusCode::BAD_REQUEST,
            format!("invalid model selector '{selector}'"),
        ))
    }
}

fn resolve<'a>(r: &'a Registry, selector: Option<&str>, ep: Endpoint) -> Result<&'a Entry, Problem> {
    match selector {
        Some(id) if id != "default" => {
            let entry = r
                .entries
                .get(id)
                .ok_or_else(|| Problem::new(StatusCode::NOT_FOUND, format!("model '{id}' not found")))?;
            if !compatible(entry.kind, ep) {
                return Err(Problem::new(
                    StatusCode::BAD_REQUEST,
                    format!("model '{id}' does not support this endpoint"),
                ));
            }
            Ok(entry)
        }
        _ => {
            if let Some(default_id) = &r.config.default_model {
                if let Some(entry) = r.entries.get(default_id) {
                    if compatible(entry.kind, ep) {
                        return Ok(entry);
                    }
                }
            }
            let mut candidates = r.entries.values().filter(|entry| compatible(entry.kind, ep));
            match (candidates.next(), candidates.next()) {
                (Some(entry), None) => Ok(entry),
                (None, _) => Err(Problem::new(
                    StatusCode::BAD_REQUEST,
                    "no configured model supports this endpoint".to_string(),
                )),
                (Some(_), Some(_)) => Err(Problem::new(
                    StatusCode::BAD_REQUEST,
                    "multiple models support this endpoint; specify a model ID".to_string(),
                )),
            }
        }
    }
}

fn is_multipart(ct: &str) -> bool {
    ct.to_ascii_lowercase().starts_with("multipart/form-data")
}

fn multipart_boundary(ct: &str, body: &[u8]) -> Result<String, Problem> {
    asr_http::extract_boundary_or_sniff(ct, body)
        .filter(|boundary| !boundary.is_empty())
        .ok_or_else(|| {
            Problem::new(
                StatusCode::BAD_REQUEST,
                "multipart/form-data missing boundary".to_string(),
            )
        })
}

fn json_object(body: &[u8]) -> Result<Map<String, Value>, Problem> {
    let value: Value = serde_json::from_slice(body).map_err(|e| {
        Problem::new(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}"))
    })?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(Problem::new(
            StatusCode::BAD_REQUEST,
            "request body must be a JSON object".to_string(),
        )),
    }
}

fn json_selector(map: &Map<String, Value>) -> Result<Option<String>, Problem> {
    match map.get("model") {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(Problem::new(StatusCode::BAD_REQUEST, "model must be a string".to_string())),
    }
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|index| index + from)
}

fn check_multipart_framing(body: &[u8], boundary: &str) -> Result<(), Problem> {
    let delim = format!("--{boundary}");
    let delim = delim.as_bytes();
    let mut pos = find(body, delim, 0)
        .ok_or_else(|| Problem::new(StatusCode::BAD_REQUEST, "multipart body missing boundary".to_string()))?
        + delim.len();
    loop {
        if pos + 2 <= body.len() && &body[pos..pos + 2] == b"--" {
            return Ok(());
        }
        if pos + 2 <= body.len() && &body[pos..pos + 2] == b"\r\n" {
            pos += 2;
        } else if pos < body.len() && body[pos] == b'\n' {
            pos += 1;
        } else {
            return Err(Problem::new(
                StatusCode::BAD_REQUEST,
                "malformed multipart boundary delimiter".to_string(),
            ));
        }
        let header_end = find(body, b"\r\n\r\n", pos).ok_or_else(|| {
            Problem::new(StatusCode::BAD_REQUEST, "malformed multipart part headers".to_string())
        })?;
        let next = find(body, delim, header_end + 4).ok_or_else(|| {
            Problem::new(StatusCode::BAD_REQUEST, "unterminated multipart body".to_string())
        })?;
        pos = next + delim.len();
    }
}

pub(super) fn select<'a>(
    r: &'a Registry,
    uri: &Uri,
    ct: &str,
    body: &[u8],
) -> Result<&'a Entry, Problem> {
    let path = uri.path();
    let ep = endpoint(path)
        .ok_or_else(|| Problem::new(StatusCode::NOT_FOUND, "not found".to_string()))?;
    let limit = limit(path).expect("known endpoint has a body limit");
    if body.len() > limit {
        return Err(Problem::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("request body exceeds {limit} bytes"),
        ));
    }

    let selector = match ep {
        Endpoint::Chat => {
            let map = json_object(body)?;
            json_selector(&map)?
        }
        Endpoint::Decision => {
            if matches!(path, "/v1/systemone" | "/systemone") && is_multipart(ct) {
                let parts = serve::decisions::parse_multipart(ct, body)
                    .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, e))?;
                match parts.first() {
                    Some((name, data)) if name == "request" => {
                        let map = json_object(data)?;
                        json_selector(&map)?
                    }
                    _ => {
                        return Err(Problem::new(
                            StatusCode::BAD_REQUEST,
                            "multipart/form-data first part must be named 'request'".to_string(),
                        ));
                    }
                }
            } else if matches!(path, "/v1/systemone" | "/systemone") {
                let value: Value = serde_json::from_slice(body).map_err(|e| {
                    Problem::new(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}"))
                })?;
                match value {
                    Value::Object(map) => json_selector(&map)?,
                    Value::Array(arr) => {
                        if arr.is_empty() {
                            return Err(Problem::new(
                                StatusCode::BAD_REQUEST,
                                "batch array must contain at least 1 request".to_string(),
                            ));
                        }
                        let mut sel: Option<String> = None;
                        for item in &arr {
                            let map = item.as_object().ok_or_else(|| {
                                Problem::new(
                                    StatusCode::BAD_REQUEST,
                                    "batch array elements must be JSON objects".to_string(),
                                )
                            })?;
                            if let Some(m) = json_selector(map)? {
                                if let Some(ref prev) = sel {
                                    if prev != &m {
                                        return Err(Problem::new(
                                            StatusCode::BAD_REQUEST,
                                            format!("conflicting model selectors in batch array: {prev:?} vs {m:?}"),
                                        ));
                                    }
                                } else {
                                    sel = Some(m);
                                }
                            }
                        }
                        sel
                    }
                    _ => {
                        return Err(Problem::new(
                            StatusCode::BAD_REQUEST,
                            "request body must be a JSON object or non-empty array".to_string(),
                        ));
                    }
                }
            } else {
                let map = json_object(body)?;
                json_selector(&map)?
            }
        }
        Endpoint::Speech => {
            if is_multipart(ct) {
                let parts = serve::decisions::parse_multipart(ct, body)
                    .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, e))?;
                match parts.iter().find(|(name, _)| name == "model") {
                    Some((_, value)) => Some(
                        std::str::from_utf8(value)
                            .map_err(|_| {
                                Problem::new(StatusCode::BAD_REQUEST, "model field is not UTF-8".to_string())
                            })?
                            .to_string(),
                    ),
                    None => None,
                }
            } else {
                let map = json_object(body)?;
                json_selector(&map)?
            }
        }
        Endpoint::Transcript | Endpoint::Translate => {
            let query = asr_http::parse_query(uri.query().unwrap_or(""));
            let mut fields = asr_http::RequestFields::from_query(&query, "verbatim", 448);
            if is_multipart(ct) {
                let boundary = multipart_boundary(ct, body)?;
                check_multipart_framing(body, &boundary)?;
                let parts = asr_http::parse_multipart(body, &boundary);
                fields.apply_multipart(&parts);
            }
            let selector = fields.request_model.clone();
            if let Some(selector) = selector.as_deref() {
                validate_selector(selector)?;
            }
            let entry = resolve(r, selector.as_deref(), ep)?;
            let Kind::Asr { translate } = entry.kind else {
                unreachable!("resolved ASR entry");
            };
            asr_http::request_task(path, fields.task.as_deref(), translate)
                .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, e.to_string()))?;
            let diar = asr_http::diar_request(&fields.response_format, fields.diarize.as_deref());
            if diar != DiarRequest::Off {
                let cap = &entry.cold["capabilities"]["audio_diarization"];
                if cap["supported"] != Value::Bool(true) {
                    let reason = cap["reason"].as_str().unwrap_or("not configured");
                    return Err(Problem::new(
                        StatusCode::BAD_REQUEST,
                        format!("audio diarization is not available for model '{}': {reason}", entry.id),
                    ));
                }
            }
            fields
                .resolve_diar_options(diar)
                .map_err(|e| Problem::new(StatusCode::BAD_REQUEST, e.to_string()))?;
            // Voice ID compatibility is checked before any pool switch or child launch.
            if let Some(info) = entry.asr_info.as_ref() {
                let voice_req = fields.voice_id_request().map_err(voice_problem)?;
                let have_diarizer =
                    entry.cold["capabilities"]["audio_diarization"]["supported"] == Value::Bool(true);
                asr_http::validate_transcription_voice_id(
                    &voice_req,
                    diar,
                    info,
                    have_diarizer,
                    entry.speaker_info.as_ref(),
                )
                .map_err(voice_problem)?;
            }
            return Ok(entry);
        }
        Endpoint::SpeakerEmbed => {
            let mut query = asr_http::parse_query(uri.query().unwrap_or(""));
            let mut selector = query.remove("model");
            if is_multipart(ct) {
                let boundary = multipart_boundary(ct, body)?;
                check_multipart_framing(body, &boundary)?;
                let parts = asr_http::parse_multipart(body, &boundary);
                if let Some((_, value)) = parts.iter().find(|(name, _)| name.as_str() == "model") {
                    let text = std::str::from_utf8(value).map_err(|_| {
                        Problem::new(StatusCode::BAD_REQUEST, "model field is not UTF-8".to_string())
                    })?;
                    if !text.trim().is_empty() {
                        selector = Some(text.trim().to_string());
                    }
                }
            }
            selector
        }
        Endpoint::VoiceprintIdentify => {
            if !is_multipart(ct) {
                return Err(Problem::new(
                    StatusCode::BAD_REQUEST,
                    "multipart/form-data required".to_string(),
                ));
            }
            let mut params = asr_http::parse_query(uri.query().unwrap_or(""));
            let boundary = multipart_boundary(ct, body)?;
            check_multipart_framing(body, &boundary)?;
            for (name, value) in asr_http::parse_multipart(body, &boundary) {
                if matches!(name.as_str(), "file" | "audio_file") {
                    continue;
                }
                let value = String::from_utf8_lossy(value);
                let value = value.trim();
                if !value.is_empty() {
                    params.insert(name, value.to_string());
                }
            }
            let selector = params.get("model").cloned();
            if let Some(selector) = selector.as_deref() {
                validate_selector(selector)?;
            }
            let entry = resolve(r, selector.as_deref(), ep)?;
            let Some(info) = entry.speaker_info.as_ref() else {
                return Err(Problem::new(
                    StatusCode::BAD_REQUEST,
                    format!("model '{}' has no speaker model", entry.id),
                ));
            };
            let overrides = parse_match_overrides(
                params.get("accept_threshold").map(String::as_str),
                params.get("ambiguity_margin").map(String::as_str),
                params.get("min_speech_ms").map(String::as_str),
            )
            .map_err(voice_problem)?;
            resolve_operating_point(info.operating_point.as_ref(), &overrides).map_err(voice_problem)?;
            let candidates = params.get("candidates").ok_or_else(|| {
                voice_problem(VoiceIdError::new(
                    VoiceIdErrorCode::InvalidCandidates,
                    "request missing 'candidates' JSON field",
                ))
            })?;
            validate_candidates_json(candidates, &info.model_key, info.dimension).map_err(voice_problem)?;
            return Ok(entry);
        }
    };

    if let Some(selector) = selector.as_deref() {
        validate_selector(selector)?;
    }
    resolve(r, selector.as_deref(), ep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::config::Config;
    use crate::proxy::fixtures;
    use crate::proxy::registry::{DiarHost, Registry};
    use hyper::{StatusCode, Uri};
    use serde_json::json;

    const JSON: &str = "application/json";

    fn registry(yaml: Option<&str>, metal: bool) -> (tempfile::TempDir, Registry) {
        let (dir, cfg) = fixtures::demo();
        let cfg = match yaml {
            Some(y) => Config::parse(y, dir.path()).unwrap(),
            None => cfg,
        };
        let host = DiarHost { metal, ..DiarHost::default() };
        let reg = Registry::inspect_with_devices(cfg, host).unwrap();
        (dir, reg)
    }

    fn custom_registry() -> (tempfile::TempDir, Registry) {
        registry(
            Some(
                r#"
default_model: cohere
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  whisper: {path: ./models/whisper-large-v3}
  tts: {path: ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice}
  decision: {path: ./models/nemotron-decision.gguf}
  "team/qwen4:fast": {path: ./models/qwen4-hf}
groups:
  audio:
    models: [cohere, whisper]
    diarizer: {path: ./models/Nemotron-3-Diarization}
  speech: {models: [tts]}
  decide: {models: [decision]}
  fast: {models: ["team/qwen4:fast"]}
"#,
            ),
            true,
        )
    }

    fn call<'a>(
        r: &'a Registry,
        target: &str,
        ct: &str,
        body: &[u8],
    ) -> Result<&'a Entry, Problem> {
        select(r, &target.parse::<Uri>().unwrap(), ct, body)
    }

    fn audio_multipart(boundary: &str, model: &str) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(b"RIFF\x00\xff\x01\r\n");
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n--{boundary}--\r\n"
            )
            .as_bytes(),
        );
        body
    }

    #[test]
    fn routing_table() {
        let (_dir, reg) = registry(None, true);
        let chat = json!({"model": "qwen4"}).to_string();
        for path in [
            "/v1/completions",
            "/v1/chat/completions",
            "/v1/responses",
            "/responses",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/decisions",
            "/decisions",
            "/v1/systemone",
            "/systemone",
        ] {
            assert_eq!(call(&reg, path, JSON, chat.as_bytes()).unwrap().id, "qwen4", "{path}");
            assert_eq!(call(&reg, path, JSON, b"{}").unwrap().id, "qwen4", "{path}");
            assert_eq!(
                call(&reg, path, JSON, br#"{"model":"default"}"#).unwrap().id,
                "qwen4",
                "{path}"
            );
        }

        // SystemOne multipart reads its first `request` part only.
        let ct = "multipart/form-data; boundary=B";
        let systemone = concat!(
            "--B\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n",
            r#"{"model":"flint"}"#,
            "\r\n--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen4\r\n--B--\r\n"
        );
        assert_eq!(call(&reg, "/v1/systemone", ct, systemone.as_bytes()).unwrap().id, "flint");

        // TTS accepts a JSON or multipart selector and falls back to the sole TTS model.
        assert_eq!(
            call(&reg, "/v1/audio/speech", JSON, br#"{"input":"hi","model":"tts"}"#).unwrap().id,
            "tts"
        );
        assert_eq!(call(&reg, "/v1/audio/speech", JSON, br#"{"input":"hi"}"#).unwrap().id, "tts");
        let tts_form = concat!(
            "--B\r\nContent-Disposition: form-data; name=\"input\"\r\n\r\nhi\r\n",
            "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ntts\r\n",
            "--B--\r\n"
        );
        assert_eq!(call(&reg, "/v1/audio/speech", ct, tts_form.as_bytes()).unwrap().id, "tts");

        // Raw ASR uses the query selector; omitted selectors must resolve uniquely.
        let raw: &[u8] = b"RIFF";
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=cohere", "audio/wav", raw).unwrap().id,
            "cohere"
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", "audio/wav", raw).unwrap().id,
            "whisper"
        );
        assert_eq!(
            call(&reg, "/v1/audio/translations?model=whisper", "audio/wav", raw).unwrap().id,
            "whisper"
        );
        // Default qwen4 is not ASR, and two ASR models fit transcriptions: ambiguous.
        let ambiguous = call(&reg, "/v1/audio/transcriptions", "audio/wav", raw).unwrap_err();
        assert_eq!(ambiguous.status, StatusCode::BAD_REQUEST);
        assert!(ambiguous.message.contains("model ID"), "{}", ambiguous.message);
        // Only whisper supports translations.
        assert_eq!(call(&reg, "/v1/audio/translations", "audio/wav", raw).unwrap().id, "whisper");

        let (_dir2, custom) = custom_registry();
        // default_model cohere serves transcriptions; chat falls back to the sole text model.
        assert_eq!(call(&custom, "/v1/audio/transcriptions", "audio/wav", raw).unwrap().id, "cohere");
        assert_eq!(
            call(&custom, "/v1/chat/completions", JSON, b"{}").unwrap().id,
            "team/qwen4:fast"
        );
        assert_eq!(
            call(&custom, "/v1/audio/translations", "audio/wav", raw).unwrap().id,
            "whisper"
        );
        // Decisions-only IDs serve decision surfaces and reject chat.
        for path in ["/v1/decisions", "/decisions", "/v1/systemone", "/systemone"] {
            assert_eq!(
                call(&custom, path, JSON, br#"{"model":"decision"}"#).unwrap().id,
                "decision",
                "{path}"
            );
        }
        assert_eq!(
            call(&custom, "/v1/chat/completions", JSON, br#"{"model":"decision"}"#).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&custom, "/v1/audio/translations?model=cohere", "audio/wav", raw).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&custom, "/v1/audio/translations?model=default", "audio/wav", raw).unwrap().id,
            "whisper"
        );
        assert_eq!(
            call(&custom, "/v1/chat/completions", JSON, br#"{"model":"tts"}"#).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&custom, "/v1/audio/speech", JSON, br#"{"model":"team/qwen4:fast"}"#)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn late_audio_selector() {
        let (_dir, reg) = registry(None, true);
        let ct = "multipart/form-data; boundary=B";
        let body = audio_multipart("B", "cohere");

        // A nonempty late form field overrides the query selector after binary audio.
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", ct, &body).unwrap().id,
            "cohere"
        );
        // Boundary sniff fallback is validated and routed the same way.
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", "multipart/form-data", &body)
                .unwrap()
                .id,
            "cohere"
        );
        // An empty form field does not override a query selector.
        let empty = audio_multipart("B", "");
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", ct, &empty).unwrap().id,
            "whisper"
        );
        // Task validation applies to the selected model, after the override.
        let err = call(&reg, "/v1/audio/transcriptions?model=whisper&task=translate", ct, &body)
            .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        // Diarization compatibility applies to the selected model too.
        let compatible = audio_multipart(
            "B",
            "cohere",
        );
        assert_eq!(
            call(
                &reg,
                "/v1/audio/transcriptions?model=whisper&response_format=verbose_json&diarize=yes",
                ct,
                &compatible
            )
            .unwrap()
            .id,
            "cohere"
        );
        let whisper = audio_multipart("B", "whisper");
        let err = call(
            &reg,
            "/v1/audio/transcriptions?model=cohere&response_format=diarized_json",
            ct,
            &whisper,
        )
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn bad_requests() {
        let (_dir, reg) = registry(None, true);
        let raw: &[u8] = b"RIFF";
        let mp = "multipart/form-data; boundary=B";

        for body in [
            "{",
            "[]",
            "null",
            r#"{"model":7}"#,
            r#"{"model":""}"#,
            r#"{"model":"bad id"}"#,
        ] {
            let err = call(&reg, "/v1/chat/completions", JSON, body.as_bytes()).unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST, "{body}");
        }
        assert_eq!(
            call(&reg, "/v1/chat/completions", JSON, br#"{"model":"missing"}"#).unwrap_err().status,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(&reg, "/v1/unknown", JSON, b"{}").unwrap_err().status,
            StatusCode::NOT_FOUND
        );

        // Wrong surfaces.
        assert_eq!(
            call(&reg, "/v1/chat/completions", JSON, br#"{"model":"tts"}"#).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/speech", JSON, br#"{"model":"qwen4"}"#).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=qwen4", "audio/wav", raw).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        // Malformed SystemOne JSON and multipart framing.
        assert_eq!(
            call(&reg, "/v1/systemone", JSON, b"[]").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        // Non-empty JSON array batch on /v1/systemone routes cleanly to the selected model.
        assert_eq!(
            call(
                &reg,
                "/v1/systemone",
                JSON,
                br#"[{"model":"flint","state":"a","questions":{}},{"model":"flint","state":"b","questions":{}}]"#,
            )
            .unwrap()
            .id,
            "flint"
        );
        assert_eq!(
            call(
                &reg,
                "/v1/systemone",
                JSON,
                br#"[{"model":"flint","state":"a","questions":{}},{"model":"qwen4","state":"b","questions":{}}]"#,
            )
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/systemone", "multipart/form-data", b"nope").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        let wrong_first = concat!(
            "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen4\r\n",
            "--B--\r\n"
        );
        assert_eq!(
            call(&reg, "/v1/systemone", mp, wrong_first.as_bytes()).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        let bad_request_json =
            "--B\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{bad\r\n--B--\r\n";
        assert_eq!(
            call(&reg, "/v1/systemone", mp, bad_request_json.as_bytes()).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        // Malformed TTS JSON and multipart framing.
        assert_eq!(
            call(&reg, "/v1/audio/speech", JSON, b"{").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        let bad_tts = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ntts\r\n--B";
        assert_eq!(
            call(&reg, "/v1/audio/speech", mp, bad_tts.as_bytes()).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        // Malformed ASR multipart framing must not fall back to the query selector.
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", "multipart/form-data", raw)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        let unterminated = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ncohere";
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", mp, unterminated.as_bytes())
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        let no_header_end = "--B\r\nno headers\r\n--B--\r\n";
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", mp, no_header_end.as_bytes())
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        // Malformed ASR selectors, incompatible tasks and incompatible diarization.
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=", "audio/wav", raw).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=nope", "audio/wav", raw).unwrap_err().status,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper&task=bogus", "audio/wav", raw)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=cohere&task=translate", "audio/wav", raw)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(
                &reg,
                "/v1/audio/transcriptions?model=whisper&response_format=diarized_json",
                "audio/wav",
                raw
            )
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(
                &reg,
                "/v1/audio/transcriptions?model=whisper&response_format=verbose_json&diarize=yes",
                "audio/wav",
                raw
            )
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        let (_dir2, no_diarizer_reg) = registry(
            Some(
                r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
groups:
  audio: {models: [cohere]}
"#,
            ),
            true,
        );
        assert_eq!(
            call(
                &no_diarizer_reg,
                "/v1/audio/transcriptions?model=cohere&response_format=diarized_json",
                "audio/wav",
                raw
            )
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );

        // Body limits per endpoint type and oversized rejection.
        assert_eq!(limit("/v1/chat/completions"), Some(32 * 1024 * 1024));
        assert_eq!(limit("/v1/decisions"), Some(32 * 1024 * 1024));
        assert_eq!(limit("/v1/audio/transcriptions"), Some(256 * 1024 * 1024));
        assert_eq!(limit("/v1/audio/translations"), Some(256 * 1024 * 1024));
        assert_eq!(limit("/v1/audio/speech"), Some(16 * 1024 * 1024));
        assert_eq!(limit("/v1/unknown"), None);
        let big = vec![b' '; 16 * 1024 * 1024 + 1];
        assert_eq!(
            call(&reg, "/v1/audio/speech", JSON, &big).unwrap_err().status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    const VOICE_YAML: &str = r#"
default_model: cohere
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  speaker-id: {path: ./models/ecapa-tdnn-voxceleb}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
    speaker_model: {path: ./models/ecapa-tdnn-voxceleb}
  voice: {models: [speaker-id]}
"#;

    fn multipart_form(boundary: &str, parts: &[(&str, &str)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, value) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            if *name == "file" {
                body.extend_from_slice(
                    b"Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
                );
            } else {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
            }
            body.extend_from_slice(value.as_bytes());
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        body
    }

    fn speaker_candidates(reg: &Registry, id: &str) -> String {
        let info = reg.entries[id].speaker_info.as_ref().unwrap();
        json!([{
            "id": "p1",
            "name": "Alex",
            "model_key": info.model_key,
            "embeddings": [vec![0.25f32; info.dimension]],
        }])
        .to_string()
    }

    #[test]
    fn speaker_embed_and_identify_route_only_to_speaker_embedding_kind() {
        let (_dir, reg) = registry(Some(VOICE_YAML), true);
        let ct = "multipart/form-data; boundary=B";
        let raw: &[u8] = b"RIFF";

        // An omitted selector skips the ASR default_model and picks the sole speaker model.
        assert_eq!(call(&reg, "/v1/audio/embeddings", "audio/wav", raw).unwrap().id, "speaker-id");
        let embed = multipart_form("B", &[("file", "RIFF"), ("model", "speaker-id")]);
        assert_eq!(call(&reg, "/v1/audio/embeddings", ct, &embed).unwrap().id, "speaker-id");
        let identify = multipart_form(
            "B",
            &[("file", "RIFF"), ("model", "speaker-id"), ("candidates", &speaker_candidates(&reg, "speaker-id"))],
        );
        let err = call(&reg, "/v1/audio/voiceprints/identify", ct, &identify).unwrap_err();
        assert_eq!((err.status, err.code), (StatusCode::BAD_REQUEST, Some("model_uncalibrated")));
        let calibrated = multipart_form(
            "B",
            &[
                ("file", "RIFF"),
                ("model", "speaker-id"),
                ("candidates", &speaker_candidates(&reg, "speaker-id")),
                ("accept_threshold", "0.5"),
                ("ambiguity_margin", "0.1"),
            ],
        );
        assert_eq!(
            call(&reg, "/v1/audio/voiceprints/identify", ct, &calibrated).unwrap().id,
            "speaker-id"
        );

        // An ASR model with a speaker_model attached is still not a speaker embedding model.
        assert_eq!(
            call(&reg, "/v1/audio/embeddings?model=cohere", "audio/wav", raw).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        let asr_embed = multipart_form("B", &[("file", "RIFF"), ("model", "cohere")]);
        let asr_identify = multipart_form(
            "B",
            &[
                ("file", "RIFF"),
                ("model", "cohere"),
                ("candidates", &speaker_candidates(&reg, "cohere")),
            ],
        );
        let err = call(&reg, "/v1/audio/embeddings", ct, &asr_embed).unwrap_err();
        assert_eq!((err.status, err.code), (StatusCode::BAD_REQUEST, None));
        let err = call(&reg, "/v1/audio/voiceprints/identify", ct, &asr_identify).unwrap_err();
        assert_eq!((err.status, err.code), (StatusCode::BAD_REQUEST, None));
        // Identify requires multipart framing, and embeddings rejects malformed multipart.
        assert_eq!(
            call(&reg, "/v1/audio/voiceprints/identify?model=speaker-id", JSON, b"{}")
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/embeddings", ct, b"--B\r\nno headers").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        // Empty multipart fields must not clobber query parameters.
        let qbody = multipart_form(
            "B",
            &[
                ("file", "RIFF"),
                ("model", ""),
                ("candidates", &speaker_candidates(&reg, "speaker-id")),
                ("accept_threshold", ""),
                ("ambiguity_margin", "  "),
            ],
        );
        let target = "/v1/audio/voiceprints/identify?model=speaker-id&accept_threshold=0.5&ambiguity_margin=0.1";
        assert_eq!(call(&reg, target, ct, &qbody).unwrap().id, "speaker-id");

        // Both Voice ID endpoints use the 32 MiB body cap.
        assert_eq!(limit("/v1/audio/embeddings"), Some(32 * 1024 * 1024));
        assert_eq!(limit("/v1/audio/voiceprints/identify"), Some(32 * 1024 * 1024));
        let big = vec![b' '; 32 * 1024 * 1024 + 1];
        assert_eq!(
            call(&reg, "/v1/audio/embeddings", ct, &big).unwrap_err().status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
        assert_eq!(
            call(&reg, "/v1/audio/voiceprints/identify", ct, &big).unwrap_err().status,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }

    #[test]
    fn voiceprint_identify_rejects_bad_candidates_or_uncalibrated_before_eviction() {
        let (_dir, reg) = registry(Some(VOICE_YAML), true);
        let ct = "multipart/form-data; boundary=B";
        let good = speaker_candidates(&reg, "speaker-id");
        let bad_key = json!([{
            "id": "p1",
            "model_key": "ecapa_tdnn_speaker:v1:16:ffffffffffffffff",
            "embeddings": [vec![0.25f32; 16]],
        }])
        .to_string();
        let identify = |candidates: Option<&str>, extra: &[(&str, &str)]| {
            let mut parts: Vec<(&str, &str)> = vec![("file", "RIFF"), ("model", "speaker-id")];
            if let Some(c) = candidates {
                parts.push(("candidates", c));
            }
            parts.extend_from_slice(extra);
            multipart_form("B", &parts)
        };
        let err = |body: &[u8]| {
            let err = call(&reg, "/v1/audio/voiceprints/identify", ct, body).unwrap_err();
            (err.status, err.code)
        };
        let overrides = [("accept_threshold", "0.5"), ("ambiguity_margin", "0.1")];

        assert_eq!(
            err(&identify(None, &overrides)),
            (StatusCode::BAD_REQUEST, Some("invalid_candidates"))
        );
        assert_eq!(
            err(&identify(Some("not-json"), &overrides)),
            (StatusCode::BAD_REQUEST, Some("invalid_candidates"))
        );
        assert_eq!(
            err(&identify(Some(&bad_key), &overrides)),
            (StatusCode::BAD_REQUEST, Some("model_incompatible"))
        );
        // The fixture checkpoint has no operating_point: thresholds are required in pairs.
        assert_eq!(
            err(&identify(Some(&good), &[])),
            (StatusCode::BAD_REQUEST, Some("model_uncalibrated"))
        );
        assert_eq!(
            err(&identify(Some(&good), &[("accept_threshold", "0.5")])),
            (StatusCode::BAD_REQUEST, Some("model_uncalibrated"))
        );
        assert_eq!(
            err(&identify(Some(&good), &[("accept_threshold", "abc"), ("ambiguity_margin", "0.1")])),
            (StatusCode::BAD_REQUEST, Some("invalid_request"))
        );
        assert_eq!(
            call(&reg, "/v1/audio/voiceprints/identify", ct, &identify(Some(&good), &overrides))
                .unwrap()
                .id,
            "speaker-id"
        );
    }

    const VOICE_ASR_YAML: &str = r#"
models:
  cohere: {path: ./models/cohere-transcribe-2.0-nano}
  nospk: {path: ./models/cohere-transcribe-2.0-nano}
  speaker-id: {path: ./models/ecapa-tdnn-voxceleb}
groups:
  audio:
    models: [cohere]
    diarizer: {path: ./models/Nemotron-3-Diarization}
    speaker_model: {path: ./models/ecapa-tdnn-voxceleb}
  no-speaker:
    models: [nospk]
    diarizer: {path: ./models/Nemotron-3-Diarization}
  voice: {models: [speaker-id]}
"#;

    #[test]
    fn transcript_voice_id_pre_eviction_validation() {
        let (_dir, reg) = registry(Some(VOICE_ASR_YAML), true);
        let ct = "multipart/form-data; boundary=B";
        let good = speaker_candidates(&reg, "cohere");
        let bad_key = json!([{
            "id": "p1",
            "model_key": "ecapa_tdnn_speaker:v1:16:ffffffffffffffff",
            "embeddings": [vec![0.25f32; 16]],
        }])
        .to_string();
        let transcript = |extra: &[(&str, &str)]| {
            let mut parts: Vec<(&str, &str)> = vec![("file", "RIFF")];
            parts.extend_from_slice(extra);
            multipart_form("B", &parts)
        };
        let err = |parts: &[(&str, &str)]| {
            let err = call(&reg, "/v1/audio/transcriptions", ct, &transcript(parts)).unwrap_err();
            (err.status, err.code)
        };

        assert_eq!(
            err(&[
                ("model", "nospk"),
                ("response_format", "diarized_json"),
                ("identify_speakers", "true"),
                ("candidates", &good),
            ]),
            (StatusCode::BAD_REQUEST, Some("voice_id_disabled"))
        );
        assert_eq!(
            err(&[
                ("model", "cohere"),
                ("response_format", "json"),
                ("identify_speakers", "true"),
                ("candidates", &good),
            ]),
            (StatusCode::BAD_REQUEST, Some("unsupported_output_mode"))
        );
        // candidates sent with identify_speakers=false must fail closed rather than be ignored.
        assert_eq!(
            err(&[
                ("model", "cohere"),
                ("response_format", "diarized_json"),
                ("candidates", &good),
            ]),
            (StatusCode::BAD_REQUEST, Some("invalid_request"))
        );
        assert_eq!(
            err(&[
                ("model", "cohere"),
                ("response_format", "diarized_json"),
                ("identify_speakers", "true"),
                ("candidates", &bad_key),
                ("accept_threshold", "0.5"),
                ("ambiguity_margin", "0.1"),
            ]),
            (StatusCode::BAD_REQUEST, Some("model_incompatible"))
        );
        // Bad min_speaker_s or min_speaker_s without diarisation must be rejected before pool eviction.
        assert_eq!(
            err(&[("model", "cohere"), ("response_format", "diarized_json"), ("min_speaker_s", "-1")]),
            (StatusCode::BAD_REQUEST, None)
        );
        assert_eq!(
            err(&[("model", "cohere"), ("response_format", "json"), ("min_speaker_s", "0.5")]),
            (StatusCode::BAD_REQUEST, None)
        );
        // Valid Voice ID requests pass validation before any group starts.
        for parts in [
            vec![
                ("model", "cohere"),
                ("response_format", "diarized_json"),
                ("min_speaker_s", "0.5"),
                ("identify_speakers", "true"),
                ("candidates", good.as_str()),
                ("accept_threshold", "0.5"),
                ("ambiguity_margin", "0.1"),
            ],
            vec![
                ("model", "cohere"),
                ("response_format", "verbose_json"),
                ("diarize", "yes"),
                ("identify_speakers", "true"),
                ("candidates", good.as_str()),
                ("accept_threshold", "0.5"),
                ("ambiguity_margin", "0.1"),
            ],
        ] {
            assert_eq!(
                call(&reg, "/v1/audio/transcriptions", ct, &transcript(&parts)).unwrap().id,
                "cohere"
            );
        }
        // Opted-out transcriptions keep working unchanged.
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions", ct, &transcript(&[("model", "cohere")]))
                .unwrap()
                .id,
            "cohere"
        );
    }
}
