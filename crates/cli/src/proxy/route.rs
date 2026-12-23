//! Request routing and body-size limits for the proxy.
// Consumed by the proxy scheduling and HTTP modules added in later tasks.
#![allow(dead_code)]

use super::Problem;
use super::registry::{Entry, Kind, Registry};
use crate::asr_http::{self, DiarRequest, MAX_ASR_BODY_BYTES};
use crate::tts_http::MAX_TTS_BODY_BYTES;
use hyper::{StatusCode, Uri};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Chat,
    Decision,
    Transcript,
    Translate,
    Speech,
}

fn endpoint(path: &str) -> Option<Endpoint> {
    match path {
        "/v1/completions" | "/v1/chat/completions" | "/v1/responses" | "/responses"
        | "/v1/messages" | "/v1/messages/count_tokens" => Some(Endpoint::Chat),
        "/v1/decisions" | "/decisions" | "/v1/systemone" | "/systemone" => Some(Endpoint::Decision),
        "/v1/audio/transcriptions" => Some(Endpoint::Transcript),
        "/v1/audio/translations" => Some(Endpoint::Translate),
        "/v1/audio/speech" => Some(Endpoint::Speech),
        _ => None,
    }
}

pub(super) fn limit(path: &str) -> Option<usize> {
    match endpoint(path)? {
        Endpoint::Chat | Endpoint::Decision => Some(serve::decisions::MAX_BODY_BYTES),
        Endpoint::Transcript | Endpoint::Translate => Some(MAX_ASR_BODY_BYTES),
        Endpoint::Speech => Some(MAX_TTS_BODY_BYTES),
    }
}

fn compatible(kind: Kind, ep: Endpoint) -> bool {
    match ep {
        Endpoint::Chat => kind == Kind::Text,
        Endpoint::Decision => matches!(kind, Kind::Text | Kind::Decision),
        Endpoint::Transcript => matches!(kind, Kind::Asr { .. }),
        Endpoint::Translate => matches!(kind, Kind::Asr { translate: true }),
        Endpoint::Speech => kind == Kind::Tts,
    }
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
        Err(Problem(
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
                .ok_or_else(|| Problem(StatusCode::NOT_FOUND, format!("model '{id}' not found")))?;
            if !compatible(entry.kind, ep) {
                return Err(Problem(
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
                (None, _) => Err(Problem(
                    StatusCode::BAD_REQUEST,
                    "no configured model supports this endpoint".to_string(),
                )),
                (Some(_), Some(_)) => Err(Problem(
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

fn json_object(body: &[u8]) -> Result<Map<String, Value>, Problem> {
    let value: Value = serde_json::from_slice(body).map_err(|e| {
        Problem(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}"))
    })?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(Problem(
            StatusCode::BAD_REQUEST,
            "request body must be a JSON object".to_string(),
        )),
    }
}

fn json_selector(map: &Map<String, Value>) -> Result<Option<String>, Problem> {
    match map.get("model") {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(Problem(StatusCode::BAD_REQUEST, "model must be a string".to_string())),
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
        .ok_or_else(|| Problem(StatusCode::BAD_REQUEST, "multipart body missing boundary".to_string()))?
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
            return Err(Problem(
                StatusCode::BAD_REQUEST,
                "malformed multipart boundary delimiter".to_string(),
            ));
        }
        let header_end = find(body, b"\r\n\r\n", pos).ok_or_else(|| {
            Problem(StatusCode::BAD_REQUEST, "malformed multipart part headers".to_string())
        })?;
        let next = find(body, delim, header_end + 4).ok_or_else(|| {
            Problem(StatusCode::BAD_REQUEST, "unterminated multipart body".to_string())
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
        .ok_or_else(|| Problem(StatusCode::NOT_FOUND, "not found".to_string()))?;
    let limit = limit(path).expect("known endpoint has a body limit");
    if body.len() > limit {
        return Err(Problem(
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
                    .map_err(|e| Problem(StatusCode::BAD_REQUEST, e))?;
                match parts.first() {
                    Some((name, data)) if name == "request" => {
                        let map = json_object(data)?;
                        json_selector(&map)?
                    }
                    _ => {
                        return Err(Problem(
                            StatusCode::BAD_REQUEST,
                            "multipart/form-data first part must be named 'request'".to_string(),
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
                    .map_err(|e| Problem(StatusCode::BAD_REQUEST, e))?;
                match parts.iter().find(|(name, _)| name == "model") {
                    Some((_, value)) => Some(
                        std::str::from_utf8(value)
                            .map_err(|_| {
                                Problem(StatusCode::BAD_REQUEST, "model field is not UTF-8".to_string())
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
                let boundary = asr_http::extract_boundary_or_sniff(ct, body)
                    .filter(|boundary| !boundary.is_empty())
                    .ok_or_else(|| {
                        Problem(
                            StatusCode::BAD_REQUEST,
                            "multipart/form-data missing boundary".to_string(),
                        )
                    })?;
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
                .map_err(|e| Problem(StatusCode::BAD_REQUEST, e.to_string()))?;
            if asr_http::diar_request(&fields.response_format, fields.diarize.as_deref())
                != DiarRequest::Off
            {
                let cap = &entry.cold["capabilities"]["audio_diarization"];
                if cap["supported"] != Value::Bool(true) {
                    let reason = cap["reason"].as_str().unwrap_or("not configured");
                    return Err(Problem(
                        StatusCode::BAD_REQUEST,
                        format!("audio diarization is not available for model '{}': {reason}", entry.id),
                    ));
                }
            }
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
        let host = DiarHost { metal, caps: Vec::new(), env: None };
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
        assert_eq!(ambiguous.0, StatusCode::BAD_REQUEST);
        assert!(ambiguous.1.contains("model ID"), "{}", ambiguous.1);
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
            call(&custom, "/v1/chat/completions", JSON, br#"{"model":"decision"}"#).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&custom, "/v1/audio/translations?model=cohere", "audio/wav", raw).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&custom, "/v1/audio/translations?model=default", "audio/wav", raw).unwrap().id,
            "whisper"
        );
        assert_eq!(
            call(&custom, "/v1/chat/completions", JSON, br#"{"model":"tts"}"#).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&custom, "/v1/audio/speech", JSON, br#"{"model":"team/qwen4:fast"}"#)
                .unwrap_err()
                .0,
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
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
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
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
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
            assert_eq!(err.0, StatusCode::BAD_REQUEST, "{body}");
        }
        assert_eq!(
            call(&reg, "/v1/chat/completions", JSON, br#"{"model":"missing"}"#).unwrap_err().0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(&reg, "/v1/unknown", JSON, b"{}").unwrap_err().0,
            StatusCode::NOT_FOUND
        );

        // Wrong surfaces.
        assert_eq!(
            call(&reg, "/v1/chat/completions", JSON, br#"{"model":"tts"}"#).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/speech", JSON, br#"{"model":"qwen4"}"#).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=qwen4", "audio/wav", raw).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );

        // Malformed SystemOne JSON and multipart framing.
        assert_eq!(
            call(&reg, "/v1/systemone", JSON, b"[]").unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/systemone", "multipart/form-data", b"nope").unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        let wrong_first = concat!(
            "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen4\r\n",
            "--B--\r\n"
        );
        assert_eq!(
            call(&reg, "/v1/systemone", mp, wrong_first.as_bytes()).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        let bad_request_json =
            "--B\r\nContent-Disposition: form-data; name=\"request\"\r\n\r\n{bad\r\n--B--\r\n";
        assert_eq!(
            call(&reg, "/v1/systemone", mp, bad_request_json.as_bytes()).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );

        // Malformed TTS JSON and multipart framing.
        assert_eq!(
            call(&reg, "/v1/audio/speech", JSON, b"{").unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        let bad_tts = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ntts\r\n--B";
        assert_eq!(
            call(&reg, "/v1/audio/speech", mp, bad_tts.as_bytes()).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );

        // Malformed ASR multipart framing must not fall back to the query selector.
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", "multipart/form-data", raw)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        let unterminated = "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ncohere";
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", mp, unterminated.as_bytes())
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        let no_header_end = "--B\r\nno headers\r\n--B--\r\n";
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper", mp, no_header_end.as_bytes())
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );

        // Malformed ASR selectors, incompatible tasks and incompatible diarization.
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=", "audio/wav", raw).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=nope", "audio/wav", raw).unwrap_err().0,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=whisper&task=bogus", "audio/wav", raw)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            call(&reg, "/v1/audio/transcriptions?model=cohere&task=translate", "audio/wav", raw)
                .unwrap_err()
                .0,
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
            .0,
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
            .0,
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
            .0,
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
            call(&reg, "/v1/audio/speech", JSON, &big).unwrap_err().0,
            StatusCode::PAYLOAD_TOO_LARGE
        );
    }
}
