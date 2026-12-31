//! Read-only discovery snapshots for proxy GET routes.

use super::Problem;
use super::registry::{Entry, Kind, Registry};
use hyper::StatusCode;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Phase {
    Loading,
    Loaded,
    Draining,
    Failed,
}

impl Phase {
    fn as_str(self) -> &'static str {
        match self {
            Phase::Loading => "loading",
            Phase::Loaded => "loaded",
            Phase::Draining => "draining",
            Phase::Failed => "failed",
        }
    }

    fn is_live(self) -> bool {
        matches!(self, Phase::Loaded | Phase::Draining)
    }
}

#[derive(Debug, Clone)]
pub(super) struct Live {
    pub(super) addr: SocketAddr,
    pub(super) model: Value,
    pub(super) props: Option<Value>,
}

#[derive(Debug, Clone)]
pub(super) struct View {
    pub(super) phase: Phase,
    pub(super) live: BTreeMap<String, Live>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct BankedStatus {
    pub(super) submitted: u64,
    pub(super) completed: u64,
    pub(super) cancelled: u64,
    pub(super) failed: u64,
    pub(super) decode_tokens: u64,
    pub(super) decode_wall_ms: u64,
    pub(super) emitted_tokens: u64,
}

impl BankedStatus {
    pub(super) fn add_json(&mut self, cs: &Value) {
        if let Some(req) = cs.get("requests") {
            self.submitted += req["submitted"].as_u64().unwrap_or(0);
            self.completed += req["completed"].as_u64().unwrap_or(0);
            self.cancelled += req["cancelled"].as_u64().unwrap_or(0);
            self.failed += req["failed"].as_u64().unwrap_or(0);
        }
        if let Some(met) = cs.get("metrics") {
            self.decode_tokens += met["decode_tokens"].as_u64().unwrap_or(0);
            self.decode_wall_ms += met["decode_wall_ms"].as_u64().unwrap_or(0);
            self.emitted_tokens += met["emitted_tokens"].as_u64().unwrap_or(0);
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Views {
    pub(super) groups: BTreeMap<String, View>,
    pub(super) starting: BTreeSet<String>,
    pub(super) banked: BankedStatus,
}

fn not_found(message: &str) -> Problem {
    Problem::new(StatusCode::NOT_FOUND, message.to_string())
}

fn live_for<'a>(entry: &Entry, views: &'a Views) -> Option<&'a Live> {
    let view = views.groups.get(&entry.group)?;
    view.phase.is_live().then(|| view.live.get(&entry.id)).flatten()
}

fn entry_value(entry: &Entry, views: &Views) -> Value {
    let view = views.groups.get(&entry.group);
    if let Some(live) = live_for(entry, views) {
        let mut value = live.model.clone();
        value["id"] = json!(entry.id);
        value["display_name"] = entry.cold["display_name"].clone();
        value["status"] = json!({ "value": view.map(|v| v.phase.as_str()).unwrap_or("loaded") });
        for cap in ["audio_diarization", "voice_id"] {
            let Some(section) = entry.cold.pointer(&format!("/capabilities/{cap}")) else { continue };
            if !value.get("capabilities").is_some_and(Value::is_object) {
                value["capabilities"] = json!({});
            }
            value["capabilities"][cap] = section.clone();
        }
        value
    } else {
        let mut value = entry.cold.clone();
        if let Some(view) = view {
            value["status"] = json!({ "value": view.phase.as_str() });
        }
        value
    }
}

fn list(r: &Registry, views: &Views) -> Value {
    let data: Vec<Value> = r.entries.values().map(|entry| entry_value(entry, views)).collect();
    let first = r.entries.keys().next().cloned().map(Value::String).unwrap_or(Value::Null);
    let last = r.entries.keys().next_back().cloned().map(Value::String).unwrap_or(Value::Null);
    json!({
        "object": "list",
        "data": data,
        "first_id": first,
        "last_id": last,
        "has_more": false,
    })
}

fn is_text(kind: Kind) -> bool {
    matches!(kind, Kind::Text | Kind::Decision)
}

fn cold_props(entry: &Entry) -> Value {
    let cold = &entry.cold;
    let tools = cold["capabilities"]["tool_calling"]["supported"]
        .as_bool()
        .unwrap_or(false);
    let chat = cold["capabilities"]["chat"]["supported"].as_bool().unwrap_or(false);
    let reasoning = cold["capabilities"]["effort"]["supported"]
        .as_bool()
        .unwrap_or(false);
    json!({
        "model_alias": entry.id,
        "model_path": entry.id,
        "total_slots": cold["meta"]["n_slots"],
        "models_autoload": true,
        "modalities": { "vision": false, "audio": false },
        "default_generation_settings": { "n_ctx": cold["context_length"] },
        "chat_template_caps": {
            "supports_tools": tools,
            "supports_tool_calls": tools,
            "supports_system_role": chat,
            "supports_parallel_tool_calls": tools,
            "supports_preserve_thinking": reasoning,
            "reasoning_effort_levels": cold["capabilities"]["effort"]["levels"],
        }
    })
}

fn props(r: &Registry, views: &Views) -> Value {
    let entry = r
        .config
        .default_model
        .as_ref()
        .and_then(|id| r.entries.get(id))
        .filter(|entry| is_text(entry.kind))
        .or_else(|| {
            let mut candidates = r.entries.values().filter(|entry| is_text(entry.kind));
            match (candidates.next(), candidates.next()) {
                (Some(entry), None) => Some(entry),
                _ => None,
            }
        });
    let Some(entry) = entry else {
        return json!({ "models_autoload": true });
    };
    match live_for(entry, views).and_then(|live| live.props.as_ref()) {
        Some(live_props) => {
            let mut value = live_props.clone();
            value["models_autoload"] = json!(true);
            value
        }
        None => cold_props(entry),
    }
}

fn health_status(views: &Views) -> &'static str {
    if views.groups.values().any(|view| view.phase == Phase::Failed) {
        "degraded"
    } else if !views.starting.is_empty() {
        "starting"
    } else {
        "ok"
    }
}

fn health(views: &Views) -> Value {
    json!({ "status": health_status(views) })
}

pub(super) fn live_status_targets(r: &Registry, views: &Views) -> Vec<(String, SocketAddr)> {
    r.entries
        .values()
        .filter_map(|entry| live_for(entry, views).map(|live| (entry.id.clone(), live.addr)))
        .collect()
}

/// Build proxy `GET /status` (`GET /v1/status`) from cold/live views, counters banked from
/// gracefully evicted groups, and any live child `/status` snapshots. Unloaded groups are never woken.
pub(super) fn status(
    r: &Registry,
    views: &Views,
    started_ms: u128,
    child_status: &BTreeMap<String, Value>,
) -> Value {
    let mut totals = views.banked;
    let mut models = serde_json::Map::new();
    for entry in r.entries.values() {
        let phase = views
            .groups
            .get(&entry.group)
            .map(|v| v.phase.as_str())
            .unwrap_or("unloaded");
        let mut m = serde_json::Map::new();
        m.insert("status".to_string(), json!(phase));
        m.insert("group".to_string(), json!(entry.group));
        if live_for(entry, views).is_some() {
            if let Some(cs) = child_status.get(&entry.id) {
                if let Some(ms) = cs.get("started_ms") {
                    m.insert("started_ms".to_string(), ms.clone());
                }
                if let Some(req) = cs.get("requests") {
                    m.insert("requests".to_string(), req.clone());
                }
                if let Some(met) = cs.get("metrics") {
                    m.insert("metrics".to_string(), met.clone());
                }
                totals.add_json(cs);
            }
        }
        models.insert(entry.id.clone(), Value::Object(m));
    }
    json!({
        "status": health_status(views),
        "started_ms": started_ms,
        "requests": {
            "submitted": totals.submitted,
            "completed": totals.completed,
            "cancelled": totals.cancelled,
            "failed": totals.failed,
        },
        "metrics": {
            "decode_tokens": totals.decode_tokens,
            "decode_wall_ms": totals.decode_wall_ms,
            "emitted_tokens": totals.emitted_tokens,
        },
        "models": models,
    })
}

pub(super) fn get(r: &Registry, views: &Views, path: &str) -> Result<Value, Problem> {
    match path {
        "/v1/models" | "/models" => Ok(list(r, views)),
        "/props" | "/v1/props" => Ok(props(r, views)),
        "/health" => Ok(health(views)),
        path if path.starts_with("/v1/models/") || path.starts_with("/models/") => {
            let raw = path
                .strip_prefix("/v1/models/")
                .or_else(|| path.strip_prefix("/models/"))
                .unwrap_or("");
            let decoded = serve::http::percent_decode_path_segment(raw.trim_end_matches('/'));
            if decoded.is_empty() {
                return Err(not_found("model not specified"));
            }
            let entry = if decoded == "default" {
                r.config
                    .default_model
                    .as_ref()
                    .and_then(|id| r.entries.get(id))
                    .or_else(|| {
                        let mut candidates = r.entries.values();
                        match (candidates.next(), candidates.next()) {
                            (Some(entry), None) => Some(entry),
                            _ => None,
                        }
                    })
                    .ok_or_else(|| not_found("model 'default' is not configured and the choice is ambiguous"))?
            } else {
                r.entries
                    .get(&decoded)
                    .ok_or_else(|| not_found(&format!("model '{decoded}' not found")))?
            };
            Ok(entry_value(entry, views))
        }
        _ => Err(not_found("not found")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::config::Config;
    use crate::proxy::fixtures;
    use crate::proxy::registry::{DiarHost, Registry};
    use hyper::StatusCode;
    use serde_json::json;
    use std::net::SocketAddr;

    fn registry(yaml: Option<&str>) -> (tempfile::TempDir, Registry) {
        let (dir, cfg) = fixtures::demo();
        let cfg = match yaml {
            Some(y) => Config::parse(y, dir.path()).unwrap(),
            None => cfg,
        };
        let host = DiarHost { metal: true, ..DiarHost::default() };
        let reg = Registry::inspect_with_devices(cfg, host).unwrap();
        (dir, reg)
    }

    fn live(addr: &str, model: serde_json::Value, props: Option<serde_json::Value>) -> Live {
        Live { addr: addr.parse::<SocketAddr>().unwrap(), model, props }
    }

    #[test]
    fn discovery_never_loads() {
        let (_dir, reg) = registry(None);
        let cold = Views::default();

        let list = get(&reg, &cold, "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        assert_eq!(data.len(), 6);
        let ids: Vec<&str> = data.iter().map(|e| e["id"].as_str().unwrap()).collect();
        let mut sorted = ids.clone();
        sorted.sort();
        assert_eq!(ids, sorted);
        assert_eq!(list["object"], "list");
        assert_eq!(list["has_more"], false);
        assert_eq!(list["first_id"], ids[0]);
        assert_eq!(list["last_id"], ids[5]);
        for entry in data {
            assert_eq!(entry["status"]["value"], "unloaded");
        }
        assert!(!list.to_string().contains("--no-draft"));
        assert_eq!(
            get(&reg, &cold, "/models").unwrap()["data"].as_array().unwrap().len(),
            6
        );

        let props = get(&reg, &cold, "/props").unwrap();
        assert_eq!(props["models_autoload"], true);
        assert_eq!(props["model_alias"], "qwen4");
        assert_eq!(props["default_generation_settings"]["n_ctx"], 65536);
        assert_eq!(props["modalities"]["vision"], false);
        assert_eq!(get(&reg, &cold, "/v1/props").unwrap()["models_autoload"], true);

        // Loaded snapshot overlays runtime metadata, proxy state, name and diarization.
        let mut qwen_live = reg.entries["qwen4"].cold.clone();
        qwen_live["context_length"] = json!(1234);
        qwen_live["display_name"] = json!("child-display");
        qwen_live["status"] = json!({"value": "loaded", "args": ["--no-draft"]});
        qwen_live["vision"] = json!(true);
        qwen_live["capabilities"]["vision"]["supported"] = json!(true);
        qwen_live["runtime_only"] = json!(true);
        let mut cohere_live = reg.entries["cohere"].cold.clone();
        cohere_live["display_name"] = json!("cohere");
        cohere_live["status"] = json!({"value": "loaded"});
        cohere_live["capabilities"]["audio_diarization"] =
            json!({"supported": false, "reason": "stale"});

        let mut views = Views::default();
        let mut coding_live = std::collections::BTreeMap::new();
        coding_live.insert(
            "qwen4".to_string(),
            live(
                "127.0.0.1:9001",
                qwen_live.clone(),
                Some(json!({
                    "model_alias": "qwen4",
                    "models_autoload": false,
                    "default_generation_settings": {"n_ctx": 1234}
                })),
            ),
        );
        views.groups.insert("coding".to_string(), View { phase: Phase::Loaded, live: coding_live });
        let mut audio_live = std::collections::BTreeMap::new();
        audio_live
            .insert("cohere".to_string(), live("127.0.0.1:9002", cohere_live, None));
        views.groups.insert("audio".to_string(), View { phase: Phase::Loaded, live: audio_live });

        let list = get(&reg, &views, "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        let qwen = data.iter().find(|e| e["id"] == "qwen4").unwrap();
        assert_eq!(qwen["context_length"], 1234);
        assert_eq!(qwen["id"], "qwen4");
        assert_eq!(qwen["display_name"], "Qwen4 Coding Assistant");
        assert_eq!(qwen["status"]["value"], "loaded");
        assert!(qwen["status"].get("args").is_none());
        assert_eq!(qwen["runtime_only"], true);
        let cohere = data.iter().find(|e| e["id"] == "cohere").unwrap();
        assert_eq!(cohere["status"]["value"], "loaded");
        assert_eq!(cohere["display_name"], "cohere");
        assert_eq!(cohere["capabilities"]["audio_diarization"]["supported"], true);
        let flint = data.iter().find(|e| e["id"] == "flint").unwrap();
        assert_eq!(flint["status"]["value"], "unloaded");
        assert!(!list.to_string().contains("--no-draft"));

        let props = get(&reg, &views, "/v1/props").unwrap();
        assert_eq!(props["models_autoload"], true);
        assert_eq!(props["default_generation_settings"]["n_ctx"], 1234);

        // Draining keeps live runtime claims and reports draining.
        views.groups.get_mut("coding").unwrap().phase = Phase::Draining;
        let list = get(&reg, &views, "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        let qwen = data.iter().find(|e| e["id"] == "qwen4").unwrap();
        assert_eq!(qwen["status"]["value"], "draining");
        assert_eq!(qwen["context_length"], 1234);

        // Unloaded groups discard runtime-only claims.
        views.groups.remove("coding");
        views.groups.remove("audio");
        let list = get(&reg, &views, "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        let qwen = data.iter().find(|e| e["id"] == "qwen4").unwrap();
        assert_eq!(qwen["context_length"], 65536);
        assert_eq!(qwen["display_name"], "Qwen4 Coding Assistant");
        assert_eq!(qwen["status"]["value"], "unloaded");
        assert_eq!(qwen["vision"], false);
        assert_eq!(qwen["capabilities"]["vision"]["supported"], false);
        assert!(qwen.get("runtime_only").is_none());
        let cohere = data.iter().find(|e| e["id"] == "cohere").unwrap();
        assert_eq!(cohere["status"]["value"], "unloaded");
        assert_eq!(cohere["capabilities"]["audio_diarization"]["supported"], true);
        let props = get(&reg, &views, "/v1/props").unwrap();
        assert_eq!(props["default_generation_settings"]["n_ctx"], 65536);
        assert_eq!(props["models_autoload"], true);

        // Failed phase also drops runtime claims.
        let mut failed_live = std::collections::BTreeMap::new();
        failed_live.insert("qwen4".to_string(), live("127.0.0.1:9001", qwen_live, None));
        views.groups.insert("coding".to_string(), View { phase: Phase::Failed, live: failed_live });
        let list = get(&reg, &views, "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        let qwen = data.iter().find(|e| e["id"] == "qwen4").unwrap();
        assert_eq!(qwen["status"]["value"], "failed");
        assert_eq!(qwen["context_length"], 65536);
        assert!(qwen.get("runtime_only").is_none());

        // Health priority: failures, then initial eager activation, otherwise ok.
        let health = |v: &Views| {
            get(&reg, v, "/health").unwrap()["status"].as_str().unwrap().to_string()
        };
        assert_eq!(health(&views), "degraded");
        views.starting.insert("audio".to_string());
        assert_eq!(health(&views), "degraded");
        views.groups.remove("coding");
        assert_eq!(health(&views), "starting");
        views.starting.clear();
        assert_eq!(health(&views), "ok");
        views.groups.insert(
            "coding".to_string(),
            View { phase: Phase::Loading, live: std::collections::BTreeMap::new() },
        );
        assert_eq!(health(&views), "ok");
        let list = get(&reg, &views, "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        let qwen = data.iter().find(|e| e["id"] == "qwen4").unwrap();
        assert_eq!(qwen["status"]["value"], "loading");
    }

    #[test]
    fn voice_id_capability_across_cold_live_and_unloaded() {
        let yaml = r#"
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
        let (dir, reg) = registry(Some(yaml));
        let base = dir.path().to_string_lossy().into_owned();
        let views = Views::default();

        let cold = get(&reg, &views, "/v1/models").unwrap();
        let cohere = cold["data"].as_array().unwrap().iter().find(|e| e["id"] == "cohere").unwrap();
        let voice = cohere["capabilities"]["voice_id"].clone();
        assert_eq!(voice["supported"], true);
        assert_eq!(voice["dimension"], 16);
        let speaker = cold["data"].as_array().unwrap().iter().find(|e| e["id"] == "speaker-id").unwrap();
        assert_eq!(speaker["surfaces"], json!(["audio/embeddings"]));
        assert_eq!(speaker["capabilities"]["voice_id"]["supported"], true);
        assert!(!cold.to_string().contains(&base));

        // Live children that omit or report a stale voice_id keep the proxy's cold capability.
        let mut cohere_live = reg.entries["cohere"].cold.clone();
        cohere_live["status"] = json!({"value": "loaded"});
        cohere_live["capabilities"]["voice_id"] = json!({"supported": false, "reason": "stale"});
        let mut speaker_live = reg.entries["speaker-id"].cold.clone();
        speaker_live["status"] = json!({"value": "loaded"});
        speaker_live["capabilities"].as_object_mut().unwrap().remove("voice_id");
        let mut views = Views::default();
        let mut audio = BTreeMap::new();
        audio.insert("cohere".to_string(), live("127.0.0.1:9101", cohere_live, None));
        views.groups.insert("audio".to_string(), View { phase: Phase::Loaded, live: audio });
        let mut voice_live = BTreeMap::new();
        voice_live.insert("speaker-id".to_string(), live("127.0.0.1:9102", speaker_live, None));
        views.groups.insert("voice".to_string(), View { phase: Phase::Loaded, live: voice_live });

        let list = get(&reg, &views, "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        let cohere = data.iter().find(|e| e["id"] == "cohere").unwrap();
        assert_eq!(cohere["status"]["value"], "loaded");
        assert_eq!(cohere["capabilities"]["voice_id"], voice);
        let speaker = data.iter().find(|e| e["id"] == "speaker-id").unwrap();
        assert_eq!(speaker["status"]["value"], "loaded");
        assert_eq!(speaker["capabilities"]["voice_id"]["supported"], true);
        assert_eq!(speaker["surfaces"], json!(["audio/embeddings"]));
        assert!(!list.to_string().contains(&base));

        // Unloaded returns to the cold entry unchanged.
        let list = get(&reg, &Views::default(), "/v1/models").unwrap();
        let data = list["data"].as_array().unwrap();
        let cohere = data.iter().find(|e| e["id"] == "cohere").unwrap();
        assert_eq!(cohere["status"]["value"], "unloaded");
        assert_eq!(cohere["capabilities"]["voice_id"], voice);
    }

    #[test]
    fn discovery_defaults_and_paths() {
        let yaml = r#"
models:
  audio: {path: ./models/whisper-large-v3}
  "team/qwen4:fast": {path: ./models/qwen4-hf}
groups:
  g: {models: [audio, "team/qwen4:fast"]}
"#;
        let (_dir, reg) = registry(Some(yaml));
        let views = Views::default();
        let decoded = get(&reg, &views, "/v1/models/team%2Fqwen4:fast").unwrap();
        assert_eq!(decoded["id"], "team/qwen4:fast");
        assert_eq!(get(&reg, &views, "/models/team/qwen4:fast").unwrap()["id"], "team/qwen4:fast");
        assert_eq!(get(&reg, &views, "/v1/models/default").unwrap_err().status, StatusCode::NOT_FOUND);
        let props = get(&reg, &views, "/props").unwrap();
        assert_eq!(props["model_alias"], "team/qwen4:fast");
        assert_eq!(props["models_autoload"], true);
        assert_eq!(get(&reg, &views, "/v1/models/nope").unwrap_err().status, StatusCode::NOT_FOUND);
        assert_eq!(get(&reg, &views, "/v1/other").unwrap_err().status, StatusCode::NOT_FOUND);
        assert_eq!(get(&reg, &views, "/models/").unwrap_err().status, StatusCode::NOT_FOUND);

        // Audio-only sole model: /models/default resolves it, /props only autoload.
        let audio_only = r#"
models:
  whisper: {path: ./models/whisper-large-v3}
groups:
  audio: {models: [whisper]}
"#;
        let (_d2, audio_reg) = registry(Some(audio_only));
        assert_eq!(get(&audio_reg, &views, "/models/default").unwrap()["id"], "whisper");
        assert_eq!(get(&audio_reg, &views, "/props").unwrap(), json!({"models_autoload": true}));

        // Ambiguous text models with no default: both fallbacks 404/autoload only.
        let two_text = r#"
models:
  q4: {path: ./models/qwen4-hf}
  ink: {path: ./models/inkling-hf}
groups:
  g: {models: [q4, ink]}
"#;
        let (_d3, two_reg) = registry(Some(two_text));
        assert_eq!(get(&two_reg, &views, "/v1/models/default").unwrap_err().status, StatusCode::NOT_FOUND);
        assert_eq!(get(&two_reg, &views, "/props").unwrap(), json!({"models_autoload": true}));
    }
}
