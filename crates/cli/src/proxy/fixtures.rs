//! Temporary checkpoints for proxy registry and CLI tests.

use crate::proxy::config::Config;
use crate::proxy::registry::Entry;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;
use tempfile::TempDir;

pub(crate) const DECISION_GGUF: &str = "models/nemotron-decision.gguf";
pub(crate) const QWEN4_HF_DIR: &str = "models/qwen4-hf";
pub(crate) const INKLING_HF_DIR: &str = "models/inkling-hf";
const FIXTURE_ID: &str = "LUNATIC_PROXY_FIXTURE_ID";
const FIXTURE_DIR: &str = "LUNATIC_PROXY_FIXTURE_DIR";
static CONTROLS: OnceLock<Mutex<HashMap<String, PathBuf>>> = OnceLock::new();
static TERM_SEEN: AtomicBool = AtomicBool::new(false);
static STOP_SEEN: AtomicBool = AtomicBool::new(false);

enum GgufVal<'a> {
    Str(&'a str),
    U32(u32),
}

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

fn write_gguf(path: &Path, kvs: &[(&str, GgufVal<'_>)]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    put_u32(&mut hdr, 3);
    put_u64(&mut hdr, 0);
    put_u64(&mut hdr, kvs.len() as u64);
    for (k, v) in kvs {
        put_str(&mut hdr, k);
        match v {
            GgufVal::Str(s) => {
                put_u32(&mut hdr, 8);
                put_str(&mut hdr, s);
            }
            GgufVal::U32(n) => {
                put_u32(&mut hdr, 4);
                put_u32(&mut hdr, *n);
            }
        }
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, hdr).unwrap();
}

/// Materializes the `example.yaml` checkpoints under a fresh temp directory and parses the sample.
pub(crate) fn demo() -> (TempDir, Config) {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path();

    write_gguf(
        &base.join("models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
        &[
            ("general.architecture", GgufVal::Str("qwen4exp")),
            ("qwen4exp.context_length", GgufVal::U32(1_048_576)),
        ],
    );
    write_gguf(
        &base.join("models/flint-Q4_K_M.gguf"),
        &[
            ("general.architecture", GgufVal::Str("flint")),
            ("flint.context_length", GgufVal::U32(262_144)),
        ],
    );
    write_gguf(
        &base.join("models/Hy-MT3-1.8B-Q4_K_M.gguf"),
        &[
            ("general.architecture", GgufVal::Str("hunyuan-dense")),
            ("hunyuan-dense.context_length", GgufVal::U32(32_768)),
        ],
    );
    write_gguf(
        &base.join(DECISION_GGUF),
        &[
            ("general.architecture", GgufVal::Str("mistral3")),
            ("mistral3.decision.type", GgufVal::Str("nvidia-nemotron-decision")),
            ("mistral3.context_length", GgufVal::U32(131_072)),
        ],
    );

    let qwen4_hf = base.join(QWEN4_HF_DIR);
    std::fs::create_dir_all(&qwen4_hf).unwrap();
    std::fs::write(
        qwen4_hf.join("config.json"),
        r#"{"model_type":"qwen4_moe","max_position_embeddings":1048576}"#,
    )
    .unwrap();
    let inkling_hf = base.join(INKLING_HF_DIR);
    std::fs::create_dir_all(&inkling_hf).unwrap();
    std::fs::write(
        inkling_hf.join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"model_max_length":262144}}"#,
    )
    .unwrap();

    let whisper = base.join("models/whisper-large-v3");
    std::fs::create_dir_all(&whisper).unwrap();
    std::fs::write(
        whisper.join("config.json"),
        r#"{"model_type":"whisper","decoder_layers":32}"#,
    )
    .unwrap();

    let cohere = base.join("models/cohere-transcribe-2.0-nano");
    std::fs::create_dir_all(&cohere).unwrap();
    std::fs::write(cohere.join("config.json"), r#"{"model_type":"cohere_asr_v2"}"#).unwrap();

    let tts = base.join("models/Qwen3-TTS-12Hz-0.6B-CustomVoice");
    std::fs::create_dir_all(tts.join("speech_tokenizer")).unwrap();
    std::fs::write(
        tts.join("speech_tokenizer/config.json"),
        r#"{"output_sample_rate":24000,"decoder_config":{"num_quantizers":16}}"#,
    )
    .unwrap();
    std::fs::write(
        tts.join("config.json"),
        r#"{
          "model_type":"qwen3_tts",
          "tts_model_type":"custom_voice",
          "tts_model_size":"0b6",
          "talker_config":{
            "code_predictor_config":{"num_code_groups":16},
            "codec_language_id":{"english":2050},
            "spk_id":{"ryan":3061}
          }
        }"#,
    )
    .unwrap();

    let diar = base.join("models/Nemotron-3-Diarization");
    std::fs::create_dir_all(&diar).unwrap();
    std::fs::write(
        diar.join("config.json"),
        format!(r#"{{"model_type":"{}"}}"#, model::nemotron3_diar::MODEL_TYPE),
    )
    .unwrap();

    let cfg = Config::parse(crate::proxy::EXAMPLE, base).unwrap();
    (dir, cfg)
}

pub(crate) fn gate_path(dir: &Path, id: &str, name: &str) -> PathBuf {
    dir.join(format!("{name}-{id}"))
}

fn gate_exists(dir: &Path, id: &str, name: &str) -> bool {
    gate_path(dir, id, name).exists()
}

pub(crate) fn set_gate(dir: &Path, id: &str, name: &str) {
    std::fs::write(gate_path(dir, id, name), b"").unwrap();
}

fn log_event(dir: &Path, id: &str, event: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("lifecycle.log"))
    {
        let line = format!("{id} {event}\n");
        let _ = f.write_all(line.as_bytes());
    }
}

pub(crate) fn has_event(dir: &Path, id: &str, event: &str) -> bool {
    let needle = format!("{id} {event}");
    let prefix = format!("{needle} ");
    std::fs::read_to_string(dir.join("lifecycle.log"))
        .map(|s| s.lines().any(|l| l == needle || l.starts_with(&prefix)))
        .unwrap_or(false)
}

pub(crate) fn clear_gate(dir: &Path, id: &str, name: &str) {
    let _ = std::fs::remove_file(gate_path(dir, id, name));
}

pub(crate) fn event_count(dir: &Path, id: &str, event: &str) -> usize {
    let needle = format!("{id} {event}");
    let prefix = format!("{needle} ");
    events(dir)
        .iter()
        .filter(|l| **l == needle || l.starts_with(&prefix))
        .count()
}

pub(crate) fn events(dir: &Path) -> Vec<String> {
    std::fs::read_to_string(dir.join("lifecycle.log"))
        .map(|s| s.lines().map(str::to_string).collect())
        .unwrap_or_default()
}

pub(crate) fn start_pids(dir: &Path, id: &str) -> Vec<u32> {
    events(dir)
        .iter()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            (parts.next() == Some(id) && parts.next() == Some("start"))
                .then(|| parts.next()?.parse().ok())
                .flatten()
        })
        .collect()
}

/// Counts started fake children that have not logged `exit`.
pub(crate) fn remaining_children(dir: &Path) -> usize {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for line in events(dir) {
        let mut parts = line.split_whitespace();
        let Some(id) = parts.next() else { continue };
        match parts.next() {
            Some("start") => *counts.entry(id.to_string()).or_default() += 1,
            Some("exit") => {
                if let Some(n) = counts.get_mut(id) {
                    *n = n.saturating_sub(1);
                }
            }
            _ => {}
        }
    }
    counts.values().sum()
}

pub(crate) async fn wait_event(dir: &Path, id: &str, event: &str) {
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    while !has_event(dir, id, event) {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {id} {event}: {:?}",
            std::fs::read_to_string(dir.join("lifecycle.log"))
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Registers `entry` with a fake child that serves its model metadata under `dir`.
pub(crate) fn fake(entry: &Entry, dir: &Path) {
    let mut model = entry.cold.clone();
    model["status"] = json!({ "value": "loaded" });
    std::fs::write(dir.join(format!("model-{}.json", entry.id)), model.to_string()).unwrap();
    CONTROLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap()
        .insert(entry.id.clone(), dir.to_path_buf());
}

/// Test-only replacement launch for `child::spawn`: re-exec the libtest binary as the fake child.
pub(crate) fn command(entry: &Entry) -> Option<tokio::process::Command> {
    let dir = CONTROLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .ok()?
        .get(&entry.id)
        .cloned()?;
    let exe = std::env::current_exe().ok()?;
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(["--ignored", "--exact", "proxy::fixtures::child", "--nocapture"]);
    cmd.env(FIXTURE_ID, &entry.id)
        .env(FIXTURE_DIR, &dir)
        .env("LUNATIC_PROXY_CHILD", "1")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .kill_on_drop(true);
    Some(cmd)
}

extern "C" fn on_term(_: libc::c_int) {
    TERM_SEEN.store(true, Ordering::Release);
}

fn install_ignore_term() {
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_term as *const () as libc::sighandler_t;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = libc::SA_RESTART;
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

extern "C" fn on_stop(_: libc::c_int) {
    STOP_SEEN.store(true, Ordering::Release);
}

fn install_stop() {
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_stop as *const () as libc::sighandler_t;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = libc::SA_RESTART;
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

fn check_stop(dir: &Path, id: &str) {
    if !STOP_SEEN.load(Ordering::Acquire) {
        return;
    }
    log_event(dir, id, "term");
    while gate_exists(dir, id, "hold-exit") {
        std::thread::sleep(Duration::from_millis(5));
    }
    log_event(dir, id, "exit");
    std::process::exit(0);
}

fn respond(stream: &mut TcpStream, status: u16, reason: &str, body: &str) {
    let msg = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(msg.as_bytes());
    let _ = stream.flush();
}

fn handle(mut stream: TcpStream, id: &str, dir: &Path, model: &Value) {
    let _ = stream.set_nodelay(true);
    let Ok(clone) = stream.try_clone() else { return };
    let mut reader = BufReader::new(clone);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("content-length") {
                content_len = value.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_len > 0 {
        let mut body = vec![0u8; content_len];
        if reader.read_exact(&mut body).is_err() {
            return;
        }
    }
    let mut parts = request_line.split_whitespace();
    let _method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or(target);
    if path == "/health" {
        log_event(dir, id, "health");
    }
    while gate_exists(dir, id, "stall") {
        std::thread::sleep(Duration::from_millis(5));
    }
    if gate_exists(dir, id, "unhealthy") {
        respond(&mut stream, 503, "Service Unavailable", &json!({"error": {"message": "unhealthy"}}).to_string());
        return;
    }
    match path {
        "/health" => respond(&mut stream, 200, "OK", &json!({"status": "ok"}).to_string()),
        "/v1/models" | "/models" => {
            let mut model = model.clone();
            if gate_exists(dir, id, "bad-id") {
                model["id"] = json!("wrong-id");
            }
            if gate_exists(dir, id, "bad-surface") {
                model["surfaces"] = json!(["wrong"]);
            }
            let first = model["id"].clone();
            let body = json!({
                "object": "list",
                "data": [model],
                "first_id": first,
                "last_id": first,
                "has_more": false,
            });
            respond(&mut stream, 200, "OK", &body.to_string());
        }
        "/props" | "/v1/props" => {
            let audio = model["surfaces"]
                .as_array()
                .is_some_and(|s| s.iter().any(|v| v.as_str().is_some_and(|s| s.starts_with("audio/"))));
            if audio {
                respond(&mut stream, 500, "Internal Server Error", &json!({"error": {"message": "unexpected /props"}}).to_string());
            } else {
                let body = json!({"model_alias": id, "models_autoload": false});
                respond(&mut stream, 200, "OK", &body.to_string());
            }
        }
        _ => respond(&mut stream, 200, "OK", &json!({"ok": true}).to_string()),
    }
}

fn run_child(id: &str, dir: &Path) -> ! {
    if gate_exists(dir, id, "ignore-term") {
        install_ignore_term();
        let id = id.to_string();
        let dir = dir.to_path_buf();
        std::thread::spawn(move || {
            while !TERM_SEEN.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            log_event(&dir, &id, "term");
            loop {
                std::thread::sleep(Duration::from_secs(60));
            }
        });
    } else {
        install_stop();
    }
    serve::http::watch_proxy_parent().unwrap();
    log_event(dir, id, &format!("start {}", std::process::id()));
    loop {
        check_stop(dir, id);
        if gate_exists(dir, id, "exit") {
            log_event(dir, id, "exit");
            std::process::exit(1);
        }
        if gate_exists(dir, id, "go") {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let model_path = dir.join(format!("model-{id}.json"));
    let model: Value = serde_json::from_slice(&std::fs::read(model_path).unwrap()).unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    serve::http::report_proxy_addr(addr).unwrap();
    log_event(dir, id, &format!("ready {}", addr.port()));
    listener.set_nonblocking(true).unwrap();
    loop {
        check_stop(dir, id);
        if gate_exists(dir, id, "exit") {
            log_event(dir, id, "exit");
            std::process::exit(1);
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let model = model.clone();
                let id = id.to_string();
                let dir = dir.to_path_buf();
                std::thread::spawn(move || handle(stream, &id, &dir, &model));
            }
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    }
}

#[test]
#[ignore]
fn child() {
    let Ok(id) = std::env::var(FIXTURE_ID) else { return };
    let Some(dir) = std::env::var_os(FIXTURE_DIR) else { return };
    if std::env::var("LUNATIC_PROXY_CHILD").ok().as_deref() != Some("1") {
        return;
    }
    run_child(&id, Path::new(&dir));
}
