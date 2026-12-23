//! Live `lunatic-local serve --diarizer` test on Metal and CUDA. Needs COHERE_DIR (Cohere Transcribe 2.0 Full),
//! NEMOTRON_DIAR_DIR (model) and NEMOTRON_DIAR_REF (reference clips root with lisp2m/audio.wav); prints
//! `SKIP: <VAR> unset` and returns when one is unset.
#![cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]
use serde_json::Value;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn env_path(var: &str) -> Option<PathBuf> {
    let p = std::env::var_os(var).map(PathBuf::from);
    if p.is_none() {
        println!("SKIP: {var} unset");
    }
    p
}

/// A running server, killed when dropped (also when an assertion fails).
struct Server {
    child: Child,
    port: u16,
    log: PathBuf,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn start(asr: &Path, diarizer: Option<&Path>, log: PathBuf) -> Server {
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_lunatic-local"));
        cmd.arg("serve").arg(asr).args(["--host", "127.0.0.1", "--port", &port.to_string()]);
        if let Some(d) = diarizer {
            cmd.arg("--diarizer").arg(d);
        }
        let err = std::fs::File::create(&log).unwrap();
        let child = cmd.stdout(Stdio::null()).stderr(err).spawn().unwrap();
        let mut s = Server { child, port, log };
        let t0 = Instant::now();
        loop {
            if let Ok(Some(status)) = s.child.try_wait() {
                panic!("server exited {status}: {}", s.log_text());
            }
            if let Ok((200, _)) = s.request("GET /health HTTP/1.1\r\nHost: x\r\n\r\n".as_bytes()) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(600), "server not ready: {}", s.log_text());
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    fn log_text(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    fn request(&self, raw: &[u8]) -> std::io::Result<(u16, String)> {
        let mut s = TcpStream::connect(("127.0.0.1", self.port))?;
        s.write_all(raw)?;
        let mut out = Vec::new();
        s.read_to_end(&mut out)?;
        let text = String::from_utf8_lossy(&out).into_owned();
        let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
        Ok((status, body.to_string()))
    }

    /// POST the audio as multipart `file` plus `fields` to /v1/audio/transcriptions.
    fn transcribe(&self, audio: &[u8], fields: &[(&str, &str)]) -> (u16, String) {
        let b = "lunaticDiarBoundary7MA4YWxk";
        let mut body = Vec::new();
        for (k, v) in fields {
            body.extend_from_slice(format!("--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
        }
        body.extend_from_slice(
            format!("--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(audio);
        body.extend_from_slice(format!("\r\n--{b}--\r\n").as_bytes());
        let mut raw = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary={b}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(&body);
        self.request(&raw).unwrap()
    }
}

fn json(body: &str) -> Value {
    serde_json::from_str(body).unwrap_or_else(|e| panic!("not JSON ({e}): {body}"))
}

/// The response with the timing fields removed: the only bytes allowed to differ between runs.
fn masked(body: &str) -> Value {
    let mut v = json(body);
    if let Some(u) = v.get_mut("usage").and_then(Value::as_object_mut) {
        for k in ["elapsed_ms", "rtfx", "mel_ms", "enc_ms", "dec_ms"] {
            u.remove(k);
        }
    }
    v
}

#[test]
fn serve_labels_words_and_keeps_plain_requests_unchanged() {
    let (Some(asr), Some(diar), Some(reference)) =
        (env_path("COHERE_DIR"), env_path("NEMOTRON_DIAR_DIR"), env_path("NEMOTRON_DIAR_REF"))
    else {
        return;
    };
    let wav = reference.join("lisp2m/audio.wav");
    if !lunatic_asr::is_diarizer_dir(&diar) || !wav.is_file() || !asr.join("config.json").is_file() {
        println!("SKIP: need ASR model {}, diarizer {} and audio {}", asr.display(), diar.display(), wav.display());
        return;
    }
    let audio = std::fs::read(&wav).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let with = Server::start(&asr, Some(&diar), tmp.path().join("with.log"));
    let without = Server::start(&asr, None, tmp.path().join("without.log"));

    // diarized_json: OpenAI's shape, every word labelled, two speakers taking turns.
    let (status, body) = with.transcribe(&audio, &[("response_format", "diarized_json"), ("model", "gpt-4o-transcribe-diarize")]);
    assert_eq!(status, 200, "{body}");
    let v = json(&body);
    println!("diarized_json excerpt: {}", &body[..body.len().min(1200)]);
    assert_eq!(v["task"], "transcribe");
    assert_eq!(v["usage"]["type"], "duration");
    assert_eq!(v["speakers"].as_u64(), Some(2), "{body}");
    let words = v["words"].as_array().unwrap();
    assert!(!words.is_empty());
    for w in words {
        let s = w["speaker"].as_str().unwrap_or_else(|| panic!("word without speaker: {w}"));
        assert!(s == "A" || s == "B", "{w}");
    }
    let segs = v["segments"].as_array().unwrap();
    let mut changes = 0;
    for (i, s) in segs.iter().enumerate() {
        assert_eq!(s["id"].as_str().unwrap(), format!("seg_{i}"));
        assert_eq!(s["type"], "transcript.text.segment");
        if i > 0 && s["speaker"] != segs[i - 1]["speaker"] {
            changes += 1;
        }
    }
    // The Transformers reference for this clip changes speaker A -> B -> A -> B; the turns must too.
    let ref_segs: Value = serde_json::from_str(&std::fs::read_to_string(reference.join("lisp2m/segments.json")).unwrap()).unwrap();
    let ref_speakers: Vec<u64> = ref_segs["segments"].as_array().unwrap().iter().map(|s| s["speaker"].as_u64().unwrap()).collect();
    let ref_changes = ref_speakers.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(ref_changes >= 3, "reference has only {ref_changes} speaker changes");
    assert_eq!(changes, ref_changes, "{} segments: {body}", segs.len());

    // Two diarised verbose_json requests at once: both succeed (they queue on the one lock).
    let fields = [("response_format", "verbose_json"), ("diarize", "true")];
    let (a, b) = std::thread::scope(|sc| {
        let ha = sc.spawn(|| with.transcribe(&audio, &fields));
        let hb = sc.spawn(|| with.transcribe(&audio, &fields));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    for (status, body) in [&a, &b] {
        assert_eq!(*status, 200, "{body}");
        let v = json(body);
        assert_eq!(v["speakers"].as_u64(), Some(2), "{body}");
        assert!(v["usage"]["diar_ms"].as_f64().unwrap() > 0.0);
        assert!(v["words"].as_array().unwrap().iter().all(|w| w["speaker"].is_string()));
    }

    // Plain requests to `serve --diarizer` match a server started without it, timing aside.
    for fmt in ["verbose_json", "json"] {
        let (s1, b1) = with.transcribe(&audio, &[("response_format", fmt)]);
        let (s2, b2) = without.transcribe(&audio, &[("response_format", fmt)]);
        assert_eq!((s1, s2), (200, 200), "{b1}\n{b2}");
        assert_eq!(masked(&b1), masked(&b2), "{fmt} differs");
        assert!(json(&b1).get("speakers").is_none());
    }

    // A diarised request to the server without --diarizer: 400 naming the flag, and one log line.
    let (status, body) = without.transcribe(&audio, &[("response_format", "diarized_json"), ("model", "gpt-4o-transcribe-diarize")]);
    assert_eq!(status, 400, "{body}");
    assert!(json(&body)["error"]["message"].as_str().unwrap().contains("--diarizer"), "{body}");
    let (status, _) = without.transcribe(&audio, &[("response_format", "verbose_json"), ("diarize", "1")]);
    assert_eq!(status, 400);
    let log = without.log_text();
    let refused: Vec<&str> = log.lines().filter(|l| l.starts_with("asr: refused diarised request:")).collect();
    println!("refusal log lines:\n{}", refused.join("\n"));
    assert_eq!(refused.len(), 2, "{log}");
    assert!(refused[0].contains("request_model=gpt-4o-transcribe-diarize ") && refused[0].contains("family=cohere_asr_v2"), "{}", refused[0]);
    assert!(refused[1].contains("request_model=- "), "{}", refused[1]);
    assert!(!with.log_text().contains("refused"), "{}", with.log_text());
}
