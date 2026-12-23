//! Contract and lifecycle tests for `lunatic-local proxy` using the real binary.
#![cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]

use serde_json::Value;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_lunatic-local");

fn request(addr: SocketAddr, target: &str) -> std::io::Result<(u16, Value)> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    write!(
        stream,
        "GET {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    )?;
    let mut out = Vec::new();
    stream.read_to_end(&mut out)?;
    let text = String::from_utf8_lossy(&out);
    let (head, body) = text.split_once("\r\n\r\n").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "response has no header terminator")
    })?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "response has no status"))?;
    let body = serde_json::from_str(body)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok((status, body))
}

fn free_port() -> u16 {
    TcpListener::bind(("127.0.0.1", 0)).unwrap().local_addr().unwrap().port()
}

/// Config-only Cohere ASR checkpoint; `lazy_start_and_shutdown` must never need its weights.
fn write_config(root: &Path, port: u16) -> PathBuf {
    let model = root.join("models/cohere");
    std::fs::create_dir_all(&model).unwrap();
    std::fs::write(model.join("config.json"), r#"{"model_type":"cohere_asr_v2"}"#).unwrap();
    std::fs::create_dir_all(root.join("work")).unwrap();
    let config = root.join("models.yaml");
    std::fs::write(
        &config,
        format!(
            "host: 127.0.0.1\nport: {port}\nwait_timeout_s: 20\nmodels:\n  cohere:\n    path: ./models/cohere\ngroups:\n  audio:\n    models: [cohere]\n"
        ),
    )
    .unwrap();
    config
}

/// A running proxy process, killed and reaped on drop (including assertion failures).
struct Proxy {
    child: Child,
    port: u16,
    log: PathBuf,
}

impl Drop for Proxy {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Proxy {
    fn start(config: &Path, cwd: &Path, port: u16, log: PathBuf) -> Proxy {
        let err = std::fs::File::create(&log).unwrap();
        let child = Command::new(BIN)
            .current_dir(cwd)
            .arg("proxy")
            .arg(config)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::from(err))
            .spawn()
            .unwrap();
        Proxy { child, port, log }
    }

    fn addr(&self) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], self.port))
    }

    fn log_text(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    fn wait_ready(&mut self) {
        let started = Instant::now();
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                panic!("proxy exited {status} before ready: {}", self.log_text());
            }
            if let Ok((200, health)) = request(self.addr(), "/health") {
                if health["status"] == "ok" {
                    return;
                }
            }
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "proxy not ready: {}",
                self.log_text()
            );
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    fn signal_and_wait(&mut self, signal: i32) -> ExitStatus {
        let pid = self.child.id();
        assert_eq!(unsafe { libc::kill(pid as i32, signal) }, 0);
        let started = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "proxy did not exit after signal {signal}: {}",
                self.log_text()
            );
            std::thread::sleep(Duration::from_millis(25));
        }
    }
}

#[test]
fn cli_contract() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    let help = Command::new(BIN).args(["proxy", "--help"]).output().unwrap();
    assert!(help.status.success());
    let help = String::from_utf8_lossy(&help.stdout);
    assert!(help.contains("--example-config") && help.contains("--check"), "{help}");
    assert!(help.contains("wait_timeout_s"), "{help}");

    let guide = Command::new(BIN).arg("quickstart").output().unwrap();
    assert!(guide.status.success());
    let guide = String::from_utf8_lossy(&guide.stdout);
    assert!(guide.contains("proxy --example-config"), "{guide}");
    assert!(guide.contains("wait_timeout_s"), "{guide}");

    // Annotated sample YAML goes to stdout and writes no files.
    let work = root.join("work");
    std::fs::create_dir_all(&work).unwrap();
    let example = Command::new(BIN)
        .current_dir(&work)
        .args(["proxy", "--example-config"])
        .output()
        .unwrap();
    assert!(example.status.success(), "{}", String::from_utf8_lossy(&example.stderr));
    assert_eq!(example.stdout, lunatic_local::proxy::EXAMPLE.as_bytes());
    assert!(std::fs::read_dir(&work).unwrap().next().is_none(), "--example-config wrote files");

    // --check resolves relative config and model paths from a different cwd while the
    // configured public port is already occupied: it validates without binding.
    let occupied = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = occupied.local_addr().unwrap().port();
    write_config(root, port);
    let check = Command::new(BIN)
        .current_dir(&work)
        .args(["proxy", "../models.yaml", "--check"])
        .output()
        .unwrap();
    assert!(check.status.success(), "{}", String::from_utf8_lossy(&check.stderr));
    let report = String::from_utf8_lossy(&check.stdout);
    assert!(report.contains("bind 127.0.0.1:") && report.contains("cohere"), "{report}");
    drop(occupied);

    // Invalid configuration reports the offending ID; malformed invocation is a usage error.
    let invalid_yaml = root.join("invalid.yaml");
    std::fs::write(
        &invalid_yaml,
        format!(
            "host: 127.0.0.1\nport: {port}\nmodels:\n  cohere:\n    path: ./models/cohere\ngroups:\n  audio:\n    models: [cohere, ghost]\n"
        ),
    )
    .unwrap();
    let invalid = Command::new(BIN)
        .current_dir(&work)
        .args(["proxy", "../invalid.yaml", "--check"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    let stderr = String::from_utf8_lossy(&invalid.stderr);
    assert!(stderr.contains("ghost"), "{stderr}");
    let usage = Command::new(BIN).arg("proxy").output().unwrap();
    assert!(!usage.status.success());
    let missing = Command::new(BIN).args(["proxy", "--check"]).output().unwrap();
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("usage:"),
        "{}",
        String::from_utf8_lossy(&missing.stderr)
    );
}

#[test]
fn lazy_start_and_shutdown() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let work = root.join("work");
    for signal in [libc::SIGINT, libc::SIGTERM] {
        let port = free_port();
        write_config(root, port);
        let log = root.join(format!("proxy-{signal}.log"));
        let mut proxy = Proxy::start(Path::new("../models.yaml"), &work, port, log);

        proxy.wait_ready();
        let (status, health) = request(proxy.addr(), "/health").unwrap();
        assert_eq!(status, 200);
        assert_eq!(health["status"], "ok");
        let (status, models) = request(proxy.addr(), "/v1/models").unwrap();
        assert_eq!(status, 200);
        assert_eq!(models["data"][0]["id"], "cohere");
        assert_eq!(models["data"][0]["status"]["value"], "unloaded");
        assert!(
            models["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|model| model["status"]["value"] == "unloaded"),
            "GET must not start lazy models: {models}"
        );

        let exit = proxy.signal_and_wait(signal);
        let log_text = proxy.log_text();
        assert!(exit.success(), "exit {exit}: {log_text}");
        let name = if signal == libc::SIGINT { "SIGINT" } else { "SIGTERM" };
        assert!(log_text.contains(&format!("received {name}")), "{log_text}");
        assert!(log_text.contains("stopped after"), "{log_text}");
        let released = TcpListener::bind(("127.0.0.1", port));
        assert!(released.is_ok(), "port was not released: {:?}", released.err());
        drop(released);
        drop(proxy);
    }
}
