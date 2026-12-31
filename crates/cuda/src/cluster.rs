//! Two-node cluster TCP control plane, SSH worker auto-launcher, and worker entrypoint.
//!
//! Rank 0 (`lunatic-local serve --peer <host[:port]>`) drives Rank 1 (`lunatic-local worker`)
//! over a length-prefixed JSON+binary TCP stream while high-frequency GPU collectives and
//! per-token speculative sync travel over RoCEv2 RDMA (`rdma.rs`, `rdma_proxy.rs`).

use crate::rdma_proxy::RdmaRingHandshake;
use anyhow::{bail, ensure, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Wire protocol version checked on every cluster handshake before any GPU memory is allocated.
pub const CLUSTER_PROTOCOL_VERSION: u32 = 1;
/// Hard upper bound on JSON frame payload size (16 MiB).
pub const MAX_JSON_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Hard upper bound on binary blob payload size (256 MiB).
pub const MAX_BLOB_FRAME_BYTES: usize = 256 * 1024 * 1024;
/// Stdout readiness sentinel printed by `lunatic-local worker` after binding its TCP port.
pub const WORKER_READY_PREFIX: &str = "LUNATIC_WORKER_READY ";
/// Default timeout waiting for SSH-launched worker readiness.
pub const DEFAULT_SSH_READY_TIMEOUT: Duration = Duration::from_secs(15);
/// Default synchronous teardown budget for reaping a remote/child worker on `Drop`.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Typed error marking a lost cluster peer / severed control TCP or RDMA link.
///
/// Recognized by [`is_cluster_peer_lost`] so `serve` exits non-zero (matching `exit_if_device_lost`)
/// instead of staying up with a wedged peer.
#[derive(Debug, Clone)]
pub struct ClusterPeerLost(pub String);

impl fmt::Display for ClusterPeerLost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cluster peer lost: {}", self.0)
    }
}

impl std::error::Error for ClusterPeerLost {}

/// Returns `true` if `err` indicates that the remote cluster peer or RDMA transport was lost.
pub fn is_cluster_peer_lost(err: &anyhow::Error) -> bool {
    if err.chain().any(|cause| cause.is::<ClusterPeerLost>()) {
        return true;
    }
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("cluster peer lost")
        || msg.contains("rdma peer lost")
        || msg.contains("rdma proxy aborted")
        || msg.contains("rdma aborted")
        || msg.contains("rdmamailbox aborted")
        || msg.contains("rdma proxy cq error")
        || msg.contains("rdma completion error")
        || msg.contains("rdma wc error")
        || msg.contains("rdma cq wait timed out")
}

fn map_conn_io_err(ctx: &str, e: std::io::Error) -> anyhow::Error {
    use std::io::ErrorKind::*;
    match e.kind() {
        UnexpectedEof | BrokenPipe | ConnectionReset | ConnectionAborted | NotConnected
        | TimedOut | WouldBlock => anyhow::Error::new(ClusterPeerLost(format!("{ctx}: {e}"))),
        _ => anyhow::anyhow!("{ctx}: {e}"),
    }
}

/// Returns the binary ABI/kernel fingerprint validated during cluster handshake.
///
/// Combines the crate version with a SHA-256 digest of the `tp_comm` cubin (preferring `sm_121a`
/// when present so single-arch and multi-arch builds from the same source agree, while any
/// version or `tp_comm.cu` ABI drift fails fast before loading weights).
pub fn build_fingerprint() -> String {
    if let Some(h) = option_env!("LUNATIC_CUBIN_HASH") {
        if !h.is_empty() {
            return format!("{}-{h}", env!("CARGO_PKG_VERSION"));
        }
    }
    let mut hasher = Sha256::new();
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update(b"\0");
    let tp_comm_bytes: Option<&[u8]> = crate::CUBIN_TABLES
        .iter()
        .find(|(arch, _)| *arch == "sm_121a")
        .or_else(|| crate::CUBIN_TABLES.first())
        .and_then(|(_, tbl)| tbl.iter().find(|(name, _)| *name == "tp_comm").map(|(_, b)| *b))
        .or_else(|| {
            crate::CUBINS
                .iter()
                .find(|(name, _)| *name == "tp_comm")
                .map(|(_, b)| *b)
        });
    if let Some(bytes) = tp_comm_bytes {
        hasher.update(b"tp_comm\0");
        hasher.update(bytes);
    } else {
        hasher.update(crate::BUILD_SM.as_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(16);
    for b in &digest[..8] {
        hex.push_str(&format!("{b:02x}"));
    }
    format!("{}-{hex}", env!("CARGO_PKG_VERSION"))
}

/// How Rank 0 reaches Rank 1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PeerSpec {
    /// Auto-launch `lunatic-local worker --listen 0.0.0.0:0 --oneshot` over passwordless SSH.
    Ssh { host: String },
    /// Connect directly to an already-running `lunatic-local worker --listen <addr>`.
    Direct { addr: String },
}

impl PeerSpec {
    /// Parses `--peer <host[:port]>` into [`PeerSpec::Ssh`] (no port) or [`PeerSpec::Direct`] (host:port).
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim();
        ensure!(!s.is_empty(), "empty --peer specification");
        ensure!(
            !s.chars().any(char::is_whitespace),
            "invalid --peer '{s}': whitespace is not allowed"
        );
        ensure!(
            !s.starts_with('-'),
            "invalid --peer '{s}': host must not start with '-'"
        );

        // Bracketed IPv6 literal with port: `[::1]:29500`
        if let Some(rest) = s.strip_prefix('[') {
            let (inner, after) = rest
                .split_once(']')
                .ok_or_else(|| anyhow::anyhow!("invalid --peer '{s}': missing closing ']'"))?;
            ensure!(!inner.is_empty(), "invalid --peer '{s}': empty IPv6 address");
            if let Some(port_s) = after.strip_prefix(':') {
                let port: u16 = port_s
                    .parse()
                    .with_context(|| format!("invalid port in --peer '{s}'"))?;
                ensure!(port > 0, "invalid port 0 in --peer '{s}'");
                return Ok(Self::Direct {
                    addr: format!("[{inner}]:{port}"),
                });
            }
            ensure!(
                after.is_empty(),
                "invalid --peer '{s}': unexpected suffix '{after}'"
            );
            return Ok(Self::Ssh {
                host: inner.to_string(),
            });
        }

        // Bare IPv6 address without port: `fe80::1` -> SSH host.
        if s.parse::<std::net::Ipv6Addr>().is_ok() {
            return Ok(Self::Ssh {
                host: s.to_string(),
            });
        }

        // `host:port` -> Direct TCP endpoint.
        if let Some((host, port_s)) = s.split_once(':') {
            ensure!(!host.is_empty(), "invalid --peer '{s}': missing host before ':'");
            ensure!(
                !port_s.contains(':'),
                "invalid --peer '{s}': wrap IPv6 addresses with ports in brackets (e.g. [::1]:29500)"
            );
            let port: u16 = port_s
                .parse()
                .with_context(|| format!("invalid port in --peer '{s}'"))?;
            ensure!(port > 0, "invalid port 0 in --peer '{s}'");
            return Ok(Self::Direct {
                addr: format!("{host}:{port}"),
            });
        }

        Ok(Self::Ssh {
            host: s.to_string(),
        })
    }

    /// Hostname or IP without any `user@` prefix or `:port` suffix, suitable for TCP connect.
    pub fn tcp_host(&self) -> &str {
        match self {
            Self::Ssh { host } => host.rsplit_once('@').map_or(host.as_str(), |(_, h)| h),
            Self::Direct { addr } => {
                if let Some(rest) = addr.strip_prefix('[') {
                    rest.split_once(']').map_or(addr.as_str(), |(h, _)| h)
                } else {
                    addr.split_once(':').map_or(addr.as_str(), |(h, _)| h)
                }
            }
        }
    }

    /// Best-effort IPv4 hint for matching active RoCEv2 RDMA rail subnets.
    pub fn peer_ip_hint(&self) -> Option<String> {
        let host = self.tcp_host();
        if let Ok(ip) = host.parse::<IpAddr>() {
            return Some(ip.to_string());
        }
        format!("{host}:0")
            .to_socket_addrs()
            .ok()?
            .find_map(|sa| match sa.ip() {
                IpAddr::V4(v4) => Some(v4.to_string()),
                IpAddr::V6(_) => None,
            })
    }
}

/// Rank role in a 2-node cluster session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClusterRole {
    Rank0,
    Rank1,
}

/// Which CUDA `TP=2` engine family the worker should instantiate for a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClusterEngineKind {
    Qwen4Gguf,
    Qwen4Hf,
    Qwen35Gguf,
    Qwen35Hf,
    Flint,
    Inkling,
    NemoChonk,
    Glm5,
    GlimmerQ4k,
    GlimmerGeneral,
    NemotronH,
    Neutrino,
}

impl fmt::Display for ClusterEngineKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Qwen4Gguf => "Qwen4Gguf",
            Self::Qwen4Hf => "Qwen4Hf",
            Self::Qwen35Gguf => "Qwen35Gguf",
            Self::Qwen35Hf => "Qwen35Hf",
            Self::Flint => "Flint",
            Self::Inkling => "Inkling",
            Self::NemoChonk => "NemoChonk",
            Self::Glm5 => "Glm5",
            Self::GlimmerQ4k => "GlimmerQ4k",
            Self::GlimmerGeneral => "GlimmerGeneral",
            Self::NemotronH => "NemotronH",
            Self::Neutrino => "Neutrino",
        };
        f.write_str(s)
    }
}

/// Initial session handshake sent by Rank 0 and validated by Rank 1 before allocating GPU memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterHandshake {
    pub protocol_version: u32,
    pub build_fingerprint: String,
    pub engine_kind: ClusterEngineKind,
    pub model_path: String,
    pub draft_path: Option<String>,
    pub ple_path: Option<String>,
    pub ctx_len: usize,
    pub chunk: usize,
    pub n_draft: usize,
    pub opts_json: String,
}

impl ClusterHandshake {
    /// Builds a handshake populated with the local protocol version and build fingerprint.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine_kind: ClusterEngineKind,
        model_path: impl Into<String>,
        draft_path: Option<String>,
        ple_path: Option<String>,
        ctx_len: usize,
        chunk: usize,
        n_draft: usize,
        opts_json: impl Into<String>,
    ) -> Self {
        Self {
            protocol_version: CLUSTER_PROTOCOL_VERSION,
            build_fingerprint: build_fingerprint(),
            engine_kind,
            model_path: model_path.into(),
            draft_path,
            ple_path,
            ctx_len,
            chunk,
            n_draft,
            opts_json: opts_json.into(),
        }
    }
}

/// Worker reply to [`ClusterHandshake`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HandshakeReply {
    Ok,
    Err { message: String },
}

/// Generic control-plane commands exchanged between Rank 0 and Rank 1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClusterCmd {
    Ping,
    RdmaExchange(RdmaRingHandshake),
    Rpc { op: String, payload_json: String },
    Shutdown,
}

/// Generic control-plane acknowledgements returned by Rank 1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClusterAck {
    Pong,
    RdmaExchange(RdmaRingHandshake),
    Ok { payload_json: String },
    Err { message: String },
    ShutdownAck,
}

/// Length-prefixed JSON + binary TCP framing (`[u32_le json_len][u32_le blob_len][json][blob]`).
pub struct ClusterConn {
    stream: TcpStream,
}

impl ClusterConn {
    /// Wraps a connected [`TcpStream`] with `TCP_NODELAY` enabled.
    pub fn new(stream: TcpStream) -> Result<Self> {
        stream
            .set_nodelay(true)
            .context("ClusterConn: set_nodelay(true)")?;
        Ok(Self { stream })
    }

    pub fn peer_addr(&self) -> Result<SocketAddr> {
        self.stream.peer_addr().context("ClusterConn: peer_addr")
    }

    pub fn local_addr(&self) -> Result<SocketAddr> {
        self.stream.local_addr().context("ClusterConn: local_addr")
    }

    pub fn set_read_timeout(&self, dur: Option<Duration>) -> Result<()> {
        self.stream
            .set_read_timeout(dur)
            .context("ClusterConn: set_read_timeout")
    }

    pub fn set_write_timeout(&self, dur: Option<Duration>) -> Result<()> {
        self.stream
            .set_write_timeout(dur)
            .context("ClusterConn: set_write_timeout")
    }

    pub fn try_clone_stream(&self) -> Result<TcpStream> {
        self.stream
            .try_clone()
            .context("ClusterConn: try_clone_stream")
    }

    pub fn shutdown_both(&self) {
        let _ = self.stream.shutdown(Shutdown::Both);
    }

    /// Sends one framed message (`JSON` + optional raw binary `blob`).
    pub fn send_frame<T: Serialize>(&mut self, msg: &T, blob: &[u8]) -> Result<()> {
        let json = serde_json::to_vec(msg).context("ClusterConn: serialize frame JSON")?;
        ensure!(
            json.len() <= MAX_JSON_FRAME_BYTES,
            "ClusterConn: JSON frame too large ({} > {} bytes)",
            json.len(),
            MAX_JSON_FRAME_BYTES
        );
        ensure!(
            blob.len() <= MAX_BLOB_FRAME_BYTES,
            "ClusterConn: binary blob too large ({} > {} bytes)",
            blob.len(),
            MAX_BLOB_FRAME_BYTES
        );

        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(&(json.len() as u32).to_le_bytes());
        hdr[4..8].copy_from_slice(&(blob.len() as u32).to_le_bytes());

        self.stream
            .write_all(&hdr)
            .map_err(|e| map_conn_io_err("write frame header", e))?;
        if !json.is_empty() {
            self.stream
                .write_all(&json)
                .map_err(|e| map_conn_io_err("write frame json", e))?;
        }
        if !blob.is_empty() {
            self.stream
                .write_all(blob)
                .map_err(|e| map_conn_io_err("write frame blob", e))?;
        }
        self.stream
            .flush()
            .map_err(|e| map_conn_io_err("flush frame", e))?;
        Ok(())
    }

    /// Receives one framed message (`JSON` + raw binary `blob`).
    pub fn recv_frame<T: DeserializeOwned>(&mut self) -> Result<(T, Vec<u8>)> {
        let mut hdr = [0u8; 8];
        self.stream
            .read_exact(&mut hdr)
            .map_err(|e| map_conn_io_err("read frame header", e))?;
        let json_len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let blob_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;

        ensure!(
            json_len <= MAX_JSON_FRAME_BYTES,
            "ClusterConn: incoming JSON frame exceeds cap ({json_len} > {MAX_JSON_FRAME_BYTES} bytes)"
        );
        ensure!(
            blob_len <= MAX_BLOB_FRAME_BYTES,
            "ClusterConn: incoming blob exceeds cap ({blob_len} > {MAX_BLOB_FRAME_BYTES} bytes)"
        );

        let mut json_buf = vec![0u8; json_len];
        if json_len > 0 {
            self.stream
                .read_exact(&mut json_buf)
                .map_err(|e| map_conn_io_err("read frame json", e))?;
        }
        let mut blob_buf = vec![0u8; blob_len];
        if blob_len > 0 {
            self.stream
                .read_exact(&mut blob_buf)
                .map_err(|e| map_conn_io_err("read frame blob", e))?;
        }

        let msg = serde_json::from_slice(&json_buf).context("ClusterConn: decode frame JSON")?;
        Ok((msg, blob_buf))
    }
}

fn shell_escape_posix(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Supervised remote SSH (or local test) worker child process with synchronous reap.
pub struct SshWorkerChild {
    child: Child,
    stdin: Option<ChildStdin>,
    label: String,
    reaped: bool,
}

impl SshWorkerChild {
    /// Wraps an already-spawned worker child process.
    pub fn from_child(mut child: Child, label: impl Into<String>) -> Self {
        let stdin = child.stdin.take();
        Self {
            child,
            stdin,
            label: label.into(),
            reaped: false,
        }
    }

    /// Spawns `lunatic-local worker --listen 0.0.0.0:0 --oneshot` over passwordless SSH and
    /// waits up to `ready_timeout` for `LUNATIC_WORKER_READY <port>\n`.
    pub fn spawn(host: &str, ready_timeout: Duration) -> Result<(Self, u16)> {
        let remote_bin = match std::env::var("LUNATIC_PEER_BIN") {
            Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
            _ => std::env::current_exe()
                .context("resolve current executable path for remote SSH worker")?
                .to_string_lossy()
                .into_owned(),
        };
        let mut remote_cmd = format!(
            "{} worker --listen 0.0.0.0:0 --oneshot",
            shell_escape_posix(&remote_bin)
        );
        if let Ok(dev) = std::env::var("LUNATIC_PEER_DEVICE") {
            let dev = dev.trim();
            if !dev.is_empty() {
                let ord: usize = dev
                    .parse()
                    .with_context(|| format!("invalid LUNATIC_PEER_DEVICE '{dev}'"))?;
                remote_cmd.push_str(&format!(" --device {ord}"));
            }
        }

        let mut child = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=5",
                "-o",
                "ServerAliveCountMax=2",
                "--",
                host,
                &remote_cmd,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("spawn ssh worker on '{host}'"))?;

        let stderr_tail: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        if let Some(stderr) = child.stderr.take() {
            let tail = stderr_tail.clone();
            let prefix = host.to_string();
            let _ = thread::Builder::new()
                .name(format!("ssh-peer-stderr-{prefix}"))
                .spawn(move || {
                    let reader = BufReader::new(stderr);
                    for line in reader.lines().map_while(std::result::Result::ok) {
                        eprintln!("[peer:{prefix}] {line}");
                        if let Ok(mut buf) = tail.lock() {
                            if buf.len() >= 16 {
                                buf.remove(0);
                            }
                            buf.push(line);
                        }
                    }
                });
        }

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("ssh worker stdout unavailable"))?;
        let (tx, rx) = mpsc::channel::<Result<u16>>();
        let host_label = host.to_string();
        let _ = thread::Builder::new()
            .name(format!("ssh-peer-stdout-{host_label}"))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => {
                            let _ = tx.send(Err(anyhow::anyhow!(
                                "ssh worker on '{host_label}' exited before printing {WORKER_READY_PREFIX}<port>"
                            )));
                            return;
                        }
                        Ok(_) => {
                            let trimmed = line.trim();
                            if let Some(rest) = trimmed.strip_prefix(WORKER_READY_PREFIX) {
                                match rest.trim().parse::<u16>() {
                                    Ok(port) if port > 0 => {
                                        let _ = tx.send(Ok(port));
                                        // Drain any remaining stdout silently so the child never hits SIGPIPE.
                                        let mut sink = [0u8; 512];
                                        while matches!(reader.read(&mut sink), Ok(n) if n > 0) {}
                                        return;
                                    }
                                    _ => {
                                        let _ = tx.send(Err(anyhow::anyhow!(
                                            "malformed worker readiness line from '{host_label}': {trimmed:?}"
                                        )));
                                        return;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let _ = tx.send(Err(anyhow::anyhow!(
                                "failed reading ssh worker stdout from '{host_label}': {e}"
                            )));
                            return;
                        }
                    }
                }
            });

        let mut wrapper = Self::from_child(child, host);
        match rx.recv_timeout(ready_timeout) {
            Ok(Ok(port)) => Ok((wrapper, port)),
            Ok(Err(e)) => {
                wrapper.wait_or_kill(Duration::from_secs(1));
                let tail_msg = format_stderr_tail(&stderr_tail);
                Err(anyhow::anyhow!("{e}{tail_msg}"))
            }
            Err(_) => {
                wrapper.wait_or_kill(Duration::from_secs(1));
                let tail_msg = format_stderr_tail(&stderr_tail);
                bail!(
                    "timed out after {}s waiting for SSH worker readiness on '{host}'{tail_msg}",
                    ready_timeout.as_secs()
                );
            }
        }
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Closes stdin and waits up to `timeout` for exit, then sends `SIGKILL` and reaps.
    pub fn wait_or_kill(&mut self, timeout: Duration) {
        if self.reaped {
            return;
        }
        // Dropping stdin closes the SSH pipe and triggers the remote worker's stdin-EOF watcher.
        drop(self.stdin.take());

        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => {
                    self.reaped = true;
                    return;
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => {
                    self.reaped = true;
                    return;
                }
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.reaped = true;
    }
}

impl Drop for SshWorkerChild {
    fn drop(&mut self) {
        self.wait_or_kill(DEFAULT_SHUTDOWN_TIMEOUT);
    }
}

fn format_stderr_tail(tail: &Arc<Mutex<Vec<String>>>) -> String {
    if let Ok(lines) = tail.lock() {
        if !lines.is_empty() {
            return format!("\npeer stderr:\n  {}", lines.join("\n  "));
        }
    }
    String::new()
}

fn connect_tcp_with_retry(addr: &str, total_timeout: Duration) -> Result<TcpStream> {
    let deadline = Instant::now() + total_timeout;
    let mut last_err: Option<std::io::Error> = None;
    let addrs: Vec<SocketAddr> = addr
        .to_socket_addrs()
        .with_context(|| format!("resolve cluster peer address '{addr}'"))?
        .collect();
    ensure!(!addrs.is_empty(), "could not resolve cluster peer address '{addr}'");

    loop {
        let now = Instant::now();
        let rem = deadline.saturating_duration_since(now);
        let step_timeout = rem.min(Duration::from_secs(2)).max(Duration::from_millis(100));
        for &sa in &addrs {
            match TcpStream::connect_timeout(&sa, step_timeout) {
                Ok(s) => return Ok(s),
                Err(e) => last_err = Some(e),
            }
        }
        if Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
    let e = last_err.map_or_else(|| "timeout".to_string(), |e| e.to_string());
    bail!("failed to connect to cluster worker at '{addr}': {e}")
}

/// Active cluster session state owned by Rank 0 (`serve` / `perf_*`).
pub struct ClusterMaster {
    conn: ClusterConn,
    ssh_child: Option<SshWorkerChild>,
    peer: PeerSpec,
    shut_down: bool,
}

/// Type alias matching the design spec terminology (`ClusterSession` on Rank 0).
pub type ClusterSession = ClusterMaster;

impl ClusterMaster {
    /// Connects to an existing worker (`Direct`) or spawns one over SSH (`Ssh`), then completes
    /// [`ClusterHandshake`] validation before returning.
    pub fn connect_or_spawn(peer: &PeerSpec, hs: &ClusterHandshake) -> Result<Self> {
        let (mut ssh_child, addr) = match peer {
            PeerSpec::Direct { addr } => (None, addr.clone()),
            PeerSpec::Ssh { host } => {
                let (child, port) = SshWorkerChild::spawn(host, DEFAULT_SSH_READY_TIMEOUT)?;
                let tcp_host = peer.tcp_host();
                let addr = if tcp_host.contains(':') && !tcp_host.starts_with('[') {
                    format!("[{tcp_host}]:{port}")
                } else {
                    format!("{tcp_host}:{port}")
                };
                (Some(child), addr)
            }
        };

        let stream = match connect_tcp_with_retry(&addr, Duration::from_secs(10)) {
            Ok(s) => s,
            Err(e) => {
                if let Some(ref mut c) = ssh_child {
                    c.wait_or_kill(Duration::from_secs(2));
                }
                return Err(e);
            }
        };
        let conn = ClusterConn::new(stream)?;
        Self::finish_handshake(conn, ssh_child, peer.clone(), hs)
    }

    /// Connects to a loopback/direct worker backed by a caller-spawned [`Child`] process so
    /// [`shutdown_sync`](Self::shutdown_sync) and [`Drop`] synchronously reap it.
    pub fn connect_with_child(
        addr: &str,
        child: Child,
        hs: &ClusterHandshake,
    ) -> Result<Self> {
        let mut child_wrap = SshWorkerChild::from_child(child, addr);
        let stream = match connect_tcp_with_retry(addr, Duration::from_secs(10)) {
            Ok(s) => s,
            Err(e) => {
                child_wrap.wait_or_kill(Duration::from_secs(2));
                return Err(e);
            }
        };
        let conn = ClusterConn::new(stream)?;
        let peer = PeerSpec::Direct {
            addr: addr.to_string(),
        };
        Self::finish_handshake(conn, Some(child_wrap), peer, hs)
    }

    fn handshake_timeouts() -> (Duration, Duration) {
        if let Some(ms) = std::env::var("LUNATIC_CLUSTER_HANDSHAKE_TIMEOUT_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
        {
            let d = Duration::from_millis(ms);
            return (d, d);
        }
        (Duration::from_secs(15), Duration::from_secs(30))
    }

    fn finish_handshake(
        mut conn: ClusterConn,
        mut ssh_child: Option<SshWorkerChild>,
        peer: PeerSpec,
        hs: &ClusterHandshake,
    ) -> Result<Self> {
        let (write_timeout, read_timeout) = Self::handshake_timeouts();
        if let Err(e) = conn
            .set_write_timeout(Some(write_timeout))
            .and_then(|()| conn.set_read_timeout(Some(read_timeout)))
        {
            if let Some(ref mut c) = ssh_child {
                c.wait_or_kill(Duration::from_secs(2));
            }
            return Err(e).context("configure cluster handshake socket timeouts");
        }
        if let Err(e) = conn.send_frame(hs, &[]) {
            if let Some(ref mut c) = ssh_child {
                c.wait_or_kill(Duration::from_secs(2));
            }
            return Err(e).context("send cluster handshake");
        }
        let reply = match conn.recv_frame::<HandshakeReply>() {
            Ok((r, _)) => r,
            Err(e) => {
                if let Some(ref mut c) = ssh_child {
                    c.wait_or_kill(Duration::from_secs(2));
                }
                return Err(e).context("receive cluster handshake reply");
            }
        };
        match reply {
            HandshakeReply::Ok => {
                if let Err(e) = conn
                    .set_write_timeout(None)
                    .and_then(|()| conn.set_read_timeout(None))
                {
                    conn.shutdown_both();
                    if let Some(ref mut c) = ssh_child {
                        c.wait_or_kill(Duration::from_secs(2));
                    }
                    return Err(e).context("clear cluster handshake socket timeouts");
                }
                Ok(Self {
                    conn,
                    ssh_child,
                    peer,
                    shut_down: false,
                })
            }
            HandshakeReply::Err { message } => {
                conn.shutdown_both();
                if let Some(ref mut c) = ssh_child {
                    c.wait_or_kill(Duration::from_secs(2));
                }
                bail!("cluster worker rejected handshake: {message}");
            }
        }
    }

    /// Exchanges dual-rail RoCEv2 RDMA ring QP/MR metadata with Rank 1 over the control stream.
    pub fn exchange_rdma(&mut self, local: RdmaRingHandshake) -> Result<RdmaRingHandshake> {
        self.conn
            .send_frame(&ClusterCmd::RdmaExchange(local), &[])
            .context("send RDMA ring handshake to cluster peer")?;
        let (ack, _): (ClusterAck, Vec<u8>) = self
            .conn
            .recv_frame()
            .context("receive RDMA ring handshake from cluster peer")?;
        match ack {
            ClusterAck::RdmaExchange(peer_hs) => Ok(peer_hs),
            ClusterAck::Err { message } => {
                bail!("cluster peer RDMA exchange failed: {message}")
            }
            other => bail!("unexpected cluster RDMA exchange reply: {other:?}"),
        }
    }

    pub fn conn_mut(&mut self) -> &mut ClusterConn {
        &mut self.conn
    }

    pub fn peer(&self) -> &PeerSpec {
        &self.peer
    }

    pub fn child_pid(&self) -> Option<u32> {
        self.ssh_child.as_ref().map(SshWorkerChild::pid)
    }

    /// Synchronously requests remote worker shutdown, awaits confirmation/EOF, and reaps any
    /// supervised SSH/child process within `timeout` (sending `SIGKILL` if the timeout expires).
    pub fn shutdown_sync(&mut self, timeout: Duration) {
        if self.shut_down {
            return;
        }
        self.shut_down = true;
        let deadline = Instant::now() + timeout;

        let _ = self
            .conn
            .set_write_timeout(Some(timeout.min(Duration::from_secs(2))));
        if self.conn.send_frame(&ClusterCmd::Shutdown, &[]).is_ok() {
            let rem = deadline.saturating_duration_since(Instant::now());
            if !rem.is_zero() {
                let _ = self
                    .conn
                    .set_read_timeout(Some(rem.min(Duration::from_secs(2))));
                // Wait for explicit ShutdownAck or clean EOF.
                let _ = self.conn.recv_frame::<ClusterAck>();
            }
        }
        self.conn.shutdown_both();

        if let Some(ref mut child) = self.ssh_child {
            let rem = deadline.saturating_duration_since(Instant::now());
            child.wait_or_kill(rem);
        }
    }
}

impl Drop for ClusterMaster {
    fn drop(&mut self) {
        self.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
    }
}

/// Validates a [`ClusterHandshake`] on Rank 1 before allocating any GPU memory.
pub fn validate_handshake(hs: &ClusterHandshake) -> Result<()> {
    if hs.protocol_version != CLUSTER_PROTOCOL_VERSION {
        bail!(
            "protocol version mismatch: local={} peer={}",
            CLUSTER_PROTOCOL_VERSION,
            hs.protocol_version
        );
    }
    let local_fp = build_fingerprint();
    if hs.build_fingerprint != local_fp {
        bail!(
            "build fingerprint mismatch: local={local_fp} peer={} (rebuild/sync lunatic-local on both nodes)",
            hs.build_fingerprint
        );
    }
    if hs.model_path.trim().is_empty() || !Path::new(&hs.model_path).exists() {
        bail!("model path not found on peer: {}", hs.model_path);
    }
    if let Some(ref dp) = hs.draft_path {
        if !Path::new(dp).exists() {
            bail!("draft path not found on peer: {dp}");
        }
    }
    if let Some(ref pp) = hs.ple_path {
        if !Path::new(pp).exists() {
            bail!("PLE path not found on peer: {pp}");
        }
    }
    Ok(())
}

/// Runs the worker accept loop on an already-bound [`TcpListener`].
///
/// Validates [`ClusterHandshake`] before invoking `dispatch` so protocol/version drift or missing
/// model/draft/PLE files fail fast with zero GPU allocation.
pub fn run_worker_with_listener(
    listener: TcpListener,
    oneshot: bool,
    device: usize,
    mut dispatch: impl FnMut(ClusterHandshake, ClusterConn) -> Result<()>,
) -> Result<()> {
    let _ = device;
    loop {
        let (stream, peer_addr) = listener.accept().context("worker accept TCP connection")?;
        let mut conn = match ClusterConn::new(stream) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("lunatic-local worker: connection setup from {peer_addr} failed: {e:#}");
                if oneshot {
                    return Err(e);
                }
                continue;
            }
        };

        let (hs, _blob) = match conn.recv_frame::<ClusterHandshake>() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("lunatic-local worker: failed reading handshake from {peer_addr}: {e:#}");
                if oneshot {
                    return Err(e);
                }
                continue;
            }
        };

        if let Err(e) = validate_handshake(&hs) {
            let msg = format!("{e:#}");
            let _ = conn.send_frame(&HandshakeReply::Err { message: msg }, &[]);
            conn.shutdown_both();
            if oneshot {
                return Err(e);
            }
            continue;
        }

        if let Err(e) = conn.send_frame(&HandshakeReply::Ok, &[]) {
            eprintln!("lunatic-local worker: failed sending handshake Ok to {peer_addr}: {e:#}");
            if oneshot {
                return Err(e);
            }
            continue;
        }

        let res = dispatch(hs, conn);
        if oneshot {
            return res;
        }
        if let Err(e) = res {
            eprintln!("lunatic-local worker: session from {peer_addr} ended with error: {e:#}");
        }
    }
}

/// Binds `listen`, emits `LUNATIC_WORKER_READY <port>\n` on stdout, and runs the worker loop.
pub fn run_worker(
    listen: &str,
    oneshot: bool,
    device: usize,
    dispatch: impl FnMut(ClusterHandshake, ClusterConn) -> Result<()>,
) -> Result<()> {
    let listener =
        TcpListener::bind(listen).with_context(|| format!("worker failed to bind '{listen}'"))?;
    let local = listener.local_addr().context("worker local_addr")?;
    println!("{WORKER_READY_PREFIX}{}", local.port());
    std::io::stdout()
        .flush()
        .context("flush worker readiness line")?;
    eprintln!(
        "lunatic-local worker: listening on {local} (device={device}, oneshot={oneshot}, fp={})",
        build_fingerprint()
    );
    run_worker_with_listener(listener, oneshot, device, dispatch)
}

/// Spawns a tiny background thread that exits the worker process if `stdin` hits EOF (e.g., when
/// the SSH tunnel from Rank 0 drops unexpectedly), ensuring GB10 UMA is released promptly.
///
/// Only invoked by the CLI `lunatic-local worker --oneshot` entrypoint (never inside in-process
/// library tests).
pub fn spawn_stdin_eof_watcher() {
    let _ = thread::Builder::new()
        .name("cluster-stdin-eof".to_string())
        .spawn(|| {
            let mut stdin = std::io::stdin().lock();
            let mut buf = [0u8; 64];
            loop {
                match stdin.read(&mut buf) {
                    Ok(0) | Err(_) => {
                        // Brief grace window so a concurrent clean `Shutdown` RPC finishes first.
                        thread::sleep(Duration::from_millis(200));
                        eprintln!("lunatic-local worker: stdin closed (SSH peer disconnected); exiting");
                        std::process::exit(0);
                    }
                    Ok(_) => {}
                }
            }
        });
}

/// Default worker session loop used until Tasks 4–8 wire concrete Rank 1 engine runners.
///
/// Answers [`ClusterCmd::Ping`] and [`ClusterCmd::Shutdown`] cleanly, and returns a clear error
/// for any engine-specific RDMA/RPC command naming the unwired [`ClusterEngineKind`].
pub fn unwired_worker_dispatch(hs: ClusterHandshake, conn: &mut ClusterConn) -> Result<()> {
    loop {
        let (cmd, _blob): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
        match cmd {
            ClusterCmd::Ping => {
                conn.send_frame(&ClusterAck::Pong, &[])?;
            }
            ClusterCmd::Shutdown => {
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                conn.shutdown_both();
                return Ok(());
            }
            ClusterCmd::RdmaExchange(_) | ClusterCmd::Rpc { .. } => {
                let msg = format!(
                    "engine kind {} not yet wired for cluster worker",
                    hs.engine_kind
                );
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: msg.clone(),
                    },
                    &[],
                );
                bail!("{msg}");
            }
        }
    }
}
