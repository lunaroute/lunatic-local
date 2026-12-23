//! Proxy child process ownership and readiness.

use super::discovery::Live;
use super::registry::{Entry, Kind};
use super::upstream;
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::net::SocketAddr;
use std::process::{ExitStatus, Stdio};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::{Child, Command};
use tokio::sync::oneshot;
use tokio::task::JoinSet;

const TERM_GRACE: Duration = Duration::from_secs(10);
const METADATA_LIMIT: usize = 1024 * 1024;

pub(super) struct Worker {
    pub(super) ready: oneshot::Receiver<Result<Live>>,
    pub(super) stop: oneshot::Sender<()>,
}

pub(super) fn spawn(entry: &Entry, exits: &mut JoinSet<Result<ExitStatus>>) -> Result<Worker> {
    let mut cmd = command(entry)?;
    let (parent_std, child_std) =
        std::os::unix::net::UnixStream::pair().context("create proxy child channel")?;
    parent_std
        .set_nonblocking(true)
        .context("set proxy child channel nonblocking")?;
    let child_std: std::os::fd::OwnedFd = child_std.into();
    let parent =
        tokio::net::UnixStream::from_std(parent_std).context("adopt proxy child channel")?;
    cmd.stdin(Stdio::from(child_std))
        .process_group(0)
        .kill_on_drop(true)
        .env("LUNATIC_PROXY_CHILD", "1");
    let child = cmd
        .spawn()
        .with_context(|| format!("spawn proxy child '{}'", entry.id))?;
    let (ready_tx, ready_rx) = oneshot::channel();
    let (stop_tx, stop_rx) = oneshot::channel();
    let entry = entry.clone();
    exits.spawn(async move { monitor(child, parent, entry, ready_tx, stop_rx).await });
    Ok(Worker { ready: ready_rx, stop: stop_tx })
}

fn command(entry: &Entry) -> Result<Command> {
    #[cfg(test)]
    if let Some(cmd) = super::fixtures::command(entry) {
        return Ok(cmd);
    }
    let exe = std::env::current_exe().context("locate current executable")?;
    let mut cmd = Command::new(exe);
    cmd.args(&entry.argv)
        .process_group(0)
        .kill_on_drop(true)
        .env("LUNATIC_PROXY_CHILD", "1");
    Ok(cmd)
}

async fn monitor(
    mut child: Child,
    mut parent: tokio::net::UnixStream,
    entry: Entry,
    ready_tx: oneshot::Sender<Result<Live>>,
    mut stop_rx: oneshot::Receiver<()>,
) -> Result<ExitStatus> {
    let mut ready_tx = Some(ready_tx);
    let init = {
        let ready = readiness(&entry, &mut parent);
        tokio::pin!(ready);
        tokio::select! {
            biased;
            _ = &mut stop_rx => None,
            status = wait_exit(&mut child, &entry.id) => {
                log_exit(&entry.id, "exited during startup", &status);
                if let Some(tx) = ready_tx.take() {
                    let _ = tx.send(Err(anyhow!(
                        "proxy child '{}' exited during startup",
                        entry.id
                    )));
                }
                return status;
            }
            res = &mut ready => Some(res),
        }
    };
    let live = match init {
        Some(Ok(live)) => live,
        Some(Err(err)) => {
            if let Some(tx) = ready_tx.take() {
                let _ = tx.send(Err(err));
            }
            let status = terminate(&mut child, &entry.id).await;
            log_exit(&entry.id, "stopped after readiness failure", &status);
            drop(parent);
            return status;
        }
        None => {
            if let Some(tx) = ready_tx.take() {
                let _ = tx.send(Err(anyhow!(
                    "proxy child '{}' stopped before ready",
                    entry.id
                )));
            }
            let status = terminate(&mut child, &entry.id).await;
            log_exit(&entry.id, "stopped before ready", &status);
            drop(parent);
            return status;
        }
    };
    if let Some(tx) = ready_tx.take() {
        let _ = tx.send(Ok(live));
    }
    let status = tokio::select! {
        biased;
        _ = &mut stop_rx => {
            let status = terminate(&mut child, &entry.id).await;
            log_exit(&entry.id, "stopped", &status);
            status
        }
        status = wait_exit(&mut child, &entry.id) => {
            log_exit(&entry.id, "exited", &status);
            status
        }
    };
    drop(parent);
    status
}

async fn wait_exit(child: &mut Child, id: &str) -> Result<ExitStatus> {
    let status = child.wait().await.with_context(|| format!("wait for proxy child '{id}'"))?;
    #[cfg(test)]
    if super::fixtures::unconfirmed_exit(id) {
        bail!("proxy child '{id}' exit could not be confirmed");
    }
    Ok(status)
}

fn log_exit<E: std::fmt::Display>(id: &str, what: &str, status: &std::result::Result<ExitStatus, E>) {
    match status {
        Ok(status) => eprintln!("proxy: child '{id}' {what}: {status}"),
        Err(err) => eprintln!("proxy: child '{id}' {what}: {err}"),
    }
}

async fn readiness(entry: &Entry, parent: &mut tokio::net::UnixStream) -> Result<Live> {
    let mut buf = [0u8; 2];
    let mut got = 0;
    while got < buf.len() {
        let n = parent
            .read(&mut buf[got..])
            .await
            .with_context(|| format!("read proxy child '{}' port", entry.id))?;
        if n == 0 {
            bail!("proxy child '{}' closed readiness channel", entry.id);
        }
        got += n;
    }
    let port = u16::from_be_bytes(buf);
    ensure!(port != 0, "proxy child '{}' reported port 0", entry.id);
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    ensure!(
        upstream::healthy(addr).await,
        "proxy child '{}' failed health check",
        entry.id
    );
    let list = upstream::get_json(addr, "/v1/models", METADATA_LIMIT).await?;
    let model = list["data"]
        .as_array()
        .and_then(|items| {
            items
                .iter()
                .find(|m| m["id"].as_str() == Some(entry.id.as_str()))
        })
        .cloned()
        .with_context(|| {
            format!(
                "proxy child '{}' did not report model '{}'",
                entry.id, entry.id
            )
        })?;
    let expected = entry.cold.get("surfaces");
    ensure!(
        expected.is_some() && model.get("surfaces") == expected,
        "proxy child '{}' reported unexpected surfaces {:?}",
        entry.id,
        model.get("surfaces")
    );
    let props = if matches!(entry.kind, Kind::Text | Kind::Decision) {
        Some(upstream::get_json(addr, "/props", METADATA_LIMIT).await?)
    } else {
        None
    };
    Ok(Live { addr, model, props })
}

async fn terminate(child: &mut Child, id: &str) -> Result<ExitStatus> {
    if let Some(pid) = child.id() {
        let _ = unsafe { libc::kill(pid as i32, libc::SIGTERM) };
    }
    match tokio::time::timeout(TERM_GRACE, wait_exit(child, id)).await {
        Ok(status) => status,
        Err(_) => {
            eprintln!(
                "proxy: child '{id}' did not exit within {}s of SIGTERM; killing",
                TERM_GRACE.as_secs()
            );
            let _ = child.start_kill();
            wait_exit(child, id).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::config::Config;
    use crate::proxy::fixtures;
    use crate::proxy::registry::{DiarHost, Entry, Registry};
    use std::process::ExitStatus;
    use std::time::Duration;
    use tokio::task::JoinSet;

    fn fixture_entry(id: &str, model: &str) -> (tempfile::TempDir, Entry) {
        let (dir, _) = fixtures::demo();
        let yaml = format!(
            "models:\n  {id}:\n    path: ./{model}\ngroups:\n  g:\n    models: [{id}]\n"
        );
        let cfg = Config::parse(&yaml, dir.path()).unwrap();
        let host = DiarHost { metal: true, cuda: false, caps: Vec::new(), env: None };
        let reg = Registry::inspect_with_devices(cfg, host).unwrap();
        let entry = reg.entries[id].clone();
        (dir, entry)
    }

    async fn reaped(exits: &mut JoinSet<anyhow::Result<ExitStatus>>) {
        let res = tokio::time::timeout(Duration::from_secs(20), exits.join_next())
            .await
            .expect("child was not reaped in time")
            .expect("exit set is empty")
            .expect("child monitor task failed");
        assert!(res.is_ok(), "reaping failed: {res:?}");
        assert!(exits.is_empty());
    }

    #[tokio::test]
    async fn child_handshake() {
        let id = "handshake-text";
        let (_models, entry) = fixture_entry(id, fixtures::QWEN4_HF_DIR);
        let control = tempfile::tempdir().unwrap();
        fixtures::fake(&entry, control.path());
        let mut exits = JoinSet::new();
        let worker = spawn(&entry, &mut exits).unwrap();
        fixtures::wait_event(control.path(), id, "start").await;
        fixtures::set_gate(control.path(), id, "go");
        let live = worker.ready.await.unwrap().unwrap();
        assert!(live.addr.ip().is_loopback() && live.addr.port() != 0);
        assert_eq!(live.model["id"], entry.id);
        assert_eq!(live.model["surfaces"], entry.cold["surfaces"]);
        assert!(live.props.is_some());
        worker.stop.send(()).unwrap();
        reaped(&mut exits).await;

        // Audio children become ready without fetching /props.
        let id = "handshake-audio";
        let (_models, entry) = fixture_entry(id, "models/Qwen3-TTS-12Hz-0.6B-CustomVoice");
        let control = tempfile::tempdir().unwrap();
        fixtures::fake(&entry, control.path());
        let mut exits = JoinSet::new();
        let worker = spawn(&entry, &mut exits).unwrap();
        fixtures::wait_event(control.path(), id, "start").await;
        fixtures::set_gate(control.path(), id, "go");
        let live = worker.ready.await.unwrap().unwrap();
        assert!(live.addr.ip().is_loopback() && live.addr.port() != 0);
        assert_eq!(live.model["id"], entry.id);
        assert!(live.props.is_none());
        worker.stop.send(()).unwrap();
        reaped(&mut exits).await;
    }

    #[tokio::test]
    async fn bad_readiness() {
        for marker in ["bad-id", "bad-surface", "unhealthy", "exit"] {
            let id = format!("bad-{marker}");
            let (_models, entry) = fixture_entry(&id, fixtures::QWEN4_HF_DIR);
            let control = tempfile::tempdir().unwrap();
            fixtures::fake(&entry, control.path());
            fixtures::set_gate(control.path(), &id, marker);
            let mut exits = JoinSet::new();
            let bad = spawn(&entry, &mut exits).unwrap();
            if marker != "exit" {
                fixtures::wait_event(control.path(), &id, "start").await;
                fixtures::set_gate(control.path(), &id, "go");
            }
            assert!(bad.ready.await.unwrap().is_err(), "expected {marker} readiness failure");
            reaped(&mut exits).await;
        }
    }

    #[tokio::test]
    async fn parent_loss() {
        let id = "parent-loss";
        let (_models, entry) = fixture_entry(id, fixtures::QWEN4_HF_DIR);
        let control = tempfile::tempdir().unwrap();
        fixtures::fake(&entry, control.path());
        let mut cmd = fixtures::command(&entry).expect("fixture command");
        let (parent, child) = std::os::unix::net::UnixStream::pair().unwrap();
        let child_fd: std::os::fd::OwnedFd = child.into();
        cmd.stdin(std::process::Stdio::from(child_fd));
        let mut proc = cmd.spawn().unwrap();
        fixtures::wait_event(control.path(), id, "start").await;
        drop(parent);
        let status = tokio::time::timeout(Duration::from_secs(15), proc.wait())
            .await
            .expect("orphan child did not exit")
            .unwrap();
        assert!(status.success());
        assert!(!fixtures::has_event(control.path(), id, "ready"));
    }

    #[tokio::test]
    async fn termination() {
        // Stop during initialization: readiness reports an error and the child is reaped.
        let id = "term-loading";
        let (_models, entry) = fixture_entry(id, fixtures::QWEN4_HF_DIR);
        let control = tempfile::tempdir().unwrap();
        fixtures::fake(&entry, control.path());
        let mut exits = JoinSet::new();
        let worker = spawn(&entry, &mut exits).unwrap();
        fixtures::wait_event(control.path(), id, "start").await;
        worker.stop.send(()).unwrap();
        assert!(worker.ready.await.unwrap().is_err());
        reaped(&mut exits).await;

        // Stop after readiness.
        let id = "term-ready";
        let (_models, entry) = fixture_entry(id, fixtures::QWEN4_HF_DIR);
        let control = tempfile::tempdir().unwrap();
        fixtures::fake(&entry, control.path());
        let mut exits = JoinSet::new();
        let worker = spawn(&entry, &mut exits).unwrap();
        fixtures::wait_event(control.path(), id, "start").await;
        fixtures::set_gate(control.path(), id, "go");
        let _live = worker.ready.await.unwrap().unwrap();
        worker.stop.send(()).unwrap();
        reaped(&mut exits).await;

        // A child ignoring SIGTERM is killed after the grace period.
        let id = "term-ignore";
        let (_models, entry) = fixture_entry(id, fixtures::QWEN4_HF_DIR);
        let control = tempfile::tempdir().unwrap();
        fixtures::fake(&entry, control.path());
        fixtures::set_gate(control.path(), id, "ignore-term");
        let mut exits = JoinSet::new();
        let worker = spawn(&entry, &mut exits).unwrap();
        fixtures::wait_event(control.path(), id, "start").await;
        fixtures::set_gate(control.path(), id, "go");
        let _live = worker.ready.await.unwrap().unwrap();
        worker.stop.send(()).unwrap();
        fixtures::wait_event(control.path(), id, "term").await;
        reaped(&mut exits).await;
    }
}
