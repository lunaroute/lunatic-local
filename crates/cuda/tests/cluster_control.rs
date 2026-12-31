//! Integration tests for the cluster TCP control plane, handshake validation,
//! synchronous worker shutdown/reaping, and peer-loss error classification.

#![cfg(feature = "cuda")]

use cuda::cluster::{
    build_fingerprint, is_cluster_peer_lost, run_worker, run_worker_with_listener,
    unwired_worker_dispatch, ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind,
    ClusterHandshake, ClusterMaster, PeerSpec, CLUSTER_PROTOCOL_VERSION,
};
use cuda::rdma::{RdmaMrInfo, RdmaQpInfo};
use cuda::rdma_proxy::{RdmaRailExchange, RdmaRingHandshake};
use std::io::{BufRead, BufReader};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn sample_handshake(model_path: String) -> ClusterHandshake {
    ClusterHandshake {
        protocol_version: CLUSTER_PROTOCOL_VERSION,
        build_fingerprint: build_fingerprint(),
        engine_kind: ClusterEngineKind::Qwen4Gguf,
        model_path,
        draft_path: None,
        ple_path: None,
        ctx_len: 8192,
        chunk: 2048,
        n_draft: 1,
        opts_json: r#"{"kv_bf16":false}"#.to_string(),
    }
}

#[test]
fn peer_spec_parses_ssh_host_and_direct_host_port() {
    assert_eq!(
        PeerSpec::parse("sparky2").unwrap(),
        PeerSpec::Ssh {
            host: "sparky2".to_string()
        }
    );
    assert_eq!(
        PeerSpec::parse("  sparky2  ").unwrap(),
        PeerSpec::Ssh {
            host: "sparky2".to_string()
        }
    );
    assert_eq!(
        PeerSpec::parse("192.168.100.11").unwrap(),
        PeerSpec::Ssh {
            host: "192.168.100.11".to_string()
        }
    );
    assert_eq!(
        PeerSpec::parse("eran@sparky2").unwrap(),
        PeerSpec::Ssh {
            host: "eran@sparky2".to_string()
        }
    );
    assert_eq!(
        PeerSpec::parse("192.168.100.11:29500").unwrap(),
        PeerSpec::Direct {
            addr: "192.168.100.11:29500".to_string()
        }
    );
    assert_eq!(
        PeerSpec::parse("[::1]:29500").unwrap(),
        PeerSpec::Direct {
            addr: "[::1]:29500".to_string()
        }
    );

    assert!(PeerSpec::parse("").is_err(), "empty peer must fail");
    assert!(PeerSpec::parse("   ").is_err(), "whitespace peer must fail");
    assert!(PeerSpec::parse("host:0").is_err(), "port 0 must fail");
    assert!(PeerSpec::parse("host:notaport").is_err(), "non-numeric port must fail");
    assert!(PeerSpec::parse(":29500").is_err(), "missing host must fail");
    assert!(PeerSpec::parse("sparky 2").is_err(), "embedded whitespace must fail");
}

#[test]
fn cluster_conn_roundtrips_json_and_binary_blob() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local_addr");

    let expected_hs = sample_handshake("/tmp/model.gguf".to_string());
    let expected_blob: Vec<u8> = (0..(256 * 1024))
        .map(|i| ((i * 31 + 17) & 0xFF) as u8)
        .collect();

    let server_hs = expected_hs.clone();
    let server_blob = expected_blob.clone();
    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().expect("accept");
        let mut conn = ClusterConn::new(stream).expect("ClusterConn::new");
        let (hs, blob): (ClusterHandshake, Vec<u8>) = conn.recv_frame().expect("recv_frame");
        assert_eq!(hs, server_hs);
        assert_eq!(blob.len(), server_blob.len());
        assert_eq!(blob, server_blob);

        // Echo back with empty blob and verify reverse direction too.
        conn.send_frame(&ClusterAck::Pong, &server_blob)
            .expect("send_frame reply");
    });

    let stream = TcpStream::connect(addr).expect("connect");
    let mut client = ClusterConn::new(stream).expect("client ClusterConn::new");
    client
        .send_frame(&expected_hs, &expected_blob)
        .expect("send_frame");
    let (ack, reply_blob): (ClusterAck, Vec<u8>) = client.recv_frame().expect("recv reply");
    assert_eq!(ack, ClusterAck::Pong);
    assert_eq!(reply_blob, expected_blob);

    srv.join().expect("server thread");
}

#[test]
fn worker_handshake_rejects_version_mismatch_and_missing_model_before_load() {
    // 1. Mismatched protocol_version must be rejected before dispatch is ever called.
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let dispatched = Arc::new(AtomicBool::new(false));
        let dispatched_bg = dispatched.clone();
        let worker = thread::spawn(move || {
            run_worker_with_listener(listener, true, 0, move |_hs, _conn| {
                dispatched_bg.store(true, Ordering::SeqCst);
                Ok(())
            })
        });

        let mut bad_hs = sample_handshake("/tmp/ignored.gguf".to_string());
        bad_hs.protocol_version = CLUSTER_PROTOCOL_VERSION + 99;
        let peer = PeerSpec::Direct {
            addr: addr.to_string(),
        };
        let err = match ClusterMaster::connect_or_spawn(&peer, &bad_hs) {
            Ok(_) => panic!("mismatched protocol_version must fail"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("protocol version mismatch"),
            "unexpected error: {err:#}"
        );
        assert!(
            !dispatched.load(Ordering::SeqCst),
            "dispatch must not be called on protocol mismatch"
        );
        let _ = worker.join().expect("worker join");
    }

    // 2. Non-existent model_path must be rejected before dispatch is ever called.
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let dispatched = Arc::new(AtomicBool::new(false));
        let dispatched_bg = dispatched.clone();
        let worker = thread::spawn(move || {
            run_worker_with_listener(listener, true, 0, move |_hs, _conn| {
                dispatched_bg.store(true, Ordering::SeqCst);
                Ok(())
            })
        });

        let missing = format!(
            "/nonexistent-lunatic-cluster-path-{}/model.gguf",
            std::process::id()
        );
        let bad_hs = sample_handshake(missing);
        let peer = PeerSpec::Direct {
            addr: addr.to_string(),
        };
        let err = match ClusterMaster::connect_or_spawn(&peer, &bad_hs) {
            Ok(_) => panic!("missing model_path must fail"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("model path not found on peer"),
            "unexpected error: {err:#}"
        );
        assert!(
            !dispatched.load(Ordering::SeqCst),
            "dispatch must not be called on missing model_path"
        );
        let _ = worker.join().expect("worker join");
    }

    // 3. Mismatched build_fingerprint must also be rejected before dispatch.
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let dispatched = Arc::new(AtomicBool::new(false));
        let dispatched_bg = dispatched.clone();
        let worker = thread::spawn(move || {
            run_worker_with_listener(listener, true, 0, move |_hs, _conn| {
                dispatched_bg.store(true, Ordering::SeqCst);
                Ok(())
            })
        });

        let mut bad_hs = sample_handshake("/tmp/ignored.gguf".to_string());
        bad_hs.build_fingerprint = "0.0.0-bogus-fingerprint".to_string();
        let peer = PeerSpec::Direct {
            addr: addr.to_string(),
        };
        let err = match ClusterMaster::connect_or_spawn(&peer, &bad_hs) {
            Ok(_) => panic!("mismatched build_fingerprint must fail"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("build fingerprint mismatch"),
            "unexpected error: {err:#}"
        );
        assert!(!dispatched.load(Ordering::SeqCst));
        let _ = worker.join().expect("worker join");
    }

    // 4. Missing draft_path with an existing model_path must also fail before dispatch.
    {
        let tmp_model = tempfile::NamedTempFile::new().expect("temp model file");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let dispatched = Arc::new(AtomicBool::new(false));
        let dispatched_bg = dispatched.clone();
        let worker = thread::spawn(move || {
            run_worker_with_listener(listener, true, 0, move |_hs, _conn| {
                dispatched_bg.store(true, Ordering::SeqCst);
                Ok(())
            })
        });

        let mut bad_hs = sample_handshake(tmp_model.path().to_string_lossy().into_owned());
        bad_hs.draft_path = Some(format!(
            "/nonexistent-lunatic-cluster-draft-{}/draft.gguf",
            std::process::id()
        ));
        let peer = PeerSpec::Direct {
            addr: addr.to_string(),
        };
        let err = match ClusterMaster::connect_or_spawn(&peer, &bad_hs) {
            Ok(_) => panic!("missing draft_path must fail"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("draft path not found on peer"),
            "unexpected error: {err:#}"
        );
        assert!(!dispatched.load(Ordering::SeqCst));
        let _ = worker.join().expect("worker join");
    }
}

#[test]
fn cluster_master_exchange_rdma_and_unwired_dispatch_error() {
    let tmp_model = tempfile::NamedTempFile::new().expect("temp model file");
    let model_path = tmp_model.path().to_string_lossy().into_owned();

    let dummy_mr = RdmaMrInfo {
        addr: 0x1000_0000,
        len: 4096,
        rkey: 0x1234,
    };
    let dummy_qp = RdmaQpInfo {
        qpn: 42,
        psn: 7,
        lid: 0,
        gid: [1u8; 16],
        gid_index: 3,
        active_mtu: 5,
    };
    let local_rdma = RdmaRingHandshake {
        rails: vec![RdmaRailExchange {
            dev_name: "rocep1s0f1".to_string(),
            data_qp: dummy_qp.clone(),
            mailbox_qp: Some(dummy_qp.clone()),
            rx_inbox: dummy_mr,
            rx_pkt: Some(dummy_mr),
            rx_bulk: None,
            rx_flags: dummy_mr,
            rx_rail_flags: dummy_mr,
            mailbox_rx: Some(dummy_mr),
        }],
        rdma_fp8: false,
    };

    // 1. Successful RDMA handshake exchange with a mock worker.
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let expected_peer_rdma = local_rdma.clone();
        let worker = thread::spawn(move || {
            run_worker_with_listener(listener, true, 0, move |_hs, mut conn| {
                let (cmd, _): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
                match cmd {
                    ClusterCmd::RdmaExchange(got) => {
                        assert_eq!(got, expected_peer_rdma);
                        conn.send_frame(&ClusterAck::RdmaExchange(got), &[])?;
                    }
                    other => panic!("unexpected cmd: {other:?}"),
                }
                let (cmd, _): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
                assert_eq!(cmd, ClusterCmd::Shutdown);
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                Ok(())
            })
        });

        let peer = PeerSpec::Direct {
            addr: addr.to_string(),
        };
        let hs = sample_handshake(model_path.clone());
        let mut master = ClusterMaster::connect_or_spawn(&peer, &hs).expect("connect");
        let peer_rdma = master
            .exchange_rdma(local_rdma.clone())
            .expect("exchange_rdma");
        assert_eq!(peer_rdma, local_rdma);
        master.shutdown_sync(Duration::from_secs(5));
        worker.join().expect("worker join").expect("worker ok");
    }

    // 2. Unwired worker dispatcher returns a clear engine-kind error on RdmaExchange.
    {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let worker = thread::spawn(move || {
            run_worker_with_listener(listener, true, 0, |hs, mut conn| {
                unwired_worker_dispatch(hs, &mut conn)
            })
        });

        let peer = PeerSpec::Direct {
            addr: addr.to_string(),
        };
        let hs = sample_handshake(model_path);
        let mut master = ClusterMaster::connect_or_spawn(&peer, &hs).expect("connect");
        let err = master
            .exchange_rdma(local_rdma)
            .expect_err("unwired worker must reject RdmaExchange");
        assert!(
            err.to_string()
                .contains("engine kind Qwen4Gguf not yet wired for cluster worker"),
            "unexpected error: {err:#}"
        );
        let _ = worker.join().expect("worker join");
    }
}

/// Helper invoked as a real child process by `cluster_master_shutdown_sync_reaps_worker_within_5s`.
#[test]
#[ignore]
fn cluster_worker_child_helper() {
    run_worker("127.0.0.1:0", true, 0, |hs, mut conn| {
        unwired_worker_dispatch(hs, &mut conn)
    })
    .expect("child worker clean exit");
}

#[test]
fn cluster_master_shutdown_sync_reaps_worker_within_5s() {
    let tmp_model = tempfile::NamedTempFile::new().expect("temp model file");
    let model_path = tmp_model.path().to_string_lossy().into_owned();

    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .args([
            "--exact",
            "cluster_worker_child_helper",
            "--ignored",
            "--nocapture",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn child worker");

    let child_pid = child.id();
    let stdout = child.stdout.take().expect("child stdout");
    let mut reader = BufReader::new(stdout);
    let mut port: Option<u16> = None;
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut line = String::new();
    while Instant::now() < deadline {
        line.clear();
        let n = reader.read_line(&mut line).expect("read child stdout");
        if n == 0 {
            break;
        }
        if let Some(rest) = line.trim().strip_prefix("LUNATIC_WORKER_READY ") {
            if let Ok(p) = rest.trim().parse::<u16>() {
                port = Some(p);
                break;
            }
        }
    }
    let port = port.expect("did not receive LUNATIC_WORKER_READY <port> from child worker");
    let addr = format!("127.0.0.1:{port}");
    let hs = sample_handshake(model_path);

    let mut master =
        ClusterMaster::connect_with_child(&addr, child, &hs).expect("connect_with_child");

    // Verify Ping/Pong works before shutdown.
    master
        .conn_mut()
        .send_frame(&ClusterCmd::Ping, &[])
        .expect("send Ping");
    let (ack, _): (ClusterAck, Vec<u8>) = master.conn_mut().recv_frame().expect("recv Pong");
    assert_eq!(ack, ClusterAck::Pong);

    // Send Shutdown and confirm child PID is reaped well within 1s (budget 5s).
    let t0 = Instant::now();
    master.shutdown_sync(Duration::from_secs(5));
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "shutdown_sync took too long: {elapsed:?}"
    );

    // Confirm PID no longer exists (`kill(pid, 0)` returns -1 with ESRCH).
    let alive = unsafe { libc::kill(child_pid as libc::pid_t, 0) };
    assert_eq!(
        alive, -1,
        "child worker pid {child_pid} still alive after shutdown_sync"
    );
    let errno = std::io::Error::last_os_error().raw_os_error();
    assert_eq!(
        errno,
        Some(libc::ESRCH),
        "expected ESRCH for reaped pid {child_pid}, got errno={errno:?}"
    );
}

#[test]
fn cluster_peer_lost_error_classified_for_serve_exit() {
    let tmp_model = tempfile::NamedTempFile::new().expect("temp model file");
    let model_path = tmp_model.path().to_string_lossy().into_owned();

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("local_addr");

    let worker = thread::spawn(move || {
        run_worker_with_listener(listener, true, 0, |_hs, mut conn| {
            // Read the first command and abruptly drop the socket without replying,
            // simulating a remote worker crash mid-command.
            let _ = conn.recv_frame::<ClusterCmd>();
            drop(conn);
            Ok(())
        })
    });

    let peer = PeerSpec::Direct {
        addr: addr.to_string(),
    };
    let hs = sample_handshake(model_path);
    let mut master = ClusterMaster::connect_or_spawn(&peer, &hs).expect("connect");

    master
        .conn_mut()
        .send_frame(&ClusterCmd::Ping, &[])
        .expect("send Ping");
    let err = master
        .conn_mut()
        .recv_frame::<ClusterAck>()
        .expect_err("expected peer-lost error when worker drops TCP socket");
    assert!(
        is_cluster_peer_lost(&err),
        "expected is_cluster_peer_lost=true, got false for: {err:#}"
    );

    // Verify Task 2's RdmaMailbox and RDMA CQ failure strings are classified as peer-lost.
    for msg in [
        "RdmaMailbox aborted while waiting for seq 42",
        "RDMA proxy CQ error on rail 0: status=12",
        "RDMA completion error: wr_id=7 status=12",
        "RDMA WC error: transport retry counter exceeded",
        "RDMA CQ wait timed out after 5000ms",
    ] {
        let e = anyhow::anyhow!("{msg}");
        assert!(
            is_cluster_peer_lost(&e),
            "expected is_cluster_peer_lost=true for RDMA error: {msg}"
        );
    }

    // Verify Linux SO_RCVTIMEO (EAGAIN / ErrorKind::WouldBlock) on a stalled peer is classified as peer-lost.
    {
        let stall_listener = TcpListener::bind("127.0.0.1:0").expect("bind stall listener");
        let stall_addr = stall_listener.local_addr().expect("stall local_addr");
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let stall_srv = thread::spawn(move || {
            let (_s, _) = stall_listener.accept().expect("accept stall");
            // Keep socket open without writing until client times out.
            let _ = done_rx.recv_timeout(Duration::from_secs(2));
        });
        let stream = TcpStream::connect(stall_addr).expect("connect stall");
        let mut conn = ClusterConn::new(stream).expect("ClusterConn::new");
        conn.set_read_timeout(Some(Duration::from_millis(50)))
            .expect("set_read_timeout");
        let err = conn
            .recv_frame::<ClusterAck>()
            .expect_err("expected read timeout error on stalled peer");
        assert!(
            is_cluster_peer_lost(&err),
            "expected is_cluster_peer_lost=true on SO_RCVTIMEO (WouldBlock/TimedOut), got: {err:#}"
        );
        let _ = done_tx.send(());
        let _ = stall_srv.join();
    }

    // Unrelated errors must NOT be classified as peer-lost.
    let other_err = anyhow::anyhow!("invalid prompt token id 999999");
    assert!(!is_cluster_peer_lost(&other_err));

    let _ = worker.join().expect("worker join");
}

#[test]
fn cluster_master_finish_handshake_respects_bounded_timeout() {
    struct EnvGuard {
        prev: Option<std::ffi::OsString>,
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => unsafe { std::env::set_var("LUNATIC_CLUSTER_HANDSHAKE_TIMEOUT_MS", v) },
                None => unsafe { std::env::remove_var("LUNATIC_CLUSTER_HANDSHAKE_TIMEOUT_MS") },
            }
        }
    }
    let _guard = EnvGuard {
        prev: std::env::var_os("LUNATIC_CLUSTER_HANDSHAKE_TIMEOUT_MS"),
    };
    unsafe { std::env::set_var("LUNATIC_CLUSTER_HANDSHAKE_TIMEOUT_MS", "100") };

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind silent listener");
    let addr = listener.local_addr().expect("local_addr");
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let silent_srv = thread::spawn(move || {
        let (_stream, _) = listener.accept().expect("accept");
        // Keep the connection open without sending HandshakeReply until the client times out.
        let _ = done_rx.recv_timeout(Duration::from_secs(5));
    });

    let peer = PeerSpec::Direct {
        addr: addr.to_string(),
    };
    let hs = sample_handshake("/tmp/ignored.gguf".to_string());
    let start = Instant::now();
    let err = match ClusterMaster::connect_or_spawn(&peer, &hs) {
        Ok(_) => panic!("silent peer must fail handshake with timeout"),
        Err(e) => e,
    };
    let elapsed = start.elapsed();

    let _ = done_tx.send(());
    let _ = silent_srv.join();

    assert!(
        elapsed < Duration::from_secs(2),
        "handshake timeout should bound wait promptly, took {elapsed:?}"
    );
    assert!(
        is_cluster_peer_lost(&err),
        "handshake timeout should classify as peer-lost, got: {err:#}"
    );
}
