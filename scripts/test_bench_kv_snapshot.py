#!/usr/bin/env python3
"""Run: python3 -m unittest scripts/test_bench_kv_snapshot.py"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import bench_kv_snapshot as bench


class SnapshotTest(unittest.TestCase):
    def test_conflicting_launch_flags(self):
        bench.validate_serve_args(["model.gguf", "--ctx", "2048"])
        for flag in ("--port", "--host", "--kv-snapshot", "--port=8081"):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "conflicting"):
                bench.validate_serve_args(["model.gguf", flag, "value"])

    def test_port_handoff_requires_two_bytes(self):
        sock = Mock()
        sock.recv.side_effect = [b"\x12", b"\x34"]
        self.assertEqual(bench.read_child_port(sock), 0x1234)
        self.assertEqual([call.args for call in sock.recv.call_args_list], [(2,), (1,)])
        sock.recv.side_effect = [b"\x12", b""]
        with self.assertRaisesRegex(RuntimeError, "before reporting"):
            bench.read_child_port(sock)
        sock.recv.side_effect = [b"\x00\x00"]
        with self.assertRaisesRegex(RuntimeError, "port 0"):
            bench.read_child_port(sock)

    def test_text_match_requires_positive_cache_reuse(self):
        warm = {"text": "answer"}
        self.assertEqual(bench.reuse_verdict(warm, {"text": "answer", "cached": 42}), "MATCH")
        for cached in (0, None, True):
            with self.subTest(cached=cached):
                self.assertEqual(bench.reuse_verdict(warm, {"text": "answer", "cached": cached}), "NO REUSE")
        self.assertEqual(bench.reuse_verdict(warm, {"text": "other", "cached": 42}), "DIFF")

    def test_fresh_snapshot_must_exist_and_be_nonempty(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "snapshot.kv"
            with self.assertRaisesRegex(RuntimeError, "non-empty snapshot"):
                bench.require_snapshot(snapshot)
            snapshot.touch()
            with self.assertRaisesRegex(RuntimeError, "non-empty snapshot"):
                bench.require_snapshot(snapshot)
            snapshot.write_bytes(b"snapshot")
            self.assertEqual(bench.require_snapshot(snapshot), 8)

    def test_eviction_requires_unloaded_then_new_live_instance(self):
        before = {"status": "loaded", "started_ms": 10}
        unloaded = {"status": "unloaded"}
        new = {"status": "loaded", "started_ms": 20}
        self.assertTrue(bench.eviction_observed(before, unloaded, new))
        self.assertFalse(bench.eviction_observed(before, before, new))
        self.assertFalse(bench.eviction_observed(before, unloaded, before))
        self.assertFalse(bench.eviction_observed(before, unloaded, {"status": "loaded"}))

    def test_reaps_own_child_on_exception_before_closing_socket(self):
        child_code = """
import os
import signal
import socket
import sys

sock = socket.socket(fileno=0)
sock.setblocking(False)

def stop(*_):
    try:
        sock.recv(1)
    except BlockingIOError:
        with open(sys.argv[1], "w") as flushed:
            flushed.write("flushed")
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)
os.write(0, b'\\x12\\x34')
while True:
    signal.pause()
"""
        with tempfile.TemporaryDirectory() as directory:
            flushed = Path(directory) / "flushed"
            children = []
            spawn = bench.subprocess.Popen

            def track(*args, **kwargs):
                proc = spawn(*args, **kwargs)
                children.append(proc)
                return proc

            with patch.object(bench.urllib.request, "urlopen"), patch.object(
                bench.subprocess, "Popen", side_effect=track
            ):
                with self.assertRaisesRegex(RuntimeError, "benchmark failure"):
                    with bench.owned_server([sys.executable, "-c", child_code, str(flushed)]) as port:
                        self.assertEqual(port, 0x1234)
                        raise RuntimeError("benchmark failure")
            self.assertEqual(children[0].returncode, 0)
            self.assertEqual(flushed.read_text(), "flushed")

    def test_restart_rejects_existing_turn2_file(self):
        with tempfile.TemporaryDirectory() as td:
            turn2 = Path(td) / "turn2.json"
            turn2.write_text("[]")
            a = type("Args", (), {"restart": True, "turn2_file": turn2, "bin": "lunatic-local", "serve_args": []})()
            with self.assertRaisesRegex(ValueError, "cannot replay an existing --turn2-file"):
                bench.run_owned(a, None)


if __name__ == "__main__":
    unittest.main()
