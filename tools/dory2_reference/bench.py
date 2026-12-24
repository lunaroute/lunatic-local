#!/usr/bin/env python3
"""Measure prefill and decode speed of lunatic-local and the llama.cpp reference on Dory 2.0 4B.

Usage: python3 -I tools/dory2_reference/bench.py --k 2 --runs 3 \
         --lunatic ./target/release/lunatic-local --llama <path>/llama-server \
         --model <path>/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf [--dry] [--out /tmp/dory-bench/runs.jsonl]

Standard library only. Each run starts a fresh server process, sends one short
warm-up request with an unrelated prompt, then streams one request with the 900-token
`chat_long_loops1` prompt from the parity fixture and times it from the client side.
Engines alternate within a loop count, one server alive at a time.

prefill_tok_s = prompt tokens / (request sent -> first streamed token)
decode_tok_s  = (generated tokens - 1) / (first streamed token -> last streamed token)

Exit status 3 means the machine stayed busy (1-minute load average above 6).
"""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time

HOST = "127.0.0.1"
HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "..", "..", "crates", "model", "tests", "fixtures", "dory2_llama_parity.json")
CASE = "chat_long_loops1"
MAX_TOKENS = 128
WARMUP_PROMPT = [200, 345, 1021, 77, 4096, 530, 912, 61]
WARMUP_TOKENS = 4
LOAD_LIMIT = 6.0
PORTS = {"lunatic": 18100, "llama": 18099}


def load_prompt():
    with open(FIXTURE) as f:
        cases = json.load(f)["cases"]
    return [c for c in cases if c["name"] == CASE][0]["prompt_tokens"]


def run_text(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def busy_processes():
    """Other servers or builds, matched on the executable name (not the command line, which a
    wrapping shell can mention)."""
    out = run_text("ps -axo pid=,comm=")
    found = [l.strip() for l in out.splitlines()
             if os.path.basename(l.split(None, 1)[1].strip()) in ("llama-server", "lunatic-local", "cargo", "rustc")]
    return "\n".join(found)


def machine_state():
    return {
        "load": os.getloadavg(),
        "memory_pressure": run_text("memory_pressure | tail -1"),
        "procs": busy_processes(),
    }


def wait_for_quiet():
    for attempt in range(6):
        state = machine_state()
        if state["load"][0] <= LOAD_LIMIT and not state["procs"]:
            return state
        print("busy (load %.2f, procs %r); waiting" % (state["load"][0], state["procs"]), file=sys.stderr)
        if attempt < 5:
            time.sleep(60)
    print("BLOCKED: machine stayed busy: %r" % (state,), file=sys.stderr)
    sys.exit(3)


class Server:
    """One server process: port check before start, readiness polling, SIGTERM on every path."""

    def __init__(self, engine, cmd, env, log_path):
        self.engine, self.cmd, self.env, self.log_path = engine, cmd, env, log_path
        self.port = PORTS[engine]
        self.ready_path = "/health" if engine == "llama" else "/v1/models"
        self.proc = None

    def __enter__(self):
        try:
            socket.create_connection((HOST, self.port), timeout=2).close()
        except OSError:
            pass
        else:
            raise RuntimeError("something is already listening on %s:%d; stop it first" % (HOST, self.port))
        self.log = open(self.log_path, "wb")
        try:
            self.proc = subprocess.Popen(self.cmd, env=self.env, stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.time() + 600
            while time.time() < deadline:
                code = self.proc.poll()
                if code is not None:
                    raise RuntimeError("%s exited during start-up with status %d; see %s"
                                       % (self.engine, code, self.log_path))
                try:
                    conn = http.client.HTTPConnection(HOST, self.port, timeout=5)
                    conn.request("GET", self.ready_path)
                    r = conn.getresponse()
                    r.read()
                    conn.close()
                    if r.status == 200:
                        return self
                except OSError:
                    pass
                time.sleep(1)
            raise RuntimeError("%s not ready within 600 s" % self.engine)
        except BaseException:
            self._stop()
            raise

    def _stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()

    def __exit__(self, *exc):
        self._stop()


def make_server(engine, args, k, log_path):
    if engine == "lunatic":
        cmd = [args.lunatic, "serve", args.model, "--port", str(PORTS[engine]), "--ctx", "4096"]
        env = dict(os.environ, LUNATIC_DORY_LOOPS=str(k))
    else:
        cmd = [args.llama, "-m", args.model, "--host", HOST, "--port", str(PORTS[engine]),
               "-ngl", "999", "--ctx-size", "4096", "--parallel", "1",
               "--batch-size", "512", "--ubatch-size", "512",
               "--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "on",
               "--no-context-shift",
               "--override-kv", "dory2.num_loops=int:%d,dory2.recurrent_kv_cache_mode=str:per_loop" % k]
        env = dict(os.environ)
    return Server(engine, cmd, env, "/tmp/dory-bench/%s-k%d.log" % (engine, k))


def stream_completion(engine, prompt, max_tokens):
    """POST a streaming /v1/completions request; return (events, t_send). Each event is
    (seconds since send, parsed chunk)."""
    body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True}
    if engine == "llama":
        body["cache_prompt"] = False
    conn = http.client.HTTPConnection(HOST, PORTS[engine], timeout=900)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError("%s -> HTTP %d: %s" % (engine, resp.status, resp.read()[:300]))
    events = []
    while True:
        line = resp.readline()
        if not line:
            break
        now = time.perf_counter() - t0
        line = line.decode("utf-8").strip()
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            if payload:
                events.append((now, json.loads(payload)))
    conn.close()
    return events


def chunk_text(ev):
    ch = ev.get("choices") or []
    return ch[0].get("text") or "" if ch else ""


def measure(engine, prompt):
    events = stream_completion(engine, prompt, MAX_TOKENS)
    content = [(t, chunk_text(ev)) for t, ev in events if chunk_text(ev)]
    if not content:
        raise RuntimeError("%s streamed no text" % engine)
    n = len(content)
    first, last = content[0][0], content[-1][0]
    rec = {
        "prompt_tokens": len(prompt),
        "generated_tokens": n,
        "ttft_s": first,
        "decode_s": last - first,
        "total_s": events[-1][0],
        "prefill_tok_s": len(prompt) / first,
        "decode_tok_s": (n - 1) / (last - first) if n > 1 and last > first else None,
        "first_text": content[0][1],
        "head_text": "".join(c[1] for c in content[:8]),
        "events_before_first_text": [i for i, e in enumerate(events) if chunk_text(e[1])][0],
        "self_reported": None,
    }
    for _, ev in events:
        if "timings" in ev:
            tm = ev["timings"]
            rec["self_reported"] = {k: tm.get(k) for k in
                                    ("prompt_n", "prompt_per_second", "predicted_n", "predicted_per_second")}
    return rec, events


def one_run(engine, args, k, prompt, dry):
    with make_server(engine, args, k, "/tmp/dory-bench/%s-k%d.log" % (engine, k)):
        stream_completion(engine, WARMUP_PROMPT, WARMUP_TOKENS)
        rec, events = measure(engine, prompt)
    if dry:
        for t, ev in events[:6] + events[-3:]:
            print("%9.4f s  %s" % (t, json.dumps(ev)[:300]))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--lunatic", required=True)
    ap.add_argument("--llama", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="/tmp/dory-bench/runs.jsonl")
    ap.add_argument("--dry", action="store_true", help="one run per engine, print raw events, write nothing")
    ap.add_argument("--engines", default="lunatic,llama")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    prompt = load_prompt()
    engines = args.engines.split(",")
    for i in range(1 if args.dry else args.runs):
        for engine in engines:
            state = wait_for_quiet()
            rec = one_run(engine, args, args.k, prompt, args.dry)
            rec.update(engine=engine, k=args.k, run=i, load_before=state["load"],
                       memory_pressure=state["memory_pressure"], time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            print(json.dumps(rec))
            if not args.dry:
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
