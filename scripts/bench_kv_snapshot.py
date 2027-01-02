#!/usr/bin/env python3
"""KV snapshot switch-back benchmark: cold vs restored prefix reuse for one conversation.

Turn 1 is a cold coding prompt (~`--tokens` tokens); turn 2 appends the assistant reply, a tool
result and a new user message. With `--restart`, both servers use a fresh snapshot path.
A text match and positive `cached_tokens` after restarting demonstrate prefix reuse.
"""
import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
from contextlib import contextmanager, nullcontext
from pathlib import Path

SYSTEM = "You are a precise coding assistant working inside a repository. Use the file below to answer."
CODE_LINE = "    fn handler_{i}(req: &Request, ctx: &mut Context) -> Result<Response> {{ let id = ctx.next_id(); Ok(Response::json(id)) }}\n"


def post(port, path, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
        hdr = dict(r.headers)
    return out, time.perf_counter() - t0, hdr


def validate_serve_args(args):
    reserved = {"--port", "--kv-snapshot", "--host"}
    for arg in args:
        if arg.partition("=")[0] in reserved:
            raise ValueError(f"conflicting serve argument {arg!r}; the benchmark controls host, port, and snapshot")


def read_child_port(sock):
    data = bytearray()
    while len(data) < 2:
        chunk = sock.recv(2 - len(data))
        if not chunk:
            raise RuntimeError("server closed the readiness socket before reporting its port")
        data.extend(chunk)
    port = int.from_bytes(data, "big")
    if not port:
        raise RuntimeError("server reported port 0")
    return port


@contextmanager
def owned_server(argv):
    parent, child = socket.socketpair()
    with parent, child:
        parent.settimeout(600)
        proc = subprocess.Popen(
            argv, stdin=child, stdout=subprocess.DEVNULL,
            env={**os.environ, "LUNATIC_PROXY_CHILD": "1"},
        )
        try:
            child.close()
            port = read_child_port(parent)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30):
                pass
            yield port
        finally:
            # Closing the socket first would exit through the parent watcher, skipping the flush.
            proc.terminate()
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def require_snapshot(path):
    if path.is_file():
        size = path.stat().st_size
        if size > 0:
            return size
    raise RuntimeError(f"server did not save a non-empty snapshot at {path}")


def reuse_verdict(warm, restored):
    if warm["text"] != restored["text"]:
        return "DIFF"
    cached = restored.get("cached")
    return "MATCH" if type(cached) is int and cached > 0 else "NO REUSE"


def model_status(port, model):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=30) as response:
        return json.load(response)["models"].get(model, {})


def eviction_observed(before, switched, restored):
    started = before.get("started_ms")
    restored_started = restored.get("started_ms")
    return (
        before.get("status") == "loaded"
        and type(started) is int
        and switched.get("status") == "unloaded"
        and restored.get("status") == "loaded"
        and type(restored_started) is int
        and restored_started != started
    )


def chat(port, msgs, max_tokens, model):
    out, secs, hdr = post(port, "/v1/chat/completions", {
        "model": model, "temperature": 0.0, "max_tokens": max_tokens, "reasoning_effort": "none",
        "messages": msgs,
    })
    u = out["usage"]
    return {
        "secs": round(secs, 3),
        "prompt_tokens": u["prompt_tokens"],
        "cached": u.get("prompt_tokens_details", {}).get("cached_tokens"),
        "completion_tokens": u["completion_tokens"],
        "prefix_status": hdr.get("x-lunatic-prefix-status"),
        "text": out["choices"][0]["message"]["content"],
    }


def build_msgs(filler_lines):
    code = "".join(CODE_LINE.format(i=i) for i in range(filler_lines))
    user1 = f"Here is src/handlers.rs:\n\n```rust\n{code}```\n\nHow many handler functions does the file define? Answer with one number."
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user1}]
    return msgs


def calibrate(port, tokens, model):
    probe, _, _ = post(port, "/v1/messages/count_tokens", {"model": model, "messages": build_msgs(1000)})
    per_line = max(1, probe["input_tokens"] / 1000)
    return max(1, round((tokens - 200) / per_line))


def run_turns(a, port):
    if a.turn2_file and a.turn2_file.exists():
        print(f"turn2 replay:    {chat(port, json.loads(a.turn2_file.read_text()), a.max_tokens, a.model)}")
        return None
    filler = calibrate(port, a.tokens, a.model)
    msgs = build_msgs(filler)
    t1 = chat(port, msgs, a.max_tokens, a.model)
    print(f"turn1 cold:      {t1}")
    turn2 = msgs + [
        {"role": "assistant", "content": t1["text"]},
        {"role": "user", "content": "Tool result: `grep -c 'fn handler_' src/handlers.rs` printed the same number. Now rename every handler to `route_{i}` and tell me the sed command only."},
    ]
    t2 = chat(port, turn2, a.max_tokens, a.model)
    print(f"turn2 warm:      {t2}")

    if a.turn2_file:
        a.turn2_file.write_text(json.dumps(turn2))
    return turn2, t2


def report_reuse(warm, restored):
    print(f"turn2 restored:  {restored}")
    verdict = reuse_verdict(warm, restored)
    print(f"output and prefix reuse: {verdict}")
    return verdict != "MATCH"


def run_external(a):
    turns = run_turns(a, a.port)
    if turns is None or not a.switch_model:
        if turns is None:
            print("note: replay-only external turn2 (no reuse verdict computed)")
        return 0
    turn2, warm = turns
    before = model_status(a.port, a.model)
    sw = chat(a.port, [{"role": "user", "content": "Say hi."}], 1, a.switch_model)
    print(f"switch to {a.switch_model}: {sw['secs']}s")
    switched = model_status(a.port, a.model)
    if switched.get("status") == "unloaded":
        restored = chat(a.port, turn2, a.max_tokens, a.model)
        if eviction_observed(before, switched, model_status(a.port, a.model)):
            return report_reuse(warm, restored)
    print(f"{a.model}: eviction not observed")
    return 1


def run_owned(a, snapshot):
    if a.restart and a.turn2_file and a.turn2_file.exists():
        raise ValueError("--restart cannot replay an existing --turn2-file without a reuse verdict")
    argv = [a.bin, "serve", *a.serve_args, "--host", "127.0.0.1", "--port", "0"]
    if snapshot is not None:
        snapshot = snapshot.absolute()
        snapshot.unlink(missing_ok=True)
        argv += ["--kv-snapshot", str(snapshot)]

    with owned_server(argv) as port:
        turns = run_turns(a, port)
        t0 = time.perf_counter()
    if not a.restart or turns is None:
        return 0

    print(f"sigterm -> exit: {time.perf_counter() - t0:.3f}s (includes snapshot dump)")
    print(f"snapshot: {snapshot} size={require_snapshot(snapshot)}")
    t0 = time.perf_counter()
    turn2, warm = turns
    with owned_server(argv) as port:
        print(f"restart -> ready: {time.perf_counter() - t0:.3f}s (weight load + snapshot restore)")
        restored = chat(port, turn2, a.max_tokens, a.model)
    return report_reuse(warm, restored)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081, help="port of an external server or proxy")
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--model", default="default", help="request model id (use a registry id with --switch-model)")
    ap.add_argument("--switch-model", help="proxy: switch to this model after turn 2 and verify eviction before testing reuse")
    ap.add_argument("--restart", action="store_true", help="restart an owned server and send turn 2 first")
    ap.add_argument("--turn2-file", type=Path, help="write turn 2's messages here, or replay them if the file already exists")
    ap.add_argument("--snapshot", type=Path, help="snapshot path, cleared before the first launch")
    ap.add_argument("--bin", default=os.environ.get("LUNATIC_BIN", "lunatic-local"), help="server executable")
    ap.add_argument("serve_args", nargs=argparse.REMAINDER, help="model path followed by serve arguments")
    a = ap.parse_args()
    if a.serve_args[:1] == ["--"]:
        a.serve_args.pop(0)

    if not a.serve_args:
        if a.restart or a.snapshot is not None:
            ap.error("--restart and --snapshot require serve arguments beginning with a model path")
        return run_external(a)
    if a.switch_model:
        ap.error("--switch-model requires an external proxy")
    try:
        validate_serve_args(a.serve_args)
    except ValueError as e:
        ap.error(str(e))

    temp_dir = tempfile.TemporaryDirectory() if a.restart and a.snapshot is None else nullcontext()
    with temp_dir as directory:
        snapshot = Path(directory) / "snapshot.kv" if directory is not None else a.snapshot
        return run_owned(a, snapshot)


if __name__ == "__main__":
    raise SystemExit(main())
