#!/usr/bin/env python3
"""KV snapshot switch-back benchmark: cold vs restored prefix reuse for one conversation.

Turn 1 is a cold coding prompt (~`--tokens` tokens); turn 2 appends the assistant reply, a tool
result and a new user message, which is what an agent sends next. Run turn 1 + turn 2 against a
server started without a snapshot, then (optionally) `--restart` with `--kv-snapshot` and send
turn 2 first: `cached_tokens` shows how much of the prompt the restored KV covered.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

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


def wait_ready(port, proc):
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2).close()
            return
        except Exception:
            if proc is not None and proc.poll() is not None:
                sys.exit(f"server exited: {proc.returncode}")
            time.sleep(0.2)


def chat(port, msgs, max_tokens, model="default"):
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


def build_msgs(tokens, filler_lines):
    code = "".join(CODE_LINE.format(i=i) for i in range(filler_lines))
    user1 = f"Here is src/handlers.rs:\n\n```rust\n{code}```\n\nHow many handler functions does the file define? Answer with one number."
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user1}]
    return msgs


def calibrate(port, tokens):
    probe, _, _ = post(port, "/v1/messages/count_tokens", {"model": "default", "messages": build_msgs(tokens, 1000)})
    per_line = max(1, probe["input_tokens"] / 1000)
    return max(1, round((tokens - 200) / per_line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--tokens", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--model", default="default", help="model id when talking to a proxy")
    ap.add_argument("--switch-model", help="proxy: send a one-token request to this model after turn 2 (evicting --model in an exclusive pool), then send turn 2 again")
    ap.add_argument("--restart", action="store_true", help="SIGTERM the server, restart it with the same argv and send turn 2 first")
    ap.add_argument("--turn2-file", help="JSON file: write turn 2's messages there before restarting, or send its messages to the running server and exit")
    ap.add_argument("--snapshot", default=None, help="--kv-snapshot path (adds it on restart)")
    ap.add_argument("serve_args", nargs="*", help="serve argv after `serve` (model path, --ctx, ...)")
    a = ap.parse_args()

    if a.turn2_file and os.path.exists(a.turn2_file):
        print(f"turn2 replay:    {chat(a.port, json.load(open(a.turn2_file)), a.max_tokens)}")
        return
    filler = calibrate(a.port, a.tokens)
    msgs = build_msgs(a.tokens, filler)
    t1 = chat(a.port, msgs, a.max_tokens, a.model)
    print(f"turn1 cold:      {t1}")
    turn2 = msgs + [
        {"role": "assistant", "content": t1["text"]},
        {"role": "user", "content": "Tool result: `grep -c 'fn handler_' src/handlers.rs` printed the same number. Now rename every handler to `route_{i}` and tell me the sed command only."},
    ]
    t2 = chat(a.port, turn2, a.max_tokens, a.model)
    print(f"turn2 warm:      {t2}")

    if a.turn2_file:
        json.dump(turn2, open(a.turn2_file, "w"))
    if a.switch_model:
        sw = chat(a.port, [{"role": "user", "content": "Say hi."}], 8, a.switch_model)
        print(f"switch to {a.switch_model}: {sw['secs']}s (main agent's model evicted)")
        t2r = chat(a.port, turn2, a.max_tokens, a.model)
        print(f"turn2 restored:  {t2r}")
        print(f"parity: {'MATCH' if t2r['text'] == t2['text'] else 'DIFF'}")
        return
    if not a.restart:
        return
    proc = subprocess.Popen(["pgrep", "-f", f"lunatic-local serve .*--port {a.port}"], stdout=subprocess.PIPE)
    pids = proc.communicate()[0].decode().split()
    proc = None
    for p in pids:
        cmdline = open(f"/proc/{p}/cmdline").read().split("\0")
        if "serve" in cmdline:
            proc = int(p)
            argv = [x for x in cmdline if x]
            break
    assert proc, "serve process not found"
    t0 = time.perf_counter()
    os.kill(proc, signal.SIGTERM)
    while subprocess.run(["kill", "-0", str(proc)], capture_output=True).returncode == 0:
        time.sleep(0.05)
    print(f"sigterm -> exit: {time.perf_counter() - t0:.3f}s (includes snapshot dump)")
    if a.snapshot and "--kv-snapshot" not in argv:
        argv.append("--kv-snapshot")
        argv.append(a.snapshot)
    if a.snapshot:
        st = os.stat(a.snapshot) if os.path.exists(a.snapshot) else None
        print(f"snapshot: {a.snapshot} size={st.st_size if st else None}")
    t0 = time.perf_counter()
    # A dead stderr would panic the server's request logging, so give the child its own log file.
    log_path = f"/tmp/lunatic-kv-restart-{a.port}.log"
    child = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=open(log_path, "w"))
    wait_ready(a.port, child)
    print(open(log_path).read().strip())
    print(f"restart -> ready: {time.perf_counter() - t0:.3f}s (weight load + snapshot restore)")
    t2r = chat(a.port, turn2, a.max_tokens)
    print(f"turn2 restored:  {t2r}")
    print(f"parity: {'MATCH' if t2r['text'] == t2['text'] else 'DIFF'}")
    print(open(log_path).read().strip().splitlines()[-2:])


if __name__ == "__main__":
    main()
