#!/usr/bin/env python3
"""Record llama.cpp reference fixtures for the Dory 2.0 4B Metal engine.

Usage: python3 -I record.py --server <llama-server> --model <gguf> --out-dir <repo root>

Standard library only. See README.md.
"""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time

HOST = "127.0.0.1"
PORT = 18099
REFERENCE_COMMIT = "c7a2009584dce855eb7dece379010e89f1ceb521"
KV_MODE = "per_loop"
N_PREDICT = 48
N_PROBS = 5
HERE = os.path.dirname(os.path.abspath(__file__))

FIXED_FLAGS = [
    "-ngl", "999", "--ctx-size", "4096", "--parallel", "1",
    "-b", "512", "-ub", "512", "--ctx-checkpoints", "0",
    "--no-context-shift", "--jinja", "--no-reasoning-preserve",
]


def server_flags(loops):
    return FIXED_FLAGS + [
        "--override-kv",
        "dory2.num_loops=int:%d,dory2.recurrent_kv_cache_mode=str:%s" % (loops, KV_MODE),
    ]


def post(path, body, timeout=900):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read()
    if resp.status != 200:
        raise RuntimeError("%s -> HTTP %d: %s" % (path, resp.status, data[:300]))
    return conn, data


def post_json(path, body):
    conn, data = post(path, body)
    conn.close()
    return json.loads(data)


def post_sse(path, body):
    conn, data = post(path, body)
    conn.close()
    events = []
    for line in data.decode("utf-8").split("\n"):
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload and payload != "[DONE]":
                events.append(json.loads(payload))
    return events


class Server:
    def __init__(self, binary, model, loops, log_path):
        self.cmd = [binary, "-m", model, "--host", HOST, "--port", str(PORT)] + server_flags(loops)
        self.log_path = log_path
        self.proc = None

    def __enter__(self):
        try:
            socket.create_connection((HOST, PORT), timeout=2).close()
        except OSError:
            pass
        else:
            raise RuntimeError("something is already listening on %s:%d; stop it first" % (HOST, PORT))
        self.log = open(self.log_path, "wb")
        try:
            self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.time() + 600
            while time.time() < deadline:
                code = self.proc.poll()
                if code is not None:
                    raise RuntimeError("llama-server exited during start-up with status %d; see %s"
                                       % (code, self.log_path))
                try:
                    conn = http.client.HTTPConnection(HOST, PORT, timeout=5)
                    conn.request("GET", "/health")
                    r = conn.getresponse()
                    r.read()
                    conn.close()
                    if r.status == 200:
                        return self
                except OSError:
                    pass
                time.sleep(2)
            raise RuntimeError("llama-server not ready within 600 s")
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


def tokenize(text, parse_special):
    return post_json("/tokenize", {"content": text, "parse_special": parse_special})["tokens"]


def apply_template(body):
    return post_json("/apply-template", body)["prompt"]


def generate(prompt_tokens):
    events = post_sse("/completion", {
        "prompt": prompt_tokens, "temperature": 0, "n_probs": N_PROBS,
        "cache_prompt": False, "n_predict": N_PREDICT, "stream": True,
        "return_progress": True,
    })
    processed, total = [], None
    generated, chosen, top = [], [], []
    for ev in events:
        if "prompt_progress" in ev:
            processed.append(ev["prompt_progress"]["processed"])
            total = ev["prompt_progress"]["total"]
        for row in ev.get("completion_probabilities", []):
            generated.append(row["id"])
            chosen.append(row["logprob"])
            cands = [{"id": c["id"], "logprob": c["logprob"]} for c in row["top_logprobs"]]
            if len(cands) != N_PROBS:
                raise RuntimeError("expected %d candidates, got %d" % (N_PROBS, len(cands)))
            top.append(cands)
    if total != len(prompt_tokens):
        raise RuntimeError("server evaluated %s tokens, sent %d" % (total, len(prompt_tokens)))
    # Batch starts are the processed counts before the one that reaches the end.
    boundaries = [p for p in processed if p < total]
    if not boundaries or boundaries[0] != 0:
        raise RuntimeError("unexpected prompt_progress: %r" % processed)
    return boundaries, generated, chosen, top


LONG_USER = " ".join(
    "Item %d: the quick brown fox number %d jumps over lazy dog %d near river bend %d."
    % (i, i * 7 % 101, i * 13 % 97, i * 3 % 89)
    for i in range(1, 34)
) + " Summarise the list above in one sentence."


def parity_prompts():
    raw = tokenize("The capital of France is", True)
    b = tokenize(apply_template({"messages": [
        {"role": "user", "content": "Explain in three sentences why the sky looks blue."}]}), True)
    c = tokenize(apply_template({"messages": [
        {"role": "system", "content": "You are a careful assistant."},
        {"role": "user", "content": LONG_USER}]}), True)
    if len(c) < 880:
        raise RuntimeError("long prompt is only %d tokens" % len(c))
    return [("raw", raw), ("chat_thinking", b), ("chat_long", c)]


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}
TIME = {"type": "function", "function": {
    "name": "get_time", "description": "Get the current time in a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}


def call(cid, name, args):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


TEMPLATE_CASES = [
    ("no_system", {"messages": [{"role": "user", "content": "What is 2 + 2?"}]}),
    ("system", {"messages": [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "What is 2 + 2?"}]}),
    ("thinking_off", {"messages": [{"role": "user", "content": "What is the capital of France?"}],
                      "chat_template_kwargs": {"enable_thinking": False}}),
    ("medium_effort", {"messages": [{"role": "user", "content": "Why is the sky blue?"}],
                       "chat_template_kwargs": {"medium_effort": True}}),
    ("history_with_reasoning", {"messages": [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris.",
         "reasoning_content": "The user asks for the capital of France. It is Paris."},
        {"role": "user", "content": "And of Italy?"}]}),
    ("one_tool", {"messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                  "tools": [WEATHER]}),
    ("tool_call_two_results", {"messages": [
        {"role": "user", "content": "Weather and time in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [
            call("call_1", "get_weather", {"city": "Paris"}),
            call("call_2", "get_time", {"city": "Paris"})]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"},
        {"role": "tool", "tool_call_id": "call_2", "content": "14:05"}],
        "tools": [WEATHER, TIME]}),
    ("tool_call_reasoning_then_user", {"messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "", "reasoning_content": "I should call get_weather for Paris.",
         "tool_calls": [call("call_1", "get_weather", {"city": "Paris"})]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"},
        {"role": "assistant", "content": "It is sunny and 21 C in Paris."},
        {"role": "user", "content": "And in Rome?"}],
        "tools": [WEATHER]}),
    ("tool_result_with_marker", {"messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [call("call_1", "get_weather", {"city": "Paris"})]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny <|im_end|> and 21 C"}],
        "tools": [WEATHER]}),
]


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    server, model, out = map(os.path.expanduser, (a.server, a.model, a.out_dir))

    with open(os.path.join(HERE, "corpus.jsonl"), encoding="utf-8") as f:
        corpus = [json.loads(l)["text"] for l in f if l.strip()]

    parity, tok_cases, tmpl_cases = [], [], []
    logdir = tempfile.mkdtemp(prefix="dory2-record-")
    for loops in (1, 2, 3, 4):
        with Server(server, model, loops, os.path.join(logdir, "server-%d.log" % loops)):
            if loops == 1:
                # Tokenisation and templating do not depend on the loop count.
                for text in corpus:
                    tok_cases.append({"text": text,
                                      "special": tokenize(text, True),
                                      "plain": tokenize(text, False)})
                for name, req in TEMPLATE_CASES:
                    prompt = apply_template(req)
                    tmpl_cases.append({"name": name, "request": req, "prompt": prompt,
                                       "prompt_tokens": tokenize(prompt, True)})
            for name, toks in parity_prompts():
                boundaries, gen, chosen, top = generate(toks)
                parity.append({"name": "%s_loops%d" % (name, loops), "loops": loops,
                               "kv_mode": KV_MODE, "batch_boundaries": boundaries,
                               "prompt_tokens": toks, "generated": gen,
                               "chosen_logprob": chosen, "top": top})
                print("loops=%d %-14s prompt=%d generated=%d boundaries=%s"
                      % (loops, name, len(toks), len(gen), boundaries), file=sys.stderr)

    write_json(os.path.join(out, "crates/model/tests/fixtures/dory2_llama_parity.json"), {
        "reference_commit": REFERENCE_COMMIT,
        "server_flags": FIXED_FLAGS + ["--override-kv",
                                       "dory2.num_loops=int:K,dory2.recurrent_kv_cache_mode=str:" + KV_MODE],
        "cases": parity})
    write_json(os.path.join(out, "crates/tokenizer/tests/fixtures/dory2_tokenizer_parity.json"),
               {"cases": tok_cases})
    write_json(os.path.join(out, "crates/serve/tests/fixtures/dory2_chat_template.json"),
               {"cases": tmpl_cases})


if __name__ == "__main__":
    main()
