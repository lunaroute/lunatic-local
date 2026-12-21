#!/usr/bin/env python3
"""Check seeded text-only Responses SSE decode on a local lunatic-local server."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path


CODE = ("Write a complete Python implementation of a thread safe LRU cache with TTL and "
        "detailed unit tests. Start with imports. No explanation.")
PROSE = ("Write an in-depth technical essay of at least 1000 words explaining how modern "
         "databases use B-trees, transactions and write-ahead logs.")


def parse(events, start):
    chunks = []
    for now, event in events:
        if event["type"] in ("response.reasoning_text.delta", "response.function_call_arguments.delta"):
            raise ValueError("cannot time non-text tokens using output text deltas")
        if event["type"] == "response.output_text.delta":
            if not chunks:
                first = now
            last = now
            chunks.append(event["delta"])
        elif event["type"] in ("response.completed", "response.incomplete"):
            response = event["response"]
            usage = response["usage"]
            tokens = usage["output_tokens"]
            text = "".join(chunks)
            if (not text or last <= first or tokens < 2 or len(response["output"]) != 1 or
                    usage.get("output_tokens_details", {}).get("reasoning_tokens") or
                    text != response["output"][-1]["content"][0]["text"]):
                raise ValueError("missing or inconsistent output text")
            return dict(model=response["model"], tokens=tokens, prompt=usage["input_tokens"],
                        cached=usage["input_tokens_details"]["cached_tokens"],
                        sha256=hashlib.sha256(text.encode()).hexdigest(),
                        ttft_ms=round((first - start) * 1000, 2),
                        decode_tps=round((tokens - 1) / (last - first), 3),
                        wall_tps=round(tokens / (now - start), 3))
    raise ValueError("SSE stream ended before a terminal response")


def compare(old, new):
    keys = ("case", "model", "prompt_sha256", "tokens", "prompt", "cached", "sha256")
    return bool(old) and len(old) == len(new) and all(a[k] == b[k] for a, b in zip(old, new) for k in keys)


def run(port, case, text, temperature, count):
    body = dict(model="default", store=False, stream=True, seed=42, top_k=20,
                temperature=temperature, top_p=.95 if temperature == 1 else .8,
                reasoning={"effort": "none"}, max_output_tokens=count, input=text)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/responses",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as stream:
        row = parse(((time.monotonic(), json.loads(line[6:])) for line in stream
                     if line.startswith(b"data: {")), start)
    if row["tokens"] != count:
        raise ValueError(f"{case} ended after {row['tokens']} of {count} tokens")
    return dict(case=case, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(), **row)


def self_test():
    delta = {"type": "response.output_text.delta", "delta": "AB"}
    response = {"model": "test", "usage": {"output_tokens": 3, "input_tokens": 7,
                "input_tokens_details": {"cached_tokens": 0}},
                "output": [{"content": [{"text": "ABAB"}]}]}
    events = [(1, delta), (3, delta), (4, {"type": "response.completed", "response": response})]
    row = dict(case="test", prompt_sha256="prompt", **parse(events, 0))
    assert row["decode_tps"] == 1 and row["wall_tps"] == .75
    assert compare([row], [row])
    assert not compare([row], [{**row, "sha256": "different"}])
    assert not compare([row], [{**row, "tokens": 2}])
    assert not compare([row], [{**row, "cached": 1}])
    assert not compare([row], [{**row, "prompt_sha256": "other"}])
    assert not compare([], [])
    reasoning = (0.5, {"type": "response.reasoning_text.delta", "delta": "thinking"})
    for invalid in (events[:-1], [reasoning, *events]):
        try:
            parse(invalid, 0)
        except ValueError:
            continue
        raise AssertionError("accepted a truncated or mixed stream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--compare", type=Path, help="reject nonmatching baseline JSON")
    parser.add_argument("--context-file", type=Path, help="run long prefix pair instead of short suite")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("SSE and comparison checks passed")
        return
    run(args.port, "warmup", "List all US states in alphabetical order.", 0, 24)
    if args.context_file:
        src = args.context_file.read_text()
        prefix = f"Review this inference code in detail, giving ten specific examples with detailed fixes.\n{src}\n"
        rows = [run(args.port, focus, prefix + f"Focus on {focus}.", 1, 256)
                for focus in ("correctness", "optimizations")]
    else:
        rows = [run(args.port, "code", CODE, 1, 128), run(args.port, "prose", PROSE, .7, 128),
                run(args.port, "greedy", CODE, 0, 96)]
    print(json.dumps(rows, indent=2))
    if args.compare and not compare(json.loads(args.compare.read_text()), rows):
        raise SystemExit("Model, prompt, cached prefix or output mismatch; do not compare rates")


if __name__ == "__main__":
    main()
