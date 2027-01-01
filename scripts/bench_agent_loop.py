#!/usr/bin/env python3
"""Concurrent multi-turn agent-loop benchmark for OpenAI-compatible LLM servers.

Drives staggered concurrent multi-turn agent streams against any `/v1/chat/completions`
endpoint (`lunatic-local` or Splash) using Python 3 stdlib only:
  - Distinct per-agent repository contexts (~16K-24K tokens by default) so agents
    cannot collapse onto a single prefix cache bank.
  - Growing multi-turn histories (+1K-3K tokens/turn of simulated tool output)
    separated by configurable tool execution pauses.
  - Both follow-up patterns:
      * `append_only`: thinking disabled (`enable_thinking: false`,
        `reasoning_effort: "none"`); Turn N+1 keeps Turn N's reply verbatim and
        appends tool output.
      * `thinking_stripped`: thinking enabled (`enable_thinking: true`,
        `reasoning_effort: <effort>`); Turn N+1 omits Turn N's reasoning so the
        prompt diverges right after Turn N's prompt/tool boundary.
  - Staggered cold-start long-prompt intruder (~24K-32K tokens) triggered while
    peers are actively decoding, measuring per-token SSE inter-token gaps during
    the concurrent cold prefill window.

Usage:
  python3 scripts/bench_agent_loop.py --url http://127.0.0.1:8091 \\
      --label glimmer-baseline --json local/bench-agent-loop/glimmer.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any


# ---------------------------------------------------------------------------
# Pure metrics & prompt-generation helpers (unit-tested)
# ---------------------------------------------------------------------------


def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile in [0, 100]; returns None for empty input."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def summarize_gaps_ms(gaps_ms: list[float]) -> dict[str, Any]:
    if not gaps_ms:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    return {
        "count": len(gaps_ms),
        "p50_ms": round(percentile(gaps_ms, 50.0) or 0.0, 2),
        "p95_ms": round(percentile(gaps_ms, 95.0) or 0.0, 2),
        "max_ms": round(max(gaps_ms), 2),
    }


def compute_gaps_ms(
    timestamps_s: list[float],
    overlap_windows: list[tuple[float, float]] | None = None,
) -> list[float]:
    """Compute consecutive inter-token gaps in milliseconds.

    When `overlap_windows` is provided, returns only gaps `[t[i-1], t[i]]` that
    strictly overlap at least one `(win_start, win_end)` window (`a < win_end and b > win_start`),
    which captures both tokens arriving during the window and long decode stalls
    that span across the window.
    """
    if len(timestamps_s) < 2:
        return []
    out: list[float] = []
    for i in range(1, len(timestamps_s)):
        a = timestamps_s[i - 1]
        b = timestamps_s[i]
        if overlap_windows is not None:
            if not any(a < w_end and b > w_start for (w_start, w_end) in overlap_windows):
                continue
        out.append(max(0.0, (b - a) * 1000.0))
    return out


def merge_intervals_duration(intervals: list[tuple[float, float]]) -> float:
    """Total union length of closed intervals `(start, end)` with `end > start`."""
    valid = sorted((s, e) for (s, e) in intervals if e > s)
    if not valid:
        return 0.0
    total = 0.0
    cur_s, cur_e = valid[0]
    for s, e in valid[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


_DOMAINS = (
    ("ledger", "LedgerEntry", "reconcile_batch", "account_shard", "settlement_window"),
    ("scheduler", "JobSpec", "dispatch_wave", "worker_pool", "lease_timeout"),
    ("storage", "PageFrame", "compact_segment", "wal_cursor", "flush_barrier"),
    ("routing", "EdgeRule", "evaluate_policy", "upstream_ring", "retry_budget"),
    ("telemetry", "SpanRecord", "aggregate_bucket", "ingest_queue", "sample_gate"),
    ("compiler", "IrBlock", "lower_schedule", "reg_allocator", "spill_budget"),
)

_VERBS = (
    "validate", "checkpoint", "hydrate", "partition", "throttle", "evict",
    "rebalance", "snapshot", "coalesce", "verify", "serialize", "dispatch",
)

_NOUNS = (
    "cursor", "manifest", "journal", "index", "quorum", "epoch",
    "window", "pipeline", "buffer", "ticket", "barrier", "descriptor",
)


def _deterministic_rng(key: str) -> random.Random:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def build_repo_context(agent_id: str, target_tokens: int, run_id: str) -> str:
    """Generate a deterministic, realistic per-agent synthetic codebase context.

    Calibrated around ~4.0 characters per token for BPE code tokenizers. Starts
    with a unique header (`run_id` + `agent_id`) so agents occupy distinct prefix
    cache entries and consecutive runs do not accidentally reuse stale caches.
    """
    target_chars = max(256, int(target_tokens * 4.0))
    rng = _deterministic_rng(f"{run_id}:{agent_id}:repo")
    dom_idx = int(hashlib.sha256(agent_id.encode("utf-8")).hexdigest()[:4], 16) % len(_DOMAINS)
    pkg, cls_base, fn_base, field_a, field_b = _DOMAINS[dom_idx]

    parts: list[str] = [
        f"# Repository Snapshot: {pkg}-{agent_id} (run={run_id})\n"
        f"# Purpose: Production service codebase under active code review and refactoring.\n"
        f"# Style: Deterministic identifiers, strict invariants, explicit error handling.\n\n"
    ]
    cur_len = len(parts[0])
    file_no = 0
    while cur_len < target_chars:
        file_no += 1
        verb = rng.choice(_VERBS)
        noun = rng.choice(_NOUNS)
        mod_name = f"{pkg}_{verb}_{noun}_{file_no:03d}"
        cls_name = f"{cls_base}{file_no:03d}"
        thresh = rng.randint(16, 4096)
        retries = rng.randint(2, 9)
        code = (
            f"## File: src/{pkg}/{mod_name}.py\n"
            f"```python\n"
            f"\"\"\"Module {mod_name} for {agent_id} ({pkg} subsystem, revision {run_id}-{file_no}).\"\"\"\n"
            f"from dataclasses import dataclass\n"
            f"from typing import Optional\n\n"
            f"@dataclass\n"
            f"class {cls_name}:\n"
            f"    {field_a}: str\n"
            f"    {field_b}: int = {thresh}\n"
            f"    max_retries: int = {retries}\n"
            f"    active_epoch: int = {rng.randint(1, 999)}\n"
            f"    checksum_tag: str = \"{agent_id}-{file_no:03d}-{rng.randint(1000, 9999)}\"\n\n"
            f"def {fn_base}_{file_no:03d}(item: {cls_name}, pending: list[int], limit: int = {thresh}) -> dict:\n"
            f"    \"\"\"Run {verb} over {noun} entries while preserving monotonicity.\"\"\"\n"
            f"    accepted = []\n"
            f"    rejected = 0\n"
            f"    running_sum = 0\n"
            f"    for idx, val in enumerate(pending):\n"
            f"        if val < 0 or val > limit:\n"
            f"            rejected += 1\n"
            f"            continue\n"
            f"        if running_sum + val > item.{field_b} * (item.max_retries + 1):\n"
            f"            break\n"
            f"        running_sum += val\n"
            f"        accepted.append((idx, val, item.active_epoch))\n"
            f"    return {{\n"
            f"        \"module\": \"{mod_name}\",\n"
            f"        \"accepted\": len(accepted),\n"
            f"        \"rejected\": rejected,\n"
            f"        \"sum\": running_sum,\n"
            f"        \"tag\": item.checksum_tag,\n"
            f"    }}\n"
            f"```\n\n"
        )
        parts.append(code)
        cur_len += len(code)

    text = "".join(parts)
    if len(text) > target_chars:
        text = text[:target_chars]
    return text


def build_tool_output(agent_id: str, turn: int, target_tokens: int, run_id: str) -> str:
    """Generate realistic growing tool output (~1K-3K tokens) for follow-up turns."""
    target_chars = max(128, int(target_tokens * 4.0))
    rng = _deterministic_rng(f"{run_id}:{agent_id}:tool:{turn}")
    parts: list[str] = [
        f"[Tool output from test_runner & git_diff — {agent_id} turn {turn}]\n"
        f"Command: pytest -vv tests/test_{agent_id.replace('-', '_')}_suite.py\n"
    ]
    cur_len = len(parts[0])
    case_no = 0
    while cur_len < target_chars:
        case_no += 1
        verb = rng.choice(_VERBS)
        noun = rng.choice(_NOUNS)
        lat_ms = round(rng.uniform(1.2, 84.5), 2)
        status = "FAILED" if (case_no % 11 == 0) else "PASSED"
        line = (
            f"tests/test_{noun}_{case_no:03d}.py::test_{verb}_{noun}_boundary_{turn}_{case_no:03d} "
            f"{status} [{lat_ms:5.2f}ms] "
            f"epoch={rng.randint(10, 999)} rows={rng.randint(64, 8192)} "
            f"checksum={rng.randint(100000, 999999)}\n"
        )
        if status == "FAILED":
            line += (
                f"  AssertionError: expected monotonic watermark >= {rng.randint(100, 500)}, "
                f"observed drift={rng.randint(3, 47)} on shard {agent_id}-{case_no:02d}\n"
            )
        parts.append(line)
        cur_len += len(line)
    parts.append(
        f"\nTurn {turn} instructions: Inspect the failing boundary cases above, explain the root cause "
        f"across affected modules in detail, propose exact code changes with line-by-line rationale, "
        f"and list verification tests to run next.\n"
    )
    text = "".join(parts)
    if len(text) > target_chars + 240:
        text = text[:target_chars] + "\n" + parts[-1]
    return text


def append_followup_turn(
    messages: list[dict[str, Any]],
    *,
    pattern: str,
    assistant_content: str,
    assistant_reasoning: str,
    tool_output: str,
) -> list[dict[str, Any]]:
    """Build the next turn's message list according to the requested follow-up pattern.

    - `append_only`: keeps the assistant's reply (no reasoning is generated when
      thinking is disabled) and appends the tool output as the next user message.
    - `thinking_stripped`: explicitly omits `reasoning_content` (keeping only the
      visible assistant content, or a short deterministic fallback if thinking
      exhausted `max_tokens` before emitting visible content), so the rendered
      prompt diverges right at the end of Turn N's prompt.
    """
    nxt = [dict(m) for m in messages]
    content = assistant_content.strip()
    if not content:
        if pattern == "thinking_stripped":
            content = "Reviewed the current diagnostics and requested the next test batch."
        else:
            content = "Acknowledged."
    # Neither pattern injects reasoning_content into history: append_only runs with
    # thinking disabled so no reasoning tokens were emitted; thinking_stripped runs
    # with thinking enabled and drops reasoning from history.
    _ = assistant_reasoning
    nxt.append({"role": "assistant", "content": content})
    nxt.append({"role": "user", "content": tool_output})
    return nxt


# ---------------------------------------------------------------------------
# HTTP / SSE client (OpenAI-compatible: lunatic-local and Splash)
# ---------------------------------------------------------------------------


def fetch_first_model_id(url: str, timeout_s: float = 30.0) -> tuple[str, dict[str, Any]]:
    req = urllib.request.Request(url.rstrip("/") + "/v1/models")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data") or []
    if not items or not items[0].get("id"):
        raise RuntimeError(f"/v1/models returned no model id: {data}")
    return str(items[0]["id"]), data


def stream_chat_turn(
    *,
    url: str,
    model: str,
    agent_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    thinking: bool,
    effort: str,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    timeout_s: float,
    t0: float,
    on_delta: Any = None,
) -> dict[str, Any]:
    """Stream one `/v1/chat/completions` turn and capture per-event SSE timestamps."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0.0:
        body["top_p"] = top_p
        body["top_k"] = top_k
    if thinking:
        body["enable_thinking"] = True
        body["reasoning_effort"] = effort
    else:
        body["enable_thinking"] = False
        body["reasoning_effort"] = "none"

    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": f"bench-agent-loop/{agent_id}",
        },
    )

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    event_ts: list[float] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None
    done = False

    t_start = time.monotonic() - t0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            if raw.startswith(b"data: [DONE]"):
                done = True
                break
            if not raw.startswith(b"data: "):
                continue
            ev = json.loads(raw[6:].decode("utf-8"))
            if "error" in ev:
                raise RuntimeError(f"server error: {ev['error']}")
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = str(ch["finish_reason"])
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tc = delta.get("tool_calls")
                if c or r or tc:
                    now = time.monotonic() - t0
                    event_ts.append(now)
                    if on_delta is not None:
                        on_delta(len(event_ts), now)
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)

    t_end = time.monotonic() - t0
    if not done:
        raise RuntimeError("SSE stream terminated without data: [DONE]")
    if usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None:
        raise RuntimeError(f"missing usage counts in SSE stream (usage={usage})")

    prompt_tokens = int(usage["prompt_tokens"])
    output_tokens = int(usage["completion_tokens"])
    prompt_details = usage.get("prompt_tokens_details") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    cached_tokens = int(prompt_details.get("cached_tokens") or timings.get("cache_n") or 0)
    reasoning_tokens = comp_details.get("reasoning_tokens")
    uncached_tokens = max(0, prompt_tokens - cached_tokens)

    t_first = event_ts[0] if event_ts else t_end
    t_last = event_ts[-1] if event_ts else t_end
    ttft_s = max(0.0, t_first - t_start)
    decode_wall_s = max(0.0, t_end - t_first)
    decode_span_s = max(0.0, t_last - t_first)
    wall_s = max(0.0, t_end - t_start)

    gen_tps = round(output_tokens / decode_wall_s, 2) if (output_tokens > 0 and decode_wall_s > 0) else 0.0
    gen_tps_span = (
        round((output_tokens - 1) / decode_span_s, 2)
        if (output_tokens > 1 and decode_span_s > 0)
        else gen_tps
    )
    prompt_tps = round(uncached_tokens / ttft_s, 1) if (uncached_tokens > 0 and ttft_s > 0) else 0.0
    cache_hit_pct = round(100.0 * cached_tokens / prompt_tokens, 2) if prompt_tokens > 0 else 0.0

    return {
        "t_start": round(t_start, 4),
        "t_first": round(t_first, 4),
        "t_last": round(t_last, 4),
        "t_end": round(t_end, 4),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "uncached_tokens": uncached_tokens,
        "cache_hit_pct": cache_hit_pct,
        "output_tokens": output_tokens,
        "reasoning_tokens": int(reasoning_tokens) if reasoning_tokens is not None else None,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 4),
        "decode_wall_s": round(decode_wall_s, 4),
        "decode_span_s": round(decode_span_s, 4),
        "wall_s": round(wall_s, 4),
        "gen_tps": gen_tps,
        "gen_tps_span": gen_tps_span,
        "prompt_tps": prompt_tps,
        "sse_events": len(event_ts),
        "event_timestamps_s": event_ts,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "content_sha256": hashlib.sha256("".join(content_parts).encode("utf-8")).hexdigest(),
        "reasoning_sha256": hashlib.sha256("".join(reasoning_parts).encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Aggregation & reporting
# ---------------------------------------------------------------------------


def summarize_run(turns: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    """Compute all benchmark summary statistics from completed turn records."""
    peer_turns = [t for t in turns if t["pattern"] != "cold_intruder"]
    intruder_turns = [t for t in turns if t["pattern"] == "cold_intruder"]
    cold_windows = [
        (float(t["t_start"]), float(t["t_first"]))
        for t in intruder_turns
        if float(t["t_first"]) > float(t["t_start"])
    ]

    all_peer_gaps_ms: list[float] = []
    overlap_peer_gaps_ms: list[float] = []
    for t in peer_turns:
        ts = t.get("event_timestamps_s") or []
        gaps = compute_gaps_ms(ts)
        ov_gaps = compute_gaps_ms(ts, overlap_windows=cold_windows) if cold_windows else []
        t["inter_token_gaps_ms"] = summarize_gaps_ms(gaps)
        t["overlap_cold_prefill_gaps_ms"] = summarize_gaps_ms(ov_gaps)
        all_peer_gaps_ms.extend(gaps)
        overlap_peer_gaps_ms.extend(ov_gaps)

    for t in intruder_turns:
        ts = t.get("event_timestamps_s") or []
        t["inter_token_gaps_ms"] = summarize_gaps_ms(compute_gaps_ms(ts))
        t["overlap_cold_prefill_gaps_ms"] = summarize_gaps_ms([])

    warm_turns = [t for t in peer_turns if int(t["turn"]) >= 2]
    warm_prompt_tok = sum(int(t["prompt_tokens"]) for t in warm_turns)
    warm_cached_tok = sum(int(t["cached_tokens"]) for t in warm_turns)
    warm_ttfts = [float(t["ttft_s"]) for t in warm_turns]

    warm_by_pat: dict[str, Any] = {}
    for pat in sorted({t["pattern"] for t in warm_turns}):
        sub = [t for t in warm_turns if t["pattern"] == pat]
        pt = sum(int(x["prompt_tokens"]) for x in sub)
        ct = sum(int(x["cached_tokens"]) for x in sub)
        ttfts = [float(x["ttft_s"]) for x in sub]
        warm_by_pat[pat] = {
            "count": len(sub),
            "total_prompt_tokens": pt,
            "total_cached_tokens": ct,
            "cache_hit_pct": round(100.0 * ct / pt, 2) if pt > 0 else 0.0,
            "min_ttft_s": round(min(ttfts), 4) if ttfts else None,
            "median_ttft_s": round(statistics.median(ttfts), 4) if ttfts else None,
            "max_ttft_s": round(max(ttfts), 4) if ttfts else None,
        }

    per_agent_tps: dict[str, float] = {}
    for aid in sorted({t["agent_id"] for t in peer_turns}):
        vals = [float(t["gen_tps"]) for t in peer_turns if t["agent_id"] == aid and t["gen_tps"] > 0]
        if vals:
            per_agent_tps[aid] = round(statistics.median(vals), 2)
    all_gen_tps = [float(t["gen_tps"]) for t in turns if t["gen_tps"] > 0]

    total_prompt = sum(int(t["prompt_tokens"]) for t in turns)
    total_cached = sum(int(t["cached_tokens"]) for t in turns)
    total_out = sum(int(t["output_tokens"]) for t in turns)
    decode_union_s = merge_intervals_duration(
        [(float(t["t_first"]), float(t["t_end"])) for t in turns]
    )

    intruder_summary = None
    if intruder_turns:
        it = intruder_turns[0]
        intruder_summary = {
            "agent_id": it["agent_id"],
            "prompt_tokens": it["prompt_tokens"],
            "cached_tokens": it["cached_tokens"],
            "output_tokens": it["output_tokens"],
            "ttft_s": it["ttft_s"],
            "prompt_tps": it["prompt_tps"],
            "gen_tps": it["gen_tps"],
            "prefill_window_s": [it["t_start"], it["t_first"]],
        }

    return {
        "wall_s": round(wall_s, 3),
        "total_turns": len(turns),
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "overall_cache_hit_pct": round(100.0 * total_cached / total_prompt, 2) if total_prompt > 0 else 0.0,
        "warm_turns": {
            "count": len(warm_turns),
            "total_prompt_tokens": warm_prompt_tok,
            "total_cached_tokens": warm_cached_tok,
            "cache_hit_pct": round(100.0 * warm_cached_tok / warm_prompt_tok, 2) if warm_prompt_tok > 0 else 0.0,
            "min_ttft_s": round(min(warm_ttfts), 4) if warm_ttfts else None,
            "median_ttft_s": round(statistics.median(warm_ttfts), 4) if warm_ttfts else None,
            "p95_ttft_s": round(percentile(warm_ttfts, 95.0) or 0.0, 4) if warm_ttfts else None,
            "max_ttft_s": round(max(warm_ttfts), 4) if warm_ttfts else None,
        },
        "warm_turns_by_pattern": warm_by_pat,
        "cold_intruder": intruder_summary,
        "decode_gaps_overall_ms": summarize_gaps_ms(all_peer_gaps_ms),
        "decode_gaps_during_cold_prefill_ms": summarize_gaps_ms(overlap_peer_gaps_ms),
        "per_stream_decode_tps": {
            "by_agent_median": per_agent_tps,
            "min": round(min(all_gen_tps), 2) if all_gen_tps else None,
            "median": round(statistics.median(all_gen_tps), 2) if all_gen_tps else None,
            "max": round(max(all_gen_tps), 2) if all_gen_tps else None,
        },
        "aggregate_output_tokens": total_out,
        "aggregate_tps": round(total_out / wall_s, 2) if wall_s > 0 else 0.0,
        "aggregate_active_decode_tps": round(total_out / decode_union_s, 2) if decode_union_s > 0 else 0.0,
        "decode_union_s": round(decode_union_s, 3),
    }


def format_summary_table(result: dict[str, Any]) -> str:
    """Format a compact, readable CLI summary table."""
    lines: list[str] = []
    s = result["summary"]
    lines.append(
        f"=== Agent Loop Benchmark: {result['label']} | model={result['model']} | wall={s['wall_s']}s ==="
    )
    header = (
        f"{'Agent':22} {'Pattern':17} {'T':>2} {'Prompt':>7} {'Cached':>7} {'Hit%':>6} "
        f"{'TTFT(s)':>8} {'Out':>5} {'Gen(t/s)':>9} {'p95Gap':>8} {'MaxGap':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for t in result["turns"]:
        gaps = t.get("inter_token_gaps_ms") or {}
        p95 = f"{gaps['p95_ms']:.1f}ms" if gaps.get("p95_ms") is not None else "-"
        mx = f"{gaps['max_ms']:.1f}ms" if gaps.get("max_ms") is not None else "-"
        lines.append(
            f"{t['agent_id']:22} {t['pattern']:17} {t['turn']:>2} {t['prompt_tokens']:>7} "
            f"{t['cached_tokens']:>7} {t['cache_hit_pct']:>5.1f}% {t['ttft_s']:>8.3f} "
            f"{t['output_tokens']:>5} {t['gen_tps']:>9.2f} {p95:>8} {mx:>8}"
        )
    lines.append("-" * len(header))
    wt = s["warm_turns"]
    lines.append(
        f"Warm cache hit (n={wt['count']}): {wt['total_cached_tokens']}/{wt['total_prompt_tokens']} "
        f"({wt['cache_hit_pct']:.2f}%) | warm TTFT med={wt['median_ttft_s']}s "
        f"p95={wt['p95_ttft_s']}s max={wt['max_ttft_s']}s"
    )
    for pat, pinfo in s["warm_turns_by_pattern"].items():
        lines.append(
            f"  pattern={pat:17} n={pinfo['count']} hit={pinfo['cache_hit_pct']:.2f}% "
            f"warm_ttft med={pinfo['median_ttft_s']}s max={pinfo['max_ttft_s']}s"
        )
    ov = s["decode_gaps_during_cold_prefill_ms"]
    oa = s["decode_gaps_overall_ms"]
    lines.append(
        f"Decode gaps (all peer tokens, n={oa['count']}): p50={oa['p50_ms']}ms p95={oa['p95_ms']}ms max={oa['max_ms']}ms"
    )
    lines.append(
        f"Cold-prefill overlap gap (n={ov['count']}): p50={ov['p50_ms']}ms p95={ov['p95_ms']}ms max={ov['max_ms']}ms"
    )
    if s["cold_intruder"]:
        ci = s["cold_intruder"]
        lines.append(
            f"Cold intruder: prompt={ci['prompt_tokens']} cached={ci['cached_tokens']} "
            f"ttft={ci['ttft_s']}s ({ci['prompt_tps']} tok/s) gen={ci['gen_tps']} tok/s "
            f"window=[{ci['prefill_window_s'][0]:.2f}s..{ci['prefill_window_s'][1]:.2f}s]"
        )
    ps = s["per_stream_decode_tps"]
    lines.append(
        f"Per-stream decode tok/s: med={ps['median']} [min={ps['min']}..max={ps['max']}] | "
        f"Aggregate: {s['aggregate_tps']} tok/s wall ({s['aggregate_active_decode_tps']} tok/s active decode, "
        f"{s['aggregate_output_tokens']} out toks)"
    )
    if result["errors"]:
        lines.append(f"ERRORS ({len(result['errors'])}):")
        for e in result["errors"]:
            lines.append(f"  - {e}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Concurrent benchmark orchestrator
# ---------------------------------------------------------------------------


def _assign_agent_patterns(num_agents: int, mode: str) -> list[str]:
    if mode == "append_only":
        return ["append_only"] * num_agents
    if mode == "thinking_stripped":
        return ["thinking_stripped"] * num_agents
    # Mixed: alternate so both patterns are exercised even for 2-4 agents
    return ["append_only" if (i % 2 == 0) else "thinking_stripped" for i in range(num_agents)]


def run_benchmark(
    *,
    url: str,
    model: str | None,
    label: str,
    num_agents: int,
    turns: int,
    pattern: str,
    base_tokens: int,
    turn_growth_tokens: int,
    cold_intruder: bool,
    cold_tokens: int,
    cold_on_turn: int,
    cold_delay_s: float | None,
    max_tokens: int,
    stagger_s: float,
    tool_pause_s: float,
    effort: str,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    timeout_s: float,
    run_id: str,
) -> dict[str, Any]:
    models_payload: dict[str, Any] = {}
    if not model or model == "auto":
        model, models_payload = fetch_first_model_id(url, timeout_s=min(30.0, timeout_s))
    else:
        try:
            _, models_payload = fetch_first_model_id(url, timeout_s=min(30.0, timeout_s))
        except Exception:
            models_payload = {}

    patterns = _assign_agent_patterns(num_agents, pattern)
    target_turn = max(1, min(turns, cold_on_turn))

    t0 = time.monotonic()
    records_lock = threading.Lock()
    turn_records: list[dict[str, Any]] = []
    errors: list[str] = []

    # Coordinate cold-start intruder launch so it hits active peer decoding
    trigger_cond = threading.Condition()
    target_turn_decoders: set[str] = set()
    target_turn_max_chunks = 0
    finished_agents = 0

    def note_delta(agent_id: str, turn_no: int, chunk_count: int) -> None:
        nonlocal target_turn_max_chunks
        if turn_no != target_turn:
            return
        with trigger_cond:
            target_turn_decoders.add(agent_id)
            if chunk_count > target_turn_max_chunks:
                target_turn_max_chunks = chunk_count
            trigger_cond.notify_all()

    def agent_worker(idx: int, pat: str) -> None:
        nonlocal finished_agents
        short_pat = "append" if pat == "append_only" else "strip"
        agent_id = f"agent-{idx}-{short_pat}"
        thinking = pat == "thinking_stripped"
        try:
            if idx > 0 and stagger_s > 0:
                time.sleep(idx * stagger_s)

            repo_ctx = build_repo_context(agent_id, target_tokens=base_tokens, run_id=run_id)
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        f"You are senior staff engineer {agent_id}. "
                        f"Always write thorough, concrete technical analyses with explicit module names, "
                        f"invariants, code patches, and test plans.\n\n{repo_ctx}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Perform an architectural audit of the {agent_id} repository above. "
                        f"Identify 5 concrete concurrency or boundary-validation risks across different "
                        f"modules, show exact function names and proposed fixes, and write a prioritized "
                        f"verification checklist."
                    ),
                },
            ]

            for turn_no in range(1, turns + 1):
                res = stream_chat_turn(
                    url=url,
                    model=model,
                    agent_id=agent_id,
                    messages=messages,
                    max_tokens=max_tokens,
                    thinking=thinking,
                    effort=effort,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed + idx * 100 + turn_no,
                    timeout_s=timeout_s,
                    t0=t0,
                    on_delta=lambda n, _ts, _aid=agent_id, _tn=turn_no: note_delta(_aid, _tn, n),
                )
                rec = {
                    "agent_id": agent_id,
                    "pattern": pat,
                    "turn": turn_no,
                    **{k: v for k, v in res.items() if k not in ("content", "reasoning")},
                    "content_chars": len(res["content"]),
                    "reasoning_chars": len(res["reasoning"]),
                }
                with records_lock:
                    turn_records.append(rec)

                if turn_no < turns:
                    if tool_pause_s > 0:
                        time.sleep(tool_pause_s)
                    tool_out = build_tool_output(
                        agent_id, turn=turn_no + 1, target_tokens=turn_growth_tokens, run_id=run_id
                    )
                    messages = append_followup_turn(
                        messages,
                        pattern=pat,
                        assistant_content=res["content"],
                        assistant_reasoning=res["reasoning"],
                        tool_output=tool_out,
                    )
        except Exception as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            with records_lock:
                errors.append(f"{agent_id}: {type(exc).__name__}: {exc}")
        finally:
            with trigger_cond:
                finished_agents += 1
                trigger_cond.notify_all()

    def cold_intruder_worker() -> None:
        agent_id = "cold-intruder"
        try:
            if cold_delay_s is not None:
                if cold_delay_s > 0:
                    time.sleep(cold_delay_s)
            else:
                want_peers = min(2, num_agents)
                with trigger_cond:
                    while (
                        len(target_turn_decoders) < want_peers
                        and target_turn_max_chunks < 3
                        and finished_agents < num_agents
                    ):
                        trigger_cond.wait(timeout=0.25)

            repo_ctx = build_repo_context(agent_id, target_tokens=cold_tokens, run_id=run_id)
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"You are an independent incident-response reviewer ({agent_id}). "
                        f"Produce a detailed technical summary.\n\n{repo_ctx}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Summarize the top 4 failure modes across the modules in this repository, "
                        "quoting specific module names, thresholds, and suggested hardening steps."
                    ),
                },
            ]
            res = stream_chat_turn(
                url=url,
                model=model,
                agent_id=agent_id,
                messages=messages,
                max_tokens=max_tokens,
                thinking=False,
                effort="none",
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed + 9999,
                timeout_s=timeout_s,
                t0=t0,
            )
            rec = {
                "agent_id": agent_id,
                "pattern": "cold_intruder",
                "turn": 1,
                **{k: v for k, v in res.items() if k not in ("content", "reasoning")},
                "content_chars": len(res["content"]),
                "reasoning_chars": len(res["reasoning"]),
            }
            with records_lock:
                turn_records.append(rec)
        except Exception as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            with records_lock:
                errors.append(f"{agent_id}: {type(exc).__name__}: {exc}")

    threads: list[threading.Thread] = [
        threading.Thread(target=agent_worker, args=(i, pat), daemon=True)
        for i, pat in enumerate(patterns)
    ]
    if cold_intruder:
        threads.append(threading.Thread(target=cold_intruder_worker, daemon=True))

    for th in threads:
        th.start()
    for th in threads:
        th.join()

    wall_s = time.monotonic() - t0
    turn_records.sort(key=lambda r: (r["agent_id"], r["turn"]))
    summary = summarize_run(turn_records, wall_s)

    # Strip raw per-event timestamp arrays from JSON? Keep concise summary + timestamps
    # rounded to 4 decimals so downstream analyzers can plot timelines if needed.
    for r in turn_records:
        r["event_timestamps_s"] = [round(x, 4) for x in r["event_timestamps_s"]]

    return {
        "label": label,
        "url": url,
        "model": model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "agents": num_agents,
            "turns": turns,
            "pattern": pattern,
            "base_tokens": base_tokens,
            "turn_growth_tokens": turn_growth_tokens,
            "cold_intruder": cold_intruder,
            "cold_tokens": cold_tokens,
            "cold_on_turn": target_turn,
            "cold_delay_s": cold_delay_s,
            "max_tokens": max_tokens,
            "stagger_s": stagger_s,
            "tool_pause_s": tool_pause_s,
            "effort": effort,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": seed,
            "run_id": run_id,
        },
        "models_endpoint": models_payload,
        "summary": summary,
        "turns": turn_records,
        "errors": errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8091", help="OpenAI-compatible server base URL")
    p.add_argument("--model", default="auto", help="Model id (default: auto-detect from /v1/models)")
    p.add_argument("--label", default="agent-loop", help="Run label for table & JSON output")
    p.add_argument("--agents", type=int, default=3, help="Number of concurrent multi-turn agents (default: 3)")
    p.add_argument("--turns", type=int, default=3, help="Turns per agent (default: 3)")
    p.add_argument(
        "--pattern",
        choices=("mixed", "append_only", "thinking_stripped"),
        default="mixed",
        help="Follow-up turn pattern across agents (default: mixed)",
    )
    p.add_argument("--base-tokens", type=int, default=18000, help="Target Turn 1 prompt tokens per agent")
    p.add_argument("--turn-growth-tokens", type=int, default=1500, help="Target tool output tokens added per turn")
    p.add_argument("--no-cold-intruder", action="store_true", help="Disable the staggered cold-start long prompt")
    p.add_argument("--cold-tokens", type=int, default=28000, help="Target prompt tokens for the cold intruder")
    p.add_argument("--cold-on-turn", type=int, default=2, help="Launch cold intruder once peers decode this turn")
    p.add_argument("--cold-delay-s", type=float, default=None, help="Fixed delay (s) before launching cold intruder")
    p.add_argument("--max-tokens", type=int, default=600, help="max_tokens per turn (default: 600)")
    p.add_argument("--stagger-s", type=float, default=0.5, help="Launch stagger (s) between agents")
    p.add_argument("--tool-pause-s", type=float, default=0.5, help="Simulated tool pause (s) between turns")
    p.add_argument("--effort", default="low", help="reasoning_effort for thinking_stripped turns (default: low)")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    p.add_argument("--top-p", type=float, default=0.95, help="top_p when temperature > 0")
    p.add_argument("--top-k", type=int, default=64, help="top_k when temperature > 0")
    p.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    p.add_argument("--timeout-s", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    p.add_argument("--run-id", default=None, help="Unique salt for context generation (default: random uuid4)")
    p.add_argument("--json", type=pathlib.Path, default=None, help="Write full JSON results to this path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.agents < 1:
        raise SystemExit("--agents must be >= 1")
    if args.turns < 1:
        raise SystemExit("--turns must be >= 1")
    run_id = args.run_id or uuid.uuid4().hex[:8]

    result = run_benchmark(
        url=args.url,
        model=args.model,
        label=args.label,
        num_agents=args.agents,
        turns=args.turns,
        pattern=args.pattern,
        base_tokens=args.base_tokens,
        turn_growth_tokens=args.turn_growth_tokens,
        cold_intruder=not args.no_cold_intruder,
        cold_tokens=args.cold_tokens,
        cold_on_turn=args.cold_on_turn,
        cold_delay_s=args.cold_delay_s,
        max_tokens=args.max_tokens,
        stagger_s=args.stagger_s,
        tool_pause_s=args.tool_pause_s,
        effort=args.effort,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        timeout_s=args.timeout_s,
        run_id=run_id,
    )
    print(format_summary_table(result), flush=True)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
