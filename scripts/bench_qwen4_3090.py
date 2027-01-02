#!/usr/bin/env python3
"""Bounded, serial Qwen4 CUDA tuning sweep; never changes GPU clocks or engine defaults.

Candidates JSON: {"baseline": {}, "no_mixer_aux": {"LUNATIC_MIXER_AUX": "0"}}.
Run a screening sweep, then confirm finalists with more repeats and --draft/--pp.
Token fingerprints compare candidates with the baseline at the SAME TP/mode only.
They are regression guards, not proofs of numerical correctness or model quality.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import time


def parse_log(text):
    metrics = {}
    for n, rate in re.findall(r"\[pp(\d+) CUDA [^\n]+?\] ([\d.]+) t/s", text):
        metrics[f"pp{n}"] = float(rate)
    for name, rate in re.findall(r"\[bench (plain|mtp|df2)\s*\][^\n]*?wall_tg=([\d.]+)", text):
        metrics[name] = float(rate)
    for name, plain, spec in re.findall(
        r"\[df2 (\w+)\s*\][^\n]*?plain=\s*([\d.]+) t/s -> df2=\s*([\d.]+)", text
    ):
        metrics[f"plain_{name}"] = float(plain)
        metrics[f"df2_{name}"] = float(spec)
    for name, plain, spec in re.findall(
        r"\[df2 T=0\.6 (\w+)\s*\][^\n]*?plain=\s*([\d.]+) t/s -> df2=\s*([\d.]+)", text
    ):
        metrics[f"sample_plain_{name}"] = float(plain)
        metrics[f"sample_df2_{name}"] = float(spec)
    tokens = {name: (int(n), h) for name, n, h in re.findall(
        r"\[tokens (\w+)\] count=(\d+) fnv1a64=([0-9a-f]+)", text
    )}
    fixture = re.search(r"\[plain\] 24-tok parity vs llama.cpp: (\d+)/24", text)
    sample = re.search(r"\[sample-config\].*?top_k=(\d+)", text)
    return {"metrics": metrics, "tokens": tokens,
            "sample_top_k": int(sample[1]) if sample else None,
            "fixture_match": int(fixture[1]) if fixture else None}


def validate_result(row, gen, pp, draft, n_draft, coding=False, sampled=False, sample_top_k=20):
    if sampled:
        reported = row.get("sample_top_k")
        # Older perf binaries support the historical fixed k=20 only. Never
        # silently label an ignored new command-line option as a k=40 result.
        if reported != sample_top_k and not (reported is None and sample_top_k == 20):
            raise ValueError("sampled top-k mismatch or missing report; rebuild perf_qwen4")
    expected = {"plain"}
    if draft:
        names = ("code_async", "code_patch", "tool_json") if coding else ("math", "python", "json")
        expected.add("df2")
        expected |= {f"{mode}_{name}" for name in names for mode in ("plain", "df2")}
        if sampled:
            expected |= {f"sample_{mode}_{name}" for name in names for mode in ("plain", "df2")}
    elif n_draft > 0:
        expected.add("mtp")
    metrics = expected | ({f"pp{pp}"} if pp > 0 else set())
    if not metrics <= row["metrics"].keys() or not expected <= row["tokens"].keys():
        raise ValueError("missing requested metrics/fingerprints; rebuild perf_qwen4")
    if any(not math.isfinite(row["metrics"][k]) or row["metrics"][k] <= 0 for k in metrics):
        raise ValueError("nonpositive/nonfinite throughput")
    if any(row["tokens"][k][0] != gen for k in expected):
        raise ValueError("truncated generation; increase context or inspect logs")
    if row["fixture_match"] is None:
        raise ValueError("missing fixture parity result")


def summarize(rows):
    summary = []
    for tp in sorted({r["tp"] for r in rows}):
        base = [r for r in rows if r["tp"] == tp and r["candidate"] == "baseline"]
        base_tokens = base[0]["tokens"] if base else {}
        stable = bool(base_tokens) and all(r["tokens"] == base_tokens for r in base)
        for name in sorted({r["candidate"] for r in rows if r["tp"] == tp}):
            group = [r for r in rows if r["tp"] == tp and r["candidate"] == name]
            metrics = {}
            for key in sorted({k for r in group for k in r["metrics"]}):
                values = [r["metrics"][key] for r in group if key in r["metrics"]]
                median = statistics.median(values)
                baseline = [r["metrics"][key] for r in base if key in r["metrics"]]
                metrics[key] = {"median": median,
                                "mad": statistics.median(abs(x - median) for x in values),
                                "vs_baseline": median / statistics.median(baseline)
                                if baseline and statistics.median(baseline) > 0 else None}
            summary.append({"tp": tp, "candidate": name, "runs": len(group),
                            "baseline_tokens_stable": stable,
                            "same_tokens": stable and all(r["tokens"] == base_tokens for r in group),
                            "same_tokens_by_workload": {
                                key: all(r["tokens"].get(key) == value for r in base + group)
                                for key, value in base_tokens.items()},
                            "fixture_ok": all(r["fixture_match"] == 24 for r in group),
                            "metrics": metrics})
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=Path("target/release/perf_qwen4"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New directory; never overwrite runs")
    p.add_argument("--devices", default="3,4")
    p.add_argument("--tp", type=int, nargs="+", choices=[1, 2], default=[1, 2])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--gen", type=int, default=256)
    p.add_argument("--pp", type=int, default=2048)
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--n-draft", type=int, default=2)
    p.add_argument("--draft", type=Path)
    p.add_argument("--coding", action="store_true", help="LRU, asyncio, patch and tool-JSON workloads")
    p.add_argument("--sampled", action="store_true", help="Also run seeded T=0.6 DFlash workloads")
    p.add_argument("--sample-top-k", type=int, default=20, help="Sampled top-k (0 uses the historical cap of 64)")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--warmup-process", action="store_true",
                   help="Run and discard one baseline process before each TP/candidate block")
    p.add_argument("--require-identical", action="store_true",
                   help="Fail after the sweep if any candidate fails fixture/output stability checks")
    a = p.parse_args()
    candidates = json.loads(a.candidates.read_text())
    if not isinstance(candidates, dict) or "baseline" not in candidates:
        p.error('candidates must include a "baseline" environment mapping (use {} for defaults)')
    for name, overrides in candidates.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not isinstance(overrides, dict):
            p.error("invalid candidate name or environment mapping")
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in overrides.items()):
            p.error("candidate environment keys and values must be strings")
    if len(set(a.tp)) != len(a.tp):
        p.error("TP values must be distinct")
    if a.sampled and not a.draft:
        p.error("--sampled requires --draft")
    if not 0 <= a.sample_top_k <= 0xffffffff:
        p.error("--sample-top-k must be in 0..=4294967295")
    if a.pp < 0 or a.ctx <= max(a.pp, a.gen + 256) or a.chunk <= 0 or a.n_draft < 0:
        p.error("invalid workload sizes; ctx must exceed pp and gen + 256")
    if a.repeats < 1 or a.gen < 2 or a.timeout <= 0:
        p.error("repeats, timeout must be positive; gen must be >= 2")
    devices = a.devices.split(",")
    if len(devices) < max(a.tp) or len(set(devices)) != len(devices):
        p.error("provide enough distinct devices")
    # Prevent stale tuning settings from silently contaminating the control group.
    inherited = {k: v for k, v in os.environ.items()
                 if k.startswith(("LUNATIC_", "QWEN4_")) or k == "CUDA_VISIBLE_DEVICES"}
    if inherited:
        p.error(f"unset inherited tuning/device variables first: {inherited}")
    binary = a.binary.resolve(strict=True)
    model = a.model.resolve(strict=True)
    draft = a.draft.resolve(strict=True) if a.draft else None
    a.out.mkdir(parents=True, exist_ok=False)
    metadata = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                "candidates": candidates, "git": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True).strip(),
                "diff": subprocess.check_output(["git", "diff"], text=True),
                "binary_sha256": hashlib.file_digest(binary.open("rb"), "sha256").hexdigest()}
    (a.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    rng = random.Random(3090)
    for repeat in range(a.repeats):
        order = list(candidates)
        rng.shuffle(order)
        for tp in a.tp:
            trials = [(name, False) for name in order]
            if a.warmup_process:
                trials.insert(0, ("baseline", True))
            for name, warmup in trials:
                cmd = [str(binary), "--model", str(model), "--tp", str(tp),
                       "--devices", ",".join(devices[:tp]), "--ctx", str(a.ctx),
                       "--chunk", str(a.chunk), "--pp", str(a.pp), "--gen", str(a.gen),
                       "--n-draft", str(a.n_draft), "--parity"]
                if draft:
                    cmd += ["--draft", str(draft)]
                if a.coding:
                    cmd.append("--coding")
                if a.sampled:
                    cmd += ["--sampled", "--sample-top-k", str(a.sample_top_k)]
                env = os.environ | candidates[name]
                prefix = f"tp{tp}-{name}-{repeat}" + ("-warmup" if warmup else "")
                print(f"RUN {prefix}", flush=True)
                telemetry = subprocess.check_output([
                    "nvidia-smi", "--query-gpu=index,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu",
                    "--format=csv"], text=True)
                (a.out / f"{prefix}.gpu.txt").write_text(telemetry)
                start = time.monotonic()
                # Stream logs to disk; retain partial diagnostics on timeout/error.
                with (a.out / f"{prefix}.log").open("w") as log:
                    proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                          timeout=a.timeout, check=True)
                row = parse_log((a.out / f"{prefix}.log").read_text())
                validate_result(row, a.gen, a.pp, draft, a.n_draft, a.coding, a.sampled, a.sample_top_k)
                if warmup:
                    print(f"WARMUP {prefix} discarded", flush=True)
                    continue
                row.update(tp=tp, candidate=name, repeat=repeat, wall_s=time.monotonic() - start,
                           command=cmd, env=candidates[name], returncode=proc.returncode)
                rows.append(row)
                with (a.out / "runs.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                (a.out / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")
                print(json.dumps({"tp": tp, "candidate": name, **row["metrics"],
                                  "fixture_match": row["fixture_match"]}), flush=True)
    if a.require_identical and any(not r["same_tokens"] or not r["fixture_ok"]
                                   for r in summarize(rows)):
        raise SystemExit("regression gate failed; inspect summary.json (no candidate promoted)")


if __name__ == "__main__":
    main()
