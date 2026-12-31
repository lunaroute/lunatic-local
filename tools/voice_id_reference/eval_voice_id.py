#!/usr/bin/env python3
"""Milestone D evaluation and threshold-calibration harness for lunatic-local Voice ID.

Offline tool (never a runtime dependency). Extracts speaker embeddings from a `ecapa_tdnn_speaker`
checkpoint directory with `lunatic-local embed-voice --json` (or a running `serve <spk_dir>` via
`--serve`), caches them, and scores a JSON speaker manifest with the same open-set matcher as
`crates/lunatic-asr/src/voice_id/recognizer.rs` (cosine against the L2-normalized candidate
centroid, or max-sample cosine for comparison):

- 1:1 verification EER / FAR / FRR (LibriSpeech `test-clean`, `test-other`, ...), centroid vs
  max-sample scoring;
- open-set 1:N false-identification and recall at `N = 5, 20, 50, 100, 1000` (N capped to the
  number of enrolled speakers), sweeping `(accept_threshold, ambiguity_margin, min_speech_ms)`;
- diarized recording-speaker attribution accuracy and coverage on VoxConverse / AMI via
  `lunatic-local diarize --format json --speaker-model <spk_dir> --return-speaker-embeddings`,
  sweeping `overlap_threshold` (the clean-span overlap filter);
- a recommended `operating_point` targeting `< 1%` open-set 1:N false-ID at `N <= 50`, which is
  copy-pasted into `tools/voice_id_reference/export_ecapa.py`'s `OPERATING_POINT` to lock it.

Speaker manifest (JSON):
  {"speakers": [
    {"id": "spk01", "subset": "test-clean",
     "enroll": ["/abs/enroll1.wav"], "test": ["/abs/test1.wav"]}
  ]}
A speaker with `enroll: []` contributes unknown (impostor) test probes only. Enrollment clips are
embedded by `embed-voice` as-is (VAD is measurement-only, so leading/trailing silence is kept);
diarized speaker tracks are the clean non-overlapped spans returned by `diarize`, so the diarized
section measures untrimmed-enrollment vs trimmed-query cross-domain behaviour.

Diarization manifest (JSON, optional):
  {"recordings": [
    {"audio": "/abs/meeting.wav", "rttm": "/abs/meeting.rttm"}
  ]}
An inline `"segments": [{"start": 0.0, "end": 2.5, "speaker": "spk01"}]` may replace `rttm`.
Input audio must be 16 kHz mono WAV (or a format `ffmpeg` decodes; LibriSpeech FLAC needs ffmpeg).

Examples:
  eval_voice_id.py --speaker-model models/ecapa-tdnn-voxceleb \
      --manifest /data/librispeech/manifest.json --out librispeech-report.json

  eval_voice_id.py --speaker-model models/ecapa-tdnn-voxceleb \
      --manifest /data/manifest.json --diar-manifest /data/ami-manifest.json \
      --diarizer models/Nemotron-3-Diarization --lunatic-local ./target/release/lunatic-local

  eval_voice_id.py --speaker-model models/ecapa-tdnn-voxceleb \
      --manifest /data/manifest.json --serve http://127.0.0.1:18082

  eval_voice_id.py --self-test    # synthetic math check, no model or dataset needed

`--cache` stores embedding vectors (like `POST /v1/audio/embeddings` output) in a local JSON file so
re-scoring does not re-run the model; keep it out of shared logs and delete it when done.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

MIN_VECTOR_NORM = 1e-12
DEFAULT_GALLERY_SIZES = [5, 20, 50, 100, 1000]
DEFAULT_ACCEPT_GRID = [round(-0.2 + 0.02 * i, 2) for i in range(61)]  # -0.20 .. 1.00
DEFAULT_MARGIN_GRID = [0.05, 0.1, 0.15, 0.2]
DEFAULT_MIN_SPEECH_GRID = [500, 1000, 1500, 2000]
DEFAULT_OVERLAP_GRID = [0.1, 0.2, 0.3, 0.4, 0.5]
DEFAULT_TARGET_FAR = 0.01
DEFAULT_TARGET_GALLERY_SIZE = 50


# --------------------------------------------------------------------------- scoring math
# Mirrors crates/lunatic-asr/src/voice_id/recognizer.rs (`centroid_unit`, `cosine`,
# `match_embedding`). Float64 here vs f32 there; threshold recommendations are rounded to 2 dp.


def unit(v):
    """Unit-normalized float64 copy of `v`, or None when its L2 norm is below `MIN_VECTOR_NORM`."""
    arr = np.asarray(v, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    return None if norm < MIN_VECTOR_NORM else arr / norm


def cosine(a, b):
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def candidate_centroid(embeddings):
    """L2-normalized centroid of a candidate's unit sample embeddings; None when they cancel."""
    if not embeddings:
        raise ValueError("candidate must have at least one embedding")
    units = []
    for emb in embeddings:
        u = unit(emb)
        if u is None:
            raise ValueError("candidate embedding has zero norm")
        units.append(u)
    total = np.sum(units, axis=0)
    norm = float(np.linalg.norm(total))
    return None if norm < MIN_VECTOR_NORM else total / norm


def score_centroid(probe_unit, embeddings):
    centroid = candidate_centroid(embeddings)
    return -1.0 if centroid is None else cosine(probe_unit, centroid)


def score_max_sample(probe_unit, embeddings):
    best = -1.0
    for emb in embeddings:
        u = unit(emb)
        if u is None:
            raise ValueError("candidate embedding has zero norm")
        best = max(best, cosine(probe_unit, u))
    return max(best, -1.0)


SCORINGS = {"centroid": score_centroid, "max_sample": score_max_sample}


def ranked_scores(probe, candidates, scoring="centroid"):
    """Score every candidate `(id, embeddings)` against `probe`, sorted by score desc then index."""
    probe_unit = unit(probe)
    if probe_unit is None:
        raise ValueError("probe embedding has zero norm")
    scorer = SCORINGS[scoring]
    scores = [scorer(probe_unit, embs) for _, embs in candidates]
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
    return [(scores[i], candidates[i][0]) for i in order]


def ranked_summary(ranked):
    """`(top1_score, top1_id, top2_score)` from `ranked_scores` output (`top2` is None for 1 cand)."""
    top1_score, top1_id = ranked[0][0], ranked[0][1]
    top2_score = ranked[1][0] if len(ranked) > 1 else None
    return top1_score, top1_id, top2_score


def match_from_top(top1_score, top1_id, top2_score, accept_threshold, ambiguity_margin,
                   speech_ms, min_speech_ms):
    """The `SpeakerRecognizer::match_embedding` decision rule -> `(outcome, voiceprint_id)`."""
    if speech_ms < min_speech_ms:
        return "insufficient_audio", None
    if top1_score is None:
        return "unavailable", None
    if top1_score < accept_threshold:
        return "unknown", None
    if top2_score is not None and top1_score - top2_score < ambiguity_margin:
        return "ambiguous", None
    return "matched", top1_id


def match_embedding(probe, speech_ms, candidates, accept_threshold, ambiguity_margin,
                    min_speech_ms, scoring="centroid"):
    """Convenience wrapper for `ranked_scores` + `match_from_top`."""
    if speech_ms < min_speech_ms:
        return "insufficient_audio", None
    if not candidates:
        return "unavailable", None
    top1, top1_id, top2 = ranked_summary(ranked_scores(probe, candidates, scoring))
    return match_from_top(top1, top1_id, top2, accept_threshold, ambiguity_margin,
                          speech_ms, min_speech_ms)


# --------------------------------------------------------------------------- metrics


def verification_metrics(genuine_scores, impostor_scores, threshold=None):
    """EER (minimum |FAR - FRR| over observed scores) plus FAR/FRR at `threshold` if given."""
    g = np.sort(np.asarray(genuine_scores, dtype=np.float64))
    imp = np.sort(np.asarray(impostor_scores, dtype=np.float64))
    out = {"genuine_trials": int(g.size), "impostor_trials": int(imp.size)}
    if g.size and imp.size:
        thresholds = np.unique(np.concatenate([g, imp]))
        # far = fraction of impostor >= t; frr = fraction of genuine < t
        fars = (imp.size - np.searchsorted(imp, thresholds, side="left")) / imp.size
        frrs = np.searchsorted(g, thresholds, side="left") / g.size
        diffs = np.abs(fars - frrs)
        sums = fars + frrs
        best_i = int(np.lexsort((thresholds, sums, diffs))[0])
        t = float(thresholds[best_i])
        far = float(fars[best_i])
        frr = float(frrs[best_i])
        out.update({"eer": (far + frr) / 2.0, "eer_threshold": t, "eer_far": far, "eer_frr": frr})
    else:
        out.update({"eer": None, "eer_threshold": None, "eer_far": None, "eer_frr": None})
    if threshold is not None and g.size and imp.size:
        out["far"] = float((imp >= threshold).mean())
        out["frr"] = float((g < threshold).mean())
    else:
        out["far"] = out["frr"] = None
    return out


def _records_to_arrays(records):
    n = len(records)
    return (
        np.fromiter((r["speech_ms"] for r in records), dtype=np.int64, count=n),
        np.fromiter((r["top1"] for r in records), dtype=np.float64, count=n),
        np.fromiter((r["top2"] is not None for r in records), dtype=bool, count=n),
        np.fromiter((r["top2"] if r["top2"] is not None else -np.inf for r in records),
                    dtype=np.float64, count=n),
        np.fromiter((r["genuine"] for r in records), dtype=bool, count=n),
        np.fromiter((r["top1_id"] == r["true_id"] for r in records), dtype=bool, count=n),
    )


def _open_set_metrics_arrays(arrs, accept_threshold, ambiguity_margin, min_speech_ms):
    speech, top1, has_top2, top2, genuine, same_id = arrs
    n = speech.size
    if n == 0:
        return {
            "genuine_probes": 0, "unknown_probes": 0, "insufficient_audio": 0,
            "correct": 0, "recall": None, "wrong_id_rate": None,
            "ambiguous_rate": None, "false_id_rate": None,
        }
    usable = speech >= min_speech_ms
    insufficient = int(n - int(usable.sum()))
    above = usable & (top1 >= accept_threshold)
    ambig = above & has_top2 & ((top1 - top2) < ambiguity_margin)
    matched = above & ~ambig

    u_gen = usable & genuine
    u_unk = usable & ~genuine
    n_genuine = int(u_gen.sum())
    n_unknown = int(u_unk.sum())
    correct = int((matched & u_gen & same_id).sum())
    wrong = int((matched & u_gen & ~same_id).sum())
    ambiguous = int((ambig & u_gen).sum())
    unknown_matched = int((matched & u_unk).sum())
    return {
        "genuine_probes": n_genuine,
        "unknown_probes": n_unknown,
        "insufficient_audio": insufficient,
        "correct": correct,
        "recall": correct / n_genuine if n_genuine else None,
        "wrong_id_rate": wrong / n_genuine if n_genuine else None,
        "ambiguous_rate": ambiguous / n_genuine if n_genuine else None,
        "false_id_rate": unknown_matched / n_unknown if n_unknown else None,
    }


def open_set_metrics(records, accept_threshold, ambiguity_margin, min_speech_ms):
    """Open-set 1:N recall / wrong-ID / ambiguity / false-ID over precomputed probe records."""
    if not records:
        return {
            "genuine_probes": 0, "unknown_probes": 0, "insufficient_audio": 0,
            "correct": 0, "recall": None, "wrong_id_rate": None,
            "ambiguous_rate": None, "false_id_rate": None,
        }
    return _open_set_metrics_arrays(_records_to_arrays(records),
                                    accept_threshold, ambiguity_margin, min_speech_ms)


def open_set_records(enrolled, probes, size, trials, seed, scoring="centroid", max_probes=None):
    """Precompute `(top1, top1_id, top2)` probe records for gallery size `size` over `trials` subsets."""
    enrolled_ids = list(enrolled)
    gallery_size = min(size, len(enrolled_ids))
    rng = random.Random(seed * 1_000_003 + gallery_size)
    n_trials = 1 if gallery_size >= len(enrolled_ids) else max(1, trials)

    # Precompute unit embeddings once instead of re-normalizing per probe x candidate x trial.
    probe_units = np.stack([unit(p["embedding"]) for p in probes], axis=0)
    if scoring == "centroid":
        cand_mat = {}
        for cid, embs in enrolled.items():
            c = candidate_centroid(embs)
            cand_mat[cid] = c
    elif scoring == "max_sample":
        cand_samples = {cid: np.stack([unit(e) for e in embs], axis=0) for cid, embs in enrolled.items()}
    else:
        raise ValueError(f"unknown scoring {scoring!r}")

    records = []
    n_probes = len(probes)
    for _ in range(n_trials):
        subset = rng.sample(enrolled_ids, gallery_size)
        subset_set = set(subset)
        if max_probes is not None and n_probes > max_probes:
            p_idx = rng.sample(range(n_probes), max_probes)
        else:
            p_idx = list(range(n_probes))
        P = probe_units[p_idx]  # [M, D]
        if scoring == "centroid":
            C = np.zeros((gallery_size, P.shape[1]), dtype=np.float64)
            zero_mask = np.zeros(gallery_size, dtype=bool)
            for j, cid in enumerate(subset):
                if cand_mat[cid] is None:
                    zero_mask[j] = True
                else:
                    C[j] = cand_mat[cid]
            scores = np.clip(P @ C.T, -1.0, 1.0)
            if zero_mask.any():
                scores[:, zero_mask] = -1.0
        else:
            scores = np.full((len(p_idx), gallery_size), -1.0, dtype=np.float64)
            for j, cid in enumerate(subset):
                s = np.clip(P @ cand_samples[cid].T, -1.0, 1.0)
                scores[:, j] = np.maximum(s.max(axis=1), -1.0)

        # Stable descending order on score (ties broken by lowest candidate index, matching ranked_scores).
        top1_j = np.argmax(scores, axis=1)
        row_arange = np.arange(len(p_idx))
        top1_vals = scores[row_arange, top1_j]
        if gallery_size >= 2:
            masked = scores.copy()
            masked[row_arange, top1_j] = -np.inf
            top2_vals = np.max(masked, axis=1)
        else:
            top2_vals = None

        for k, pi in enumerate(p_idx):
            probe = probes[pi]
            records.append({
                "genuine": probe["speaker"] in subset_set,
                "true_id": probe["speaker"],
                "speech_ms": probe["speech_ms"],
                "top1": float(top1_vals[k]),
                "top1_id": subset[int(top1_j[k])],
                "top2": float(top2_vals[k]) if top2_vals is not None else None,
            })
    return records


def choose_min_speech_ms(records, grid, min_coverage):
    """Largest `min_speech_ms` in `grid` that keeps at least `min_coverage` of the probes."""
    if not records:
        return min(grid)
    for ms in sorted(grid, reverse=True):
        kept = sum(1 for r in records if r["speech_ms"] >= ms) / len(records)
        if kept >= min_coverage:
            return ms
    return min(grid)


def recommend_operating_point(records_by_size, target_far=DEFAULT_TARGET_FAR,
                              target_size=DEFAULT_TARGET_GALLERY_SIZE,
                              accept_grid=DEFAULT_ACCEPT_GRID,
                              margin_grid=DEFAULT_MARGIN_GRID,
                              min_speech_grid=DEFAULT_MIN_SPEECH_GRID,
                              min_coverage=0.95):
    """Pick `(accept_threshold, ambiguity_margin, min_speech_ms)` for `< target_far` at N <= target_size."""
    local_sizes = [s for s in records_by_size if s <= target_size]
    if not local_sizes:
        raise ValueError(f"no gallery size <= {target_size} to calibrate on")
    eval_size = max(local_sizes)
    records = records_by_size[eval_size]
    min_speech_ms = choose_min_speech_ms(records, min_speech_grid, min_coverage)
    arrs = _records_to_arrays(records) if records else None
    candidates = []
    for accept in accept_grid:
        for margin in margin_grid:
            m = (_open_set_metrics_arrays(arrs, accept, margin, min_speech_ms)
                 if arrs is not None else open_set_metrics(records, accept, margin, min_speech_ms))
            candidates.append({"accept_threshold": accept, "ambiguity_margin": margin,
                               "min_speech_ms": min_speech_ms, "metrics": m})
    usable = [c for c in candidates if c["metrics"]["false_id_rate"] is not None
              and c["metrics"]["recall"] is not None]
    if not usable:
        raise ValueError("no probes with both genuine and unknown trials; cannot calibrate")
    feasible = [c for c in usable if c["metrics"]["false_id_rate"] <= target_far]
    if feasible:
        best = max(feasible, key=lambda c: (
            c["metrics"]["recall"],
            -(c["metrics"]["wrong_id_rate"] + c["metrics"]["ambiguous_rate"]),
            c["accept_threshold"], c["ambiguity_margin"]))
        target_met = True
    else:
        best = min(usable, key=lambda c: (
            c["metrics"]["false_id_rate"], -c["metrics"]["recall"],
            -c["accept_threshold"], -c["ambiguity_margin"]))
        target_met = False
    return {
        "accept_threshold": round(best["accept_threshold"], 4),
        "ambiguity_margin": round(best["ambiguity_margin"], 4),
        "min_speech_ms": int(best["min_speech_ms"]),
        "target_far": target_far,
        "target_gallery_size": int(eval_size),
        "target_met": target_met,
        "achieved": best["metrics"],
    }


# --------------------------------------------------------------------------- diarized attribution


def parse_rttm(path):
    """Reference turns from an RTTM file (`SPEAKER <file> 1 <start> <dur> ... <name> ...`)."""
    turns = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.startswith(";;"):
            continue
        fields = line.split()
        if fields[0] != "SPEAKER" or len(fields) < 8:
            raise SystemExit(f"{path}:{lineno}: not a SPEAKER RTTM line: {line!r}")
        start = float(fields[3])
        dur = float(fields[4])
        turns.append({"start": start, "end": start + dur, "speaker": fields[7]})
    return turns


def assign_true_speakers(diar_segments, reference_turns):
    """Map each diarized speaker letter (`A`, `B`, ...) to the reference speaker with most overlap."""
    overlap = {}
    for seg in diar_segments:
        letter = seg["speaker"]
        for ref in reference_turns:
            lo = max(float(seg["start"]), float(ref["start"]))
            hi = min(float(seg["end"]), float(ref["end"]))
            if hi > lo:
                overlap[(letter, ref["speaker"])] = overlap.get((letter, ref["speaker"]), 0.0) + (hi - lo)
    best = {}
    for (letter, speaker), seconds in overlap.items():
        if letter not in best or seconds > best[letter][1]:
            best[letter] = (speaker, seconds)
    return {letter: speaker for letter, (speaker, _seconds) in best.items()}


def diarized_attribution_metrics(recordings, candidates, accept_threshold, ambiguity_margin,
                                 min_speech_ms, scoring="centroid"):
    """Accuracy/coverage of diarized speaker embeddings matched against the enrolled candidates."""
    total = status_ok = embedded = correct = false_id = ambiguous = 0
    reference_speakers = set()
    reference_covered = set()
    for rec in recordings:
        expected = assign_true_speakers(rec["segments"], rec["reference"])
        for spk in rec["speaker_embeddings"]:
            total += 1
            if spk["status"] != "ok" or spk["embedding"] is None:
                continue
            status_ok += 1
            if spk["speech_ms"] < min_speech_ms:
                continue
            embedded += 1
            exp = expected.get(spk["speaker"])
            if exp is not None:
                reference_speakers.add(exp)
            outcome, cid = match_embedding(spk["embedding"], spk["speech_ms"], candidates,
                                           accept_threshold, ambiguity_margin, min_speech_ms, scoring)
            if outcome == "matched":
                if exp is not None and cid == exp:
                    correct += 1
                    reference_covered.add(exp)
                else:
                    false_id += 1
            elif outcome == "ambiguous":
                ambiguous += 1
    return {
        "diarized_speakers": total,
        "status_ok": status_ok,
        "status_ok_coverage": status_ok / total if total else None,
        "embedded": embedded,
        "embedded_coverage": embedded / total if total else None,
        "accuracy": correct / embedded if embedded else None,
        "false_id_rate": false_id / embedded if embedded else None,
        "ambiguous_rate": ambiguous / embedded if embedded else None,
        "reference_speakers": len(reference_speakers),
        "reference_covered": len(reference_covered),
        "reference_coverage": (len(reference_covered) / len(reference_speakers)
                               if reference_speakers else None),
    }


# --------------------------------------------------------------------------- embedding extraction


def run_json_cmd(cmd, timeout=600):
    """Run a command expected to print one JSON object on stdout; returns parsed JSON."""
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"exit {proc.returncode}")
    out = proc.stdout.strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"non-JSON stdout from {cmd[0]}: {e}: {out[:200]!r}") from None


def embed_via_serve(base_url, wav_path):
    """POST one WAV to `serve <spk_dir>`'s `/v1/audio/embeddings` and return its JSON body."""
    boundary = "----voice-id-eval-boundary"
    audio = Path(wav_path).read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{Path(wav_path).name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/audio/embeddings",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        try:
            err = json.loads(detail).get("error", {})
            raise RuntimeError(f"HTTP {e.code} {err.get('code')}: {err.get('message')}") from None
        except json.JSONDecodeError:
            raise RuntimeError(f"HTTP {e.code}: {detail[:200]}") from None


class EmbeddingStore:
    """Cached `embed-voice` / `/v1/audio/embeddings` extraction, keyed by absolute clip path."""

    def __init__(self, args):
        self.args = args
        self.cache_path = Path(args.cache) if args.cache else None
        self.model_key = None
        self.clips = {}
        self.errors = []
        self.fresh = 0
        if self.cache_path and self.cache_path.is_file():
            try:
                data = json.loads(self.cache_path.read_text())
                if data.get("version") == 1:
                    self.model_key = data.get("model_key")
                    self.clips = data.get("clips", {})
            except (json.JSONDecodeError, OSError) as e:
                print(f"warning: ignoring unreadable cache {self.cache_path}: {e}", file=sys.stderr)

    def _stat(self, path):
        st = os.stat(path)
        return st.st_size, st.st_mtime_ns

    def embed(self, path):
        key = str(Path(path).resolve())
        size, mtime_ns = self._stat(key)
        cached = self.clips.get(key)
        if (cached and cached.get("size") == size and cached.get("mtime_ns") == mtime_ns
                and self.model_key in (None, cached.get("model_key"))):
            if self.model_key is None:
                self.model_key = cached.get("model_key")
            return cached
        try:
            if self.args.serve:
                result = embed_via_serve(self.args.serve, key)
            else:
                result = run_json_cmd([
                    self.args.lunatic_local, "embed-voice", self.args.speaker_model, key, "--json",
                ])
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            self.errors.append({"clip": key, "error": str(e)})
            print(f"warning: embed failed for {key}: {e}", file=sys.stderr)
            return None
        if self.model_key is None:
            self.model_key = result["model_key"]
        elif result["model_key"] != self.model_key:
            raise SystemExit(
                f"model_key changed mid-run: {self.model_key} -> {result['model_key']}")
        entry = {
            "size": size,
            "mtime_ns": mtime_ns,
            "model_key": self.model_key,
            "embedding": result["embedding"],
            "duration_ms": result.get("duration_ms"),
            "speech_ms": result.get("speech_ms", 0),
        }
        self.clips[key] = entry
        self.fresh += 1
        return entry

    def save(self):
        if not self.cache_path or self.fresh == 0:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "model_key": self.model_key, "clips": self.clips}
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, self.cache_path)


def load_speaker_manifest(path):
    data = json.loads(Path(path).read_text())
    speakers = data.get("speakers")
    if not isinstance(speakers, list) or not speakers:
        raise SystemExit(f"{path}: manifest needs a non-empty 'speakers' array")
    seen = set()
    for i, s in enumerate(speakers):
        if not isinstance(s, dict) or not isinstance(s.get("id"), str) or not s["id"]:
            raise SystemExit(f"{path}: speakers[{i}].id must be a non-empty string")
        if s["id"] in seen:
            raise SystemExit(f"{path}: duplicate speaker id {s['id']!r}")
        seen.add(s["id"])
        for field in ("enroll", "test"):
            clips = s.get(field, [])
            if not isinstance(clips, list) or not all(isinstance(c, str) for c in clips):
                raise SystemExit(f"{path}: speakers[{i}].{field} must be a list of paths")
    return speakers


def load_diar_manifest(path):
    data = json.loads(Path(path).read_text())
    recordings = data.get("recordings")
    if not isinstance(recordings, list) or not recordings:
        raise SystemExit(f"{path}: manifest needs a non-empty 'recordings' array")
    for i, rec in enumerate(recordings):
        if not isinstance(rec, dict) or not isinstance(rec.get("audio"), str):
            raise SystemExit(f"{path}: recordings[{i}].audio must be a path string")
        if "rttm" not in rec and "segments" not in rec:
            raise SystemExit(f"{path}: recordings[{i}] needs 'rttm' or 'segments'")
    return recordings


def build_profiles(speakers, store):
    """Enrolled candidate profiles and test probes (each probe embedding L2-normalized)."""
    enrolled = {}
    probes = []
    for s in speakers:
        enrolled_units = []
        for clip in s.get("enroll", []):
            entry = store.embed(clip)
            if entry is None:
                continue
            u = unit(entry["embedding"])
            if u is None:
                store.errors.append({"clip": clip, "error": "zero-norm embedding"})
                continue
            enrolled_units.append(u)
        if enrolled_units:
            enrolled[s["id"]] = enrolled_units
        for clip in s.get("test", []):
            entry = store.embed(clip)
            if entry is None:
                continue
            u = unit(entry["embedding"])
            if u is None:
                store.errors.append({"clip": clip, "error": "zero-norm embedding"})
                continue
            probes.append({
                "speaker": s["id"],
                "clip": clip,
                "embedding": u,
                "speech_ms": int(entry.get("speech_ms") or 0),
            })
    return enrolled, probes


def verification_scores(enrolled, probes, scoring, impostor_pairs, seed):
    """Genuine and sampled impostor cosine scores for 1:1 verification."""
    genuine = []
    impostor = []
    enrolled_ids = list(enrolled)
    scorer = SCORINGS[scoring]
    rng = random.Random(seed)
    for probe in probes:
        if probe["speaker"] not in enrolled:
            continue
        probe_unit = probe["embedding"]
        genuine.append(scorer(probe_unit, enrolled[probe["speaker"]]))
        others = [cid for cid in enrolled_ids if cid != probe["speaker"]]
        if not others:
            continue
        picks = others if len(others) <= impostor_pairs else rng.sample(others, impostor_pairs)
        for cid in picks:
            impostor.append(scorer(probe_unit, enrolled[cid]))
    return genuine, impostor


# --------------------------------------------------------------------------- diarization runs


def prepare_checkpoint_for_op(speaker_model, work_dir, op):
    """Temp checkpoint dir (symlinked weights) with `op` written as `operating_point`."""
    src = Path(speaker_model)
    cfg = json.loads((src / "config.json").read_text())
    cfg["operating_point"] = op
    dst = Path(tempfile.mkdtemp(dir=work_dir, prefix="spk-op-"))
    weights = src / "model.safetensors"
    os.symlink(os.path.abspath(weights), dst / "model.safetensors")
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return dst


def extract_diarized(args, recording, overlap_threshold, work_dir, cache):
    """Run `diarize --format json --speaker-model ... --return-speaker-embeddings` once."""
    audio = str(Path(recording["audio"]).resolve())
    st = os.stat(audio)
    cache_key = f"{audio}|overlap={overlap_threshold}"
    cached = cache.get(cache_key)
    if cached and cached.get("size") == st.st_size and cached.get("mtime_ns") == st.st_mtime_ns:
        return cached["result"]
    # `min_speech_ms: 1` returns every clean-span embedding (including a 0 ms speaker) with its
    # speech_ms so the sweep can apply min_speech_ms thresholds without re-running the diariser.
    # Must be >= 1: a 0 ms clean span would pass a `speech_ms < min_speech_ms` gate and reach
    # `embed_16k_raw(&[])`, aborting `diarize` and dropping the whole recording.
    op = {"accept_threshold": 0.0, "ambiguity_margin": 0.0, "min_speech_ms": 1,
          "overlap_threshold": overlap_threshold}
    spk_dir = prepare_checkpoint_for_op(args.speaker_model, work_dir, op)
    cmd = [
        args.lunatic_local, "diarize", args.diarizer, audio,
        "--format", "json", "--speaker-model", str(spk_dir), "--return-speaker-embeddings",
    ]
    try:
        result = run_json_cmd(cmd, timeout=3600)
    finally:
        shutil.rmtree(spk_dir, ignore_errors=True)
    cache[cache_key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "result": result}
    return result


def evaluate_diarized(args, diar_recordings, enrolled, recommended):
    """Diarized attribution accuracy/coverage for each overlap threshold at the calibration op."""
    candidates = [(cid, enrolled[cid]) for cid in enrolled]
    work_dir = tempfile.mkdtemp(prefix="voice-id-eval-")
    cache_path = Path(args.cache) if args.cache else None
    diar_cache = {}
    if cache_path and cache_path.is_file():
        try:
            diar_cache = json.loads(cache_path.read_text()).get("diarized", {})
        except (json.JSONDecodeError, OSError):
            diar_cache = {}
    rows = []
    recordings_by_overlap = {}
    try:
        for overlap in args.overlap_thresholds:
            extracted = []
            for rec in diar_recordings:
                try:
                    result = extract_diarized(args, rec, overlap, work_dir, diar_cache)
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    print(f"warning: diarize failed for {rec['audio']}: {e}", file=sys.stderr)
                    continue
                reference = (parse_rttm(rec["rttm"]) if "rttm" in rec
                             else [{"start": s["start"], "end": s["end"], "speaker": s["speaker"]}
                                   for s in rec["segments"]])
                extracted.append({
                    "segments": result.get("segments", []),
                    "speaker_embeddings": result.get("speaker_embeddings", []),
                    "reference": reference,
                })
            if not extracted:
                continue
            recordings_by_overlap[overlap] = extracted
            metrics = diarized_attribution_metrics(
                extracted, candidates, recommended["accept_threshold"],
                recommended["ambiguity_margin"], recommended["min_speech_ms"])
            rows.append({"overlap_threshold": overlap, **metrics})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    if cache_path and diar_cache:
        try:
            payload = json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            payload = {"version": 1, "model_key": None, "clips": {}}
        payload["diarized"] = diar_cache
        cache_path.write_text(json.dumps(payload))
    usable = [r for r in rows if r["accuracy"] is not None]
    if usable:
        best = max(usable, key=lambda r: (
            r["accuracy"],
            r["embedded_coverage"] if r["embedded_coverage"] is not None else 0.0,
            r["false_id_rate"] is None,  # prefer known false-ID rows on ties
            r["overlap_threshold"],
        ))
        return {
            "sweep": rows,
            "recommended_overlap_threshold": best["overlap_threshold"],
            "at_recommended": best,
        }
    return {"sweep": rows, "recommended_overlap_threshold": None, "at_recommended": None}


# --------------------------------------------------------------------------- self-test


def self_test():
    """Synthetic check of the scoring, metric, sweep and diarization math (no model or dataset)."""
    # --- scoring math ---
    assert unit([3.0, 4.0]) is not None and np.allclose(unit([3.0, 4.0]), [0.6, 0.8])
    assert unit([0.0, 0.0]) is None
    assert abs(cosine(unit([1.0, 0.0]), unit([1.0, 0.0])) - 1.0) < 1e-12
    assert abs(cosine(unit([1.0, 0.0]), unit([0.0, 1.0]))) < 1e-12
    # Unit centroid of [1, 0] and [0, 1] is [0.7071, 0.7071]: cosine with [1, 0] is 0.7071.
    assert abs(score_centroid(unit([1.0, 0.0]), [[1.0, 0.0], [0.0, 1.0]]) - 0.70710678) < 1e-6
    # Cancelling samples give centroid None -> -1.0; max-sample keeps the best sample.
    assert score_centroid(unit([1.0, 0.0]), [[1.0, 0.0], [-1.0, 0.0]]) == -1.0
    assert abs(score_max_sample(unit([1.0, 0.0]), [[0.0, 1.0], [1.0, 0.0]]) - 1.0) < 1e-12
    assert candidate_centroid([[1.0, 0.0], [-1.0, 0.0]]) is None
    try:
        candidate_centroid([[0.0, 0.0]])
        raise AssertionError("zero-norm candidate must raise")
    except ValueError:
        pass

    # --- five match outcomes ---
    cands = [("a", [np.array([1.0, 0.0])]), ("b", [np.array([0.0, 1.0])])]
    probe_a = np.array([1.0, 0.0])
    assert match_embedding(probe_a, 999, cands, 0.5, 0.1, 1000) == ("insufficient_audio", None)
    assert match_embedding(probe_a, 1000, [], 0.5, 0.1, 1000) == ("unavailable", None)
    assert match_embedding(probe_a, 1000, cands, 0.5, 0.1, 1000) == ("matched", "a")
    close = [("a", [np.array([1.0, 0.0])]), ("b", [unit([0.95, 0.3122499])])]
    assert match_embedding(probe_a, 1000, close, 0.5, 0.1, 1000) == ("ambiguous", None)
    assert match_embedding(np.array([0.0, 1.0]), 1000, [("a", [np.array([1.0, 0.0])])],
                           0.5, 0.1, 1000) == ("unknown", None)
    assert ranked_scores(probe_a, cands)[0][1] == "a"

    # --- verification EER / FAR / FRR ---
    v = verification_metrics([0.9, 0.8, 0.7, 0.6], [0.5, 0.4, 0.3, 0.2], threshold=0.6)
    assert v["eer"] == 0.0 and v["eer_threshold"] == 0.6, v
    assert v["far"] == 0.0 and v["frr"] == 0.0, v
    # Overlapping score sets: t=0.6 gives FAR 0 / FRR 0.5 (EER 0.25); t=0.5 gives FAR 1 / FRR 0.5.
    v2 = verification_metrics([0.4, 0.6], [0.5, 0.5], threshold=0.5)
    assert v2["eer"] == 0.25 and v2["eer_threshold"] == 0.6, v2
    assert v2["far"] == 1.0 and v2["frr"] == 0.5, v2
    assert verification_metrics([], [0.5])["eer"] is None

    # --- open-set 1:N + recommendation ---
    rng = np.random.default_rng(7)
    dim = 16
    speakers = [f"s{i:03d}" for i in range(30)]
    bases = {s: unit(rng.normal(size=dim)) for s in speakers}
    enrolled = {s: [unit(bases[s] + 0.02 * rng.normal(size=dim))] for s in speakers[:24]}
    probes = []
    for s in speakers:
        vec = unit(bases[s] + 0.02 * rng.normal(size=dim))
        probes.append({"speaker": s, "embedding": vec, "speech_ms": 1800})
        probes.append({"speaker": s, "embedding": unit(bases[s] + 0.02 * rng.normal(size=dim)),
                       "speech_ms": 800})
    records_by_size = {
        n: open_set_records(enrolled, probes, n, trials=5, seed=0, max_probes=40)
        for n in [5, 20, 24]
    }
    assert any(r["genuine"] for r in records_by_size[5])
    assert any(not r["genuine"] for r in records_by_size[5])
    at_high = open_set_metrics(records_by_size[20], 0.95, 0.0, 500)
    assert at_high["recall"] == 1.0 and at_high["wrong_id_rate"] == 0.0, at_high
    assert at_high["false_id_rate"] is not None and at_high["false_id_rate"] <= 0.05, at_high
    at_low = open_set_metrics(records_by_size[20], -0.5, 0.0, 500)
    assert at_low["false_id_rate"] == 1.0, at_low
    at_min_speech = open_set_metrics(records_by_size[20], 0.95, 0.0, 1500)
    assert at_min_speech["insufficient_audio"] > 0, at_min_speech
    rec = recommend_operating_point(records_by_size, target_far=0.01, target_size=20, min_coverage=0.5)
    assert rec["target_met"] is True, rec
    assert rec["achieved"]["false_id_rate"] <= 0.01, rec
    assert rec["achieved"]["recall"] >= 0.9, rec
    assert -1.0 <= rec["accept_threshold"] <= 1.0 and 0.0 <= rec["ambiguity_margin"] <= 2.0
    assert rec["min_speech_ms"] in DEFAULT_MIN_SPEECH_GRID
    # Impossible target forces target_met False and the best available trade-off (highest recall,
    # then highest accept_threshold; the 1.0 unknown score cannot be rejected above 1.0).
    strict = recommend_operating_point(
        {20: [{"genuine": True, "true_id": "a", "speech_ms": 2000, "top1": 0.9,
               "top1_id": "a", "top2": 0.1},
              {"genuine": False, "true_id": "b", "speech_ms": 2000, "top1": 1.0,
               "top1_id": "a", "top2": 0.0}]},
        target_far=-1.0, target_size=20, accept_grid=[0.0, 0.5, 0.9, 1.0], margin_grid=[0.1],
        min_speech_grid=[500], min_coverage=0.5)
    assert strict["target_met"] is False and strict["accept_threshold"] == 0.9, strict
    assert strict["achieved"]["false_id_rate"] == 1.0, strict
    assert choose_min_speech_ms([], [500, 1500], 0.9) == 500
    assert choose_min_speech_ms([{"speech_ms": 600}, {"speech_ms": 1600}], [500, 1500], 0.9) == 500
    assert choose_min_speech_ms([{"speech_ms": 1600}] * 9 + [{"speech_ms": 600}],
                                [500, 1500], 0.9) == 1500

    # --- RTTM parsing + diarized attribution ---
    with tempfile.TemporaryDirectory() as td:
        rttm = Path(td) / "meeting.rttm"
        rttm.write_text(
            "SPEAKER meeting 1 0.000 2.000 <NA> <NA> alice <NA> <NA>\n"
            "SPEAKER meeting 1 2.000 1.000 <NA> <NA> bob <NA> <NA>\n"
        )
        turns = parse_rttm(rttm)
    assert turns == [{"start": 0.0, "end": 2.0, "speaker": "alice"},
                     {"start": 2.0, "end": 3.0, "speaker": "bob"}], turns
    assert assign_true_speakers(
        [{"start": 0.0, "end": 1.1, "speaker": "A"},
         {"start": 1.1, "end": 2.0, "speaker": "A"},
         {"start": 2.1, "end": 2.9, "speaker": "B"}], turns) == {"A": "alice", "B": "bob"}
    assert assign_true_speakers([{"start": 9.0, "end": 10.0, "speaker": "A"}], turns) == {}

    diar_recordings = [{
        "segments": [{"start": 0.0, "end": 2.0, "speaker": "A"},
                     {"start": 2.0, "end": 3.0, "speaker": "B"}],
        "reference": turns,
        "speaker_embeddings": [
            {"speaker": "A", "status": "ok", "embedding": list(bases["s000"]), "speech_ms": 2000},
            {"speaker": "B", "status": "ok", "embedding": list(bases["s001"]), "speech_ms": 2000},
            {"speaker": "C", "status": "insufficient_audio", "embedding": None, "speech_ms": 100},
        ],
    }]
    candidates = [("alice", [bases["s000"]]), ("bob", [bases["s001"]])]
    diar_metrics = diarized_attribution_metrics(diar_recordings, candidates, 0.5, 0.1, 500)
    assert diar_metrics["diarized_speakers"] == 3, diar_metrics
    assert diar_metrics["status_ok"] == 2 and abs(diar_metrics["status_ok_coverage"] - 2 / 3) < 1e-9
    assert diar_metrics["accuracy"] == 1.0 and diar_metrics["false_id_rate"] == 0.0, diar_metrics
    assert diar_metrics["reference_coverage"] == 1.0, diar_metrics
    # A short speaker is dropped once min_speech_ms exceeds its clean speech.
    diar_short = diarized_attribution_metrics(
        [{"segments": diar_recordings[0]["segments"], "reference": turns,
          "speaker_embeddings": [
              {"speaker": "A", "status": "ok", "embedding": list(bases["s000"]), "speech_ms": 600},
              {"speaker": "B", "status": "ok", "embedding": list(bases["s001"]), "speech_ms": 2000},
          ]}], candidates, 0.5, 0.1, 1500)
    assert diar_short["embedded"] == 1 and diar_short["embedded_coverage"] == 0.5, diar_short
    # An unknown reference speaker predicted as a candidate counts as a false ID.
    diar_unknown = diarized_attribution_metrics(
        [{"segments": [{"start": 2.0, "end": 3.0, "speaker": "B"}],
          "reference": [{"start": 2.0, "end": 3.0, "speaker": "carol"}],
          "speaker_embeddings": [
              {"speaker": "B", "status": "ok", "embedding": list(bases["s000"]), "speech_ms": 2000},
          ]}], candidates, 0.5, 0.1, 500)
    assert diar_unknown["accuracy"] == 0.0 and diar_unknown["false_id_rate"] == 1.0, diar_unknown

    # --- temp checkpoint carrying a sweep operating_point ---
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "spk"
        src.mkdir()
        (src / "config.json").write_text(json.dumps({"model_type": "ecapa_tdnn_speaker", "x": 1}))
        (src / "model.safetensors").write_bytes(b"weights")
        work = Path(td) / "work"
        work.mkdir()
        tmp_dir = prepare_checkpoint_for_op(
            src, work, {"accept_threshold": 0.0, "ambiguity_margin": 0.0,
                        "min_speech_ms": 1, "overlap_threshold": 0.4})
        cfg = json.loads((tmp_dir / "config.json").read_text())
        assert cfg["model_type"] == "ecapa_tdnn_speaker" and cfg["x"] == 1, cfg
        assert cfg["operating_point"]["overlap_threshold"] == 0.4, cfg
        assert cfg["operating_point"]["min_speech_ms"] == 1, cfg
        assert (tmp_dir / "model.safetensors").is_symlink()
        shutil.rmtree(tmp_dir)
    print("eval_voice_id self-test: PASS")
    return 0




# --------------------------------------------------------------------------- CLI


def parse_args(argv):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speaker-model", help="`ecapa_tdnn_speaker` checkpoint directory")
    p.add_argument("--manifest", help="speaker manifest JSON (`enroll` / `test` clips per speaker)")
    p.add_argument("--diar-manifest", help="diarization manifest JSON (recordings + RTTM/segments)")
    p.add_argument("--diarizer", help="Nemotron-3-Diarization checkpoint directory")
    p.add_argument("--lunatic-local", default="./lunatic-local", help="lunatic-local binary path")
    p.add_argument("--serve", help="use a running `serve <spk_dir>` base URL instead of embed-voice")
    p.add_argument("--cache", help="JSON embedding cache file (stores embedding vectors)")
    p.add_argument("--gallery-sizes", default=",".join(map(str, DEFAULT_GALLERY_SIZES)),
                   help="comma-separated 1:N gallery sizes (default 5,20,50,100,1000; each is "
                        "capped to the enrolled speaker count, minimum 2)")
    p.add_argument("--trials", type=int, default=20, help="random gallery subsets per size (<=100)")
    p.add_argument("--max-probes", type=int, default=200,
                   help="probe clips randomly sampled per trial (0 = all)")
    p.add_argument("--impostor-pairs", type=int, default=20,
                   help="random impostor candidates scored per probe for 1:1 EER")
    p.add_argument("--overlap-thresholds", default=",".join(map(str, DEFAULT_OVERLAP_GRID)),
                   help="clean-span overlap thresholds to sweep for diarized attribution")
    p.add_argument("--target-far", type=float, default=DEFAULT_TARGET_FAR,
                   help="open-set 1:N false-ID target for the recommended operating point")
    p.add_argument("--target-gallery-size", type=int, default=DEFAULT_TARGET_GALLERY_SIZE,
                   help="largest gallery size the recommended operating point must satisfy")
    p.add_argument("--min-coverage", type=float, default=0.95,
                   help="minimum retained probe fraction when choosing min_speech_ms")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for gallery/impostor sampling")
    p.add_argument("--out", help="write the JSON report to this file (default: stdout)")
    p.add_argument("--self-test", action="store_true", help="run the synthetic math self-test")
    args = p.parse_args(argv)
    if args.self_test:
        return args
    for required in ("speaker_model", "manifest"):
        if not getattr(args, required):
            p.error(f"--{required.replace('_', '-')} is required")
    args.gallery_sizes = [int(x) for x in args.gallery_sizes.split(",") if x.strip()]
    args.overlap_thresholds = [float(x) for x in args.overlap_thresholds.split(",") if x.strip()]
    if not args.gallery_sizes or any(s < 1 for s in args.gallery_sizes):
        p.error("--gallery-sizes must list positive integers")
    if any(not (0.0 <= t <= 1.0) for t in args.overlap_thresholds):
        p.error("--overlap-thresholds must be in [0, 1]")
    if bool(args.diar_manifest) != bool(args.diarizer):
        p.error("--diar-manifest and --diarizer must be given together")
    return args


def evaluate(args):
    speakers = load_speaker_manifest(args.manifest)
    store = EmbeddingStore(args)
    enrolled, probes = build_profiles(speakers, store)
    if len(enrolled) < 2:
        raise SystemExit(f"need at least 2 enrolled speakers, got {len(enrolled)}")
    if not probes:
        raise SystemExit("no test clips could be embedded")
    store.save()

    sizes = []
    for s in args.gallery_sizes:
        capped = min(s, len(enrolled))
        if capped >= 2 and capped not in sizes:
            sizes.append(capped)
    probes_sampled = args.max_probes if args.max_probes > 0 else None

    # Precompute open-set records once; the sweep and recommendation reuse them.
    records_by_size = {}
    open_set = {}
    for size in sizes:
        trial_cap = args.trials if size <= 100 else 1
        records_by_size[size] = {
            "centroid": open_set_records(enrolled, probes, size, trial_cap, args.seed,
                                         "centroid", probes_sampled),
            "max_sample": open_set_records(enrolled, probes, size, trial_cap, args.seed,
                                           "max_sample", probes_sampled),
        }
        open_set[str(size)] = {
            "trials": 1 if size >= len(enrolled) else trial_cap,
            "enrolled_available": len(enrolled),
            "capped": size < max(args.gallery_sizes),
        }

    recommendation = recommend_operating_point(
        {size: records_by_size[size]["centroid"] for size in sizes},
        target_far=args.target_far,
        target_size=args.target_gallery_size,
        min_coverage=args.min_coverage,
    )
    # Overlap threshold comes from the diarized attribution sweep when a manifest is supplied.
    diar_report = None
    if args.diar_manifest:
        diar_recordings = load_diar_manifest(args.diar_manifest)
        diar_report = evaluate_diarized(args, diar_recordings, enrolled, recommendation)
        if diar_report["recommended_overlap_threshold"] is not None:
            recommendation["overlap_threshold_source"] = "diarized_attribution"
            recommendation["overlap_threshold"] = diar_report["recommended_overlap_threshold"]
    if "overlap_threshold" not in recommendation:
        recommendation["overlap_threshold"] = 0.3
        recommendation["overlap_threshold_source"] = "default_uncalibrated_fallback"

    # 1:1 verification (both scorings, at the recommended accept_threshold).
    verification = {}
    for scoring in ("centroid", "max_sample"):
        genuine, impostor = verification_scores(
            enrolled, probes, scoring, args.impostor_pairs, args.seed)
        verification[scoring] = verification_metrics(
            genuine, impostor, threshold=recommendation["accept_threshold"])

    # Open-set 1:N metrics at the recommended operating point (both scorings, every size).
    for size in sizes:
        for scoring in ("centroid", "max_sample"):
            open_set[str(size)][scoring] = open_set_metrics(
                records_by_size[size][scoring],
                recommendation["accept_threshold"],
                recommendation["ambiguity_margin"],
                recommendation["min_speech_ms"])

    report = {
        "tool": "tools/voice_id_reference/eval_voice_id.py",
        "model_key": store.model_key,
        "enrolled_speakers": len(enrolled),
        "probes": len(probes),
        "embedding_errors": store.errors,
        "enrollment_mode": "embed-voice (raw untrimmed clip; VAD measures speech_ms only)",
        "diarized_query_mode": "diarize --return-speaker-embeddings (clean non-overlapped spans)",
        "verification_1to1": verification,
        "open_set_1n": open_set,
        "diarized_attribution": diar_report,
        "recommended_operating_point": recommendation,
        "notes": [
            "Recommended operating point targets open-set 1:N false-ID <= target_far at the "
            "target_gallery_size gallery; paste it into OPERATING_POINT in "
            "tools/voice_id_reference/export_ecapa.py and re-run the exporter to lock config.json.",
            "Impostor 1:1 pairs are seeded random samples per probe (--impostor-pairs); open-set "
            "1:N trials are seeded random gallery subsets (--trials, --max-probes).",
        ],
    }
    if args.diar_manifest is None:
        report["notes"].append(
            "No --diar-manifest: overlap_threshold falls back to 0.3 (the uncalibrated default).")
    return report


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return self_test()
    report = evaluate(args)
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text)
        rec = report["recommended_operating_point"]
        print(f"wrote {args.out}: enrolled={report['enrolled_speakers']} probes={report['probes']} "
              f"recommended accept_threshold={rec['accept_threshold']} "
              f"ambiguity_margin={rec['ambiguity_margin']} min_speech_ms={rec['min_speech_ms']} "
              f"overlap_threshold={rec['overlap_threshold']} target_met={rec['target_met']}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
