#!/usr/bin/env python3
"""Score diarisation output.

  der     DER with pyannote.metrics (collar 0 and overlap scored by default), per file and pooled.
          Hypotheses may be RTTM, segments JSON (segments.py --format json) or probabilities (.npz from
          run_reference.py --out, or a bare .npy [T, 8] float32 of 10 ms frames, segmented at --threshold).
  agree   Frame agreement between two probability files (.npz or .npy) after the best one-to-one speaker mapping, plus the
          DER of the second against the first (first = reference) and max |delta prob| after mapping.
  steps   Per offline step, max |delta prob| at 10 ms between two run_reference.py --dump-steps files of the same
          audio (for example an f32 run and an f16 run teacher-forced from it).

Examples:
  score.py der --pair ES2004a.rttm ES2004a.f32.npz --pair IS1009a.rttm IS1009a.f32.npz
  score.py agree clip.f32.npz clip.f16.npz
  score.py steps clip.f32.steps.npz clip.f16tf.steps.npz
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segments import extract_segments, load_probs  # noqa: E402


def read_rttm(path):
    segments = []
    for line in open(path):
        fields = line.split()
        if fields and fields[0] == "SPEAKER":
            start, dur = float(fields[3]), float(fields[4])
            segments.append((start, start + dur, fields[7]))
    return segments


def read_hypothesis(path, threshold):
    """(segments, uem extent or None). Probability files give their own extent: the audio they cover."""
    if path.endswith((".npz", ".npy")):
        probs, frame_s, offset_s = load_probs(path)
        return extract_segments(probs, frame_s, threshold, offset_s), (offset_s, offset_s + len(probs) * frame_s)
    if path.endswith(".json"):
        data = json.load(open(path))
        return [(s["start"], s["end"], s["speaker"]) for s in data["segments"]], None
    return read_rttm(path), None


def read_uem(path):
    extents = [tuple(map(float, line.split()[2:4])) for line in open(path) if line.strip()]
    return extents


def to_annotation(segments, uri="file"):
    from pyannote.core import Annotation, Segment
    ann = Annotation(uri=uri)
    for i, (start, end, label) in enumerate(segments):
        if end > start:
            ann[Segment(start, end), i] = str(label)
    return ann


def to_timeline(extents, uri="file"):
    from pyannote.core import Segment, Timeline
    return Timeline([Segment(s, e) for s, e in extents], uri=uri)


def der_components(metric, ref_segments, hyp_segments, uem_extents):
    ref, hyp = to_annotation(ref_segments), to_annotation(hyp_segments)
    uem = to_timeline(uem_extents) if uem_extents else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return metric(ref, hyp, uem=uem, detailed=True)


def fmt_der(name, c):
    total = c["total"] or 1.0
    return (f"{name:<28} DER {100 * c['diarization error rate']:6.2f}%  miss {100 * c['missed detection'] / total:5.2f}%"
            f"  FA {100 * c['false alarm'] / total:5.2f}%  conf {100 * c['confusion'] / total:5.2f}%"
            f"  scored speech {total:8.1f} s")


def cmd_der(args):
    from pyannote.metrics.diarization import DiarizationErrorRate
    metric = DiarizationErrorRate(collar=args.collar, skip_overlap=args.skip_overlap)
    uem_by_index = read_uem(args.uem) if args.uem else None
    results = []
    for i, (ref_path, hyp_path) in enumerate(args.pair):
        ref = read_rttm(ref_path)
        hyp, extent = read_hypothesis(hyp_path, args.threshold)
        if uem_by_index:
            uem = [uem_by_index[i]]
        elif extent:
            uem = [extent]
        else:
            uem = [(0.0, max(max(e for _, e, _ in ref), max((e for _, e, _ in hyp), default=0.0)))]
        c = der_components(metric, ref, hyp, uem)
        results.append({"ref": ref_path, "hyp": hyp_path, **{k: float(v) for k, v in c.items()}})
        print(fmt_der(os.path.basename(hyp_path), c))
    pooled = {k: sum(r[k] for r in results) for k in ("missed detection", "false alarm", "confusion", "total")}
    pooled["diarization error rate"] = (pooled["missed detection"] + pooled["false alarm"] + pooled["confusion"]) / (
        pooled["total"] or 1.0)
    if len(results) > 1:
        print(fmt_der("pooled", pooled))
    if args.json:
        json.dump({"files": results, "pooled": pooled}, open(args.json, "w"), indent=1)


def best_mapping(ref_active, hyp_active):
    """hyp slot -> ref slot maximising co-active frames; hyp slots left over map to None."""
    overlap = ref_active.T.astype(np.int64) @ hyp_active.astype(np.int64)
    rows, cols = linear_sum_assignment(-overlap)
    return {int(c): int(r) for r, c in zip(rows, cols) if overlap[r, c] > 0}


def complete_mapping(mapping, ref_probs, hyp_probs):
    """mapping extended to a full slot permutation: leftover hyp slots go to leftover ref slots by least summed
    |prob difference|. best_mapping drops slots that never cross the threshold; their probabilities still count."""
    left_ref = [r for r in range(ref_probs.shape[1]) if r not in mapping.values()]
    left_hyp = [h for h in range(hyp_probs.shape[1]) if h not in mapping]
    if left_ref and left_hyp:
        cost = np.abs(ref_probs[:, left_ref, None] - hyp_probs[:, None, left_hyp]).sum(axis=0)
        rows, cols = linear_sum_assignment(cost)
        mapping = {**mapping, **{left_hyp[c]: left_ref[r] for r, c in zip(rows, cols)}}
    return mapping


def frame_agreement(ref_probs, hyp_probs, threshold=0.5):
    n = min(len(ref_probs), len(hyp_probs))
    ref_probs, hyp_probs = ref_probs[:n], hyp_probs[:n]
    ref_active, hyp_active = ref_probs > threshold, hyp_probs > threshold
    mapping = best_mapping(ref_active, hyp_active)
    num_slots = ref_probs.shape[1]
    mapped_active = np.zeros((n, num_slots + hyp_probs.shape[1]), bool)
    mapped_probs = np.zeros_like(ref_probs)
    full_mapping = complete_mapping(mapping, ref_probs, hyp_probs)
    for hyp_slot, target in full_mapping.items():
        mapped_probs[:, target] = hyp_probs[:, hyp_slot]
    for hyp_slot in range(hyp_probs.shape[1]):
        target = mapping.get(hyp_slot, num_slots + hyp_slot)
        mapped_active[:, target] |= hyp_active[:, hyp_slot]
    ref_padded = np.concatenate([ref_active, np.zeros((n, hyp_probs.shape[1]), bool)], axis=1)
    speech = ref_padded.any(axis=1) | mapped_active.any(axis=1)
    same = (ref_padded == mapped_active).all(axis=1)
    return {
        "frames": n,
        "speech_frames": int(speech.sum()),
        "speech_frame_agreement": float(same[speech].mean()) if speech.any() else 1.0,
        "all_frame_agreement": float(same.mean()),
        "mapping": mapping,
        "max_abs_prob_delta_mapped": float(np.abs(ref_probs - mapped_probs).max()),
    }


def cmd_agree(args):
    from pyannote.metrics.diarization import DiarizationErrorRate
    ref_probs, frame_s, offset_s = load_probs(args.ref)
    hyp_probs, _, _ = load_probs(args.hyp)
    result = frame_agreement(ref_probs, hyp_probs, args.threshold)
    ref_segments = extract_segments(ref_probs, frame_s, args.threshold, offset_s)
    hyp_segments = extract_segments(hyp_probs, frame_s, args.threshold, offset_s)
    uem = [(offset_s, offset_s + min(len(ref_probs), len(hyp_probs)) * frame_s)]
    c = der_components(DiarizationErrorRate(collar=0.0, skip_overlap=False), ref_segments, hyp_segments, uem)
    result["der_vs_ref"] = float(c["diarization error rate"])
    print(f"speech frames {result['speech_frames']}  agreement {100 * result['speech_frame_agreement']:.3f}%  "
          f"(all frames {100 * result['all_frame_agreement']:.3f}%)  DER vs ref {100 * result['der_vs_ref']:.3f}%  "
          f"max |dprob| after mapping {result['max_abs_prob_delta_mapped']:.4f}  mapping hyp->ref {result['mapping']}")
    if args.json:
        json.dump(result, open(args.json, "w"), indent=1)


def cmd_steps(args):
    a, b = np.load(args.ref), np.load(args.hyp)
    num_steps = int(a["num_steps"])
    if int(b["num_steps"]) != num_steps:
        sys.exit(f"step counts differ: {num_steps} vs {int(b['num_steps'])}")
    rows = []
    for i in range(num_steps):
        p = f"step{i:05d}_"
        for key in ("cache_src", "fifo_src"):
            if not np.array_equal(a[p + key], b[p + key]):
                sys.exit(f"step {i}: {key} differs, the second file was not teacher-forced from the first")
        pa, pb = 1 / (1 + np.exp(-a[p + "logits10"])), 1 / (1 + np.exp(-b[p + "logits10"]))
        delta = np.abs(pa - pb)
        chunk_from = (len(a[p + "cache_src"]) + len(a[p + "fifo_src"])) * 8
        chunk_to = chunk_from + int(a[p + "num_chunk_frames"]) * 8
        rows.append({
            "step": i,
            "max_all": float(delta.max()),
            "max_chunk": float(delta[chunk_from:chunk_to].max()),
            "p99_chunk": float(np.quantile(delta[chunk_from:chunk_to], 0.99)),
            "max_probs80": float(np.abs(a[p + "probs80"] - b[p + "probs80"]).max()),
        })
    for r in rows:
        if args.verbose:
            print(f"step {r['step']:4d}  max|dprob| all {r['max_all']:.5f}  chunk {r['max_chunk']:.5f}"
                  f"  p99 chunk {r['p99_chunk']:.5f}  80ms {r['max_probs80']:.5f}")
    worst = max(rows, key=lambda r: r["max_chunk"])
    print(f"{num_steps} steps  max|dprob| over chunk outputs {worst['max_chunk']:.5f} (step {worst['step']})  "
          f"over all step frames {max(r['max_all'] for r in rows):.5f}  "
          f"median step max {np.median([r['max_chunk'] for r in rows]):.5f}")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    der = sub.add_parser("der", help="DER against reference RTTMs")
    der.add_argument("--pair", nargs=2, action="append", required=True, metavar=("REF_RTTM", "HYP"))
    der.add_argument("--collar", type=float, default=0.0)
    der.add_argument("--skip-overlap", action="store_true", help="exclude overlapped speech (default: scored)")
    der.add_argument("--uem", help="UEM file, one line per --pair in order (default: the audio a .npz covers, "
                                   "else 0 to the last reference or hypothesis end)")
    der.add_argument("--threshold", type=float, default=0.5)
    der.add_argument("--json")
    der.set_defaults(func=cmd_der)
    agree = sub.add_parser("agree", help="frame agreement of two probability files")
    agree.add_argument("ref")
    agree.add_argument("hyp")
    agree.add_argument("--threshold", type=float, default=0.5)
    agree.add_argument("--json")
    agree.set_defaults(func=cmd_agree)
    steps = sub.add_parser("steps", help="per-step max |delta prob| of two step dumps")
    steps.add_argument("ref")
    steps.add_argument("hyp")
    steps.add_argument("--verbose", "-v", action="store_true")
    steps.add_argument("--json")
    steps.set_defaults(func=cmd_steps)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
