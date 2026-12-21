#!/usr/bin/env python3
"""Speaker probabilities (a run_reference.py --out file) to speech segments, as RTTM or JSON.

The segmentation is `Nemotron3DiarizationProcessor.extract_speaker_dict`: a speaker is active in a 10 ms frame
when its probability is above the threshold (default 0.5); each run of active frames is one segment. Speakers keep
their slot number (slots are in order of first appearance). Times include the run's --start offset.

Examples:
  segments.py talk.f32.npz --format rttm > talk.rttm
  segments.py talk.f32.npz --format json --min-speaker-s 10
"""

import argparse
import json
import os
import sys

import numpy as np


def load_probs(path):
    """(probs [T, 8], frame_s, offset_s) from a run_reference.py --out .npz, or from a bare .npy of probabilities
    (2-D [T, 8] float32, 10 ms frames, offset 0)."""
    if path.endswith(".npy"):
        probs = np.load(path)
        if probs.ndim != 2 or probs.dtype != np.float32:
            raise ValueError(f"{path}: expected a 2-D float32 [T, 8] array, got {probs.dtype} {probs.shape}")
        return probs, 0.01, 0.0
    data = np.load(path)
    return data["probs"], float(data["frame_s"]), float(data["offset_s"]) if "offset_s" in data else 0.0


def extract_segments(probs, frame_s=0.01, threshold=0.5, offset_s=0.0):
    """List of (start_s, end_s, slot), sorted by start then slot. Port of `extract_speaker_dict` (whose times are
    rounded to 10 ms; these are exact multiples of frame_s)."""
    active = (probs > threshold).astype(np.int8)
    pad = np.zeros((1, active.shape[1]), np.int8)
    changes = np.diff(np.concatenate([pad, active, pad]), axis=0)
    segments = []
    for slot in range(active.shape[1]):
        starts = np.flatnonzero(changes[:, slot] == 1)
        ends = np.flatnonzero(changes[:, slot] == -1)
        segments.extend((offset_s + s * frame_s, offset_s + e * frame_s, slot) for s, e in zip(starts, ends))
    segments.sort(key=lambda seg: (seg[0], seg[2]))
    return segments


def speech_seconds(segments):
    totals = {}
    for start, end, slot in segments:
        totals[slot] = totals.get(slot, 0.0) + end - start
    return totals


def drop_small_speakers(segments, min_speaker_s=0.0, min_speaker_share=0.0):
    """Drop every segment of a slot whose total speech is below min_speaker_s seconds or below min_speaker_share
    of all speech."""
    totals = speech_seconds(segments)
    all_speech = sum(totals.values()) or 1.0
    keep = {slot for slot, s in totals.items() if s >= min_speaker_s and s / all_speech >= min_speaker_share}
    return [seg for seg in segments if seg[2] in keep]


def to_rttm(segments, file_id):
    return "".join(f"SPEAKER {file_id} 1 {start:.3f} {end - start:.3f} <NA> <NA> spk{slot} <NA> <NA>\n"
                   for start, end, slot in segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probs", help=".npz from run_reference.py --out, or a .npy [T, 8] float32 (10 ms frames)")
    parser.add_argument("--format", choices=["rttm", "json"], default="rttm")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--file-id", help="RTTM file id (default: the .npz name)")
    parser.add_argument("--min-speaker-s", type=float, default=0.0, help="drop slots with less speech than this")
    parser.add_argument("--min-speaker-share", type=float, default=0.0,
                        help="drop slots with less than this share (0-1) of all speech")
    args = parser.parse_args()

    probs, frame_s, offset_s = load_probs(args.probs)
    segments = extract_segments(probs, frame_s, args.threshold, offset_s)
    segments = drop_small_speakers(segments, args.min_speaker_s, args.min_speaker_share)
    if args.format == "rttm":
        file_id = args.file_id or os.path.basename(args.probs).split(".")[0]
        sys.stdout.write(to_rttm(segments, file_id))
    else:
        totals = speech_seconds(segments)
        json.dump({
            "frame_s": frame_s,
            "threshold": args.threshold,
            "speakers": {str(slot): round(s, 2) for slot, s in sorted(totals.items())},
            "segments": [{"start": round(s, 3), "end": round(e, 3), "speaker": slot} for s, e, slot in segments],
        }, sys.stdout, indent=1)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
