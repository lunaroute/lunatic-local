#!/usr/bin/env python3
"""Word-level speaker agreement between a local transcript and an AssemblyAI-style reference transcript.

Local words come from lunatic-local `verbose_json` (a JSON object with "words": [{word, start, end, speaker?}],
or one such object per line from `transcribe --stdin-jsonl`). If the words carry no speaker, give --probs (a
run_reference.py --out file): each word takes the slot with the largest summed probability over its span; a word
with no slot above --threshold in its span takes the slot of the nearest speech segment within 0.5 s, else none.

The reference is markdown with one `**Speaker X:** text` paragraph per turn (as ytx writes AssemblyAI utterances).
It has no times, so the two word sequences are aligned by text (lower case, punctuation stripped, difflib on word
lists), local speakers are mapped one-to-one to reference speakers by the most aligned words, and the score is the
share of aligned words whose mapped speaker matches. Windows (default 10 min) use the local word start times; each
window also reports its own best mapping, so a slot that changes speaker mid-file shows up as a mapping change.

Example:
  compare_words.py --words talk.cohere.json --probs talk.f32.npz --reference talk-assemblyai.md
"""

import argparse
import difflib
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segments import extract_segments, load_probs  # noqa: E402

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def normalise(text):
    return TOKEN.findall(text.lower().replace("\u2019", "'"))


def read_local_words(path):
    with open(path) as f:
        text = f.read()
    try:
        objs = [json.loads(text)]
    except json.JSONDecodeError:
        objs = [json.loads(line) for line in text.splitlines() if line.strip()]
    words = []
    for obj in objs:
        words.extend(obj["words"])
    return words


def read_reference(path):
    """[(token, speaker)] from `**Speaker X:** ...` paragraphs; text outside them is ignored."""
    tokens = []
    speaker = None
    for line in open(path):
        match = re.match(r"\s*\*\*Speaker ([^:*]+):\*\*\s*(.*)", line)
        if match:
            speaker = match.group(1).strip()
            line = match.group(2)
        elif line.startswith(("#", "---")):
            speaker = None
            continue
        if speaker is not None:
            tokens.extend((tok, speaker) for tok in normalise(line))
    return tokens


def assign_speakers(words, probs, frame_s, offset_s, threshold=0.5, nearest_s=0.5):
    segments = extract_segments(probs, frame_s, threshold, offset_s)
    seg_mid = np.array([(s + e) / 2 for s, e, _ in segments]) if segments else np.zeros(0)
    out = []
    for w in words:
        a = max(int(round((w["start"] - offset_s) / frame_s)), 0)
        b = max(int(round((w["end"] - offset_s) / frame_s)), a + 1)
        span = probs[a:b]
        if len(span) and (span > threshold).any():
            out.append(int(span.sum(axis=0).argmax()))
            continue
        best, best_gap = None, nearest_s
        mid = (w["start"] + w["end"]) / 2
        if len(seg_mid):
            for idx in np.argsort(np.abs(seg_mid - mid))[:8]:
                s, e, slot = segments[idx]
                gap = max(s - w["end"], w["start"] - e, 0.0)
                if gap <= best_gap:
                    best, best_gap = slot, gap
        out.append(best)
    return out


def expand_local(words, speakers):
    """One entry per normalised token: (token, speaker, start)."""
    tokens = []
    for w, spk in zip(words, speakers):
        for tok in normalise(w["word"]):
            tokens.append((tok, spk, w["start"]))
    return tokens


def align(local, reference, block=4000):
    """Pairs (local index, reference index) of equal tokens. difflib in blocks keeps the cost down on long files:
    each block of local tokens is matched against the stretch of the reference that the previous block's last match
    points to."""
    pairs = []
    ref_words = [t for t, _ in reference]
    loc_words = [t for t, _, _ in local]
    ref_pos = 0
    for start in range(0, len(loc_words), block):
        chunk = loc_words[start:start + block]
        ref_end = min(len(ref_words), ref_pos + int(block * 1.5) + 500)
        ref_chunk = ref_words[ref_pos:ref_end]
        matcher = difflib.SequenceMatcher(None, chunk, ref_chunk, autojunk=False)
        last = None
        for m in matcher.get_matching_blocks():
            for k in range(m.size):
                pairs.append((start + m.a + k, ref_pos + m.b + k))
                last = ref_pos + m.b + k
        if last is not None:
            ref_pos = last + 1
    return pairs


def best_map(counts, local_ids, ref_ids):
    matrix = np.array([[counts.get((l, r), 0) for r in ref_ids] for l in local_ids])
    if matrix.size == 0:
        return {}
    rows, cols = linear_sum_assignment(-matrix)
    return {local_ids[r]: ref_ids[c] for r, c in zip(rows, cols) if matrix[r, c] > 0}


def score(pairs, local, reference, window_s):
    counts = Counter((local[i][1], reference[j][1]) for i, j in pairs)
    local_ids = sorted({k[0] for k in counts if k[0] is not None})
    ref_ids = sorted({k[1] for k in counts})
    mapping = best_map(counts, local_ids, ref_ids)
    agree = sum(1 for i, j in pairs if mapping.get(local[i][1]) == reference[j][1])
    result = {
        "local_tokens": len(local), "reference_tokens": len(reference), "aligned": len(pairs),
        "unassigned_aligned": sum(1 for i, _ in pairs if local[i][1] is None),
        "mapping": {str(k): v for k, v in mapping.items()},
        "agreement": agree / len(pairs) if pairs else 0.0,
        "confusion": {f"{l}->{r}": c for (l, r), c in sorted(counts.items(), key=lambda kv: -kv[1])},
        "windows": [],
    }
    by_window = {}
    for i, j in pairs:
        by_window.setdefault(int(local[i][2] // window_s), []).append((i, j))
    for w in sorted(by_window):
        wp = by_window[w]
        wcounts = Counter((local[i][1], reference[j][1]) for i, j in wp)
        wmap = best_map(wcounts, sorted({k[0] for k in wcounts if k[0] is not None}), sorted({k[1] for k in wcounts}))
        result["windows"].append({
            "start_s": w * window_s,
            "aligned": len(wp),
            "agreement_global_map": sum(1 for i, j in wp if mapping.get(local[i][1]) == reference[j][1]) / len(wp),
            "agreement_window_map": sum(1 for i, j in wp if wmap.get(local[i][1]) == reference[j][1]) / len(wp),
            "window_map": {str(k): v for k, v in wmap.items()},
            "window_map_differs": any(mapping.get(k) != v for k, v in wmap.items()),
            "reference_speakers": dict(Counter(reference[j][1] for _, j in wp)),
            "local_speakers": {str(k): v for k, v in Counter(local[i][1] for i, _ in wp).items()},
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", required=True, help="lunatic-local verbose_json (object or JSON lines)")
    parser.add_argument("--reference", required=True, help="markdown with **Speaker X:** paragraphs")
    parser.add_argument("--probs", help="run_reference.py --out file, when the words carry no speaker")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--window-min", type=float, default=10.0)
    parser.add_argument("--same-speaker", action="append", default=[], metavar="X,Y",
                        help="treat these reference labels as one person (the reference split them); repeatable")
    parser.add_argument("--json", help="write the full result here")
    args = parser.parse_args()

    words = read_local_words(args.words)
    if args.probs:
        probs, frame_s, offset_s = load_probs(args.probs)
        speakers = assign_speakers(words, probs, frame_s, offset_s, args.threshold)
    else:
        speakers = [w.get("speaker") for w in words]
    local = expand_local(words, speakers)
    reference = read_reference(args.reference)
    for group in args.same_speaker:
        labels = [label.strip() for label in group.split(",")]
        reference = [(tok, labels[0] if spk in labels else spk) for tok, spk in reference]
    pairs = align(local, reference)
    result = score(pairs, local, reference, args.window_min * 60)

    print(f"local tokens {result['local_tokens']}  reference tokens {result['reference_tokens']}  "
          f"aligned {result['aligned']} ({100 * result['aligned'] / max(len(reference), 1):.1f}% of reference)  "
          f"unassigned {result['unassigned_aligned']}")
    print(f"mapping local->reference {result['mapping']}  agreement {100 * result['agreement']:.2f}%")
    for w in result["windows"]:
        print(f"  {w['start_s'] / 60:5.0f} min  aligned {w['aligned']:5d}  agree {100 * w['agreement_global_map']:6.2f}%"
              f"  (window's own map {100 * w['agreement_window_map']:6.2f}% {w['window_map']}"
              f"{'  MAP DIFFERS' if w['window_map_differs'] else ''})  ref {w['reference_speakers']}"
              f"  local {w['local_speakers']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
