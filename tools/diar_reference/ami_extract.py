#!/usr/bin/env python3
"""Extract the AMI meetings in a `diarizers-community/ami` parquet shard to 16 kHz WAV files named by meeting id.

Inputs:
  PARQUET    one shard of the diarizers-community/ami dataset (for example ihm/test-00000-of-00003.parquet). Each
             row holds one meeting's audio bytes and its speaker turns (timestamps_start, timestamps_end, speakers).
  RTTM_DIR   directory of the AMI forced-alignment references, one <meeting id>.rttm per meeting (for example
             EN2002b.rttm). The parquet rows carry no meeting id, so each row is named by the RTTM whose
             speech coverage (10 ms grid) has the highest intersection-over-union with the row's own turns.

Output: OUT_DIR/<meeting id>.wav per row (the row's sample rate and channels are kept; the AMI shards are 16 kHz
mono). Prints the best and second-best match for each row so an ambiguous match is visible.

Example:
  ami_extract.py ami/ihm/test-00000-of-00003.parquet ami/rttm ami/wav
"""

import argparse
import glob
import io
import os

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf


def read_rttms(rttm_dir):
    rttms = {}
    for path in sorted(glob.glob(os.path.join(rttm_dir, "*.rttm"))):
        segments = []
        for line in open(path):
            fields = line.split()
            if fields and fields[0] == "SPEAKER":
                segments.append((float(fields[3]), float(fields[4])))
        rttms[os.path.basename(path)[:-len(".rttm")]] = segments
    return rttms


def coverage(segments, n_frames):
    """Boolean speech mask on a 10 ms grid from (start_s, duration_s) segments."""
    mask = np.zeros(n_frames, bool)
    for start, dur in segments:
        mask[int(start * 100):int((start + dur) * 100)] = True
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parquet", help="diarizers-community/ami parquet shard")
    parser.add_argument("rttm_dir", help="directory of <meeting id>.rttm forced-alignment references")
    parser.add_argument("out_dir", help="directory for <meeting id>.wav")
    args = parser.parse_args()

    rttms = read_rttms(args.rttm_dir)
    if not rttms:
        parser.error(f"no .rttm files in {args.rttm_dir}")
    table = pq.read_table(args.parquet)
    os.makedirs(args.out_dir, exist_ok=True)
    for i in range(table.num_rows):
        row = table.slice(i, 1).to_pylist()[0]
        audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        dur = len(audio) / sr
        n_frames = int(dur * 100) + 1
        turns = [(s, e - s) for s, e in zip(row["timestamps_start"], row["timestamps_end"])]
        row_mask = coverage(turns, n_frames)
        scored = []
        for name, segments in rttms.items():
            ref_mask = coverage(segments, n_frames)
            iou = (row_mask & ref_mask).sum() / max((row_mask | ref_mask).sum(), 1)
            scored.append((iou, name))
        scored.sort(reverse=True)
        name = scored[0][1]
        sf.write(os.path.join(args.out_dir, f"{name}.wav"), audio, sr)
        second = scored[1] if len(scored) > 1 else None
        print(f"{i} {row['audio']['path']} {dur:.1f}s sr={sr} -> {name}.wav  best {scored[0][0]:.3f}  "
              f"second {second[0]:.3f} {second[1]}" if second else
              f"{i} {row['audio']['path']} {dur:.1f}s sr={sr} -> {name}.wav  best {scored[0][0]:.3f}")


if __name__ == "__main__":
    main()
