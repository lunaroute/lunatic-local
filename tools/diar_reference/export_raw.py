#!/usr/bin/env python3
"""Export a run_reference.py .npz (--out or --dump-steps) as raw little-endian arrays a Rust test can read.

Writes OUT_DIR/index.json and one OUT_DIR/<array name>.bin per numeric array:
  index.json   {"<name>": {"dtype": "f32" | "i32", "shape": [...], "file": "<name>.bin"}, ...}
  <name>.bin   the array in C order, little-endian, no header.
Conversions: float32 and float64 become f32, int32 and int64 become i32 (an out-of-range int64 is an error),
bool becomes i32 (0/1), scalars have shape []. String arrays (the run's `meta` JSON) are written to
OUT_DIR/meta.json instead of the index.

--merge adds to an existing OUT_DIR/index.json instead of replacing it (an array already there is overwritten).
--check re-reads every exported array from disk and asserts it equals the .npz array after the same conversion
(exactly, bit for bit), and that index.json lists exactly those arrays.

Examples:
  export_raw.py clip.steps.npz ref/clip --check
  export_raw.py clip.f32.npz ref/clip --merge --check
"""

import argparse
import json
import os
import sys

import numpy as np

KIND = {
    np.dtype("float32"): ("f32", "<f4"), np.dtype("float64"): ("f32", "<f4"),
    np.dtype("int32"): ("i32", "<i4"), np.dtype("int64"): ("i32", "<i4"), np.dtype("bool"): ("i32", "<i4"),
}


def convert(name, array):
    """(dtype name, array converted to the little-endian export dtype)."""
    if array.dtype not in KIND:
        raise ValueError(f"{name}: unsupported dtype {array.dtype}")
    label, little = KIND[array.dtype]
    if array.dtype == np.int64:
        info = np.iinfo(np.int32)
        if array.size and (array.min() < info.min or array.max() > info.max):
            raise ValueError(f"{name}: int64 value outside the i32 range")
    return label, np.ascontiguousarray(array.astype(little))


def export(npz_path, out_dir, merge):
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.json")
    index = json.load(open(index_path)) if merge and os.path.exists(index_path) else {}
    data = np.load(npz_path)
    exported = []
    for name in data.files:
        array = data[name]
        if array.dtype.kind == "U":
            with open(os.path.join(out_dir, "meta.json"), "w") as f:
                f.write(str(array))
            continue
        label, converted = convert(name, array)
        converted.tofile(os.path.join(out_dir, f"{name}.bin"))
        index[name] = {"dtype": label, "shape": list(array.shape), "file": f"{name}.bin"}
        exported.append(name)
    with open(index_path, "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
        f.write("\n")
    return exported


def check(npz_path, out_dir, names):
    index = json.load(open(os.path.join(out_dir, "index.json")))
    data = np.load(npz_path)
    for name in names:
        entry = index[name]
        label, expected = convert(name, data[name])
        raw = np.fromfile(os.path.join(out_dir, entry["file"]), dtype=expected.dtype)
        if entry["dtype"] != label or entry["shape"] != list(data[name].shape):
            sys.exit(f"CHECK FAILED {name}: index entry {entry} vs {label} {list(data[name].shape)}")
        if raw.size != expected.size or raw.tobytes() != expected.tobytes():
            sys.exit(f"CHECK FAILED {name}: file contents differ from the .npz")
    for name, entry in index.items():
        if not os.path.exists(os.path.join(out_dir, entry["file"])):
            sys.exit(f"CHECK FAILED {name}: {entry['file']} missing")
    print(f"OK {out_dir}: {len(names)} arrays checked, {len(index)} in the index")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", help="run_reference.py --out or --dump-steps file")
    parser.add_argument("out_dir")
    parser.add_argument("--merge", action="store_true", help="add to an existing index.json")
    parser.add_argument("--check", action="store_true", help="re-read the exported files and assert equality")
    args = parser.parse_args()
    names = export(args.npz, args.out_dir, args.merge)
    if args.check:
        check(args.npz, args.out_dir, names)
    else:
        print(f"{args.out_dir}: {len(names)} arrays")


if __name__ == "__main__":
    main()
