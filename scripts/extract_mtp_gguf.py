#!/usr/bin/env python3
"""Extract only the `blk.<N>.nextn.*` MTP block tensors from a remote Qwen3.5/3.8 GGUF via HTTP range
requests and write a standalone `<stem>.gguf` that `discover_qwen35_external_mtp` can load.

The MTP block is a few hundred MB out of a multi-GB file, so this avoids downloading the whole
companion `-mtp.gguf` when the base checkpoint already lives on disk.
"""
import argparse
import json
import os
import struct
import sys
import urllib.request

GGML_TYPES = {}
for i, t in enumerate(["F32", "F16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                       "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S", "IQ4_XS", "I8", "I16",
                       "I32", "I64", "F64", "IQ1_M", "BF16"]):
    GGML_TYPES[i] = t
TYPE_IDS = {v: k for k, v in GGML_TYPES.items()}


def resolve(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.geturl()


def fetch_prefix(url, n):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch_range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, required=True, help="MTP block index (e.g. 64 for qwen35.block_count-1)")
    ap.add_argument("--align", type=int, default=32)
    args = ap.parse_args()

    url = resolve(args.url)
    # Header first: GGUF v3 directories for 150k-token vocabularities run ~3-6 MiB, so fetch 16 MiB.
    head = fetch_prefix(url, 16 << 20)
    magic = head[:4]
    assert magic == b"GGUF", magic
    ver = struct.unpack("<I", head[4:8])[0]
    n_tensors, n_kv = struct.unpack("<QQ", head[8:24])
    p = 24

    kvs = []
    for _ in range(n_kv):
        k, p = rstr(head, p)
        ty = struct.unpack("<I", head[p:p + 4])[0]
        p += 4
        v, p = read_value(head, p, ty)
        kvs.append((k, ty, v))

    tensors = []
    for _ in range(n_tensors):
        name, p = rstr(head, p)
        nd = struct.unpack("<I", head[p:p + 4])[0]
        p += 4
        dims = struct.unpack(f"<{nd}Q", head[p:p + 8 * nd])
        p += 8 * nd
        ty = struct.unpack("<I", head[p:p + 4])[0]
        p += 4
        off = struct.unpack("<Q", head[p:p + 8])[0]
        p += 8
        tensors.append((name, dims, ty, off))
    data_start = p
    while data_start % args.align:
        data_start += 1

    pfx = f"blk.{args.block}."
    keep = [t for t in tensors if t[0].startswith(pfx)]
    if not keep:
        sys.exit(f"no tensors with prefix {pfx}")
    total = 0
    for _, dims, ty, _ in keep:
        total += tensor_size(dims, ty)
    print(f"{len(keep)} MTP tensors, {total / 1e6:.1f} MB", file=sys.stderr)

    # Write header: keep only the metadata keys (drop tokenizer/arch arrays that reference the trunk).
    out = bytearray()
    out += b"GGUF" + struct.pack("<I", ver)
    out += struct.pack("<QQ", len(keep), len(kvs))
    for k, ty, v in kvs:
        wstr(out, k)
        write_value(out, ty, v)
    offs = []
    off = 0
    for _, dims, ty, _ in keep:
        offs.append(off)
        off = (off + tensor_size(dims, ty) + args.align - 1) // args.align * args.align
    for (name, dims, ty, _), o in zip(keep, offs):
        wstr(out, name)
        out += struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<I", ty)
        out += struct.pack("<Q", o)
    while len(out) % args.align:
        out += b"\0"

    with open(args.out, "wb") as f:
        f.write(out)
        # Sort by source offset so we stream the remote file in order (fewer range requests).
        for (name, dims, ty, so), o in sorted(zip(keep, offs), key=lambda t: t[0][3]):
            n = tensor_size(dims, ty)
            f.seek(len(out) + o)
            f.write(fetch_range(url, data_start + so, data_start + so + n - 1))
            print(f"  {name} {n / 1e6:.1f} MB", file=sys.stderr)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)", file=sys.stderr)


# (block_elems, block_bytes) per ggml type; scalar types are handled separately.
BLOCK_GEOM = {2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
              10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 210),
              16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
              22: (256, 82), 23: (256, 136), 29: (256, 56)}


def tensor_size(dims, ty):
    n = 1
    for d in dims:
        n *= d
    if ty in (0, 6, 12):  # F32 / F64 handled below
        return n * 4
    if ty in (1, 30):  # F16 / BF16
        return n * 2
    if ty == 24:
        return n
    if ty == 25:
        return n * 2
    if ty == 26:
        return n * 4
    if ty == 27:
        return n * 8
    be, bb = BLOCK_GEOM[ty]
    return (n // be) * bb


def wstr(out, s):
    b = s.encode("utf-8")
    out += struct.pack("<Q", len(b)) + b


def rstr(b, p):
    n = struct.unpack("<Q", b[p:p + 8])[0]
    p += 8
    return b[p:p + n].decode("utf-8", "replace"), p + n


def read_value(b, p, ty):
    if ty == 8:
        s, p = rstr(b, p)
        return s, p
    if ty == 9:
        et = struct.unpack("<I", b[p:p + 4])[0]
        p += 4
        n = struct.unpack("<Q", b[p:p + 8])[0]
        p += 8
        vals = []
        for _ in range(n):
            v, p = read_value(b, p, et)
            vals.append(v)
        return vals, p
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[ty]
    v = struct.unpack(fmt, b[p:p + struct.calcsize(fmt)])[0]
    return v, p + struct.calcsize(fmt)


def write_value(out, ty, v):
    if ty == 8:
        wstr(out, v)
    elif ty == 9:
        et = type_of(v[0]) if v else 4
        out += struct.pack("<II", et, len(v))
        for x in v:
            write_value(out, et, x)
    else:
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[ty]
        out += struct.pack(fmt, v)


def type_of(v):
    if isinstance(v, bool):
        return 7
    if isinstance(v, int):
        return 4
    if isinstance(v, float):
        return 6
    if isinstance(v, str):
        return 8
    return 4


if __name__ == "__main__":
    main()
