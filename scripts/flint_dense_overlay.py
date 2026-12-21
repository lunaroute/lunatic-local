"""Fetch only the dense tensors of Unsloth's Flint v1.1 UD-IQ2_XXS (Apache 2.0).

Run from the repository root with Python 3 and curl. The result is a partial
GGUF for FLINT_DENSE_OVERRIDE, NOT a standalone model. Requires ~1.3 GB for
weights and another ~1.3 GB for the sidecar created on first use.
"""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import subprocess
import tempfile

URL = ('https://huggingface.co/unsloth/flint-v1.1-GGUF/resolve/'
       '3a53d35c54c9cc25c24d535df4d262e10ab04b33/flint-v1.1-UD-IQ2_XXS.gguf')
OUTPUT = Path('models/flint/dense/flint-v1.1-UD-dense.gguf')
# Offsets are for this exact revision. Verify the header before interpreting it.
DIRECTORY, DATA, END = 5421702, 5470848, 11904874240
HEADER_SHA = 'b6e17a76842425f8fb5cb080323bddcdd624d7b4d61ef2a0eda76486a873c773'
OUTPUT_SHA = 'b68c9a083c5b11928138f9457df9a010537cbb8b8c4cfd40251b3e076d4c9aa5'


def fetch(start, end):
    data = subprocess.check_output([
        'curl', '-fsSL', '--retry', '3', '--max-time', '120', '--max-filesize',
        str(end - start), '--range', f'{start}-{end - 1}', URL,
    ])
    if len(data) != end - start:
        raise ValueError(f'Incomplete range {start}:{end}')
    return data


def plan(header):
    if hashlib.sha256(header).hexdigest() != HEADER_SHA:
        raise ValueError('Unexpected source GGUF header')
    pos = DIRECTORY
    tensors = []
    for _ in range(struct.unpack_from('<Q', header, 8)[0]):
        start = pos
        length, = struct.unpack_from('<Q', header, pos)
        name = header[pos + 8:pos + 8 + length]
        pos += 8 + length
        dims, = struct.unpack_from('<I', header, pos)
        pos += 4 + 8 * dims
        kind, offset = struct.unpack_from('<IQ', header, pos)
        # Preserve each directory entry except its data offset.
        tensors.append((DATA + offset, kind, name, header[start:pos + 4]))
        pos += 12
    tensors.sort()
    out = bytearray(header[:DIRECTORY])
    offset = count = 0
    groups = []
    for i, (start, kind, name, entry) in enumerate(tensors):
        if kind == 0 or b'_exps.' in name:  # Keep F32 norms/routers and routed experts from base.
            continue
        end = tensors[i + 1][0] if i + 1 < len(tensors) else END
        out.extend(entry + struct.pack('<Q', offset))
        count += 1
        offset += end - start
        # Coalesce neighboring attention projections across tiny norm gaps.
        if not groups or start - groups[-1][-1][1] > 1 << 20:
            groups.append([])
        groups[-1].append((start, end))
    struct.pack_into('<Q', out, 8, count)
    out.extend(bytes(-len(out) % 32))
    return out, groups


def load_group(ranges):
    first = ranges[0][0]
    data = fetch(first, ranges[-1][1])
    return b''.join(data[a - first:b - first] for a, b in ranges)


def main():
    if OUTPUT.exists():
        raise SystemExit(f'Not overwriting {OUTPUT}')
    header, groups = plan(fetch(0, DATA))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        partial = Path(tmp) / OUTPUT.name
        digest = hashlib.sha256(header)
        with partial.open('wb') as f, ThreadPoolExecutor(4) as pool:
            f.write(header)
            # Bound memory even if a range request stalls.
            for i in range(0, len(groups), 8):
                for chunk in pool.map(load_group, groups[i:i + 8]):
                    digest.update(chunk)
                    f.write(chunk)
        if digest.hexdigest() != OUTPUT_SHA:
            raise ValueError('Dense overlay checksum mismatch')
        partial.rename(OUTPUT)
    print(OUTPUT)


if __name__ == '__main__':
    main()
