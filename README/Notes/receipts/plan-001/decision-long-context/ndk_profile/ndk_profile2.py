#!/usr/bin/env python3
"""Track B follow-up (plan-lane #1531): staging ablation + 3 more noscore pairs.

kvconst: K and V matmul2d operands read with row stride 0 (same compute, no distinct K/V row
traffic). Timing-only; output is wrong by design. Built from the clean gate worktree (3f517fa3).
Timing under `lockf -k` (unbounded) on /tmp/qween-gpu.lock. LUNATIC_DEC_ATTN=1 and DEC_QS=1 asserted.

Usage: ndk_profile2.py WORKTREE OUTDIR MODEL LENGTH
"""
import os, subprocess, sys, shutil
from pathlib import Path

WT, OUT, MODEL, LENGTH = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
OUT.mkdir(parents=True, exist_ok=True)
SRC = WT / 'crates/vk/metal_shaders/nemotron_decision_attn.metal'
ORIG = SRC.read_text()
TIMER = Path(__file__).with_name('decision_ttft.py')
OLD = 'array<int32_t, 2>{1, int(kvw)});'
NEW = 'array<int32_t, 2>{1, 0});'
assert ORIG.count(OLD) == 2, ORIG.count(OLD)

def build(name, patched):
    SRC.write_text(patched)
    try:
        r = subprocess.run(['/Users/matt/GitHub/Borg/scripts/heavy.sh', '--wait', '1800', 'cargo', 'build',
                            '--release', '-p', 'lunatic-local', '--features', 'metal', '--bin', 'lunatic-local'],
                           cwd=WT, capture_output=True, text=True)
    finally:
        SRC.write_text(ORIG)
    if r.returncode != 0:
        raise SystemExit(f'{name}: build failed\n{r.stderr[-2000:]}')
    dst = OUT / f'lunatic-local.{name}'
    shutil.copy2(WT / 'target/release/lunatic-local', dst)
    return dst

kv = build('kvconst', ORIG.replace(OLD, NEW))
assert SRC.read_text() == ORIG, 'source not restored'
stock = OUT.parent / 'ndk_profile' / 'lunatic-local.stock'
noscore = OUT.parent / 'ndk_profile' / 'lunatic-local.noscore'
assert stock.exists() and noscore.exists()

# Pairs: 3x (stock, kvconst) alternating first arm, then 3x (stock, noscore) alternating.
order = ['stock', 'kvconst', 'kvconst', 'stock', 'stock', 'kvconst',
         'stock', 'noscore', 'noscore', 'stock', 'stock', 'noscore']
bins = {'stock': stock, 'noscore': noscore, 'kvconst': kv}
env = 'DEC_QS=1 LUNATIC_DEC_ATTN=1'
script = ' ; '.join(f'echo ARM {n}; env {env} python3 {TIMER} {bins[n]} {MODEL} {LENGTH} 40960' for n in order)
subprocess.run(['/usr/bin/lockf', '-k', '/tmp/qween-gpu.lock', 'bash', '-c', script],
               stdout=open(OUT / 'timing3.log', 'w'), stderr=subprocess.STDOUT, check=False)
print('done', flush=True)
