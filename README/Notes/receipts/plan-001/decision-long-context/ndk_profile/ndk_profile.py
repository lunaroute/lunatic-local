#!/usr/bin/env python3
"""Track B: per-stage split of the accelerator decision attention (NAX branch, HD=128).

Timing-only ablations of crates/vk/metal_shaders/nemotron_decision_attn.metal, built in the clean
gate worktree (upstream 3f517fa3). Each variant: patch, build, restore. Builds run outside the GPU
lock; timing runs run under `lockf` (unbounded) on /tmp/qween-gpu.lock.

Usage: ndk_profile.py WORKTREE OUTDIR MODEL LENGTH
"""
import os, subprocess, sys, shutil
from pathlib import Path

WT, OUT, MODEL, LENGTH = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
OUT.mkdir(parents=True, exist_ok=True)
SRC = WT / 'crates/vk/metal_shaders/nemotron_decision_attn.metal'
ORIG = SRC.read_text()
TIMER = Path(__file__).with_name('decision_ttft.py')

SCORE = 'opS.run(tQ, tK, S);'
PV = 'opP.run(tP0, tV, O);'
VARIANTS = {
    'stock': [],
    'noscore': [(SCORE, '')],                  # QK^T matmul removed (S stays uninitialised)
    'nopv': [(PV, '')],                        # PV matmul removed
    'noexp': [('float pv = (key < valid) ? exp(score[r * KT + key] - m_new) : 0.0f;',
               'float pv = (key < valid) ? score[r * KT + key] - m_new : 0.0f;')],  # softmax exp removed
    'nobars': [('                threadgroup_barrier(mem_flags::mem_threadgroup);\n', '')],  # in-loop barriers
}

def build(name, patches):
    text = ORIG
    for old, new in patches:
        n = text.count(old)
        assert n >= 1, f'{name}: pattern not found: {old[:60]!r}'
        text = text.replace(old, new)
    SRC.write_text(text)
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

binaries = {name: build(name, p) for name, p in VARIANTS.items()}
print('built', sorted(binaries), flush=True)

# Timing phase: one lock hold for all arms, interleaved stock/variant order for drift control.
order = ['stock', 'noscore', 'nopv', 'noexp', 'nobars', 'stock']
script = ' ; '.join(
    f'echo ARM {n}; python3 {TIMER} {binaries[n]} {MODEL} {LENGTH} 40960'
    for n in order)
subprocess.run(['/usr/bin/lockf', '-k', '/tmp/qween-gpu.lock', 'bash', '-c', script],
               stdout=open(OUT / 'timing.log', 'w'), stderr=subprocess.STDOUT, check=False)
print('done', flush=True)
