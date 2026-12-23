#!/usr/bin/env python3
"""Compare Linux UMA expert streaming in fresh, no-swap systemd user scopes."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time

MIB = 1 << 20
PROMPTS = [(f"What is the capital of {country}? Answer in a short full sentence.", 16, city)
           for country, city in [("France", "Paris"), ("Japan", "Tokyo")]] + [
    ("Explain why the sky looks blue in three sentences.", 32, "")]


def check_budget(cache, limit, swap_delta_kib=0):
    if swap_delta_kib > 512 * 1024:
        raise ValueError(f'host swap grew by {swap_delta_kib} KiB; stop before another trial')
    if limit < 10240 or (cache is not None and not 0 < cache <= limit - 6144):
        raise ValueError(f"unsafe pool {cache} MiB in {limit} MiB scope")


def validate(rows, reference, cache, limit):
    check_budget(cache, limit)
    if len(rows) != len(PROMPTS) * 2 or len(reference) != len(rows):
        raise ValueError("skipped mandatory case")
    for row, expected, (_, cap, city) in zip(rows, reference, PROMPTS * 2):
        if not row['text'] or city not in row['text'] or not 0 < row['tokens'] <= cap:
            raise ValueError(f"bad completion: {row}")
        if not city and row['tokens'] != cap:
            raise ValueError("short decode")
        if row.get('hit') is None or row.get('read') is None or not 0 <= row['hit'] <= 1 or row['read'] <= 0:
            raise ValueError("missing or invalid MoE headers")
        if (row['text'], row['tokens']) != (expected['text'], expected['tokens']):
            raise ValueError(f"different completions: {row} vs {expected}")


def self_test():
    valid = [dict(text=v or "blue", tokens=n, hit=0.25, read=123) for _, n, v in PROMPTS] * 2
    validate(valid, valid, 512, 10240)
    for rows, cache in [(valid[:-1], 512), ([dict(valid[0], text="Paris!")] + valid[1:], 512),
                        ([dict(valid[0], hit=None)] + valid[1:], 512), (valid, 16384)]:
        try:
            validate(rows, valid, cache, 10240)
        except ValueError:
            continue
        raise AssertionError("accepted incomplete, mismatched or unsafe run")
    try:
        check_budget(4096, 11264, 1292680)
    except ValueError:
        print("self-test passed")
        return
    raise AssertionError('continued after host swap pressure')


def fields(path):
    return {row[0].rstrip(':'): int(row[1]) for row in map(str.split, path.read_text().splitlines())
            if len(row) > 1 and row[1].isdigit()}


def sample(proc, scope):
    drm = []
    for fd in (proc / 'fdinfo').glob('*'):
        try:
            drm.extend(line for line in fd.read_text().splitlines() if line.startswith('drm-resident-'))
        except FileNotFoundError:
            continue
    return dict(process_read=fields(proc / 'io')['read_bytes'], hwm_kib=fields(proc / 'status')['VmHWM'],
                drm=drm, file_cache=fields(scope / 'memory.stat')['file'],
                nvme_read=sum(int(p.read_text().split()[2]) * 512 for p in Path('/sys/block').glob('nvme*/stat')))


def trial(binary, model, cache, cold):
    scope = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
    limit = int((scope / 'memory.max').read_text()) // MIB
    check_budget(cache, limit)
    if int((scope / 'memory.swap.max').read_text()) != 0:
        raise ValueError('swap must be disabled in this scope')
    opts = ['--ctx', '1024', '--slots', '1', '--no-draft', '--no-mmproj', '--no-moe-profile']
    if cache is not None:
        opts += ['--moe-stream', 'on', '--moe-cache-mb', str(cache)]
    info = subprocess.check_output([binary, 'info', model, *opts], text=True)
    if 'moe-stream' not in info:
        raise ValueError('streaming not selected: ' + info)
    sidecar = model.with_suffix('.moe.qsc')
    identity = sidecar.stat()
    if cold:
        # Only disposable fixtures, never evict the original model behind a symlink or hard link.
        cold_paths = [model, sidecar]
        for sibling in sorted(model.parent.glob('*-of-*.gguf')):
            if sibling not in cold_paths:
                cold_paths.append(sibling)
        for path in cold_paths:
            if path.is_symlink() or path.stat().st_nlink != 1:
                raise ValueError(f'cold run requires private fixture: {path}')
            with path.open('rb') as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]

    def request(path, body=None):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=180)
        try:
            conn.request('POST' if body else 'GET', path, json.dumps(body) if body else None,
                         {'Content-Type': 'application/json'})
            r = conn.getresponse()
            data = r.read()
            if r.status != 200:
                raise RuntimeError((r.status, data[:500]))
            return json.loads(data), r.headers
        finally:
            conn.close()

    swap = fields(Path('/proc/meminfo'))['SwapFree']
    rows = []
    started = time.monotonic()
    with tempfile.TemporaryFile(mode='w+t') as log:
        p = subprocess.Popen([binary, 'serve', model, *opts, '--host', '127.0.0.1', '--port', str(port)],
                             stdout=log, stderr=log)
        try:
            while True:
                if p.poll() is not None or time.monotonic() - started > 240:
                    raise RuntimeError('server failed to start')
                try:
                    models, _ = request('/v1/models')
                    break
                except ConnectionRefusedError:
                    time.sleep(0.1)
            load = time.monotonic() - started
            proc = Path('/proc') / str(p.pid)
            initial = sample(proc, scope)
            for prompt, n, _ in PROMPTS * 2:
                data, h = request('/v1/chat/completions', dict(model='default', reasoning_effort='none',
                    temperature=0, max_tokens=n, messages=[dict(role='user', content=prompt)]))
                rows.append(dict(text=data['choices'][0]['message']['content'], tokens=data['usage']['completion_tokens'],
                    hit=float(h['x-lunatic-moe-hit-rate']), read=float(h['x-lunatic-moe-read-mib']), **sample(proc, scope)))
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise
            log.seek(0)
            text = log.read()
            print(text, file=sys.stderr, flush=True)
    events = fields(scope / 'memory.events')
    if p.returncode or events['oom'] or events['oom_kill'] or int((scope / 'memory.swap.peak').read_text()):
        raise RuntimeError((p.returncode, events))
    if not os.path.samestat(identity, sidecar.stat()) or identity.st_mtime_ns != sidecar.stat().st_mtime_ns:
        raise RuntimeError('sidecar changed during trial')
    timings = re.findall(r'first_ms=(\d+) gen=(\d+) total_ms=(\d+)', text)
    for row, timing in zip(rows, timings, strict=True):
        first, count, total = map(int, timing)
        if count != row['tokens'] or total <= first:
            raise ValueError((timing, row))
        row.update(first_ms=first, total_ms=total, decode=(count - 1) * 1000 / (total - first))
    validate(rows, rows, cache, limit)
    return dict(binary=str(binary), model=str(model), id=models['data'][0]['id'], cache=cache, limit=limit,
                cold=cold, load=load, plan=info.strip().splitlines()[-1], initial=initial, rows=rows,
                peak=int((scope / 'memory.peak').read_text()), events=events,
                swap_delta_kib=swap - fields(Path('/proc/meminfo'))['SwapFree'],
                actual=[s for s in text.splitlines() if s.startswith('moe-stream:')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--runs', type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--auto', action='store_true')
    mode.add_argument('--cache-mb', type=int, default=512)
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.model or not args.candidate or args.runs < 1:
        parser.error('need --model, --candidate and positive --runs')
    model = args.model.absolute()
    with model.with_suffix('.moe.qsc').open('rb') as f:
        if f.read(12) != b'QWENSIDE\x02\0\0\0':
            raise ValueError('prebuild a v2 streaming sidecar')
    cold = (model.parent / '.moe-benchmark').is_file()
    cache = None if args.auto else args.cache_mb
    if os.environ.get('MOE_BENCH_CHILD') == '1':
        print(json.dumps(trial(args.candidate, model, cache, cold)))
        return
    if not args.baseline:
        parser.error('need --baseline')
    variants = [('baseline', args.baseline, 512), ('candidate', args.candidate, cache)]
    for _, binary, _ in variants:
        subprocess.run([binary, '--version'], stdout=sys.stderr, check=True)
        probe = json.loads(subprocess.check_output([binary, 'probe', '--ctx', '1024', '--json']))
        print(probe['host'], file=sys.stderr)
    reference = None
    stats = {name: [] for name, _, _ in variants}
    for i in range(args.runs):
        for name, binary, mb in variants[::1 if i % 2 == 0 else -1]:
            limit = max(10240, (mb or 0) + 7168)
            check_budget(mb, limit)
            if limit + 2048 > fields(Path('/proc/meminfo'))['MemAvailable'] // 1024:
                raise ValueError(f'unsafe scope: {limit} MiB plus 2 GiB host reserve')
            cmd = ['systemd-run', '--quiet', '--user', '--scope', '-p', f'MemoryMax={limit}M', '-p', 'MemorySwapMax=0',
                   sys.executable, __file__, '--candidate', binary.absolute(), '--model', model]
            cmd += ['--auto'] if mb is None else ['--cache-mb', str(mb)]
            env = {k: v for k, v in os.environ.items() if not k.startswith('LUNATIC_MOE_')}
            result = json.loads(subprocess.check_output(cmd, env=dict(env, MOE_BENCH_CHILD='1')))
            rows = result['rows']
            if reference is None:
                reference = rows
            validate(rows, reference, mb, limit)
            print(json.dumps(dict(variant=name, trial=i, **result)), flush=True)
            check_budget(mb, limit, result['swap_delta_kib'])
            stats[name].append(rows)
    for name, runs in stats.items():
        for idx in (2, 5):
            for key in ('first_ms', 'decode'):
                values = [r[idx][key] for r in runs]
                print(name, 'initial' if idx == 2 else 'repeat', key, 'median', statistics.median(values),
                      'range', min(values), max(values), file=sys.stderr)


if __name__ == '__main__':
    main()
