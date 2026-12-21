#!/usr/bin/env python3
"""Sequential local HTTP benchmark. Emits JSONL; compare identical prompts across binaries.

python scripts/rdna_bench.py models/Qwen3.5-4B/Q*.gguf --depths 128,8192,32768 --runs 3
Pass exactly one language GGUF (not the vision projector). Use --mode mtp or --draft FILE
for speculation, --task retrieve for needle accuracy. Depths are nominal; the server's
actual token counts are recorded. Run `lunatic-local info` before choosing a context.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


def temperature():
    for path in Path('/sys/class/hwmon').glob('hwmon*/name'):
        try:
            if path.read_text().strip() == 'amdgpu':
                return int(path.with_name('temp1_input').read_text()) / 1000
        except OSError:
            continue
    return None


def prompt(task, depth, run):
    code = str(531217 + 7919 * run)
    question = {
        'retrieve': 'What is the secret code? Reply with the digits only.',
        'count': 'Count from 1 to 500 separated by commas.',
        'prose': 'Explain TCP and UDP with concrete examples in detail.',
        'code': 'Write a Python function for the nth Fibonacci number and include tests.',
    }[task]
    # Change the first user token each time to prevent prefix reuse.
    n = max(0, depth - 48)
    prefix = f'{run}: The secret code is {code}. ' if task == 'retrieve' else f'{run}: '
    return prefix + ' blue' * n + '\n' + question, code


def measure(args, proc, depth, run, reuse=False):
    text, code = prompt(args.task, depth, run)
    if reuse:
        text += ' Please answer now.'
    data = dict(model='default', reasoning_effort='none', temperature=args.temperature, seed=args.seed,
                max_tokens=args.tokens, stream=True, stream_options={'include_usage': True},
                messages=[dict(role='user', content=text)])
    c = http.client.HTTPConnection('127.0.0.1', args.port, timeout=args.timeout)
    start = time.monotonic()
    c.request('POST', '/v1/chat/completions', json.dumps(data), {'Content-Type': 'application/json'})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(r.read()[:500])
    first = usage = None
    output = ''
    for line in r:
        if not line.startswith(b'data: {'):
            continue
        event = json.loads(line[6:])
        if 'error' in event:
            raise RuntimeError(event['error'])
        usage = event.get('usage') or usage
        for choice in event.get('choices', []):
            piece = choice.get('delta', {}).get('content') or ''
            if piece and first is None:
                first = time.monotonic()
            output += piece
    end = time.monotonic()
    c.close()
    if first is None or not usage or not usage['completion_tokens']:
        raise RuntimeError('No completion or token counts')
    count = usage['completion_tokens']
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
    status = Path(f'/proc/{proc.pid}/status').read_text().splitlines()
    rss = next(int(x.split()[1]) for x in status if x.startswith('VmHWM:'))
    return dict(model=args.model.name, checkpoint=str(args.model.resolve()), binary=args.binary,
                mode=args.mode, draft=str(args.draft.resolve()) if args.draft else None,
                n_draft=args.n_draft, temperature=args.temperature, seed=args.seed,
                overrides={k: os.environ[k] for k in ('LUNATIC_WEAVER', 'LUNATIC_SPEC_AUTO',
                           'LUNATIC_SPEC_SAMPLE', 'LUNATIC_KV_F16', 'LUNATIC_QSA_INT8') if k in os.environ},
                task=args.task, reuse=reuse,
                run=run, ctx=args.ctx, depth=depth, prompt=usage['prompt_tokens'], cached=cached,
                completion=count, ttft_ms=round(1000 * (first-start), 2),
                wall_ms=round(1000 * (end-start), 2),
                decode_tps=round((count-1)/(end-first), 2) if count > 1 else None,
                peak_rss_mib=round(rss/1024), gpu_temp_c=temperature(),
                retrieved=output.strip() == code if args.task == 'retrieve' else None,
                sha256=hashlib.sha256(output.encode()).hexdigest(), output=output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('--binary', default='target/release/lunatic-local')
    p.add_argument('--mode', choices=['plain', 'mtp', 'dflash'], default='plain')
    p.add_argument('--draft', type=Path)
    p.add_argument('--n-draft', type=int, help='override the DFlash proposal count')
    p.add_argument('--task', choices=['count', 'prose', 'retrieve', 'code'], default='count')
    p.add_argument('--depths', default='128,8192')
    p.add_argument('--ctx', type=int)
    p.add_argument('--tokens', type=int, default=64)
    p.add_argument('--temperature', type=float, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--reuse', action='store_true', help='also time a similar prompt with a shared prefix')
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--port', type=int, default=0)
    a = p.parse_args()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', a.port))
        a.port = sock.getsockname()[1]
    depths = [int(n) for n in a.depths.split(',')]
    if min(depths) < 1 or a.runs < 1 or a.tokens < 1:
        p.error('depths, runs and tokens must be positive')
    a.ctx = a.ctx or max(depths) + a.tokens + 128
    if a.draft:
        a.mode = 'dflash'
    if a.mode == 'dflash' and not a.draft:
        p.error('dflash requires --draft')
    if a.n_draft is not None and (not a.draft or not 1 <= a.n_draft <= 15):
        p.error('--n-draft requires --draft and a value in 1..15')
    opts = ['--draft', str(a.draft)] if a.draft else ['--n-draft', '1'] if a.mode == 'mtp' else ['--no-draft']
    if a.n_draft is not None:
        opts += ['--n-draft', str(a.n_draft)]
    cmd = [a.binary, 'serve', str(a.model), '--host', '127.0.0.1', '--port', str(a.port),
           '--ctx', str(a.ctx), '--no-mmproj', *opts]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + a.timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=2)
                    c.request('GET', '/v1/models')
                    if c.getresponse().status == 200:
                        c.close()
                        break
                except OSError:
                    pass
                time.sleep(0.25)
            else:
                raise RuntimeError('Server did not become ready')
            measure(a, proc, 64, -1)
            for i, depth in enumerate(depths):
                for run in range(a.runs):
                    index = i*a.runs+run
                    print(json.dumps(measure(a, proc, depth, index)), flush=True)
                    if a.reuse:
                        print(json.dumps(measure(a, proc, depth, index, reuse=True)), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log.seek(0)
            sys.stderr.buffer.write(log.read())


if __name__ == '__main__':
    main()
