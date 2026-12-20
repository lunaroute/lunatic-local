"""Compare warm, single-stream greedy Glimmer runs. No Python dependencies."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
import sys
import time
from urllib.request import Request, urlopen


PROMPTS = {
    'prose': 'Write a detailed essay about how the ocean shapes a coastline. Use six paragraphs, without headings.',
    'counting': 'Count from 1 to 500 separated by commas. Only output the numbers.',
}


@contextmanager
def server(binary, model, draft, accelerated, log):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    args = [model, '--ctx', '2048', '--slots', '1']
    args += ['--draft', draft] if draft else ['--no-draft']
    env = dict(os.environ, LUNATIC_ENABLE_NAX=str(int(accelerated)),
               LUNATIC_GLIMMER_MPP=str(int(accelerated)),
               LUNATIC_GLIMMER_PROSE=str(int(accelerated)), LUNATIC_DFLASH_PROFILE='1')
    with log.open('w') as out:
        subprocess.run([binary, 'info', *args], env=env, stdout=out, check=True)
        proc = subprocess.Popen([binary, 'serve', *args, '--host', '127.0.0.1', '--port', str(port)],
                                env=env, stdout=out, stderr=out)
        try:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + '/v1/models', timeout=2) as resp:
                        json.load(resp)
                    break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError(f'server failed to start; see {log}')
            yield url, port
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def stream(url, prompt, limit):
    body = dict(model='default', temperature=0, reasoning_effort='none', max_tokens=limit,
                stream=True, stream_options={'include_usage': True},
                messages=[{'role': 'user', 'content': prompt}])
    req = Request(url + '/v1/chat/completions', json.dumps(body).encode(),
                  {'Content-Type': 'application/json'})
    text = []
    first = finish = usage = None
    start = time.perf_counter()
    with urlopen(req, timeout=600) as resp:
        for line in resp:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            if event.get('usage'):
                usage = event['usage']
            for choice in event['choices']:
                piece = choice['delta'].get('content')
                if piece:
                    first = first or time.perf_counter()
                    text.append(piece)
                finish = choice.get('finish_reason') or finish
        else:
            raise ValueError('incomplete SSE stream')
    end = time.perf_counter()
    if not first or not finish or not usage or usage['completion_tokens'] < 2:
        raise ValueError('need a complete visible response with usage and at least two tokens')
    n = usage['completion_tokens']
    return dict(ttft_ms=1000 * (first - start), decode_tps=(n - 1) / (end - first),
                tokens=n, prompt=usage['prompt_tokens'], cached=usage['prompt_tokens_details']['cached_tokens'],
                finish=finish, sha256=sha256(''.join(text).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('draft', type=Path)
    parser.add_argument('--binary', type=Path, default=Path('target/release/lunatic-local'))
    parser.add_argument('--baseline', type=Path, help='optional unmodified plain greedy binary')
    parser.add_argument('--quality', action='store_true', help='also check the 24 short direct-answer cases')
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--tokens', type=int, default=128)
    parser.add_argument('--output', type=Path, default=Path('glimmer-results'))
    args = parser.parse_args()
    if args.trials < 1 or not 32 <= args.tokens <= 1536:
        parser.error('expected at least one trial and 32..1536 tokens')
    args.output.mkdir(parents=True, exist_ok=True)
    configs = [('plain', args.baseline or args.binary, None, False),
               ('adaptive', args.binary, args.draft, False),
               ('accelerated', args.binary, args.draft, True)]
    reference = {}
    mismatches = 0
    for label, binary, draft, accelerated in configs:
        rows = []
        with server(binary, args.model, draft, accelerated, args.output / f'{label}.log') as (url, port):
            stream(url, 'Write a short story about a dog.', 48)
            for trial in range(args.trials):
                for task, prompt in PROMPTS.items():
                    row = stream(url, f'Example {trial + 1}: {prompt}', args.tokens)
                    identity = tuple(row[k] for k in ('sha256', 'finish', 'tokens', 'prompt'))
                    same = reference.setdefault((trial, task), identity) == identity
                    mismatches += int(not same)
                    rows.append(dict(task=task, trial=trial + 1, matches_plain=same, **row))
            if args.quality:
                result = args.output / f'{label}-quality.json'
                subprocess.run([sys.executable, Path(__file__).with_name('glimmer_quality.py'),
                                result, '--port', str(port)], check=True)
                for case in json.loads(result.read_text()):
                    identity = (case['reply'], case['finish'])
                    mismatches += int(reference.setdefault(case['prompt'], identity) != identity)
        (args.output / f'{label}.json').write_text(json.dumps(rows, indent=2) + '\n')
        for task in PROMPTS:
            group = [r for r in rows if r['task'] == task]
            tps = median(r['decode_tps'] for r in group)
            ttft = median(r['ttft_ms'] for r in group)
            matches = sum(r['matches_plain'] for r in group)
            print(f'{label:12} {task:9} {tps:6.2f} decode tok/s  {ttft:6.0f} ms TTFT  '
                  f'{matches}/{len(group)} match plain', flush=True)
    if mismatches:
        raise SystemExit(f'{mismatches} mismatched responses; inspect {args.output} before comparing rates')


if __name__ == '__main__':
    main()
