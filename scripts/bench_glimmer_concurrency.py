"""Multi-stream Glimmer throughput sweep: aggregate and steady-state decode tok/s per concurrency.

Sends `C` concurrent same-task streaming requests to a running `serve --slots N` and reports per wave:
  e2e    = total completion tokens / wall time (first send -> last finish)
  decode = sum over streams of (tokens / (last_chunk - first_chunk)); i.e. decode rate while live
  agg    = total tokens / (max(last) - min(first)): aggregate decode throughput across live streams
  steady = total tokens / (min(last) - max(first)): aggregate while ALL streams are decoding
Per-chunk arrival times give exact TTFT and decode windows; nothing is estimated.
"""
import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from urllib.request import Request, urlopen

TASKS = {
    'code': 'Write a complete Python LRU cache with type hints and five unit tests.',
    'prose': 'Explain why a rainbow forms to a ten-year-old in six detailed paragraphs.',
}


def chat(url, model, prompt, tokens, temp):
    body = dict(model=model, messages=[dict(role='user', content=prompt)],
                reasoning_effort='none' if temp == 0 else 'low', temperature=temp,
                max_tokens=tokens, stream=True, stream_options={'include_usage': True})
    request = Request(url + '/v1/chat/completions', json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    first = last = None
    usage = {}
    with urlopen(request, timeout=1200) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith('data:'):
                continue
            payload = line[5:].strip()
            if payload == '[DONE]':
                break
            event = json.loads(payload)
            now = time.perf_counter()
            if event['choices'] and event['choices'][0].get('delta', {}).get('content'):
                first = first or now
                last = now
            if event.get('usage'):
                usage = event['usage']
    return dict(send=t0, first=first, last=last, tokens=usage.get('completion_tokens', 0))


def wave(url, model, c, task, tokens, temp, trial):
    prompt = f'Example {trial + 1}: {TASKS[task]}'
    with ThreadPoolExecutor(max_workers=c) as pool:
        rows = [f.result() for f in [pool.submit(chat, url, model, f'{prompt} (stream {i})', tokens, temp)
                                     for i in range(c)]]
    live = [r for r in rows if r['first'] is not None and r['last'] > r['first']]
    if not live:
        raise RuntimeError('no stream produced content')
    total = sum(r['tokens'] for r in live)
    decode = sum(r['tokens'] / (r['last'] - r['first']) for r in live)
    agg = total / (max(r['last'] for r in live) - min(r['first'] for r in live))
    steady = total / (min(r['last'] for r in live) - max(r['first'] for r in live))
    return dict(e2e=total / (max(r['last'] for r in live) - min(r['send'] for r in live)),
                decode=decode, agg=agg, steady=steady,
                ttft=sorted(r['first'] - r['send'] for r in live)[len(live) // 2], tokens=total)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=8080)
    p.add_argument('--tokens', type=int, default=512)
    p.add_argument('--concurrencies', default='1,2,4,8,16,32,64')
    p.add_argument('--tasks', default='code,prose')
    p.add_argument('--temps', default='0')
    p.add_argument('--waves', type=int, default=1, help='waves per cell; median reported')
    p.add_argument('--json', type=str, help='write results to this file')
    args = p.parse_args()
    url = f'http://127.0.0.1:{args.port}'
    with urlopen(url + '/v1/models', timeout=10) as response:
        model = json.load(response)['data'][0]['id']
    chat(url, model, 'Say hi.', 16, 0)
    out = []
    print(f'{"task":5s} {"T":>4} {"C":>3} {"e2e":>8} {"decode":>8} {"agg":>8} {"steady":>8} {"ttft":>7}')
    for task in args.tasks.split(','):
        for temp in [float(t) for t in args.temps.split(',')]:
            for c in [int(x) for x in args.concurrencies.split(',')]:
                rows = [wave(url, model, c, task, args.tokens, temp, w) for w in range(args.waves)]
                r = {k: median(x[k] for x in rows) for k in ('e2e', 'decode', 'agg', 'steady', 'ttft')}
                out.append(dict(task=task, temp=temp, c=c, **r))
                print(f'{task:5s} {temp:>4} {c:>3} {r["e2e"]:8.1f} {r["decode"]:8.1f} '
                      f'{r["agg"]:8.1f} {r["steady"]:8.1f} {1e3 * r["ttft"]:6.0f}ms')
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(dict(machine=platform.node(), model=model, tokens=args.tokens, rows=out), f, indent=2)


if __name__ == '__main__':
    main()
