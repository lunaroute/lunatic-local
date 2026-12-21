"""Measure warm greedy or seeded sampled Hy-MT3 decode (use --ctx 4096 or larger).

Run with the server idle. Each case primes its prompt once, then times exact
prefix hits. The cached logits supply the first token, so report N-1 decode
steps per HTTP round trip, including request overhead. Compare the output
fingerprints between builds as well as the medians. With --quant, report a
logical traffic estimate for Tencent's official layouts, not a DRAM counter.
"""

import argparse
import concurrent.futures
import threading
import hashlib
import json
import statistics
import time
import urllib.request


INSTRUCTION = (
    'Translate the following text into French. Note that you should only output '
    'the translated result without any additional explanation:\n\n'
)
TEXT = (
    'The mountains of northern Italy are a popular destination for hikers and climbers. '
    'Many families return year after year to explore the vast network of trails that '
    'connects the small villages scattered throughout the region. In spring, wildflowers '
    'cover the meadows and the snow melts from the highest peaks.'
)


def decode_bytes(quant, prompt, generated):
    # Count each matrix once. The tied embedding is the full output projection.
    layers, hidden, kv, ffn, vocab = 32, 2048, 4 * 128, 6144, 120818
    q8 = 34 / 32
    gate_up, down = (144 / 256, 210 / 256) if quant == 'Q4_K_M' else (q8, q8)
    weights = layers * hidden * (2 * (hidden + kv) * q8 + ffn * (2 * gate_up + down))
    weights += vocab * hidden * down
    # N-1 steps attend to prompt+1 ... prompt+N-1. Count each FP16 K/V
    # row once across grouped heads; exclude activations, norms and cache writes.
    return weights + layers * 2 * kv * 2 * (prompt + generated / 2)


def bench(port, runs, repeats, quant, stream_gbs, sampled=False):
    payload = {
        'model': 'default', 'temperature': 0, 'max_tokens': 40,
        'messages': [{'role': 'user', 'content': INSTRUCTION + TEXT * repeats}],
    }
    if sampled:
        payload.update(temperature=0.7, top_k=20, top_p=0.8, seed=42)
    request = urllib.request.Request(
        f'http://127.0.0.1:{port}/v1/chat/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'},
    )
    times = []
    for i in range(runs + 1):
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
        elapsed = time.perf_counter() - start
        usage = result['usage']
        prompt = usage['prompt_tokens']
        generated = usage['completion_tokens']
        text = result['choices'][0]['message']['content']
        if not text or generated < 2:
            raise RuntimeError('No measurable translation returned')
        if i == 0:
            reference = (text, generated)
            continue
        if usage['prompt_tokens_details']['cached_tokens'] != prompt:
            raise RuntimeError('Prompt was not fully cached; check for concurrent requests')
        if (text, generated) != reference:
            raise RuntimeError('Output changed on a cache hit')
        times.append(elapsed)
    rate = (generated - 1) / statistics.median(times)
    fingerprint = hashlib.sha256(text.encode()).hexdigest()[:16]
    line = f'{prompt:5d} prompt tokens  {generated:3d} output tokens  {rate:6.2f} tok/s  {fingerprint}'
    if quant:
        effective = rate * decode_bytes(quant, prompt, generated) / 1e9
        line += f'  {effective:.1f} effective GB/s'
        if stream_gbs:
            line += f'  {100 * effective / stream_gbs:.1f}% of stream benchmark'
    print(line, flush=True)


def concurrent_bench(port, runs, width, same_target):
    """Time full HTTP bursts including prefill, queueing, and response delivery."""
    languages = ['French', 'Spanish', 'Japanese', 'German', 'Portuguese', 'Italian', 'Chinese', 'Hebrew']
    barrier = threading.Barrier(width)

    def translate(i):
        language = 'French' if same_target else languages[i % len(languages)]
        prompt = INSTRUCTION.replace('French', language) + f'Trail {i + 1}: ' + TEXT
        payload = {'model': 'default', 'temperature': 0, 'max_tokens': 40,
                   'messages': [{'role': 'user', 'content': prompt}]}
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                     data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        barrier.wait(timeout=30)
        with urllib.request.urlopen(req, timeout=120) as response:
            result = json.load(response)
        text = result['choices'][0]['message']['content']
        if not text:
            raise RuntimeError(f'Empty response for row {i}')
        return result['usage']['completion_tokens'], hashlib.sha256(text.encode()).hexdigest()[:16]

    rates = []
    with concurrent.futures.ThreadPoolExecutor(width) as pool:
        for run in range(runs + 1):
            start = time.perf_counter()
            rows = list(pool.map(translate, range(width)))
            elapsed = time.perf_counter() - start
            if not run:
                reference = rows
                continue
            if rows != reference:
                raise RuntimeError('Output changed across bursts; check batch grouping')
            rates.append(sum(n for n, _ in rows) / elapsed)
    print(f'{width} requests, median {statistics.median(rates):.2f} aggregate output tok/s including prefill')
    print(' '.join(h for _, h in reference))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--sampled', action='store_true', help='single-request sampling at T=0.7, top_k=20, top_p=0.8, seed=42')
    parser.add_argument('--same-target', action='store_true', help='use a common French instruction for concurrent requests')
    parser.add_argument('--concurrency', type=int, choices=range(2, 17), help='time concurrent bursts instead of cached decode')
    parser.add_argument('--long', action='store_true', help='also measure a 3,545-token prompt')
    parser.add_argument('--quant', choices=('Q4_K_M', 'Q8_0'), help='official Tencent checkpoint layout')
    parser.add_argument('--stream-gbs', type=float, help='measured GPU streaming GB/s (requires --quant)')
    args = parser.parse_args()
    if args.stream_gbs is not None and (not args.quant or not args.stream_gbs > 0):
        parser.error('--stream-gbs requires a positive value and --quant')
    if args.runs < 1:
        parser.error('--runs must be positive')
    if args.sampled and args.concurrency:
        parser.error('--sampled is for single requests; concurrent translation is greedy')
    if args.concurrency:
        concurrent_bench(args.port, args.runs, args.concurrency, args.same_target)
    elif args.same_target:
        parser.error('--same-target requires --concurrency')
    else:
        counts = (1, 8, 32, 64) if args.long else (1, 8, 32)
        for count in counts:
            bench(args.port, args.runs, count, args.quant, args.stream_gbs, args.sampled)
