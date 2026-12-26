"""Measure public document, code and math prompts on local Neutrino-2 chat servers.

No code is executed. Keep replies local for separate sandboxed evaluation.
Use Python 3.12. Download inputs as described in the recipe.
"""
import argparse
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import median
import time
import zipfile
from urllib.request import Request, urlopen

INPUTS = {
    'humaneval': ('HumanEval.jsonl.gz', 'b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef'),
    'gsm8k': ('gsm8k.jsonl', '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'),
}


def load_inputs(root, suite):
    name, digest = INPUTS[suite]
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected dataset digest for {name}')
    if name.endswith('.gz'):
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.splitlines()]


def answer(reply):
    matches = re.findall(r'(?m)^\s*####\s*\$?(-?\d[\d,]*(?:\.\d+)?)\s*\.?\s*$', reply)
    return Decimal(matches[-1].replace(',', '')) if matches else None


def workload(root, count, seed):
    rng = random.Random(seed)
    code = load_inputs(root, 'humaneval')
    math = load_inputs(root, 'gsm8k')
    tasks = []
    for case in code:
        prompt = ('Complete the following Python function. Return the entire working function, '
                  'including necessary imports, in a single Python code block. '
                  'Do not include tests or explanations.\n\n' + case['prompt'])
        tasks.append(('humaneval', case['task_id'], prompt))
    for index in rng.sample(range(len(math)), count):
        prompt = (math[index]['question'] + '\nShow the calculation. End with a line containing '
                  '#### followed by the final numeric answer only.')
        tasks.append(('gsm8k', str(index), prompt))
    rng.shuffle(tasks)
    return tasks


def request(port, prompt, limit):
    body = dict(model='neutrino-2', temperature=0, reasoning_effort='none', max_tokens=limit,
                messages=[dict(role='user', content=prompt)], stream=True,
                stream_options={'include_usage': True})
    req = Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                  {'Content-Type': 'application/json'})
    start = time.perf_counter()
    first = finish = usage = None
    pieces = []
    with urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            event = json.loads(data)
            usage = event.get('usage') or usage
            for choice in event['choices']:
                text = choice['delta'].get('content')
                if text:
                    first = first or time.perf_counter()
                    pieces.append(text)
                finish = choice.get('finish_reason') or finish
        else:
            raise ValueError('incomplete SSE stream')
    end = time.perf_counter()
    if not first or not finish or not usage:
        raise ValueError('missing text, finish reason or usage')
    tokens = usage['completion_tokens']
    reply = ''.join(pieces)
    return dict(port=port, tokens=tokens, prompt=usage['prompt_tokens'], finish=finish,
                cached=usage.get('prompt_tokens_details', {}).get('cached_tokens'), reply=reply,
                sha256=hashlib.sha256(reply.encode()).hexdigest(), ttft_ms=1000 * (first - start),
                elapsed_ms=1000 * (end - start), decode_tps=(tokens - 1) / (end - first))


def summarize(rows, ports):
    for suite in INPUTS:
        for port in ports:
            group = [r for r in rows if r['suite'] == suite and r['port'] == port]
            if not group:
                continue
            seconds = sum(r['elapsed_ms'] - r['ttft_ms'] for r in group) / 1000
            pooled = sum(r['tokens'] - 1 for r in group) / seconds
            passed = sum(r.get('correct', False) for r in group)
            print(suite, port, len(group), 'responses',
                  round(median(r['decode_tps'] for r in group), 2), 'median tok/s',
                  round(median(r['ttft_ms'] for r in group)), 'ms to first text',
                  round(median(r['elapsed_ms'] for r in group)), 'ms total',
                  round(pooled, 2), 'pooled tok/s',
                  f'{passed} correct' if suite == 'gsm8k' else 'ungraded', flush=True)


def documents(args):
    # Preserve the full first document and its question for each task.
    cases = []
    with (args.inputs / 'longbench.zip').open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
        if digest != 'cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64':
            raise ValueError('unexpected LongBench archive')
        with zipfile.ZipFile(source) as archive:
            for task in args.longbench:
                with archive.open(f'data/{task}.jsonl') as f:
                    case = json.loads(f.readline())
                cases.append((task, case['context'] + '\n\n' + case['input']))

    # Evict the chat prefix before timing. A short prompt can leave its
    # header in the local attention ring, so check the server on every row.
    path = 'crates/serve/src/decisions.rs'
    text = (Path(__file__).resolve().parents[1] / path).read_text()[:5404]
    warmup = f'File {path}\n\n{text}\n\nSummarize the main purpose of this excerpt.'
    rows = []
    with args.output.open('x') as out:
        for port in args.ports:
            request(port, warmup, 8)
        for i, (task, prompt) in enumerate(sorted(cases, key=lambda x: -len(x[1]))):
            counts = set()
            for j in range(len(args.ports)):
                port = args.ports[(i + j) % len(args.ports)]
                row = request(port, prompt, args.tokens)
                del row['reply']
                if row['cached'] != 0:
                    raise ValueError(f"{port} {task} reported {row['cached']} cached tokens")
                counts.add(row['prompt'])
                print(json.dumps(dict(task=task, **row)), file=out, flush=True)
                rows.append(row)
                print(port, task, row['prompt'], 'tokens', round(row['ttft_ms']), 'ms to first text')
            if len(counts) != 1:
                raise ValueError(f'{task} prompt lengths differ')
    for port in args.ports:
        group = [r for r in rows if r['port'] == port]
        rate = 1000 * sum(r['prompt'] for r in group) / sum(r['ttft_ms'] for r in group)
        print(port, round(rate, 1), 'pooled prompt tokens/s through first text')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ports', type=int, nargs='+', default=[18765, 18763])
    parser.add_argument('--gsm-count', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tokens', type=int, default=512)
    parser.add_argument('--longbench', nargs='+', metavar='TASK',
                        help='measure uncached LongBench tasks instead of code and math')
    parser.add_argument('--per-suite', type=int,
                        help='take the first N tasks of each suite after the seeded shuffle')
    args = parser.parse_args()
    if not 1 <= args.gsm_count <= 1319 or args.tokens < 2 or len(set(args.ports)) != len(args.ports):
        parser.error('invalid sample count, generation cap or port list')
    if args.longbench:
        if args.per_suite is not None or len(set(args.longbench)) != len(args.longbench):
            parser.error('use distinct LongBench tasks without --per-suite')
        return documents(args)
    tasks = workload(args.inputs, args.gsm_count, args.seed)
    if args.per_suite is not None:
        if not 1 <= args.per_suite <= min(args.gsm_count, len(tasks) - args.gsm_count):
            parser.error('per-suite count must fit both workloads')
        selected = []
        counts = dict.fromkeys(INPUTS, 0)
        for task in tasks:
            suite = task[0]
            if counts[suite] < args.per_suite:
                selected.append(task)
                counts[suite] += 1
        tasks = selected
    gold = [answer(case['answer']) for case in load_inputs(args.inputs, 'gsm8k')]
    if any(n is None for n in gold):
        raise ValueError('missing GSM8K numeric reference')
    rows = []
    with args.output.open('x') as out:
        for port in args.ports:
            request(port, 'Describe a summer day.', 32)
        order = dict.fromkeys(INPUTS, 0)
        for i, (suite, task_id, prompt) in enumerate(tasks):
            for j in range(len(args.ports)):
                port = args.ports[(order[suite] + j) % len(args.ports)]
                row = dict(suite=suite, task_id=task_id, **request(port, prompt, args.tokens))
                if suite == 'gsm8k':
                    row['correct'] = answer(row['reply']) == gold[int(task_id)]
                print(json.dumps(row), file=out, flush=True)
                rows.append(row)
            order[suite] += 1
            if (i + 1) % 25 == 0:
                summarize(rows, args.ports)
    summarize(rows, args.ports)


if __name__ == '__main__':
    main()
