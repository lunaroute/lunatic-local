"""Record one local Glimmer chat server at a time, then compare paired runs."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import time
from urllib.request import Request, urlopen


TASKS = {
    'code': 'Write a complete Python LRU cache with type hints and five unit tests.',
    'prose': 'Explain why a rainbow forms to a ten-year-old in six detailed paragraphs.',
    'copy': 'Repeat the following lines exactly, preserving whitespace:\n' + ''.join(
        f'item {i:03d}: status=ready, queue={i % 7}\n' for i in range(256)),
}


def chat(url, model, prompt, tokens):
    body = dict(model=model, messages=[dict(role='user', content=prompt)],
                reasoning_effort='low', temperature=0, max_tokens=tokens, stream=False)
    request = Request(url + '/v1/chat/completions', json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
    start = time.perf_counter()
    with urlopen(request, timeout=600) as response:
        result = json.load(response)
    seconds = time.perf_counter() - start
    choice = result['choices'][0]
    usage = result['usage']
    message = choice['message']
    text = message.get('content') or ''
    if not text.strip() or usage['completion_tokens'] < 1:
        raise ValueError('empty visible response: increase --tokens or inspect chat formatting')
    return dict(seconds=seconds, prompt=usage['prompt_tokens'], tokens=usage['completion_tokens'],
                finish=choice['finish_reason'], answer=text)


def record(args):
    url = f'http://127.0.0.1:{args.port}'
    with urlopen(url + '/v1/models', timeout=10) as response:
        model = json.load(response)['data'][0]['id']
    run = dict(model=model, machine=platform.node(), system=platform.platform(),
               tokens=args.tokens, trials=args.trials, samples={})
    chat(url, model, 'Give a short greeting.', args.tokens)
    for trial in range(args.trials):
        for task, prompt in TASKS.items():
            # Vary the first user tokens between trials to avoid replaying a cached document.
            prompt = f'Example {trial + 1}: {prompt}'
            key = hashlib.sha256(prompt.encode()).hexdigest()
            row = chat(url, model, prompt, args.tokens)
            run['samples'][key] = dict(task=task, **row)
            print(task, trial + 1, row['tokens'], 'tokens in', round(row['seconds'], 3), 's')
    args.output.write_text(json.dumps(run, indent=2))


def compare(reference, candidate):
    for field in ['machine', 'system', 'tokens', 'trials']:
        if reference[field] != candidate[field]:
            raise ValueError(f'unmatched {field}')
    ref, test = reference['samples'], candidate['samples']
    if ref.keys() != test.keys() or not ref:
        raise ValueError('unmatched prompts')
    report = {}
    for task in TASKS:
        pairs = [(a, test[k]) for k, a in ref.items() if a['task'] == task]
        # Wall time includes prompt evaluation and HTTP, unlike server decode counters.
        def rate(row):
            return row['tokens'] / row['seconds']
        matched = [(a, b) for a, b in pairs if all(a[k] == b[k] for k in
                   ('prompt', 'tokens', 'finish', 'answer'))]
        report[task] = dict(reference_end_to_end_tok_s=median(rate(a) for a, _ in pairs),
                            candidate_end_to_end_tok_s=median(rate(b) for _, b in pairs),
                            comparable=len(matched), total=len(pairs),
                            paired_speedup=median(a['seconds'] / b['seconds'] for a, b in matched)
                            if len(matched) == len(pairs) else None)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    rec = modes.add_parser('record')
    rec.add_argument('output', type=Path)
    rec.add_argument('--port', type=int, required=True)
    rec.add_argument('--tokens', type=int, default=512)
    rec.add_argument('--trials', type=int, default=5)
    cmp = modes.add_parser('compare')
    cmp.add_argument('reference', type=Path)
    cmp.add_argument('candidate', type=Path)
    args = parser.parse_args()
    if args.mode == 'record':
        if args.trials < 1 or args.tokens < 1:
            parser.error('trials and tokens must be positive')
        record(args)
    else:
        print(json.dumps(compare(json.loads(args.reference.read_text()),
                                 json.loads(args.candidate.read_text())), indent=2))
