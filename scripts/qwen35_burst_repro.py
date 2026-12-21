#!/usr/bin/env python3
"""Manual cross-request corruption check from PR #45 (stdlib only).

Run `lunatic-local info MODEL --ctx 32768 --slots 1` first to check memory.
Use Qwen3.6-35B-A3B UD-IQ4_XS with its Q6_K output head on a supported GPU.
This checks the reported symptom, not whether a particular model took the burst path.
"""

import argparse
import json
import os
import socket
import subprocess
import time
import urllib.request

KEYS = [
    'produce:fruit:citrus-orange', 'produce:fruit:citrus-lemon', 'produce:fruit:stone-peach',
    'produce:vegetable:root-carrot', 'produce:vegetable:leaf-spinach', 'pantry:grain:rice-white',
    'pantry:grain:oat-rolled', 'dairy:cheese:hard-cheddar', 'dairy:milk:whole', '__none__',
]
SYSTEM = ('You assign one grocery item to one category.\n\nCategories:\n' +
          '\n'.join(f'{k} — {k.split(":")[-1].replace("-", " ")}' for k in KEYS) +
          '\n\nAnswer with only a JSON object: {"category": "<one key from the list>", "confidence": <a number between 0 and 1>}')
REQUESTS = [
    ('item: navel oranges, 3 lb bag', 'produce:fruit:citrus-orange'),
    ('item: baby spinach, 5 oz', 'produce:vegetable:leaf-spinach'),
    ('item: navel oranges, 3 lb bag', 'produce:fruit:citrus-orange'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', help='path to lunatic-local')
    parser.add_argument('model', help='path to the model GGUF')
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, body=None, timeout=300):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/{path}', data,
                                     {'Content-Type': 'application/json'})
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)

    cmd = [args.binary, 'serve', args.model, '--host', '127.0.0.1', '--port', str(port),
           '--ctx', '32768', '--slots', '1', '--reasoning-effort', 'none']
    env = dict(os.environ, LUNATIC_SUFFIX='1', LUNATIC_NO_Q6KP='0')
    with subprocess.Popen(cmd, env=env) as proc:
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise SystemExit(f'Server exited during startup: {proc.returncode}')
                try:
                    model = request('models', timeout=2)['data'][0]['id']
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                raise SystemExit('Server readiness timed out')

            # Keep the same server alive: a bad burst can damage later requests.
            passed = True
            for user, expected in REQUESTS:
                result = request('chat/completions', {
                    'model': model, 'temperature': 0, 'max_tokens': 96, 'reasoning_effort': 'none',
                    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}],
                })
                text = result['choices'][0]['message']['content']
                try:
                    good = json.loads(text)['category'] == expected
                except (ValueError, KeyError, TypeError):
                    good = False
                passed &= good
                print('OK' if good else 'BAD', repr(text)[:120])
            return 0 if passed else 1
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    raise SystemExit(main())
