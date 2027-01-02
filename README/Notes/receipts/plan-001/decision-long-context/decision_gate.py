#!/usr/bin/env python3
"""Promotion gate for the decision attention kernel: a frozen held-out decision set.

Stage A (`search`): run candidate states (ambiguous facts, fact at start or at the end, a
distractor, filler) through the stock server at one length, keep the near-threshold and the
clear cases, and freeze them with their stock answers into a JSON file (hash printed).

Stage B (`compare`): for every frozen case at every length, run the stock server and then the
kernel server, and report choice flips and the largest probability delta per question.

Usage:
  decision_gate.py search  BINARY MODEL TOKENS OUT.json
  decision_gate.py compare BINARY MODEL SET.json LENGTHS OUT.json
"""
import hashlib, json, os, random, socket, subprocess, sys, time, urllib.request, urllib.error

WORDS = ('invoice receipt ledger balance credit debit statement account order shipment route depot parcel '
         'calendar meeting notes agenda review status update report ticket queue agent channel region '
         'weather harvest soil seed orchard river meadow forest harbor lantern canvas thread pattern').split()

QUESTIONS = {
    'is_duplicate': {"type": "noul", "instructions": "Is the customer reporting a duplicate charge?"},
    'owner': {"type": "choice", "instructions": "Which team should handle this ticket?",
              "criteria": {"billing": "Refunds, invoices, duplicate charges, subscription billing",
                            "engineering": "API outages, SDK bugs, service errors",
                            "sales": "New quotes, contracts and renewals"}},
    'urgency': {"type": "score", "instructions": "Ticket urgency given tier and production impact",
                "criteria": ["Low", "Medium", "High"]},
}
# Ambiguous or clear facts, written to land the stock probabilities on both sides of the thresholds.
FACTS = [
    "My card was charged twice for the same invoice and our prod key was suspended.",
    "I see two charges for the same month on my statement, but one of them may be the annual plan renewal.",
    "There may be a second charge on my account; I am not sure whether it is a duplicate, please check.",
    "I think I paid twice for the same subscription period, but it could also be last month's unpaid balance.",
    "I was billed for last month even though I had already cancelled, and I was charged a late fee.",
    "We were charged an overage for API calls that our monitoring says we never made.",
    "The invoice total looks higher than the quote we signed, by about the amount of one month.",
    "It looks like I was charged once for the upgrade and once again for the same upgrade a week later.",
    "I have only been charged once this month, and the amount matches the invoice.",
    "Our subscription renewal went through on time and the receipt is correct.",
    "After the duplicate charge the production API started returning 500 errors for every request.",
    "Billing double charged us, and separately our sandbox environment is returning errors that may or may not be production.",
    "We were double charged, and our sales representative said they would arrange a credit on the next renewal.",
    "The duplicate charge happened on our free tier account and nothing in production is affected.",
    "Production has been down for 40 minutes since we were billed twice for the same order.",
    "A duplicate charge of 4 dollars appeared on a free account that we no longer use.",
    "I am not sure if this matters, but the second charge might have been for a different invoice.",
    "The duplicate billing blocked our checkout in production, but a quick restart fixed everything.",
]
DISTRACTOR = ("Unrelated note: the office in the north region asked about the harvest schedule and the "
              "river crossing; the lantern in the depot was replaced and the canvas pattern for the "
              "quarterly review meeting agenda is pending. The weather report mentions frost.")


def filler(rng, words):
    out = []
    while len(out) < words:
        n = rng.randint(6, 14)
        out.extend(rng.choice(WORDS) for _ in range(n))
        out[-1] += '.'
    return ' '.join(out[:words])


def make_state(idx, tokens):
    rng = random.Random(1000 + idx)
    fact = FACTS[idx % len(FACTS)]
    at_end = (idx // len(FACTS)) % 2 == 1
    with_distractor = (idx // (2 * len(FACTS))) % 2 == 1
    words = int(tokens * 0.75)
    body = filler(rng, words)
    distractor = ((' ' + DISTRACTOR) if with_distractor else '')
    message = (body + distractor + ' ' + fact) if at_end else (fact + ' ' + distractor + ' ' + body)
    return {'ticket_id': f'GATE-{idx:03d}', 'tier': 'enterprise' if idx % 3 else 'free',
            'message': message, 'fact_at_end': at_end, 'distractor': with_distractor}


def server_ctx(tokens):
    """The server's --ctx: 32,768 covers every length up to 32K tokens (a 10K context wired 12 GB on
    a 32 GB Mac and stalled there, where 32,768 ran the same request in 1.5 GB); longer lengths
    get their own size up to the model's maximum."""
    return 32768 if tokens <= 32768 else min(max(tokens + 2048, 32768), 131072)


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]


def ask(port, state, questions):
    body = json.dumps({'model': 'default', 'state': state, 'questions': questions}).encode()
    t0 = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/systemone', data=body,
                                                     headers={'Content-Type': 'application/json'}), timeout=7200)
    d = json.loads(r.read())
    return d.get('answers', d), time.perf_counter() - t0


def with_server(binary, model, ctx, fn):
    port = free_port()
    env = dict(os.environ)
    p = subprocess.Popen([binary, 'serve', model, '--host', '127.0.0.1', '--port', str(port), '--ctx', str(ctx)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        for _ in range(2400):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=2); break
            except Exception: time.sleep(0.5)
        return fn(port)
    finally:
        p.terminate()
        try: p.wait(120)
        except Exception: p.kill()


def flat(ans):
    """A comparable view of the answers: the choice for each question and its probabilities."""
    out = {}
    for k, a in ans.items():
        t = a.get('type')
        if t == 'noul':
            out[k] = {'pick': a['noul'] >= 0.5, 'p': {'yes': float(a['noul']), 'no': 1.0 - float(a['noul'])}}
        elif t == 'choice':
            out[k] = {'pick': a['choice'], 'p': {o: float(v) for o, v in a['probabilities'].items()}}
        elif t == 'score':
            out[k] = {'pick': str(int(round(float(a['score'])))), 'p': {l: float(v) for l, v in a['probabilities'].items()},
                      'score': float(a['score'])}
    return out


def margin(q):
    p = sorted(q['p'].values(), reverse=True)
    return p[0] - p[1] if len(p) > 1 else 1.0


def search(binary, model, tokens, out_path):
    def run(port):
        cases = []
        for idx in range(2 * 2 * len(FACTS)):
            st = make_state(idx, tokens)
            st.pop('fact_at_end'); st.pop('distractor')
            ans, dt = ask(port, st, QUESTIONS)
            f = flat(ans)
            m = {k: margin(v) for k, v in f.items()}
            print(f"case {idx:03d}: margins " + ' '.join(f"{k}={m[k]:.3f}" for k in m) + f" ({dt:.1f} s)", flush=True)
            cases.append({'idx': idx, 'fact': FACTS[idx % len(FACTS)],
                          'at_end': idx % (2 * len(FACTS)) >= len(FACTS),
                          'distractor': idx >= 2 * len(FACTS),
                          'stock': f, 'margins': m, 'seconds': dt})
        return cases
    cases = with_server(binary, model, server_ctx(tokens), run)
    chosen = []
    for k in QUESTIONS:
        near = sorted([c for c in cases if c['margins'][k] <= 0.12], key=lambda c: c['margins'][k])[:4]
        clear = sorted([c for c in cases if c['margins'][k] >= 0.5], key=lambda c: -c['margins'][k])[:2]
        for c in near + clear:
            if c['idx'] not in [x['idx'] for x in chosen]:
                chosen.append(c)
    frozen = {'tokens_search': tokens, 'questions': QUESTIONS, 'cases': sorted(chosen, key=lambda c: c['idx'])}
    data = json.dumps(frozen, indent=1, sort_keys=True)
    open(out_path, 'w').write(data)
    print(f"frozen {len(chosen)} cases: " + ', '.join(str(c['idx']) for c in frozen['cases']))
    print('sha256', hashlib.sha256(data.encode()).hexdigest())


def compare(binary, model, set_path, lengths, out_path):
    frozen = json.load(open(set_path))
    ids = [c['idx'] for c in frozen['cases']]
    if len(sys.argv) > 7 and sys.argv[7]:   # a comma-separated subset of case numbers
        want = {int(x) for x in sys.argv[7].split(',')}
        ids = [i for i in ids if i in want]
    results = {}
    for arm, envset in (('stock', {}), ('kernel', {'LUNATIC_DEC_ATTN': '1'})):
        for tokens in lengths:
            def run(port):
                out = {}
                for idx in ids:
                    st = make_state(idx, tokens)
                    st.pop('fact_at_end'); st.pop('distractor')
                    ans, dt = ask(port, st, frozen['questions'])
                    out[idx] = {'answers': flat(ans), 'seconds': dt}
                    print(f"{arm} {tokens} case {idx:03d}: {dt:.1f} s", flush=True)
                return out
            os.environ.update(envset) if envset else os.environ.pop('LUNATIC_DEC_ATTN', None)
            results[(arm, tokens)] = with_server(binary, model, server_ctx(tokens), run)
    flips, worst = [], 0.0
    table = []
    for tokens in lengths:
        for idx in ids:
            s = results[('stock', tokens)][idx]['answers']; k = results[('kernel', tokens)][idx]['answers']
            for q in QUESTIONS:
                if s[q]['pick'] != k[q]['pick']:
                    flips.append((tokens, idx, q, s[q]['pick'], k[q]['pick']))
                d = max(abs(s[q]['p'][o] - k[q]['p'][o]) for o in s[q]['p'])
                worst = max(worst, d)
                table.append({'tokens': tokens, 'case': idx, 'question': q, 'stock_margin': margin(s[q]),
                              'stock_pick': s[q]['pick'], 'kernel_pick': k[q]['pick'], 'max_delta_p': d,
                              'stock_seconds': results[('stock', tokens)][idx]['seconds'],
                              'kernel_seconds': results[('kernel', tokens)][idx]['seconds']})
    json.dump({'flips': flips, 'max_delta_p': worst, 'table': table}, open(out_path, 'w'), indent=1)
    print(f"flips: {len(flips)} of {len(table)}; max |delta p| {worst:.6f}")
    for f in flips: print('  FLIP', f)
    for t in table: print(f"  {t['tokens']:>6} case {t['case']:03d} {t['question']:<13} margin {t['stock_margin']:.3f} pick {t['stock_pick']} / {t['kernel_pick']}  max dp {t['max_delta_p']:.5f}")


if __name__ == '__main__':
    if sys.argv[1] == 'search':
        search(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        compare(sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5].split(',')], sys.argv[6])
