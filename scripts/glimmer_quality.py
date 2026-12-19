"""Small deterministic direct-answer smoke set. Not a general intelligence benchmark.

Start one server at a time; save its replies to distinct JSON files. Compare raw
text separately from normalized exact-match scores (format compliance matters).
"""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


CASES = {
    'math': [
        ('17 times 23', '391'), ('1176 divided by 28', '42'),
        ('What is 18% of 250?', '45'), ('What is 51 squared minus 49 squared?', '200'),
        ('A $120 coat is reduced by 25%, then a 10% tax is added. Final price in dollars, digits only?', '99'),
        ('What is the smallest positive integer divisible by both 12 and 18?', '36'),
    ],
    'logic': [
        ('Ana is taller than Ben. Cal is shorter than Ben. Who is shortest?', 'Cal'),
        ('Today is Tuesday. What day of the week will it be 100 days from now?', 'Thursday'),
        ('All flims are red. Some red things are heavy. Must some flims be heavy? Yes or no.', 'no'),
        ('Five machines make five widgets in five minutes. How many minutes do 100 identical machines need for 100 widgets?', '5'),
        ('A race: you pass the person in second place. Your position now, as a number?', '2'),
        ('A bag has 3 blue and 4 red balls. Minimum draws without replacement to guarantee two red?', '5'),
    ],
    'code': [
        ('Python: what is len(set([3, 1, 3, 2, 2]))?', '3'),
        ('Python: what does print("abcdef"[::-2]) output?', 'fdb'),
        ('Python: what does print(sum(i*i for i in range(5))) output?', '30'),
        ('Python: what does print(-7 // 3) output?', '-3'),
        ('Python: what is 3 ^ 5?', '6'),
        ('Python: x=[1,2]; y=x; y.append(3). What is len(x)?', '3'),
    ],
    'extraction': [
        ('Return only the ticket ID: Maya closed ticket ZQ-4801 at 09:32.', 'ZQ-4801'),
        ('Return the second word in: amber cobalt jade', 'cobalt'),
        ('Count the letter r in strawberry. Answer in digits.', '3'),
        ('What is the value of b.x in {"x":1,"b":{"x":41},"c":{"x":0}}?', '41'),
        ('Sort the strings aa, c, ab lexicographically. Return comma-separated without spaces.', 'aa,ab,c'),
        ('Convert March 7, 2026 to ISO date YYYY-MM-DD.', '2026-03-07'),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    prior = json.loads(args.compare.read_text()) if args.compare else None
    rows = []
    for category, cases in CASES.items():
        for question, expected in cases:
            prompt = 'Only give the final answer, without explanation, units or markup. ' + question
            body = dict(model='default', temperature=0, reasoning_effort='none', max_tokens=16,
                        messages=[dict(role='user', content=prompt)])
            req = Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                          json.dumps(body).encode(), {'Content-Type': 'application/json'})
            with urlopen(req, timeout=120) as res:
                choice = json.load(res)['choices'][0]
            reply = choice['message']['content']
            ok = reply.strip().removesuffix('.').casefold() == expected.casefold()
            rows.append(dict(category=category, prompt=prompt, expected=expected,
                             reply=reply, finish=choice['finish_reason'], correct=ok))
        print(category, sum(r['correct'] for r in rows if r['category'] == category), '/', len(cases), flush=True)
    args.output.write_text(json.dumps(rows, indent=2) + '\n')
    print('total', sum(r['correct'] for r in rows), '/', len(rows))
    if prior is not None:
        if [r['prompt'] for r in rows] != [r['prompt'] for r in prior]:
            raise ValueError('different prompt sets')
        print('identical replies and finish reasons', sum(
            (r['reply'], r['finish']) == (p['reply'], p['finish']) for r, p in zip(rows, prior)), '/', len(rows))


if __name__ == '__main__':
    main()
