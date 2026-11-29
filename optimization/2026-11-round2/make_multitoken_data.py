"""Deterministically build the 6 multi-token-answer probe tasks (Experiment 4).

All items are derived from existing task data (function_vectors abstractive files and
data/synthetic) with fixed seeds; nothing is model-generated. Output: multitoken_data/<task>.json
as [{"input", "output"}], 200 items per task (or all available if fewer).
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FV = ROOT / 'third_party' / 'function_vectors' / 'dataset_files' / 'abstractive'
SYN = ROOT / 'data' / 'synthetic'
OUT = HERE / 'multitoken_data'
N = 200

# Common lowercase content/function words for synthetic phrases (single-token-ish English words).
WORDS = ('the old river runs slowly under a bright blue sky every green field near our small town '
         'has tall trees and quiet roads where children play after school while warm winds carry '
         'soft music from distant hills over calm lakes into busy markets full of fresh bread sweet '
         'fruit cold water red apples golden light early morning late night happy dogs black cats '
         'young birds strong horses gentle rain heavy snow little boats long trains white clouds').split()
SUBJECTS = ['I', 'We', 'They', 'You']
TAILS = ['every day', 'at home', 'with my friends', 'in the morning', 'after dinner', 'on weekends']


def load(path):
    return [(str(it['input']).strip(), str(it['output']).strip()) for it in json.load(open(path))]


def dedupe(pairs):
    seen, out = set(), []
    for x, y in pairs:
        if x and y and x not in seen:
            seen.add(x)
            out.append((x, y))
    return out


def phrase(rng, lo, hi):
    while True:
        ws = rng.sample(sorted(set(WORDS)), rng.randint(lo, hi))
        if len(set(ws)) == len(ws):
            return ws


def build():
    tasks = {}
    rng = random.Random(20261128)

    cap = dict(load(FV / 'country-capital.json'))
    cont = dict(load(SYN / 'country-continent.json'))
    tasks['mt-capital-continent'] = [(c, f'{cap[c]}, {cont[c]}') for c in sorted(set(cap) & set(cont))]

    syn = dict(dedupe(load(FV / 'synonym.json')))
    ant = dict(dedupe(load(FV / 'antonym.json')))
    both = sorted(w for w in set(syn) & set(ant)
                  if len(syn[w].split()) == 1 and len(ant[w].split()) == 1 and syn[w] != ant[w])
    tasks['mt-synonym-antonym'] = [(w, f'{syn[w]}, {ant[w]}') for w in random.Random(1).sample(both, N)]

    items = []
    for _ in range(N):
        ws = phrase(rng, 4, 6)
        items.append((' '.join(ws), ' '.join(w.capitalize() for w in ws)))
    tasks['mt-title-case'] = items

    items = []
    for _ in range(N):
        ws = phrase(rng, 3, 5)
        items.append((' '.join(ws), ' '.join(reversed(ws))))
    tasks['mt-reverse-words'] = items

    ef = [(e, f) for e, f in dedupe(load(FV / 'english-french.json'))
          if e.isalpha() and e.islower() and len(f.split()) == 1 and f.lower() != e]
    ef = random.Random(2).sample(ef, 2 * N)
    tasks['mt-english-french-pair'] = [(f'{a} and {b}', f'{fa} et {fb}')
                                       for (a, fa), (b, fb) in zip(ef[0::2], ef[1::2])]

    pp = [(v, p) for v, p in dedupe(load(FV / 'present-past.json')) if v.isalpha() and v != p]
    items = []
    for v, p in random.Random(3).sample(pp, min(N, len(pp))):
        s, t = rng.choice(SUBJECTS), rng.choice(TAILS)
        items.append((f'{s} {v} {t}', f'{s} {p} {t}'))
    tasks['mt-past-sentence'] = items

    OUT.mkdir(exist_ok=True)
    for name, items in tasks.items():
        items = dedupe(items)[:N]
        json.dump([dict(input=x, output=y) for x, y in items], open(OUT / f'{name}.json', 'w'),
                  ensure_ascii=False, indent=0)
        print(name, len(items), items[:3], file=sys.stderr)


if __name__ == '__main__':
    build()
