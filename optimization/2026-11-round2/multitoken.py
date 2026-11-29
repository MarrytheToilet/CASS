"""Experiment 4: multi-token-answer probe on Llama-3.1-8B (frozen CASS-v2, unseen tasks).

Tasks: multitoken_data/*.json (make_multitoken_data.py), split exactly like cass.tasks.load_task
(seed 0: eval = min(50, n//4), few-shot pool, dictionary pool). Dictionary = the 32 library skills
(frozen, layers 12/16, r0=1); the probe task is never in it. Own-task oracle = probe task's own
null-contrast anchor mined from its dictionary pool (mine_null) added to the dictionary.
Methods: zero, icl1, icl4, zonly, v2, oracle, oracle_additive; seeds 20/21/22; prefill injection;
max_new_tokens 24. Metrics (first line of the generation):
  prefix  : submitted first-words metric (cass.evaluate.exact_match)
  full    : literal line == target (whitespace-normalised) = full-answer exact match
  words   : punctuation-stripped word sequence of the first line == target words
  f1      : word-level token F1 (punctuation-stripped) between first line and target
case-sensitive only for mt-title-case.
"""
import json
import random
import string
import time
from collections import Counter
import numpy as np
import torch
from r2lib import HERE
from v2lib import (NIGHT, ALL_TASKS, SEEDS, Ledger, demos, make_dict, generate, GramSolver, OperatorFactory,
                   oracle_factory, selected_zlist, uncertainty, extract_k, mine_null, load_null, zs_prompt,
                   icl_prompt)
from cass.tasks import TaskData, N_EVAL
from cass.evaluate import exact_match
from cass.models import HookedLM

DATA = HERE / 'multitoken_data'
TASKS = sorted(p.stem for p in DATA.glob('mt-*.json'))
CASE = {'mt-title-case'}
LAYERS = [12, 16]
GAMMA = 1.5
MAXTOK = 24
METHODS = ['zero', 'icl1', 'icl4', 'zonly', 'v2', 'oracle', 'oracle_additive']


def load_mt(name, seed=0):
    pairs = [(it['input'], it['output']) for it in json.load(open(DATA / f'{name}.json'))]
    rng = random.Random(1000 + seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_eval = min(N_EVAL, n // 4)
    n_few = min(30, max(8, (n - n_eval) // 6))
    return TaskData(name=name, family='multitoken', eval_queries=pairs[:n_eval],
                    fewshot_pool=pairs[n_eval:n_eval + n_few], dict_pool=pairs[n_eval + n_few:])


def first_line(s):
    return ' '.join(s.strip().split('\n')[0].split())


def words(s, cs):
    s = first_line(s) if cs else first_line(s).lower()
    return [w for w in (t.strip(string.punctuation) for t in s.split()) if w]


def metrics(pred, target, cs):
    norm = (lambda s: first_line(s)) if cs else (lambda s: first_line(s).lower())
    pw, tw = words(pred, cs), words(target, cs)
    common = sum((Counter(pw) & Counter(tw)).values())
    f1 = 0. if not common else 2 * common / (len(pw) + len(tw))
    return dict(prefix=float(exact_match(pred, target, cs)), full=float(norm(pred) == norm(target)),
                words=float(pw == tw), f1=f1)


def main():
    torch.set_num_threads(4)
    G, clean = load_null(NIGHT / 'llama_null_activations', ALL_TASKS, LAYERS)
    full = make_dict(G, LAYERS)
    S = GramSolver(full)
    hlm = HookedLM('llama31-8b')
    nulls = HERE / 'multitoken_null'
    sig = HERE / 'multitoken_sig'
    nulls.mkdir(exist_ok=True)
    sig.mkdir(exist_ok=True)
    ledger = Ledger('llama_multitoken')
    t0 = time.time()
    for name in TASKS:
        task = load_mt(name)
        cs = name in CASE
        path = nulls / f'{name}.pt'
        if not path.exists():
            torch.save(mine_null(hlm, task, LAYERS), path)
        Gt, ct = load_null(nulls, [name], LAYERS)
        Do = make_dict({l: dict(G[l], **Gt[l]) for l in LAYERS}, LAYERS)
        ofac = oracle_factory(Do, name, dict(clean, **ct))
        queries = task.eval_queries
        p0 = [zs_prompt(x) for x, y in queries]
        for seed in SEEDS:
            ex = demos(task, seed, 4)
            sp = sig / f'k4_{name}_{seed}.pt'
            if not sp.exists():
                torch.save(extract_k(hlm, ex, LAYERS, seed), sp)
            data = torch.load(sp, weights_only=True)
            zl = selected_zlist(full, {l: data['null'][l] for l in LAYERS})
            code = S.solve(zl)
            a = uncertainty(zl)
            fac = OperatorFactory(full, code, zl, clean)
            for method in METHODS:
                if ledger.has(name, seed, method):
                    continue
                prompts, ops, lys = p0, None, None
                if method == 'icl1':
                    prompts = [icl_prompt(ex[:1], x) for x, y in queries]
                elif method == 'icl4':
                    prompts = [icl_prompt(ex, x) for x, y in queries]
                elif method == 'zonly':
                    ops, lys = fac.ops('context_residual', GAMMA, 0.)
                elif method == 'v2':
                    ops, lys = fac.ops('context_residual', GAMMA, a)
                elif method == 'oracle':
                    ops, lys = ofac.ops('context_residual', GAMMA, a)
                elif method == 'oracle_additive':
                    ops, lys = ofac.ops('context_residual', GAMMA, 0.)
                preds = generate(hlm, prompts, ops, lys, 'prefill', max_new_tokens=MAXTOK)
                ms = [metrics(p, y, cs) for p, (x, y) in zip(preds, queries)]
                agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
                ledger.add(name, seed, method, queries, preds, suite='multitoken', demos=ex, layers=LAYERS,
                           case_sensitive=cs, max_new_tokens=MAXTOK, support=code.support,
                           residual=float(code.residual), uncertainty=a, gate=fac.gate, **agg)
                print('mt', name, seed, method, {k: round(v, 3) for k, v in agg.items()},
                      round(time.time() - t0), flush=True)
    (HERE / 'llama_multitoken_done.json').write_text('{"complete":true}\n')


if __name__ == '__main__':
    main()
