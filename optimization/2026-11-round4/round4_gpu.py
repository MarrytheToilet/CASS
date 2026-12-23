"""Round-4 optimisation search on Llama-3.1-8B.

Groups (resumable ledgers in this directory):
  grid    : operator-strength / layer-set / gain grid on the 12 development LOTO targets only.
            config = {mode}_L{layers}_g{gamma}; mode in
              zonly  : correction 0 (matched control, same direction and dictionary scaling)
              c1     : correction a (frozen CASS: weight a*g)
              c2, c4 : correction min(1, c*a)
              full   : correction 1, cosine gate g kept
              nogate : correction 1, gate 1 (full in-span projection)
  confirm : configs given with --configs on every suite (LOTO32, Novel15, Compound10).
  route   : leave-one-demo-out self-check (steer vs ICL-3 on each held-out demo) and ICL-4.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

R4 = Path(__file__).resolve().parent
sys.path.insert(0, str(R4.parent / '2026-11-v2'))
from v2lib import (NEW, ALL_TASKS, DEV_TASKS, SUITES, SEEDS, get_task, make_dict, generate,  # noqa: E402
                   GramSolver, selected_zlist, uncertainty, load_null, zs_prompt, icl_prompt, accuracy,
                   GateFactory, demos)
from cass.models import HookedLM  # noqa: E402

LAY3 = [12, 14, 16]


class Ledger:
    def __init__(self, stem):
        self.path = R4 / f'{stem}.jsonl'
        self.done = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.done.add((r['task'], r['seed'], r['config']))
        self.file = self.path.open('a')

    def has(self, task, seed, config):
        return (task, seed, config) in self.done

    def add(self, task, seed, config, queries, preds, **extra):
        row = dict(task=task, seed=seed, config=config, n=len(queries),
                   acc=accuracy(preds, [y for _, y in queries], case_sensitive='+' in task),
                   queries=queries, predictions=preds, **extra)
        self.file.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.file.flush()
        self.done.add((task, seed, config))
        return row['acc']


def parse(config):
    mode, spec, g = config.split('_')
    return mode, [int(x) for x in spec[1:].split('-')], float(g[1:])


def build_ops(D, S, zl, clean, mode, gamma):
    code = S.solve(zl)
    a = uncertainty(zl)
    fac = GateFactory(D, code, zl, clean, gate=1. if mode == 'nogate' else None)
    corr = {'zonly': 0., 'c1': a, 'c2': min(1., 2 * a), 'c4': min(1., 4 * a),
            'full': 1., 'nogate': 1.}[mode]
    ops, lys = fac.ops('context_residual', gamma, corr)
    info = dict(support=code.support, residual=float(code.residual), uncertainty=a, gate=fac.gate, corr=corr)
    return ops, lys, info


GRID = [f'{m}_L{s}_g{g}' for s, gs in [('16', [1.5, 2.0, 3.0]), ('12-16', [1.0, 1.5, 2.0]),
                                       ('14-16', [1.0, 1.5, 2.0]), ('12-14-16', [0.75, 1.0, 1.5])]
        for g in gs for m in ['zonly', 'c1', 'c2', 'c4', 'full', 'nogate']]


def dict_cache(cache, G, ls, excl):
    key = tuple(ls)
    if key not in cache:
        D = make_dict(G, ls, exclude=excl)
        cache[key] = (D, GramSolver(D))
    return cache[key]


def run_eval(hlm, G, clean, configs, stem, dev_only):
    ledger = Ledger(stem)
    t0 = time.time()
    full = {}
    for suite, names in SUITES:
        for name in names:
            if dev_only and (suite != 'loto' or name not in DEV_TASKS):
                continue
            if all(ledger.has(name, s, c) for s in SEEDS for c in configs):
                continue
            task = get_task(name)
            excl = name if suite == 'loto' else None
            cache = full if excl is None else {}
            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, y in queries]
            for seed in SEEDS:
                sig = torch.load(NEW / 'sig' / f'k4_{name}_{seed}.pt', weights_only=True)
                for cfg in configs:
                    if ledger.has(name, seed, cfg):
                        continue
                    mode, ls, gamma = parse(cfg)
                    D, S = dict_cache(cache, G, ls, excl)
                    zl = selected_zlist(D, {l: sig['null'][l] for l in ls})
                    ops, lys, info = build_ops(D, S, zl, clean, mode, gamma)
                    preds = generate(hlm, p0, ops, lys, 'prefill')
                    acc = ledger.add(name, seed, cfg, queries, preds, suite=suite,
                                     development_task=name in DEV_TASKS, **info)
                    print(stem, suite, name, seed, cfg, round(acc, 4), round(time.time() - t0), flush=True)
    (R4 / f'{stem}_done.json').write_text('{"complete":true}\n')


def run_route(hlm, G, clean, configs):
    ledger = Ledger('llama_route')
    t0 = time.time()
    full = {}
    for suite, names in SUITES:
        for name in names:
            task = get_task(name)
            excl = name if suite == 'loto' else None
            cache = full if excl is None else {}
            queries = task.eval_queries
            for seed in SEEDS:
                ex = demos(task, seed, 4)
                if not ledger.has(name, seed, 'icl4'):
                    preds = generate(hlm, [icl_prompt(ex, x) for x, y in queries], None, None, 'prefill')
                    acc = ledger.add(name, seed, 'icl4', queries, preds, suite=suite)
                    print('route', name, seed, 'icl4', round(acc, 4), round(time.time() - t0), flush=True)
                if not ledger.has(name, seed, 'loo_icl3'):
                    pr = [icl_prompt([e for i, e in enumerate(ex) if i != j], x) for j, (x, y) in enumerate(ex)]
                    ledger.add(name, seed, 'loo_icl3', ex, generate(hlm, pr, None, None, 'prefill'), suite=suite)
                sig = torch.load(NEW / 'sig' / f'k4_{name}_{seed}.pt', weights_only=True)
                for cfg in configs:
                    lab = f'loo_{cfg}'
                    if ledger.has(name, seed, lab):
                        continue
                    mode, ls, gamma = parse(cfg)
                    D, S = dict_cache(cache, G, ls, excl)
                    preds = []
                    for j, (x, y) in enumerate(ex):
                        keep = [i for i in range(4) if i != j]
                        zl = selected_zlist(D, {l: sig['null'][l][keep] for l in ls})
                        ops, lys, _ = build_ops(D, S, zl, clean, mode, gamma)
                        preds += generate(hlm, [zs_prompt(x)], ops, lys, 'prefill')
                    ledger.add(name, seed, lab, ex, preds, suite=suite)
                print('route', name, seed, 'loo', round(time.time() - t0), flush=True)
    (R4 / 'llama_route_done.json').write_text('{"complete":true}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group', choices=['grid', 'confirm', 'route'])
    ap.add_argument('--configs', help='Comma-separated configurations. Defaults to the paper settings.')
    args = ap.parse_args()
    defaults = ['full_L12-16_g1.5']
    if args.group == 'confirm':
        defaults.append('zonly_L12-16_g1.5')
    cfgs = defaults if args.configs is None else [c.strip() for c in args.configs.split(',') if c.strip()]
    if not cfgs:
        ap.error('--configs must include at least one configuration')
    torch.set_num_threads(4)
    G, clean = load_null(NEW / 'llama_null3', ALL_TASKS, LAY3)
    hlm = HookedLM('llama31-8b')
    if args.group == 'grid':
        run_eval(hlm, G, clean, GRID, 'llama_grid', dev_only=True)
    elif args.group == 'confirm':
        run_eval(hlm, G, clean, cfgs, 'llama_confirm', dev_only=False)
    else:
        run_route(hlm, G, clean, cfgs)


if __name__ == '__main__':
    main()
