"""Round-3 review experiments on Llama-3.1-8B (frozen v2 configuration).

Groups (separate resumable ledgers in this directory):
  single   : single-layer simple baselines (ICV top-PC and task-vector replacement at layer 12 or 16),
             so a development-selected single-layer method can be compared with CASS.
  compsupp : compound tasks with forced supports: true constituents, nearest same-family neighbours of
             each constituent, and three random pairs (projected coefficients, same gate and operator).
  format   : label-shuffled (deranged) ten-shot contrasts for the 32 dictionary tasks, paired with the
             mining prompts, plus wall-clock timing of dictionary mining.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

R3 = Path(__file__).resolve().parent
sys.path.insert(0, str(R3.parent / '2026-11-v2'))
from v2lib import (NIGHT, ALL_TASKS, DEV_TASKS, SUITES, SEEDS, get_task, make_dict, generate,  # noqa: E402
                   GramSolver, OperatorFactory, additive_ops, replace_ops, target_norm, selected_zlist,
                   uncertainty, load_null, zs_prompt, accuracy)
from cass.models import HookedLM  # noqa: E402
from cass.solver import SparseCode  # noqa: E402
from cass.tasks import TASK_REGISTRY, build_pair_prompts  # noqa: E402
from cass.compound import COMPOUND_REGISTRY, compound_components  # noqa: E402
from efficient_ops import selected_hiddens  # noqa: E402

GAMMA = 1.5
LAYERS = [12, 16]


class Ledger:
    def __init__(self, stem):
        self.path = R3 / f'{stem}.jsonl'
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


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def run_single(hlm, G, clean):
    methods = [f'{m}_L{l}' for l in LAYERS for m in ['icv', 'replace']]
    ledger = Ledger('llama_single')
    t0 = time.time()
    full = {}
    for suite, names in SUITES:
        for name in names:
            if all(ledger.has(name, s, m) for s in SEEDS for m in methods):
                continue
            task = get_task(name)
            excl = name if suite == 'loto' else None
            cache = full if excl is None else {}
            for l in LAYERS:
                if l not in cache:
                    Dl = make_dict(G, [l], exclude=excl)
                    cache[l] = (Dl, GramSolver(Dl))
            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, y in queries]
            for seed in SEEDS:
                data = torch.load(NIGHT / f'cache_signature_confirm_{name}_{seed}.pt', weights_only=True)
                for l in LAYERS:
                    Dl, Sl = cache[l]
                    zl = selected_zlist(Dl, {l: data['null'][l]})
                    code = Sl.solve(zl)
                    for m in ['icv', 'replace']:
                        method = f'{m}_L{l}'
                        if ledger.has(name, seed, method):
                            continue
                        if m == 'icv':
                            Z = np.asarray(zl)
                            pc = np.linalg.svd(Z, full_matrices=False)[2][0]
                            if pc @ Z.mean(0) < 0:
                                pc = -pc
                            ops, lys = additive_ops(Dl, pc * target_norm(Dl, code), GAMMA)
                        else:
                            ops, lys = replace_ops([data['replace'][l].mean(0)]), [l]
                        preds = generate(hlm, p0, ops, lys, 'prefill')
                        acc = ledger.add(name, seed, method, queries, preds, suite=suite, layers=[l],
                                         development_task=name in DEV_TASKS, schedule='prefill')
                        print('single', suite, name, seed, method, round(acc, 4), round(time.time() - t0), flush=True)
    (R3 / 'llama_single_done.json').write_text('{"complete":true}\n')


def forced_factory(D, names, zl, clean):
    z = np.mean(zl, axis=0)
    coeffs = {n: D.bases[n].T @ z for n in names}
    rec = sum(D.bases[n] @ coeffs[n] for n in names)
    code = SparseCode(coeffs, list(names), rec, float(np.linalg.norm(z - rec) / np.linalg.norm(z)), 0.)
    return OperatorFactory(D, code, zl, clean), code


def run_compsupp(hlm, G, clean):
    D = make_dict(G, LAYERS)
    S = GramSolver(D)
    fam = {n: TASK_REGISTRY[n][1] for n in D.task_names}
    A = {n: unit(D.anchors[n]) for n in D.task_names}
    ledger = Ledger('llama_compsupp')
    meta = {}
    t0 = time.time()
    for ti, name in enumerate(COMPOUND_REGISTRY):
        task = get_task(name)
        truth = compound_components(name)
        others = [n for n in D.task_names if n not in truth]
        neigh = []
        for c in truth:
            cand = [n for n in others if fam[n] == fam[c] and n not in neigh]
            neigh.append(max(cand, key=lambda n: float(A[n] @ A[c])))
        rng = np.random.default_rng(5150 + ti)
        rand = []
        while len(rand) < 3:
            pair = sorted(rng.choice(others, 2, replace=False).tolist())
            if pair not in rand:
                rand.append(pair)
        meta[name] = dict(truth=truth, neighbor=neigh, random=rand)
        queries = task.eval_queries
        p0 = [zs_prompt(x) for x, y in queries]
        for seed in SEEDS:
            data = torch.load(NIGHT / f'cache_signature_confirm_{name}_{seed}.pt', weights_only=True)
            zl = selected_zlist(D, {l: data['null'][l] for l in LAYERS})
            a = uncertainty(zl)
            code = S.solve(zl)
            arms = [('inferred', None), ('true_support', truth), ('neighbor_support', neigh)]
            arms += [(f'random_support_{i}', r) for i, r in enumerate(rand)]
            for label, names in arms:
                if ledger.has(name, seed, label):
                    continue
                if names is None:
                    fac, c = OperatorFactory(D, code, zl, clean), code
                else:
                    fac, c = forced_factory(D, names, zl, clean)
                ops, lys = fac.ops('context_residual', GAMMA, a)
                preds = generate(hlm, p0, ops, lys, 'prefill')
                acc = ledger.add(name, seed, label, queries, preds, suite='compound', support=list(c.support),
                                 inferred_support=code.support, residual=float(c.residual), gate=fac.gate,
                                 uncertainty=a, truth=truth)
                print('compsupp', name, seed, label, round(acc, 4), round(time.time() - t0), flush=True)
    (R3 / 'compsupp_meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    (R3 / 'llama_compsupp_done.json').write_text('{"complete":true}\n')


def run_format(hlm):
    out = R3 / 'llama_shuffled'
    out.mkdir(exist_ok=True)
    timing = {}
    for name in ALL_TASKS:
        path = out / f'{name}.pt'
        if path.exists():
            continue
        task = get_task(name)
        torch.cuda.synchronize()
        t = time.time()
        pp, pc = build_pair_prompts(task.dict_pool, 100, 10, random.Random(7000))
        p0 = [zs_prompt(task.dict_pool[i % len(task.dict_pool)][0]) for i in range(100)]
        hp = selected_hiddens(hlm, pp, LAYERS, batch_size=16)
        hz = selected_hiddens(hlm, p0, LAYERS, batch_size=25)
        torch.cuda.synchronize()
        t_mine = time.time() - t
        hc = selected_hiddens(hlm, pc, LAYERS, batch_size=16)
        ntok = int(sum(len(hlm.tok(p).input_ids) for p in pp + p0))
        torch.save(dict(G_clean={l: (hp[l] - hz[l]).half() for l in LAYERS},
                        G_shuf={l: (hc[l] - hz[l]).half() for l in LAYERS}), path)
        timing[name] = dict(mine_seconds=t_mine, mine_prompt_tokens=ntok)
        print('format', name, round(t_mine, 2), ntok, flush=True)
    G = {l: {} for l in LAYERS}
    for name in ALL_TASKS:
        b = torch.load(out / f'{name}.pt', weights_only=True)
        for l in LAYERS:
            G[l][name] = b['G_clean'][l].float().numpy()
    t = time.time()
    D = make_dict(G, LAYERS)
    GramSolver(D)
    t_build = time.time() - t
    nbytes = sum(D.per_layer[l].bases[n].astype(np.float16).nbytes + D.per_layer[l].anchors[n].astype(np.float16).nbytes
                 for l in LAYERS for n in D.task_names)
    prev = json.loads((R3 / 'cost.json').read_text()) if (R3 / 'cost.json').exists() else {}
    prev.setdefault('per_task', {}).update(timing)
    prev.update(dict(build_seconds=t_build, dictionary_fp16_bytes=int(nbytes),
                     total_rank={l: int(sum(D.per_layer[l].bases[n].shape[1] for n in D.task_names)) for l in LAYERS},
                     gpu=torch.cuda.get_device_name()))
    (R3 / 'cost.json').write_text(json.dumps(prev, indent=1) + '\n')
    (R3 / 'llama_format_done.json').write_text('{"complete":true}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('groups', nargs='+', choices=['single', 'compsupp', 'format'])
    args = ap.parse_args()
    torch.set_num_threads(4)
    G, clean = load_null(NIGHT / 'llama_null_activations', ALL_TASKS, LAYERS)
    hlm = HookedLM('llama31-8b')
    for g in args.groups:
        if g == 'format':
            run_format(hlm)
        elif g == 'single':
            run_single(hlm, G, clean)
        else:
            run_compsupp(hlm, G, clean)


if __name__ == '__main__':
    main()
