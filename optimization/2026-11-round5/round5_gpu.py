"""Round-5: re-run the key controls with the final operator (alpha = g, correction 1, gamma 1.5, L12-16).

Groups (resumable ledgers in this directory; same sources as round-4 Table 2: llama_null3 + sig/k4):
  ablate  : proj_only, shared-rank variants, solvers, support caps, every-step schedule
  repr    : mean-centring (library mean of task means removed, no PCA) and rank-1 skills, each with
            its own z-only control
  sens    : k in {1,2,8} and layer sets {12},{16},{14,16},{12,14,16} (final operator vs z-only)
  compsupp: compound tasks with forced supports (true, neighbour, random) and rank/coherence-matched
            wrong supports (raw and norm-matched, correction-only swap)
  xmodel  : final operator on qwen3-4b / qwen3-8b / llama32-3b-it with the round-2 layer pairs
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

R5 = Path(__file__).resolve().parent
V2 = R5.parent / '2026-11-v2'
R2 = R5.parent / '2026-11-round2'
sys.path.insert(0, str(V2))
from v2lib import (NEW, NIGHT, ALL_TASKS, SUITES, SEEDS, DEV_TASKS, get_task, make_dict, generate,  # noqa: E402
                   GramSolver, selected_zlist, load_null, zs_prompt, accuracy, GateFactory,
                   make_dict_variant, build_multilayer_dictionary, SparseCode)
from cass.models import HookedLM  # noqa: E402
from cass.solver import least_squares, block_omp, simplex_weights  # noqa: E402

GAMMA = 1.5
LAYERS = [12, 16]
LAY3 = [12, 14, 16]
GROUPS = {
    'ablate': ['proj_only', 'r0_0', 'r0_2', 'r0_4', 'r0_8', 'rand1', 'pc2', 'omp', 'simplex', 'lstsq',
               'smax3', 'smax8', 'sched_all'],
    'repr': ['mc_full', 'mc_zonly', 'r1_full', 'r1_zonly'],
    'sens': [f'{m}_k{k}' for k in [1, 2, 8] for m in ['full', 'zonly']]
            + [f'{m}_L{s}' for s in ['12', '16', '14-16', '12-14-16'] for m in ['full', 'zonly']],
}


class Ledger:
    def __init__(self, stem):
        self.path = R5 / f'{stem}.jsonl'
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


def with_solver(D):
    return D, GramSolver(D)


def centred_dict(G, ls, excl):
    """Mean-centring: subtract the library mean of task means per layer; no shared-direction PCA."""
    sub = {l: {n: a for n, a in G[l].items() if n != excl} for l in ls}
    mean = {l: np.mean([a.mean(0) for a in sub[l].values()], axis=0) for l in ls}
    cen = {l: {n: a - mean[l] for n, a in sub[l].items()} for l in ls}
    D = build_multilayer_dictionary(cen, r0=0)
    return D, GramSolver(D), mean


def rank1_dict(G, ls, excl):
    sub = {l: {n: a for n, a in G[l].items() if n != excl} for l in ls}
    return with_solver(build_multilayer_dictionary(sub, r0=1, r_max=1))


def full_ops(D, code, zl, clean, corr=1., gamma=GAMMA, gate=None):
    fac = GateFactory(D, code, zl, clean, gate=gate)
    ops, lys = fac.ops('context_residual', gamma, corr)
    return ops, lys, dict(support=list(code.support), residual=float(code.residual), gate=float(fac.gate),
                          corr=float(corr))


def run_llama(hlm, G, clean, group):
    configs = GROUPS[group]
    ledger = Ledger(f'llama_{group}')
    t0 = time.time()
    shared_cache = {}
    for suite, names in SUITES:
        for name in names:
            if all(ledger.has(name, s, c) for s in SEEDS for c in configs):
                continue
            task = get_task(name)
            excl = name if suite == 'loto' else None
            cache = shared_cache if excl is None else {}

            def get(key, builder):
                if key not in cache:
                    cache[key] = builder()
                return cache[key]

            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, y in queries]
            D, S = get('main', lambda: with_solver(make_dict(G, LAYERS, exclude=excl)))
            for seed in SEEDS:
                sigs = {}

                def sig(k=4):
                    if k not in sigs:
                        sigs[k] = torch.load(NEW / 'sig' / f'k{k}_{name}_{seed}.pt', weights_only=True)
                    return sigs[k]
                for cfg in configs:
                    if ledger.has(name, seed, cfg):
                        continue
                    sched = 'prefill'
                    zl = selected_zlist(D, {l: sig()['null'][l] for l in LAYERS})
                    if cfg == 'proj_only':
                        ops, lys, info = full_ops(D, S.solve(zl), zl, clean, gamma=0.)
                    elif cfg == 'sched_all':
                        ops, lys, info = full_ops(D, S.solve(zl), zl, clean)
                        sched = 'all'
                    elif cfg.startswith('smax'):
                        ops, lys, info = full_ops(D, S.solve(zl, s_max=int(cfg[4:])), zl, clean)
                    elif cfg in ['omp', 'simplex', 'lstsq']:
                        z = np.mean(zl, axis=0)
                        c2 = {'omp': lambda: block_omp(D, z, max_support=5), 'lstsq': lambda: least_squares(D, z),
                              'simplex': lambda: simplex_weights(D, z)}[cfg]()
                        fb = not c2.support
                        if fb:
                            c2 = block_omp(D, z, max_support=1)
                        ops, lys, info = full_ops(D, c2, zl, clean)
                        info['fallback'] = fb
                    elif cfg.startswith('r0_') or cfg in ['rand1', 'pc2']:
                        var = 'r' + cfg[3:] if cfg.startswith('r0_') else cfg
                        Dv, Sv = get(var, lambda: with_solver(make_dict_variant(G, LAYERS, exclude=excl, variant=var)))
                        zv = selected_zlist(Dv, {l: sig()['null'][l] for l in LAYERS})
                        ops, lys, info = full_ops(Dv, Sv.solve(zv), zv, clean)
                    elif cfg.startswith('mc_'):
                        Dm, Sm, mean = get('mc', lambda: centred_dict(G, LAYERS, excl))
                        nz = sig()['null'][LAYERS[0]].shape[0]
                        zm = [Dm.stack({l: sig()['null'][l][i].double().numpy() - mean[l] for l in LAYERS})
                              for i in range(nz)]
                        ops, lys, info = full_ops(Dm, Sm.solve(zm), zm, clean, corr=1. if cfg == 'mc_full' else 0.)
                    elif cfg.startswith('r1_'):
                        D1, S1 = get('r1', lambda: rank1_dict(G, LAYERS, excl))
                        z1 = selected_zlist(D1, {l: sig()['null'][l] for l in LAYERS})
                        ops, lys, info = full_ops(D1, S1.solve(z1), z1, clean, corr=1. if cfg == 'r1_full' else 0.)
                    elif '_k' in cfg:
                        mode, k = cfg.split('_k')
                        zk = selected_zlist(D, {l: sig(int(k))['null'][l] for l in LAYERS})
                        ops, lys, info = full_ops(D, S.solve(zk), zk, clean, corr=1. if mode == 'full' else 0.)
                        info['k'] = int(k)
                    elif '_L' in cfg:
                        mode, spec = cfg.split('_L')
                        ls = [int(x) for x in spec.split('-')]
                        Dl, Sl = get(spec, lambda: with_solver(make_dict(G, ls, exclude=excl)))
                        zv = selected_zlist(Dl, {l: sig()['null'][l] for l in ls})
                        ops, lys, info = full_ops(Dl, Sl.solve(zv), zv, clean, corr=1. if mode == 'full' else 0.)
                        info['layers'] = ls
                    else:
                        raise ValueError(cfg)
                    preds = generate(hlm, p0, ops, lys, sched)
                    acc = ledger.add(name, seed, cfg, queries, preds, suite=suite, schedule=sched,
                                     development_task=name in DEV_TASKS, **info)
                    print(group, suite, name, seed, cfg, round(acc, 4), round(time.time() - t0), flush=True)
    (R5 / f'llama_{group}_done.json').write_text('{"complete":true}\n')


def forced_code(D, names, zl):
    z = np.mean(zl, axis=0)
    coeffs = {n: D.bases[n].T @ z for n in names}
    rec = sum(D.bases[n] @ coeffs[n] for n in names)
    return SparseCode(coeffs, list(names), rec, float(np.linalg.norm(z - rec) / np.linalg.norm(z)), 0.)


def swapped_ops(fac, names, weights, norm_match):
    """Correction-only swap (as support_controls.py) for the final operator: the direction term keeps
    the inferred projector; only the in-span correction uses the substituted support."""
    D = fac.D
    ops = []
    for l, (q0, d, m0) in zip(D.layers, fac.geometry('context_residual')):
        qa = torch.tensor(np.linalg.qr(np.concatenate([D.per_layer[l].bases[n] for n in names], axis=1))[0],
                          device='cuda', dtype=torch.float32)
        ma = torch.tensor(sum(w * fac.clean[n][l] for w, n in zip(weights, names)), device='cuda',
                          dtype=torch.float32)

        def op(h, q0=q0, q=qa, v=d, m0=m0, m=ma, g=fac.gate):
            h = h.float()
            base = h + GAMMA * (v - g * ((v @ q0) @ q0.T))
            corr = ((m - h) @ q) @ q.T
            if norm_match:
                ref = ((m0 - h) @ q0) @ q0.T
                corr = corr * (ref.norm(dim=1, keepdim=True) / (corr.norm(dim=1, keepdim=True) + 1e-12))
            return base + g * corr
        ops.append(op)
    return ops, list(D.layers)


def run_compsupp(hlm, G, clean):
    sys.path.insert(0, str(NIGHT))
    from support_controls import candidates
    from cass.dictionary import subcoherence_matrix
    from cass.compound import COMPOUND_REGISTRY, compound_components
    D = make_dict(G, LAYERS)
    S = GramSolver(D)
    coherence = np.maximum.reduce([subcoherence_matrix(D.per_layer[l]) for l in LAYERS])
    meta = json.loads((R5.parent / '2026-11-round3' / 'compsupp_meta.json').read_text())
    ledger = Ledger('llama_compsupp')
    match = {}
    t0 = time.time()
    for ti, name in enumerate(COMPOUND_REGISTRY):
        task = get_task(name)
        truth = compound_components(name)
        queries = task.eval_queries
        p0 = [zs_prompt(x) for x, y in queries]
        for seed in SEEDS:
            data = torch.load(NEW / 'sig' / f'k4_{name}_{seed}.pt', weights_only=True)
            zl = selected_zlist(D, {l: data['null'][l] for l in LAYERS})
            code = S.solve(zl)
            fac = GateFactory(D, code, zl, clean)
            expected, _ = fac.ops('context_residual', GAMMA, 1.)
            actual, _ = swapped_ops(fac, code.support, fac.w, False)
            probe = torch.randn(25, D.d, device='cuda') * 4
            for x, y in zip(expected, actual):
                torch.testing.assert_close(x(probe), y(probe), atol=1e-3, rtol=1e-4)
            wrong, m = candidates(D, code.support, truth, coherence, np.random.default_rng(372000 + ti * 100 + seed))
            match[f'{name}|{seed}'] = m
            arms = [('inferred', code), ('true_support', forced_code(D, truth, zl)),
                    ('neighbor_support', forced_code(D, meta[name]['neighbor'], zl))]
            arms += [(f'random_support_{i}', forced_code(D, r, zl)) for i, r in enumerate(meta[name]['random'])]
            for label, c in arms:
                if ledger.has(name, seed, label):
                    continue
                ops, lys, info = full_ops(D, c, zl, clean)
                preds = generate(hlm, p0, ops, lys, 'prefill')
                acc = ledger.add(name, seed, label, queries, preds, suite='compound',
                                 inferred_support=list(code.support), truth=list(truth), **info)
                print('compsupp', name, seed, label, round(acc, 4), round(time.time() - t0), flush=True)
            for i, names in enumerate(wrong):
                ok = m['selected'][i]['tolerance_pass']
                for normed in [False, True]:
                    label = f'wrong_{"norm_" if normed else ""}{i}'
                    if ledger.has(name, seed, label):
                        continue
                    ops, lys = swapped_ops(fac, names, fac.w, normed)
                    preds = generate(hlm, p0, ops, lys, 'prefill')
                    acc = ledger.add(name, seed, label, queries, preds, suite='compound',
                                     inferred_support=list(code.support), control_support=[str(n) for n in names],
                                     rank_coherence_matched=bool(ok), gate=float(fac.gate))
                    print('compsupp', name, seed, label, round(acc, 4), round(time.time() - t0), flush=True)
            (R5 / 'compsupp_matching.json').write_text(json.dumps(match, indent=1, default=str) + '\n')
    (R5 / 'llama_compsupp_done.json').write_text('{"complete":true}\n')


def run_xmodel(model, corr=1.):
    cfg = 'full' if corr == 1. else f'full_c{corr:g}'
    folder = V2 if model == 'qwen3-4b' else R2
    layers = json.loads((folder / f'{model}_layer_scan.json').read_text())['selected']
    G, clean = load_null(folder / f'{model}_null', ALL_TASKS, layers)
    hlm = HookedLM(model)
    full = make_dict(G, layers)
    fsolver = GramSolver(full)
    ledger = Ledger(f'{model}_final')
    t0 = time.time()
    for suite, names in SUITES:
        for name in names:
            if all(ledger.has(name, s, cfg) for s in SEEDS):
                continue
            task = get_task(name)
            if suite == 'loto':
                D, S = with_solver(make_dict(G, layers, exclude=name))
            else:
                D, S = full, fsolver
            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, y in queries]
            for seed in SEEDS:
                if ledger.has(name, seed, cfg):
                    continue
                data = torch.load(folder / f'{model}_sig' / f'k4_{name}_{seed}.pt', weights_only=True)
                zl = selected_zlist(D, {l: data['null'][l] for l in layers})
                ops, lys, info = full_ops(D, S.solve(zl), zl, clean, corr=corr)
                preds = generate(hlm, p0, ops, lys, 'prefill')
                acc = ledger.add(name, seed, cfg, queries, preds, suite=suite, layers=layers,
                                 development_task=name in DEV_TASKS, **info)
                print(model, suite, name, seed, cfg, round(acc, 4), round(time.time() - t0), flush=True)
    (R5 / f'{model}_{cfg}_done.json').write_text('{"complete":true}\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group', choices=list(GROUPS) + ['compsupp', 'xmodel'])
    ap.add_argument('--model', default='')
    ap.add_argument('--corr', type=float, default=1.)
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.group == 'xmodel':
        run_xmodel(args.model, args.corr)
        return
    G, clean = load_null(NEW / 'llama_null3', ALL_TASKS, LAY3)
    hlm = HookedLM('llama31-8b')
    if args.group == 'compsupp':
        run_compsupp(hlm, G, clean)
    else:
        run_llama(hlm, G, clean, args.group)


if __name__ == '__main__':
    main()
