"""Llama-3.1-8B CASS-v2 resubmission runs (E1 main-table rows and E2 ablations).

Groups (separate ledgers, each resumable):
  e1      : sanity re-runs of v2 / z-only, ICL-10, naive averaging, retrieval, anchor blend,
            reconstruction-only, ICV top-PC, task-vector replacement (prefill), oracle steering
  e2misc  : projection-only, schedule=all, gate variants, s_max, alternative solvers
  shared  : shared-rank variants r0 in {0,1,2,4,8}, random rank-1, 2nd PC only
  layers  : injection layer sets {12},{16},{12,16},{14,16},{12,14,16}
  kcurve  : k in {1,2,8} CASS v2 / z-only / ICL-k (k=4 re-used from extension_confirm)
All rows: frozen v2 config (context_residual, null contrast, gamma 1.5, uncertainty gate,
prefill) unless the row is itself the ablated factor; seeds 20/21/22; original eval queries.
"""
import argparse
import time
import numpy as np
import torch
from v2lib import (NEW, NIGHT, ALL_TASKS, DEV_TASKS, SUITES, SEEDS, Ledger, get_task, demos, make_dict,
                   generate, GramSolver, OperatorFactory, GateFactory, oracle_factory, additive_ops,
                   replace_ops, target_norm, selected_zlist, uncertainty, make_dict_variant, load_null,
                   zs_prompt, icl_prompt)
from cass.models import HookedLM
from cass.solver import least_squares, block_omp, simplex_weights

GAMMA = 1.5
GROUPS = {
    'e1': ['v2', 'zonly', 'icl10', 'naive_avg', 'retrieval', 'anchor_blend', 'recon_only', 'icv_pc1',
           'replace_prefill', 'oracle', 'oracle_additive'],
    'e2misc': ['proj_only', 'v2_sched_all', 'v2_a1', 'v2_a05', 'v2_nogate', 'v2_smax3', 'v2_smax8',
               'v2_omp', 'v2_lstsq', 'v2_simplex'],
    'shared': ['shared_r0', 'shared_r1', 'shared_r2', 'shared_r4', 'shared_r8', 'shared_rand1', 'shared_pc2'],
    'layers': [f'{m}_L{"-".join(map(str, s))}' for s in [[12], [16], [12, 16], [14, 16], [12, 14, 16]]
               for m in ['v2', 'zonly']],
    'kcurve': [f'{m}_k{k}' for k in [1, 2, 8] for m in ['v2', 'zonly', 'icl']],
}


def v2_ops(factory, a, gamma=GAMMA):
    return factory.ops('context_residual', gamma, a)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group', choices=list(GROUPS))
    ap.add_argument('--suites', default='loto,novel,compound')
    args = ap.parse_args()
    torch.set_num_threads(4)
    methods = GROUPS[args.group]
    layers = [12, 16]
    lay3 = [12, 14, 16]
    if args.group == 'layers':
        G, clean = load_null(NEW / 'llama_null3', ALL_TASKS, lay3)
    else:
        G, clean = load_null(NIGHT / 'llama_null_activations', ALL_TASKS, layers)
    hlm = HookedLM('llama31-8b')
    ledger = Ledger(f'llama_{args.group}')
    t0 = time.time()
    full_cache = {}
    for suite, names in SUITES:
        if suite not in args.suites.split(','):
            continue
        for name in names:
            task = get_task(name)
            if all(ledger.has(name, s, m) for s in SEEDS for m in methods):
                continue
            excl = name if suite == 'loto' else None
            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, y in queries]

            local_cache = full_cache if excl is None else {}

            def dict_for(key, builder):
                if key not in local_cache:
                    Dn = builder()
                    local_cache[key] = (Dn, GramSolver(Dn))
                return local_cache[key]

            D, S = dict_for('main', lambda: make_dict(G, layers, exclude=excl)) if args.group != 'layers' else (None, None)
            oracle = None
            if args.group == 'e1':
                if suite == 'loto':
                    if 'oracle_full' not in full_cache:
                        full_cache['oracle_full'] = (make_dict(G, layers), None)
                    Do = full_cache['oracle_full'][0]
                    clean_o = clean
                else:
                    Gt, ct = load_null(NEW / 'llama_null3', [name], layers)
                    Go = {l: dict(G[l], **Gt[l]) for l in layers}
                    Do = make_dict(Go, layers)
                    clean_o = dict(clean, **ct)
                oracle = oracle_factory(Do, name, clean_o)
            for seed in SEEDS:
                if all(ledger.has(name, seed, m) for m in methods):
                    continue
                ex = demos(task, seed, 4)
                if args.group in ['layers', 'kcurve']:
                    data = None
                else:
                    data = torch.load(NIGHT / f'cache_signature_confirm_{name}_{seed}.pt', weights_only=True)
                    zl = selected_zlist(D, {l: data['null'][l] for l in layers})
                    code = S.solve(zl)
                    a = uncertainty(zl)
                    fac = OperatorFactory(D, code, zl, clean)
                for method in methods:
                    if ledger.has(name, seed, method):
                        continue
                    prompts, ops, lys, sched = p0, None, None, 'prefill'
                    info = {}
                    if args.group in ['e1', 'e2misc', 'shared']:
                        info = dict(support=code.support, residual=code.residual, uncertainty=a, gate=fac.gate,
                                    znorm=float(np.linalg.norm(np.mean(zl, axis=0))))
                    if method == 'v2':
                        ops, lys = v2_ops(fac, a)
                    elif method == 'zonly':
                        ops, lys = v2_ops(fac, 0.)
                    elif method == 'icl10':
                        ex10 = demos(task, seed, 10)
                        prompts = [icl_prompt(ex10, x) for x, y in queries]
                        info['demos10'] = ex10
                    elif method == 'naive_avg':
                        ops, lys = additive_ops(D, np.mean([D.anchors[n] for n in D.task_names], axis=0), GAMMA)
                    elif method == 'retrieval':
                        z = np.mean(zl, axis=0)
                        cos = {n: float(unit(z) @ unit(D.anchors[n])) for n in D.task_names}
                        best = max(cos, key=cos.get)
                        info['retrieved'] = best
                        info['retrieved_cos'] = cos[best]
                        ops, lys = additive_ops(D, D.anchors[best], GAMMA)
                    elif method == 'anchor_blend':
                        ops, lys = additive_ops(D, fac.mu, GAMMA)
                    elif method == 'recon_only':
                        ops, lys = additive_ops(D, unit(code.delta) * target_norm(D, code), GAMMA)
                    elif method == 'icv_pc1':
                        Z = np.asarray(zl)
                        pc = np.linalg.svd(Z, full_matrices=False)[2][0]
                        if pc @ Z.mean(0) < 0:
                            pc = -pc
                        ops, lys = additive_ops(D, pc * target_norm(D, code), GAMMA)
                    elif method == 'replace_prefill':
                        ops, lys = replace_ops([data['replace'][l].mean(0) for l in layers]), layers
                    elif method == 'oracle':
                        ops, lys = v2_ops(oracle, a)
                    elif method == 'oracle_additive':
                        ops, lys = v2_ops(oracle, 0.)
                    elif method == 'proj_only':
                        ops, lys = fac.ops('context_residual', 0., a)
                    elif method == 'v2_sched_all':
                        ops, lys = v2_ops(fac, a)
                        sched = 'all'
                    elif method == 'v2_a1':
                        ops, lys = v2_ops(fac, 1.)
                    elif method == 'v2_a05':
                        ops, lys = v2_ops(fac, .5)
                    elif method == 'v2_nogate':
                        ops, lys = v2_ops(GateFactory(D, code, zl, clean, gate=1.), a)
                    elif method in ['v2_smax3', 'v2_smax8']:
                        c2 = S.solve(zl, s_max=int(method[-1]))
                        info.update(support=c2.support, residual=c2.residual)
                        ops, lys = v2_ops(OperatorFactory(D, c2, zl, clean), a)
                    elif method in ['v2_omp', 'v2_lstsq', 'v2_simplex']:
                        z = np.mean(zl, axis=0)
                        c2 = {'v2_omp': lambda: block_omp(D, z, max_support=5),
                              'v2_lstsq': lambda: least_squares(D, z),
                              'v2_simplex': lambda: simplex_weights(D, z)}[method]()
                        if not c2.support:
                            c2 = block_omp(D, z, max_support=1)
                            info['fallback'] = 'empty support -> omp1'
                        info.update(support=c2.support, residual=float(c2.residual))
                        ops, lys = v2_ops(OperatorFactory(D, c2, zl, clean), a)
                    elif method.startswith('shared_'):
                        var = method.split('_')[1]
                        Dv, Sv = dict_for(var, lambda: make_dict_variant(G, layers, exclude=excl, variant=var))
                        zv = selected_zlist(Dv, {l: data['null'][l] for l in layers})
                        cv = Sv.solve(zv)
                        av = uncertainty(zv)
                        info = dict(support=cv.support, residual=cv.residual, uncertainty=av,
                                    znorm=float(np.linalg.norm(np.mean(zv, axis=0))))
                        ops, lys = v2_ops(OperatorFactory(Dv, cv, zv, clean), av)
                    elif args.group == 'layers':
                        m, spec = method.split('_L')
                        ls = [int(x) for x in spec.split('-')]
                        Dv, Sv = dict_for(spec, lambda: make_dict(G, ls, exclude=excl))
                        d3 = torch.load(NEW / 'sig' / f'k4_{name}_{seed}.pt', weights_only=True)
                        zv = selected_zlist(Dv, {l: d3['null'][l] for l in ls})
                        cv = Sv.solve(zv)
                        av = uncertainty(zv)
                        info = dict(support=cv.support, residual=cv.residual, uncertainty=av, layers=ls)
                        ops, lys = v2_ops(OperatorFactory(Dv, cv, zv, clean), av if m == 'v2' else 0.)
                    elif args.group == 'kcurve':
                        m, k = method.split('_k')
                        k = int(k)
                        exk = demos(task, seed, k)
                        info = dict(k=k, demos_k=exk)
                        if m == 'icl':
                            prompts = [icl_prompt(exk, x) for x, y in queries]
                        else:
                            dk = torch.load(NEW / 'sig' / f'k{k}_{name}_{seed}.pt', weights_only=True)
                            zv = selected_zlist(D, {l: dk['null'][l] for l in layers})
                            cv = S.solve(zv)
                            av = uncertainty(zv)
                            info.update(support=cv.support, residual=cv.residual, uncertainty=av)
                            ops, lys = v2_ops(OperatorFactory(D, cv, zv, clean), av if m == 'v2' else 0.)
                    else:
                        raise ValueError(method)
                    preds = generate(hlm, prompts, ops, lys, sched)
                    acc = ledger.add(name, seed, method, queries, preds, suite=suite, demos=ex,
                                     development_task=name in DEV_TASKS, schedule=sched, **info)
                    print(args.group, suite, name, seed, method, round(acc, 4), round(time.time() - t0), flush=True)
    (NEW / f'llama_{args.group}_done.json').write_text('{"complete":true}\n')


if __name__ == '__main__':
    main()
