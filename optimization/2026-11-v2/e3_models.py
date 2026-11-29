"""E3: unified plain-prompt CASS-v2 recipe on other models.

Identical recipe to Llama (plain prompts, null-contrast dictionary r0=1/tau .9/rmax 16,
group LASSO s_max 5, context_residual gamma 1.5, uncertainty gate, prefill, k=4,
seeds 20-22). The only model-specific choice is the injection layer pair, picked by
oracle-injection accuracy on the three held-in calibration tasks (antonym,
country-capital, english-french) using their few-shot pools as queries (disjoint from
all evaluation queries); oracle score = mean over correction a in {0,1}.
"""
import argparse
import itertools
import json
import time
import numpy as np
import torch
from v2lib import (NEW, ALL_TASKS, DEV_TASKS, SUITES, SEEDS, Ledger, get_task, demos, make_dict, generate,
                   GramSolver, OperatorFactory, oracle_factory, selected_zlist, uncertainty, extract_k,
                   mine_null, load_null, zs_prompt, icl_prompt)
from cass.models import HookedLM
from cass.evaluate import accuracy

CALIB = ['antonym', 'country-capital', 'english-french']
GAMMA = 1.5


def candidates(L):
    return list(range(max(4, L // 5), L - 3, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--suites', default='novel,loto,compound')
    args = ap.parse_args()
    torch.set_num_threads(4)
    hlm = HookedLM(args.model)
    cand = candidates(hlm.L)
    folder = NEW / f'{args.model}_null'
    folder.mkdir(exist_ok=True)
    t0 = time.time()
    names = ALL_TASKS + [n for s, ns in SUITES if s != 'loto' for n in ns]
    for name in names:
        path = folder / f'{name}.pt'
        if not path.exists():
            torch.save(mine_null(hlm, get_task(name), cand), path)
    print('mined', args.model, cand, round(time.time() - t0), flush=True)
    G, clean = load_null(folder, ALL_TASKS, cand)

    # ---- layer-pair scan on the 3 calibration tasks (oracle injection) ----
    scan_path = NEW / f'{args.model}_layer_scan.json'
    if scan_path.exists():
        scan = json.loads(scan_path.read_text())
    else:
        scan = dict(model=args.model, candidates=cand, calibration_tasks=CALIB, gamma=GAMMA,
                    queries='task.fewshot_pool (all), disjoint from eval queries', pairs={})
        for pair in itertools.combinations(cand, 2):
            lys = list(pair)
            D = make_dict(G, lys)
            per = {}
            for name in CALIB:
                task = get_task(name)
                q = task.fewshot_pool
                fac = oracle_factory(D, name, clean)
                accs = []
                for a in [0., 1.]:
                    ops, ls = fac.ops('context_residual', GAMMA, a)
                    preds = generate(hlm, [zs_prompt(x) for x, y in q], ops, ls, 'prefill')
                    accs.append(accuracy(preds, [y for x, y in q], case_sensitive=False))
                per[name] = accs
            scan['pairs']['-'.join(map(str, lys))] = dict(per_task=per, score=float(np.mean(list(per.values()))))
            print('scan', args.model, lys, round(scan['pairs']['-'.join(map(str, lys))]['score'], 4), flush=True)
        best = max(scan['pairs'], key=lambda k: scan['pairs'][k]['score'])
        scan['selected'] = [int(x) for x in best.split('-')]
        scan_path.write_text(json.dumps(scan, indent=1) + '\n')
    layers = scan['selected']
    print('selected layers', layers, flush=True)

    # ---- frozen evaluation ----
    G = {l: G[l] for l in layers}
    full = make_dict(G, layers)
    fsolver = GramSolver(full)
    ledger = Ledger(f'{args.model}_v2')
    methods = ['zero', 'icl1', 'icl4', 'zonly', 'v2', 'oracle', 'oracle_additive']
    sig = NEW / f'{args.model}_sig'
    sig.mkdir(exist_ok=True)
    for suite, ns in SUITES:
        if suite not in args.suites.split(','):
            continue
        for name in ns:
            if all(ledger.has(name, s, m) for s in SEEDS for m in methods):
                continue
            task = get_task(name)
            if suite == 'loto':
                D = make_dict(G, layers, exclude=name)
                S = GramSolver(D)
                Do, clean_o = full, clean
            else:
                D, S = full, fsolver
                Gt, ct = load_null(folder, [name], layers)
                Do = make_dict({l: dict(G[l], **Gt[l]) for l in layers}, layers)
                clean_o = dict(clean, **ct)
            ofac = oracle_factory(Do, name, clean_o)
            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, y in queries]
            for seed in SEEDS:
                ex = demos(task, seed, 4)
                path = sig / f'k4_{name}_{seed}.pt'
                if path.exists():
                    data = torch.load(path, weights_only=True)
                else:
                    data = extract_k(hlm, ex, layers, seed)
                    torch.save(data, path)
                zl = selected_zlist(D, {l: data['null'][l] for l in layers})
                code = S.solve(zl)
                a = uncertainty(zl)
                fac = OperatorFactory(D, code, zl, clean)
                for method in methods:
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
                    preds = generate(hlm, prompts, ops, lys, 'prefill')
                    acc = ledger.add(name, seed, method, queries, preds, suite=suite, demos=ex, layers=layers,
                                     development_task=name in DEV_TASKS, support=code.support,
                                     residual=code.residual, uncertainty=a, gate=fac.gate)
                    print(args.model, suite, name, seed, method, round(acc, 4), round(time.time() - t0), flush=True)
    (NEW / f'{args.model}_v2_done.json').write_text('{"complete":true}\n')


if __name__ == '__main__':
    main()
