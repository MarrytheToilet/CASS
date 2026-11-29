"""Library-size curve for the frozen CASS-v2 operator on Llama-3.1-8B.

For m in {4, 8, 16, 24} and subset seed s in {0, 1, 2} the dictionary is built (exactly as
make_dict: r0=1 shared direction re-estimated from the subset, tau .9, r_max 16) from a random
m-subset of the library:
  LOTO32 : subset of the 31 non-target library tasks (target excluded, as in LOTO)
  Novel15: subset of all 32 library tasks (same subset for every novel target)
Signatures are the cached k=4 null-contrast demonstrations (seeds 20/21/22) used for E1, so
z differs between dictionaries only through U0 removal. Methods: CASS v2 (a = uncertainty)
and z-only (a = 0) with group LASSO s_max 5, gamma 1.5, layers 12/16, prefill.
The m = 31 (LOTO) / 32 (Novel) point is the existing E1 run (llama_e1.jsonl v2 / zonly).
"""
import time
import numpy as np
import torch
from r2lib import HERE, V2
from v2lib import (NIGHT, ALL_TASKS, NOVEL, SEEDS, Ledger, get_task, make_dict, generate, GramSolver,
                   OperatorFactory, selected_zlist, uncertainty, load_null, zs_prompt)
from cass.models import HookedLM

MS = [4, 8, 16, 24]
SUBSETS = [0, 1, 2]
GAMMA = 1.5
LAYERS = [12, 16]


def subset(pool, m, s, target_idx):
    """Deterministic m-subset of `pool` (sorted for a canonical dictionary order)."""
    rng = np.random.default_rng([20261128, m, s, target_idx])
    idx = sorted(rng.choice(len(pool), m, replace=False).tolist())
    return [pool[i] for i in idx]


def main():
    torch.set_num_threads(4)
    G, clean = load_null(NIGHT / 'llama_null_activations', ALL_TASKS, LAYERS)
    hlm = HookedLM('llama31-8b')
    ledger = Ledger('llama_libsize')
    t0 = time.time()
    novel_cache = {}
    for suite, names in [('loto', ALL_TASKS), ('novel', NOVEL)]:
        for name in names:
            task = get_task(name)
            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, y in queries]
            sigs = {seed: torch.load(NIGHT / f'cache_signature_confirm_{name}_{seed}.pt', weights_only=True)
                    for seed in SEEDS}
            for m in MS:
                for s in SUBSETS:
                    cfgs = [f'{meth}_m{m}_s{s}' for meth in ['v2', 'zonly']]
                    if all(ledger.has(name, seed, c) for seed in SEEDS for c in cfgs):
                        continue
                    if suite == 'loto':
                        pool = [n for n in ALL_TASKS if n != name]
                        lib = subset(pool, m, s, ALL_TASKS.index(name))
                        Gs = {l: {n: G[l][n] for n in lib} for l in LAYERS}
                        D = make_dict(Gs, LAYERS)
                        S = GramSolver(D)
                    else:
                        if (m, s) not in novel_cache:
                            lib = subset(ALL_TASKS, m, s, len(ALL_TASKS))
                            D = make_dict({l: {n: G[l][n] for n in lib} for l in LAYERS}, LAYERS)
                            novel_cache[(m, s)] = (lib, D, GramSolver(D))
                        lib, D, S = novel_cache[(m, s)]
                    for seed in SEEDS:
                        zl = selected_zlist(D, {l: sigs[seed]['null'][l] for l in LAYERS})
                        code = S.solve(zl)
                        a = uncertainty(zl)
                        fac = OperatorFactory(D, code, zl, clean)
                        for meth, cfg in zip(['v2', 'zonly'], cfgs):
                            if ledger.has(name, seed, cfg):
                                continue
                            ops, lys = fac.ops('context_residual', GAMMA, a if meth == 'v2' else 0.)
                            preds = generate(hlm, p0, ops, lys, 'prefill')
                            acc = ledger.add(name, seed, cfg, queries, preds, suite=suite, method=meth, m=m,
                                             subset_seed=s, library=lib, support=code.support,
                                             residual=float(code.residual), uncertainty=a, gate=fac.gate)
                            print('libsize', suite, name, m, s, seed, meth, round(acc, 4),
                                  len(code.support), round(float(code.residual), 3), round(time.time() - t0),
                                  flush=True)
    (HERE / 'llama_libsize_done.json').write_text('{"complete":true}\n')


if __name__ == '__main__':
    main()
