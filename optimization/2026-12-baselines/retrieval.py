"""Replace group LASSO with cosine retrieval, keeping the same steering rule."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "2026-11-v2"
sys.path.insert(0, str(V2))
from v2lib import (ALL_TASKS, DEV_TASKS, SUITES, SEEDS, GramSolver, OperatorFactory,
                   SparseCode, get_task, load_null, make_dict, selected_zlist,
                   generate, accuracy, zs_prompt)
from cass.models import HookedLM

LAYERS = [12, 16]


def nearest(dictionary, z, k):
    # A common factor 1/||z|| can be omitted in the ordering. Form independent
    # projection coefficients, as for the forced constituent pairs in round 5.
    def similarity(name):
        a = dictionary.anchors[name]
        return (a @ z) / max(np.linalg.norm(a), 1e-12)
    names = sorted(dictionary.task_names, key=similarity, reverse=True)[:k]
    coeffs = {n: dictionary.bases[n].T @ z for n in names}
    approx = sum(dictionary.bases[n] @ coeffs[n] for n in names)
    return SparseCode(coeffs, names, approx, float(np.linalg.norm(z-approx)/np.linalg.norm(z)), 0.)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--signatures", type=Path, default=V2 / "sig")
    cli.add_argument("--output", type=Path, default=HERE / "retrieval.jsonl")
    args = cli.parse_args()
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = json.loads(line)
            key = row["task"], row["seed"], row["config"]
            if key in done:
                raise ValueError(key)
            done.add(key)
    torch.set_num_threads(2)
    contrasts, means = load_null(V2 / "llama_null3", ALL_TASKS, LAYERS)
    model = HookedLM("llama31-8b")
    start = time.monotonic()
    cached = None
    methods = ("cass", "z_only", "cos1", "cos5")
    with args.output.open("a") as ledger:
        for suite, tasks in SUITES:
            for name in tasks:
                if name in DEV_TASKS or all((name, s, m) in done for s in SEEDS for m in methods):
                    continue
                queries = get_task(name).eval_queries
                prompts = [zs_prompt(x) for x, _ in queries]
                if suite == "loto" or cached is None:
                    D = make_dict(contrasts, LAYERS, exclude=name if suite == "loto" else None)
                    solver = GramSolver(D)
                    if suite != "loto":
                        cached = D, solver
                else:
                    D, solver = cached
                assert name not in D.task_names
                for seed in SEEDS:
                    sig = torch.load(args.signatures / f"k4_{name}_{seed}.pt", weights_only=True)
                    zl = selected_zlist(D, {l: sig["null"][l] for l in LAYERS})
                    assert len(zl) == 4
                    base = solver.solve(zl)
                    for cfg in methods:
                        if (name, seed, cfg) in done:
                            continue
                        code = nearest(D, np.mean(zl, axis=0), int(cfg[-1])) if cfg.startswith("cos") else base
                        fac = OperatorFactory(D, code, zl, means)
                        ops, ls = fac.ops("context_residual", 1.5, float(cfg != "z_only"))
                        preds = generate(model, prompts, ops, ls, "prefill")
                        acc = accuracy(preds, [y for _, y in queries], case_sensitive=suite == "compound")
                        row = dict(task=name, seed=seed, suite=suite, config=cfg, acc=acc,
                                   support=code.support, gate=fac.gate, queries=queries, predictions=preds)
                        ledger.write(json.dumps(row, ensure_ascii=False) + "\n")
                        ledger.flush()
                        done.add((name, seed, cfg))
                    print(len(done), name, seed, round(time.monotonic()-start, 1))
    assert len(done) == 45*3*4
    print("DONE")


if __name__ == "__main__":
    main()
