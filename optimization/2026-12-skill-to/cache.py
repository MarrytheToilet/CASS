"""Extract each target operator and CASS code before comparing update rules."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from bank import BASE, HERE, ALL_TASKS, get_task, HookedLM, tensorize
from position import rebuild
from transfer_to import extract, SUITES, DEV_TASKS, demos
from retrieval import V2, LAYERS, make_dict, load_null, GramSolver, selected_zlist
from v2lib import extract_k
from common import dev_split

DRAWS = dict(dev=[10, 11], test=[20, 21, 22], fresh=[61, 62, 63])


def samples(split):
    for suite, tasks in SUITES:
        for name in tasks:
            if (name in DEV_TASKS) != (split == "dev"):
                continue
            t = get_task(name)
            for seed in DRAWS[split]:
                ex, q = (
                    dev_split(t, seed) if split == "dev" else (demos(t, seed, 4), t.eval_queries)
                )
                assert len(ex) == 4 and not {x for x, y in ex} & {x for x, y in q}
                yield name, seed, suite, ex, q


def path(model, name, seed):
    return HERE / "target" / model / f"{name}_{seed}.pt"


def library_weights(D, solver, sig):
    zl = selected_zlist(D, {level_id: sig["null"][level_id] for level_id in LAYERS})
    code = solver.solve(zl)
    z = np.mean(zl, axis=0)
    norm = np.linalg.norm
    weights = {n: float(norm(code.coeffs[n])) for n in code.support}
    if weights:
        total = sum(weights.values())
        weights = {n: w / total for n, w in weights.items()}
    mu = sum((w * D.anchors[n] for n, w in weights.items()), start=np.zeros_like(z))
    gate = float(np.clip(z @ mu / (norm(z) * norm(mu) + 1e-12), 0, 1))
    nn = max(D.task_names, key=lambda n: D.anchors[n] @ z / max(norm(D.anchors[n]), 1e-12))
    return dict(weights=weights, gate=gate, nearest=nn, residual=float(code.residual))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="llama31-8b")
    p.add_argument("--signatures", type=Path, default=V2 / "sig")
    p.add_argument("--splits", nargs="+", choices=list(DRAWS), default=["dev", "test"])
    args = p.parse_args()
    torch.set_num_threads(2)
    assert args.model == "llama31-8b"
    lm = HookedLM(args.model)
    G, _ = load_null(V2 / "llama_null3", ALL_TASKS, LAYERS)
    start = time.monotonic()
    previous = "unset"
    for split in args.splits:
        records = {}
        if split == "test":
            records = {
                (r["task"], r["seed"]): r
                for r in map(json.loads, (BASE / "to_loo.jsonl").read_text().splitlines())
            }
        for j, (name, seed, suite, pairs, _) in enumerate(samples(split), 1):
            dest = path(args.model, name, seed)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                continue
            exclude = name if suite == "loto" else None
            if previous != exclude:
                D = make_dict(G, LAYERS, exclude=exclude)
                solver = GramSolver(D)
                previous = exclude
            assert name not in D.task_names
            if split == "test":
                row = records[name, seed]
                assert row["examples"] == [list(t) for t in pairs]
                circuit = rebuild(lm, row)
                pseudo = row["pseudo"]
                sig = torch.load(args.signatures / f"k4_{name}_{seed}.pt", weights_only=True)
            else:
                lm.model.set_attn_implementation("eager")
                circuit, pseudo, count = extract(lm, pairs)
                lm.model.set_attn_implementation("sdpa")
                sig = extract_k(lm, pairs, LAYERS, seed)
            code = library_weights(D, solver, sig)
            raw = tensorize(circuit).cpu()
            assert torch.isfinite(raw).all()
            payload = dict(
                split=split,
                task=name,
                seed=seed,
                suite=suite,
                examples=pairs,
                pseudo=pseudo,
                operator=raw,
                **code,
            )
            torch.save(payload, dest.with_suffix(".partial.pt"))
            dest.with_suffix(".partial.pt").replace(dest)
            print(split, j, name, seed, raw.size(1), round(time.monotonic() - start, 1))
    print("DONE")


if __name__ == "__main__":
    main()
