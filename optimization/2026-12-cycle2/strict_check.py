"""Strict 4-fold routing probe. No example in a fold's steering contexts contains its held-out pair."""

import itertools
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-v2"))
from v2lib import (  # noqa: E402
    NEW,
    ALL_TASKS,
    SUITES,
    SEEDS,
    get_task,
    demos,
    make_dict,
    load_null,
    GramSolver,
    selected_zlist,
    selected_hiddens,
    GateFactory,
    generate,
    zs_prompt,
    icl_prompt,
    accuracy,
)
from cass.models import HookedLM  # noqa: E402

LAYERS = [12, 16]


def fold_prompts(ex):
    """With three remaining examples, every query has exactly two context orders."""
    assert len(ex) == 4 and len({x for x, y in ex}) == 4
    clean, icl, bare = [], [], []
    for j, (x, _) in enumerate(ex):
        keep = [i for i in range(4) if i != j]
        icl.append(icl_prompt([ex[i] for i in keep], x))
        bare.append(zs_prompt(x))
        for i in keep:
            for order in itertools.permutations(k for k in keep if k != i):
                assert j not in order and i not in order
                clean.append(icl_prompt([ex[k] for k in order], ex[i][0]))
    assert len(clean) == 24
    return clean, icl, bare


def main():
    torch.set_num_threads(3)
    ledger = HERE / "strict.jsonl"
    done = (
        {(r["task"], r["seed"]) for r in map(json.loads, ledger.read_text().splitlines())}
        if ledger.exists()
        else set()
    )
    G, ref = load_null(NEW / "llama_null3", ALL_TASKS, LAYERS)
    model = HookedLM("llama31-8b")
    start = time.monotonic()
    with ledger.open("a", encoding="utf8") as f:
        for suite, names in SUITES:
            for name in names:
                if all((name, s) in done for s in SEEDS):
                    continue
                task = get_task(name)
                D = make_dict(G, LAYERS, exclude=name if suite == "loto" else None)
                solver = GramSolver(D)
                for seed in SEEDS:
                    if (name, seed) in done:
                        continue
                    ex = demos(task, seed, 4)
                    pos, icl, zs = fold_prompts(ex)
                    assert set(ex).isdisjoint(task.eval_queries)
                    # Bare states are already available in a full adaptation.
                    h = selected_hiddens(model, pos, LAYERS, 24)
                    h0 = selected_hiddens(model, zs, LAYERS, 4)
                    preds = []
                    for j in range(4):
                        keep = [i for i in range(4) if i != j]
                        z = {
                            layer: h[layer].view(4, 3, 2, -1)[j].mean(dim=1) - h0[layer][keep]
                            for layer in LAYERS
                        }
                        zl = selected_zlist(D, z)
                        fac = GateFactory(D, solver.solve(zl), zl, ref)
                        ops, ls = fac.ops("context_residual", 1.5, 1.0)
                        preds += generate(model, [zs[j]], ops, ls, "prefill")
                    prompted = generate(model, icl, None, None, "prefill")

                    def score(p):
                        return accuracy(p, [y for _, y in ex], case_sensitive="+" in name)

                    def count(ps):
                        return sum(map(len, model.tok(ps)["input_ids"]))

                    r = dict(
                        task=name,
                        seed=seed,
                        suite=suite,
                        strict=score(preds),
                        icl3=score(prompted),
                        extra_extract=count(pos),
                        check_tokens=count(zs + icl),
                        examples=ex,
                        strict_preds=preds,
                        icl3_preds=prompted,
                    )
                    print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
                    print(
                        suite,
                        name,
                        seed,
                        r["strict"],
                        r["icl3"],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    print("DONE")


if __name__ == "__main__":
    main()
