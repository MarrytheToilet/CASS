"""Secondary check using the layer and scale protocol of the earlier cross-model study."""

import argparse
import itertools
import json
import time
import numpy as np
import torch
from transfer import (
    HERE,
    ALL_TASKS,
    DEV_TASKS,
    SUITES,
    SEEDS,
    get_task,
    demos,
    make_dict,
    load_null,
    GramSolver,
    selected_zlist,
    GateFactory,
    generate,
    zs_prompt,
    accuracy,
    mine_null,
    HookedLM,
    null_signature,
)
from e3_models import CALIB, GAMMA, candidates, oracle_factory

SCALES = [0.25, 0.5, 1.0]


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def append(path, row):
    with path.open("a") as f:
        print(json.dumps(row, ensure_ascii=False), file=f)


def select_layers(key, model):
    cand = candidates(model.L)
    folder = HERE / "cache" / (key + "-scan")
    folder.mkdir(exist_ok=True, parents=True)
    for name in ALL_TASKS:
        path = folder / (name + ".pt")
        if not path.exists():
            torch.save(mine_null(model, get_task(name), cand), path)
            print("mined", name, flush=True)
    G, clean = load_null(folder, ALL_TASKS, cand)
    path = HERE / (key + "-scan.jsonl")
    done = {tuple(r["layers"]): r for r in read(path)}
    for pair in itertools.combinations(cand, 2):
        if pair in done:
            continue
        D = make_dict(G, list(pair))
        per = {}
        for name in CALIB:
            assert name in DEV_TASKS
            task = get_task(name)
            q = task.fewshot_pool
            assert {x for x, y in q}.isdisjoint(x for x, y in task.eval_queries)
            fac = oracle_factory(D, name, clean)
            per[name] = []
            for c in [0.0, 1.0]:
                ops, ls = fac.ops("context_residual", GAMMA, c)
                preds = generate(model, [zs_prompt(x) for x, y in q], ops, ls, "prefill")
                per[name].append(accuracy(preds, [y for x, y in q], case_sensitive=False))
        score = float(np.mean(list(per.values())))
        done[pair] = dict(layers=list(pair), per_task=per, score=score)
        append(path, done[pair])
        print("scan", pair, score, flush=True)
    assert set(done) == set(itertools.combinations(cand, 2))
    layers = list(max(done, key=lambda p: done[p]["score"]))
    print("selected layers", layers, flush=True)
    return layers, {layer: G[layer] for layer in layers}, clean


def main(key):
    t0 = time.monotonic()
    torch.set_num_threads(3)
    model = HookedLM(key)
    layers, G, clean = select_layers(key, model)
    full = make_dict(G, layers)
    sf = GramSolver(full)
    selected = None
    for dev in [True, False]:
        path = HERE / (key + ("-dev.jsonl" if dev else "-cal.jsonl"))
        seen = {(r["task"], r["seed"]) for r in read(path)}
        controls = {"z_only": 0.0}
        if dev:
            controls.update({str(c): c for c in SCALES})
        else:
            controls["cass"] = selected
        for suite, names in SUITES:
            for name in names:
                if (name in DEV_TASKS) != dev or all((name, s) in seen for s in SEEDS):
                    continue
                task = get_task(name)
                if suite == "loto":
                    D = make_dict(G, layers, exclude=name)
                    solver = GramSolver(D)
                else:
                    D, solver = full, sf
                assert name not in D.task_names
                qs = task.eval_queries
                for seed in SEEDS:
                    if (name, seed) in seen:
                        continue
                    ex = demos(task, seed, 4)
                    assert {x for x, y in ex}.isdisjoint(x for x, y in qs)
                    zl = selected_zlist(D, null_signature(model, ex, layers, seed))
                    code = solver.solve(zl)
                    fac = GateFactory(D, code, zl, clean)
                    pred, scores = {}, {}
                    for label, c in controls.items():
                        ops, ls = fac.ops("context_residual", GAMMA, c)
                        pred[label] = generate(model, [zs_prompt(x) for x, y in qs], ops, ls, "prefill")
                        scores[label] = accuracy(
                            pred[label], [y for x, y in qs], case_sensitive=suite == "compound"
                        )
                    row = dict(
                        task=name,
                        suite=suite,
                        seed=seed,
                        model=key,
                        layers=layers,
                        scale=selected,
                        scores=scores,
                        queries=qs,
                        predictions=pred,
                        demonstrations=ex,
                        support=code.support,
                    )
                    append(path, row)
                    print(name, seed, scores, round(time.monotonic() - t0, 1), flush=True)
        if dev:
            rows = read(path)
            assert len(rows) == 36 and {r["task"] for r in rows} == set(DEV_TASKS)
            means = {c: float(np.mean([r["scores"][str(c)] for r in rows])) for c in SCALES}
            selected = max(means, key=means.get)
            print("dev scores", means, "selected scale", selected, flush=True)
    print("DONE", key, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen25-base", "mistral-it"])
    main(ap.parse_args().model)
