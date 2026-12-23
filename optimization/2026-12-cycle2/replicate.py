"""Repeat each calibrated transfer with different demonstrations, preserving its selected settings."""

import argparse
import json
import torch
from transfer import (
    HERE,
    ALL_TASKS,
    DEV_TASKS,
    SUITES,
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
    HookedLM,
    null_signature,
)
from calibrate import read, append, GAMMA


def main(key):
    torch.set_num_threads(3)
    previous = read(HERE / (key + "-cal.jsonl"))
    assert len(previous) == 135
    selected = {(tuple(r["layers"]), r["scale"]) for r in previous}
    assert len(selected) == 1
    pair, c = selected.pop()
    layers = list(pair)
    print("repeat", key, layers, c, flush=True)
    clean_path = HERE / "cache" / (key + "-scan")
    G, clean = load_null(clean_path, ALL_TASKS, layers)
    full = make_dict(G, layers)
    sf = GramSolver(full)
    path = HERE / (key + "-repeat.jsonl")
    done = {(r["task"], r["seed"]) for r in read(path)}
    model = HookedLM(key)
    seeds = [31, 32, 33]
    for suite, names in SUITES:
        for name in names:
            if name in DEV_TASKS or all((name, s) in done for s in seeds):
                continue
            task = get_task(name)
            if suite == "loto":
                D = make_dict(G, layers, exclude=name)
                solver = GramSolver(D)
            else:
                D, solver = full, sf
            assert name not in D.task_names
            qs = task.eval_queries
            assert json.dumps(qs) == json.dumps(
                next(r["queries"] for r in previous if r["task"] == name)
            )
            prompts = [zs_prompt(x) for x, y in qs]
            for seed in seeds:
                if (name, seed) in done:
                    continue
                ex = demos(task, seed, 4)
                assert {x for x, y in ex}.isdisjoint(x for x, y in qs)
                zl = selected_zlist(D, null_signature(model, ex, layers, seed))
                code = solver.solve(zl)
                fac = GateFactory(D, code, zl, clean)
                pred, scores = {}, {}
                for label, strength in [("z_only", 0.0), ("cass", c)]:
                    ops, ls = fac.ops("context_residual", GAMMA, strength)
                    pred[label] = generate(model, prompts, ops, ls, "prefill")
                    scores[label] = accuracy(
                        pred[label], [y for x, y in qs], case_sensitive=suite == "compound"
                    )
                append(
                    path,
                    dict(
                        model=key,
                        task=name,
                        suite=suite,
                        seed=seed,
                        layers=layers,
                        scale=c,
                        predictions=pred,
                        scores=scores,
                        queries=qs,
                        demonstrations=ex,
                        support=code.support,
                    ),
                )
                print(name, seed, scores, flush=True)
    print("DONE", key, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["qwen25-base", "mistral-it"])
    main(ap.parse_args().model)
