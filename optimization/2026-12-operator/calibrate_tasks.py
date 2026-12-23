"""Paired teacher-forced selection and free generation on independent queries."""

import argparse
import json
import random
import time
import torch

from operator_study import (
    HERE,
    NEW,
    PREVIOUS,
    ALL_TASKS,
    DEV_TASKS,
    SETTINGS,
    SUITES,
    load_null,
    make_dict,
    GramSolver,
    HookedLM,
    get_task,
    demos,
    build_fewshot_pair_prompts,
    zs_prompt,
    selected_hiddens,
    selected_zlist,
    build_contextual_operator,
    accuracy,
)
from cass.self_calibration import select_update, _answer_ids

SEEDS = [51, 52, 53]


def run(key):
    torch.set_num_threads(3)
    start = time.monotonic()
    layers, scale = SETTINGS[key]
    cache = NEW / "llama_null3" if key == "llama31-8b" else PREVIOUS / "cache" / (key + "-scan")
    G, clean = load_null(cache, ALL_TASKS, layers)
    model = HookedLM(key)
    path = HERE / f"{key}-auto.jsonl"
    done = (
        {(r["task"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    full = make_dict(G, layers)
    sf = GramSolver(full)
    for _, names in SUITES:
        for name in names:
            if name in DEV_TASKS:
                continue
            task = get_task(name)
            for seed in SEEDS:
                for x, y in demos(task, seed, 4):
                    _answer_ids(model.tok, x, y)
    print("Checked all demonstration boundaries.", flush=True)
    with path.open("a") as f:
        for suite, names in SUITES:
            for name in names:
                if name in DEV_TASKS or all((name, s) in done for s in SEEDS):
                    continue
                task = get_task(name)
                qs = task.eval_queries
                if suite == "loto":
                    D = make_dict(G, layers, exclude=name)
                    solver = GramSolver(D)
                else:
                    D, solver = full, sf
                assert name not in D.task_names
                for seed in SEEDS:
                    if (name, seed) in done:
                        continue
                    ex = demos(task, seed, 4)
                    assert {x for x, y in ex}.isdisjoint(x for x, y in qs)
                    pos, _ = build_fewshot_pair_prompts(ex, random.Random(9000 + seed), n_reps=6)
                    zs = [zs_prompt(x) for x, y in ex]
                    hp = selected_hiddens(model, pos, layers, 24)
                    hp = {layer: h.view(4, 6, -1).mean(1) for layer, h in hp.items()}
                    h0 = selected_hiddens(model, zs, layers, 4)
                    zl = selected_zlist(D, {layer: hp[layer] - h0[layer] for layer in layers})
                    code = solver.solve(zl)
                    info = select_update(
                        model,
                        D,
                        clean,
                        ex,
                        h0,
                        scale=scale,
                        solver=solver,
                        include_control=True,
                        extract=selected_hiddens,
                    )
                    choices = dict(
                        cass=("cass", 1.5, False),
                        z_only=("z_only", 1.5, False),
                        restore=("recenter", 1.5, True),
                        auto=info["selected"],
                        auto_z=info["control"],
                    )
                    pred, scores, cache_preds = {}, {}, {}
                    for method, params in choices.items():
                        rule, gain, restore = params
                        if params not in cache_preds:
                            op = build_contextual_operator(
                                D,
                                code,
                                zl,
                                clean,
                                hp,
                                h0,
                                rule=rule,
                                scale=scale,
                                gamma=gain,
                                restore_shared=restore,
                                device=model.device,
                            )
                            cache_preds[params] = op.generate(model, [x for x, y in qs])
                        pred[method] = cache_preds[params]
                        scores[method] = accuracy(
                            pred[method], [y for x, y in qs], case_sensitive=suite == "compound"
                        )
                    r = dict(
                        model=key,
                        task=name,
                        seed=seed,
                        layers=layers,
                        scale=scale,
                        suite=suite,
                        predictions=pred,
                        scores=scores,
                        demonstrations=ex,
                        queries=qs,
                        support=code.support,
                        calibration=info,
                        extraction_tokens=sum(map(len, model.tok(pos + zs)["input_ids"])),
                    )
                    print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
                    print(
                        name,
                        seed,
                        info["selected"],
                        [round(x, 3) for x in scores.values()],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    print("DONE", key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(SETTINGS))
    args = parser.parse_args()
    run(args.model)
