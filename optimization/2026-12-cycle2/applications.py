"""Evaluate six untouched mappings and six application probes with the frozen Llama operator."""

import json
import time
import numpy as np
import torch
from transfer import (
    HERE,
    NEW,
    ALL_TASKS,
    SEEDS,
    HookedLM,
    load_null,
    make_dict,
    GramSolver,
    GateFactory,
    selected_zlist,
    null_signature,
    demos,
    generate,
    icl_prompt,
    zs_prompt,
    accuracy,
)
from cass.tasks import load_task, TASK_REGISTRY
from broader_tasks import score, load_broader
from v2lib import uncertainty

MAPPINGS = [
    "national_parks",
    "capitalize_second_letter",
    "lowercase_last_letter",
    "adjective_v_verb_5",
    "concept_v_object_5",
    "object_v_concept_5",
]
CLASSIFY = ["news-topic", "sentiment", "commonsense-choice"]
ENTITIES = ["entity-person", "entity-organization", "entity-location"]


def tasks():
    app = load_broader()
    for name in MAPPINGS:
        folder = "extractive" if name.endswith("_5") else "abstractive"
        TASK_REGISTRY[name] = (folder + "/" + name + ".json", "extra")
        yield "mapping", name, load_task(name)
    for suite, names in [("classification", CLASSIFY), ("entity", ENTITIES)]:
        for name in names:
            yield suite, name, app[name]


def main():
    torch.set_num_threads(3)
    layers = [12, 16]
    G, ref = load_null(NEW / "llama_null3", ALL_TASKS, layers)
    D = make_dict(G, layers)
    solver = GramSolver(D)
    hlm = HookedLM("llama31-8b")
    start = time.monotonic()
    path = HERE / "applications.jsonl"
    done = (
        {(r["task"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
        if path.exists()
        else set()
    )
    with path.open("a") as file:
        for suite, name, task in tasks():
            assert name not in D.task_names
            prompts = [zs_prompt(x) for x, y in task.eval_queries]
            targets = [y for x, y in task.eval_queries]
            for seed in SEEDS:
                if (name, seed) in done:
                    continue
                ex = demos(task, seed, 4)
                assert set(x for x, y in ex).isdisjoint(x for x, y in task.eval_queries)
                zl = selected_zlist(D, null_signature(hlm, ex, layers, seed))
                code = solver.solve(zl)
                fac = GateFactory(D, code, zl, ref)
                pred = {}
                for method, strength in [("z_only", 0.0), ("product", None), ("cass", 1.0)]:
                    if strength is None:
                        strength = uncertainty(zl)
                    ops, ls = fac.ops("context_residual", 1.5, strength)
                    pred[method] = generate(hlm, prompts, ops, ls, "prefill")
                pred["icl4"] = generate(hlm, [icl_prompt(ex, x) for x, y in task.eval_queries])

                def metric(ps):
                    if suite == "mapping":
                        return accuracy(ps, targets, case_sensitive="letter" in name)
                    return float(np.mean([score(name, p, t) for p, t in zip(ps, targets)]))

                scores = {m: metric(ps) for m, ps in pred.items()}
                r = dict(
                    suite=suite,
                    task=name,
                    seed=seed,
                    scores=scores,
                    support=code.support,
                    predictions=pred,
                    queries=task.eval_queries,
                    demonstrations=ex,
                )
                print(json.dumps(r, ensure_ascii=False), file=file, flush=True)
                print(name, seed, scores, round(time.monotonic() - start, 1), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
