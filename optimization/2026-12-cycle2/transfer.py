"""Frozen transfer and new-draw checks. See protocol.md before running."""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-v2"))
from v2lib import (  # noqa: E402
    NEW,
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
    selected_hiddens,
    GateFactory,
    generate,
    zs_prompt,
    icl_prompt,
    accuracy,
    build_fewshot_pair_prompts,
    mine_null,
    uncertainty,
)
from cass.config import MODEL_PATHS, MODELS_DIR  # noqa: E402
from cass.models import HookedLM  # noqa: E402

MODEL_PATHS["mistral-it"] = MODELS_DIR / "Mistral-7B-Instruct-v0.3"
MODEL_PATHS["qwen25-base"] = MODELS_DIR / "Qwen2.5-7B"
MODELS = ["qwen25-base", "mistral-it", "llama31-8b"]


def null_signature(model, ex, layers, seed):
    pos, _ = build_fewshot_pair_prompts(ex, random.Random(9000 + seed), n_reps=6)
    bare = [zs_prompt(x) for x, _ in ex]
    h = selected_hiddens(model, pos, layers, 24)
    h0 = selected_hiddens(model, bare, layers, 4)
    return {layer: h[layer].reshape(len(ex), 6, -1).mean(1) - h0[layer] for layer in layers}


def run(key):
    torch.set_num_threads(3)
    start = time.monotonic()
    repeat = key == "llama31-8b"
    seeds = [31, 32, 33] if repeat else SEEDS
    model = HookedLM(key)
    layer_ids = [3 * model.L // 8, model.L // 2]
    print(key, "layers", layer_ids, "seeds", seeds, flush=True)
    folder = NEW / "llama_null3" if repeat else HERE / "cache" / key
    folder.mkdir(exist_ok=True, parents=True)
    for name in ALL_TASKS:
        target = folder / f"{name}.pt"
        if not target.exists():
            if repeat:
                raise FileNotFoundError("Run mine_llama.py first")
            torch.save(mine_null(model, get_task(name), layer_ids), target)
            print("mined", name, round(time.monotonic() - start, 1), flush=True)
    G, clean = load_null(folder, ALL_TASKS, layer_ids)
    full = make_dict(G, layer_ids)
    sf = GramSolver(full)
    result = HERE / f"{key}.jsonl"
    seen = (
        {(r["task"], r["seed"]) for r in map(json.loads, result.read_text().splitlines())}
        if result.exists()
        else set()
    )
    with result.open("a", encoding="utf8") as out:
        for suite, names in SUITES:
            for name in names:
                if (repeat and name in DEV_TASKS) or all((name, s) in seen for s in seeds):
                    continue
                task = get_task(name)
                if suite == "loto":
                    D = make_dict(G, layer_ids, exclude=name)
                    S = GramSolver(D)
                else:
                    D, S = full, sf
                assert name not in D.task_names
                prompts = [zs_prompt(x) for x, y in task.eval_queries]
                for seed in seeds:
                    if (name, seed) in seen:
                        continue
                    ex = demos(task, seed, 4)
                    assert set(x for x, y in ex).isdisjoint(x for x, y in task.eval_queries)
                    zl = selected_zlist(D, null_signature(model, ex, layer_ids, seed))
                    code = S.solve(zl)
                    fac = GateFactory(D, code, zl, clean)
                    preds = {}
                    multipliers = dict(z_only=0.0, cass=1.0)
                    if repeat:
                        multipliers["product"] = uncertainty(zl)
                    for method, c in multipliers.items():
                        ops, ls = fac.ops("context_residual", 1.5, c)
                        preds[method] = generate(model, prompts, ops, ls, "prefill")
                    if not repeat:
                        preds["icl4"] = generate(
                            model, [icl_prompt(ex, x) for x, y in task.eval_queries]
                        )
                    scores = {
                        m: accuracy(
                            p, [y for x, y in task.eval_queries], case_sensitive=suite == "compound"
                        )
                        for m, p in preds.items()
                    }
                    r = dict(
                        task=name,
                        suite=suite,
                        dev=int(name in DEV_TASKS),
                        seed=seed,
                        model=key,
                        layers=layer_ids,
                        scores=scores,
                        queries=task.eval_queries,
                        predictions=preds,
                        demonstrations=ex,
                        support=code.support,
                        gate=float(fac.gate),
                    )
                    print(json.dumps(r, ensure_ascii=False), file=out, flush=True)
                    print(suite, name, seed, scores, round(time.monotonic() - start, 1), flush=True)
    print("DONE", key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    run(ap.parse_args().model)
