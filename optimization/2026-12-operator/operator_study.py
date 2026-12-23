"""Matched tests of the source reference, demonstration step and correction strength."""

import argparse
import json
from pathlib import Path
import random
import sys
import time
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-cycle2"))
from transfer import (  # noqa: E402
    NEW,
    ALL_TASKS,
    DEV_TASKS,
    SUITES,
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
    accuracy,
    build_fewshot_pair_prompts,
    HookedLM,
)
from transfer import HERE as PREVIOUS  # noqa: E402
from cass.contextual import build_contextual_operator  # noqa: E402

SETTINGS = {
    "llama31-8b": ([12, 16], 1.0),
    "qwen25-base": ([15, 21], 0.25),
    "mistral-it": ([10, 16], 0.25),
}
RULES = ["protect", "recenter", "target", "target_full", "mix", "adaptive"]
GAMMA = 1.5


def operator(fac, positives, bare, scale, rule):
    if rule in ("z_only", "cass"):
        return fac.ops("context_residual", GAMMA, scale if rule == "cass" else 0.0)
    assert rule in RULES
    ops = []
    for layer, (q, d, m) in zip(fac.D.layers, fac.geometry("context_residual")):
        alpha = scale * fac.gate
        if rule == "recenter":
            m = m - torch.as_tensor(fac.D.split(fac.mu)[layer], device=d.device, dtype=d.dtype) + d
        elif rule in ("target", "target_full", "mix"):
            avg = positives[layer].mean(0).to(d)
            m = fac.gate * m + (1 - fac.gate) * avg if rule == "mix" else avg
            if rule == "target_full":
                alpha = fac.gate
        elif rule == "adaptive":
            stepped = bare[layer].to(d) + GAMMA * d
            corr = (m - stepped) @ q
            residual = (positives[layer].to(d) - stepped) @ q
            alpha = float(((residual * corr).sum() / (corr.square().sum() + 1e-10)).clamp(0, 1))

        def op(h, basis=q, direction=d, ref=m, strength=alpha):
            h = h.float()
            projected_d = (direction @ basis) @ basis.T
            pull = ((ref - h) @ basis) @ basis.T
            if rule == "protect":
                unit = projected_d / projected_d.norm().clamp_min(1e-10)
                pull = pull - (pull @ unit).unsqueeze(1) * unit
                return h + GAMMA * direction + strength * pull
            return h + GAMMA * (direction - strength * projected_d) + strength * pull

        ops.append(op)
    return ops, list(fac.D.layers)


def run(key, phase):
    torch.set_num_threads(3)
    start = time.monotonic()
    dev = phase == "dev"
    seeds = [10, 11, 12] if dev else [41, 42, 43]
    rules = RULES if dev else [json.loads((HERE / "selection.json").read_text())["chosen"]]
    layers, scale = SETTINGS[key]
    cache = NEW / "llama_null3" if key == "llama31-8b" else PREVIOUS / "cache" / (key + "-scan")
    G, clean = load_null(cache, ALL_TASKS, layers)
    model = HookedLM(key)
    path = HERE / f"{key}-{phase}.jsonl"
    done = (
        {(r["task"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
        if path.is_file()
        else set()
    )
    full = make_dict(G, layers)
    sf = GramSolver(full)
    with path.open("a") as f:
        for suite, names in SUITES:
            for name in names:
                if (name in DEV_TASKS) != dev or all((name, s) in done for s in seeds):
                    continue
                task = get_task(name)
                qs = task.eval_queries
                prompts = [zs_prompt(x) for x, y in qs]
                if suite == "loto":
                    D = make_dict(G, layers, exclude=name)
                    solver = GramSolver(D)
                else:
                    D, solver = full, sf
                assert name not in D.task_names
                for seed in seeds:
                    if (name, seed) in done:
                        continue
                    ex = demos(task, seed, 4)
                    assert {x for x, y in ex}.isdisjoint(x for x, y in qs)
                    pos, _ = build_fewshot_pair_prompts(ex, random.Random(9000 + seed), n_reps=6)
                    hp = selected_hiddens(model, pos, layers, 24)
                    hp = {layer: h.view(4, 6, -1).mean(1) for layer, h in hp.items()}
                    h0 = selected_hiddens(model, [zs_prompt(x) for x, y in ex], layers, 4)
                    zl = selected_zlist(D, {layer: hp[layer] - h0[layer] for layer in layers})
                    code = solver.solve(zl)
                    fac = GateFactory(D, code, zl, clean)
                    pred, scores = {}, {}
                    for rule in ["z_only", "cass"] + rules + ([] if dev else ["restore"]):
                        if not dev:
                            mode = rules[0] if rule == "restore" else rule
                            compiled = build_contextual_operator(
                                D,
                                code,
                                zl,
                                clean,
                                hp,
                                h0,
                                rule=mode,
                                scale=scale,
                                restore_shared=(rule == "restore"),
                            )
                            if rule != "restore":
                                ops, ls = operator(fac, hp, h0, scale, rule)
                                assert ls == compiled.layers
                                for idx, expected, actual in zip(ls, ops, compiled.ops):
                                    probe = h0[idx].to(model.device)
                                    torch.testing.assert_close(
                                        actual(probe), expected(probe), atol=2e-5, rtol=1e-5
                                    )
                            pred[rule] = compiled.generate(model, [x for x, y in qs])
                        elif rule == "target_full" and scale == 1 and "target" in pred:
                            pred[rule] = pred["target"]
                        else:
                            ops, ls = operator(fac, hp, h0, scale, rule)
                            pred[rule] = generate(model, prompts, ops, ls, "prefill")
                        scores[rule] = accuracy(
                            pred[rule], [y for x, y in qs], case_sensitive=suite == "compound"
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
                    )
                    print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
                    print(
                        name,
                        seed,
                        [round(x, 3) for x in scores.values()],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
    print("DONE", key, phase, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(SETTINGS))
    parser.add_argument("stage", choices=["dev", "test"])
    args = parser.parse_args()
    run(args.model, args.stage)
