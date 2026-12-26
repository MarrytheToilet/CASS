"""Transfer to twelve further ordered pairs. String operations generate labels only."""

import json
import time
import hashlib
import torch
from bank import HERE, HookedLM, ALL_TASKS, get_task, tensorize
from cache import LAYERS, load_null, make_dict, GramSolver
from clean_bank import CLEAN
from clean_codes import load_bank, mean_operator, shortlist
from v2lib import extract_k, demos, COMPOUND_REGISTRY
from ordered import extract as estimate
from transfer_to import icl_prompt, generate, accuracy, extract as upstream
from replay import MODEL, identity, canonical
from adaptive import fold_scores, choose, transform
from chain import probe, routes, serve

PLAN = HERE / "chain_plan.json"


def pairs():
    # No test-derived example selection, balancing, or filtering by accuracy.
    plan = json.loads(PLAN.read_text())
    labels = {
        "capitalize": lambda y: y[:1].upper() + y[1:],
        "capitalize-first-letter": lambda y: y[0].upper(),
        "lowercase-first-letter": lambda y: y[0].lower(),
        "capitalize-last-letter": lambda y: y[-1].upper(),
        "word-length": lambda y: str(len(y)),
    }
    for base, end in plan["extra_tasks"].items():
        task = base + "+" + end
        assert task not in COMPOUND_REGISTRY
        t = get_task(base)

        def apply(seq):
            return [(x, labels[end](y)) for x, y in seq]

        for seed in plan["extra_draws"]:
            ex = apply(demos(t, seed, 4))
            qs = apply(t.eval_queries)
            assert len(ex) == 4 and not {x for x, y in ex} & {x for x, y in qs}
            yield task, seed, ex, qs


def adapt(lm, ex, seed, D, solver, mu, ops):
    info = shortlist(D, solver, extract_k(lm, ex, LAYERS, seed), seed)
    lm.model.set_attn_implementation("eager")
    try:
        circuit, pseudo, count = upstream(lm, ex)
        op = canonical(tensorize(circuit)).to(lm.device)
        data = estimate(lm, ex)
    finally:
        lm.model.set_attn_implementation("sdpa")
    loss = fold_scores(lm, data["fold"], mu, ex)
    mode = choose(loss, "mean", "all")
    basic = choose(loss, "simple", "all")
    info.update(mode=mode, basic=basic, loss=loss, pseudo=pseudo, count=count)
    t = data["full"]
    direct = {
        "adaptive": transform(t, mu, mode),
        "nodict": transform(t, identity(t), basic),
        "to": op,
    }
    ends = [n for n in ops if any(n in info[k] for k in ("skill", "cosine", "wrong"))]
    scores, mid = probe(lm, ops, ends, ex)
    choices = routes(scores, info)
    return info, direct, scores, mid, choices


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    G, _ = load_null(CLEAN, ALL_TASKS, LAYERS)
    D = make_dict(G, LAYERS)
    solver = GramSolver(D)
    bank = load_bank(lm.device)
    mu = mean_operator(bank, ALL_TASKS)
    start = time.monotonic()
    dest = HERE / "chain_extra.jsonl"
    stamp = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    done = set()
    if dest.exists():
        for r in map(json.loads, dest.read_text().splitlines()):
            assert r["plan"] == stamp
            done.add((r["task"], r["seed"]))
    with dest.open("a") as fp:
        for name, seed, ex, qs in pairs():
            if (name, seed) in done:
                continue
            info, direct, scores, mid, choices = adapt(lm, ex, seed, D, solver, mu, bank[10])
            pred = serve(lm, bank[10], list(choices.values()), direct, [(x, "") for x, _ in qs])
            pred["icl4"] = generate(lm, [icl_prompt(ex, x) for x, y in qs])
            keys = {**{k: k for k in direct}, "icl4": "icl4", **choices}
            acc = {
                k: accuracy(pred[p], [y for x, y in qs], case_sensitive=True)
                for k, p in keys.items()
            }
            item = dict(
                task=name,
                seed=seed,
                suite="extra",
                plan=stamp,
                examples=ex,
                queries=qs,
                info=info,
                scores=scores,
                intermediates=mid,
                choices=choices,
                predictions=pred,
                acc=acc,
            )
            fp.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            done.add((name, seed))
            print(len(done), name, seed, choices["skill/wide"], round(time.monotonic() - start, 2))
    assert len(done) == 36
    print("DONE")


if __name__ == "__main__":
    main()
