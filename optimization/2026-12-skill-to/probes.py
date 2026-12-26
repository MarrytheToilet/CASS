"""Separate resource setting: four labeled target pairs + four unlabeled library inputs.

Use skill selection to choose additional *inputs*, never their labels. These
probes allow the complete four-example context during operator extraction.
"""

import argparse
import hashlib
import json
import random
import statistics
import time

import numpy as np
import torch

from bank import ALL_TASKS, HERE, HookedLM, core, CFG, get_task, tensorize
from cache import DRAWS, samples, path
from transfer_to import icl_prompt, generate, accuracy
from v2lib import SUITES
from replay import MODEL, canonical, predict, answer_nll

GRID = [(region, w) for region in ("all", "prompt", "template") for w in (0.25, 0.5, 1.0)]


def norm(x):
    return " ".join(x.lower().split())


def exclusions():
    # Offline exact-duplicate screening only. No evaluation labels or test
    # feature values are used to score, embed, rank or choose any probe.
    banned = set()
    for _, names in SUITES:
        for name in names:
            t = get_task(name)
            banned.update(norm(x) for x, _ in t.eval_queries + t.fewshot_pool)
    return banned


def library():
    banned = exclusions()
    pools = {}
    for name in ALL_TASKS:
        cases = [x for x, _ in get_task(name).dict_pool if norm(x) not in banned]
        assert len(set(map(norm, cases))) >= 4
        pools[name] = cases
    return pools


def pick(pool, row, method):
    names = [n for n in ALL_TASKS if n != row["task"]]
    key = f"probe-v1/{row['task']}/{row['seed']}"
    if method == "random" or (method == "skill" and not row["weights"]):
        choices = random.Random(key).sample(names, 4)
    elif method == "nearest":
        choices = [row["nearest"]] * 4
    else:
        active = sorted(row["weights"], key=lambda n: -row["weights"][n])
        cdf = np.cumsum([row["weights"][n] for n in active])
        choices = [active[np.searchsorted(cdf, (i + 0.5) / 4)] for i in range(4)]
    seen = set()
    xx = []
    for i, n in enumerate(choices):
        assert n in names
        rng = random.Random(f"{key}/{i}/{n}")
        available = [x for x in pool[n] if norm(x) not in seen]
        x = rng.choice(available)
        xx.append(x)
        seen.add(norm(x))
    return choices, xx


def make_operator(lm, ex, probes):
    # One cyclic order per input. Every example occupies every slot once.
    ctxs = [ex[j:] + ex[:j] for j in range(4)]
    prompts = [icl_prompt(ctx, x) for ctx, x in zip(ctxs, probes)]
    pred = generate(lm, prompts)
    raw = []
    lm.model.set_attn_implementation("eager")
    try:
        for ctx, x, out in zip(ctxs, probes, pred):
            label = out.split("\n", 1)[0] or out[:1]
            if not label:
                continue
            pairs = [dict(input=a, output=b) for a, b in ctx]
            r = core._extract_one_sample(
                lm.model, lm.tok, pairs, dict(input=x), label, CFG, keep_on_device=True
            )
            assert r is not None
            raw.append(r)
    finally:
        lm.model.set_attn_implementation("sdpa")
    if not raw:
        raise ValueError("No valid probe output")
    return canonical(tensorize(core._aggregate_circuits(raw, CFG))), pred


def mix(original, probe, region, w):
    end = {"all": 7, "prompt": 6, "template": 5}[region]
    op = original.clone()
    op[:, :end] = torch.lerp(original[:, :end], probe[:, :end], w)
    return op


def choose(rows):
    assert len(rows) == 24
    stats = {}
    for k in rows[0]["acc"]:
        stats[k] = [
            statistics.mean(r["acc"][k] for r in rows),
            statistics.mean(r["loss"][k] for r in rows),
        ]
    chosen = min(
        (k for k in stats if k != "to"), key=lambda k: (-round(stats[k][0], 10), stats[k][1])
    )
    return dict(choice=chosen, stats=stats)


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["dev", "test", "fresh"])
    cli.add_argument(
        "--first-draw", action="store_true", help="Pilot on the first evaluation draw only"
    )
    args = cli.parse_args()
    dev = args.split == "dev"
    assert not (dev and args.first_draw)
    plan = HERE / "probe_plan.json"
    if not dev:
        key = json.loads(plan.read_text())["choice"]
        region, w = key.split(":")
    pool = library()
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    start = time.monotonic()
    ledger = HERE / f"probe_{args.split}.jsonl"
    records = {}
    if ledger.exists():
        for item in map(json.loads, ledger.read_text().splitlines()):
            records[item["task"], item["seed"]] = item
    with ledger.open("a") as fp:
        for name, seed, group, ex, qs in samples(args.split):
            if args.first_draw and seed != DRAWS[args.split][0]:
                continue
            if (name, seed) in records:
                continue
            row = torch.load(path(MODEL, name, seed), weights_only=True)
            assert row["examples"] == ex and row["split"] == args.split
            op = canonical(row["operator"]).to(lm.device)
            arms = {"to": op}
            inputs = {}
            for method in ["skill"] if dev else ["skill", "nearest", "random"]:
                skills, xx = pick(pool, row, method)
                assert not set(map(norm, xx)) & {norm(t) for t, _ in ex + qs}
                probe, labels = make_operator(lm, ex, xx)
                inputs[method] = dict(skills=skills, inputs=xx, pseudo=labels)
                if dev:
                    for reg, a in GRID:
                        arms[f"{reg}:{a}"] = mix(op, probe, reg, a)
                else:
                    arms[method] = mix(op, probe, region, float(w))
            preds = predict(lm, arms, qs)
            scores = {
                k: accuracy(v, [y for x, y in qs], case_sensitive=group == "compound")
                for k, v in preds.items()
            }
            item = dict(
                task=name,
                seed=seed,
                suite=group,
                support=row["weights"],
                nearest=row["nearest"],
                probes=inputs,
                examples=ex,
                queries=qs,
                predictions=preds,
                acc=scores,
            )
            if dev:
                item["loss"] = answer_nll(lm, arms, qs)
            else:
                item["plan"] = hashlib.sha256(plan.read_bytes()).hexdigest()
            records[name, seed] = item
            fp.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            print(args.split, len(records), name, seed, round(time.monotonic() - start, 1))
    if dev:
        result = choose(list(records.values()))
        print(result)
        if plan.exists():
            assert json.loads(plan.read_text()) == result
        else:
            plan.write_text(json.dumps(result, indent=2) + "\n")
    else:
        assert len(records) == (45 if args.first_draw else 135)
    print("DONE")


if __name__ == "__main__":
    main()
