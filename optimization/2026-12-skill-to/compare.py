"""Select TO corrections on the frozen development split and evaluate them."""

import argparse
import hashlib
import json
import statistics
import time

import torch

from bank import HERE, HookedLM
from cache import samples, path
from transfer_to import accuracy
from replay import MODEL, predict, answer_nll
from methods import Prior, GRID, GATES, FREE


def select(rows):
    assert len(rows) == 24 and len({r["task"] for r in rows}) == 12
    candidates = [f"{m}:{a}" for m, grid in GRID.items() for a in grid]
    adjust = [f"free:{a}" for a in FREE]
    masks = {"full": "to", "source": "source", "template": "template"}
    stats = {}
    for key in rows[0]["acc"]:
        stats[key] = [
            statistics.mean(r["acc"][key] for r in rows),
            statistics.mean(r["loss"][key] for r in rows),
        ]

    def rank(k):
        a, loss = stats[k]
        return (-round(a, 10), loss)

    chosen = min(candidates, key=rank)
    free = min(adjust, key=rank)
    mode = min(GATES, key=lambda m: rank(masks[m]))
    return dict(selected=chosen, free=free, mask=mode, dev=stats)


def signature(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["dev", "test", "fresh"])
    args = p.parse_args()
    torch.set_num_threads(2)
    dev = args.split == "dev"
    plan_path = HERE / "plan.json"
    if not dev:
        plan = json.loads(plan_path.read_text())
        assert plan["dev_hash"] == signature(HERE / "dev.jsonl")
        print("Frozen settings", plan["selected"], plan["free"], plan["mask"])
    ledger = HERE / (args.split + ".jsonl")
    results = {}
    if ledger.exists():
        for row in map(json.loads, ledger.read_text().splitlines()):
            k = (row["task"], row["seed"])
            assert k not in results
            if not dev:
                assert signature(plan_path) == row["plan_hash"]
            results[k] = row
    lm = HookedLM(MODEL)
    prior = Prior(lm.device)
    start = time.monotonic()
    with ledger.open("a") as output:
        for name, seed, suite, ex, queries in samples(args.split):
            if (name, seed) in results:
                continue
            f = path(MODEL, name, seed)
            deadline = time.monotonic() + 180
            while not f.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f)
                time.sleep(1)
            row = torch.load(f, weights_only=True)
            assert (row["split"], row["task"], row["seed"], row["examples"]) == (
                args.split,
                name,
                seed,
                ex,
            )
            prior.prepare(row)
            arms = prior.dev() if dev else prior.test(plan)
            if args.split == "fresh":
                keys = (
                    "to",
                    "skill",
                    "mean",
                    "auto_pos",
                    "combined",
                    "mean_pos",
                    "nearest_pos",
                    "nll",
                    "nll_mean",
                )
                arms = {k: arms[k] for k in keys}
            preds = predict(lm, arms, queries)
            scores = {
                k: accuracy(v, [y for x, y in queries], case_sensitive=suite == "compound")
                for k, v in preds.items()
            }
            record = dict(
                task=name,
                seed=seed,
                suite=suite,
                examples=ex,
                queries=queries,
                support=row["weights"],
                nearest=row["nearest"],
                gate=row["gate"],
                position=prior.mode,
                bands=prior.base["skill"][3],
                predictions=preds,
                acc=scores,
            )
            if dev:
                record["loss"] = answer_nll(lm, arms, queries)
            else:
                record["plan_hash"] = signature(plan_path)
            results[name, seed] = record
            output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            print(args.split, len(results), name, seed, round(time.monotonic() - start, 1))
    if dev:
        plan = select(list(results.values()))
        plan["dev_hash"] = signature(ledger)
        if plan_path.exists():
            assert plan == json.loads(plan_path.read_text())
        else:
            plan_path.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        for k, (a, loss) in plan["dev"].items():
            print(k, round(a, 4), round(loss, 4))
        print("Selected", plan["selected"], plan["free"], plan["mask"])
    else:
        assert len(results) == 135
    print("DONE")


if __name__ == "__main__":
    main()
