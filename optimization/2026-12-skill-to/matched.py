"""Paired audit at the same residual gain as the primary NLL comparison."""

import argparse
import hashlib
import json
import time

import torch
from bank import HERE, HookedLM
from cache import path, samples
from replay import MODEL, predict
from contrast import update, Prior
from transfer_to import accuracy

ARMS = ("to", "identity", "mean", "skill")


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("splits", nargs="+", choices=["test", "fresh"])
    args = cli.parse_args()
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    prior = Prior(lm.device)
    start = time.monotonic()
    plan = HERE / "plan.json"
    selection = json.loads(plan.read_text())["dev"]
    from methods import GRID

    winner = min((k for k in selection if k.split(":")[0] in GRID), key=lambda k: selection[k][1])
    assert winner == "contrast:0.2"
    strength = float(winner.split(":")[1])
    stamp = hashlib.sha256(plan.read_bytes()).hexdigest()
    for split in args.splits:
        ledger = HERE / f"matched_{split}.jsonl"
        done = set()
        if ledger.exists():
            for item in map(json.loads, ledger.read_text().splitlines()):
                assert item["plan"] == stamp and item["strength"] == strength
                done.add((item["task"], item["seed"]))
        with ledger.open("a") as fp:
            for name, seed, group, ex, qs in samples(split):
                if (name, seed) in done:
                    continue
                row = torch.load(path(MODEL, name, seed), weights_only=True)
                assert (row["task"], row["seed"], row["split"], row["examples"]) == (
                    name,
                    seed,
                    split,
                    ex,
                )
                prior.prepare(row)
                ops = {"to": prior.op}
                ops.update({k: update(prior, k, strength) for k in ARMS[1:]})
                preds = predict(lm, ops, qs)
                scores = {
                    k: accuracy(v, [y for x, y in qs], case_sensitive=group == "compound")
                    for k, v in preds.items()
                }
                r = dict(
                    task=name,
                    seed=seed,
                    suite=group,
                    support=row["weights"],
                    examples=ex,
                    queries=qs,
                    predictions=preds,
                    acc=scores,
                    strength=strength,
                    plan=stamp,
                )
                fp.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
                fp.flush()
                done.add((name, seed))
                print(split, len(done), name, seed, round(time.monotonic() - start, 1))
        assert len(done) == 135
    print("DONE")


if __name__ == "__main__":
    main()
