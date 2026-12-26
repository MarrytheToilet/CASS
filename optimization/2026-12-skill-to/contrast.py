"""Follow-up on the development NLL boundary optimum. Keep a no-library control."""

import argparse
import hashlib
import json
import statistics
import time

import torch

from bank import HERE, HookedLM
from cache import samples, path
from methods import Prior, clipped
from replay import MODEL, identity, predict, answer_nll
from transfer_to import accuracy

SCALE = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
ORIGINS = ("identity", "mean", "skill")


def tune(rows):
    assert len(rows) == 24
    losses = {
        m: [statistics.mean(r["loss"][f"{m}:{a}"] for r in rows) for a in SCALE] for m in ORIGINS
    }
    best = {m: SCALE[min(range(len(SCALE)), key=v.__getitem__)] for m, v in losses.items()}
    return dict(loss=losses, grid=list(SCALE), best=best)


def update(prior, mode, gain):
    # Same affine extrapolation at all slots. For the identity operator
    # this is precisely a scalar gain on the TO residual before clipping.
    if mode == "identity":
        x = prior.op
        return clipped(x + gain * (x - identity(x)))
    return prior.apply("contrast", gain, mode)


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["dev", "fresh", "test"])
    args = cli.parse_args()
    dev = args.split == "dev"
    plan = HERE / "contrast_plan.json"
    if not dev:
        best = json.loads(plan.read_text())["best"]
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    prior = Prior(lm.device)
    start = time.monotonic()
    ledger = HERE / f"contrast_{args.split}.jsonl"
    records = {}
    if ledger.exists():
        for item in map(json.loads, ledger.read_text().splitlines()):
            records[item["task"], item["seed"]] = item
    with ledger.open("a") as fp:
        for name, seed, group, ex, qs in samples(args.split):
            if (name, seed) in records:
                continue
            file = path(MODEL, name, seed)
            deadline = time.monotonic() + 240
            while not file.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(file)
                time.sleep(2)
            row = torch.load(file, weights_only=True)
            assert row["examples"] == ex and row["split"] == args.split
            prior.prepare(row)
            item = dict(
                task=name, seed=seed, suite=group, support=row["weights"], examples=ex, queries=qs
            )
            if dev:
                arms = {f"{m}:{a}": update(prior, m, a) for m in ORIGINS for a in SCALE}
                item["loss"] = answer_nll(lm, arms, qs)
            else:
                arms = {"to": prior.op}
                arms.update({m: update(prior, m, best[m]) for m in ORIGINS})
                arms["mean_matched"] = update(prior, "mean", best["skill"])
                arms["identity_matched"] = update(prior, "identity", best["skill"])
                preds = predict(lm, arms, qs)
                scores = {
                    k: accuracy(v, [y for x, y in qs], case_sensitive=group == "compound")
                    for k, v in preds.items()
                }
                item.update(
                    predictions=preds,
                    acc=scores,
                    plan=hashlib.sha256(plan.read_bytes()).hexdigest(),
                )
            records[name, seed] = item
            fp.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            print(args.split, len(records), name, seed, round(time.monotonic() - start, 1))
    if dev:
        result = tune(list(records.values()))
        print(result)
        if plan.exists():
            assert json.loads(plan.read_text()) == result
        else:
            plan.write_text(json.dumps(result, indent=2) + "\n")
    else:
        assert len(records) == 135
    print("DONE")


if __name__ == "__main__":
    main()
