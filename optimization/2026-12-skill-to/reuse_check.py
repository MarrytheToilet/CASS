"""Check causal prefix reuse against the fully separate four-fold extraction."""

import argparse
import json
import time
import torch

from bank import HookedLM, HERE
from cache import samples
from ordered import extract, encode, prefix_indices, getpath
from adaptive import fold_scores, choose, transform
from replay import MODEL, predict
from steer import get_mean

PATH = HERE / "reuse_audit.json"


@torch.no_grad()
def run():
    lm = HookedLM(MODEL)
    torch.set_num_threads(2)
    fm = get_mean(lm.device)
    rows = []
    start = time.monotonic()
    for split, seed in [("test", 20), ("fresh", 61)]:
        with (HERE / f"adaptive_{split}.jsonl").open() as fp:
            logged = {
                (r["task"], r["seed"]): r
                for line in fp
                if line.endswith("\n")
                for r in [json.loads(line)]
            }
        for task, key, suite, ex, qs in samples(split):
            if key != seed:
                continue
            old = torch.load(getpath(task, key), map_location=lm.device, weights_only=True)
            assert old["examples"] == ex and old["task"] == task
            used = prefix_indices(encode(lm, ex)) is not None
            lm.model.set_attn_implementation("eager")
            new = extract(lm, ex, reuse=True)
            lm.model.set_attn_implementation("sdpa")
            a = float((old["full"] - new["full"]).abs().max())
            b = float((old["fold"] - new["fold"]).abs().max())
            if suite == "loto":
                ref = get_mean(lm.device, exclude=task)
            else:
                ref = fm
            target = logged.get((task, key))
            if target is None:
                base = fold_scores(lm, old["fold"], ref, ex)
                code = choose(base, "mean", "all")
            else:
                code = target["decisions"]["task/all"]
            fast = choose(fold_scores(lm, new["fold"], ref, ex), "mean", "all")
            before = transform(old["full"], ref, code)
            after = transform(new["full"], ref, fast)
            same = torch.equal(before, after)
            pred = predict(lm, {"old": before, "fast": after}, qs[:4])
            rows.append(
                dict(
                    task=task,
                    seed=key,
                    reused=used,
                    full_max=a,
                    fold_max=b,
                    old=code,
                    fast=fast,
                    equal=same,
                    n=4,
                    same_answer=sum(x == y for x, y in zip(pred["old"], pred["fast"])),
                )
            )
            print(len(rows), task, key, code, fast, a, b, round(time.monotonic() - start, 1))
    assert len(rows) == 90
    PATH.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", action="store_true")
    if cli.parse_args().run:
        run()
    rows = json.loads(PATH.read_text())
    keys = {
        (t, s)
        for split, seed in [("test", 20), ("fresh", 61)]
        for t, s, *_ in samples(split)
        if s == seed
    }
    assert len(keys) == len(rows) == 90 and keys == {(r["task"], r["seed"]) for r in rows}
    print(
        len(rows),
        sum(r["reused"] for r in rows),
        sum(r["equal"] for r in rows),
        sum(r["old"] == r["fast"] for r in rows),
        sum(r["same_answer"] for r in rows),
        sum(r["n"] for r in rows),
    )
    print("Max difference", max(r["full_max"] for r in rows), max(r["fold_max"] for r in rows))
    print("DONE")


if __name__ == "__main__":
    main()
