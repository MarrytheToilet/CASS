"""Post-hoc controlled order experiment. No path selection or score feedback."""

import argparse
import json
import time
import torch
from bank import HERE, HookedLM, get_task
from chain_extra import pairs
from v2lib import COMPOUND_REGISTRY
from chain import serve
from clean_codes import load_bank
from replay import MODEL


def groups():
    for name, (a, b) in COMPOUND_REGISTRY.items():
        yield name, "compound", a, b, get_task(name).eval_queries
    for name, seed, _, qs in pairs():
        if seed == 71:
            yield name, "extra", *name.split("+"), qs


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    bank = load_bank(lm.device)[10]
    target = HERE / "chain_order.jsonl"
    start = time.monotonic()
    done = set()
    if target.exists():
        done = {r["task"] for r in map(json.loads, target.read_text().splitlines())}
    with target.open("a") as fp:
        for task, suite, a, b, qs in groups():
            if task in done:
                continue
            pred = serve(lm, bank, [a + "|" + b, b + "|" + a], {}, [(x, "") for x, y in qs])
            fp.write(
                json.dumps(
                    dict(task=task, suite=suite, queries=qs, predictions=pred), ensure_ascii=False
                )
                + "\n"
            )
            fp.flush()
            done.add(task)
            print(len(done), task, round(time.monotonic() - start, 1))
    assert len(done) == 22
    print("DONE")


def report():
    import pandas as pd
    from cass.evaluate import accuracy
    from cass.compound import _load_pairs
    from chain_report import interval

    expected = {n: (suite, a, b, qs) for n, suite, a, b, qs in groups()}
    out = []
    for r in map(json.loads, (HERE / "chain_order.jsonl").read_text().splitlines()):
        n = r["task"]
        suite, a, b, qs = expected.pop(n)
        assert suite == r["suite"] and [list(x) for x in qs] == r["queries"]
        truth = _load_pairs(a)
        labels = [y for x, y in qs]
        pred = r["predictions"]
        assert all(len(ps) == len(qs) for ps in pred.values())
        data = dict(task=n, suite=suite, n=len(qs))
        data["intermediate"] = accuracy(pred[a], [truth[x] for x, y in qs], case_sensitive=True)
        for col, k in [
            ("ordered", a + "|" + b),
            ("reverse", b + "|" + a),
            ("first", a),
            ("second", b),
        ]:
            data[col] = accuracy(pred[k], labels, case_sensitive=True)
        out.append(data)
    assert not expected
    d = pd.DataFrame(out)
    d.to_csv(HERE / "chain_order.csv", index=False)
    print(d.groupby("suite").mean(numeric_only=True))
    for name, g in d.groupby("suite"):
        print(name, interval(g, "ordered", "reverse"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    if p.parse_args().run:
        run()
    else:
        report()
