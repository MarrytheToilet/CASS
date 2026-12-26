"""Locked standalone inference check on one further draw per nondevelopment task."""

import argparse
import json
import time
import torch
from bank import HERE, HookedLM, ALL_TASKS, get_task, tensorize
from transfer_to import accuracy, extract, demos, icl_prompt, generate, SUITES, DEV_TASKS
from replay import MODEL, predict, canonical
from chain_steer import SkillChain
from confidence import needs_search

SEED = 81
DEST = HERE / "chain_confirm.jsonl"


def tasks():
    for suite, names in SUITES:
        for n in names:
            if n not in DEV_TASKS:
                t = get_task(n)
                ex = demos(t, SEED, 4)
                assert not {x for x, y in ex} & {x for x, y in t.eval_queries}
                yield n, suite, ex, t.eval_queries


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    start = time.monotonic()
    done = set()
    if DEST.exists():
        done = {r["task"] for r in map(json.loads, DEST.read_text().splitlines())}
    last = "-"
    with DEST.open("a") as fp:
        for name, suite, ex, qs in tasks():
            if name in done:
                continue
            omit = name if name in ALL_TASKS else None
            if omit != last:
                runner = SkillChain(lm, exclude=omit)
                last = omit
            assert name not in runner.ops
            report = runner.fit(ex, SEED, guard=True)
            inputs = [x for x, y in qs]
            bare = [(x, "") for x in inputs]
            preds = {"chain": runner.generate(inputs)}
            if runner.path == "adaptive":
                preds["adaptive"] = preds["chain"]
            else:
                preds.update(predict(lm, {"adaptive": runner.direct}, bare))
            lm.model.set_attn_implementation("eager")
            try:
                circuit, pseudo, count = extract(lm, ex)
                to = canonical(tensorize(circuit)).to(lm.device)
            finally:
                lm.model.set_attn_implementation("sdpa")
            preds.update(predict(lm, {"to": to}, bare))
            preds["icl4"] = generate(lm, [icl_prompt(ex, x) for x in inputs])
            acc = {
                k: accuracy(ps, [y for x, y in qs], case_sensitive=suite == "compound")
                for k, ps in preds.items()
            }
            record = dict(
                task=name,
                suite=suite,
                seed=SEED,
                examples=ex,
                queries=qs,
                decision=report,
                pseudo=pseudo,
                count=count,
                predictions=preds,
                acc=acc,
            )
            fp.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            done.add(name)
            print(len(done), name, runner.path, round(time.monotonic() - start, 1))
    assert len(done) == 45
    print("DONE")


def report():
    import pandas as pd
    from chain_report import interval, normalize

    expected = {n: (g, ex, q) for n, g, ex, q in tasks()}
    old = {
        (r["task"], tuple(tuple(p) for p in r["examples"]))
        for split in ("test", "fresh")
        for r in map(json.loads, (HERE / f"clean_codes_{split}.jsonl").read_text().splitlines())
    }
    out = []
    for r in map(json.loads, DEST.read_text().splitlines()):
        name = r["task"]
        suite, ex, qs = expected.pop(name)
        assert (name, tuple(map(tuple, ex))) not in old
        assert r["seed"] == SEED and r["suite"] == suite
        assert r["examples"] == [list(p) for p in ex] and r["queries"] == [list(p) for p in qs]
        info = r["decision"]
        path = info["selected"]
        search = needs_search({"mode": "config", "loss": {"mean/config": info["loss"]}})
        assert name not in info["endpoint_candidates"] and name not in path.split("|")
        if not search:
            assert not info["candidates"] and path == "adaptive"
        if path == "adaptive":
            assert r["predictions"]["adaptive"] == r["predictions"]["chain"]
        else:
            assert path.split("|")[-1] in info["endpoint_candidates"]
        row = dict(
            task=name,
            suite=suite,
            seed=SEED,
            n=len(qs),
            search=int(search),
            candidates=info["candidates"],
            path=path,
        )
        for k, ps in r["predictions"].items():
            sensitive = suite == "compound"
            row[k] = accuracy(ps, [y for x, y in qs], case_sensitive=sensitive)
            assert row[k] == r["acc"][k]
            row["line_" + k] = sum(
                normalize(p, sensitive) == normalize(y, sensitive)
                for p, (_, y) in zip(ps, qs, strict=True)
            ) / len(qs)
        out.append(row)
    df = pd.DataFrame(out)
    assert not expected and len(df) == 45 and df.n.sum() == 2216
    df.to_csv(HERE / "chain_confirm.csv", index=False)
    cols = ["chain", "adaptive", "to", "icl4"]
    print(df.groupby("suite")[cols].mean(), df[cols].mean())
    print("searches", df.search.sum(), "two-step", df.path.str.contains("|", regex=False).sum())
    for k in cols[1:]:
        print(k, interval(df, "chain", k), interval(df, "line_chain", "line_" + k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    if p.parse_args().run:
        run()
    else:
        report()
