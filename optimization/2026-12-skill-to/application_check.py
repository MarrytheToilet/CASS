"""Transfer frozen contrast strengths to the existing 12 application checks."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
APPS = HERE.parent / "2026-12-cycle2"
PLAN = HERE / "contrast_plan.json"
ARMS = ("to", "identity", "mean", "skill", "mean_matched", "identity_matched", "mean_small")
ID = ["task", "suite", "seed"]


def tasks():
    sys.path.insert(0, str(APPS))
    from applications import tasks as suite_tasks
    from v2lib import demos, SEEDS

    for suite, name, task in suite_tasks():
        for seed in SEEDS:
            ex = demos(task, seed, 4)
            qs = task.eval_queries
            assert not {x for x, y in qs} & {x for x, y in ex}
            yield name, suite, seed, ex, qs


def metric(name, suite, pred, queries):
    from broader_tasks import score
    from cass.evaluate import accuracy

    labels = [y for x, y in queries]
    assert len(pred) == len(labels)
    if suite == "mapping":
        return accuracy(pred, labels, case_sensitive="letter" in name)
    return float(np.mean([score(name, p, y) for p, y in zip(pred, labels)]))


def run():
    import torch
    from bank import HookedLM, tensorize
    from cache import library_weights, V2, ALL_TASKS, LAYERS, load_null, make_dict, GramSolver
    from contrast import Prior, update, MODEL, predict
    from transfer_to import extract

    sys.path.insert(0, str(APPS))
    from transfer import null_signature

    torch.set_num_threads(2)
    best = json.loads(PLAN.read_text())["best"]
    stamp = hashlib.sha256(PLAN.read_bytes()).hexdigest()
    start = time.monotonic()
    lm = HookedLM(MODEL)
    prior = Prior(lm.device)
    G, _ = load_null(V2 / "llama_null3", ALL_TASKS, LAYERS)
    D = make_dict(G, LAYERS)
    solver = GramSolver(D)
    path = HERE / "applications.jsonl"
    done = set()
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            assert r["plan"] == stamp
            done.add((r["task"], r["seed"]))
    with path.open("a") as fp, torch.no_grad():
        for name, suite, seed, ex, qs in tasks():
            if (name, seed) in done:
                continue
            assert name not in D.task_names
            lm.model.set_attn_implementation("eager")
            circuit, pseudo, n = extract(lm, ex)
            lm.model.set_attn_implementation("sdpa")
            sig = {"null": null_signature(lm, ex, LAYERS, seed)}
            code = library_weights(D, solver, sig)
            prior.prepare(dict(task=name, operator=tensorize(circuit), **code))
            ops = {"to": prior.op}
            ops.update({m: update(prior, m, best[m]) for m in ("identity", "mean", "skill")})
            ops["mean_matched"] = update(prior, "mean", best["skill"])
            ops["identity_matched"] = update(prior, "identity", best["skill"])
            ops["mean_small"] = update(prior, "mean", 0.2)
            assert tuple(ops) == ARMS
            preds = {k: [] for k in ops}
            # Bound prefill memory on long reviews and passages.
            chunks = 8 if suite != "mapping" else 50
            for i in range(0, len(qs), chunks):
                out = predict(lm, ops, qs[i : i + chunks])
                for m, p in out.items():
                    preds[m].extend(p)
            scores = {m: metric(name, suite, p, qs) for m, p in preds.items()}
            row = dict(
                task=name,
                suite=suite,
                seed=seed,
                examples=ex,
                queries=qs,
                plan=stamp,
                pseudo=pseudo,
                valid=n,
                support=code["weights"],
                predictions=preds,
                acc=scores,
            )
            fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            done.add((name, seed))
            print(len(done), name, seed, round(time.monotonic() - start, 1))
    assert len(done) == 36
    print("DONE")


def verify(folder):
    import pandas as pd

    reference = {(n, g, s): (e, q) for n, g, s, e, q in tasks()}
    archive = APPS / "applications.jsonl"
    if archive.exists():
        snapshot = {
            tuple(r[k] for k in ID): r for r in map(json.loads, archive.read_text().splitlines())
        }
    data = []
    for r in map(json.loads, (folder / "applications.jsonl").read_text().splitlines()):
        name, suite, seed = key = tuple(r[k] for k in ID)
        ex, qs = reference.pop(key)
        assert r["examples"] == [list(z) for z in ex] and r["queries"] == [list(z) for z in qs]
        assert name not in r["support"] and 0 < r["valid"] <= 4 and len(r["pseudo"]) == 4
        if archive.exists():
            a = snapshot[key]
            assert a["queries"] == r["queries"] and a["demonstrations"] == r["examples"]
            assert set(a["support"]) == set(r["support"])
        assert r["plan"] == hashlib.sha256(PLAN.read_bytes()).hexdigest()
        assert tuple(r["predictions"]) == ARMS and tuple(r["acc"]) == ARMS
        for k, p in r["predictions"].items():
            assert r["acc"][k] == metric(name, suite, p, qs)
        data.append(dict(task=name, suite=suite, seed=seed, n=len(qs), **r["acc"]))
    assert not reference
    return pd.DataFrame(data).sort_values(ID).reset_index(drop=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", action="store_true")
    cli.add_argument("--verify", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "applications.csv")
    args = cli.parse_args()
    if args.run:
        run()
        return
    import pandas as pd

    if args.verify:
        df = verify(args.verify)
        if args.output.exists():
            pd.testing.assert_frame_equal(
                pd.read_csv(args.output), df, check_exact=False, atol=1e-12, rtol=1e-12
            )
        else:
            df.to_csv(args.output, index=False, mode="x")
    df = (
        pd.read_csv(args.output, float_precision="round_trip")
        .set_index(ID, verify_integrity=True)
        .sort_index()
    )
    reference = pd.read_csv(APPS / "applications.csv").set_index(ID).sort_index()
    assert len(df) == 36 and df.index.equals(reference.index)
    assert df[list(ARMS)].ge(0).all().all() and df[list(ARMS)].le(1).all().all()
    d = df[list(ARMS)].groupby(level=["suite", "task"]).mean()
    print(d.round(4).to_string())
    print(d.groupby(level="suite").mean().round(5).to_string())
    print("Queries per method", df.n.sum())


if __name__ == "__main__":
    main()
