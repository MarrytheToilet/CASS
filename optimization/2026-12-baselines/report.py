"""Verify saved generations or reproduce paired comparisons from numeric scores."""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "2026-11-round4"
SINGLE = ("tv", "fv", "conceptor")
COLS = ("cass", "z_only", "cos1", "cos5", "to_loo", "to_last", "icv_all") + SINGLE
INDEX = ["task", "seed", "suite"]
SUITES = ("loto", "novel", "compound")
SEEDS = (20, 21, 22)
GRID = (0.01, 0.03, 0.05, 0.1, 0.2, 0.3)


def read(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def literal_accuracy(row):
    """Rescore the entire first line under the same case rule as Table 11."""
    def normalized(s):
        line = " ".join(s.strip().split("\n")[0].split())
        return line if row["suite"] == "compound" else line.lower()

    return np.mean([normalized(y) != "" and normalized(p) == normalized(y)
                    for p, (_, y) in zip(row["predictions"], row["queries"])])


def raw_scores(folder):
    sys.path.insert(0, str(HERE.parent / "2026-11-v2"))
    from v2lib import get_task, demos, accuracy, DEV_TASKS
    from common import dev_split
    by_cell = {}
    dev = {}
    pending = []
    frozen = json.loads((folder / "single_layer_dev.json").read_text())
    effects = np.array(frozen["aie"])
    assert effects.shape == (32, 32) and np.isfinite(effects).all()
    heads = np.array(frozen["heads"])
    assert heads.shape == (10, 2) and np.all((heads >= 0) & (heads < 32))
    assert len(np.unique(heads, axis=0)) == 10
    assert np.array_equal(np.sort(effects[tuple(heads.T)]), np.sort(effects.ravel())[-10:])
    for cfg in SINGLE:
        losses = frozen["layer_nll"][cfg]
        assert len(losses) == 32 and np.isfinite(losses).all()
        assert frozen["layers"][cfg] == 1 + np.argmin(losses)
    print("Frozen layers:", frozen["layers"])
    archive = R4 / "llama_confirm.jsonl"
    names = {"full_L12-16_g1.5": "cass", "zonly_L12-16_g1.5": "z_only"}
    references = {}
    if archive.exists():
        references = {(r["task"], r["seed"], names[r["config"]]): r for r in read(archive)
                      if r["config"] in names}
    labels, strict = {}, {}
    for f, allowed in (("retrieval", COLS[:4]), ("to_loo", ("to_loo",)), ("to_last", ("to_last",)),
                       ("icv_all", ("icv_all",)), ("single_layer", SINGLE)):
        for r in read(folder / (f + ".jsonl")):
            name, seed, group = key = tuple(r[k] for k in INDEX)
            cfg = r["config"]
            assert cfg in allowed
            if group == "dev":
                assert name in DEV_TASKS and seed in (10, 11) and cfg == "icv_all"
                pairs, queries = dev_split(get_task(name), seed)
                dkey = (name, seed, r["strength"])
                assert dkey not in dev and dkey[2] in GRID
                dev[dkey] = r["acc"]
            else:
                assert name not in DEV_TASKS and group in SUITES and seed in SEEDS
                if key not in by_cell:
                    t = get_task(name)
                    by_cell[key] = demos(t, seed, 4), t.eval_queries, {}
                pairs, queries, scores = by_cell[key]
                assert cfg not in scores
                scores[cfg] = r["acc"]
                strict.setdefault(key, {})[cfg] = literal_accuracy(r)
                if archive.exists() and cfg in names.values():
                    old = references[name, seed, cfg]
                    for field in ("predictions", "queries", "support"):
                        assert old[field] == r[field]
                if cfg == "icv_all":
                    pending.append(r["strength"])
                if cfg in SINGLE:
                    assert r["layer"] == frozen["layers"][cfg]
                if cfg == "to_loo":
                    scores["folds"] = r["used"]
                    assert len(r["pseudo"]) == 4 and r["used"] == sum(bool(y) for y in r["pseudo"])
                    labels[key] = r["pseudo"]
                if cfg == "to_last":
                    assert r["used"] == scores["folds"] and labels[key] == r["pseudo"]
                    assert r["inactive"] == 0
                if cfg.startswith("cos"):
                    assert len(set(r["support"])) == int(cfg[-1])
                assert name not in r.get("support", [])
            if "examples" in r:
                assert r["examples"] == [list(p) for p in pairs]
            assert r["queries"] == [list(q) for q in queries]
            assert len(r["predictions"]) == len(queries)
            assert not set(x for x,y in pairs).intersection(x for x,y in queries)
            assert r["acc"] == accuracy(r["predictions"], [y for _,y in queries], group == "compound")
    means = {v:np.mean([dev[name,seed,v] for name in DEV_TASKS for seed in (10,11)]) for v in GRID}
    assert len(dev) == 144 and len(pending) == 135 and set(pending) == {max(means, key=means.get)}
    print("ICV dev means:", means)
    assert len(by_cell) == 135
    literal = pd.DataFrame.from_dict(strict, orient="index")[list(COLS)]
    assert literal.shape == (135, 10) and literal.notna().all().all()
    print("Literal first-line means:", literal.groupby(level=0).mean().mean().round(4).to_dict())
    if archive.exists():
        print("Matched all 270 CASS and z-only cells against Round 4 generations and supports.")
    return pd.DataFrame([dict(zip(INDEX, key), n=len(q), strength=pending[0], **s)
                         for key, (_,q,s) in by_cell.items()]).sort_values(INDEX)


def report(df):
    ref = pd.read_csv(R4 / "scores.csv", float_precision="round_trip")
    ref = ref[ref.dev == 0].set_index(INDEX, verify_integrity=True).sort_index()
    fresh = df.set_index(INDEX, verify_integrity=True).sort_index()
    assert fresh.index.equals(ref.index)
    assert fresh.folds.eq(4).all()
    assert fresh[list(COLS)].apply(lambda x: x.between(0,1)).all().all()
    print("TO folds:", dict(Counter(fresh.folds)), "ICV:", fresh.strength.unique())
    for m in ("cass", "z_only"):
        np.testing.assert_allclose(fresh[m], ref[m], atol=1e-12, rtol=0)
        print(m, "rerun vs original max abs delta", abs(fresh[m]-ref[m]).max())
    tasks = fresh.groupby(["task","suite"]).mean(numeric_only=True)
    assert len(tasks) == 45 and tasks.groupby(level="suite").size().to_dict() == dict(zip(SUITES,[20,15,10]))
    print("queries per draw:", int(tasks.n.sum()))
    order = np.random.default_rng(20260927).integers(0, len(tasks), (50000,len(tasks)))
    for m in COLS:
        delta = 100*(tasks.cass-tasks[m]).to_numpy()
        ci = np.percentile(delta[order].mean(1),[2.5,97.5])
        means = [tasks.xs(s,level="suite")[m].mean() for s in SUITES] + [tasks[m].mean()]
        print(f"{m:9s}", " ".join(f"{v:.4f}" for v in means),
              f"{delta.mean():+.2f} [{ci[0]:.2f}, {ci[1]:.2f}]",
              "W/T/L", (delta>1e-8).sum(), (abs(delta)<=1e-8).sum(), (delta< -1e-8).sum())
    for a, b in (("to_loo", "to_last"), ("cos1", "z_only"), ("cos1", "cos5")):
        diff = 100*(tasks[a]-tasks[b]).to_numpy()
        lo, hi = np.percentile(diff[order].mean(1), [2.5, 97.5])
        print(f"{a} minus {b}: {diff.mean():+.2f} [{lo:.2f}, {hi:.2f}]")


def timings(folder, csv):
    methods = ("cass", "to_last", "to_loo")
    if folder:
        prompts = {r["task"]: [x for x, y in r["queries"][:2]]
                   for r in read(folder/"to_loo.jsonl") if r["seed"] == 20}
        data = []
        for row in read(folder/"timings.jsonl"):
            reqs = row["requests"]
            assert row["seed"] == 20 and [v["x"] for v in reqs] == prompts.pop(row["task"])
            for i, v in enumerate(reqs):
                assert sorted(v["order"]) == sorted(v["millis"]) == sorted(methods)
                data.append(dict(task=row["task"], query=i, tokens=v["n"], gpu=row["gpu"],
                                 order=" ".join(v["order"]), **v["millis"]))
        assert not prompts
        df = pd.DataFrame(data)
        if csv.exists():
            pd.testing.assert_frame_equal(df, pd.read_csv(csv), check_exact=False, atol=1e-12, rtol=1e-12)
        else:
            df.to_csv(csv, index=False, mode="x")
    else:
        df = pd.read_csv(csv)
    assert len(df) == 90 and df.gpu.nunique()==1 and df.groupby("task").size().eq(2).all()
    assert df[list(methods)].gt(0).all().all()
    print(df.gpu.iloc[0], "batch 1, eight generated tokens, milliseconds")
    print(df[list(methods)].quantile([.25,.50,.75]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", type=Path, help="Directory with the JSONL ledgers and single_layer_dev.json")
    ap.add_argument("--timing", action="store_true", help="Also process latency measurements")
    ap.add_argument("--csv", type=Path, default=HERE / "scores.csv")
    args = ap.parse_args()
    if args.verify:
        data = raw_scores(args.verify)
        report(data)
        if args.csv.exists():
            pd.testing.assert_frame_equal(data.reset_index(drop=True),pd.read_csv(args.csv),check_exact=False,
                                          rtol=1e-12,atol=1e-12)
        else:
            data.to_csv(args.csv, index=False, mode="x")
    else:
        report(pd.read_csv(args.csv, float_precision="round_trip"))
    if args.timing:
        timings(args.verify, args.csv.with_name("timings.csv"))
