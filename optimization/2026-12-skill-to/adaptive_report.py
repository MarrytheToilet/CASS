"""Recompute the order and calibration comparisons with paired task intervals."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from report import HERE, ID, read, digest

PLAN = HERE / "adaptive_plan.json"
BASE = ["to", "previous", "gold", "ordered", "centered", "simple"]
SPLITS = ["dev", "test", "fresh"]


def arms():
    plan = json.loads(PLAN.read_text())
    task = plan["adaptive"]
    return BASE + [plan["fixed"], plan["feature"], task, task.replace("task/", "nodict/")]


def verify(folder, split):
    from adaptive import choose, CONFIG, select
    from ordered import batches
    from cache import samples
    from cass.evaluate import accuracy

    combos = list(batches())
    assert len(set(combos)) == 48 and len(combos) == 48
    for i in range(4):
        assert all(
            skip == i and set(order) == set(range(4)) - {i}
            for skip, order in combos[24 + 6 * i : 30 + 6 * i]
        )
    plan = json.loads(PLAN.read_text())
    dev = list(read(folder / "adaptive_dev.jsonl"))
    assert select(dev) == plan
    prior = {tuple(r[k] for k in ID): r for r in read(folder / (split + ".jsonl"))}
    ref = {(t, g, s): (ex, qs) for t, s, g, ex, qs in samples(split)}
    scores = []
    for r in read(folder / f"adaptive_{split}.jsonl"):
        task, suite, seed = key = tuple(r[k] for k in ID)
        ex, qs = ref.pop(key)
        assert not {x for x, y in ex} & {x for x, y in qs}
        assert r["examples"] == [list(p) for p in ex] == prior[key]["examples"]
        assert r["queries"] == [list(p) for p in qs] == prior[key]["queries"]
        assert r["support"] == prior[key]["support"] and task not in r["support"]
        assert r["plan"] == (None if split == "dev" else digest(PLAN))
        loss = r["loss"]
        assert list(loss) == [s + "/" + k for s in ("mean", "simple") for k in CONFIG]
        assert all(len(v) == 4 and all(np.isfinite(v)) and min(v) >= 0 for v in loss.values())
        assert np.allclose(loss["mean/base"], loss["simple/base"], atol=1e-5)
        assert np.allclose(loss["mean/bare"], loss["simple/bare"], atol=1e-5)
        modes = (
            ["all", "gain", "conservative"] if split == "dev" else [plan["adaptive"].split("/")[1]]
        )
        choice = {
            tag + "/" + m: choose(loss, s, m)
            for m in modes
            for tag, s in (("task", "mean"), ("nodict", "simple"))
        }
        assert choice == r["decisions"]
        assert (
            list(r["predictions"])
            == list(r["acc"])
            == (list(plan["scores"]) if split == "dev" else arms())
        )
        data = dict(task=task, suite=suite, seed=seed, n=len(qs))
        data.update({"choice_" + k: v for k, v in choice.items()})
        for col, ps in r["predictions"].items():
            assert len(ps) == len(qs)
            value = accuracy(ps, [y for _, y in qs], case_sensitive=suite == "compound")
            assert value == r["acc"][col]
            data[col] = value
            if split != "dev":

                def norm(y):
                    v = " ".join(y.strip().split("\n")[0].split())
                    return v if suite == "compound" else v.lower()

                data["line_" + col] = sum(norm(p) == norm(y) for p, (_, y) in zip(ps, qs)) / len(qs)
        scores.append(data)
    assert not ref
    print("Verified", split, len(scores))
    return pd.DataFrame(scores).sort_values(ID).reset_index(drop=True)


def report(df, parts):
    group = " + ".join(parts)
    ix = df.set_index(ID, verify_integrity=True).sort_index()
    old = pd.concat(pd.read_csv(HERE / f"{part}.csv") for part in parts).set_index(ID).sort_index()
    pd.testing.assert_series_equal(ix.n, old.n)
    assert len(df) == 135 * len(parts) and df.n.sum() == 6648 * len(parts)
    names = arms()
    fixed, feature, task, simple = names[-4:]
    print(group, dict(Counter(df["choice_" + task])))
    print(df.groupby("seed")[["to", "previous", fixed, task, simple]].mean().round(5).to_string())
    for prefix in ["", "line_"]:
        t = ix[[prefix + k for k in names]].groupby(level=["task", "suite"]).mean()
        t.columns = names
        assert len(t) == 45 and t.ge(0).all().all() and t.le(1).all().all()
        summary = t.groupby(level="suite").mean().T[["loto", "novel", "compound"]]
        summary["all"] = t.mean()
        print("Full first line" if prefix else "Original scorer")
        print(summary.round(5).to_string())
        draws = np.random.default_rng(20260927).integers(0, len(t), (50000, len(t)))
        values = []
        for a, b in (
            [(k, "to") for k in names[1:]]
            + [(task, k) for k in ["previous", "ordered", "centered", simple, fixed, feature]]
            + [
                ("ordered", "gold"),
                ("centered", "ordered"),
                ("centered", "simple"),
                (fixed, "previous"),
            ]
        ):
            d = 100 * (t[a] - t[b]).to_numpy()
            lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
            w = (d > 1e-9).sum()
            lost = (d < -1e-9).sum()
            values.append(
                dict(
                    method=a,
                    ref=b,
                    pp=d.mean(),
                    lo=lo,
                    hi=hi,
                    w=w,
                    tie=len(t) - w - lost,
                    lost=lost,
                    drop_best=(d.sum() - d.max()) / (len(t) - 1),
                )
            )
        print(pd.DataFrame(values).round(3).to_string(index=False))
        gain = ((t[task] - t.to) * 100).sort_values()
        print("Individual changes", gain.iloc[[0, 1, 2, -3, -2, -1]].round(3).to_dict())
        if not prefix and parts == ["test"]:
            # The archived papers use the same target tasks and demonstration draws,
            # but not the same generation batches as this experiment.
            prior = pd.read_csv(HERE.parent / "2026-11-round4" / "scores.csv")
            prior = prior[prior.dev == 0].set_index(ID, verify_integrity=True).sort_index()
            base = (
                pd.read_csv(HERE.parent / "2026-12-baselines" / "scores.csv")
                .set_index(ID, verify_integrity=True)
                .sort_index()
            )
            assert ix.index.equals(prior.index) and ix.index.equals(base.index)
            print("Archived comparisons, seeds 20-22")
            for name, values in [
                ("cass", prior.cass),
                ("to_loo", base.to_loo),
                ("icl4", prior.icl4),
            ]:
                v = values.groupby(level=["task", "suite"]).mean()
                d = (t[task] - v).to_numpy() * 100
                lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
                print(name, round(v.mean(), 5), f"{d.mean():+.3f} [{lo:.3f}, {hi:.3f}]")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=SPLITS + ["all"], default="all")
    cli.add_argument("--verify", type=Path)
    cli.add_argument("--output", type=Path, default=HERE)
    args = cli.parse_args()
    tables = []
    for split in SPLITS if args.split == "all" else [args.split]:
        p = args.output / f"adaptive_{split}.csv"
        if args.verify:
            df = verify(args.verify, split)
            if p.exists():
                pd.testing.assert_frame_equal(
                    pd.read_csv(p), df, check_exact=False, rtol=1e-12, atol=1e-12
                )
            else:
                df.to_csv(p, index=False, mode="x")
        else:
            df = pd.read_csv(p, float_precision="round_trip")
        if split == "dev":
            assert len(df) == 24
            assert all(
                np.isclose(df[k].mean(), a)
                for k, a in json.loads(PLAN.read_text())["scores"].items()
            )
        else:
            tables.append(df)
            report(df, [split])
    if len(tables) == 2:
        report(pd.concat(tables), ["test", "fresh"])


if __name__ == "__main__":
    main()
