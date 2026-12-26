"""Reproduce or verify the paired TO transfer experiments (no GPU required)."""

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "2026-12-baselines"
ID = ["task", "suite", "seed"]
MAIN = (
    "to",
    "skill",
    "mean",
    "nearest",
    "free",
    "auto_pos",
    "combined",
    "sparse24",
    "mean24",
    "mean_pos",
    "nearest_pos",
    "nll",
    "nll_mean",
    "nll_pos",
    "template",
    "mean_combined",
)
FRESH = (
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
MODES = ["full", "template", "prompt", "no_content"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:
        for s in f:
            yield json.loads(s)


def check_plan(folder):
    from compare import select

    records = list(read(folder / "dev.jsonl"))
    plan = select(records)
    plan["dev_hash"] = digest(folder / "dev.jsonl")
    assert plan == json.loads((HERE / "plan.json").read_text())
    print("Frozen development settings", plan["selected"], plan["free"], plan["mask"])


def verified_records(folder, split):
    from cache import samples
    from cass.evaluate import accuracy

    prof = json.loads((HERE / "profile.json").read_text())
    inputs = {(n, s, k): (pairs, q) for n, k, s, pairs, q in samples(split)}
    archive = {}
    if split == "test" and (BASE / "retrieval.jsonl").exists():
        archive = {
            (r["task"], r["seed"]): r["support"]
            for r in read(BASE / "retrieval.jsonl")
            if r["config"] == "cass"
        }
    plan = digest(HERE / "plan.json")
    data = []
    for r in read(folder / (split + ".jsonl")):
        name, group, seed = key = tuple(r[k] for k in ID)
        ex, qs = inputs.pop(key)
        assert len(ex) == 4 and not {x for x, y in ex} & {x for x, y in qs}
        assert r["examples"] == [list(z) for z in ex] and r["queries"] == [list(z) for z in qs]
        assert r["nearest"] != name and r["nearest"] in prof
        assert name not in r["support"] and set(r["support"]) <= set(prof)
        assert 0 <= r["gate"] <= 1
        if archive:
            assert set(archive[name, seed]) == set(r["support"])
        if split != "dev":
            assert r["plan_hash"] == plan
            assert tuple(r["predictions"]) == (MAIN if split == "test" else FRESH)
        weights = r["support"] or {k: 1 / (len(prof) - (name in prof)) for k in prof if k != name}
        assert np.isclose(sum(weights.values()), 1)
        losses = {
            m: sum(w * prof[n][m] for n, w in weights.items()) for m in next(iter(prof.values()))
        }
        assert np.isclose(losses[r["position"]], min(losses[m] for m in MODES), atol=1e-6)
        assert sorted(r["bands"]) == list(range(8))
        b = [losses[f"omit_{j}"] for j in r["bands"]]
        assert all(a >= z - 1e-5 for a, z in zip(b, b[1:]))
        targets = [y for x, y in qs]
        for arm, preds in r["predictions"].items():
            assert len(preds) == len(qs) and all(isinstance(p, str) for p in preds)
            assert accuracy(preds, targets, group == "compound") == r["acc"][arm]
        data.append(
            dict(
                task=name,
                suite=group,
                seed=seed,
                n=len(qs),
                position=r["position"],
                nearest_task=r["nearest"],
                bands=" ".join(map(str, r["bands"][:6])),
                support=json.dumps(r["support"], sort_keys=True),
                **r["acc"],
            )
        )
    assert not inputs
    return pd.DataFrame(data).sort_values(ID).reset_index(drop=True)


def report(data, split):
    ref = pd.read_csv(BASE / "scores.csv", float_precision="round_trip").set_index(ID).sort_index()
    df = data.set_index(ID, verify_integrity=True).sort_index()
    assert len(df) == 135 and df.n.sum() == 6648
    seeds = [20, 21, 22] if split == "test" else [61, 62, 63]
    assert (df.groupby(level="task").size() == 3).all()
    assert set(df.index.get_level_values("seed")) == set(seeds)
    assert (
        df.groupby(level=["task", "suite"])
        .n.mean()
        .equals(ref.groupby(level=["task", "suite"]).n.mean())
    )
    if split == "test":
        assert ref.index.equals(df.index)
        delta = (df.to - ref.to_loo) * 100
        print(
            f"Same-draw batched TO minus Table 11 TO {delta.mean():+.3f} pp, cell MAE {delta.abs().mean():.3f}"
        )
    arms = MAIN if split == "test" else FRESH
    assert df[list(arms)].apply(lambda c: c.between(0, 1)).all().all()
    print("Positions", dict(Counter(df.position)))
    t = df[list(arms)].groupby(level=["task", "suite"]).mean()
    summary = t.groupby(level="suite").mean().T[["loto", "novel", "compound"]]
    summary["all"] = t.mean()
    print(summary.round(5).to_string())
    ix = np.random.default_rng(20260927).integers(0, len(t), (50000, len(t)))
    rows = []
    extra = [
        ("skill", "mean"),
        ("skill", "nearest"),
        ("skill", "free"),
        ("auto_pos", "mean_pos"),
        ("auto_pos", "nearest_pos"),
        ("combined", "auto_pos"),
        ("combined", "skill"),
        ("combined", "mean_combined"),
        ("sparse24", "mean24"),
        ("nll", "nll_mean"),
        ("nll_pos", "nll"),
        ("auto_pos", "template"),
    ]
    for m, b in [(m, "to") for m in arms if m != "to"] + extra:
        if not {m, b} <= set(t):
            continue
        d = (t[m] - t[b]).to_numpy() * 100
        lo, hi = np.percentile(d[ix].mean(1), [2.5, 97.5])
        w, lost = (d > 1e-9).sum(), (d < -1e-9).sum()
        rows.append(
            dict(
                method=m,
                reference=b,
                pp=d.mean(),
                lo=lo,
                hi=hi,
                w=w,
                tie=len(d) - w - lost,
                lost=lost,
                drop_best=(d.sum() - d.max()) / (len(d) - 1),
            )
        )
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    return summary, out


def pooled(data):
    """Six demonstration draws on the same targets, resampled as 45 clusters."""
    arms = ["to", "skill", "nll", "nll_mean"]
    assert data.set_index(ID, verify_integrity=True).groupby(level="task").size().eq(6).all()
    print("Shared tasks, six draws each")
    print(data.groupby("seed")[arms].mean().round(5).to_string())
    table = data.groupby(["task", "suite"])[arms].mean()
    assert len(table) == 45
    print(table.groupby(level="suite").mean().round(5).to_string())
    print("All", table.mean().round(6).to_dict())
    ix = np.random.default_rng(20260927).integers(0, len(table), (50000, len(table)))
    for method, reference in [("nll_mean", "to"), ("nll", "to"), ("nll_mean", "nll")]:
        diff = (table[method] - table[reference]) * 100
        lo, hi = np.percentile(diff.to_numpy()[ix].mean(1), [2.5, 97.5])
        wins, losses = (diff > 1e-9).sum(), (diff < -1e-9).sum()
        print(
            method,
            "minus",
            reference,
            f"{diff.mean():+.3f} [{lo:.3f}, {hi:.3f}]",
            "wins/ties/losses",
            wins,
            len(diff) - wins - losses,
            losses,
            "omit largest",
            round((diff.sum() - diff.max()) / (len(diff) - 1), 3),
        )
        print(diff.sort_values().iloc[[0, 1, 2, -3, -2, -1]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", type=Path, help="Folder with raw JSONL ledgers")
    ap.add_argument("--split", choices=["dev", "test", "fresh", "all"], default="all")
    ap.add_argument("--output", type=Path, default=HERE, help="Numeric snapshot directory")
    args = ap.parse_args()
    if args.verify:
        check_plan(args.verify)
    evaluations = []
    for split in ["dev", "test", "fresh"] if args.split == "all" else [args.split]:
        path = args.output / (split + ".csv")
        print(split)
        if args.verify:
            df = verified_records(args.verify, split)
            if path.exists():
                pd.testing.assert_frame_equal(
                    pd.read_csv(path), df, check_exact=False, rtol=1e-12, atol=1e-12
                )
            else:
                df.to_csv(path, index=False, mode="x")
        else:
            df = pd.read_csv(path, float_precision="round_trip")
        if split == "dev":
            plan = json.loads((HERE / "plan.json").read_text())
            for c, (m, _) in plan["dev"].items():
                assert np.isclose(df[c].mean(), m)
            print("Selected", plan["selected"], plan["free"], plan["mask"])
        else:
            report(df, split)
            evaluations.append(df)
    if len(evaluations) == 2:
        pooled(pd.concat(evaluations))


if __name__ == "__main__":
    main()
