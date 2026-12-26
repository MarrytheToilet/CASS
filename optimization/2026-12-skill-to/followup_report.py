"""Validate and summarize the follow-ups. No GPU or model is needed."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

from report import HERE, ID, digest, read

ARMS = {
    "matched": ("to", "identity", "mean", "skill"),
    "contrast": ("to", "identity", "mean", "skill", "mean_matched", "identity_matched"),
    "probe": ("to", "skill", "nearest", "random"),
    "early": ("cass", "fixed", "nearest", "skill", "skill_z", "both", "raw", "replace"),
}
SPLITS = ["contrast_fresh", "probe_test", "early_test", "matched_test", "matched_fresh"]
EXTRA = {
    "matched": [("mean", "identity"), ("skill", "identity"), ("mean", "skill")],
    "contrast": [
        ("mean", "identity"),
        ("skill", "mean"),
        ("skill", "mean_matched"),
        ("skill", "identity_matched"),
        ("mean_matched", "identity_matched"),
    ],
    "probe": [("skill", "nearest"), ("skill", "random")],
    "early": [
        ("skill", "fixed"),
        ("skill", "nearest"),
        ("skill", "skill_z"),
        ("skill", "raw"),
        ("skill", "replace"),
    ],
}


def verify(folder, study, split):
    from cache import samples
    from cass.evaluate import accuracy
    from contrast import tune
    from probes import library, pick, choose as probe_choice, norm
    from early import settings, choose as early_choice

    source = {tuple(r[k] for k in ID): r for r in read(folder / (split + ".jsonl"))}
    reference = {
        (t, g, s): (e, q)
        for t, s, g, e, q in samples(split)
        if study != "probe" or split != "test" or s == 20
    }
    plan = HERE / ("plan.json" if study == "matched" else f"{study}_plan.json")
    profile = json.loads((HERE / "early_profile.json").read_text()) if study == "early" else None
    if study == "probe":
        pool = library()
    rows = list(read(folder / f"{study}_{split}.jsonl"))
    dev = split == "dev"
    if dev:
        fn = {"probe": probe_choice, "contrast": tune, "early": early_choice}[study]
        assert fn(rows) == json.loads(plan.read_text())
    elif study == "matched":
        from report import check_plan

        check_plan(folder)
    else:
        verify(folder, study, "dev")
    scores = []
    for r in rows:
        name, group, seed = key = tuple(r[k] for k in ID)
        ex, qs = reference.pop(key)
        base = source[key]
        assert r["examples"] == base["examples"] == [list(z) for z in ex]
        assert r["queries"] == base["queries"] == [list(z) for z in qs]
        assert len(ex) == 4 and not {x for x, y in ex} & {x for x, y in qs}
        assert r["support"].keys() == base["support"].keys() and name not in r["support"]
        for n, w in r["support"].items():
            assert np.isclose(w, base["support"][n], atol=1e-10)
        meta = dict(task=name, suite=group, seed=seed, n=len(qs))
        if study == "matched":
            assert r["strength"] == 0.2
        if study == "probe":
            assert base["nearest"] == r["nearest"] != name
            expected = ["skill"] if dev else ["skill", "nearest", "random"]
            assert list(r["probes"]) == expected
            for method, probes in r["probes"].items():
                skills, xx = pick(
                    pool,
                    dict(task=name, seed=seed, weights=r["support"], nearest=r["nearest"]),
                    method,
                )
                assert skills == probes["skills"] and name not in skills
                assert probes["inputs"] == xx and len(set(map(norm, xx))) == 4
                assert not set(map(norm, xx)) & {norm(x) for x, y in ex + qs}
                assert len(probes["pseudo"]) == 4 and all(
                    isinstance(y, str) for y in probes["pseudo"]
                )
        if study == "early":
            assert base["nearest"] == r["nearest"] != name
            assert r["positions"] == settings(profile, r["support"], r["nearest"])
            meta.update({k + "_position": v for k, v in r["positions"].items()})
        if not dev:
            assert digest(plan) == r["plan"] and tuple(r["predictions"]) == ARMS[study]
            assert list(r["predictions"]) == list(r["acc"])
        if "loss" in r:
            assert all(np.isfinite(v) and v >= 0 for v in r["loss"].values())
        if not (study == "contrast" and dev):
            for arm, pred in r["predictions"].items():
                assert len(pred) == len(qs) and all(isinstance(y, str) for y in pred)
                value = accuracy(pred, [y for x, y in qs], case_sensitive=group == "compound")
                assert r["acc"][arm] == value
                meta[arm] = value
                if not dev:

                    def first_line(y):
                        line = " ".join(y.strip().split("\n")[0].split())
                        return line if group == "compound" else line.lower()

                    meta["line_" + arm] = sum(
                        first_line(p) == first_line(y) for p, (_, y) in zip(pred, qs)
                    ) / len(qs)
        scores.append(meta)
    assert not reference
    print("Verified", study, split, len(scores))
    return pd.DataFrame(scores).sort_values(ID).reset_index(drop=True)


def summarize(df, study, split):
    parts = ["test", "fresh"] if split == "pooled" else [split]
    ref = pd.concat([pd.read_csv(HERE / f"{s}.csv") for s in parts]).set_index(ID).sort_index()
    if study == "probe":
        ref = ref[ref.index.get_level_values("seed") == 20]
    df = df.set_index(ID, verify_integrity=True).sort_index()
    pd.testing.assert_series_equal(df.n, ref.n)
    assert df.n.sum() == (2216 if study == "probe" else 6648 * len(parts))
    assert len(df) == (45 if study == "probe" else 135 * len(parts))
    if study == "early":
        print("Selected", df.skill_position.value_counts().to_dict())
    if study == "matched":
        print("Means per draw")
        print(df[list(ARMS[study])].groupby(level="seed").mean().round(5).to_string())
        gap = df.groupby(level="task")["mean"].mean() - df.groupby(level="task").to.mean()
        print(
            "Top and bottom changes in points",
            (gap.sort_values().iloc[[0, 1, 2, -3, -2, -1]] * 100).round(3).to_dict(),
        )
    arms = ARMS[study]
    for prefix in ("", "line_"):
        d = df[[prefix + k for k in arms]].copy()
        d.columns = list(arms)
        assert d.ge(0).all().all() and d.le(1).all().all()
        t = d.groupby(level=["task", "suite"]).mean()
        assert len(t) == 45
        summary = t.groupby(level="suite").mean().T[["loto", "novel", "compound"]]
        summary["all"] = t.mean()
        print("Full first line" if prefix else "Original scorer")
        print(summary.round(5).to_string())
        ix = np.random.default_rng(20260927).integers(0, len(t), (50000, len(t)))
        stats = []
        for method, control in [(k, arms[0]) for k in arms[1:]] + EXTRA[study]:
            diff = (t[method] - t[control]).to_numpy() * 100
            lo, hi = np.percentile(diff[ix].mean(1), [2.5, 97.5])
            w, lost = sum(diff > 1e-9), sum(diff < -1e-9)
            stats.append(
                dict(
                    method=method,
                    ref=control,
                    pp=diff.mean(),
                    lo=lo,
                    hi=hi,
                    wins=w,
                    ties=len(t) - w - lost,
                    losses=lost,
                    drop_best=(diff.sum() - diff.max()) / (len(t) - 1),
                )
            )
        print(pd.DataFrame(stats).round(3).to_string(index=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--split", choices=SPLITS + ["all", "contrast_dev", "probe_dev", "early_dev"], default="all"
    )
    cli.add_argument(
        "--verify", type=Path, help="Folder with raw ledgers, including the primary experiments"
    )
    cli.add_argument("--output", type=Path, default=HERE)
    args = cli.parse_args()
    paired = []
    for job in SPLITS if args.split == "all" else [args.split]:
        print(job)
        study, split = job.split("_")
        path = args.output / (job + ".csv")
        if args.verify:
            df = verify(args.verify, study, split)
            if split == "dev":
                continue
            if path.exists():
                pd.testing.assert_frame_equal(
                    pd.read_csv(path), df, check_exact=False, atol=1e-12, rtol=1e-12
                )
            else:
                df.to_csv(path, index=False, mode="x")
        else:
            if split == "dev":
                raise ValueError("Supply --verify to audit development settings")
            df = pd.read_csv(path, float_precision="round_trip")
        summarize(df, study, split)
        if study == "matched":
            paired.append(df)
    if len(paired) == 2:
        print("matched_pooled, six draws clustered by task")
        summarize(pd.concat(paired), "matched", "pooled")


if __name__ == "__main__":
    main()
