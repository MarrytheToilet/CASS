"""CPU verification of the cycle-2 tests, from public per-seed scores or local ledgers."""

from pathlib import Path
import argparse
import itertools
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROUND4 = HERE.parent / "2026-11-round4"
BASE = pd.read_csv(ROUND4 / "scores.csv", float_precision="round_trip")
DEV = set(BASE[BASE.dev == 1].task)
SCOPES = ["LOTO32", "LOTO20", "Novel15", "Compound10", "Pooled45"]
MODELS = ["qwen25-base", "mistral-it", "llama31-8b"]
CAL = {key + suffix: key for key in MODELS[:2] for suffix in ("-cal", "-repeat")}
JOBS = ["strict", "applications"] + MODELS + list(CAL)
METHODS = ["cass", "z_only", "product", "icl4"]


def ci(delta):
    vals = delta.sort_index().to_numpy()
    n = len(vals)
    samples = vals[np.random.default_rng(20260927).integers(n, size=(50000, n))].mean(1)
    lim = np.percentile(samples, [2.5, 97.5])
    return [float(y) for y in 100 * np.r_[vals.mean(), lim]]


def gate_snapshot():
    columns = ["config", "task", "seed", "suite", "development_task", "acc"]

    def read(name):
        with (ROUND4 / (name + ".jsonl")).open() as f:
            d = pd.DataFrame(list(map(json.loads, f)))[columns]
        assert not d.duplicated(["task", "seed", "config"]).any()
        assert d.development_task.eq(d.task.isin(DEV)).all()
        return d

    g, c = read("llama_grid"), read("llama_confirm")
    q = g.merge(c, on=["config", "task", "seed"])
    assert len(q) == 12 * 3 * 8 and (q.acc_x == q.acc_y).all()
    assert len(g) == 12 * 3 * 72 and len(c) == 57 * 3 * 8
    assert g.development_task.all() and g.groupby("config").size().eq(36).all()
    g.groupby("config").acc.mean().to_csv(HERE / "development_grid.csv")
    c.pivot(index=["task", "suite", "seed", "development_task"], columns="config", values="acc").to_csv(
        HERE / "gate_comparison.csv"
    )


def gate_audit():
    grid = pd.read_csv(HERE / "development_grid.csv", index_col="config", float_precision="round_trip")
    d = pd.read_csv(HERE / "gate_comparison.csv", float_precision="round_trip")
    assert len(grid) == 72 and d.shape == (171, 12)
    cols = list(d.columns[4:])
    assert d.development_task.eq(d.task.isin(DEV)).all()
    assert set(zip(d.task, d.seed)) == set(zip(BASE.task, BASE.seed))
    for col, base in [("full_L12-16_g1.5", "cass"), ("zonly_L12-16_g1.5", "z_only")]:
        assert np.allclose(
            d.set_index(["task", "seed"])[col].sort_index(),
            BASE.set_index(["task", "seed"])[base].sort_index(),
            atol=1e-12,
        )
    assert np.allclose(d[d.development_task][cols].mean(), grid.loc[cols].acc)
    return (
        d.groupby("development_task")[cols]
        .mean()
        .rename(index={True: "dev12", False: "other45"})
        .to_dict("index")
    )


def rescore(row):
    from cass.evaluate import accuracy

    if "examples" in row:
        targets = [y for x, y in row["examples"]]
        for k in ["strict", "icl3"]:
            assert len(row[k + "_preds"]) == len(targets) == 4
            assert row[k] == accuracy(
                row[k + "_preds"], targets, case_sensitive=row["suite"] == "compound"
            )
        return
    assert row["predictions"].keys() == row["scores"].keys()
    targets = [y for x, y in row["queries"]]
    assert len(row["demonstrations"]) == 4
    assert row["task"] not in row["support"]
    for k, ps in row["predictions"].items():
        assert len(ps) == len(targets)
        if row["suite"] in ["classification", "entity"]:
            from broader_tasks import score

            got = np.mean([score(row["task"], p, t) for p, t in zip(ps, targets)])
        else:
            case = row["suite"] == "compound" or (row["suite"] == "mapping" and "letter" in row["task"])
            got = accuracy(ps, targets, case_sensitive=case)
        assert abs(got - row["scores"][k]) < 1e-12


def verify_inputs(job, rows):
    """Compare saved inputs against the deterministic data splits and demonstration sampler."""
    from transfer import get_task, demos

    if job == "applications":
        from applications import tasks

        pool = {name: task for _, name, task in tasks()}
    else:
        pool = {name: get_task(name) for name in {r["task"] for r in rows}}
    for row in rows:
        task = pool[row["task"]]
        ex = [tuple(item) for item in row.get("examples", row.get("demonstrations"))]
        assert ex == list(map(tuple, demos(task, row["seed"], 4)))
        assert {x for x, y in ex}.isdisjoint(x for x, y in task.eval_queries)
        if "queries" in row:
            assert list(map(tuple, row["queries"])) == list(map(tuple, task.eval_queries))
    original = ROUND4 / "llama_route.jsonl"
    if job == "strict" and original.exists():
        with original.open() as src:
            folds = {
                (r["task"], r["seed"]): r["queries"]
                for r in map(json.loads, src)
                if r["config"] == "loo_icl3"
            }
        assert all(r["examples"] == folds[r["task"], r["seed"]] for r in rows)


def calibration(key, export=False):
    path = HERE / (key + "-selection.json")
    if export:
        scan = list(map(json.loads, (HERE / (key + "-scan.jsonl")).read_text().splitlines()))
        dev = list(map(json.loads, (HERE / (key + "-dev.jsonl")).read_text().splitlines()))
        verify_inputs(key, dev)
        for row in dev:
            rescore(row)
            assert {x for x, y in row["demonstrations"]}.isdisjoint(x for x, y in row["queries"])
        data = dict(
            scan=scan, dev=[{k: r[k] for k in ["layers", "task", "seed", "scores"]} for r in dev]
        )
        path.write_text(json.dumps(data, indent=2) + "\n")
    data = json.loads(path.read_text())
    scan, dev = data["scan"], data["dev"]
    depth = {"qwen25-base": 28, "mistral-it": 32}[key]
    pairs = list(itertools.combinations(range(max(4, depth // 5), depth - 3, 2), 2))
    assert [tuple(x["layers"]) for x in scan] == pairs
    for r in scan:
        assert set(r["per_task"]) == {"antonym", "country-capital", "english-french"}
        assert abs(np.mean(list(r["per_task"].values())) - r["score"]) < 1e-12
    layers = max(scan, key=lambda r: r["score"])["layers"]
    assert len(dev) == 36 and all(r["layers"] == layers for r in dev)
    assert {(r["task"], r["seed"]) for r in dev} == set(itertools.product(DEV, [20, 21, 22]))
    means = {c: float(np.mean([r["scores"][c] for r in dev])) for c in ["0.25", "0.5", "1.0", "z_only"]}
    scale = float(max(["0.25", "0.5", "1.0"], key=means.get))
    return dict(layers=layers, scale=scale, dev=means)


def load(job):
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    sys.path.insert(0, str(HERE.parent / "2026-09-27-night"))
    if job in CAL:
        selection = calibration(CAL[job], True)
    fields = ["task", "seed", "suite"]
    with (HERE / (job + ".jsonl")).open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    verify_inputs(job, rows)
    result = []
    for row in rows:
        rescore(row)
        out = {field: row[field] for field in fields}
        if job == "strict":
            out.update({k: row[k] for k in ["strict", "icl3", "extra_extract", "check_tokens"]})
        else:
            assert all(len(ps) == len(row["queries"]) for ps in row["predictions"].values())
            assert {x for x, y in row["demonstrations"]}.isdisjoint(x for x, y in row["queries"])
            if job in MODELS:
                assert row["model"] == job and row["layers"] == (
                    [10, 14] if job == "qwen25-base" else [12, 16]
                )
            elif job in CAL:
                assert row["model"] == CAL[job] and row["layers"] == selection["layers"]
                assert row["scale"] == selection["scale"]
            out.update(row["scores"])
        result.append(out)
    d = pd.DataFrame(result)
    check(job, d)
    d.sort_values(["task", "seed"]).to_csv(HERE / (job + ".csv"), index=False)


def check(job, d):
    counts = {"strict": 57, "applications": 12, "qwen25-base": 57, "mistral-it": 57, "llama31-8b": 45}
    counts.update({k: 45 for k in CAL})
    seeds = {31, 32, 33} if job == "llama31-8b" or job.endswith("-repeat") else {20, 21, 22}
    assert len(d) == counts[job] * 3 and d.task.nunique() == counts[job], (job, len(d))
    assert not d.duplicated(["task", "seed"]).any()
    assert all(set(x) == seeds for _, x in d.groupby("task").seed)
    assert d.groupby("task").suite.nunique().eq(1).all() and not d.isna().any().any()
    if job != "applications":
        reference = BASE[BASE.dev == 0] if counts[job] == 45 else BASE
        assert set(zip(d.task, d.suite)) == set(zip(reference.task, reference.suite))
    else:
        assert d.groupby("suite").task.nunique().to_dict() == {
            "mapping": 6,
            "classification": 3,
            "entity": 3,
        }
    for k in METHODS + ["strict", "icl3"]:
        if k in d:
            assert d[k].between(0, 1).all()


def subsets(df):
    if "mapping" in set(df.suite):
        yield from df.groupby("suite")
    else:
        for key, sel in zip(
            SCOPES,
            [
                df.suite == "loto",
                (df.suite == "loto") & ~df.task.isin(DEV),
                df.suite == "novel",
                df.suite == "compound",
                ~df.task.isin(DEV),
            ],
        ):
            if key == "LOTO32" and not df.task.isin(DEV).any():
                continue
            yield key, df[sel]


def summarize(job, d):
    check(job, d)
    if job == "strict":
        d = d.merge(BASE, on=["task", "seed", "suite"], validate="one_to_one")
        for name, sc, ic in [("cached", "check_cass", "check_icl3"), ("strict", "strict", "icl3")]:
            mask = d[ic] > d[sc]
            d[name + "_prompt"] = mask.astype(float)
            d[name + "_route"] = d.route_icl4.where(mask, d.cass)
        out = dict(
            icl3_changes=int((d.icl3 != d.check_icl3).sum()),
            extra=float(d.extra_extract.mean()),
            check=float(d.check_tokens.mean()),
        )
        for name, t in subsets(d):
            s = t.groupby("task").mean(numeric_only=True)
            row = {}
            for method in ["cached", "strict"]:
                share = s[method + "_prompt"].mean()
                acc = s[method + "_route"].mean()
                rand = s.cass.mean() + share * (s.route_icl4 - s.cass).mean()
                row[method] = dict(share=float(share), acc=float(acc), lift=float(100 * (acc - rand)))
            row["strict_minus_cached"] = ci(s.strict_route - s.cached_route)
            out[name] = row
        return out
    out = {}
    if job in CAL:
        out["selection"] = calibration(CAL[job])
    for key, x in subsets(d):
        m = x.groupby("task").mean(numeric_only=True)
        delta = m.cass - m.z_only
        row = {k: float(m[k].mean()) for k in METHODS if k in m}
        row.update(
            n=len(m),
            correction=ci(delta),
            wins=int((delta > 1e-9).sum()),
            losses=int((delta < -1e-9).sum()),
        )
        if "product" in m:
            row.update(
                product_correction=ci(m["product"] - m.z_only),
                alignment_minus_product=ci(m.cass - m["product"]),
            )
        out[key] = row
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--export",
        nargs="+",
        choices=JOBS + ["gates"],
        default=[],
        help="Build numeric snapshots from local prediction ledgers",
    )
    p.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS)
    args = p.parse_args()
    for name in args.export:
        if name == "gates":
            gate_snapshot()
        else:
            load(name)
    results = {"gate_comparison": gate_audit()}
    for name in args.jobs:
        df = pd.read_csv(HERE / (name + ".csv"), float_precision="round_trip")
        results[name] = summarize(name, df)
    if args.jobs == JOBS:
        (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
