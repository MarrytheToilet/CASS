"""Select a single operator on development scores, then test it with new demonstrations."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-cycle2"))
from analyze import BASE, DEV, ci, subsets, rescore, verify_inputs  # noqa: E402

MODELS = ["llama31-8b", "qwen25-base", "mistral-it"]
CANDIDATES = ["protect", "recenter", "target", "target_full", "mix", "adaptive"]


def export(key, phase):
    from operator_study import SETTINGS, RULES

    assert RULES == CANDIDATES
    path = HERE / f"{key}-{phase}.jsonl"
    with path.open() as src:
        rows = list(map(json.loads, src))
    verify_inputs(key, rows)
    numeric = []
    for row in rows:
        assert (row["layers"], row["scale"]) == SETTINGS[key]
        assert row["model"] == key
        rescore(row)
        numeric.append(dict(task=row["task"], seed=row["seed"], suite=row["suite"], **row["scores"]))
    d = pd.DataFrame(numeric).sort_values(["task", "seed"])
    check(key, phase, d)
    d.to_csv(path.with_suffix(".csv"), index=False)


def check(key, phase, d):
    dev = phase == "dev"
    seeds = [10, 11, 12] if dev else [41, 42, 43]
    names = set(DEV) if dev else set(BASE.task) - DEV
    expected = {(t, s, k) for t, s in zip(BASE.task, BASE.suite) if t in names for k in seeds}
    assert len(d) == len(expected) and set(zip(d.task, d.suite, d.seed)) == expected
    extra = CANDIDATES if dev else [json.loads((HERE / "selection.json").read_text())["chosen"]]
    if not dev:
        extra = extra + ["restore"]
    assert list(d) == ["task", "seed", "suite", "z_only", "cass"] + extra
    assert all(d[k].between(0, 1).all() for k in ["z_only", "cass"] + extra)
    if dev and key == "llama31-8b":
        assert (d.target == d.target_full).all()


def read(key, phase):
    d = pd.read_csv(HERE / f"{key}-{phase}.csv", float_precision="round_trip")
    check(key, phase, d)
    return d


def select():
    scores = {}
    for key in MODELS:
        d = read(key, "dev")
        scores[key] = d.groupby("task")[["z_only", "cass"] + CANDIDATES].mean().mean().to_dict()
    a = pd.DataFrame(scores).T
    diff = a[CANDIDATES].sub(a.cass, axis=0) * 100
    avg = diff.mean(axis=0)
    ok = [c for c in CANDIDATES if avg[c] > 0 and diff[c].min() >= -1.0]
    selected = max(ok or CANDIDATES, key=avg.get)
    result = dict(
        development_means=scores,
        gain_pp=diff.to_dict("index"),
        equal_model_gain_pp=avg.to_dict(),
        qualified=ok,
        chosen=selected,
    )
    path = HERE / "selection.json"
    if path.exists() and json.loads(path.read_text())["chosen"] != selected:
        raise ValueError("Development scores changed. Use a clean run directory before reselecting.")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("Development gain in percentage points over current CASS")
    print(diff.round(3).to_string())
    print("Eligible", ok, "Chosen", selected)
    return selected


def report(chosen):
    results = {}
    overall = []
    for key in MODELS:
        d = read(key, "test")
        results[key] = {}
        for suite, g in subsets(d):
            m = g.groupby("task")[["z_only", "cass", chosen, "restore"]].mean()
            gain = m[chosen] - m.cass
            if suite == "Pooled45":
                overall.append(m)
            block = dict(
                n=len(gain),
                scores=m.mean().to_dict(),
                vs_current=ci(gain),
                restore_vs_current=ci(m.restore - m.cass),
                restore_vs_selected=ci(m.restore - m[chosen]),
                vs_z_only=ci(m[chosen] - m.z_only),
                current_vs_z_only=ci(m.cass - m.z_only),
                wins=int((gain > 1e-9).sum()),
                losses=int((gain < -1e-9).sum()),
            )
            results[key][suite] = block
            print(
                key,
                suite,
                " ".join(f"{n}={v:.4f}" for n, v in block["scores"].items()),
                "delta [CI]",
                np.round(block["vs_current"], 3),
            )
    # Draw one common task index for all models. Each model is a fixed comparison.
    avg = sum(overall) / len(overall)
    assert len(avg) == 45 and not avg.isna().any().any()
    results["fixed_model_mean_delta"] = ci(avg[chosen] - avg.cass)
    results["fixed_model_mean_restore_delta"] = ci(avg.restore - avg.cass)
    print(
        "Mean over three fixed models",
        results["fixed_model_mean_delta"],
        "restored",
        results["fixed_model_mean_restore_delta"],
    )
    (HERE / "heldout.json").write_text(
        json.dumps(dict(operator=chosen, results=results), indent=2) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["dev", "test"])
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    if args.export:
        for key in MODELS:
            export(key, args.phase)
    selected = select()
    if args.phase == "test":
        report(selected)
