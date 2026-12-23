"""Validate operator choices and compare the calibrated and fixed rules from paired scores."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from evaluate_variants import MODELS, BASE, ci, subsets, rescore, verify_inputs

HERE = Path(__file__).resolve().parent
SEEDS = [51, 52, 53]
ARMS = ["cass", "z_only", "restore", "auto", "auto_z", "cass_shared", "z_shared"]
OPTIONS = [
    (rule, gain, restore)
    for rules in [("cass", "recenter"), ("z_only",)]
    for gain in (1.5, 1.0, 2.0)
    for rule in rules
    for restore in (False, True)
]
COLS = [f"ll_{rule}_{gain:g}_{int(restore)}" for rule, gain, restore in OPTIONS]


def export(key):
    from operator_study import SETTINGS
    from cass.self_calibration import candidates

    assert OPTIONS == candidates() + candidates(True)
    with (HERE / f"{key}-auto.jsonl").open() as f:
        rows = list(map(json.loads, f))
    verify_inputs(key, rows)
    with (HERE / f"{key}-shared.jsonl").open() as src:
        fixed = list(map(json.loads, src))
    shared = {(r["task"], r["seed"]): r for r in fixed}
    assert len(shared) == len(fixed) == len(rows)
    table = []
    for r in rows:
        assert (r["layers"], r["scale"]) == SETTINGS[key] and r["model"] == key
        rescore(r)
        cal = r["calibration"]
        a = np.asarray(cal["scores"])
        assert a.shape == (4, 18) and np.isfinite(a).all()
        scores = a.mean(0)
        choice = int(scores[:12].argmax())
        ctrl = 12 + int(scores[12:].argmax())
        assert tuple(cal["selected"]) == OPTIONS[choice] and tuple(cal["control"]) == OPTIONS[ctrl]
        ref = shared[r["task"], r["seed"]]
        for field in (
            "task",
            "model",
            "layers",
            "scale",
            "suite",
            "seed",
            "queries",
            "demonstrations",
            "support",
            "extraction_tokens",
        ):
            assert ref[field] == r[field], (field, r["task"], r["seed"])
        rescore(ref)
        assert set(r["scores"]) == set(ARMS[:5])
        assert set(ref["scores"]) == set(ARMS[5:])
        if choice == 1:
            assert r["predictions"]["auto"] == ref["predictions"]["cass_shared"]
        if ctrl == 13:
            assert r["predictions"]["auto_z"] == ref["predictions"]["z_shared"]
        for selected, baseline, idx in [
            ("auto", "cass", 0),
            ("auto", "restore", 3),
            ("auto_z", "z_only", 12),
        ]:
            if (choice if selected == "auto" else ctrl) == idx:
                assert r["predictions"][selected] == r["predictions"][baseline]
        table.append(
            dict(
                task=r["task"],
                seed=r["seed"],
                suite=r["suite"],
                **r["scores"],
                **ref["scores"],
                choice=choice,
                ctrl=ctrl,
                extract=r["extraction_tokens"],
                fold=cal["fold_tokens"],
                prefix=cal["per_candidate_tokens"],
                **dict(zip(COLS, scores)),
            )
        )
    df = pd.DataFrame(table).sort_values(["task", "seed"])
    check(df)
    df.to_csv(HERE / f"{key}-auto.csv", index=False)


def check(d):
    expected = {(r.task, r.suite, s) for r in BASE[BASE.dev == 0].itertuples() for s in SEEDS}
    assert len(d) == len(expected) == 135
    assert set(zip(d.task, d.suite, d.seed)) == expected
    assert all(d[k].between(0, 1).all() for k in ARMS)
    assert not d.isna().any().any()
    scores = d[COLS].to_numpy()
    assert (d.choice == np.argmax(scores[:, :12], axis=1)).all()
    assert (d.ctrl == 12 + np.argmax(scores[:, 12:], axis=1)).all()
    assert (d[["extract", "fold", "prefix"]] > 0).all().all()


def block(m):
    change = m.auto - m.cass
    return dict(
        scores=m.mean().to_dict(),
        auto_vs_current=ci(change),
        shared_vs_current=ci(m.cass_shared - m.cass),
        shared_vs_z_shared=ci(m.cass_shared - m.z_shared),
        recenter_at_shared=ci(m.restore - m.cass_shared),
        z_shared_vs_z=ci(m.z_shared - m.z_only),
        restore_vs_z_shared=ci(m.restore - m.z_shared),
        auto_vs_shared=ci(m.auto - m.cass_shared),
        auto_vs_control=ci(m.auto - m.auto_z),
        restore_vs_current=ci(m.restore - m.cass),
        auto_vs_restore=ci(m.auto - m.restore),
        auto_vs_z_only=ci(m.auto - m.z_only),
        wins=int((change > 1e-9).sum()),
        losses=int((change < -1e-9).sum()),
    )


def report():
    results = {}
    pooled = []
    for key in MODELS:
        d = pd.read_csv(HERE / f"{key}-auto.csv", float_precision="round_trip")
        check(d)
        choices = [OPTIONS[k] for k in d.choice]
        counts = {COLS[i][3:]: int((d.choice == i).sum()) for i in range(12)}
        content = dict(
            choices=counts,
            reference_shift=sum(x[0] == "recenter" for x in choices),
            restored=sum(x[2] for x in choices),
            extra_prompt_tokens=float((d.fold + d.prefix * 12).mean()),
            setup_prompt_tokens=float((d.extract + d.fold + d.prefix * 12).mean()),
            plain_setup=float(d.extract.mean()),
        )
        for name, t in subsets(d):
            m = t.groupby("task")[ARMS].mean()
            content[name] = block(m)
            if name == "Pooled45":
                pooled.append(m)
            print(
                key,
                name,
                " ".join(f"{k}={v:.4f}" for k, v in content[name]["scores"].items()),
                "vs current, vs matched selection",
                np.round(content[name]["auto_vs_current"], 2),
                np.round(content[name]["auto_vs_control"], 2),
            )
        results[key] = content
    avg = sum(pooled) / len(pooled)
    assert len(avg) == 45 and not avg.isna().any().any()
    results["fixed_model_mean"] = block(avg)
    print("Three fixed models", results["fixed_model_mean"])
    (HERE / "calibration.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        for model in MODELS:
            export(model)
    report()
