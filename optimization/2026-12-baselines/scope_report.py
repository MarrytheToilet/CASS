"""Paired post-hoc comparisons of attention and residual interventions.

Use the archived numeric snapshot by default. With --verify, re-score the
generated answers and validate the test set against the Table 11 ledgers.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["task", "seed", "suite"]
ARMS = ["to_last", "template", "prompt", "to_loo", "last_gen", "last_two_layers",
        "earlier", "earlier_z", "earlier_cass", "earlier_two_cass", "template_cass",
        "content_cass", "z_only", "cass"]
CONTROLS = ["to_loo", "to_last", "cass", "z_only"]
PAIRS = [
    ("to_loo", "cass"), ("to_loo", "to_last"), ("to_last", "cass"),
    ("to_last", "last_two_layers"), ("template", "to_last"),
    ("prompt", "template"), ("to_loo", "prompt"), ("last_gen", "to_last"),
    ("prompt", "to_last"), ("to_loo", "last_gen"),
    ("earlier_cass", "cass"), ("earlier_cass", "earlier_z"),
    ("earlier_cass", "earlier"), ("earlier_z", "z_only"),
    ("earlier_two_cass", "cass"), ("template_cass", "cass"),
    ("content_cass", "cass"), ("earlier_cass", "prompt"),
    ("earlier_cass", "earlier_two_cass"), ("earlier_cass", "template_cass"),
    ("cass", "z_only")
]


def read(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def verify(folder):
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from cass.evaluate import accuracy
    ref = {(r["task"], r["seed"], r["suite"]): r for r in read(folder/"to_loo.jsonl")}
    data = []
    for rec in read(folder/"scope_probe.jsonl"):
        k = tuple(rec[i] for i in KEY)
        orig = ref.pop(k)
        for key in ["examples", "queries"]:
            assert orig[key] == rec[key]
        assert list(rec["predictions"]) == ARMS and list(rec["acc"]) == ARMS
        targets = [y for x,y in rec["queries"]]
        for arm, outputs in rec["predictions"].items():
            assert len(outputs) == len(targets) and all(isinstance(o, str) for o in outputs)
            assert accuracy(outputs, targets, rec["suite"]=="compound") == rec["acc"][arm]
        data.append(dict(zip(KEY,k), n=len(targets), **rec["acc"]))
    assert not ref
    return pd.DataFrame(data).sort_values(KEY).reset_index(drop=True)


def comparisons(df):
    ref = pd.read_csv(HERE/"scores.csv", float_precision="round_trip").set_index(KEY).sort_index()
    df = df.set_index(KEY, verify_integrity=True).sort_index()
    assert df.index.equals(ref.index) and df.n.equals(ref.n) and len(df)==135
    assert df[ARMS].apply(lambda x:x.between(0,1)).all().all()
    t = df[ARMS].groupby(["task","suite"]).mean()
    assert len(t)==45 and df.n.sum()==6648
    delta = df[CONTROLS] - ref[CONTROLS]
    print("Table 11 controls rerun in the larger batch")
    print("Mean signed change (pp):", (100*delta.mean()).round(3).to_dict())
    print("Mean absolute change by cell (pp):", (100*delta.abs().mean()).round(3).to_dict())
    print("Cells with changed accuracy:", (delta.abs() > 1e-9).sum().to_dict())
    table = t.groupby(level="suite").mean().T[["loto","novel","compound"]]
    table["all"] = t.mean()
    print(table.round(4))
    order = np.random.default_rng(20260927).integers(0, len(t), (50000, len(t)))
    rows = []
    for a,b in PAIRS:
        diff = (100*(t[a]-t[b])).to_numpy()
        lo,hi = np.percentile(diff[order].mean(1),[2.5,97.5])
        wins = int(np.sum(diff>1e-9))
        losses = int(np.sum(diff< -1e-9))
        rows.append(dict(a=a, b=b, gap_pp=diff.mean(), lo=lo, hi=hi,
                         wins=wins, ties=len(t)-wins-losses, losses=losses))
    result = pd.DataFrame(rows)
    print(result.round(3).to_string(index=False))
    # Difference of within-task changes when the same decode-time hooks are
    # added to the full prompt and to the final prompt token alone.
    cross = 100*((t.to_loo-t.prompt)-(t.last_gen-t.to_last)).to_numpy()
    lo, hi = np.percentile(cross[order].mean(1), [2.5, 97.5])
    print(f"Prompt scope x decoding interaction: {cross.mean():+.2f} [{lo:.2f}, {hi:.2f}]")
    # Descriptive sensitivity only. The influential tasks are identified
    # after seeing these results. This does not define a new test set.
    for a,b in [("to_loo","prompt"), ("template","to_last"),
                ("template_cass","cass"), ("earlier_cass","cass")]:
        d = 100*(t[a]-t[b])
        exclude = d.idxmax()
        print(f"{a} - {b}: max gain {exclude[0]} ({d.loc[exclude]:+.2f} pp), "
              f"mean on the remaining tasks {d.drop(index=exclude).mean():+.2f} pp")
    return table, result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", type=Path, help="Directory holding scope_probe.jsonl and to_loo.jsonl")
    ap.add_argument("--csv", type=Path, default=HERE/"scope_scores.csv")
    args = ap.parse_args()
    if args.verify:
        data = verify(args.verify)
        comparisons(data)
        if args.csv.exists():
            pd.testing.assert_frame_equal(data, pd.read_csv(args.csv), check_exact=False,
                                          rtol=1e-12, atol=1e-12)
        else:
            data.to_csv(args.csv,index=False,mode="x")
    else:
        comparisons(pd.read_csv(args.csv,float_precision="round_trip"))
