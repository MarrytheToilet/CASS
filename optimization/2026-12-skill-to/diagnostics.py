"""Describe where uniform centering changes predictions in the primary runs."""

from pathlib import Path
import argparse
import json
import re
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def audit(folder):
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from cass.evaluate import exact_match

    rows = []
    for split in ("test", "fresh"):
        scores = pd.read_csv(HERE / f"{split}.csv").set_index(["task", "seed"])
        for r in map(json.loads, (folder / f"{split}.jsonl").read_text().splitlines()):
            name, seed = r["task"], r["seed"]
            counts = dict(
                fixed=0,
                regressed=0,
                unchanged_correct=0,
                unchanged_wrong=0,
                added_er=0,
                added_currency=0,
                changed_case=0,
            )
            qs = r["queries"]
            a, b = (r["predictions"][key] for key in ("to", "nll_mean"))
            assert len(qs) == len(a) == len(b)
            for (x, y), before, after in zip(qs, a, b):
                old, new = [exact_match(p, y, r["suite"] == "compound") for p in (before, after)]
                before, after = [p.strip().split("\n")[0].strip() for p in (before, after)]
                if old == new:
                    counts["unchanged_correct" if old else "unchanged_wrong"] += 1
                elif old:
                    counts["regressed"] += 1
                else:
                    counts["fixed"] += 1
                    if name == "adjective-comparative" and before == x and after == x + "er":
                        counts["added_er"] += 1
                    if name == "country-currency" and re.fullmatch(
                        re.escape(before) + r" \([A-Z]{3}\)", after
                    ):
                        counts["added_currency"] += 1
                    if before.lower() == after.lower():
                        counts["changed_case"] += 1
            row = scores.loc[name, seed]
            assert np.isclose(row.to, (counts["unchanged_correct"] + counts["regressed"]) / len(qs))
            assert np.isclose(
                row.nll_mean, (counts["unchanged_correct"] + counts["fixed"]) / len(qs)
            )
            rows.append(dict(task=name, seed=seed, suite=r["suite"], n=len(qs), **counts))
    return pd.DataFrame(rows).sort_values(["task", "seed"]).reset_index(drop=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "changes.csv")
    args = cli.parse_args()
    if args.verify:
        records = audit(args.verify)
        if args.output.exists():
            pd.testing.assert_frame_equal(records, pd.read_csv(args.output))
        else:
            records.to_csv(args.output, index=False, mode="x")
    df = pd.read_csv(args.output)
    assert len(df) == 270 and not df.duplicated(["task", "seed"]).any() and df.n.sum() == 13296
    assert (df.fixed + df.regressed + df.unchanged_correct + df.unchanged_wrong == df.n).all()
    summary = df.drop(columns="seed").groupby(["task", "suite"]).sum()
    summary["pp"] = 100 * (summary.fixed - summary.regressed) / summary.n
    summary = summary.sort_values("pp", ascending=False)
    print(summary.iloc[[0, 1, 2, -3, -2, -1]].round(3).to_string())
    print("Total correct gains and losses", df.fixed.sum(), df.regressed.sum())
    print("Top three share of net macro change", summary.pp.iloc[:3].sum() / summary.pp.sum())
    print("Remaining tasks, mean in points", summary.pp.iloc[3:].mean())


if __name__ == "__main__":
    main()
