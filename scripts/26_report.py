"""Legacy two-layer experiments. Use scripts/28_paper.py for ordered CASS."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OPT = Path(__file__).resolve().parents[1] / "optimization"
R4 = OPT / "2026-11-round4"
SNAPSHOT = R4 / "scores.csv"
FULL = "full_L12-16_g1.5"
SEEDS = {20, 21, 22}


def read_scores(path, configs):
    """Keep numeric scores and task identifiers. Never export prompts or outputs."""
    rows = []
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["config"] in configs:
                rows.append((r["task"], r["seed"], r["suite"], configs[r["config"]],
                             r["acc"], r.get("development_task")))
    df = pd.DataFrame(rows, columns=["task", "seed", "suite", "method", "acc", "dev"])
    if set(df.method) != set(configs.values()):
        raise ValueError(f"Missing configurations in {path}: {set(configs.values()) - set(df.method)}")
    if df.groupby("task").dev.nunique().gt(1).any():
        raise ValueError(f"Inconsistent development split in {path}")
    scores = df.pivot(index=["task", "seed", "suite"], columns="method", values="acc")
    return scores, df.groupby("task").dev.first()


def from_ledgers(references):
    scores, dev = read_scores(R4 / "llama_confirm.jsonl",
                              {FULL: "cass", "zonly_L12-16_g1.5": "z_only"})
    route, _ = read_scores(R4 / "llama_route.jsonl",
                           {"loo_" + FULL: "check_cass", "loo_icl3": "check_icl3", "icl4": "route_icl4"})
    frames = [scores, route]
    if references:
        night = OPT / "2026-09-27-night"
        v2 = OPT / "2026-11-v2"
        for path, configs in [
            (night / "extension_confirm.jsonl", {"zero": "zero", "icl1": "icl1", "icl4": "icl4",
                "dictionary_free": "dict_free", "combined": "first", "combined_no_correction": "first_z"}),
            (night / "signature_confirm.jsonl", {"original": "original"}),
            (v2 / "llama_e1.jsonl", {c: c for c in ("icl10", "naive_avg", "retrieval", "anchor_blend",
                "recon_only", "icv_pc1", "replace_prefill", "oracle")}),
        ]:
            frames.append(read_scores(path, configs)[0])
    df = pd.concat(frames, axis=1).sort_index().reset_index()
    df.insert(3, "dev", df.task.map(dev).astype(int))
    return df


def bootstrap(delta):
    """Resample whole tasks after averaging matched seeds, as in round5_analyze.py."""
    x = delta.to_numpy()
    samples = x[np.random.default_rng(20260927).integers(len(x), size=(50_000, len(x)))].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    p = min(1, 2 * min((samples <= 0).mean(), (samples >= 0).mean()))
    return f"{100*x.mean():+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]  p={p:.4f}"


def report(df):
    grouped = df.groupby("task")
    if (df.isna().any().any() or df.duplicated(["task", "seed"]).any()
            or not all(set(seeds) == SEEDS for _, seeds in grouped.seed)
            or grouped.suite.nunique().ne(1).any() or grouped.dev.nunique().ne(1).any()
            or not df.dev.isin([0, 1]).all() or ((df.dev == 1) & (df.suite != "loto")).any()
            or grouped.suite.first().value_counts().to_dict() != {"loto": 32, "novel": 15, "compound": 10}
            or grouped.dev.first().sum() != 12):
        raise ValueError("Expected 57 complete tasks with seeds 20/21/22 and 12 LOTO development tasks")
    values = df.drop(columns=["task", "seed", "suite", "dev"]).copy()
    if not ((values >= 0) & (values <= 1)).all().all():
        raise ValueError("Accuracies must be in [0, 1]")
    use_icl = values.check_icl3 > values.check_cass
    values["routed"] = values.cass.where(~use_icl, values.route_icl4)
    values["icl_share"] = use_icl.astype(float)
    tasks = values.groupby(df.task, sort=True).mean()
    suite = grouped.suite.first()
    subsets = {"LOTO32": suite == "loto", "LOTO20": (suite == "loto") & (grouped.dev.first() == 0),
               "Novel15": suite == "novel", "Compound10": suite == "compound"}
    means = pd.DataFrame({k: tasks[mask].mean() for k, mask in subsets.items()})
    if "oracle" in tasks:
        ratios = (tasks.cass / tasks.oracle.where(tasks.oracle >= .1))
        means.loc["recovery"] = [ratios[mask].median() for mask in subsets.values()]
    print(means.to_string(float_format=lambda x: f"{x:.3f}"))
    for full, control in [("cass", "z_only"), ("first", "first_z")]:
        if full in tasks:
            print(f"\n{full} minus {control}, percentage points [paired 95% CI]")
            for label, mask in subsets.items():
                print(f"{label:<12}", bootstrap((tasks[full] - tasks[control])[mask]))

    other = tasks[grouped.dev.first() == 0]
    assert len(other) == 45
    d = other.cass - other.z_only
    print("\nPooled comparison (45 non-development tasks, routing off)")
    print(f"z-only {other.z_only.mean():.4f}, CASS {other.cass.mean():.4f}", bootstrap(d))
    print(f"wins {(d>1e-10).sum()} ties {(d.abs()<=1e-10).sum()} losses {(d< -1e-10).sum()}")
    omit = 100 * (d.sum() - d) / (len(d) - 1)
    print(f"leave-one-task-out means: {omit.min():+.2f} to {omit.max():+.2f} points")
    if "icv_pc1" in other:
        print(f"vs ICV top-PC ({other.icv_pc1.mean():.4f})", bootstrap(other.cass - other.icv_pc1))
    if "replace_prefill" in other:
        print("vs replacement", bootstrap(other.cass - other.replace_prefill))
    if "first" in other:
        print("first-round correction", bootstrap(other['first'] - other.first_z))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-ledgers", action="store_true", help="Read local round-4 JSONL files")
    parser.add_argument("--with-references", action="store_true", help="Also read archived baseline ledgers")
    parser.add_argument("--export", type=Path, help="Save numeric per-seed scores to a new CSV")
    args = parser.parse_args()
    if (args.with_references or args.export) and not args.from_ledgers:
        parser.error("--with-references and --export require --from-ledgers")
    try:
        scores = (from_ledgers(args.with_references) if args.from_ledgers else
                  pd.read_csv(SNAPSHOT, float_precision="round_trip"))
        report(scores)
        if args.export:
            scores.to_csv(args.export, mode="x", index=False)
    except FileNotFoundError as exc:
        hint = " Omit --from-ledgers to check the published scores." if args.from_ledgers else ""
        parser.error(f"Missing file or directory: {exc.filename}.{hint}")
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
