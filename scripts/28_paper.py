"""Regenerate the ordered CASS tables and figures from checked-in scores on CPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "optimization" / "2026-12-skill-to"
ASSETS = ROOT / "assets" / "cass-overview"


def run(path, *args):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    subprocess.run([sys.executable, str(path), *args], cwd=ROOT, check=True, env=env)


def summary():
    """Give readers a table they can inspect without the LaTeX template."""
    stats = json.loads((RUN / "paper_stats.json").read_text())
    lines = [
        "# CASS results",
        "",
        "Mean accuracy (%) over three draws per task. The final column reports",
        "CASS minus Task Operator in percentage points with a paired 95% interval.",
        "",
        "| Model | Tasks | TO | Direct | CASS | ICL-4 | Gain over TO |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    models = {"llama": "Llama-3.1-8B", "small": "Llama-3.2-3B", "qwen": "Qwen3-4B"}
    for key, name in models.items():
        for split, label in [("all", "All 45"), ("compound", "Compound10")]:
            row = stats[key][split]
            gain, lo, hi = row["delta"]["to"][:3]
            scores = " | ".join(
                f"{row['scores'][arm]:.2f}" for arm in ("to", "adaptive", "chain", "icl4")
            )
            lines.append(f"| {name} | {label} | {scores} | {gain:+.2f} [{lo:.2f}, {hi:.2f}] |")
    report = "\n".join(lines) + "\n"
    (ROOT / "paper/results.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tables-only", action="store_true",
        help="Build the Markdown summary and LaTeX tables without rendering figures.",
    )
    p.add_argument(
        "--verify-raw",
        action="store_true",
        help="Check local predictions and regenerate CSVs.",
    )
    p.add_argument(
        "--overview",
        action="store_true",
        help="Also rebuild the editable slide and vector overview using XeLaTeX.",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Build the private submission package when manuscript sources are available.",
    )
    args = p.parse_args()
    if args.tables_only and (args.overview or args.compile):
        p.error("--tables-only cannot be combined with --overview or --compile")
    files = [
        "paper_scores_" + k + ".csv"
        for k in (
            "llama",
            "qwen",
            "small",
            "direct",
            "apps",
            "vectors",
            "paths",
            "restrict",
            "full",
        )
    ]
    if args.verify_raw:
        for f in (
            "paper_82.jsonl",
            "paper_83.jsonl",
            "paper_llama32-3b-it.jsonl",
            "paper_qwen3-4b.jsonl",
            "chain_extra.jsonl",
            "chain_order.jsonl",
            *(f"{kind}_{split}.jsonl" for kind in ("chain", "clean_codes")
              for split in ("dev", "test", "fresh")),
            "paper_direct.jsonl",
            "paper_apps.jsonl",
            "chain_confirm.jsonl",
            "paper_paths.jsonl",
            "paper_restrict.jsonl",
            "paper_full.jsonl",
            "paper_vectors.jsonl",
        ):
            if not (RUN / f).exists():
                p.error(
                    f"Missing local ledger {f}. Omit --verify-raw for the CSV workflow."
                )
        run(RUN / "chain_report.py", "--verify", str(RUN))
        run(RUN / "chain_order.py")
        run(RUN / "chain_confirm.py")
        run(RUN / "paper_results.py", "--verify", "llama", "small", "qwen", "apps")
        if not args.tables_only:
            run(RUN / "figure_inputs.py")
            run(RUN / "paper_points.py")
    else:
        for f in files:
            if not (RUN / f).is_file():
                p.error(f"Missing score file {f}")
        run(RUN / "paper_results.py")
    run(RUN / "paper_tables.py")
    summary()
    if args.tables_only:
        return
    run(RUN / "paper_plots.py")
    if args.overview:
        run(ASSETS / "render.py", str(ROOT / "paper/figures"))
    if args.compile:
        script = ROOT / "paper/kdd2027-cycle2/refresh.sh"
        if not script.exists():
            p.error("The manuscript source is required for --compile.")
        subprocess.run(["bash", str(script)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
