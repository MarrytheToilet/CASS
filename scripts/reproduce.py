"""Run the ordered CASS experiments in dependency order, one process at a time."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "optimization" / "2026-12-skill-to"
STAGES = {
    "bank": [
        "clean_bank.py",
    ],
    "analysis": [
        "ordered.py dev test fresh",
        "clean_codes.py dev test fresh",
        "chain_run.py dev test fresh",
        "chain_extra.py",
        "chain_order.py --run",
    ],
    "main": [
        "chain_confirm.py --run",
        "paper_draws.py 82 83",
        "paper_direct.py",
        "paper_matched.py paths vectors",
        "paper_restrict.py",
        "paper_full.py",
    ],
    "transfer": [
        "paper_transfer.py llama32-3b-it 81 82 83",
        "paper_transfer.py qwen3-4b 81 82 83",
        "paper_apps.py",
    ],
    "diagnostics": [
        "paper_geometry.py",
        "paper_layers.py",
        "paper_trace.py --refresh-map",
        "paper_cost.py",
    ],
    "report": [
        "../../scripts/28_paper.py --verify-raw",
    ],
}


def preflight(stages):
    """Catch missing checkouts, model files and device support before inference."""
    sys.path[:0] = [str(STUDY), str(ROOT / "src")]
    from cass.config import DATA_DIR, MODEL_PATHS
    import torch
    import task_operator
    from transformers import AutoTokenizer

    print("Task Operator", task_operator.__file__)
    if not DATA_DIR.is_dir():
        sys.exit(f"Missing Function Vectors dataset at {DATA_DIR}. See README.md.")
    from cache import samples
    from application_check import tasks
    from chain_extra import pairs

    for split, count in [("dev", 24), ("test", 135), ("fresh", 135)]:
        assert sum(1 for _ in samples(split)) == count
    assert len(list(pairs())) == len(list(tasks())) == 36
    print("Validated source data and target splits.")
    if stages == ["report"]:
        return
    models = ["llama31-8b"]
    if "transfer" in stages:
        models += ["llama32-3b-it", "qwen3-4b"]
    problems = []
    for key in models:
        folder = MODEL_PATHS[key]
        if not (folder / "config.json").is_file() or not (
            any(folder.glob("*.safetensors")) or any(folder.glob("pytorch_model*.bin"))
        ):
            problems.append(f"Missing model files in {folder}")
            continue
        AutoTokenizer.from_pretrained(folder, local_files_only=True)
        print("Found", key, folder)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        problems.append("The inference stages require a BF16-capable CUDA GPU.")
    if problems:
        sys.exit("\n".join(problems))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, help="Run just one stage with its prerequisites already available.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="List commands without loading models or writing results.")
    mode.add_argument("--check", action="store_true", help="Check dependencies, task splits, weights and GPU, then exit.")
    args = parser.parse_args()
    stages = [args.stage] if args.stage else list(STAGES)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
    if not args.dry_run:
        preflight(stages)
    if args.check:
        return
    for stage in stages:
        print(f"\n[{stage}]", flush=True)
        for command in STAGES[stage]:
            path, *params = shlex.split(command)
            script = (STUDY / path).resolve(strict=True)
            print("python", script.relative_to(ROOT), *params, flush=True)
            if not args.dry_run:
                subprocess.run([sys.executable, str(script), *params], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
