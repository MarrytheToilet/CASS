"""Apply CASS to a list of queries with one four-example adaptation."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "optimization" / "2026-12-cycle2"))
from transfer import (  # noqa: E402
    ALL_TASKS,
    NEW,
    HERE,
    GramSolver,
    HookedLM,
    get_task,
    load_null,
    make_dict,
    demos,
)
from cass.contextual import adapt_contextual  # noqa: E402

SETTINGS = {
    "llama31-8b": ([12, 16], 1.0),
    "qwen25-base": ([15, 21], 0.25),
    "mistral-it": ([10, 16], 0.25),
}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(SETTINGS), default="llama31-8b")
    p.add_argument(
        "--variant",
        choices=["cass", "z_only", "recenter", "restore", "shared", "z_shared", "auto"],
        default="auto",
        help="Select an update on four examples (auto, default) or use a fixed update.",
    )
    p.add_argument(
        "--library", type=Path, help="Directory with the per-task .pt files from the mining pass"
    )
    p.add_argument("--seed", type=int, default=41)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", help="Task from the paper, e.g. country-capital")
    g.add_argument("--examples", type=Path, help="A JSON list of four [input, output] pairs")
    p.add_argument(
        "--exclude", choices=list(ALL_TASKS), help="Exclude a library task for custom examples"
    )
    p.add_argument(
        "--query", action="append", required=True, help="A query string. Repeat for multiple inputs."
    )
    args = p.parse_args()
    if args.task:
        if args.exclude:
            p.error("--task already excludes the target from the library")
        ex = demos(get_task(args.task), args.seed, 4)
        exclude = args.task if args.task in ALL_TASKS else None
    else:
        ex = json.loads(args.examples.read_text(encoding="utf-8"))
        if not (
            isinstance(ex, list)
            and len(ex) == 4
            and all(
                isinstance(e, list) and len(e) == 2 and all(isinstance(v, str) for v in e) for e in ex
            )
        ):
            p.error("--examples must contain four [input, output] string pairs")
        exclude = args.exclude
    return args, ex, exclude


def main():
    args, ex, exclude = arguments()
    layers, scale = SETTINGS[args.model]
    default = (
        NEW / "llama_null3" if args.model == "llama31-8b" else HERE / "cache" / (args.model + "-scan")
    )
    folder = args.library or default
    if not folder.is_dir():
        raise SystemExit(f"No mined dictionary at {folder}. Run the mining step or specify --library.")
    G, clean = load_null(folder, ALL_TASKS, layers)
    library = make_dict(G, layers, exclude=exclude)
    model = HookedLM(args.model)
    rule = {"restore": "recenter", "shared": "cass", "z_shared": "z_only"}.get(
        args.variant, args.variant
    )
    op = adapt_contextual(
        model,
        library,
        clean,
        ex,
        seed=args.seed,
        rule=rule,
        scale=scale,
        restore_shared=args.variant in ("restore", "shared", "z_shared"),
        solver=GramSolver(library),
    )
    answers = op.generate(model, args.query)
    print(
        json.dumps(
            dict(
                model=args.model,
                variant=args.variant,
                reference=op.rule,
                gain=op.gain,
                shared_coordinate_restored=op.restore_shared,
                layers=layers,
                scale=scale,
                examples=ex,
                support=op.support,
                alignment=op.alignment,
                results=[
                    dict(query=x, answer_line=y.strip().split("\n", 1)[0], generated=y)
                    for x, y in zip(args.query, answers)
                ],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
