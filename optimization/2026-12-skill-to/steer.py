"""Fit an attention update once from four examples and answer bare queries."""

import argparse
import json
from pathlib import Path

import torch
from bank import HERE, HookedLM
from correction import load_mean
from adaptive import fold_scores, choose, transform
from ordered import extract
from replay import MODEL, predict, identity


def get_mean(device, exclude=None, source=None):
    if exclude is not None:
        bank = HERE / "bank" / MODEL
        if not (bank / (exclude + ".pt")).is_file():
            raise ValueError("Exclusion requires the individual library tensors from bank.py")
        return load_mean(bank, target=exclude, device=device)
    p = source or HERE / "reference.pt"
    if p.is_file():
        saved = torch.load(p, map_location="cpu", weights_only=True)
        if saved["model"] != MODEL or len(set(saved["tasks"])) != 32:
            raise ValueError("Unexpected model or library")
        return saved["reference"].to(device)
    if source is not None:
        raise FileNotFoundError(p)
    return load_mean(HERE / "bank" / MODEL, target=None, device=device)


@torch.no_grad()
def fit(lm, examples, reference, reuse=False):
    if (
        len(examples) != 4
        or len({x for x, y in examples}) != 4
        or not all(isinstance(z, str) and z.strip() for pair in examples for z in pair)
    ):
        raise ValueError("Provide four distinct inputs with nonempty text answers")
    lm.model.set_attn_implementation("eager")
    try:
        tensors = extract(lm, examples, reuse=reuse)
    finally:
        lm.model.set_attn_implementation("sdpa")
    losses = fold_scores(lm, tensors["fold"], reference, examples)
    mode = choose(losses, "mean", "all")
    simple = choose(losses, "simple", "all")
    full = tensors["full"]
    return dict(
        task=transform(full, reference, mode),
        nodict=transform(full, identity(full), simple),
        ordered=full,
        choice=mode,
        simple_choice=simple,
        loss=losses,
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--examples", type=Path, help="JSON array of four input/output objects")
    mode.add_argument("--load", type=Path, help="Use an existing task operator for new queries")
    p.add_argument("--save", type=Path, help="Save the fitted operator for later queries")
    p.add_argument("--query", action="append", required=True)
    p.add_argument(
        "--reuse-prefixes",
        action="store_true",
        help="Experimental shortcut. Can change calibration and output.",
    )
    p.add_argument("--exclude", help="Name of the target when it belongs to the library")
    p.add_argument("--reference", type=Path, help="Full mean for genuinely new tasks")
    args = p.parse_args()
    if args.reference and args.exclude:
        p.error("Use the full reference only for new targets")
    if args.load and any([args.reference, args.exclude, args.save, args.reuse_prefixes]):
        p.error("Only --query is used with --load")
    if args.save and args.save.exists():
        p.error("Choose an unused file for --save")
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    if args.load:
        state = torch.load(args.load, map_location=lm.device, weights_only=True)
        if state["model"] != MODEL or tuple(state["task"].shape) != (32, 7, 32, 129):
            raise ValueError("Task state does not match this checkpoint")
    else:
        examples = [(r["input"], r["output"]) for r in json.loads(args.examples.read_text())]
        ref = get_mean(lm.device, args.exclude, args.reference)
        state = fit(lm, examples, ref, reuse=args.reuse_prefixes)
        if args.save:
            with args.save.open("xb") as f:
                torch.save(dict(model=MODEL, choice=state["choice"], task=state["task"].cpu()), f)
    texts = predict(lm, {"adaptive": state["task"]}, [(x, "") for x in args.query])["adaptive"]
    print(
        json.dumps(
            dict(
                choice=state["choice"],
                answers=[
                    dict(query=x, output=y.strip().split("\n")[0])
                    for x, y in zip(args.query, texts)
                ],
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
