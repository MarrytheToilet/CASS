"""Count reusable causal prefixes and the unpadded extraction tokens saved."""

from types import SimpleNamespace
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer
from ordered import encode, prefix_indices
from cache import samples
from bank import HERE
from cass.config import MODEL_PATHS
from replay import MODEL
from application_check import tasks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "prefix_counts.json")
    args = cli.parse_args()
    lm = SimpleNamespace(
        tok=AutoTokenizer.from_pretrained(MODEL_PATHS[MODEL], local_files_only=True)
    )
    groups = {split: samples(split) for split in ["dev", "test", "fresh"]}
    groups["applications"] = tasks()
    results = {}
    for group, iterator in groups.items():
        n = matched = before = after = 0
        for _, _, _, ex, _ in iterator:
            data = encode(lm, ex)
            use = prefix_indices(data) is not None
            n += 1
            matched += int(use)
            before += sum(len(r[0]) for r in data)
            after += sum(len(r[0]) for r in (data[:24] if use else data))
        results[group] = dict(cells=n, reusable=matched, original=before, reuse=after)
        print(group, results[group], round(1 - after / before, 5))
    if args.output.exists():
        assert json.loads(args.output.read_text()) == results
    else:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
