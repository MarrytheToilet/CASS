"""Exhaustive search and equal-size uniform shortlists on the locked gated draws."""

import json
import time

import torch
from bank import ALL_TASKS, HERE, HookedLM
from chain import choose, probe, serve
from clean_codes import load_bank
from paper_matched import cases
from replay import MODEL
from endpoint_weights import uniform_weights


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    ops = load_bank(lm.device)[10]
    out = HERE / "paper_full.jsonl"
    done = set()
    if out.exists():
        done = {
            (r["task"], r["seed"])
            for r in map(json.loads, out.read_text().splitlines())
        }
    start = time.monotonic()
    with out.open("a") as fp:
        for r in cases():
            key = r["task"], r["seed"]
            if key in done:
                continue
            d = r["decision"]
            legal = {k: ops[k] for k in ALL_TASKS if k != r["task"]}
            names = list(legal)
            end = d["endpoint_candidates"]
            record = {k: r[k] for k in ("task", "seed", "suite", "examples", "queries")}
            scores = {}
            limit = sum(d["loss"]) / 4
            if end:
                scores, _ = probe(lm, legal, names, r["examples"])
                assert len(scores) == len(names) ** 2
            record["scores"] = scores
            record["replay"] = choose(scores, end, limit)
            full = choose(scores, names, limit)
            single = choose(scores, names, limit, mode="single")
            weights = uniform_weights(scores, names, len(end), limit)
            record.update(full=full, full_single=single, uniform=weights)
            known = {
                "adaptive": r["predictions"]["adaptive"],
                d["selected"]: r["predictions"]["chain"],
            }
            paths = list(dict.fromkeys([full, single, *weights]))
            bare = [(x, "") for x, _ in r["queries"]]
            for path in paths:
                if path not in known:
                    known[path] = serve(lm, legal, [path], {}, bare)[path]
            record["predictions"] = {p: known[p] for p in paths}
            fp.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            done.add(key)
            print(
                "full",
                len(done),
                *key,
                len(scores),
                len(weights),
                record["replay"] == d["selected"],
                round(time.monotonic() - start, 1),
            )
    assert len(done) == 135
    print("DONE full", len(done))


if __name__ == "__main__":
    run()
