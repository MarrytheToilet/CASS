"""Complete the retrieval × search-space comparison using identical cosine scores.

A maximum over a subset stays unchanged if the unrestricted winner belongs
to the subset. Direct is always admissible. Otherwise re-score the full list
with identical batch shapes and verify the broad decision before restricting it.
"""

import json

import torch
from bank import ALL_TASKS, HERE, HookedLM
from chain import choose, probe, serve
from clean_codes import load_bank
from paper_matched import cases
from replay import MODEL


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    ops = load_bank(lm.device)[10]
    by_key = {
        (r["task"], r["seed"]): r
        for r in map(json.loads, (HERE / "paper_paths.jsonl").read_text().splitlines())
    }
    assert len(by_key) == 135
    out = HERE / "paper_restrict.jsonl"
    done = set()
    if out.exists():
        done = {
            (r["task"], r["seed"])
            for r in map(json.loads, out.read_text().splitlines())
        }
    with out.open("a") as ledger:
        for r in cases():
            key = (r["task"], r["seed"])
            src = by_key[key]
            if key in done:
                continue
            assert all(r[t] == src[t] for t in ("examples", "queries", "suite"))
            end = src["support"].get("cosine", [])
            wide = src["choices"]["cosine"]
            choice = {"cosine_single": wide, "cosine_narrow": wide}
            record = {k: r[k] for k in ("task", "seed", "suite", "examples", "queries")}
            predictions = {
                "adaptive": r["predictions"]["adaptive"],
                wide: src["predictions"]["cosine"],
            }
            record["support"] = end
            record["scores"] = {}
            if "|" in wide:
                legal = {k: ops[k] for k in ALL_TASKS if k != r["task"]}
                cutoff = sum(r["decision"]["loss"]) / 4
                ordered = [k for k in legal if k in end]
                scores, _ = probe(lm, legal, ordered, r["examples"])
                assert len(scores) == src["candidates"]["cosine"]
                assert choose(scores, end, cutoff) == wide
                record["scores"] = {
                    k: v for k, v in scores.items() if k.split("|")[0] in end
                }
                for mode in ("single", "narrow"):
                    p = choose(scores, end, cutoff, mode=mode)
                    choice["cosine_" + mode] = p
                    if p not in predictions:
                        bare = [(x, "") for x, _ in r["queries"]]
                        predictions[p] = serve(lm, legal, [p], {}, bare)[p]
                print(key, wide, choice)
            record["choices"] = choice
            record["predictions"] = {k: predictions[p] for k, p in choice.items()}
            ledger.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            ledger.flush()
            done.add(key)
    assert done == set(by_key)
    print("DONE restrict", len(done))


if __name__ == "__main__":
    run()
