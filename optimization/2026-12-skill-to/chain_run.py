"""Run direct and sequential interventions under the same four-example budget."""

import sys
import json
import time
import torch
from bank import HERE, HookedLM, ALL_TASKS, tensorize
from clean_codes import load_bank, mean_operator
from cache import samples, path
from replay import MODEL, identity, canonical
from transfer_to import accuracy, extract, generate, icl_prompt
from ordered import getpath
from adaptive import transform
from chain import probe, routes, serve


def target_operator(lm, name, seed, examples):
    """Reuse a matching TO estimate or extract it from the four inputs on this run."""
    cached = path(MODEL, name, seed)
    if cached.is_file():
        row = torch.load(cached, weights_only=True)
        assert row["examples"] == examples
        return canonical(row["operator"]).to(lm.device)
    lm.model.set_attn_implementation("eager")
    try:
        circuit, _, _ = extract(lm, examples)
        return canonical(tensorize(circuit)).to(lm.device)
    finally:
        lm.model.set_attn_implementation("sdpa")


@torch.no_grad()
def main(splits):
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    bank = load_bank(lm.device)
    start = time.monotonic()
    for split in splits:
        a = HERE / f"clean_codes_{split}.jsonl"
        size = 24 if split == "dev" else 135
        for _ in range(150):
            if a.exists() and len(a.read_text().splitlines()) == size:
                break
            time.sleep(2)
        codes = {(r["task"], r["seed"]): r for r in map(json.loads, a.read_text().splitlines())}
        assert len(codes) == size
        dest = HERE / f"chain_{split}.jsonl"
        done = set()
        if dest.exists():
            done = {(r["task"], r["seed"]) for r in map(json.loads, dest.read_text().splitlines())}
        with dest.open("a") as fp:
            for name, seed, suite, ex, qs in samples(split):
                if (name, seed) in done:
                    continue
                info = codes[name, seed]
                data = torch.load(getpath(name, seed), weights_only=True)
                assert ex == data["examples"]
                assert info["examples"] == [list(p) for p in ex]
                sources = [n for n in ALL_TASKS if n != name]
                mu = mean_operator(bank, sources)
                t = data["full"].to(lm.device)
                direct = {
                    "adaptive": transform(t, mu, info["mode"]),
                    "nodict": transform(t, identity(t), info["basic"]),
                    "to": target_operator(lm, name, seed, ex),
                }
                ops = {n: bank[10][n] for n in sources}
                ends = [
                    n for n in sources if any(n in info[k] for k in ("skill", "cosine", "wrong"))
                ]
                scores, mid = probe(lm, ops, ends, ex)
                choices = routes(scores, info)
                pred = serve(lm, ops, list(choices.values()), direct, [(x, "") for x, _ in qs])
                keys = {**{k: k for k in direct}, **choices}
                acc = {
                    k: accuracy(pred[p], [y for x, y in qs], case_sensitive=suite == "compound")
                    for k, p in keys.items()
                }
                item = dict(
                    task=name,
                    seed=seed,
                    suite=suite,
                    examples=ex,
                    queries=qs,
                    scores=scores,
                    intermediates=mid,
                    choices=choices,
                    predictions=pred,
                    acc=acc,
                )
                # Store the prompt control separately so the original route schema is stable.
                if split == "test":
                    item["icl4_predictions"] = generate(lm, [icl_prompt(ex, x) for x, _ in qs])
                fp.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                fp.flush()
                done.add((name, seed))
                print(
                    split,
                    len(done),
                    name,
                    seed,
                    choices["skill/wide"],
                    round(time.monotonic() - start, 2),
                )
        assert len(done) == size
    print("DONE")


if __name__ == "__main__":
    main(sys.argv[1:])
