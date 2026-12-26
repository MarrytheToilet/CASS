"""Cache library preferences on reserved historical samples. Evaluate only development."""

import json
import time
import torch
from bank import HERE, HookedLM, mining_sets, ALL_TASKS
from replay import MODEL, predict, answer_nll, identity
from methods import Prior
from adaptive import CONFIG, transform
from cache import samples, path
from ordered import getpath
from skill_transfer import adjust, schedule_ops
from transfer_to import accuracy


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    prior = Prior(lm.device)
    start = time.monotonic()
    prof = HERE / "skill_profiles.json"
    if not prof.exists():
        history = {}
        for i, n in enumerate(ALL_TASKS):
            _, qs = mining_sets(n)
            t = prior.bank[i, 0]
            ops = {k: transform(t, identity(t), k) for k in CONFIG}
            history[n] = answer_nll(lm, ops, qs)
            print("profile", i + 1, n, round(time.monotonic() - start, 1))
        prof.write_text(json.dumps(history, indent=2) + "\n")
    decisions = {
        (r["task"], r["seed"]): r["decisions"]
        for r in map(json.loads, (HERE / "adaptive_dev.jsonl").read_text().splitlines())
    }
    with (HERE / "skill_dev.jsonl").open("x") as out:
        for name, seed, suite, ex, qs in samples("dev"):
            row = torch.load(path(MODEL, name, seed), weights_only=True)
            data = torch.load(getpath(name, seed), weights_only=True)
            assert row["examples"] == data["examples"] == ex
            prior.prepare(row)
            t = data["full"].to(lm.device)
            c = decisions[name, seed]
            key = c["task/all"]
            ops = schedule_ops(t, prior.base["mean"][0], key, c["nodict/all"], prior.op)
            ops.update(adjust(t, prior, key))
            pred = predict(lm, ops, qs, batch=520)
            acc = {
                k: accuracy(v, [y for x, y in qs], case_sensitive=suite == "compound")
                for k, v in pred.items()
            }
            item = dict(
                task=name,
                seed=seed,
                suite=suite,
                examples=ex,
                queries=qs,
                weights=row["weights"],
                nearest=row["nearest"],
                predictions=pred,
                acc=acc,
            )
            out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
            print(name, seed, round(time.monotonic() - start, 1))
    print("DONE")


if __name__ == "__main__":
    main()
