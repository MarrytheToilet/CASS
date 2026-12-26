"""Target-only controls. Same examples, gold labels, inference batch sizes, no historical source."""

import json
import time
import torch
from bank import HERE, HookedLM
from ordered import extract
from adaptive import fold_scores, choose, transform
from replay import MODEL, identity, predict
import chain_confirm as trial


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    path = HERE / "paper_direct.jsonl"
    start = time.monotonic()
    done = set()
    if path.exists():
        done = {(r["task"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
    with path.open("a") as f:
        for s in [81, 82, 83]:
            trial.SEED = s
            for name, suite, ex, qs in trial.tasks():
                if (name, s) in done:
                    continue
                lm.model.set_attn_implementation("eager")
                try:
                    est = extract(lm, ex)
                finally:
                    lm.model.set_attn_implementation("sdpa")
                ref = identity(est["full"])
                mode = choose(fold_scores(lm, est["fold"], ref, ex), "simple", "all")
                arms = {
                    "single": est["single"],
                    "gold": est["full"],
                    "identity": transform(est["full"], ref, mode),
                }
                pred = {}
                for k, v in arms.items():
                    pred.update(predict(lm, {k: v}, [(x, "") for x, y in qs]))
                f.write(
                    json.dumps(
                        dict(
                            task=name,
                            suite=suite,
                            seed=s,
                            examples=ex,
                            queries=qs,
                            mode=mode,
                            predictions=pred,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                f.flush()
                done.add((name, s))
                print(len(done), s, name, round(time.monotonic() - start, 1))
    assert len(done) == 135
    print("DONE")


if __name__ == "__main__":
    run()
