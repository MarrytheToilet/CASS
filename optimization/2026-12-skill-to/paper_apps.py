"""Frozen confidence gate on the same twelve supplementary tasks, using a filtered bank."""

import json
import time
import torch
from bank import HERE, HookedLM, ALL_TASKS, tensorize
import clean_bank
import clean_codes
import chain_steer
from replay import MODEL, predict, canonical
from transfer_to import icl_prompt, generate, extract
from application_check import tasks, metric


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    rows = list(tasks())
    assert len(rows) == 36 and len(ALL_TASKS) == 32
    banned = clean_bank.excluded()
    banned.update(x.casefold() for _, _, _, ex, qs in rows for x, _ in ex + qs)
    clean_bank.excluded = lambda: banned
    folder = HERE / "clean_apps"
    clean_bank.CLEAN = clean_codes.CLEAN = chain_steer.CLEAN = folder
    clean_bank.main("apps_counts.json")
    lm = HookedLM(MODEL)
    runner = chain_steer.SkillChain(lm)
    refs = {}
    archived = HERE / "adaptive_apps.jsonl"
    if archived.is_file():
        refs = {
            (r["task"], r["seed"]): r for r in map(json.loads, archived.read_text().splitlines())
        }
    dest = HERE / "paper_apps.jsonl"
    done = set()
    if dest.exists():
        done = {(r["task"], r["seed"]) for r in map(json.loads, dest.read_text().splitlines())}
    start = time.monotonic()
    with dest.open("a") as fp:
        for name, suite, seed, ex, qs in rows:
            if (name, seed) in done:
                continue
            decision = runner.fit(ex, seed, guard=True)
            if (name, seed) in refs:
                reference = refs[name, seed]
                assert reference["examples"] == [list(p) for p in ex] and reference["queries"] == [
                    list(p) for p in qs
                ]
                to_preds = reference["predictions"]["to"]
            else:
                lm.model.set_attn_implementation("eager")
                try:
                    op = canonical(tensorize(extract(lm, ex)[0])).to(lm.device)
                finally:
                    lm.model.set_attn_implementation("sdpa")
                to_preds = []
                chunks = 8 if suite != "mapping" else 50
                for j in range(0, len(qs), chunks):
                    bare = [(x, "") for x, _ in qs[j : j + chunks]]
                    to_preds.extend(predict(lm, {"to": op}, bare)["to"])
            pred = {"to": to_preds, "chain": [], "adaptive": []}
            step = 10 if suite != "mapping" else 50
            for i in range(0, len(qs), step):
                bare = [(x, "") for x, y in qs[i : i + step]]
                ps = runner.generate([x for x, y in bare])
                pred["chain"].extend(ps)
                pred["adaptive"].extend(
                    ps
                    if runner.path == "adaptive"
                    else predict(lm, {"adaptive": runner.direct}, bare)["adaptive"]
                )
            pred["icl4"] = generate(lm, [icl_prompt(ex, x) for x, y in qs], batch_size=10)
            acc = {k: metric(name, suite, v, qs) for k, v in pred.items()}
            rec = dict(
                task=name,
                suite=suite,
                seed=seed,
                examples=ex,
                queries=qs,
                decision=decision,
                predictions=pred,
                acc=acc,
            )
            fp.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            fp.flush()
            done.add((name, seed))
            print(len(done), name, seed, runner.path, round(time.monotonic() - start, 1))
    assert len(done) == 36
    print("ALL_FINISHED")


if __name__ == "__main__":
    run()
