"""Cache target-only calibration losses and clean library shortlists. No test scoring."""

import sys
import json
import time
import random
import torch
import numpy as np
from bank import HERE, HookedLM, ALL_TASKS
from cache import LAYERS, make_dict, load_null, GramSolver, samples, library_weights, selected_zlist
from clean_bank import CLEAN
from replay import MODEL
from v2lib import extract_k
from ordered import getpath
from adaptive import fold_scores, choose


def load_bank(device):
    data = {n: torch.load(CLEAN / (n + ".pt"), weights_only=True) for n in ALL_TASKS}
    assert all(data[n]["name"] == n for n in ALL_TASKS)
    return {k: {n: r[k].to(device) for n, r in data.items()} for k in (3, 10)}


def mean_operator(bank, names):
    return torch.stack([bank[3][n] for n in names]).mean(0)


def shortlist(D, solver, sig, seed):
    info = library_weights(D, solver, sig)
    sparse = sorted(info["weights"], key=info["weights"].get, reverse=True)
    z = np.mean(selected_zlist(D, sig["null"]), axis=0)
    sim = {
        n: float(D.anchors[n] @ z / max(np.linalg.norm(D.anchors[n]), 1e-12)) for n in D.task_names
    }
    ranking = sorted(sim, key=sim.get, reverse=True)
    assert ranking[0] == info["nearest"]
    # Identical shortlist size for all retrieval methods. Only task-independent
    # seed information is used for randomization.
    other = [n for n in D.task_names if n not in sparse]
    rng = random.Random(14321 + seed)
    rng.shuffle(other)
    return dict(skill=sparse, cosine=ranking[: len(sparse)], wrong=other[: len(sparse)], **info)


@torch.no_grad()
def main(splits):
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    G, _ = load_null(CLEAN, ALL_TASKS, LAYERS)
    bank = load_bank(lm.device)
    start = time.monotonic()
    previous = "-"
    for split in splits:
        dest = HERE / f"clean_codes_{split}.jsonl"
        done = set()
        if dest.exists():
            done = {(r["task"], r["seed"]) for r in map(json.loads, dest.read_text().splitlines())}
        with dest.open("a") as fp:
            for name, seed, suite, ex, _ in samples(split):
                if (name, seed) in done:
                    continue
                omit = name if name in ALL_TASKS else None
                if previous != omit:
                    D = make_dict(G, LAYERS, exclude=omit)
                    solver = GramSolver(D)
                    previous = omit
                    mu = mean_operator(bank, [n for n in ALL_TASKS if n != name])
                assert name not in D.task_names
                sig = extract_k(lm, ex, LAYERS, seed)
                info = shortlist(D, solver, sig, seed)
                data = torch.load(getpath(name, seed), weights_only=True)
                assert data["examples"] == ex
                loss = fold_scores(lm, data["fold"].to(lm.device), mu, ex)
                mode = choose(loss, "mean", "all")
                basic = choose(loss, "simple", "all")
                payload = dict(
                    task=name,
                    seed=seed,
                    suite=suite,
                    examples=ex,
                    loss=loss,
                    mode=mode,
                    basic=basic,
                    **info,
                )
                fp.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
                fp.flush()
                done.add((name, seed))
                print(split, len(done), name, seed, round(time.monotonic() - start, 1))
        assert len(done) == (24 if split == "dev" else 135)
    print("DONE")


if __name__ == "__main__":
    main(sys.argv[1:])
