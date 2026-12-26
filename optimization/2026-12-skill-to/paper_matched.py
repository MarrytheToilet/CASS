"""Additional controls on the exact Llama-3.1-8B examples and queries in Table 2.

The endpoint comparisons reuse the locked direct calibration, gate and supplied
examples, with no further development search. No query answer enters selection.
"""

import argparse
import json
import time

import torch

from bank import BASE, HERE, ALL_TASKS, HookedLM
from cache import LAYERS, selected_zlist
from clean_bank import CLEAN
from replay import MODEL
from v2lib import OperatorFactory, generate, icl_prompt, zs_prompt, extract_k, load_null
from chain_steer import SkillChain
from clean_codes import shortlist
from chain import choose, probe, serve
from confidence import needs_search
import icv_all
import single_layer


def cases():
    files = ["chain_confirm", "paper_82", "paper_83"]
    rows = []
    for seed, f in enumerate(files, 81):
        for r in map(json.loads, (HERE / (f + ".jsonl")).read_text().splitlines()):
            assert r["seed"] == seed and len(r["examples"]) == 4
            rows.append(r)
    assert len({(r["task"], r["seed"]) for r in rows}) == len(rows) == 135
    return sorted(rows, key=lambda r: (r["task"], r["seed"]))


def paths(lm, r, runner):
    ex = r["examples"]
    result = r["decision"]
    arms = ("single_skill", "narrow", "cosine", "wrong")
    chosen = dict.fromkeys(arms, "adaptive")
    logged = {
        "adaptive": r["predictions"]["adaptive"],
        result["selected"]: r["predictions"]["chain"],
    }
    candidates = {}
    support = {}
    if needs_search({"mode": "saved", "loss": {"mean/saved": result["loss"]}}):
        sig = extract_k(lm, ex, LAYERS, r["seed"])
        info = shortlist(runner.dictionary, runner.solver, sig, r["seed"])
        assert info["skill"] == result["endpoint_candidates"]
        cutoff = sum(result["loss"]) / 4
        for policy in ("skill", "cosine", "wrong"):
            end = info[policy]
            assert len(end) == len(info["skill"]) and set(end) <= set(runner.names)
            support[policy] = end
            ordered = [n for n in runner.names if n in end]
            scores, _ = probe(lm, runner.ops, ordered, ex)
            candidates[policy] = len(scores)
            path = choose(scores, end, cutoff)
            if policy == "skill":
                assert (
                    path == result["selected"] and len(scores) == result["candidates"]
                ), (path, result)
                chosen["single_skill"] = choose(scores, end, cutoff, mode="single")
                chosen["narrow"] = choose(scores, end, cutoff, mode="narrow")
            else:
                chosen[policy] = path
        for path in dict.fromkeys(chosen.values()):
            if path not in logged:
                bare = [(x, "") for x, _ in r["queries"]]
                logged[path] = serve(lm, runner.ops, [path], {}, bare)[path]
    else:
        assert result["selected"] == "adaptive" and not result["candidates"]
    return dict(
        predictions={k: logged[v] for k, v in chosen.items()},
        choices=chosen,
        support=support,
        candidates=candidates,
    )


def vectors(lm, r, runner, means, settings, zero):
    ex, qs = r["examples"], r["queries"]
    prompts = [zs_prompt(x) for x, _ in qs]
    if r["task"] not in zero:
        zero[r["task"]] = (prompts, generate(lm, prompts))
    assert zero[r["task"]][0] == prompts
    preds = {
        "zero": zero[r["task"]][1],
        "icl1": generate(lm, [icl_prompt(ex[:1], x) for x, _ in qs]),
    }
    rep = single_layer.representations(lm, ex, settings["heads"])
    for method in single_layer.METHODS:
        layer = settings["layers"][method]

        def op(h, method=method, layer=layer):
            return single_layer.edit(rep, method, layer - 1, h)

        preds[method] = generate(lm, prompts, [op], [layer], "prefill")
    preds["icv_all"] = icv_all.predict(lm, icv_all.paired_direction(lm, ex), 0.05, qs)
    sig = extract_k(lm, ex, LAYERS, r["seed"])
    zl = selected_zlist(runner.dictionary, sig["null"])
    code = runner.solver.solve(zl)
    fac = OperatorFactory(runner.dictionary, code, zl, means)
    for k, g in (("z_only", 0.0), ("two_layer", 1.0)):
        ops, ls = fac.ops("context_residual", 1.5, g)
        preds[k] = generate(lm, prompts, ops, ls, "prefill")
    return dict(predictions=preds)


@torch.no_grad()
def run(groups):
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    settings = json.loads((BASE / "single_layer_dev.json").read_text())
    _, means = load_null(CLEAN, ALL_TASKS, LAYERS)
    cached = {}
    for group in groups:
        dest = HERE / ("paper_" + group + ".jsonl")
        done = set()
        if dest.exists():
            done = {
                (a["task"], a["seed"])
                for a in map(json.loads, dest.read_text().splitlines())
            }
        start = time.monotonic()
        prev = "-"
        with dest.open("a") as fp:
            for r in cases():
                name = r["task"]
                key = (name, r["seed"])
                if key in done:
                    continue
                omit = name if name in ALL_TASKS else None
                if omit != prev:
                    runner = SkillChain(lm, exclude=omit)
                    prev = omit
                assert name not in runner.ops
                record = (
                    paths(lm, r, runner)
                    if group == "paths"
                    else vectors(lm, r, runner, means, settings, cached)
                )
                assert all(
                    len(v) == len(r["queries"]) for v in record["predictions"].values()
                )
                record.update(
                    {k: r[k] for k in ("task", "suite", "seed", "examples", "queries")}
                )
                fp.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                fp.flush()
                done.add(key)
                print(
                    group,
                    len(done),
                    name,
                    r["seed"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        assert len(done) == 135
        print("DONE", group)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", nargs="+", choices=("paths", "vectors"))
    run(p.parse_args().groups)
