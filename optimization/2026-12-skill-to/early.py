"""Two-layer CASS at the final colon and earlier Q/A template positions.

This experiment needs no attention statistics or Task Operator hooks.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import random
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "2026-11-v2"
sys.path.insert(0, str(V2))
from v2lib import (  # noqa: E402
    ALL_TASKS,
    SUITES,
    DEV_TASKS,
    GramSolver,
    OperatorFactory,
    accuracy,
    get_task,
    demos,
    load_null,
    make_dict,
    selected_zlist,
    zs_prompt,
)
from cass.tasks import build_pair_prompts, build_fewshot_pair_prompts  # noqa: E402
from cass.models import HookedLM  # noqa: E402
from common import dev_split  # noqa: E402

LAYERS = [12, 16]
POS = {"newline": -3, "A": -2, "colon": -1}
EARLY = ("A", "newline")
STORE = HERE / "early_bank"
PROFILE = HERE / "early_profile.json"
PLAN = HERE / "early_plan.json"
GAINS = (0.5, 1.0, 1.5)
ARMS = ("cass", "fixed", "nearest", "skill", "skill_z", "both", "raw", "replace")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def hidden(lm, prompts, batch):
    capture = {level_id: [] for level_id in LAYERS}
    handles = []
    try:
        for level_id in LAYERS:

            def save(mod, inputs, out, level=level_id):
                h = out[0] if isinstance(out, tuple) else out
                capture[level].append(h[:, -3:].detach().clone().cpu().float())

            handles.append(lm.layers[level_id - 1].register_forward_hook(save))
        for offset in range(0, len(prompts), batch):
            tokens = lm.tok(prompts[offset : offset + batch], padding=True, return_tensors="pt")
            expected = lm.tok.encode("\nA:", add_special_tokens=False)
            # A trailing punctuation mark and the newline occasionally share a token.
            assert (
                len(expected) == 3
                and (tokens.input_ids[:, -2:] == torch.tensor(expected[1:])).all()
            )
            for token in tokens.input_ids[:, -3].unique().tolist():
                assert lm.tok.decode([token]).endswith("\n")
            lm.model.model(**tokens.to(lm.device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {level_id: torch.cat(parts, 0) for level_id, parts in capture.items()}


def add(delta):
    return lambda h: h.float() + delta


@contextmanager
def install(lm, arms, bs):
    handles = []
    try:
        for i, level_id in enumerate(LAYERS):

            def apply(mod, inputs, out, idx=i):
                h = out[0] if isinstance(out, tuple) else out
                if h.size(1) == 1:
                    return
                assert len(arms) * bs == len(h)
                for j, edits in enumerate(arms.values()):
                    for pos, ops in edits.items():
                        x = h[j * bs : (j + 1) * bs, POS[pos]]
                        x.copy_(ops[idx](x).to(x.dtype))

            handles.append(lm.layers[level_id - 1].register_forward_hook(apply))
        yield
    finally:
        for handle in handles:
            handle.remove()


def run(lm, arms, qs, score=False):
    prompts = [zs_prompt(x) for x, y in qs]
    inputs = lm.tok(prompts, return_tensors="pt", padding=True).to(lm.device)
    length = inputs.input_ids.size(1)
    rep = {k: v.repeat(len(arms), 1) for k, v in inputs.items()}
    with install(lm, arms, len(qs)):
        if score:
            # The library ranks earlier positions by first answer token loss.
            labels = torch.tensor(
                [lm.tok.encode(" " + y, add_special_tokens=False)[0] for x, y in qs],
                device=lm.device,
            )
            last = lm.model.model(**rep, use_cache=False).last_hidden_state[:, -1]
            loss = F.cross_entropy(
                lm.model.lm_head(last).float(), labels.repeat(len(arms)), reduction="none"
            )
            return dict(zip(arms, loss.view(len(arms), len(qs)).mean(1).tolist()))
        outputs = lm.model.generate(
            **rep,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
            pad_token_id=lm.tok.pad_token_id,
        )
        texts = lm.tok.batch_decode(outputs[:, length:], skip_special_tokens=True)
        return {k: texts[j * len(qs) : (j + 1) * len(qs)] for j, k in enumerate(arms)}


def save_once(p, data):
    if p.exists():
        assert json.loads(p.read_text()) == data
    else:
        p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def mine(lm):
    STORE.mkdir(exist_ok=True)
    profiles = {}
    for i, name in enumerate(ALL_TASKS):
        dest = STORE / (name + ".pt")
        if not dest.exists():
            data = get_task(name).dict_pool
            reserve, pool = data[:16], data[16:]
            assert len(pool) >= 100 and not {x for x, _ in reserve} & {x for x, _ in pool}
            pp, _ = build_pair_prompts(pool, 100, 10, random.Random(7000))
            hp = hidden(lm, pp, 16)
            hz = hidden(lm, [zs_prompt(x) for x, y in pool[:100]], 25)
            g = {level_id: hp[level_id] - hz[level_id] for level_id in LAYERS}
            # Local utility proxy for position selection. Only this entry's
            # own data is used, independent of which task will be held out.
            ops = {
                p: [add(g[level_id][:, idx].mean(0).to(lm.device)) for level_id in LAYERS]
                for p, idx in POS.items()
            }
            arms = {"colon": {"colon": ops["colon"]}}
            for p in EARLY:
                arms[p] = {"colon": ops["colon"], p: ops[p]}
            nll = run(lm, arms, reserve, True)
            payload = dict(
                g={level_id: z.half() for level_id, z in g.items()},
                means={level_id: z.mean(0) for level_id, z in hp.items()},
                nll=nll,
            )
            torch.save(payload, dest.with_suffix(".partial.pt"))
            dest.with_suffix(".partial.pt").replace(dest)
        profiles[name] = torch.load(dest, weights_only=True)["nll"]
        print(i + 1, name, profiles[name])
    save_once(PROFILE, profiles)


def tables():
    result = {"colon": load_null(V2 / "llama_null3", ALL_TASKS, LAYERS)}
    for p in EARLY:
        result[p] = ({level_id: {} for level_id in LAYERS}, {})
    for n in ALL_TASKS:
        d = torch.load(STORE / (n + ".pt"), weights_only=True)
        for p in EARLY:
            g, m = result[p]
            m[n] = {level_id: d["means"][level_id][POS[p]].numpy() for level_id in LAYERS}
            for level_id in LAYERS:
                g[level_id][n] = d["g"][level_id][:, POS[p]].float().numpy()
    return result


def settings(profile, weights, nearest):
    def select(w):
        return min(("colon",) + EARLY, key=lambda p: sum(a * profile[n][p] for n, a in w.items()))

    return dict(skill=select(weights), nearest=select({nearest: 1.0}))


def target(lm, examples, seed, lookup):
    prompts, _ = build_fewshot_pair_prompts(examples, random.Random(9000 + seed), n_reps=6)
    pos = hidden(lm, prompts, 24)
    zero = hidden(lm, [zs_prompt(x) for x, y in examples], 4)
    result = {}
    for p, idx in POS.items():
        raw = {
            level_id: pos[level_id][:, idx].reshape(4, 6, -1).mean(1) - zero[level_id][:, idx]
            for level_id in LAYERS
        }
        if p == "colon" and seed in (20, 21, 22):
            # Use the exact reference signature for the original CASS update.
            path = V2 / "sig" / f"k4_{lookup['name']}_{seed}.pt"
            ref = torch.load(path, weights_only=True)["null"]
            assert all(torch.equal(raw[level_id], ref[level_id]) for level_id in LAYERS)
        d, solver, means = lookup[p]
        zl = selected_zlist(d, raw)
        code = solver.solve(zl)
        factory = OperatorFactory(d, code, zl, means)
        result[p] = (
            factory,
            [raw[level_id].mean(0).to(lm.device) for level_id in LAYERS],
            [pos[level_id][:, idx].mean(0).to(lm.device) for level_id in LAYERS],
        )
        if p == "colon":
            z = np.mean(zl, axis=0)
            nearest = max(
                d.task_names,
                key=lambda n: d.anchors[n] @ z / max(np.linalg.norm(d.anchors[n]), 1e-12),
            )
            weights = dict(zip(code.support, map(float, factory.w)))
    return result, nearest, weights


def edits(obj, positions, gain, kind="full"):
    final = obj["colon"][0].ops("context_residual", 1.5, 1.0)[0]
    arms = {"colon": final}
    for p in positions:
        if p == "colon":
            continue
        fac, raw, clean = obj[p]
        if kind == "raw":
            ops = [add(gain * v) for v in raw]
        elif kind == "replace":
            ops = [lambda h, v=v: v.expand_as(h) for v in clean]
        else:
            ops = fac.ops("context_residual", gain, float(kind != "z"))[0]
        arms[p] = ops
    return arms


def make_arms(obj, selection, plan):
    if plan is None:
        arms = {"cass": edits(obj, [], 0)}
        for p in EARLY:
            for gain in GAINS:
                arms[f"{p}:{gain}"] = edits(obj, [p], gain)
        return arms
    g = plan["gain"]
    pos = [selection["skill"]]
    return {
        "cass": edits(obj, [], 0),
        "fixed": edits(obj, [plan["fixed"]], g),
        "nearest": edits(obj, [selection["nearest"]], g),
        "skill": edits(obj, pos, g),
        "skill_z": edits(obj, pos, g, "z"),
        "both": edits(obj, EARLY, g),
        "raw": edits(obj, pos, g, "raw"),
        "replace": edits(obj, pos, g, "replace"),
    }


def choose(rows):
    assert len(rows) == 24
    scores = {k: statistics.mean(r["acc"][k] for r in rows) for k in rows[0]["acc"]}
    best = max([k for k in scores if k != "cass"], key=scores.get)
    p, g = best.split(":")
    return dict(fixed=p, gain=float(g), scores=scores, profile_hash=sha(PROFILE))


def evaluate(lm, split):
    dev = split == "dev"
    plan = None if dev else json.loads(PLAN.read_text())
    if plan:
        assert plan["profile_hash"] == sha(PROFILE)
    profile = json.loads(PROFILE.read_text())
    data = tables()
    start = time.monotonic()
    path = HERE / f"early_{split}.jsonl"
    records = {}
    if path.exists():
        for row in map(json.loads, path.read_text().splitlines()):
            records[row["task"], row["seed"]] = row
            if not dev:
                assert row["plan"] == sha(PLAN)
    old = "start"
    with path.open("a") as fp:
        for group, names in SUITES:
            for name in names:
                if (name in DEV_TASKS) != dev:
                    continue
                task = get_task(name)
                for seed in {"dev": [10, 11], "test": [20, 21, 22], "fresh": [61, 62, 63]}[split]:
                    if (name, seed) in records:
                        continue
                    ex, qs = (
                        dev_split(task, seed) if dev else (demos(task, seed, 4), task.eval_queries)
                    )
                    exclude = name if group == "loto" else None
                    if old != exclude:
                        table = {}
                        for p, (g, m) in data.items():
                            d = make_dict(g, LAYERS, exclude=exclude)
                            table[p] = (d, GramSolver(d), m)
                        old = exclude
                    assert all(name not in table[p][0].task_names for p in POS)
                    table["name"] = name
                    obj, nn, w = target(lm, ex, seed, table)
                    sel = settings(profile, w, nn)
                    arms = make_arms(obj, sel, plan)
                    preds = run(lm, arms, qs)
                    acc = {
                        k: accuracy(v, [y for _, y in qs], case_sensitive=group == "compound")
                        for k, v in preds.items()
                    }
                    row = dict(
                        task=name,
                        suite=group,
                        seed=seed,
                        examples=ex,
                        queries=qs,
                        support=w,
                        nearest=nn,
                        positions=sel,
                        predictions=preds,
                        acc=acc,
                    )
                    if not dev:
                        row["plan"] = sha(PLAN)
                    records[name, seed] = row
                    fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    fp.flush()
                    print(split, len(records), name, seed, round(time.monotonic() - start, 1))
    if dev:
        save_once(PLAN, choose(list(records.values())))
    else:
        assert len(records) == 135


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("steps", nargs="+", choices=["mine", "dev", "test", "fresh"])
    args = cli.parse_args()
    torch.set_num_threads(2)
    lm = HookedLM("llama31-8b")
    for step in args.steps:
        if step == "mine":
            mine(lm)
        else:
            evaluate(lm, step)
    print("DONE")


if __name__ == "__main__":
    main()
