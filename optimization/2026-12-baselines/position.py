"""TO restricted to the last prompt token, plus an optional paired timing study.

Run the --timing mode alone on the GPU. The full and last-only TO use exactly
the same saved pseudo-labels from transfer_to.py. CASS uses the original cache.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import time

import torch

from transfer_to import (HERE, CFG, core, generation, group_inputs, HookedLM, generate,
                         accuracy, zs_prompt, get_task, demos)
from retrieval import (LAYERS, V2, ALL_TASKS, load_null, make_dict, selected_zlist,
                       GramSolver, OperatorFactory)


def rebuild(lm, row):
    pairs = row["examples"]
    assert row["used"] == 4
    raw = []
    lm.model.set_attn_implementation("eager")
    try:
        for i, ((x, _), out) in enumerate(zip(pairs, row["pseudo"])):
            label = out.split("\n", 1)[0] or out[:1]
            ctx = pairs[:i] + pairs[i+1:]
            sample = core._extract_one_sample(lm.model, lm.tok, [dict(input=a, output=b) for a,b in ctx],
                                              dict(input=x), label, CFG, keep_on_device=True)
            assert sample is not None
            raw.append(sample)
    finally:
        lm.model.set_attn_implementation("sdpa")
    return core._aggregate_circuits(raw, CFG)


def last_slot(full, template, content):
    # Use the same slot rank and batching as in the all-position arm. Some
    # inputs change template tokenization even when the text template is fixed.
    assert max(template) > max(content, default=-1)
    last = {l: [r for r in rec if r["token_idx"] == max(template)] for l, rec in full.items()}
    assert len({len(v) for v in last.values()}) == 1 and len(last[0]) in (0, 1)
    return last


@contextmanager
def hooks(lm, method, prompt, output=None, ops=None):
    handles = []
    try:
        if method == "cass":
            for layer, op in zip(LAYERS, ops):
                def last(mod, args, out, fn=op):
                    x = out[0] if isinstance(out, tuple) else out
                    if x.shape[1] > 1:
                        x[:, -1] = fn(x[:, -1]).to(x.dtype)
                handles.append(lm.layers[layer-1].register_forward_hook(last))
        else:
            hd = lm.model.config.head_dim
            for l, block in enumerate(lm.layers):
                proj = block.self_attn.o_proj
                handles.append(proj.register_forward_hook(generation._make_prompt_replay_hook(prompt[l], hd)))
                if method == "to_loo":
                    handles.append(proj.register_forward_hook(generation._make_gen_replay_hook(output[l], [0], hd)))
        yield
    finally:
        for h in handles:
            h.remove()


def cass_ops(row, data, cache):
    contrasts, means = data
    name = row["task"]
    D = make_dict(contrasts, LAYERS, exclude=name if row["suite"] == "loto" else None)
    sig = torch.load(cache / f"k4_{name}_{row['seed']}.pt", weights_only=True)
    zl = selected_zlist(D, {l: sig["null"][l] for l in LAYERS})
    code = GramSolver(D).solve(zl)
    ops, ls = OperatorFactory(D, code, zl, means).ops("context_residual", 1.5, 1.)
    assert ls == LAYERS
    return ops


def measure(lm, row, circuit, ops, warmup):
    # Two requests per task. Fix token count, cache, dtype and decoding backend.
    methods = ["cass", "to_loo", "to_last"]
    rng = random.Random(20261224 + sum(map(ord, row["task"])))
    results = []
    for x, y in row["queries"][:2]:
        tokens = lm.tok(zs_prompt(x), return_tensors="pt").to(lm.device)
        template, content = next(iter(group_inputs(lm.tok, [(x, y)])))
        full = core._build_prompt_records(circuit, template, content, CFG)
        last = last_slot(full, template, content)
        output = core._build_gen_records(circuit, CFG)
        assert all(len(v)==1 and v[0]["broadcast"] for v in output.values())
        for l in full:
            for rec in full[l]+output[l]+last[l]:
                for k in ("w","context_heads"):
                    rec[k] = rec[k].to(device=lm.device,dtype=lm.model.dtype)
        for repeat in range(3 if warmup else 1):
            rng.shuffle(methods)
            ms = {}
            for method in methods:
                with hooks(lm, method, last if method=="to_last" else full, output, ops):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    out = lm.model.generate(**tokens, min_new_tokens=8, max_new_tokens=8,
                                            do_sample=False, use_cache=True, pad_token_id=lm.tok.pad_token_id)
                    torch.cuda.synchronize()
                    ms[method] = 1000*(time.perf_counter()-start)
                    assert out.shape[1] == tokens.input_ids.shape[1]+8
        results.append(dict(x=x, millis=ms, n=tokens.input_ids.shape[1], order=methods.copy()))
        warmup = False
    return dict(task=row["task"], seed=row["seed"], suite=row["suite"], gpu=torch.cuda.get_device_name(),
                requests=results)


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--timing", action="store_true")
    cli.add_argument("--signatures", type=Path, default=V2 / "sig")
    args = cli.parse_args()
    torch.set_num_threads(2)
    lm = HookedLM("llama31-8b")
    start = time.monotonic()
    ledger = HERE / ("timings.jsonl" if args.timing else "to_last.jsonl")
    done = set()
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["seed"]))
    if args.timing:
        data = load_null(V2 / "llama_null3", ALL_TASKS, LAYERS)
    warmup = True
    with ledger.open("a") as log:
        for line in (HERE/"to_loo.jsonl").read_text().splitlines():
            row = json.loads(line)
            name, seed, suite = row["task"], row["seed"], row["suite"]
            if (name, seed) in done or (args.timing and seed != 20):
                continue
            task = get_task(name)
            assert row["examples"] == [list(z) for z in demos(task, seed, 4)]
            queries = task.eval_queries
            assert row["queries"] == [list(z) for z in queries]
            circuit = rebuild(lm, row)
            if args.timing:
                result = measure(lm, row, circuit, cass_ops(row, data, args.signatures), warmup)
                warmup = False
            else:
                pred = [None]*len(queries)
                inactive = 0
                for (template, content), idx in group_inputs(lm.tok, queries).items():
                    full = core._build_prompt_records(circuit, template, content, CFG)
                    last = last_slot(full, template, content)
                    if not last[0]:
                        inactive += len(idx)
                    with hooks(lm, "to_last", last):
                        texts = generate(lm, [zs_prompt(queries[i][0]) for i in idx])
                    for i, text in zip(idx, texts):
                        pred[i] = text
                assert all(isinstance(t, str) for t in pred)
                acc = accuracy(pred,[y for x,y in queries],case_sensitive=suite=="compound")
                result = dict(row, config="to_last", acc=acc, predictions=pred, inactive=inactive)
            log.write(json.dumps(result, ensure_ascii=False)+"\n")
            log.flush()
            done.add((name, seed))
            print(len(done),name,seed,round(time.monotonic()-start,1))
    assert len(done)==(45 if args.timing else 135)
    print("DONE")


if __name__ == "__main__":
    main()
