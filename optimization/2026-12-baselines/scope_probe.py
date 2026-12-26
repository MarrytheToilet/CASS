"""Exploratory position ablations on the same draws as Table 11.

Generate all variants in one batch per query layout. Replay uses the upstream
hooks. Each arm has an attention-position mask and an optional last-token
residual update. The four replayed reference arms check for batch drift.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

import torch
from position import rebuild
from transfer_to import (HERE, CFG, core, generation, group_inputs, HookedLM,
                         generate, accuracy, zs_prompt, get_task, demos)
from retrieval import (LAYERS, V2, ALL_TASKS, load_null, make_dict, selected_zlist,
                       GramSolver, OperatorFactory)

# Mask letters: T = earlier template, C = query content, L = final prompt,
# G = generated tokens. Narrow masks are limited to blocks 12 and 16.
ARMS = {
    "to_last": ("L", None),
    "template": ("TL", None),
    "prompt": ("TCL", None),
    "to_loo": ("TCLG", None),
    "last_gen": ("LG", None),
    "last_two_layers": ("L", None),
    "earlier": ("TC", None),
    "earlier_z": ("TC", "z"),
    "earlier_cass": ("TC", "cass"),
    "earlier_two_cass": ("TC", "cass"),
    "template_cass": ("T", "cass"),
    "content_cass": ("C", "cass"),
    "z_only": ("", "z"),
    "cass": ("", "cass"),
}
NARROW = {"last_two_layers", "earlier_two_cass"}


def masks(lm, template, content, narrow_only):
    end = max(template)
    assert end > max(content, default=-1)
    active = []
    for name, (mask, _) in ARMS.items():
        if narrow_only and name in NARROW:
            mask = ""
        active.append([("L" if i == end else "C" if i in content else "T" if i in template else "_")
                       in mask for i in range(end+1)])
    return torch.tensor(active, device=lm.device)[:,None,:,None]


@contextmanager
def intervene(lm, circuit, template, content, n, ops):
    prompt = core._build_prompt_records(circuit, template, content, CFG)
    out = core._build_gen_records(circuit, CFG)
    assert all(len(v) == 1 and v[0]["broadcast"] for v in out.values())
    hd = lm.model.config.head_dim
    general, reduced = [masks(lm, template, content, flag) for flag in (False, True)]
    decode = torch.tensor(["G" in mask for mask, _ in ARMS.values()], device=lm.device)[:,None,None,None]
    handles = []
    try:
        for i, block in enumerate(lm.layers):
            proj = block.self_attn.o_proj
            active = general if i+1 in LAYERS else reduced
            pre = generation._make_prompt_replay_hook(prompt[i], hd)
            gen = generation._make_gen_replay_hook(out[i], [0], hd)

            def replay(module, inputs, y, p=pre, g=gen, m=active):
                step = y.shape[1] == 1
                edits = (g if step else p)(module, inputs, y)
                mask = decode if step else m
                assert mask.size(2)==y.shape[1] and y.shape[0]==len(ARMS)*n
                shape = (len(ARMS), n, y.shape[1], y.shape[2])
                return torch.where(mask, edits.view(shape), y.view(shape)).flatten(0,1)

            handles.append(proj.register_forward_hook(replay))
            if i+1 in LAYERS:
                def apply(module, args, result, j=LAYERS.index(i+1)):
                    h = result[0] if isinstance(result,tuple) else result
                    if h.shape[1] == 1:
                        return
                    for k, (_, op) in enumerate(ARMS.values()):
                        if op is not None:
                            sl = slice(k*n, (k+1)*n)
                            h[sl, -1] = ops[op][j](h[sl, -1]).to(h.dtype)
                handles.append(block.register_forward_hook(apply))
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--signatures", type=Path, default=V2/"sig")
    args = cli.parse_args()
    torch.set_num_threads(2)
    target = HERE/"scope_probe.jsonl"
    done = set()
    if target.exists():
        for line in target.read_text().splitlines():
            x = json.loads(line)
            assert list(x["predictions"]) == list(ARMS)
            done.add((x["task"], x["seed"]))
    lm = HookedLM("llama31-8b")
    contrasts, means = load_null(V2/"llama_null3", ALL_TASKS, LAYERS)
    previous = ""
    start = time.monotonic()
    with target.open("a") as log:
        for line in (HERE/"to_loo.jsonl").read_text().splitlines():
            row = json.loads(line)
            name, seed = key = row["task"],row["seed"]
            if key in done:
                continue
            task = get_task(name)
            assert row["examples"] == [list(z) for z in demos(task,seed,4)]
            queries = task.eval_queries
            assert row["queries"] == [list(z) for z in queries]
            exclude = name if row["suite"]=="loto" else None
            if previous != exclude:
                D = make_dict(contrasts, LAYERS, exclude=exclude)
                solver = GramSolver(D)
                previous = exclude
            assert name not in D.task_names
            sig = torch.load(args.signatures/f"k4_{name}_{seed}.pt",weights_only=True)
            zl = selected_zlist(D, {l:sig["null"][l] for l in LAYERS})
            fac = OperatorFactory(D,solver.solve(zl),zl,means)
            ops = {cfg:fac.ops("context_residual",1.5,c)[0] for cfg,c in (("z",0.),("cass",1.))}
            circuit = rebuild(lm, row)
            pred = {m:[None]*len(queries) for m in ARMS}
            for (tmpl,content),idx in group_inputs(lm.tok,queries).items():
                prompts = [zs_prompt(queries[i][0]) for i in idx]
                with intervene(lm,circuit,tmpl,content,len(idx),ops):
                    y = generate(lm,prompts*len(ARMS),batch_size=len(idx)*len(ARMS))
                for j,m in enumerate(ARMS):
                    for k,i in enumerate(idx):
                        pred[m][i] = y[j*len(idx)+k]
            acc = {m:accuracy(p,[y for x,y in queries],case_sensitive=row["suite"]=="compound")
                   for m,p in pred.items()}
            result = dict(task=name,seed=seed,suite=row["suite"],queries=queries,examples=row["examples"],
                          predictions=pred,acc=acc)
            log.write(json.dumps(result,ensure_ascii=False)+"\n")
            log.flush()
            done.add(key)
            print(len(done),name,seed,round(time.monotonic()-start,1))
    assert len(done)==135
    print("DONE")


if __name__ == "__main__":
    main()
