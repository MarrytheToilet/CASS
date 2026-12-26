"""Four-example task vector, universal function vector and Conceptor controls.

Choose each intervention layer on the same 12 development tasks. Only those
tasks are used to identify universal FV heads. All test-time representations
use the four demonstrations, without extra queries or test labels.
"""
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-v2"))
from v2lib import SUITES, SEEDS, DEV_TASKS, get_task, demos, zs_prompt, icl_prompt, generate, accuracy
from common import dev_split
from cass.models import HookedLM
from cass.tasks import corrupt_shots

METHODS = ("tv", "fv", "conceptor")


def last_states(lm, prompts):
    states, heads, handles = [], [], []

    def hidden_hook(module, args, out):
        h = out[0] if isinstance(out, tuple) else out
        states.append(h[:, -1, :].float())

    def head_hook(module, args):
        heads.append(args[0][:, -1, :].float().mean(0))

    for block in lm.layers:
        handles.append(block.register_forward_hook(hidden_hook))
        handles.append(block.self_attn.o_proj.register_forward_pre_hook(head_hook))
    try:
        tokens = lm.tok(prompts, padding=True, return_tensors="pt").to(lm.device)
        lm.model.model(**tokens, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(states), torch.stack(heads)


def rank_heads(lm, task, seed=10):
    # Todd et al. Eq. 3. Clean head means replace one head at a time at the
    # last token of a prompt with permuted labels. Batch over interventions.
    ex, dev = dev_split(task, seed)
    records = dev[:4]
    rng = random.Random(9000+seed)
    good = [icl_prompt(ex, x) for x, y in records]
    bad = [icl_prompt(corrupt_shots(ex, rng), x) for x, y in records]
    _, clean = last_states(lm, good)
    enc = lm.tok(bad, padding=True, return_tensors="pt").to(lm.device)
    hcount = lm.model.config.num_attention_heads
    width = lm.d // hcount
    gold = torch.tensor([lm.tok.encode(" " + y, add_special_tokens=False)[0]
                         for _, y in records], device=lm.device)
    b = len(records)
    base = lm.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float().softmax(-1)
    base = base.gather(1, gold[:,None]).flatten()
    result = torch.empty(lm.L, hcount, device=lm.device)
    tile = 32
    assert hcount == tile
    tokens = {k: v.repeat(tile,1) for k,v in enc.items()}
    rows = torch.arange(b*tile,device=lm.device)
    columns = rows // b
    for i, block in enumerate(lm.layers):
        def patch(module, args):
            x = args[0].clone()
            tmp = x[:, -1].reshape(b*tile,hcount,width).clone()
            tmp[rows, columns] = clean[i].reshape(hcount,width)[columns].to(x.dtype)
            x[:, -1] = tmp.flatten(1)
            return (x,)

        hook = block.self_attn.o_proj.register_forward_pre_hook(patch)
        try:
            out = lm.model(**tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
            probs = out.float().softmax(-1).gather(1, gold.repeat(tile)[:, None]).view(tile,b)
            result[i] = (probs - base).mean(1)
        finally:
            hook.remove()
    return result.cpu()


def representations(lm, examples, head_ids):
    prompts = [icl_prompt(examples[:i]+examples[i+1:],x) for i,(x,_) in enumerate(examples)]
    states, heads = last_states(lm, prompts)
    width = lm.model.config.head_dim
    fv = torch.zeros(lm.d,device=lm.device)
    for i,h in head_ids:
        proj = lm.layers[i].self_attn.o_proj.weight
        j = slice(h*width, (h+1)*width)
        fv += proj[:,j].float() @ heads[i,j]
    # With unit aperture and X of shape [4,d], compute the same projection
    # as R(R+I)^-1, R=X^T X/4, using the four-dimensional Gram matrix.
    gram = states @ states.transpose(1,2)
    right = torch.linalg.solve(gram.double()+len(examples)*torch.eye(len(examples),device=lm.device),
                               states.double()).float()
    return {"tv": states.mean(1), "fv": fv, "conceptor": (states, right)}


def edit(rep, method, layer, h):
    if method == "tv":
        return rep[method][layer].expand_as(h)
    if method == "fv":
        return h.float() + rep[method]
    assert method == "conceptor"
    x, right = rep[method]
    return (h.float() @ x[layer].T) @ right[layer]


def layer_loss(lm, rep, queries):
    # Each batch element receives exactly one intervention. Score all answer
    # tokens at the end of the bare query, averaging NLL per example.
    ids, pos, targets = [], [], []
    for x, y in queries:
        q = lm.tok.encode(zs_prompt(x))
        a = lm.tok.encode(" "+y, add_special_tokens=False)
        ids.append(q+a[:-1])
        pos.append(len(q)-1)
        targets.append(a)
    n = len(ids)
    t = max(map(len,ids))
    pad = lm.tok.pad_token_id
    inp = torch.full((n,t),pad,device=lm.device,dtype=torch.long)
    mask = torch.zeros_like(inp)
    labels = torch.full_like(inp,-100)
    for j,toks in enumerate(ids):
        inp[j,:len(toks)] = torch.tensor(toks)
        mask[j,:len(toks)] = 1
        labels[j,pos[j]:len(toks)] = torch.tensor(targets[j])
    idx = torch.tensor(pos,device=lm.device)
    grid = [(m,l) for m in METHODS for l in range(lm.L)]
    losses = []
    for offset in range(0,len(grid),8):
        cur = grid[offset:offset+8]
        hooks = []
        for j,(method,l) in enumerate(cur):
            rr = torch.arange(j*n,(j+1)*n,device=lm.device)

            def intervene(module, args, out, m=method, k=l, rows=rr):
                h = out[0] if isinstance(out,tuple) else out
                h[rows,idx] = edit(rep,m,k,h[rows,idx]).to(h.dtype)
            hooks.append(lm.layers[l].register_forward_hook(intervene))
        try:
            out = lm.model.model(input_ids=inp.repeat(len(cur),1), attention_mask=mask.repeat(len(cur),1),
                                 use_cache=False).last_hidden_state
            y = labels.repeat(len(cur),1)
            valid = y != -100
            ce = F.cross_entropy(lm.model.lm_head(out[valid]).float(),y[valid],reduction="none")
            costs = torch.zeros_like(y,dtype=ce.dtype)
            costs[valid] = ce
            losses.append((costs.sum(1)/valid.sum(1)).view(len(cur),n).mean(1))
        finally:
            for hook in hooks:
                hook.remove()
    return torch.cat(losses).view(len(METHODS),lm.L).cpu()


@torch.no_grad()
def main():
    lm = HookedLM("llama31-8b")
    torch.set_num_threads(2)
    start = time.monotonic()
    settings = HERE/"single_layer_dev.json"
    if settings.exists():
        frozen = json.loads(settings.read_text())
    else:
        aie = []
        for name in DEV_TASKS:
            aie.append(rank_heads(lm, get_task(name)))
            print("heads",name,round(time.monotonic()-start,1))
        aie = torch.stack(aie).mean(0)
        head_ids = [list(divmod(i,aie.size(1))) for i in aie.flatten().topk(10).indices.tolist()]
        print("universal heads",head_ids)
        loss = []
        for name in DEV_TASKS:
            for seed in (10,11):
                examples, validation = dev_split(get_task(name),seed)
                loss.append(layer_loss(lm,representations(lm,examples,head_ids),validation))
            print("layers",name,round(time.monotonic()-start,1))
        avg = torch.stack(loss).mean(0)
        frozen = {"heads":head_ids,"aie":aie.tolist(),"layer_nll":dict(zip(METHODS,avg.tolist())),
                  "layers":dict(zip(METHODS,(1+avg.argmin(1)).tolist()))}
        settings.write_text(json.dumps(frozen,indent=2)+"\n")
    print("layers selected",frozen["layers"])
    ledger = HERE/"single_layer.jsonl"
    done = set()
    if ledger.exists():
        for s in ledger.read_text().splitlines():
            r = json.loads(s)
            done.add((r["task"],r["seed"],r["config"]))
    with ledger.open("a") as stream:
        for group,tasks in SUITES:
            for name in tasks:
                if name in DEV_TASKS:
                    continue
                task = get_task(name)
                queries = task.eval_queries
                prompts = [zs_prompt(x) for x,y in queries]
                for seed in SEEDS:
                    examples = demos(task,seed,4)
                    rep = representations(lm,examples,frozen["heads"])
                    for method in METHODS:
                        if (name,seed,method) in done:
                            continue
                        layer = frozen["layers"][method]
                        def op(h):
                            return edit(rep,method,layer-1,h)
                        pred = generate(lm,prompts,[op],[layer],"prefill")
                        acc = accuracy(pred,[y for x,y in queries],case_sensitive=group=="compound")
                        row = dict(task=name,seed=seed,config=method,suite=group,examples=examples,layer=layer,
                                   queries=queries,predictions=pred,acc=acc)
                        stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                        stream.flush()
                        done.add((name,seed,method))
                    print(len(done),name,seed,round(time.monotonic()-start,1))
    assert len(done)==405
    print("DONE")


if __name__ == "__main__":
    main()
