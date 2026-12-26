"""Paired-input ICV under the common Llama decoding and evaluation protocol.

Follow shengliu66/ICV b187c6387ae41097f5e38182d5a8df7d06ca9ec4
(tasks/base.py, utils/pca.py and utils/llm_layers.py). Use the model dtype,
our Q/A prompt at inference, greedy decoding and one development-set strength.
"""
import json
from pathlib import Path
import string
import sys
import time

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-v2"))
from v2lib import SUITES, SEEDS, DEV_TASKS, get_task, demos, zs_prompt, generate, accuracy
from common import dev_split
from cass.models import HookedLM

STRENGTHS = (0.01, 0.03, 0.05, 0.1, 0.2, 0.3)


def paired_direction(lm, pairs):
    # Include the embedding and raw block outputs in the fit. Drop the embedding
    # from the resulting direction. HF hidden_states[-1] is post-final-norm.
    clean = str.maketrans("", "", string.punctuation)
    texts = [s.translate(clean).strip() for pair in pairs for s in pair]
    tokens = lm.tok(texts, padding=True, return_tensors="pt").to(lm.device)
    states = []

    def capture(module, args, result):
        if isinstance(result, tuple):
            result = result[0]
        states.append(result[:, -1].float())

    hooks = [mod.register_forward_hook(capture) for mod in [lm.model.get_input_embeddings(), *lm.layers]]
    try:
        lm.model.model(**tokens, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(states) == 1 + lm.L
    stacked = torch.stack(states, 1).flatten(1).cpu()
    differences = stacked[1::2] - stacked[::2]
    mean = differences.mean(0)
    u, _, vt = torch.linalg.svd(differences - mean, full_matrices=False)
    col = u[:, 0]
    first = vt[0] * col[col.abs().argmax()].sign()
    return (mean + first).reshape(lm.L + 1, lm.d)[1:].to(lm.device)


def intervene(vector, strength):
    unit = F.normalize(vector, dim=0)

    def hook(module, inputs, value):
        norm = value.float().norm(dim=-1, keepdim=True)
        direction = F.normalize(value.float(), dim=-1)
        opposition = -(direction * unit).sum(dim=-1, keepdim=True)
        shifted = direction + strength * (1 + opposition.clamp_min(0)) * unit
        return (norm * F.normalize(shifted, dim=-1)).to(value.dtype)
    return hook


def predict(lm, vectors, strength, queries):
    hooks = [layer.mlp.register_forward_hook(intervene(v, strength)) for layer, v in zip(lm.layers, vectors)]
    try:
        return generate(lm, [zs_prompt(x) for x, _ in queries])
    finally:
        for hook in hooks:
            hook.remove()


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    lm = HookedLM("llama31-8b")
    ledger = HERE / "icv_all.jsonl"
    scores = {}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            scores[row["task"], row["seed"], row["strength"]] = row["acc"]
    start = time.monotonic()
    with ledger.open("a") as out:
        def run(name, suite, seed, grid):
            if all((name,seed,lam) in scores for lam in grid):
                return
            task = get_task(name)
            pairs, queries = dev_split(task, seed) if suite == "dev" else (demos(task, seed, 4), task.eval_queries)
            assert not set(x for x,y in pairs).intersection(x for x,y in queries)
            vec = paired_direction(lm, pairs)
            for lam in grid:
                if (name,seed,lam) in scores:
                    continue
                pred = predict(lm, vec, lam, queries)
                acc = accuracy(pred, [y for x,y in queries], case_sensitive=suite == "compound")
                scores[name,seed,lam] = acc
                row = dict(task=name, seed=seed, suite=suite, config="icv_all", strength=lam, examples=pairs,
                           queries=queries, predictions=pred, acc=acc)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            print(len(scores), name, seed, round(time.monotonic()-start,1))

        for name in DEV_TASKS:
            for seed in (10,11):
                run(name, "dev", seed, STRENGTHS)
        means = {lam: sum(scores[n,s,lam] for n in DEV_TASKS for s in (10,11))/(2*len(DEV_TASKS))
                 for lam in STRENGTHS}
        best = max(means, key=means.get)
        print("Development", means, "selected", best)
        for suite, tasks in SUITES:
            for name in tasks:
                if name not in DEV_TASKS:
                    for seed in SEEDS:
                        run(name, suite, seed, (best,))
    assert len(scores) == 12 * 2 * len(STRENGTHS) + 135
    print("DONE")


if __name__ == "__main__":
    main()
