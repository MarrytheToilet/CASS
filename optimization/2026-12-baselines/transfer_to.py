"""Task Operator (Xiong et al.) with four leave-one-out contexts and no external queries.

Requires task_operator from gzxiong/task_operator at 590464fdb62c5de6b93760cd3aa65a4f95070bb6.
Use the authors' all-position extraction, aggregation and replay hooks.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import torch
from task_operator import core, generation
from task_operator.spans import resolve_query_positions
from task_operator.tokenization import encode_prompt_ids, leading_sink_offset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-v2"))
from v2lib import SUITES, SEEDS, DEV_TASKS, get_task, demos, icl_prompt, zs_prompt, generate, accuracy
from cass.models import HookedLM

CFG = core.TaskOperatorConfig(demo_template="Q: {input}\nA: {output}", query_template="Q: {input}\nA:",
                              max_new_tokens=8, repetition_penalty=1.0)


def extract(lm, pairs):
    contexts = [pairs[:i] + pairs[i+1:] for i in range(len(pairs))]
    prompts = [icl_prompt(d, x) for d, (x, _) in zip(contexts, pairs)]
    pseudo = generate(lm, prompts)
    raw = []
    for ctx, (x, _), out in zip(contexts, pairs, pseudo):
        # Retain the generated leading space. If the first token is a newline,
        # keep that token as the output position instead of using the gold label.
        label = out.split("\n", 1)[0] or out[:1]
        if not label:
            continue
        sample = core._extract_one_sample(lm.model, lm.tok, [dict(input=a, output=b) for a,b in ctx],
                                          dict(input=x), label, CFG, keep_on_device=True)
        if sample is None:
            raise ValueError(x)
        raw.append(sample)
    assert raw
    return core._aggregate_circuits(raw, CFG), pseudo, len(raw)


def group_inputs(tok, queries):
    # Identical layouts can share the authors' unmodified replay hooks.
    groups = defaultdict(list)
    for i, (x, _) in enumerate(queries):
        prompt = zs_prompt(x)
        ids = encode_prompt_ids(tok, prompt, attention_sink=True, device="cpu")
        assert ids[0].tolist() == tok(prompt).input_ids
        span = (leading_sink_offset(tok, ids), ids.shape[1])
        pos = resolve_query_positions(tok, ids, span, x, prompt_text=prompt)
        groups[(tuple(pos["template_positions"]), tuple(pos["content_positions"]))].append(i)
    return groups


def replay(lm, circuit, groups, queries):
    pred = [None] * len(queries)
    output = core._build_gen_records(circuit, CFG)
    assert all(len(r) == 1 and r[0]["broadcast"] for r in output.values())
    for (template, content), idx in groups.items():
        prompt = core._build_prompt_records(circuit, template, content, CFG)
        handles = []
        try:
            for layer, block in enumerate(lm.layers):
                proj = block.self_attn.o_proj
                hd = lm.model.config.head_dim
                handles.append(proj.register_forward_hook(generation._make_prompt_replay_hook(prompt[layer], hd)))
                # All generated tokens use a single broadcast record at each layer.
                handles.append(proj.register_forward_hook(generation._make_gen_replay_hook(output[layer], [0], hd)))
            outputs = generate(lm, [zs_prompt(queries[j][0]) for j in idx])
            for j, val in zip(idx, outputs):
                pred[j] = val
        finally:
            for hook in handles:
                hook.remove()
    assert all(isinstance(p, str) for p in pred)
    return pred


@torch.no_grad()
def main():
    ledger = HERE / "to_loo.jsonl"
    done = set()
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            row = json.loads(line)
            done.add((row["task"], row["seed"]))
    torch.set_num_threads(2)
    lm = HookedLM("llama31-8b")
    start = time.monotonic()
    with ledger.open("a") as stream:
        for suite, tasks in SUITES:
            for name in tasks:
                if name in DEV_TASKS:
                    continue
                task = get_task(name)
                queries = task.eval_queries
                groups = group_inputs(lm.tok, queries)
                for seed in SEEDS:
                    if (name, seed) in done:
                        continue
                    pairs = demos(task, seed, 4)
                    assert not {x for x,y in pairs}.intersection(x for x,y in queries)
                    lm.model.set_attn_implementation("eager")
                    circuit, labels, used = extract(lm, pairs)
                    lm.model.set_attn_implementation("sdpa")
                    pred = replay(lm, circuit, groups, queries)
                    acc = accuracy(pred, [y for _,y in queries], case_sensitive=suite == "compound")
                    row = dict(task=name, suite=suite, seed=seed, config="to_loo", acc=acc,
                               examples=pairs, pseudo=labels, used=used, queries=queries, predictions=pred)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    done.add((name,seed))
                    print(len(done),name,seed,used,len(groups),round(time.monotonic()-start,1))
    assert len(done) == 135
    print("DONE")


if __name__ == "__main__":
    main()
