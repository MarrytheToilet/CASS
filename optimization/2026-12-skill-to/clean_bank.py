"""Offline skill operators with cross-task input decontamination."""

import json
import random
import time
import torch
from bank import ALL_TASKS, HERE, get_task, HookedLM
from cache import LAYERS
from v2lib import SUITES, selected_hiddens, icl_prompt, zs_prompt
from ordered import block
from replay import MODEL, SLOTS, prompt_layout

CLEAN = HERE / "clean_bank"
N = 48


def excluded():
    # Only input strings are used. The exclusion list is fixed across all splits.
    banned = set()
    for _, names in SUITES:
        for name in names:
            t = get_task(name)
            banned.update(x.casefold() for x, _ in t.eval_queries + t.fewshot_pool)
    return banned


def pool_for(n, banned):
    return [(x, y) for x, y in get_task(n).dict_pool if x.casefold() not in banned]


def contexts(n, pool):
    rng = random.Random(32890 + ALL_TASKS.index(n))
    for i in range(N):
        j = i % len(pool)
        ctx = rng.sample(pool[:j] + pool[j + 1 :], 10)
        assert pool[j][0] not in {x for x, y in ctx}
        yield ctx, pool[j]


def encode(lm, ex, k):
    qs = [xy for _, xy in ex]
    roles = prompt_layout(lm, qs)
    rows = []
    for (ctx, (x, y)), layout in zip(ex, roles):
        token = lm.tok.encode(icl_prompt(ctx[-k:], x))
        bare = lm.tok.encode(zs_prompt(x))
        assert token[-(len(bare) - 1) :] == bare[1:]
        query = len(token) - len(bare) + 1
        ans = lm.tok.encode(" " + y, add_special_tokens=False)
        rows.append((token + ans, query, [SLOTS] * query + layout[1:] + [SLOTS - 1] * len(ans)))
    return rows


@torch.no_grad()
def main(count_file="clean_counts.json"):
    torch.set_num_threads(2)
    CLEAN.mkdir(exist_ok=True)
    lm = HookedLM(MODEL)
    banned = excluded()
    counts = {}
    start = time.monotonic()
    for i, n in enumerate(ALL_TASKS):
        pool = pool_for(n, banned)
        assert len(pool) >= 11
        counts[n] = [len(get_task(n).dict_pool), len(pool)]
        dest = CLEAN / (n + ".pt")
        if dest.exists():
            continue
        ex = list(contexts(n, pool))
        prompts = [icl_prompt(c[-3:], x) for c, (x, y) in ex]
        bare = [zs_prompt(x) for _, (x, y) in ex]
        hp = selected_hiddens(lm, prompts, LAYERS, batch_size=16)
        hz = selected_hiddens(lm, bare, LAYERS, batch_size=16)
        data = dict(
            G_by_layer={layer: (hp[layer] - hz[layer]).half().cpu() for layer in LAYERS},
            clean_mean={layer: hp[layer].mean(0).cpu() for layer in LAYERS},
            name=n,
            pairs=N,
        )
        lm.model.set_attn_implementation("eager")
        for k in (3, 10):
            rows = encode(lm, ex, k)
            op = torch.cat([block(lm, rows[j : j + 8]) for j in range(0, N, 8)]).mean(0)
            assert torch.isfinite(op).all()
            data[k] = op.cpu()
        lm.model.set_attn_implementation("sdpa")
        torch.save(data, dest.with_suffix(".tmp"))
        dest.with_suffix(".tmp").replace(dest)
        print(i + 1, n, len(pool), round(time.monotonic() - start, 1))
    (HERE / count_file).write_text(json.dumps(counts, indent=2) + "\n")
    print("DONE")


if __name__ == "__main__":
    main()
