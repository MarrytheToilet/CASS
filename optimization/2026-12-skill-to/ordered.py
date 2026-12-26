"""Mine role-specific attention contrasts from all demonstration orders.

The held-out folds never show either member of the omitted pair during
operator estimation. Gold labels are used only for the available pairs.
"""

import argparse
import itertools
import time
import torch

from bank import HERE, HookedLM
from cache import samples
from replay import MODEL, SLOTS, prompt_layout
from transfer_to import icl_prompt


def batches(n=4):
    # 24 full permutations and four disjoint (in the omitted index) groups of six.
    group = list(range(n))
    for omit in [None] + group:
        ix = [j for j in group if j != omit]
        for order in itertools.permutations(ix):
            assert omit not in order
            yield omit, order


def encode(lm, ex):
    roles = prompt_layout(lm, ex)
    rows = []
    for omit, perm in batches():
        j = perm[-1]
        ctx = [ex[k] for k in perm[:-1]]
        x, y = ex[j]
        full = icl_prompt(ctx, x)
        token = lm.tok.encode(full)
        bare = lm.tok.encode(icl_prompt([], x))
        assert token[0] == bare[0] == lm.tok.bos_token_id
        assert token[-(len(bare) - 1) :] == bare[1:]
        query = len(token) - len(bare) + 1
        answer = lm.tok.encode(" " + y, add_special_tokens=False)
        assert answer and query > 1
        layout = [SLOTS] * query + roles[j][1:] + [SLOTS - 1] * len(answer)
        assert len(layout) == len(token) + len(answer)
        rows.append((token + answer, query, layout))
    return rows


def block(lm, rows, earlier=None):
    # Right padding keeps valid token positions unchanged, including the BOS.
    dev = lm.device
    size = max(len(r[0]) for r in rows)
    ids = torch.tensor(
        [x + [lm.tok.pad_token_id] * (size - len(x)) for x, _, _ in rows], device=dev
    )
    pos = torch.arange(size, device=dev)[None]
    valid = pos < torch.tensor([len(x) for x, _, _ in rows], device=dev)[:, None]

    def positions(group):
        context = (pos >= 1) & (pos < torch.tensor([k for _, k, _ in group], device=dev)[:, None])
        slots = torch.tensor([s + [SLOTS] * (size - len(s)) for _, _, s in group], device=dev)
        mask = (slots[:, None, :] == torch.arange(SLOTS, device=dev)[None, :, None]).float()
        return mask / mask.sum(-1, keepdim=True).clamp_min(1), context[:, None, :]

    mean, context = positions(rows)
    if earlier is not None:
        assert len(earlier) == len(rows)
        if any(short[0] != long[0][: len(short[0])] for short, long in zip(earlier, rows)):
            raise ValueError("Fold does not have an identical token prefix")
        previous, prior = positions(earlier)
        mean = torch.cat((mean, previous), dim=1)
        context = torch.cat([x.expand(-1, SLOTS, -1) for x in (context, prior)], dim=1)
    out = lm.model.model(
        input_ids=ids,
        attention_mask=valid.long(),
        use_cache=True,
        output_attentions=True,
        return_dict=True,
    )
    factors = []
    for i, a in enumerate(out.attentions):
        cache = out.past_key_values
        v = cache.layers[i].values if hasattr(cache, "layers") else cache[i][1]
        copies = a.size(1) // v.size(1)
        # Group queries of the same role before contracting with the values.
        p = (mean[:, None] @ a.float()) * context[:, None]
        gain = (1 - p.sum(-1, keepdim=True)).clamp_(0, 1)
        bias = p @ v.float().repeat_interleave(copies, dim=1)
        factors.append(torch.cat((gain, bias), dim=-1).transpose(1, 2))
    data = torch.stack(factors, 1)
    assert data.size(1) == lm.L and data.size(2) == mean.size(1) and torch.isfinite(data).all()
    return data


def getpath(task, seed):
    return HERE / "ordered_cache" / f"{task}_{seed}.pt"


def prefix_indices(rows):
    # (a,b,c) is the exact causal prefix of (a,b,c,d) only when the
    # tokenizer does not merge the last answer token with the separator.
    keys = list(batches())
    positions = {perm: i for i, (_, perm) in enumerate(keys[:24])}
    indices = [positions[perm + (omit,)] for omit, perm in keys[24:]]
    assert sorted(indices) == list(range(24))
    if all(rows[j][0] == rows[i][0][: len(rows[j][0])] for j, i in enumerate(indices, 24)):
        return indices
    return None


@torch.no_grad()
def extract(lm, ex, reuse=False):
    rows = encode(lm, ex)
    assert len(rows) == 48
    indices = prefix_indices(rows) if reuse else None
    if indices is not None:
        earlier = [rows[24 + indices.index(i)] for i in range(24)]
        pairs = torch.cat([block(lm, rows[i : i + 12], earlier[i : i + 12]) for i in (0, 12)])
        raw = torch.cat((pairs[:, :, :SLOTS], pairs[indices, :, SLOTS:]))
    else:
        raw = torch.cat([block(lm, rows[i : i + 12]) for i in range(0, 48, 12)])
    # For each target input, choose the canonical order of the other three.
    original = [
        i for i, (_, o) in enumerate(list(batches())[:24]) if sorted(o[:-1]) == list(o[:-1])
    ]
    assert len(original) == 4
    return dict(
        full=raw[:24].mean(0),
        fold=raw[24:].reshape(4, 6, *raw.shape[1:]).mean(1),
        single=raw[original].mean(0),
        dispersion=raw[:24].var(0, unbiased=False).mean(-1),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("splits", nargs="+", choices=["dev", "test", "fresh"])
    a = cli.parse_args()
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    lm.model.set_attn_implementation("eager")
    start = time.monotonic()
    for split in a.splits:
        for j, (name, seed, group, ex, _) in enumerate(samples(split), 1):
            dest = getpath(name, seed)
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                continue
            payload = extract(lm, ex)
            payload = {k: t.cpu() for k, t in payload.items()}
            payload.update(examples=ex, task=name, seed=seed, split=split)
            torch.save(payload, dest.with_suffix(".partial.pt"))
            dest.with_suffix(".partial.pt").replace(dest)
            print(split, j, name, seed, round(time.monotonic() - start, 1))
    print("DONE")


if __name__ == "__main__":
    main()
