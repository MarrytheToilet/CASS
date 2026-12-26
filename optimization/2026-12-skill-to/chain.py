"""Compose pre-mined attention operators in sequence. No access to test queries at selection."""

import torch
import torch.nn.functional as F
from replay import predict, install, prompt_layout, PAD, SLOTS
from transfer_to import zs_prompt


def first(s):
    return s.strip().split("\n")[0].strip()


def middle(pred, inputs):
    # A blank intermediate is invalid at selection. At serving, pass through
    # the original input for that item, keeping the same fixed cost.
    return [(first(p) or x, "") for p, (x, _) in zip(pred, inputs, strict=True)]


def likelihood(lm, ops, queries, max_batch=512):
    """Per-answer token NLL and exact teacher-forced greedy prefix hits."""
    layouts = prompt_layout(lm, queries)
    seq = []
    for (x, y), layout in zip(queries, layouts, strict=True):
        pre = lm.tok.encode(zs_prompt(x))
        ans = lm.tok.encode(" " + y, add_special_tokens=False)
        assert ans and len(pre) == len(layout)
        seq.append(
            (pre + ans[:-1], layout + [SLOTS - 1] * (len(ans) - 1), [-100] * (len(pre) - 1) + ans)
        )
    length = max(len(r[0]) for r in seq)

    def pad(j, v):
        return torch.tensor([r[j] + [v] * (length - len(r[j])) for r in seq], device=lm.device)

    ids = pad(0, lm.tok.pad_token_id)
    slots = pad(1, PAD)
    labels = pad(2, -100)
    mask = torch.tensor(
        [[1] * len(r[0]) + [0] * (length - len(r[0])) for r in seq], device=lm.device
    )
    batch = max(1, max_batch // len(seq))
    result = {}
    keys = list(ops)
    for pos in range(0, len(keys), batch):
        chunk = keys[pos : pos + batch]
        count = len(chunk)
        y = labels.repeat(count, 1)
        active = y != -100
        with install(lm, torch.stack([ops[k] for k in chunk], dim=1), slots):
            h = lm.model.model(
                input_ids=ids.repeat(count, 1),
                attention_mask=mask.repeat(count, 1),
                use_cache=False,
            ).last_hidden_state
            logits = lm.model.lm_head(h[active]).float()
            ce = torch.zeros_like(y, dtype=torch.float32)
            ce[active] = F.cross_entropy(logits, y[active], reduction="none")
            hit = torch.ones_like(active)
            hit[active] = logits.argmax(-1) == y[active]
            losses = (ce.sum(1) / active.sum(1)).view(count, -1, 4).mean(-1).tolist()
            hits = hit.all(1).view(count, -1, 4).sum(-1).tolist()
            del h, logits
        for tag, lvals, hvals in zip(chunk, losses, hits, strict=True):
            result[tag] = list(zip(lvals, hvals))
    return result


def probe(lm, ops, ends, examples):
    """Cache outputs of all eligible first operators, score only retrieved endpoints."""
    assert len(examples) == 4
    if not ends:
        return {}, {}
    assert set(ends) <= ops.keys()
    mid = predict(lm, ops, examples)
    # Identical intermediate tuples need a single evaluation.
    by_tuple = {}
    for k, ps in mid.items():
        vals = tuple(first(p) for p in ps)
        if all(vals):
            by_tuple.setdefault(vals, []).append(k)
    items = examples + [
        (x, y) for vals in by_tuple for x, (_, y) in zip(vals, examples, strict=True)
    ]
    result = likelihood(lm, {k: ops[k] for k in ends}, items)
    candidates = {}
    for last, vals in result.items():
        candidates[last] = vals[0]
        for names, score in zip(by_tuple.values(), vals[1:], strict=True):
            for init in names:
                if init != last:
                    candidates[init + "|" + last] = score
    return candidates, mid


def choose(candidates, short, loss, hits=3, mode="wide"):
    """Use the current target estimate if no reusable path predicts its examples."""
    best = "adaptive"
    limit = loss
    for path, (nll, correct) in candidates.items():
        seq = path.split("|")
        if seq[-1] not in short or correct < hits:
            continue
        if mode == "single" and len(seq) > 1:
            continue
        if mode == "narrow" and seq[0] not in short:
            continue
        if nll < limit:
            best = path
            limit = nll
    return best


def routes(candidates, info):
    loss = sum(info["loss"]["mean/" + info["mode"]]) / 4
    choices = {}
    for source in ("skill", "cosine", "wrong"):
        for mode in ("wide", "narrow", "single"):
            choices[source + "/" + mode] = choose(candidates, info[source], loss, mode=mode)
        choices[source + "/loss"] = choose(candidates, info[source], loss, hits=0)
    return choices


def serve(lm, ops, paths, direct, inputs):
    """Batch distinct interventions, reusing identical prefixes across controls."""
    heads = list(dict.fromkeys(p.split("|")[0] for p in paths))
    variants = dict(direct)
    for name in heads:
        if name not in variants:
            variants[name] = ops[name]
    result = predict(lm, variants, inputs, batch=500)
    for name in heads:
        ends = [p for p in dict.fromkeys(paths) if p.startswith(name + "|")]
        if ends:
            qs = middle(result[name], inputs)
            result.update(predict(lm, {p: ops[p.split("|")[1]] for p in ends}, qs))
    return result
