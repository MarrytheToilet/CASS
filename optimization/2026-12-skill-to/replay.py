"""Batched Task Operator replay at o_proj, for scoring and free generation."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from bank import B, HERE, ALL_TASKS
from transfer_to import group_inputs, zs_prompt

MODEL = "llama31-8b"
# Five Q/A template slots, then shared content and decode slots.
SLOTS = 7
PAD = SLOTS


def identity(reference):
    neutral = torch.zeros_like(reference)
    neutral[..., 0] = 1
    return neutral


def canonical(raw):
    assert raw.ndim == 4 and raw.size(1) >= 3
    if raw.size(1) == SLOTS:
        return raw
    # Some tokenizations have a shorter template. As in the reference
    # implementation, leave absent template ranks unmodified.
    if raw.size(1) > SLOTS:
        raise ValueError(f"Unexpected template length {raw.shape}")
    extra = identity(raw[:, 0:1]).expand(-1, SLOTS - raw.size(1), -1, -1)
    return torch.cat((raw[:, :-2], extra, raw[:, -2:]), 1)


def prompt_layout(lm, queries):
    groups = group_inputs(lm.tok, queries)
    layouts = [None] * len(queries)
    for (template, content), idx in groups.items():
        slots = [PAD] * (max(template) + 1)
        assert max(template) > max(content, default=-1)
        for rank, pos in enumerate(template[: SLOTS - 2]):
            slots[pos] = rank
        for pos in content:
            slots[pos] = SLOTS - 2
        for j in idx:
            layouts[j] = slots
    return layouts


@contextmanager
def install(lm, ops, layout):
    """The original affine identity is evaluated as W(w*x)+W(b).

    Preproject the biases once per head layout, keeping all competing arms
    on the same BF16 kernel and batching requests with different lengths.
    """
    # [layer, method, slot, head, 1+head_dim]
    dtype = lm.model.dtype
    count, bs, width = ops.size(1), layout.size(-2), ops.shape[-2] * (ops.shape[-1] - 1)
    assert ops.size(0) == lm.L and ops.size(2) == SLOTS
    ops = torch.cat((ops, identity(ops[:, :, :1])), 2).to(dtype)
    nheads, hd = ops.shape[-2], ops.shape[-1] - 1
    assert nheads * hd == lm.layers[0].self_attn.o_proj.in_features
    # Each strictly held-out example can have its own operator and role layout.
    aligned = layout[None] if layout.ndim == 2 else layout
    assert aligned.ndim == 3 and aligned.size(0) in (1, count)
    ids = (aligned + (SLOTS + 1) * torch.arange(count, device=lm.device)[:, None, None]).flatten()
    gen = torch.full((count * bs,), SLOTS - 1, device=lm.device, dtype=torch.long)
    gen += torch.arange(count, device=lm.device).repeat_interleave(bs) * (SLOTS + 1)
    handles = []
    try:
        for i, block in enumerate(lm.layers):
            proj = block.self_attn.o_proj
            assert proj.bias is None
            w = ops[i, ..., 0].reshape(-1, nheads).contiguous()
            bias = F.linear(ops[i, ..., 1:].reshape(-1, width), proj.weight)

            def replace(mod, inputs, out, weight=w, b=bias):
                x = inputs[0]
                n, t, _ = x.shape
                indices = gen if t == 1 else ids
                assert n == count * bs and len(indices) == n * t
                a = weight.index_select(0, indices).view(n, t, nheads, 1)
                shifted = x.view(n, t, nheads, hd) * a
                return F.linear(shifted.reshape(n, t, width), mod.weight) + b.index_select(
                    0, indices
                ).view(n, t, lm.d)

            handles.append(proj.register_forward_hook(replace))
        yield
    finally:
        for handle in handles:
            handle.remove()


def predict(lm, variants, queries, batch=480):
    layout = prompt_layout(lm, queries)
    n = len(queries)
    prompts = [zs_prompt(x) for x, y in queries]
    encoded = lm.tok(prompts, return_tensors="pt", padding=True).to(lm.device)
    t = encoded.input_ids.size(1)
    assert [len(s) for s in layout] == encoded.attention_mask.sum(1).tolist()
    slots = torch.tensor([[PAD] * (t - len(r)) + r for r in layout], device=lm.device)
    keys = list(variants)
    result = {}
    block = max(1, batch // n)
    for start in range(0, len(keys), block):
        names = keys[start : start + block]
        ops = torch.stack([variants[key] for key in names], dim=1)
        params = {k: v.repeat(len(names), 1) for k, v in encoded.items()}
        with install(lm, ops, slots):
            pred = lm.model.generate(
                **params,
                max_new_tokens=8,
                do_sample=False,
                use_cache=True,
                pad_token_id=lm.tok.pad_token_id,
            )
        texts = lm.tok.batch_decode(pred[:, t:], skip_special_tokens=True)
        for i, key in enumerate(names):
            result[key] = texts[i * n : (i + 1) * n]
    return result


def answer_nll(lm, variants, queries):
    # Score only gold answer tokens, with the same macro weighting per query.
    layout = prompt_layout(lm, queries)
    data = []
    for (x, y), roles in zip(queries, layout):
        prompt = lm.tok.encode(zs_prompt(x))
        answer = lm.tok.encode(" " + y, add_special_tokens=False)
        assert len(prompt) == len(roles) and answer
        data.append(
            (
                prompt + answer[:-1],
                roles + [SLOTS - 1] * (len(answer) - 1),
                [-100] * (len(prompt) - 1) + answer,
            )
        )
    length = max(len(d[0]) for d in data)

    def pad(j, p):
        return torch.tensor([d[j] + [p] * (length - len(d[j])) for d in data], device=lm.device)

    inputs = pad(0, lm.tok.pad_token_id)
    slots = pad(1, PAD)
    targets = pad(2, -100)
    attn = torch.tensor(
        [[1] * len(d[0]) + [0] * (length - len(d[0])) for d in data], device=lm.device
    )
    n = len(variants)
    labels = targets.repeat(n, 1)
    valid = labels != -100
    with install(lm, torch.stack(list(variants.values()), dim=1), slots):
        h = lm.model.model(
            input_ids=inputs.repeat(n, 1), attention_mask=attn.repeat(n, 1), use_cache=False
        ).last_hidden_state
        loss = F.cross_entropy(lm.model.lm_head(h[valid]).float(), labels[valid], reduction="none")
        ce = torch.zeros_like(labels, dtype=torch.float32)
        ce[valid] = loss
        per = (ce.sum(1) / valid.sum(1)).view(n, len(data))
    return dict(zip(variants, per.mean(1).tolist()))


def roles(op, mode):
    out = op.clone()
    if mode in ("template", "no_content"):
        out[:, -2] = identity(op[:, -2])
    if mode in ("template", "prompt"):
        out[:, -1] = identity(op[:, -1])
    return out


def main():
    from bank import HookedLM, mining_sets
    import json
    import time

    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    start = time.monotonic()
    report = {}
    for i, name in enumerate(ALL_TASKS):
        path = B / MODEL / (name + ".pt")
        raw = torch.load(path, weights_only=True)
        op = canonical(raw[3]).to(lm.device)
        qs = mining_sets(name)[1]
        variants = {k: roles(op, k) for k in ("full", "template", "prompt", "no_content")}
        for band in range(8):
            part = op.clone()
            sl = slice(4 * band, 4 * band + 4)
            part[sl] = identity(part[sl])
            variants[f"omit_{band}"] = part
        report[name] = answer_nll(lm, variants, qs)
        print(i + 1, name, round(time.monotonic() - start, 2))
    (HERE / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE")


if __name__ == "__main__":
    with torch.no_grad():
        main()
