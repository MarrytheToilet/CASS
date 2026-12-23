"""Strict leave-one-example-out likelihood calibration of a CASS intervention."""

from itertools import permutations

import numpy as np
import torch

from .contextual import build_contextual_operator
from .solver import solve
from .tasks import zs_prompt, icl_prompt


def candidates(control=False):
    rules = ("z_only",) if control else ("cass", "recenter")
    return [
        (rule, gain, restore) for gain in (1.5, 1.0, 2.0) for rule in rules for restore in (False, True)
    ]


def fold_inputs(examples):
    """Fold j uses its three other pairs only. Each input has two context orders."""
    if len(examples) != 4 or len({x for x, y in examples}) != 4:
        raise ValueError("Calibration needs four distinct inputs")
    prompts = []
    for j in range(4):
        keep = [i for i in range(4) if i != j]
        for i in keep:
            for order in permutations(k for k in keep if k != i):
                prompts.append(icl_prompt([examples[k] for k in order], examples[i][0]))
    return prompts


def _answer_ids(tok, x, y):
    query = zs_prompt(x)
    prefix = tok.encode(query)
    complete = tok.encode(query + " " + y)
    if complete[: len(prefix)] != prefix or len(complete) == len(prefix):
        raise ValueError("The answer must extend the bare prompt token sequence.")
    return prefix, complete[len(prefix) :]


@torch.no_grad()
def _score(model, examples, operators):
    """All candidate/example pairs are scored in one batch, without generating a suffix."""
    sequences = []
    positions = []
    labels = []
    candidates_per_fold = len(operators[0])
    for (x, y), group in zip(examples, operators, strict=True):
        assert len(group) == candidates_per_fold
        prompt, answer = _answer_ids(model.tok, x, y)
        for _ in group:
            sequences.append(prompt + answer[:-1])
            positions.append(len(prompt) - 1)
            labels.append(answer)
    device = model.device
    count = len(sequences)
    width = max(map(len, sequences))
    ids = torch.full((count, width), model.tok.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    target = torch.full_like(ids, -100)
    for i, (seq, p, ans) in enumerate(zip(sequences, positions, labels, strict=True)):
        ids[i, : len(seq)] = torch.tensor(seq, device=device)
        mask[i, : len(seq)] = 1
        target[i, p : p + len(ans)] = torch.tensor(ans, device=device)
    ops = [op for group in operators for op in group]
    handles = []
    try:
        for k, layer in enumerate(ops[0].layers):

            def intervene(module, inputs, output, index=k):
                h = output[0] if isinstance(output, tuple) else output
                for row, op in enumerate(ops):
                    slot = h[row : row + 1, positions[row], :]
                    slot.copy_(op.ops[index](slot).to(h.dtype))

            handles.append(model.layers[layer - 1].register_forward_hook(intervene))
        h = model.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    selected = target != -100
    logits = model.model.get_output_embeddings()(h[selected]).float()
    loss = torch.nn.functional.cross_entropy(logits, target[selected], reduction="none")
    lengths = list(map(len, labels))
    means = [float(-piece.mean()) for piece in torch.split(loss, lengths)]
    scores = np.array(means).reshape(len(examples), candidates_per_fold)
    assert np.isfinite(scores).all()
    return scores, sum(map(len, sequences)) // candidates_per_fold


@torch.no_grad()
def select_update(
    model,
    dictionary,
    clean_means,
    examples,
    bare,
    *,
    scale=1.0,
    solver=None,
    include_control=False,
    extract=None,
):
    """Return the best reference, gain and restoration setting before serving any queries.

    include_control adds the independently calibrated z-only comparator for experiments.
    Each fold recomputes sparse coding, selection and norm scaling on three examples.
    """
    D = dictionary
    prompts = fold_inputs(examples)
    if extract is None:
        states = model.last_token_hiddens(prompts, batch_size=24)
        hp = {idx: states[:, idx] for idx in D.layers}
    else:
        hp = extract(model, prompts, D.layers, 24)
    options = candidates()
    split = len(options)
    if include_control:
        options += candidates(True)
    operators = []
    for j in range(4):
        keep = [i for i in range(4) if i != j]
        positive = {idx: hp[idx].reshape(4, 3, 2, -1)[j].mean(1) for idx in D.layers}
        negative = {idx: bare[idx][keep] for idx in D.layers}
        delta = {idx: (positive[idx] - negative[idx]).numpy() for idx in D.layers}
        zl = [D.project_out_shared(D.stack({idx: v[i] for idx, v in delta.items()})) for i in range(3)]
        code = solve(D, zl) if solver is None else solver.solve(zl)
        bases = {}
        group = [
            build_contextual_operator(
                D,
                code,
                zl,
                clean_means,
                positive,
                negative,
                rule=rule,
                scale=scale,
                gamma=gain,
                restore_shared=restore,
                device=model.device,
                _bases=bases,
            )
            for rule, gain, restore in options
        ]
        operators.append(group)
    values, tokens = _score(model, examples, [group[:split] for group in operators])
    if include_control:
        controls, _ = _score(model, examples, [group[split:] for group in operators])
        values = np.column_stack([values, controls])
    means = values.mean(0)
    result = dict(
        selected=options[int(np.argmax(means[:split]))],
        scores=values.tolist(),
        fold_tokens=sum(map(len, model.tok(prompts)["input_ids"])),
        per_candidate_tokens=tokens,
    )
    if include_control:
        result["control"] = options[split + int(np.argmax(means[split:]))]
    return result
