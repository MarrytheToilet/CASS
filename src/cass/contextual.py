"""Training-free CASS adaptation and last-token prefill interventions.

A prompted state is the average over context orders for one input. These
states and the bare states already occur in the contrast extraction pass.
"""

from dataclasses import dataclass
import random

import numpy as np
import torch

from .solver import solve
from .tasks import build_fewshot_pair_prompts, zs_prompt

REFERENCES = ("protect", "recenter", "target", "target_full", "mix", "adaptive")
RULES = ("z_only", "cass") + REFERENCES


def make_update(q, d, source, anchor, prompted, bare, gate, scale, rule, gamma=1.5, shared=None):
    """Compile one layer of a frozen intervention. q has orthonormal columns.

    shared optionally restores only the shared coordinate of the prompted
    state. It never enters the sparse code or the norm of the step.
    """
    if rule not in RULES:
        raise ValueError(f"Unknown update {rule!r}")
    if not 0 <= scale <= 1:
        raise ValueError("scale must be in [0,1]")
    weight = gate * scale
    mean = prompted.mean(0).to(d)
    ref = source
    if rule == "z_only":
        weight = 0.0
    elif rule == "recenter":
        ref = source - anchor + d
    elif rule in ("target", "target_full"):
        ref = mean
        if rule == "target_full":
            weight = gate
    elif rule == "mix":
        ref = gate * source + (1 - gate) * mean
    elif rule == "adaptive":
        stepped = bare.to(d) + gamma * d
        corr = (source - stepped) @ q
        residual = (prompted.to(d) - stepped) @ q
        weight = float(((residual * corr).sum() / (corr.square().sum() + 1e-10)).clamp(0, 1))
    projected_d = (d @ q) @ q.T
    if rule == "protect":
        unit = projected_d / projected_d.norm().clamp_min(1e-10)
        step = gamma * d
    else:
        step = gamma * (d - weight * projected_d)

    def update(h):
        h = h.float()
        if rule == "z_only" or weight == 0:
            state = h + step
        else:
            pull = ((ref - h) @ q) @ q.T
            if rule == "protect":
                pull = pull - (pull @ unit).unsqueeze(1) * unit
            state = h + step + weight * pull
        if shared is not None:
            state = state + ((mean - state) @ shared) @ shared.T
        return state

    return update


@dataclass
class ContextualOperator:
    ops: list
    layers: list
    support: list
    alignment: float
    rule: str
    restore_shared: bool
    gain: float = 1.5

    def generate(self, model, inputs, batch_size=25, max_new_tokens=8):
        """Steer raw task inputs once per batch during prefill."""
        return model.generate(
            [zs_prompt(x) for x in inputs],
            op=self.ops,
            layer=self.layers,
            prefill_only=True,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )


def build_contextual_operator(
    dictionary,
    code,
    signatures,
    clean_means,
    prompted,
    bare,
    *,
    rule="cass",
    scale=1.0,
    gamma=1.5,
    restore_shared=False,
    device="cuda",
    _bases=None,
):
    """Construct the update for a precomputed group-sparse code.

    signatures are stacked and deshared. prompted and bare map one-based
    layer indices to [examples, hidden] tensors. clean_means maps library
    task names to layer means from the mining pass.
    """
    D = dictionary
    z = np.mean(signatures, axis=0)
    names = code.support
    weights = np.array([np.linalg.norm(code.coeffs[n]) for n in names])
    if names:
        if weights.sum() <= 0:
            raise ValueError("The selected support has zero total weight")
        weights /= weights.sum()
    norm = sum(w * np.linalg.norm(D.anchors[n]) for w, n in zip(weights, names))
    direction = z * norm / (np.linalg.norm(z) + 1e-12) if names else z
    anchor = sum((w * D.anchors[n] for w, n in zip(weights, names)), start=np.zeros_like(z))
    gate = max(0.0, float(z @ anchor / (np.linalg.norm(z) * np.linalg.norm(anchor) + 1e-12)))
    step, mu = D.split(direction), D.split(anchor)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    ops = []
    for layer in D.layers:
        library = D.per_layer[layer]
        if names:
            if _bases is not None and layer in _bases:
                q = _bases[layer]
            else:
                basis = np.concatenate([library.bases[n] for n in names], axis=1)
                q = tensor(np.linalg.qr(basis)[0])
                if _bases is not None:
                    _bases[layer] = q
            source = sum(w * clean_means[n][layer] for w, n in zip(weights, names))
        else:
            q, source = np.zeros((D.d, 0)), np.zeros(D.d)
        shared = tensor(library.U0) if restore_shared else None
        ops.append(
            make_update(
                tensor(q),
                tensor(step[layer]),
                tensor(source),
                tensor(mu[layer]),
                prompted[layer],
                bare[layer],
                gate,
                scale,
                rule,
                gamma,
                shared,
            )
        )
    return ContextualOperator(ops, list(D.layers), list(names), gate, rule, restore_shared, gamma)


@torch.no_grad()
def adapt_contextual(
    model,
    dictionary,
    clean_means,
    examples,
    *,
    seed=20,
    rule="auto",
    scale=1.0,
    gamma=1.5,
    restore_shared=False,
    solver=None,
):
    """Use four examples to select and prepare a reusable operator.

    The caller builds the dictionary without the target and passes it here.
    solver can be a reusable GramSolver with a solve(signatures) method.
    By default a strict four-fold score selects the reference, gain
    and shared-coordinate option before the final four-example fit.
    Pass rule="cass" to skip selection and use the original fixed update.
    """
    if len(examples) != 4 or len({x for x, y in examples}) != 4:
        raise ValueError("Four distinct example inputs are required")
    if not all(0 < layer < model.L for layer in dictionary.layers):
        raise ValueError("Expected internal decoder block numbers")
    pos, _ = build_fewshot_pair_prompts(examples, random.Random(9000 + seed), n_reps=6)
    hp = model.last_token_hiddens(pos, batch_size=24)
    h0 = model.last_token_hiddens([zs_prompt(x) for x, y in examples], batch_size=4)
    prompted = {layer: hp[:, layer].reshape(4, 6, -1).mean(1) for layer in dictionary.layers}
    bare = {layer: h0[:, layer] for layer in dictionary.layers}
    if rule == "auto":
        from .self_calibration import select_update

        info = select_update(model, dictionary, clean_means, examples, bare, scale=scale, solver=solver)
        rule, gamma, restore_shared = info["selected"]
    diffs = {layer: (prompted[layer] - bare[layer]).numpy() for layer in dictionary.layers}
    signatures = [
        dictionary.project_out_shared(dictionary.stack({k: v[i] for k, v in diffs.items()}))
        for i in range(4)
    ]
    code = solve(dictionary, signatures) if solver is None else solver.solve(signatures)
    return build_contextual_operator(
        dictionary,
        code,
        signatures,
        clean_means,
        prompted,
        bare,
        rule=rule,
        scale=scale,
        gamma=gamma,
        restore_shared=restore_shared,
        device=model.device,
    )
