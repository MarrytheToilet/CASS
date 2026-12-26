"""Reuse the mean short-context reference with a four-example Task Operator.

Each tensor has shape [block, slot, head, 1 + head_dim]. The first coordinate
is the attention multiplier. All other coordinates are head contributions.
"""

from pathlib import Path
import math
import torch


def clipped(x):
    return torch.cat((x[..., :1].clamp(0, 1), x[..., 1:]), dim=-1)


def contrast(operator, reference, strength=0.2):
    """Apply the correction once at adaptation time. Both inputs stay unchanged."""
    if operator.shape != reference.shape or operator.ndim != 4 or operator.size(-1) < 2:
        raise ValueError("Expected two aligned [block, slot, head, 1 + head_dim] tensors")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Expected a finite, nonnegative strength")
    return clipped(operator + strength * (operator - reference))


def load_mean(folder, *, target, device="cpu"):
    """Pool all three-shot task operators in folder except the named target.

    Supply only the library of the same model and prompt format. For new tasks
    outside that library the same reference can be cached and shared.
    """
    paths = [
        p
        for p in sorted(Path(folder).glob("*.pt"))
        if p.stem != target and not p.name.endswith(".partial.pt")
    ]
    if not paths:
        raise ValueError("No other library entry is available")
    tensors = []
    for path in paths:
        x = torch.load(path, weights_only=True, map_location="cpu")[3]
        if x.ndim != 4 or x.shape[1] != 7 or not torch.isfinite(x).all():
            raise ValueError(f"Invalid library layout or values in {path}")
        tensors.append(x.float())
    return torch.stack(tensors).mean(0).to(device)


def adjust_circuit(circuit, reference, strength=0.2):
    """Copy a five-template-slot TO circuit and update its replay factors."""
    if reference.ndim != 4 or reference.size(1) != 7:
        raise ValueError("Expected five template slots, content and output")
    if circuit["meta"]["n_layers"] != len(reference):
        raise ValueError("Layer count does not match the library")
    records = {}
    for i, ref in enumerate(reference):
        source = circuit["records_by_layer"][i]
        if (
            [r["position_type"] for r in source] != ["template"] * 5 + ["content", "output"]
            or [r["rank"] for r in source[:5]] != list(range(5))
            or not all(r["broadcast"] for r in source[-2:])
        ):
            raise ValueError("Unsupported template or grouping of head factors")
        w = torch.stack([r["w"] for r in source])
        b = torch.stack([r["context_heads"] for r in source])
        op = torch.cat((w[..., None], b), dim=-1).float()
        factors = contrast(op[None], ref[None].to(op), strength)[0]
        records[i] = [
            dict(r, w=z[..., 0], context_heads=z[..., 1:]) for r, z in zip(source, factors)
        ]
    return dict(circuit, records_by_layer=records)
