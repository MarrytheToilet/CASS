"""Dictionary corrections computed once per task, outside the generation loop."""

import json
import torch
from bank import HERE, ALL_TASKS, B
from replay import MODEL, canonical, identity, roles
from correction import clipped, contrast

MODES = ("full", "template", "prompt", "no_content")
PROFILES = MODES + tuple(f"omit_{i}" for i in range(8))
# The grid and the tie-break order apply only to development tasks.
GRID = {
    "growth": (0.15, 0.35, 0.6, 1.0),
    "mass": (0.3, 0.6, 1.0),
    "denoise": (0.05, 0.10, 0.2),
    "borrow": (0.05, 0.10, 0.2),
    "contrast": (0.05, 0.10, 0.2),
    "denoise_grow": (0.15, 0.35, 0.6),
}
FREE = (0.8, 1.2, 1.5, 2.0, 3.0)
GATES = ("full", "source", "template")


def rescale(x, f):
    """Change context odds by f while preserving the direction of each head bias."""
    w = x[..., :1]
    denom = (w + f * (1 - w)).clamp_min(1e-6)
    return torch.cat((w / denom, x[..., 1:] * (f / denom)), dim=-1)


class Prior:
    def __init__(self, device):
        p = json.loads((HERE / "profile.json").read_text())
        self.scores = torch.tensor([[p[n][k] for k in PROFILES] for n in ALL_TASKS], device=device)
        self.bank = torch.stack(
            [
                torch.stack([canonical(v[k]) for k in (3, 10)])
                for v in (torch.load(B / MODEL / (n + ".pt"), weights_only=True) for n in ALL_TASKS)
            ]
        ).to(device)
        self.device = device

    def prepare(self, row):
        self.row = row
        self.op = canonical(row["operator"]).to(self.device)
        names = set(ALL_TASKS) - {row["task"]}
        assert row["nearest"] in names and set(row["weights"]) <= names
        self.base = {}
        for key, weights in [
            ("mean", {n: 1 / len(names) for n in names}),
            ("skill", row["weights"] or {n: 1 / len(names) for n in names}),
            ("nearest", {row["nearest"]: 1.0}),
        ]:
            vec = torch.tensor([weights.get(n, 0.0) for n in ALL_TASKS], device=self.device)
            assert abs(sum(weights.values()) - 1) < 1e-5
            # Exclusion precedes pooling. No query, target slot count or test
            # answer enters the library profile or its choice of positions.
            prior = (vec @ self.bank.flatten(1)).view(*self.bank.shape[1:])
            perf = (vec @ self.scores).tolist()
            mode = min(MODES, key=lambda k: perf[PROFILES.index(k)])
            order = sorted(range(8), key=lambda j: -perf[4 + j])
            self.base[key] = (prior[0], prior[1], mode, order)
        self.gate = float(row["gate"])
        self.mode = self.base["skill"][2]
        return self

    def apply(self, method, param, source="skill"):
        op = self.op
        small, big, _, _ = self.base[source]
        if method == "free":
            return rescale(op, param)
        if method == "growth":
            result = op + param * (big - small)
        elif method == "mass":
            w3 = small[..., :1].clamp(1e-3, 0.999)
            w10 = big[..., :1].clamp(1e-3, 0.999)
            f = (torch.logit(w3) - torch.logit(w10)).clamp(-1.5, 1.5)
            result = rescale(op, (param * f).exp())
        elif method == "denoise":
            result = torch.lerp(op, small, param)
        elif method == "borrow":
            result = torch.lerp(op, big, param)
        elif method == "contrast":
            # Enlarge the residual relative to the short-context reference.
            return contrast(op, small, param)
        elif method == "denoise_grow":
            result = torch.lerp(op, small, 0.1) + param * (big - small)
        else:
            raise ValueError(method)
        return clipped(result)

    def sparse(self, x, source, bands=6):
        mask = identity(x)
        for j in self.base[source][3][:bands]:
            mask[4 * j : 4 * j + 4] = x[4 * j : 4 * j + 4]
        return mask

    def dev(self):
        out = {"to": self.op}
        for key, values in dict(GRID, free=FREE).items():
            for a in values:
                out[f"{key}:{a}"] = self.apply(key, a)
        out["template"] = roles(self.op, "template")
        out["source"] = roles(self.op, self.mode)
        return out

    def test(self, plan):
        m, a = plan["selected"].split(":")
        best = self.apply(m, float(a))
        mode = self.mode if plan["mask"] == "source" else plan["mask"]
        b = plan["free"].split(":")[1]
        # Secondary comparison: choose the correction by answer NLL instead
        # of accuracy, using only the same 24 development cells.
        low = min(
            (k for k in plan["dev"] if k.split(":")[0] in GRID), key=lambda k: plan["dev"][k][1]
        )
        alt, param = low.split(":")
        other = self.apply(alt, float(param))
        # Parameter transfer, selector controls, profile-only and layer-budget
        # controls. All variants share the target's four-example TO factors.
        return {
            "to": self.op,
            "skill": best,
            "mean": self.apply(m, float(a), "mean"),
            "nearest": self.apply(m, float(a), "nearest"),
            "free": self.apply("free", float(b)),
            "auto_pos": roles(self.op, self.mode),
            "combined": roles(best, mode),
            "sparse24": self.sparse(self.op, "skill"),
            "mean24": self.sparse(self.op, "mean"),
            "mean_pos": roles(self.op, self.base["mean"][2]),
            "nearest_pos": roles(self.op, self.base["nearest"][2]),
            "nll": other,
            "nll_mean": self.apply(alt, float(param), "mean"),
            "nll_pos": roles(other, mode),
            "template": roles(self.op, "template"),
            "mean_combined": roles(self.apply(m, float(a), "mean"), self.base["mean"][2]),
        }
