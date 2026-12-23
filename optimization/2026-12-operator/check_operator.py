"""CPU checks of the new updates on synthetic orthonormal bases."""

from types import SimpleNamespace

import torch

from operator_study import GAMMA, RULES, operator


def check():
    torch.manual_seed(42)
    for rank in (0, 1, 6):
        q = torch.linalg.qr(torch.randn(24, rank)).Q
        d, m, source = torch.randn(3, 24)
        h = torch.randn(8, 24)
        bare = {1: torch.randn(4, 24)}
        pos = {1: torch.randn(4, 24)}
        geometry = SimpleNamespace(layers=[1], split=lambda x: {1: x})
        fac = SimpleNamespace(gate=0.8, D=geometry, mu=source, geometry=lambda k: [(q, d, m)])
        b = h + GAMMA * d
        for rule in RULES:
            ops, layers = operator(fac, pos, bare, 0.25, rule)
            assert layers == [1]
            y = ops[0](h)
            correction = y - b
            assert y.shape == h.shape and torch.isfinite(y).all()
            torch.testing.assert_close(correction, (correction @ q) @ q.T, atol=3e-6, rtol=1e-5)
            if rule == "protect":
                torch.testing.assert_close(correction @ d, torch.zeros(len(h)), atol=5e-6, rtol=0.0)
            if rule in ("target", "target_full"):
                a = 0.2 if rule == "target" else 0.8
                torch.testing.assert_close(
                    y, b + a * ((pos[1].mean(0) - b) @ q) @ q.T, atol=3e-6, rtol=1e-5
                )
            if rule == "adaptive":
                stepped = bare[1] + GAMMA * d
                residual = pos[1] - ops[0](bare[1])
                for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    candidate = stepped + a * ((m - stepped) @ q) @ q.T
                    assert residual.norm() <= (pos[1] - candidate).norm() + 1e-5
    print("Operator checks passed for empty, rank-one and rank-six supports.")


if __name__ == "__main__":
    check()
