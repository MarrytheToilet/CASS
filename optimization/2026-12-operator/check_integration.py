"""Check the public CASS interface and hook lifetimes without GPU or weights."""

from types import SimpleNamespace

import numpy as np
import torch

from operator_study import RULES, operator
from cass.contextual import build_contextual_operator, adapt_contextual
from cass.dictionary import build_multilayer_dictionary
from cass.models import HookedLM
from cass.solver import SparseCode


def check_geometry():
    rng = np.random.default_rng(27)
    torch.manual_seed(120)
    layers = [1, 2]
    G = {idx: {name: rng.normal(size=(20, 48)) for name in ["x", "y", "z"]} for idx in layers}
    D = build_multilayer_dictionary(G, r0=1, r_max=6)
    clean = {name: {idx: rng.normal(size=48) for idx in layers} for name in ["x", "y", "z"]}
    coeffs = {key: np.ones(6) for key in ["x", "y"]}
    code = SparseCode(coeffs, list(coeffs), np.zeros(96), 0.0, 0.05)
    mu = (D.anchors["x"] + D.anchors["y"]) / 2
    z = mu + 0.1 * rng.normal(size=96)
    d = (
        z
        * ((np.linalg.norm(D.anchors["x"]) + np.linalg.norm(D.anchors["y"])) * 0.5)
        / (np.linalg.norm(z) + 1e-12)
    )
    fac = SimpleNamespace(
        D=D, mu=mu, gate=float(z @ mu / (np.linalg.norm(z) * np.linalg.norm(mu) + 1e-12))
    )

    def geometry(mode):
        output = []
        for idx in layers:
            basis = np.concatenate([D.per_layer[idx].bases[key] for key in ["x", "y"]], axis=1)
            q = np.linalg.qr(basis)[0]
            m = 0.5 * (clean["x"][idx] + clean["y"][idx])
            output.append(
                tuple(torch.as_tensor(x, dtype=torch.float32) for x in (q, D.split(d)[idx], m))
            )
        return output

    fac.geometry = geometry
    bare = {idx: torch.randn(4, 48) for idx in layers}
    pos = {idx: torch.randn(4, 48) for idx in layers}
    h = torch.randn(16, 48)
    for rule in RULES:
        ops, _ = operator(fac, pos, bare, 0.25, rule)
        for restore in (False, True):
            result = build_contextual_operator(
                D,
                code,
                [z],
                clean,
                pos,
                bare,
                rule=rule,
                scale=0.25,
                restore_shared=restore,
                device="cpu",
            )
            for idx, expected, got in zip(layers, ops, result.ops):
                target = expected(h)
                if restore:
                    shared = torch.as_tensor(D.per_layer[idx].U0, dtype=h.dtype)
                    target = target + ((pos[idx].mean(0) - target) @ shared) @ shared.T
                torch.testing.assert_close(got(h), target, atol=2e-6, rtol=1e-5)
    lengths = []

    def capture(prompts, batch_size):
        lengths.append((len(prompts), batch_size))
        return torch.randn(len(prompts), 4, 48)

    model = SimpleNamespace(L=3, device="cpu", last_token_hiddens=capture)
    result = adapt_contextual(
        model,
        D,
        clean,
        [(str(i), str(i + 1)) for i in range(4)],
        rule="target",
        solver=SimpleNamespace(solve=lambda sigs: code),
    )
    assert lengths == [(24, 24), (4, 4)] and result.layers == layers


def check_hooks():
    class Encoding(dict):
        def to(self, device):
            return self

        @property
        def input_ids(self):
            return self["input_ids"]

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, xs, **kwargs):
            return Encoding(input_ids=torch.ones(len(xs), 2, dtype=torch.long))

        def batch_decode(self, ids, **kwargs):
            return ["out"] * len(ids)

    lm = HookedLM.__new__(HookedLM)
    lm.L = 2
    lm.device = "cpu"
    lm.tok = Tokenizer()
    lm.layers = [torch.nn.Identity(), torch.nn.Identity()]

    def fake_generate(input_ids, **kwargs):
        for n in [2, 1, 1]:
            for layer in lm.layers:
                layer(torch.ones(len(input_ids), n, 5))
        return input_ids

    lm.model = SimpleNamespace(generate=fake_generate)
    for prefill, expected in [(True, [2, 2, 2, 2, 1, 1]), (False, [2] * 12 + [1] * 6)]:
        log = []

        def edit(h):
            log.append(len(h))
            return h + 1.0

        out = lm.generate(["p"] * 5, op=[edit, edit], layer=[1, 2], batch_size=2, prefill_only=prefill)
        assert log == expected and len(out) == 5
        assert all(not layer._forward_hooks for layer in lm.layers)

    def fail(h):
        raise RuntimeError("deliberate")

    try:
        lm.generate(["p"], op=fail, layer=1, prefill_only=True)
    except RuntimeError as e:
        assert str(e) == "deliberate"
    else:
        raise AssertionError("hook did not run")
    assert all(not layer._forward_hooks for layer in lm.layers)


if __name__ == "__main__":
    check_geometry()
    check_hooks()
    print("Verified compiled updates, rank-one restoration, extraction counts and batch hooks.")
