"""Small CPU regression checks, independent of the LLM and upstream package."""

import tempfile
from pathlib import Path
import unittest
import torch

from correction import adjust_circuit, contrast, load_mean


class CorrectionTests(unittest.TestCase):
    def test_reference(self):
        with tempfile.TemporaryDirectory() as d:
            for name, v in [("out", 99.0), ("first", 0.25), ("second", 0.5)]:
                torch.save(
                    {3: torch.full((2, 7, 2, 3), v), 10: torch.zeros(2, 7, 2, 3)},
                    Path(d) / (name + ".pt"),
                )
            ref = load_mean(d, target="out")
            torch.testing.assert_close(ref, torch.full_like(ref, 0.375))

    def test_update(self):
        op = torch.tensor([[[[0.1, 2.0], [0.95, -2.0]]]])
        base = torch.tensor([[[[0.8, -1.0], [0.2, 1.0]]]])
        before = op.clone()
        actual = contrast(op, base)
        torch.testing.assert_close(op, before)
        torch.testing.assert_close(actual, torch.tensor([[[[0.0, 2.6], [1.0, -2.6]]]]))
        torch.testing.assert_close(contrast(op, base, 0.0), op)
        torch.testing.assert_close(contrast(op, op), op)
        with self.assertRaises(ValueError):
            contrast(op, base[0])

    def test_wrapper(self):
        factors = torch.rand((2, 7, 3, 5))
        ref = torch.rand_like(factors)

        def circuit(t):
            types = ["template"] * 5 + ["content", "output"]
            return dict(
                meta=dict(n_layers=len(t)),
                records_by_layer={
                    i: [
                        dict(
                            position_type=k,
                            rank=j,
                            broadcast=j >= 5,
                            w=z[:, 0],
                            context_heads=z[:, 1:],
                        )
                        for j, (k, z) in enumerate(zip(types, layer))
                    ]
                    for i, layer in enumerate(t)
                },
            )

        src = circuit(factors)
        dst = adjust_circuit(src, ref)
        expected = circuit(contrast(factors, ref))
        for i in range(2):
            for j in range(7):
                for k in ("w", "context_heads"):
                    torch.testing.assert_close(
                        dst["records_by_layer"][i][j][k], expected["records_by_layer"][i][j][k]
                    )
        src["records_by_layer"][0][0]["rank"] = 1
        with self.assertRaises(ValueError):
            adjust_circuit(src, ref)


if __name__ == "__main__":
    unittest.main()
