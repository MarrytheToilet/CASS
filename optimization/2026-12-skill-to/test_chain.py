"""Independent checks for source exclusions, ordering, thresholds and batched scoring."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import torch
import math
import test_adaptive as tiny
from confidence import needs_search, guarded_path
from chain import choose, first, middle, likelihood
from replay import answer_nll, identity
from clean_bank import excluded, pool_for, contexts, ALL_TASKS
from chain_extra import pairs
from chain_run import target_operator


class ChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tiny.MatchingTests.setUpClass()
        cls.lm = tiny.MatchingTests.lm
        cls.ops = {
            "ref": tiny.MatchingTests.data["full"],
            "empty": identity(tiny.MatchingTests.data["full"]),
        }

    @torch.no_grad()
    def test_target_operator_without_private_cache(self):
        ex = tiny.MatchingTests.ex
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "target.pt"
            with patch("chain_run.path", return_value=file):
                try:
                    live = target_operator(self.lm, "test", 20, ex)
                    self.assertEqual(live.shape, self.ops["ref"].shape)
                    self.assertTrue(torch.isfinite(live).all())
                    torch.save({"examples": ex, "operator": live}, file)
                    cached = target_operator(self.lm, "test", 20, ex)
                    torch.testing.assert_close(live, cached)
                finally:
                    self.lm.model.set_attn_implementation("eager")

    @torch.no_grad()
    def test_likelihood(self):
        ex = tiny.MatchingTests.ex
        alternate = [("q " + x, y) for x, y in ex]
        for batch in (8, 32):
            full = likelihood(self.lm, self.ops, ex + alternate, max_batch=batch)
            for i, queries in enumerate((ex, alternate)):
                prior = answer_nll(self.lm, self.ops, queries)
                for name in self.ops:
                    self.assertAlmostEqual(prior[name], full[name][i][0], places=4)
                    self.assertTrue(0 <= full[name][i][1] <= 4)

    def test_route_constraints(self):
        candidates = {
            "a": (0.19, 4),
            "a|b": (0.1, 4),
            "b|a": (0.05, 2),
            "c|a": (0.11, 3),
            "c": (0.001, 4),
        }
        self.assertEqual(choose(candidates, ["a"], 0.21), "c|a")
        self.assertEqual(choose(candidates, ["a"], 0.21, mode="narrow"), "a")
        self.assertEqual(choose(candidates, ["a", "b"], 0.21, mode="narrow"), "a|b")
        self.assertEqual(choose(candidates, ["a", "b"], 0.21, mode="single"), "a")
        self.assertEqual(choose(candidates, ["a", "b"], 0.1), "adaptive")
        self.assertEqual(choose(candidates, [], 0.8), "adaptive")
        self.assertEqual(first("  one two\nthree"), "one two")
        self.assertEqual(
            middle(["  ", "two\nx"], [("a", "ignore"), ("b", "ignore")]), [("a", ""), ("two", "")]
        )

    def test_confidence_gate(self):
        threshold = math.log(2)
        info = {"mode": "high", "loss": {"mean/high": [0.2, 0.3, 0.5, 5.0]}}
        self.assertFalse(needs_search(info))
        self.assertEqual(guarded_path(info, "a|b"), "adaptive")
        info["loss"]["mean/high"] = [0.2, 0.3, threshold, 5.0]
        self.assertTrue(needs_search(info))
        self.assertEqual(guarded_path(info, "a|b"), "a|b")
        info["loss"]["mean/high"] = [0.2, 0.3, 0.1, float("nan")]
        with self.assertRaises(ValueError):
            needs_search(info)

    def test_banned(self):
        banned = excluded()
        for n in ALL_TASKS:
            for shots, (x, _) in contexts(n, pool_for(n, banned)):
                self.assertNotIn(x.casefold(), banned)
                self.assertFalse(banned.intersection(s.casefold() for s, _ in shots))
        additional = list(pairs())
        self.assertEqual(len(additional), 36)
        self.assertTrue(
            all(x.casefold() in banned for _, _, ex, qs in additional for x, _ in ex + qs)
        )


if __name__ == "__main__":
    unittest.main()
