"""CPU integration checks with a tiny random model and the real local tokenizer."""

import unittest
from types import SimpleNamespace
import torch
from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
from adaptive import CONFIG, fold_scores, transform
from ordered import extract, encode, block, prefix_indices
from replay import answer_nll, identity
from cass.config import MODEL_PATHS
from bank import CFG, tensorize
from transfer_to import core


class MatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        tok = AutoTokenizer.from_pretrained(MODEL_PATHS["llama31-8b"], local_files_only=True)
        tok.padding_side = "left"
        tok.pad_token = tok.eos_token
        cfg = LlamaConfig(
            vocab_size=len(tok),
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=32,
            intermediate_size=48,
            attn_implementation="eager",
        )
        m = LlamaForCausalLM(cfg).eval()
        m.set_attn_implementation("eager")
        cls.lm = SimpleNamespace(L=32, d=32, layers=m.model.layers, model=m, tok=tok, device="cpu")
        cls.ex = [
            ("New Zealand", "New Zealand Dollar"),
            ("Italy", "Euro"),
            ("Japan", "Yen"),
            ("United States", "US Dollar"),
        ]
        cls.data = extract(cls.lm, cls.ex)

    @torch.no_grad()
    def test_prefix_reuse(self):
        rows = encode(self.lm, self.ex)
        self.assertIsNotNone(prefix_indices(rows))
        fast = extract(self.lm, self.ex, reuse=True)
        for k, value in fast.items():
            torch.testing.assert_close(value, self.data[k], rtol=1e-4, atol=2e-6)
        rows[-1][0][-1] += 1
        self.assertIsNone(prefix_indices(rows))

    @torch.no_grad()
    def test_reduced_folds(self):
        for j in range(4):
            ex = self.ex.copy()
            ex[j] = ("Another input!", "A different answer")
            a = encode(self.lm, ex)
            b = encode(self.lm, self.ex)
            sl = slice(24 + 6 * j, 30 + 6 * j)
            self.assertEqual(a[sl], b[sl])
            recomputed = block(self.lm, a[sl]).mean(0)
            torch.testing.assert_close(recomputed, self.data["fold"][j], rtol=1e-4, atol=2e-6)

    @torch.no_grad()
    def test_reference_extraction(self):
        op = []
        for j, (x, y) in enumerate(self.ex):
            demos = [dict(input=t, output=v) for i, (t, v) in enumerate(self.ex) if i != j]
            op.append(
                core._extract_one_sample(
                    self.lm.model, self.lm.tok, demos, dict(input=x), " " + y, CFG
                )
            )
        expected = tensorize(core._aggregate_circuits(op, CFG))
        torch.testing.assert_close(self.data["single"], expected, rtol=1e-4, atol=3e-6)

    @torch.no_grad()
    def test_fold_loss_matches_separate_calls(self):
        self.lm.model.set_attn_implementation("sdpa")
        try:
            ref = self.data["single"]
            scores = fold_scores(self.lm, self.data["fold"], ref, self.ex)
            for j, example in enumerate(self.ex):
                cases = {
                    s + "/" + k: transform(self.data["fold"][j], center, k)
                    for s, center in (("mean", ref), ("simple", identity(ref)))
                    for k in CONFIG
                }
                direct = answer_nll(self.lm, cases, [example])
                for k, val in direct.items():
                    self.assertAlmostEqual(val, scores[k][j], places=4)
        finally:
            self.lm.model.set_attn_implementation("eager")


if __name__ == "__main__":
    unittest.main()
