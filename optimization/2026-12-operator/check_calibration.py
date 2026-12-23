"""Check folded scoring against causal one-token predictions on a tiny CPU model."""

from types import SimpleNamespace

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from operator_study import zs_prompt
from cass.contextual import adapt_contextual
from cass.dictionary import build_multilayer_dictionary
from cass.self_calibration import _score, fold_inputs, _answer_ids, candidates


class Tokens:
    pad_token_id = 0

    def encode(self, text):
        return [1] + [2 + ord(c) % 96 for c in text]

    def __call__(self, texts):
        return {"input_ids": [self.encode(t) for t in texts]}


def check_adaptation(model, examples):
    """Compare the default selector with running its selected settings directly."""
    rng = np.random.default_rng(22)
    names = ("a", "b", "c")
    layers = (1, 2)
    data = {i: {n: rng.normal(size=(12, 32)) for n in names} for i in layers}
    clean = {n: {i: rng.normal(size=32) for i in layers} for n in names}
    library = build_multilayer_dictionary(data, r0=1, r_max=4)
    counts = []

    def capture(prompts, batch_size):
        counts.append(len(prompts))
        rows = []
        for p in prompts:
            ids = torch.tensor([model.tok.encode(p)])
            result = model.model(ids, output_hidden_states=True, use_cache=False)
            rows.append(torch.stack([h[0, -1] for h in result.hidden_states]))
        return torch.stack(rows)

    model.L = len(model.layers)
    model.last_token_hiddens = capture
    # Transformers can install persistent output-capture hooks on first use.
    capture(["warmup"], 1)
    counts.clear()
    initial_hooks = [dict(block._forward_hooks) for block in model.layers]
    auto = adapt_contextual(model, library, clean, examples)
    assert counts == [24, 4, 24]
    assert (auto.rule, auto.gain, auto.restore_shared) in candidates()
    counts.clear()
    fixed = adapt_contextual(
        model,
        library,
        clean,
        examples,
        rule=auto.rule,
        gamma=auto.gain,
        restore_shared=auto.restore_shared,
    )
    assert counts == [24, 4] and auto.support == fixed.support
    h = torch.randn(5, 32)
    for left, right in zip(auto.ops, fixed.ops, strict=True):
        torch.testing.assert_close(left(h), right(h))
    assert [dict(block._forward_hooks) for block in model.layers] == initial_hooks


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    tokens = Tokens()
    examples = [("xx" + str(j) * j + "a", str(j) + "y" * (j + 1)) for j in range(4)]
    prompts = fold_inputs(examples)
    assert len(prompts) == 24
    for j, (x, y) in enumerate(examples):
        assert all(x not in p and y not in p for p in prompts[6 * j : 6 * j + 6])
    assert (len(candidates()), len(candidates(True))) == (12, 6)
    lm = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=100,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=3,
        )
    ).eval()
    model = SimpleNamespace(model=lm, layers=lm.model.layers, device="cpu", tok=tokens)
    groups = [
        [
            SimpleNamespace(layers=[1, 2], ops=[lambda h: h, lambda h: h]),
            SimpleNamespace(layers=[1, 2], ops=[lambda h: h.roll(5, -1), lambda h: -h]),
        ]
        for _ in examples
    ]
    got, count = _score(model, examples, groups)
    assert all(not block._forward_hooks for block in model.layers)
    expected_tokens = 0
    for j, (x, y) in enumerate(examples):
        pre, ans = _answer_ids(tokens, x, y)
        expected_tokens += len(pre) + len(ans) - 1
        assert pre == tokens.encode(zs_prompt(x))
        for k, candidate in enumerate(groups[j]):
            handles = []
            try:
                for layer, op in zip(candidate.layers, candidate.ops):

                    def hook(module, inputs, output, edit=op):
                        h = output[0] if isinstance(output, tuple) else output
                        h[:, len(pre) - 1] = edit(h[:, len(pre) - 1])

                    handles.append(model.layers[layer - 1].register_forward_hook(hook))
                terms = []
                for t, label in enumerate(ans):
                    logits = lm(torch.tensor([pre + ans[:t]]), use_cache=False).logits[0, -1]
                    terms.append(logits.log_softmax(-1)[label])
                assert abs(float(torch.stack(terms).mean()) - got[j, k]) < 1e-5
            finally:
                for handle in handles:
                    handle.remove()
    assert expected_tokens == count
    check_adaptation(model, examples)
    print(
        "Verified held-out contexts, token counts, causal scores and replay of the chosen update."
    )


if __name__ == "__main__":
    main()
