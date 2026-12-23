"""Model loading, last-token hidden capture at all layers, and steered generation.

Layer convention: hidden index l in 0..L, where 0 = embedding output and
l>=1 = output of decoder layer l-1. Injection "at layer l" hooks decoder
layer l-1's output, so it matches activations captured at hidden index l.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MODEL_PATHS


def _batched(seq, bs):
    for i in range(0, len(seq), bs):
        yield seq[i:i + bs]


class HookedLM:
    def __init__(self, model_key: str, dtype=torch.bfloat16, device="cuda"):
        path = str(MODEL_PATHS[model_key])
        self.key = model_key
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=dtype, attn_implementation="sdpa"
        ).to(device)
        self.model.eval()
        self.layers = self.model.model.layers
        self.L = len(self.layers)
        self.d = self.model.config.hidden_size

    @torch.no_grad()
    def last_token_hiddens(self, prompts, batch_size=8):
        """Returns [N, L+1, d] float32 CPU tensor of last-token hidden states."""
        outs = []
        for chunk in _batched(prompts, batch_size):
            enc = self.tok(chunk, return_tensors="pt", padding=True).to(self.device)
            out = self.model(**enc, output_hidden_states=True, use_cache=False)
            hs = torch.stack([h[:, -1, :] for h in out.hidden_states], dim=1)
            outs.append(hs.float().cpu())
            del out
        return torch.cat(outs)

    def _steer_hook(self, op, prefill_only=False):
        seen = False

        def hook(module, inputs, output):
            nonlocal seen
            if prefill_only and seen:
                return
            seen = True
            h = output[0] if isinstance(output, tuple) else output
            h[:, -1, :] = op(h[:, -1, :]).to(h.dtype)
        return hook

    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=8, batch_size=16, op=None, layer=None,
                 prefill_only=False):
        """Greedy generation with one or multiple last-token interventions.

        The original pipeline intervenes at every step. Contextual steering
        sets prefill_only to apply each layer hook once per prompt batch.
        """
        ops, layers = [], []
        if op is not None:
            ops = op if isinstance(op, (list, tuple)) else [op]
            layers = layer if isinstance(layer, (list, tuple)) else [layer]
            if len(ops) != len(layers) or not all(1 <= idx <= self.L for idx in layers):
                raise ValueError("Provide a valid decoder block for every intervention")
        texts = []
        for chunk in _batched(prompts, batch_size):
            handles = []
            try:
                for operation, idx in zip(ops, layers):
                    handles.append(self.layers[idx - 1].register_forward_hook(
                        self._steer_hook(operation, prefill_only)))
                enc = self.tok(chunk, return_tensors="pt", padding=True).to(self.device)
                out = self.model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False,
                    pad_token_id=self.tok.pad_token_id,
                )
                gen = out[:, enc.input_ids.shape[1]:]
                texts.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
            finally:
                for handle in handles:
                    handle.remove()
        return texts
