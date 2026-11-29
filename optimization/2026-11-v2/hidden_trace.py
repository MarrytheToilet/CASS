"""Dump last-token hidden states under each operator (prefill forward only).

For visualising how CASS v2 moves zero-shot states toward the ICL manifold.
Run from optimization/2026-09-27-night (imports its helpers).
Output: hidden_trace/{task}.pt with {method: {layer: [n, d] float16}}.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path.cwd()
sys.path.insert(0, str(HERE))
from common import ALL_TASKS, load_g, make_dict  # noqa: E402
from freeze_extensions import freeze  # noqa: E402
from signature_confirm import extract  # noqa: E402
from efficient_ops import selected_zlist  # noqa: E402
from variant_ops import OperatorFactory  # noqa: E402
from fast_solver import GramSolver  # noqa: E402
from extension_confirm import dictionary_free_ops  # noqa: E402
from cass.models import HookedLM  # noqa: E402
from cass.tasks import load_task, synthetic_tasks, zs_prompt, icl_prompt  # noqa: E402
from cass.compound import COMPOUND_REGISTRY, load_compound  # noqa: E402

CAPTURE = [16, 20, 24, 28, 31]
OUT = HERE / "hidden_trace"
OUT.mkdir(exist_ok=True)


@torch.no_grad()
def forward_capture(hlm, prompts, ops, lys, bs=10):
    store = {l: [] for l in CAPTURE}
    for i in range(0, len(prompts), bs):
        enc = hlm.tok(prompts[i:i + bs], return_tensors="pt",
                      padding=True).to(hlm.device)
        handles = []
        for op, layer in zip(ops or [], lys or []):
            def hook(m, inp, out, operation=op):
                h = out[0] if isinstance(out, tuple) else out
                h[:, -1, :] = operation(h[:, -1, :]).to(h.dtype)
            handles.append(hlm.layers[layer - 1].register_forward_hook(hook))
        for l in CAPTURE:
            def cap(m, inp, out, layer=l):
                h = out[0] if isinstance(out, tuple) else out
                store[layer].append(h[:, -1, :].float().cpu().half())
            handles.append(hlm.layers[l - 1].register_forward_hook(cap))
        try:
            hlm.model(**enc)
        finally:
            for h in handles:
                h.remove()
    return {l: torch.cat(v) for l, v in store.items()}


def main():
    torch.set_num_threads(2)
    selected = freeze()
    layers = [12, 16]
    raw = load_g("llama31-8b", layers)
    null = {l: {} for l in layers}
    clean = {}
    for name in ALL_TASKS:
        b = torch.load(HERE / "llama_null_activations" / f"{name}.pt",
                       weights_only=True)
        for l in layers:
            null[l][name] = b["G_by_layer"][l].numpy()
        clean[name] = {l: b["clean_mean"][l].numpy() for l in layers}
    cfg = selected["combined"]["config"].copy()
    f = cfg.get("null_fraction", 0.)
    mix = {ff: {l: {n: (1 - ff) * raw[l][n] + ff * null[l][n]
                    for n in ALL_TASKS} for l in layers} for ff in {0., f}}
    dicts = {ff: make_dict(G, layers) for ff, G in mix.items()}
    solvers = {ff: GramSolver(D) for ff, D in dicts.items()}
    hlm = HookedLM("llama31-8b")
    seed = 20
    suites = [("novel", list(synthetic_tasks())),
              ("compound", list(COMPOUND_REGISTRY))]
    for suite, names in suites:
        for name in names:
            path = OUT / f"{name}.pt"
            if path.exists():
                continue
            task = load_compound(name) if suite == "compound" else load_task(name)
            queries = task.eval_queries
            rng = np.random.default_rng(100 * seed + 4)
            ex = [task.fewshot_pool[i] for i in
                  rng.choice(len(task.fewshot_pool), 4, replace=False)]
            cp = HERE / f"cache_signature_confirm_{name}_{seed}.pt"
            data = torch.load(cp, weights_only=True) if cp.exists() \
                else extract(hlm, ex, layers, seed)
            fac, codes = {}, {}
            for ff, D in dicts.items():
                zl = selected_zlist(D, {l: (1 - ff) * data["raw"][l] + ff * data["null"][l]
                                        for l in layers})
                code = solvers[ff].solve(zl)
                fac[ff] = (OperatorFactory(D, code, zl, clean), zl)
                codes[ff] = code
            V = np.asarray(fac[f][1])
            V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
            agree = float((V @ V.T)[np.triu_indices(4, 1)].mean())
            strength = {"coverage": max(0., 1 - codes[f].residual ** 2),
                        "uncertainty": float(np.clip(1 - agree, 0, 1))
                        }.get(cfg["correction"], cfg["correction"])
            p0 = [zs_prompt(x) for x, _ in queries]
            runs = {
                "zero": (p0, None, None),
                "v2": (p0, *fac[f][0].ops(cfg["kind"], cfg["gamma"], strength)),
                "v2_no_corr": (p0, *fac[f][0].ops(cfg["kind"], cfg["gamma"], 0.)),
                "submitted": (p0, *fac[0.][0].ops("original", 1., 1.)),
                "icl1": ([icl_prompt(ex[:1], x) for x, _ in queries], None, None),
                "icl4": ([icl_prompt(ex, x) for x, _ in queries], None, None),
            }
            dcfg = selected["dictionary_free"]["config"]
            runs["dict_free"] = (p0, *dictionary_free_ops(dcfg, data, hlm, ex))
            res = {m: forward_capture(hlm, p, o, l) for m, (p, o, l) in runs.items()}
            torch.save({"suite": suite, "states": res,
                        "support": codes[f].support,
                        "residual": float(codes[f].residual),
                        "gate": float(fac[f][0].gate), "strength": strength},
                       path)
            print(suite, name, codes[f].support, flush=True)
    (OUT / "_done").write_text("ok\n")


if __name__ == "__main__":
    main()
