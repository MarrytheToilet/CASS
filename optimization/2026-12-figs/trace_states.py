"""Last-token hidden states under the current operator, for the state-space figures.

    python optimization/2026-12-figs/trace_states.py [--check] [--shard i/n]

One prefill forward per prompt, no decoding. For every task and the seed-20
demonstrations it stores zero-shot, z-only, CASS and ICL-4 states at CAPTURE
layers, the states entering each injection layer, and the operator geometry
(projector basis Q, scaled direction d, reference state mu+, gate).
Output: trace/{task}.pt. Needs 2026-11-v2/llama_null3 and 2026-11-v2/sig.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-11-v2'))
sys.path.insert(0, str(HERE.parent / '2026-11-round4'))
from v2lib import (NEW, ALL_TASKS, SUITES, get_task, make_dict, generate, GramSolver,  # noqa: E402
                   selected_zlist, load_null, zs_prompt, icl_prompt, accuracy, demos)
from round4_gpu import build_ops, LAY3  # noqa: E402
from cass.config import MODEL_PATHS  # noqa: E402
from cass.models import HookedLM  # noqa: E402

LAYERS, GAMMA, SEED = [12, 16], 1.5, 20
CAPTURE = [12, 16, 20, 24, 28, 31]
OUT = HERE / 'trace'


def load_model():
    """HookedLM with weights placed straight on the GPU (host RAM is smaller than the model)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = str(MODEL_PATHS['llama31-8b'])
    hlm = HookedLM.__new__(HookedLM)
    hlm.key, hlm.device = 'llama31-8b', 'cuda'
    hlm.tok = AutoTokenizer.from_pretrained(path)
    hlm.tok.padding_side = 'left'
    if hlm.tok.pad_token is None:
        hlm.tok.pad_token = hlm.tok.eos_token
    hlm.model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={'': 0}, low_cpu_mem_usage=True,
        attn_implementation='sdpa').eval()
    hlm.layers = hlm.model.model.layers
    hlm.L, hlm.d = len(hlm.layers), hlm.model.config.hidden_size
    return hlm


@torch.no_grad()
def capture(hlm, prompts, ops, lys, bs=10):
    post = {l: [] for l in CAPTURE}
    pre = {l: [] for l in lys or []}
    for i in range(0, len(prompts), bs):
        enc = hlm.tok(prompts[i:i + bs], return_tensors='pt', padding=True).to(hlm.device)
        handles = []
        for op, layer in zip(ops or [], lys or []):
            def hook(m, inp, out, operation=op, layer=layer):
                h = out[0] if isinstance(out, tuple) else out
                pre[layer].append(h[:, -1, :].float().cpu().half())
                h[:, -1, :] = operation(h[:, -1, :]).to(h.dtype)
            handles.append(hlm.layers[layer - 1].register_forward_hook(hook))
        for l in CAPTURE:
            def cap(m, inp, out, layer=l):
                h = out[0] if isinstance(out, tuple) else out
                post[layer].append(h[:, -1, :].float().cpu().half())
            handles.append(hlm.layers[l - 1].register_forward_hook(cap))
        try:
            hlm.model.model(**enc, use_cache=False)
        finally:
            for h in handles:
                h.remove()
    return {l: torch.cat(v) for l, v in post.items()}, {l: torch.cat(v) for l, v in pre.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true',
                    help='decode two tasks and print accuracy for comparison with the Round 4 ledger')
    ap.add_argument('--shard', default='0/1', help='i/n: process every n-th task starting at i')
    args = ap.parse_args()
    shard, n_shards = map(int, args.shard.split('/'))
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    G, clean = load_null(NEW / 'llama_null3', ALL_TASKS, LAY3)
    hlm = load_model()
    full = {}
    index = -1
    for suite, names in SUITES:
        for name in names:
            index += 1
            if index % n_shards != shard:
                continue
            path = OUT / f'{name}.pt'
            if path.exists() and not args.check:
                continue
            task = get_task(name)
            excl = name if suite == 'loto' else None
            if excl is None and full:
                D, S = full['d']
            else:
                D = make_dict(G, LAYERS, exclude=excl)
                S = GramSolver(D)
                if excl is None:
                    full['d'] = (D, S)
            queries = task.eval_queries
            p0 = [zs_prompt(x) for x, _ in queries]
            ex = demos(task, SEED, 4)
            sig = torch.load(NEW / 'sig' / f'k4_{name}_{SEED}.pt', weights_only=True)
            zl = selected_zlist(D, {l: sig['null'][l] for l in LAYERS})
            runs = {'zero': (p0, None, None), 'icl4': ([icl_prompt(ex, x) for x, _ in queries], None, None)}
            geo = {}
            for mode in ['zonly', 'full']:
                ops, lys, info = build_ops(D, S, zl, clean, mode, GAMMA)
                runs[mode] = (p0, ops, lys)
                geo = info
            if args.check:
                if name not in ('antonym', 'present-past+capitalize'):
                    continue
                for m in ['zonly', 'full']:
                    preds = generate(hlm, p0, runs[m][1], runs[m][2], 'prefill')
                    print(name, m, round(accuracy(preds, [y for _, y in queries], case_sensitive='+' in name), 4),
                          flush=True)
                continue
            states, pres = {}, {}
            for m, (p, o, l) in runs.items():
                states[m], pres[m] = capture(hlm, p, o, l)
            code = S.solve(zl)
            w = np.array([np.linalg.norm(code.coeffs[n]) for n in code.support])
            w = w / w.sum() if len(w) else w
            fac_geo = {}
            from v2lib import GateFactory
            fac = GateFactory(D, code, zl, clean)
            for l, (Q, d, mu) in zip(D.layers, fac.geometry('context_residual')):
                fac_geo[l] = dict(Q=Q.cpu().half(), d=d.cpu(), mu=mu.cpu())
            torch.save(dict(suite=suite, states=states, pre=pres, geometry=fac_geo, gate=float(fac.gate),
                            gamma=GAMMA, support=list(code.support), weights=w.tolist(),
                            residual=float(code.residual), info={k: v for k, v in geo.items() if k != 'support'},
                            queries=queries, demos=ex), path)
            print(suite, name, code.support, round(fac.gate, 3), flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
