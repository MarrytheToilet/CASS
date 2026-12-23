"""Condense trace/, the mined contrasts and the score ledgers into fig_data.npz / fig_data.json.

    OPENBLAS_NUM_THREADS=8 python optimization/2026-12-figs/build_cache.py

CPU only. Needs trace/ (trace_states.py), 2026-11-v2/{llama_null3,sig} and
2026-11-round4/llama_confirm.jsonl. The plotting script reads only the two outputs.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(HERE.parent / '2026-11-v2')]
from v2lib import NEW, ALL_TASKS, SUITES, GramSolver, load_null, make_dict, selected_zlist  # noqa: E402
from cass.compound import COMPOUND_REGISTRY  # noqa: E402
from cass.evaluate import exact_match  # noqa: E402

LAYERS, STATE_LAYER, SEEDS = [12, 16], 24, (20, 21, 22)
CONFIG = {'zonly': 'zonly_L12-16_g1.5', 'full': 'full_L12-16_g1.5'}
EXAMPLE = 'present-past+capitalize'
A, J = {}, {}


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def pca(x, k=2):
    x = x - x.mean(0)
    return np.linalg.svd(x, full_matrices=False)[2][:k]


def mined(G, D):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    names = list(D.task_names)
    raw = {n: np.concatenate([G[l][n] for l in LAYERS], 1) for n in names}
    axes = {}
    for l in LAYERS:
        means = np.stack([G[l][n].mean(0) for n in names])
        axes[l] = np.linalg.svd(means, full_matrices=False)[2][0]
    clean = {n: np.concatenate([G[l][n] - np.outer(G[l][n] @ axes[l], axes[l]) for l in LAYERS], 1)
             for n in names}
    for tag, X in (('raw', raw), ('own', clean)):
        centroids = np.stack([X[n].mean(0) for n in names])
        own, rival = [], []
        for i, n in enumerate(names):
            x, m = X[n], len(X[n])
            loo = (centroids[i] * m - x) / (m - 1)
            own.append((unit(x) * unit(loo)).sum(1))
            rival.append((unit(x) @ unit(np.delete(centroids, i, 0)).T).max(1))
        A[f'{tag}_self'], A[f'{tag}_rival'] = np.concatenate(own), np.concatenate(rival)
        cos = unit(centroids) @ unit(centroids).T
        A[f'{tag}_pairs'] = cos[np.triu_indices(len(names), 1)]
    vec = np.concatenate([clean[n] for n in names])
    sig, sig_task = [], []
    for suite, tasks in SUITES:
        for t in tasks if suite != 'loto' else []:
            for s in SEEDS:
                z = torch.load(NEW / 'sig' / f'k4_{t}_{s}.pt', weights_only=True)['null']
                z = {l: z[l].float().numpy().reshape(-1, 4096).mean(0) for l in LAYERS}
                sig.append(np.concatenate([z[l] - (z[l] @ axes[l]) * axes[l] for l in LAYERS]))
                sig_task.append(t)
    joint = unit(np.concatenate([vec, np.stack(sig)]))
    joint = PCA(50, random_state=0).fit_transform(joint)
    Y = TSNE(perplexity=80, early_exaggeration=6, init='pca', random_state=4).fit_transform(joint)
    A['map'], A['map_sig'] = Y[:len(vec)], Y[len(vec):]
    J['map_task'] = [n for n in names for _ in range(len(raw[n]))]
    J['sig_task'], J['library'] = sig_task, names


def states(ledger):
    rows, S, task = [], {m: [] for m in ('zero', 'zonly', 'full', 'icl4')}, []
    J['suite'] = {}
    for suite, tasks in SUITES:
        for t in tasks:
            b = torch.load(HERE / 'trace' / f'{t}.pt', weights_only=False)
            J['suite'][t] = suite
            h = {m: b['states'][m][STATE_LAYER].float().numpy() for m in S}
            for m in S:
                S[m].append(h[m])
            task += [t] * len(h['zero'])
            delta = h['icl4'] - h['zero']
            n2 = (delta ** 2).sum(1)
            for m, config in CONFIG.items():
                s = h[m] - h['zero']
                p = (s * delta).sum(1) / n2
                q = np.sqrt(np.maximum((s ** 2).sum(1) / n2 - p ** 2, 0))
                r = ledger[t, 20, config]
                ok = [exact_match(a, y, '+' in t) for a, (_, y) in zip(r['predictions'], r['queries'])]
                assert abs(np.mean(ok) - r['acc']) < 1e-6 and len(ok) == len(p)
                rows.append(np.c_[p, q, ok])
    A['plane_zonly'], A['plane_full'] = np.concatenate(rows[::2]), np.concatenate(rows[1::2])
    J['state_task'] = task
    S = {m: np.concatenate(v) for m, v in S.items()}
    x = (S['icl4'] - S['zero']).mean(0)
    x /= np.linalg.norm(x)
    rest = S['icl4'] - np.outer(S['icl4'] @ x, x)
    y = pca(rest, 1)[0]
    for m in S:
        A[f'state_{m}'] = np.c_[S[m] @ x, S[m] @ y] - S['zero'].mean(0) @ np.c_[x, y]


def span():
    b = torch.load(HERE / 'trace' / f'{EXAMPLE}.pt', weights_only=False)
    g = b['geometry'][16]
    Q = np.linalg.qr(g['Q'].float().numpy())[0]
    mu, d = (g[k].float().numpy().ravel() for k in ('mu', 'd'))
    before = b['pre']['full'][16].float().numpy() + b['gamma'] * d
    after, icl = (b['states'][m][16].float().numpy() for m in ('full', 'icl4'))
    inside = {k: (v - mu) @ Q for k, v in (('before', before), ('after', after), ('icl', icl))}
    ax = pca(np.concatenate([inside['before'], np.zeros((50, Q.shape[1]))]))
    outside = {k: (v - mu) - ((v - mu) @ Q) @ Q.T
               for k, v in (('before', before), ('after', after), ('icl', icl))}
    ay = pca(outside['before'])
    centre = outside['before'].mean(0)
    for k in inside:
        A[f'in_{k}'] = inside[k] @ ax.T
        A[f'out_{k}'] = (outside[k] - centre) @ ay.T
    J['example'] = dict(
        task=EXAMPLE, rank=int(Q.shape[1]), gate=b['gate'],
        inside={k: float(np.linalg.norm(v, axis=1).mean()) for k, v in inside.items()},
        outside_change=float(np.linalg.norm(outside['after'] - outside['before'], axis=1).mean()))


def recipes(D, ledger):
    solver, out = GramSolver(D), []
    for t in dict(SUITES)['compound']:
        base, modifier = COMPOUND_REGISTRY[t]
        for s in SEEDS:
            sig = torch.load(NEW / 'sig' / f'k4_{t}_{s}.pt', weights_only=True)['null']
            code = solver.solve(selected_zlist(D, {l: sig[l] for l in LAYERS}))
            r = ledger[t, s, CONFIG['full']]
            assert set(code.support) == set(r['support'])
            w = {n: float(np.linalg.norm(code.coeffs[n])) for n in code.support}
            total = sum(w.values())
            a, b = w.get(base, 0) / total, w.get(modifier, 0) / total
            out.append(dict(task=t, seed=s, acc=r['acc'], base=a, modifier=b, other=1 - a - b))
    J['recipes'] = out


def scale():
    with open(HERE.parent / '2026-09-27-night' / 'scale_context.jsonl') as fh:
        rows = [r for r in map(json.loads, fh) if r['config'].endswith('_full')]
    assert len(rows) == 300
    J['scale'] = [{k: r[k] for k in ('suite', 'task', 'seed', 'size', 'acc', 'support')} for r in rows]


def main():
    with open(HERE.parent / '2026-11-round4' / 'llama_confirm.jsonl') as fh:
        ledger = {(r['task'], r['seed'], r['config']): r for r in map(json.loads, fh)}
    G, _ = load_null(NEW / 'llama_null3', ALL_TASKS, LAYERS)
    D = make_dict(G, LAYERS)
    mined(G, D)
    states(ledger)
    span()
    recipes(D, ledger)
    scale()
    np.savez_compressed(HERE / 'fig_data.npz', **{k: v.astype(np.float32) for k, v in A.items()})
    (HERE / 'fig_data.json').write_text(json.dumps(J))
    print({k: v.shape for k, v in A.items()}, J['example'])


if __name__ == '__main__':
    main()
