"""Precompute compact arrays for the v2 figures (run once, ~1 min).

Writes optimization/2026-11-v2/cache/fig_cache.npz with
  * L16 per-demo contrast vectors (subsampled) for known/novel/compound tasks,
  * per-layer task-separability margins for the 32 known tasks.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cass.tasks import TASK_REGISTRY  # noqa: E402
from cass.compound import COMPOUND_REGISTRY  # noqa: E402

ACT = ROOT / "results" / "llama31-8b" / "activations"
OUT = ROOT / "optimization" / "2026-11-v2" / "cache" / "fig_cache.npz"
META = json.load(open(ROOT / "data" / "synthetic" / "_meta.json"))
NOVEL = ["adjective-adverb", "adjective-comparative", "animal-baby",
         "capital-country", "country-continent", "element-symbol",
         "english-italian", "english-portuguese", "french-english",
         "fruit-color", "number-plus-one", "past-present",
         "profession-workplace", "verb-gerund", "word-last-letter"]
KNOWN = list(TASK_REGISTRY)
COMP = list(COMPOUND_REGISTRY)
PER_TASK = 40
LAYERS = list(range(1, 33))


def load(name):
    return torch.load(ACT / f"{name}.pt", map_location="cpu",
                      weights_only=False)["G"].float().numpy()


def main():
    rng = np.random.default_rng(0)
    vec, task, kind = [], [], []
    margins = {l: [] for l in LAYERS}
    known_full = {}
    for group, names in (("known", KNOWN), ("novel", NOVEL), ("compound", COMP)):
        for n in names:
            G = load(n)
            if group == "known":
                known_full[n] = G
            idx = rng.choice(len(G), PER_TASK, replace=False)
            vec.append(G[idx, 16].astype(np.float32))
            task += [n] * PER_TASK
            kind += [group] * PER_TASK
            print(group, n, flush=True)
    # Per-layer separability: cos to own centroid minus best other centroid,
    # with own centroid computed leave-one-out.
    names = KNOWN
    for l in LAYERS:
        X = {n: known_full[n][:, l] for n in names}
        X = {n: x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
             for n, x in X.items()}
        C = np.stack([X[n].mean(0) for n in names])
        for i, n in enumerate(names):
            x = X[n]
            m = len(x)
            own = (C[i] * m - x) / (m - 1)
            own /= np.linalg.norm(own, axis=1, keepdims=True)
            oth = np.delete(C, i, 0)
            oth = oth / np.linalg.norm(oth, axis=1, keepdims=True)
            margins[l].append(((x * own).sum(1) - (x @ oth.T).max(1))[::2])
    share = []
    for l in LAYERS:
        allv = np.concatenate([known_full[n][:, l] for n in names])
        mu = allv.mean(0)
        share.append(float(mu @ mu / (allv * allv).sum(1).mean()))
    np.savez_compressed(
        OUT, vec=np.concatenate(vec), task=np.array(task), kind=np.array(kind),
        margins=np.stack([np.concatenate(margins[l]) for l in LAYERS]),
        layers=np.array(LAYERS), share=np.array(share))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
