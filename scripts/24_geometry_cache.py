"""Cache for the skill-geometry (discovery) figure.

    python scripts/24_geometry_cache.py

Writes optimization/2026-11-v2/cache/geometry_cache.json with, for the Llama-3.1-8B
dictionary at layers 12/16: pairwise anchor cosines (r0=0 and r0=1), pairwise block
coherence (r0=1), and per-target support statistics from the confirmation runs.
"""
import ast
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "optimization" / "2026-11-v2"
sys.path.insert(0, str(V2))
sys.path.insert(0, str(ROOT / "src"))
from v2lib import load_null, make_dict_variant, NIGHT, ALL_TASKS  # noqa: E402
from cass.tasks import TASK_REGISTRY  # noqa: E402

L = [12, 16]
G, _ = load_null(NIGHT / "llama_null_activations", ALL_TASKS, L)
fam = {n: TASK_REGISTRY[n][1] for n in ALL_TASKS}
out = {"tasks": list(ALL_TASKS), "family": fam, "pairs": []}

dicts = {r0: make_dict_variant(G, L, variant=f"r{r0}") for r0 in (0, 1)}
out["energy"] = {}
for layer in L:
    spectra = dicts[1].per_layer[layer].spectra.values()
    curves = [np.cumsum(s ** 2) / np.sum(s ** 2) for s in spectra]
    out["energy"][layer] = {
        "median_fraction_in_top16": float(np.median([c[15] for c in curves])),
        "median_uncapped_rank90": float(np.median([np.searchsorted(c, 0.90) + 1 for c in curves])),
    }
for a, b in itertools.combinations(ALL_TASKS, 2):
    rec = {"a": a, "b": b, "same": fam[a] == fam[b]}
    for r0, D in dicts.items():
        cos, coh = [], []
        for l in L:
            x, y = D.per_layer[l].anchors[a], D.per_layer[l].anchors[b]
            cos.append(float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)))
            Ua, Ub = D.per_layer[l].bases[a], D.per_layer[l].bases[b]
            coh.append(float(np.linalg.svd(Ua.T @ Ub, compute_uv=False)[0]))
        rec[f"cos{r0}"] = float(np.mean(cos))
        rec[f"coh{r0}"] = float(np.mean(coh))
    out["pairs"].append(rec)

rows = [json.loads(l) for l in open(V2 / "llama_e1.jsonl")]
sup = defaultdict(list)
res = defaultdict(list)
acc = defaultdict(list)
suite = {}
for r in rows:
    if r["config"] not in ("v2", "zonly", "oracle"):
        continue
    key = (r["task"], r["config"])
    acc[key].append(r["acc"])
    suite[r["task"]] = r["suite"]
    if r["config"] == "v2":
        s = r["support"]
        sup[r["task"]].append(ast.literal_eval(s) if isinstance(s, str) else s)
        res[r["task"]].append(r["residual"])

per = {}
for t, supports in sup.items():
    tf = fam.get(t)
    same = [sum(fam[s] == tf for s in S) / max(len(S), 1) for S in supports] if tf else None
    if tf:
        n_same = sum(fam[n] == tf for n in ALL_TASKS if n != t)
        chance = n_same / (len(ALL_TASKS) - 1)
    else:
        chance = None
    per[t] = {"suite": suite[t], "family": tf, "size": float(np.mean([len(S) for S in supports])),
              "same_share": float(np.mean(same)) if same else None, "chance": chance,
              "residual": float(np.mean(res[t])),
              "acc_v2": float(np.mean(acc[(t, "v2")])), "acc_zonly": float(np.mean(acc[(t, "zonly")])),
              "acc_oracle": float(np.mean(acc[(t, "oracle")])),
              "supports": supports}
out["per_task"] = per
path = V2 / "cache" / "geometry_cache.json"
json.dump(out, open(path, "w"))
print("wrote", path, len(out["pairs"]), "pairs", len(per), "targets")
