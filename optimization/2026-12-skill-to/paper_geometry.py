"""Diagnostics on the same globally filtered source pools as ordered steering."""

import itertools
import json
import time
import numpy as np
import torch
from bank import ALL_TASKS, HERE, get_task, HookedLM
from cache import LAYERS, load_null, GramSolver, library_weights, samples
from clean_bank import CLEAN
from v2lib import make_dict_variant, extract_k
from replay import MODEL
from cass.dictionary import subcoherence_matrix


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    G, _ = load_null(CLEAN, ALL_TASKS, LAYERS)
    keys = ("r0", "rand1", "pc2", "r1", "r2", "r4")
    sims = {}
    start = time.monotonic()
    rows = []
    lm = HookedLM(MODEL)
    for split in ("test", "fresh"):
        for n, s, suite, ex, _ in samples(split):
            if suite == "compound":
                rows.append((n, s, extract_k(lm, ex, LAYERS, s)))
    del lm
    torch.cuda.empty_cache()
    meta = {}
    for kind in keys:
        D = make_dict_variant(G, LAYERS, variant=kind)
        solver = GramSolver(D)
        assert D.task_names == list(ALL_TASKS)
        vec = np.stack([D.anchors[n] for n in ALL_TASKS])
        v = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        sims[kind] = v @ v.T
        nns = (sims[kind] - 2 * np.eye(len(v))).argmax(1)
        names = list(ALL_TASKS)
        fam = [get_task(n).family for n in names]
        within = [
            sims[kind][i, j] for i, j in itertools.combinations(range(32), 2) if fam[i] == fam[j]
        ]
        across = [
            sims[kind][i, j] for i, j in itertools.combinations(range(32), 2) if fam[i] != fam[j]
        ]
        records = []
        for n, s, sig in rows:
            code = library_weights(D, solver, sig)
            a, b = n.split("+")
            w = code["weights"]
            records.append(
                [n, s, len(w), int(a in w and b in w), int(b in w), int(code["nearest"] in (a, b))]
            )
        data = dict(
            within=float(np.median(within)),
            across=float(np.median(across)),
            positive=int(sum(v > 0 for v in within + across)),
            family=sum(int(fam[i] == fam[j]) for i, j in enumerate(nns)),
            records=records,
        )
        if kind == "r1":
            ranks = [D.bases[t].shape[1] for t in names]
            mat = subcoherence_matrix(D)
            data.update(
                rank=ranks,
                coherence=float(mat.max()),
                median=float(np.median(mat[np.triu_indices(32, 1)])),
                ratio=float(np.sqrt(max(ranks) / min(ranks))),
            )
        meta[kind] = data
        print(
            kind,
            data["within"],
            data["across"],
            sum(r[3] for r in records),
            round(time.monotonic() - start, 2),
        )
    meta["pairs"] = [
        [
            i + 1,
            names[i],
            fam[i],
            j + 1,
            names[j],
            fam[j],
            float(sims["r0"][i, j]),
            float(sims["r1"][i, j]),
        ]
        for i, j in itertools.combinations(range(32), 2)
    ]
    (HERE / "paper_geometry.json").write_text(json.dumps(meta, allow_nan=False) + "\n")
    print("DONE")


if __name__ == "__main__":
    main()
