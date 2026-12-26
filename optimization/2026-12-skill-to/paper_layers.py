"""Compare layer indices and nested dictionaries, holding all constituents available."""

import numpy as np
import json
import torch
from bank import ALL_TASKS, HERE, HookedLM
from cache import LAYERS, load_null, GramSolver, library_weights, samples
from clean_bank import CLEAN
from v2lib import make_dict_variant, extract_k
from replay import MODEL
from cass.dictionary import subcoherence_matrix


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    rows = []
    lm = HookedLM(MODEL)
    for split in ("test", "fresh"):
        for n, s, suite, ex, _ in samples(split):
            if suite == "compound":
                rows.append((n, s, extract_k(lm, ex, LAYERS, s)))
    del lm
    torch.cuda.empty_cache()
    core = set(k for n, _, _ in rows for k in n.split("+"))
    pool = [n for n in ALL_TASKS if n not in core]
    result = []
    for N in [32, len(core), 16, 24]:
        for seed in range(1 if N in [32, len(core)] else 3):
            subset = core | set(
                np.random.default_rng(924 + seed).permutation(pool)[: N - len(core)]
            )
            names = [n for n in ALL_TASKS if n in subset]
            for layers in [[12], [16], LAYERS] if N == 32 else [LAYERS]:
                G, _ = load_null(CLEAN, names, layers)
                D = make_dict_variant(G, layers)
                solver = GramSolver(D)
                records = []
                for n, s, sig in rows:
                    weights = library_weights(D, solver, sig)["weights"]
                    a, b = n.split("+")
                    records.append(
                        [n, s, len(weights), int(a in weights and b in weights), int(b in weights)]
                    )
                a = np.asarray([r[2:] for r in records])
                print(N, seed, layers, a.mean(0), a.sum(0))
                result.append(
                    dict(names=names, layers=list(layers), N=N, seed=seed, records=records)
                )
    coh = {}
    for folder in [CLEAN, HERE / "bank_llama32-3b-it", HERE / "bank_qwen3-4b"]:
        if folder.exists():
            G, _ = load_null(folder, ALL_TASKS, LAYERS)
            D = make_dict_variant(G, LAYERS)
            v = subcoherence_matrix(D)
            if isinstance(v, tuple):
                v = v[0] if np.ndim(v[0]) == 2 else v[1]
            v = np.asarray(v)
            vals = v[np.triu_indices(32, 1)]
            coh[folder.name] = [float(vals.max()), float(np.median(vals))]
    (HERE / "paper_layers.json").write_text(json.dumps(dict(results=result, coherence=coh)))
    print("DONE")


if __name__ == "__main__":
    main()
