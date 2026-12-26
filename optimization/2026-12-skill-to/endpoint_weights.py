"""Distribution of the winning path for a uniformly drawn endpoint set."""

from math import comb
from collections import defaultdict


def uniform_weights(scores, names, m, limit):
    """Use endpoint order, then path order, for loss ties as in chain.choose.

    Among all subsets of m endpoints, the best path ending at the endpoint
    ranked j (starting at 1) wins iff the other m-1 endpoints all rank below j.
    """
    if not scores:
        assert m == 0
        return {"adaptive": 1.0}
    assert 1 <= m <= len(names)
    best = {}
    for path, (loss, hits) in scores.items():
        end = path.split("|")[-1]
        if hits >= 3 and loss < limit and (end not in best or loss < best[end][0]):
            best[end] = (loss, path)
    paths = [best.get(n, (float("inf"), "adaptive")) for n in names]
    weights = defaultdict(int)
    for rank, (_, path) in enumerate(sorted(paths, key=lambda x: x[0]), start=1):
        count = comb(len(names) - rank, m - 1)
        if count:
            weights[path] += count
    total = comb(len(names), m)
    assert sum(weights.values()) == total
    return {key: count / total for key, count in weights.items()}
