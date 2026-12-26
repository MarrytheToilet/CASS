"""Transfer a correction or a schedule preference from the source library."""

import random
from bank import ALL_TASKS
from adaptive import CONFIG, transform
from correction import clipped
from replay import identity

LEVELS = (0.1, 0.25, 0.5)
FAMILIES = ("direct", "aligned", "parallel", "heads", "growth")


def donors(row):
    names = [n for n in ALL_TASKS if n != row["task"]]
    support = row["weights"]
    assert set(support) <= set(names) and row["nearest"] in names
    uniform = {n: 1 / len(names) for n in names}
    # Keep the weight spectrum. Avoid selected sources where possible.
    rng = random.Random(f"{row['task']}:{row['seed']}:control")
    other = [n for n in names if n not in support]
    rng.shuffle(other)
    assert len(other) >= len(support)
    return {
        "skill": support or uniform,
        "mean": uniform,
        "nearest": {row["nearest"]: 1.0},
        "wrong": dict(zip(other, sorted(support.values(), reverse=True))) or uniform,
    }


def source(prior, name):
    if name in prior.base:
        return prior.base[name][:2]
    weights = donors(prior.row)[name]
    v = prior.bank.new_tensor([weights.get(n, 0) for n in ALL_TASKS])
    return (v @ prior.bank.flatten(1)).view(*prior.bank.shape[1:])


def components(t, mu, ref, growth, key):
    # Keep inactive roles at the identity for every method and control.
    g = CONFIG[key]
    mask = t.new_tensor([g[0]] * 5 + list(g[1:])).view(1, 7, 1, 1) != -1
    ray, d = ref - mu, t - mu
    dot = (ray * d).sum(-1, keepdim=True)
    ss = ray.square().sum(-1, keepdim=True)
    tt = d.square().sum(-1, keepdim=True)
    cosine = dot / (ss * tt).clamp_min(1e-18).sqrt()
    return {
        k: a * mask
        for k, a in {
            "direct": ray,
            "aligned": ray * cosine.relu(),
            "parallel": ray * (dot.relu() / ss.clamp_min(1e-10)),
            "heads": d * cosine.relu(),
            "growth": growth,
        }.items()
    }


def adjust(t, prior, key, kind="skill", grid=None):
    mu, mu10 = source(prior, "mean")
    ref, ref10 = source(prior, kind)
    delta = components(t, mu, ref, (ref10 - ref) - (mu10 - mu), key)
    original = transform(t, mu, key)
    if grid is None:
        grid = [(f, w) for f in FAMILIES for w in LEVELS]
    return {f"{kind}/{f}/{w}": clipped(original + w * delta[f]) for f, w in grid}


def schedule_ops(t, mu, key, free_key, op):
    return {
        "adaptive": transform(t, mu, key),
        "nodict": transform(t, identity(t), free_key),
        "to": op,
        **{k: transform(t, mu, k) for k in CONFIG},
    }
