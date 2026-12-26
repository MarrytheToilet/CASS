"""Regenerate compact input arrays for the original CASS geometry and state panels."""

import argparse
import json
from contextlib import nullcontext
import numpy as np
import torch
from bank import HERE, ALL_TASKS, HookedLM, tensorize
from cache import LAYERS, load_null
from clean_bank import CLEAN
from clean_codes import load_bank, mean_operator
from v2lib import extract_k, selected_hiddens
from ordered import extract
from adaptive import transform
from replay import MODEL, PAD, install, prompt_layout, canonical, predict
from transfer_to import extract as extract_to, icl_prompt, zs_prompt
from chain import middle


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def principal(x, k):
    x = x - x.mean(0)
    u, _, _ = np.linalg.svd(x @ x.T, full_matrices=False)
    return unit(u[:, :k].T @ x)


def geometry(lm, records):
    G, _ = load_null(CLEAN, ALL_TASKS, LAYERS)
    axes = {
        layer: np.linalg.svd(
            np.stack([G[layer][t].mean(0) for t in ALL_TASKS]), full_matrices=False
        )[2][0]
        for layer in LAYERS
    }

    def remove(x, layer):
        return x - np.outer(x @ axes[layer], axes[layer])

    raw = np.stack(
        [np.concatenate([G[layer][n] for layer in LAYERS], 1) for n in ALL_TASKS]
    )
    clean = np.stack(
        [
            np.concatenate([remove(G[layer][n], layer) for layer in LAYERS], 1)
            for n in ALL_TASKS
        ]
    )
    arrays = {}
    for name, cloud in [("raw", raw), ("own", clean)]:
        anchors = cloud.mean(1)
        loo = (48 * anchors[:, None, :] - cloud) / 47
        arrays[name + "_self"] = (unit(cloud) * unit(loo)).sum(-1).ravel()
        sims = unit(cloud) @ unit(anchors).T
        sims[np.arange(32), :, np.arange(32)] = -2
        arrays[name + "_rival"] = sims.max(2).ravel()
        arrays[name + "_pairs"] = (unit(anchors) @ unit(anchors).T)[
            np.triu_indices(32, 1)
        ]
    sig = []
    for r in records:
        if r["suite"] == "loto":
            continue
        z = extract_k(lm, r["examples"], LAYERS, r["seed"])["null"]
        sig.append(
            np.concatenate(
                [
                    remove(
                        z[layer].float().cpu().numpy().mean(0, keepdims=True), layer
                    )[0]
                    for layer in LAYERS
                ]
            )
        )
    X = unit(np.vstack([clean.reshape(-1, clean.shape[-1]), sig])).astype(np.float64)
    assert len(X) == 1611
    arrays["components"] = ((X - X.mean(0)) @ principal(X, 50).T).astype(np.float32)
    arrays["library"] = np.array(ALL_TASKS)
    np.savez_compressed(HERE / "trace_map.npz", **arrays)
    print("map done", arrays["components"].shape)


def state(lm, qs, op=None, ex=None):
    if ex is None:
        prompts = [zs_prompt(x) for x, _ in qs]
    else:
        prompts = [icl_prompt(ex, x) for x, _ in qs]
    ctx = nullcontext()
    if op is not None:
        roles = prompt_layout(lm, qs)
        size = max(map(len, roles))
        slots = torch.tensor(
            [[PAD] * (size - len(a)) + a for a in roles], device=lm.device
        )
        ctx = install(lm, op[:, None], slots)
    with ctx:
        s = selected_hiddens(lm, prompts, [16, 24], batch_size=len(qs))
    return {layer: a.numpy() for layer, a in s.items()}


def span(out, features):
    task = "lowercase-first-letter"
    G, ref = load_null(CLEAN, ALL_TASKS, [16])
    axis = np.linalg.svd(
        np.stack([G[16][t].mean(0) for t in ALL_TASKS]), full_matrices=False
    )[2][0]
    data = G[16][task]
    data = data - np.outer(data @ axis, axis)
    _, s, v = np.linalg.svd(data, full_matrices=False)
    rank = min(16, int(np.searchsorted(np.cumsum(s**2), 0.9 * np.sum(s**2))) + 1)
    basis = v[:rank].T
    mu = np.asarray(ref[task][16]).ravel()
    points = np.stack([features[k][16] - mu for k in ("to", "full", "icl4")])
    a = points @ basis
    b = points - a @ basis.T
    for label, values in [("in", a), ("out", b)]:
        flat = values.reshape(-1, values.shape[-1])
        proj = principal(flat, 2)
        center = 0 if label == "in" else flat.mean(0)
        for n, x in zip(["before", "after", "icl"], values, strict=True):
            out[label + "_" + n] = ((x - center) @ proj.T).astype("f")
    out["rank"] = rank


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-map", action="store_true", help="Recompute the skill map from the current model.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    records = [
        json.loads(layer)
        for f in ("chain_confirm", "paper_82", "paper_83")
        for layer in (HERE / (f + ".jsonl")).read_text().splitlines()
    ]
    assert len(records) == 135
    if args.refresh_map or not (HERE / "trace_map.npz").exists():
        geometry(lm, records)
    bank = load_bank(lm.device)
    states = {k: [] for k in ("zero", "to", "full", "icl4")}
    out = {}
    tasks = []
    for r in records:
        if r["seed"] != 81:
            continue
        name = r["task"]
        ex = r["examples"]
        qs = [(x, "") for x, y in r["queries"]]
        selected = r["decision"]["selected"]
        lm.model.set_attn_implementation("eager")
        try:
            c, pseudo, count = extract_to(lm, ex)
            assert count == r["count"] and list(pseudo) == r["pseudo"]
            to = canonical(tensorize(c)).to(lm.device)
            if selected == "adaptive":
                op = transform(
                    extract(lm, ex)["full"],
                    mean_operator(bank, [t for t in ALL_TASKS if t != name]),
                    r["decision"]["mode"],
                )
        finally:
            lm.model.set_attn_implementation("sdpa")
        last = qs
        if selected != "adaptive":
            path = selected.split("|")
            op = bank[10][path[-1]]
            if len(path) == 2:
                last = middle(predict(lm, {"m": bank[10][path[0]]}, qs)["m"], qs)
        f = {
            "zero": state(lm, qs),
            "icl4": state(lm, qs, ex=ex),
            "to": state(lm, qs, to),
            "full": state(lm, last, op),
        }
        if name == "country-capital+lowercase-first-letter":
            assert selected == name.replace("+", "|")
            span(out, f)
        for k in states:
            states[k].append(f[k][24])
        tasks.extend([name] * len(qs))
        print(name, len(tasks))
    values = {k: np.concatenate(a).astype(np.float64) for k, a in states.items()}
    d = values["icl4"] - values["zero"]
    x = unit(d.mean(0))
    rest = values["icl4"] - np.outer(values["icl4"] @ x, x)
    y = principal(rest, 1)[0]
    for k, a in values.items():
        out["state_" + k] = ((a - values["zero"].mean(0)) @ np.c_[x, y]).astype("f")
    for k in ("to", "full"):
        s = values[k] - values["zero"]
        norm = (d * d).sum(1)
        p = (s * d).sum(1) / norm
        q = np.sqrt(np.maximum(0, (s * s).sum(1) / norm - p * p))
        out["plane_" + k] = np.c_[p, q].astype("f")
    out["tasks"] = np.array(tasks)
    assert len(tasks) == 2216
    np.savez_compressed(HERE / "trace_states.npz", **out)
    print("DONE")


if __name__ == "__main__":
    main()
