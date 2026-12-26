"""Task-level choice of multilayer interventions from four held-out answers."""

import argparse
import hashlib
import json
import statistics
import time
import torch
import torch.nn.functional as F
from bank import HERE, HookedLM
from cache import path, samples
from methods import Prior
from correction import clipped, contrast
from ordered import getpath
from replay import install, identity, predict, prompt_layout, MODEL, SLOTS, PAD
from transfer_to import accuracy, zs_prompt

# (gain on template, gain on content, gain on decoded tokens).
# A minus one means skip this role entirely, independent of the reference.
CONFIG = {
    "base": (0.0, 0.0, 0.0),
    "gentle": (0.2, 0.2, 0.2),
    "medium": (0.4, 0.4, 0.4),
    "high": (0.65, 0.65, 0.65),
    "low": (-0.2, -0.2, -0.2),
    "template": (0.3, -1.0, -1.0),
    "prefill": (0.3, 0.3, -1.0),
    "format": (0.35, -1.0, 0.35),
    "output": (0.2, 0.2, 0.7),
    "context": (0.5, 0.15, 0.0),
    "content": (0.1, 0.55, 0.1),
    "bare": (0.0, -1.0, -1.0),
}
PLAN = HERE / "adaptive_plan.json"


def transform(t, ref, key):
    vals = CONFIG[key]
    gains = torch.tensor([vals[0]] * 5 + list(vals[1:]), device=t.device).view(1, 7, 1, 1)
    out = clipped(t + gains * (t - ref))
    if -1.0 in vals:
        out = torch.where(gains == -1.0, identity(out), out)
    return out


def fold_scores(lm, folds, reference, examples):
    """Stack all four held-out examples, each with its own strictly reduced operator."""
    layouts = prompt_layout(lm, examples)
    seq = []
    for (x, y), layout in zip(examples, layouts):
        prompt = lm.tok.encode(zs_prompt(x))
        label = lm.tok.encode(" " + y, add_special_tokens=False)
        assert label and len(prompt) == len(layout)
        seq.append(
            (
                prompt + label[:-1],
                layout + [SLOTS - 1] * (len(label) - 1),
                [-100] * (len(prompt) - 1) + label,
            )
        )
    length = max(len(r[0]) for r in seq)

    def pad(idx, token):
        return torch.tensor(
            [r[idx] + [token] * (length - len(r[idx])) for r in seq], device=lm.device
        )

    inputs = pad(0, lm.tok.pad_token_id)
    roles = pad(1, PAD)
    labels = pad(2, -100)
    valid = torch.tensor(
        [[1] * len(r[0]) + [0] * (length - len(r[0])) for r in seq], device=lm.device
    )
    choices = {}
    for source, center in (("mean", reference), ("simple", identity(reference))):
        for key in CONFIG:
            choices[source + "/" + key] = transform(folds, center, key)
    reps = len(choices)
    factors = torch.cat(list(choices.values()), 0).transpose(0, 1)
    labels = labels.repeat(reps, 1)
    present = labels != -100
    with install(lm, factors, roles.repeat(reps, 1)[:, None, :]):
        h = lm.model.model(
            input_ids=inputs.repeat(reps, 1), attention_mask=valid.repeat(reps, 1), use_cache=False
        ).last_hidden_state
        loss = F.cross_entropy(
            lm.model.lm_head(h[present]).float(), labels[present], reduction="none"
        )
        result = torch.zeros_like(labels, dtype=torch.float32)
        result[present] = loss
        values = (result.sum(1) / present.sum(1)).view(reps, len(examples))
    return dict(zip(choices, values.tolist()))


def choose(scores, which, mode):
    ranked = {
        k.split("/")[1]: statistics.mean(v) for k, v in scores.items() if k.startswith(which + "/")
    }
    if mode == "gain":
        ranked = {
            k: v for k, v in ranked.items() if k in ("base", "gentle", "medium", "high", "low")
        }
    if mode == "conservative":
        # Require an improvement over the fixed gentle update on the four held-out answers.
        ranked["gentle"] -= 0.04
    return min(ranked, key=ranked.get)


def correction_variants(t, mu, skill, var):
    # Positive alignment of the target residual with deviations along the
    # retrieved reference, estimated separately per head and position.
    diff = t - mu
    direction = skill - mu
    proj = (diff * direction).sum(-1, keepdim=True) / direction.square().sum(
        -1, keepdim=True
    ).clamp_min(1e-10)
    parallel = proj * direction
    signal = diff.square().mean(-1)
    reliability = (signal / (signal + var + 1e-10)).unsqueeze(-1)
    first = t + 0.2 * diff
    return {
        "parallel": clipped(first + 0.3 * parallel),
        "parallel_only": clipped(t + 0.5 * parallel),
        "orthogonal": clipped(first - 0.3 * parallel),
        "reliable": clipped(t + 0.6 * reliability * diff),
        "shrink": clipped(t + (0.65 * reliability - 0.15) * diff),
        "value_only": torch.cat((t[..., :1], first[..., 1:]), -1),
    }


def select(rows):
    assert len(rows) == 24
    scores = {k: statistics.mean(r["acc"][k] for r in rows) for k in rows[0]["acc"]}

    def best(prefix):
        return max(
            [k for k in scores if k.startswith(prefix + "/")], key=lambda k: round(scores[k], 10)
        )

    return dict(fixed=best("fixed"), feature=best("feature"), adaptive=best("task"), scores=scores)


def make_arms(lm, prior, ordered, ex, plan):
    t = ordered["full"].to(lm.device)
    mu = prior.base["mean"][0]
    source = prior.base["skill"][0]
    dev = plan is None
    # No selected support enters the calibration folds.
    losses = fold_scores(lm, ordered["fold"].to(lm.device), mu, ex)
    decisions = {}
    out = {
        "to": prior.op,
        "previous": contrast(prior.op, mu),
        "gold": ordered["single"].to(lm.device),
        "ordered": t,
        "centered": contrast(t, mu),
        "simple": contrast(t, identity(t)),
    }
    for key in CONFIG:
        if dev or plan["fixed"] == "fixed/" + key:
            out["fixed/" + key] = transform(t, mu, key)
    for key, value in correction_variants(
        t, mu, source, ordered["dispersion"].to(lm.device)
    ).items():
        if dev or plan["feature"] == "feature/" + key:
            out["feature/" + key] = value
    for mode in ["all", "gain", "conservative"]:
        if dev or plan["adaptive"] == "task/" + mode:
            for tag, center in [("task", mu), ("nodict", identity(t))]:
                key = choose(losses, "mean" if tag == "task" else "simple", mode)
                decisions[tag + "/" + mode] = key
                out[tag + "/" + mode] = transform(t, center, key)
    return out, losses, decisions


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("splits", nargs="+", choices=["dev", "test", "fresh"])
    args = cli.parse_args()
    torch.set_num_threads(2)
    lm = HookedLM(MODEL)
    prior = Prior(lm.device)
    start = time.monotonic()
    for split in args.splits:
        dev = split == "dev"
        plan = None if dev else json.loads(PLAN.read_text())
        stamp = None if dev else hashlib.sha256(PLAN.read_bytes()).hexdigest()
        ledger = HERE / f"adaptive_{split}.jsonl"
        done = {}
        if ledger.exists():
            for row in map(json.loads, ledger.read_text().splitlines()):
                assert row["plan"] == stamp
                done[row["task"], row["seed"]] = row
        with ledger.open("a") as fp:
            for name, seed, suite, ex, qs in samples(split):
                if (name, seed) in done:
                    continue
                row = torch.load(path(MODEL, name, seed), weights_only=True)
                ordered = torch.load(getpath(name, seed), weights_only=True)
                for record in (row, ordered):
                    assert (
                        record["task"],
                        record["seed"],
                        record["split"],
                        record["examples"],
                    ) == (name, seed, split, ex)
                prior.prepare(row)
                ops, losses, decisions = make_arms(lm, prior, ordered, ex, plan)
                pred = predict(lm, ops, qs, batch=540)
                acc = {
                    k: accuracy(v, [y for x, y in qs], case_sensitive=suite == "compound")
                    for k, v in pred.items()
                }
                item = dict(
                    task=name,
                    seed=seed,
                    suite=suite,
                    plan=stamp,
                    support=row["weights"],
                    examples=ex,
                    queries=qs,
                    predictions=pred,
                    acc=acc,
                    loss=losses,
                    decisions=decisions,
                )
                fp.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                fp.flush()
                done[name, seed] = item
                print(split, len(done), name, seed, round(time.monotonic() - start, 1))
        if dev:
            choice = select(list(done.values()))
            if PLAN.exists():
                assert json.loads(PLAN.read_text()) == choice
            else:
                PLAN.write_text(json.dumps(choice, indent=2) + "\n")
            print(choice)
        else:
            assert len(done) == 135
    print("DONE")


if __name__ == "__main__":
    main()
