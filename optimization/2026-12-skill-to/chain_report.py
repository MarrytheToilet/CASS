"""Audit per-query ledgers, or read only the published score tables."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
from confidence import needs_search, guarded_path

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


PLAN = json.loads((HERE / "chain_plan.json").read_text())
PRIMARY = PLAN["primary"]
SOURCES = ("skill", "cosine", "wrong")
SIZES = {"dev": 24, "test": 135, "fresh": 135, "extra": 36}


def normalize(x, sensitive):
    line = " ".join(x.strip().split("\n")[0].split())
    return line if sensitive else line.lower()


def check_pools(root):
    from clean_bank import excluded, contexts, pool_for, ALL_TASKS, get_task

    banned = excluded()
    expected = json.loads((root / "clean_counts.json").read_text())
    counts = {}
    for name in ALL_TASKS:
        pool = pool_for(name, banned)
        counts[name] = [len(get_task(name).dict_pool), len(pool)]
        for ctx, (x, _) in contexts(name, pool):
            assert not {s.casefold() for s, y in ctx + [(x, "")]} & banned
            assert x not in {s for s, _ in ctx}
    assert expected == counts
    print("Validated source pools", sum(i - j for i, j in counts.values()), "removed rows")


def verify(root, split):
    from bank import ALL_TASKS
    from chain_extra import pairs
    from cache import samples
    from chain import routes, first
    from adaptive import choose
    from cass.evaluate import accuracy

    extra = split == "extra"
    if extra:
        data = {(n, s): ("extra", ex, qs) for n, s, ex, qs in pairs()}
    else:
        data = {(n, s): (suite, ex, qs) for n, s, suite, ex, qs in samples(split)}
        codes = {(r["task"], r["seed"]): r for r in read(root / f"clean_codes_{split}.jsonl")}
        assert codes.keys() == data.keys()
    archive = HERE.parent / "2026-09-27-night" / "extension_confirm.jsonl"
    if split == "test" and archive.is_file():
        icl = {
            (r["task"], r["seed"]): r
            for r in read(archive)
            if r["config"] == "icl4"
        }
    else:
        icl = {}
    assert len(data) == SIZES[split]
    rows = []
    for r in read(root / f"chain_{split}.jsonl"):
        n, s = r["task"], r["seed"]
        suite, ex, qs = data.pop((n, s))
        assert r["examples"] == [list(p) for p in ex] and r["queries"] == [list(p) for p in qs]
        assert suite == r["suite"] and not {x for x, y in qs} & {x for x, y in ex}
        if extra:
            assert r["plan"] == digest(HERE / "chain_plan.json")
            info = r["info"]
        else:
            info = codes[n, s]
            assert info["examples"] == r["examples"] and info["suite"] == suite
        for field, method in [("mode", "mean"), ("basic", "simple")]:
            assert choose(info["loss"], method, "all") == info[field]
        sources = set(ALL_TASKS) - {n}
        assert set(info["skill"]) == set(info["weights"])
        assert not set(info["skill"]) & set(info["wrong"])
        assert not info["skill"] or abs(sum(info["weights"].values()) - 1) < 1e-5
        for k in SOURCES:
            assert (
                len(set(info[k])) == len(info[k]) == len(info["skill"]) and set(info[k]) <= sources
            )
        ends = set().union(*(info[k] for k in SOURCES))
        mid = r["intermediates"]
        assert set(mid) == (sources if ends else set())
        assert all(len(p) == 4 for p in mid.values())
        valid = {k for k, ps in mid.items() if all(first(p) for p in ps)}
        assert set(r["scores"]) == ends | {a + "|" + b for a in valid for b in ends if a != b}
        assert all(0 <= h <= 4 and np.isfinite(v) and v >= 0 for v, h in r["scores"].values())
        assert routes(r["scores"], info) == r["choices"]
        entry = dict(
            task=n,
            suite=suite,
            seed=s,
            n=len(qs),
            size=len(info["skill"]),
            eligible=len(sources),
            mode=info["mode"],
        )
        controls = ["adaptive", "nodict", "to"] + (["icl4"] if extra else [])
        methods = {**{k: k for k in controls}, **r["choices"]}
        assert list(methods) == list(r["acc"])
        sensitive = suite in ("compound", "extra")
        for k, p in methods.items():
            ps = r["predictions"][p]
            assert len(ps) == len(qs)
            acc = accuracy(ps, [y for x, y in qs], case_sensitive=sensitive)
            assert acc == r["acc"][k]
            entry[k] = acc
            entry["line_" + k] = sum(
                normalize(v, sensitive) == normalize(y, sensitive)
                for v, (_, y) in zip(ps, qs, strict=True)
            ) / len(qs)
        for source in SOURCES:
            key = source + "/wide"
            p = r["choices"][key]
            entry["path_" + source] = p
            entry["endpoints_" + source] = "|".join(info[source])
            entry["search_" + source] = sum(k.split("|")[-1] in info[source] for k in r["scores"])
            entry["restricted_" + source] = sum(
                all(n in info[source] for n in path.split("|")) for path in r["scores"]
            )
            if p != "adaptive":
                assert p.split("|")[-1] in info[source]
                assert r["scores"][p][1] >= PLAN["threshold"]
            if sensitive:
                a, b = n.split("+")
                entry["last_" + source] = int(b in info[source])
                entry["both_" + source] = int({a, b} <= set(info[source]))
                entry["exact_" + source] = int(p == a + "|" + b)
        if split == "test":
            if "icl4_predictions" in r:
                predictions = r["icl4_predictions"]
            else:
                # Older runs kept this independent control in a separate archive.
                if (n, s) not in icl:
                    raise ValueError(f"Missing ICL-4 predictions for {n}, seed {s}")
                control = icl[n, s]
                assert control["demos"] == r["examples"] and control["queries"] == r["queries"]
                predictions = control["predictions"]
            assert len(predictions) == len(qs)
            entry["icl4"] = accuracy(predictions, [y for _, y in qs], case_sensitive=sensitive)
            if "icl4_predictions" not in r:
                assert entry["icl4"] == control["acc"]
        entry["search"] = int(needs_search(info))
        for source in SOURCES:
            col = source + "/wide"
            chosen = guarded_path(info, r["choices"][col])
            use = col if entry["search"] else "adaptive"
            for prefix in ("", "line_"):
                entry[prefix + "guard_" + source] = entry[prefix + use]
            entry["guard_path_" + source] = chosen
        rows.append(entry)
    assert not data
    frame = pd.DataFrame(rows).sort_values(["task", "seed"])
    print("Verified", split, len(frame), frame.n.sum())
    return frame


def interval(df, a, b):
    paired = (df[a] - df[b]).groupby(df.task).mean().to_numpy() * 100
    draws = np.random.default_rng(124).choice(paired, (50000, len(paired))).mean(1)
    ci = np.percentile(draws, [2.5, 97.5])
    tol = 1e-8
    return [round(v, 5) for v in (paired.mean(), *ci)] + [
        int((paired > tol).sum()),
        int((abs(paired) <= tol).sum()),
        int((paired < -tol).sum()),
    ]


def describe(df, keys):
    assert not df.duplicated(["task", "seed"]).any()
    assert df.groupby("task").size().nunique() == 1
    routes = df.path_skill
    return dict(
        tasks=int(df.task.nunique()),
        draws=len(df),
        queries=int(df.n.sum()),
        two=int(routes.str.contains("|", regex=False).sum()),
        one=int(((routes != "adaptive") & ~routes.str.contains("|", regex=False)).sum()),
        averages={k: round(v, 7) for k, v in df[keys].mean().items()},
        points={k: interval(df, PRIMARY, k) for k in keys if k != PRIMARY},
        strict={k: interval(df, "line_" + PRIMARY, "line_" + k) for k in ("to", "adaptive")},
        seed_means={int(s): round(v, 7) for s, v in df.groupby("seed")[PRIMARY].mean().items()},
        skill_search_mean=round(df.search_skill.mean(), 3),
        restricted=dict(
            means={k: round(df[k + "/narrow"].mean(), 7) for k in SOURCES},
            candidates={k: round(df["restricted_" + k].mean(), 3) for k in SOURCES},
            points={
                k: interval(df, "skill/narrow", k)
                for k in ("cosine/narrow", "wrong/narrow", "adaptive")
            },
        ),
        guard=dict(
            searches=int(df.search.sum()),
            two=int(df.guard_path_skill.str.contains("|", regex=False).sum()),
            mean={k: round(df["guard_" + k].mean(), 7) for k in SOURCES},
            points={
                k: interval(df, "guard_skill", k)
                for k in ["to", "adaptive", "nodict", PRIMARY, "guard_cosine", "guard_wrong"]
            },
            strict={k: interval(df, "line_guard_skill", "line_" + k) for k in ("to", "adaptive")},
        ),
        retrieval={
            k: round(v, 6)
            for k, v in df.filter(regex="^(last|both|exact)_").mean().dropna().items()
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", type=Path)
    ap.add_argument("splits", nargs="*")
    args = ap.parse_args()
    splits = args.splits or list(SIZES)
    if args.verify:
        check_pools(args.verify)
    tables = {}
    for split in splits:
        file = HERE / f"chain_{split}.csv"
        if args.verify:
            frame = verify(args.verify, split)
            frame.to_csv(file, index=False)
        tables[split] = pd.read_csv(file)
        assert len(tables[split]) == SIZES[split]
    if "test" in tables and "fresh" in tables:
        both = pd.concat([tables["test"], tables["fresh"]], ignore_index=True)
        tables["all"] = both
        tables.update({k: t for k, t in both.groupby("suite")})
    out = {}
    for label, t in tables.items():
        keys = (
            [PRIMARY]
            + PLAN["compare"]
            + [PLAN["sensitivity"]]
            + (["icl4"] if label in ("test", "extra") else [])
        )
        out[label] = describe(t, keys)
        print(
            label,
            " ".join(f"{k}={v:.4f}" for k, v in out[label]["averages"].items()),
            "two hops",
            out[label]["two"],
        )
        if label in ("all", "compound", "extra"):
            print("Difference in points, paired 95% CI and wins/ties/losses", out[label]["points"])
    if set(splits) == set(SIZES):
        (HERE / "chain_summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
