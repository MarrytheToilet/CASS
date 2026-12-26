"""Verify the locked draws and produce all manuscript tables on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from chain_report import interval, normalize
from confidence import needs_search

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
MODELS = {"llama": "Llama-3.1-8B", "small": "Llama-3.2-3B", "qwen": "Qwen3-4B"}
FILES = {
    "llama": ["chain_confirm", "paper_82", "paper_83"],
    "small": ["paper_llama32-3b-it"],
    "qwen": ["paper_qwen3-4b"],
    "apps": ["paper_apps"],
}
ARMS = ["to", "adaptive", "chain", "icl4"]
SUITES = ["loto", "novel", "compound"]


def read_raw(files):
    for file in files:
        with (HOME / (file + ".jsonl")).open() as f:
            yield from map(json.loads, f)


def verify(key):
    from bank import ALL_TASKS
    from transfer_to import demos, SUITES as suites, DEV_TASKS, get_task, accuracy

    if key == "apps":
        from application_check import tasks, metric

        expected = {(n, s): (g, ex, qs) for n, g, s, ex, qs in tasks()}
    else:
        expected = {}
        for g, names in suites:
            for n in names:
                if n in DEV_TASKS:
                    continue
                task = get_task(n)
                for s in (81, 82, 83):
                    expected[n, s] = (g, demos(task, s, 4), task.eval_queries)
    rows = []
    for r in read_raw(FILES[key]):
        n, s = r["task"], r["seed"]
        g, ex, qs = expected.pop((n, s))
        assert (
            g == r["suite"]
            and r["queries"] == list(map(list, qs))
            and r["examples"] == list(map(list, ex))
        )
        assert len(ex) == 4 and not {x for x, y in ex} & {x for x, y in qs}
        d = r["decision"]
        p = d["selected"]
        support = d["endpoint_candidates"]
        search = needs_search({"loss": {"mean/a": d["loss"]}, "mode": "a"})
        assert len(support) <= 5 and set(support) <= set(ALL_TASKS) - {n}
        if not search:
            assert not support and d["candidates"] == 0
        if p == "adaptive":
            assert r["predictions"]["adaptive"] == r["predictions"]["chain"]
        else:
            assert p.split("|")[-1] in support and set(p.split("|")) <= set(
                ALL_TASKS
            ) - {n}
        row = dict(
            model=key,
            task=n,
            suite=g,
            seed=s,
            n=len(qs),
            mode=d["mode"],
            search=int(search),
            path=p,
            two=int("|" in p),
            candidates=d["candidates"],
            endpoints="|".join(support),
        )
        if key != "apps":
            row["loo"] = r["count"]
            assert 1 <= r["count"] <= 4
        for k in ARMS:
            ps = r["predictions"][k]
            assert len(ps) == len(qs)
            if key == "apps":
                v = metric(n, g, ps, qs)
            else:
                v = accuracy(ps, [y for _, y in qs], case_sensitive=g == "compound")
                row["line_" + k] = sum(
                    normalize(a, g == "compound") == normalize(y, g == "compound")
                    for a, (_, y) in zip(ps, qs, strict=True)
                ) / len(qs)
            assert abs(v - r["acc"][k]) < 1e-9
            row[k] = v
        rows.append(row)
    assert not expected
    df = pd.DataFrame(rows)
    assert len(df) == (36 if key == "apps" else 135)
    df.to_csv(HOME / f"paper_scores_{key}.csv", index=False)
    print("verified", key, len(df), df.n.sum())


def stats(d):
    assert (
        not d.duplicated(["task", "seed"]).any()
        and d.groupby("task").size().nunique() == 1
    )
    cols = [c for c in d.columns if c in ARMS or c.startswith("line_")]
    out = dict(
        rows=len(d),
        tasks=int(d.task.nunique()),
        queries=int(d.n.sum()),
        search=int(d.search.sum()),
        two=int(d.two.sum()),
        reused=int((d.path != "adaptive").sum()),
        scores={c: round(100 * d[c].mean(), 7) for c in cols},
        delta={k: interval(d, "chain", k) for k in ARMS if k != "chain"},
    )
    if "line_to" in d:
        out["strict"] = interval(d, "line_chain", "line_to")
    return out


def prior():
    z = pd.read_csv(HOME.parent / "2026-12-baselines" / "scores.csv")
    d = pd.read_csv(HOME / "chain_test.csv")
    a = d.merge(z, on=["task", "seed", "suite", "n"], validate="one_to_one")
    assert len(a) == 135
    return a


def verify_gold():
    from transfer_to import accuracy

    base = {(r["task"], r["seed"]): r for r in read_raw(FILES["llama"])}
    rows = []
    for r in read_raw(["paper_direct"]):
        t = base.pop((r["task"], r["seed"]))
        assert all(r[k] == t[k] for k in ("queries", "examples", "suite"))
        y = [z for _, z in t["queries"]]
        a = {k: r[k] for k in ("task", "seed", "suite", "mode")}
        a["n"] = len(y)
        assert set(r["predictions"]) == {"single", "gold", "identity"}
        for k, preds in r["predictions"].items():
            assert len(preds) == len(y)
            a[k] = accuracy(preds, y, case_sensitive=t["suite"] == "compound")
            case = t["suite"] == "compound"
            a["line_" + k] = sum(
                normalize(p, case) == normalize(gold, case)
                for p, gold in zip(preds, y, strict=True)
            ) / len(y)
        rows.append(a)
    assert len(rows) == 135 and not base
    pd.DataFrame(rows).to_csv(HOME / "paper_scores_direct.csv", index=False)
    print("verified direct", len(rows), sum(x["n"] for x in rows))


MATCHED = {
    "restrict": ("cosine_single", "cosine_narrow"),
    "paths": ("single_skill", "narrow", "cosine", "wrong"),
    "vectors": (
        "zero",
        "icl1",
        "tv",
        "fv",
        "conceptor",
        "icv_all",
        "z_only",
        "two_layer",
    ),
}


def verify_matched(key):
    """Re-score every answer and check each matched control against the primary ledger."""
    from bank import ALL_TASKS
    from transfer_to import accuracy

    ref = {(r["task"], r["seed"]): r for r in read_raw(FILES["llama"])}
    assert len(ref) == 135
    if key == "restrict":
        from chain import choose

        wide_ref = {(r["task"], r["seed"]): r for r in read_raw(["paper_paths"])}
        assert set(wide_ref) == set(ref)
    rows = []
    for r in read_raw(["paper_" + key]):
        base = ref.pop((r["task"], r["seed"]))
        assert all(r[f] == base[f] for f in ("examples", "queries", "suite"))
        y = [a for _, a in r["queries"]]
        row = {k: r[k] for k in ("task", "suite", "seed")}
        row["n"] = len(y)
        assert set(r["predictions"]) == set(MATCHED[key])
        if key == "paths":
            decision = base["decision"]
            sparse = decision["endpoint_candidates"]
            pools = r["support"]
            if pools:
                assert pools["skill"] == sparse
                assert all(
                    len(set(group)) == len(group) == len(sparse)
                    and set(group) <= set(ALL_TASKS) - {r["task"]}
                    for group in pools.values()
                )
                assert not set(pools["wrong"]) & set(sparse)
                assert r["candidates"]["skill"] == decision["candidates"]
                for strategy in ("skill", "cosine", "wrong"):
                    row["size_" + strategy] = len(pools[strategy])
                    row["count_" + strategy] = r["candidates"][strategy]
                    row["end_" + strategy] = "|".join(pools[strategy])
            else:
                assert not decision["candidates"] and not sparse
                for strategy in ("skill", "cosine", "wrong"):
                    row["size_" + strategy] = row["count_" + strategy] = 0
                    row["end_" + strategy] = ""
            for tag in MATCHED[key]:
                path = r["choices"][tag]
                row["path_" + tag] = path
                if path == "adaptive":
                    assert r["predictions"][tag] == base["predictions"]["adaptive"]
                else:
                    parts = path.split("|")
                    assert set(parts) <= set(ALL_TASKS) - {r["task"]}
                    assert len(set(parts)) == len(parts) and 1 <= len(parts) <= 2
                    assert (
                        parts[-1]
                        in pools["skill" if tag in ("narrow", "single_skill") else tag]
                    )
                    if tag == "narrow":
                        assert set(parts) <= set(sparse)
                    if tag == "single_skill":
                        assert len(parts) == 1
                    if path == decision["selected"]:
                        assert r["predictions"][tag] == base["predictions"]["chain"]
        if key == "restrict":
            wide = wide_ref[r["task"], r["seed"]]
            assert wide["support"].get("cosine", []) == r["support"]
            original = wide["choices"]["cosine"]
            threshold = sum(base["decision"]["loss"]) / 4
            assert bool(r["scores"]) == ("|" in original)
            for tag in MATCHED[key]:
                chosen = r["choices"][tag]
                row["path_" + tag] = chosen
                if r["scores"]:
                    mode = tag.split("_")[1]
                    assert chosen == choose(
                        r["scores"], r["support"], threshold, mode=mode
                    )
                else:
                    assert chosen == original
                if chosen == "adaptive":
                    assert r["predictions"][tag] == base["predictions"]["adaptive"]
                else:
                    assert set(chosen.split("|")) <= set(r["support"])
                    if tag == "cosine_single":
                        assert "|" not in chosen
                if chosen == original:
                    assert r["predictions"][tag] == wide["predictions"]["cosine"]
        case = r["suite"] == "compound"
        for k in MATCHED[key]:
            preds = r["predictions"][k]
            assert len(preds) == len(y) and all(isinstance(p, str) for p in preds)
            row[k] = accuracy(preds, y, case_sensitive=case)
            row["line_" + k] = sum(
                normalize(p, case) == normalize(a, case)
                for p, a in zip(preds, y, strict=True)
            ) / len(y)
        rows.append(row)
    assert not ref
    df = pd.DataFrame(rows)
    assert len(df) == 135 and df.n.sum() == 6648
    if key == "vectors":
        assert df.groupby("task").zero.nunique().max() == 1
    df.to_csv(HOME / f"paper_scores_{key}.csv", index=False)
    print("verified", key, len(df), int(df.n.sum()))


def verify_full():
    """Recompute every path choice and the uniform expectation from its raw predictions."""
    from bank import ALL_TASKS
    from chain import choose
    from transfer_to import accuracy
    from endpoint_weights import uniform_weights

    base = {(r["task"], r["seed"]): r for r in read_raw(FILES["llama"])}
    rows = []
    for r in read_raw(["paper_full"]):
        t = base.pop((r["task"], r["seed"]))
        assert all(t[k] == r[k] for k in ("suite", "examples", "queries"))
        scores = r["scores"]
        names = [k for k in ALL_TASKS if k != r["task"]]
        d = t["decision"]
        end = d["endpoint_candidates"]
        limit = sum(d["loss"]) / 4
        assert bool(scores) == bool(end)
        if scores:
            assert set(scores) == {
                path
                for k in names
                for path in [k] + [a + "|" + k for a in names if a != k]
            }
            assert [k for k in scores if "|" not in k] == names
        assert choose(scores, names, limit) == r["full"]
        assert choose(scores, names, limit, mode="single") == r["full_single"]
        assert choose(scores, end, limit) == r["replay"]
        weights = uniform_weights(scores, names, len(end), limit)
        assert weights == r["uniform"] and abs(sum(weights.values()) - 1) < 1e-10
        assert set(r["predictions"]) == {r["full"], r["full_single"], *weights}
        y = [a for _, a in r["queries"]]
        case = r["suite"] == "compound"
        row = {k: r[k] for k in ("task", "seed", "suite")}
        row.update(
            n=len(y),
            count_full=len(scores),
            count_full_single=len(names) if end else 0,
            path_full=r["full"],
            path_full_single=r["full_single"],
            replay_full=r["replay"],
            two_uniform=sum(v for p, v in weights.items() if "|" in p),
        )
        for p, ps in r["predictions"].items():
            assert len(ps) == len(y) and all(isinstance(a, str) for a in ps)
            if p == d["selected"]:
                assert ps == t["predictions"]["chain"]
            if p == "adaptive":
                assert ps == t["predictions"]["adaptive"]
        for k in ("full", "full_single", "uniform"):
            dist = weights if k == "uniform" else {r[k]: 1.0}
            row[k] = row["line_" + k] = 0.0
            for p, w in dist.items():
                ps = r["predictions"][p]
                row[k] += w * accuracy(ps, y, case_sensitive=case)
                row["line_" + k] += (
                    w
                    * sum(
                        normalize(a, case) == normalize(b, case)
                        for a, b in zip(ps, y, strict=True)
                    )
                    / len(y)
                )
        rows.append(row)
    assert not base
    df = pd.DataFrame(rows)
    assert len(df) == 135 and df.n.sum() == 6648
    df.to_csv(HOME / "paper_scores_full.csv", index=False)
    print("verified full", len(df), int(df.n.sum()))


def exhaustive_stats():
    d = pd.read_csv(HOME / "paper_scores_llama.csv").merge(
        pd.read_csv(HOME / "paper_scores_full.csv"),
        on=["task", "seed", "suite", "n"],
        validate="one_to_one",
    )
    assert len(d) == 135 and d.n.sum() == 6648
    assert (
        d.count_full == d.search * (32 - (d.suite == "loto").astype(int)) ** 2
    ).all()
    out = {
        "n_replayed": int((d.path == d.replay_full).sum()),
        "searched": int(d.search.sum()),
        "candidates": int(d.candidates.sum()),
        "full_candidates": int(d.count_full.sum()),
        "single_candidates": int(d.count_full_single.sum()),
    }
    out["full_minus_singles"] = interval(d, "full", "full_single")
    out["full_minus_singles_compound"] = interval(
        d[d.suite == "compound"], "full", "full_single"
    )
    out["full_minus_CASS"] = interval(d, "full", "chain")
    out["difference_tasks"] = sorted(
        name for name, g in d.groupby("task") if abs((g.full - g.chain).mean()) > 1e-9
    )
    for k in ("full", "full_single", "uniform"):
        entry = {}
        for group in ("all", *SUITES):
            part = d if group == "all" else d[d.suite == group]
            entry[group] = dict(
                accuracy=float(part[k].mean()),
                line=float(part["line_" + k].mean()),
                CASS_minus_control=interval(part, "chain", k),
                two=float(part.two_uniform.sum())
                if k == "uniform"
                else int(part["path_" + k].str.contains("|", regex=False).sum()),
            )
            if k != "uniform":
                entry[group]["same_on_search"] = int(
                    ((part["path_" + k] == part.path) & (part.search == 1)).sum()
                )
        out[k] = entry
    return out


def matched_stats():
    d = pd.read_csv(HOME / "paper_scores_llama.csv")
    out = {}
    for key, cols in MATCHED.items():
        f = HOME / f"paper_scores_{key}.csv"
        if not f.exists():
            continue
        merged = d.merge(
            pd.read_csv(f), on=["task", "seed", "suite", "n"], validate="one_to_one"
        )
        assert len(merged) == len(d) == 135
        if key == "paths":
            assert (merged["candidates"] == merged["count_skill"]).all()
            assert (merged["size_skill"] == merged["size_cosine"]).all()
            assert (merged["size_skill"] == merged["size_wrong"]).all()
        for k in cols:
            out[k] = {}
            for s in ["all", *SUITES]:
                g = merged if s == "all" else merged[merged.suite == s]
                info = {
                    "accuracy": float(g[k].mean()),
                    "line": float(g["line_" + k].mean()),
                    "CASS_minus_control": interval(g, "chain", k),
                    "control_minus_direct": interval(g, k, "adaptive"),
                }
                if key == "vectors":
                    info["TO_minus_control"] = interval(g, "to", k)
                    if k == "two_layer":
                        info["correction_minus_contrast"] = interval(g, k, "z_only")
                if key in ("paths", "restrict"):
                    path = g["path_" + k]
                    info["pairs"] = int(path.str.contains("|", regex=False).sum())
                    info["same_path"] = int((path == g.path).sum())
                out[k][s] = info
    return out


def search_comparison():
    """Match sparse and cosine procedures at each identical candidate budget."""
    d = pd.read_csv(HOME / "paper_scores_llama.csv")
    for key in ("paths", "restrict"):
        d = d.merge(
            pd.read_csv(HOME / f"paper_scores_{key}.csv"),
            on=["task", "seed", "suite", "n"],
            validate="one_to_one",
        )
    assert len(d) == 135 and d.n.sum() == 6648
    assert (d.size_skill == d.size_cosine).all() and (
        d.size_skill == d.size_wrong
    ).all()
    assert (d.count_skill == d.count_cosine).all() and (
        d.count_skill == d.count_wrong
    ).all()
    assert (d.candidates == d.size_skill * (32 - (d.suite == "loto").astype(int))).all()
    assert ((d["search"] == 0) == (d.size_skill == 0)).all()
    compound = d[d.suite == "compound"]
    searched = compound[compound["search"] == 1]
    recall = {}
    for name in ("skill", "cosine", "wrong"):
        real = [
            (r.task.split("+"), getattr(r, "end_" + name).split("|"))
            for r in searched.itertuples()
        ]
        recall[name] = {
            "count": len(real),
            "final": sum(p[-1] in shortlist for p, shortlist in real),
            "both": sum(set(p) <= set(shortlist) for p, shortlist in real),
        }
    comparisons = {}
    for label, k, c, budget in [
        ("single", "single_skill", "cosine_single", d.size_skill),
        ("both", "narrow", "cosine_narrow", d.size_skill**2),
        ("final", "chain", "cosine", d.count_skill),
    ]:
        selected = d.path if k == "chain" else d["path_" + k]
        comparisons[label] = {
            "total_candidates": int(budget.sum()),
            "same_paths": int((selected == d["path_" + c]).sum()),
            "same_on_search": int(
                ((selected == d["path_" + c]) & (d.search == 1)).sum()
            ),
            "sparse_minus_cosine": interval(d, k, c),
            "sparse_minus_cosine_compound": interval(compound, k, c),
            "differing_task_means": sorted(
                n for n, t in d.groupby("task") if abs((t[k] - t[c]).mean()) > 1e-9
            ),
        }
    return {
        "searched": int(d["search"].sum()),
        "compound_retrieval": recall,
        "by_budget": comparisons,
        "final_minus_both_compound": interval(compound, "chain", "narrow"),
    }


def check_aux():
    t = json.loads((HOME / "paper_cost.json").read_text())
    a = pd.DataFrame(
        t["tokens"], columns=["task", "seed", "n", "bare", "second", "four"]
    )
    d = pd.read_csv(HOME / "paper_scores_llama.csv")
    joined = a.merge(d, on=["task", "seed", "n"], validate="one_to_one")
    assert (
        len(joined) == len(a) == len(d) == 135
        and ((joined.second > 0) == joined.two).all()
    )
    for n, r in t["latency"].items():
        assert d[(d.task == n) & (d.seed == 81)].path.item() == r["path"]
    g = json.loads((HOME / "paper_geometry.json").read_text())
    b = json.loads((HOME / "paper_layers.json").read_text())
    joint = next(x for x in b["results"] if x["N"] == 32 and len(x["layers"]) == 2)
    assert joint["records"] == [v[:5] for v in g["r1"]["records"]]
    print("verified timing, token counts and repeated layer-pair retrieval")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", nargs="+", choices=list(FILES))
    args = p.parse_args()
    for k in args.verify or []:
        verify(k)
    if (
        args.verify
        and "llama" in args.verify
        and (HOME / "paper_direct.jsonl").exists()
    ):
        verify_gold()
        for control in MATCHED:
            verify_matched(control)
        verify_full()
    allstats = {}
    for k in FILES:
        path = HOME / f"paper_scores_{k}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        part = {s: stats(g) for s, g in df.groupby("suite")}
        if k != "apps":
            part["all"] = stats(df)
            print(k, part["all"])
            print("By seed", df.groupby("seed")[ARMS].mean().round(5).to_string())
        allstats[k] = part
    if set(allstats) == set(FILES):
        check_aux()
        allstats["controls"] = matched_stats()
        allstats["search_comparison"] = search_comparison()
        allstats["exhaustive"] = exhaustive_stats()
        (HOME / "paper_stats.json").write_text(json.dumps(allstats, indent=2) + "\n")
        files = [HOME / (f + ".jsonl") for names in FILES.values() for f in names] + [
            HOME / "paper_direct.jsonl",
            HOME / "paper_paths.jsonl",
            HOME / "paper_restrict.jsonl",
            HOME / "paper_full.jsonl",
            HOME / "paper_vectors.jsonl",
            HOME / "paper_layers.json",
            HOME / "paper_geometry.json",
            HOME / "paper_cost.json",
        ]
        if all(p.exists() for p in files):
            (HOME / "paper_receipt.json").write_text(
                json.dumps(
                    {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
