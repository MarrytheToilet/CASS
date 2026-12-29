"""Regenerate manuscript table bodies from paired task records."""

import json
import ast
import pandas as pd
import numpy as np
from paper_results import HOME, ROOT, SUITES, MODELS, ARMS, prior

T = ROOT / "paper/tables"
T.mkdir(parents=True, exist_ok=True)


# Column groups and emphasis follow the original manuscript.
GROUPS = {
    "geometry": [("Control", 3), ("Top PCs", 3)],
    "main": [
        (r"Prompting~\cite{brown2020language}", 3),
        ("State edits", 4),
        ("Residual tests", 2),
        ("Target only", 4),
        ("Skill library", 3),
    ],
    "ablation": [("Never", 3), ("Always", 4), ("If uncertain", 3)],
    "baselines": [("State edits", 4), ("Residual tests", 2), ("Operators", 4)],
    "schedules": [("Uniform", 5), ("By position", 7)],
    "apps": [("Mapping", 6), ("Labels", 3), ("Entities", 3)],
}
# Indices exclude the multirow label. Only comparable scores compete.
# The "First", "Given" and "Rev." columns use supplied skills.
COLUMN_BEST = {
    "main": range(2, 10),
    "ablation": range(2, 6),
    "baselines": range(1, 5),
    "geometry": (4, 5),
    "layers": (3, 4),
    "direct": (4, 5),
}
ROW_BEST = {
    "models": (range(1, 5), 3),
    "pairs": (range(1, 5), 3),
    **{"seed_" + k: (range(1, 5), 3) for k in MODELS},
    **{k: (range(2, 6), 4) for k in (*SUITES, "apps")},
    **{"order_" + k: (range(2, 5), 4) for k in ("compound", "extra")},
}
# Cite the parent method only. File-local controls are described in Appendix D.
SOURCES = {
    "tv": "hendel2023task",
    "fv": "todd2024function",
    "conceptor": "conceptor2024",
    "icv_all": "liu2024icv",
    "to": "xiong2026capturing",
    "to_loo": "xiong2026capturing",
}


def cited(key, name):
    if key not in SOURCES:
        return name
    cite = r"~\cite{" + SOURCES[key] + "}"
    base, sep, detail = name.partition(" (")
    return base + cite + sep + detail


def mark_scores(name, rows):
    """Mark every optimum at displayed precision, independent of CASS shading."""

    def mark(r, j, best, shade=False):
        v = str(r[j])
        if float(v) == best:
            v = r"\hp{" + v + "}"
        r[j] = (r"\cellcolor{tbblue}" if shade else "") + v

    for j in COLUMN_BEST.get(name, ()):
        high = max(float(r[j]) for r in rows)
        for r in rows:
            mark(r, j, high)
    if name in ROW_BEST:
        positions, cass = ROW_BEST[name]
        for r in rows:
            high = max(float(r[j]) for j in positions)
            for j in positions:
                mark(r, j, high, j == cass)
    if name == "cost":
        for r in rows:
            for positions in (range(1, 3), range(3, 7)):
                low = min(float(r[j]) for j in positions)
                for j in positions:
                    mark(r, j, low, j in (2, 5))


def save(name, rows):
    groups = GROUPS.get(name)
    if name.startswith("seed_"):
        groups = [(rows[0][0], len(rows))]
        rows = [r[1:] for r in rows]
    lines = []
    mark_scores(name, rows)
    offset = 0
    for group, count in groups or [("", len(rows))]:
        if offset:
            lines.append(r"\midrule" if name == "apps" else r"\lrule")
        if name == "apps":
            metric = "Token F1" if group == "Entities" else "Accuracy"
            lines.append(rf"\grouprow{{8}}{{{group}}}{{{metric}}}")
        for i, original in enumerate(rows[offset : offset + count]):
            r = list(map(str, original))
            highlight = r[0].startswith(r"\ours ")
            r[0] = r[0].removeprefix(r"\ours ")
            if groups and name != "apps":
                tag = group if count == 1 else rf"\groupcell{{-{count}}}{{{group}}}"
                r.insert(0, tag if i == count - 1 else "")
            if highlight:
                r[0] = r"\ours " + (r"\cellcolor{white}" if groups else "") + r[0]
            lines.append(" & ".join(r) + r" \\")
        offset += count
    assert offset == len(rows), name
    (T / (name + ".tex")).write_text("\n".join(lines) + "\n")


def main_comparison():
    d = frame("llama").merge(
        frame("direct"), on=["task", "n", "suite", "seed"], validate="one_to_one"
    )
    for control in ("vectors", "paths"):
        d = d.merge(
            frame(control), on=["task", "n", "suite", "seed"], validate="one_to_one"
        )
    assert len(d) == 135 and d.n.sum() == 6648
    methods = {
        "zero": "Zero-shot",
        "icl1": "One-shot ICL",
        "icl4": "Four-shot ICL",
        "tv": "Task vector",
        "fv": "Function vector",
        "conceptor": "Conceptor",
        "icv_all": "ICV",
        "z_only": "Contrast alone",
        "two_layer": "Two-layer correction",
        "to": "Task Operator",
        "single": "Gold labels, 4 orders",
        "gold": "Gold labels, 24 orders",
        "identity": "Calibrated (no library)",
        "adaptive": "Direct (no search)",
        "cosine": "Cosine retrieval",
        "chain": r"\method{} (sparse retrieval)",
    }
    save(
        "main",
        [
            [
                label(cited(k, n), k == "chain"),
                {"icl1": 1, "icl4": 4}.get(k, 0),
                *by(d, k),
                *by(d, "line_" + k),
            ]
            for k, n in methods.items()
        ],
    )
    controls = []
    for k, n in [
        ("to", "Task Operator"),
        ("identity", "No library"),
        ("adaptive", "Direct"),
        ("icl4", "Four-shot ICL"),
    ]:
        diff = (d.chain - d[k]).groupby(d.task).mean()
        controls.append([
            n, gain(d, "chain", k), gain(d[d.suite == "compound"], "chain", k),
            (diff > 1e-8).sum(), (diff.abs() <= 1e-8).sum(), (diff < -1e-8).sum(),
        ])
    save("paired", controls)
    routes = []
    for s, n in [
        ("loto", "LOTO20"),
        ("novel", "Novel15"),
        ("compound", "Comp10"),
        (None, "All 45"),
    ]:
        g = d[d.suite == s] if s else d
        routes.append(
            [
                label(n, s is None),
                len(g),
                g.search.sum(),
                g.two.sum(),
                f"{1 + g.two.mean():.2f}",
            ]
        )
    save("routes", routes)


def label(s, yes=False):
    return (r"\ours \textbf{" + s + "}") if yes else s


def sc(d, k):
    return f"{100 * d[k].mean():.2f}"


def gain(d, k, ref):
    """Subtract paired unrounded task scores before formatting point differences."""
    delta = 100 * (d[k] - d[ref]).groupby(d.task).mean().mean()
    return rf"\gain{{{delta:+.2f}}}"


def by(d, k):
    return [sc(d, k)] + [sc(d[d.suite == s], k) for s in SUITES]


def frame(k):
    return pd.read_csv(HOME / f"paper_scores_{k}.csv")


# Expanded task names describe the output, particularly when a single letter is returned.
TASK_NAMES = {
    "country-currency": "Currency of a country",
    "landmark-country": "Country of a landmark",
    "park-country": "Country of a park",
    "person-occupation": "Occupation of a person",
    "person-instrument": "Instrument of a musician",
    "person-sport": "Sport of an athlete",
    "product-company": "Company behind a product",
    "capitalize": "Capitalize the word",
    "capitalize-first-letter": "Uppercase initial",
    "capitalize-last-letter": "Uppercase final letter",
    "lowercase-first-letter": "Lowercase initial",
    "next-capital-letter": "Letter after the initial (uppercase)",
    "prev-item": "Previous item in a sequence",
    "choose-last-of-list": "Last item in a list",
    "choose-middle-of-list": "Middle item in a list",
    "country-continent": "Continent of a country",
    "capital-country": "Country of a capital city",
    "element-symbol": "Chemical symbol of an element",
    "animal-baby": "Name of a young animal",
    "fruit-color": "Color of a fruit",
    "profession-workplace": "Workplace of a profession",
    "verb-gerund": "Gerund of a verb",
    "adjective-comparative": "Comparative of an adjective",
    "adjective-adverb": "Adverb from an adjective",
    "past-present": "Past to present tense",
    "word-last-letter": "Last letter of a word",
    "number-plus-one": "Add one",
    "national_parks": "State of a national park",
    "capitalize_second_letter": "Uppercase second letter",
    "lowercase_last_letter": "Lowercase final letter",
    "adjective_v_verb_5": "Find the adjective in a list",
    "concept_v_object_5": "Find the concept in a list",
    "object_v_concept_5": "Find the object in a list",
    "commonsense-choice": "Commonsense question",
    "entity-person": "Extract a person",
    "entity-organization": "Extract an organization",
    "entity-location": "Extract a location",
}
# Preserve the split between the two actual operations in Tables 9 and 11.
FIRST = {
    "present-past": "Past tense",
    "singular-plural": "Plural",
    "country-capital": "Capital city",
    "landmark-country": "Landmark's country",
    "park-country": "Park's country",
    "product-company": "Product's company",
    "person-occupation": "Occupation",
    "person-instrument": "Instrument",
    "person-sport": "Sport",
    "english-german": "Translate to German",
    "english-french": "Translate to French",
    "english-spanish": "Translate to Spanish",
}
SECOND = {
    "capitalize": "capitalize word",
    "capitalize-first-letter": "uppercase initial",
    "lowercase-first-letter": "lowercase initial",
    "capitalize-last-letter": "uppercase final letter",
    "word-length": "word length",
}


def short(task):
    if "+" in task:
        first, last = task.split("+")
        return (
            FIRST.get(first, first.replace("-", " ").capitalize())
            + r" $\to$ "
            + SECOND[last]
        )
    if task.startswith(("english-", "french-")):
        return " to ".join(part.title() for part in task.split("-"))
    return TASK_NAMES.get(task, task.replace("-", " ").capitalize())


# Table 3 names the retrieval rule and search space separately. The small
# ablation plot uses the same rows in the same order with compact labels.
ab = {
    "to": "Task Operator",
    "nodict": "No library",
    "adaptive": "Direct",
    "skill/single": "Sparse, singles only",
    "cosine/narrow": "Cosine, both steps",
    "skill/narrow": "Sparse, both steps",
    "skill/wide": "Sparse, final step",
    "guard_wrong": "Disjoint if uncertain",
    "guard_cosine": "Cosine if uncertain",
    "guard_skill": "CASS",
}
ablation_rows = {
    "to": ("Task Operator", "--"),
    "nodict": ("Calibrated (no library)", "--"),
    "adaptive": ("Direct", "--"),
    "skill/single": ("Sparse", "Single skills only"),
    "cosine/narrow": ("Cosine", "Both steps"),
    "skill/narrow": ("Sparse", "Both steps"),
    "skill/wide": ("Sparse", "Final step"),
    "guard_wrong": ("Disjoint random", "Final step"),
    "guard_cosine": ("Cosine", "Final step"),
    "guard_skill": (r"\method{} (sparse)", "Final step"),
}
assert list(ab) == list(ablation_rows)
bas = {
    "tv": "Task vector",
    "fv": "Function vector",
    "conceptor": "Conceptor",
    "icv_all": "ICV",
    "z_only": "Contrast alone",
    "cass": "Two-layer correction",
    "to_loo": "TO (original)",
    "to": "TO (joint replay)",
    "adaptive": "Direct (no search)",
    "guard_skill": r"\method{}",
}


def extra_tables():
    import collections

    masks = collections.defaultdict(list)
    for obj in json.loads((HOME / "paper_layers.json").read_text())["results"]:
        masks[tuple(obj["layers"]), obj["N"]].append(
            np.asarray([v[2:] for v in obj["records"]])
        )
    rows = []
    for (layers, n), parts in sorted(
        masks.items(), key=lambda it: (len(it[0][0]), it[0][1], it[0][0])
    ):
        a = np.stack(parts)
        assert a.shape[1:] == (60, 3)
        both, last = a.sum(axis=1).mean(axis=0)[1:]
        size = a[:, :, 0].mean()
        rows.append(
            [
                (r"\ours " if n == 32 and len(layers) == 2 else "")
                + ", ".join(map(str, layers)),
                n,
                f"{size:.2f}",
                f"{last:.1f}",
                f"{both:.1f}",
                f"{n * size:.1f}",
            ]
        )
    save("layers", rows)
    path_table()


def path_table():
    d = frame("llama")
    for arm in ("paths", "restrict", "full"):
        d = d.merge(
            frame(arm), on=["task", "seed", "n", "suite"], validate="one_to_one"
        )
    assert len(d) == 135
    m = d.size_skill
    assert (m == d.size_cosine).all() and (m == d.size_wrong).all()
    assert (d.candidates == m * (32 - (d.suite == "loto").astype(int))).all()
    assert all(
        (d["count_" + k] == d.candidates).all() for k in ("skill", "cosine", "wrong")
    )
    groups = [
        (
            "Single only",
            int(m.sum()),
            [("cosine_single", "Cosine"), ("single_skill", "Sparse")],
        ),
        (
            "Both steps",
            int((m * m).sum()),
            [("cosine_narrow", "Cosine"), ("narrow", "Sparse")],
        ),
        (
            "Full library",
            None,
            [("full_single", "Singles"), ("full", "All paths")],
        ),
        (
            "Final step",
            int(d.candidates.sum()),
            [
                ("wrong", "Disjoint"),
                ("uniform", "Uniform"),
                ("cosine", "Cosine"),
                ("chain", "Sparse"),
            ],
        ),
    ]
    rows = []
    GROUPS["direct"] = [(n, len(v)) for n, _, v in groups]
    compound = d[d.suite == "compound"]
    total = d.count_full.sum()
    for _, count, methods in groups:
        for i, (k, name) in enumerate(methods):
            if k == "chain":
                pairs = int(d.two.sum())
            elif k == "uniform":
                pairs = f"{d.two_uniform.sum():.2f}"
            else:
                pairs = int(d["path_" + k].str.contains("|", regex=False).sum())
            budget = count if count is not None else d["count_" + k].sum()
            share = f"{100 * budget / total:.1f}"
            if count is None:
                tag = f"{d['count_' + k].sum():,}"
            elif i + 1 == len(methods):
                tag = r"\groupcell{-" + str(len(methods)) + "}{" + f"{count:,}" + "}"
            else:
                tag = ""
            if count is not None:
                share = (
                    rf"\groupcell{{-{len(methods)}}}{{{share}}}"
                    if i + 1 == len(methods)
                    else ""
                )
            if k == "chain":
                tag = r"\cellcolor{white}" + tag
                share = r"\cellcolor{white}" + share
            rows.append(
                [
                    label(r"\method{}" if k == "chain" else name, k == "chain"),
                    tag,
                    share,
                    pairs,
                    sc(d, k),
                    sc(compound, k),
                    gain(d, k, "adaptive")
                    if k == "chain"
                    else rf"\({100 * (d[k] - d.adaptive).mean():+.2f}\)",
                ]
            )
    save("direct", rows)


def policy_rows(f):
    """Count candidate programs per policy on the six analysis draws."""
    rows = []
    assert (f.search_skill == f["size"] * f.eligible).all()
    assert (f.restricted_skill == f["size"] ** 2).all()
    for k, (name, limit) in ablation_rows.items():
        if k.startswith("guard_"):
            searches = f.search.sum()
            paths = (f.search * f.search_skill).sum()
        elif "/" in k:
            searches = len(f)
            col = {"single": "size", "narrow": "restricted_skill", "wide": "search_skill"}
            paths = f[col[k.split("/")[1]]].sum()
        else:
            searches = paths = 0
        change = 100 * (f[k] - f.adaptive).groupby(f.task).mean().mean()
        delta = "--" if k == "adaptive" else rf"\({change:+.2f}\)"
        if k == "guard_skill":
            delta = gain(f, k, "adaptive")
        rows.append([label(cited(k, name), k == "guard_skill"), limit, *by(f, k),
                     searches, f"{paths:,}", delta])
    return rows


def seed_rows(model, frame):
    """Compare against the strongest baseline mean on the same ten tasks per draw."""
    rows = []
    for seed, draw in frame.groupby("seed"):
        compound = draw[draw.suite == "compound"]
        assert len(draw) == 45 and compound.task.nunique() == len(compound) == 10
        best = compound[["to", "adaptive", "icl4"]].mean().idxmax()
        rows.append([
            model, seed, *[sc(draw, c) for c in ARMS],
            gain(compound, "chain", best), draw.search.sum(), draw.two.sum(),
        ])
    return rows


def main():
    extra_tables()
    node = next(
        n
        for n in ast.parse((HOME / "adaptive.py").read_text()).body
        if isinstance(n, ast.Assign) and n.targets[0].id == "CONFIG"
    )
    schedules = ast.literal_eval(node.value)
    save(
        "schedules",
        [
            [n.title(), *["Off" if x == -1 else f"${x:.2f}$" for x in v]]
            for n, v in schedules.items()
        ],
    )
    geo = json.loads((HOME / "paper_geometry.json").read_text())
    rows = []
    for k, n in zip(
        ["r0", "rand1", "pc2", "r1", "r2", "r4"],
        ["None", "Random", "PC 2", "PC 1", "PC 1--2", "PC 1--4"],
        strict=True,
    ):
        g = geo[k]
        a = np.array([x[2:5] for x in g["records"]])
        rows.append(
            [
                label(n, k == "r1"),
                f"{g['within']:.2f}",
                f"{g['across']:.2f}",
                f"{a[:, 0].mean():.2f}",
                a[:, 2].sum(),
                a[:, 1].sum(),
            ]
        )
    save("geometry", rows)
    d = frame("llama")
    main_comparison()
    for s, g in d.groupby("suite", sort=False):
        save(
            s,
            [
                [
                    short(n),
                    t.n.iloc[0],
                    *[sc(t, k) for k in ARMS],
                    t.search.sum(),
                    t.two.sum(),
                    "$" + f"{100 * (t.chain - t.to).mean():+.2f}".replace("+0.00", "0.00") + "$",
                ]
                for n, t in g.groupby("task", sort=False)
            ],
        )
    f = pd.concat([pd.read_csv(HOME / f"chain_{s}.csv") for s in ["test", "fresh"]])
    save("ablation", policy_rows(f))
    z = prior()
    save(
        "baselines",
        [
            [label(cited(k, n), k == "guard_skill"), *by(z, k), "--" if k == "to_loo" else gain(z, k, "to_loo")]
            for k, n in bas.items()
        ],
    )
    e = pd.read_csv(HOME / "chain_extra.csv")
    o = pd.read_csv(HOME / "chain_order.csv")
    pairs = [
        ("Original 10", "compound", d[d.suite == "compound"], "chain"),
        ("New 12", "extra", e, "guard_skill"),
    ]
    save(
        "pairs",
        [
            [
                name,
                *[sc(base, k) for k in ("to", "adaptive", arm, "icl4")],
                gain(base, arm, "to"),
                gain(base, arm, "adaptive"),
                sc(o[o.suite == s], "ordered"),
                sc(o[o.suite == s], "reverse"),
            ]
            for name, s, base, arm in pairs
        ],
    )
    for s, g in o.groupby("suite"):
        base = d if s == "compound" else e
        rows = []
        for r in g.itertuples():
            a = base[base.task == r.task]
            rows.append(
                [
                    short(r.task),
                    r.n,
                    *[
                        sc(a, k)
                        for k in (
                            "to",
                            "adaptive",
                            "chain" if s == "compound" else "guard_skill",
                        )
                    ],
                    *[f"{v * 100:.2f}" for v in (r.intermediate, r.ordered, r.reverse)],
                ]
            )
        save("order_" + s, rows)
    if (HOME / "paper_scores_apps.csv").exists():
        a = frame("apps")
        save(
            "apps",
            [
                [
                    short(n),
                    g.n.iloc[0],
                    *[sc(g, k) for k in ARMS],
                    g.search.sum(),
                    g.two.sum(),
                ]
                for n, g in a.groupby("task", sort=False)
            ],
        )
    if all((HOME / f"paper_scores_{k}.csv").exists() for k in MODELS):
        rows = []
        for k, n in MODELS.items():
            g = frame(k)
            compound = g[g.suite == "compound"]
            rows.append(
                [
                    n,
                    *[sc(g, c) for c in ARMS],
                    gain(g, "chain", "to"),
                    gain(g[g.suite == "loto"], "chain", "to"),
                    gain(g[g.suite == "novel"], "chain", "to"),
                    *[
                        gain(compound, "chain", ref)
                        for ref in ("to", "adaptive", "icl4")
                    ],
                    g.search.sum(),
                    g.two.sum(),
                ]
            )
            save("seed_" + k, seed_rows(n, g))
        save("models", rows)
    if (HOME / "paper_cost.json").exists():
        data = json.loads((HOME / "paper_cost.json").read_text())
        save(
            "cost",
            [
                [
                    n,
                    *[
                        round(a[k]["median"])
                        for k in ["setup_to", "setup", "to", "direct", "chain", "icl4"]
                    ],
                ]
                for n, a in [
                    ("Translation", data["latency"]["english-italian"]),
                    (
                        "Capital initial",
                        data["latency"]["country-capital+lowercase-first-letter"],
                    ),
                ]
            ],
        )
        tokens = pd.DataFrame(
            data["tokens"], columns=["task", "seed", "n", "first", "second", "icl"]
        )
        measured = d.merge(tokens, on=["task", "seed", "n"], validate="one_to_one")
        assert len(measured) == len(d) == 135 and measured.n.sum() == 6648
        assert (measured.two.eq(1) == measured.second.gt(0)).all()
        usage = []
        for s, n in [
            ("loto", "LOTO20"),
            ("novel", "Novel15"),
            ("compound", "Comp10"),
            (None, "All 45"),
        ]:
            part = measured if s is None else measured[measured.suite == s]
            q = part.n.sum()
            first, second, icl = part[["first", "second", "icl"]].sum() / q
            usage.append(
                [
                    label(n, s is None),
                    f"{q:,}",
                    f"{first:.2f}",
                    f"{second:.2f}",
                    rf"\cellcolor{{tbblue}}{first + second:.2f}",
                    f"{icl:.2f}",
                    rf"{icl / (first + second):.2f}\(\times\)",
                ]
            )
        save("tokens", usage)


if __name__ == "__main__":
    main()
