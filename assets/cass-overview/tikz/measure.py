"""Refresh the native TikZ measurements from the public CSV and the recorded case."""

import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE.parent
case = json.loads((DATA / "compound-case.json").read_text())
with (DATA / "anchor-cosines.csv").open() as fp:
    pairs = list(csv.DictReader(fp))
tasks = {}
for item in pairs:
    for side in ("a", "b"):
        tasks[int(item["task_id_" + side])] = item["task_" + side]
names = [tasks[k] for k in range(1, 33)]
weights = case["weights"]
shortlist = sorted(weights, key=weights.get, reverse=True)
assert (
    len(pairs) == 496 and len(shortlist) == 5 and math.isclose(sum(weights.values()), 1)
)
assert shortlist == [
    "lowercase-first-letter",
    "capitalize-last-letter",
    "next-capital-letter",
    "country-currency",
    "country-capital",
]
assert (
    names[0:2] == ["country-capital", "country-currency"] and names[15] == shortlist[0]
)
assert all(loss >= math.log(2) for loss in case["folds"]) and case["mode"] == "content"
if "--refresh" in sys.argv:
    f = HERE.parents[2] / "optimization/2026-12-skill-to/chain_test.jsonl"
    with f.open() as reader:
        r = next(
            v
            for v in map(json.loads, reader)
            if v["task"] == case["task"] and v["seed"] == case["seed"]
        )
    assert r["examples"] == case["examples"]
    with (HERE / "path-scores.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(("first", "last", "loss", "hits"))
        for b in shortlist:
            for a in names:
                key = a + "|" + b if a != b else b
                w.writerow([a if a != b else "", b, *r["scores"][key]])
with (HERE / "path-scores.csv").open() as fh:
    scores = {
        (row["first"] or row["last"], row["last"]): [
            float(row["loss"]),
            int(row["hits"]),
        ]
        for row in csv.DictReader(fh)
    }
assert len(scores) == 160
winners = [k for k, (v, h) in scores.items() if h >= 3 and v < case["loss"]]
assert winners == [(names[0], shortlist[0])]
for key, values in case["paths"].items():
    assert scores[tuple(key.split("|"))] == values


def macro(tag, body):
    tex.append("\\def\\" + tag + "{" + str(body) + "}")


tex = [
    "% Data only. Rebuild with python measure.py after changing the source measurements."
]
# Each entry calls a TeX symbol. The coordinate system, shape, and palette are set in overview.tex.
for tag, col in [("Original", "cosine_raw"), ("Projected", "cosine_after_removal")]:
    m = [[None] * 32 for _ in range(32)]
    stats = {"Within": [], "Across": []}
    for i in range(32):
        m[i][i] = 1
    for row in pairs:
        i, j = int(row["task_id_a"]) - 1, int(row["task_id_b"]) - 1
        v = float(row[col])
        stats["Within" if row["family_a"] == row["family_b"] else "Across"].append(v)
        m[i][j] = m[j][i] = v
    for k, vs in stats.items():
        macro(k + tag, f"{median(vs):.2f}")
    cells = ["%"]
    for i, vs in enumerate(m):
        cells.append(
            "".join(
                "\\coscell{%d}{%d}{%s!%d}"
                % (j, i, ("pos" if v > 0 else "neg"), round(100 * abs(v)))
                for j, v in enumerate(vs)
            )
            + "%"
        )
    macro("matrix" + tag, "\n".join(cells) + "\n")

macro(
    "exampleRows",
    "%\n"
    + "\n".join(
        r"\example{%d}{%s}{%s}{%.2f}" % (n, x, y, loss) + "%"
        for n, ((x, y), loss) in enumerate(
            zip(case["examples"], case["folds"], strict=True), 1
        )
    )
    + "\n",
)
macro("directLoss", f"{case['loss']:.2f}")
macro("target", case["query"])
for tag, key in (
    ("directGuess", "adaptive"),
    ("capitalAnswer", names[0]),
    ("finalAnswer", "|".join(winners[0])),
):
    macro(tag, case["predictions"][key])
for tag, key in (
    ("good", winners[0]),
    ("alt", (names[1], shortlist[0])),
    ("rev", (shortlist[0], names[0])),
):
    v, h = scores[key]
    macro(tag + "Loss", f"{v:.2f}")
    macro(tag + "Hits", str(h) + "/4")
for tag, k in zip(
    ["Initial", "Last", "Next", "Currency", "Capital"], shortlist, strict=True
):
    macro("share" + tag, f"{100 * weights[k]:.1f}")
macro(
    "support",
    "".join(
        r"\activeSkill{%d}{%d}" % (names.index(k), i)
        for i, k in enumerate(shortlist, 1)
    ),
)
rows = []
for i, b in enumerate(shortlist):
    cells = []
    for j, a in enumerate(names):
        v, h = scores[a, b]
        assert 0 <= v <= 19
        # Continuous loss scale with a white midpoint.
        ink = (
            ("cold" if v < 9.5 else "warm")
            + "!"
            + str(max(0, round(100 * abs(v - 9.5) / 9.5)))
        )
        cells.append(r"\scorecell{%d}{%d}{%s}{%d}" % (j, i, ink, int(a == b)))
    rows.append("".join(cells) + "%")
macro("scoreGrid", "%\n" + "\n".join(rows) + "\n")
(HERE / "measurements.tex").write_text("\n".join(tex) + "\n")
