"""Rebuild the publication overview from its measured task pairs and compound case.

anchor-cosines.csv contains the 496 Llama-3.1-8B task pairs at layers 12 and
16 (scripts/24_geometry_cache.py). compound-case.json records the archived
four-demonstration fit. The current operator uses its anchor alignment as the gate.
"""
import argparse
import csv
from itertools import groupby
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

SOURCE = Path(__file__).resolve().parent

PALETTE = {
    "ink": "111111",
    "muted": "4D5865",
    "faint": "B9C5D2",
    "hair": "DDE4EA",
    "quiet": "F1F4F7",
    "paperblue": "EDF5FF",
    "paperrose": "FFF1F6",
    "blueframe": "8DB5E5",
    "roseframe": "F2A6C2",
    "skill": "0758BE",
    "skillalt": "5F9FD9",
    "demo": "BE2D61",
    "roseink": "EC3F79",
    "negative": "D95385",
    "neutral": "FFFFFF",
    "positive": "2C7CC4",
    "matrixink": "35485C",
}


def color(name):
    return "#" + PALETTE[name]


def matrix_figure(matrix, family_sizes, out):
    fig = plt.figure(figsize=(1.45, 1.45))
    ax = fig.add_axes([0, 0, 1, 1])
    n = len(matrix)
    colors = [color(name) for name in ("negative", "neutral", "positive")]
    cmap = LinearSegmentedColormap.from_list("cosine", colors, N=513)
    ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), matrix, cmap=cmap,
                  vmin=-1, vmax=1, linewidth=0, edgecolors="face", antialiased=False)
    pos = 0
    for size in family_sizes:
        ax.add_patch(Rectangle((pos, pos), size, size, fill=False,
                               edgecolor=color("matrixink"), linewidth=0.38, clip_on=False))
        pos += size
    ax.add_patch(Rectangle((0.02, 0.02), n - 0.04, n - 0.04, fill=False,
                           edgecolor=color("matrixink"), linewidth=0.4))
    ax.set(xlim=(0, n), ylim=(n, 0), aspect="equal")
    ax.axis("off")
    fig.savefig(out)
    plt.close(fig)


def support_figure(tasks, families, weights, out):
    fig = plt.figure(figsize=(3.0, 0.245))
    ax = fig.add_axes([0.001, 0.03, 0.998, 0.94])
    x = 0
    weight_order = sorted(weights, key=weights.get, reverse=True)
    selected_colors = dict(zip(weight_order, (color("skill"), color("skillalt"))))
    for i, task in enumerate(tasks):
        if i and families[task] != families[tasks[i - 1]]:
            x += 0.6
        fill = selected_colors.get(task, color("quiet"))
        edge = color("matrixink") if task in weights else color("faint")
        ax.add_patch(Rectangle((x, 0), 0.84, 0.9, facecolor=fill,
                               edgecolor=edge, linewidth=0.55))
        x += 1
    ax.set(xlim=(-0.05, x - 0.11), ylim=(-0.04, 0.94))
    ax.axis("off")
    fig.savefig(out)
    plt.close(fig)


def render_panels(out):
    with (SOURCE / "anchor-cosines.csv").open(newline="") as source:
        pairs = list(csv.DictReader(source))
    tasks = {}
    families = {}
    for pair in pairs:
        for side in ("a", "b"):
            name = pair[f"task_{side}"]
            tasks[int(pair[f"task_id_{side}"])] = name
            families[name] = pair[f"family_{side}"]
    order = [tasks[i] for i in range(1, len(tasks) + 1)]
    family_sizes = [len(list(run)) for _, run in groupby(families[t] for t in order)]
    assert len(order) == 32 and family_sizes == [8, 8, 3, 9, 4]
    values = {}
    for name, column in (("raw", "cosine_raw"), ("deshared", "cosine_after_removal")):
        matrix = np.full((len(order), len(order)), np.nan)
        np.fill_diagonal(matrix, 1)
        groups = {"Within": [], "Across": []}
        for pair in pairs:
            i, j = int(pair["task_id_a"]) - 1, int(pair["task_id_b"]) - 1
            assert np.isnan(matrix[i, j])
            matrix[i, j] = matrix[j, i] = float(pair[column])
            relation = "Within" if pair["family_a"] == pair["family_b"] else "Across"
            groups[relation].append(matrix[i, j])
        assert np.isfinite(matrix).all()
        matrix_figure(matrix, family_sizes, out / f"matrix-{name}.pdf")
        for group, samples in groups.items():
            values[name + group] = f"{np.median(samples):.2f}"

    case = json.loads((SOURCE / "compound-case.json").read_text())
    weights = case["weights"]
    alpha = case["alignment"]
    assert np.isclose(sum(weights.values()), 1)
    support_figure(order, families, weights, out / "support.pdf")
    for prefix, task in (("past", "present-past"), ("cap", "capitalize")):
        values[prefix + "Weight"] = f"{weights[task] * 100:.1f}"
        values[prefix + "Fraction"] = f"{weights[task]:.6f}"
    values.update(caseResidual=f"{case['residual']:.2f}", caseAlpha=f"{alpha:.2f}",
                  caseAlphaFraction=f"{alpha:.8f}", caseGatePercent=f"{100 * alpha:.1f}")
    (out / "values.tex").write_text("".join(
        f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in values.items()))
    (out / "palette.tex").write_text("".join(
        f"\\definecolor{{{key}}}{{HTML}}{{{value}}}\n" for key, value in PALETTE.items()))


def render(destination):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    with tempfile.TemporaryDirectory(dir=destination, prefix=".cass-overview-") as directory:
        work = Path(directory)
        render_panels(work)
        subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error",
                        str(SOURCE / "cass-overview.tex")], cwd=work, env=env, check=True)
        subprocess.run(["pdftocairo", "-png", "-singlefile", "-scale-to", "3400",
                        "-W", "3400", "cass-overview.pdf", "cass-overview"],
                       cwd=work, env=env, check=True)
        for name in ("cass-overview.pdf", "cass-overview.png"):
            (work / name).replace(destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    render(parser.parse_args().output_directory)

