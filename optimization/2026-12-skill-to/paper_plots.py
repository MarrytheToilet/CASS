"""Original CASS layouts with the ordered-operator measurements."""

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from paper_tables import frame as scores_by_model, ab

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import figstyle as S  # noqa: E402

S.setup()
A = {}
for source in ("paper_map", "trace_states"):
    with np.load(HERE / (source + ".npz"), allow_pickle=False) as z:
        A.update({k: z[k] for k in z.files})
geo = json.loads((HERE / "paper_geometry.json").read_text())
family = {t: f for _, t, f, *_ in geo["pairs"]}
family.update({t: f for _, _, _, _, t, f, *_ in geo["pairs"]})
J = {
    "library": A["library"].tolist(),
    "state_task": A["tasks"],
    "recipes": pd.read_csv(HERE / "paper_recipes.csv").to_dict("records"),
}
J["map_task"] = np.repeat(J["library"], 48)
assert len(A["map"]) == 1536 and len(A["map_sig"]) == 75
for i, tag in enumerate(["raw", "own"]):
    assert np.allclose(A[tag + "_pairs"], [r[6 + i] for r in geo["pairs"]], atol=1e-6)
assert len(J["state_task"]) == 2216 and len(set(J["state_task"])) == 45
BLUE, BLUE_D, BLUE_L = S.SKY, S.SKY_DARK, "#A9D3F3"
PINK, PINK_D, PINK_L = S.ROSE, S.ROSE_DARK, "#F9BDD0"
DIVERGE = LinearSegmentedColormap.from_list(
    "bp", [BLUE_D, BLUE, "#D9E4F2", PINK_L, PINK, PINK_D]
)
# Distinct hues for the five families in Fig. 2a, shared by the map and its legend.
FAMILIES = [
    ("knowledge", "Knowledge", "#257DCA"),
    ("translation", "Translation", "#8B53C9"),
    ("selection", "Selection", "#E79318"),
    ("linguistic", "Linguistic", "#DF407A"),
    ("algorithmic", "Algorithmic", "#0C9A7A"),
]
SUITES = [("loto", "LOTO20"), ("novel", "Novel15"), ("compound", "Compound10")]
COL, TEXT = 3.33, 7.0


def row(width, n, left, right, bottom, top, gap, marginal=0.0):
    """n square axes across `width` inches; margins in inches. Returns fig, axes."""
    side = (width - left - right - gap * (n - 1)) / n
    height = bottom + side + top
    fig = plt.figure(figsize=(width, height))
    axes = [
        fig.add_axes(
            [
                (left + i * (side + gap)) / width,
                bottom / height,
                side / width,
                side / height,
            ]
        )
        for i in range(n)
    ]
    return fig, axes


def title(ax, letter, text):
    fig = ax.figure
    p = ax.get_position()
    h = fig.get_size_inches()[1]
    fig.text(
        p.x0,
        1 - 0.03 / h,
        f"({letter}) {text}",
        ha="left",
        va="top",
        fontsize=6.8,
        color=S.INK,
    )


def margin(ax, side, sets, size=0.13, lim=None, bw=0.25):
    """Density ridges outside the top or right edge. sets: (values, color)."""
    m = ax.inset_axes([0, 1.015, 1, size] if side == "top" else [1.015, 0, size, 1])
    lim = lim or (ax.get_xlim() if side == "top" else ax.get_ylim())
    g = np.linspace(*lim, 240)
    peak = 0
    for v, c in sets:
        d = gaussian_kde(v, bw)(g)
        peak = max(peak, d.max())
        if side == "top":
            m.fill_between(g, d, color=c, alpha=0.22, lw=0)
            m.plot(g, d, color=c, lw=0.7)
        else:
            m.fill_betweenx(g, d, color=c, alpha=0.22, lw=0)
            m.plot(d, g, color=c, lw=0.7)
    (m.set_xlim if side == "top" else m.set_ylim)(*lim)
    (m.set_ylim if side == "top" else m.set_xlim)(0, peak * 1.05)
    m.axis("off")
    return m


def terrain(
    ax,
    x,
    y,
    color,
    lim,
    masses=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95),
    bw=0.25,
    lw=0.45,
    zorder=1,
):
    """Topographic density contours, fading outward, no fill."""
    gx, gy, z = S.kde2d(x, y, lim, n=140, bw=bw)
    lv = S.density_levels(z, masses)
    cols = [(*S.to_rgb(color), a) for a in np.linspace(0.22, 0.85, len(lv))]
    ax.contour(gx, gy, z, levels=lv, colors=cols, linewidths=lw, zorder=zorder)


def frame(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#D5DDE8")
        s.set_linewidth(0.6)


def dots(ax, x, y, color, s=2.0, alpha=0.5, zorder=3):
    ax.scatter(
        x, y, s=s, color=color, alpha=alpha, lw=0, zorder=zorder, rasterized=True
    )


def handles(ax, items, **kw):
    hs = [
        Line2D([], [], marker=m, ls="", ms=ms, mfc=fc, mec=ec, mew=0.8, label=lab)
        for lab, m, ms, fc, ec in items
    ]
    opts = dict(handletextpad=0.15, borderpad=0.2, labelspacing=0.25, fontsize=5.6)
    opts.update(kw)
    return ax.legend(handles=hs, **opts)


# ------------------------------------------------------------------ mined skills
def fig_skills():
    fig, (a, b, c) = row(TEXT, 3, 0.05, 0.27, 0.32, 0.45, 0.70)
    P, sig = A["map"], A["map_sig"]
    fam = np.array([family[t] for t in J["map_task"]])
    lo, hi = P.min(0), P.max(0)
    lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
    a.set_xlim(lo[0], hi[0])
    a.set_ylim(lo[1], hi[1])
    terrain(
        a, P[:, 0], P[:, 1], "#8FA3BC", (lo[0], hi[0], lo[1], hi[1]), bw=0.11, lw=0.4
    )
    for key, _, col in FAMILIES:
        m = fam == key
        dots(a, P[m, 0], P[m, 1], col, s=2.2, alpha=0.55)
    a.scatter(
        sig[:, 0],
        sig[:, 1],
        s=9,
        marker="D",
        facecolor="white",
        edgecolor=S.INK,
        lw=0.6,
        zorder=6,
    )
    a.set_xticks([])
    a.set_yticks([])
    frame(a)
    items = [(n, "o", 3.6, col, "none") for _, n, col in FAMILIES] + [
        ("Unseen task", "D", 3.2, "white", S.INK)
    ]
    handles(
        a,
        items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        columnspacing=1.0,
    )
    title(a, "a", "Map of mined vectors")

    lim = (0.0, 1.0)
    b.set_xlim(*lim)
    b.set_ylim(*lim)
    for tag, col in (("raw", BLUE), ("own", PINK)):
        x, y = A[f"{tag}_self"], A[f"{tag}_rival"]
        dots(b, x, y, col, s=1.6, alpha=0.30)
        terrain(
            b,
            x,
            y,
            BLUE_D if tag == "raw" else PINK_D,
            (*lim, *lim),
            masses=(0.2, 0.4, 0.6, 0.8, 0.93),
            lw=0.5,
            zorder=4,
        )
    b.plot(lim, lim, color=S.SUBINK, lw=0.7, ls=(0, (4, 2)), zorder=5)
    b.text(
        0.22,
        0.29,
        "equally close",
        rotation=45,
        fontsize=5.4,
        color=S.SUBINK,
        ha="center",
        va="center",
    )
    margin(b, "top", [(A["raw_self"], BLUE), (A["own_self"], PINK)])
    margin(b, "right", [(A["raw_rival"], BLUE), (A["own_rival"], PINK)])
    b.set_xlabel("Cosine to own skill")
    b.set_ylabel("Cosine to nearest other skill")
    b.set_xticks([0, 0.5, 1])
    b.set_yticks([0, 0.5, 1])
    handles(
        b,
        [
            ("Original", "o", 3.6, BLUE, "none"),
            ("Shared direction removed", "o", 3.6, PINK, "none"),
        ],
        loc="lower right",
        bbox_to_anchor=(1.02, 0.0),
    )
    title(b, "b", "Own skill against nearest rival")

    names = J["library"]
    f = [family[t] for t in names]
    i, j = np.triu_indices(len(names), 1)
    same = np.array([f[p] == f[q] for p, q in zip(i, j)])
    x, y = A["raw_pairs"], A["own_pairs"]
    c.set_xlim(-0.05, 1.02)
    c.set_ylim(-0.6, 1.02)
    for m, col, dark in ((~same, BLUE, BLUE_D), (same, PINK, PINK_D)):
        dots(c, x[m], y[m], col, s=5, alpha=0.6)
        c.scatter(
            np.median(x[m]),
            np.median(y[m]),
            marker="D",
            s=22,
            color=dark,
            edgecolor="white",
            lw=0.8,
            zorder=7,
        )
    c.axhline(0, color=S.SUBINK, lw=0.6, ls=(0, (4, 2)), zorder=2)
    margin(c, "top", [(x[~same], BLUE), (x[same], PINK)])
    margin(c, "right", [(y[~same], BLUE), (y[same], PINK)])
    c.set_xlabel("Cosine, original")
    c.set_ylabel("Cosine, shared direction removed")
    c.set_xticks([0, 0.5, 1])
    c.set_yticks([-0.5, 0, 0.5, 1])
    handles(
        c,
        [
            ("Same family", "o", 3.6, PINK, "none"),
            ("Different family", "o", 3.6, BLUE, "none"),
        ],
        loc="upper left",
    )
    title(c, "c", "Every pair of skills")
    S.save(fig, "skills")


# ------------------------------------------------------------------ hidden states
def fig_states():
    fig, (a, b, c, d) = row(TEXT, 4, 0.16, 0.22, 0.44, 0.42, 0.53)
    Z = {k: A[f"state_{k}"] for k in ("zero", "full", "icl4")}
    allp = np.concatenate(list(Z.values()))
    lo, hi = np.percentile(allp, 0.3, 0), np.percentile(allp, 99.7, 0)
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    L = (lo[0], hi[0], lo[1], hi[1])
    a.set_xlim(L[0], L[1])
    a.set_ylim(L[2], L[3])
    terrain(a, *Z["zero"].T, BLUE_D, L)
    terrain(a, *Z["icl4"].T, S.SUBINK, L, masses=(0.2, 0.5, 0.8))
    dots(a, *Z["zero"].T, BLUE, s=1.3, alpha=0.35)
    dots(a, *Z["full"].T, PINK, s=1.3, alpha=0.35)
    task = np.array(J["state_task"])
    for t in dict.fromkeys(task):
        m = task == t
        p0, p1 = Z["zero"][m].mean(0), Z["full"][m].mean(0)
        S.comet(
            a, p0, p1, c0=BLUE_D, c1=PINK_D, lw=(0.15, 0.7), alpha=(0.05, 0.6), zorder=5
        )
        a.scatter(*p1, s=5, color=PINK_D, edgecolor="white", lw=0.3, zorder=6)
    sets = [(0, "top"), (1, "right")]
    for k, side in sets:
        margin(
            a,
            side,
            [
                (Z["zero"][:, k], BLUE),
                (Z["icl4"][:, k], S.FAINT),
                (Z["full"][:, k], PINK),
            ],
        )
    a.set_xticks([])
    a.set_yticks([])
    frame(a)
    a.set_xlabel("Mean shift to ICL-4")
    a.set_ylabel("Main task variation")
    for xy, text, col in (
        ((0.03, 0.85), "Zero-shot", BLUE_D),
        ((0.40, 0.94), "CASS", PINK_D),
        ((0.97, 0.91), "ICL-4", S.SUBINK),
    ):
        a.text(
            *xy,
            text,
            transform=a.transAxes,
            fontsize=5.8,
            color=col,
            ha="right" if xy[0] > 0.9 else "left",
            va="center",
        )
    title(a, "a", "All 45 tasks, layer 24")

    for ax, key, name in (
        (b, "in", "Inside the final skill"),
        (c, "out", "Outside the final skill"),
    ):
        X = {k: A[f"{key}_{k}"] for k in ("before", "after", "icl")}
        P = np.concatenate(
            list(X.values()) + ([np.zeros((1, 2))] if key == "in" else [])
        )
        mid = (P.max(0) + P.min(0)) / 2
        r = (P.max(0) - P.min(0)).max() / 2 * 1.12
        ax.set_xlim(mid[0] - r, mid[0] + r)
        ax.set_ylim(mid[1] - r, mid[1] + r)
        if key == "in":
            for p0, p1 in zip(X["before"], X["after"]):
                S.comet(
                    ax,
                    p0,
                    p1,
                    c0=BLUE,
                    c1=PINK,
                    lw=(0.2, 0.7),
                    alpha=(0.15, 0.6),
                    zorder=2,
                )
        ax.scatter(
            *X["icl"].T, s=8, facecolor="white", edgecolor=S.SUBINK, lw=0.5, zorder=3
        )
        ax.scatter(
            *X["before"].T,
            s=13 if key == "out" else 7,
            facecolor=BLUE,
            lw=0,
            alpha=0.85,
            zorder=4,
        )
        ax.scatter(
            *X["after"].T,
            s=3.5 if key == "out" else 7,
            color=PINK_D if key == "out" else PINK,
            lw=0,
            alpha=0.9,
            zorder=5,
        )
        if key == "in":
            ax.scatter(
                0,
                0,
                marker="*",
                s=48,
                color=PINK_D,
                edgecolor="white",
                lw=0.6,
                zorder=7,
            )
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        for k, side in sets:
            margin(
                ax,
                side,
                [
                    (X["before"][:, k], BLUE),
                    (X["icl"][:, k], S.FAINT),
                    (X["after"][:, k], PINK),
                ],
                bw=0.35,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        frame(ax)
        title(ax, "bc"[key == "out"], name)

    lim = (-0.05, 1.30)
    d.set_xlim(*lim)
    d.set_ylim(0, 1.25)
    t = np.linspace(0, np.pi, 200)
    for r in (0.25, 0.5, 0.75, 1.0, 1.25):
        d.plot(1 + r * np.cos(t), r * np.sin(t), color="#C6D1DF", lw=0.45, zorder=1)
    for k, col, dark in (("to", BLUE, BLUE_D), ("full", PINK, PINK_D)):
        x, y = A[f"plane_{k}"][:, 0], A[f"plane_{k}"][:, 1]
        dots(d, x, y, col, s=1.3, alpha=0.3)
        terrain(
            d,
            x,
            y,
            dark,
            (*lim, 0, 1.25),
            masses=(0.2, 0.45, 0.7, 0.9),
            lw=0.5,
            zorder=4,
        )
        d.scatter(
            np.median(x),
            np.median(y),
            marker="D",
            s=20,
            color=dark,
            edgecolor="white",
            lw=0.8,
            zorder=8,
        )
    d.scatter(
        1, 0, s=22, facecolor="white", edgecolor=S.INK, lw=0.9, zorder=9, clip_on=False
    )
    d.scatter(
        0, 0, s=22, facecolor=BLUE_L, edgecolor="white", lw=0.6, zorder=9, clip_on=False
    )
    d.text(
        0.03,
        0.09,
        "Zero-shot",
        fontsize=5.6,
        color=S.SUBINK,
        ha="left",
        zorder=7,
        bbox=dict(fc="white", ec="none", pad=0.6),
    )
    d.text(
        1.18,
        0.09,
        "ICL-4",
        fontsize=5.6,
        color=S.SUBINK,
        ha="center",
        zorder=7,
        bbox=dict(fc="white", ec="none", pad=0.6),
    )
    for k, side in sets:
        margin(d, side, [(A["plane_to"][:, k], BLUE), (A["plane_full"][:, k], PINK)])
    d.set_xticks([0, 0.5, 1])
    d.set_yticks([0, 0.5, 1])
    d.set_xlabel("Progress toward ICL-4")
    d.set_ylabel("Sideways drift")
    title(d, "d", "Progress and drift")
    items = [
        ("Task Operator", "o", 3.6, BLUE, "none"),
        ("CASS", "o", 3.6, PINK, "none"),
        ("ICL-4", "o", 3.6, "white", S.SUBINK),
        ("Skill reference", "*", 6, PINK_D, "none"),
    ]
    hs = [
        Line2D([], [], marker=m, ls="", ms=ms, mfc=fc, mec=ec, mew=0.8, label=lab)
        for lab, m, ms, fc, ec in items
    ]
    fig.legend(
        handles=hs,
        loc="lower center",
        ncol=4,
        fontsize=5.8,
        handletextpad=0.15,
        columnspacing=1.8,
        borderpad=0,
        bbox_to_anchor=(0.64, 0.0),
    )
    S.save(fig, "states")


# ------------------------------------------------------------------ accuracy
def bars(ax, groups, series, width=0.2, fmt=None):
    n = len(series)
    for i, (vals, col, edge) in enumerate(series):
        x = np.arange(len(groups)) + (i - (n - 1) / 2) * width
        ax.bar(x, vals, width * 0.86, color=col, edgecolor=edge, lw=0.6, zorder=3)
        if fmt:
            for xx, v in zip(x, vals):
                ax.text(
                    xx,
                    v + 0.012,
                    fmt.format(v).lstrip("0"),
                    ha="center",
                    va="bottom",
                    fontsize=4.6,
                    color=S.SUBINK,
                )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y")


def fig_results():
    fig, (a, b) = row(COL, 2, 0.32, 0.06, 0.50, 0.19, 0.40)
    d = (
        scores_by_model("llama")
        .groupby(["suite", "task"])[["chain", "to", "adaptive", "icl4"]]
        .mean()
    )
    M = {k: d[k].to_dict() for k in d}
    keys = list(M["chain"])
    x = np.array([M["to"][k] for k in keys])
    y = np.array([M["chain"][k] for k in keys])
    a.set_xlim(-0.03, 1.03)
    a.set_ylim(-0.03, 1.03)
    a.plot([0, 1], [0, 1], color=S.SUBINK, lw=0.6, ls=(0, (4, 2)), zorder=1)
    for g in (0.1, 0.2):
        a.plot([0, 1 - g], [g, 1], color="#D5DDE8", lw=0.45, zorder=1)
        a.plot([g, 1], [0, 1 - g], color="#D5DDE8", lw=0.45, zorder=1)
    up, down = y > x + 1e-9, y < x - 1e-9
    tie = ~(up | down)
    size = 7 + 16 * np.sqrt(np.abs(y - x) / 0.2)
    a.scatter(
        x[up],
        y[up],
        s=size[up],
        color=PINK,
        alpha=0.75,
        lw=0.4,
        edgecolor="white",
        zorder=4,
    )
    a.scatter(
        x[down],
        y[down],
        s=size[down],
        color=BLUE,
        alpha=0.75,
        lw=0.4,
        edgecolor="white",
        zorder=3,
    )
    a.scatter(
        x[tie], y[tie], s=size[tie], color=S.FAINT, lw=0.4, edgecolor="white", zorder=5
    )
    a.set_xlabel("Accuracy, TO")
    a.set_ylabel("Accuracy, CASS")
    a.set_xticks([0, 0.5, 1])
    a.set_yticks([0, 0.5, 1])
    handles(
        a,
        [
            ("CASS higher", "o", 3.8, PINK, "none"),
            ("TO higher", "o", 3.8, BLUE, "none"),
            ("Tie", "o", 3.8, S.FAINT, "none"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.42, -0.23),
        ncol=3,
        columnspacing=0.3,
        fontsize=5.3,
    )
    print(
        "results: above/below/tie",
        up.sum(),
        down.sum(),
        tie.sum(),
        "mean",
        (y - x).mean(),
    )
    title(a, "a", "Each task")

    def mean(k, s):
        return np.mean([v for (su, _), v in M[k].items() if su == s])

    series = [
        ([mean(k, s) for s, _ in SUITES], c, e)
        for k, c, e in (
            ("to", "white", BLUE),
            ("adaptive", BLUE_L, "none"),
            ("chain", PINK, "none"),
            ("icl4", "white", S.SUBINK),
        )
    ]
    bars(b, ["LOTO", "Novel", "Comp."], series, 0.21)
    b.set_ylim(0, 1)
    b.set_yticks([0, 0.5, 1])
    b.set_ylabel("Accuracy")
    title(b, "b", "Suite means")
    handles(
        b,
        [
            ("TO", "s", 4, "white", BLUE),
            ("Direct", "s", 4, BLUE_L, "none"),
            ("CASS", "s", 4, PINK, "none"),
            ("ICL-4", "s", 4, "white", S.SUBINK),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=4,
        columnspacing=0.3,
        fontsize=5.3,
    )
    S.save(fig, "results")


# ------------------------------------------------------------------ compounds
def fig_compound():
    fig, (a, b) = row(COL, 2, 0.05, 0.05, 0.40, 0.19, 0.16)
    h = np.sqrt(3) / 2
    V = dict(base=np.array([0, 0]), modifier=np.array([1, 0]), other=np.array([0.5, h]))

    def xy(r):
        return sum(r[k] * V[k] for k in V)

    a.set_xlim(-0.03, 1.17)
    a.set_ylim(-0.2, 1.0)
    a.axis("off")
    for g in (0.25, 0.5, 0.75):
        for p, q, s in (
            ("base", "modifier", "other"),
            ("modifier", "other", "base"),
            ("other", "base", "modifier"),
        ):
            e0, e1 = g * V[s] + (1 - g) * V[p], g * V[s] + (1 - g) * V[q]
            a.plot(*zip(e0, e1), color="#DCE4EE", lw=0.5, zorder=1)
    a.plot(
        *zip(V["base"], V["modifier"], V["other"], V["base"]),
        color=S.SUBINK,
        lw=0.8,
        zorder=2,
    )
    # Right edge: share of other skills, runs below and above 0.5 accuracy.
    pts = np.array([xy(r) for r in J["recipes"]])
    good = np.array([r["acc"] >= 0.5 for r in J["recipes"]])
    print("recipes: solved", good.sum(), "failed", (~good).sum())
    g = np.linspace(0, 1, 200)
    for p, q in (("modifier", "other"),):
        along = V[q] - V[p]
        out = np.array([along[1], -along[0]])
        dens = []
        for sel in (~good, good):
            v = np.array([r[q] for r in J["recipes"]])[sel]
            # Reflect at 0 and 1 so the ridge keeps its mass inside the edge.
            k = gaussian_kde(
                np.concatenate([v, -v, 2 - v]),
                0.07 / np.std(np.concatenate([v, -v, 2 - v]), ddof=1),
            )
            dens.append(k(g))
        for d, col in zip(dens, (BLUE, PINK)):
            foot = V[p] + g[:, None] * along + 0.035 * out
            ridge = foot + 0.125 * (d / np.max(dens))[:, None] * out
            a.add_patch(
                plt.Polygon(
                    np.r_[foot, ridge[::-1]], fc=col, alpha=0.22, lw=0, zorder=1
                )
            )
            a.plot(*ridge.T, color=col, lw=0.7, zorder=1)
    for v in (0.25, 0.5, 0.75):
        x, y = v * V["other"]
        a.text(
            x - 0.025,
            y + 0.01,
            f"{v:.0%}",
            ha="right",
            va="center",
            fontsize=4.8,
            color=S.SUBINK,
        )
    for sel, col in ((~good, BLUE_D), (good, PINK_D)):
        a.scatter(
            *pts[sel].mean(0),
            marker="D",
            s=20,
            color=col,
            edgecolor="white",
            lw=0.7,
            zorder=7,
        )
        print(
            "recipe mean, other share",
            np.mean([r["other"] for r, k in zip(J["recipes"], sel) if k]).round(3),
        )
    groups = defaultdict(list)
    for r in J["recipes"]:
        groups[r["task"]].append(r)
    P = np.array([np.mean([xy(r) for r in rs], 0) for rs in groups.values()])
    sc = a.scatter(
        *P.T,
        c=[np.mean([r["acc"] for r in rs]) for rs in groups.values()],
        cmap=DIVERGE,
        vmin=0,
        vmax=1,
        s=30,
        edgecolor="white",
        lw=0.7,
        zorder=5,
        clip_on=False,
    )
    a.text(0, -0.04, "Base skill", ha="left", va="top", fontsize=5.8)
    a.text(1, -0.04, "Modifier skill", ha="right", va="top", fontsize=5.8)
    a.text(0.5, h + 0.045, "Other skills", ha="center", va="bottom", fontsize=5.8)
    cax = a.inset_axes([0.25, -0.03, 0.5, 0.03])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=5.2, pad=1)
    cb.set_label("Accuracy", fontsize=5.6, labelpad=0.5)
    title(a, "a", "Where the code goes")
    w = np.array([r["other"] for r in J["recipes"]])
    acc = np.array([r["acc"] for r in J["recipes"]])
    print("compound: corr(other share, acc)", np.corrcoef(w, acc)[0, 1])

    # Hit proportions by task. For each partial library, retain all 11 constituents.
    blocks = []
    for r in json.loads((HERE / "paper_layers.json").read_text())["results"]:
        if len(r["layers"]) != 2:
            continue
        subset = pd.DataFrame(
            r["records"], columns=["task", "draw", "size", "both", "final"]
        )
        blocks.append(subset.assign(entries=r["N"]))
    hit = pd.concat(blocks).groupby(["task", "entries"])[["final", "both"]].mean()
    looks = (("final", BLUE, BLUE_D, BLUE_L), ("both", PINK, PINK_D, PINK_L))
    pos = b.get_position()
    b.remove()
    b = fig.add_axes(pos, projection="polar")
    b.set_theta_zero_location("N")
    b.set_theta_direction(-1)
    hole, gap = 0.28, 1.3
    step = 2 * np.pi / (20 + 2 * gap)
    th = np.linspace(0, 2 * np.pi, 361)
    for v in (0, 0.5, 1):
        b.plot(
            th,
            np.full(361, hole + v),
            color="#DCE4EE" if v else S.FAINT,
            lw=0.5,
            zorder=1,
        )
    start = step * (gap + 1) / 2
    for suite, col, dark, light in looks:
        Y = hit[suite].unstack()[[11, 16, 24, 32]].values
        assert Y.shape == (10, 4)
        kept = Y[:, 3]
        order = np.argsort(-Y[:, 0])
        Y, kept = Y[order], kept[order]
        ang = start + step * np.arange(len(Y))
        wide = step * 0.8
        b.bar(ang, Y[:, 0], width=wide, bottom=hole, color=light, lw=0, zorder=2)
        for k, (off, c) in enumerate(((-0.27, "white"), (0, col), (0.27, dark))):
            b.scatter(
                ang + off * wide,
                hole + Y[:, k + 1],
                s=4.6,
                color=c,
                edgecolor=dark,
                lw=0.4,
                zorder=4,
            )
        arc = np.linspace(ang[0] - wide / 2, ang[-1] + wide / 2, 200)
        b.plot(
            arc,
            np.full(200, hole + Y[:, 0].mean()),
            color=dark,
            lw=0.8,
            ls=(0, (3, 1.5)),
            zorder=3,
        )
        b.bar(ang, 0.1, width=wide, bottom=hole + 1.09, color="#E9EEF5", lw=0, zorder=2)
        b.bar(
            ang - wide / 2,
            0.1,
            width=wide * kept,
            bottom=hole + 1.09,
            align="edge",
            color=col,
            lw=0,
            zorder=3,
        )
        start = ang[-1] + step * (1 + gap)
        print(
            "scale",
            suite,
            Y.mean(0).round(3),
            "max move",
            abs(Y[:, 3] - Y[:, 0]).max().round(3),
            "full coverage",
            kept.mean().round(3),
            kept.min().round(2),
            kept.max().round(2),
        )
    for v in (0.5, 1):
        b.text(
            0,
            hole + v,
            f"{v:.1f}",
            ha="center",
            va="center",
            fontsize=4.8,
            color=S.SUBINK,
            zorder=6,
            bbox=dict(fc="white", ec="none", pad=0.4),
        )
    b.set_ylim(0, hole + 1.2)
    b.axis("off")

    def dot(c, lab):
        return Line2D(
            [], [], marker="o", ls="", ms=2.7, mfc=c, mec=S.SUBINK, mew=0.5, label=lab
        )

    def sq(c, lab):
        return Line2D([], [], marker="s", ls="", ms=4, mfc=c, mec="none", label=lab)

    top = b.legend(
        handles=[
            sq(BLUE_L, "Final"),
            sq(PINK_L, "Both"),
            Line2D([], [], color=S.SUBINK, lw=0.8, ls=(0, (3, 1.5)), label="11 mean"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
        fontsize=5.4,
        handletextpad=0.25,
        handlelength=1.3,
        columnspacing=0.8,
        borderpad=0,
    )
    b.add_artist(top)
    b.legend(
        handles=[dot("white", "16"), dot(S.FAINT, "24"), dot(S.SUBINK, "32 skills")],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.085),
        ncol=3,
        fontsize=5.4,
        handletextpad=0.1,
        columnspacing=0.8,
        borderpad=0,
    )
    title(b, "b", "Growing the library")
    S.save(fig, "compound")


# ------------------------------------------------------------------ other models
def fig_models():
    names = ["Llama\n3.1-8B", "Llama\n3.2-3B", "Qwen3\n4B"]
    dfs = [scores_by_model(k) for k in ("llama", "small", "qwen")]
    index = ["suite", "task", "seed", "n"]
    for d in dfs:
        assert (len(d), d.n.sum()) == (135, 6648)
        assert (
            d[index]
            .sort_values(index)
            .reset_index(drop=True)
            .equals(dfs[0][index].sort_values(index).reset_index(drop=True))
        )
    fig, (a, b) = row(COL, 2, 0.32, 0.03, 0.40, 0.19, 0.24)
    methods = [
        ("to", "Task Operator", "white", BLUE),
        ("adaptive", "Direct", BLUE_L, "none"),
        ("chain", "CASS", PINK, "none"),
        ("icl4", "ICL-4", "white", S.SUBINK),
    ]
    for ax, letter, heading, group in [
        (a, "a", "All 45 tasks", None),
        (b, "b", "Compound10", "compound"),
    ]:
        subsets = [d if group is None else d[d.suite == group] for d in dfs]
        keys = [m[0] for m in methods]
        means = [d.groupby("task")[keys].mean().mean() for d in subsets]
        values = [([d[k] for d in means], fill, edge) for k, _, fill, edge in methods]
        width = 0.213
        bars(ax, names, values, width=width)
        for i, (scores, _, _) in enumerate(values):
            for j, v in enumerate(scores):
                ax.text(
                    j + (i - 1.5) * width,
                    v - 0.025,
                    f"{v * 100:.1f}",
                    rotation=90,
                    ha="center",
                    va="top",
                    fontsize=5.05,
                    color="#203550",
                    zorder=4,
                )
        ax.set_ylim(0, 0.82)
        ax.set_xlim(-0.50, 2.50)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "20", "40", "60", "80"])
        ax.tick_params(axis="x", labelsize=5.6)
        ax.grid(axis="y", color=S.GRID, lw=0.4)
        title(ax, letter, heading)
    a.set_ylabel("Accuracy (%)")
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="s",
                ls="",
                ms=4.9,
                mfc=fill,
                mec=edge,
                mew=0.65,
                label=label,
            )
            for _, label, fill, edge in methods
        ],
        loc="lower center",
        ncol=4,
        fontsize=6.0,
        handletextpad=0.04,
        columnspacing=1.25,
        borderpad=0,
        bbox_to_anchor=(0.51, 0.0),
    )
    S.save(fig, "models")


def fig_ablation():
    d = pd.concat([pd.read_csv(HERE / f"chain_{s}.csv") for s in ("test", "fresh")])
    keys = [k for k in ab if k != "guard_skill"]
    f, ax = plt.subplots(figsize=(2.31, 1.88))
    Y = np.arange(len(keys))
    for j, (suite, name) in enumerate(SUITES):
        u = d[d.suite == suite]
        changes = [(u[k] - u.guard_skill).mean() for k in keys]
        ax.barh(
            Y + (j - 1) * 0.24,
            changes,
            height=0.215,
            lw=0.6,
            color=S.tint(S.SUITE[suite], 0.51),
            edgecolor=S.SUITE_DARK[suite],
            label=name,
            zorder=3,
        )
    ax.axvline(0, c=S.SUBINK, lw=0.7, zorder=4)
    ax.set(
        yticks=Y,
        yticklabels=[ab[k] for k in keys],
        xlabel="Accuracy difference from CASS",
    )
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.legend(
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.03, 1),
        fontsize=5.5,
        handlelength=1.1,
        handletextpad=0.25,
        columnspacing=0.6,
    )
    S.save(f, "ablation")


if __name__ == "__main__":
    for func, k, name in [
        (fig_skills, 2, "skills"),
        (fig_results, 3, "results"),
        (fig_states, 4, "states"),
        (fig_models, 5, "models"),
        (fig_ablation, 6, "ablation"),
        (fig_compound, 7, "compound"),
    ]:
        func()
        dst = (
            ROOT
            / "figures"
            / dict(
                skills="fig2_skills.png",
                results="fig3_results.png",
                compound="fig4_compound.png",
                states="fig5_hidden_states.png",
                models="figA_cross_model.png",
                ablation="figA_ablation_intervals.png",
            )[name]
        )
        shutil.copyfile(S.OUT / (name + ".png"), dst)
