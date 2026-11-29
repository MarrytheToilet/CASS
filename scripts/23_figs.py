"""CASS paper figures (white panels, hidden-state views).

    python scripts/23_figs.py [overview atlas steering results ablation compound]

Inputs: optimization/2026-11-v2/cache/fig_cache.npz (scripts/22_fig_cache.py),
optimization/2026-11-v2/cache/hidden_trace/*.pt (server hidden_trace.py),
optimization/2026-09-27-night/*.jsonl.
"""
import json
import subprocess
import sys
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import *  # noqa: F401,F403,E402
import figstyle as S  # noqa: E402

sys.path.insert(0, str(S.ROOT / "src"))
from cass.tasks import TASK_REGISTRY  # noqa: E402
from cass.compound import COMPOUND_REGISTRY  # noqa: E402

NIGHT = S.ROOT / "optimization" / "2026-09-27-night"
CACHE = S.ROOT / "optimization" / "2026-11-v2" / "cache"
META = json.load(open(S.ROOT / "data" / "synthetic" / "_meta.json"))
S.setup()


def family(t):
    return TASK_REGISTRY[t][1] if t in TASK_REGISTRY else META.get(t, "linguistic")


def load_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def task_means(rows, config, key="acc"):
    acc, suite = defaultdict(list), {}
    for r in rows:
        if r["config"] == config:
            acc[r["task"]].append(r[key])
            suite[r["task"]] = r["suite"]
    return {t: (suite[t], float(np.mean(v))) for t, v in acc.items()}


def paired_boot(a, b, n=50000, seed=20260927):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


@cache
def confirmation_rows():
    return load_jsonl(NIGHT / "extension_confirm.jsonl")


# ------------------------------------------------------------ embedding
def embedding():
    path = CACHE / "fig_umap.npz"
    d = np.load(CACHE / "fig_cache.npz")
    if not path.exists():
        import umap
        from sklearn.decomposition import PCA
        X = d["vec"] / np.linalg.norm(d["vec"], axis=1, keepdims=True)
        k = d["kind"] == "known"
        fit = d["kind"] != "compound"
        X = X - X[k].mean(0)
        P = PCA(50, random_state=0).fit(X[fit])
        U = umap.UMAP(n_neighbors=20, min_dist=0.4, metric="cosine",
                      random_state=0).fit(P.transform(X[fit]))
        E = np.full((len(X), 2), np.nan)
        E[fit] = U.embedding_
        np.savez(path, E=E)
    return np.load(path)["E"], d


SHORT = {"country-capital": "country→capital", "english-french": "en→fr",
         "english-german": "en→de", "english-spanish": "en→es",
         "present-past": "present→past", "singular-plural": "singular→plural",
         "capitalize-first-letter": "cap. first", "next-item": "next item",
         "choose-first-of-list": "first of list", "word-length": "word length",
         "person-sport": "person→sport", "antonym": "antonym",
         "capitalize": "capitalize", "color-from-list": "color in list",
         "alphabetically-first": "alphabet. first",
         "lowercase-first-letter": "lower first"}


# ================================================================ atlas
def fig_atlas():
    E, d = embedding()
    task, kind = d["task"], d["kind"]
    known = kind == "known"
    em = kind != "compound"
    pad = 2.0
    ext = (E[em, 0].min() - pad, E[em, 0].max() + pad,
           E[em, 1].min() - pad, E[em, 1].max() + pad)
    cent = {t: E[task == t].mean(0) for t in np.unique(task[em])}

    fig = plt.figure(figsize=(7.05, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 0.95, 0.78], wspace=0.22,
                          left=0.012, right=0.955, bottom=0.14, top=0.9)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))

    # (a) known skills + novel tasks in one UMAP
    for t in TASK_REGISTRY:
        m = task == t
        S.cloud(a, E[m, 0], E[m, 1], S.FAM[family(t)], ext, masses=(0.6,),
                alpha=0.12, bw=0.5)
    for f in S.FAM:
        m = known & np.isin(task, [t for t in TASK_REGISTRY if family(t) == f])
        S.soft_scatter(a, E[m, 0], E[m, 1], S.FAM[f], size=4.5, alpha=0.85)
    novel = sorted({t for t, k in zip(task, kind) if k == "novel"})
    for t in novel:
        m = task == t
        a.scatter(E[m, 0], E[m, 1], s=3.0, color=S.FAM_DARK[family(t)],
                  alpha=0.6, lw=0, zorder=4)
        a.scatter(*cent[t], s=42, marker="*", color=S.FAM_DARK[family(t)],
                  edgecolor="white", lw=0.4, zorder=7)
    a.set_xlim(ext[:2]); a.set_ylim(ext[2:])
    S.place_labels(
        a, [(*cent[t], txt + " ★", dict(color=S.INK, size=5.2))
            for t, txt in [("capital-country", "capital→country"),
                           ("profession-workplace", "profession→place"),
                           ("number-plus-one", "n+1"),
                           ("verb-gerund", "verb→gerund")]]
        + [(*cent[t], SHORT.get(t, t), dict(color=S.FAM_DARK[family(t)]))
           for t in ("country-capital", "synonym", "english-french",
                     "singular-plural", "present-past", "color-from-list",
                     "person-sport", "capitalize", "word-length", "next-item",
                     "choose-first-of-list")],
        radii=(1.4, 2.0, 2.6, 3.2, 4.0, 5.0, 6.2, 7.5), n_ang=24)
    S.bare(a)
    hs = [Line2D([0], [0], marker="o", lw=0, ms=3.0, color=S.FAM[f],
                 label=f) for f in S.FAM]
    hs.append(Line2D([0], [0], marker="*", lw=0, ms=5.5, color=S.INK,
                     label="unseen task"))
    a.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.02),
             ncol=6, handletextpad=0.0, columnspacing=0.4, fontsize=5.1,
             handlelength=1.2)

    # (b) compound signatures in the plane of their two constituents
    Y = d["vec"] - d["vec"][known].mean(0)
    Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    mu = {t: Y[task == t].mean(0) for t in np.unique(task)}
    mu = {t: v / np.linalg.norm(v) for t, v in mu.items()}
    pts = {"A": [], "B": [], "C": []}
    cc = {}
    for c_, (pa, pb) in COMPOUND_REGISTRY.items():
        for key, src in (("A", pa), ("B", pb), ("C", c_)):
            G = Y[task == src]
            pts[key].append(np.c_[G @ mu[pa], G @ mu[pb]])
        cc[c_] = (pts["A"][-1].mean(0), pts["B"][-1].mean(0),
                  pts["C"][-1].mean(0))
    pts = {k: np.concatenate(v) for k, v in pts.items()}
    bext = (-0.35, 1.02, -0.35, 1.17)
    S.cloud(b, *pts["A"].T, S.SKY, bext, masses=(0.5, 0.85), alpha=0.35, bw=0.25)
    S.cloud(b, *pts["B"].T, S.ROSE, bext, masses=(0.5, 0.85), alpha=0.35, bw=0.25)
    for c_, (pa_, pb_, pc_) in cc.items():
        b.plot([pa_[0], pb_[0]], [pa_[1], pb_[1]], color=S.FAINT, lw=0.45,
               ls=(0, (1.5, 1.5)), zorder=2)
    S.soft_scatter(b, *pts["C"].T, S.LAV, size=2.4, alpha=0.6)
    for c_, (pa_, pb_, pc_) in cc.items():
        b.scatter(*pc_, s=18, marker="D", color=S.LAV_DARK, edgecolor="white",
                  lw=0.5, zorder=7)
    S.label(b, 0.78, -0.27, "base skill $A$", color=S.SKY_DARK, italic=False)
    S.label(b, -0.12, 0.93, "modifier $B$", color=S.ROSE_DARK, italic=False)
    b.set_xlim(bext[:2]); b.set_ylim(bext[2:])
    b.set_xlabel(r"cos to base-skill centroid $\mu_A$")
    b.set_ylabel(r"cos to modifier centroid $\mu_B$")
    b.set_xticks([0, 0.5, 1]); b.set_yticks([0, 0.5, 1])
    b.set_aspect("equal")
    hs = [Line2D([0], [0], marker="o", lw=0, ms=2.8, color=S.LAV,
                 label="compound demos"),
          Line2D([0], [0], marker="D", lw=0, ms=3.0, color=S.LAV_DARK,
                 label="compound mean"),
          Line2D([0], [0], color=S.FAINT, lw=0.6, ls=(0, (1.5, 1.5)),
                 label="$A$–$B$ mixture path")]
    b.legend(handles=hs, loc="upper right", handletextpad=0.1,
             borderaxespad=0.1, fontsize=5.4)

    # (c) separability ridgelines over depth
    layers = d["layers"]; M = d["margins"]; share = d["share"]
    show = [l for l in layers if l % 2 == 0]
    grid = np.linspace(-0.25, 0.45, 220)
    from scipy.stats import gaussian_kde
    step = 0.9
    for i, l in enumerate(show[::-1]):
        v = M[l - 1]
        dens = gaussian_kde(v, bw_method=0.25)(grid)
        dens = dens / dens.max() * 1.55
        y0 = i * step
        hot = l in (12, 16)
        col, dark = (S.ROSE, S.ROSE_DARK) if hot else (S.SKY, S.SKY_DARK)
        c.fill_between(grid, y0, y0 + dens, color=S.tint(col, 0.55),
                       alpha=0.85 if hot else 0.55, lw=0, zorder=10 - i * 0.1)
        c.plot(grid, y0 + dens, color=dark, lw=0.6, zorder=10 - i * 0.1 + 0.05)
        c.plot(grid, np.full_like(grid, y0), color="white", lw=0.8,
               zorder=10 - i * 0.1 + 0.04)
        c.text(-0.27, y0 + 0.05, f"L{l}", ha="right", va="bottom",
               fontsize=5.4, color=dark if hot else S.SUBINK)
        c.text(0.47, y0 + 0.05, f"{share[l - 1]:.2f}", ha="left",
               va="bottom", fontsize=5.0, color=dark if hot else S.SUBINK)
    c.axvline(0, color=S.FAINT, lw=0.5, ls=(0, (2, 2)), zorder=0)
    c.text(-0.33, len(show) * step + 1.0, "pink: injection\nlayers", ha="left",
           va="bottom", fontsize=5.0, color=S.ROSE_DARK, linespacing=0.9)
    c.text(0.47, len(show) * step + 1.0, "energy in\nshared dir.", ha="left",
           va="bottom", fontsize=5.0, color=S.SUBINK, linespacing=0.9)
    c.set_xlim(-0.35, 0.56)
    c.set_ylim(-0.3, len(show) * step + 1.9)
    c.set_yticks([])
    c.spines["left"].set_visible(False)
    c.set_xticks([-0.2, 0, 0.2, 0.4])
    c.set_xlabel("own-skill margin (cos)")

    S.badge(a, "a", "Skills form distinct clusters in layer-16 space", fig_y=0.93)
    S.badge(b, "b", "Compound tasks lie near their constituents", fig_y=0.93)
    S.badge(c, "c", "Skills separate past layer 8", fig_y=0.93)
    S.save(fig, "atlas")


def swarm(values, width=0.32, bins=18, seed=0):
    """Deterministic density-shaped jitter (lightweight beeswarm)."""
    v = np.asarray(values, float)
    h, e = np.histogram(v, bins=bins, range=(-0.001, 1.001))
    idx = np.clip(np.digitize(v, e) - 1, 0, bins - 1)
    off = np.zeros_like(v)
    hmax = max(h.max(), 1)
    for b_ in range(bins):
        m = np.where(idx == b_)[0]
        if len(m) == 0:
            continue
        span = width * np.sqrt(len(m) / hmax)
        off[m[np.argsort(v[m])]] = np.linspace(-span, span, len(m)) \
            if len(m) > 1 else 0
    return off


METHODS = [("zero", "Zero"), ("submitted", "Original"),
           ("dictionary_free", "DF"), ("combined", "CASS"),
           ("icl4", "ICL-4")]
M_COL = {"zero": S.FAINT, "submitted": "#9DB4CF", "dictionary_free": S.SKY,
         "combined": S.ROSE, "icl4": S.SKY_DARK}


def method_means():
    sig = load_jsonl(NIGHT / "signature_confirm.jsonl")
    out = {}
    for key, _ in METHODS:
        rows, cfg = (sig, "original") if key == "submitted" else (confirmation_rows(), key)
        out[key] = task_means(rows, cfg)
    return out


# ============================================================== results
SUITES = ("loto", "novel", "compound")
STAGES = [("zero", "zero-shot"), ("dictionary_free", "tuned\ndictionary-free"),
          ("combined_no_correction", "matched\n$z$-only"),
          ("combined", "CASS")]


def fig_results():
    means = method_means()
    for k in ("combined_no_correction", "icl1"):
        means[k] = task_means(confirmation_rows(), k)
    fig = plt.figure(figsize=(3.4, 3.25))
    a = fig.add_axes([0.12, 0.555, 0.81, 0.35])
    b = fig.add_axes([0.12, 0.075, 0.81, 0.27])

    # (a) range lollipops: zero-shot -> ICL-4 stem, CASS dot on it
    x0, gap, ticks = 0, 2.2, []
    for su in SUITES:
        tasks = sorted((t for t, (s, _) in means["combined"].items() if s == su),
                       key=lambda t: means["combined"][t][1])
        xs = x0 + np.arange(len(tasks))
        z = np.array([means["zero"][t][1] for t in tasks])
        c = np.array([means["combined"][t][1] for t in tasks])
        i4 = np.array([means["icl4"][t][1] for t in tasks])
        sb = np.array([means["submitted"][t][1] for t in tasks])
        for xi, lo, hi in zip(xs, z, i4):
            a.plot([xi, xi], [lo, hi], color=S.SKY, lw=1.6, alpha=0.35,
                   solid_capstyle="round", zorder=1)
        a.scatter(xs, i4, s=7, marker="_", color=S.SKY_DARK, lw=0.8, zorder=3)
        a.scatter(xs, sb, s=5, facecolor="white", edgecolor=S.FAINT, lw=0.5,
                  zorder=3)
        S.soft_scatter(a, xs, c, S.ROSE_DARK, size=9, alpha=0.9, zorder=5)
        a.plot([xs[0] - 0.4, xs[-1] + 0.4], [c.mean()] * 2, color=S.ROSE_DARK,
               lw=0.5, ls=(0, (2, 1.5)), zorder=2)
        a.text(xs[-1] + 0.5, c.mean(), f"{c.mean():.2f}", fontsize=5.0,
               color=S.ROSE_DARK, va="center")
        a.text(xs.mean(), -0.08, f"{S.SUITE_NAME[su]}", ha="center",
               va="top", fontsize=5.6, color=S.SUITE_DARK[su])
        ticks.append(xs)
        x0 = xs[-1] + 1 + gap
    a.set_xlim(-1, x0 - gap + 0.6); a.set_ylim(-0.04, 1.04)
    a.set_xticks([]); a.spines["bottom"].set_visible(False)
    a.set_yticks([0, 0.5, 1]); a.grid(axis="y", color=S.GRID, lw=0.5)
    a.set_ylabel("accuracy (3 seeds)")
    hs = [Line2D([0], [0], color=S.SKY, lw=2.2, alpha=0.5,
                 label="zero-shot → ICL-4 range"),
          Line2D([0], [0], marker="o", lw=0, ms=3.2, color=S.ROSE_DARK,
                 label="CASS (0 demos in prompt)"),
          Line2D([0], [0], marker="o", lw=0, ms=2.6, mfc="white",
                 mec=S.FAINT, label="original steering")]
    a.legend(handles=hs, loc="upper center", ncol=3, fontsize=4.9,
             handletextpad=0.2, columnspacing=0.9, borderaxespad=0.0,
             handlelength=1.3, bbox_to_anchor=(0.5, -0.17))

    # (b) component staircase per suite
    finals = []
    for su in SUITES:
        ys = [np.mean([v for s, v in means[k].values() if s == su])
              for k, _ in STAGES]
        xs = np.arange(len(STAGES))
        b.step(xs, ys, where="post", color=S.SUITE[su], lw=0.9, alpha=0.8)
        S.soft_scatter(b, xs, ys, S.SUITE_DARK[su], size=10, alpha=0.95,
                       zorder=5)
        i1 = np.mean([v for s, v in means["icl1"].values() if s == su])
        i4 = np.mean([v for s, v in means["icl4"].values() if s == su])
        xr = len(STAGES) - 0.35
        b.plot([xr, xr + 0.25], [i4, i4], color=S.SUITE_DARK[su], lw=0.8)
        b.plot([xr, xr + 0.25], [i1, i1], color=S.SUITE_DARK[su], lw=0.8,
               ls=(0, (1, 1)))
        finals.append((ys[-1], su))
    prev = -1
    for v, su in sorted(finals):
        yy = max(v, prev + 0.1)
        b.text(len(STAGES) - 1 + 0.12, yy, f"{v:.2f}", fontsize=5.0,
               color=S.SUITE_DARK[su], va="center")
        prev = yy
    b.legend(handles=[Line2D([0], [0], marker="o", lw=0.9, ms=2.6,
                             color=S.SUITE_DARK[su], label=S.SUITE_NAME[su])
                      for su in SUITES]
             + [Line2D([0], [0], color=S.SUBINK, lw=0.8, label="ICL-4 mean"),
                Line2D([0], [0], color=S.SUBINK, lw=0.8, ls=(0, (1, 1)),
                       label="ICL-1 mean")],
             loc="lower center", fontsize=4.9, handlelength=1.3, ncol=5,
             borderaxespad=0.0, bbox_to_anchor=(0.5, 1.02),
             columnspacing=0.9, handletextpad=0.3)
    b.set_xticks(range(len(STAGES)))
    b.set_xticklabels([n for _, n in STAGES], fontsize=4.9, linespacing=0.95)
    b.tick_params(axis="x", length=0)
    b.set_xlim(-0.55, len(STAGES) + 0.05); b.set_ylim(-0.04, 1.04)
    b.set_yticks([0, 0.5, 1]); b.grid(axis="y", color=S.GRID, lw=0.5)
    b.set_ylabel("suite mean")
    b.spines["bottom"].set_visible(False)
    S.badge(a, "a", "With no demos in the prompt, CASS closes\n"
            "most of the zero-shot→ICL-4 gap", fig_y=0.92, x=-0.12)
    S.badge(b, "b", "Accuracy with and without dictionary correction", fig_y=0.395, x=-0.12)
    S.save(fig, "results")


def fig_ablation():
    fig = plt.figure(figsize=(3.4, 1.75))
    f = fig.add_axes([0.40, 0.2, 0.57, 0.68])
    rank = load_jsonl(CACHE.parent / "llama_shared.jsonl")
    rerun = task_means(load_jsonl(CACHE.parent / "llama_e1.jsonl"), "v2")
    sig = load_jsonl(NIGHT / "signature_confirm.jsonl")
    confirm = task_means(confirmation_rows(), "combined")
    comps = [("ICL-4 (4 demos in prompt)", task_means(confirmation_rows(), "icl4"), confirm),
             ("ICL-1", task_means(confirmation_rows(), "icl1"), confirm),
             (r"shared rank $r_0{=}2$", task_means(rank, "shared_r2"), rerun),
             ("correction off", task_means(confirmation_rows(), "combined_no_correction"), confirm),
             (r"no shared removal ($r_0{=}0$)", task_means(rank, "shared_r0"), rerun),
             ("tuned dictionary-free", task_means(confirmation_rows(), "dictionary_free"), confirm),
             ("original steering", task_means(sig, "original"), confirm),
             ("zero-shot", task_means(confirmation_rows(), "zero"), confirm)]
    off = {"loto": -0.26, "novel": 0.0, "compound": 0.26}
    for i, (_, variant, reference) in enumerate(comps):
        for s in off:
            tasks = sorted(t for t, (suite, _) in reference.items() if suite == s)
            m, lo, hi = paired_boot([variant[t][1] for t in tasks],
                                    [reference[t][1] for t in tasks])
            y = i + off[s]
            f.barh(y, m, height=0.24, color=S.tint(S.SUITE[s], 0.7),
                   edgecolor=S.SUITE_DARK[s], lw=0.5, zorder=2)
            f.plot([lo, hi], [y, y], color=S.SUITE_DARK[s], lw=0.6, zorder=3,
                   solid_capstyle="butt")
    f.axvline(0, color=S.INK, lw=0.6, zorder=4)
    f.set_yticks(range(len(comps)))
    f.set_yticklabels([c[0] for c in comps], fontsize=5.4)
    f.tick_params(axis="y", length=0, pad=2)
    f.set_ylim(len(comps) - 0.55, -0.5)
    f.set_xticks([-0.6, -0.4, -0.2, 0, 0.2]); f.set_xlim(-0.72, 0.3)
    f.spines["left"].set_visible(False)
    f.grid(axis="x", color=S.GRID, lw=0.5)
    f.set_axisbelow(True)
    f.set_xlabel(r"$\Delta$ acc. vs. CASS (bar: mean; line: 95% CI)",
                 fontsize=5.6, labelpad=1.5)
    f.tick_params(axis="x", labelsize=5.4, pad=1.5)
    hs = [Patch(facecolor=S.tint(S.SUITE[s], 0.7), edgecolor=S.SUITE_DARK[s],
                lw=0.5, label=S.SUITE_NAME[s]) for s in off]
    f.legend(handles=hs, loc="lower right", ncol=3, handletextpad=0.3,
             borderaxespad=0.1, fontsize=5.3, columnspacing=0.8,
             handlelength=1.0, handleheight=0.8, bbox_to_anchor=(1.0, 1.0))
    S.save(fig, "ablation")


def bezier(ax, p0, p1, color, lw, alpha, ls="-", zorder=2):
    (x0, y0), (x1, y1) = p0, p1
    xm = (x0 + x1) / 2
    path = MPath([(x0, y0), (xm, y0), (xm, y1), (x1, y1)],
                 [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
    ax.add_patch(PathPatch(path, fc="none", ec=color, lw=lw, alpha=alpha,
                           ls=ls, capstyle="round", zorder=zorder))


CSHORT = {"capitalize": "capitalize", "capitalize-first-letter": "cap. first letter",
          "capitalize-last-letter": "cap. last letter",
          "lowercase-first-letter": "lower first letter",
          "next-capital-letter": "next capital letter"}


def cname(c):
    a_, b_ = COMPOUND_REGISTRY[c]
    return f"{a_} + {CSHORT.get(b_, b_)}"


# ============================================================= compound
def fig_compound():
    rows = [r for r in confirmation_rows() if r["config"] == "combined" and r["suite"] == "compound"]
    comp = list(COMPOUND_REGISTRY)
    cnt = {c: Counter() for c in comp}
    acc = defaultdict(list)
    for r in rows:
        cnt[r["task"]].update(r["support"])
        acc[r["task"]].append(r["acc"])
    tot = Counter()
    for c in comp:
        tot.update(cnt[c])
    truth_all = {t for c in comp for t in COMPOUND_REGISTRY[c]}
    OTHER = "other"
    rare = {t for t in tot if tot[t] <= 2 and t not in truth_all}
    for c in comp:
        k = sum(cnt[c].pop(t) for t in list(cnt[c]) if t in rare)
        if k:
            cnt[c][OTHER] = k
    n_rare = len(rare)
    tot = Counter()
    for c in comp:
        tot.update(cnt[c])
    fam_order = list(S.FAM)
    atoms = sorted((t for t in tot if t != OTHER),
                   key=lambda a_: (fam_order.index(family(a_)), -tot[a_]))
    atoms.append(OTHER)
    comp = sorted(comp, key=lambda c: -np.mean(acc[c]))

    sc = [r for r in load_jsonl(NIGHT / "scale_context.jsonl")
          if r["config"].endswith("_full")]
    sizes = sorted({r["size"] for r in sc})
    A, R = defaultdict(list), defaultdict(list)
    for r in sc:
        A[(r["suite"], r["task"], r["size"])].append(r["acc"])
        if r.get("constituent_recall") is not None:
            R[(r["task"], r["size"])].append(r["constituent_recall"])

    fig = plt.figure(figsize=(7.05, 2.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.55, 1], wspace=0.08,
                          left=0.035, right=0.995, bottom=0.15, top=0.88)
    a = fig.add_subplot(gs[0])
    yl = np.linspace(1, 0, len(comp))
    yr = np.linspace(1.02, -0.02, len(atoms))
    pl = {c: (0.0, y) for c, y in zip(comp, yl)}
    pr = {t: (1.0, y) for t, y in zip(atoms, yr)}
    hit = miss = 0
    for c in comp:
        truth = set(COMPOUND_REGISTRY[c])
        for t, k in cnt[c].items():
            true = t in truth
            hit += true * k
            miss += (not true) * k
            bezier(a, pl[c], pr[t], S.ROSE if true else S.SKY,
                   lw=0.5 + 0.75 * k, alpha=0.75 if true else 0.38,
                   zorder=3 if true else 2)
        for t in truth - set(cnt[c]):
            if t in pr:
                bezier(a, pl[c], pr[t], S.ROSE_DARK, lw=0.5, alpha=0.7,
                       ls=(0, (1.5, 1.5)), zorder=3)
    # recall-vs-bank-size bubbles, one row per compound task
    rx = -0.1 - 0.075 * np.arange(len(sizes))[::-1]
    for c in comp:
        x, y = pl[c]
        a.scatter(x, y, s=20, marker="D", color=S.LAV, edgecolor="white",
                  lw=0.5, zorder=6)
        for xi, z in zip(rx, sizes):
            rc = np.mean(R[(c, z)])
            a.scatter(xi, y, s=34, facecolor="none", edgecolor=S.GRID,
                      lw=0.5, zorder=4)
            if rc > 0:
                a.scatter(xi, y, s=34 * rc, color=S.ROSE_DARK if rc >= 1
                          else S.ROSE, lw=0, zorder=5)
        a.text(rx[0] - 0.07, y, f"{np.mean(acc[c]):.2f}", ha="right",
               va="center", fontsize=5.0, color=S.SUBINK)
        a.text(rx[0] - 0.19, y, cname(c), ha="right", va="center",
               fontsize=5.4)
    yh = 1.075
    a.text(rx[0] - 0.07, yh, "acc.", ha="right", va="center", fontsize=5.0,
           color=S.SUBINK, style="italic")
    for xi, z in zip(rx, sizes):
        a.text(xi, yh, str(z), ha="center", va="center", fontsize=4.6,
               color=S.SUBINK)
    a.text(rx.mean(), yh + 0.095, r"recall at $|\mathcal{D}|$", ha="center",
           va="center", fontsize=4.8, color=S.SUBINK, style="italic")
    for t in atoms:
        x, y = pr[t]
        col = S.SUBINK if t == OTHER else S.FAM_DARK[family(t)]
        a.scatter(x, y, s=6 + 3.0 * tot[t], color="white",
                  edgecolor=col, lw=0.8, zorder=6)
        a.text(x + 0.035, y, f"{n_rare} other skills (≤2×)" if t == OTHER
               else t, ha="left", va="center", fontsize=5.1, color=col)
    a.set_xlim(-1.08, 1.47); a.set_ylim(-0.08, 1.2)
    S.bare(a)
    hs = [Line2D([0], [0], color=S.ROSE, lw=1.6, label="true constituent selected"),
          Line2D([0], [0], color=S.SKY, lw=1.6, alpha=0.6, label="other skill selected"),
          Line2D([0], [0], color=S.ROSE_DARK, lw=0.6, ls=(0, (1.5, 1.5)),
                 label="constituent missed"),
          Line2D([0], [0], marker="o", lw=0, ms=3.6, color=S.ROSE,
                 label="bubble area = constituent recall (ring = 1)")]
    a.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 0.0),
             ncol=4, handlelength=1.6, columnspacing=1.0, fontsize=5.3)
    print(f"  constituent share among selected atoms: {hit/(hit+miss):.3f}")

    # (b) parity: accuracy with the smallest vs. the largest bank
    b = fig.add_subplot(gs[1])
    b.plot([0, 1], [0, 1], color=S.FAINT, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
    b.text(0.03, 0.6, "dashed: no change", ha="left", va="top",
           fontsize=4.8, color=S.SUBINK)
    for su, mk in (("novel", "o"), ("compound", "D")):
        ts = sorted({t for s_, t, _ in A if s_ == su})
        Y = np.array([[np.mean(A[(su, t, z)]) for z in sizes] for t in ts])
        for (lo, hi), x0 in zip(np.c_[Y.min(1), Y.max(1)], Y[:, 0]):
            b.plot([x0, x0], [lo, hi], color=S.SUITE[su], lw=0.7, alpha=0.8,
                   zorder=2)
        b.scatter(Y[:, 0], Y[:, -1], s=13 if mk == "o" else 10, marker=mk,
                  color=S.SUITE_DARK[su], edgecolor="white", lw=0.4,
                  zorder=5, label=f"{S.SUITE_NAME[su]}  "
                  f"Δ={np.mean(Y[:, -1] - Y[:, 0]):+.2f}")
    b.set_xlim(-0.03, 1.03); b.set_ylim(-0.03, 1.03); b.set_aspect("equal")
    b.set_xticks([0, 0.5, 1]); b.set_yticks([0, 0.5, 1])
    b.set_xlabel(rf"accuracy, $|\mathcal{{D}}|={sizes[0]}$")
    b.set_ylabel(rf"accuracy, $|\mathcal{{D}}|={sizes[-1]}$", labelpad=1)
    b.legend(loc="upper left", fontsize=5.0, handletextpad=0.1,
             borderaxespad=0.1, bbox_to_anchor=(-0.02, 1.02))
    b.text(0.98, 0.03, "bar: range over\n32 / 64 / 128 / 256", ha="right",
           va="bottom", fontsize=4.6, color=S.SUBINK, transform=b.transAxes)
    S.badge(a, "a", "CASS recovers most constituent skills of each compound task", fig_y=0.95,
            x=0.02)
    S.badge(b, "b", "Bank size barely matters", fig_y=0.95, x=-0.25)
    S.save(fig, "compound")


TRACE_LAYERS = (16, 20, 24, 28, 31)


def trace_stats():
    """Summaries of the last-token prefill states (25 novel/compound tasks)."""
    path = CACHE / "fig_trace.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    import torch
    files = sorted(p for p in (CACHE / "hidden_trace").glob("*.pt"))
    blobs = {p.stem: torch.load(p) for p in files}
    names = sorted(blobs)
    suites = np.array([blobs[n]["suite"] for n in names])
    ms = ["zero", "submitted", "dict_free", "v2_no_corr", "v2", "icl1", "icl4"]
    get = lambda m, L: {n: blobs[n]["states"][m][L].float().numpy() for n in names}
    out = {"names": np.array(names), "suites": suites, "methods": np.array(ms)}
    # (a) plane spanned by the ICL-4 task means at L24
    L = 24
    st = {m: get(m, L) for m in ("zero", "submitted", "v2", "icl4")}
    mu = np.stack([st["icl4"][n].mean(0) for n in names]); g = mu.mean(0)
    P = np.linalg.svd(mu - g, full_matrices=False)[2][:2].T
    for m in st:
        out[f"pts_{m}"] = np.concatenate([(st[m][n] - g) @ P for n in names])
    out["pts_task"] = np.concatenate([np.full(len(st["zero"][n]), k)
                                      for k, n in enumerate(names)])
    # (b) progress along each task's zero -> ICL-4 shift (L24)
    prog = {}
    for m in ("submitted", "dict_free", "v2_no_corr", "v2", "icl1"):
        x = get(m, L) if m not in st else st[m]
        prog[m] = []
        for n in names:
            z0, t = st["zero"][n].mean(0), st["icl4"][n].mean(0)
            d = t - z0
            prog[m].append((x[n].mean(0) - z0) @ d / (d @ d))
        out[f"prog_{m}"] = np.array(prog[m])
    # (c) cosine between task-specific shifts (grand mean removed) per layer
    align = np.zeros((len(ms), len(TRACE_LAYERS)))
    for j, L in enumerate(TRACE_LAYERS):
        X = {m: get(m, L) for m in ms}
        G = {m: np.mean([X[m][n].mean(0) for n in names], 0) for m in ms}
        for i, m in enumerate(ms):
            if m == "zero":
                continue
            v = []
            for n in names:
                z0 = X["zero"][n].mean(0) - G["zero"]
                dx = X[m][n].mean(0) - G[m] - z0
                dt = X["icl4"][n].mean(0) - G["icl4"] - z0
                v.append(dx @ dt / np.linalg.norm(dx) / np.linalg.norm(dt))
            align[i, j] = np.median(v)
    out["align"] = align
    np.savez(path, **out)
    return out


def fig_steering():
    T = trace_stats()
    names, suites = list(T["names"]), T["suites"]
    fig = plt.figure(figsize=(3.4, 2.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.32,
                          left=0.0, right=0.98, bottom=0.18, top=0.8)
    FIG_Y = 0.84

    # (a) zero-shot mass -> CASS -> per-task ICL-4 positions (L24 plane)
    ax = fig.add_subplot(gs[0]); S.bare(ax)
    Z, V, I = (T[f"pts_{m}"] for m in ("zero", "v2", "icl4"))
    tid = T["pts_task"]
    allp = np.concatenate([Z, I, V])
    lo, hi = np.percentile(allp, 1, 0), np.percentile(allp, 99, 0)
    pad = 0.06 * (hi - lo)
    ext = (lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1])
    S.cloud(ax, Z[:, 0], Z[:, 1], S.SKY, ext, masses=(0.5, 0.9), alpha=0.3,
            bw=0.35)
    for k in range(len(names)):
        sel = tid == k
        z0, v, t = (A_[sel].mean(0) for A_ in (Z, V, I))
        S.comet(ax, z0, v, c0=S.SKY_DARK, c1=S.ROSE_DARK, lw=(0.1, 0.7),
                alpha=(0.0, 0.55), bend=0.12)
        ax.scatter(*t, s=11, facecolor="white", edgecolor=S.FAINT, lw=0.6,
                   zorder=6)
        ax.scatter(*v, s=8, color=S.ROSE_DARK, edgecolors="white",
                   linewidths=0.35, zorder=7)
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
    S.badge(ax, "a", "CASS moves zero-shot states\ntoward ICL-4", fig_y=FIG_Y)
    hand = [Line2D([], [], marker="o", ls="", ms=3.2, color=S.SKY,
                   label="zero-shot"),
            Line2D([], [], marker="o", ls="", ms=3.2, color=S.ROSE_DARK,
                   mec="white", label="CASS"),
            Line2D([], [], marker="o", ls="", ms=3.2, mfc="white",
                   mec=S.FAINT, label="ICL-4")]
    ax.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, 0.0),
              ncol=3, fontsize=5.0, frameon=False, handletextpad=0.1,
              columnspacing=0.7)

    # (b) per-task progress along the zero -> ICL-4 shift
    bx = fig.add_subplot(gs[1])
    x, y = T["prog_submitted"], T["prog_v2"]
    bx.plot([-0.1, 1.05], [-0.1, 1.05], color=S.FAINT, lw=0.5, ls="--",
            zorder=1)
    for s_ in ("novel", "compound"):
        m = suites == s_
        S.soft_scatter(bx, x[m], y[m], S.SUITE_DARK[s_], size=9, alpha=0.85,
                       marker="D" if s_ == "novel" else "s",
                       label=S.SUITE_NAME[s_])
    bx.set_xlim(-0.1, 1.05); bx.set_ylim(-0.1, 1.05)
    bx.set_xticks([0, 0.5, 1]); bx.set_yticks([0, 0.5, 1])
    bx.set_xlabel("progress, original steering")
    bx.set_ylabel("progress, CASS", labelpad=1)
    bx.text(0.98, 0.03, f"median {np.median(y):.2f} vs {np.median(x):.2f}",
            fontsize=5.0, color=S.ROSE_DARK, ha="right",
            transform=bx.transAxes)
    bx.legend(loc="lower right", fontsize=5.0, frameon=False,
              handletextpad=0.1, borderaxespad=0.1, bbox_to_anchor=(1.0, 0.1))
    S.badge(bx, "b", "CASS gets closer to ICL-4 than\noriginal steering", fig_y=FIG_Y, x=-0.25)
    S.save(fig, "steering")


def fig_overview():
    renderer = S.ROOT / "assets" / "cass-overview" / "render.py"
    subprocess.run([sys.executable, str(renderer), str(S.OUT)], check=True)


# ============================================================ discovery
FAM_ORDER = ["knowledge", "linguistic", "translation", "algorithmic",
             "selection"]


def fig_discovery():
    g = json.load(open(CACHE / "geometry_cache.json"))
    fam, P = g["family"], g["pairs"]
    same = np.array([p["same"] for p in P])
    c0 = np.array([p["cos0"] for p in P])
    c1 = np.array([p["cos1"] for p in P])

    fig = plt.figure(figsize=(3.4, 2.45))
    a = fig.add_axes([0.14, 0.15, 0.83, 0.75])

    # (a) each skill pair: raw cosine vs cosine after removing shared dir.
    for m, col, dark, lab in ((~same, S.SKY, S.SKY_DARK, "different family"),
                              (same, S.ROSE, S.ROSE_DARK, "same family")):
        S.soft_scatter(a, c0[m], c1[m], col, size=6, alpha=0.75, label=lab)
        a.scatter(np.median(c0[m]), np.median(c1[m]), s=34, marker="D",
                  color=dark, edgecolor="white", lw=0.6, zorder=8)
    a.axhline(0, color=S.FAINT, lw=0.5, ls=(0, (2, 2)), zorder=0)
    a.set_xlabel("anchor cosine, raw")
    a.set_ylabel("anchor cosine, shared dir. removed")
    a.set_xlim(0.15, 1.0); a.set_ylim(-0.75, 1.0)
    a.set_xticks([0.2, 0.6, 1.0]); a.set_yticks([-0.5, 0, 0.5, 1.0])
    a.text(0.17, -0.70, f"raw: all pairs > 0 (median {np.median(c0):.2f})",
           fontsize=5.0, color=S.SUBINK, ha="left", va="bottom")
    hs = [Line2D([0], [0], marker="o", lw=0, ms=3.2, color=S.ROSE,
                 label=f"same family (med. {np.median(c1[same]):+.2f})"),
          Line2D([0], [0], marker="o", lw=0, ms=3.2, color=S.SKY,
                 label=f"diff. family (med. {np.median(c1[~same]):+.2f})"),
          Line2D([0], [0], marker="D", lw=0, ms=3.2, color=S.INK,
                 label="median")]
    a.legend(handles=hs, loc="upper left", handletextpad=0.1,
             borderaxespad=0.1, fontsize=5.2)

    fig.text(a.get_position().x0 - 0.1, 0.93,
             "A shared direction hides family structure",
             ha="left", va="bottom", fontsize=7.0, color=S.INK)
    S.save(fig, "discovery")


MODEL_NAME = {"llama31-8b": "Llama-3.1-8B", "qwen3-4b": "Qwen3-4B",
              "qwen3-8b": "Qwen3-8B", "llama32-3b-it": "Llama-3.2-3B"}
XSUITES = [("loto32", "LOTO32"), ("loto20", "LOTO20"), ("novel15", "Novel15"),
           ("compound10", "Comp10")]


def fig_xmodel():
    X = json.load(open(S.ROOT / "optimization" / "2026-11-round2" /
                       "analysis_round2.json"))["xmodel"]
    models = [m for m in MODEL_NAME
              if all(f"{m}_{s}" in X for s, _ in XSUITES)]
    nc = 2
    nr = int(np.ceil(len(models) / nc))
    H = 0.48 + 0.72 * nr
    fig = plt.figure(figsize=(3.4, H))
    gs = fig.add_gridspec(nr, nc, wspace=0.42, hspace=0.3, left=0.12,
                          right=0.885, bottom=0.37 / H, top=1 - 0.12 / H)
    for i, m in enumerate(models):
        ax = fig.add_subplot(gs[i // nc, i % nc])
        for j, (s, _) in enumerate(XSUITES):
            r = X[f"{m}_{s}"]
            mu = {k: v["acc"] for k, v in r["means"].items()}
            y = j
            ax.plot([mu["zero"], mu["icl4"]], [y, y], color=S.SKY, lw=2.4,
                    alpha=0.35, solid_capstyle="round", zorder=1)
            ax.scatter(mu["icl1"], y, marker="|", s=22, color=S.SKY_DARK,
                       lw=0.8, zorder=3)
            ax.scatter(mu["icl4"], y, marker="|", s=22, color=S.SKY_DARK,
                       lw=1.4, zorder=3)
            ax.scatter(mu["oracle"], y, marker="D", s=10, facecolor="white",
                       edgecolor=S.SUBINK, lw=0.6, zorder=4)
            ax.scatter(mu["zonly"], y, s=14, facecolor="white",
                       edgecolor=S.SKY_DARK, lw=0.7, zorder=5)
            S.soft_scatter(ax, mu["v2"], y, S.ROSE_DARK, size=12, alpha=0.95,
                           zorder=6)
            g = r["gain"]
            star = "*" if g["p_boot_two_sided"] < 0.05 else ""
            col = (S.ROSE_DARK if g["diff"] > 0 else S.SUBINK) if star \
                else S.FAINT
            ax.text(1.03, y, f"{g['diff']:+.3f}{star}", fontsize=5.0,
                    color=col, va="center", ha="left")
        ax.set_ylim(len(XSUITES) - 0.5, -0.6)
        ax.set_xlim(-0.02, 1.0)
        ax.set_yticks(range(len(XSUITES)))
        ax.set_yticklabels([n for _, n in XSUITES] if i % nc == 0 else [],
                           fontsize=5.4)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0, 0.5, 1.0])
        last = i // nc == nr - 1
        ax.set_xticklabels(["0", "0.5", "1"] if last else [], fontsize=5.2)
        ax.tick_params(axis="x", length=2 if last else 0)
        ax.grid(axis="x", color=S.GRID, lw=0.5); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_title(MODEL_NAME[m], fontsize=6.0, pad=2, color=S.INK)
        if last:
            ax.set_xlabel("accuracy", fontsize=5.4, labelpad=0.5)
    for ax in fig.axes:
        ax.text(1.03, -0.75, "gain", fontsize=5.0, color=S.SUBINK,
                transform=ax.get_yaxis_transform(), va="center")
    hs = [Line2D([0], [0], color=S.SKY, lw=2.4, alpha=0.45,
                 label="zero-shot → ICL-4"),
          Line2D([0], [0], marker="|", lw=0, ms=4, mew=0.8, color=S.SKY_DARK,
                 label="ICL-1 / ICL-4"),
          Line2D([0], [0], marker="o", lw=0, ms=3, mfc="white",
                 mec=S.SKY_DARK, label="$z$-only"),
          Line2D([0], [0], marker="o", lw=0, ms=3, color=S.ROSE_DARK,
                 label="CASS"),
          Line2D([0], [0], marker="D", lw=0, ms=2.6, mfc="white",
                 mec=S.SUBINK, label="oracle")]
    fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=4.9,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.25,
               columnspacing=0.8, handlelength=1.3, frameon=False)
    S.save(fig, "xmodel")


FIGS = {"overview": fig_overview, "atlas": fig_atlas,
        "steering": fig_steering, "results": fig_results,
        "ablation": fig_ablation, "compound": fig_compound,
        "discovery": fig_discovery, "xmodel": fig_xmodel}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
