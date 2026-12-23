"""Overview and ablation figures of the CASS paper.

    python scripts/23_figs.py [overview ablation]

The other paper figures come from optimization/2026-12-figs/draw.py.
"""
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as S  # noqa: E402

S.setup()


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


def fig_ablation():
    fig = plt.figure(figsize=(3.4, 1.95))
    f = fig.add_axes([0.40, 0.18, 0.57, 0.72])
    R4 = S.ROOT / "optimization" / "2026-11-round4"
    R5 = S.ROOT / "optimization" / "2026-11-round5"
    rows = load_jsonl(R4 / "llama_confirm.jsonl")
    for g in ["ablate", "repr"]:
        rows += load_jsonl(R5 / f"llama_{g}.jsonl")
    ref = task_means(rows, "full_L12-16_g1.5")
    comps = [("correction off ($z$-only)", "zonly_L12-16_g1.5"),
             ("mean-centred library", "mc_full"),
             ("rank-1 skills", "r1_full"),
             (r"no shared removal ($r_0{=}0$)", "r0_0"),
             (r"shared rank $r_0{=}2$", "r0_2"),
             ("OMP coder", "omp"),
             (r"first-round gate $\alpha{=}ag$", "c1_L12-16_g1.5"),
             (r"no gate ($\alpha{=}1$)", "nogate_L12-16_g1.5"),
             ("mean-centred $z$, no dict.", "mc_zonly")]
    off = {"loto": -0.26, "novel": 0.0, "compound": 0.26}
    for i, (_, cfg) in enumerate(comps):
        variant = task_means(rows, cfg)
        for s in off:
            tasks = sorted(t for t, (suite, _) in ref.items() if suite == s)
            m = paired_boot([variant[t][1] for t in tasks],
                            [ref[t][1] for t in tasks])[0]
            y = i + off[s]
            f.barh(y, m, height=0.24, color=S.tint(S.SUITE[s], 0.7),
                   edgecolor=S.SUITE_DARK[s], lw=0.5, zorder=2)
    f.axvline(0, color=S.INK, lw=0.6, zorder=4)
    f.set_yticks(range(len(comps)))
    f.set_yticklabels([c[0] for c in comps], fontsize=5.4)
    f.tick_params(axis="y", length=0, pad=2)
    f.set_ylim(len(comps) - 0.55, -0.5)
    f.set_xticks([-0.15, -0.1, -0.05, 0, 0.05]); f.set_xlim(-0.17, 0.06)
    f.spines["left"].set_visible(False)
    f.grid(axis="x", color=S.GRID, lw=0.5)
    f.set_axisbelow(True)
    f.set_xlabel(r"$\Delta$ acc. vs. CASS",
                 fontsize=5.6, labelpad=1.5)
    f.tick_params(axis="x", labelsize=5.4, pad=1.5)
    hs = [Patch(facecolor=S.tint(S.SUITE[s], 0.7), edgecolor=S.SUITE_DARK[s],
                lw=0.5, label=S.SUITE_NAME[s]) for s in off]
    f.legend(handles=hs, loc="lower right", ncol=3, handletextpad=0.3,
             borderaxespad=0.1, fontsize=5.3, columnspacing=0.8,
             handlelength=1.0, handleheight=0.8, bbox_to_anchor=(1.0, 1.0))
    S.save(fig, "ablation")


def fig_overview():
    renderer = S.ROOT / "assets" / "cass-overview" / "render.py"
    subprocess.run([sys.executable, str(renderer), str(S.OUT)], check=True)


FIGS = {"overview": fig_overview, "ablation": fig_ablation}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
