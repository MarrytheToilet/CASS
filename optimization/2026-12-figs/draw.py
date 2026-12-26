"""Redesigned CASS figures: white panels, light blue and light pink, square plots.

    python optimization/2026-12-figs/draw.py [skills states results compound models]

Reads fig_data.{npz,json} (build_cache.py) and the versioned score tables.
Writes PDF and PNG to paper/figures.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OPT = HERE.parent
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import figstyle as S  # noqa: E402
from cass.tasks import TASK_REGISTRY  # noqa: E402

S.setup()
A = np.load(HERE / 'fig_data.npz')
J = json.loads((HERE / 'fig_data.json').read_text())

BLUE, BLUE_D, BLUE_L = S.SKY, S.SKY_DARK, '#A9D3F3'
PINK, PINK_D, PINK_L = S.ROSE, S.ROSE_DARK, '#F9BDD0'
DIVERGE = LinearSegmentedColormap.from_list('bp', [BLUE_D, BLUE, '#D9E4F2', PINK_L, PINK, PINK_D])
# Distinct hues for the five families in Fig. 2a, shared by the map and its legend.
FAMILIES = [
    ('knowledge', 'Knowledge', '#257DCA'),
    ('translation', 'Translation', '#8B53C9'),
    ('selection', 'Selection', '#E79318'),
    ('linguistic', 'Linguistic', '#DF407A'),
    ('algorithmic', 'Algorithmic', '#0C9A7A'),
]
SUITES = [('loto', 'LOTO32'), ('novel', 'Novel15'), ('compound', 'Compound10')]
COL, TEXT = 3.33, 7.0


def row(width, n, left, right, bottom, top, gap, marginal=0.0):
    """n square axes across `width` inches; margins in inches. Returns fig, axes."""
    side = (width - left - right - gap * (n - 1)) / n
    height = bottom + side + top
    fig = plt.figure(figsize=(width, height))
    axes = [fig.add_axes([(left + i * (side + gap)) / width, bottom / height,
                          side / width, side / height]) for i in range(n)]
    return fig, axes


def title(ax, letter, text):
    fig = ax.figure
    p = ax.get_position()
    h = fig.get_size_inches()[1]
    fig.text(p.x0, 1 - 0.03 / h, f'({letter}) {text}', ha='left', va='top',
             fontsize=6.8, color=S.INK)


def margin(ax, side, sets, size=0.13, lim=None, bw=0.25):
    """Density ridges outside the top or right edge. sets: (values, color)."""
    m = ax.inset_axes([0, 1.015, 1, size] if side == 'top' else [1.015, 0, size, 1])
    lim = lim or (ax.get_xlim() if side == 'top' else ax.get_ylim())
    g = np.linspace(*lim, 240)
    peak = 0
    for v, c in sets:
        d = gaussian_kde(v, bw)(g)
        peak = max(peak, d.max())
        if side == 'top':
            m.fill_between(g, d, color=c, alpha=0.22, lw=0)
            m.plot(g, d, color=c, lw=0.7)
        else:
            m.fill_betweenx(g, d, color=c, alpha=0.22, lw=0)
            m.plot(d, g, color=c, lw=0.7)
    (m.set_xlim if side == 'top' else m.set_ylim)(*lim)
    (m.set_ylim if side == 'top' else m.set_xlim)(0, peak * 1.05)
    m.axis('off')
    return m


def terrain(ax, x, y, color, lim, masses=(.1, .25, .4, .55, .7, .85, .95), bw=0.25, lw=0.45, zorder=1):
    """Topographic density contours, fading outward, no fill."""
    gx, gy, z = S.kde2d(x, y, lim, n=140, bw=bw)
    lv = S.density_levels(z, masses)
    cols = [(*S.to_rgb(color), a) for a in np.linspace(0.22, 0.85, len(lv))]
    ax.contour(gx, gy, z, levels=lv, colors=cols, linewidths=lw, zorder=zorder)


def frame(ax):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color('#D5DDE8')
        s.set_linewidth(0.6)


def dots(ax, x, y, color, s=2.0, alpha=0.5, zorder=3):
    ax.scatter(x, y, s=s, color=color, alpha=alpha, lw=0, zorder=zorder, rasterized=True)


def handles(ax, items, **kw):
    hs = [Line2D([], [], marker=m, ls='', ms=ms, mfc=fc, mec=ec, mew=0.8, label=lab)
          for lab, m, ms, fc, ec in items]
    opts = dict(handletextpad=0.15, borderpad=0.2, labelspacing=0.25, fontsize=5.6)
    opts.update(kw)
    return ax.legend(handles=hs, **opts)


# ------------------------------------------------------------------ mined skills
def fig_skills():
    fig, (a, b, c) = row(TEXT, 3, 0.05, 0.27, 0.32, 0.45, 0.70)
    P, sig = A['map'], A['map_sig']
    fam = np.array([TASK_REGISTRY[t][1] for t in J['map_task']])
    lo, hi = P.min(0), P.max(0)
    lo, hi = lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)
    a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1])
    terrain(a, P[:, 0], P[:, 1], '#8FA3BC', (lo[0], hi[0], lo[1], hi[1]), bw=0.11, lw=0.4)
    for key, _, col in FAMILIES:
        m = fam == key
        dots(a, P[m, 0], P[m, 1], col, s=2.2, alpha=0.55)
    a.scatter(sig[:, 0], sig[:, 1], s=9, marker='D', facecolor='white', edgecolor=S.INK, lw=0.6, zorder=6)
    a.set_xticks([]); a.set_yticks([]); frame(a)
    items = [(n, 'o', 3.6, col, 'none') for _, n, col in FAMILIES] + [('Unseen task', 'D', 3.2, 'white', S.INK)]
    handles(a, items, loc='lower center', bbox_to_anchor=(0.5, 0.985), ncol=3, columnspacing=1.0)
    title(a, 'a', 'Map of mined vectors')

    lim = (0.0, 1.0)
    b.set_xlim(*lim); b.set_ylim(*lim)
    for tag, col in (('raw', BLUE), ('own', PINK)):
        x, y = A[f'{tag}_self'], A[f'{tag}_rival']
        dots(b, x, y, col, s=1.6, alpha=0.30)
        terrain(b, x, y, BLUE_D if tag == 'raw' else PINK_D, (*lim, *lim), masses=(.2, .4, .6, .8, .93), lw=0.5, zorder=4)
    b.plot(lim, lim, color=S.SUBINK, lw=0.7, ls=(0, (4, 2)), zorder=5)
    b.text(0.22, 0.29, 'equally close', rotation=45, fontsize=5.4, color=S.SUBINK, ha='center', va='center')
    margin(b, 'top', [(A['raw_self'], BLUE), (A['own_self'], PINK)])
    margin(b, 'right', [(A['raw_rival'], BLUE), (A['own_rival'], PINK)])
    b.set_xlabel('Cosine to own skill'); b.set_ylabel('Cosine to nearest other skill')
    b.set_xticks([0, .5, 1]); b.set_yticks([0, .5, 1])
    handles(b, [('Original', 'o', 3.6, BLUE, 'none'), ('Shared direction removed', 'o', 3.6, PINK, 'none')],
            loc='lower right', bbox_to_anchor=(1.02, 0.0))
    title(b, 'b', 'Own skill against nearest rival')

    names = J['library']
    f = [TASK_REGISTRY[t][1] for t in names]
    i, j = np.triu_indices(len(names), 1)
    same = np.array([f[p] == f[q] for p, q in zip(i, j)])
    x, y = A['raw_pairs'], A['own_pairs']
    c.set_xlim(-0.05, 1.02); c.set_ylim(-0.6, 1.02)
    for m, col, dark in ((~same, BLUE, BLUE_D), (same, PINK, PINK_D)):
        dots(c, x[m], y[m], col, s=5, alpha=0.6)
        c.scatter(np.median(x[m]), np.median(y[m]), marker='D', s=22, color=dark, edgecolor='white', lw=0.8, zorder=7)
    c.axhline(0, color=S.SUBINK, lw=0.6, ls=(0, (4, 2)), zorder=2)
    margin(c, 'top', [(x[~same], BLUE), (x[same], PINK)])
    margin(c, 'right', [(y[~same], BLUE), (y[same], PINK)])
    c.set_xlabel('Cosine, original'); c.set_ylabel('Cosine, shared direction removed')
    c.set_xticks([0, .5, 1]); c.set_yticks([-.5, 0, .5, 1])
    handles(c, [('Same family', 'o', 3.6, PINK, 'none'), ('Different family', 'o', 3.6, BLUE, 'none')], loc='upper left')
    title(c, 'c', 'Every pair of skills')
    S.save(fig, 'skills')


# ------------------------------------------------------------------ hidden states
def fig_states():
    fig, (a, b, c, d) = row(TEXT, 4, 0.16, 0.22, 0.44, 0.42, 0.53)
    Z = {k: A[f'state_{k}'] for k in ('zero', 'full', 'icl4')}
    allp = np.concatenate(list(Z.values()))
    lo, hi = np.percentile(allp, 0.3, 0), np.percentile(allp, 99.7, 0)
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    L = (lo[0], hi[0], lo[1], hi[1])
    a.set_xlim(L[0], L[1]); a.set_ylim(L[2], L[3])
    terrain(a, *Z['zero'].T, BLUE_D, L)
    terrain(a, *Z['icl4'].T, S.SUBINK, L, masses=(.2, .5, .8))
    dots(a, *Z['zero'].T, BLUE, s=1.3, alpha=0.35)
    dots(a, *Z['full'].T, PINK, s=1.3, alpha=0.35)
    task = np.array(J['state_task'])
    for t in dict.fromkeys(task):
        m = task == t
        p0, p1 = Z['zero'][m].mean(0), Z['full'][m].mean(0)
        S.comet(a, p0, p1, c0=BLUE_D, c1=PINK_D, lw=(0.15, 0.7), alpha=(0.05, 0.6), zorder=5)
        a.scatter(*p1, s=5, color=PINK_D, edgecolor='white', lw=0.3, zorder=6)
    sets = [(0, 'top'), (1, 'right')]
    for k, side in sets:
        margin(a, side, [(Z['zero'][:, k], BLUE), (Z['icl4'][:, k], S.FAINT), (Z['full'][:, k], PINK)])
    a.set_xticks([]); a.set_yticks([]); frame(a)
    a.set_xlabel('Mean shift to ICL-4'); a.set_ylabel('Main task variation')
    for xy, text, col in (((0.03, 0.70), 'Zero-shot', BLUE_D), ((0.40, 0.94), 'CASS', PINK_D), ((0.97, 0.80), 'ICL-4', S.SUBINK)):
        a.text(*xy, text, transform=a.transAxes, fontsize=5.8, color=col, ha='right' if xy[0] > .9 else 'left', va='center')
    title(a, 'a', 'All 57 tasks, layer 24')

    e = J['example']
    for ax, key, name in ((b, 'in', 'Inside the selected skills'), (c, 'out', 'Outside the selected skills')):
        X = {k: A[f'{key}_{k}'] for k in ('before', 'after', 'icl')}
        P = np.concatenate(list(X.values()) + ([np.zeros((1, 2))] if key == 'in' else []))
        mid = (P.max(0) + P.min(0)) / 2
        r = (P.max(0) - P.min(0)).max() / 2 * 1.12
        ax.set_xlim(mid[0] - r, mid[0] + r); ax.set_ylim(mid[1] - r, mid[1] + r)
        if key == 'in':
            for p0, p1 in zip(X['before'], X['after']):
                S.comet(ax, p0, p1, c0=BLUE, c1=PINK, lw=(0.2, 0.7), alpha=(0.15, 0.6), zorder=2)
        ax.scatter(*X['icl'].T, s=8, facecolor='white', edgecolor=S.SUBINK, lw=0.5, zorder=3)
        ax.scatter(*X['before'].T, s=13 if key == 'out' else 7, facecolor=BLUE, lw=0, alpha=0.85, zorder=4)
        ax.scatter(*X['after'].T, s=3.5 if key == 'out' else 7, color=PINK_D if key == 'out' else PINK, lw=0, alpha=0.9, zorder=5)
        if key == 'in':
            ax.scatter(0, 0, marker='*', s=48, color=PINK_D, edgecolor='white', lw=0.6, zorder=7)
        ax.set_xlabel('PC 1'); ax.set_ylabel('PC 2')
        for k, side in sets:
            margin(ax, side, [(X['before'][:, k], BLUE), (X['icl'][:, k], S.FAINT), (X['after'][:, k], PINK)], bw=0.35)
        ax.set_xticks([]); ax.set_yticks([]); frame(ax)
        title(ax, 'bc'[key == 'out'], name)

    lim = (-0.05, 1.45)
    d.set_xlim(*lim); d.set_ylim(0, 1.5)
    t = np.linspace(0, np.pi, 200)
    for r in (.25, .5, .75, 1.0, 1.25):
        d.plot(1 + r * np.cos(t), r * np.sin(t), color='#C6D1DF', lw=0.45, zorder=1)
    for k, col, dark in (('zonly', BLUE, BLUE_D), ('full', PINK, PINK_D)):
        x, y = A[f'plane_{k}'][:, 0], A[f'plane_{k}'][:, 1]
        dots(d, x, y, col, s=1.3, alpha=0.3)
        terrain(d, x, y, dark, (*lim, 0, 1.5), masses=(.2, .45, .7, .9), lw=0.5, zorder=4)
        d.scatter(np.median(x), np.median(y), marker='D', s=20, color=dark, edgecolor='white', lw=0.8, zorder=8)
    d.scatter(1, 0, s=22, facecolor='white', edgecolor=S.INK, lw=0.9, zorder=9, clip_on=False)
    d.scatter(0, 0, s=22, facecolor=BLUE_L, edgecolor='white', lw=0.6, zorder=9, clip_on=False)
    d.text(0.03, 0.09, 'Zero-shot', fontsize=5.6, color=S.SUBINK, ha='left', zorder=7, bbox=dict(fc='white', ec='none', pad=0.6))
    d.text(1.0, 0.09, 'ICL-4', fontsize=5.6, color=S.SUBINK, ha='center', zorder=7, bbox=dict(fc='white', ec='none', pad=0.6))
    for k, side in sets:
        margin(d, side, [(A['plane_zonly'][:, k], BLUE), (A['plane_full'][:, k], PINK)])
    d.set_xticks([0, .5, 1]); d.set_yticks([0, .5, 1, 1.5])
    d.set_xlabel('Progress toward ICL-4'); d.set_ylabel('Sideways drift')
    title(d, 'd', 'Progress and drift')
    items = [('Demonstration step only', 'o', 3.6, BLUE, 'none'),
             ('CASS', 'o', 3.6, PINK, 'none'), ('ICL-4', 'o', 3.6, 'white', S.SUBINK), ('Skill reference', '*', 6, PINK_D, 'none')]
    hs = [Line2D([], [], marker=m, ls='', ms=ms, mfc=fc, mec=ec, mew=0.8, label=l) for l, m, ms, fc, ec in items]
    fig.legend(handles=hs, loc='lower center', ncol=4, fontsize=5.8, handletextpad=0.15, columnspacing=1.8, borderpad=0, bbox_to_anchor=(0.64, 0.0))
    S.save(fig, 'states')


# ------------------------------------------------------------------ accuracy
def scores():
    with open(OPT / '2026-11-round4' / 'scores.csv', newline='') as fh:
        rows = list(csv.DictReader(fh))
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in ('zero', 'icl1', 'icl4', 'z_only', 'cass', 'dict_free'):
            out[k][r['suite'], r['task']].append(float(r[k]))
    return {k: {t: np.mean(v) for t, v in d.items()} for k, d in out.items()}


def bars(ax, groups, series, width=0.2, fmt=None):
    n = len(series)
    for i, (vals, col, edge) in enumerate(series):
        x = np.arange(len(groups)) + (i - (n - 1) / 2) * width
        ax.bar(x, vals, width * 0.86, color=col, edgecolor=edge, lw=0.6, zorder=3)
        if fmt:
            for xx, v in zip(x, vals):
                ax.text(xx, v + 0.012, fmt.format(v).lstrip('0'), ha='center', va='bottom', fontsize=4.6, color=S.SUBINK)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='y')


def fig_results():
    fig, (a, b) = row(COL, 2, 0.32, 0.06, 0.50, 0.19, 0.40)
    M = scores()
    keys = list(M['cass'])
    x = np.array([M['z_only'][k] for k in keys]); y = np.array([M['cass'][k] for k in keys])
    a.set_xlim(-0.03, 1.03); a.set_ylim(-0.03, 1.03)
    a.plot([0, 1], [0, 1], color=S.SUBINK, lw=0.6, ls=(0, (4, 2)), zorder=1)
    for g in (0.1, 0.2):
        a.plot([0, 1 - g], [g, 1], color='#D5DDE8', lw=0.45, zorder=1)
        a.plot([g, 1], [0, 1 - g], color='#D5DDE8', lw=0.45, zorder=1)
    up, down = y > x + 1e-9, y < x - 1e-9
    tie = ~(up | down)
    size = 7 + 16 * np.abs(y - x) / 0.2
    a.scatter(x[up], y[up], s=size[up], color=PINK, alpha=0.75, lw=0.4, edgecolor='white', zorder=4)
    a.scatter(x[down], y[down], s=size[down], color=BLUE, alpha=0.75, lw=0.4, edgecolor='white', zorder=3)
    a.scatter(x[tie], y[tie], s=size[tie], color=S.FAINT, lw=0.4, edgecolor='white', zorder=5)
    a.set_xlabel(r'Accuracy, $z$-only'); a.set_ylabel('Accuracy, CASS')
    a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1])
    handles(a, [('CASS higher', 'o', 3.8, PINK, 'none'), (r'$z$-only higher', 'o', 3.8, BLUE, 'none'), ('Tie', 'o', 3.8, S.FAINT, 'none')], loc='upper center', bbox_to_anchor=(0.36, -0.23), ncol=3, columnspacing=0.3, fontsize=5.3)
    print('results: above/below/tie', up.sum(), down.sum(), tie.sum(), 'mean', (y - x).mean())
    title(a, 'a', 'Each task')
    mean = lambda k, s: np.mean([v for (su, _), v in M[k].items() if su == s])  # noqa: E731
    series = [([mean(k, s) for s, _ in SUITES], c, e) for k, c, e in
              (('icl1', 'white', BLUE), ('z_only', BLUE_L, 'none'), ('cass', PINK, 'none'), ('icl4', 'white', S.SUBINK))]
    bars(b, ['LOTO', 'Novel', 'Comp.'], series, 0.21)
    b.set_ylim(0, 1); b.set_yticks([0, .5, 1]); b.set_ylabel('Accuracy')
    title(b, 'b', 'Suite means')
    handles(b, [('ICL-1', 's', 4, 'white', BLUE), (r'$z$-only', 's', 4, BLUE_L, 'none'), ('CASS', 's', 4, PINK, 'none'),
                ('ICL-4', 's', 4, 'white', S.SUBINK)], loc='upper center', bbox_to_anchor=(0.5, -0.23), ncol=4, columnspacing=0.3, fontsize=5.3)
    S.save(fig, 'results')


# ------------------------------------------------------------------ compounds
def fig_compound():
    fig, (a, b) = row(COL, 2, 0.05, 0.05, 0.40, 0.19, 0.16)
    h = np.sqrt(3) / 2
    V = dict(base=np.array([0, 0]), modifier=np.array([1, 0]), other=np.array([0.5, h]))
    xy = lambda r: sum(r[k] * V[k] for k in V)  # noqa: E731
    a.set_xlim(-0.03, 1.17); a.set_ylim(-0.2, 1.0); a.axis('off')
    for g in (.25, .5, .75):
        for p, q, s in (('base', 'modifier', 'other'), ('modifier', 'other', 'base'), ('other', 'base', 'modifier')):
            e0, e1 = g * V[s] + (1 - g) * V[p], g * V[s] + (1 - g) * V[q]
            a.plot(*zip(e0, e1), color='#DCE4EE', lw=0.5, zorder=1)
    a.plot(*zip(V['base'], V['modifier'], V['other'], V['base']), color=S.SUBINK, lw=0.8, zorder=2)
    # Right edge: share of other skills, runs below and above 0.5 accuracy.
    pts = np.array([xy(r) for r in J['recipes']])
    good = np.array([r['acc'] >= .5 for r in J['recipes']])
    print('recipes: solved', good.sum(), 'failed', (~good).sum())
    g = np.linspace(0, 1, 200)
    for p, q in (('modifier', 'other'),):
        along = V[q] - V[p]
        out = np.array([along[1], -along[0]])
        dens = []
        for sel in (~good, good):
            v = np.array([r[q] for r in J['recipes']])[sel]
            # Reflect at 0 and 1 so the ridge keeps its mass inside the edge.
            k = gaussian_kde(np.concatenate([v, -v, 2 - v]), 0.07 / np.std(np.concatenate([v, -v, 2 - v]), ddof=1))
            dens.append(k(g))
        for d, col in zip(dens, (BLUE, PINK)):
            foot = V[p] + g[:, None] * along + 0.035 * out
            ridge = foot + 0.125 * (d / np.max(dens))[:, None] * out
            a.add_patch(plt.Polygon(np.r_[foot, ridge[::-1]], fc=col, alpha=0.22, lw=0, zorder=1))
            a.plot(*ridge.T, color=col, lw=0.7, zorder=1)
    for v in (.25, .5, .75):
        x, y = v * V['other']
        a.text(x - 0.025, y + 0.01, f'{v:.0%}', ha='right', va='center', fontsize=4.8, color=S.SUBINK)
    for sel, col in ((~good, BLUE_D), (good, PINK_D)):
        a.scatter(*pts[sel].mean(0), marker='D', s=20, color=col, edgecolor='white', lw=0.7, zorder=7)
        print('recipe mean, other share', np.mean([r['other'] for r, k in zip(J['recipes'], sel) if k]).round(3))
    groups = defaultdict(list)
    for r in J['recipes']:
        groups[r['task']].append(r)
    P = np.array([np.mean([xy(r) for r in rs], 0) for rs in groups.values()])
    sc = a.scatter(*P.T, c=[np.mean([r['acc'] for r in rs]) for rs in groups.values()], cmap=DIVERGE, vmin=0, vmax=1,
                   s=30, edgecolor='white', lw=0.7, zorder=5, clip_on=False)
    a.text(0, -0.04, 'Base skill', ha='left', va='top', fontsize=5.8)
    a.text(1, -0.04, 'Modifier skill', ha='right', va='top', fontsize=5.8)
    a.text(0.5, h + 0.045, 'Other skills', ha='center', va='bottom', fontsize=5.8)
    cax = a.inset_axes([0.25, -0.03, 0.5, 0.03])
    cb = fig.colorbar(sc, cax=cax, orientation='horizontal', ticks=[0, .5, 1])
    cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=5.2, pad=1)
    cb.set_label('Accuracy', fontsize=5.6, labelpad=0.5)
    title(a, 'a', 'Where the code goes')
    w = np.array([r['other'] for r in J['recipes']]); acc = np.array([r['acc'] for r in J['recipes']])
    print('compound: corr(other share, acc)', np.corrcoef(w, acc)[0, 1])

    sc = J['scale']
    by = defaultdict(lambda: defaultdict(dict))
    picked = {(r['task'], r['seed'], int(r['size'])): set(r['support']) for r in sc}
    for r in sc:
        by[r['suite']][r['task'], r['seed']][int(r['size'])] = float(r['acc'])
    looks = (('novel', BLUE, BLUE_D, BLUE_L), ('compound', PINK, PINK_D, PINK_L))
    pos = b.get_position()
    b.remove()
    b = fig.add_axes(pos, projection='polar')
    b.set_theta_zero_location('N'); b.set_theta_direction(-1)
    hole, gap = 0.28, 1.3
    step = 2 * np.pi / (25 + 2 * gap)
    th = np.linspace(0, 2 * np.pi, 361)
    for v in (0, .5, 1):
        b.plot(th, np.full(361, hole + v), color='#DCE4EE' if v else S.FAINT, lw=0.5, zorder=1)
    start = step * (gap + 1) / 2
    for suite, col, dark, light in looks:
        tasks = sorted({t for t, _ in by[suite]})
        Y = np.array([[np.mean([v[k] for (q, _), v in by[suite].items() if q == t]) for k in (32, 64, 128, 256)] for t in tasks])
        kept = np.array([np.mean([len(picked[t, u, 32] & picked[t, u, 256]) / len(picked[t, u, 32] | picked[t, u, 256])
                                  for q, u in by[suite] if q == t]) for t in tasks])
        order = np.argsort(-Y[:, 0])
        Y, kept = Y[order], kept[order]
        ang = start + step * np.arange(len(Y))
        wide = step * 0.8
        b.bar(ang, Y[:, 0], width=wide, bottom=hole, color=light, lw=0, zorder=2)
        for k, (off, c) in enumerate(((-.27, 'white'), (0, col), (.27, dark))):
            b.scatter(ang + off * wide, hole + Y[:, k + 1], s=4.6, color=c, edgecolor=dark, lw=0.4, zorder=4)
        arc = np.linspace(ang[0] - wide / 2, ang[-1] + wide / 2, 200)
        b.plot(arc, np.full(200, hole + Y[:, 0].mean()), color=dark, lw=0.8, ls=(0, (3, 1.5)), zorder=3)
        b.bar(ang, 0.1, width=wide, bottom=hole + 1.09, color='#E9EEF5', lw=0, zorder=2)
        b.bar(ang - wide / 2, 0.1, width=wide * kept, bottom=hole + 1.09, align='edge', color=col, lw=0, zorder=3)
        start = ang[-1] + step * (1 + gap)
        print('scale', suite, Y.mean(0).round(3), 'max move', abs(Y[:, 3] - Y[:, 0]).max().round(3), 'overlap', kept.mean().round(3), kept.min().round(2), kept.max().round(2))
    print('overlap, all runs', np.mean([len(picked[t, u, 32] & picked[t, u, 256]) / len(picked[t, u, 32] | picked[t, u, 256]) for t, u in {k[:2] for k in picked}]).round(3))
    for v in (.5, 1):
        b.text(0, hole + v, f'{v:.1f}', ha='center', va='center', fontsize=4.8, color=S.SUBINK, zorder=6,
               bbox=dict(fc='white', ec='none', pad=0.4))
    b.set_ylim(0, hole + 1.2); b.axis('off')
    dot = lambda c, lab: Line2D([], [], marker='o', ls='', ms=2.7, mfc=c, mec=S.SUBINK, mew=0.5, label=lab)  # noqa: E731
    sq = lambda c, lab: Line2D([], [], marker='s', ls='', ms=4, mfc=c, mec='none', label=lab)  # noqa: E731
    top = b.legend(handles=[sq(BLUE_L, 'Novel'), sq(PINK_L, 'Compound'), Line2D([], [], color=S.SUBINK, lw=0.8, ls=(0, (3, 1.5)), label='Mean')],
                   loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=5.4, handletextpad=0.25, handlelength=1.3, columnspacing=0.8, borderpad=0)
    b.add_artist(top)
    b.legend(handles=[dot('white', '64'), dot(S.FAINT, '128'), dot(S.SUBINK, '256 skills')],
             loc='upper center', bbox_to_anchor=(0.5, -0.085), ncol=3, fontsize=5.4, handletextpad=0.1, columnspacing=0.8, borderpad=0)
    title(b, 'b', 'Growing the library')
    S.save(fig, 'compound')


# ------------------------------------------------------------------ other models
def fig_models():
    """Compare fixed and calibrated steering on the same 45 tasks and three draws."""
    models = [('llama31-8b', 'Llama\n3.1-8B'), ('qwen25-base', 'Qwen2.5\n7B'), ('mistral-it', 'Mistral\n7B')]
    names = [label for _, label in models]
    means = defaultdict(list)
    reference = None
    for model, _ in models:
        with open(OPT / '2026-12-operator' / f'{model}-auto.csv', newline='') as fh:
            rows = list(csv.DictReader(fh))
        keys = {(r['suite'], r['task'], int(r['seed'])) for r in rows}
        tasks = {(suite, task) for suite, task, _ in keys}
        expected = {(suite, task, seed) for suite, task in tasks for seed in (51, 52, 53)}
        if len(tasks) != 45 or keys != expected or len(rows) != len(keys):
            raise ValueError(f'Incomplete or duplicated task draws for {model}')
        if reference is not None and keys != reference:
            raise ValueError(f'Task draws differ for {model}')
        reference = keys
        for k in ('z_only', 'cass', 'auto_z', 'auto'):
            means[k].append(np.mean([float(r[k]) for r in rows]))

    fig, (a, b) = row(COL, 2, 0.32, 0.03, 0.40, 0.19, 0.28)
    for ax, letter, heading, baseline, method in [
        (a, 'a', 'Fixed update', 'z_only', 'cass'),
        (b, 'b', 'Per-task calibration', 'auto_z', 'auto'),
    ]:
        bars(ax, names, [(means[baseline], BLUE, 'none'), (means[method], PINK, 'none')], width=0.41)
        for i, values in enumerate((means[baseline], means[method])):
            for j, value in enumerate(values):
                ax.text(j + (i - .5) * .435, value + .012, f'{value * 100:.1f}',
                        ha='center', va='bottom', fontsize=4.65, color=S.INK)
        ax.set_ylim(0, .70)
        ax.set_yticks([0, .2, .4, .6], ['0', '20', '40', '60'])
        ax.tick_params(axis='x', labelsize=5.5)
        ax.grid(axis='y', color=S.GRID, lw=.4)
        title(ax, letter, heading)
    a.set_ylabel('Accuracy (%)')
    handles = [Line2D([], [], marker='s', ls='', ms=4.7, mfc=c, mec='none', label=n)
               for n, c in [(r'$z$-only', BLUE), ('CASS', PINK)]]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=6.0, handletextpad=.1,
               columnspacing=1.5, borderpad=0, bbox_to_anchor=(.53, .0))
    S.save(fig, 'models')


FIGS = dict(skills=fig_skills, states=fig_states, results=fig_results, compound=fig_compound, models=fig_models)
if __name__ == '__main__':
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
