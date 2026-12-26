"""Visual language for the CASS figures (after BeyondStyle / GAP).

White panels, no tinted backgrounds; sky blue = context / baselines,
rose pink = CASS; mint / lavender / peach only as family accents.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"

INK = "#2B3A4F"
SUBINK = "#6B7A90"
FAINT = "#AEB9C9"
GRID = "#E6ECF4"
SKY, SKY_DARK, SKY_LIGHT = "#5AAEE8", "#2C7CC4", "#CFE7FA"
ROSE, ROSE_DARK, ROSE_LIGHT = "#F07FA6", "#D2457A", "#FCDCE7"
MINT, MINT_DARK = "#6FCDB0", "#2E9E7F"
LAV, LAV_DARK = "#A995DE", "#7A63C2"
PEACH, PEACH_DARK = "#F8B27C", "#E0844A"
GOLD = "#F2C14E"

FAM = {"knowledge": SKY, "linguistic": ROSE, "translation": LAV,
       "algorithmic": MINT, "selection": PEACH}
FAM_DARK = {"knowledge": SKY_DARK, "linguistic": ROSE_DARK,
            "translation": LAV_DARK, "algorithmic": MINT_DARK,
            "selection": PEACH_DARK}
SUITE = {"loto": SKY, "novel": ROSE, "compound": LAV}
SUITE_DARK = {"loto": SKY_DARK, "novel": ROSE_DARK, "compound": LAV_DARK}
SUITE_NAME = {"loto": "LOTO-32", "novel": "Novel-15", "compound": "Compound-10"}


def setup():
    font = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": font, "font.size": 6.6,
        "axes.titlesize": 7.0, "axes.labelsize": 6.6,
        "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
        "legend.fontsize": 5.9, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": "#C9D3E0",
        "axes.linewidth": 0.6, "axes.facecolor": "white",
        "figure.facecolor": "white", "xtick.color": SUBINK,
        "ytick.color": SUBINK, "xtick.major.size": 2.0,
        "ytick.major.size": 2.0, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.pad": 1.6,
        "ytick.major.pad": 1.6, "axes.labelpad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400,
        "mathtext.fontset": "custom", "mathtext.rm": font,
        "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold",
    })


def tint(color, amount):
    rgb = np.asarray(to_rgb(color))
    return tuple(1 - amount * (1 - rgb))


def ramp(color):
    return LinearSegmentedColormap.from_list(
        "r", [(1, 1, 1, 0), tint(color, 0.35), tint(color, 0.7)])


def badge(ax, letter, title="", fig_y=None, x=0.0, y=1.03):
    text = f"({letter})" + (f" {title}" if title else "")
    kw = dict(ha="left", va="bottom", fontsize=7.0, color=INK)
    if fig_y is not None:
        pos = ax.get_position()
        ax.figure.text(pos.x0 + x * pos.width, fig_y, text, **kw)
    else:
        ax.text(x, y, text, transform=ax.transAxes, clip_on=False, **kw)


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def soft_scatter(ax, x, y, color, size=5.0, alpha=0.6, halo=2.8,
                 halo_alpha=0.10, zorder=3, **kw):
    ax.scatter(x, y, s=size * halo, color=color, alpha=halo_alpha,
               linewidths=0, zorder=zorder - 0.5)
    return ax.scatter(x, y, s=size, color=color, alpha=alpha,
                      linewidths=0, zorder=zorder, **kw)


def kde2d(x, y, extent, n=160, bw=None):
    from scipy.stats import gaussian_kde
    k = gaussian_kde(np.vstack([x, y]), bw_method=bw)
    gx, gy = np.meshgrid(np.linspace(extent[0], extent[1], n),
                         np.linspace(extent[2], extent[3], n))
    z = k(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    return gx, gy, z / z.max()


def density_levels(z, masses=(0.3, 0.6, 0.85)):
    flat = np.sort(z.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    return sorted({float(flat[min(np.searchsorted(cum, m), len(flat) - 1)])
                   for m in masses})


def cloud(ax, x, y, color, extent, masses=(0.45, 0.8), alpha=0.28,
          line=True, bw=None, zorder=1):
    gx, gy, z = kde2d(x, y, extent, bw=bw)
    lv = density_levels(z, masses)
    shades = [tint(color, a) for a in np.linspace(0.35, 0.75, len(lv))]
    ax.contourf(gx, gy, z, levels=lv + [1.01], colors=shades, alpha=alpha,
                zorder=zorder, antialiased=True)
    if line:
        ax.contour(gx, gy, z, levels=lv[:1], colors=[color], linewidths=0.5,
                   alpha=0.7, zorder=zorder + 0.1)


def comet(ax, p0, p1, c0=SKY_DARK, c1=ROSE_DARK, lw=(0.2, 1.1), n=24,
          alpha=(0.05, 0.75), zorder=4, bend=0.0):
    """Tapered gradient segment from p0 (faint, thin) to p1 (bold)."""
    t = np.linspace(0, 1, n)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    mid = (p0 + p1) / 2 + bend * np.array([-(p1 - p0)[1], (p1 - p0)[0]])
    pts = ((1 - t)[:, None] ** 2 * p0 + 2 * ((1 - t) * t)[:, None] * mid
           + (t ** 2)[:, None] * p1)
    seg = np.stack([pts[:-1], pts[1:]], 1)
    a0, a1 = np.asarray(to_rgb(c0)), np.asarray(to_rgb(c1))
    cols = [(*(a0 * (1 - s) + a1 * s), alpha[0] + (alpha[1] - alpha[0]) * s)
            for s in t[:-1]]
    widths = lw[0] + (lw[1] - lw[0]) * t[:-1]
    ax.add_collection(LineCollection(seg, colors=cols, linewidths=widths,
                                     capstyle="round", zorder=zorder))


def ring(ax, x, y, color, s=26, zorder=6, lw=0.9):
    ax.scatter(x, y, s=s, facecolor="white", edgecolor=color, lw=lw,
               zorder=zorder)
    ax.scatter(x, y, s=s * 0.18, color=color, lw=0, zorder=zorder + 0.1)


def label(ax, x, y, text, color=INK, size=5.4, ha="center", va="center",
          italic=True, zorder=8, **kw):
    return ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=color,
                   style="italic" if italic else "normal", zorder=zorder,
                   bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.25",
                             fc="white", ec="none", alpha=0.85), **kw)


def place_labels(ax, items, radii=(1.6, 2.4, 3.2, 4.2, 5.4), n_ang=16):
    """Place labels near anchors where they cover no points, text or edges.

    items: (x, y, text, kwargs-for-label). Positions are searched on rings
    around each anchor (radii in data units); greedy, in the given order.
    """
    from matplotlib.collections import PathCollection
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = []
    for c in ax.collections:
        if isinstance(c, PathCollection) and len(c.get_offsets()):
            xy = c.get_offset_transform().transform(c.get_offsets())
            s = c.get_sizes()
            rad = np.broadcast_to(np.sqrt(s if len(s) else [20]) / 2
                                  * fig.dpi / 72, (len(xy),))
            pts.append(np.c_[xy, rad])
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    paths = [l.get_transform().transform(l.get_xydata()) for l in ax.lines
             if l.get_visible() and l.get_linestyle() not in ("None", "")]
    taken = [t.get_window_extent(r) for t in ax.texts]
    axb = ax.bbox
    out = []
    for x, y, text, kw in items:
        best = None
        cands = [(0.0, 0.0)] + [(rr * np.cos(a_), rr * np.sin(a_) * 0.8)
                                for rr in radii
                                for a_ in np.linspace(0, 2 * np.pi, n_ang,
                                                      endpoint=False)]
        t = label(ax, x, y, text, **kw)
        for k, (dx, dy) in enumerate(cands):
            t.set_position((x + dx, y + dy))
            bb = t.get_window_extent(r).padded(1.5)
            if bb.x0 < axb.x0 or bb.x1 > axb.x1 or bb.y0 < axb.y0 or bb.y1 > axb.y1:
                continue
            cx = np.clip(pts[:, 0], bb.x0, bb.x1)
            cy = np.clip(pts[:, 1], bb.y0, bb.y1)
            hit = int((np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) < pts[:, 2]).sum())
            clash = sum(bb.overlaps(o) for o in taken) + \
                sum(_segments_hit(P, bb) for P in paths)
            score = hit + 1000 * clash + 0.01 * k
            if best is None or score < best[0]:
                best = (score, dx, dy)
        t.set_position((x + best[1], y + best[2]))
        taken.append(t.get_window_extent(r))
        out.append(t)
    return out


def check_overlaps(fig, name, tol=0, margin=1.0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axis_labels = {id(a.xaxis.label) for a in fig.axes} | \
                  {id(a.yaxis.label) for a in fig.axes}
    ticks = {id(t) for a in fig.axes
             for t in a.get_xticklabels() + a.get_yticklabels()}
    texts = [t for t in fig.findobj(mpl.text.Text)
             if t.get_visible() and t.get_text().strip()]
    boxes = [(t, t.get_window_extent(r).padded(margin)) for t in texts]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ids = {id(boxes[i][0]), id(boxes[j][0])}
            if ids & axis_labels and ids & ticks:
                continue
            a, b = boxes[i][1], boxes[j][1]
            if a.overlaps(b):
                ov = (min(a.x1, b.x1) - max(a.x0, b.x0)) * \
                     (min(a.y1, b.y1) - max(a.y0, b.y0))
                if ov > tol:
                    print(f"  [{name}] overlap: {boxes[i][0].get_text()!r}"
                          f" <> {boxes[j][0].get_text()!r}")
    fb = fig.bbox
    for t, bb in boxes:
        if bb.x0 < fb.x0 - 2 or bb.x1 > fb.x1 + 2 or bb.y1 > fb.y1 + 2:
            print(f"  [{name}] off-canvas: {t.get_text()!r}")
    check_marks(fig, name, r, texts)


def _segments_hit(P, box):
    """True if the display-space polyline P crosses the box."""
    if len(P) == 0:
        return False
    inside = ((P[:, 0] > box.x0) & (P[:, 0] < box.x1) &
              (P[:, 1] > box.y0) & (P[:, 1] < box.y1))
    if inside.any():
        return True
    for (x0, y0), (x1, y1) in zip(P[:-1], P[1:]):
        for t in np.linspace(0, 1, 12):
            x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            if box.x0 < x < box.x1 and box.y0 < y < box.y1:
                return True
    return False


def check_marks(fig, name, r, texts):
    """Text/legend boxes against scatter points, lines and patch outlines."""
    from matplotlib.collections import PathCollection
    from matplotlib.legend import Legend
    from matplotlib.patches import PathPatch, FancyBboxPatch, Rectangle
    legends = [l for l in fig.findobj(Legend)]
    in_leg = {id(o) for l in legends for o in l.findobj()}
    marks = []
    for ax in fig.axes:
        grid = {id(l) for l in ax.get_xgridlines() + ax.get_ygridlines()}
        for c in ax.collections:
            if isinstance(c, PathCollection) and len(c.get_offsets()):
                xy = c.get_offset_transform().transform(c.get_offsets())
                s = c.get_sizes()
                rad = np.sqrt(s if len(s) else [20]) / 2 * fig.dpi / 72
                rad = np.broadcast_to(rad, (len(xy),))
                marks.append(("pts", c, xy, rad))
            elif isinstance(c, LineCollection) and c.get_visible():
                segs = [s for s in c.get_segments() if len(s)]
                if segs:
                    P = c.get_transform().transform(np.concatenate(segs))
                    marks.append(("curve", c, P, None))
        for l in ax.lines:
            if id(l) in grid or not l.get_visible() or l.get_linestyle() in ("None", ""):
                continue
            P = l.get_transform().transform(l.get_xydata())
            marks.append(("line", l, P, None))
        for p in ax.patches:
            if isinstance(p, (PathPatch, FancyBboxPatch)) and not isinstance(p, Rectangle):
                P = p.get_transform().transform(p.get_path().interpolated(20).vertices) \
                    if isinstance(p, PathPatch) else \
                    p.get_transform().transform(p.get_path().vertices)
                marks.append(("edge", p, P, None))
    boxes = [(t, t.get_window_extent(r).padded(-0.5)) for t in texts
             if id(t) not in in_leg]
    boxes += [(l, l.get_window_extent(r).padded(-1)) for l in legends]
    ticks = {id(t) for a in fig.axes
             for t in a.get_xticklabels() + a.get_yticklabels()}
    for obj, box in boxes:
        if id(obj) in ticks:
            continue
        for kind, m, P, rad in marks:
            if id(m) in in_leg:
                continue
            if kind == "pts":
                cx = np.clip(P[:, 0], box.x0, box.x1)
                cy = np.clip(P[:, 1], box.y0, box.y1)
                d = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
                if (d < rad * 0.8).any():
                    lab = obj.get_text() if hasattr(obj, "get_text") else "legend"
                    print(f"  [{name}] mark overlap: {lab!r} <> points"
                          f" ({int((d < rad * 0.8).sum())})")
            elif _segments_hit(P, box):
                lab = obj.get_text() if hasattr(obj, "get_text") else "legend"
                print(f"  [{name}] mark overlap: {lab!r} <> {kind}")


def save(fig, name):
    check_overlaps(fig, name)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight",
                    pad_inches=0.02, dpi=400 if ext == "png" else None)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")
