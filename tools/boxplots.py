"""Seed distributions for each configuration and hospital."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Rectangle

from figure_style import COLORS, INK, META, PAPER, RULE, paper_figure, plt
from study import FAMILIES, LABELS, SOURCE, Study, display_order, leaders
from transfer import FIVE, SITES, check

PANELS = (SOURCE, *SITES)
LIMITS = {
    "f1": [(0, 70), (0, 30), (0, 70), (0, 50), (0, 26)],
    "auroc": [(80, 100), (50, 80), (70, 100), (80, 100), (70, 100)],
}


def glyph(ax: plt.Axes, row: float, values: list[float], color: str) -> None:
    """Show five seed observations, quartiles, median and the entire range."""
    check(len(values) == len(FIVE), "missing seed")
    low, q1, mid, q3, high = sorted(values)
    ax.plot([low, high], [row, row], color=color, lw=.82, marker="|", ms=3.7, mew=.72)
    ax.add_patch(Rectangle((q1, row - .255), q3 - q1, .51, facecolor=color,
                           edgecolor="none", alpha=.26, zorder=3))
    ax.add_patch(Rectangle((q1, row - .255), q3 - q1, .51, fill=False,
                           edgecolor=color, lw=.76, zorder=3))
    ax.plot([mid, mid], [row - .26, row + .26], lw=1.15, color=INK, zorder=4)
    # Vertical offsets encode seed order and preserve all x values, including ties.
    ax.scatter(values, row + np.linspace(-.29, .29, len(values)), s=7.5,
               c=color, edgecolor="white", linewidth=.32, zorder=5, clip_on=False)


def panel(fig: plt.Figure, d: Study, names: list[str], metric: str, bottom: float,
          height: float, full: bool) -> None:
    top = height + bottom
    label = "F1 (%)" if metric == "f1" else "AUROC (%)"
    fig.text(.015, top + .085/fig.get_figheight(), label, fontsize=10,
             fontweight="bold", va="baseline", ha="left")
    start, stride = (.207, .160) if full else (.191, .163)
    for i, h in enumerate(PANELS):
        ax = fig.add_axes([start + stride * i, bottom, .135 if full else .139, height])
        lo, hi = ((0, 70) if metric == "f1" else (25, 100)) if full else LIMITS[metric][i]
        if full:
            bounds = [j - .5 for j in range(1, len(names)) if d.family[names[j]] != d.family[names[j-1]]]
            for y in bounds:
                ax.axhline(y, color="#858B8E", lw=.68)
        ax.set_ylim(len(names) - .5, -.5)
        ax.set_xlim(lo - .05 * (hi - lo), hi + .05 * (hi - lo))
        ax.set_title(LABELS[h], color=INK, pad=5, fontsize=9.3, fontweight="bold")
        ax.spines[:].set_visible(False)
        ax.set_xticks(np.linspace(lo, hi, 3), [f"{x:g}" for x in np.linspace(lo, hi, 3)])
        ax.set_yticks([])
        ax.tick_params(axis="x", length=0, labelsize=8.35, pad=3)
        ax.grid(axis="x", color=RULE, lw=.48, zorder=0)
        for j, m in enumerate(names):
            family = FAMILIES.index(d.family[m])
            color = COLORS[family]
            if j % 2 == 0:
                ax.axhspan(j - .49, j + .49, color="#F4F5F5", lw=0, zorder=-1)
            if not i:
                name = d.meta[m]["label"]
                if full and (family in (2, 3)):
                    name += " (FT)" if family == 2 else " (LP)"
                ax.text(-.08, j, name, transform=ax.get_yaxis_transform(), color=INK,
                        fontsize=8.5 if full else 8.9, va="center", ha="right")
            values = [100 * v for v in d.scores(m, h, metric)]
            check(min(values) >= lo and max(values) <= hi, (h, m, metric, min(values), max(values)))
            glyph(ax, j, values, color)


def boxplots(d: Study) -> None:
    fig = paper_figure(figsize=(6.75, 3.43))
    pool = list(leaders(d))
    for k, y in (("f1", .575), ("auroc", .051)):
        panel(fig, d, pool, k, y, .356, False)
    fig.savefig(PAPER / "boxplots.pdf", metadata=META)
    fig.savefig(PAPER / "boxplots.png", dpi=320)
    plt.close(fig)
    for k in ("f1", "auroc"):
        fig = paper_figure(figsize=(6.75, 7.42))
        panel(fig, d, display_order(d), k, .033, .926, True)
        fig.savefig(PAPER / f"all_{k}.pdf", metadata=META)
        plt.close(fig)


if __name__ == "__main__":
    boxplots(Study())
