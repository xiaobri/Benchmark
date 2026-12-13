"""Paired site profiles from the measured five-seed distributions."""
from __future__ import annotations

from statistics import mean

import numpy as np
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

from figure_style import INK, META, MUTED, PAPER, RULE, RUST, TEAL, paper_figure, plt
from study import FINE, LABELS, SOURCE, Study
from transfer import SITES, check

AXES = (SOURCE, *SITES)
LIMITS = {"f1": (0, 50), "auroc": (40, 100)}
STYLE = ((RUST, "o", (0, (2.4, 1.5))), (TEAL, "s", "solid"))
WIDTH, HEIGHT = 236, 332


def profiles(d: Study, model: str, metric: str) -> tuple[np.ndarray, float]:
    """Rows correspond to the frozen and updated versions of the same encoder."""
    check(model in FINE, "paired input normalization required")
    scores = np.array([[d.average(m, h, metric) for h in AXES]
                       for m in ("probe_" + model, model)]) * 100
    low, high = LIMITS[metric]
    check(low <= scores.min() and scores.max() <= high, (model, metric, scores))
    return scores, mean(scores[1, 1:] - scores[0, 1:])


def draw_profile(ax: plt.Axes, x: float, y: float, label: str, values: np.ndarray,
                 delta: float, metric: str) -> None:
    theta = np.pi / 2 - np.arange(5) * 2 * np.pi / 5
    vectors = np.column_stack([np.cos(theta), np.sin(theta)])
    center = np.array([x, y])
    low, high = LIMITS[metric]
    r = 33.5
    for level in range(low + 10, high + 1, 10):
        scaled = r * (level-low) / (high-low)
        outline = center + scaled * vectors[[0, 1, 2, 3, 4, 0]]
        ax.plot(*outline.T, lw=.65 if level == high else .43,
                color="#858B90" if level == high else "#D1D6D8", zorder=1)
    for v in vectors:
        ax.plot(*np.vstack([center, center + r*v]).T, color="#AEB5B8", lw=.48, zorder=1)
    offsets = [(0, 40), (42, 17.5), (23, -33), (-23, -33), (-42, 17.5)]
    for site, (dx, dy) in zip(AXES, offsets):
        ax.text(x + dx, y + dy, LABELS[site], ha="center", va="center",
                fontsize=8.1, color=MUTED)
    for i in (1, 0):
        col, marker, ls = STYLE[i]
        pts = center + ((values[i] - low) / (high - low))[:, None] * r * vectors
        loop = pts[[0, 1, 2, 3, 4, 0]]
        ax.fill(*loop.T, fc=col, alpha=.085, lw=0, zorder=2)
        ax.plot(*loop.T, color=col, lw=1.05, ls=ls, zorder=3, solid_joinstyle="round")
        ax.plot(*pts.T, ls="", marker=marker, ms=3.5, mfc=col, mec="white", mew=.43, zorder=4)
    texts = [TextArea(label, textprops=dict(fontsize=9.15, fontweight="bold", color=INK)),
             TextArea(f"{delta:+.2f}", textprops=dict(fontsize=9.15, color=TEAL))]
    name = HPacker(children=texts, align="baseline", pad=0, sep=4.)
    ax.add_artist(AnnotationBbox(name, (x, y-46), frameon=False, pad=0))


def radar_figure(d: Study, metric: str) -> None:
    fig = paper_figure(figsize=(WIDTH/72, HEIGHT/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.axis("off")
    lo, hi = LIMITS[metric]
    ax.text(3, HEIGHT-8, metric.upper() + " (%)", weight="bold", color=INK, va="center", fontsize=10)
    ax.text(WIDTH-3, HEIGHT-8, f"{lo}–{hi}%  ·  rings every 10 pp", color=MUTED, fontsize=8.65,
            va="center", ha="right")
    for x, name, (color, marker, ls) in zip([16, 127], ["Frozen probe", "Fine-tuned"], STYLE):
        ax.plot([x, x+20], [HEIGHT-20]*2, color=color, lw=1.25, ls=ls)
        ax.plot(x+10, HEIGHT-20, marker=marker, ms=4.3, mfc=color, mec="white", mew=.4)
        ax.text(x+25, HEIGHT-20, name, fontsize=9.2, ha="left", va="center", color=INK)
    for i, model in enumerate(FINE):
        row, col = divmod(i, 2)
        data, diff = profiles(d, model, metric)
        draw_profile(ax, 58 + col*120, HEIGHT-77-row*101, d.meta[model]["label"], data, diff, metric)
    for line in (HEIGHT-28, HEIGHT-130.5, HEIGHT-231.5):
        ax.plot([3, WIDTH-3], [line]*2, color=RULE, lw=.55)
    fig.savefig(PAPER / f"radar_{metric}.pdf", metadata=META)
    fig.savefig(PAPER / f"radar_{metric}.png", dpi=320)
    plt.close(fig)


def radars(d: Study) -> None:
    for metric in LIMITS:
        radar_figure(d, metric)


if __name__ == "__main__":
    radars(Study())
