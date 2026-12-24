"""Paired score distributions for the 26 configurations in Table 2."""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figure_style import INK, MUTED, RULE, paper_figure, plt
from transfer import check
from tuning import METRICS, summaries
from tuning_figure import STYLE, save

DOMAINS = (("Xiehe validation", ""), ("Four-site mean", "external_"))


def paired_scores() -> np.ndarray:
    """Percent scores by domain, metric, Table 2 configuration and training condition."""
    rows, _ = summaries()
    scores = np.empty((len(DOMAINS), len(METRICS), len(rows), 2))
    for i, (_, prefix) in enumerate(DOMAINS):
        for j, metric in enumerate(METRICS):
            key = prefix + metric
            scores[i, j] = [[100*r["baseline_" + key], 100*r[key]] for r in rows]
    return scores


def violin_curves(pair: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Use one bandwidth and one density scale for both halves of a panel."""
    bandwidth = np.mean([np.std(v, ddof=1) for v in pair.T]) * len(pair)**(-.2)
    check(bandwidth > 0, "No variation in paired scores")
    curves = []
    for values in pair.T:
        # Reflect at 0 and 100 percent and draw only over the observed range.
        grid = np.linspace(values.min(), values.max(), 301)
        reflected = np.concatenate([values, -values, 200-values])
        distance = (grid[:, None]-reflected) / bandwidth
        density = np.exp(-.5*distance**2).sum(axis=1) / (len(values)*bandwidth)
        curves.append((grid, density))
    return curves


def marker_positions(pair: np.ndarray, span: float) -> np.ndarray:
    """Separate nearby points horizontally without changing scores or pair order."""
    offsets = np.zeros_like(pair)
    for column, values in enumerate(pair.T):
        prior = []
        for i in np.argsort(values):
            occupied = {offsets[j, column] for j in prior if abs(values[i]-values[j]) < .029*span}
            for offset in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5):
                if offset not in occupied:
                    offsets[i, column] = offset
                    break
            prior.append(i)
    return np.array([-.28, .28]) + .042*offsets


def panel(ax: plt.Axes, pair: np.ndarray, ticks: np.ndarray) -> None:
    check(ticks[0] <= pair.min() and pair.max() <= ticks[-1], "Violin score outside axis")
    ax.set_xlim(-1.04, 1.04)
    ax.set_ylim(ticks[0], ticks[-1])
    ax.set_yticks(ticks)
    ax.tick_params(axis="y", labelsize=8.6, pad=2.4, length=2, width=.42)
    ax.set_xticks([])
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#8F999F")
        ax.spines[spine].set_linewidth(.48)
    ax.grid(axis="y", color="#E1E5E8", lw=.43, ls=(0, (2, 2.2)))

    x = marker_positions(pair, ticks[-1]-ticks[0])
    for positions, scores in zip(x, pair):
        ax.plot(positions, scores, color="#72818D", lw=.52, alpha=.52, zorder=2)

    curves = violin_curves(pair)
    peak = max(density.max() for _, density in curves)
    for k, (y, density) in enumerate(curves):
        color, marker, _ = STYLE[k]
        sign = (-1, 1)[k]
        edge = sign*.47
        outer = edge + sign*.495*density/peak
        ax.fill_betweenx(y, edge, outer, fc=color, alpha=.46, lw=0, zorder=2)
        ax.plot(np.r_[edge, outer, edge, edge], np.r_[y[0], y, y[-1], y[0]],
                color=color, lw=.8, zorder=3)
        q1, median, q3 = np.percentile(pair[:, k], [25, 50, 75])
        center = sign*.535
        ax.add_patch(Rectangle((center-.044, q1), .088, q3-q1,
                               fc="white", ec=INK, lw=.6, zorder=4))
        ax.plot([center-.044, center+.044], [median, median], color=INK, lw=1.15, zorder=5)
        ax.scatter(x[:, k], pair[:, k], s=(10.8, 9.0)[k], marker=marker,
                   facecolor=color, edgecolor="white", lw=.33, zorder=6, alpha=.95, clip_on=False)


def legend(fig: plt.Figure) -> None:
    fig.add_artist(Line2D([.023, .977], [.1, .1], lw=.58, color=RULE, transform=fig.transFigure))
    for x, (color, marker, _), label in zip(
            (.05, .266), STYLE, ("Unified training", "Model-specific tuning")):
        fig.add_artist(Line2D([x], [.05], ms=5.3, mfc=color, mec="white", mew=.36, marker=marker,
                              transform=fig.transFigure))
        fig.text(x+.015, .05, label, va="center", ha="left", fontsize=9.35)
    fig.text(.97, .05, "Scores (%)    ·    F1 and AP scales differ by row",
             fontsize=8.85, va="center", ha="right", color=MUTED)


def draw() -> None:
    scores = paired_scores()
    fig = paper_figure((7.55, 5.10))
    for i, (domain, _) in enumerate(DOMAINS):
        row_ticks = np.arange(0, 71, 10) if i == 0 else np.arange(0, 36, 5)
        for j, metric in enumerate(METRICS):
            ax = fig.add_axes([.047+.331*j, .598-i*.456, .278, .303])
            pair = scores[i, j]
            panel(ax, pair, np.arange(40, 101, 10) if metric == "auroc" else row_ticks)
            letter = chr(ord("a") + len(METRICS)*i + j)
            title = f"({letter})  {domain} · {metric.upper()}"
            ax.text(.5, 1.215, title, transform=ax.transAxes, ha="center", va="center",
                    fontsize=10.8, fontweight="bold")
            delta = pair[:, 1]-pair[:, 0]
            gains = np.count_nonzero(delta > 0)
            label = f"Mean change {delta.mean():+.2f} pp   ·   {gains}/{len(pair)} improved"
            ax.text(.5, 1.073, label, transform=ax.transAxes, ha="center", va="center",
                    color=MUTED, fontsize=8.7)
    legend(fig)
    save(fig, "tuning_violin")


if __name__ == "__main__":
    draw()
