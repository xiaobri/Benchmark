"""Figure 1. Paired circular shifts and the measured changes in discrimination."""
from __future__ import annotations

from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import numpy as np

from direct_report import LABEL, MODELS, PANELS, num
from figure_style import PAPER, paper_figure, plt

NAVY = "#122648"
SLATE = "#405677"
RUST = "#B2482E"
TEAL = "#006F78"


def label(ax: plt.Axes, x: float, y: float, text: str, size: float,
          color: str = NAVY, *, bold: bool = False, align: str = "center") -> None:
    ax.text(x, y, text, fontsize=size, ha=align, va="center", color=color,
            weight="bold" if bold else "normal")


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, radius: float,
        fill: str, edge: str = "none") -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=fill, edgecolor=edge, lw=.8))


def traces() -> tuple[np.ndarray, np.ndarray]:
    """Rotate the same three illustrative signals in four-sample steps."""
    t = np.arange(800) / 800
    i = np.arange(3)[:, None]
    event = .50 * np.exp(-.5 * ((t - .10) / .012)**2) - .30 * np.exp(-.5 * ((t - .13) / .018)**2)
    signal = (.078 * np.sin(2 * np.pi * (8 + i) * t + .7 * i)
              + .040 * np.cos(2 * np.pi * 15 * t) + .052 * np.sin(2 * np.pi * 3 * t + i)
              + event)
    offsets = (72, 132, 24)
    shared = np.roll(signal, 4 * offsets[0], axis=1)
    independent = np.stack([np.roll(row, 4 * u) for row, u in zip(signal, offsets)])
    return shared, independent


def timing_panel(ax: plt.Axes) -> None:
    ax.imshow(plt.imread(PAPER / "eeg_cap.png"), extent=(-6, 65, 104, 33))
    label(ax, 29, 114, "4 s of EEG", 9.4, bold=True)
    label(ax, 29, 125, "19 channels", 8.5, SLATE)

    ax.plot([59, 65], [85, 85], lw=1.15, color=NAVY)
    ax.plot([65, 65], [51, 119], lw=1.15, color=NAVY)
    ax.add_patch(Circle((65, 85), 1.8, color=NAVY))
    for j, signals in enumerate(traces()):
        top = 21 + 68 * j
        ax.plot([65, 73], [top + 30] * 2, lw=1.15, color=NAVY)
        ax.add_patch(Polygon([(70, top + 27), (75, top + 30), (70, top + 33)], fc=NAVY))
        box(ax, 77, top, 99, 60, 6, ("#E7F3FF", "#F0EDFF")[j], ("#6B9BC6", "#9988C6")[j])
        label(ax, 126.5, top + 9, ("Shared shift", "Independent shifts")[j], 9.4, bold=True)
        box(ax, 80, top + 17, 93, 40, 4, "white")
        x = np.linspace(83, 170, signals.shape[1])
        for k, signal in enumerate(signals):
            y = top + 25 + 12 * k
            peak = x[signal.argmax()]
            if j or k == 0:
                box(ax, peak - 4, y - 7, 9, 13 if j else 37, 2, "#FFE5A6")
            wave = y - 10.5 * signal
            ax.plot(x, wave, lw=.88, color=NAVY)
            focus = (x >= peak - 3) & (x <= peak + 5)
            ax.plot(x[focus], wave[focus], lw=1.25, color="#C74817")


def family_icon(ax: plt.Axes, y: float, image: bool) -> None:
    """Stacked image planes and a signal processor denote pretraining domains."""
    if image:
        for k, fill in enumerate(("#F98A54", "#FFC287", "#FFFAE7")):
            box(ax, 196 - 2.5 * k, y - 8 + 2.5 * k, 17, 12, 1.6, fill, NAVY)
        ax.add_patch(Circle((195.5, y + .5), 1.7, fc="#FFAC18"))
        ax.add_patch(Polygon([(192, y + 7.5), (196.8, y + 3), (199, y + 5),
                              (202.5, y + .6), (207, y + 7.5)], fc="#FF945B",
                             ec=NAVY, lw=.65, joinstyle="round"))
    else:
        for pos in (197, 202, 207):
            ax.plot([pos, pos], [y - 10, y + 10], lw=1.2, color=NAVY, zorder=1)
        box(ax, 192, y - 7.5, 20, 15, 2, "#65D0C3", NAVY)
        box(ax, 194, y - 5.5, 16, 11, 1, "#ECFFFB", NAVY)
        ax.plot([195, 198, 200, 202, 204, 206, 209],
                y + np.array([0, 0, -3.5, 3.5, -1, 0, 0]), lw=1, color=TEAL)


def results_panel(ax: plt.Axes, stats: dict) -> None:
    label(ax, 232, 25, "Model", 9.4, bold=True)
    for k, (name, tint, color) in enumerate([("ImageNet CNNs", "#FFF1E6", RUST),
                                             ("EEG encoders", "#E5F7F4", TEAL)]):
        top = 34 + 42 * k
        box(ax, 185, top, 302, 39, 5, tint)
        family_icon(ax, top + 19, k == 0)
        label(ax, 217, top + 7, name, 8.7, color, bold=True, align="left")
        for i in range(2):
            label(ax, 217, top + 19 + 12 * i, LABEL[MODELS[2 * k + i]], 8.3, align="left")

    box(ax, 185, 127, 302, 23, 5, "#EDF1FA")
    label(ax, 232, 133.5, "Change in CNN lead", 8.9, bold=True)
    label(ax, 232, 144.5, "95% paired interval", 7.9, SLATE)
    for j, dataset in enumerate(PANELS[:3]):
        # All three dot plots share the same zero and scale within each column.
        cx = 314 + 68 * j
        zero = cx + 5
        label(ax, cx, 25, LABEL[dataset], 9.4, bold=True)
        for tick in (-20, -10, 0):
            x = zero + 1.6 * tick
            ax.plot([x, x], [35, 114], color="#8D9BAD" if not tick else "#CCD3DA",
                    lw=.75 if not tick else .45, zorder=1)
            label(ax, x, 120, str(tick).replace("-", "−"), 7.3, SLATE)
        for i, model in enumerate(MODELS):
            y = 53 + 42 * (i // 2) + 12 * (i % 2)
            value = num(stats[dataset, model], "change")
            if not -20 <= value <= 4:
                raise ValueError("Update Figure 1 scale")
            color = RUST if i < 2 else TEAL
            end = zero + 1.6 * value
            ax.plot([zero, end], [y, y], lw=2.7, color=color, solid_capstyle="butt")
            ax.plot(end, y, marker="o" if i < 2 else "s", ms=4.3, color=color, mew=0)
            label(ax, cx + 30, y, f"{value:+.1f}".replace("-", "−"), 8.55, align="right")
        row = stats[dataset, "family"]
        delta, low, high = [f"{num(row, key):+.2f}".replace("-", "−")
                            for key in ("change", "change_lo", "change_hi")]
        label(ax, cx, 133.5, delta, 10.1, bold=True)
        label(ax, cx, 144.5, f"[{low}, {high}]", 7.9, SLATE)


def timing_figure(stats: dict) -> plt.Figure:
    """Coordinates are print points from the top left of the title-page figure."""
    fig = paper_figure((6.78, 2.10))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 6.78 * 72), ylim=(2.10 * 72, 0))
    ax.axis("off")
    for x, letter, heading in [(7, "a", "One EEG window, two shifts"),
                               (192, "b", "AUROC change in points (independent minus shared)")]:
        ax.add_patch(Circle((x, 8), 6.8, fc=NAVY))
        label(ax, x, 7.2, letter, 10.8, "white", bold=True)
        label(ax, x + 11, 8, heading, 10.6, bold=True, align="left")
    timing_panel(ax)
    results_panel(ax, stats)
    return fig
