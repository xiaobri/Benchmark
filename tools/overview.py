"""Benchmark overview and empirical ranking plots in publication units."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle

from study import FAMILIES, HOSPITALS, LABELS, MACRO, SOURCE, Study, ranks, spearman
from transfer import FIVE, ROOT, check

PAPER = ROOT / "paper"
INK, MUTED, RULE = "#182B3D", "#435871", "#DBE3EA"
COLORS = ("#D1531E", "#00796D", "#2469B5", "#815094")
MARKS = ("o", "^", "D", "s")
TEAL, RUST, BLUE = COLORS[1], COLORS[0], COLORS[2]
META = {"CreationDate": None, "ModDate": None}
mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
                     "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8599A7", "axes.linewidth": .6,
                     "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "xtick.major.width": .6, "ytick.major.width": .6})


def title(fig: plt.Figure, x: float, y: float, heading: str) -> None:
    fig.text(x, y, heading, fontweight="bold", fontsize=9.2, ha="left", va="top")


def legend(fig: plt.Figure, bench: Study, y: float) -> None:
    handles = []
    for family, color, symbol in zip(FAMILIES, COLORS, MARKS):
        count = list(bench.family.values()).count(family)
        if count:
            handles.append(Line2D([], [], color=color, marker=symbol, ms=4.1, lw=1.35,
                                  label=f"{family} ({count})"))
    fig.legend(handles=handles, ncol=len(handles), frameon=False, loc="center",
               bbox_to_anchor=(.5, y), handlelength=1.2, handletextpad=.39, columnspacing=1.1,
               fontsize=7.45, borderpad=0)


def site_ranks(bench: Study) -> None:
    fig = plt.figure(figsize=(6.75, 3.08))
    legend(fig, bench, .949)
    left = fig.add_axes([.075, .156, .89, .725])
    steps = np.arange(len(HOSPITALS))
    ranking = [ranks(bench.column(h)) for h in HOSPITALS]
    n = len(bench.models)
    left.set_xlim(-.15, 5.15)
    left.set_ylim(n + 1, 0)
    left.spines[:].set_visible(False)
    left.set_yticks([1, 10, 20, 30, n])
    left.tick_params(axis="both", length=0, pad=3)
    left.set_ylabel("F1 rank", labelpad=2)
    left.set_xticks(steps, [LABELS[h] for h in HOSPITALS])
    for step in steps:
        left.axvline(step, lw=.65, color=RULE)
    ts = np.linspace(0., 1., 40)
    # Each cubic has its endpoints at the two observed ranks and a flat tangent
    # at both ends. Between-site segments serve solely as visual guides.
    x = np.concatenate([i + ts for i in steps[:-1]])
    t = ts**2 * (3 - 2 * ts)
    for family, color, mark in list(zip(FAMILIES, COLORS, MARKS))[::-1]:
        for m in bench.models:
            if bench.family[m] != family:
                continue
            raw = np.array([r[m] for r in ranking])
            smooth = np.concatenate([a + (b - a) * t for a, b in zip(raw, raw[1:])])
            left.plot(x, smooth, lw=.88, color=color, alpha=.68)
            left.plot(steps, raw, ls="", marker=mark, ms=2.7, mec="white", mew=.28, color=color, zorder=3)
    for j, h in enumerate(HOSPITALS):
        rho = spearman(bench.column(SOURCE), bench.column(h))
        left.text(j, -.145, f"{rho:.2f}" if j else "ρ", transform=left.get_xaxis_transform(),
                  ha="center", va="center", fontsize=8, fontweight="bold",
                  color=RUST if rho < .75 else MUTED)
    fig.savefig(PAPER / "site_ranks.pdf", metadata=META)
    plt.close(fig)


def rank_comparison(bench: Study) -> None:
    fig = plt.figure(figsize=(6.75, 2.50))
    title(fig, .003, .991, "(a)  From Xiehe to four hospitals")
    title(fig, .476, .991, "(b)  Which image backbone ranks first?")
    ax = fig.add_axes([.076, .186, .337, .683])
    ax.set(xlim=(0, 71), ylim=(0, 42), xticks=[0, 20, 40, 60], yticks=range(0, 50, 10))
    ax.grid(lw=.5, color=RULE)
    ax.set_xlabel("Xiehe validation F1 (%)", labelpad=2)
    ax.set_ylabel("Four-site F1 (%)", labelpad=2)
    x, y = bench.column(SOURCE), bench.column(MACRO)
    ax.plot([0, 76], [0, 38], lw=.8, color=MUTED, ls=(0, (3, 2)))
    ax.text(.963, .18, "½ Xiehe F1", transform=ax.transAxes, ha="right", color=MUTED, fontsize=7.4)
    ax.plot([.593, .665], [.205, .205], lw=.85, color=MUTED, ls=(0, (3, 2)), transform=ax.transAxes)
    ax.text(.96, .05, f"ρ = {spearman(x, y):.2f}", transform=ax.transAxes, ha="right", fontsize=8.5)
    for j, (family, color, mark) in enumerate(zip(FAMILIES, COLORS, MARKS)):
        members = [m for m in x if bench.family[m] == family]
        ax.plot([x[m] * 100 for m in members], [y[m] * 100 for m in members],
                marker=mark, ms=5.6, ls="", mfc=color, mec="white", mew=.52, zorder=4)
        ax.plot(.043, .928 - .094*j, marker=mark, ms=4.5, mfc=color, mec="white",
                mew=.3, transform=ax.transAxes, clip_on=False)
        ax.text(.092, .928 - .094*j, f"{family} ({len(members)})", va="center",
                transform=ax.transAxes, fontsize=7.45, bbox=dict(fc="white", ec="none", pad=.2))
    track = fig.add_axes([.47, .055, .53, .767])
    track.set(xlim=(0, 1), ylim=(11.7, .3))
    track.axis("off")
    pool = bench.column(SOURCE, family="Image backbones")
    models = sorted(pool, key=pool.get, reverse=True)
    dest = ranks({m: y[m] for m in models})
    colors = {models[0]: "#AC420E", max(models, key=y.get): "#056A69"}
    for p, label, align in [(.018, "Backbone", "left"), (.454, "Xiehe", "right"),
                            (.628, "Rank", "center"), (.989, "Four sites", "right")]:
        track.text(p, 1.025, label, ha=align, transform=track.transAxes,
                   fontsize=8, fontweight="bold", va="bottom")
    track.axhline(.37, color=MUTED, lw=.68)
    track.axhline(11.62, color=MUTED, lw=.68)
    for i, m in enumerate(models, 1):
        track.axhline(i+.5, xmax=.46, color=RULE, lw=.35, zorder=0)
        j = dest[m]
        color = colors.get(m, MUTED)
        weight = "bold" if m in colors else "normal"
        track.text(.018, i, bench.meta[m]["label"], va="center", color=color,
                   fontsize=7.7, fontweight=weight)
        for px, py, score in [(.454, i, x[m]), (.978, j, y[m])]:
            track.text(px, py, f"{score*100:.2f}", ha="right", va="center",
                       color=color, fontweight=weight, fontsize=7.7)
        t = np.linspace(0, 1, 100)
        z = 4 if m in colors else 2
        line = colors.get(m, "#9EB0BF")
        track.plot(.495+.326*t, i+(j-i)*t**2*(3-2*t), lw=1.65 if m in colors else .83,
                   zorder=z, color=line)
        track.plot([.495, .821], [i, j], ls="", marker="s" if m == models[0] else "o",
                   ms=4.5 if m in colors else 3.6, mfc=line, mec="white", mew=.45, zorder=z+1)
    fig.savefig(PAPER / "rank_comparison.pdf", metadata=META)
    plt.close(fig)


def electrode_schematic(ax: plt.Axes, x: float, y: float) -> None:
    """Stylized 19-electrode plan and illustrative traces. No patient input."""
    outline = "#214E70"
    radius = 25
    for side in (-1, 1):
        ax.add_patch(Ellipse((x + side * radius, y), 6.6, 12.2, ec=outline, fc="#E2EFF7", lw=.95))
    ax.add_patch(Polygon([(x - 5, y + 23), (x, y + 30), (x + 5, y + 23)],
                         fc="#E2EFF7", ec=outline, lw=.95, joinstyle="round"))
    ax.add_patch(Circle((x, y), radius, ec=outline, fc="#F3F9FD", lw=1.25))
    for r in (10.6, 20.5):
        ax.add_patch(Circle((x, y), r, ec="#ACC4D7", fc="none", lw=.48, ls=(0, (2, 2))))
    for a in (0, np.pi/2):
        ax.plot([x - radius*np.cos(a), x + radius*np.cos(a)],
                [y - radius*np.sin(a), y + radius*np.sin(a)], color="#ACC4D7", lw=.55)
    # Outer ring and inner 3 x 3 cross, with five example channels emphasized.
    coords = [(x + 20.5*np.cos(a), y + 20.5*np.sin(a))
              for a in np.arange(10) * np.pi/5]
    coords += [(x + dx, y + dy) for dx in (-9.5, 0, 9.5) for dy in (-10.6, 0, 10.6)]
    check(len(coords) == 19, "electrode count")
    active = (2, 1, 0, 9, 8)
    for i, pos in enumerate(coords):
        ax.add_patch(Circle(pos, 2.05, fc=outline if i not in active else BLUE,
                            ec="white", lw=.48, zorder=5))
    # Schematic, deterministic signals. Use different phases, envelopes and peaks.
    time = np.linspace(0, 1, 285)
    rng = np.random.default_rng(1729)
    for i, index in enumerate(active):
        px, py = coords[index]
        baseline = y + (2-i)*10
        start = x + 38
        ax.plot([px, x + 31, start], [py, baseline, baseline], color="#6797BF", lw=.7)
        trace = (np.sin(2*np.pi*(7+i)*time + .68*i) * (.6 + .3*np.cos(11*time+i))
                 + .42*np.sin(2*np.pi*(17+i)*time + i)
                 + .25*np.sin(2*np.pi*29*time) + rng.normal(0, .17, len(time)))
        trace += 1.65 * np.exp(-((time - .36 - i*.075)/.075)**2) * np.sin(2*np.pi*11*time)
        ax.plot(start + time*51, baseline + 1.55*trace, color=BLUE, lw=.64)
    ax.plot([x + 38, x + 89], [y - 29]*2, color=MUTED, lw=.55, marker="|", ms=2.4)


def family_symbol(ax: plt.Axes, idx: int, x: float, y: float) -> None:
    """Four compact vector diagrams for the input and training conventions."""
    c = COLORS[idx]
    if idx == 0:
        for j in range(3):
            dx = x - 6 + j*3
            ax.add_patch(Polygon([(dx, y-3.5), (dx+6, y-5.5), (dx+6, y+3.5), (dx, y+5.5)],
                                 ec=c, fc="#FFE5CF", lw=.85))
    if idx == 1:
        t = np.linspace(-7, 7, 120)
        for dy in [-3.5, 0, 3.5]:
            v = 1.3*np.sin(1.4*t + .3*dy) * np.exp(-.034*t**2)
            ax.plot(x+t, y+dy+v, color=c, lw=.85)
    if idx == 2:
        for j, val in enumerate([-2.9, 2.3, -.4]):
            yy = y + (j-1)*4
            ax.plot([x-6, x+6], [yy]*2, color=c, lw=.85)
            ax.add_patch(Circle((x+val, yy), 1.4, facecolor="white", edgecolor=c, lw=.85, zorder=4))
    if idx == 3:
        for pos in (-4, 0, 4):
            ax.plot([x-5, x+4], [y+pos, y], color=c, lw=.75)
            ax.add_patch(Circle((x-5, y+pos), 1.25, fc=c, ec="none", zorder=4))
        ax.add_patch(Circle((x+4, y), 2.3, fc="white", ec=c, lw=1.1, zorder=4))


def site_gaps(bench: Study) -> dict[str, float]:
    """F1 difference in percentage points between the two observed winners."""
    src, ext = bench.column(SOURCE), bench.column(MACRO)
    a, b = max(ext, key=ext.get), max(src, key=src.get)
    check((a, b) == ("densenet121", "efficientnet_v2_s"), "illustrated models")
    return {h: 100 * (bench.average(a, h) - bench.average(b, h)) for h in HOSPITALS}


def overview(bench: Study) -> None:
    width, height = 486, 159
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
    ax.axis("off")

    def label(x: float, y: float, value: str, size: float = 8., color: str = INK,
              bold: bool = False, align: str = "left") -> None:
        ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal")

    def wash(x: float, y: float, w: float, h: float, color: str) -> None:
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=-3))

    headings = [(0, 134, "a", "Source EEG", "#1C598F", "#E5F1FA"),
                (145, 135, "b", "Model selection", "#644195", "#EFEAFA"),
                (291, 195, "c", "Cross-hospital transfer", "#006A60", "#DCF2EC")]
    for x, w, letter, phrase, color, tint in headings:
        wash(x, height-20, w, 20, tint)
        wash(x, height-20, 19, 20, color)
        label(x+9.5, height-9.5, letter, 10, "white", True, "center")
        label(x+25, height-10, phrase, 9.1, color, True)
        ax.plot([x, x+w], [1, 1], c=color, lw=.85)
    for x in (139.5, 285.5):
        ax.plot([x, x], [7, 131], color=RULE, lw=.65)
        ax.plot([x-2, x+1.5, x-2], [153, 149, 145], lw=1.25, c="#8FA1B5")
    label(67, 125, "Xiehe", 9.4, INK, True, "center")
    electrode_schematic(ax, 36, 87)
    label(67, 47.5, "19 channels   ·   4 s windows", 7.7, MUTED, False, "center")
    ax.plot([6, 128], [38]*2, lw=.55, color=RULE)
    for y, title_, n in [(27, "Training", 731610), (12, "Validation", 166079)]:
        label(7, y, title_)
        label(127, y, f"{n:,}", 8.5, BLUE, True, "right")
    label(212.5, 125, f"{len(bench.models)} configurations", 9, INK, True, "center")
    for i, (family, short) in enumerate(zip(FAMILIES, ("Image backbones", "EEG / time series",
                                                        "Fine-tuned EEG", "Frozen probes"))):
        y = 105-16*i
        family_symbol(ax, i, 157, y)
        label(170, y, short, 7.95)
        label(274, y, str(list(bench.family.values()).count(family)), 8.5, COLORS[i], True, "right")
    ax.plot([151, 274], [44]*2, lw=.55, color=RULE)
    label(212.5, 31, f"{len(FIVE)} seeds  ×  30 epochs", 8.1, INK, True, "center")
    label(212.5, 14, "AP checkpoint  ·  F1 cutoff", 7.5, MUTED, False, "center")
    label(388.5, 125, "DenseNet-121  −  EfficientNetV2-S", 8.35, INK, True, "center")
    x0, step = 374, 9.2
    gaps = site_gaps(bench)
    wash(291, 27, 195, 16, "#EAF5F2")
    for i, h in enumerate(HOSPITALS):
        y = 110-15*i
        gap = gaps[h]
        color = TEAL if gap > 0 else RUST
        label(297, y, "4-site mean" if h == MACRO else LABELS[h], 7.85, INK, h in (SOURCE, MACRO))
        ax.barh(y, step*gap, height=7.4, left=x0, color=color, lw=0)
        label(482, y, f"{gap:+.2f}".replace("-", "−"), 8.1, color, True, "right")
    ax.plot([x0, x0], [29, 116], color=INK, lw=.65)
    ax.plot([296, 482], [102.5]*2, ls=(0, (3, 2)), color="#9AABBA", lw=.55)
    label(388.5, 14, "Difference in F1 (percentage points)", 7.65, MUTED, False, "center")
    fig.savefig(PAPER / "overview.pdf", metadata=META)
    fig.savefig(PAPER / "overview.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    overview(Study())
