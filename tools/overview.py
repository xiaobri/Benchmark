"""Benchmark overview and empirical ranking plots in publication units."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from input_controls import STEPS
from study import FAMILIES, HOSPITALS, LABELS, MACRO, SOURCE, Study, ranks, spearman
from transfer import FIVE, ROOT, SITES, check, read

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


PAIR = ("efficientnet_v2_s", "cbramod")
INTERVENTIONS = ("joint_shift", *(f"partial_{k}" for k in STEPS), "separate_shifts")
PAIR_INKS = ("#B94817", "#175BA8")
GRAPHITE = "#24374C"


def timing_profiles() -> np.ndarray:
    """AUROC in percentage points. Axes are model, site, treatment and seed."""
    rows = {(r["model"], r["site"], r["condition"]): r for r in read("input_controls")}
    values = np.array([[[[float(rows[m, h, c][f"seed{s}"]) for s in FIVE]
                         for c in INTERVENTIONS] for h in SITES] for m in PAIR])
    check(np.all((values >= 0) & (values <= 1)), "sensitivity scores")
    return 100 * values


def traces(ax: plt.Axes, center: float, top: float, mode: int) -> None:
    """Identical periodic signals with different phase offsets, entirely synthetic."""
    t = np.arange(320) / 320
    width = 73.
    offsets = ((.17, .17, .17), (.17, -.13, .17), (.17, -.13, .47))[mode]
    for j, offset in enumerate(offsets):
        peak = .32 + offset
        u = 2 * np.pi * (t - offset)
        base = (.87*np.sin(7*u + 2*j) + .61*np.cos(13*u+j)
                + .4*np.sin(22*u+.2*j) + .48*np.sin(3*u-.5*j))
        z = (t - peak) / .024
        pulse = (1 - z*z) * np.exp(-.5*z*z)
        y = top - 10*j
        ax.add_patch(Rectangle((center + width*(peak-.57), y-4.95), width*.14, 10,
                               facecolor="#DAD6F8", lw=0))
        ax.plot(center + width*(t-.5), y + base*.72 + pulse*(4.4-.2*j),
                color="#4E4C90", lw=.8, solid_capstyle="round")


def overview(bench: Study) -> None:
    """Aligned lead perturbations, the paired ranking reversal and its site detail."""
    width, height = 486, 168
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    scores = timing_profiles()
    means = scores.mean(axis=(1, 3))
    levels = np.array([0, *STEPS, 18])
    xs = 46 + levels * 11.7
    spread = scores.mean(axis=1).std(axis=-1, ddof=1)

    def label(x: float, y: float, s: str, size: float = 8.1, color: str = GRAPHITE,
              align: str = "center", bold: bool = False, **kwargs) -> None:
        ax.text(x, y, s, va="center", ha=align, fontsize=size, color=color,
                weight="bold" if bold else "normal", **kwargs)

    label(1, 161, "a   Mean AUROC (%)", 9.3, INK, "left", True)
    label(306, 161, "b   AUROC gap by hospital", 9.3, INK, "left", True)
    for i, (x, mark, col) in enumerate(zip((136, 237), ("o", "s"), PAIR_INKS)):
        ax.plot([x-8, x+8], [161]*2, color=col, lw=1.7)
        ax.plot(x, 161, marker=mark, color=col, ms=5.3, mec="white", mew=.7)
        label(x+12, 161, bench.meta[PAIR[i]]["label"], 7.9, col, "left", True)
    for i, x in enumerate(xs[[0, 4, -1]]):
        traces(ax, x, 143, i)
        ax.plot([x, x], [33, 115], c="#C1C8DC", lw=.55, ls=(0, (2.5, 3.)), zorder=-3)

    def y_pos(value: float) -> float:
        return 38 + (value-75)*6.

    for tick in (75, 80, 85):
        y = y_pos(tick)
        label(18, y, str(tick), 7.6, MUTED, "right")
        ax.plot([23, 258], [y]*2, color=RULE, lw=.52, zorder=-5)
    for tick in range(0, 19, 3):
        x = 46 + tick*11.7
        label(x, 20, str(tick), 7.7, MUTED)
        ax.plot([x]*2, [26, 29], color="#8799AC", lw=.55)
    ax.plot([23, 258], [29]*2, color="#9DABBC", lw=.63)
    label(150, 5, "Number of leads shifted independently", 8.25)
    for i, (shape, col) in enumerate(zip(("o", "s"), PAIR_INKS)):
        y = y_pos(means[i])
        ax.fill_between(xs, y_pos(means[i] - spread[i]), y_pos(means[i] + spread[i]),
                        color=col, alpha=.13, lw=0, zorder=-2)
        ax.plot(xs, y, color=col, marker=shape, lw=1.8, ms=5.6 if i == 0 else 4.35,
                mec="white", mew=.65, zorder=3)
        label(262, y[-1], f"{means[i, -1]:.2f}", 8.2, col, "left", True)
    ax.plot([298]*2, [2, 166], color="#D3DDE5", lw=.65)
    label(306, 144, "EfficientNetV2-S − CBraMod (pp)", 8.25, MUTED, "left")
    start, end = 365, 460
    gap = (scores[0] - scores[1]).mean(axis=-1)
    for x, s in ((start, "Together"), (end, "Separate")):
        label(x, 124, s, 8.15, INK, bold=True)
    for i, h in enumerate(SITES):
        y = 104 - 26*i
        label(306, y, LABELS[h], 8.15, INK, "left")
        xx = start + 19 + levels * (end-start-39)/18
        yy = y + gap[i] * .83 + 2.8
        baseline = y + 2.8
        ax.plot([xx[0]-1, xx[-1]+1], [baseline]*2, c="#A6B4C2", lw=.6, ls=(0, (2, 2)))
        ax.plot(xx, yy, c="#51647F", lw=1.1, solid_joinstyle="round")
        ax.plot(xx[0], yy[0], marker="o", ms=4.6, mfc=PAIR_INKS[0], mec="white", mew=.6)
        ax.plot(xx[-1], yy[-1], marker="s", ms=4.4, mfc=PAIR_INKS[1], mec="white", mew=.6)
        for x, j, color in ((start, 0, PAIR_INKS[0]), (end, -1, PAIR_INKS[1])):
            label(x, y, f"{gap[i,j]:+.2f}".replace("-", "−"), 9, color, bold=True)
        if i != 3:
            ax.plot([306, 485], [y-13]*2, c=RULE, lw=.53)
    label(396, 5, "Dashed lines mark equal AUROC", 7.55, MUTED)
    fig.savefig(PAPER / "overview.pdf", metadata=META)
    fig.savefig(PAPER / "overview.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    overview(Study())
