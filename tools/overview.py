"""Plot transfer scores, within-family rank reversals and site-specific rankings."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from study import FAMILIES, HOSPITALS, LABELS, MACRO, SOURCE, Study, ranks, spearman
from transfer import ROOT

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


def overview(bench: Study) -> None:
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
    fig.savefig(PAPER / "overview.pdf", metadata=META)
    fig.savefig(PAPER / "overview.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    overview(Study())
