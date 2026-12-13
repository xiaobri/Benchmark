"""Benchmark overview and empirical ranking plots in publication units."""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figure_style import COLORS, INK, MARKS, META, MUTED, PAPER, RULE, RUST, mpl, paper_figure, plt
from input_controls import STEPS
from study import FAMILIES, HOSPITALS, LABELS, MACRO, SOURCE, Study, ranks, spearman
from transfer import FIVE, SITES, check, read


def title(fig: plt.Figure, x: float, y: float, heading: str) -> None:
    fig.text(x, y, heading, fontweight="bold", fontsize=10, ha="left", va="top")


def legend(fig: plt.Figure, bench: Study, y: float) -> None:
    handles = []
    for family, color, symbol in zip(FAMILIES, COLORS, MARKS):
        count = list(bench.family.values()).count(family)
        if count:
            handles.append(Line2D([], [], color=color, marker=symbol, ms=4.1, lw=1.35,
                                  label=f"{family} ({count})"))
    fig.legend(handles=handles, ncol=len(handles), frameon=False, loc="center",
               bbox_to_anchor=(.5, y), handlelength=1.2, handletextpad=.39, columnspacing=1.1,
               fontsize=8.65, borderpad=0)


def site_ranks(bench: Study) -> None:
    fig = paper_figure(figsize=(6.75, 3.08))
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
                  ha="center", va="center", fontsize=9, fontweight="bold",
                  color=RUST if rho < .75 else MUTED)
    fig.savefig(PAPER / "site_ranks.pdf", metadata=META)
    plt.close(fig)


def rank_comparison(bench: Study) -> None:
    fig = paper_figure(figsize=(6.75, 2.50))
    title(fig, .003, .978, "(a)  From Xiehe to four hospitals")
    title(fig, .476, .978, "(b)  Which image backbone ranks first?")
    ax = fig.add_axes([.076, .186, .337, .683])
    ax.set(xlim=(0, 71), ylim=(0, 42), xticks=[0, 20, 40, 60], yticks=range(0, 50, 10))
    ax.grid(lw=.5, color=RULE)
    ax.set_xlabel("Xiehe validation F1 (%)", labelpad=2)
    ax.set_ylabel("Four-site F1 (%)", labelpad=2)
    x, y = bench.column(SOURCE), bench.column(MACRO)
    ax.plot([0, 76], [0, 38], lw=.8, color=MUTED, ls=(0, (3, 2)))
    ax.text(.963, .18, "½ Xiehe F1", transform=ax.transAxes, ha="right", color=MUTED, fontsize=8.5)
    ax.plot([.593, .665], [.205, .205], lw=.85, color=MUTED, ls=(0, (3, 2)), transform=ax.transAxes)
    ax.text(.96, .05, f"ρ = {spearman(x, y):.2f}", transform=ax.transAxes, ha="right", fontsize=8.5)
    for j, (family, color, mark) in enumerate(zip(FAMILIES, COLORS, MARKS)):
        members = [m for m in x if bench.family[m] == family]
        ax.plot([x[m] * 100 for m in members], [y[m] * 100 for m in members],
                marker=mark, ms=5.6, ls="", mfc=color, mec="white", mew=.52, zorder=4)
        ax.plot(.043, .928 - .094*j, marker=mark, ms=4.5, mfc=color, mec="white",
                mew=.3, transform=ax.transAxes, clip_on=False)
        ax.text(.092, .928 - .094*j, f"{family} ({len(members)})", va="center",
                transform=ax.transAxes, fontsize=8.65, bbox=dict(fc="white", ec="none", pad=.2))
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
                   fontsize=9, fontweight="bold", va="bottom")
    track.axhline(.37, color=MUTED, lw=.68)
    track.axhline(11.62, color=MUTED, lw=.68)
    for i, m in enumerate(models, 1):
        track.axhline(i+.5, xmax=.46, color=RULE, lw=.35, zorder=0)
        j = dest[m]
        color = colors.get(m, MUTED)
        weight = "bold" if m in colors else "normal"
        track.text(.018, i, bench.meta[m]["label"], va="center", color=color,
                   fontsize=8.65, fontweight=weight)
        for px, py, score in [(.454, i, x[m]), (.978, j, y[m])]:
            track.text(px, py, f"{score*100:.2f}", ha="right", va="center",
                       color=color, fontweight=weight, fontsize=8.65)
        t = np.linspace(0, 1, 100)
        z = 4 if m in colors else 2
        line = colors.get(m, "#9EB0BF")
        track.plot(.495+.326*t, i+(j-i)*t**2*(3-2*t), lw=1.65 if m in colors else .83,
                   zorder=z, color=line)
        track.plot([.495, .821], [i, j], ls="", marker="s" if m == models[0] else "o",
                   ms=4.5 if m in colors else 3.6, mfc=line, mec="white", mew=.45, zorder=z+1)
    fig.savefig(PAPER / "rank_comparison.pdf", metadata=META)
    plt.close(fig)


CURVES = ("efficientnet_v2_s", "cbramod", "densenet121")
INTERVENTIONS = ("joint_shift", *(f"partial_{k}" for k in STEPS), "separate_shifts")
CURVE_INKS = ("#AA461F", "#175788", "#13725C")


def timing_profiles() -> np.ndarray:
    """AUROC in percentage points. Axes are model, site, treatment and seed."""
    rows = {(r["model"], r["site"], r["condition"]): r for r in read("input_controls")}
    values = np.array([[[[float(rows[m, h, c][f"seed{s}"]) for s in FIVE]
                         for c in INTERVENTIONS] for h in SITES] for m in CURVES])
    check(np.all((values >= 0) & (values <= 1)), "sensitivity scores")
    return 100 * values


def endpoint_gaps(scores: np.ndarray) -> np.ndarray:
    """Keep both endpoints even when a site recrosses during the intervention."""
    gaps = (scores[[0, 2]] - scores[1]).mean(axis=-1)
    endpoints = np.concatenate([x[:, [0, -1]] for x in gaps], axis=1)
    return np.vstack([endpoints, endpoints.mean(axis=0)])


def mean_curve(ax: plt.Axes, bench: Study, scores: np.ndarray, levels: np.ndarray) -> None:
    per_seed = scores.mean(axis=1)
    ax.set(xlim=(-.35, 18.35), ylim=(73.5, 88.6), xticks=levels, yticks=range(74, 89, 2))
    ax.set_ylabel("AUROC (%)", labelpad=2.6)
    ax.set_xlabel("Independently shifted leads", labelpad=2.7)
    ax.grid(axis="y", color=RULE, lw=.42)
    handles = []
    for i, (col, marker) in enumerate(zip(CURVE_INKS, ("o", "s", "^"))):
        y = per_seed[i].mean(axis=-1)
        sd = per_seed[i].std(axis=-1, ddof=1)
        check(np.all(y - sd >= ax.get_ylim()[0]) and np.all(y + sd <= ax.get_ylim()[1]),
              "mean curve bounds")
        ax.fill_between(levels, y - sd, y + sd, color=col, alpha=.11, lw=0, zorder=0)
        line, = ax.plot(levels, y, color=col, lw=1.38, marker=marker, ms=3.7 if i != 2 else 4.1,
                       mfc="white" if i == 1 else col, mec=col, mew=.94, solid_capstyle="round",
                       label=bench.meta[CURVES[i]]["label"])
        handles.append(line)
        ax.text(18.78, y[-1] + [0., .31, -.31][i], f"{y[-1]:.2f}",
                ha="left", va="center", color=col, fontsize=8.35)
    ax.legend(handles=[handles[j] for j in (2, 0, 1)], loc="upper right", bbox_to_anchor=(1.025, 1.06),
              frameon=True, framealpha=1., edgecolor="none", facecolor="white", handlelength=1.65, handletextpad=.5, labelspacing=.25, fontsize=8.25)


def site_matrix(ax: plt.Axes, scores: np.ndarray) -> None:
    data = endpoint_gaps(scores)
    n = len(SITES)
    cm = LinearSegmentedColormap.from_list("gap", ["#23557F", "#97B9D3", "#FBFAF6",
                                                   "#EDB08B", "#9B3917"])
    norm = Normalize(vmin=-15, vmax=15, clip=False)
    check(abs(data).max() <= 15, "endpoint color scale")
    ax.set(xlim=(-.5, 3.62), ylim=(n + .5, -.5))
    ax.set_yticks(range(n + 1), [LABELS[h] for h in SITES] + ["Mean"])
    xs = [0, 1, 2.12, 3.12]
    ax.set_xticks(xs, ["Joint", "Separate"] * 2)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=3.4)
    ax.get_yticklabels()[-1].set_weight("bold")
    for j, label in enumerate(("EfficientNetV2-S", "DenseNet-121")):
        ax.text(.5 + j * 2.12, 1.16, label, transform=ax.get_xaxis_transform(),
                weight="bold", ha="center", va="bottom", fontsize=8.6)
    for (i, j), gap in np.ndenumerate(data):
        x = xs[j]
        ax.add_patch(Rectangle((x - .5, i - .5), 1, 1, facecolor=cm(norm(gap)),
                               edgecolor="white", lw=.78, zorder=0))
        ax.text(x, i, f"{gap:+.2f}".replace("-", "−"), ha="center", va="center",
                fontsize=8.8, weight="bold" if i == n else "normal",
                color="white" if abs(gap) > 10 else INK)
    ax.axhline(n - .5, color="white", lw=2.5)
    ax.set_xlabel("AUROC difference (percentage points)", labelpad=6.2)


@mpl.rc_context({"font.family": "Liberation Sans", "font.size": 8.3})
def overview(bench: Study) -> None:
    scores = timing_profiles()
    levels = np.array([0, *STEPS, 18])
    fig = plt.figure(figsize=(6.75, 2.33))
    fig.text(.004, .98, "(a)   Four-hospital mean AUROC", fontsize=9.45, weight="bold", va="top")
    fig.text(.54, .98, "(b)   Difference from CBraMod", fontsize=9.45, weight="bold", va="top")
    mean_curve(fig.add_axes([.059, .195, .400, .658]), bench, scores, levels)
    site_matrix(fig.add_axes([.618, .158, .379, .543]), scores)
    fig.savefig(PAPER / "overview.pdf", metadata=META)
    fig.savefig(PAPER / "overview.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    overview(Study())
