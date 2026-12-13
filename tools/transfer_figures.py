"""Regenerate the vector analyses from the five-seed release."""
from __future__ import annotations

from statistics import mean, stdev

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from boxplots import boxplots
from figure_style import BLUE, COLORS, INK, MARKS, META, MUTED, PAPER, RULE, RUST, TEAL, paper_figure, plt
from overview import legend, overview, rank_comparison, site_ranks, title
from radars import radars
from study import FAMILIES, FINE, HOSPITALS, LABELS, MACRO, SOURCE, Study, spearman
from transfer import FIVE, SITES, SITENAMES, read


def heatmap(ax: plt.Axes, values: list, row_names: list, columns: list, scale: tuple,
            fmt: str, separator: int = 0) -> None:
    data = np.asarray(values)
    cmap = LinearSegmentedColormap.from_list("heat", ["#9E3D1E", "#E9B394", "#FBFAF8",
                                                     "#9DC7BE", "#185C55"])
    norm = TwoSlopeNorm(vmin=scale[0], vcenter=0., vmax=scale[1])
    ax.imshow(data, cmap=cmap, norm=norm, interpolation="none", aspect="auto")
    ax.spines[:].set_visible(False)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(row_names)), row_names)
    ax.tick_params(length=0, pad=3, labelsize=8.65)
    ax.xaxis.tick_top()
    for i in range(1, len(columns)):
        ax.axvline(i - .5, color="white", lw=2.4 if i == separator else 1)
    for j in range(1, len(row_names)):
        ax.axhline(j - .5, color="white", lw=1.2)
    for (i, j), val in np.ndenumerate(data):
        ax.text(j, i, format(val, fmt).replace("-", "−"), ha="center", va="center",
                fontsize=8.9, color="white" if not .13 < norm(val) < .88 else INK,
                fontweight="bold" if j == len(columns)-1 else "normal")


def stability(d: Study) -> None:
    fig = paper_figure(figsize=(6.75, 2.07))
    legend(fig, d, .936)
    title(fig, .005, .823, "(a)  Agreement with Xiehe within each family")
    title(fig, .596, .823, "(b)  Hospital and seed variation")
    a = fig.add_axes([.16, .175, .393, .476])
    b = fig.add_axes([.671, .21, .302, .493])
    families = [f for f in FAMILIES if f in d.family.values()]
    rho = [[spearman(d.column(SOURCE, family=f), d.column(h, family=f))
            for h in (*SITES, MACRO)] for f in families]
    heatmap(a, rho, families, [*SITENAMES, "Mean"], (-1., 1.), ".2f", 4)
    a.text(.5, -.179, "Spearman ρ for F1 rank", ha="center", transform=a.transAxes, fontsize=9)
    for m in d.models:
        site = stdev(d.average(m, h) for h in SITES) * 100
        seed = mean(stdev(d.scores(m, h)) for h in SITES) * 100
        family = FAMILIES.index(d.family[m])
        b.plot(site, seed, ls="", marker=MARKS[family], mfc=COLORS[family], ms=5, mec="white", mew=.5)
    b.set(xlim=(-.5, 28), ylim=(-.1, 6.5), xticks=[0, 5, 10, 15, 20, 25], yticks=[0, 2, 4, 6])
    b.set_xlabel("Across hospitals (SD)", labelpad=1.5)
    b.set_ylabel("Across seeds (SD)", labelpad=2)
    b.plot([0, 7], [0, 7], color=MUTED, ls=(0, (3, 2)), lw=.8, zorder=0)
    b.grid(lw=.5, color=RULE)
    fig.savefig(PAPER / "stability.pdf", metadata=META)
    plt.close(fig)


def adaptation(d: Study) -> None:
    fig = paper_figure(figsize=(6.75, 1.99))
    title(fig, .005, .973, "(a)  F1 change after fine-tuning")
    title(fig, .56, .973, "(b)  AUROC change after fine-tuning")
    for j, metric in enumerate(("f1", "auroc")):
        a = fig.add_axes([.133 if not j else .56, .025, .405 if not j else .434, .752])
        values = [[100 * mean(d.delta(m, "probe_" + m, h, metric)) for h in HOSPITALS] for m in FINE]
        labels = [d.meta[m]["label"] if not j else "" for m in FINE]
        heatmap(a, values, labels, [LABELS[h] for h in HOSPITALS], (-10, 30), "+.1f", 5)
    fig.savefig(PAPER / "adaptation.pdf", metadata=META)
    plt.close(fig)


def intervals(d: Study) -> None:
    fig = paper_figure(figsize=(6.75, 2.07))
    pairs = [("densenet121", "efficientnet_v2_s", "DenseNet-121 − EfficientNetV2-S"),
             ("cbramod", "brainpro", "CBraMod − BrainPro")]
    for j, (a, b, name) in enumerate(pairs):
        title(fig, .002 + j * .52, .974, f"({'ab'[j]})  {name}")
        ax = fig.add_axes([.092 + j * .515, .235, .327, .625])
        ax.set(ylim=(4.5, -.5), yticks=range(5), yticklabels=[*SITENAMES, "Mean"])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.axhspan(3.53, 4.5, color="#F0F2F2", zorder=-1)
        ax.axvline(0, lw=.9, c=INK)
        ax.grid(axis="x", color=RULE, lw=.5)
        for i, h in enumerate((*SITES, MACRO)):
            row = d.intervals[a, b, h]
            lo, center, hi, left, right = (float(row[k])*100 for k in
                                           ("p025", "f1", "p975", "delete_min", "delete_max"))
            color = (TEAL, BLUE)[j]
            ax.plot([lo, hi], [i, i], color=color, lw=1.05, marker="|", ms=4, mew=.9)
            ax.plot([left, right], [i, i], color=color, lw=3.1, alpha=.35)
            ax.plot(center, i, "D", mfc=color, mec="white", mew=.6, ms=5.4)
            ax.text(1.035, i, f"{center:+.2f}".replace("-", "−"), ha="left", va="center",
                    transform=ax.get_yaxis_transform(), fontweight="bold" if i == 4 else "normal")
        ax.set_xticks(range(-5 if not j else 0, 16, 5))
        ax.margins(x=.065)
        ax.set_xlabel("Paired difference in F1 points", labelpad=2)
    fig.savefig(PAPER / "uncertainty.pdf", metadata=META)
    plt.close(fig)


def burden(d: Study) -> None:
    fig = paper_figure(figsize=(6.75, 2.32))
    legend(fig, d, .939)
    title(fig, .004, .844, "(a)  Scores at observed and common prevalence")
    title(fig, .614, .844, "(b)  False positives at each site")
    ax = fig.add_axes([.095, .19, .478, .545])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set(ylim=(3.59, -.59), yticks=range(4), yticklabels=SITENAMES, xlim=(-1, 72), xticks=range(0,71,10))
    ax.grid(axis="x", lw=.5, color=RULE)
    ax.set_xlabel("Positive-class F1 (%)", labelpad=1.8)
    for i, site in enumerate(SITES):
        ax.axhline(i, color=RULE, lw=.55)
        for m in d.models:
            actual = 100*d.average(m, site)
            fixed = 100*mean(d.transport(m, site, s) for s in FIVE)
            c = COLORS[FAMILIES.index(d.family[m])]
            ax.plot([actual, fixed], [i - .217, i + .217], c=c, alpha=.42, lw=.65)
            ax.plot(actual, i - .217, "o", ms=3.25, mfc=c, mec="white", mew=.34)
            ax.plot(fixed, i + .217, "o", ms=2.6, mfc="white", mec=c, mew=.6)
    a = fig.add_axes([.685, .19, .293, .545])
    a.grid(axis="x", lw=.55, color=RULE)
    a.set(xlim=(.08, 70), ylim=(3.59, -.59), yticks=range(4), yticklabels=SITENAMES, xscale="log")
    a.set_xticks([.1, 1, 10, 50], ["0.1", "1", "10", "50"])
    a.minorticks_off()
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_xlabel("FP per 1,000 negatives (log scale)", labelpad=1.8)
    for i, h in enumerate(SITES):
        a.axhline(i, color=RULE, lw=.55)
        for m, offset in [("densenet121", .19), ("efficientnet_v2_s", -.19)]:
            filled = m == "densenet121"
            vals = 1000*(1 - np.array(d.scores(m, h, "specificity")))
            a.plot([min(vals), max(vals)], [i + offset]*2, color=RUST, lw=1, marker="|", ms=4)
            a.plot(mean(vals), i + offset, marker="o" if filled else "s", ms=4.7,
                   mfc=RUST if filled else "white", mec=RUST, mew=.8)
    fig.savefig(PAPER / "burden.pdf", metadata=META)
    plt.close(fig)


def rank_stability(d: Study) -> None:
    """Selection of rows depends on source validation only."""
    rows = {(r["model"], r["site"]): r for r in read("recording_ranks")}
    source = d.column(SOURCE)
    pool = sorted(source, key=source.get, reverse=True)[:8]
    fig = paper_figure(figsize=(6.75, 2.35))
    title(fig, .005, .976, "(a)  Frequency of ranking in the top five (%)")
    title(fig, .626, .976, "(b)  Four-site F1 rank")
    ax = fig.add_axes([.173, .063, .415, .727])
    labels = [d.meta[m]["label"] for m in pool]
    matrix = [[100 * float(rows[m, h]["top5"]) for h in (*SITES, MACRO)] for m in pool]
    cmap = LinearSegmentedColormap.from_list("share", ["#F7F8F8", "#A3C9BE", "#185C55"])
    ax.imshow(matrix, cmap=cmap, vmin=0., vmax=100., aspect="auto", interpolation="none")
    for (i, j), x in np.ndenumerate(matrix):
        ax.text(j, i, f"{x:.1f}", color="white" if x >= 76 else INK, va="center", ha="center",
                fontweight="bold" if j == 4 else "normal", fontsize=8.85)
    for j in range(1, 5):
        ax.axvline(j - .5, color="white", lw=2.5 if j == 4 else 1)
    for i in range(1, len(pool)):
        ax.axhline(i - .5, color="white", lw=1)
    ax.set_xticks(range(5), [*SITENAMES, "Mean"])
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, pad=2.3, labelsize=8.5)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    a = fig.add_axes([.642, .063, .342, .727])
    right = int(np.ceil(max(float(rows[m, MACRO]["p975"]) for m in pool)))
    a.set(xlim=(.5, right+.5), ylim=(len(labels)-.5, -.5), xticks=range(1, right+1), yticks=[])
    a.xaxis.tick_top()
    a.tick_params(length=0, pad=2.3, labelsize=8.5)
    a.spines[:].set_visible(False)
    a.grid(axis="x", color=RULE, lw=.55)
    a.axvline(5.5, color=MUTED, ls=(0, (3, 2)), lw=.6)
    for i, m in enumerate(pool):
        row = rows[m, MACRO]
        lo, mid, hi = [float(row[key]) for key in ("p025", "median", "p975")]
        a.axhline(i, color=RULE, lw=.45)
        a.plot([lo, hi], [i, i], lw=1.4, color=TEAL, marker="|", ms=4)
        a.plot(mid, i, marker="D", mfc=TEAL, mec="white", mew=.5, ms=5)
    fig.savefig(PAPER / "rank_stability.pdf", metadata=META)
    plt.close(fig)


if __name__ == "__main__":
    bench = Study()
    for plot in (overview, rank_comparison, boxplots, site_ranks, stability, burden, adaptation,
                 intervals, rank_stability, radars):
        plot(bench)
