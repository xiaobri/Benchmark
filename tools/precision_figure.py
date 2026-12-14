"""Plot the site- and seed-paired refits and their recording bootstrap intervals."""
from __future__ import annotations

from matplotlib.lines import Line2D

from figure_style import INK, META, PAPER, RULE, TEAL, paper_figure
from precision_audit import CROSS, INTERVALS, verify
from refits import Refits
from transfer import SITES, SITENAMES, read

SLATE = "#56657A"
PANELS = (("efficientnet_v2_s", "EfficientNetV2-S"), ("densenet121", "DenseNet-121"))
STYLES = (("original", "Original storage precision", .145, SLATE, "o", "white"),
          ("rounded", "Rounded to float16", -.145, TEAL, "s", TEAL))


def plot() -> None:
    tracks = read(INTERVALS)
    verify(Refits(read("refit_curves"), read("refit_transfer")), read(CROSS), tracks)
    gaps = {(r["model"],r["site"],r["effect"]): r for r in tracks
            if r["comparator"]=="cbramod"}
    fig = paper_figure((7.15, 2.97))
    for col, (model, label) in enumerate(PANELS):
        left = .116 + .452*col
        ax = fig.add_axes((left, .17, .344, .64))
        ax.set_xlim(-7, 41)
        ax.set_ylim(-.56, 4.54)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.tick_params(axis="x", labelsize=9.2, pad=3)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#81898B")
        ax.axhspan(-.49, .49, color="#ECF5F2", zorder=-5)
        ax.axvline(0, color="#626E77", lw=.85, zorder=-2)
        for v in (10, 20, 30, 40):
            ax.axvline(v, color=RULE, lw=.45, zorder=-3)
        for y in (.52,1.50,2.50,3.50):
            ax.axhline(y, color=RULE, lw=.4, zorder=-3)
        fig.text(left+.171, .852, f"({'ab'[col]})  {label} vs. CBraMod",
                 ha="center", va="center", fontsize=10.6, weight="bold")
        for i, (site, name) in enumerate(zip((*SITES,"macro4"), (*SITENAMES,"Mean"))):
            y = 4-i
            if not col:
                ax.text(-.045, y, name, transform=ax.get_yaxis_transform(), ha="right",
                        va="center", fontsize=9.7, weight="bold" if not y else "normal")
            for key, _, offset, color, shape, face in STYLES:
                row = gaps[model,site,key]
                x, a, b = [float(row[k]) for k in ("estimate","p025","p975")]
                ax.plot([a,b],[y+offset]*2, lw=1.0, color=color, solid_capstyle="round")
                ax.vlines([a,b],y+offset-.052,y+offset+.052, lw=.9, color=color)
                ax.plot(x, y+offset, marker=shape, mfc=face, mec=color, ms=4.6, mew=1.05, zorder=4)
                ax.text(1.154, y+offset, f"{x:+.2f}".replace("-","\N{MINUS SIGN}"),
                        transform=ax.get_yaxis_transform(), ha="right", va="center",
                        weight="bold" if not y else "normal", color=color, fontsize=8.8)
    handles = [Line2D([0],[0], marker=shape, color=color, mfc=face, mec=color, lw=1.1,
                      ms=4.6, label=label) for _,label,_,color,shape,face in STYLES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.517,1.006),
               ncol=2, fontsize=9.5, frameon=False, columnspacing=2.5, handlelength=2.25)
    fig.text(.51,.021,"F1 difference from CBraMod (percentage points)", ha="center",
             va="bottom", color=INK, fontsize=9.8)
    fig.savefig(PAPER/"precision_sites.pdf", metadata=META)
    fig.savefig(PAPER/"precision_sites.png", dpi=300)


if __name__ == "__main__":
    plot()
