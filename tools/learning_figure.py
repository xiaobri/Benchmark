"""Plot every scheduled source check on the 12 seed-zero learning-rate screens."""
from __future__ import annotations

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from controlled_training import RATES, Trial
from figure_style import BLUE, INK, META, PAPER, RULE, TEAL, RUST, paper_figure
from refit_tables import NAMES
from refits import Refits
from transfer import check, read

RATES_STYLE = {1e-5: ("#725284", (0, (1.6, 1.2))), 1e-4: (TEAL, "solid"),
               5e-4: (RUST, (0, (4, 1.35))), 1e-3: (BLUE, "solid")}
SHADE = "#EEF1F4"


def curves(data: Refits, model: str) -> dict:
    """Use raw validation AP, including declines and all post-peak checks."""
    family = Trial(model, "schedule", 0).family
    out = {}
    for rate in RATES[family]:
        trial = Trial(model, "schedule", 0, rate)
        rows = data.history[trial]
        out[rate] = ([r["epoch"] for r in rows], [100*r["ap"] for r in rows],
                     data.best(trial)["epoch"], data.selected[family] == rate)
    return out


def plot() -> None:
    data = Refits(read("refit_curves"), read("refit_transfer"))
    check(len(data.selected)==2, "incomplete rate screens")
    fig = paper_figure((7.15,2.43))
    for col, (m, display) in enumerate(NAMES.items()):
        ax = fig.add_axes((.080+.232*col,.191,.205,.577))
        ax.set_xlim(0,92)
        ax.set_ylim(0,80)
        ax.axvspan(0,30, color=SHADE, lw=0, zorder=-4)
        ax.grid(axis="y", lw=.5, color=RULE)
        ax.set_xticks([5,30,60,90])
        ax.set_yticks([0,20,40,60,80])
        ax.tick_params(axis="both", labelsize=8.9, pad=2.2)
        if col:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Validation AP (%)", fontsize=9.8, labelpad=3)
        ax.set_title(display, weight="bold", fontsize=10, pad=5)
        for lr, (x, y, peak, selected) in curves(data,m).items():
            color, style = RATES_STYLE[lr]
            ax.plot(x,y,color=color,ls=style, lw=1.28 if selected else 1,
                    zorder=4 if selected else 2)
            if selected:
                value = y[x.index(peak)]
                ax.scatter([peak],[value],color=color,s=22,edgecolor="white",lw=.65,zorder=5)
                ax.annotate(f"{value:.2f}", (peak,value), xytext=(0,4.2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8.8, weight="bold", color=color)
    legend = [Line2D([0],[0],color=c,ls=s,lw=1.25,label=f"{lr:.5f}".rstrip("0"))
              for lr,(c,s) in RATES_STYLE.items()]
    legend.extend((Patch(facecolor=SHADE,edgecolor="#C4CCD2",lw=.6,label="First 30 epochs"),
                   Line2D([0],[0],ls="none",color=INK,marker="o",markersize=4.1,label="Selected peak")))
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,1.016),
               ncol=6,fontsize=9.2,columnspacing=1.35,handletextpad=.55,handlelength=1.8,frameon=False)
    fig.text(.524,.012,"Training epoch",ha="center",va="bottom",fontsize=9.8)
    fig.savefig(PAPER/"refit_learning.pdf",metadata=META)
    fig.savefig(PAPER/"refit_learning.png",dpi=300)


if __name__=="__main__":
    plot()
