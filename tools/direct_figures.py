"""Publication figures for the directly trained models, using aggregate data only."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np

from direct_report import HOSPITALS, LABEL, MODELS, PAIRS, PANELS, ROOT, num, read, verify
from figure_style import INK, META, MUTED, RULE, paper_figure, plt

WARM = "#B2482E"
COOL = "#006F78"
GRAY = "#586572"
MODEL_COLORS = [WARM, WARM, COOL, COOL]
SHORT = ["EfficientNetV2-S", "DenseNet-121", "CBraMod", "BrainPro"]
TASKS = [LABEL[k] for k in PANELS]
OUTPUT = ROOT/"paper"


def save(fig, name: str) -> None:
    fig.savefig(OUTPUT/(name+".pdf"), metadata=META, facecolor="white")
    fig.savefig(OUTPUT/(name+".png"), dpi=300, facecolor="white")
    plt.close(fig)


def clean(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", which="both", length=0, labelsize=7.8, pad=3, colors=MUTED)


def heading(fig, x, y, title, size=9.1):
    fig.text(x,y,title,ha="left",va="center",size=size,color=INK,weight="bold")


def rule(fig, x, y, u, v):
    fig.add_artist(mpl.lines.Line2D([x,u],[y,v],transform=fig.transFigure,
                                    color=RULE,lw=.66))


def sketch(ax, shifts: list[float]) -> None:
    """A schematic, with the same signal and a shared first-lead displacement."""
    ax.set_xlim(0,1)
    ax.set_ylim(-.58,2.68)
    ax.axis("off")
    ts = np.arange(360)/360
    for i,loc in enumerate(shifts):
        t = (ts-loc+.5)%1-.5
        y = (.068*np.sin(2*np.pi*(9+i)*t+.7*i)+.037*np.cos(2*np.pi*15*t)
             +.06*np.sin(2*np.pi*3*t+i) +.48*np.exp(-.5*(t/.011)**2)
             -.285*np.exp(-.5*((t-.029)/.021)**2))
        center = 2-i
        ax.plot(ts,center+y,color=GRAY,lw=.83)
        ix = (t>=-.031) & (t<.07)
        ax.plot(ts[ix],center+y[ix],color=WARM,lw=1.25)
        ax.plot([loc,loc],[center-.39,center+.56],color=WARM,lw=.5,alpha=.4)
    if len(set(shifts))==1:
        ax.axvspan(shifts[0]-.035,shifts[0]+.045,facecolor=WARM,alpha=.09,ec=None)


def overview(stats: dict) -> None:
    fig=paper_figure((6.78,2.10))
    heading(fig,.004,.95,"a   Timing control")
    heading(fig,.316,.95,"b   AUROC change under independent shifts (points)")
    rule(fig,.289,.045,.289,.982)
    for y,title,coords in [(.736,"Shared shift",[.42]*3),
                           (.328,"Independent shifts",[.42,.76,.19])]:
        fig.text(.012,y+.058,title,size=8.6,color=INK,va="center")
        sketch(fig.add_axes([.01,y-.264,.25,.283]),coords)
    left=.513
    steps=.166
    for j,ds in enumerate(PANELS[:3]):
        x=left+j*steps
        ax=fig.add_axes([x,.215,.116,.548])
        clean(ax)
        ax.set_xlim(-20,7)
        ax.set_ylim(-.52,3.52)
        ax.set_xticks([-20,-10,0])
        ax.tick_params(axis="x", labelsize=7.5)
        ax.axvline(0,lw=.8,color="#96A0A7",zorder=1)
        for tick in [-20,-10]:
            ax.axvline(tick,lw=.38,color=RULE,zorder=0)
        fig.text(x+.07,.826,TASKS[j],weight="bold",size=8.6,color=INK,va="center",ha="center")
        for i,m in enumerate(MODELS):
            y=[3,2.13,.91,.04][i]
            c=MODEL_COLORS[i]
            v=num(stats[ds,m],"change")
            if not -20<=v<=7:
                raise ValueError("update figure scale")
            ay=.215+.548*(y+.52)/4.04
            if j==0:
                fig.text(.322,ay,SHORT[i],size=8.35,color=c,ha="left",va="center")
            ax.plot([0,v],[y,y],color=c,lw=2.35,solid_capstyle="butt")
            ax.scatter([v],[y],s=13,color=c,zorder=2,marker="o" if i<2 else "s",lw=0)
            fig.text(x+.147,ay,f"{v:+.1f}".replace("-","−"),va="center",ha="right",
                     color=INK,fontsize=7.95)
    rule(fig,.315,.488,.992,.488)
    fig.text(.322,.038,"Negative values indicate lower AUROC than under a shared shift.",
             fontsize=7.9,color=MUTED,va="center")
    save(fig,"direct_overview")


def contrasts(stats: dict) -> None:
    fig=paper_figure((6.78,2.30))
    positions=[4.36,3,2.03,1.06,.09]
    labels=["Family mean", "EfficientNet vs. CBraMod","DenseNet vs. CBraMod",
            "EfficientNet vs. BrainPro","DenseNet vs. BrainPro"]
    bounds=[num(stats[d,k],"change_"+side) for k in PAIRS for d in PANELS for side in ("lo","hi")]
    vmin=10*np.floor(min(-16,min(bounds))/10)
    vmax=10*np.ceil(max(7,max(bounds))/10)
    for i,d in enumerate(PANELS):
        x=.225+i*.195
        ax=fig.add_axes([x,.235,.175,.62])
        clean(ax)
        ax.set_xlim(vmin-1,vmax+1)
        ax.set_ylim(-.46,4.97)
        ax.set_xticks(np.arange(vmin,vmax+1,10))
        ax.set_axisbelow(True)
        ax.grid(axis="x",lw=.4,c=RULE)
        ax.axvline(0,color=GRAY,lw=.8)
        ax.axhspan(3.78,4.96,fc="#EDF4F5",ec="none",zorder=-2)
        ax.set_title(TASKS[i],fontsize=8.9,pad=5,fontweight="bold",color=INK)
        for j,key in enumerate(PAIRS):
            r=stats[d,key]
            y=positions[j]
            value,lo,hi=[num(r,k) for k in ("change","change_lo","change_hi")]
            color=COOL if j==0 else [WARM,GRAY][(j-1)%2]
            ax.plot([lo,hi],[y]*2,lw=1.25 if not j else .87,c=color)
            ax.scatter(value,y,s=17 if not j else 14,c=color,marker="D" if j==0 else "o",
                       lw=.45,edgecolor="white",zorder=5)
            if i==0:
                fig.text(.003,.235+.62*(y+.46)/5.43,labels[j],color=INK if j else COOL,
                         size=8.4,ha="left",va="center",weight="bold" if j==0 else "normal")
    fig.text(.606,.041,"Change in the CNN advantage over the EEG encoder (AUROC points)",
             size=8.5,ha="center",color=MUTED)
    save(fig,"direct_interactions")


def external(estimates: dict) -> None:
    fig=paper_figure((6.78,2.31))
    for i,site in enumerate(HOSPITALS[:5]):
        x=.20+i*.16
        ax=fig.add_axes([x,.228,.14,.605])
        clean(ax)
        ax.set_ylim(-.53,3.61)
        all_points=[estimates[h,m,s][k] for h in HOSPITALS[:5] for m in MODELS
                    for s in (0,1,2,3,42) for k in ("joint","separate")]
        low=10*np.floor((min(all_points)-1)/10)
        high=10*np.ceil((max(all_points)+1)/10)
        ax.set_xlim(low,high)
        ax.set_xticks(range(30,101,20))
        ax.set_xlim(low,high)
        ax.grid(axis="x",color=RULE,lw=.4)
        ax.axvline(50,color=GRAY,lw=.64,ls="--")
        for j,m in enumerate(MODELS):
            yy=3-j
            if not i:
                fig.text(.004,.228+.605*(yy+.53)/4.14,SHORT[j],ha="left",va="center",
                         fontsize=8.6,color=MODEL_COLORS[j])
            v=np.array([[estimates[site,m,s][k] for k in ("joint","separate")]
                       for s in (0,1,2,3,42)])
            c=MODEL_COLORS[j]
            for index,(a,b) in enumerate(v):
                level=yy+(index-2)*.12
                ax.plot([a,b],[level]*2,color=c,lw=.68,alpha=.42)
                ax.scatter([a,b],[level]*2,facecolors=["white",c],edgecolors=c,s=6,lw=.55,zorder=3)
        ax.set_title(LABEL[site].replace("'","’"),fontsize=8.9,fontweight="bold",color=INK,pad=6)
    rule(fig,.349,.17,.349,.94)
    fig.text(.59,.045,"AUROC (%)     ○  Joint shift        ●  Independent shifts",
             ha="center",size=8.6,color=MUTED)
    save(fig,"direct_sites")


def curves() -> None:
    rows=read("selection")
    fig=paper_figure((6.78,2.27))
    cs=[WARM,"#B77B19",COOL,"#484585"]
    for k,d in enumerate(PANELS):
        ax=fig.add_axes([.076+.232*k,.234,.195,.55])
        clean(ax)
        ax.set_xticks([1,2,3,4],["25","50","75","100"])
        ax.set_yticks([0,25,50,75,100])
        ax.set_ylim(-1,101)
        ax.set_xlim(.85,4.13)
        ax.grid(axis="y",color=RULE,lw=.5)
        ax.tick_params(axis="y",length=0,labelsize=7.5,colors=GRAY,labelleft=(k==0))
        if not k:
            ax.set_ylabel("Validation AP (%)",fontsize=8.2,color=MUTED)
        ax.set_title(TASKS[k],size=8.4,color=INK,weight="bold",pad=5)
        for i,m in enumerate(MODELS):
            part=[v for v in rows if v["dataset"]==d and v["model"]==m]
            steps=sorted({int(v["step"]) for v in part})
            vals=[np.mean([num(v,"ap")*100 for v in part if int(v["step"])==u]) for u in steps]
            ax.plot([1,2,3,4],vals,color=cs[i],marker=["o","D","s","^"][i],lw=1.2,ms=3.5,
                    markeredgewidth=.3,markeredgecolor="white",label=SHORT[i])
        if k==0:
            fig.legend(*ax.get_legend_handles_labels(),loc="upper center",ncol=4,bbox_to_anchor=(.525,1.04),
                       frameon=False,fontsize=8.3,handletextpad=.45,columnspacing=1.8)
    fig.text(.526,.033,"Fraction of the fixed training budget (%)",ha="center",size=8.7,color=MUTED)
    save(fig,"direct_learning")


if __name__=="__main__":
    statistics, scores=verify()
    overview(statistics)
    contrasts(statistics)
    external(scores)
    curves()
