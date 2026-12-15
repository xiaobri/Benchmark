"""Generate manuscript tables from the verified, aggregate training curves."""
from __future__ import annotations

from statistics import mean
from typing import TYPE_CHECKING

from controlled_training import EEG, IMAGE, SEEDS, Trial
from transfer import check

if TYPE_CHECKING:
    from refits import Refits

ROW = r"\\"
NAMES = {"densenet121": "DenseNet-121", "efficientnet_v2_s": "EfficientNetV2-S",
         "cbramod": "CBraMod", "brainpro": "BrainPro"}


def define(name: str, contents: str) -> str:
    return "\\newcommand{\\" + name + "}{%\n" + contents + "%\n}\n"


def tabular(header: str, spec: str, rows: list[str]) -> str:
    return "\n".join([r"\begingroup\small\centering",
                      r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+spec+r"@{}}",
                      r"\toprule", header+" "+ROW, r"\midrule", *rows, r"\bottomrule",
                      r"\end{tabular*}\par\endgroup"])


def matched_results(data: Refits, pairs: dict) -> str:
    lines = []
    for m, label in NAMES.items():
        seeds = SEEDS if (m, "rounded_minus_original", 5, "f1") in pairs else (0,)
        for arm, display in (("matched", "Rounded"), ("precision", "Original")):
            keys = [(Trial(m, arm, s), "full") for s in seeds]
            if any(k not in data.means for k in keys):
                continue
            vals = [mean(data.means[k][metric] for k in keys) for metric in ("f1","auroc","ap")]
            effect = pairs.get((m,"rounded_minus_original",len(seeds),"f1"))
            change = (rf"\({effect['delta']:+.2f}\)" if effect and arm=="matched" else "---")
            lines.append(" & ".join([label, display, "All five" if len(seeds)==5 else "Seed 0"]+
                                    [f"{v:.2f}" for v in vals]+[change])+" "+ROW)
    check(bool(lines), "no transfer results")
    text = tabular(r"Model & Input precision & Seeds & F1 & AUROC & AP & $\Delta$F1",
                   "lllrrrr",lines)
    if all((m,"rounded_minus_original",5,"f1") in pairs for m in NAMES):
        note = ("We average rounded minus original F1 over five paired seeds. These estimates apply to "
                "the shared adapter and cannot rule out sensitivity in other pipelines.")
    else:
        note = ("Differences use rounded minus original within seed and require all four sites "
                "in both arms. Five-seed means require five complete pairs.")
    return text + "\n" + r"\smallskip " + note


def final_contrasts(data: Refits, pairs: dict) -> str:
    rows = []
    for m, label in NAMES.items():
        for name, desc, n in (("rounded_minus_original","Rounded vs. original",5),
                              ("scratch_minus_matched","Random vs. ImageNet",5),
                              ("plain_minus_matched","No bandpass or notch",5),
                              ("shuffle_minus_matched","Random order",5),
                              ("regional_minus_matched","Regional order",5),
                              ("longer_base","Longer at base rate",4),
                              ("longer_selected","Longer at selected rate",4),
                              ("selected_minus_base","Selected vs. base rate",4)):
            if (m,name,n,"f1") not in pairs:
                continue
            vals = [pairs[m,name,n,k] for k in ("f1","auroc","ap")]
            rows.append(" & ".join([label,desc,str(n)]+
                                   [rf"\({v['delta']:+.2f}\pm{v['paired_sd']:.2f}\)"
                                    for v in vals])+" "+ROW)
    if not rows:
        return ""
    table = tabular(r"Model & Contrast & $n$ & $\Delta$F1 & $\Delta$AUROC & $\Delta$AP",
                    "llrrrr",rows)
    rates = []
    for fam, label in ((IMAGE,"image models"), (EEG,"EEG encoders")):
        if fam in data.selected:
            rates.append(f"{data.selected[fam]:.5f}".rstrip("0")+" for "+label)
    rate_note = ("Selected rates were "+" and ".join(rates)+".") if rates else ""
    if len(rows) == 4:
        return (r"\par\medskip\begin{minipage}{\linewidth}"+"\n"+
                r"\captionof{table}{\textbf{Paired external effects.} Rounding minus original "
                r"precision in points, mean $\pm$ sample SD over five paired seeds. All changes "
                r"are calculated within seeds from unrounded four-site means. Only contrasts "
                r"with the full seed set enter the table.}\label{tab:paired_refits}"+"\n"+
                table+"\n"+r"\end{minipage}")
    if len(rows) > 16:
        table = table.replace(r"\small", r"\footnotesize\renewcommand{\arraystretch}{.95}")
    return (r"\par\medskip\begin{minipage}{\linewidth}"+"\n"+
            r"\captionof{table}{\textbf{Paired external effects.} Mean change in points "
            r"$\pm$ SD over $n$ paired seeds with equal site weights. Rounding uses original "
            r"precision as reference. Other input changes use the rounded fit in stored order. "
            r"Rate contrasts compare extended searches. "+rate_note+
            r"}\label{tab:paired_refits}"+"\n"+table+"\n"+r"\end{minipage}")


def render(data: Refits) -> str:
    pairs = {(r["model"],r["contrast"],r["n"],r["metric"]):r for r in data.contrasts()}
    return "".join([define("roundedtable",matched_results(data,pairs)),
                    define("pairedtable",final_contrasts(data,pairs))])
