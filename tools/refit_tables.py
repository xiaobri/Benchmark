"""Generate manuscript tables from the verified, aggregate training curves."""
from __future__ import annotations

from statistics import mean
from typing import TYPE_CHECKING

from controlled_training import BASE_LR, EEG, IMAGE, SEEDS, Trial
from transfer import SITES, check

if TYPE_CHECKING:
    from refits import Refits

ROW = r"\\"
NAMES = {"densenet121": "DenseNet-121", "efficientnet_v2_s": "EfficientNetV2-S",
         "cbramod": "CBraMod", "brainpro": "BrainPro"}


def define(name: str, contents: str) -> str:
    return "\\newcommand{\\" + name + "}{%\n" + contents + "%\n}\n"


def report_text(data: Refits, pairs: dict) -> str:
    """Keep the complete precision study separate from the other paired blocks."""
    def values(contrast: str, n: int, models=tuple(NAMES)) -> list[float]:
        block = [pairs.get((m, contrast, n, "f1")) for m in models]
        return [r["delta"] for r in block] if all(block) else []

    key = "rounded_minus_original"
    check(len(values(key, 5)) == 4, "precision study incomplete")
    dense, eff, cbra, _ = [pairs[m,key,5,"f1"] for m in NAMES]
    old_gap = eff["second"] - cbra["second"]
    new_gap = eff["first"] - cbra["first"]
    cnn_gap = eff["first"] - dense["first"]
    wins = sum(float(data.sites[Trial("efficientnet_v2_s","matched",s),"full"][h]["f1"]) >
               float(data.sites[Trial("cbramod","matched",s),"full"][h]["f1"])
               for h in SITES for s in SEEDS)
    abstract = (rf"In separate matched refits, rounding training signals to float16 before "
                rf"filtering narrowed the EfficientNetV2-S lead over CBraMod from "
                rf"{old_gap:.2f} to {new_gap:.2f} F1 points.")
    main = (rf"In a separate study with common preprocessing and five paired seeds, "
            rf"EfficientNetV2-S led CBraMod in {wins} of 20 hospital--seed comparisons after "
            rf"rounding. Their mean F1 gap was {new_gap:.2f} points "
            r"(Figure~\ref{fig:precision_sites}).")
    changes = values("longer_base", 4)
    if changes:
        abstract += (rf" Extending training at the base rate changed F1 by "
                     rf"\({min(changes):+.2f}\) to \({max(changes):+.2f}\) points "
                     r"on four confirmation seeds.")
        main += (rf" At the base rate, the longer checkpoint search changed external F1 by "
                 rf"\({min(changes):+.2f}\) to \({max(changes):+.2f}\) points.")

    details = [(rf"The CNN ranking also depends on the protocol. EfficientNetV2-S led "
                rf"DenseNet-121 by {eff['second']-dense['second']:.2f} F1 points with original "
                rf"precision and {cnn_gap:.2f} after rounding. Both orders reverse "
                r"Table~\ref{tab:source}. The refits changed preprocessing and the validation "
                r"split together, so we cannot separate their contributions.")]
    for key, desc, models in (("scratch","Random CNN initialization",IMAGE),
                              ("plain","Omitting the bandpass and notch",tuple(NAMES)),
                              ("shuffle","Random lead order",tuple(NAMES)),
                              ("regional","Regional lead order",tuple(NAMES))):
        changes = values(key+"_minus_matched", 5, models)
        if changes:
            details.append(rf"{desc} changed mean external F1 by \({min(changes):+.2f}\) "
                           rf"to \({max(changes):+.2f}\) points.")
    models = [m for m in NAMES if data.selected.get(IMAGE if m in IMAGE else EEG)==BASE_LR]
    tuned = [m for m in NAMES if m not in models]
    if not tuned:
        details.append("Both families selected the original learning rate.")
    elif len(data.selected)==2:
        changes = values("selected_minus_base",4,tuned)
        if changes:
            details.append(rf"With longer searches, changing to the family-selected rate shifted "
                           rf"F1 by \({min(changes):+.2f}\) to \({max(changes):+.2f}\) points.")
    return (define("refitabstract",abstract) + define("refitmain",main)
            + define("refitcontrols"," ".join(details)))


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
        note = ("Paired effects use rounded minus original precision. These estimates apply to "
                "the shared adapter and cannot rule out sensitivity in other pipelines.")
    else:
        note = ("Differences use rounded minus original within seed and require all four sites "
                "in both arms. Five-seed means require five complete pairs.")
    return text + "\n" + r"\smallskip " + note


def schedule_results(data: Refits) -> str:
    lines = []
    for m, label in NAMES.items():
        trials = sorted((t for t in data.history if t.arm=="schedule" and t.model==m and t.seed==0),
                        key=lambda x:x.lr)
        for t in trials:
            last = data.history[t][-1]
            early, late = data.best(t,"first30"), data.best(t)
            rate = f"{t.lr:.5f}".rstrip("0")
            end = "Plateau" if last["stop"]=="ap_plateau" else "Cap"
            lines.append(" & ".join([label,rate,f"{early['ap']*100:.2f}",f"{late['ap']*100:.2f}",
                                     str(late["epoch"]),str(last["epoch"]),end])+" "+ROW)
    return tabular(r"Model & Rate & AP by 30 & Best AP & Best epoch & Last epoch & Stop",
                   "lrrrrrl",lines)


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
    return "".join([report_text(data,pairs),define("roundedtable",matched_results(data,pairs)),
                    define("durationtable",schedule_results(data)),
                    define("pairedtable",final_contrasts(data,pairs))])
