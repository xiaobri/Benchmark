"""Generate manuscript tables from the verified, aggregate training curves."""
from __future__ import annotations

from statistics import mean
from typing import TYPE_CHECKING

from controlled_training import EEG, IMAGE, SEEDS, Trial
from transfer import SITES, check

if TYPE_CHECKING:
    from refits import Refits

ROW = r"\\"
NAMES = {"densenet121": "DenseNet-121", "efficientnet_v2_s": "EfficientNetV2-S",
         "cbramod": "CBraMod", "brainpro": "BrainPro"}


def define(name: str, contents: str) -> str:
    return "\\newcommand{\\" + name + "}{%\n" + contents + "%\n}\n"


def report_text(data: Refits, pairs: dict) -> str:
    t = Trial("cbramod", "schedule", 0, .0001)
    check(t in data.history, "missing duration comparison")
    low, high = data.best(t, "first30")["ap"]*100, data.best(t)["ap"]*100
    ep = data.best(t)["epoch"]
    abstract = (rf"With one training seed, CBraMod's best validation AP rose from "
                rf"{low:.2f}\% by epoch 30 to {high:.2f}\% at epoch {ep}.")
    main = (rf"At a learning rate of $10^{{-4}}$, CBraMod's best development AP rose from "
            rf"{low:.2f}\% by epoch 30 to {high:.2f}\% at epoch {ep} on seed 0. "
            r"This within-run comparison uses the restricted development split "
            r"(Appendix~\ref{app:refits}).")
    complete = [pairs.get((m, "rounded_minus_original", 5, "f1")) for m in NAMES]
    first_seed = [(label,pairs[m,"rounded_minus_original",1,"f1"]["delta"])
                  for m,label in NAMES.items() if (m,"rounded_minus_original",1,"f1") in pairs]
    if first_seed and not all(complete):
        if len(first_seed)==1:
            name, value = first_seed[0]
            outcome = rf"{name}'s four-site F1 by \({value:+.2f}\) points"
        else:
            effects = [v for _,v in first_seed]
            outcome = (rf"external F1 by \({min(effects):+.2f}\) to \({max(effects):+.2f}\) "
                       rf"points across {len(first_seed)} models")
        abstract = (rf"On one paired seed, rounding to float16 before filtering changed {outcome}. "
                    rf"In a separate run, extending CBraMod training beyond epoch 30 raised its "
                    rf"best validation AP from {low:.2f}\% to {high:.2f}\%.")
        main = (rf"On the restricted split at $10^{{-4}}$, CBraMod improved from "
                rf"{low:.2f}\% best AP by epoch 30 to {high:.2f}\% at epoch {ep}. "
                rf"Under a common adapter, float16 rounding changed {outcome}. "
                r"Both checks use seed 0 (Appendix~\ref{app:refits}).")
        if len(first_seed)==1 and first_seed[0][0]=="CBraMod":
            delta = pairs["cbramod","rounded_minus_original",1,"auroc"]["delta"]
            main = (rf"With seed 0 at $10^{{-4}}$, CBraMod's best validation AP rose from "
                    rf"{low:.2f}\% by epoch 30 to {high:.2f}\% at epoch {ep}. In separate "
                    rf"paired fits, rounding to float16 changed its external F1 by "
                    rf"\({value:+.2f}\) and AUROC by \({delta:+.2f}\) points "
                    r"(Appendix~\ref{app:refits}).")
        if [name for name, _ in first_seed]==["EfficientNetV2-S","CBraMod"]:
            _, e = first_seed[0]
            _, c = first_seed[1]
            auc = [pairs[m,"rounded_minus_original",1,"auroc"]["delta"]
                   for m in ("efficientnet_v2_s","cbramod")]
            abstract = (rf"On one paired seed, rounding to float16 before filtering changed "
                        rf"external F1 by \({e:+.2f}\) points for EfficientNetV2-S and "
                        rf"\({c:+.2f}\) for CBraMod. Their AUROC changes were "
                        rf"\({auc[0]:+.2f}\) and \({auc[1]:+.2f}\) points.")
            main = (rf"At $10^{{-4}}$ on the restricted split, CBraMod's best AP rose from "
                    rf"{low:.2f}\% by epoch 30 to {high:.2f}\% at epoch {ep}. In separate "
                    r"precision controls, the two models retained their F1 ordering after "
                    r"rounding. Both comparisons use seed 0 (Appendix~\ref{app:refits}).")
    if all(complete):
        values = [v["delta"] for v in complete]
        abstract = (rf"Rounding the training inputs to float16 before filtering changed external "
                    rf"F1 by \({min(values):+.2f}\) to \({max(values):+.2f}\) points across four models.")
        main = (rf"With a common adapter, rounding training inputs to float16 changed external "
                rf"F1 by \({min(values):+.2f}\) to \({max(values):+.2f}\) points across the four "
                r"models (five paired seeds, Appendix~\ref{app:refits}).")
        durations = [pairs.get((m, "longer_base", 4, "f1")) for m in NAMES]
        if all(durations):
            vals = [x["delta"] for x in durations]
            abstract += (rf" Extending training changed F1 by \({min(vals):+.2f}\) to "
                         rf"\({max(vals):+.2f}\) points on four confirmation seeds.")
            main += (rf" Extending training at the base rate changed F1 by "
                     rf"\({min(vals):+.2f}\) to \({max(vals):+.2f}\) points on four confirmation seeds.")
    details = []
    if ("cbramod","rounded_minus_original",1,"f1") in pairs:
        seeds = SEEDS if ("cbramod","rounded_minus_original",5,"f1") in pairs else (0,)
        def score(arm: str, h: str, s: int) -> float:
            return float(data.sites[Trial("cbramod",arm,s),"full"][h]["f1"])
        changes = [100*mean(score("matched",h,s)-score("precision",h,s) for s in seeds)
                   for h in SITES]
        tag = "over five seeds" if len(seeds)==5 else "on seed 0"
        details.append(rf"For CBraMod {tag}, rounding before filtering changed F1 by "
                       + ", ".join(rf"\({v:+.2f}\)" for v in changes[:3])
                       + rf" and \({changes[3]:+.2f}\) points at Xi'an, Qilu, Tiantan and "
                       r"Chifeng, respectively. The mean alone cannot establish equivalence.")
        if len(seeds)==1:
            a, b = [Trial("cbramod",k,0) for k in ("matched","precision")]
            new, old = data.best(a), data.best(b)
            if new["epoch"]==old["epoch"] and new["threshold"]!=old["threshold"]:
                details.append(f"Both fits selected epoch {new['epoch']}. Rounding shifted the "
                               f"source cutoff from {old['threshold']:.2f} to {new['threshold']:.2f}, "
                               "so the F1 differences also reflect threshold selection.")
            auc = [100*(float(data.sites[a,"full"][h]["auroc"]) -
                        float(data.sites[b,"full"][h]["auroc"])) for h in SITES]
            if max(auc)<0:
                details.append(rf"AUROC fell by {abs(max(auc)):.2f} to {abs(min(auc)):.2f} "
                               "points across the four hospitals.")
    key = "rounded_minus_original"
    models = ("efficientnet_v2_s", "cbramod")
    n = 5 if all((m,key,5,"f1") in pairs for m in models) else 1
    if all((m,key,n,"f1") in pairs for m in models):
        eff, cbra = [pairs[m,key,n,"f1"] for m in models]
        label = "over five paired seeds" if n==5 else "on seed 0"
        details.append(rf"Under common preprocessing {label}, the EfficientNetV2-S minus "
                       rf"CBraMod F1 gap changed from \({eff['second']-cbra['second']:+.2f}\) "
                       rf"to \({eff['first']-cbra['first']:+.2f}\) points after rounding. "
                       rf"EfficientNetV2-S AP changed by \({pairs[models[0],key,n,'ap']['delta']:+.2f}\) points.")
    for key, desc, models in (("scratch", "Random CNN initialization", list(NAMES)[:2]),
                               ("plain", "Omitting the filters", list(NAMES)),
                               ("shuffle", "Random lead order", list(NAMES))):
        compared = [pairs.get((m, key+"_minus_matched", 5, "f1")) for m in models]
        if all(compared):
            changes = [r["delta"] for r in compared]
            details.append(rf"{desc} changed mean external F1 by \({min(changes):+.2f}\) "
                           rf"to \({max(changes):+.2f}\) points across {len(models)} models.")
    if all((m,"longer_base",4,"f1") in pairs for m in NAMES):
        tuned = [pairs.get((m,"selected_minus_base",4,"f1")) for m in NAMES]
        changes = [r["delta"] for r in tuned if r]
        if changes:
            details.append(rf"With longer searches, changing to the family-selected rate shifted "
                           rf"F1 by \({min(changes):+.2f}\) to \({max(changes):+.2f}\) points "
                           rf"across the {len(changes)} models whose rates changed.")
        else:
            details.append("Both families selected the original learning rate.")
    return (define("refitabstract", abstract) + define("refitmain", main)
            + define("refitcontrols", " ".join(details)))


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
    return (r"\clearpage\subsection{Paired external effects}"+"\n"+
            r"Entries show mean differences in points $\pm$ sample SD over paired seeds. "
            r"Each seed averages four sites equally. Rounding uses original precision as "
            r"its reference. Other input changes use the rounded model in stored order. "
            r"Longer training compares the full search with the first 30 epochs of the same run. "
            r"Rate comparisons use the extended searches. Identical rates share a fit. "
            +rate_note+r"\par\medskip"+"\n"+table)


def render(data: Refits) -> str:
    pairs = {(r["model"],r["contrast"],r["n"],r["metric"]):r for r in data.contrasts()}
    return "".join([report_text(data,pairs),define("roundedtable",matched_results(data,pairs)),
                    define("durationtable",schedule_results(data)),
                    define("pairedtable",final_contrasts(data,pairs))])
