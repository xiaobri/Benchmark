"""Rebuild the manuscript tables from released fold and seed aggregates."""
from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

from controlled_training import MODELS, SEEDS, Trial
from refits import Refits
from transfer import read as hospital_records
from transfer import ROOT, SITES, check

DATA = ROOT / "results/direct"
PANELS = ("vepi84", "kural", "chb", "vepi")
HOSPITALS = ("xiehe", *SITES, "external4")
LABEL = dict(vepi="vEpiSet-47", kural="Kural", chb="CHB-MIT", vepi84="vEpiSet-84",
             xiehe="Xiehe", xian="Xi'an", qilu="Qilu", tiantan="Tiantan", chifeng="Chifeng",
             external4="Four-site mean", efficientnet_v2_s="EfficientNetV2-S",
             densenet121="DenseNet-121", cbramod="CBraMod", brainpro="BrainPro")
PAIRS = {"family": (.5,.5,-.5,-.5), "eff_cb": (1,0,-1,0), "dense_cb": (0,1,-1,0),
         "eff_bp": (1,0,0,-1), "dense_bp": (0,1,0,-1)}
FOLDS = dict(vepi=1, kural=5, chb=5, vepi84=1)
END = chr(92)*2


def read(name: str) -> list[dict]:
    with (DATA/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def num(row: dict, key: str) -> float:
    return float(row[key])


def same(a: float, b: float) -> None:
    check(abs(a-b)<1e-7, ("mismatch", a, b))


def effect_table() -> dict:
    rows = read("public")+read("external")
    summary = {(r["dataset"],r["contrast"]):r for r in rows}
    check(len(summary)==len(rows)==90,"summary size")
    for ds in (*PANELS,*HOSPITALS):
        for key in (*MODELS,*PAIRS):
            r = summary[ds,key]
            same(num(r,"separate")-num(r,"joint"),num(r,"change"))
            if key in PAIRS:
                for col in ("intact","joint","separate","change"):
                    v = sum(c*num(summary[ds,m],col) for c,m in zip(PAIRS[key],MODELS))
                    same(v,num(r,col))
    return summary


def verify() -> tuple:
    summary = effect_table()
    rows, offsets, selection = (read(k) for k in ("fits","offsets","selection"))
    def key(r):
        return r["dataset"],r["model"],int(r["seed"]),int(r["fold"])
    indexes = {key(r):r for r in rows}
    check(len(rows)==len(indexes)==240 and len(offsets)==960 and len(selection)==960,
          "independent public fits")
    hist, draws = defaultdict(list), defaultdict(list)
    for entry in selection:
        hist[key(entry)].append(entry)
    for entry in offsets:
        draws[key(entry)].append(entry)
    estimates = {}
    for ds in PANELS:
        for model in MODELS:
            for seed in SEEDS:
                by_fold = []
                for f in range(FOLDS[ds]):
                    k = (ds,model,seed,f)
                    r = indexes[k]
                    curve = hist[k]
                    check(len(curve)==4 and sum(int(b["chosen"]) for b in curve)==1,"selection")
                    top = max(curve, key=lambda b:num(b,"ap"))
                    check(top["chosen"]=="1" and top["step"]==r["step"] and
                          top["threshold"]==r["threshold"],"validation AP")
                    same(num(r,"f1"),200*num(r,"tp")/(2*num(r,"tp")+num(r,"fp")+num(r,"fn")))
                    check(sorted(int(a["draw"]) for a in draws[k])==[9031,9032,9033,9034],"draws")
                    common = indexes[ds,MODELS[0],0,f]
                    for field in ("n","train","validation","positive","subjects"):
                        check(r[field]==common[field], "cohort pairing")
                    by_fold.append({**{col:num(r,col) for col in ("f1","ap","intact")},
                                    **{col:mean(num(q,col) for q in draws[k])
                                       for col in ("joint","separate")}})
                v = {c: mean(a[c] for a in by_fold) for c in by_fold[0]}
                estimates[ds,model,seed] = {**v,"change":v["separate"]-v["joint"]}
    sites = read("sites")
    check(len(sites)==100,"hospital test count")
    cohorts = {}
    for row in sites:
        signature = tuple(int(row[k]) for k in ("frame", "n", "positive", "directories"))
        check(cohorts.setdefault(row["site"], signature) == signature, "paired site populations")
        check(signature[1] == signature[2] + 2048, "site sample")
    check(set(cohorts) == set(HOSPITALS[:-1]), "hospital keys")
    check(tuple(sum(t) for t in zip(*cohorts.values()))[:3] == (859258, 23343, 13103),
          "frame, sample and positive counts")
    validate_draws(summary, offsets)
    for model in MODELS:
        for seed in SEEDS:
            for ds in HOSPITALS:
                subset = [r for r in sites if r["model"]==model and int(r["seed"])==seed and
                          (r["site"] in SITES if ds=="external4" else r["site"]==ds)]
                check(len(subset)==(4 if ds=="external4" else 1),"hospital completeness")
                v = {col:mean(num(a,col) for a in subset) for col in ("intact","joint","separate")}
                estimates[ds,model,seed] = {**v,"change":v["separate"]-v["joint"]}
    for ds in (*PANELS,*HOSPITALS):
        for key in (*MODELS,*PAIRS):
            r = summary[ds,key]
            vals = {}
            for field in ("intact","joint","separate","change"):
                def per_seed(s):
                    if key in MODELS:
                        return estimates[ds,key,s][field]
                    return sum(c*estimates[ds,m,s][field] for c,m in zip(PAIRS[key],MODELS))
                vals[field] = [per_seed(s) for s in SEEDS]
                same(mean(vals[field]),num(r,field))
                same(stdev(vals[field]),num(r,field+"_sd"))
                check(num(r,field+"_lo")<=num(r,field+"_hi"),"interval order")
            check(sum(v<0 for v in vals["change"])==int(r["negative_seeds"]), "sensitivity count")
            check(sum(a>0>b for a,b in zip(vals["joint"],vals["separate"]))==int(r["reversals"]),
                  "reversal count")
    validate_ranks()
    validate_components(summary, offsets)
    return summary, estimates


def validate_draws(summary: dict, rows: list[dict]) -> None:
    changes = defaultdict(list)
    for r in rows:
        changes[r["dataset"], r["model"], int(r["draw"])].append(
            num(r, "separate") - num(r, "joint"))
    pooled = {k: mean(vals) for k, vals in changes.items()}
    for ds in PANELS:
        for key in (*MODELS, *PAIRS):
            row = summary[ds, key]
            coeff = PAIRS.get(key, [int(m == key) for m in MODELS])
            draws = [sum(w * pooled[ds, m, d] for w, m in zip(coeff, MODELS))
                     for d in range(9031, 9035)]
            check(sum(v < 0 for v in draws) == int(row["negative_draws"]), "draw sign")
            same(min(draws), num(row, "draw_min"))
            same(max(draws), num(row, "draw_max"))


def validate_components(summary: dict, offsets: list[dict]) -> None:
    """Pair every component shift with the identical CHB-MIT reference condition."""
    def index(row: dict) -> tuple:
        return row["model"], int(row["fold"]), int(row["seed"]), int(row["draw"])

    joint = {index(r): num(r, "joint") for r in offsets if r["dataset"] == "chb"}
    raw = read("components")
    actual = {index(r): r for r in raw}
    check(len(raw) == len(actual) == 400 and actual.keys() == joint.keys(), "CHB-MIT coverage")
    for trial, r in actual.items():
        check(r["dataset"] == "chb", "component task")
        same(joint[trial], num(r, "joint"))
    entries = read("component_effects")
    effects = {r["contrast"]: r for r in entries}
    check(len(effects) == len(entries) == 9, "component contrasts")
    for key in (*MODELS, *PAIRS):
        row = effects[key]
        coeff = PAIRS.get(key, [int(m == key) for m in MODELS])

        def get(field: str, seed: int, draw: int) -> float:
            return sum(c * mean(num(actual[m, f, seed, draw], field) for f in range(5))
                       for c, m in zip(coeff, MODELS))

        def values(field: str) -> list[float]:
            return [mean(get(field, s, d) for d in range(9031, 9035)) for s in SEEDS]

        a, b = values("joint"), values("component")
        diff = [v-u for u, v in zip(a, b)]
        same(num(summary["chb", key], "joint"), num(row, "joint"))
        for vals, field in ((a, "joint"), (b, "separate"), (diff, "change")):
            same(mean(vals), num(row, field))
            same(stdev(vals), num(row, field + "_sd"))
        check(num(row, "change_lo") <= num(row, "change_hi"), "component interval")
        check(sum(v < 0 for v in diff) == int(row["negative_seeds"]), "component sign")
        check(sum(u > 0 > v for u, v in zip(a, b)) == int(row["reversals"]), "component reversal")


def validate_ranks() -> None:
    rows = read("ranks")
    ranks = {(r["dataset"], r["contrast"]): r for r in rows}
    checks = read("checks")
    scores = {(r["dataset"], r["model"]): r for r in checks}
    check(len(ranks) == len(rows) == 90 and len(scores) == len(checks) == 16, "score coverage")
    for ds in (*PANELS, *HOSPITALS):
        for key in (*MODELS, *PAIRS):
            r = ranks[ds, key]
            values = [num(r, f"seed{s}") for s in SEEDS]
            same(num(r, "mean"), mean(values))
            check(sum(v > 0 for v in values) == int(r["positive_seeds"]), "score signs")
            check(0 <= int(r["positive_draws"]) <= int(r["draws"]) == (4 if ds in PANELS else 1),
                  "rank displacement draws")
            if key in PAIRS:
                for seed, expected in zip(SEEDS, values):
                    same(expected, sum(w * num(ranks[ds, m], f"seed{seed}")
                                       for w, m in zip(PAIRS[key], MODELS)))
            if ds in PANELS:
                check(int(r["groups"]) == dict(vepi=9, vepi84=17, kural=100, chb=23)[ds]
                      and num(r, "min_delete") <= num(r, "max_delete"), "deletion check")
                if key in MODELS:
                    a = scores[ds, key]
                    same(num(a, "drift_change"), num(a, "separate_drift") - num(a, "joint_drift"))
                    same(num(r, "mean"), num(a, "drift_change"))
                    if int(a["eligible"]):
                        same(num(a, "change"), num(a, "separate") - num(a, "joint"))
            if ds == "external4":
                for seed, value in zip(SEEDS, values):
                    same(value, mean(num(ranks[h, key], f"seed{seed}") for h in SITES))



def decimal(x: float, signed: bool=False) -> str:
    x = round(x, 10)
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def spread(values: list[float]) -> str:
    return f"{mean(values):.2f}"+r"\spread{"+f"{stdev(values):.2f}"+"}"


def ci(r: dict) -> str:
    return rf"${num(r,'change'):+.2f}$ & $[{num(r,'change_lo'):+.2f},{num(r,'change_hi'):+.2f}]$"


def join(cells: list[str]) -> str:
    return " & ".join(cells)+" "+END


def matched_panels() -> tuple[list[str], list[str]]:
    """Use the same AP-selected rounded fit in the source and all four target cells."""
    curves = hospital_records("refit_curves")
    refits = Refits(curves, hospital_records("refit_transfer"))
    dev = {(r["model"], int(r["seed"]), int(r["epoch"])): r
           for r in curves if r["arm"] == "matched"}
    citations = {r["model"]: r["citation"] for r in hospital_records("models")}
    source, sites = [], []
    for model in MODELS:
        keys = [Trial(model, "matched", seed) for seed in SEEDS]
        chosen = [dev[model, t.seed, refits.best(t)["epoch"]] for t in keys]
        combined = [LABEL[model], r"{\scriptsize\citep{" + citations[model] + "}}"]
        combined.extend(spread([100 * num(r, col) for r in chosen]) for col in ("f1", "auroc"))
        combined.extend(spread([refits.means[t, "full"][col] for t in keys])
                        for col in ("f1", "auroc", "ap"))
        source.append(join(combined))
        site_values = [spread([100 * num(refits.sites[t, "full"][h], col) for t in keys])
                       for h in SITES for col in ("f1", "auroc")]
        sites.append(join([LABEL[model], *site_values]))
    return source, sites


def public_block(estimates: dict, cohorts: tuple) -> list[str]:
    return [join([LABEL[m], *[spread([estimates[ds, m, s][c] for s in SEEDS])
                              for ds in cohorts for c in ("f1", "intact", "ap")]])
            for m in MODELS]


def tables(summary: dict, estimates: dict) -> dict:
    pairs, checks, shifts, sites, profiles = [], [], [], [], []
    rank_rows = []
    rank = {(r["dataset"], r["contrast"]): r for r in read("ranks")}
    audit = {(r["dataset"],r["model"]):r for r in read("checks")}
    for ds in PANELS:
        if checks:
            checks.append(r"\midrule")
            shifts.append(r"\midrule")
        for i,m in enumerate(MODELS):
            lead = [LABEL[ds] if i==0 else "",LABEL[m]]
            r = summary[ds,m]
            shifts.append(join(lead + [decimal(num(r,k)) for k in ("joint","separate")] +
                               [ci(r), r["negative_seeds"]+"/5"]))
            a = audit[ds,m]
            extra = ["---"]*3 if not a["eligible"] or int(a["eligible"])==0 else [
                a["eligible"],decimal(num(a,"intact")),rf"${num(a,'change'):+.2f}$"]
            checks.append(join(lead+[decimal(num(a,c)) for c in ("joint_drift","separate_drift")]+
                               ["$" + decimal(num(a,"drift_change"), True) + "$"]+extra))
        a = rank[ds, "family"]
        rank_rows.append(join([LABEL[ds], *[("$" + decimal(num(rank[ds, m], "mean"), True) + "$")
                                             for m in MODELS], "$" + decimal(num(a, "mean"), True) + "$",
                                "[" + decimal(num(a, "min_delete")) + ", " +
                                decimal(num(a, "max_delete")) + "]", a["positive_seeds"] + "/5"]))
        r = summary[ds,"family"]
        pairs.append(join([LABEL[ds], f"${num(r,'joint'):+.2f}$",f"${num(r,'separate'):+.2f}$",
                           ci(r),r["negative_seeds"]+"/5",r["negative_draws"]+"/4",r["reversals"]+"/5"]))
    for h in HOSPITALS:
        r = summary[h,"family"]
        if h in ("xian","external4"):
            sites.append(r"\midrule")
        sites.append(join([LABEL[h]]+[decimal(num(summary[h,m],"intact")) for m in MODELS]+
                          [ci(r),r["negative_seeds"]+"/5"]))
        for i,m in enumerate(MODELS):
            t = summary[h,m]
            profiles.append(join([LABEL[h] if i==0 else "",LABEL[m]]+
                                 [decimal(num(t,c)) for c in ("intact","joint","separate")]+[ci(t)]))
        if h!="external4":
            profiles.append(r"\midrule")
    source, private = matched_panels()
    grouped = {r["contrast"]: r for r in read("component_effects")}
    components = [join([LABEL[m], ci(grouped[m])]) for m in MODELS]
    components.extend([r"\midrule", join(["Family gap", ci(grouped["family"])])])
    return {"publicfirst": public_block(estimates, PANELS[:2]),
            "publicsecond": public_block(estimates, PANELS[2:]), "matchedsource": source,
            "componentrows": components, "effectrows":pairs, "checkrows":checks, "shiftrows":shifts,
            "externalrows":sites, "profilerows":profiles, "matchedrows":private, "rankrows":rank_rows}


def render() -> str:
    rows = tables(*verify())
    return "".join(chr(92)+"newcommand{"+chr(92)+k+"}{%\n"+"\n".join(v)+"%\n}\n" for k,v in rows.items())


if __name__=="__main__":
    import sys
    path = ROOT/"paper/direct_rows.tex"
    expected = render()
    if "--write" in sys.argv:
        path.write_text(expected)
    check(path.read_text()==expected,"stale direct tables")
    print("Verified 240 public fits, 960 validation checks, 960 timing pairs, 400 CHB-MIT component pairs and 100 site evaluations.")
