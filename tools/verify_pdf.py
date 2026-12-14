"""Verify published tables, timing differences and embedded figure typefaces."""
from __future__ import annotations

import re
from collections import defaultdict
import subprocess
import unicodedata
from pathlib import Path
from statistics import mean, stdev

from gaps import paper_tables
from study import Study
from transfer import FIVE, N_MODELS, ROOT, SITES, VIEWS, check, read


def expected() -> tuple[dict, dict]:
    selected = {}
    for r in read("xiehe_epochs"):
        key = r["model"], int(r["seed"])
        candidate = (float(r["ap"]), int(r["epoch"]))
        if key not in selected or candidate > selected[key][0]:
            selected[key] = candidate, r
    targets = {(r["model"], int(r["seed"]), r["site"]): r
               for r in read("external") if r["view"] == "record"}
    summary, details = {}, {}
    for row in read("models"):
        m = row["model"]
        summary[m], details[m] = [], []
        for site in ("xiehe", "macro4", *SITES):
            for metric in (("f1", "auroc", "auprc") if site == "macro4" else ("f1", "auroc")):
                values = []
                for s in FIVE:
                    if site == "xiehe":
                        values.append(float(selected[m, s][1][metric]))
                    else:
                        hospitals = SITES if site == "macro4" else [site]
                        values.append(mean(float(targets[m, s, h][metric]) for h in hospitals))
                target = details if site in SITES else summary
                target[m].extend((mean(values), stdev(values)))
    return summary, details


def verify_chifeng(pages: list[str], roster: dict) -> int:
    """Verify the appendix comparison across full, exact-match and directory views."""
    caption = "Sensitivity to the Chifeng overlap rule."
    table = next(p for p in pages if caption in p).split(caption, 1)[1]
    rows = {(r["model"], r["view"], int(r["seed"])): r
            for r in read("external") if r["site"] == "chifeng"}
    count = 0
    for model in ("densenet121", "resnet50", "efficientnet_v2_s", "cbramod", "brainpro"):
        name = roster[model]["label"]
        line = next(r for r in table.splitlines() if r.strip().startswith(name + " "))
        expected_scores = [mean(float(rows[model, v, s][metric]) for s in FIVE)
                           for v in VIEWS for metric in ("f1", "auroc")]
        values = re.findall(r"\d+\.\d{2}", line)
        check(values == [f"{x * 100:.2f}" for x in expected_scores], ("Chifeng", model))
        count += len(values)
    return count


def verify_diagnostics(pages: list[str]) -> int:
    """Compare the three diagnostic tables, including signed rate contributions."""
    lines = paper_tables(Study()).splitlines()
    count = 0
    for name, caption in (("trainingrows", "Learning progress and threshold diagnostics."),
                          ("gaprows", "External F1 advantage of EfficientNetV2-S in points."),
                          ("timingrows", "Paired input controls.")):
        body = next(p for p in pages if caption in p).split(caption, 1)[1]
        start = next(i for i, line in enumerate(lines) if name in line) + 1
        for row in lines[start:]:
            if row == "}":
                break
            model = row.split(" & ")[0]
            match = next(x.strip() for x in body.splitlines() if x.strip().startswith(model + " "))
            pattern = r"[+−-]?\d+\.\d{2}"
            expected_scores = re.findall(pattern, row)
            check(re.findall(pattern, match.replace("−", "-")) == expected_scores, (name, model))
            count += len(expected_scores)
    check(count == 91, "diagnostic coverage")
    return count


def verify_timing_matrix(first_page: str) -> None:
    """Check all printed gaps independently of the plotting array and row sort."""
    controls = {(r["model"], r["site"], r["condition"]): r for r in read("input_controls")}
    conditions = ["joint_shift", "separate_shifts"]
    figure = first_page.split("Figure 1.")[0].replace("−", "-")
    labels = ["Xi’an", "Qilu", "Tiantan", "Chifeng", "Mean"]
    check(re.findall("|".join(labels), figure) == labels, "Figure 1 site order")
    cells = re.findall(r"[+-]\d+\.\d+", figure)
    check(len(cells) == 4 * len(labels), "Figure 1 endpoint count")
    for i, site in enumerate([*SITES, ""]):
        def gap(model: str, condition: str) -> float:
            return 100 * mean(float(controls[model, h, condition][f"seed{s}"])
                              - float(controls["cbramod", h, condition][f"seed{s}"])
                              for h in ([site] if site else SITES) for s in FIVE)
        numbers = [format(gap(m, k), "+.2f") for m in ("efficientnet_v2_s", "densenet121")
                   for k in conditions]
        check(cells[i*4:(i+1)*4] == numbers, ("Figure 1", labels[i]))


def verify_followup(pages: list[str]) -> None:
    """Reconstruct Tables 10–12 from the aggregate records alongside the paper."""
    inventory = next(p for p in pages if "Signal inventory before exclusions." in p)
    lines = [r.strip() for r in inventory.splitlines() if r.rstrip().endswith("Unverified")]
    audit = read("signal_audit")
    check(len(lines) == len(audit) == 6, "inventory rows")
    for line, row in zip(lines, audit):
        counts = [int(row[k]) for k in ("windows", "short", "all_flat")]
        counts.append(int(row["float32_y0"]) + int(row["float32_y1"]))
        pct = [float(row[k])*1e6 for k in ("p05", "p50", "p95")]
        check(line.split()[-8:-1] == [f"{x:,}" for x in counts] + [f"{x:.2f}" for x in pct],
              ("signal inventory", row["site"]))
    scale = inventory.split("Changing only the gain.")[1].split("Storage precision")[0]
    sensitivity = read("gain_sensitivity")
    check(len(sensitivity) == 150, "scale coverage")
    for model in ("cbramod", "brainpro"):
        for gain in (1, .001, .000001):
            cells = [float(r["auroc"]) for r in sensitivity if r["model"] == model
                     and r["site"] in SITES and float(r["relative_gain"]) == gain]
            check(len(cells) == 20 and f"{100*mean(cells):.2f}" in scale, ("scale", model, gain))
    checks = next(p for p in pages if "F1 at fixed review budgets." in p)
    alerts = read("alert_budget")
    ref = [r for r in read("external") if r["view"] == "record"]
    for model in ("densenet121", "efficientnet_v2_s", "cbramod", "brainpro"):
        name = next(r["label"] for r in read("models") if r["model"] == model)
        actual = next(r for r in checks.splitlines() if r.strip().startswith(name+" ")
                      and len(re.findall(r"\d+\.\d{2}", r)) == 4)
        values = [mean(float(r["f1"]) for r in alerts if r["model"] == model and int(r["budget"]) == b)
                  for b in (5, 10, 20)]
        values.append(mean(float(r["f1"]) for r in ref if r["model"] == model))
        check(re.findall(r"\d+\.\d{2}", actual) == [f"{100*x:.2f}" for x in values], name)
    rows = [r.replace("−", "-") for r in checks.splitlines() if re.search(r"\d/5\s*$", r)]
    check(len(rows) == 4, "public control rows")
    gaps = {(r["model"], r["cohort"], r["condition"]): r for r in read("public_gaps")}
    for i, line in enumerate(rows):
        key = ("efficientnet_v2_s", "densenet121")[i//2], ("vepi", "kural")[i%2]
        vals = [float(gaps[key + (cond,)][field]) for cond in ("joint", "separate", "change")
                for field in ("delta", "p025", "p975")]
        check(re.findall(r"-?\d+\.\d{2}", line) == [f"{100*x:.2f}" for x in vals]
              and line.strip().endswith(gaps[key + ("change",)]["reversals"]+"/5"), key)

    repeated = {(r["model"], int(r["draw"]), r["condition"]):
                mean(float(r[f"seed{s}"]) for s in FIVE) for r in read("kural_offsets")}
    paragraph = checks.split("Sensitivity to the offsets.")[-1].replace("−", "-")
    for model in ("efficientnet_v2_s", "densenet121"):
        first, last = [[100*(repeated[model, j, k] - repeated["cbramod", j, k])
                        for j in range(2032, 2064)] for k in ("joint_shift", "separate_shifts")]
        n = sum(a > 0 > b for a, b in zip(first, last))
        check(f"{n}/32" in paragraph and all(f"{mean(v):+.2f}" in paragraph
                                             for v in (first, last)), ("offset draws", model))


def verify_refits(pages: list[str]) -> None:
    """Read Tables 13 and 14 back from the PDF independently of the TeX writer."""
    text = "\n".join(pages)
    check("References" in pages[8] and "References" not in pages[7], "8 body pages")
    check("await author review" not in text.lower() and "before submission" not in text.lower(),
          "editorial placeholders")
    check("Table 13." in text and "Table 14." in text, "refit captions")
    table = text.split("Table 13.", 1)[1].split("Table 14.", 1)[0].replace("−", "-")
    duration = text.split("Table 14.", 1)[1]
    labels = {"densenet121":"DenseNet-121", "efficientnet_v2_s":"EfficientNetV2-S",
              "cbramod":"CBraMod", "brainpro":"BrainPro"}
    external = defaultdict(list)
    for row in read("refit_transfer"):
        if row["arm"] in ("matched", "precision"):
            external[row["model"],row["arm"],int(row["seed"])].append(row)
    rows = [line.split() for line in table.splitlines() if re.search(r" (Rounded|Original) +(Seed|All) +",line)]
    wanted = []
    for m, label in labels.items():
        arms = [("matched","Rounded"), ("precision","Original")]
        seeds = FIVE if all(len(external[m,k,s])==4 for k,_ in arms for s in FIVE) else (0,)
        metrics = {}
        for arm, title in arms:
            if not external[m,arm,0]:
                continue
            metrics[title] = [mean(100*mean(float(r[k]) for r in external[m,arm,s])
                                   for s in seeds) for k in ("f1","auroc","ap")]
        for title, values in metrics.items():
            delta = "—"
            if title=="Rounded" and "Original" in metrics:
                delta = f"{values[0]-metrics['Original'][0]:+.2f}"
            tag = ["All","five"] if len(seeds)==5 else ["Seed","0"]
            wanted.append([label,title,*tag,*[f"{x:.2f}" for x in values],delta])
    check(rows == wanted, ("Table 13",rows,wanted))
    curves = defaultdict(list)
    for r in read("refit_curves"):
        if r["arm"]=="schedule" and int(r["seed"])==0:
            curves[r["model"],float(r["lr"])].append(r)
    actual = [line.split() for line in duration.splitlines() if re.search(r" +(?:Plateau|Cap)\s*$",line)]
    expected = []
    for model, lr in sorted(curves, key=lambda k:(list(labels).index(k[0]), k[1])):
        records = curves[model,lr]
        early = max(float(r["ap"]) for r in records if int(r["epoch"])<=30)
        best = max(records, key=lambda r:(float(r["ap"]), int(r["epoch"])))
        last = max(records, key=lambda r:int(r["epoch"]))
        expected.append([labels[model], f"{lr:.5f}".rstrip("0"), f"{early*100:.2f}",
                         f"{float(best['ap'])*100:.2f}", best["epoch"], last["epoch"],
                         "Plateau" if last["stop"]=="ap_plateau" else "Cap"])
    check(actual==expected, ("Table 14",actual,expected))
    print(f"Verified {len(rows)} precision rows and {len(actual)} learning-rate rows in the PDF.")


def verify_precision_pages(pages: list[str]) -> None:
    """Independently check the rendered precision estimates, learning peaks and SDs."""
    a, b = (p.replace("−", "-") for p in pages[20:22])
    check("Figure 12." in a and "Table 15." in a and
          "Figure 13." in b and "Table 16." in b, "precision pages")
    names = {"DenseNet-121": "densenet121", "EfficientNetV2-S": "efficientnet_v2_s",
             "CBraMod": "cbramod", "BrainPro": "brainpro"}
    intervals = {(r["site"], r["model"], r["comparator"], r["effect"]): r
                 for r in read("precision_recordings")}
    expected = [f"{float(intervals[h,m,'cbramod',k]['estimate']):+.2f}"
                for h in (*SITES, "macro4") for k in ("original", "rounded")
                for m in ("efficientnet_v2_s", "densenet121")]
    check(re.findall(r"[+-]\d+\.\d{2}", a.split("Figure 12.")[0])==expected,
          "Figure 12 paired gaps")
    body = a.split("Table 15.")[1].split("What moved")[0]
    for label, model in names.items():
        line = next(line for line in body.splitlines() if line.strip().startswith(label+" "))
        values = [float(intervals["macro4", model, "", k][field])
                  for k in ("scores", "cutoff", "total") for field in ("estimate", "p025", "p975")]
        check(re.findall(r"-?\d+\.\d{2}", line)==[f"{x:.2f}" for x in values],
              ("Table 15",label))
    groups = defaultdict(list)
    for r in read("refit_curves"):
        if r["arm"]=="schedule" and int(r["seed"])==0:
            groups[r["model"],float(r["lr"])].append(float(r["ap"])*100)
    graph = b.split("Figure 13.")[0]
    selected_peaks = []
    for family in (("densenet121","efficientnet_v2_s"), ("cbramod","brainpro")):
        rates = {lr for m,lr in groups if m in family}
        best = max(rates, key=lambda lr:(mean(max(groups[m,lr]) for m in family), -lr))
        selected_peaks.extend(f"{max(groups[m,best]):.2f}" for m in family)
    check(sorted(re.findall(r"(?<!\d)\d{2}\.\d{2}\b", graph))==sorted(selected_peaks),
          "Figure 13 validation peaks")
    contrasts = {"Rounded vs. original":"rounded_minus_original",
                 "Random vs. ImageNet":"scratch_minus_matched",
                 "No bandpass or notch":"plain_minus_matched",
                 "Random order":"shuffle_minus_matched",
                 "Regional order":"regional_minus_matched",
                 "Longer at base rate":"longer_base",
                 "Longer at selected rate":"longer_selected",
                 "Selected vs. base rate":"selected_minus_base"}
    results = {(r["model"],r["contrast"],int(r["n"]),r["metric"]):r
               for r in read("refit_pairs") if int(r["n"])>1}
    count = 0
    for line in b.split("Table 16.")[1].splitlines():
        if line.count("±")!=3:
            continue
        prefix = " ".join(line.split()).split(" ± ")[0].split()
        model, label, n = names[prefix[0]], " ".join(prefix[1:-2]), int(prefix[-2])
        values = []
        for metric in ("f1","auroc","ap"):
            row = results.pop((model,contrasts[label],n,metric))
            values.extend((f"{float(row['delta']):+.2f}", f"{float(row['paired_sd']):.2f}"))
        check(re.findall(r"[+-]?\d+\.\d{2}",line)==values, ("Table 16",model,label))
        count += 1
    check(count and not results,"Table 16 coverage")
    print(f"Verified 20 refit gaps, 4 selected AP peaks, 36 decomposition values and {count} paired rows.")


def embedded_fonts(path: Path) -> set[str]:
    records = subprocess.check_output(["pdffonts", str(path)], text=True).splitlines()[2:]
    check(records and all(row.split()[-5] == "yes" for row in records), (path.name, "embedding"))
    return {row.split()[0].split("+")[-1] for row in records}


def verify_figure_fonts() -> None:
    paper = ROOT / "paper"
    linked = {m for path in paper.glob("*.tex")
              for m in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+\.pdf)\}", path.read_text())}
    check(len(linked) == 15 and {"overview.pdf","refit_learning.pdf","precision_sites.pdf"} <= linked,
          "figure inventory")
    roman = {"TimesNewRomanPSMT", "TimesNewRomanPS-BoldMT"}
    for name in sorted(linked - {"overview.pdf"}):
        check(embedded_fonts(paper / name) == roman, (name, "Times New Roman"))
    main_fonts = embedded_fonts(paper / "main.pdf")
    check(roman <= main_fonts and embedded_fonts(paper / "overview.pdf") <= main_fonts,
          "compiled figure fonts")


def main() -> None:
    content = subprocess.check_output(
        ["pdftotext", "-layout", str(ROOT / "paper/main.pdf"), "-"], text=True, encoding="utf-8")
    pages = unicodedata.normalize("NFKC", content).split("\f")
    verify_timing_matrix(pages[0])
    verify_figure_fonts()
    verify_followup(pages)
    verify_refits(pages)
    verify_precision_pages(pages)
    print("Verified the signal inventory, workload budgets and public comparisons.")
    print("Verified 20 Figure 1 differences and embedded Times New Roman in Figures 2–15.")
    summary, details = expected()
    roster = {m["model"]: m for m in read("models")}
    families = list(dict.fromkeys(r["family"] for r in roster.values()))
    order = sorted(roster, key=lambda m: (families.index(roster[m]["family"]), -summary[m][4]))
    total = 0
    for index, data in enumerate([summary, details], 1):
        page = next(p for p in pages if re.search(rf"^Table {index}\. ", p, re.M))
        lines = [r.strip() for r in page.splitlines() if r.count("±") >= 5]
        check(len(lines) == N_MODELS, (index, "rows", len(lines)))
        for model, line in zip(order, lines):
            check(line.startswith(roster[model]["label"]), (index, model, line))
            values = re.findall(r"\d+\.\d{2}", line)
            check(values == [f"{x * 100:.2f}" for x in data[model]], (index, model, values))
            if index == 1:
                ranks = [1 + sum(r[j] > summary[model][j] for r in summary.values()) for j in [0, 4]]
                check(line.replace(" ", "").endswith(f"{ranks[0]}→{ranks[1]}"), (model, "rank"))
            total += len(values)
    check("??" not in content and "TBD" not in content, "unresolved LaTeX markup")
    print(f"Verified {total} numeric entries and {len(order)} rank transitions in the PDF.")
    print(f"Verified {verify_diagnostics(pages)} values in the three diagnostic tables.")
    print(f"Verified {verify_chifeng(pages, roster)} Chifeng sensitivity scores in the appendix.")


if __name__ == "__main__":
    main()
