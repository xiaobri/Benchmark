"""Compare the current paper to released computations and verify embedded fonts."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from statistics import mean
import subprocess
import unicodedata

from direct_report import LABEL, MODELS, PANELS, tables, verify
from transfer import FIVE, ROOT, SITES, check, read


def verify_followup(pages: list[str]) -> None:
    """Reconstruct the signal inventory from the hospital audit."""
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


def verify_refits(pages: list[str]) -> None:
    text = "\n".join(pages)
    table = text.split("Table 11.", 1)[1].split("Table 12.", 1)[0].replace("−", "-")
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
    check(rows == wanted, ("Table 11",rows,wanted))


def verify_precision_pages(pages: list[str]) -> None:
    """Independently check the rendered precision estimates, learning peaks and SDs."""
    a, b = (p.replace("−", "-") for p in pages[-2:])
    check("Figure 5." in a and "Table 13." in a and
          "Figure 6." in b and "Table 14." in b, "precision pages")
    names = {"DenseNet-121": "densenet121", "EfficientNetV2-S": "efficientnet_v2_s",
             "CBraMod": "cbramod", "BrainPro": "brainpro"}
    intervals = {(r["site"], r["model"], r["comparator"], r["effect"]): r
                 for r in read("precision_recordings")}
    expected = [f"{float(intervals[h,m,'cbramod',k]['estimate']):+.2f}"
                for h in (*SITES, "macro4") for k in ("original", "rounded")
                for m in ("efficientnet_v2_s", "densenet121")]
    check(re.findall(r"[+-]\d+\.\d{2}", a.split("Figure 5.")[0])==expected,
          "Figure 5 paired gaps")
    body = a.split("Table 13.")[1].split("What moved")[0]
    for label, model in names.items():
        line = next(line for line in body.splitlines() if line.strip().startswith(label+" "))
        values = [float(intervals["macro4", model, "", k][field])
                  for k in ("scores", "cutoff", "total") for field in ("estimate", "p025", "p975")]
        check(re.findall(r"-?\d+\.\d{2}", line)==[f"{x:.2f}" for x in values],
              ("Table 13",label))
    groups = defaultdict(list)
    for r in read("refit_curves"):
        if r["arm"]=="schedule" and int(r["seed"])==0:
            groups[r["model"],float(r["lr"])].append(float(r["ap"])*100)
    graph = b.split("Figure 6.")[0]
    selected_peaks = []
    for family in (("densenet121","efficientnet_v2_s"), ("cbramod","brainpro")):
        rates = {lr for m,lr in groups if m in family}
        best = max(rates, key=lambda lr:(mean(max(groups[m,lr]) for m in family), -lr))
        selected_peaks.extend(f"{max(groups[m,best]):.2f}" for m in family)
    check(sorted(re.findall(r"(?<!\d)\d{2}\.\d{2}\b", graph))==sorted(selected_peaks),
          "Figure 6 validation peaks")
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
    for line in b.split("Table 14.")[1].splitlines():
        if line.count("±")!=3:
            continue
        prefix = " ".join(line.split()).split(" ± ")[0].split()
        model, label, n = names[prefix[0]], " ".join(prefix[1:-2]), int(prefix[-2])
        values = []
        for metric in ("f1","auroc","ap"):
            row = results.pop((model,contrasts[label],n,metric))
            values.extend((f"{float(row['delta']):+.2f}", f"{float(row['paired_sd']):.2f}"))
        check(re.findall(r"[+-]?\d+\.\d{2}",line)==values, ("Table 14",model,label))
        count += 1
    check(count and not results,"Table 14 coverage")
    print(f"Verified 20 refit gaps, 4 selected AP peaks, 36 decomposition values and {count} paired rows.")


def embedded_fonts(path: Path) -> set[str]:
    records = subprocess.check_output(["pdffonts", str(path)], text=True).splitlines()[2:]
    check(records and all(row.split()[-5] == "yes" for row in records), (path.name, "embedding"))
    return {row.split()[0].split("+")[-1] for row in records}


def verify_fonts() -> None:
    paper = ROOT / "paper"
    roman = {"TimesNewRomanPSMT", "TimesNewRomanPS-BoldMT"}
    figures = ("direct_overview", "direct_interactions", "direct_learning", "direct_sites",
               "precision_sites", "refit_learning")
    for name in figures:
        check(embedded_fonts(paper / (name + ".pdf")) == roman, (name, "Times New Roman"))
    check(roman <= embedded_fonts(paper / "main.pdf"), "compiled figure fonts")


def verify_public(pages: list[str]) -> None:
    summary, estimates = verify()
    first = pages[0].split("Figure 1.")[0]
    for model in MODELS:
        line = next(t for t in first.splitlines() if LABEL[model] in t)
        cells = re.findall(r"[+-]\d+\.\d", line)
        expected = [f"{float(summary[ds, model]['change']):+.1f}" for ds in PANELS[:3]]
        check(cells == expected, (model, "Figure 1", cells, expected))
    text = "\n".join(pages)
    direct = tables(summary, estimates)
    names = {1: "publicrows", 2: "effectrows", 3: "externalrows", 4: "componentrows",
             6: "shiftrows", 7: "checkrows", 8: "rankrows", 9: "profilerows", 12: "matchedrows"}
    captions = list(re.finditer(r"^\s*Table (\d+)\. ", text, re.M))
    check([int(m[1]) for m in captions] == list(range(1, 15)), "table numbering")
    check(re.findall(r"^\s*Figure (\d+)\. ", text, re.M) == list("123456"), "figure inventory")
    check("End-to-end public evaluation" in text[captions[0].end():captions[1].start()],
          "public results first")
    count = 0
    for index, key in names.items():
        body = text[captions[index-1].end():captions[index].start()]
        lines = iter(" ".join(t.split()) for t in body.splitlines())
        for row in direct[key]:
            if " & " not in row:
                continue
            cells = row.split(" & ")
            labels = cells[:2] if key in ("publicrows", "shiftrows", "profilerows", "checkrows") else cells[:1]
            prefix = " ".join(a for a in labels if a)
            pattern = r"[+-]?\d+\.\d{2}|\d/[45]"
            desired = re.findall(pattern, row)
            line = next((t for t in lines if t.startswith(prefix + " ") and re.findall(pattern, t)), "")
            actual = re.findall(pattern, line.split("]", 1)[0] if key == "componentrows" else line)
            check(desired == actual, (index, prefix, desired, actual))
            count += len(actual)
    print(f"Verified 12 signed Figure 1 changes and {count} entries across nine tables.")


def main() -> None:
    text = subprocess.check_output(
        ["pdftotext", "-layout", str(ROOT / "paper/main.pdf"), "-"], text=True, encoding="utf-8")
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("’", "'")
    pages = [p for p in text.split("\f") if p.strip()]
    check(any("References" in p for p in pages[:9]), "body length")
    check(all(x not in text.lower() for x in ("??", "tbd", "before submission",
                                              "await author review", "tab:source")), "draft markup")
    verify_public(pages)
    verify_fonts()
    verify_followup(pages)
    verify_refits(pages)
    verify_precision_pages(pages)
    print(f"Verified {len(pages)} pages and six figures with embedded Times New Roman.")


if __name__ == "__main__":
    main()
