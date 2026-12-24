"""Compare the current paper to released computations and verify embedded fonts."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from statistics import mean, stdev
import subprocess
import unicodedata

from direct_report import LABEL, MODELS, PANELS, tables, verify
from transfer import FIVE, N_MODELS, ROOT, SITES, check, read
from tuning import summaries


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
    table = text.split("Table 12.", 1)[1].split("Table 13.", 1)[0].replace("−", "-")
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
    check(rows == wanted, ("Table 12",rows,wanted))


def verify_precision_pages(pages: list[str]) -> None:
    """Independently check the rendered precision estimates, learning peaks and SDs."""
    a = next(p for p in pages if "Figure 7. External F1" in p)
    b = next(p for p in pages if "Figure 8. Validation trajectories" in p)
    check("Figure 7." in a and "Table 14." in a and
          "Figure 8." in b and "Table 15." in b, "precision pages")
    names = {"DenseNet-121": "densenet121", "EfficientNetV2-S": "efficientnet_v2_s",
             "CBraMod": "cbramod", "BrainPro": "brainpro"}
    intervals = {(r["site"], r["model"], r["comparator"], r["effect"]): r
                 for r in read("precision_recordings")}
    expected = [f"{float(intervals[h,m,'cbramod',k]['estimate']):+.2f}"
                for h in (*SITES, "macro4") for k in ("original", "rounded")
                for m in ("efficientnet_v2_s", "densenet121")]
    check(re.findall(r"[+-]\d+\.\d{2}", a.split("Figure 7.")[0])==expected,
          "Figure 7 paired gaps")
    body = a.split("Table 14.")[1].split("What moved")[0]
    for label, model in names.items():
        line = next(line for line in body.splitlines() if line.strip().startswith(label+" "))
        values = [float(intervals["macro4", model, "", k][field])
                  for k in ("scores", "cutoff", "total") for field in ("estimate", "p025", "p975")]
        check(re.findall(r"-?\d+\.\d{2}", line)==[f"{x:.2f}" for x in values],
              ("Table 14",label))
    groups = defaultdict(list)
    for r in read("refit_curves"):
        if r["arm"]=="schedule" and int(r["seed"])==0:
            groups[r["model"],float(r["lr"])].append(float(r["ap"])*100)
    graph = b.split("Figure 8.")[0]
    selected_peaks = []
    for family in (("densenet121","efficientnet_v2_s"), ("cbramod","brainpro")):
        rates = {lr for m,lr in groups if m in family}
        best = max(rates, key=lambda lr:(mean(max(groups[m,lr]) for m in family), -lr))
        selected_peaks.extend(f"{max(groups[m,best]):.2f}" for m in family)
    check(sorted(re.findall(r"(?<!\d)\d{2}\.\d{2}\b", graph))==sorted(selected_peaks),
          "Figure 8 validation peaks")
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
    for line in b.split("Table 15.")[1].splitlines():
        if line.count("±")!=3:
            continue
        prefix = " ".join(line.split()).split(" ± ")[0].split()
        model, label, n = names[prefix[0]], " ".join(prefix[1:-2]), int(prefix[-2])
        values = []
        for metric in ("f1","auroc","ap"):
            row = results.pop((model,contrasts[label],n,metric))
            values.extend((f"{float(row['delta']):+.2f}", f"{float(row['paired_sd']):.2f}"))
        check(re.findall(r"[+-]?\d+\.\d{2}",line)==values, ("Table 15",model,label))
        count += 1
    check(count and not results,"Table 15 coverage")
    print(f"Verified 20 refit gaps, 4 selected AP peaks, 36 decomposition values and {count} paired rows.")


def embedded_fonts(path: Path) -> set[str]:
    records = subprocess.check_output(["pdffonts", str(path)], text=True).splitlines()[2:]
    check(records and all(row.split()[-5] == "yes" for row in records), (path.name, "embedding"))
    return {row.split()[0].split("+")[-1] for row in records}


def verify_fonts() -> None:
    paper = ROOT / "paper"
    roman = {"TimesNewRomanPSMT", "TimesNewRomanPS-BoldMT"}
    figures = ("direct_overview", "tuning_violin", "direct_interactions", "direct_learning", "direct_sites",
               "tuning_profiles", "precision_sites", "refit_learning", "all_f1", "all_auroc",
               "tuning_profiles_vision_probes", "tuning_profiles_scratch_finetune")
    for name in figures:
        check(embedded_fonts(paper / (name + ".pdf")) == roman, (name, "Times New Roman"))
    check(roman <= embedded_fonts(paper / "main.pdf"), "compiled figure fonts")


def verify_full_panels(pages: list[str]) -> None:
    """Rebuild every original mean and SD from seed records, independent of TeX."""
    models = read("models")
    families = list(dict.fromkeys(row["family"] for row in models))
    validation = defaultdict(list)
    for row in read("xiehe_epochs"):
        validation[row["model"], int(row["seed"])].append(row)
    check(len(validation) == N_MODELS * len(FIVE), "original run coverage")
    best = {key: max(rows, key=lambda r: (float(r["ap"]), int(r["epoch"])))
            for key, rows in validation.items()}
    external = {(r["model"], int(r["seed"]), r["site"]): r
                for r in read("external") if r["view"] == "record"}
    check(len(external) == len(best) * len(SITES), "original hospital coverage")
    expected = {}
    for meta in models:
        m = meta["model"]
        dev = [[float(best[m, seed][k]) for seed in FIVE] for k in ("f1", "auroc")]
        macro = [[mean(float(external[m, seed, site][k]) for site in SITES)
                  for seed in FIVE] for k in ("f1", "auroc", "auprc")]
        sites = [[float(external[m, seed, site][k]) for seed in FIVE]
                 for site in SITES for k in ("f1", "auroc")]
        expected[m] = (dev + macro, sites)

    def sort_key(meta: dict) -> tuple:
        return families.index(meta["family"]), -mean(expected[meta["model"]][0][2])

    ordered = sorted(models, key=sort_key)
    count = 0
    for block, (i, width) in enumerate(((1, 5), (3, 8))):
        page = next(p for p in pages if re.search(rf"^Table {i}\. ", p, re.M))
        page = "\n".join(" ".join(t.split()) for t in page.splitlines())
        match = re.search(r"^A Public tasks.*^B Matched Xiehe refits.*^C Original Xiehe study "
                          r"All 39 configurations", page, re.M | re.S)
        check(match is not None, ("missing or reordered panels", i))
        body = page[match.end():]
        check([t for t in body.splitlines() if t in families] == families, ("family order", i))
        rows = [t for t in body.splitlines() if "±" in t]
        check(len(rows) == N_MODELS, ("printed roster", i, len(rows)))
        for meta, line in zip(ordered, rows):
            check(line.startswith(meta["label"] + " ") and line.count("±") == width,
                  ("label or SD count", i, meta["model"], line))
            vals = expected[meta["model"]][block]
            wanted = [f"{100*v:.2f}" for trial in vals for v in (mean(trial), stdev(trial))]
            check(re.findall(r"\d+\.\d{2}", line) == wanted, (i, meta["model"]))
            count += len(wanted)
    check(count == 1014, "original means and SDs")
    print(f"Verified all 39 original configurations in both tables and {count} means and SDs.")


def verify_tuned(pages: list[str]) -> None:
    """Check the printed Table 2 against the original and retuned aggregate records."""
    page = next(p for p in pages if re.search(r"^Table 2\. ", p, re.M))
    lines = [" ".join(line.split()) for line in page.splitlines() if "±" in line]
    rows, _ = summaries()
    check(len(lines) == len(rows) == 26, "tuning roster")
    for row, line in zip(rows, lines):
        check(line.startswith(f"{row['label']} {row['year']} "), ("tuned label", row["model"]))
        expected = []
        for prefix in ("", "external_"):
            f1 = prefix + "f1"
            for key in ("baseline_" + f1, f1, f1 + "_sd"):
                expected.append(f"{100 * row[key]:.2f}")
            expected.append(f"{row['delta_' + f1 + '_pp']:+.2f}")
            expected.extend(f"{100 * row[prefix + k]:.2f}" for k in ("auroc", "ap"))
        check(re.findall(r"[+-]?\d+\.\d{2}", line) == expected, ("Table 2", row["model"], line))
    print("Verified all 26 tuned configurations and 312 Table 2 values.")


def verify_violin(pages: list[str]) -> None:
    """Check the six paired comparisons immediately after Table 2 in either edition."""
    caption = re.compile(r"^\s*(Table|表|Figure|图)\s*(\d+)\. ", re.M)
    captions = [(i, m) for i, page in enumerate(pages) for m in caption.finditer(page)]
    pairs = [(j, figure) for (i, table), (j, figure) in zip(captions, captions[1:])
             if table[1] in ("Table", "表") and figure[1] in ("Figure", "图")
             and table[2] == figure[2] == "2" and j - i <= 1]
    check(len(pairs) == 1, "Figure 2 must follow Table 2")
    index, figure = pairs[0]
    graph = pages[index][:figure.start()].replace("−", "-")
    printed = [" ".join(line.split()) for line in graph.splitlines()
               if "Mean change" in line or re.search(r"\([a-f]\)", line)]
    rows, _ = summaries()
    expected = []
    for prefix, site, letters in (("", "Xiehe validation", "abc"),
                                  ("external_", "Four-site mean", "def")):
        titles, changes = [], []
        for letter, metric in zip(letters, ("F1", "AUROC", "AP")):
            titles.append(f"({letter}) {site} · {metric}")
            key = prefix + metric.lower()
            deltas = [row[key] - row["baseline_" + key] for row in rows]
            count = sum(d > 0 for d in deltas)
            changes.append(f"Mean change {100*mean(deltas):+.2f} pp · {count}/{len(rows)} improved")
        expected.extend((" ".join(titles), " ".join(changes)))
    check(printed == expected, ("Figure 2 panels, mean changes and gain counts", printed, expected))
    print("Verified six paired mean changes and counts of improved configurations in Figure 2.")


def verify_profiles(pages: list[str]) -> None:
    """Check the overview and both detail pages against the underlying Table 2 records."""
    rows, hospitals = summaries()
    original = {(r["model"], r["site"]): float(r["mean"]) for r in read("distributions")
                if r["metric"] == "f1"}
    tuned = {(r["model"], r["site"]): r["f1"] for r in hospitals}
    by_model = {r["model"]: r for r in rows}
    gains = {m: {h: 100 * (tuned[m, h] - original[m, h]) for h in SITES} for m in by_model}
    check(sum(all(x > 0 for x in d.values()) for d in gains.values()) == 11, "all-site gains")

    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row["model"])
    vision, scratch, finetune, probes = families.values()
    labels = {re.escape(r["label"]) for r in rows}
    model_pattern = re.compile(r"(?<!\S)(?:" + "|".join(sorted(labels)) + r")(?!\S)")

    def verify_graph(number: int, names: list[str], widths: tuple[int, ...]) -> str:
        caption = re.compile(rf"^\s*(?:Figure|图)\s*{number}\.", re.M)
        graphs = [caption.split(p, maxsplit=1)[0] for p in pages if caption.search(p)]
        check(len(graphs) == 1, (number, "profile caption"))
        graph = graphs[0].replace("’", "'").replace("−", "-")
        check(model_pattern.findall(graph) == [by_model[m]["label"] for m in names],
              (number, "configuration order"))
        # Poppler reads each row from top to bottom, and each pair of spokes left to right.
        pairs = (("chifeng", "xian"), ("tiantan", "qilu"))
        site_pattern = re.compile(r"Xiehe \(val\.\)|Chifeng|Xi'an|Tiantan|Qilu")
        expected = []
        sites = []
        start = 0
        for width in widths:
            models = names[start:start + width]
            start += width
            sites.extend(["Xiehe (val.)"] * width + ["Chifeng", "Xi'an"] * width
                         + ["Tiantan", "Qilu"] * width)
            expected.extend(by_model[m]["delta_f1_pp"] for m in models)
            for pair in pairs:
                expected.extend(gains[m][h] for m in models for h in pair)
            expected.extend(by_model[m]["delta_external_f1_pp"] for m in models)
        check(site_pattern.findall(graph) == sites, (number, "hospital order"))
        printed = [f"{x:+.3f}" if 0 < abs(x) < .005 else f"{x:+.2f}" for x in expected]
        check(re.findall(r"[+-]\d+\.\d+", graph) == printed, (number, "site and mean changes"))
        counts = [sum(x > 0 for x in gains[m].values()) for m in names]
        check(re.findall(r"(\d)/4 sites", graph) == list(map(str, counts)), (number, "site counts"))
        return graph

    examples = ["cpubone_b2", "efficientvim_m1", "medgnn", "elm",
                "cbramod", "brainpro", "labram", "leaf_instruct"]
    overview = verify_graph(6, examples, (4, 4))
    titles = [f"({letter}) {by_model[m]['label']}" for letter, m in zip("abcdefgh", examples)]
    lines = [" ".join(line.split()) for line in overview.splitlines() if re.search(r"\([a-h]\)", line)]
    check(lines == [" ".join(titles[:4]), " ".join(titles[4:])], "Figure 6 panel rows")

    layouts = {11: (vision, probes, (2, 4, 3, 3)), 12: (scratch, finetune, (4, 3, 4, 3))}
    for number, (first, second, widths) in layouts.items():
        names = first + second
        graph = verify_graph(number, names, widths)
        expected_groups = []
        for group in (first, second):
            mean_up = sum(by_model[m]["delta_external_f1_pp"] > 0 for m in group)
            all_up = sum(min(gains[m].values()) > 0 for m in group)
            expected_groups.append((f"{mean_up}/{len(group)}", f"{all_up}/{len(group)}"))
        printed_groups = re.findall(r"Higher four-site mean\s+(\d+/\d+).*Higher at all four\s+(\d+/\d+)",
                                    graph)
        check(printed_groups == expected_groups, (number, "family summaries"))
    print("Verified eight example profiles and 26 appendix profiles, "
          "including 170 hospital changes, 34 external changes and 34 site counts.")


def verify_public(pages: list[str]) -> None:
    summary, estimates = verify()
    first = pages[0].split("Figure 1.")[0]
    for model in MODELS:
        line = next(t for t in first.splitlines() if LABEL[model] in t)
        cells = re.findall(r"[+-]\d+\.\d", line)
        expected = [f"{float(summary[ds, model]['change']):+.1f}" for ds in PANELS[:3]]
        check(cells == expected, (model, "Figure 1", cells, expected))
    for name, fields in (("Change in CNN lead", ("change",)),
                         ("95% paired interval", ("change_lo", "change_hi"))):
        line = next(t for t in first.splitlines() if name in t)
        cells = re.findall(r"[+-]\d+\.\d{2}", line)
        expected = [f"{float(summary[ds, 'family'][key]):+.2f}"
                    for ds in PANELS[:3] for key in fields]
        check(cells == expected, (name, "Figure 1", cells, expected))
    text = "\n".join(pages)
    direct = tables(summary, estimates)
    names = {1: ("publicfirst", "publicsecond", "matchedsource"), 3: ("effectrows", "matchedrows"),
             4: ("externalrows",), 5: ("componentrows",), 7: ("shiftrows",), 8: ("checkrows",),
             9: ("rankrows",), 10: ("profilerows",)}
    captions = list(re.finditer(r"^\s*Table (\d+)\. ", text, re.M))
    check([int(m[1]) for m in captions] == list(range(1, 17)), "table numbering")
    check(re.findall(r"^\s*Figure (\d+)\. ", text, re.M) == [str(i) for i in range(1, 13)],
          "figure inventory")
    count = 0
    for index, keys in names.items():
        body = text[captions[index-1].end():captions[index].start()]
        if index in (1, 3):
            body = re.split(r"^C\s+Original Xiehe study", body, flags=re.M)[0]
        lines = iter(" ".join(t.split()) for t in body.splitlines())
        for key, row in ((k, r) for k in keys for r in direct[k]):
            if " & " not in row:
                continue
            cells = row.split(" & ")
            labels = cells[:2] if key in ("shiftrows", "profilerows", "checkrows") else cells[:1]
            prefix = " ".join(a for a in labels if a)
            pattern = r"[+-]?\d+\.\d{2}|\d/[45]"
            desired = re.findall(pattern, row)
            line = next((t for t in lines if t.startswith(prefix + " ") and re.findall(pattern, t)), "")
            actual = re.findall(pattern, line.split("]", 1)[0] if key == "componentrows" else line)
            check(desired == actual, (index, prefix, desired, actual))
            count += len(actual)
    print(f"Verified 12 model changes, three family contrasts and their intervals in Figure 1 "
          f"and {count} entries across eight tables.")


def main() -> None:
    text = subprocess.check_output(
        ["pdftotext", "-layout", str(ROOT / "paper/main.pdf"), "-"], text=True, encoding="utf-8")
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("’", "'")
    pages = [p for p in text.split("\f") if p.strip()]
    check(any("References" in p for p in pages[:9]), "body length")
    check(all(x not in text.lower() for x in ("??", "tbd", "before submission",
                                              "await author review", "tab:source")), "draft markup")
    verify_full_panels(pages)
    verify_tuned(pages)
    verify_violin(pages)
    verify_profiles(pages)
    verify_public(pages)
    verify_fonts()
    verify_followup(pages)
    verify_refits(pages)
    verify_precision_pages(pages)
    print(f"Verified {len(pages)} pages and twelve figures with embedded Times New Roman.")


if __name__ == "__main__":
    main()
