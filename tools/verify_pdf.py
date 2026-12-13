"""Verify published tables, timing differences and embedded figure typefaces."""
from __future__ import annotations

import re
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
    conditions = ["joint_shift", *(f"partial_{i}" for i in (1, 3, 6, 9, 12, 15)), "separate_shifts"]
    for label, site in (("Qilu", "qilu"), ("Chifeng", "chifeng"), ("Tiantan", "tiantan"),
                        ("Xi’an", "xian"), ("Mean", "")):
        def gap(condition: str) -> float:
            return 100 * mean(float(controls["efficientnet_v2_s", h, condition][f"seed{s}"])
                              - float(controls["cbramod", h, condition][f"seed{s}"])
                              for h in ([site] if site else SITES) for s in FIVE)
        numbers = [format(gap(k), "+.1f" if site else "+.2f") for k in conditions]
        check(any(label in line and re.findall(r"[+-]\d+\.\d+", line.replace("−", "-")) == numbers
                  for line in first_page.splitlines()), ("Figure 1", label))


def embedded_fonts(path: Path) -> set[str]:
    records = subprocess.check_output(["pdffonts", str(path)], text=True).splitlines()[2:]
    check(records and all(row.split()[-5] == "yes" for row in records), (path.name, "embedding"))
    return {row.split()[0].split("+")[-1] for row in records}


def verify_figure_fonts() -> None:
    paper = ROOT / "paper"
    linked = {m for path in paper.glob("*.tex")
              for m in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+\.pdf)\}", path.read_text())}
    check(len(linked) == 13 and "overview.pdf" in linked, "figure inventory")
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
    print("Verified 40 Figure 1 differences and embedded Times New Roman in Figures 2–13.")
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
