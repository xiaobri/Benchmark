"""Rebuild Table 2 from aggregate development and confirmation scores."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
import re
from statistics import mean, stdev

from transfer import FIVE, ROOT, SITES, check, read

DATA = ROOT / "results" / "tuning"
METRICS = ("f1", "auroc", "ap")
PARAMS = ("lr", "batch", "samples", "epochs", "dropout", "ratio", "loss", "gain",
          "head_mult", "interval", "weight_decay", "warmup", "clip", "micro", "eval_batch", "bf16")


def load(name: str) -> list[dict]:
    with (DATA / f"{name}.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def eligible() -> dict[str, dict]:
    """Use the citation year and the original validation mean, in Table 1C order."""
    years = {}
    bib = (ROOT / "paper/references.bib").read_text(encoding="utf-8")
    for entry in re.split(r"(?m)^@\w+\s*\{", bib)[1:]:
        key, _, fields = entry.partition(",")
        year = re.search(r"\byear\s*=\s*\{(\d{4})\}", fields, re.I)
        if year:
            years[key.strip()] = int(year[1])
    meta = {r["model"]: r for r in read("models")}
    baseline = {}
    for r in read("distributions"):
        if r["site"] not in ("xiehe", "macro4"):
            continue
        name = r["model"]
        model = meta[name]
        row = baseline.setdefault(name, dict(model=name, label=model["label"], family=model["family"],
                                             year=years[model["citation"]]))
        prefix = "baseline_external_" if r["site"] == "macro4" else "baseline_"
        key = prefix + ("ap" if r["metric"] == "auprc" else r["metric"])
        row[key], row[key + "_sd"] = float(r["mean"]), float(r["sd"])
    check(len(baseline) == 39, "Table 1C coverage")
    return {k: v for k, v in baseline.items() if v["year"] > 2023 and v["baseline_f1"] < .60}


def select(model: str, trials: list[dict]) -> dict:
    n = 6 if model.startswith("probe_") else 5
    check(len(trials) == n and {r["recipe"] for r in trials} == {f"p{i+1}" for i in range(n)},
          (model, "candidate coverage"))
    winner = min(trials, key=lambda t: (-float(t["f1"]), -float(t["ap"]), t["recipe"]))
    for r in trials:
        check(r["seed"] == "17" and int(r["selected"]) == int(r == winner), (model, "selection"))
    return winner


def stats(rows: list[dict], prefix: str = "") -> dict:
    out = {}
    for key in METRICS:
        values = [float(r[key]) for r in rows]
        out[prefix + key] = mean(values)
        out[prefix + key + "_sd"] = stdev(values)
    return out


def summaries() -> tuple[list[dict], list[dict]]:
    roster = eligible()
    trials, scores = load("search"), load("confirmation")
    check(len(roster) == 26 and len(trials) == 140 and len(scores) == 650, "tuning coverage")
    for r in trials + scores:
        check(all(0 <= float(r[k]) <= 1 for k in METRICS), r["model"])
        check(float(r["threshold"]) in [.05 * i for i in range(1, 20)], "threshold grid")
    index = {(r["model"], int(r["seed"]), r["site"]): r for r in scores}
    expected = {(model, seed, site) for model in roster for seed in FIVE for site in ("xiehe", *SITES)}
    check(len(index) == len(scores) and index.keys() == expected, "confirmation coverage")
    summary, hospitals = [], []
    for model, base in roster.items():
        candidates = [r for r in trials if r["model"] == model]
        selected = select(model, candidates)
        recipe = selected["recipe"]
        source, macro = [], []
        for seed in FIVE:
            dev = index[model, seed, "xiehe"]
            check(dev["recipe"] == recipe and 0 < int(dev["epoch"]) <= int(selected["epochs"])
                  and int(dev["epoch"]) % int(selected["interval"]) == 0, (model, seed))
            source.append(dev)
            sites = [index[model, seed, h] for h in SITES]
            check(all(s[k] == dev[k] for s in sites for k in ("recipe", "epoch", "threshold")),
                  (model, seed, "frozen evaluation"))
            macro.append({k: mean(float(s[k]) for s in sites) for k in METRICS})
        row = dict(base, recipe=recipe, n_search=len(candidates), n_confirm=len(source),
                   **{k: selected[k] for k in PARAMS}, **stats(source), **stats(macro, "external_"))
        for key in ("f1", "external_f1"):
            row[f"delta_{key}_pp"] = 100 * (row[key] - row["baseline_" + key])
        summary.append(row)
        for h in SITES:
            hospitals.append(dict(model=model, recipe=recipe, site=h,
                                  **stats([index[model, seed, h] for seed in FIVE])))
    return summary, hospitals


def rows_tex(rows: list[dict]) -> str:
    lines, family = [r"\newcommand{\tuningrows}{%"], None
    for r in rows:
        if family != r["family"]:
            family = r["family"]
            lines.append(rf"\modelgroup{{12}}{{{family}}}")
        cells = [r["label"], str(r["year"])]
        for prefix in ("", "external_"):
            f1 = prefix + "f1"
            cells.extend([f"{100*r['baseline_'+f1]:.2f}",
                          rf"{100*r[f1]:.2f}\spread{{{100*r[f1+'_sd']:.2f}}}",
                          f"${r['delta_'+f1+'_pp']:+.2f}$",
                          f"{100*r[prefix+'auroc']:.2f}", f"{100*r[prefix+'ap']:.2f}"])
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n}\n"


def csv_text(rows: list[dict]) -> str:
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: f"{v:.12g}" if isinstance(v, float) else v for k, v in r.items()})
    return output.getvalue()


def rebuild(write: bool = False) -> None:
    rows, sites = summaries()
    files = {DATA / "table2.csv": csv_text(rows), DATA / "sites.csv": csv_text(sites),
             ROOT / "paper/tuning_rows.tex": rows_tex(rows)}
    for path, content in files.items():
        if write:
            path.write_text(content, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == content, path.name)
    print("Checked 140 candidates, 130 Xiehe confirmations and 520 frozen hospital scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the paper rows and summaries")
    rebuild(parser.parse_args().write)
