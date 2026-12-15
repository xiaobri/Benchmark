"""Check the five-hospital aggregate records and rebuild the archived comparisons."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "transfer"
SITES = ("xian", "qilu", "tiantan", "chifeng")
VIEWS = ("full", "unique", "record")
FIVE = (0, 1, 2, 3, 42)
SITENAMES = ("Xi’an", "Qilu", "Tiantan", "Chifeng")
N_MODELS = 39
CONTRASTS = (("cbramod", "brainpro"), ("densenet121", "resnet50"),
             ("densenet121", "efficientnet_v2_s"), ("efficientnet_v2_s", "lowformer_e2"),
             ("efficientnet_v2_s", "cbramod"), ("efficientnet_v2_s", "brainpro"),
             ("efficientnet_v2_s", "tcformer"))
COHORTS = {"xian": (219711, 504), "qilu": (106983, 4946),
           "tiantan": (325755, 4283), "chifeng": (46053, 440)}


def read(name: str) -> list[dict]:
    with (DATA / (name + ".csv")).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check(value: bool, context: object) -> None:
    if not value:
        raise ValueError(f"Benchmark mismatch at {context}")


def same(x: object, y: object) -> bool:
    return isclose(float(x), float(y), rel_tol=1e-12, abs_tol=1e-12)


def cohort(view: str, site: str) -> tuple:
    if view != "full":
        if site == "xian":
            return 219521, 504
        if site == "chifeng":
            return (45793, 336) if view == "record" else (45827, 351)
    return COHORTS[site]


def verify_schedule(keys: set) -> None:
    runs = read("training_protocol")
    check(len(runs) == len(keys) and {(r["model"], int(r["seed"])) for r in runs} == keys,
          "training coverage")
    for r in runs:
        key = r["model"], int(r["seed"])
        check(tuple(int(r[k]) for k in ("epochs", "draws", "negatives", "positives",
                                        "batch_size", "last_batch")) == (30, 20000, 19355, 645, 128, 32), key)
        check(tuple(float(r[k]) for k in ("lr", "weight_decay", "focal_alpha", "focal_gamma"))
              == (.0005, .01, .85, 2.), key)
        rerun = key[0] == "reve_base" and key[1] in (0, 2)
        check(r["history"] == ("rerun" if rerun else "existing"), key)
        check(int(r["amp"]) == (key[0] == "reve_base"), key)
        n = int(r["fp32_retries"])
        check(0 <= n <= 4710 and (n > 0) == rerun, key)


def select(models: dict) -> dict:
    runs = defaultdict(list)
    for r in read("xiehe_epochs"):
        key = (r["model"], int(r["seed"]))
        tp, fp = int(r["tp"]), int(r["fp"])
        check(0 <= tp <= 3471 and 0 <= fp <= 162608, key)
        check(same(2 * tp / (3471 + tp + fp), r["f1"]), key)
        check(any(same(r["threshold"], i / 20) for i in range(1, 20)), key)
        check(all(0 <= float(r[k]) <= 1 for k in ("auroc", "ap")), key)
        runs[key].append(r)
    check(set(runs) == {(m, s) for m in models for s in FIVE}, "seed roster")
    verify_schedule(set(runs))
    transfer = {}
    for (m, s), rows in runs.items():
        check([int(r["epoch"]) for r in rows] == list(range(1, 31)), (m, s))
        transfer[m, s] = max(rows, key=lambda r: (float(r["ap"]), int(r["epoch"])))
    check(len(transfer) == N_MODELS * len(FIVE), "checkpoint roster")
    return transfer


def external(selected: dict) -> dict:
    data = {}
    for r in read("external"):
        m, s, v, h = r["model"], int(r["seed"]), r["view"], r["site"]
        key = m, s, v, h
        check(key not in data and h in SITES and v in VIEWS, key)
        source = selected[m, s]
        check(r["selection"] == "best_xiehe_auprc_grid19" and int(r["epochs"]) == 30, key)
        for k, field in [("epoch", "epoch"), ("threshold", "threshold"), ("source_f1", "f1"),
                         ("source_auroc", "auroc"), ("xiehe_ap", "ap")]:
            check(same(r[k], source[field]), (key, k))
        n, pos = cohort(v, h)
        tp, fp, fn, tn = [int(r[k]) for k in ("tp", "fp", "fn", "tn")]
        check((int(r["windows"]), int(r["positives"])) == (n, pos), key)
        check(tp + fn == pos and fp + tn == n - pos and min(tp, fp, fn, tn) >= 0, key)
        counts = dict(f1=2 * tp / (tp + fp + pos), precision=tp / max(1, tp + fp),
                      recall=tp / pos, specificity=tn / (tn + fp), accuracy=(tp + tn) / n)
        check(all(same(value, r[k]) for k, value in counts.items()), key)
        check(all(0 <= float(r[k]) <= 1 for k in ("auroc", "auprc")), key)
        data[key] = r
    check(len(data) == len(VIEWS) * len(selected) * len(SITES), "external coverage")
    for (m, s), h in product(selected, SITES):
        a, b, c = [data[m, s, v, h] for v in VIEWS]
        for x, y in ((a, b), (b, c)):
            check(all(int(x[k]) >= int(y[k]) for k in ("tp", "fp", "fn", "tn")), (m, s, h))
            if x["windows"] == y["windows"]:
                check(all(x[k] == y[k] for k in x if k != "view"), (m, s, h))
    overlap = read("training_overlap")
    check(len(overlap) == len(selected) and {(r["model"], int(r["seed"])) for r in overlap}
          == set(selected), "overlap coverage")
    for r in overlap:
        key = r["model"], int(r["seed"])
        check(r["epoch"] == selected[key]["epoch"], key)
        check(r["provenance"] == "reconstructed", key)
        n, p = int(r["sampled_matches"]), int(r["sampled_external_positives"])
        check(0 <= p <= 89 and 0 <= n - p <= 137, key)
    return data


def summary(name: str, models: dict, data: dict) -> dict:
    out = {}
    for r in read(name):
        m, v, h = r["model"], r["view"], r["site"]
        key = m, v, h
        check(m in models and h in (*SITES, "macro4") and v in VIEWS and key not in out, key)
        group = FIVE
        sites = SITES if h == "macro4" else (h,)
        check(tuple(map(int, r["seeds"].split())) == group and int(r["n_seeds"]) == len(group), key)
        check(r["selection"] == data[m, group[0], v, sites[0]]["selection"] and int(r["epochs"]) == 30, key)
        for metric in ("f1", "auroc", "auprc"):
            values = [mean(float(data[m, s, v, site][metric]) for site in sites) for s in group]
            check(same(mean(values), r[metric]) and same(stdev(values), r[metric + "_sd"]), (name, key, metric))
        out[key] = r
    check(len(out) == N_MODELS * 3 * 5, name)
    return out


def verify_recordings(models: dict, paired: dict) -> None:
    directories = {row["site"]: row for row in read("directories")}
    check(set(directories) == set(SITES), "directories")
    for h, row in directories.items():
        check(int(row["positives"]) == cohort("record", h)[1], h)
        check(1 < int(row["with_positives"]) <= int(row["directories"]), h)
        check(0 < int(row["largest_positive_count"]) < int(row["positives"]), h)
    coverage = set()
    for r in read("recording_sensitivity"):
        a, b, h = r["model"], r["minus"], r["site"]
        check((a, b, h) not in coverage, (a, b, h))
        coverage.add((a, b, h))
        observed = float(paired[a, "record", h]["f1"])
        if b:
            observed -= float(paired[b, "record", h]["f1"])
        check(same(observed, r["f1"]), (a, b, h))
        for lo, hi in (("p025", "p975"), ("delete_min", "delete_max")):
            check((-1 if b else 0) <= float(r[lo]) <= float(r[hi]) <= 1, (lo, hi))
    ranks = read("recording_ranks")
    check(len(ranks) == len(models) * (len(SITES) + 1), "rank coverage")
    for h in (*SITES, "macro4"):
        group = [r for r in ranks if r["site"] == h]
        check({r["model"] for r in group} == set(models), h)
        for r in group:
            check(1 <= float(r["p025"]) <= float(r["median"]) <= float(r["p975"]) <= len(models), h)
            check(0 <= float(r["top1"]) <= float(r["top5"]) <= 1, h)
        for k in (1, 5):
            check(same(sum(float(r["top" + str(k)]) for r in group), k), (h, k))
    pairs = {(m, "") for m in models}
    pairs.update(CONTRASTS)
    check(coverage == {(a, b, h) for a, b in pairs for h in (*SITES, "macro4")}, "intervals")


def load() -> tuple:
    models = {r["model"]: r for r in read("models")}
    check(len(models) == N_MODELS, "model roster")
    selected = select(models)
    data = external(selected)
    summary_rows = summary("all_seeds", models, data)
    verify_recordings(models, summary_rows)
    return models, selected, data, summary_rows


def estimates(models: dict, selected: dict, means: dict) -> tuple:
    first, second = {}, {}
    for m in models:
        first[m], second[m] = [], []
        for k in ("f1", "auroc"):
            values = [float(selected[m, seed][k]) for seed in FIVE]
            first[m].append((mean(values), stdev(values)))
        for h in ("macro4", *SITES):
            row = means[m, "record", h]
            if h == "macro4":
                first[m].extend((float(row[k]), float(row[k + "_sd"])) for k in ("f1", "auroc", "auprc"))
            else:
                second[m].extend((float(row[k]), float(row[k + "_sd"])) for k in ("f1", "auroc"))
    return first, second


def typeset(models: dict, selected: dict, means: dict) -> dict:
    first, second = estimates(models, selected, means)
    families = list(dict.fromkeys(row["family"] for row in models.values()))
    order = sorted(models, key=lambda m: (families.index(models[m]["family"]), -first[m][2][0]))
    family_leaders = {max((m for m in order if models[m]["family"] == f),
                          key=lambda m: first[m][2][0]) for f in families}
    files = {}
    doc = ["# Archived five-hospital results", "",
           "**Historical analysis only.** The 195 fits used different adapters and a training "
           "precision cue correlated with the label. They are excluded from the [current "
           "paper](../../paper/main.pdf). See the [direct study](../direct/README.md).", "",
           "Each entry is a percentage, reported as the mean ± sample SD over seeds 0, 1, 2, 3 and 42. "
           "The source checkpoint maximizes Xiehe validation AP over 30 epochs for each run. "
           "Its F1 threshold stays fixed at all four sites. The primary analysis excludes the affected "
           "Chifeng directory and redundant Xi’an windows. Each hospital receives equal weight.", "",
           "See the [protocol](README.md) for details and [all three scoring views](all_seeds.csv).", ""]
    doc[-1:-1] = ["", "Rows within each family are ordered by mean external F1. "
                         "The rank columns compare Xiehe and four-hospital F1 among all 39 configurations."]
    headers = ["Xiehe F1", "Xiehe AUROC", "Mean F1", "Mean AUROC", "Mean AP"]
    sites = [f"{h} {k}" for h in SITENAMES for k in ("F1", "AUROC")]
    for key, matrix, title, columns in [
        ("source", first, "Source validation and four-site means", headers),
        ("transfer", second, "External hospitals", sites),
    ]:
        width = len(columns) + (3 if key == "source" else 1)
        maxima = [max(r[j][0] for r in matrix.values()) for j in range(len(columns))]
        headings = columns + (["F1 rank (Xiehe → mean)"] if key == "source" else [])
        doc += ["## " + title, "", "| Configuration | " + " | ".join(headings) + " |",
                "|:--|" + "--:|" * len(headings)]
        lines = ["\\newcommand{\\" + key + "rows}{%"]
        family = None
        for m in order:
            meta = models[m]
            if family != meta["family"]:
                family = meta["family"]
                lines += [r"\midrule", rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{family}}}}}\\"]
                doc.append("| **" + family + "** |" + " |" * len(headings))
            name = meta["label"]
            cells = [r"\textbf{" + name + "}" if m in family_leaders else name]
            if key == "source":
                cells.append(r"{\scriptsize\citep{" + meta["citation"] + "}}")
            markdown = [name.replace("*", r"\*")]
            for j, (mu, sd) in enumerate(matrix[m]):
                best = mu == maxima[j]
                value, spread = f"{mu * 100:.2f}", f"{sd * 100:.2f}"
                bold = r"\textbf{" + value + "}" if best else value
                cells.append(bold + r"\spread{" + spread + "}")
                text = value + " ± " + spread
                markdown.append("**" + text + "**" if best else text)
            if key == "source":
                src, dest = [1 + sum(v[j][0] > first[m][j][0] for v in first.values()) for j in (0, 2)]
                cells.append(rf"\({src}{{\to}}{dest}\)")
                markdown.append(f"{src} → {dest}")
            lines.append(" & ".join(cells) + r" \\")
            doc.append("| " + " | ".join(markdown) + " |")
        files[ROOT / "paper" / (key + "_rows.tex")] = "\n".join([*lines, "}", ""])
        doc.append("")
    doc.append("\\* Local implementation. Frozen and fine-tuned encoders are distinct configurations.")
    files[DATA / "tables.md"] = "\n".join(doc) + "\n"
    return files


def verify(write: bool = False) -> None:
    models, selected, data, means = load()
    outputs = typeset(models, selected, means)
    for path, content in outputs.items():
        if write:
            path.write_text(content, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == content, path.name)
    print(f"Verified {len(models)} configurations, {len(selected)} checkpoints, "
          f"{len(data) // len(VIEWS)} hospital evaluations and three scoring views.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate both tables and Markdown")
    verify(parser.parse_args().write)
