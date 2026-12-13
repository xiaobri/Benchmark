"""Rebuild the model contrasts used in the paper from public aggregates."""
from __future__ import annotations

import argparse
from statistics import mean

from study import MACRO, Study, at_prevalence
from transfer import FIVE, ROOT, SITES, check, read

BASE = "efficientnet_v2_s"
MODELS = (BASE, "lowformer_e2", "densenet121", "cbramod", "brainpro", "tcformer")
CONDITIONS = ("intact", "joint_shift", "separate_shifts", "shuffle_time", "shuffle_leads")


def split_gap(d: Study, first: str, second: str, h: str, seed: int) -> tuple[float, float]:
    """Average the two possible paths through recall and false-positive rate."""
    row = d.external[first, seed, "record", h]
    p = int(row["positives"]) / int(row["windows"])

    def f(a: str, b: str) -> float:
        r = d.score(a, h, seed, "recall")
        fpr = 1 - d.score(b, h, seed, "specificity")
        return at_prevalence(r, fpr, p)

    aa, ab = f(first, first), f(first, second)
    ba, bb = f(second, first), f(second, second)
    return (aa - ba + ab - bb) / 2, (aa - ab + ba - bb) / 2


def gap_rows(d: Study) -> list[str]:
    output = []
    for m in MODELS[1:]:
        pairs = [split_gap(d, BASE, m, h, s) for h in SITES for s in FIVE]
        recall, error = [mean(v) for v in zip(*pairs)]
        total = mean(d.delta(BASE, m, MACRO))
        check(abs(recall + error - total) < 1e-10, "F1 decomposition")
        # Reverse the stored contrast for DenseNet.
        reverse = (m, BASE, MACRO) in d.intervals
        interval = d.intervals[(m, BASE, MACRO) if reverse else (BASE, m, MACRO)]
        lo, hi = float(interval["p025"]), float(interval["p975"])
        if reverse:
            lo, hi = -hi, -lo
        check(abs(float(interval["f1"]) * (-1 if reverse else 1) - total) < 1e-9, m)
        values = [rf"${x*100:+.2f}$" for x in (total, recall, error)]
        output.append(" & ".join([d.meta[m]["label"], *values,
                                 rf"$[{100*lo:.2f}, {100*hi:.2f}]$"]) + r" \\")
    return output


def paper_tables(d: Study) -> str:
    histories = read("xiehe_epochs")
    limits = {(r["model"], r["site"]): r for r in read("thresholds")}
    scores = {(r["model"], r["site"], r["condition"]): r for r in read("input_controls")}
    timing, training = [], []
    for m in MODELS:
        model_rows = [r for r in histories if r["model"] == m]
        stats = [mean(max(float(r["ap"]) for r in model_rows if int(r["seed"]) == s
                          and int(r["epoch"]) <= n) for s in FIVE) for n in (5, 20, 30)]
        stats.append(d.average(m, MACRO))
        stats.extend(mean(float(limits[m, h][k]) for h in SITES)
                     for k in ("best_site_f1", "recall_10"))
        t = [mean(float(scores[m, h, c][f"seed{s}"]) for s in FIVE for h in SITES)
             for c in CONDITIONS]
        for rows, values in ((training, stats), (timing, t)):
            cells = [d.meta[m]["label"], *(f"{x * 100:.2f}" for x in values)]
            rows.append(" & ".join(cells) + r" \\")
    out = []
    for name, lines in (("trainingrows", training), ("gaprows", gap_rows(d)), ("timingrows", timing)):
        out.extend(["\\newcommand{\\" + name + "}{%", *lines, "}"])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    path = ROOT / "paper" / "gap_rows.tex"
    args = parser.parse_args()
    text = paper_tables(Study())
    if args.write:
        path.write_text(text, encoding="utf-8")
    else:
        check(path.read_text(encoding="utf-8") == text, "contrast tables")
    print("Verified training, error decomposition and perturbation tables.")
