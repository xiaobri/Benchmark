"""Descriptive analyses of the five-seed window classification benchmark."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
from itertools import combinations
from statistics import mean, median, stdev

from study import (FAMILIES, FINE, HOSPITALS, MACRO, METRICS, SOURCE,
                   Study, display_order, leaders, ranks, spearman)
from transfer import DATA, FIVE, ROOT, SITES, check, read


def number(x: float) -> float:
    return round(x, 9)


def csv_text(rows: list[dict]) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def compare_ranks(a: dict, b: dict, families: dict) -> dict:
    """Exclude exact ties from pair reversals. No independence assumption for pairs."""
    result = {"spearman": number(spearman(a, b))}
    for kind in ("within", "between"):
        products = [(a[m] - a[n]) * (b[m] - b[n]) for m, n in combinations(a, 2)
                    if (families[m] == families[n]) == (kind == "within")]
        result[kind + "_reversals"] = sum(p < 0 for p in products)
        result[kind + "_comparable"] = sum(p != 0 for p in products)
    return result


def ranking(d: Study) -> list[dict]:
    rows = []
    for metric in METRICS:
        for h in (*SITES, MACRO):
            for family in ("All", *FAMILIES):
                filt = "" if family == "All" else family
                a = d.column(SOURCE, metric, filt)
                b = d.column(h, metric, filt)
                by_seed = []
                for s in FIVE:
                    by_seed.append(spearman({m: d.score(m, SOURCE, s, metric) for m in a},
                                             {m: d.score(m, h, s, metric) for m in a}))
                rows.append(dict(metric=metric, site=h, family=family, configurations=len(a),
                                 median=number(median(b.values())), **compare_ranks(a, b, d.family),
                                 seed_min=number(min(by_seed)), seed_max=number(max(by_seed))))
    return rows


def robustness(d: Study) -> list[dict]:
    rows = []
    rank = {h: ranks(d.column(h)) for h in HOSPITALS}
    for m in d.models:
        mu = [d.average(m, h) for h in SITES]
        std = [stdev(d.scores(m, h)) for h in SITES]
        shifts = [d.weights(m, h) for h in SITES]
        cutoffs = [float(d.selected[m, s]["threshold"]) for s in FIVE]
        rows.append(dict(model=m, site_sd=number(stdev(mu)), mean_seed_sd=number(mean(std)),
                         min_site=number(min(mu)), max_site=number(max(mu)),
                         threshold_min=min(cutoffs), threshold_max=max(cutoffs),
                         pooled_f1=number(d.weights(m, "pooled")),
                         **{"omit_" + h: number(x) for h, x in zip(SITES, shifts)},
                         **{"rank_" + h: rank[h][m] for h in HOSPITALS}))
    return rows


def decisions(d: Study) -> list[dict]:
    rows = []
    for m in d.models:
        for h in SITES:
            fp = [1000 * (1 - q) for q in d.scores(m, h, "specificity")]
            same_rate = [d.transport(m, h, s) for s in FIVE]
            rows.append(dict(model=m, site=h, observed_f1=number(d.average(m, h)),
                             f1_at_1pct=number(mean(same_rate)),
                             precision=number(d.average(m, h, "precision")),
                             recall=number(d.average(m, h, "recall")),
                             fp_per_1000_negatives=number(mean(fp)),
                             fp_min=number(min(fp)), fp_max=number(max(fp))))
    return rows


def adaptation(d: Study) -> list[dict]:
    rows = []
    for m in FINE + ("reve_base",):
        probe = "probe_reve" if m == "reve_base" else "probe_" + m
        for h in HOSPITALS:
            for k in METRICS:
                diffs = d.delta(m, probe, h, k)
                rows.append(dict(encoder=m, site=h, metric=k, mean_change=number(mean(diffs)),
                                 sd_change=number(stdev(diffs)), wins=sum(x > 0 for x in diffs),
                                 matched_normalization=int(m != "reve_base"),
                                 **{f"seed{s}": number(x) for s, x in zip(FIVE, diffs)}))
    return rows


def selection_sensitivity(d: Study) -> list[dict]:
    runs = {(m, s): [] for m in d.models for s in FIVE}
    for r in read("xiehe_epochs"):
        runs[r["model"], int(r["seed"])].append(r)
    rows = []
    for (m, seed), trace in runs.items():
        last = d.selected[m, seed]
        first = max(trace[:20], key=lambda r: (float(r["ap"]), int(r["epoch"])))
        best = max(trace, key=lambda r: (float(r["f1"]), -int(r["epoch"])))
        rows.append(dict(model=m, seed=seed, epoch_ap20=first["epoch"], epoch_ap30=last["epoch"],
                         epoch_f130=best["epoch"], ap_gain=number(float(last["ap"]) - float(first["ap"])),
                         f1_cost=number(float(best["f1"]) - float(last["f1"]))))
    return rows


def model_choice(d: Study) -> list[dict]:
    """Use four seeds to select within family, and measure external F1 on the fifth."""
    rows = []
    for family in FAMILIES:
        models = sorted(d.column(SOURCE, family=family))
        for seed in FIVE:
            metrics = {m: mean(d.score(m, SOURCE, s) for s in FIVE if s != seed) for m in models}
            chosen = max(models, key=metrics.get)
            observed = {m: d.score(m, MACRO, seed) for m in models}
            best = max(models, key=observed.get)
            rows.append(dict(family=family, seed=seed, selected=chosen,
                             external_f1=number(observed[chosen]), family_mean=number(mean(observed.values())),
                             hindsight_best=best, best_f1=number(observed[best]),
                             shortfall=number(observed[best] - observed[chosen])))
    return rows


def distributions(d: Study) -> list[dict]:
    """Unrounded seed values are used to form the five-number summaries."""
    rows = []
    chosen = leaders(d)
    for m in display_order(d):
        for h in HOSPITALS:
            for k in METRICS:
                values = d.scores(m, h, k)
                low, q1, mid, q3, high = sorted(values)
                rows.append(dict(model=m, family=d.family[m], site=h, metric=k, featured=int(m in chosen),
                                 mean=number(mean(values)), sd=number(stdev(values)),
                                 min=number(low), q1=number(q1), median=number(mid), q3=number(q3),
                                 max=number(high), **{f"seed{s}": number(v) for s, v in zip(FIVE, values)}))
    return rows


def operating_points(d: Study) -> list[dict]:
    """Compare each model with a classifier calling every window positive."""
    rows = []
    for h in SITES:
        records = [r for (_, _, v, site), r in d.external.items() if v == "record" and site == h]
        n, p = int(records[0]["windows"]), int(records[0]["positives"])
        naive = 2 * p / (n + p)
        rows.append(dict(site=h, prevalence=number(p/n), all_positive_f1=number(naive),
                         higher_f1=sum(d.average(m, h) > naive for m in d.models),
                         higher_ap=sum(d.average(m, h, "auprc") > p/n for m in d.models),
                         low_recall=sum(d.average(m, h, "recall") < .05 for m in d.models),
                         always_positive=sum(int(r["tp"])+int(r["fp"]) == n for r in records)))
    return rows


def choice_table(rows: list[dict]) -> str:
    output = []
    for family in FAMILIES:
        trials = [r for r in rows if r["family"] == family]
        averages = [100 * mean(r[k] for r in trials)
                    for k in ("family_mean", "external_f1", "best_f1", "shortfall")]
        output.append(family + " & " + " & ".join(f"{x:.2f}" for x in averages) + r" \\")
    return "\n".join([r"\newcommand{\choicerows}{%", *output, "}", ""])


def run(write: bool = False) -> None:
    d = Study()
    for function in [ranking, robustness, decisions, adaptation, selection_sensitivity,
                     model_choice, distributions, operating_points]:
        rows = function(d)
        path = DATA / (function.__name__ + ".csv")
        text = csv_text(rows)
        if write:
            path.write_text(text, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == text, path.name)
        print(f"{path.name}  {len(rows)} rows")
        if function is model_choice:
            table = ROOT / "paper" / "choice_rows.tex"
            content = choice_table(rows)
            if write:
                table.write_text(content, encoding="utf-8")
            else:
                check(table.read_text(encoding="utf-8") == content, table.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Export the diagnostic summaries")
    run(parser.parse_args().write)
