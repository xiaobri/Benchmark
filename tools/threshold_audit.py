"""Retrospective threshold diagnostics on aligned, retained evaluation windows.

For authorized replay, supply SITE/y.npy and SITE/MODEL/seedN.npy (probabilities)
in identical retained row order. Only whole-site averages across seeds leave the
private replay. The per-site optimum uses labels and never defines a deployment
threshold or a change to either main benchmark table.
"""
from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path
from statistics import mean

import numpy as np

from transfer import FIVE, SITES, check, read

BUDGETS = (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50)


def audit(y: np.ndarray, score: np.ndarray, row: dict) -> dict[str, float]:
    """One point per complete score tie group. The empty prediction has zero recall."""
    p = np.asarray(score, dtype=np.float64)
    check(y.shape == p.shape and y.ndim == 1 and np.isin(y, [0, 1]).all(), "input alignment")
    check(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "probabilities")
    positives = int(y.sum())
    negatives = len(y) - positives
    check(positives > 0 and negatives > 0, "missing class")
    sel = p > float(row["threshold"])
    tp = int(y[sel].sum())
    fp = int(sel.sum()) - tp
    for k, v in zip(("tp", "fp", "fn", "tn"), (tp, fp, positives - tp, negatives - fp)):
        check(int(row[k]) == v, ("operating point", k))
    ix = np.argsort(-p, kind="stable")
    ordered = p[ix]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(y) - 1]
    hits = np.r_[0, np.cumsum(y[ix], dtype=np.int64)[ends]]
    errors = np.r_[0, ends + 1] - hits
    auc = np.sum(np.diff(errors) * (hits[:-1] + hits[1:])) / (2 * positives * negatives)
    ap = np.sum(np.diff(hits) * hits[1:] / (ends + 1)) / positives
    for k, value in (("auroc", auc), ("auprc", ap)):
        check(abs(float(row[k]) - value) < 1e-10, ("rank metric", k, value, row[k]))
    f1 = np.max(2 * hits / (positives + hits + errors))
    check(f1 >= 2 * tp / (positives + tp + fp) - 1e-12, "cutoff sweep")
    out = {"best_site_f1": float(f1)}
    for b in BUDGETS:
        max_fp = b * negatives // 1000
        last = np.searchsorted(errors, max_fp, side="right") - 1
        out[f"recall_{b}"] = float(hits[last] / positives)
    return out


def analyze(load_pair: Callable[[str, str, int], tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    lookup = {(r["model"], r["site"], int(r["seed"])): r
              for r in read("external") if r["view"] == "record"}
    rows = []
    for r in read("models"):
        m = r["model"]
        for h in SITES:
            records = [audit(*load_pair(m, h, s), lookup[m, h, s]) for s in FIVE]
            rows.append(dict(model=m, site=h, **{
                k: f"{mean(x[k] for x in records):.9f}" for k in records[0]}))
    return rows


def write(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root: Path, output: Path) -> None:
    def load_pair(m: str, h: str, s: int) -> tuple[np.ndarray, np.ndarray]:
        return (np.load(root / h / "y.npy", allow_pickle=False),
                np.load(root / h / m / f"seed{s}.npy", allow_pickle=False))
    write(analyze(load_pair), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
