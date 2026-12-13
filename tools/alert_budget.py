"""Retrospective workload control using unlabeled site score quantiles."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np

from threshold_audit import audit, write
from transfer import FIVE, SITES, check, read

PER_THOUSAND = (5, 10, 20)


def budget_cut(score: np.ndarray, per_thousand: int) -> float:
    """Threshold only on the scores. All ties at the excluded boundary stay out."""
    check(score.ndim == 1 and score.size and np.isfinite(score).all(), "invalid scores")
    check(0 < per_thousand < 1000, "invalid workload")
    k = len(score) * per_thousand // 1000
    return float(np.partition(score, -k - 1)[-k - 1])


def measure(y: np.ndarray, score: np.ndarray, b: int) -> dict:
    cutoff = budget_cut(score, b)
    called = score > cutoff
    size, n, p = len(score), int(called.sum()), int(y.sum())
    check(n <= size * b // 1000 and 0 < p < size, "workload or labels")
    tp = int(y[called].sum())
    return dict(budget=b, windows=size, alerts=n, positives=p, tp=tp, fp=n-tp,
                f1=2*tp/(p+n), recall=tp/p, precision=tp/n if n else 0.)


def analyze(load: Callable[[str, str, int], tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    lookup = {(r["model"], r["site"], int(r["seed"])): r
              for r in read("external") if r["view"] == "record"}
    rows = []
    for meta in read("models"):
        m = meta["model"]
        for h in SITES:
            for s in FIVE:
                y, score = load(m, h, s)
                audit(y, score, lookup[m, h, s])
                for b in PER_THOUSAND:
                    rows.append(dict(model=m, site=h, seed=s, **measure(y, score, b)))
    return rows


def run(root: Path, out: Path) -> None:
    def load(m: str, h: str, s: int) -> tuple[np.ndarray, np.ndarray]:
        return (np.load(root / h / "y.npy", allow_pickle=False),
                np.load(root / h / m / f"seed{s}.npy", allow_pickle=False))
    write(analyze(load), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
