"""Paired directory bootstrap for private, aligned external predictions.

Input arrays contain TP, FP and FN counts with axes directory, configuration,
seed and cell (in that order). The final column order is TP, FP, FN. Only
across-directory summaries are exported.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from transfer import DATA, FIVE, SITES, check, read

REPETITIONS = 10000
RANDOM_SEED = 2027


def f1(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    return (2. * tp / (2 * tp + fp + fn)).mean(axis=-1)


def sample(counts: np.ndarray, rng: np.random.Generator) -> tuple:
    """Resample entire directories, with the same weights across models and seeds."""
    n = len(counts)
    check(n > 1 and np.all(counts >= 0), "invalid directory counts")
    labels = counts[..., 0] + counts[..., 2]
    positives = labels[:, 0, 0]
    check(np.all(labels == positives[:, None, None]), "label alignment")
    check(np.count_nonzero(positives) > 1, "insufficient positive directories")
    weights = rng.multinomial(n, np.full(n, 1 / n), REPETITIONS)
    empty = weights @ positives == 0
    rejected = 0
    while empty.any():
        rejected += int(empty.sum())
        weights[empty] = rng.multinomial(n, np.full(n, 1 / n), int(empty.sum()))
        empty = weights @ positives == 0
    flat = counts.astype('float64').reshape(n, -1)
    draws = f1((weights @ flat).reshape((REPETITIONS,) + counts.shape[1:]))
    total = counts.sum(axis=0)
    return f1(total), draws, f1(total - counts), rejected


def bootstrap_ranks(site: str, models: list[str], draws: np.ndarray) -> list[dict]:
    """Split the credit for a position evenly between all configurations tied for it."""
    rows = []
    for i, name in enumerate(models):
        x = draws[:, i:i+1]
        better = np.sum(draws > x, axis=1)
        tied = np.sum(draws == x, axis=1)
        ranks = better + (1 + tied) / 2
        lo, hi = np.quantile(ranks, [.025, .975], method="linear")
        rows.append(dict(site=site, model=name, p025=lo, median=np.median(ranks), p975=hi,
                         top1=np.mean((better == 0) / tied),
                         top5=np.clip((5 - better) / tied, 0, 1).mean()))
    return rows


def main(folder: Path, destination: Path) -> None:
    models = [r["model"] for r in read("models")]
    alignment = {(r["site"], r["model"], int(r["seed"])): r for r in read("external")
                 if r["view"] == "record"}
    rng = np.random.default_rng(RANDOM_SEED)
    estimates, samples, deletions = [], [], []
    profiles = []
    for site in SITES:
        counts = np.load(folder / (site + ".npy"), allow_pickle=False)
        expected = np.array([[[int(alignment[site, m, s][k]) for k in ("tp", "fp", "fn")]
                              for s in FIVE] for m in models])
        np.testing.assert_array_equal(counts.sum(axis=0), expected)
        estimate, draws, deleted, rejected = sample(counts, rng)
        estimates.append(estimate)
        samples.append(draws)
        deletions.append(deleted)
        pos = counts[:, 0, 0, 0] + counts[:, 0, 0, 2]
        profiles.append(dict(site=site, directories=len(pos), with_positives=np.count_nonzero(pos),
                             largest_positive_count=pos.max(), positives=pos.sum(), rejected=rejected))

    macro = np.mean(estimates, axis=0)
    estimates.append(macro)
    samples.append(np.mean(samples, axis=0))
    # Remove one directory in one hospital at a time. Keep equal hospital weights.
    deletions.append(np.concatenate([macro + (d - e) / len(SITES)
                                     for d, e in zip(deletions, estimates)]))
    rows, ranking = [], []
    contrasts = [("cbramod", "brainpro"), ("densenet121", "resnet50"), ("densenet121", "efficientnet_v2_s")]
    for h, observed, draws, removed in zip((*SITES, "macro4"), estimates, samples, deletions):
        ranking.extend(bootstrap_ranks(h, models, draws))
        for a, b in [(m, "") for m in models] + contrasts:
            i = models.index(a)
            def value(data: np.ndarray) -> np.ndarray:
                return data[..., i] - (data[..., models.index(b)] if b else 0.)
            low, high = np.quantile(value(draws), [.025, .975], method="linear")
            rows.append(dict(site=h, model=a, minus=b, f1=value(observed), p025=low, p975=high,
                             delete_min=value(removed).min(), delete_max=value(removed).max()))
    for filename, records in [("directories", profiles), ("recording_sensitivity", rows),
                              ("recording_ranks", ranking)]:
        with (destination / (filename + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory_counts", type=Path)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    main(args.directory_counts, args.output)
