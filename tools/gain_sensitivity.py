"""Inference-only sensitivity to an error in the global EEG adapter gain."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from input_controls import NEGATIVES, design
from public_replay import auc
from transfer import SITES, check

GAINS = (1., .001, .000001)
ENCODERS = ("cbramod", "brainpro")


def sample(y: np.ndarray, site: str) -> np.ndarray:
    """Apply to Xiehe validation or to external labels after primary exclusions."""
    if site in SITES:
        return design(y, site)[0]
    check(site == "xiehe" and y.ndim == 1 and np.isin(y, [0, 1]).all(), "site or targets")
    rng = np.random.default_rng(2026)
    negatives = rng.choice(np.flatnonzero(y == 0), NEGATIVES, replace=False)
    return np.sort(np.r_[np.flatnonzero(y == 1), negatives])


def measure(y: np.ndarray, predict: Callable[[float], np.ndarray]) -> list[dict]:
    """Predict on the same rows for each gain applied to the processed FP32 input.

    The callback returns the frozen model's sigmoid scores in paired row order.
    Unit evidence must come from acquisition and export data, never these scores.
    """
    results = []
    for ratio in GAINS:
        score = predict(ratio)
        check(np.all((0 <= score) & (score <= 1)), "expected probabilities")
        results.append(dict(relative_gain=ratio, n=len(y), positives=int(y.sum()),
                            auroc=auc(y, score), unique=len(np.unique(score)),
                            score_sd=float(np.std(score, dtype="f8"))))
    return results
