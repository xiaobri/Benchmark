"""Paired perturbations for 4 s, 19-lead model inputs before channel reordering.

Supply the same retained rows, in evaluation order, to each encoder. The input
is already filtered and scaled for the model, but precedes any ten-point pool.
No scores, examples or trained models are distributed with this module.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from transfer import SITES, check

if TYPE_CHECKING:
    from torch import Tensor

STEPS = (1, 3, 6, 9, 12, 15)
NEGATIVES = 4096
BINS = 200
LEADS = 19


def design(labels: np.ndarray, site: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Use all retained positives and a fixed simple random sample of negatives."""
    check(labels.ndim == 1 and np.isin(labels, [0, 1]).all(), "binary labels")
    rng = np.random.default_rng(2027 + SITES.index(site))
    negative = rng.choice(np.flatnonzero(labels == 0), NEGATIVES, replace=False)
    rows = np.sort(np.r_[np.flatnonzero(labels == 1), negative])
    n = len(rows)
    # The joint rotation uses the first lead's shift in the separate condition.
    shifts = rng.integers(1, BINS, size=(n, LEADS))
    times = rng.permuted(np.tile(np.arange(BINS), (n, 1)), axis=1)
    leads = rng.permuted(np.tile(np.arange(LEADS), (n, 1)), axis=1)
    # Nested random subsets of the 18 non-reference channels per window.
    order = rng.permuted(np.tile(np.arange(1, LEADS), (n, 1)), axis=1)
    rank = np.column_stack((np.zeros(n, dtype=int), np.argsort(order, axis=1) + 1))
    return rows, dict(shifts=shifts, times=times, leads=leads, rank=rank)


def transform(x: Tensor, plan: dict[str, Tensor], condition: str) -> Tensor:
    """Apply one paired control on a PyTorch batch with its design tensors."""
    import torch

    n, c, t = x.shape
    check(c == LEADS and t in (800, 2000), "expected 19 leads at 200 or 500 Hz")
    if condition == "intact":
        return x
    if condition == "shuffle_leads":
        return x.gather(1, plan["leads"][:, :, None].expand_as(x))
    if condition == "shuffle_time":
        index = plan["times"][:, None, :]
    elif condition in ("joint_shift", "separate_shifts") or condition.startswith("partial_"):
        shifts = plan["shifts"]
        if condition == "joint_shift":
            shifts = shifts[:, :1]
        elif condition.startswith("partial_"):
            count = int(condition.removeprefix("partial_"))
            check(0 <= count < LEADS, "number of non-reference leads")
            shifts = torch.where(plan["rank"] <= count, shifts, shifts[:, :1])
        index = (torch.arange(BINS, device=x.device) - shifts[:, :, None]) % BINS
    else:
        raise ValueError(condition)
    blocks = x.reshape(n, c, BINS, t // BINS)
    return blocks.gather(2, index[..., None].expand_as(blocks)).reshape_as(x)
