"""Recompute public-cohort diagnostics from aligned scores on the study host."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from controlled_training import IMAGE, MODELS, REGIONAL, SEEDS
from input_controls import transform
from public_timing import offsets, timing_bootstrap
from threshold_audit import write
from transfer import check

SHIFTS = ("joint_shift", "separate_shifts")
DRAWS = range(2032, 2064)


def prepare(x: np.ndarray, name: str) -> np.ndarray:
    """Prepare stored-order public data before perturbation and temporal pooling."""
    check(name in MODELS and x.shape[1:] == (19, 2000) and np.isfinite(x).all(), "public data")
    if name in IMAGE:
        return x.astype("f4") / 1e-3
    from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

    bp = butter(4, (.1, 75), fs=500, btype="bandpass", output="sos")
    notch = iirnotch(50, 30, fs=500)
    v = filtfilt(*notch, sosfiltfilt(bp, x.astype("f4")))
    return resample_poly(v * 1e4, 2, 5, axis=-1).astype("f4")


def predict(model, name: str, x: np.ndarray, draw: int, condition: str,
            device: str = "cuda") -> np.ndarray:
    """Return probabilities in row order. The image wrapper includes ten-point pooling."""
    import torch

    check(condition in ("intact", *SHIFTS) and name in MODELS, "condition or model")
    check(x.shape[1:] == (19, 2000 if name in IMAGE else 800), "input representation")
    shift = offsets(len(x), draw)
    model = model.to(device).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(x), 64):
            part = slice(i, i+64)
            values = torch.as_tensor(x[part], device=device)
            plan = {"shifts": torch.as_tensor(shift[part], device=device)}
            data = transform(values, plan, condition)
            if name in IMAGE:
                data = data.index_select(1, torch.tensor(REGIONAL, device=device))
            out.append(model(data).reshape(-1).sigmoid().cpu().numpy())
    score = np.concatenate(out)
    check(score.shape == (len(x),) and np.isfinite(score).all(), "prediction coverage")
    return score


def auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Count concordant cross-class pairs. Give ties half credit."""
    check(y.shape == scores.shape and y.ndim == 1 and np.isfinite(scores).all(), "scores")
    check(np.isin(y, (0, 1)).all() and 0 < y.sum() < len(y), "binary labels")
    neg = np.sort(scores[y == 0])
    pos = scores[y == 1]
    ranks = np.searchsorted(neg, pos) + np.searchsorted(neg, pos, side="right")
    return float(ranks.mean() / (2 * len(neg)))


def result(y: np.ndarray, values: np.ndarray) -> dict:
    check(values.shape == (len(SEEDS), len(y)), "seed and sample axes")
    return {f"seed{s}": format(auc(y, row), ".10f") for s, row in zip(SEEDS, values)}


def aggregate(root: Path, output: Path) -> None:
    rows, gaps, sensitivity = [], [], []
    for cohort in ("vepi", "kural"):
        y = np.load(root / f"{cohort}_y.npy", allow_pickle=False)
        if cohort == "vepi":
            with (root / "public_rows.csv").open() as f:
                records = list(csv.DictReader(f))
            codes = np.array([r["patient_id"] for r in records])
            np.testing.assert_array_equal(y, [int(r["target"]) for r in records])
            check((len(y), y.sum(), len(set(codes))) == (14279, 1257, 47), "screening")
        else:
            codes = np.arange(len(y))
            check((len(y), y.sum()) == (100, 54), "Kural labels")
        values = {}
        for model in MODELS:
            for condition in ("intact", *SHIFTS):
                v = np.stack([np.load(root / f"{cohort}_{model}_{s}_{condition}.npy",
                                      allow_pickle=False) for s in SEEDS])
                values[model, condition] = v
                rows.append(dict(cohort=cohort, model=model, condition=condition, **result(y, v)))
            if cohort == "kural":
                repeats = np.stack([np.load(root / f"repeat_{model}_{s}.npy", allow_pickle=False)
                                    for s in SEEDS])
                check(repeats.shape == (5, len(DRAWS), 2, 100), "repeated shift shape")
                for j, draw in enumerate(DRAWS):
                    for i, condition in enumerate(SHIFTS):
                        v = repeats[:, j, i]
                        if j == 0:
                            check(result(y, v) == result(y, values[model, condition]), "first draw")
                        sensitivity.append(dict(draw=draw, model=model, condition=condition,
                                                **result(y, v)))
        for model in IMAGE:
            scores = np.array([[values[m, k] for k in SHIFTS] for m in (model, "cbramod")])
            delta, samples = timing_bootstrap(y, codes, scores)
            for cond, d, boot in zip(("joint", "separate", "change"),
                                     (*delta, delta[1] - delta[0]),
                                     (*samples, samples[1] - samples[0])):
                lo, hi = np.quantile(boot, [.025, .975])
                gaps.append(dict(cohort=cohort, model=model, comparison="cbramod",
                                 condition=cond, delta=np.mean(d), p025=lo, p975=hi,
                                 positive_seeds=int((d > 0).sum()),
                                 reversals=int(((delta[0] > 0) & (delta[1] < 0)).sum())))
    output.mkdir(parents=True, exist_ok=True)
    write(rows, output / "public_timing.csv")
    write(gaps, output / "public_gaps.csv")
    write(sensitivity, output / "kural_offsets.csv")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    aggregate(args.root, args.output)
