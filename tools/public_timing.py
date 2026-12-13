"""Independent, frozen-model stress tests. Preserve the two distinct endpoints."""
from __future__ import annotations

import csv
import hashlib
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from transfer import check

CHANNELS = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 FZ CZ PZ".split()
GOLD = "fdb1b06a878a89046c5f82e9064db3e35ef5026189ed58e37e0aff7d7ed632b9"


def kural_labels(sheet: Path) -> dict[int, int]:
    """Use only the public sample index and adjudicated diagnostic class."""
    check(hashlib.sha256(sheet.read_bytes()).hexdigest() == GOLD, "wrong gold standard")
    with zipfile.ZipFile(sheet) as z:
        strings = ["".join(v.itertext()) for v in
                   ElementTree.fromstring(z.read("xl/sharedStrings.xml"))]
        data = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml")).find("{*}sheetData")
    result = {}
    for row in data[1:]:
        key = strings[int(row[0].findtext("{*}v"))]
        gold = strings[int(row[3].findtext("{*}v"))]
        check(gold in ("Epileptic", "Non_Epileptic"), "unknown diagnosis")
        result[int(key[1:])] = int(gold == "Epileptic")
    check(set(result) == set(range(1, 101)) and sum(result.values()) == 54, "gold coverage")
    return result


def load_kural(root: Path, sheet: Path) -> tuple[np.ndarray, np.ndarray]:
    """NEMAR nm001001 v1.0.3, four seconds centered on the marked transient."""
    labels = kural_labels(sheet)
    rows, targets = [], []
    for i in sorted(labels):
        d = root / f"sub-{i:02d}" / "eeg"
        prefix = f"sub-{i:02d}_task-clinical"
        header = (d / (prefix + "_eeg.vhdr")).read_text(encoding="utf-8-sig")
        for text in ("DataOrientation=MULTIPLEXED", "BinaryFormat=IEEE_FLOAT_32",
                     "SamplingInterval=2000.0"):
            check(text in header, text)
        channels = {}
        for j, label, resolution, unit in re.findall(r"^Ch(\d+)=([^,]+),,([^,]+),(.+)$", header, re.M):
            name = label.removeprefix("E ").removesuffix("-Ref").upper()
            if name in CHANNELS:
                check(unit.strip() == "µV" and name not in channels, "units or channel duplication")
                channels[name] = int(j) - 1, float(resolution) * 1e-6
        check(set(channels) == set(CHANNELS), "missing channels")
        with (d / (prefix + "_events.tsv")).open() as f:
            centers = [int(r["sample"]) for r in csv.DictReader(f, delimiter="\t")
                       if r["trial_type"] == "Marker: Annotation"]
        check(len(centers) == 1, "expected one marker")
        n = int(re.search(r"NumberOfChannels=(\d+)", header)[1])
        samples = np.fromfile(d / (prefix + "_eeg.eeg"), dtype="<f4").reshape(-1, n)
        ids, factors = zip(*(channels[k] for k in CHANNELS))
        start = centers[0] - 1000
        check(0 <= start <= len(samples)-2000, "annotation too close to edge")
        rows.append(samples[start:start+2000, ids].T * np.asarray(factors)[:, None])
        targets.append(labels[i])
    return np.array(rows, dtype="f4"), np.array(targets)


def load_vepi(manifest: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the screened public vEpiSet window list in its original order."""
    with manifest.open() as f:
        rows = list(csv.DictReader(f))
    data = np.zeros((len(rows), 19, 2000), dtype="f4")
    y = np.zeros(len(rows), dtype=int)
    for i, row in enumerate(rows):
        x = np.load(row["file_path"], allow_pickle=False)
        check(int(row["sample_rate_hz"]) == 500 and x.shape[0] == 29, "unexpected vEpiSet layout")
        k = min(x.shape[1], 2000)
        data[i, :, :k] = x[:19, :k]
        y[i] = int(row["target"])
    check(np.isin(y, (0, 1)).all() and np.isfinite(data).all(), "vEpiSet rows")
    return data, y


def offsets(n: int, seed: int) -> np.ndarray:
    """Use identical per-window draws across models, checkpoints and endpoints."""
    return np.random.default_rng(seed).integers(1, 200, size=(n, 19))


def concordance(y: np.ndarray, score: np.ndarray, group: np.ndarray) -> np.ndarray:
    """A cell counts correct positive-negative pairs, giving tied pairs half credit."""
    check(y.shape == group.shape == score.shape and y.ndim == 1 and np.isfinite(score).all(),
          "paired scoring inputs")
    n = int(group.max()) + 1
    pos = y == 1
    mat = np.zeros((n, n))
    for j in range(n):
        negative = np.sort(score[(group == j) & ~pos])
        mid = (np.searchsorted(negative, score[pos], side="left") +
               np.searchsorted(negative, score[pos], side="right")) / 2
        mat[:, j] = np.bincount(group[pos], weights=mid, minlength=n)
    return mat


def timing_bootstrap(y: np.ndarray, ids: np.ndarray, scores: np.ndarray,
                     repeats: int = 10000) -> tuple[np.ndarray, np.ndarray]:
    """Index scores by model, shift, seed, window. Resample people within a cohort.

    The differences compare the first model to the second. Shifts are joint,
    separate. Seeds, scores, and the two offset draws stay paired across resamples.
    """
    check(scores.shape[:2] == (2, 2) and scores.ndim == 4 and ids.shape == y.shape,
          "model, condition, seed and row axes")
    check(np.isin(y, [0, 1]).all() and 0 < y.sum() < len(y), "class coverage")
    groups, g = np.unique(ids, return_inverse=True)
    pos = np.bincount(g[y == 1], minlength=len(groups))
    neg = np.bincount(g[y == 0], minlength=len(groups))
    gen = np.random.default_rng(2027)
    w = gen.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=repeats)
    denom = (w @ pos) * (w @ neg)
    check(denom.min() > 0, "one-class resample")
    out = np.empty((2, 2, scores.shape[2]))
    draws = np.empty((2, 2, repeats))
    for i in range(2):
        for j in range(2):
            u = np.array([concordance(y, row, g) for row in scores[i, j]])
            out[i, j] = u.sum(axis=(1, 2)) / (pos.sum() * neg.sum())
            draws[i, j] = ((w @ u.mean(axis=0)) * w).sum(axis=1) / denom
    return out[0] - out[1], draws[0] - draws[1]
