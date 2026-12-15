"""Build compact, group-disjoint inputs for the direct EEG experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

from edf_reference import Reference
from fetch_chb import subjects
from public_timing import CHANNELS, load_kural

BIPOLAR = ("FP1-F7 F7-T7 T7-P7 P7-O1 FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F4 F4-C4 C4-P4 P4-O2 "
           "FP2-F8 F8-T8 T8-P8 P8-O2 FZ-CZ CZ-PZ").split()


def projection() -> np.ndarray:
    """Minimum-norm electrode signals with zero mean per connected component."""
    eye = np.eye(len(CHANNELS))
    incidence = np.stack([eye[CHANNELS.index(a)] - eye[CHANNELS.index(b)]
                          for a, b in (pair.split("-") for pair in BIPOLAR)])
    return np.linalg.pinv(incidence, rcond=1e-10)


def intervals(text: str, filename: str) -> list[tuple[int, int]]:
    block = text.split("File Name: " + filename, 1)[1].split("File Name:")[0]
    count = int(re.search(r"Number of Seizures in File:\s*(\d+)", block)[1])
    pairs = [list(map(int, re.findall(kind + r" Time:\s*(\d+)\s+seconds", block)))
             for kind in ("Start", "End")]
    if [len(v) for v in pairs] != [count, count] or not count:
        raise ValueError(filename)
    return list(zip(*pairs))


def chb_windows(events: list[tuple[int, int]], seconds: int, seed: int) -> list[tuple[int, int]]:
    """No partial seizures. Controls use the same file and a 60 s guard."""
    pos = []
    for start, end in events:
        if not 0 <= start < end <= seconds:
            raise ValueError("Seizure outside EDF")
        pos.extend(range(start, end - 3, 4))
    eligible = [s for s in range(0, seconds - 3, 4)
                if all(s + 4 <= a - 60 or s >= b + 60 for a, b in events)]
    if not pos or min(np.diff(sorted(pos)), default=4) < 4:
        raise ValueError("Seizure windows must be disjoint")
    neg = np.random.default_rng(seed).choice(eligible, size=len(pos)*4, replace=False)
    return sorted([(s, 1) for s in pos] + [(int(s), 0) for s in neg])


def load_chb(folder: Path) -> tuple:
    files = subjects((folder / "RECORDS-WITH-SEIZURES").read_text())
    values, labels, groups = [], [], []
    pinv = projection()
    for k, filename in enumerate(files):
        path = folder / filename
        ref = Reference(path)
        with path.open("rb") as f:
            f.seek(256)
            channels = [f.read(16).decode("ascii").strip().upper() for _ in ref.units]
        names = [channels.index(p) for p in BIPOLAR]
        if not all(ref.units[i].lower() == "uv" and ref.rates[i] == ref.lengths[i] == 256
                   for i in names):
            raise ValueError("Unexpected CHB-MIT units or time base")
        events = intervals((path.parent / (path.parent.name + "-summary.txt")).read_text(),
                           path.name)
        starts, y = zip(*chb_windows(events, len(ref.data), 1731+k))
        block = ref.data[np.asarray(starts)[:, None] + np.arange(4)]
        pairs = []
        for i in names:
            lo, hi, dmin, dmax = (float(field[i]) for field in ref.calibration)
            end = ref.ends[i]
            digital = block[:, :, end-256:end].reshape(len(starts), 1024).astype("f8")
            pairs.append(lo + (digital - dmin) * ((hi-lo)/(dmax-dmin)))
        values.append(((pinv @ np.stack(pairs, axis=1))*1e-6).astype("f4"))
        labels.extend(y)
        groups.extend([k]*len(y))
    return np.concatenate(values), np.array(labels), np.array(groups)


def load_clean(manifest: Path) -> tuple:
    with manifest.open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["valid_samples"]) == 2000]
    rows.sort(key=lambda r: (r["patient_id"], int(r["start_sample"]), int(r["target"])))
    ids, g = np.unique([r["patient_id"] for r in rows], return_inverse=True)
    y = np.array([int(r["target"]) for r in rows])
    x = np.empty((len(rows), 19, 2000), dtype="f4")
    for i, row in enumerate(rows):
        a = np.load(row["file_path"], allow_pickle=False)
        if a.shape != (29, 2000) or a.dtype != np.float32 or int(row["sample_rate_hz"]) != 500:
            raise ValueError("Invalid vEpiSet layout")
        x[i] = a[:19]
    return x, y, g


def assign(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Snake allocation across five folds by positive count, random ties."""
    ids, g = np.unique(groups, return_inverse=True)
    pos = np.bincount(g, weights=y)
    order = np.lexsort((np.random.default_rng(2027).random(len(ids)), -pos))
    assignment = np.empty(len(ids), dtype=int)
    order_idx = np.arange(len(ids)) % 10
    assignment[order] = np.minimum(order_idx, 9-order_idx)
    fold = assignment[g]
    for i in range(5):
        if len(np.unique(y[fold == i])) != 2:
            raise ValueError("Single-class fold")
    return fold


def preprocess(x: np.ndarray, rate: int, line: int) -> np.ndarray:
    """Same physical passband, local mains notch, and dimensionless gain."""
    bp = butter(4, (.1, 75), fs=rate, btype="bandpass", output="sos")
    notch = iirnotch(line, 30, fs=rate)
    filtered = filtfilt(*notch, sosfiltfilt(bp, x.astype("f8")))
    z = resample_poly(filtered, 200, rate, axis=-1)
    z -= z.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(z*z, axis=(1, 2), keepdims=True))
    if z.shape != (len(x), 19, 800) or not np.isfinite(z).all() or not np.all(rms > 0):
        raise ValueError("Degenerate input")
    return np.ascontiguousarray(.2*z/rms, dtype="f4")


def unique_rows(x: np.ndarray, y: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Discard conflicting or cross-group exact matches and keep one other copy."""
    seen = {}
    keep = np.ones(len(y), dtype=bool)
    for i, a in enumerate(x):
        h = hashlib.sha256(np.ascontiguousarray(a)).digest()
        first = seen.setdefault(h, i)
        if first != i:
            keep[i] = False
            if y[i] != y[first] or g[i] != g[first]:
                keep[first] = False
    return keep


def prepare(root: Path, name: str, source: Path, sheet: Path | None = None) -> None:
    root.mkdir(exist_ok=True, parents=True)
    if name == "kural":
        x, y = load_kural(source, sheet)
        g = np.arange(len(y))
    elif name == "chb":
        x, y, g = load_chb(source)
    else:
        x, y, g = load_clean(source)
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Nonfinite signal or invalid target")
    z = np.concatenate([preprocess(x[i:i+128], * ((256, 60) if name == "chb" else (500, 50)))
                        for i in range(0, len(y), 128)])
    keep = unique_rows(x, y, g) & unique_rows(z, y, g)
    z, y, g = z[keep], y[keep], g[keep]
    fold = assign(y, g)
    print(name, len(y), int(y.sum()), len(set(g)), "excluded", int((~keep).sum()), flush=True)
    meta = {"cohort": name, "folds": [], "removed": int((~keep).sum())}
    for j in range(5):
        ix = fold == j
        meta["folds"].append([len(set(g[ix])), int(ix.sum()), int(y[ix].sum())])
    for key, a in dict(x=z, y=y, group=g, fold=fold).items():
        np.save(root / (key+".npy"), a, allow_pickle=False)
        meta[key] = hashlib.sha256(a).hexdigest()
    (root/"manifest.json").write_text(json.dumps(meta, indent=2))
    print(meta["folds"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["vepi", "kural", "chb"])
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    prepare(args.directory / args.cohort, args.cohort, args.source, args.sheet)
