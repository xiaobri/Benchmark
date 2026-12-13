"""Create a private, disjoint development index. The input manifest is read-only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_signals import PATTERN, require, table


def retain(train: np.ndarray, valid: np.ndarray, y: np.ndarray,
           shared: np.ndarray) -> tuple[np.ndarray, dict]:
    """Remove conflicting groups, repeats and all members of a training code."""
    require(valid.ndim == train.ndim == 1 and valid.shape == shared.shape == y.shape,
            "inconsistent source arrays")
    require(shared.dtype == bool and np.isin(y, [0, 1]).all(), "labels or mask")
    _, first, idx = np.unique(valid, return_index=True, return_inverse=True)
    conflict = np.unique(idx[y != y[first[idx]]])
    unique = np.sort(np.delete(first, conflict))
    keep = unique[~shared[unique] & ~np.isin(valid[unique], train)]
    require(not np.any(shared[keep]) and not np.isin(valid[keep], train).any(), "shared record")
    return keep, dict(conflict_groups=len(conflict), unique_nonconflicting=len(unique),
                      dropped_for_shared_code=int(shared[unique].sum()),
                      retained=len(keep), positives=int(y[keep].sum()))


def create(manifest: Path, cache: Path, out: Path) -> dict:
    """A parent basename is a conservative recording proxy, never a patient key."""
    filename_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for split in ("Train", "Val"):
        contract = json.loads((cache / (split + ".json")).read_text())["contract"]
        require(contract["manifest"] == filename_hash, "manifest identity")
    training = np.load(cache / "Train_digests.npy", allow_pickle=False)
    valid = np.load(cache / "Val_digests.npy", allow_pickle=False)
    train_codes, val_codes, labels = set(), [], []
    train_n = 0
    for path, mode, y in table(manifest, ("file_path", "mode", "target")):
        code, file = path.rsplit("/", 2)[1:]
        m = PATTERN.fullmatch(file)
        require(m and m[1] == code and m[5] == y and mode in {"Train", "Val"}, "recording contract")
        if mode == "Train":
            train_codes.add(code)
            train_n += 1
        else:
            val_codes.append(code)
            labels.append(int(y))
    require((train_n, len(val_codes)) == (len(training), len(valid)), "source counts")
    y = np.asarray(labels)
    common = train_codes.intersection(val_codes)
    shared = np.array([c in common for c in val_codes])
    keep, summary = retain(training, valid, y, shared)
    clocks = defaultdict(list)
    validation = []
    for path, mode in table(manifest, ("file_path", "mode")):
        code, file = path.rsplit("/", 2)[1:]
        if code not in common:
            continue
        m = PATTERN.fullmatch(file)
        a, b = int(m[2]), min(int(m[2])+2000, int(m[3]))
        if mode == "Train":
            clocks[code].append((a, b))
        else:
            validation.append((code, a, b))
    overlaps = [sum(max(a, c) < min(b, d) for a, b in clocks[k]) for k, c, d in validation]
    remaining = train_codes.intersection(val_codes[i] for i in keep)
    require(not remaining, "shared clock remains")
    summary.update(train=train_n, validation=len(y), shared_codes=len(common),
                   shared_windows=int(shared.sum()), shared_positive=int(y[shared].sum()),
                   nominal_overlapping_windows=sum(v > 0 for v in overlaps),
                   nominal_pairs=sum(overlaps), retained_shared_codes=len(remaining),
                   retained_nominal_pairs=0, patient_intersection=None)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    np.save(out / "train_indices.npy", np.arange(train_n), allow_pickle=False)
    np.save(out / "validation_indices.npy", keep, allow_pickle=False)
    np.save(out / "quarantined_indices.npy", np.setdiff1d(np.arange(len(y)), keep), allow_pickle=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "cache", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    print(json.dumps(create(args.manifest, args.cache, args.out), indent=2))
