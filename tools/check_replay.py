"""Verify retained sample-level scores locally and produce a private integrity index."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np

from threshold_audit import audit
from transfer import FIVE, SITES, check, read


def verify(root: Path, output: Path) -> None:
    """Never copy the integrity index, labels, row link or scores to a public folder."""
    os.umask(0o077)
    expected = {(x["model"], x["site"], int(x["seed"])): x
                for x in read("external") if x["view"] == "record"}
    index = []
    for site in SITES:
        labels = root / site / "y.npy"
        y = np.load(labels, allow_pickle=False)
        index.append((labels.relative_to(root), len(y), hashlib.sha256(labels.read_bytes()).hexdigest()))
        for r in read("models"):
            m = r["model"]
            for seed in FIVE:
                f = root / site / m / f"seed{seed}.npy"
                p = np.load(f, allow_pickle=False)
                audit(y, p, expected[m, site, seed])
                index.append((f.relative_to(root), len(p), hashlib.sha256(f.read_bytes()).hexdigest()))
    check(len(index) == 784, "file coverage")
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file", "windows", "sha256"])
        writer.writerows(index)
    print("Verified 780 score arrays and four label arrays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.root, args.output)
