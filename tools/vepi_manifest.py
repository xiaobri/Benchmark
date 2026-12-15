"""Rebuild the public NPY manifest, optionally intersecting an authorized allowlist."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re


def build(root: Path, destination: Path, allow: Path | None = None) -> None:
    allowed = set(allow.read_text().splitlines()) if allow else None
    rows, keys = [], set()
    for src in sorted(root.rglob("*.npy")):
        match = re.fullmatch(r"(.+)_(\d+)_(\d+)_500__(\d+)\.npy", src.name)
        if not match:
            continue
        code, start, stop, tag = match.groups()
        key = (code, int(start), int(stop))
        if allowed is not None and code not in allowed:
            continue
        if key in keys:
            raise ValueError("Multiple copies of a public segment")
        keys.add(key)
        rows.append(dict(file_path=str(src.resolve()), patient_id=code, start_sample=int(start),
                         valid_samples=int(stop)-int(start), sample_rate_hz=500,
                         target=int(int(tag)>0)))
    if not rows or (allowed is not None and {k[0] for k in keys} != allowed):
        raise ValueError("Public input coverage")
    print(len(rows), "windows from", len({k[0] for k in keys}), "public codes")
    with destination.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--allow", type=Path)
    args = parser.parse_args()
    build(args.source, args.manifest, args.allow)
