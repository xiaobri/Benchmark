"""Calibrate continuous 16-bit EDF windows with documented sample alignment.

Private input mapping columns: file_path, edf, start, length and channels.
The last field contains exactly 19 space-separated, zero-based EDF indices
in the verified exported order. Use only when the NPY stores the same physical
samples without rereferencing, resampling, filters, or boundary transformations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np

from audit_signals import SCALES, require, table


class Reference:
    def __init__(self, path: Path):
        # Skip all administrative fields, including the patient and recording fields.
        with path.open("rb") as f:
            require(f.read(8).strip() == b"0", "only standard 16-bit EDF is supported")
            f.seek(184)
            offset = int(f.read(8))
            require(not f.read(44).startswith(b"EDF+D"), "discontinuous EDF requires alignment")
            records, duration, n = int(f.read(8)), float(f.read(8)), int(f.read(4))
            require(n > 0 and duration > 0 and offset == 256 * (1+n), "invalid EDF header")
            f.seek(n * (16+80), 1)

            def read_fields(width: int) -> list[str]:
                return [f.read(width).decode("latin1").strip() for _ in range(n)]

            self.units = [u.replace("µ", "u") for u in read_fields(8)]
            self.calibration = [read_fields(8) for _ in range(4)]
            f.seek(n * 80, 1)
            samples = np.array(list(map(int, read_fields(8))))
        self.ends = np.cumsum(samples)
        self.rates = samples / duration
        self.lengths = samples
        require(np.all(samples > 0) and records > 0 and
                path.stat().st_size == offset + records * int(self.ends[-1]) * 2,
                "incomplete EDF")
        self.data = np.memmap(path, dtype="<i2", mode="r", offset=offset, shape=(records, self.ends[-1]))
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        self.sha = digest.hexdigest()

    def calibrated(self, start: int, length: int, channels: list[int]) -> np.ndarray:
        require(0 < length <= 2000 and start >= 0 and len(set(channels)) == len(channels) == 19,
                "check window and channel mapping")
        result = []
        for i in channels:
            require(0 <= i < len(self.units) and self.units[i] in SCALES, "unknown channel unit")
            require(self.rates[i] == 500, "cannot align without verified resampling")
            lo, hi, dmin, dmax = (float(values[i]) for values in self.calibration)
            require(hi != lo and dmax > dmin and np.isfinite([lo, hi, dmin, dmax]).all(),
                    "bad calibration")
            n, end = self.lengths[i], self.ends[i]
            first, pad = divmod(start, n)
            last = (start + length + n - 1) // n
            require(last <= len(self.data), "window outside EDF")
            digital = self.data[first:last, end-n:end].reshape(-1)[pad:pad+length].astype("f8")
            require(np.all((digital >= dmin) & (digital <= dmax)), "outside digital range")
            result.append((lo + (digital - dmin) * ((hi-lo)/(dmax-dmin))) * SCALES[self.units[i]])
        return np.asarray(result)


def write_references(index: Path, dest: Path) -> None:
    """One at a time, in recording order. Output stays in the authorized environment."""
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    current = None
    with (dest / "reference.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["file_path", "volts_path", "source_sha256"])
        fields = ("file_path", "edf", "start", "length", "channels")
        for j, (key, edf, start, length, order) in enumerate(table(index, fields)):
            if current != edf:
                src = Reference(Path(edf))
                current = edf
            values = src.calibrated(int(start), int(length), list(map(int, order.split())))
            path = dest / f"{j}.npy"
            np.save(path, values, allow_pickle=False)
            out.writerow([key, str(path.resolve()), src.sha])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    write_references(args.index, args.dest)
