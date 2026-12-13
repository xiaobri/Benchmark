"""Local signal provenance check. Never write matched codes or individual records."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_signals import PATTERN, require, table


def signatures(values: np.ndarray) -> np.ndarray:
    """64 consecutive polarities of a channel difference for candidate retrieval."""
    require(values.shape[0] >= 2 and values.shape[1] >= 64, "short reference")
    bits = np.greater(values[0], values[1])
    blocks = np.lib.stride_tricks.sliding_window_view(bits, 64)
    return np.packbits(blocks, axis=1).view("<u8").ravel()


def spatial_signatures(values: np.ndarray) -> np.ndarray:
    """Use 8 lead comparisons at each of 8 times on the same precision grid."""
    pairs = values[:16].astype("f2")
    packed = np.packbits(pairs[::2] > pairs[1::2], axis=0).ravel()
    blocks = np.lib.stride_tricks.sliding_window_view(packed, 64)[:, ::8]
    return np.ascontiguousarray(blocks).view("<u8").ravel()


class Search:
    """Search within one same-code public trace only. This cannot link people."""

    def __init__(self, signal: np.ndarray) -> None:
        a = signal[:19]
        require(a.ndim == 2 and a.shape[0] == 19 and np.isfinite(a).all(), "public shape")
        self.x = a.astype("f4")
        self.indices = []
        for fn in (signatures, spatial_signatures):
            values = fn(self.x)
            order = np.argsort(values)
            self.indices.append((fn, values[order], order))

    def starts(self, a: np.ndarray, nominal: int, multilead: bool = True) -> set[int]:
        n = a.shape[1]
        out = {nominal} if 0 <= nominal <= self.x.shape[1] - n else set()
        for fn, keys, index in (self.indices if multilead else self.indices[:1]):
            anchors = np.arange(0, n-63, 250)
            batch = np.array([fn(a[:, j:j+64])[0] for j in anchors], dtype="<u8")
            left = np.searchsorted(keys, batch)
            right = np.searchsorted(keys, batch, side="right")
            for j, lo, hi in zip(anchors, left, right):
                if hi - lo > 32:
                    continue
                out.update(int(k-j) for k in index[lo:hi]
                           if 0 <= k-j <= self.x.shape[1] - n)
        return out

    def compare(self, a: np.ndarray, start: int, multilead: bool = True) -> Counter:
        a = a[:19, :2000]
        require(a.ndim == 2 and len(a) == 19 and np.isfinite(a).all(), "private shape")
        n = a.shape[1]
        out = Counter(windows=1, short=int(n < 500))
        if n < 500:
            return out
        candidates = self.starts(a, start, multilead)
        out["nominal_fits"] = int(start in candidates)
        out["searched"] = 1
        exact = almost = False
        for j in candidates:
            b = self.x[:, j:j+n]
            # Only a whole window with adequate variation can support a signal match.
            u, v = a.astype("f8"), b.astype("f8")
            u -= u.mean(axis=1, keepdims=True)
            v -= v.mean(axis=1, keepdims=True)
            den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            good = den > 0
            if good.sum() < 16:
                continue
            cor = np.sum(u[good] * v[good], axis=1) / den[good]
            almost |= int(np.sum(np.abs(cor) >= .999)) >= 16
            exact |= np.array_equal(a, b.astype(a.dtype))
        out["equal"] = int(exact)
        out["high_correlation"] = int(almost)
        return out


def run(pub: Path, mat: Path, sources: list[list[str]]) -> dict:
    from scipy.io import loadmat

    public = defaultdict(list)
    controls = {}
    for key, filename, count in table(pub, ("patient_id", "file_path", "valid_samples")):
        if int(count) >= 2000:
            controls.setdefault(key, Path(filename))
    for key, start, y in table(pub, ("patient_id", "start_sample", "target")):
        require(key == Path(key).name and y in {"0", "1"}, "bad public row")
        public[key].append((int(start), int(y)))
    by_key = defaultdict(list)
    summary = Counter()
    seen_sites = set()
    for site, filename, root, prefix in sources:
        require(site not in seen_sites, "duplicate site")
        seen_sites.add(site)
        prefix = prefix.rstrip("/") + "/"
        for name, target in table(Path(filename), ("file_path", "target")):
            code, leaf = name.rsplit("/", 2)[-2:]
            if code not in public:
                continue
            m = PATTERN.fullmatch(leaf)
            require(m and m[1] == code and int(m[4]) == 500 and target == m[5], "name mismatch")
            require(name.startswith(prefix) and ".." not in name.split("/"), "bad path")
            by_key[code].append((int(m[2]), Path(root)/name[len(prefix):]))
    for code, entries in by_key.items():
        starts = {s for s, _ in public[code]}
        ref = Search(loadmat(mat / (code + ".mat"), variable_names=["eeg_data"])["eeg_data"])
        # The first complete window is fixed independently of retrieval results.
        control = np.load(controls[code], allow_pickle=False)[:19, :2000].astype("f2")
        require(control.shape == (19, 2000), "short public control")
        single = ref.compare(control, -1, multilead=False)
        summary["recovered_single_pair"] += int(single["equal"] and single["high_correlation"])
        recovered = ref.compare(control, -1)
        summary["controls"] += 1
        summary["recovered"] += int(recovered["equal"] and recovered["high_correlation"])
        for start, path in entries:
            summary["same_nominal_start"] += int(start in starts)
            summary.update(ref.compare(np.load(path, allow_pickle=False), start))
    return dict(public_codes=len(public), shared_codes=len(by_key),
                public_windows=sum(len(public[key]) for key in by_key), **summary)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_csv", type=Path)
    parser.add_argument("mat", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", nargs=4, action="append", required=True,
                        metavar=("SITE", "MANIFEST", "ROOT", "PREFIX"))
    args = parser.parse_args()
    result = run(args.public_csv, args.mat, args.source)
    args.out.write_text(json.dumps(result, indent=2)+"\n")
