"""Local-only audit. Never emit paths, patient codes, raw samples or per-window hashes.

Supply a manifest with file_path, mode and target. Each recording key is the
entire stored parent directory. Optional linkage CSV fields are recording,
patient_code. Optional independently calibrated references use file_path,
volts_path and source_sha256 (a digest of the acquisition source). See the
datasheet for trust boundaries and reference construction.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

SCALES = {"V": 1., "mV": 1e-3, "uV": 1e-6, "nV": 1e-9}
PATTERN = re.compile(r"(.+?)_(\d+)_(\d+)_(\d+)__(.*?)\.npy$")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def table(path: Path, fields: tuple[str, ...]) -> Iterable[tuple[str, ...]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        require(set(fields).issubset(rows.fieldnames or []), "missing columns")
        for row in rows:
            yield tuple(row[k] for k in fields)


def patient_audit(groups: dict[str, Counter], mapping: Path | None) -> dict:
    train, val = groups["Train"], groups["Val"]
    shared = {p.rsplit("/", 1)[-1] for p in train} & {p.rsplit("/", 1)[-1] for p in val}
    out = dict(shared_paths=len(train.keys() & val.keys()), shared_basenames=len(shared),
               val_in_shared=sum(n for p, n in val.items() if p.rsplit("/", 1)[-1] in shared),
               complete_linkage=False, shared_patients=None)
    if not mapping:
        return out
    links = {}
    for record, patient in table(mapping, ("recording", "patient_code")):
        code = patient.strip()
        require(code.casefold() not in {"", "-", "none", "unknown", "null", "nan", "n/a", "na"}
                and record and links.get(record, code) == code, "invalid or conflicting linkage")
        links[record] = code
    common = {links[p] for p in train if p in links} & {links[p] for p in val if p in links}
    unknown = (train.keys() | val.keys()) - links.keys()
    out.update(unlinked_recordings=len(unknown), observed_shared_codes=len(common),
               complete_linkage=not unknown, shared_patients=None if unknown else len(common))
    return out


def shared_intervals(splits: dict, common: set, root: Path, prefix: str) -> dict:
    """Screen recording codes on their nominal clocks. Never assume a common patient."""
    intervals = {}
    for mode, rows in splits.items():
        for path, _ in rows:
            folder, filename = path.rsplit("/", 1)
            code = folder.rsplit("/", 1)[-1]
            if code not in common:
                continue
            m = PATTERN.fullmatch(filename)
            if not m or m[1] != code:
                continue
            require(path.startswith(prefix) and ".." not in path.split("/"), "unaligned paths")
            intervals.setdefault((mode, code), []).append(
                (int(m[2]), int(m[3]), root / path[len(prefix):].lstrip("/")))
    seen = set()
    n = exact = quantized = 0
    for code in common:
        for a, b, p in intervals.get(("Train", code), []):
            for c, d, q in intervals.get(("Val", code), []):
                start = max(a, c)
                if start >= min(b, d):
                    continue
                x = np.load(p, allow_pickle=False)[:19, :2000]
                y = np.load(q, allow_pickle=False)[:19, :2000]
                stop = min(b, d, a + x.shape[1], c + y.shape[1])
                if stop <= start:
                    continue
                left, right = x[:, start-a:stop-a], y[:, start-c:stop-c]
                seen.add(q)
                n += 1
                exact += int(np.array_equal(left, right))
                quantized += int(np.array_equal(left.astype("f2"), right.astype("f2")))
    return dict(val_windows=len(seen), pairs=n, identical=exact, identical_float16=quantized)


def unit_match(stored: np.ndarray, volts: np.ndarray) -> str:
    """Accept a unique match after casting back to the exported precision."""
    require(stored.shape == volts.shape and np.isfinite(volts).all(), "bad reference")
    if not np.any(volts):
        return "uninformative"
    with np.errstate(over="ignore", under="ignore"):
        candidates = [unit for unit, factor in SCALES.items()
                      if np.array_equal(stored, (volts.astype("f8") / factor).astype(stored.dtype))]
    return candidates[0] if len(candidates) == 1 else "unresolved"


def load_refs(path: Path | None) -> dict[str, str]:
    out = {}
    if path is not None:
        for key, volts_path, digest in table(path, ("file_path", "volts_path", "source_sha256")):
            require(key not in out and re.fullmatch("[a-fA-F0-9]{64}", digest), "reference index")
            out[key] = volts_path
    return out


def changed_values(x: np.ndarray) -> int:
    """Count entries off the float16 grid using signal values alone."""
    values = x.astype("<f4")
    return int(np.count_nonzero(values != values.astype("<f2").astype("<f4")))


def rounded_digest(x: np.ndarray) -> bytes:
    """Compare equal export precision even when one split has more significant bits."""
    with np.errstate(over="ignore"):
        values = x.astype("<f2")
    require(np.isfinite(values).all(), "signal overflows comparison precision")
    values[values == 0] = 0  # Merge signed zeros in the precision sensitivity screen.
    return hashlib.sha256(values.tobytes()).digest()


def summarize_batch(args: tuple) -> tuple:
    rows, root, prefix = args
    stats, widths, dtypes, units = [], Counter(), Counter(), Counter()
    for i, path, ref in rows:
        require(path.startswith(prefix) and ".." not in path.split("/"), "unexpected manifest path")
        local = root / path[len(prefix):].lstrip("/")
        try:
            raw = np.load(local, allow_pickle=False)
        except Exception:
            raise ValueError(f"unreadable array at split row {i}") from None
        require(raw.ndim == 2 and raw.shape[0] >= 19 and raw.shape[1] > 0, "bad sample shape")
        eeg = raw[:19, :2000]
        n = eeg.shape[1]
        require(np.isfinite(eeg).all(), "nonfinite EEG")
        x = np.zeros((19, 2000), dtype="<f4")
        x[:, :n] = eeg
        # The native arrays may be float16. Variance in that dtype can underflow.
        sd = x[:, :n].std(axis=1, dtype="f8")
        stats.append((hashlib.sha256(x.tobytes()).digest(), rounded_digest(x), np.median(sd),
                      int((sd == 0).sum()), str(raw.dtype), changed_values(x)))
        dtypes[str(raw.dtype)] += 1
        widths[raw.shape[1]] += 1
        if ref:
            v = np.load(ref, allow_pickle=False)
            units[unit_match(eeg, v[:19, :2000])] += 1
    return stats, widths, dtypes, units


def audit(args: argparse.Namespace) -> dict:
    prefix = args.prefix.rstrip("/") + "/"
    refs = load_refs(args.references)
    splits, groups, starts, rates = {}, {}, {}, Counter()
    mismatch = unparsed = suffix_disagreement = 0
    for path, mode, y in table(args.manifest, ("file_path", "mode", "target")):
        require(mode in ("Train", "Val") and y in ("0", "1"), "unknown split or target")
        folder, filename = path.rsplit("/", 1)
        groups.setdefault(mode, Counter())[folder] += 1
        splits.setdefault(mode, []).append((path, int(y)))
        m = PATTERN.fullmatch(filename)
        if m:
            name, start, _, rate, suffix = m.groups()
            suffix_disagreement += suffix != y
            mismatch += name != folder.rsplit("/", 1)[-1]
            rates[int(rate)] += 1
            starts.setdefault(mode, set()).add((name, int(start)))
        else:
            unparsed += 1
    result = dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  unparsed=unparsed, suffix_disagreement=suffix_disagreement, code_parent_mismatch=mismatch, nominal_rates=rates)
    if "Train" in splits and "Val" in splits:
        result["split"] = patient_audit(groups, args.linkage)
        result["split"]["shared_code_start"] = len(starts.get("Train", set()) & starts.get("Val", set()))
        train_codes = {p.rsplit("/", 1)[-1] for p in groups["Train"]}
        val_codes = {p.rsplit("/", 1)[-1] for p in groups["Val"]}
        result["split"]["intervals"] = shared_intervals(splits, train_codes & val_codes,
                                                       args.root, prefix)
        result["split"]["positive_val_in_shared"] = sum(
            y for p, y in splits["Val"] if p.rsplit("/", 2)[-2] in train_codes)
    del starts
    digests, rounded = {}, {}
    with mp.Pool(args.workers) as pool:
        for mode, items in splits.items():
            n = len(items)
            batches = [([(j, items[j][0], refs.get(items[j][0])) for j in range(i, min(i + 96, n))],
                        args.root, prefix) for i in range(0, n, 96)]
            hashes = np.empty(n, dtype="V32")
            rounded[mode] = np.empty_like(hashes)
            sd = np.empty(n)
            widths, dtypes, unit_counts = Counter(), Counter(), Counter()
            i = flat = 0
            by_label, constant, off_grid = Counter(), Counter(), Counter()
            for rows, lens, types, units in pool.imap(summarize_batch, batches):
                widths.update(lens)
                dtypes.update(types)
                unit_counts.update(units)
                for h, q, amp, k, typ, changed in rows:
                    off_grid[items[i][1]] += int(changed > 0)
                    by_label[f"{typ}_y{items[i][1]}"] += 1
                    constant[items[i][1]] += int(k == 19)
                    hashes[i] = h
                    rounded[mode][i] = q
                    sd[i] = amp
                    flat += k == 19
                    i += 1
                if i % 48000 == 0:
                    print(mode, i, "/", n, flush=True)
            require(i == n, "incomplete scan")
            digests[mode] = hashes
            if args.digests:
                np.testing.assert_array_equal(hashes, np.load(
                    args.digests.replace("{split}", mode), allow_pickle=False))
            labels = np.array([y for _, y in items])
            result[mode] = dict(windows=n, positives=int(labels.sum()), parents=len(groups[mode]),
                                dtype=dtypes, dtype_by_label=by_label, constant_by_label=constant,
                                off_float16_grid_by_label=off_grid,
                                short=sum(v for k, v in widths.items() if k < 2000),
                                long=sum(v for k, v in widths.items() if k > 2000), all_flat=flat,
                                zero_median_sd_positive=int(np.sum((sd == 0) & (labels == 1))),
                                median_channel_sd_p05_p50_p95=np.quantile(sd, [.05, .5, .95]).tolist(),
                                reference_matches=unit_counts,
                                unreferenced=n-sum(unit_counts.values()),
                                supported_unit=next((u for u in SCALES if unit_counts[u] == n), None))
    if "split" in result:
        result["split"]["val_matching_eeg"] = int(np.isin(digests["Val"], digests["Train"]).sum())
        same = np.isin(rounded["Val"], rounded["Train"])
        result["split"]["val_matching_float16"] = int(same.sum())
        result["split"]["positive_val_matching_float16"] = int(sum(
            y for hit, (_, y) in zip(same, splits["Val"]) if hit))
    return result


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("prefix")
    parser.add_argument("out", type=Path)
    parser.add_argument("--linkage", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--digests", help="Optional prior digest array, {split} becomes Train or Val")
    args = parser.parse_args()
    result = audit(args)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
