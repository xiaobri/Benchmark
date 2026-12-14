"""Replay the two source cutoffs on each precision refit and resample whole recordings.

No recording identifier, index, path, or window-level quantity is written.
See FOLLOWUP.md for the private input contract and the public replay.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from controlled_training import SEEDS, Trial
from recording_sensitivity import RANDOM_SEED, sample
from refit_tables import NAMES as DISPLAY
from refits import ORDER, Refits
from threshold_audit import audit
from transfer import ROOT, SITES, check, cohort, read

ARMS = ("precision", "matched")
NAMES = ("original", "rounded")
CUTOFFS = ("original_at_rounded", "rounded_at_original")
PAIRS = (("efficientnet_v2_s", "cbramod"), ("densenet121", "cbramod"),
         ("efficientnet_v2_s", "densenet121"))
CROSS = "precision_cutoffs"
INTERVALS = "precision_recordings"


def components(x: np.ndarray) -> dict[str, np.ndarray]:
    """Last two axes index score source and cutoff source in that order."""
    oo, or_ = x[..., 0, 0], x[..., 0, 1]
    ro, rr = x[..., 1, 0], x[..., 1, 1]
    scores = ((ro - oo) + (rr - or_)) / 2
    cutoff = ((or_ - oo) + (rr - ro)) / 2
    np.testing.assert_allclose(scores + cutoff, rr - oo, atol=1e-12)
    return {"total": rr - oo, "scores": scores, "cutoff": cutoff}


def effects(x: np.ndarray) -> dict[tuple, np.ndarray]:
    """Accept F1 scores with final axes (model, input precision, cutoff)."""
    check(x.shape[-3:] == (len(ORDER), 2, 2), "precision axes")
    out = {}
    for i, m in enumerate(ORDER):
        for name, values in components(x[..., i, :, :]).items():
            out[m, "", name] = values
    for a, b in PAIRS:
        gap = x[..., ORDER.index(a), :, :] - x[..., ORDER.index(b), :, :]
        for i, name in enumerate(NAMES):
            out[a, b, name] = gap[..., i, i]
        out[a, b, "gap_change"] = gap[..., 1, 1] - gap[..., 0, 0]
    return out


def group_counts(y: np.ndarray, p: np.ndarray, group: np.ndarray, threshold: float) -> np.ndarray:
    """Keep an entire recording together. Ties at the source cutoff are negative."""
    check(y.shape == p.shape == group.shape and y.ndim == 1, "recording alignment")
    positive = p.astype("f8") > threshold
    count = int(group.max()) + 1
    return np.stack([np.bincount(group[mask], minlength=count)
                     for mask in (positive & (y == 1), positive & (y == 0),
                                  ~positive & (y == 1))], axis=-1)


def cross_site(data: Refits, site: str, labels: Path, groups: Path,
               runs: Path) -> tuple[np.ndarray, list[dict]]:
    y = np.load(labels / site / "y.npy", allow_pickle=False)
    group = np.load(groups / (site + ".npy"), allow_pickle=False)
    check((len(y), int(y.sum())) == cohort("record", site), "retained sample")
    info = next(r for r in read("directories") if r["site"] == site)
    size = int(info["directories"])
    check(group.dtype.kind in "iu" and group.shape == y.shape and
          np.array_equal(np.unique(group), np.arange(size)), "recording ordinals")
    count = np.bincount(group[y == 1], minlength=size)
    check(np.count_nonzero(count) == int(info["with_positives"]) and
          count.max() == int(info["largest_positive_count"]), "recording groups")
    cells = np.empty((size, len(ORDER), 2, 2, len(SEEDS), 3), dtype=np.int64)
    rows = []
    for i, model in enumerate(ORDER):
        for j, seed in enumerate(SEEDS):
            trials = [Trial(model, arm, seed) for arm in ARMS]
            source = [data.sites[t, "full"][site] for t in trials]
            item = dict(site=site, model=model, seed=seed)
            for a, t in enumerate(trials):
                p = np.load(runs / t.key / (site + ".npy"), allow_pickle=False)
                audit(y, p, dict(source[a], auprc=source[a]["ap"]))
                for b in range(2):
                    arr = group_counts(y, p, group, float(source[b]["threshold"]))
                    cells[:, i, a, b, j, :] = arr
                    if a != b:
                        tp, fp, _ = arr.sum(axis=0)
                        item[CUTOFFS[a] + "_tp"] = int(tp)
                        item[CUTOFFS[a] + "_fp"] = int(fp)
            rows.append(item)
    return cells.reshape(size, -1, len(SEEDS), 3), rows


def replay(data: Refits, labels: Path, groups: Path, runs: Path) -> tuple[list, list]:
    rng = np.random.default_rng(RANDOM_SEED)
    crossed, intervals, sites = [], [], []
    for site in SITES:
        cells, rows = cross_site(data, site, labels, groups, runs)
        crossed.extend(rows)
        point, draws, deleted, rejects = sample(cells, rng)
        info = next(r for r in read("directories") if r["site"] == site)
        check(rejects == int(info["rejected"]), "bootstrap redraws")
        sites.append((point, draws, deleted))
    overall = np.mean([p for p, _, _ in sites], axis=0)
    bootstrap = np.mean([b for _, b, _ in sites], axis=0)
    leave_one = np.concatenate([overall + (d-p)/len(SITES) for p, _, d in sites])
    sites.append((overall, bootstrap, leave_one))
    for site, arrays in zip((*SITES, "macro4"), sites):
        point, draws, deleted = [effects(100*x.reshape(*x.shape[:-1], len(ORDER), 2, 2))
                                  for x in arrays]
        for key, estimate in point.items():
            m, comparator, effect = key
            lo, hi = np.quantile(draws[key], [.025, .975], method="linear")
            intervals.append(dict(site=site, model=m, comparator=comparator, effect=effect,
                                  estimate=estimate, p025=lo, p975=hi,
                                  deletion_min=deleted[key].min(), deletion_max=deleted[key].max()))
    return crossed, intervals


def reconstruct(data: Refits, crossed: list[dict]) -> np.ndarray:
    """Reconstruct all 320 operating points from site counts without individual scores."""
    result = np.full((len(SITES), len(SEEDS), len(ORDER), 2, 2), np.nan)
    for r in crossed:
        h, m, seed = r["site"], r["model"], int(r["seed"])
        cell = result[SITES.index(h), SEEDS.index(seed), ORDER.index(m)]
        check(np.isnan(cell).all(), "duplicate crossed cell")
        n, pos = cohort("record", h)
        rows = [data.sites[Trial(m, arm, seed), "full"][h] for arm in ARMS]
        for a, own in enumerate(rows):
            lower = float(own["threshold"]) - float(rows[1-a]["threshold"])
            tp, fp = [int(r[CUTOFFS[a]+"_"+k]) for k in ("tp","fp")]
            check(0 <= tp <= pos and 0 <= fp <= n-pos, "off-diagonal counts")
            for value, k in ((tp,"tp"),(fp,"fp")):
                change = value - int(own[k])
                check((lower == 0 and change == 0) or (lower != 0 and change*lower >= 0),
                      "cutoff ordering")
            cell[a, a] = float(own["f1"])
            cell[a, 1-a] = 2*tp / (pos+tp+fp)
    check(np.isfinite(result).all(), "incomplete precision block")
    return result*100


def verify(data: Refits, crossed: list[dict], intervals: list[dict]) -> np.ndarray:
    cube = reconstruct(data, crossed)
    expected = {}
    for h, x in zip((*SITES, "macro4"), [*cube, cube.mean(axis=0)]):
        for k, value in effects(x.mean(axis=0)).items():
            expected[(h, *k)] = value
    for r in intervals:
        key = tuple(r[k] for k in ("site", "model", "comparator", "effect"))
        check(key in expected and abs(float(r["estimate"]) - expected.pop(key)) < 1e-9, key)
        for low, high in (("p025","p975"),("deletion_min","deletion_max")):
            check(-200 <= float(r[low]) <= float(r[high]) <= 200, ("bounds",key))
    check(not expected, "missing precision summaries")
    return cube


def save(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(rows: list[dict]) -> str:
    """Print point estimates alongside paired percentile limits in separate columns."""
    index = {(r["model"], r["effect"]): r for r in rows
             if r["site"] == "macro4" and not r["comparator"]}
    cols = r"r@{\extracolsep{0pt}\hspace{.38em}}l@{\extracolsep{\fill}\hspace{.7em}}"
    lines = [r"\newcommand{\cutoffparts}{%", r"\begingroup\small",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l"+cols*2+
             r"r@{\extracolsep{0pt}\hspace{.38em}}l@{}}", r"\toprule",
             r"Model & \multicolumn{2}{c}{Scores $S$} & \multicolumn{2}{c}{Cutoff $T$} & "
             r"\multicolumn{2}{c}{Total change}\\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"]
    for m in ORDER:
        values = [DISPLAY[m]]
        for effect in ("scores","cutoff","total"):
            r = index[m,effect]
            x, lo, hi = (float(r[k]) for k in ("estimate","p025","p975"))
            values.extend((rf"\({x:+.2f}\)", rf"\([{lo:.2f},{hi:.2f}]\)"))
        lines.append(" & ".join(values)+r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}\endgroup%", "}"])
    return "\n".join(lines)+"\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private", nargs=3, type=Path, metavar=("LABELS","GROUPS","RUNS"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--write", action="store_true", help="write the verified public TeX table")
    args = parser.parse_args()
    data = Refits(read("refit_curves"), read("refit_transfer"))
    if args.private:
        os.umask(0o077)
        if not args.output:
            parser.error("provide an aggregate output directory for private replay")
        args.output.mkdir(exist_ok=True, parents=True)
        crossed, intervals = replay(data, *args.private)
        verify(data, crossed, intervals)
        save(crossed, args.output / (CROSS+".csv"))
        save(intervals, args.output / (INTERVALS+".csv"))
    else:
        intervals = read(INTERVALS)
        verify(data, read(CROSS), intervals)
        target = ROOT / "paper/cutoff_rows.tex"
        contents = table(intervals)
        if args.write:
            target.write_text(contents)
        else:
            check(target.read_text() == contents, "cutoff decomposition table")
    print("Verified 320 precision and cutoff combinations and 105 aggregate estimates.")


if __name__ == "__main__":
    main()
