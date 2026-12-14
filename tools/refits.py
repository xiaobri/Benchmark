"""Audit completed fits and report only within-model, within-seed effects."""
from __future__ import annotations

import argparse
import csv
import io
from collections import defaultdict
from statistics import mean, stdev

from controlled_training import (BASE_LR, CONTROLS, EEG, IMAGE, RATES,
                                 SEEDS, Trial, choose_rate, stopping)
from transfer import DATA, ROOT, SITES, check, cohort, read

METRICS = ("f1", "auroc", "ap")
ORDER = ("densenet121", "efficientnet_v2_s", "cbramod", "brainpro")


def trial(row: dict) -> Trial:
    return Trial(row["model"], row["arm"], int(row["seed"]), float(row["lr"]))


def check_score(row: dict, n: int, pos: int) -> None:
    tp, fp, fn, tn = (int(row[k]) for k in ("tp", "fp", "fn", "tn"))
    check(min(tp, fp, fn, tn) >= 0 and tp+fn == pos and tp+fp+fn+tn == n, "refit labels")
    check(abs(float(row["f1"]) - 2*tp/(2*tp+fp+fn)) < 1e-10, "refit F1")
    check(all(0 <= float(row[k]) <= 1 for k in METRICS), "refit metrics")
    check(float(row["threshold"]) in {k*.05 for k in range(1, 20)}, "refit threshold")


class Refits:
    def __init__(self, curves: list[dict], external: list[dict]) -> None:
        self.history = defaultdict(list)
        self.selected = {}
        self.means = {}
        for r in curves:
            t = trial(r)
            check_score(r, 161206, 3034)
            self.history[t].append(dict(epoch=int(r["epoch"]), ap=float(r["ap"]),
                                        threshold=float(r["threshold"]), stop=r["stop"]))
        for t, hist in self.history.items():
            hist.sort(key=lambda a: a["epoch"])
            check(stopping(t.arm, hist) == hist[-1]["stop"] and
                  all(r["stop"] == hist[-1]["stop"] for r in hist), "stop reason")
            check(all(stopping(t.arm, hist[:k]) is None for k in range(1, len(hist))),
                  "ran after stop")
        for family, rates in RATES.items():
            candidates = [Trial(m, "schedule", 0, lr) for m in family for lr in rates]
            if all(t in self.history for t in candidates):
                self.selected[family] = choose_rate(family, {t:self.best(t)["ap"] for t in candidates})
        for t in self.history:
            if t.arm == "schedule" and t.seed:
                check(t.family in self.selected and t.lr in {BASE_LR, self.selected[t.family]},
                      "confirmation rate")
        cells = defaultdict(dict)
        for row in external:
            t, version, site = trial(row), row["search"], row["site"]
            check(t in self.history and site in SITES, "unregistered external fit")
            check(version == "full" or (version == "first30" and t.arm == "schedule" and t.seed),
                  "invalid checkpoint window")
            if t.arm == "schedule":
                check(t.lr in (BASE_LR, self.selected.get(t.family)), "external tuning")
            b = self.best(t, version)
            check(int(row["epoch"]) == b["epoch"] and float(row["threshold"]) == b["threshold"],
                  "external checkpoint / cutoff")
            check_score(row, *cohort("record", site))
            group = cells[t, version]
            check(site not in group, "duplicate refit site")
            group[site] = row
        self.sites = dict(cells)
        for (t, version), group in cells.items():
            check(set(group) == set(SITES), "incomplete site set")
            if t.arm == "schedule" and t.seed:
                check(all((t, v) in cells for v in ("first30", "full")), "missing budget pair")
                if version == "first30" and self.best(t, version) == self.best(t):
                    for h, score in group.items():
                        for key in ("tp", "fp", "fn", "tn", *METRICS):
                            check(score[key] == cells[t, "full"][h][key],
                                  "one checkpoint has conflicting evaluation scores")
            self.means[t, version] = {k:100*mean(float(r[k]) for r in group.values()) for k in METRICS}

    def best(self, t: Trial, version: str = "full") -> dict:
        return max((r for r in self.history[t] if version == "full" or r["epoch"] <= 30),
                   key=lambda r:(r["ap"], r["epoch"]))

    def delta(self, a: list[tuple], b: list[tuple], name: str) -> list[dict]:
        """An effect is eligible only for a complete requested seed block."""
        if not all(k in self.means for k in a+b):
            return []
        check(len(a) == len(b) and all(t.model == u.model and t.seed == u.seed
                                      for (t, _), (u, _) in zip(a, b)), "unpaired comparisons")
        out = []
        for metric in METRICS:
            x = [self.means[k][metric] for k in a]
            y = [self.means[k][metric] for k in b]
            d = [i-j for i,j in zip(x,y)]
            out.append(dict(model=a[0][0].model, contrast=name, metric=metric, n=len(d),
                            first=mean(x), second=mean(y), delta=mean(d),
                            paired_sd=stdev(d) if len(d)>1 else ""))
        return out

    def contrasts(self) -> list[dict]:
        effects = []
        for m in ORDER:
            def arm(k: str, seeds: tuple = SEEDS) -> list[tuple]:
                return [(Trial(m, k, s), "full") for s in seeds]

            # The trial named precision retains the source precision. Report rounded minus original.
            for seeds in ((0,), SEEDS):
                effects.extend(self.delta(arm("matched", seeds), arm("precision", seeds),
                                          "rounded_minus_original"))
            for k in CONTROLS[2:]:
                if k == "scratch" and m in EEG:
                    continue
                effects.extend(self.delta(arm(k), arm("matched"), k+"_minus_matched"))
            family = IMAGE if m in IMAGE else EEG
            if family not in self.selected:
                continue
            rate = self.selected[family]
            tuned = [(Trial(m,"schedule",s,rate), "full") for s in SEEDS[1:]]
            fixed = [(Trial(m,"schedule",s,BASE_LR), "full") for s in SEEDS[1:]]
            effects.extend(self.delta(fixed, [(t,"first30") for t,_ in fixed], "longer_base"))
            if rate != BASE_LR:
                effects.extend(self.delta(tuned, [(t,"first30") for t,_ in tuned], "longer_selected"))
                effects.extend(self.delta(tuned, fixed, "selected_minus_base"))
        return effects


def csv_text(rows: list[dict]) -> str:
    f = io.StringIO()
    cols = ["model","contrast","metric","n","first","second","delta","paired_sd"]
    w = csv.DictWriter(f, cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = Refits(read("refit_curves"), read("refit_transfer"))
    from refit_tables import render
    files = {DATA/"refit_pairs.csv":csv_text(data.contrasts()),
             ROOT/"paper/refit_rows.tex":render(data)}
    for path, contents in files.items():
        if args.write:
            path.write_text(contents)
        else:
            check(path.read_text()==contents, path.name)
    evaluated = sum(version=="full" for _, version in data.means)
    print(f"Verified {len(data.history)} fits, {evaluated} four-site evaluations "
          f"and {len(data.means)-evaluated} first-30 comparisons.")


if __name__=="__main__":
    main()
