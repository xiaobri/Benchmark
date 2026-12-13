"""Common five-seed estimands for figures and tables. Values are on the unit scale."""
from __future__ import annotations

import math
from statistics import mean

from transfer import FIVE, SITES, SITENAMES, load, read

SOURCE, MACRO = "xiehe", "macro4"
HOSPITALS = (SOURCE, *SITES, MACRO)
LABELS = dict(zip(HOSPITALS, ("Xiehe", *SITENAMES, "Mean")))
FINE = ("brainpro", "cbramod", "elm", "labram", "leaf_instruct", "leaf_pretrain")
FAMILIES = ("Image backbones", "EEG / time series", "Fine-tuned", "Frozen probes")
METRICS = ("f1", "auroc", "auprc")


def ranks(values: dict) -> dict:
    """Descending midranks, including ties from zero positive predictions."""
    ordered = sorted(values.values(), reverse=True)
    positions = {}
    for j, x in enumerate(ordered, 1):
        positions.setdefault(x, []).append(j)
    return {m: mean(positions[x]) for m, x in values.items()}


def spearman(a: dict, b: dict) -> float:
    if a.keys() != b.keys() or len(set(a.values())) < 2 or len(set(b.values())) < 2:
        raise ValueError("Spearman correlation requires aligned, nonconstant rankings")
    x, y = ranks(a), ranks(b)
    center = (len(x) + 1) / 2
    cross = sum((x[m] - center) * (y[m] - center) for m in x)
    return cross / math.sqrt(sum((i - center)**2 for i in x.values()) *
                             sum((i - center)**2 for i in y.values()))


def at_prevalence(tpr: float, fpr: float, prevalence: float) -> float:
    """F1 under a target prevalence and unchanged class-conditional decision rates."""
    return 2 * prevalence * tpr / (prevalence * (1 + tpr) + (1 - prevalence) * fpr)


class Study:
    def __init__(self) -> None:
        self.meta, self.selected, self.external, self.summary = load()
        self.models = tuple(self.meta)
        self.family = {m: FAMILIES[("ImageNet", "EEG", "Fine-tuned", "Frozen").index(
            v["family"].split()[0])] for m, v in self.meta.items()}
        self.intervals = {(r["model"], r["minus"], r["site"]): r
                          for r in read("recording_sensitivity")}
        self.directories = {r["site"]: r for r in read("directories")}

    def score(self, m: str, h: str, s: int, k: str = "f1", view: str = "record") -> float:
        if h == MACRO:
            return mean(self.score(m, a, s, k, view) for a in SITES)
        if h == SOURCE:
            return float(self.selected[m, s]["ap" if k == "auprc" else k])
        return float(self.external[m, s, view, h][k])

    def scores(self, m: str, h: str, k: str = "f1", view: str = "record") -> list[float]:
        return [self.score(m, h, s, k, view) for s in FIVE]

    def average(self, m: str, h: str, k: str = "f1", view: str = "record") -> float:
        return mean(self.scores(m, h, k, view))

    def column(self, h: str, k: str = "f1", family: str = "") -> dict:
        return {m: self.average(m, h, k) for m in self.models if not family or self.family[m] == family}

    def delta(self, a: str, b: str, h: str, k: str = "f1") -> list[float]:
        return [self.score(a, h, s, k) - self.score(b, h, s, k) for s in FIVE]

    def transport(self, m: str, h: str, s: int, prevalence: float = .01) -> float:
        return at_prevalence(self.score(m, h, s, "recall"),
                             1 - self.score(m, h, s, "specificity"), prevalence)

    def weights(self, m: str, omit: str = "") -> float:
        def pool(seed: int) -> float:
            rows = [self.external[m, seed, "record", h] for h in SITES]
            tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
            return 2 * tp / (2 * tp + fp + fn)
        if omit == "pooled":
            return mean(pool(s) for s in FIVE)
        return mean(self.average(m, h) for h in SITES if h != omit)


def leaders(d: Study) -> tuple[str, ...]:
    """Union of source and equal-site F1 leaders in each family."""
    pool = []
    for family in FAMILIES:
        for hospital in (SOURCE, MACRO):
            scores = d.column(hospital, family=family)
            winner = max(scores, key=scores.get)
            if winner not in pool:
                pool.append(winner)
    return tuple(pool)


def display_order(d: Study) -> list[str]:
    return sorted(d.models, key=lambda m: (FAMILIES.index(d.family[m]), -d.average(m, MACRO)))
