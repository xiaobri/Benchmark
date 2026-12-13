"""Synthetic data for the split, offset search and paired refitting contracts."""
from __future__ import annotations

import importlib.util
import json
import unittest

import numpy as np

from clean_source import retain
from controlled_training import (BASE_LR, MODELS, RATES, SEEDS, Trial,
                                 confirmatory_plan, initial_plan)
from public_overlap import Search
from refit_tables import render
from refits import Refits
from transfer import DATA, SITES, cohort


def records(trials: list[Trial]) -> tuple[list[dict], list[dict]]:
    """Use integer-valued toy predictions, with a plateau at the first check."""
    curves, sites = [], []
    for t in trials:
        attr = dict(model=t.model, arm=t.arm, lr=t.lr, seed=t.seed, threshold=.5)
        schedule = t.arm == "schedule"
        stop = "ap_plateau" if schedule else "fixed_budget"
        end = 40 if schedule else 30
        for e in range(5, end+1, 5):
            curves.append(dict(**attr, epoch=e, stop=stop, ap=.2, auroc=.5, tp=0,
                               fn=3034, fp=0, tn=158172, f1=0.))
        if schedule and t.lr not in (BASE_LR, min(RATES[t.family])):
            continue
        versions = ("full","first30") if schedule and t.seed else ("full",)
        for tag in versions:
            epoch = end if tag == "full" else 30
            for h in SITES:
                n, p = cohort("record", h)
                tp = int(t.arm == "matched") * (1+t.seed)
                sites.append(dict(**attr, epoch=epoch, site=h, search=tag, ap=.1,
                                  auroc=.6, tp=tp, fn=p-tp, fp=0, tn=n-p, f1=2*tp/(tp+p)))
    return curves, sites


class RefitTests(unittest.TestCase):
    def test_quarantine(self) -> None:
        keep, stats = retain(np.array([1]), np.array([1,2,2,3,3,4,5]),
                             np.array([1,0,0,1,0,1,1]), np.arange(7)==5)
        self.assertEqual(keep.tolist(), [1,6])
        self.assertEqual(stats["conflict_groups"], 1)
        self.assertEqual(stats["positives"], 1)
        old = json.loads((DATA/"source_exclusions.json").read_text())
        self.assertEqual((old["retained"],old["positives"]), (161206,3034))
        self.assertEqual((old["retained_shared_codes"],old["retained_nominal_pairs"]), (0,0))
        self.assertIsNone(old["patient_intersection"])

    def test_unknown_start(self) -> None:
        a = np.random.default_rng(43).normal(size=(19,3000)).astype("f4")
        ref = Search(a)
        found = ref.compare(a[:,417:2417].astype("f2"), -1)
        self.assertEqual((found["equal"],found["high_correlation"]), (1,1))
        self.assertEqual(ref.compare(-a[:,417:2417], 417)["high_correlation"], 1)
        self.assertFalse(ref.compare(np.zeros_like(a), 0)["equal"])
        self.assertFalse(ref.compare(np.roll(a, 4, axis=0), 0)["high_correlation"])
        self.assertFalse(ref.compare(a[:,:320], 0)["searched"])

    def test_public_controls(self) -> None:
        report = json.loads((DATA/"code_overlap.json").read_text())
        self.assertEqual((report["shared_codes"],report["controls"]), (37,37))
        self.assertEqual((report["recovered_single_pair"],report["recovered"]), (25,37))
        self.assertEqual((report["windows"],report["searched"]), (17536,17536))
        self.assertEqual((report["equal"],report["high_correlation"]), (0,0))
        self.assertEqual(report["same_nominal_start"], 3907)

    def test_random_order_is_shared(self) -> None:
        self.assertEqual(len(initial_plan()), 122)
        orders = set()
        for seed in SEEDS:
            values = {Trial(m,"shuffle",seed).order for m in MODELS}
            self.assertEqual(len(values), 1)
            order = values.pop()
            self.assertEqual(sorted(order), list(range(19)))
            self.assertNotEqual(order, tuple(range(19)))
            orders.add(order)
        self.assertEqual(len(orders), 5)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is optional for score replay")
    def test_pre_filter_rounding(self) -> None:
        x = np.random.default_rng(42).normal(scale=1e-5, size=(2,19,2000)).astype("f4")
        rounded = Trial("densenet121", "matched", 0)
        original = Trial("cbramod", "precision", 0)
        expected = original.prepare_raw(x.astype("f2"))
        np.testing.assert_array_equal(rounded.prepare_raw(x), expected)
        self.assertFalse(np.array_equal(original.prepare_raw(x), expected))
        self.assertFalse(np.array_equal(Trial("brainpro", "plain", 0).prepare_raw(x), expected))

    def test_no_early_or_incomplete_comparisons(self) -> None:
        trials = [Trial("cbramod",k,s) for s in SEEDS for k in ("matched","precision")]
        curves, scores = records(trials)
        self.assertFalse(Refits(curves, scores[:4]).contrasts())
        one = Refits(curves, scores[:-4]).contrasts()
        self.assertEqual({r["n"] for r in one}, {1})
        for broken in (scores[:-1], scores+[scores[-1]], [dict(scores[0], epoch=25)]+scores[1:]):
            with self.assertRaises(ValueError):
                Refits(curves, broken)
        five = Refits(curves, scores).contrasts()
        self.assertEqual({r["n"] for r in five}, {1,5})
        d = next(r for r in five if r["n"]==5 and r["metric"]=="f1")
        self.assertGreater(d["delta"], 0.)
        self.assertGreater(d["paired_sd"], 0.)

    def test_confirmation_requires_family_screen(self) -> None:
        with self.assertRaises(ValueError):
            Refits(*records([Trial("densenet121", "schedule", 1)]))
        trials = initial_plan()
        for family, rates in RATES.items():
            trials.extend(confirmatory_plan(family, min(rates)))
        results = Refits(*records(trials))
        self.assertEqual(len(results.selected), 2)
        text = render(results)
        self.assertIn("Paired external effects", text)
        self.assertIn("five paired seeds", text)
        self.assertTrue(all(r["n"]==4 for r in results.contrasts()
                            if r["contrast"] in ("longer_selected","longer_base","selected_minus_base")))
        curves, scores = records(trials)
        with self.assertRaises(ValueError):
            Refits(curves, [s for s in scores if s["search"]=="full"])
