"""Small regression checks for controls and high-specificity comparisons."""
from __future__ import annotations

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from gaps import BASE, CONDITIONS, MODELS, split_gap
from input_controls import STEPS, design, transform
from study import Study
from threshold_audit import BUDGETS, audit
from transfer import FIVE, SITES, read


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study = Study()

    def test_complete_tie_groups(self) -> None:
        row = dict(tp=1, fp=1, tn=1, fn=1, threshold=.5, auprc=.5, auroc=.5)
        y = np.array([1, 0, 0, 1])
        p = np.array([.8, .8, .2, .2])
        scores = audit(y, p, row)
        self.assertAlmostEqual(scores["best_site_f1"], 2 / 3)
        self.assertEqual(scores["recall_10"], 0.)
        self.assertEqual(scores, audit(y[::-1], p[::-1], row))
        with self.assertRaisesRegex(ValueError, "operating point"):
            audit(y, p, dict(row, threshold=.8))

    def test_threshold_summary_coverage(self) -> None:
        rows = read("thresholds")
        self.assertEqual(len(rows), 39 * 4)
        self.assertEqual({(r["model"], r["site"]) for r in rows},
                         {(m, h) for m in self.study.models for h in SITES})
        for r in rows:
            values = [float(r[f"recall_{b}"]) for b in BUDGETS]
            self.assertEqual(values, sorted(values))
            self.assertTrue(0 <= min(values) <= max(values) <= 1)
            self.assertLessEqual(self.study.average(r["model"], r["site"]),
                                 float(r["best_site_f1"]) + 1e-9)

    def test_exact_error_decomposition(self) -> None:
        for m in MODELS:
            for h in SITES:
                for seed in FIVE:
                    a, b = split_gap(self.study, BASE, m, h, seed)
                    diff = self.study.score(BASE, h, seed) - self.study.score(m, h, seed)
                    self.assertAlmostEqual(a + b, diff)
                    c, e = split_gap(self.study, m, BASE, h, seed)
                    self.assertAlmostEqual(a, -c)
                    self.assertAlmostEqual(b, -e)

    def test_control_coverage(self) -> None:
        keys = {(m, h, c) for m in MODELS for h in SITES for c in CONDITIONS}
        keys |= {(m, h, f"partial_{k}") for m in (BASE, "cbramod", "densenet121") for h in SITES for k in STEPS}
        rows = read("input_controls")
        self.assertEqual(len(rows), len(keys))
        self.assertEqual({(r["model"], r["site"], r["condition"]) for r in rows}, keys)
        for r in rows:
            self.assertTrue(all(0 <= float(r[f"seed{s}"]) <= 1 for s in FIVE))

    @patch("input_controls.NEGATIVES", 4)
    def test_paired_control_design(self) -> None:
        y = np.array([0, 1, 0, 1, 0, 0, 0, 0, 1])
        rows, plan = design(y, SITES[0])
        self.assertEqual(len(rows), 7)
        self.assertEqual(y[rows].sum(), y.sum())
        self.assertTrue((np.diff(rows) > 0).all())
        again, other = design(y, SITES[0])
        np.testing.assert_array_equal(rows, again)
        for key, array in plan.items():
            np.testing.assert_array_equal(array, other[key])
        self.assertTrue((plan["rank"][:, 0] == 0).all())
        for k in (0, *STEPS, 18):
            self.assertTrue(((plan["rank"][:, 1:] <= k).sum(axis=1) == k).all())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch inference checks")
    @patch("input_controls.NEGATIVES", 1)
    def test_perturbations_preserve_samples(self) -> None:
        import torch

        torch.set_num_threads(1)
        _, raw = design(np.array([0, 1]), "qilu")
        plan = {k: torch.from_numpy(v) for k, v in raw.items()}
        for t in (800, 2000):
            x = torch.arange(2 * 19 * t).view(2, 19, t)
            joint = transform(x, plan, "joint_shift")
            separate = transform(x, plan, "separate_shifts")
            for j in range(19):
                for tensor, idx in ((joint, 0), (separate, j)):
                    offset = int(plan["shifts"][0, idx]) * (t // 200)
                    torch.testing.assert_close(tensor[0, j], x[0, j].roll(offset))
            torch.testing.assert_close(joint, transform(x, plan, "partial_0"))
            torch.testing.assert_close(separate, transform(x, plan, "partial_18"))
            for k in STEPS:
                actual = transform(x, plan, f"partial_{k}")
                expected = torch.where(plan["rank"][:, :, None] <= k, separate, joint)
                torch.testing.assert_close(actual, expected)
            perm = transform(x, plan, "shuffle_time")
            torch.testing.assert_close(perm[:, 1] - perm[:, 0], torch.full_like(x[:, 0], t))
            torch.testing.assert_close(perm.sort().values, x)
            torch.testing.assert_close(transform(x, plan, "shuffle_leads").sort(1).values, x)
