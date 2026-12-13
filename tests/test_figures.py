"""Recompute the quantities behind the overview and paired hospital profiles."""
from __future__ import annotations

import unittest
from statistics import mean

from overview import INTERVENTIONS, PAIR, site_reversals, timing_profiles
from radars import AXES, LIMITS, profiles
from study import FINE, MACRO, Study
from transfer import FIVE, SITES, read


class FigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study = Study()

    def test_overview_paired_timing_curve(self) -> None:
        profiles = timing_profiles()
        self.assertEqual(profiles.shape, (2, 4, 8, 5))
        self.assertEqual(PAIR, ("efficientnet_v2_s", "cbramod"))
        self.assertEqual(INTERVENTIONS[0], "joint_shift")
        self.assertEqual(INTERVENTIONS[-1], "separate_shifts")
        gaps = profiles[0] - profiles[1]
        for axis in (0, 2):
            averages = gaps.mean(axis=axis)
            if axis == 0:
                averages = averages.T
            self.assertTrue((averages[:, 0] > 0).all())
            self.assertTrue((averages[:, -1] < 0).all())
        for i, expected in ((0, 4.03), (3, .17), (4, -1.63), (7, -5.08)):
            self.assertEqual(round(float(gaps[:, i].mean()), 2), expected)

    def test_stepped_boundary_tracks_observed_sign_changes(self) -> None:
        scores = timing_profiles()
        order, rows, first = site_reversals(scores)
        levels = [0, 1, 3, 6, 9, 12, 15, 18]
        self.assertEqual([SITES[i] for i in order], ["qilu", "chifeng", "tiantan", "xian"])
        self.assertEqual([levels[k] for k in first], [3, 6, 12, 12])
        for row, k in zip(rows[:-1], first):
            self.assertTrue((row[:k] > 0).all())
            self.assertTrue((row[k:] < 0).all())
        for j, item in enumerate(rows[-1]):
            self.assertAlmostEqual(item, mean(rows[:-1, j]))
        # A second sign change at one hospital cannot be shown with one boundary.
        scores[:, 0, 1, :] = scores[::-1, 0, 1, :].copy()
        with self.assertRaisesRegex(ValueError, "timing reversal"):
            site_reversals(scores)

    def test_radar_spokes_and_signed_labels(self) -> None:
        records = {(r["model"], r["site"], r["metric"]): r for r in read("distributions")}
        paired = {(r["encoder"], r["site"], r["metric"]): r for r in read("adaptation")
                  if r["matched_normalization"] == "1"}
        self.assertEqual(set(FINE), {key[0] for key in paired})
        self.assertEqual(AXES, ("xiehe", "xian", "qilu", "tiantan", "chifeng"))
        self.assertEqual(LIMITS, {"f1": (0, 50), "auroc": (40, 100)})
        for encoder in FINE:
            for metric in LIMITS:
                with self.subTest(encoder=encoder, metric=metric):
                    values, delta = profiles(self.study, encoder, metric)
                    self.assertEqual(values.shape, (2, 5))
                    for row, model in enumerate(("probe_" + encoder, encoder)):
                        for i, h in enumerate(AXES):
                            record = records[model, h, metric]
                            score = mean(float(record[f"seed{s}"]) for s in FIVE)
                            self.assertAlmostEqual(values[row, i], 100 * score, places=6)
                    expected = float(paired[encoder, MACRO, metric]["mean_change"])
                    self.assertAlmostEqual(delta, 100 * expected, places=6)

    def test_reve_requires_separate_comparison(self) -> None:
        with self.assertRaisesRegex(ValueError, "normalization"):
            profiles(self.study, "reve_base", "f1")

    def test_omitting_each_site_from_paired_f1(self) -> None:
        gains = {(r["encoder"], r["site"], s): float(r[f"seed{s}"]) * 100
                 for r in read("adaptation") if r["metric"] == "f1" for s in FIVE}
        for m in FINE:
            site_means = {h: mean(gains[m, h, s] for s in FIVE) for h in SITES}
            self.assertEqual(max(site_means, key=site_means.get), "qilu")
        for omitted, expected in zip(SITES, (10.08, 4.53, 7.89, 9.67)):
            with self.subTest(omitted=omitted):
                differences = [mean(gains[m, h, s] for h in SITES if h != omitted)
                               for m in FINE for s in FIVE]
                self.assertEqual(len(differences), 30)
                self.assertGreater(min(differences), 0)
                self.assertEqual(round(mean(differences), 2), expected)


if __name__ == "__main__":
    unittest.main()
