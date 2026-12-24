"""Recompute the quantities behind the overview and paired hospital profiles."""
from __future__ import annotations

import unittest
from statistics import mean

import numpy as np

from overview import INTERVENTIONS, CURVES, endpoint_gaps, timing_profiles
from radars import AXES, LIMITS, profiles
from study import FINE, MACRO, Study
from timing_overview import traces
from transfer import FIVE, SITES, read
from tuning import load
from tuning_figure import AXES as TUNING_AXES, GROUPS, PANELS, profiles as tuning_profiles
from tuning_violin import paired_scores


class FigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study = Study()

    def test_figure_one_uses_paired_circular_shifts(self) -> None:
        shared, independent = traces()
        self.assertEqual(shared.shape, (3, 800))
        np.testing.assert_array_equal(shared[0], independent[0])
        shifts = independent.argmax(axis=1) - shared.argmax(axis=1)
        self.assertEqual(len(set(shifts)), 3)
        for original, shifted, offset in zip(shared, independent, shifts):
            self.assertEqual(offset % 4, 0)
            np.testing.assert_array_equal(np.roll(original, offset), shifted)

    def test_overview_paired_timing_curve(self) -> None:
        profiles = timing_profiles()
        self.assertEqual(profiles.shape, (3, 4, 8, 5))
        self.assertEqual(CURVES, ("efficientnet_v2_s", "cbramod", "densenet121"))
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

    def test_site_specific_endpoint_comparisons(self) -> None:
        scores = timing_profiles()
        data = endpoint_gaps(scores)
        self.assertEqual(data.shape, (5, 4))
        self.assertEqual([round(float(x), 2) for x in data[-1]], [4.03, -5.08, 5.66, -.94])
        self.assertTrue((data[:-1, 0] > 0).all())
        self.assertTrue((data[:-1, 1] < 0).all())
        self.assertTrue((data[:-1, 2] > 0).all())
        self.assertEqual([SITES[i] for i in range(4) if data[i, 3] < 0], ["qilu", "chifeng"])
        for j, item in enumerate(data[-1]):
            self.assertAlmostEqual(item, mean(data[:-1, j]))
        xian = SITES.index("xian")
        gaps = (scores[2, xian] - scores[1, xian]).mean(axis=1)
        self.assertTrue(gaps[-2] < 0 < gaps[-1])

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

    @staticmethod
    def tuning_seed_scores(metric: str = "f1") -> tuple[dict, dict]:
        source_key = "xiehe_ap" if metric == "ap" else f"source_{metric}"
        site_key = "auprc" if metric == "ap" else metric
        baseline = {}
        for r in read("external"):
            if r["view"] == "record":
                m, seed = r["model"], int(r["seed"])
                baseline[m, "xiehe", seed] = float(r[source_key])
                baseline[m, r["site"], seed] = float(r[site_key])
        fitted = {(r["model"], r["site"], int(r["seed"])): float(r[metric])
                  for r in load("confirmation")}
        return baseline, fitted

    def test_violin_pairs_against_seed_records(self) -> None:
        scores = paired_scores()
        self.assertEqual(scores.shape, (2, 3, 26, 2))
        models = [r["model"] for r in load("table2")]
        for j, metric in enumerate(("f1", "auroc", "ap")):
            records = self.tuning_seed_scores(metric)
            for i, sites in enumerate((("xiehe",), SITES)):
                with self.subTest(metric=metric, sites=sites):
                    expected = [[100 * mean(r[m, h, s] for h in sites for s in FIVE)
                                 for r in records] for m in models]
                    np.testing.assert_allclose(scores[i, j], expected, atol=1e-6, rtol=0)
        change = scores[..., 1] - scores[..., 0]
        np.testing.assert_array_equal((change > 0).sum(axis=2), [[24, 24, 24], [22, 23, 24]])
        self.assertEqual(np.count_nonzero((change[1] > 0).all(axis=0)), 21)

    def test_tuning_spokes_against_seed_records(self) -> None:
        baseline, fitted = self.tuning_seed_scores()
        data = tuning_profiles()
        self.assertEqual(TUNING_AXES, ("xiehe", "xian", "qilu", "tiantan", "chifeng"))
        self.assertEqual(len(data), 26)
        for model, profile in data.items():
            values = [[100 * mean(scores[model, site, s] for s in FIVE) for site in TUNING_AXES]
                      for scores in (baseline, fitted)]
            np.testing.assert_allclose(profile.scores, values, atol=1e-6, rtol=0)
        self.assertEqual(sum(p.change[1:].mean() > 0 for p in data.values()), 22)
        self.assertEqual(sum((p.change[1:] > 0).all() for p in data.values()), 11)
        self.assertEqual(data["labram"].external, "−0.50 pp  ·  3/4 sites")

    def test_tuning_examples_and_external_summaries(self) -> None:
        self.assertEqual(PANELS[:4], ("cpubone_b2", "efficientvim_m1", "medgnn", "elm"))
        self.assertEqual(PANELS[4:], ("cbramod", "brainpro", "labram", "leaf_instruct"))
        baseline, fitted = self.tuning_seed_scores()
        data = tuning_profiles()
        for model in PANELS:
            with self.subTest(model=model):
                changes = [100 * mean(fitted[model, h, s] - baseline[model, h, s] for s in FIVE)
                           for h in SITES]
                delta = f"{mean(changes):+.2f}".replace("-", "−")
                count = sum(x > 0 for x in changes)
                self.assertEqual(data[model].external, f"{delta} pp  ·  {count}/4 sites")

    def test_tuning_groups_cover_table_two_once(self) -> None:
        rows = load("table2")
        families = list(dict.fromkeys(r["family"] for r in rows))
        self.assertEqual(len(families), 4)
        data = tuning_profiles()
        self.assertEqual([len(group) for group in GROUPS], [2, 10, 7, 7])
        self.assertCountEqual([m for group in GROUPS for m in group], list(data))
        for group, index, all_sites in zip(GROUPS, (0, 3, 1, 2), (2, 2, 5, 2)):
            family = families[index]
            with self.subTest(family=family):
                self.assertEqual(list(group), [r["model"] for r in rows if r["family"] == family])
                self.assertEqual({data[m].family for m in group}, {family})
                self.assertEqual(sum((data[m].change[1:] > 0).all() for m in group), all_sites)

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
