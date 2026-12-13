"""Audit checks using synthetic signals and non-identifying public aggregates."""
from __future__ import annotations

import argparse
import importlib.util
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from alert_budget import PER_THOUSAND, budget_cut, measure
from audit_signals import SCALES, audit, patient_audit, unit_match
from controlled_training import (EEG, IMAGE, MODELS, RATES, Trial, choose_rate,
                                 confirmatory_plan, draws, initial_plan, stopping)
from edf_reference import Reference, write_references
from gain_sensitivity import ENCODERS, GAINS, measure as gain_probe, sample
from public_replay import DRAWS, SHIFTS, auc
from public_timing import concordance, timing_bootstrap
from transfer import FIVE, SITES, read


def synthetic_edf(path: Path) -> None:
    def field(text: object, size: int) -> bytes:
        return str(text).encode().ljust(size, b" ")

    n = 19
    header = (field(0, 8) + bytes(176) + field((n+1)*256, 8) + field("", 44)
              + field(2, 8) + field(1, 8) + field(n, 4))
    for val, size in (("EEG", 16), ("", 80), ("uV", 8), (-500, 8), (500, 8),
                      (-1000, 8), (1000, 8), ("", 80), (500, 8), ("", 32)):
        header += field(val, size)*n
    v = np.arange(1000).reshape(2, 1, 500) - 500 + np.arange(n)[None, :, None]
    path.write_bytes(header + v.astype("<i2").tobytes())


class AuditTests(unittest.TestCase):
    def test_alignment_and_unit_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            f = p / "synthetic.edf"
            synthetic_edf(f)
            edf = Reference(f)
            v = edf.calibrated(495, 20, list(range(19)))
            np.testing.assert_allclose(v[0], np.arange(-5, 15)*.5e-6)
            np.testing.assert_allclose(v[-1], np.arange(13, 33)*.5e-6)
            for unit, factor in SCALES.items():
                self.assertEqual(unit_match((v/factor).astype("f4"), v), unit)
            self.assertEqual(unit_match(v*17, v), "unresolved")
            self.assertEqual(unit_match(v, np.zeros_like(v)), "uninformative")
            with self.assertRaisesRegex(ValueError, "mapping"):
                edf.calibrated(495, 20, [3]*19)
            (p/"r").mkdir()
            fname = "r/r_495_515_500__1.npy"
            np.save(p/fname, v.astype("f2"))
            (p/"labels.csv").write_text("file_path,mode,target\nprefix/"+fname+",Val,1\n")
            (p/"index.csv").write_text("file_path,edf,start,length,channels\n"
                                       f"prefix/{fname},{f},495,20,"+" ".join(map(str, range(19)))+"\n")
            write_references(p/"index.csv", p/"aligned")
            args = argparse.Namespace(root=p, manifest=p/"labels.csv", prefix="prefix",
                                      references=None, linkage=None, workers=1, digests=None)
            self.assertIsNone(audit(args)["Val"]["supported_unit"])
            args.references = p/"aligned/reference.csv"
            report = audit(args)
            self.assertEqual(report["Val"]["supported_unit"], "V")
            self.assertGreater(report["Val"]["median_channel_sd_p05_p50_p95"][1], 0.)

    def test_precision_screen_does_not_depend_on_recording_names(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            x = np.linspace(-2.8e-5, 3.1e-5, 19*2000, dtype="f4").reshape(19, 2000)
            x[0, 0] = -0.
            v = x.astype("f2")
            v[v == 0] = 0
            manifest = ["file_path,mode,target"]
            for name, mode, data in [("a", "Train", x), ("b", "Val", v)]:
                (p/name).mkdir()
                key = f"{name}/{name}_0_2000_500__1.npy"
                np.save(p/key, data)
                manifest.append(f"source/{key},{mode},1")
            (p/"m.csv").write_text("\n".join(manifest))
            args = argparse.Namespace(root=p, manifest=p/"m.csv", prefix="source",
                                      references=None, linkage=None, workers=1, digests=None)
            report = audit(args)
            self.assertEqual(report["Train"]["off_float16_grid_by_label"][1], 1)
            self.assertEqual(report["Val"]["off_float16_grid_by_label"][1], 0)
            r = report["split"]
            self.assertEqual(r["shared_basenames"], 0)
            self.assertEqual(r["val_matching_eeg"], 0)
            self.assertEqual(r["val_matching_float16"], 1)
            self.assertIsNone(r["shared_patients"])

    def test_incomplete_linkage_never_certifies_zero(self) -> None:
        groups = {"Train": Counter({"a/session": 4}), "Val": Counter({"b/session": 2})}
        self.assertIsNone(patient_audit(groups, None)["shared_patients"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "links.csv"
            intro = "recording,patient_code\na/session,P1\n"
            for suffix, expected in (("", None), ("b/session,P1\n", 1), ("b/session,P2\n", 0)):
                path.write_text(intro+suffix)
                r = patient_audit(groups, path)
                self.assertEqual(r["shared_patients"], expected)
                self.assertEqual(r["val_in_shared"], 2)
            path.write_text(intro+"a/session,P3\n")
            with self.assertRaisesRegex(ValueError, "linkage"):
                patient_audit(groups, path)

    def test_raw_aggregate_consistency(self) -> None:
        rows = read("signal_audit")
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(int(x["windows"]) for x in rows), 1596191)
        for row in rows:
            for y in [0, 1]:
                n = int(row["positives"]) if y else int(row["windows"]) - int(row["positives"])
                self.assertEqual(sum(int(row[f"float{k}_y{y}"]) for k in (16, 32)), n)
            self.assertEqual(int(row["float32_y0"]), 0)
            self.assertEqual(int(row["float32_y1"]), 188138 if row["split"] == "Train" else 0)
            self.assertEqual(row["unit_status"], "unverified")
            self.assertEqual(int(row["reference_windows"]), 0)

    def test_fixed_gain_grid_and_reference(self) -> None:
        y = np.r_[np.zeros(5000, dtype=int), np.ones(130, dtype=int)]
        idx = sample(y, "xiehe")
        self.assertEqual((len(idx), len(set(idx)), y[idx].sum()), (4226, 4226, 130))
        values = gain_probe(y[idx], lambda g: g*y[idx])
        self.assertEqual(tuple(r["relative_gain"] for r in values), GAINS)
        self.assertTrue(all(r["auroc"] == 1 and r["unique"] == 2 for r in values))
        raw = {(r["model"], r["site"]): r for r in read("input_controls")
               if r["condition"] == "intact"}
        rows = read("gain_sensitivity")
        self.assertEqual(len(rows), 150)
        expected = {(m, h, s, g) for m in ENCODERS for h in (*SITES, "xiehe")
                    for s in FIVE for g in GAINS}
        for r in rows:
            model, site, seed = r["model"], r["site"], int(r["seed"])
            gain = float(r["relative_gain"])
            expected.remove((model, site, seed, gain))
            self.assertEqual(int(r["n"]) - int(r["positives"]), 4096)
            self.assertTrue(0 <= float(r["auroc"]) <= 1 and 1 <= int(r["unique"]) <= int(r["n"]))
            if site in SITES and gain == 1:
                self.assertAlmostEqual(float(raw[model, site][f"seed{seed}"]),
                                       float(r["auroc"]), delta=1e-5)
        self.assertFalse(expected)

    def test_strict_review_cap(self) -> None:
        scores = np.array([.9, .7, .7, .4])
        y = np.array([1, 0, 1, 0])
        self.assertEqual(budget_cut(scores, 500), .7)
        self.assertEqual(measure(y, scores, 500)["alerts"], 1)
        self.assertEqual(measure(1-y, scores, 500)["alerts"], 1)
        self.assertEqual(measure(y, scores, 10)["alerts"], 0)
        rows = read("alert_budget")
        self.assertEqual(len(rows), 780*len(PER_THOUSAND))
        actual = {(r["model"], r["site"], int(r["seed"]), int(r["budget"])) for r in rows}
        expected = {(r["model"], h, s, b) for r in read("models") for h in SITES
                    for s in FIVE for b in PER_THOUSAND}
        self.assertEqual(actual, expected)
        for r in rows:
            tp, n, p = (int(r[k]) for k in ["tp", "alerts", "positives"])
            self.assertLessEqual(n, int(r["windows"])*int(r["budget"])//1000)
            self.assertEqual(tp + int(r["fp"]), n)
            self.assertAlmostEqual(float(r["f1"]), 2*tp/(p+n))

    def test_paired_bootstrap_preserves_all_ties(self) -> None:
        y = np.tile([0, 1], 3)
        ids = np.repeat(np.arange(3), 2)
        self.assertTrue((concordance(y, np.ones(6), ids) == .5).all())
        scores = np.array([[[y], [1-y]], [[1-y], [y]]], dtype=float)
        paired, boot = timing_bootstrap(y, ids, scores, 100)
        np.testing.assert_array_equal(paired[:, 0], [1, -1])
        np.testing.assert_array_equal(boot, np.tile([[1], [-1]], (1, 100)))

    def test_public_effects_match_the_five_checkpoints(self) -> None:
        raw = {(r["cohort"], r["model"], r["condition"]): r for r in read("public_timing")}
        self.assertEqual(len(raw), 24)
        comparisons = read("public_gaps")
        self.assertEqual(len(comparisons), 12)
        for row in comparisons:
            def gap(cond: str) -> np.ndarray:
                m, site = row["model"], row["cohort"]
                return np.array([float(raw[site, m, cond][f"seed{s}"])
                                 - float(raw[site, "cbramod", cond][f"seed{s}"]) for s in FIVE])
            a, b = gap("joint_shift"), gap("separate_shifts")
            values = {"joint": a, "separate": b, "change": b-a}[row["condition"]]
            self.assertAlmostEqual(mean(values), float(row["delta"]), places=8)
            self.assertEqual(int(row["positive_seeds"]), int((values > 0).sum()))
            self.assertEqual(int(row["reversals"]), int(((a > 0) & (b < 0)).sum()))
            self.assertLess(float(row["p025"]), float(row["p975"]))

    def test_danish_draws_are_paired_and_include_the_first(self) -> None:
        self.assertEqual(auc(np.array([0, 0, 1]), np.array([0., .4, .4])), .75)
        raw = {(r["model"], r["condition"]): r for r in read("public_timing")
               if r["cohort"] == "kural"}
        rows = read("kural_offsets")
        self.assertEqual(len(rows), len(DRAWS)*len(MODELS)*len(SHIFTS))
        scores = {}
        for row in rows:
            m, j, k = row["model"], int(row["draw"]), row["condition"]
            vals = [float(row[f"seed{s}"]) for s in FIVE]
            self.assertTrue(all(0 <= v <= 1 for v in vals))
            if j == DRAWS[0]:
                self.assertEqual(vals, [float(raw[m, k][f"seed{s}"]) for s in FIVE])
            scores[m, j, k] = mean(vals)
        self.assertEqual(set(scores), {(m, j, c) for m in MODELS for j in DRAWS for c in SHIFTS})
        for model, count in zip(IMAGE, (27, 17)):
            a, b = np.array([[scores[model, j, k] - scores["cbramod", j, k]
                              for j in DRAWS] for k in SHIFTS])
            self.assertTrue(np.all(b < a))
            self.assertEqual(np.sum((a > 0) & (b < 0)), count)

    def test_trial_plan_and_validation_only_decisions(self) -> None:
        plan = initial_plan()
        self.assertEqual(len(plan), len(set(plan)))
        self.assertEqual({t.model for t in plan}, set(MODELS))
        self.assertTrue(all(t.model in IMAGE for t in plan if t.arm == "scratch"))
        for family in (IMAGE, EEG):
            val = {t: .32 for t in plan if t.family == family and t.arm == "schedule"}
            rate = choose_rate(family, val)
            self.assertEqual(rate, min(RATES[family]))
            confirm = confirmatory_plan(family, rate)
            self.assertFalse(set(confirm) & set(plan))
            self.assertEqual({t.seed for t in confirm}, set(FIVE[1:]))
        self.assertIsNone(stopping("schedule", [dict(epoch=k, ap=.5) for k in range(5, 40, 5)]))
        self.assertEqual(stopping("schedule", [dict(epoch=k, ap=.5) for k in range(5, 45, 5)]),
                         "ap_plateau")
        self.assertEqual(stopping("schedule", [dict(epoch=k, ap=k/100) for k in range(5, 91, 5)]),
                         "budget_cap")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is optional")
    def test_matched_training_cancels_unit_gain(self) -> None:
        import torch

        x = torch.randn(3, 19, 800, generator=torch.Generator().manual_seed(17))
        x[0].zero_()
        for m in MODELS:
            trial = Trial(m, "matched", 0)
            v = trial.transform(x)
            self.assertTrue(torch.isfinite(v).all())
            for gain in [1e-6, 1e3, 1e6]:
                torch.testing.assert_close(v, trial.transform(x*gain), rtol=1e-5, atol=1e-6)
        y = np.r_[np.zeros(22000), np.ones(3000)]
        ids = draws(y, 42, 3)
        self.assertEqual((len(np.unique(ids)), int(y[ids].sum())), (20000, 645))
        np.testing.assert_array_equal(ids, draws(y, 42, 3))
