"""Public aggregate invariants and toy arrays for the two-cutoff replay."""
from __future__ import annotations

import unittest

import numpy as np

from controlled_training import SEEDS, Trial
from precision_audit import CROSS, INTERVALS, components, group_counts, reconstruct, verify
from refits import ORDER, Refits
from transfer import SITES, read


class PrecisionAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fits = Refits(read("refit_curves"), read("refit_transfer"))
        cls.crossed = read(CROSS)
        cls.intervals = read(INTERVALS)

    def test_exchanging_cutoffs(self) -> None:
        x = np.asarray([[[1.,3.],[5.,7.]], [[1.,4.],[1.,4.]], [[2.,2.],[5.,5.]]])
        parts = components(x)
        np.testing.assert_allclose(parts["scores"], [4,0,3])
        np.testing.assert_allclose(parts["cutoff"], [2,3,0])
        inverse = components(x[:,::-1,::-1])
        for key in parts:
            np.testing.assert_allclose(parts[key], -inverse[key])

    def test_group_counts_and_ties(self) -> None:
        y = np.array([1,1,0,0,0,1])
        p = np.array([.5,.7,.8,.5,.1,.4])
        g = np.array([0,0,1,1,0,1])
        np.testing.assert_array_equal(group_counts(y,p,g,.5), [[1,0,1],[0,1,1]])

    def test_all_paired_rows(self) -> None:
        x = verify(self.fits,self.crossed,self.intervals)
        self.assertEqual(x.shape, (4,5,4,2,2))
        self.assertEqual(len(self.intervals), 105)
        diffs = x[:,:,:,1,1]-x[:,:,:,0,0]
        for i,m in enumerate(ORDER):
            key = [r for r in self.fits.contrasts() if r["model"]==m and r["n"]==5
                   and r["metric"]=="f1" and r["contrast"]=="rounded_minus_original"]
            self.assertAlmostEqual(diffs[:,:,i].mean(), key[0]["delta"])
            self.assertAlmostEqual(diffs[:,:,i].mean(axis=0).std(ddof=1), key[0]["paired_sd"])
        for m,n in [("efficientnet_v2_s",20),("densenet121",19)]:
            gap = x[:,:,ORDER.index(m),1,1]-x[:,:,ORDER.index("cbramod"),1,1]
            self.assertEqual(np.count_nonzero(gap>0), n)

    def test_cutoff_table_rejects_incomplete_or_impossible_counts(self) -> None:
        first = self.crossed[0]
        for broken in (self.crossed[:-1], self.crossed+[first],
                       [dict(first,original_at_rounded_fp=-1)]+self.crossed[1:]):
            with self.assertRaises(ValueError):
                reconstruct(self.fits,broken)
        with self.assertRaises(ValueError):
            verify(self.fits,self.crossed,self.intervals[:-1])
        with self.assertRaises(ValueError):
            verify(self.fits,self.crossed,
                   [dict(self.intervals[0],estimate="999")]+self.intervals[1:])

    def test_same_cutoff_gives_same_confusion_counts(self) -> None:
        equal = 0
        for r in self.crossed:
            model, seed, site = r["model"], int(r["seed"]), r["site"]
            keys = [(Trial(model,k,seed),"full") for k in ("precision","matched")]
            original, rounded = [self.fits.sites[k][site] for k in keys]
            if original["threshold"]==rounded["threshold"]:
                equal += 1
                for k in ("tp","fp"):
                    self.assertEqual(original[k],r["original_at_rounded_"+k])
                    self.assertEqual(rounded[k],r["rounded_at_original_"+k])
        self.assertEqual(len(self.crossed),len(ORDER)*len(SEEDS)*len(SITES))
        self.assertGreater(equal,0)
