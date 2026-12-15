"""The direct protocol is independent of hospital checkpoints and patient keys."""
import importlib.util
import unittest

import numpy as np

from fetch_chb import subjects

HAS_TRAIN = all(importlib.util.find_spec(p) for p in
                ("scipy", "sklearn", "torch", "torchvision"))
if HAS_TRAIN:
    from direct_data import (BIPOLAR, CHANNELS, assign, chb_windows, intervals, preprocess,
                             projection, unique_rows)
    from direct_diagnostics import diagnostics
    from direct_external import check_source, panel
    from direct_stats import paired, summarize
    from direct_train import component_offsets, cutoff, samples, split
    from direct_ranks import displacement, summary


class FetchTests(unittest.TestCase):
    def test_first_seizure_and_readmission(self):
        lines = [f"chb{i:02d}/first.edf" for i in range(1, 25)]
        self.assertEqual(subjects("\n".join(lines+["chb01/later.edf"])),
                         lines[:20]+lines[21:])


@unittest.skipUnless(HAS_TRAIN, "requires the direct experiment environment")
class DirectTests(unittest.TestCase):
    def test_stratified_subject_folds(self):
        groups = np.repeat(np.arange(100), 3)
        y = (groups < 54).astype(int)
        folds = assign(y,groups)
        counts = np.zeros(len(y),int)
        for f in range(5):
            a,b,c = split(groups,folds,f)
            self.assertEqual([len(t) for t in (a,b,c)],[180,60,60])
            self.assertFalse(set(groups[a]) & set(groups[c]))
            counts[c] += 1
        self.assertTrue((counts == 1).all())
        folds[0] = (folds[0]+1)%5
        with self.assertRaises(ValueError):
            split(groups,folds,folds[0])

    def test_sampling_and_threshold(self):
        y = np.tile([0,1],40)
        train = np.arange(48)
        b = samples(y,train,11,42,2)
        self.assertTrue((b < 48).all())
        self.assertTrue((y[b].sum(1)==8).all())
        np.testing.assert_array_equal(b,samples(y,train,11,42,2))
        self.assertEqual(cutoff(np.array([1,0]),np.array([.8,.1])),.1)

    def test_window_exclusion_and_orientation(self):
        events = intervals("File Name: abc.edf\nNumber of Seizures in File: 1\n"
                           "Seizure 1 Start Time: 101 seconds\nSeizure 1 End Time: 111 seconds",
                           "abc.edf")
        windows = chb_windows(events, 400, 1)
        self.assertEqual([s for s,y in windows if y],[101,105])
        self.assertEqual(len(windows),10)
        self.assertTrue(all(s+4<=41 or s>=171 for s,y in windows if not y))
        eye = np.eye(19)
        b = np.stack([eye[CHANNELS.index(a)]-eye[CHANNELS.index(z)]
                      for a,z in (p.split("-") for p in BIPOLAR)])
        np.testing.assert_allclose(b@projection()@b,b,atol=1e-10)
        self.assertEqual(np.linalg.matrix_rank(b),16)

    def test_common_gain(self):
        x = np.random.default_rng(11).normal(size=(4,19,1024))
        a = preprocess(x,256,60)
        np.testing.assert_allclose(a,preprocess(700*x,256,60), atol=2e-6)
        np.testing.assert_allclose(a.mean(-1),0,atol=1e-6)
        np.testing.assert_allclose(np.sqrt((a*a).mean((1,2))),.2,atol=1e-6)

    def test_duplicates(self):
        x = np.array([[1],[1],[2],[2],[3],[3]])
        keep = unique_rows(x,np.array([0,0,0,1,0,0]),np.array([1,1,2,2,3,4]))
        np.testing.assert_array_equal(keep,[True,False,False,False,False,False])

    def test_paired_contrast_and_ties(self):
        y = np.tile([0,1],6)
        g = np.repeat(np.arange(6),2)
        p = np.tile(y.astype(float),(4,5,9,1))
        p[:2,:,2::2] = .5
        block = paired(y,g,p,9,200)
        r = {v["contrast"]:v for v in summarize("test",[block,block])}
        self.assertAlmostEqual(r["family"]["change"],-50)
        self.assertAlmostEqual(r["family"]["change_hi"],-50)
        self.assertEqual(r["family"]["negative_draws"],4)
        self.assertEqual(r["family"]["negative_seeds"],5)
        self.assertEqual(r["family"]["reversals"],0)
        rank, singles = diagnostics(y,g,p)
        self.assertEqual(len(singles),6)
        self.assertGreater(rank[0,1],0)
        self.assertEqual(rank[0,0],0)

    def test_single_class_per_subject(self):
        y = np.tile([0,1],3)
        g = np.arange(6)
        p = np.tile(y.astype(float),(4,5,3,1))
        result = paired(y,g,p,11,1000)
        self.assertTrue(np.allclose(result[2],100))
        self.assertEqual(diagnostics(y,g,p)[1],[])

    def test_component_shifts_preserve_constraints(self):
        rng = np.random.default_rng(42)
        x = projection() @ rng.normal(size=(18, 800))
        plan = component_offsets(np.arange(1, 20)[None, :])[0]
        self.assertEqual(len(set(plan)), 3)
        shifted = np.stack([np.roll(a, 4*b) for a, b in zip(x, plan)])
        for block in (shifted[:16:2], shifted[1:16:2], shifted[16:]):
            np.testing.assert_allclose(block.sum(0), 0, atol=1e-12)

    def test_rank_changes_and_deletion(self):
        scores = np.tile(np.arange(4, dtype=float), (4, 5, 3, 1))
        scores[:2, :, 2] = np.arange(3, -1, -1)
        np.testing.assert_allclose(displacement(scores)[:, 0, 0], [50, 50, 0, 0])
        rows = summary("toy", [(np.arange(4), scores)])
        gap = next(r for r in rows if r["contrast"] == "family")
        self.assertEqual(gap["groups"], 4)
        self.assertEqual(gap["positive_seeds"], 5)
        self.assertAlmostEqual(gap["min_delete"], 400/9)
        self.assertAlmostEqual(gap["max_delete"], 400/9)

    def test_transfer_rejects_full_split(self):
        spec = {"metadata": {"folds": [[9, 2748, 326], [9, 2655, 304], [9, 2690, 200],
                                      [10, 3058, 208], [10, 3092, 217]]},
                "counts": [8840, 2655, 2748]}
        check_source(spec)
        spec["metadata"]["folds"][0][0] += 37
        with self.assertRaises(ValueError):
            check_source(spec)

    def test_site_design(self):
        y = np.r_[np.ones(10),np.zeros(6000)]
        ix = panel(y,"qilu")
        self.assertEqual(len(set(ix)),2058)
        self.assertEqual(y[ix].sum(),10)
        np.testing.assert_array_equal(ix,panel(y,"qilu"))


if __name__=="__main__":
    unittest.main()
