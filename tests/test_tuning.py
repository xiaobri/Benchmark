"""Release checks for the model-specific hospital study."""
from __future__ import annotations

import re
from statistics import mean
import unittest
from unittest.mock import patch

from tuning import DATA, load, summaries


class TuningTests(unittest.TestCase):
    def test_published_results(self) -> None:
        rows, sites = summaries()
        self.assertEqual((len(rows), len(sites)), (26, 104))
        self.assertEqual({r["model"] for r in rows if r["f1"] >= .60},
                         {"cpubone_b2", "efficientvim_m1", "elm"})
        for key, n, avg in (("delta_f1_pp", 24, 6.44), ("delta_external_f1_pp", 22, 2.65)):
            self.assertEqual(sum(r[key] > 0 for r in rows), n)
            self.assertEqual(round(mean(r[key] for r in rows), 2), avg)
        lines = [line for line in (DATA / "README.md").read_text(encoding="utf-8").splitlines()
                 if line.startswith("| ") and "±" in line]
        self.assertEqual(len(lines), len(rows))
        for line, row in zip(lines, rows):
            self.assertTrue(line.startswith(f"| {row['label']} | {row['year']} |"))
            expected = []
            for key in ("f1", "external_f1"):
                expected.extend(f"{100*row[k]:.2f}" for k in ("baseline_" + key, key, key + "_sd"))
                expected.append(f"{row['delta_' + key + '_pp']:+.2f}")
            self.assertEqual(re.findall(r"[+-]?\d+\.\d{2}", line), expected)

    def test_rejects_changed_external_threshold(self) -> None:
        scores = load("confirmation")
        site = next(r for r in scores if r["site"] == "xian")
        site["threshold"] = "0.05" if float(site["threshold"]) != .05 else "0.1"
        with patch("tuning.load", side_effect=[load("search"), scores]):
            with self.assertRaisesRegex(ValueError, "frozen evaluation"):
                summaries()

    def test_rejects_development_seed_in_confirmation(self) -> None:
        scores = load("confirmation")
        scores[0]["seed"] = "17"
        with patch("tuning.load", side_effect=[load("search"), scores]):
            with self.assertRaisesRegex(ValueError, "confirmation coverage"):
                summaries()


if __name__ == "__main__":
    unittest.main()
