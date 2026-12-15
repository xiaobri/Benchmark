"""Keep the public, controlled and original studies distinct in both main tables."""
from __future__ import annotations

import re
import unittest
from collections import Counter
from statistics import mean, stdev

from direct_report import LABEL, MODELS, matched_panels
from transfer import FIVE, ROOT, SITES, read


class MainTableTests(unittest.TestCase):
    def test_full_roster_in_both_main_tables(self) -> None:
        main = (ROOT / "paper/main.tex").read_text().split(r"\bibliography{")[0]
        roster = read("models")
        expected = Counter((m["family"], m["label"]) for m in roster)
        orders = []
        for name, fields in (("source", 5), ("transfer", 8)):
            self.assertIn(r"\input{" + name + "_table}", main)
            table = (ROOT / "paper" / f"{name}_table.tex").read_text()
            self.assertIn(r"\input{" + name + "_rows}", table)
            self.assertIn("\\" + name + "rows", table)
            self.assertEqual(re.findall(r"\\panelheading\{\d+\}\{([ABC])\}", table), list("ABC"))
            family, order = "", []
            for line in (ROOT / "paper" / f"{name}_rows.tex").read_text().splitlines():
                header = re.match(r"\\modelgroup\{\d+\}\{(.+)\}", line)
                if header:
                    family = header[1]
                elif " & " in line:
                    self.assertEqual(line.count(r"\spread{"), fields)
                    order.append((family, line.split(" & ")[0]))
            self.assertEqual(len(order), 39)
            self.assertEqual(Counter(order), expected)
            orders.append(order)
        self.assertEqual(*orders)

    def test_matched_seed_aggregation(self) -> None:
        source, sites = matched_panels()
        rows = [r for r in read("refit_transfer") if r["arm"] == "matched" and r["search"] == "full"]
        self.assertEqual((len(source), len(sites), len(rows)), (4, 4, 80))
        for model, overall, detailed in zip(MODELS, source, sites):
            site_seed = {(r["site"], int(r["seed"])): r for r in rows if r["model"] == model}
            self.assertEqual(len(site_seed), 20)
            self.assertTrue(overall.startswith(LABEL[model] + " & "))
            self.assertTrue(detailed.startswith(LABEL[model] + " & "))
            measures = []
            for metric in ("f1", "auroc", "ap"):
                seed_means = [100 * mean(float(site_seed[h, s][metric]) for h in SITES)
                              for s in FIVE]
                measures.extend(f"{x:.2f}" for x in (mean(seed_means), stdev(seed_means)))
            self.assertEqual(re.findall(r"\d+\.\d{2}", overall)[-6:], measures)
            self.assertEqual(detailed.count(r"\spread{"), 8)


if __name__ == "__main__":
    unittest.main()
