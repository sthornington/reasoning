import unittest

import logic_deploy as d
import logic_report as reports
from skills_probe import digest


class LogicExportTests(unittest.TestCase):
    def test_results(self):
        meta = {"limit": 24}
        rows = [[q.uid, q.gold, 2, True] for q in d.g.panel("test")]
        data = {
            "spec": meta,
            "rows": rows,
            "digest": digest(rows),
            "buffers": {"KV": 1, "model": 1, "compute": 1},
            "seconds": 1,
        }
        self.assertEqual(d.checked(data, meta)["both"], list(range(24)))
        rows[0][1] = ""
        self.assertRaises(ValueError, d.checked, data, meta)
        data["digest"] = digest(rows)
        self.assertEqual(d.checked(data, meta)["both"], list(range(1, 24)))
        for value in (0, 25):
            rows[0][2] = value
            data["digest"] = digest(rows)
            self.assertRaises(ValueError, d.checked, data, meta)

    def test_sequence(self):
        jobs = list(d.jobs())
        seen = {j.marker for j in jobs}
        self.assertEqual(len(seen), len(jobs))
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        done = set()
        for job in jobs:
            self.assertTrue((set(job.requires) & seen) <= done)
            done.add(job.marker)
        for role in d.m.MODELS:
            for variant in d.VARIANTS:
                self.assertIn(d.path(role, variant, "reserve"), seen)
                self.assertIn(d.path(role, variant, "direct"), seen)
                if variant != "original":
                    self.assertIn(d.tools.done(d.key(role, variant)), seen)
                    self.assertIn(d.patch.marker(role, variant), seen)
                    self.assertIn(d.fit.path(role, d.patch.fit(variant)), seen)
                    self.assertIn(
                        d.LAB / d.model(role, variant) / "portable" / (d.FMT + ".json"),
                        seen,
                    )

    def test_equal_structure_weight(self):
        for split in d.m.PANELS:
            n = len(d.g.panel(split)) // 4
            rows = [[[1, 0], [4, 4]]] * n
            self.assertEqual(reports.aggregated(rows, split, [0, 1]), ["+0.5000", 6])
            self.assertRaises(ValueError, reports.aggregated, rows[:-1], split, [0, 1])
