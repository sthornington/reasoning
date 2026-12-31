import unittest

import dense_cutoff_clamp_report as report

c = report.study


class FinalBranch(unittest.TestCase):
    def test_normal_doses(self):
        rows = [[i] + [0.0] * 10 for i in range(10)]
        reference = {"unchanged": rows[::5], "zero": rows[1::5], "double": rows[3::5]}
        record = {"rows": rows, "errors": [0.0, 1e-8]}
        outputs = c.validate(record, reference, 2)
        self.assertEqual(outputs["fixed double"], rows[4::5])
        self.assertEqual(outputs["fixed zero"], rows[2::5])
        record["errors"][0] = 1e-4
        with self.assertRaises(ValueError):
            c.validate(record, reference, 2)
        record["errors"][0] = 0
        record["rows"][3] = rows[1]
        with self.assertRaises(ValueError):
            c.validate(record, reference, 2)

    def test_fixed_conditions(self):
        orig, fixed = report.contrasts({k: i for i, k in enumerate(c.RULES)})
        self.assertEqual(orig, {"unchanged": 0, "zero": 1, "double": 3})
        self.assertEqual(fixed, {"unchanged": 0, "zero": 2, "double": 4})

    def test_joint_decision(self):
        base = [0] * 4 + [80, 90, 33]
        self.assertTrue(report.improves(base, [0] * 4 + [60, 111, 32]))
        self.assertFalse(report.improves(base, [0] * 4 + [60, 110, 32]))
        self.assertFalse(report.improves(base, [0] * 4 + [96, 96, 33]))
        self.assertFalse(report.improves(base, [0] * 4 + [96, 96, 34]))

    def test_turnover(self):
        self.assertEqual(
            report.changes([(0,), (1,), (1,)], [(1,), (0,), (1,)], range(3)), (2, 1, 1)
        )

    def test_independent_sites(self):
        tasks = list(c.jobs())
        self.assertEqual(len({j.marker for j in tasks}), 6)
        for x in tasks:
            panel, arm = x.command[-2:]
            module, key = c.reference(panel, arm)
            self.assertEqual(x.requires[1], module.marker(key))
            self.assertNotEqual(x.marker, x.requires[1])
