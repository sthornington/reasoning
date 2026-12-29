import unittest

import rule_boundary as r
import rule_boundary_report as report


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.questions = [([34], "Ava", 42)] * r.BATCH
        rows = []
        for arm in r.ARMS:
            if arm == "after":
                rows.extend(["WORK 0", *(["limit 741 744"] * r.BATCH)])
            rows.extend([arm, *(["2 42 1 417661"] * r.BATCH)])
        self.raw = "\n".join([*rows, "RESTORED"])

    def test_private_replies(self):
        data = r.parse(self.raw, self.questions)
        data.update(seconds=1, buffers={"model": 1, "compute": 1, "KV": 1})
        r.validate(data, r.BATCH)
        self.assertNotIn("Ava", str(data))
        self.assertEqual(data["results"]["after"]["scores"], ["correct"] * r.BATCH)
        self.assertEqual(data["results"]["after"]["starts"], [1] * r.BATCH)

    def test_boundary_and_rollback(self):
        for original, new in [
            ("741 744", "741 743"),
            ("RESTORED", "FAIL"),
            ("RESTORED", "RESTORED\nextra"),
            ("2 42 1", "2 42 0"),
            ("gate-flip", "gate"),
        ]:
            with self.subTest(original=original), self.assertRaises(ValueError):
                r.parse(self.raw.replace(original, new, 1), self.questions)

    def test_polarity(self):
        g = [1] * 12 + [-1] * 12
        u = ([1, -1] + [0] * 10) * 2
        ids = [[0, 1, 2, 3], [1, 0, 2, 3]]
        states = ([], [g, g[::-1]], [u, u])
        self.assertEqual(report.signals(states, ids), [1, -1, 2, 0, 1, 1, 1])
        with self.assertRaises(ValueError):
            report.signals(states, ids[:1] * 2)

    def test_distinguish_pairs(self):
        group = {
            "starts": [1, 1, 1] + [0] * 141,
            "scores": ["correct", "extra", "correct", "correct"] + ["wrong"] * 140,
        }
        self.assertEqual(
            report.comparison(group, {0, 1, 4}, {0}),
            [3, 3, 1, 1, 1, 1, 1, 1, 3, 1, 2, 1, 1],
        )

    def test_holdout_requires_native(self):
        for panel in r.PANELS:
            self.assertEqual(
                r.trial.marker("project", "Fifth") in r.job(panel).requires,
                panel == "Fifth",
            )
