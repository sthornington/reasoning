import unittest

import dense_three_command_report as r

p = r.study


class CommandTests(unittest.TestCase):
    def test_gate_and_wrong_slot(self):
        # A source coordinate wins, but the detector rejects it.
        low = (0, 0, 2, 2, p.FACT, 0, p.FACT, p.FACT, p.WEB, 0.2, 0.5)
        # A different source would win with both thresholds removed.
        weak = (-1, 1, 2, 2, 2, 1, p.WEB, p.FACT, p.WEB, 0.8, 0.2)
        for point in (low, weak):
            p.validate(point, 2)
            with self.assertRaises(ValueError):
                p.validate(point, 11)
        self.assertEqual(
            r.metrics([low, weak], ["catalog", "web"], "search"),
            [2, 1, 1, 1, 1, 0, 0, 1, 2, 2],
        )
        with self.assertRaises(ValueError):
            p.validate((*low[:4], 2, *low[5:]), 2)
        with self.assertRaises(ValueError):
            p.validate((*weak[:-2], float("nan"), 0.2), 2)

    def test_exact_records_and_repeats(self):
        record = p.POINT.pack(1, 1, 2, p.WEB, p.WEB, 1, p.WEB, p.FACT, p.WEB, 0.8, 0.5)
        tail = p.t.b.STATS.pack(0.5, 2000)
        self.assertEqual(len(p.parse(record + record + tail, [p.WEB], [0])), 1)
        with self.assertRaises(ValueError):
            p.parse(record + bytes(len(record)) + tail, [p.WEB], [0])

    def test_build_and_rollback_plan(self):
        for c in p.fit.cap.CUTS:
            j = p.job(c)
            self.assertEqual(j.marker, p.marker(c, p.fit.RESET))
            self.assertIn(p.build_job().marker, j.requires)
            self.assertIn(p.tools.marker(c), j.requires)
            self.assertIn(p.study.marker(c, p.study.REPLAY), j.requires)
        self.assertIn("Non-reversible command intervention", p.program(p.runner.LOGIC))
        self.assertEqual(len(list(r.milestones())), 2)
