import unittest

import dense_three_answer_steps_report as report

s = report.s


class AnswerStepsTests(unittest.TestCase):
    def test_treatment_and_detector_are_independent(self):
        event = [8, 8, 17, 8, s.YES, s.NO, 1, 2, 5, 7, 9, 8, 0.4, 0.6]
        for arm, expected in zip(s.ORDER, (8, 17, 8, s.YES, s.NO, 8), strict=True):
            event[11] = expected
            s.validate(event, arm, 0, 12, expected)
            with self.assertRaises(ValueError):
                s.validate(event, arm, 0, 12, expected + 1)
        for field, invalid in (
            (1, 17),
            (3, s.YES),
            (7, 12),
            (12, float("inf")),
            (13, float("nan")),
        ):
            broken = event.copy()
            broken[field] = invalid
            with self.assertRaises(ValueError):
                s.validate(broken, s.RESET, 0, 12, 8)
        with self.assertRaises(ValueError):
            s.validate(event, s.BASE, 1, 12, 8)
        with self.assertRaises(ValueError):
            s.validate(event, s.BASE, 10, 12, 8)

    def test_card_and_measurement_are_independent_of_the_verdict(self):
        truth = ("both", "YES", "012", 7.3)
        verdict, card, mag = report.labels(truth)
        ids = [1, 17, *card, 1111, 1032, 1032, *mag]
        trace = [[1, 1, 1, verdict, verdict, s.NO, 2, 2, 5, 0, 8, 1, 1.0, 1.0]]
        tokens = (verdict, 1032, *card, 1032, *mag, 2)
        scores = report.measure(truth, ids, (tokens, "YES 012 7.3"), trace)
        self.assertTrue(all(x == 1 for x in scores.values()))
        bad = report.measure(truth, ids, ((s.NO, *tokens[1:]), "NO 012 7.3"), trace)
        self.assertEqual(
            (bad["pair"], bad["valid"], bad["correct"], bad["all"]), (1, 1, 0, 0)
        )
        short = report.measure(truth, ids, ((verdict, 2), "YES"), trace)
        self.assertEqual(
            (short["pair"], short["valid"], short["correct"], short["all"]),
            (0, 0, 1, 0),
        )
        with self.assertRaises(ValueError):
            report.labels(("read", "NO", "123", 7.25))

    def test_replay_subset_and_queue(self):
        self.assertEqual(report.groups(("read",), 0, {0}), ("read",))
        self.assertEqual(
            report.groups(("catalog",), 0, {0}), ("search", "one", "reached")
        )
        self.assertEqual(report.groups(("both",), 1, {0}), ("search", "both"))
        self.assertEqual(len(set(report.milestones())), 2)
        for cut in s.fit.cap.CUTS:
            job = s.job(cut)
            self.assertIn(s.build_job().marker, job.requires)
            self.assertIn(s.trial.engine.marker(cut), job.requires)
        self.assertIn("bridge.decision[23]=-direction", s.native.program())
        with self.assertRaises(ValueError):
            s.program(s.runner.LOGIC)
