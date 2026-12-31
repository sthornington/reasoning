import unittest

import dense_rotation_trial as exp

fit = exp.fit


class Rotation(unittest.TestCase):
    def test_supervision_only_from_ordinary_gates(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Use offline image")
        x = np.arange(fit.N + 4, dtype=float)
        y = fit.targets(x, len(x))
        np.testing.assert_array_equal(y[-4:], np.zeros((4, 2)))
        np.testing.assert_array_equal(y[:4], [[0, 0], [0, 0], [-1, -2], [-3, -2]])
        x[-4:] += 100
        np.testing.assert_array_equal(y, fit.targets(x, len(x)))
        with self.assertRaises(ValueError):
            fit.targets(x[:1], 1)

    def test_input_independence_and_scoring(self):
        stages = [
            exp.data.probe,
            exp.data.panel(exp.data.TRAIN),
            exp.data.panel(exp.data.TEST),
        ]
        self.assertEqual(len({g.READY for g in stages}), 3)
        self.assertEqual(len({q["user"] for g in stages for q in g.cases()}), fit.N * 3)
        for s, g in enumerate(stages):
            rows = []
            for q in g.cases():
                self.assertEqual("on the card" in q["user"], s == 2)
                rows.append(
                    [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True]
                )
            self.assertEqual(len(g.assess(rows, 24)["quartets"]), 96)
        self.assertEqual(exp.data.capture().probe.READY, stages[1].READY)

    def test_restoration_and_dependencies(self):
        all_jobs = list(exp.sequence())
        self.assertEqual(len(all_jobs), 45)
        self.assertEqual(len({v.marker for v in all_jobs}), len(all_jobs))
        for k in fit.FILES:
            self.assertEqual(fit.model(k, fit.RESET), fit.donor.model(k))
            self.assertEqual(len({fit.path(k, arm) for arm in fit.ARMS}), 1)
            self.assertEqual(len({fit.model(k, arm) for arm in fit.ARMS}), 4)
            for name in exp.PANELS:
                panel = exp.panel(name)
                job = next(
                    v for v in all_jobs if v.marker == panel.marker(k + "-" + fit.RESET)
                )
                for arm in [fit.BASE, *fit.RULES]:
                    self.assertIn(panel.marker(k + "-" + arm), job.requires)
                self.assertNotIn(exp.data.panel(exp.data.TRAIN).READY, job.requires)
            self.assertEqual(
                exp.panel(exp.PRIOR).marker(k + "-" + fit.BASE),
                exp.data.probe.stage().marker(k + "-" + fit.donor.PRODUCT),
            )


class Shifts(unittest.TestCase):
    def test_paired_error_partition(self):
        import dense_rotation_report as report

        a = {
            "solved": {4, 5, 6, 7},
            "cited": {4, 5, 6, 7, 0},
            "correct": {4, 5, 6, 7, 1},
            "valid": set(range(8)) - {3},
            "quartets": {4},
        }
        b = {
            "solved": {0, 1, 2, 3},
            "cited": {0, 1, 2, 3, 4},
            "correct": {0, 1, 2, 3, 5},
            "valid": set(range(8)) - {7},
            "quartets": {0},
        }
        self.assertEqual(report.paired_breakdown(a, b), [1] * 8 + [0] * 4)
        b["cited"].add(5)
        with self.assertRaises(ValueError):
            report.paired_breakdown(a, b)

    def test_citation_conditional_on_correct_quartets(self):
        import dense_rotation_report as report

        cases = exp.data.panel(exp.data.TEST)
        questions = list(cases.cases())
        rows = [
            [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 10, True]
            for q in questions
        ]
        for i, q in enumerate(questions[:3]):
            cutoff = q["value"] - q["step"]
            other = cutoff + (q["right"] if q["early"] else q["left"])
            rows[i][0] = (
                f"{q['gold']} {q['card']} {(cutoff if i == 0 else other) / 10:.1f}"
            )
        rows[4][2] = False
        result = cases.assess(rows, 24)
        self.assertEqual(report.citations(questions, rows, result), [0, 1, 2, 0, 377])
