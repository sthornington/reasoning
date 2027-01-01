"""Separate a propagated error from the local approximation and their interaction."""

from unittest import TestCase

import dense_three_drift as d
import dense_three_drift_trial as trial


class DriftTests(TestCase):
    def test_signed_cancellation(self):
        import numpy as np

        target = np.arange(1, 4, dtype="f4")
        self.assertEqual(
            d.decomposition(target, 2 * target, target), [1.0, 1.0, -2.0, 0.0]
        )
        self.assertEqual(
            d.decomposition(target, 2 * target, 3 * target), [1.0, 1.0, 2.0, 4.0]
        )
        self.assertRaises(ValueError, d.decomposition, target * 0, target, target)
        self.assertRaises(ValueError, d.decomposition, target, target[:, None], target)

    def test_distinct_panels_and_positions(self):
        import numpy as np

        target = np.ones((4, 7, 3), dtype="f4")
        deployed = target.copy()
        deployed[:2, -1] *= 2
        deployed[2:, :-1] *= 3
        terms = d.measure(target, target, deployed, [np.arange(2), np.arange(2, 4)])
        self.assertEqual([x[-1] for x in terms], [1, 0, 0, 4])

    def test_input_to_surviving_groups(self):
        import numpy as np

        x = np.arange(3 * 7 * 4096).reshape(3, 7, 4096)
        keep = [0, 2, 3, 6]
        expect = np.concatenate(
            [x[:, :, 512 * i : 512 * (i + 1)] for i in keep], axis=-1
        )
        np.testing.assert_array_equal(d.kept(x, keep), expect)

    def test_capture_and_restore_isolation(self):
        self.assertEqual(d.capture.stage().SIZE, d.f.trace.SIZE // 2)
        self.assertIn("constexpr int size=2048;", d.capture.program())
        self.assertIn("constexpr int size=4096;", d.f.trace.program())
        self.assertIs(d.capture.stage().g.word.deployment, d.f.deployment)
        self.assertNotEqual(d.f.trace.g.word.PLUS, d.BASE)
        self.assertEqual(trial.marker(d.BASE), trial.previous.marker(d.f.ALL))
        self.assertNotEqual(trial.marker(d.RESET), trial.previous.marker(d.RESET))
        self.assertEqual(trial.stage().stage().g, d)
        self.assertEqual(trial.stage().stage().marker(d.BASE), trial.marker(d.BASE))
        self.assertEqual(d.writer().path(d.FULL).parent, d.ROOT)
        self.assertNotEqual(d.f.ROOT, d.ROOT)

    def test_deployed_pair_must_precede_rollback(self):
        jobs = list(trial.jobs())
        self.assertEqual(len(jobs), 3)
        self.assertIn(trial.previous.marker(d.f.RESET), jobs[0].requires)
        self.assertIn(d.READY, jobs[0].requires)
        self.assertTrue(all(j.marker in jobs[-1].requires for j in jobs[:2]))

    def test_recipient_keeps_its_own_candidate_and_raw_logits(self):
        import dense_three_drift_gate_report as report

        a = [(1, 0, 35, 35, *range(30, 53)) for i in range(10)]
        b = [(i, 1, 65, 60 + i, *range(60, 83)) for i in range(10)]
        self.assertEqual(report.swap(a, b, "Natural"), [35] * 10)
        self.assertEqual(report.swap(a, b, "Detector"), [31] * 10)
        self.assertEqual(report.swap(a, b, "Coordinate"), [35] * 10)
        self.assertEqual(report.swap(a, b, "Both"), list(range(30, 40)))
        self.assertEqual(
            report.swap(a, b, "Shifted"), [35, 36, 37, 38, 39, 30, 31, 32, 33, 34]
        )
        self.assertRaises(ValueError, report.swap, a, b[:9], "Both")

    def test_counterfactual_restores_every_first_token(self):
        import dense_three_drift_gate as g

        record = g.POINT.pack(0, 1, 101, 91, *range(91, 114))
        data = record * 2 + g.t.b.STATS.pack(0.25, 61440.0)
        self.assertEqual(g.parse(data, [91], [0])[0][3], 91)
        self.assertRaises(ValueError, g.parse, data, [101], [0])
        self.assertIn("bridge.decision[24]=score;", g.program())
        self.assertRaises(ValueError, g.choose, (1, 1, 0), 23, 1)
        self.assertEqual(g.choose((-1, 1, 17), -1, 1), 17)

    def test_transfer_requires_teacher_matching_on_same_problem(self):
        import dense_three_drift_transfer_report as report

        code = next(iter(report.score.s.CODES))

        def make(i):
            return {(f"repeat-{view}-order-{i}", code) for view in report.run.p.VIEWS}

        goal = make(0) | make(1)
        baseline = make(1)
        hit = make(0) | make(2)
        self.assertEqual(report.paired(hit, baseline, goal), [1, 1, 1, 1, 1, 1, 1])
        self.assertEqual(report.paired(hit, baseline, goal, "route"), [0] * 7)
        partial = hit - {("repeat-structure-order-0", code)}
        self.assertEqual(report.paired(partial, baseline, goal), [1, 1, 0, 0, 2, 0, 1])

    def test_new_panel_requires_prior_rollback(self):
        import dense_three_drift_transfer as run

        jobs = list(run.jobs())
        self.assertEqual(len(jobs), 5)
        self.assertIn(trial.marker(trial.fit.RESET), jobs[0].requires)
        self.assertIn(run.p.SEAL, jobs[0].requires)
        self.assertTrue(all(j.marker in jobs[-1].requires for j in jobs[:-1]))
        self.assertNotEqual(run.marker(run.RESET), trial.marker(trial.fit.RESET))
