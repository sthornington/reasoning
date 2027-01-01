"""Check that tool edits share a decoder while retaining independent references."""

from unittest import TestCase

import dense_three_span_transfer_report as report

x = report.trial


class ReasoningTests(TestCase):
    def test_no_new_weights(self):
        a = x.stage()
        self.assertIs(a.run.__globals__["inputs"], x.inputs)
        self.assertIs(a.run.__globals__["binary"], x.x.stage().binary)
        self.assertEqual(a.run.__globals__["N"], 1152)
        self.assertIs(a.run.__globals__["e"].path, x.vector)
        self.assertEqual(x.vector(x.ZERO), x.vector(x.RESET))
        self.assertEqual(x.vector(x.UNGATED), x.g.path(x.g.MIX))
        self.assertEqual(x.vector(x.GATED), x.e.path(x.e.BASE))
        self.assertRaises(ValueError, x.vector, x.e.FIELD)
        self.assertEqual(len(set(map(x.vector, x.ORDER))), 4)
        self.assertNotEqual(x.x.stage().marker(x.GATED), a.marker(x.GATED))
        self.assertEqual(x.x.stage().N, 1344)

    def test_dependencies_and_isolation(self):
        jobs = list(x.jobs())
        self.assertEqual(len(jobs), 5)
        for i, job in enumerate(jobs):
            self.assertEqual(job.command[-2:], (x.SCRIPT.name, x.ORDER[i]))
            self.assertIn(x.PLAIN, job.requires)
            self.assertIn(x.x.stage().marker(x.e.RESET), job.requires)
            if i:
                self.assertIn(jobs[i - 1].marker, job.requires)

    def test_loss_on_one_view_breaks_shared_success(self):
        code = next(iter(report.d.s.CODES))

        def keys(i):
            return [(f"repeat-{v}-order-{i}", code) for v in report.d.VIEWS]

        a, b, c = map(keys, range(3))
        rows = report.shifts(set(a[:2] + b + c), set(a), set(a + b))
        self.assertEqual(rows[0], ["familiar", 2, 2, 0, 1, 0])
        self.assertEqual(rows[2], ["structure", 2, 1, 1, 1, 1])
        self.assertEqual(rows[-1], ["all", 2, 1, 1, 1, 1])
