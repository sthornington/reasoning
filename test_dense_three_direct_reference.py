import unittest
from unittest.mock import patch

import dense_three_direct_report as report
from skills_probe import digest

run, panel = report.run, report.panel


class MatchedReference(unittest.TestCase):
    def test_equal_limit(self):
        job = run.job()
        ref = run.reference()
        self.assertEqual(ref.N, 1152)
        self.assertEqual(ref.LIMIT, 24)
        self.assertEqual(ref.LIMIT, panel.stage().study().student().reserve.LIMIT)
        self.assertEqual(job.marker, ref.DEST)
        self.assertIn(job.marker, report.milestones())
        self.assertNotEqual(job.marker, run.direct.DEST)
        self.assertIn(panel.SEAL, job.requires)
        self.assertIn(run.SCRIPT.name, job.command)

    def test_alignment_and_termination(self):
        qs = panel.generate(34088)[panel.s.TEST][:24]
        exam = [{"system": panel.s.SYSTEM, "user": q.prompt} for q in qs]
        rows = [[digest((panel.s.SYSTEM, q.prompt)), q.answer, 3, True] for q in qs]
        doc = {"rows": rows, "seconds": [0.1]}
        ref = run.reference()
        rows[2][2:] = [24, False]
        self.assertEqual(ref.validate(doc, exam), 24)
        with patch.object(ref, "checked", return_value=doc):
            answers = report.teacher_rows(qs)
            self.assertEqual(answers[0][1], qs[0].answer)
            self.assertFalse(answers[2][3])
            self.assertEqual(answers[2][1], "")
            self.assertRaises(ValueError, report.teacher_rows, qs[:-1])
        rows[0][2] = 25
        self.assertRaises(ValueError, ref.validate, doc, exam)
        rows[0][2] = 3
        self.assertRaises(ValueError, ref.validate, doc, exam[::-1])

    def test_report_separates_losses_and_gains(self):
        a, b, c, d = [
            (f"repeat-{view}-{kind}-{i}", "short")
            for i, (view, kind) in enumerate(
                [
                    ("words", "order"),
                    ("structure", "route"),
                    ("words", "order"),
                    ("words", "inventory"),
                ]
            )
        ]
        self.assertEqual(report.compare({a, b, d}, {a, c}, None, None), (3, 1, 2, 1))
        self.assertEqual(
            report.compare({a, b, d}, {a, c}, "order", "words"), (1, 1, 0, 1)
        )
        self.assertEqual(
            report.compare({a, b, d}, {a, c}, "route", "words"), (0, 0, 0, 0)
        )
        self.assertRaises(
            ValueError,
            report.compare,
            {("repeat-words-order-8", "short")},
            set(),
            None,
            None,
        )
