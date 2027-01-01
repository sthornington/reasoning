"""Balanced record controls, activation alignment, deployment and rollback checks."""

import re
import unittest
from itertools import pairwise

import dense_three_threshold_report as r

t, cases, m = r.trial, r.trial.cases, r.score


class ThresholdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs = cases.questions()

    def test_balanced_questions_and_arithmetic(self):
        self.assertEqual(len(self.qs), 2304)
        for q in self.qs:
            amounts = list(map(int, re.findall(r"\b([0-9]+) (?:kg|parts)", q.prompt)))
            self.assertEqual(len(amounts), 3 if q.kind == "parcel" else 4)
            used = amounts[2] if q.kind == "inventory" else 0
            names = re.findall(r"\b[A-Z][0-9]{2}\b", q.prompt)
            self.assertEqual(names[2], names[q.query])
            above = amounts[q.query] - used >= amounts[-1]
            self.assertEqual(
                q.answer, cases.s.CODES[q.code][int(above != bool(q.direction))]
            )
        dummy = [[1, 17, *map(ord, q.prompt)] for q in self.qs]
        cases.verify(self.qs, dummy)
        dummy[0][3] += 1
        self.assertRaises(ValueError, cases.verify, self.qs, dummy)

    def test_gold_invalid_and_shortcut(self):
        correct = m.comparisons(self.qs, [q.answer for q in self.qs])
        for tests in correct.values():
            self.assertEqual(
                [len(tests[k]) for k in m.LABELS], [1152, 192, 384, 576, 96, 480, 48]
            )
            self.assertTrue(all(set(v.values()) == {"correct"} for v in tests.values()))
        invalid = m.comparisons(self.qs, [""] * cases.N)
        for tests in invalid.values():
            self.assertTrue(all(set(v.values()) == {"invalid"} for v in tests.values()))
        # Perfect on every target flip, wrong when the very same change should be ignored.
        shortcut = [
            cases.s.CODES[q.code][int((q.left, q.right)[q.query] != q.direction)]
            for q in self.qs
        ]
        for tests in m.comparisons(self.qs, shortcut).values():
            self.assertEqual(set(tests[m.FLIP].values()), {"correct"})
            self.assertEqual(set(tests[m.STABLE].values()), {"inconsistent"})
            self.assertEqual(set(tests[m.QUERY].values()), {"correct"})
        self.assertRaises(ValueError, m.comparisons, self.qs[:-1], shortcut[:-1])

    def test_signal_distractor_and_direction(self):
        signals = [
            m.response(q, q.answer) * (-1 if q.code == "ba" else 1) for q in self.qs
        ]
        wrong = [
            (1 if (q.left, q.right)[1 - q.query] == q.direction else -1)
            * (-1 if q.code == "ba" else 1)
            for q in self.qs
        ]
        for result in m.sensitivity(self.qs, signals).values():
            self.assertEqual(result, (192, 192, 192, 2, 0))
        for result in m.sensitivity(self.qs, wrong).values():
            self.assertEqual(result, (192, 0, 0, 0, 2))

    def test_errors_and_retention(self):
        self.assertEqual(
            m.transitions({1, 2, 5}, {3, 4, 5}, {1, 2, 3, 5}, {2, 3, 4, 5}),
            (1, 1, 1, 1),
        )
        self.assertRaises(ValueError, m.transitions, {1}, set(), set(), set())
        self.assertEqual(
            r.relative("X", "Y", {1, 3, 4}, {1, 2, 6}, {1, 2, 3}),
            "| X | Y | 3 | 2 | 1 | 1 | 1 |",
        )

    def test_gain_never_changes_command_rows(self):
        vector = t.gain.VECTOR
        src = vector.pack(1, 2, 3, 4, *([2.5] * 2816)) + b"untouched"
        dst = t.gain.scale(src, 2)
        self.assertEqual(len(src), len(dst))
        self.assertEqual(dst[vector.size :], b"untouched")
        self.assertEqual(vector.unpack_from(dst)[:4], (1, 2, 3, 4))
        self.assertEqual(set(vector.unpack_from(dst)[4:]), {5})
        self.assertRaises(ValueError, t.gain.scale, src, float("nan"))
        self.assertEqual(t.gain.head(t.gain.LOUD), t.gain.head(t.gain.RESCALE))
        self.assertEqual(t.gain.adapter(t.gain.LOUD), t.gain.BASE)
        self.assertEqual(t.gain.adapter(t.gain.RESCALE), t.gain.CENTER)

    def test_crossing_teacher_completion_preserves_unfiltered_measurements(self):
        from numerical_refresh import replace

        k = ("repeat-familiar-parcel-0", "word")
        models = t.fit.ORDER[:-1]
        hits = {
            arm: {unit: {k} for unit in ("answer", "reversal", "both")}
            for arm in models
        }
        styles = {arm: {k: "right"} for arm in models}
        whole = r.offset.retained(hits, styles, False)
        hits["120B"] = {unit: set() for unit in hits[models[0]]}
        filtered = r.offset.retained(hits, styles, True)
        self.assertEqual(whole, r.offset.retained(hits, styles, False))
        self.assertNotEqual(whole, filtered)
        text = "\n".join(["start", "", *whole, "end"])
        after = replace(text, ["start", "", *whole, *filtered], "start", "end")
        self.assertIn("| centered | both | — | 1 | — | 0 | 0 |", after)
        self.assertIn("| centered | both | 0 | 0 | 0 | 0 | 0 |", after)

    def test_rollbacks_and_equal_teacher(self):
        self.assertEqual(t.runner.LIMIT, 2400)
        self.assertEqual(
            t.runner.program().replace("rows<=2400", "rows<=1440"),
            t.logic.program(),
        )
        for panel, order in t.ARMS.items():
            jobs = list(t.jobs(panel))
            self.assertIn(t.runner.BUILD, jobs[0].requires)
            if panel != t.TOOLS:
                n = cases.N if panel == t.CROSS else t.logic.panel.N
                self.assertLessEqual(n + len(t.t.b.d.source.repeats(n)), t.runner.LIMIT)
            self.assertEqual(jobs[-1].marker, t.marker(panel, t.gain.RESET))
            self.assertIn(jobs[-1].marker, set(r.milestones()))
            self.assertEqual(len(jobs), len(order))
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
            self.assertIn(t.gain.READY, jobs[0].requires)
        teacher = r.teacher.reference()
        self.assertEqual(teacher.N, cases.N)
        self.assertEqual(teacher.LIMIT, 24)
        self.assertEqual(teacher.DEST, r.teacher.DEST)
        self.assertIn(t.marker(t.CROSS, t.gain.RESET), r.teacher.job().requires)
        self.assertEqual(t.sessions().ORDER, t.ARMS[t.TOOLS])
        self.assertIsNot(t.sessions().s, t.prior.sessions().s)
